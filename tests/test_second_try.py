"""A second try in a coding run: what it may do with the files, which result stays, and that nobody is asked. CPU only, with a pretended model."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
import threading
import time
from pathlib import Path

import pytest

from kvlink.studio import second_try as st
from kvlink.studio.agent_policy import CodingAgentRunner
from kvlink.studio.config_registry import RuntimeConfigStore
from kvlink.studio.kernel import RevisionConflictError, StudioKernel

from test_cuts import no_graphics_card, studio  # noqa: F401

TEST = f"{sys.executable} -m pytest -q -p no:cacheprovider"
CODE = "def add(a, b):\n    return a - b\n\n\ndef twice(x):\n    return 2 * x\n"
TESTS = "from calc import add, twice\n\n\ndef test_add():\n    assert add(2, 3) == 5\n\n\ndef test_zero():\n    assert add(4, 0) == 4\n\n\ndef test_twice():\n    assert twice(2) == 4\n"
MINUS, WRONG, RIGHT = "return a - b", "return a * b", "return a + b"


def call(name: str, **arguments) -> str:
    return "<tool_call>" + json.dumps({"name": name, "arguments": arguments}) + "</tool_call>"


def edit(old: str, new: str, path: str = "calc.py") -> str:
    return call("edit_file", path=path, old_text=old, new_text=new)


def run(command: str = TEST) -> str:
    return call("run_command", command=command)


@pytest.fixture()
def k(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    kernel = studio(tmp_path, {"calc.py": CODE, "test_calc.py": TESTS})
    kernel.update_studio_config({"second_try": "on"})
    yield kernel
    kernel.close()


def model(k: StudioKernel, *answers) -> list[list[dict]]:
    """The model gives these answers one after the other. A function is called first, and its answer is given. Returns what it was sent."""
    left, sent = list(answers), []

    def stream(**kwargs):
        sent.append(kwargs["messages"])
        a = left.pop(0) if left else "Nothing more."
        a = a() if callable(a) else a
        if isinstance(a, dict):
            yield a
            return
        yield {"type": "content", "delta": a}
        yield {"type": "done", "completion_tokens": 8, "finish_reason": "stop"}

    k.adapter.stream_completion = stream
    return sent


def rules(k: StudioKernel, **change) -> None:
    k.update_guardrails_policy({**k.guardrails.get_policy(), **change}, headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")


def turn(k: StudioKernel, **how) -> tuple[list[tuple[str, dict]], dict]:
    how = {"auto_approve_writes": True, "auto_approve_commands": True, **how}
    events = list(k.run_coding_agent_turn("Repair add", **how))
    return events, events[-1][1]


def lines(k: StudioKernel) -> list[dict]:
    """What the person is told, but for the line about what a run changed."""
    return [n for n in k.get_state()["notice_buttons"] if "/agent/changes/" not in n["call"]]


def calc(k: StudioKernel) -> str:
    return (k.workspace_root / "calc.py").read_text()


def commands(events) -> list[str]:
    return [d["arguments"]["command"] for e, d in events if e == "tool_call" and d["tool"] == "run_command"]


FIRST = [edit(MINUS, WRONG), run(), "I think it is right."]


@pytest.mark.parametrize("mode", ["kv_os", "legacy"])
def test_the_second_is_better(k, mode: str) -> None:
    sent = model(k, *FIRST, edit(MINUS, RIGHT), run(), "Now it adds.")
    events, done = turn(k, context_mode=mode)
    assert calc(k) == CODE.replace(MINUS, RIGHT)
    line = "The first try left 2 tests failing, the second none. The second was taken."
    assert done["final_text"] == f"Now it adds.\n\n{line}" and done["second_try"]["line"] == line and done["second_try"]["kept"] == "second"
    assert done["ok"] and done["rounds"] == 6 and [r["round"] for r in done["round_receipts"]] == [1, 2, 3, 4, 5, 6] and done["unverified_edits"] == []
    assert commands(events) == [TEST, TEST]  # it had run the tests last itself: they do not run a third time
    assert k.threads[done["thread_id"]]["turns"][-1]["receipt"]["second_try"]["second"] == {"passed": 3, "failed": 0}
    # What the model gets: the question alone, the failed edit and the output as calls and answers of tools, KVDeck's own words.
    again = sent[3]
    words = [str(m["content"]) for m in again if m["role"] == "user" and not str(m["content"]).startswith("[TOOL_RESULT")]
    assert any("Repair add" in w for w in words) and any(st.AGAIN in w for w in words)
    assert not any("assert add(2, 3)" in w or "a * b" in w for w in words)
    tools = [m["content"] for m in again if m["role"] == "tool" or m["content"].startswith("[TOOL_RESULT run_command]")]
    assert any("E       assert 6 == 5" in t for t in tools) and "a * b" in json.dumps([m for m in again if m["role"] == "assistant"])
    assert lines(k) == [] and st.Note.path(k).stat().st_size == 0


def test_the_agent_did_not_test_the_second_itself(k) -> None:
    model(k, *FIRST, edit(MINUS, RIGHT), "Done.")
    events, done = turn(k)
    assert done["second_try"]["kept"] == "second" and commands(events) == [TEST, TEST]
    assert [t["tool"] for t in done["tool_events"]] == ["edit_file", "run_command", "edit_file", "run_command"]


@pytest.mark.parametrize("second, why", [
    (edit(MINUS, "return a // b"), "the second 2 tests failing, the same ones"),
    (edit("return 2 * x", "return 3 * x"), "the second 2 tests failing, but not only the same ones"),
    (call("write_file", path="test_calc.py", content="def test_nothing():\n    pass\n"), "fewer tests ran"),
    ("I do not know.", "changed nothing"),
])
def test_the_first_stays(k, second: str, why: str) -> None:
    model(k, *FIRST, second, "Done.")
    _, done = turn(k)
    assert calc(k) == CODE.replace(MINUS, WRONG) and (k.workspace_root / "test_calc.py").read_text() == TESTS
    assert done["second_try"]["kept"] == "first" and why in done["second_try"]["line"]
    assert done["final_text"].startswith("I think it is right.") and done["ok"] and done["unverified_edits"] == ["calc.py"]


def test_new_files_come_and_go_with_their_try(k) -> None:
    new = lambda name, text: call("write_file", path=name, content=text)  # noqa: E731
    seen = []

    def second() -> str:
        seen.append((k.workspace_root / "one.py").exists())
        return new("two.py", "x = 2\n")

    model(k, new("one.py", "x = 1\n") + edit(MINUS, WRONG), run(), "Done.", second, edit(MINUS, RIGHT + "0"), "Done.")
    turn(k)
    assert seen == [False] and (k.workspace_root / "one.py").exists() and not (k.workspace_root / "two.py").exists()


# --- nothing changes ---


@pytest.mark.parametrize("answers", [
    [edit(MINUS, WRONG), "Done."],  # no test
    [edit(MINUS, RIGHT), run(), "Done."],  # they pass
    [run(), "They fail."],  # no edit
    [run(), edit("return 2 * x", "return x * 2"), run(), "Done."],  # they failed before in the same way
    [edit(MINUS, WRONG), run("pip-pytest --no-such-program"), "Done."],  # no test ran
])
def test_nothing_to_do(k, answers) -> None:
    sent = model(k, *answers)
    events, done = turn(k)
    assert len(sent) == len(answers) and "second_try" not in done and done["final_text"] == answers[-1]
    assert len(commands(events)) == sum("run_command" in a for a in answers)


def test_off_by_default(k) -> None:
    assert RuntimeConfigStore(k.state_dir / "other.json").get("second_try") == "off"
    k.update_studio_config({"second_try": "off"})
    sent = model(k, *FIRST)
    _, done = turn(k)
    assert len(sent) == 3 and "second_try" not in done and done["final_text"] == FIRST[-1]


def test_an_edit_after_the_last_test_is_tested_first(k) -> None:
    sent = model(k, edit(MINUS, WRONG), run(), edit(WRONG, RIGHT), "Done.")
    events, done = turn(k)
    assert len(sent) == 4 and commands(events) == [TEST, TEST] and done["final_text"] == "Done." and calc(k) == CODE.replace(MINUS, RIGHT)


def test_another_failure_than_before_counts(k) -> None:
    model(k, run(), *FIRST, edit(MINUS, RIGHT), "Done.")
    _, done = turn(k)
    assert done["second_try"]["kept"] == "second"


def test_never_a_third(k) -> None:
    sent = model(k, *FIRST, edit(MINUS, "return b"), run(), "Done.", edit(MINUS, RIGHT))
    turn(k)
    assert len(sent) == 6


# --- files that somebody else changed ---


def by_hand(k: StudioKernel, answer: str, text: str, name: str = "calc.py"):
    def does() -> str:
        (k.workspace_root / name).write_text(text)
        return answer
    return does


def test_changed_before_the_second_try(k) -> None:
    mine = "# mine\n" + CODE
    sent = model(k, *FIRST[:2], by_hand(k, "Done.", mine))
    _, done = turn(k)
    assert calc(k) == mine and len(sent) == 3 and done["ok"]
    assert done["final_text"] == "Done.\n\nThe last test run failed. No second try: calc.py changed after the agent's edit."


def test_changed_between_two_edits_of_the_agent(k) -> None:
    mine = "# mine\n" + CODE.replace(MINUS, WRONG)
    sent = model(k, edit(MINUS, WRONG), by_hand(k, edit("2 * x", "x * 2"), mine), run(), "Done.")
    _, done = turn(k)
    assert calc(k).startswith("# mine\n") and len(sent) == 4 and "calc.py changed" in done["second_try"]["line"]


def test_changed_while_the_files_are_exchanged(k, monkeypatch) -> None:
    """After the first look at all files, before they are written."""
    model(k, *FIRST)
    real = k.exchange_files

    def late(*a, **kw):
        (k.workspace_root / "calc.py").write_text("mine")
        return real(*a, **kw)

    monkeypatch.setattr(k, "exchange_files", late)
    _, done = turn(k)
    assert calc(k) == "mine" and "No second try: calc.py changed" in done["final_text"]


@pytest.mark.parametrize("when", ["before its edit", "after its edit"])
def test_changed_during_the_second_try(k, when: str) -> None:
    mine = "# mine\n" + CODE
    after = [by_hand(k, edit(MINUS, "return b"), mine), "Done."] if when == "before its edit" else [edit(MINUS, "return b"), by_hand(k, "Done.", mine)]
    (k.workspace_root / "other.py").write_text("x = 1\n")
    model(k, *FIRST, edit("x = 1", "x = 2", "other.py"), *after)
    _, done = turn(k)
    assert calc(k).startswith("# mine\n") and (k.workspace_root / "other.py").read_text() == "x = 2\n"  # all as it stands, not a part of it back
    assert done["second_try"]["kept"] == "neither" and "Undo" not in done["final_text"] and lines(k) == []
    assert "calc.py changed meanwhile, so KVDeck set nothing back: calc.py as changed, the others as the second try left them." in done["final_text"]
    said = [k.undo_event() for _ in range(4)]
    assert calc(k) == mine  # only the agent's edit in it, never their text
    assert any("calc.py was changed after this step" in r.get("error", "") for r in said) is (when == "after its edit") and (k.workspace_root / "other.py").read_text() == "x = 1\n"


def test_a_file_that_may_not_be_written_any_more(k) -> None:
    forbid = lambda: rules(k, rules=[*k.guardrails.get_policy()["rules"], {"pattern": "calc.py", "mode": "deny"}]) or "Done."  # noqa: E731
    before = k.guardrails.get_policy()["rules"]
    model(k, *FIRST, edit(MINUS, "return b"), forbid)
    _, done = turn(k)
    assert "could not be brought back" in done["final_text"] and "calc.py" in done["second_try"]["line"] and "Undo" not in done["final_text"]
    assert not st.bring_back(k)["ok"] and calc(k) == CODE.replace(MINUS, "return b")
    rules(k, rules=before)
    assert st.bring_back(k)["ok"] and calc(k) == CODE.replace(MINUS, WRONG) and lines(k) == []


def test_a_file_the_agent_did_not_touch_is_no_hindrance(k) -> None:
    model(k, *FIRST[:2], by_hand(k, "Done.", "mine", "notes.txt"), edit(MINUS, RIGHT), "Done.")
    _, done = turn(k)
    assert done["second_try"]["kept"] == "second" and (k.workspace_root / "notes.txt").read_text() == "mine"


def test_all_files_or_none(k, monkeypatch) -> None:
    root = k.workspace_root
    (root / "b.py").write_text("b1")
    real = k._put_file

    def full(place, data, *more):
        if place.name == "b.py" and data == b"b2":
            raise OSError("disk full")
        real(place, data, *more)

    monkeypatch.setattr(k, "_put_file", full)
    with pytest.raises(OSError):
        k.exchange_files({"calc.py": b"new", "b.py": b"b2"}, {"calc.py": CODE.encode(), "b.py": b"b1"}, "x")
    assert calc(k) == CODE and (root / "b.py").read_text() == "b1"
    with pytest.raises(RevisionConflictError):
        k.exchange_files({"calc.py": b"new", "b.py": b"b3"}, {"calc.py": CODE.encode(), "b.py": b"other"}, "x")
    assert calc(k) == CODE


@pytest.mark.parametrize("second, kept", [(RIGHT, "second"), ("return b", "first")])
def test_undo_knows_only_the_try_that_stayed(k, second: str, kept: str) -> None:
    (k.workspace_root / "other.py").write_text("x = 1\n")
    k.write_file("other.py", "x = 2\n")
    model(k, *FIRST, edit(MINUS, second), lambda: k.write_file("other.py", "x = 3\n") and "Done.")
    assert turn(k)[1]["second_try"]["kept"] == kept
    seen = []
    while k.undo_event()["ok"]:
        seen.append((calc(k), (k.workspace_root / "other.py").read_text()))
    there = CODE.replace(MINUS, RIGHT if kept == "second" else WRONG)
    assert list(dict.fromkeys(seen)) == [(there, "x = 2\n"), (CODE, "x = 2\n"), (CODE, "x = 1\n")]


# --- commands ---


@pytest.mark.parametrize("before, why", [
    ([run("echo x >> notes.txt")], "notes.txt changed while a command ran"),
    ([run("git commit --allow-empty -m x")], "had git in it"),
    ([call("mem.search", query="x")], "mem.search"),
])
def test_what_cannot_be_taken_back(k, before, why: str) -> None:
    (k.workspace_root / "notes.txt").write_text("a\n")
    sent = model(k, *before, *FIRST)
    _, done = turn(k)
    assert len(sent) == 4 and why in done["second_try"]["line"] and calc(k) == CODE.replace(MINUS, WRONG)


def test_files_of_the_test_itself(k) -> None:
    """A new one stays and is no hindrance. One that was there and changes is."""
    (k.workspace_root / "conftest.py").write_text("def pytest_sessionfinish():\n    open('report.txt', 'a').write('ran')\n")
    model(k, *FIRST, edit(MINUS, RIGHT), "Done.")
    _, done = turn(k)
    assert done["second_try"]["kept"] == "second" and "report.txt changed while a command ran." in done["final_text"]
    (k.workspace_root / "calc.py").write_text(CODE)
    model(k, *FIRST)
    _, done = turn(k)
    assert "No second try: report.txt changed while a command ran" in done["final_text"]


@pytest.mark.parametrize("tests_itself", [True, False])
def test_only_commands_that_ran_and_each_is_asked_for(k, monkeypatch, tests_itself: bool) -> None:
    """A yes is for one run. That to the test command also covers the one run that KVDeck makes to compare."""
    k.update_studio_config({"agent_commands": "ask"})
    asked, out = [], k.workspace_root.parent / "outside.txt"
    monkeypatch.setattr(k, "request_tool_approval_blocking", lambda tool, a, **kw: asked.append(a.get("command")) or True)
    send = f"echo sent >> {out}"
    sent = model(k, run(send), *FIRST, run("touch made.txt"), run(send), edit(MINUS, RIGHT), *([run()] if tests_itself else []), "Done.")
    events, done = turn(k, auto_approve_commands=False, interactive_approvals=True)
    assert done["second_try"]["kept"] == "second" and not (k.workspace_root / "made.txt").exists()
    assert asked == [send, TEST, send, *([TEST] if tests_itself else [])] and out.read_text().count("sent") == 2 and commands(events).count(TEST) == 2
    assert "only these commands can run" in str(sent[5])


def test_no_yes_left_for_a_test_before_the_second_try(k, monkeypatch) -> None:
    k.update_studio_config({"agent_commands": "ask"})
    monkeypatch.setattr(k, "request_tool_approval_blocking", lambda *a, **kw: True)
    model(k, *FIRST[:2], edit(WRONG, RIGHT), "Done.")
    events, done = turn(k, auto_approve_commands=False, interactive_approvals=True)
    assert commands(events) == [TEST] and "your yes to the test covers only one more run" in done["final_text"] and calc(k) == CODE.replace(MINUS, RIGHT)


def test_also_with_all_commands_allowed_only_those_that_ran(k) -> None:
    model(k, *FIRST, run("touch made.txt"), "Done.")
    turn(k)
    assert not (k.workspace_root / "made.txt").exists()


@pytest.mark.parametrize("whole", [False, True])
def test_an_edit_that_needed_a_yes(k, monkeypatch, whole: bool) -> None:
    rules = k.guardrails.get_policy()
    k.guardrails.update_policy({**rules, "default_file_mode": "ro"}, {"Host": "127.0.0.1", "X-Studio-Human-Token": k.guardrails.human_token})
    monkeypatch.setattr(k, "request_tool_approval_blocking", lambda *a, **kw: True)
    sent = model(k, edit(MINUS, WRONG, str(k.workspace_root / "calc.py") if whole else "calc.py"), run(), "Done.")
    _, done = turn(k, auto_approve_writes=False, interactive_approvals=True)
    assert "an edit needed your yes" in done["final_text"] and len(sent) == 3


def test_no_edit_is_asked_for_in_the_second_try(k, monkeypatch) -> None:
    asked, root, place = [], k.workspace_root, "tests/calc.py"  # under tests/ no yes is needed
    monkeypatch.setattr(k, "request_tool_approval_blocking", lambda tool, a, **kw: asked.append(a) or True)
    (root / "tests").mkdir()
    for name in ("calc.py", "test_calc.py"):
        (root / name).rename(root / "tests" / name)
    model(k, edit(MINUS, WRONG, place), run(), "Done.", call("write_file", path="migrations/2.py", content="x = 1\n"), edit(MINUS, RIGHT, place), "Done.")
    _, done = turn(k, auto_approve_writes=False, interactive_approvals=True)
    assert done["second_try"]["kept"] == "second" and asked == [] and not (root / "migrations").exists()


def test_a_rule_that_forbids_commands_meanwhile_counts(k, monkeypatch) -> None:
    monkeypatch.setattr(k, "request_tool_approval_blocking", lambda *a, **kw: True)
    tier = k.guardrails.get_webmcp_tier

    def forbid() -> str:
        monkeypatch.setattr(k.guardrails, "get_webmcp_tier", lambda name: "deny" if name == "term.run_command" else tier(name))
        return edit(MINUS, RIGHT)

    model(k, *FIRST, forbid, "Done.")
    _, done = turn(k, auto_approve_commands=False, interactive_approvals=True)
    assert "could not be read" in done["second_try"]["line"] and calc(k) == CODE.replace(MINUS, WRONG)


def test_hidden_meanwhile(k) -> None:
    real, hidden = k.is_path_visible_in_view, []
    k.is_path_visible_in_view = lambda rel, *a, **kw: rel not in hidden and real(rel, *a, **kw)
    sent = model(k, *FIRST[:2], lambda: hidden.append("calc.py") or "Done.")
    _, done = turn(k)
    assert len(sent) == 3 and "hidden from the agent" in done["second_try"]["line"]


@pytest.mark.parametrize("how", ["locked", "cut", "tagged", "nothing"])
def test_printed_text_that_was_hidden_meanwhile(k, how: str) -> None:
    """Then nothing of the first try is shown to the second."""
    secret, story = "THE BUTLER DID IT, SAID ANNA", k.workspace_root / "story.md"
    story.write_text(f"The river is wide.\n{secret}\nThe end.\n" + "More lines here.\n" * 20)
    (k.workspace_root / "test_calc.py").write_text(TESTS + "\n\ndef test_story():\n    text = open('story.md').read()\n    assert add(1, 1) == 2, text\n")

    def hide() -> str:
        if how == "locked":
            rules(k, locked_paths=["story.md"])
        elif how == "tagged":
            story.write_text(f"---\ntags: [secret]\n---\n{story.read_text()}")
        elif how == "cut":
            at = story.read_text().index(secret)
            assert k.cut_from_editor("story.md", at, at + len(secret), secret)["ok"]
        return "Done."

    sent = model(k, edit(MINUS, WRONG), run(), hide, edit(MINUS, RIGHT), "Done.")
    _, done = turn(k)
    assert done["second_try"]["kept"] == "second" and len(sent) == 5
    assert (secret in str(sent[3])) is (how == "nothing") and (st.AFRESH in str(sent[3])) is (how != "nothing")


def test_a_hidden_file_that_the_test_changes(k) -> None:
    (k.workspace_root / "count.txt").write_text("1")
    (k.workspace_root / "conftest.py").write_text("def pytest_sessionfinish():\n    open('count.txt', 'a').write('1')\n")
    rules(k, locked_paths=["count.txt"])
    model(k, *FIRST)
    _, done = turn(k)
    assert "a hidden file changed while a command ran" in done["final_text"] and "count.txt" not in done["final_text"]


def test_folders_of_the_first_try_go_with_it(k) -> None:
    seen = []
    new = call("write_file", path="pkg/in/one.py", content="x = 1\n")
    model(k, new + edit(MINUS, WRONG), run(), "Done.", lambda: seen.append((k.workspace_root / "pkg").exists()) or edit(MINUS, "return b"), "Done.")
    turn(k)
    assert seen == [False] and (k.workspace_root / "pkg/in/one.py").exists()


def test_a_command_that_only_shows_an_old_result_is_no_test(k) -> None:
    log = k.workspace_root.parent / "pytest.log"
    sent = model(k, edit(MINUS, WRONG), run(f"{TEST} > {log} 2>&1"), run(f"tail -5 {log}"), "Done.")
    assert "second_try" not in turn(k)[1] and len(sent) == 4
    assert st.is_test("cd x && pytest -q | tail -5") and not st.is_test("grep x pytest.log | head")


def test_a_file_the_person_saves_during_a_test_is_not_blamed_on_it(k) -> None:
    root = k.workspace_root
    (root / "helper.py").write_text("h = 1\n")
    (root / "conftest.py").write_text("import os\ndef pytest_configure():\n    if os.path.exists('slow'):\n        open('helper.py', 'w').write('h = 2')\n")
    model(k, *FIRST, edit(MINUS, RIGHT), by_hand(k, "Done.", "", "slow"))
    assert turn(k)[1]["final_text"].endswith("helper.py changed while a command ran.")


# --- stop, errors, a crash ---


def test_stop_in_the_second_try(k) -> None:
    def stop() -> str:
        assert calc(k) == CODE.replace(MINUS, "return b")
        assert k.abort_coding_agent()["ok"]
        return "x"

    model(k, *FIRST, edit(MINUS, "return b"), stop)
    _, done = turn(k)
    assert calc(k) == CODE.replace(MINUS, WRONG) and done["aborted"] and not done["ok"]
    assert "was stopped. The first was kept." in done["final_text"] and done["final_text"].startswith(FIRST[-1])


def test_stop_does_not_wait_for_the_test(k) -> None:
    slow = k.workspace_root / "slow"
    (k.workspace_root / "conftest.py").write_text("import os, time\ndef pytest_configure():\n    time.sleep(40 if os.path.exists('slow') else 0)\n")

    def last() -> str:
        slow.write_text("")
        threading.Timer(1.5, k.abort_coding_agent).start()
        return "Done."

    model(k, *FIRST, edit(MINUS, RIGHT), last)
    t0 = time.perf_counter()
    _, done = turn(k)
    assert time.perf_counter() - t0 < 20 and done["aborted"] and calc(k) == CODE.replace(MINUS, WRONG)


def test_the_window_is_closed_in_the_second_try(k) -> None:
    model(k, *FIRST, edit(MINUS, "return b"), "Done.")
    events = k.run_coding_agent_turn("Repair add", auto_approve_writes=True, auto_approve_commands=True)
    for name, data in events:
        if name == "tool_result" and calc(k) == CODE.replace(MINUS, "return b"):
            break
    events.close()
    assert calc(k) == CODE.replace(MINUS, WRONG) and lines(k) == []


def boom() -> str:
    raise ValueError("the line is dead")


@pytest.mark.parametrize("answer", [boom, {"type": "error", "error": "the line is dead"}])
def test_an_error_in_the_second_try(k, answer) -> None:
    model(k, *FIRST, edit(MINUS, "return b"), answer)
    events, done = turn(k)
    assert calc(k) == CODE.replace(MINUS, WRONG) and done["ok"] and "the line is dead" in done["final_text"] and "error" not in [e for e, _ in events]


def test_the_limit_of_rounds_is_for_both(k) -> None:
    sent = model(k, *FIRST, edit(MINUS, RIGHT), run(), "Done.")
    _, done = turn(k, max_rounds=4)
    assert len(sent) == 4 and calc(k) == CODE.replace(MINUS, WRONG) and done["ok"] and done["max_rounds"] == 4
    (k.workspace_root / "calc.py").write_text(CODE)
    model(k, *FIRST)
    assert "limit of this run" in turn(k, max_rounds=3)[1]["final_text"]


def test_a_new_wish_ends_the_second_try(k) -> None:
    def amend() -> str:
        assert k.amend_coding_agent(None, "Better rename it")["ok"]
        return "x"

    sent = model(k, *FIRST, edit(MINUS, "return b"), amend, "Renamed.")
    _, done = turn(k)
    assert calc(k) == CODE.replace(MINUS, WRONG) and "You changed the request" in done["final_text"] and done["final_text"].endswith("Renamed.")
    assert "Better rename it" in str(sent[-1]) and len(sent) == 6


def test_a_queued_wish_waits(k) -> None:
    def queue() -> str:
        assert k.queue_followup_coding_agent(None, "Then rename it")["ok"]
        return edit(MINUS, RIGHT)

    sent = model(k, *FIRST, queue, "Done.", "Renamed.")
    _, done = turn(k)
    assert calc(k) == CODE.replace(MINUS, RIGHT) and "Then rename it" in str(sent[-1]) and done["final_text"].endswith("Renamed.")


def crash(k: StudioKernel, folder: Path, last: str) -> StudioKernel:
    """Another process ends itself in the middle of the second try. Studio as it starts after that."""
    k.close()
    here = Path(__file__)
    done = subprocess.run([sys.executable, "-c", f"""
import os, sys
sys.path[:0] = {[str(here.parent), str(here.parents[1])]!r}
from test_second_try import *
k = studio(Path({str(folder)!r}))
model(k, *FIRST, {last}, lambda: os._exit(9))
turn(k)
"""], capture_output=True, text=True, timeout=100)
    assert done.returncode == 9, done.stderr
    return studio(folder)


def test_after_a_crash_the_person_decides(k, tmp_path: Path) -> None:
    again = crash(k, tmp_path, "edit(MINUS, 'return b')")
    try:
        assert calc(again) == CODE.replace(MINUS, "return b")  # the start writes nothing
        (line,) = lines(again)
        assert "calc.py: as the second try left it" in line["text"] and line["button"] == "Bring back the first try"
        assert not again.get_state(actor="agent")["notice_buttons"]
        other = again.create_thread(title="Other")["id"]
        assert again.active_thread_id == other and lines(again) == []
        again.select_thread("thr_main")
        assert st.bring_back(again)["ok"] and calc(again) == CODE.replace(MINUS, WRONG) and lines(again) == []
        assert again.undo_event()["ok"] and calc(again) == CODE.replace(MINUS, "return b")
    finally:
        again.close()


@pytest.mark.parametrize("text", [CODE, "# mine\n"])  # taken back with git, or edited
def test_after_a_crash_nothing_goes_over_what_the_person_did(k, tmp_path: Path, text: str) -> None:
    crash(k, tmp_path, "edit(MINUS, 'return b')").close()
    (k.workspace_root / "calc.py").write_text(text)
    again = studio(tmp_path)
    try:
        assert "calc.py changed since" in lines(again)[0]["text"]
        no = st.bring_back(again)
        assert not no["ok"] and "calc.py changed since" in no["error"] and calc(again) == text and lines(again)
        model(again, *FIRST)
        if text == CODE:  # no new second try takes the place of the open notice
            assert "a notice about an earlier second try waits for you" in turn(again)[1]["final_text"] and lines(again)
        st.forget(again)
        assert lines(again) == []
    finally:
        again.close()


def test_the_two_buttons_need_the_person(k, tmp_path: Path) -> None:
    from kvlink.studio.server import create_server

    crash(k, tmp_path, "edit(MINUS, 'return b')").close()
    server = create_server(port=0, workspace=k.workspace_root, state_dir=k.state_dir, adapter_override=k.adapter, floor_path=tmp_path / "none.json")
    again = server.kernel
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def press(address: str, human: bool = True) -> int:
        head = {"Content-Type": "application/json", **({"X-Studio-Human-Token": again.guardrails.human_token} if human else {})}
        ask = urllib.request.Request(f"http://127.0.0.1:{server.server_address[1]}{address}", b"{}", head, method="PUT")
        try:
            return urllib.request.urlopen(ask, timeout=20).status
        except urllib.error.HTTPError as e:
            return e.code

    try:
        (line,) = lines(again)
        assert press(line["call"], human=False) == press(line["close"], human=False) == 403 and calc(again) == CODE.replace(MINUS, "return b")
        assert press(line["call"]) == 200 and calc(again) == CODE.replace(MINUS, WRONG) and press(line["call"]) == 409 and press(line["close"]) == 200
    finally:
        server.shutdown()
        server.server_close()
        again.close()


def test_half_a_line_in_the_note(k) -> None:
    note = st.Note.begin(k)
    note.add({"a.py": b"\xff1", "b.py": None}, {"a.py": ["x"], "b.py": ["y"]}, thread="t")
    note.add({}, {"a.py": ["z"]})
    st.os.write(note._fd, b'{"first": {"a.py')
    assert note.read() == {"first": {"a.py": b"\xff1", "b.py": None}, "now": {"a.py": ["z"], "b.py": ["y"]}, "thread": "t"}
    note.close()


@pytest.mark.parametrize("text", [
    b"\0" * 300, b'{"first": {"calc.py": "YWJ', b"[1, 2]\n", b"5\n", b'{"first": ["calc.py"], "now": {}}\n', b'{"first": {"calc.py": null}, "now": []}\n',
    b'{"first": {"calc.py": null}, "now": {"calc.py": null}}\n', b'{"first": {"calc.py": null}, "now": {"calc.py": [""]}, "thread": ["a"]}\n',
    b'{"first": {"a\\u0000b": null}, "now": {"a\\u0000b": [""]}, "thread": "x"}\n', b'{"version": 9, "files": {}}\n',
])
def test_a_damaged_note(k, text: bytes) -> None:
    """The page loads and says so, and the next second try is written as if it had not been there."""
    st.Note.path(k).write_bytes(text)
    (line,) = lines(k)
    assert "damaged" in line["text"] and line["call"].endswith("/forget") and "damaged" in st.bring_back(k)["error"]
    seen = []
    model(k, *FIRST, edit(MINUS, RIGHT), lambda: seen.append([json.loads(x)["thread"] for x in st.Note.path(k).read_text().splitlines()[:1]]) or "Done.")
    assert turn(k)[1]["second_try"]["kept"] == "second" and seen == [["thr_main"]] and lines(k) == []


def test_undo_leaves_out_every_older_step_on_a_file_that_the_person_changed(k) -> None:
    """Also those from before, which do not know what they wrote. If the file is as it was again, nothing is lost for Undo."""
    saved = "# saved in Studio\n" + CODE
    k.write_file("other.py", "x = 1\n")
    k.write_file("calc.py", saved)
    old = k.undo_stack[-1]["id"]
    k.commit_files([{"path": "calc.py", "content": saved + "# both\n"}, {"path": "third.py", "content": "y = 1\n"}])
    model(k, edit(MINUS, RIGHT), "Done.")
    turn(k)
    agents, mine = calc(k), "# an hour of my work\n" + CODE
    (k.workspace_root / "calc.py").write_text(mine)
    no = k.undo_event()
    assert no["error"] == "calc.py was changed after this step, so Undo leaves it and 1 more as they are. Press Undo again for the step before."
    assert not k.undo_event(old)["ok"] and calc(k) == mine
    assert k.undo_event()["ok"] and not (k.workspace_root / "other.py").exists()
    for _ in range(4):
        k.undo_event()
    assert calc(k) == mine and (k.workspace_root / "third.py").exists()
    (k.workspace_root / "calc.py").write_text(agents)
    assert [k.undo_event()["ok"] and calc(k) for _ in range(3)] == [saved + "# both\n", saved, CODE]


@pytest.mark.parametrize("breaks", ["ftruncate", "close"])
def test_cleaning_up_never_costs_the_answer(k, monkeypatch, breaks: str) -> None:
    def last() -> str:
        real = getattr(st.os, breaks)

        def broken(fd, *a):
            if breaks == "close":
                real(fd)
            raise OSError("no")

        monkeypatch.setattr(st, "os", type("Os", (), {**{n: staticmethod(getattr(st.os, n)) for n in ("write", "fsync", "open", "dup", "fdopen", "close", "ftruncate")}, breaks: staticmethod(broken)}))
        return "Done."

    model(k, *FIRST, edit(MINUS, RIGHT), last)
    _, done = turn(k)
    monkeypatch.undo()
    assert done["second_try"]["kept"] == "second" and done["final_text"].endswith("The second was taken.") and calc(k) == CODE.replace(MINUS, RIGHT)
    assert st.Note.claim(k) is not None  # the lock is free


def test_a_full_disk_when_it_begins(k, monkeypatch) -> None:
    monkeypatch.setattr(st.Note, "add", lambda *a, **kw: (_ for _ in ()).throw(OSError("the disk is full")))
    model(k, *FIRST)
    _, done = turn(k)
    assert done["ok"] and "No second try: the disk is full." in done["final_text"] and calc(k) == CODE.replace(MINUS, WRONG)


def test_a_try_in_another_conversation(k) -> None:
    held = st.Note.begin(k)
    model(k, *FIRST)
    assert "another conversation is in a second try" in turn(k)[1]["final_text"]
    held.close()


def test_a_second_window_leaves_a_running_try_alone(k, tmp_path: Path) -> None:
    if st.fcntl is None:
        pytest.skip("no file locks")

    def look() -> str:
        other = studio(tmp_path)
        assert lines(other) == []
        other.close()
        assert calc(k) == CODE.replace(MINUS, RIGHT)
        return "Done."

    model(k, *FIRST, edit(MINUS, RIGHT), look)
    assert turn(k)[1]["second_try"]["kept"] == "second"


# --- reading and weighing ---


def R(passed: int, *names: str, failed: int | None = None) -> st.Result:
    return st.Result(passed, len(names) if failed is None else failed, frozenset(names), frozenset(names))


@pytest.mark.parametrize("text, passed, failed, names", [
    ("F..\nFAILED t.py::a - assert 1 == 2\nFAILED t.py::b[x y]\n2 failed, 3 passed, 1 warning in 0.12s", 3, 2, {"t.py::a", "t.py::b[x y]"}),
    ("==== \x1b[31m1 failed\x1b[0m, 3 passed in 65.02s (0:01:05) ====", 3, 1, set()),
    ("ERROR t.py - ImportError: x\n!!!! Interrupted: 1 error during collection !!!!\n=== 1 error in 0.05s ===", 0, 1, {"t.py"}),
    ("FAIL: test_a (m.T.test_a)\n----\nTraceback\n\nRan 4 tests in 0.001s\n\nFAILED (failures=1, skipped=1)", 2, 1, {"test_a (m.T.test_a)"}),
    ("Ran 4 tests in 0.001s\n\nOK\n", 4, 0, set()),
    ("test a::b ... FAILED\ntest a::c ... ok\ntest result: FAILED. 1 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n"
     "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s", 3, 1, {"a::b"}),
    (" Tests  1 failed | 3 passed (4)\n", 3, 1, set()),
    ("Tests:       1 failed, 3 passed, 4 total\n", 3, 1, set()),
])
def test_reading_a_result(text: str, passed: int, failed: int, names: set) -> None:
    r = st.read_result(text)
    assert (r.passed, r.failed, r.names) == (passed, failed, names)


@pytest.mark.parametrize("text", ["", "bash: pytest: command not found", "no tests ran in 0.01s", "Successfully installed pytest-9.1", "[ERROR] it took 3 in 2s"])
def test_no_result(text: str) -> None:
    assert st.read_result(text) is None


@pytest.mark.parametrize("before, one, two, second", [
    (None, R(3, "a"), R(4), True),
    (None, R(3, "a"), R(3), False),  # one test less
    (None, R(3, "a"), None, False),
    (None, R(3, "a", "b"), R(4, "b"), True),
    (None, R(1, "a", "b", "c"), R(3, "d"), False),  # three mended, one broken
    (None, R(3, "a", "b"), R(4, failed=1), False),  # nobody knows which
    (None, R(0, "t.py"), R(5, "t.py::a", "t.py::b"), True),  # it could not even be loaded
    (None, R(5, "t.py::a", "t.py::b"), R(6, "t.py"), False),
    (R(3, "a", "b"), R(3, "a", "c"), R(3, "a", "b"), True),  # b failed before, c did not
    (R(3, "a", "b"), R(3, "a", "b"), R(4, "c"), False),  # two mended, one broken that passed before
    (R(3, "a", "b"), R(3, "a", "b"), R(4, "b"), True),
    (R(3, "a", "b"), R(4, "a"), R(4, "b"), False),  # equal
])
def test_which_is_better(before, one, two, second: bool) -> None:
    assert st.better(before, one, two)[0] is second


def test_all_pass_but_the_command_failed() -> None:
    assert st.better(None, R(3, "a"), R(4), ended_well=False)[0] is False


def test_shortened_output() -> None:
    long = "\n".join(f"    line {i}" for i in range(300))
    part = lambda n, e: f"____ {n} ____\n\n{long}\n>       assert x\nE       {e}\n\nt.py:9: AssertionError"  # noqa: E731
    text = "\n".join([part("test_a", "one"), part("test_b", "one"), *(part(f"test_{i}", f"e{i}") for i in range(9))])
    text += "\n==== short test summary info ====\nFAILED t.py::test_a - one\n11 failed, 2 passed in 1.00s\n"
    out = st.shorten(text)
    assert len(out) < 10_500 and "E       one" in out and "- test_b" in out and "- test_8" in out and "11 failed, 2 passed" in out and "line 3\n" not in out
    assert "the end" in st.shorten("x" * 90_000 + "the end")


# --- the setting ---


def test_both_pages_show_the_setting(tmp_path: Path) -> None:
    store = RuntimeConfigStore(tmp_path / "c.json")
    with pytest.raises(ValueError):
        store.update({"second_try": "perhaps"})
    (tmp_path / "snap.json").write_text(json.dumps(store.snapshot()))
    root = Path(__file__).resolve().parents[1]
    script = """
      import { readFileSync } from "node:fs";
      const config = JSON.parse(readFileSync(process.argv[2]));
      const { renderKeystoneAndComposePanelHtml } = await import(process.argv[1]);
      const of = (key) => config.schema.find((f) => f.key === key);
      console.log(renderKeystoneAndComposePanelHtml(config.values, {}, of("compose_mode"), of("second_reader"), of("second_try")));
    """
    node = [shutil.which("node") or "node", "--input-type=module", "-e", script, (root / "studio/config_reflection_ui.js").as_uri()]
    out = subprocess.run([*node, str(tmp_path / "snap.json")], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert "Second try when tests fail" in out.stdout and 'id="cfg-field-second_try"' in out.stdout
    assert 'renderChoiceRow(host.querySelector("#set-second-try-row"), "second_try")' in (root / "studio_v2/modules/settings_modal.js").read_text()
    assert '"second_reader", "second_try"].map(' in (root / "studio/config_reflection_ui.js").read_text()


def test_both_pages_show_the_notice_and_its_buttons() -> None:
    root = Path(__file__).resolve().parents[1]
    old = (root / "studio/shell.js").read_text()
    old = old[old.index("function renderNoticeBar("):old.index("function renderShell(")]
    script = """
      const made = (id) => ({ id, dataset: {}, kids: [], style: {}, listeners: {}, setAttribute() {}, contains: () => false, append(...k) { this.kids.push(...k); },
        prepend(k) { this.kids.unshift(k); }, replaceChildren(...k) { this.kids = k; }, remove() { body.kids = body.kids.filter((x) => x !== this); }, get children() { return this.kids; } });
      const body = made("body"), said = [];
      const doc = { body, activeElement: null, createElement: () => made(""), getElementById: (id) => body.kids.find((x) => x.id === id) };
      const { createNotices } = await import(process.argv[1]);
      createNotices(doc).setStanding([], [{ text: "broken off", button: "Bring back", run: async () => said.push("back"), close: () => said.push("forget") }]);
      const [text, close, act] = body.kids[0].kids[0].kids;
      act.onclick(); close.onclick();
      const pressed = [];
      const bar = { dataset: {}, classList: { toggle: (_, off) => said.push(off) }, innerHTML: "", querySelectorAll: () => ["/back", "/forget"].map((call) => ({ dataset: { call }, addEventListener: (_, f) => pressed.push(f) })) };
      const show = new Function("$", "esc", "sdk", "showBreadcrumb", process.argv[2] + "; return renderNoticeBar;")(() => bar, String, { events: { call: async (a) => said.push(a) }, refreshState: async () => {} }, () => {});
      show({ text: "broken off", button: "Bring back", call: "/back", close: "/forget" });
      for (const f of pressed.splice(0)) await f();
      said.push(bar.innerHTML.includes("broken off") && bar.innerHTML.includes("Bring back"));
      show(undefined);
      console.log(JSON.stringify([text.textContent, ...said]));
    """
    node = [shutil.which("node") or "node", "--input-type=module", "-e", script, (root / "studio_v2/modules/notices.js").as_uri(), old]
    out = subprocess.run(node, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout) == ["broken off", "back", "forget", False, "/back", "/forget", True, True]


def test_a_comparison_of_two_agents_has_no_second_try(k) -> None:
    assert CodingAgentRunner(k).second_try is False


def test_nobody_said_no_where_nobody_was_asked(k) -> None:
    sent = model(k, *FIRST, call("write_file", path=".vscode/tasks.json", content="{}\n"), edit(MINUS, RIGHT), run(), "Now it adds.")
    turn(k, auto_approve_writes=False, interactive_approvals=True)
    assert not k.pending_approvals and "nobody can be asked now" in str(sent) and "The person said no" not in str(sent)

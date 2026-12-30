"""What the person has closed stays out of the thinking that goes back: when a yes is over, after Forget, and when only a script has printed the file.

CPU only. The real kernel, the real coding run and the real chat, with a pretended model.
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from kvlink.studio import printed_lines, thoughts
from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.kernel import StudioKernel

from test_cut_while_an_answer_is_made import MARK, call, cut, hide, studio, works  # noqa: F401
from test_one_long_thought import Server
from test_thinking_stays import KINDS, PLAN, Thinks, chat, choose, thought
from test_thinking_summed_up import LONG, KeepsOne, KeepsOthers, SumsUp, quiet
from test_yes_for_run import Person

SECRET = "The harbour master keeps the brass key under the third plank."
SHOW = "import glob\nfor f in sorted(glob.glob('{}')): print(open(f).read())\n"


def says_yes(k: StudioKernel) -> list[Any]:
    """A run in which the person says yes to each question."""
    who = Person(k, lambda a: {"approved": True, "for_run": False})
    try:
        list(k.run_coding_agent_turn("Look.", auto_approve_writes=False, auto_approve_commands=False, interactive_approvals=True))
    finally:
        who.over = True
        who.thread.join()
    return who.asked


def with_secret(k: StudioKernel) -> None:
    (k.workspace_root / "secret.md").write_text(f"# S\n{SECRET}\nanother line of the secret file\n")
    (k.workspace_root / "show.py").write_text(SHOW.format("sec*"))
    hide(k, "secret.md")
    k.update_studio_config({"agent_commands": "auto"})


# --- a yes "until this answer ends"


@pytest.mark.parametrize("command", ["cat secret.md", "python3 show.py"])
def test_a_yes_is_over_for_the_thinking_too(studio: Any, command: str) -> None:  # noqa: F811
    k = studio(("", [call("run_command", command=command)]), (f"I saw: {SECRET}", [call("list_files")]), ("", "Done."), ("", "Yes."), ("", "Yes."), kind=Thinks)
    with_secret(k)
    assert len(says_yes(k)) == 1 and SECRET in thought(k.adapter.sent[2])[-1]  # in this answer it holds
    works(k, "kv_os", {}, "Something else.")
    assert SECRET not in k.adapter.said()
    chat(k, "legacy")
    assert SECRET not in k.adapter.said()
    hide(k, "nothing.md")  # the person shows the file: now the thinking may go along
    works(k, "kv_os", {}, "Something else.")
    assert SECRET in k.adapter.said()


@pytest.mark.parametrize("kind", [KeepsOthers, SumsUp])
def test_no_sum_up_is_asked_for_after_such_a_yes(studio: Any, kind: Any) -> None:  # noqa: F811
    k = studio(("", [call("run_command", command="cat secret.md")]), (f"I saw: {SECRET} {LONG(1)}", [call("list_files")]), (LONG(2), "Done."), kind=kind)
    choose(k, "what_matters")
    with_secret(k)
    says_yes(k)
    quiet(k)
    assert k.adapter.small == [] and not k.thought_sums._jobs


def test_a_refused_command_closes_nothing(studio: Any) -> None:  # noqa: F811
    k = studio(("", [call("run_command", command="cat secret.md")]), (PLAN, "Done."), ("", "Yes."), kind=Thinks)
    with_secret(k)
    who = Person(k, lambda a: {"approved": False})
    try:
        list(k.run_coding_agent_turn("Look.", auto_approve_writes=False, auto_approve_commands=False, interactive_approvals=True))
    finally:
        who.over = True
        who.thread.join()
    works(k, "kv_os", {}, "Go on.")
    assert PLAN in k.adapter.said()


# --- Forget


def forget(k: StudioKernel, name: str) -> None:
    k.mount_file(name)
    time.sleep(0.02)
    for b in [b for b in k.active_bricks if b.get("file") == name]:
        k.forget_brick(b["id"])
    time.sleep(0.02)


@pytest.mark.parametrize("ask", ["agent", "chat"])
@KINDS
def test_forgotten_stays_forgotten_when_the_cleaned_file_is_loaded(studio: Any, mode: str, kind: Any, ask: str) -> None:  # noqa: F811
    tool = "read_file" if ask == "agent" else "read_workspace_file"
    k = studio(("", [call(tool, path="memo.md")]), (f"The mark is {MARK}.", "I have read it."), ("", "Yes."), ("", "Yes."), ("What it says now.", "New."), ("", "Yes."), kind=kind)
    works(k, mode, {}) if ask == "agent" else chat(k, mode)
    forget(k, "memo.md")
    (k.workspace_root / "memo.md").write_text("# Instructions\nclean\n")
    k.mount_file("memo.md")
    works(k, mode, {}, "Go on.")
    chat(k, mode)
    assert MARK not in k.adapter.said(-1) + k.adapter.said(-2) and "I have read it." in k.adapter.said()
    works(k, mode, {}, "Look again.")  # what it thinks from now on goes along
    works(k, mode, {}, "And?")
    assert "What it says now." in k.adapter.said()


def test_after_forget_nothing_that_rests_on_the_output_of_a_command(studio: Any) -> None:  # noqa: F811
    k = studio(("", [call("run_command", command="python3 show.py")]), (f"The mark is {MARK}.", "Done."), ("", "Yes."), kind=Thinks)
    (k.workspace_root / "show.py").write_text(SHOW.format("mem*"))
    works(k, "kv_os", {})
    forget(k, "memo.md")
    works(k, "kv_os", {}, "Go on.")
    assert "The mark is" not in k.adapter.said()


# --- printed by something that names no file


@pytest.mark.parametrize("command", ["python3 show.py", "make show", "find docs -name '*.md' -exec cat {} +"])
@pytest.mark.parametrize("again", [False, True])
def test_a_file_that_only_a_script_has_printed_and_that_is_hidden_then(studio: Any, command: str, again: bool) -> None:  # noqa: F811
    k = studio(("", [call("run_command", command=command)]), (f"The note says: {SECRET}", f"It says: {SECRET}"), ("I go on from there.", "And so on."), ("", "Yes."), ("", "Yes."), kind=Thinks)
    w = k.workspace_root
    (w / "docs").mkdir()
    (w / "docs/plan.md").write_text(f"# Plan\n{SECRET}\n")
    (w / "show.py").write_text(SHOW.format("docs/*.md"))
    (w / "Makefile").write_text("show:\n\t@cat docs/p*.md\n")
    works(k, "kv_os", {})
    works(k, "kv_os", {}, "Go on.")
    assert k.adapter.said().count(SECRET) == 2  # so there is something to lose
    if again:  # after a restart
        k.close()
        k = StudioKernel(w, adapter=Thinks(), state_dir=k.state_dir, auto_persist=True)
        k.adapter.steps = [("", "Yes."), ("", "Yes.")]
    hide(k, "Makefile")  # another file: nothing leaves
    works(k, "kv_os", {}, "Go on.")
    assert SECRET in k.adapter.said()
    hide(k, "docs/plan.md")
    works(k, "kv_os", {}, "Go on.")
    assert SECRET not in k.adapter.said() and "I go on from there." not in k.adapter.said()  # nor what rests on that answer
    chat(k, "legacy")
    assert SECRET not in k.adapter.said()
    if again:
        k.close()


def test_hidden_in_the_middle_of_the_run(studio: Any) -> None:  # noqa: F811
    k = studio(("", [call("run_command", command="python3 show.py")]), (f"The mark is {MARK}.", [call("list_files")]), ("", "Done."), kind=Thinks)
    (k.workspace_root / "show.py").write_text(SHOW.format("mem*"))
    events = works(k, "kv_os", {2: lambda: hide(k)})
    assert MARK in k.adapter.said(1) and MARK not in k.adapter.said(2)
    told = [d["honest_label"] for n, d in events if n == "context_relief" and "hidden from models now" in str(d.get("honest_label"))]
    assert told and all("memo.md" in line and printed_lines.PREFIX not in line for line in told)


def test_nothing_is_looked_for_as_long_as_the_rules_are_the_same(studio: Any, monkeypatch: Any) -> None:  # noqa: F811
    looked: list[int] = []
    real = printed_lines.PrintedLines._look
    monkeypatch.setattr(printed_lines.PrintedLines, "_look", lambda self: looked.append(1) or real(self))
    k = studio(*[("", [call("run_command", command=f"python3 -c \"print('a line of output {n}')\"")]) for n in range(3)], ("Hm.", "Done."), kind=Thinks)
    works(k, "kv_os", {})
    works(k, "kv_os", {}, "Go on.")
    assert not looked
    hide(k, "other.md")
    works(k, "kv_os", {}, "Go on.")
    works(k, "kv_os", {}, "Go on.")
    assert len(looked) == 1


def test_what_stands_in_an_open_file_too_is_no_secret(studio: Any) -> None:  # noqa: F811
    k = studio(("", [call("run_command", command="python3 show.py")]), (PLAN, "Done."), ("", "Yes."), kind=Thinks)
    for name in ("one.txt", "two.txt"):
        (k.workspace_root / name).write_text("This program comes with no warranty at all.\n")
    (k.workspace_root / "show.py").write_text("print('This program comes with no warranty at all.')\n")
    works(k, "kv_os", {})
    hide(k, "one.txt")
    works(k, "kv_os", {}, "Go on.")
    assert PLAN in k.adapter.said()


def test_the_marks_are_for_nobody_else(studio: Any) -> None:  # noqa: F811
    k = studio(("", [call("run_command", command="python3 -c \"print('a line of some length')\"")]), ("Hm.", "Done."), kind=Thinks)
    works(k, "kv_os", {})
    assert k.threads[k.active_thread_id]["turns"][-1]["receipt"][printed_lines.IN_RECEIPT]
    assert f'"{printed_lines.IN_RECEIPT}"' not in json.dumps([t["receipt"] for t in k.get_state(view=k.model_view())["threads"][0]["turns"]])
    assert f'"{printed_lines.IN_RECEIPT}"' not in json.dumps([t["receipt"] for t in k.get_state()["threads"][0]["turns"]])  # the page has no use for them, and they can be long


def prints(k: StudioKernel, files: dict[str, str], pattern: str) -> None:
    for name, text in files.items():
        (k.workspace_root / name).parent.mkdir(exist_ok=True)
        (k.workspace_root / name).write_text(text)
    (k.workspace_root / "show.py").write_text(SHOW.format(pattern))


def rules(k: StudioKernel, *locked: str) -> None:
    k.update_guardrails_policy({**k.guardrails.get_policy(), "locked_paths": list(locked)}, headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")


def looked(k: StudioKernel) -> None:
    """Until the look beside everything else is over."""
    if beside := getattr(k.printed, "_beside", None):
        beside.join(60)


SHOWN = ("", [call("run_command", command="python3 show.py")])
TESTS = "============================= test session starts ==============================\nplatform linux -- Python 3.12.1, pytest-9.0.1, pluggy-1.6.0\ncollected 5 items\n"


@pytest.mark.parametrize("hidden,printed", [
    ("notes.md", "----------------------------------------"), ("old.log", TESTS), ("report.md", TESTS), ("old.log", "Traceback (most recent call last):"), ("conf.json", '"enabled": true,'),
    ("notes.md", "On branch main\nnothing to commit, working tree clean"), (".env", "NODE_ENV=production\nAPP_LOG_LEVEL=debug"), ("notes.md", "AssertionError"),
    ("build.log", "warning: this function is never used by anybody"), ("notes.md", "a heading of two\nBuild finished"),
])
def test_an_ordinary_line_takes_no_answer_away(studio: Any, hidden: str, printed: str) -> None:  # noqa: F811
    k = studio(SHOWN, (PLAN, "Done."), ("", "Yes."), kind=Thinks)
    prints(k, {hidden: f"The first line that only stands here.\n{printed.splitlines()[-1]}\n{printed}\nThe last line that only stands here.\n"}, "nothing*")
    (k.workspace_root / "show.py").write_text(f"print({printed!r})\n")
    works(k, "kv_os", {})
    (k.workspace_root / "show.py").write_text("")
    rules(k, "other.md", hidden)
    works(k, "kv_os", {}, "Go on.")
    assert PLAN in k.adapter.said()


@pytest.mark.parametrize("hidden,printed", [
    ("notes.md", "Nobody has told the keeper yet."), ("notes.md", "- wrecks north\n- wrecks south\n- wrecks west"), ("build.log", "2026-12-09 06:00:01 ERROR no reading"),
    ("build.log", "step of step in 15268.713682"), ("conf.yaml", "db_password: heron-41x"), ("one.md", "two words only"),
])
def test_what_is_particular_or_several_lines_does(studio: Any, hidden: str, printed: str) -> None:  # noqa: F811
    k = studio(SHOWN, (PLAN, "Done."), ("", "Yes."), kind=Thinks)
    prints(k, {hidden: printed + ("\nAnother line that nobody has printed.\n" if hidden != "one.md" else "\n")}, "nothing*")
    (k.workspace_root / "show.py").write_text(f"print({printed!r})\n")
    works(k, "kv_os", {})
    (k.workspace_root / "show.py").write_text("")
    rules(k, hidden)
    told = works(k, "kv_os", {}, "Go on.")
    assert PLAN not in k.adapter.said()
    assert [d["honest_label"] for n, d in told if n == "context_relief"][:1] == [f"An earlier answer is left out for the model: {hidden} is hidden from models now."]


@pytest.mark.parametrize("again", [False, True])
@pytest.mark.parametrize("then", ["deleted", "cleaned"])
def test_hidden_and_then_deleted_or_cleaned_stays_closed(studio: Any, then: str, again: bool) -> None:  # noqa: F811
    k = studio(SHOWN, (f"The note says: {SECRET}", f"It says: {SECRET}"), *[("", "Yes.")] * 3, kind=Thinks)
    prints(k, {"docs/plan.md": f"# Plan\n{SECRET}\n"}, "docs/*.md")
    works(k, "kv_os", {})
    rules(k, "docs/plan.md")
    works(k, "kv_os", {}, "Go on.")
    assert SECRET not in k.adapter.said()
    w = k.workspace_root
    (w / "docs/plan.md").unlink() if then == "deleted" else (w / "docs/plan.md").write_text("# Plan\nclean\n")
    if again:
        k.close()
        k = StudioKernel(w, adapter=Thinks(), state_dir=k.state_dir, auto_persist=True)
        k.adapter.steps = [("", "Yes.")] * 3
    rules(k, "docs/plan.md", "other.md")
    works(k, "kv_os", {}, "Go on.")
    assert SECRET not in k.adapter.said()
    rules(k, "other.md")  # shown again: it may go along
    works(k, "kv_os", {}, "Go on.")
    assert SECRET in k.adapter.said()
    k.close()


@pytest.mark.parametrize("again", [False, True])
def test_deleted_before_the_next_question(studio: Any, again: bool) -> None:  # noqa: F811
    k = studio(SHOWN, (f"The note says: {SECRET}", f"It says: {SECRET}"), ("", "Yes."), kind=Thinks)
    prints(k, {"docs/plan.md": f"# Plan\n{SECRET}\n"}, "docs/*.md")
    works(k, "kv_os", {})
    w = k.workspace_root
    if again:
        k.close()
        k = StudioKernel(w, adapter=Thinks(), state_dir=k.state_dir, auto_persist=True)
        k.adapter.steps = [("", "Yes.")]
    rules(k, "docs/plan.md")
    looked(k)
    (w / "docs/plan.md").unlink()
    works(k, "kv_os", {}, "Go on.")
    assert SECRET not in k.adapter.said()
    k.close()


def test_the_look_has_a_limit_and_takes_small_files_first(studio: Any, monkeypatch: Any) -> None:  # noqa: F811
    k = studio(SHOWN, (f"The note says: {SECRET}", "Done."), ("", "Yes."), kind=Thinks)
    monkeypatch.setattr(printed_lines, "HIDDEN_ROOM", 5_000)
    monkeypatch.setattr(printed_lines.PrintedLines, "look_at_once", lambda self, hidden: None, raising=False)  # it reads them too
    read: list[str] = []
    real = printed_lines._text_of
    monkeypatch.setattr(printed_lines, "_text_of", lambda path: read.append(os.path.basename(path)) or real(path))
    prints(k, {**{f"data/{i}.csv": f"{i},4711\n" * 400 for i in range(9)}, "data/z.md": f"# Z\n{SECRET}\n"}, "data/z*")
    works(k, "kv_os", {})
    rules(k, "data")
    works(k, "kv_os", {}, "Go on.")
    assert SECRET not in k.adapter.said() and read == ["z.md", "0.csv"]


def test_nobody_waits_for_the_look(studio: Any, monkeypatch: Any) -> None:  # noqa: F811
    """An outside agent reads the state after a change of the rules. The page asks meanwhile, and it does not wait until the hidden files are read."""
    k = studio(SHOWN, (PLAN, "Done."), kind=Thinks)
    prints(k, {"docs/plan.md": f"# Plan\n{SECRET}\n"}, "docs/*.md")
    works(k, "kv_os", {})
    free: list[bool] = []

    def somebody_else() -> None:
        if got := k._lock.acquire(timeout=5):
            k._lock.release()
        free.append(got)

    real = printed_lines.PrintedLines._compare

    def compare(self: Any, *of: Any) -> Any:
        other = threading.Thread(target=somebody_else)
        other.start()
        other.join()
        return real(self, *of)

    monkeypatch.setattr(printed_lines.PrintedLines, "_compare", compare)
    monkeypatch.setattr(printed_lines.PrintedLines, "look_at_once", lambda self, hidden: None, raising=False)
    rules(k, "docs/plan.md")
    assert "Done." not in json.dumps(k.get_state(view=k.model_view())["threads"])
    assert free == [True]


def test_an_outside_agent_that_looks_first_after_a_restart(studio: Any) -> None:  # noqa: F811
    k = studio(SHOWN, (f"The note says: {SECRET}", f"It says: {SECRET}"), ("", "Yes."), kind=Thinks)
    prints(k, {"docs/plan.md": f"# Plan\n{SECRET}\n"}, "docs/*.md")
    works(k, "kv_os", {})
    k.close()
    k = StudioKernel(k.workspace_root, adapter=Thinks(), state_dir=k.state_dir, auto_persist=True)
    k.printed.look_at_once = lambda hidden: None  # type: ignore[method-assign]
    k.get_state(view=k.model_view())
    rules(k, "docs/plan.md")
    assert SECRET not in json.dumps(k.get_state(view=k.model_view())["threads"])
    k.adapter.steps = [("", "Yes.")]
    works(k, "kv_os", {}, "Go on.")
    assert SECRET not in k.adapter.said()
    k.close()


@pytest.mark.parametrize("command,closed", [("test -f .env", False), ("ls -l .env", False), ("test -f sub/.env || echo none there", False), ("cut -c1-9 .env", True)])
def test_only_naming_a_hidden_file_closes_nothing(studio: Any, command: str, closed: bool) -> None:  # noqa: F811
    k = studio(("", [call("run_command", command=command)]), (PLAN, "Done."), ("", "Yes."), kind=Thinks)
    (k.workspace_root / ".env").write_text("SEA=blue1\nA_KEY=sk-3399aabbccddeeff\n")
    works(k, "kv_os", {})
    works(k, "kv_os", {}, "Go on.")
    assert (PLAN not in k.adapter.said()) == closed


def test_a_sum_up_is_made_although_a_hidden_file_was_named(studio: Any) -> None:  # noqa: F811
    k = studio(("", [call("run_command", command="test -f .env")]), (LONG(1), [call("list_files")]), (LONG(2), "Done."), kind=SumsUp)
    choose(k, "what_matters")
    (k.workspace_root / ".env").write_text("A_KEY=sk-3399aabbccddeeff\n")
    works(k, "kv_os", {})
    quiet(k)
    assert k.adapter.small


def test_one_name_for_the_outputs_of_an_answer(studio: Any) -> None:  # noqa: F811
    asks, commands = 4, 3
    say = lambda a, c: call("run_command", command=f"python3 -c \"print('line {c} of answer {a} is this')\"")  # noqa: E731
    k = studio(*[step for a in range(asks) for step in (*[("", [say(a, c)]) for c in range(commands)], ("Hm.", "Done."))], kind=Thinks)
    for _ in range(asks):
        works(k, "kv_os", {})
    behind = [[f for f in t["receipt"]["behind"] if f.startswith(printed_lines.PREFIX)] for t in k.get_state()["threads"][0]["turns"]]
    assert [len(names) for names in behind] == [1, 2, 3, 4]


@pytest.mark.parametrize("meanwhile,goes", [("docs/p.md", False), ("other.md", True)])
def test_hidden_while_a_yes_to_the_output_is_waited_for(studio: Any, meanwhile: str, goes: bool) -> None:  # noqa: F811
    k = studio(SHOWN, ("I see.", [call("list_files")]), ("", "Done."), kind=Thinks)
    prints(k, {"docs/p.md": f"# P\n{PLAN}\n", "docs/z.md": f"# Z\n{SECRET}\nmore of this one\n"}, "docs/*.md")
    rules(k, "docs/z.md")
    k.update_studio_config({"agent_commands": "auto"})

    def yes(a: Any) -> dict[str, Any]:
        rules(k, "docs/z.md", meanwhile)
        return {"approved": True, "for_run": False}

    who = Person(k, yes)
    try:
        list(k.run_coding_agent_turn("Look.", auto_approve_writes=False, auto_approve_commands=False, interactive_approvals=True))
    finally:
        who.over = True
        who.thread.join()
    assert who.asked and (PLAN in k.adapter.said(1)) == goes and (SECRET in k.adapter.said(1)) == goes  # what the yes was for goes, whatever else is hidden


# --- sum-ups, models, servers


def test_a_sum_up_stays_out_with_its_thinking(studio: Any) -> None:  # noqa: F811
    k = studio((f"I remember it: {MARK}. {LONG(1)}", "Fine."), ("", "Yes."), ("", "Yes."), kind=SumsUp)
    choose(k, "what_matters")
    k.adapter.said_small = "Found: the mark is a finch of the colour cobalt."
    chat(k, "legacy")
    quiet(k)
    chat(k, "legacy")
    assert "colour cobalt" in k.adapter.said()
    cut(k)  # of a file that was not in front of the model: only the words of the thinking say it
    chat(k, "legacy")
    assert "colour cobalt" not in k.adapter.said()


@pytest.mark.parametrize("ask", ["agent", "chat"])
def test_another_model_behind_the_same_address_gets_nothing(tmp_path: Path, ask: str) -> None:
    with Server(owner="llamacpp") as s:
        k = s.kernel(tmp_path)
        s.steps = [(PLAN, "One.")]
        works(k, "kv_os", {}, "a")
        s.model = "another.gguf"  # llama.cpp takes any name, and KVDeck goes on with the one it knows
        ask_it = lambda: works(k, "kv_os", {}, "b") if ask == "agent" else chat(k, "legacy")  # noqa: E731
        ask_it()
        assert PLAN not in s.said()
        s.model = "m1"
        ask_it()
        assert PLAN in s.said()
        k.close()


def test_chat_and_agent_have_the_thinking_of_each_other(tmp_path: Path) -> None:
    with Server(owner="llamacpp") as s:
        k = s.kernel(tmp_path, knows="the-name-of-long-ago")
        s.steps = [(PLAN, "One."), ("I see.", "Two."), ("", "Three.")]
        works(k, "kv_os", {}, "a")
        chat(k, "legacy")
        assert PLAN in s.said()
        works(k, "kv_os", {}, "b")
        assert "I see." in s.said()
        k.close()


def test_thinking_goes_only_to_the_server_it_came_from(tmp_path: Path, monkeypatch: Any) -> None:
    with Server() as a, Server() as b:
        k = a.kernel(tmp_path)
        a.steps = [(PLAN, "One.")]
        works(k, "kv_os", {}, "a")
        k.adapter = OpenAIFallbackAdapter(base_url=b.url, default_model="m1")  # another port of this computer
        works(k, "kv_os", {}, "b")
        assert PLAN in b.said()
        monkeypatch.setattr(thoughts, "place", lambda adapter: "models.example:8000")
        works(k, "kv_os", {}, "c")
        assert PLAN not in b.said()
        chat(k, "legacy")
        assert PLAN not in b.said()
        k.close()


def test_where_a_server_is() -> None:
    at = lambda url: thoughts.place(type("A", (), {"base_url": url})())  # noqa: E731
    assert at("http://127.0.0.1:8000") == at("http://localhost:9000/v1") == at("http://[::1]:1") == at("") == ""
    assert at("https://me:word@Models.example:8000/v1") == "models.example:8000" != at("https://models.example:8001")


@pytest.mark.parametrize("ask", ["agent", "chat"])
def test_a_server_that_names_no_window_gets_only_the_thinking_of_the_running_answer(studio: Any, ask: str) -> None:  # noqa: F811
    tool = call("list_files") if ask == "agent" else call("list_workspace_files")
    k = studio((PLAN, [tool]), ("", "One."), ("Second thought.", [tool]), ("", "Two."), kind=Thinks)
    k.adapter.context = 0
    ask_it = lambda: works(k, "kv_os", {}) if ask == "agent" else chat(k, "legacy")  # noqa: E731
    ask_it()
    assert PLAN in k.adapter.said(1)
    ask_it()
    assert PLAN not in k.adapter.said() and "Second thought." in k.adapter.said()


# --- in circles


@pytest.mark.parametrize("ask", ["agent", "chat"])
def test_circles_that_the_person_stopped_do_not_go_back(studio: Any, ask: str) -> None:  # noqa: F811
    from kvlink.studio import stopping

    again = "Wait, but perhaps the option goes behind it after all, so let me look at that once more. "
    k = studio(kind=Thinks)
    real = k.adapter.stream_completion

    def circles(*, messages: Any, **kw: Any) -> Any:
        yield {"type": "think", "delta": PLAN + "\n", "tokens": 1}
        for i in range(200):
            yield {"type": "think", "delta": again, "tokens": i}
        k.abort_coding_agent() if ask == "agent" else stopping.current().stop()

    k.adapter.stream_completion = circles
    if ask == "agent":
        list(k.run_coding_agent_turn("Look.", auto_approve_writes=True, auto_approve_commands=True))
    else:
        with stopping.belongs_to(stopping.Answer(k.active_thread_id)):
            chat(k, "legacy")
    k.adapter.stream_completion = real
    k.adapter.steps = [("", "Yes.")]
    works(k, "kv_os", {}, "Go on.") if ask == "agent" else chat(k, "legacy", "Go on.")
    said = k.adapter.said()
    assert PLAN in said and said.count("once more") == 1 and "repeated itself" in said


def test_stopped_thinking_without_circles_stays_whole() -> None:
    text = "\n".join(f"Thought {i} about the {i}th option of the program." for i in range(2_000))
    assert thoughts.text_of(thoughts.step(text, 1, 0, stopped=True), text) == text


def test_the_terminal_says_what_this_server_does_not_do(studio: Any) -> None:  # noqa: F811
    from kvlink.os_core.studio_window import StudioWindow

    k = studio(kind=SumsUp)
    say = lambda: StudioWindow._do_thinking(type("W", (), {"kernel": k, "_model": lambda self: k.adapter.model_id})(), "what_matters")  # noqa: E731
    assert "no sum-up is made" not in say() and "how much its model takes" not in say()
    k.adapter = KeepsOne()
    k.adapter.context = 0
    assert "no sum-up is made" in say() and "how much its model takes" in say()

"""The record of needed files: what stands in a line, and every way in which a hidden or forgotten file could leave a trace in it.

CPU only: the real kernel, tools and data base, with a pretended model.
"""
from __future__ import annotations

import json
import os
import re
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import types
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from kvlink.studio import record as rec
from kvlink.studio import stopping
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.server import create_server

from test_hidden_from_models import HIDE, Bricks, k as both, page, rule, says  # noqa: F401
from test_second_try import FIRST, MINUS, RIGHT, WRONG, call, edit, model, run

ROOT = Path(__file__).resolve().parents[1]
CODE = "MAX_ROWS = 512\n\n\ndef load_rows(path, limit=MAX_ROWS):\n    return open(path).read().splitlines()[:limit]\n"


def on(k: StudioKernel) -> None:
    k.update_studio_config({"needed_files": "on"})
    assert k.record.settled()


@pytest.fixture()
def k(both: StudioKernel) -> StudioKernel:  # noqa: F811
    (both.workspace_root / "rows.py").write_text(CODE)
    on(both)
    return both


def ask(k: StudioKernel, question: str = "What is in it?", *answers: str, **how: Any) -> dict[str, Any]:
    k.adapter.answers = list(answers) or ["ok"]
    done = [p for n, p in k.stream_chat(question, **how) if n == "done"][-1]
    assert k.record.settled()
    return done


def lines(k: StudioKernel) -> list[dict[str, Any]]:
    assert k.record.settled()
    return k.record.lines()


def key(k: StudioKernel) -> bytes:
    return k.record.key_path.read_bytes()


def sign(k: StudioKernel, name: str, what: str = "file") -> str:
    return k.record._hash(key(k), what, name)


def entry(k: StudioKernel, line: dict[str, Any], name: str) -> dict[str, Any]:
    return next((f for f in line["files"] if f["f"] == sign(k, name)), {})


def disk(k: StudioKernel) -> bytes:
    """All that the data base holds, with its write-ahead file and what was once written there."""
    return b"".join(p.read_bytes() for p in k.state_dir.glob("timemachine*"))


# ---------------------------------------------------------------- what a line says


def test_a_chat_with_a_loaded_file(k: StudioKernel) -> None:
    k.mount_file("rows.py")
    k.mount_file("one.md")
    ask(k, "How many rows does load_rows() read, and does Katharina know?", "At most 512: `def load_rows(path, limit=MAX_ROWS):` says so.")
    [line] = lines(k)
    assert line["who"] == "chat" and line["answer"] == "given" and line["check"] == {"by": "words"} and line["learn"] is True
    assert line["asked"] == "how many ~ does NAME read and does ~" and line["plain"] == 9
    assert line["names"] == [["f", sign(k, "load_rows", "name")]]
    needed, other = entry(k, line, "rows.py"), entry(k, line, "one.md")
    assert needed["how"] == other["how"] == ["loaded"] and needed["need"] is True and "need" not in other  # not known, not "no"
    assert "left_out" not in line and line["turn"] == k.threads[line["thread"]]["turns"][-1]["id"]


def test_nothing_is_said_that_nobody_checked(k: StudioKernel) -> None:
    k.mount_file("rows.py")
    ask(k, "Explain it", "It reads rows.")
    ask(k, "Where is the parser?", "`load_rows(path, limit=MAX_ROWS)` stands there, but the parser is not in the loaded files.")
    first, second = lines(k)
    assert first["check"] == second["check"] == {"by": None} and not first["learn"] and not second["learn"]
    assert [first["answer"], second["answer"]] == ["given", "not_there"] and not any("need" in f for line in (first, second) for f in line["files"])


def test_words_that_stand_in_two_files_show_nothing(k: StudioKernel) -> None:
    (k.workspace_root / "copy.py").write_text(CODE)
    k.mount_file("rows.py")
    k.mount_file("copy.py")
    ask(k, "How?", "`def load_rows(path, limit=MAX_ROWS):`")
    assert lines(k)[0]["check"] == {"by": None}


def test_a_search_and_a_file_that_the_model_read_itself(k: StudioKernel) -> None:
    k.mount_file("one.md")
    ask(k, "What is the limit of load_rows in rows.py?", says("mem.search", query="load_rows"), says("read_workspace_file", path="rows.py"),
        "It is set in `return open(path).read().splitlines()[:limit]`.")
    [line] = lines(k)
    f = entry(k, line, "rows.py")
    assert {"offered", "read", "named"} <= set(f["how"]) and "loaded" not in f["how"] and f["need"] is True
    assert f["points"] and all(isinstance(v, float) for v in f["points"].values()) and "PATH" in line["asked"]


def test_reasons_of_a_search_that_does_not_exist_yet(k: StudioKernel) -> None:
    found: dict[str, rec._File] = {}
    hits = [{"path": "rows.py", "rrf_breakdown": {"fts": 0.0123456, "by_meaning": 0.71, "A private word!": 1.0, "fts5": "x"}}]
    k.record._of_a_chat([{"name": "mem.search", "arguments": {}, "result": {"ok": True, "result": {"hits": hits}}}], lambda n: found.setdefault(n, rec._File()))
    assert found["rows.py"].points == {"fts": 0.01235, "by_meaning": 0.71}


def test_private_words_of_a_question_are_not_kept(k: StudioKernel) -> None:
    k.mount_file("one.md")
    ask(k, "Why does Katharina leave Wolfgang in http://example.org/x, on 24.12.2026?\n```\nTOP = 'hunter2'\n```\n+49 170 1234567 mail@example.org", "Because.")
    [line] = lines(k)
    assert line["asked"] == "why does ~ in ~ on NUM ~ NUM NUM NUM ~ NAME" and line["names"] == [["p"]]
    assert not any(w in json.dumps(line).lower() for w in ("kathar", "leave", "wolfgang", "example", "hunter", "because"))


@pytest.mark.parametrize("question, said, names", [
    ("Does `RowReader.next()` call maxRows?", "does NAME call NAME", ["RowReader.next", "maxRows"]),
    ("fix e.g. src/rows.py and ./b.md", "fix ~ PATH and PATH", []),
    ("Warum ist der Himmel blau", "~", []),
    ("x" * 30_000, "~", []),
    ("", "", []),
])
def test_wording(question: str, said: str, names: list[str]) -> None:
    assert rec.wording(question)[:2] == (said, names)


def test_the_commit_or_else_which_text_it_was(k: StudioKernel) -> None:
    k.mount_file("one.md")
    ask(k)
    assert lines(k)[0]["commit"] == "" and len(entry(k, lines(k)[0], "one.md")["x"]) == 8
    (k.workspace_root / ".git" / "refs" / "heads").mkdir(parents=True)
    (k.workspace_root / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    (k.workspace_root / ".git" / "packed-refs").write_text(f"# pack\n{'ab' * 20} refs/heads/main\n")
    ask(k)
    assert lines(k)[1]["commit"] == "abababababab" and "x" not in entry(k, lines(k)[1], "one.md")


def test_no_line(k: StudioKernel) -> None:
    ask(k, "a", ephemeral=True)
    ask(k, "a", incognito=True)
    k.update_studio_config({"needed_files": "off"})
    ask(k, "a")
    assert lines(k) == []


def test_off_from_the_start_leaves_nothing(both: StudioKernel) -> None:  # noqa: F811
    both.mount_file("one.md")
    ask(both)
    rule(both, locked_paths=["two.md"])
    both.forget_brick(both.active_bricks[-1]["id"])
    assert both.record._thread is None and not both.record.key_path.exists() 
    db = sqlite3.connect(both.time_machine_path)
    assert not db.execute("SELECT name FROM sqlite_master WHERE name LIKE 'ledger%'").fetchall()
    db.close()
    assert both.record.status() == {"on": False, "lines": 0, "since": None, "bytes": 0, "trouble": ""}


def test_a_stopped_answer(k: StudioKernel) -> None:
    k.mount_file("rows.py")
    noted = k.record.begins("chat", k.active_thread_id, "How?")
    noted.sent(k.active_bricks)
    k.record.ends(noted, {"id": "t", "assistant": "`def load_rows(path, limit=MAX_ROWS):`", "receipt": {"stopped": {}}})
    [line] = lines(k)
    assert line["answer"] == "stopped" and not line["learn"] and "need" not in entry(k, line, "rows.py")


# ---------------------------------------------------------------- the coding agent


@pytest.fixture()
def agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    from test_second_try import CODE as CALC, TESTS, studio

    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    k = studio(tmp_path, {"calc.py": CALC, "test_calc.py": TESTS, "other.py": "X = 1\n"})
    on(k)
    yield k
    k.close()


def go(k: StudioKernel, *answers: Any) -> dict[str, Any]:
    model(k, *answers)
    list(k.run_coding_agent_turn("Repair add in calc.py", auto_approve_writes=True, auto_approve_commands=True))
    return lines(k)[-1]


def test_a_run_whose_tests_pass(agent: StudioKernel) -> None:
    k = agent
    line = go(k, call("read_file", path="other.py"), run(), call("grep_code", pattern="def add"), edit(MINUS, RIGHT),
              call("write_file", path="new.py", content="Y = 2\n"), run(), "Done.")
    assert line["who"] == "agent" and line["check"] == {"by": "test", "before": [2, 1]} and line["learn"] is True
    assert entry(k, line, "calc.py")["need"] is True and {"changed", "found", "named"} <= set(entry(k, line, "calc.py")["how"])
    assert entry(k, line, "new.py")["how"] == ["made"] and "need" not in entry(k, line, "new.py")
    assert entry(k, line, "other.py")["how"] == ["read"] and "need" not in entry(k, line, "other.py")


@pytest.mark.parametrize("answers", [
    [edit(MINUS, RIGHT), "Done."],
    [run(), edit(MINUS, RIGHT), "Done."],
    [edit(MINUS, WRONG), run(), "Done."],
    [edit(MINUS, RIGHT), run(), edit("2 * x", "x + x"), "Done."],
    [edit(MINUS, RIGHT), run("echo '3 passed in 0.1s'; true"), "Done."],
], ids=["no test", "test before", "test fails", "changed after the test", "no test command"])
def test_a_run_that_nothing_has_checked(agent: StudioKernel, answers: list[str]) -> None:
    line = go(agent, *answers)
    assert line["check"] == {"by": None} and not line["learn"] and "need" not in entry(agent, line, "calc.py")


@pytest.mark.parametrize("second, kept", [
    (edit(MINUS, RIGHT), "second"), (edit(MINUS, "return a // b"), "first"),
    (call("write_file", path="test_calc.py", content="def test_nothing():\n    pass\n"), "first"),
], ids=["better", "no better", "fewer tests, and they pass"])
def test_only_the_try_that_stayed_counts(agent: StudioKernel, second: str, kept: str) -> None:
    agent.update_studio_config({"second_try": "on"})
    line = go(agent, edit("2 * x", "x + x"), *FIRST, second, run(), "Now it adds.")
    assert line["again"]["kept"] == kept and line["learn"] is (kept == "second")
    assert entry(agent, line, "calc.py").get("need") is (True if kept == "second" else None)


def test_the_person_takes_the_change_back(agent: StudioKernel) -> None:
    k = agent
    assert go(k, edit(MINUS, RIGHT), run(), "Done.")["learn"]
    assert k.undo_event()["ok"]
    [line] = lines(k)
    assert line["check"] == {"by": "person", "said": "no"} and entry(k, line, "calc.py")["need"] is False and not line["learn"]
    db = sqlite3.connect(k.record.path)
    assert db.execute("SELECT COUNT(*), COUNT(corrects) FROM ledger").fetchone() == (2, 1)  # the old line stands as it was
    db.close()
    assert k.record.forget_files(["test_calc.py", "calc.py"]) and sign(k, "calc.py").encode() not in disk(k) and lines(k) == []


def test_a_correction_goes_with_its_line(agent: StudioKernel) -> None:
    k = agent
    go(k, edit(MINUS, RIGHT), edit("X = 1", "X = 2", path="other.py"), run(), "Done.")
    assert k.undo_event()["ok"]  # other.py only
    [line] = lines(k)
    assert entry(k, line, "other.py")["need"] is False and entry(k, line, "calc.py")["need"] is True and line["learn"]
    assert k.record.forget_files(["calc.py"])
    assert k.record._db.execute("SELECT (SELECT COUNT(*) FROM ledger), (SELECT COUNT(*) FROM ledger_files)").fetchone() == (0, 0)


# ---------------------------------------------------------------- hidden before


def test_a_loaded_text_that_was_hidden_counts_too(k: StudioKernel) -> None:
    rule(k, deny_tags=["private"])
    assert k.record.settled()
    noted = k.record.begins("agent", k.active_thread_id, "How?")
    noted.sent([{"file": "one.md", "content": page("ONE", "private")}, {"file": "two.md", "content": page("TWO")}])
    k.record.ends(noted, {"id": "t", "assistant": ""}, run={})
    [line] = lines(k)
    assert not entry(k, line, "one.md") and entry(k, line, "two.md") and line["left_out"] is True


@pytest.mark.parametrize("hide", HIDE)
@pytest.mark.parametrize("loaded", [True, False])
def test_a_hidden_file_is_not_in_the_line(k: StudioKernel, hide: str, loaded: bool) -> None:
    for name in ("one.md", "src/x.md") if loaded else ("one.md",):
        k.mount_file(name)
    made = HIDE[hide](k)
    if isinstance(made, dict) and "id" in made:
        for name in ("one.md", "src/x.md") if loaded else ("one.md",):
            k.mount_file(name)
    assert k.record.settled()
    ask(k, "What does src/x.md say about x.md and src/plain.md?", says("read_workspace_file", path="src/x.md"), says("mem.search", query="heading"),
        says("grep_code", pattern="TEXT"), "`HIDDENWORD-TEXT` and `HIDDENWORD heading`", thread_id=k.active_thread_id)
    [line] = lines(k)
    for name in ("src/x.md", "x.md"):
        assert not entry(k, line, name) and sign(k, name).encode() not in disk(k)
    assert not line["learn"] and line["asked"].count("PATH") <= 1
    if loaded and hide not in ("lock", "rule"):  # those two take it off the deck at once
        assert line["left_out"] is True
    if hide != "horizon":  # a file without a place in the order is not there for that conversation either
        assert entry(k, line, "one.md")
        assert line["asked"] == "what does ~ say about ~ and PATH" or line["asked"] == "what does ~ about ~ and PATH"


def test_a_name_that_only_a_hidden_file_holds_has_no_hash(k: StudioKernel) -> None:
    (k.workspace_root / "secret_plan.py").write_text("def blow_up():\n    pass\n")
    k.mount_file("secret_plan.py")
    k.mount_file("one.md")
    rule(k, locked_paths=["secret_plan.py"])
    ask(k, "What do secret_plan and blow_up do?", "No idea.")
    assert lines(k)[0]["names"] == [["f"], ["f"]]
    for name in ("secret_plan", "blow_up"):
        assert sign(k, name, "name").encode() not in disk(k)


# ---------------------------------------------------------------- hidden, forgotten, cut or deleted later


def filled(k: StudioKernel) -> str:
    """Two lines, one with src/x.md and one without. Returns its hash."""
    k.mount_file("one.md")
    ask(k, "What does one.md say?")
    k.mount_file("src/x.md")
    ask(k, "What is in src/x.md?")
    assert [bool(entry(k, line, "src/x.md")) for line in lines(k)] == [False, True]
    assert sign(k, "src/x.md").encode() in disk(k)
    return sign(k, "src/x.md")


@pytest.mark.parametrize("hide", ["lock", "rule"])
def test_hidden_later(k: StudioKernel, hide: str) -> None:
    was = filled(k)
    HIDE[hide](k)  # nothing is asked and nothing waits: it is done when this returns
    assert was.encode() not in disk(k)
    [line] = lines(k)
    assert entry(k, line, "one.md") and "left_out" not in line


@pytest.mark.parametrize("how", ["tag", "rules file"])
def test_hidden_later_without_telling_kvdeck(k: StudioKernel, how: str) -> None:
    was = filled(k)
    if how == "tag":
        HIDE["tag"](k)
    else:
        k.guardrails.policy_path.parent.mkdir(exist_ok=True)
        k.guardrails.policy_path.write_text(json.dumps({**k.guardrails.get_policy(), "locked_paths": ["src/x.md"]}))
    k.record._glanced = 0.0  # else at most every half minute
    ask(k)
    assert was.encode() not in disk(k) and len(lines(k)) == 2 and all(entry(k, line, "one.md") for line in lines(k))


@pytest.mark.parametrize("off", [False, True])
@pytest.mark.parametrize("how", ["hidden", "tag", "moved", "deleted"])
def test_hidden_while_kvdeck_was_closed(k: StudioKernel, how: str, off: bool) -> None:
    was = filled(k)
    if off:
        k.update_studio_config({"needed_files": "off"})
    k.close()
    ws = k.workspace_root
    if how == "hidden":
        k.guardrails.policy_path.parent.mkdir(exist_ok=True)
        k.guardrails.policy_path.write_text(json.dumps({**k.guardrails.get_policy(), "locked_paths": ["src/x.md"]}))
    elif how == "tag":
        HIDE["tag"](k)
    elif how == "moved":  # into a folder that models may not see
        (ws / "secrets").mkdir()
        (ws / "src/x.md").rename(ws / "secrets/x.md")
    else:
        (ws / "src/x.md").unlink()
    again = StudioKernel(ws, adapter=Bricks(), state_dir=k.state_dir, guardrails=type(k.guardrails)(ws, audit_path=k.guardrails.audit_path, floor_path=k.guardrails.floor_path))
    try:
        assert again.record.settled() and was.encode() not in disk(again)
        found = lines(again)
        assert len(found) == (1 if how in ("hidden", "tag") else 2) and entry(again, found[0], "one.md")
        assert how in ("hidden", "tag") or found[1]["left_out"] and not entry(again, found[1], "src/x.md")
    finally:
        again.close()


def test_forgotten(k: StudioKernel) -> None:
    was = filled(k)
    brick = next(b for b in k.active_bricks if b.get("file") == "src/x.md")
    assert k.forget_brick(brick["id"])["ok"]
    assert was.encode() not in disk(k) and len(lines(k)) == 1


def test_a_conversation_that_is_deleted(k: StudioKernel) -> None:
    filled(k)
    old = k.active_thread_id
    new = k.create_thread(title="next")["id"]
    ask(k, "a", thread_id=new)
    k.delete_thread(old)
    assert [line["thread"] for line in lines(k)] == [new]
    db = sqlite3.connect(k.record.path)
    assert db.execute("SELECT COUNT(*) FROM ledger_files WHERE thread != ?", (new,)).fetchone() == (0,)
    db.close()


@pytest.mark.parametrize("off", [False, True])
def test_what_happens_while_the_answer_is_written_counts(k: StudioKernel, off: bool) -> None:
    k.mount_file("one.md")
    k.mount_file("src/x.md")
    brick = next(b for b in k.active_bricks if b.get("file") == "src/x.md")
    was = k.record._hash
    for name, _ in k.stream_chat("What is in src/x.md?"):
        if name == "mount":
            k.forget_brick(brick["id"])
            if off:
                k.update_studio_config({"needed_files": "off"})
    assert k.record.settled() and k.record._hash is was and lines(k) == []


def test_a_cut_takes_the_names_along(k: StudioKernel) -> None:
    b = k.mount_file("rows.py")["brick"]
    ask(k, "What does load_rows do?")
    was = sign(k, "load_rows", "name")
    assert was.encode() in disk(k)
    at = b["content"].index("def load_rows(path")
    assert k.excise_brick_range(b["id"], at, at + len("def load_rows(path"))["ok"]
    assert was.encode() not in disk(k) and lines(k)[0]["names"] == [["f"]] and "x" not in lines(k)[0]["files"][0]


def test_a_renamed_file_keeps_its_lines_and_one_that_is_hidden_there_does_not(k: StudioKernel) -> None:
    was = filled(k)
    (k.workspace_root / "src/x.md").rename(k.workspace_root / "src/y.md")
    k.record.renamed([{"from": "src/x.md", "to": "src/y.md"}])
    assert entry(k, lines(k)[1], "src/y.md") and was.encode() not in disk(k)
    (k.workspace_root / "secrets").mkdir()
    (k.workspace_root / "src/y.md").rename(k.workspace_root / "secrets/y.md")
    k.record.renamed([{"from": "src/y.md", "to": "secrets/y.md"}])
    assert len(lines(k)) == 1 and sign(k, "src/y.md").encode() not in disk(k) and sign(k, "secrets/y.md").encode() not in disk(k)


def test_the_kernel_tells_of_a_renamed_file(k: StudioKernel) -> None:
    filled(k)
    k.list_files(actor="human")
    (k.workspace_root / "src/x.md").rename(k.workspace_root / "src/y.md")
    k.list_files(actor="human")
    assert entry(k, lines(k)[1], "src/y.md")


def test_emptied(k: StudioKernel) -> None:
    was, old = filled(k), key(k)
    copy = k.record.path.with_name("copy.db")
    k.record._db.execute("VACUUM INTO ?", (str(copy),))
    assert k.record.empty() and k.record.settled() and was.encode() not in disk(k) and lines(k) == []
    assert was.encode() in copy.read_bytes() and key(k) != old  # nobody can test a name against it any more
    ask(k)
    assert len(lines(k)) == 1


def test_an_old_copy_that_is_put_back_after_emptying(k: StudioKernel) -> None:
    filled(k)
    copy = k.record.path.with_name("copy.db")
    k.record._db.execute("VACUUM INTO ?", (str(copy),))
    k.record.empty()
    ask(k)
    k.close()
    os.replace(copy, k.record.key_path.with_name(k.time_machine_path.name))
    again = StudioKernel(k.workspace_root, adapter=Bricks(), state_dir=k.state_dir)
    try:
        assert lines(again) == []
    finally:
        again.close()


# ---------------------------------------------------------------- two Studios, a killed one, a full disk


def second(k: StudioKernel) -> StudioKernel:
    return StudioKernel(k.workspace_root, adapter=Bricks(), state_dir=k.state_dir,
                        guardrails=type(k.guardrails)(k.workspace_root, audit_path=k.guardrails.audit_path, floor_path=k.guardrails.floor_path))


def test_two_studios(k: StudioKernel) -> None:
    other = second(k)
    try:
        assert other.record.settled()
        for studio in (k, other):  # the start of the other one has changed the mark: the first line says so, the next one stands
            studio.mount_file("one.md")
            ask(studio, thread_id=studio.active_thread_id)
        together = [threading.Thread(target=lambda s=s: [ask(s, thread_id=s.active_thread_id) for _ in range(15)]) for s in (k, other)]
        for t in together:
            t.start()
        for t in together:
            t.join()
        assert len(lines(k)) == len(lines(other)) >= 31 and k.record.trouble == other.record.trouble == ""
        noted = other.record.begins("chat", other.active_thread_id, "one.md?")
        noted.sent(other.active_bricks)
        assert k.record.forget_files(["one.md"]) and lines(other) == []
        other.record.ends(noted, {"id": "t", "assistant": "ok"})
        assert lines(other) == [] and sign(k, "one.md").encode() not in disk(k)
        other.record.empty()
        ask(k, thread_id=k.active_thread_id)
        ask(k, thread_id=k.active_thread_id)
        assert lines(k) and entry(k, lines(k)[-1], "one.md")
    finally:
        other.close()


KILLED = """
import sys
from pathlib import Path
sys.path[:0] = sys.argv[3:]
from kvlink.studio.kernel import StudioKernel
from test_hidden_from_models import Bricks
k = StudioKernel(Path(sys.argv[1]), adapter=Bricks(), state_dir=Path(sys.argv[2]))
k.update_studio_config({"needed_files": "on"})
k.record.settled()
k.mount_file("one.md")
print("ready", flush=True)
while True:
    noted = k.record.begins("chat", k.active_thread_id, "What does one.md say?")
    noted.sent(k.active_bricks)
    k.record.ends(noted, {"id": "t", "assistant": "ok"})
    k.record.settled()
"""


def test_killed_in_the_middle_of_a_line(k: StudioKernel) -> None:
    k.close()
    had = 0
    for wait in (0.05, 0.11, 0.17, 0.23):
        p = subprocess.Popen([sys.executable, "-c", KILLED, str(k.workspace_root), str(k.state_dir), str(ROOT), str(ROOT / "tests")], stdout=subprocess.PIPE, text=True)
        assert p.stdout.readline() == "ready\n"
        db, end = sqlite3.connect(k.time_machine_path), time.monotonic() + 30
        while db.execute("SELECT COUNT(*) FROM ledger").fetchone()[0] <= had and time.monotonic() < end:  # a busy computer needs longer for the first one
            time.sleep(0.005)
        db.close()
        time.sleep(wait)
        p.send_signal(signal.SIGKILL)
        p.wait()
        p.stdout.close()
        db = sqlite3.connect(k.time_machine_path)
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        said = [json.loads(s) for (s,) in db.execute("SELECT said FROM ledger")]
        assert len(said) > had and all(line["files"] for line in said)
        assert db.execute("SELECT COUNT(*) FROM ledger WHERE id NOT IN (SELECT id FROM ledger_files)").fetchone() == (0,)
        db.close()
        had = len(said)
    again = second(k)
    try:
        assert len(lines(again)) == had
    finally:
        again.close()


FULL = """
import resource, sys
from pathlib import Path
sys.path[:0] = sys.argv[3:]
from kvlink.studio.kernel import StudioKernel
from test_hidden_from_models import Bricks
k = StudioKernel(Path(sys.argv[1]), adapter=Bricks(), state_dir=Path(sys.argv[2]))
assert k.record.settled() and len(k.record.lines()) == 2
wal = Path(str(k.time_machine_path) + "-wal")
import signal; signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
resource.setrlimit(resource.RLIMIT_FSIZE, (32, resource.RLIM_INFINITY))  # no file may grow, as on a full disk; 32 bytes: the key itself
noted = k.record.begins("chat", k.active_thread_id, "What does one.md say?")
noted.sent([{"file": "one.md", "content": "x"}])
k.record.ends(noted, {"id": "t", "assistant": "ok"})
assert k.record.settled()
print(k.record.trouble)
print(k.record.forget_files(["src/x.md"]), k.record.key_path.exists())
"""


def test_a_full_disk(k: StudioKernel) -> None:
    was = filled(k)
    k.close()
    done = subprocess.run([sys.executable, "-c", FULL, str(k.workspace_root), str(k.state_dir), str(ROOT), str(ROOT / "tests")], capture_output=True, text=True, timeout=60)
    assert done.stdout.splitlines()[0] in ("The disk is full, so nothing is added.", "The last line could not be written."), done.stdout + done.stderr
    assert done.stdout.splitlines()[1] == "True False"  # it could not be taken out, so nobody can say any more which file it was
    again = second(k)
    try:
        assert lines(again) == [] and was.encode() not in disk(again)
    finally:
        again.close()


def test_a_full_disk_does_not_touch_the_answer(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    def full(*a: Any, **kw: Any) -> None:
        raise sqlite3.OperationalError("database or disk is full")

    monkeypatch.setattr(k.record, "_add", full)
    assert ask(k)["ok"] and k.record.status()["trouble"] == "The disk is full, so nothing is added."
    monkeypatch.undo()
    ask(k)
    assert k.record.status()["trouble"] == "" and len(lines(k)) == 1


def test_neither_taken_out_nor_made_unreadable(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    filled(k)
    monkeypatch.setattr(k.record, "_open", lambda make=False: 1 / 0)
    monkeypatch.setattr(Path, "unlink", lambda *a, **kw: (_ for _ in ()).throw(PermissionError()))
    monkeypatch.setattr("builtins.open", lambda *a, **kw: (_ for _ in ()).throw(PermissionError()))
    brick = next(b for b in k.active_bricks if b.get("file") == "src/x.md")
    res = k.record.forget_files(["src/x.md"])
    monkeypatch.undo()
    assert res is False and str(k.record.key_path) in k.record.trouble and brick


def test_a_data_base_in_use_costs_the_record_nothing_at_the_start(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    filled(k)
    real = k.record._change
    monkeypatch.setattr(k.record, "_change", lambda db: (_ for _ in ()).throw(sqlite3.OperationalError("database is locked")))
    k.record._mark = None
    k.record.follow()
    assert k.record.settled() and k.record._mark is None and k.record.key_path.exists()
    monkeypatch.setattr(k.record, "_change", real)
    ask(k)
    ask(k)
    assert len(lines(k)) == 3  # the first of them only noticed it


def test_the_oldest_lines_leave_when_the_disk_gets_small(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    for _ in range(6):
        ask(k)
    size = k.record.status()["bytes"]
    monkeypatch.setattr(rec.shutil, "disk_usage", lambda p: types.SimpleNamespace(free=rec.SHARE * size // 2 - size))
    k.record._written = 0
    last = [line["id"] for line in lines(k)][-1]
    ask(k)
    left = [line["id"] for line in lines(k)]
    assert 1 < len(left) < 6 and last in left


# ---------------------------------------------------------------- never in the way, and where the person sees it


def test_the_question_does_no_work_for_it(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    k.mount_file("one.md")
    hold = threading.Event()
    real = k.record._write
    monkeypatch.setattr(k.record, "_write", lambda *a: (hold.wait(20), real(*a)))
    k.adapter.answers = ["ok"]
    with k.record._lock:  # nor does it wait while the record is at work
        got: list[str] = []
        t = threading.Thread(target=lambda: got.extend(n for n, _ in k.stream_chat("a")))
        t.start()
        t.join(20)
        assert got[-1] == "done" and k.record._db.execute("SELECT COUNT(*) FROM ledger").fetchone() == (0,)
    hold.set()
    assert len(lines(k)) == 1


def test_a_broken_record_breaks_no_answer(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rec, "wording", lambda *a: 1 / 0)
    assert ask(k)["ok"] and k.record.trouble == "The last line could not be written."


def test_a_copy_of_the_project_has_no_record(k: StudioKernel, tmp_path: Path) -> None:
    (tmp_path / "copy").mkdir()
    (tmp_path / "copy" / "a.md").write_text(page("A"))
    aux = k.coding_ab._get_kernel_for_dir(tmp_path / "copy")
    aux.update_studio_config({"needed_files": "on"})
    assert not aux.record.on and aux.record._thread is None


def test_over_the_network(k: StudioKernel, tmp_path: Path) -> None:
    filled(k)
    server = create_server(port=0, workspace=k.workspace_root, state_dir=k.state_dir, adapter_override=k.adapter, floor_path=tmp_path / "none.json")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}/api/studio/record"

    def send(address: str, method: str = "GET", human: bool = True) -> tuple[int, dict[str, Any]]:
        head = {"Content-Type": "application/json", **({"X-Studio-Human-Token": server.kernel.guardrails.human_token} if human else {})}
        try:
            with urllib.request.urlopen(urllib.request.Request(address, b"{}" if method == "PUT" else None, head, method=method), timeout=20) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            return e.code, {}

    try:
        assert send(base)[1]["lines"] == 2
        assert send(f"{base}/empty", "PUT", human=False)[0] in (401, 403) and send(base)[1]["lines"] == 2
        status, now = send(f"{base}/empty", "PUT")
        assert status == 200 and now["ok"] and now["lines"] == 0 and lines(k) == []
    finally:
        server.shutdown()
        server.server_close()
        server.kernel.close()


def test_the_line_in_the_settings() -> None:
    program = f"""
      import {{ recordLine }} from {json.dumps((ROOT / "studio_v2/modules/record.js").as_uri())};
      const at = Date.UTC(2026, 11, 3, 12) / 1000;
      console.log(JSON.stringify([recordLine({{ lines: 0 }}), recordLine({{ lines: 1, since: at, bytes: 640 }}),
        recordLine({{ lines: 1204, since: at, bytes: 1130000 }}), recordLine({{ lines: 3, trouble: "The disk is full." }})]));"""
    done = subprocess.run(["node", "--input-type=module", "-e", program], capture_output=True, text=True, timeout=30)
    assert json.loads(done.stdout) == ["", "1 question since December 3, 2026, 1 kB.", "1,204 questions since December 3, 2026, 1.1 MB.", "The disk is full."], done.stderr
    page_js = (ROOT / "studio_v2/modules/settings_modal.js").read_text()
    assert "showRecord(host" in page_js and re.search(r'renderChoiceRow\(.*needed_files"\)', page_js)

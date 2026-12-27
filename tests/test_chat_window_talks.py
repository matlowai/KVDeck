"""The window of `kvdeck chat` with Studio's agent: its conversations, what answers changed, the model, a program that is killed, and the first screen.

Real kernel, tools and store, a pretended model."""
from __future__ import annotations

import io
import json
import os
import re
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from kvlink.os_core import changes_shown, cli
from kvlink.studio import going_on, talks

from test_chat_studio_agent import CODE, REPAIR, call, page, ws  # noqa: F401
from test_chat_studio_window import Terminal, studios, window  # noqa: F401
from test_terminal_conversation import Texts, texts  # noqa: F401


# --- the conversations ---

def test_after_new_there_is_a_way_back_with_the_files(ws: Path, texts: Texts) -> None:  # noqa: F811
    (ws / "other.py").write_text("OTHER = 1\n")
    texts.says = ["ANSWER-ONE", "ANSWER-TWO", "ANSWER-THREE"]
    said = window(ws, texts, "/talks", "/mount calc.py", "First question?", "/new", "/forget calc.py", "/mount other.py", "Second question?", "/talks", "/talks 2", "/files", "Third?", "/talks 7")
    assert "There is no conversation in this project yet." in said
    listed = said[said.index("Conversations of this project"):]
    assert re.search(r"> +1  today \d\d:\d\d +1 question +Second question\?\n +2  today \d\d:\d\d +1 question +First question\?", listed), listed
    assert "/talks 2 goes on with number 2." in listed and "This conversation goes on: 1 question so far, the last: First question?" in listed
    assert "What is loaded stays loaded: calc.py." in said and "/talks shows the one before and goes back to it." in said
    assert "ANSWER-ONE" in json.dumps(texts.asked[2]) and "ANSWER-TWO" not in json.dumps(texts.asked[2])
    assert "There is no conversation 7 in the list." in said


def test_the_files_change_with_the_conversation_and_one_line_says_so(ws: Path, texts: Texts) -> None:  # noqa: F811
    (ws / "other.py").write_text("OTHER = 1\n")
    window(ws, texts, "/load calc.py", "First question?")
    said = window(ws, texts, "/load other.py", "Second question?", "/talks 2", "/files", "Third?")
    after = said[said.index("This conversation goes on"):]
    assert "The files of this conversation are loaded now: calc.py." in after and "other.py" not in after
    assert "return a - b" in json.dumps(texts.asked[-1]) and "OTHER = 1" not in json.dumps(texts.asked[-1])


def test_what_another_kvdeck_added_meanwhile_is_there(ws: Path, texts: Texts) -> None:  # noqa: F811
    """Both have read the store at their start. The page is asked in between."""
    one, two = page(ws, texts), page(ws, texts)
    try:
        texts.says = ["FROM-ONE", "FROM-TWO", "AGAIN-ONE"]
        tid = one.create_thread(title="New Chat", select=False)["id"]
        lines = [going_on.Lines(k) for k in (one, two)]

        def asks(n: int, question: str) -> None:
            from kvlink.studio.stopping import Answer

            with lines[n].begin(Answer(tid), question, "coding_agent") as line:
                for event in (one, two)[n].run_coding_agent_turn(question, thread_id=tid):
                    line.say(*event)

        asks(0, "Question one?")
        assert [t.name for t in talks.all_of(two)] == ["Question one?"]
        asks(1, "Question two?")
        asks(0, "Question three?")
        assert "FROM-ONE" in json.dumps(texts.asked[1]) and "FROM-TWO" in json.dumps(texts.asked[2])
        assert [t["user"] for t in one.threads[tid]["turns"]] == ["Question one?", "Question two?", "Question three?"]
        two.delete_thread(tid)
        assert talks.all_of(one) == []
    finally:
        one.close()
        two.close()
    three = page(ws, texts)
    three.close()


def test_the_list_says_where_a_conversation_is_open(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    window(ws, texts, "First question?")
    k = page(ws, texts)
    tid = talks.all_of(k)[0].id
    here = talks.Open(k, talks.PAGE)
    folder = here._file.parent
    here.close()
    k.time_machine.set_meta("active_thread_id", tid)
    k.close()
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        by = {"pid": other.pid, "started": going_on._started(other.pid)}
        (folder / "x.json").write_text(json.dumps({"who": "page", "thread": "", "by": by}))
        said = window(ws, texts, "/talks", "/talks 1")
        assert "First question? (on the page)" in said and "It is also open on the page." in said
        (folder / "x.json").write_text(json.dumps({"who": "window", "thread": tid, "by": by}))
        assert "(in another window)" in window(ws, texts, "/talks")
    finally:
        other.kill()
        other.wait()
    assert "window)" not in window(ws, texts, "/talks") and not list(folder.glob("*.json"))


# --- what was changed ---

def test_diff_shows_the_last_answer_and_all(ws: Path, texts: Texts) -> None:  # noqa: F811
    texts.says = [REPAIR, call("write_file", path="new.py", content="NEW = 1\n"), "Done.", call("run_command", command="printf 'B = 2\\n' > b.py; rm new.py"), "Done."]
    said = window(ws, texts, "/diff", "Repair add", "/diff", "And b", "/diff", "/diff all", "/diff all calc.py", "/diff nothing.py")
    parts = said.split("kvdeck> ")
    assert "No answer has changed a file yet." in parts[1]
    assert "Changed by the answer to \u201cRepair add\u201d:" in parts[3] and "calc.py: 1 line added and 1 line removed" in parts[3] and "new.py: new, 1 line\n     1 + NEW = 1" in parts[3]
    assert "     2 -     return a - b\n     2 +     return a + b" in parts[3]
    assert "\u201cAnd b\u201d" in parts[5] and "b.py: new, 1 line" in parts[5] and "new.py: deleted, 1 line\n     1 - NEW = 1" in parts[5] and "calc.py" not in parts[5]
    assert "since you last kept its changes" in parts[6] and "calc.py: " in parts[6] and "b.py: new" in parts[6] and "new.py" not in parts[6]
    assert "calc.py: " in parts[7] and "b.py" not in parts[7] and "has not changed nothing.py" in parts[8]


def test_what_was_kept_is_out_of_the_list_and_stays(ws: Path, texts: Texts) -> None:  # noqa: F811
    """Undo of an answer that was kept would take back only its last step, and half an answer is a state that nobody made."""
    texts.says = [REPAIR, call("write_file", path="new.py", content="NEW = 1\n"), "Done.", call("write_file", path="late.py", content="LATE = 1\n"), "Done."]
    said = window(ws, texts, "Repair add", "/keep", "/undo", "/diff all", "Late", "/diff all", "/undo", "/keep")
    parts = said.split("kvdeck> ")
    assert "Kept: " in parts[2] and "There is nothing to take back." in parts[3] and "changed nothing since you last kept" in parts[4]
    assert "late.py: new" in parts[6] and "calc.py" not in parts[6] and "Taken back: late.py." in parts[7] and "There is nothing new to keep." in parts[8]
    assert (ws / "new.py").exists() and (ws / "calc.py").read_text() != CODE and not (ws / "late.py").exists()


def test_what_a_build_leaves_is_only_counted(ws: Path, texts: Texts) -> None:  # noqa: F811
    (ws / ".gitignore").write_text("*.o\n")
    subprocess.run(["git", "init", "-q", str(ws)], check=True)
    texts.says = [REPAIR, call("run_command", command="touch a.o b.o; echo 1 > c.txt"), "Done."]
    said = window(ws, texts, "Build it", "/diff", "/diff all")
    for part in said.split("kvdeck> ")[2:4]:
        assert "calc.py: " in part and "c.txt: new, 1 line" in part and "a.o" not in part and "2 new files that commands made and Git ignores are left out here." in part


def _change(name: str, before: Any, now: Any, **more: Any) -> changes_shown.Change:
    return changes_shown.Change(name, **{"was": "", "before": before, "now": now, "new": before is None, "gone": now is None, "since": False, **more})


def test_a_long_change_is_cut_and_says_how_much_more_there_is() -> None:
    before = "".join(f"line {i}\n" for i in range(200))
    after = before.replace("line 50\n", "".join(f"new {i} {'x' * 90}\n" for i in range(60)))
    said = changes_shown.shown([_change("a.py", before, after)], width=80, height=24, whole=lambda f: f"/diff {f}")
    lines = said.splitlines()
    assert max(map(len, lines)) <= 80 and len(lines) == 19 and lines[-1] == "     ... 55 more lines. /diff a.py shows all of it.", said
    whole = changes_shown.shown([_change("a.py", before, after)], width=80, height=24, whole=str, cut=False)
    assert whole.count("x" * 60) == 60 and "new 59" in whole and "more line" not in whole
    prose = _change("a.md", f"{'word ' * 40}old end\n{'z' * 90}\n", f"{'word ' * 40}new end\n{'z' * 90}\n")
    said = changes_shown.shown([prose], width=80, height=24, whole=str)
    assert "old end" in said and "new end" in said and f"{'z' * 67} ..." in said and max(map(len, said.splitlines())) <= 80  # the change stands at the end of its line


def test_every_kind_of_change_has_words() -> None:
    def said(*changes: changes_shown.Change) -> str:
        return changes_shown.shown(changes, width=80, height=24, whole=lambda f: f"/diff {f}")

    assert said(_change("a", None, "x\n")) == "a: new, 1 line\n     1 + x"
    assert said(_change("a", "x\n", None)).startswith("a: deleted, 1 line")
    assert said(_change("b", "x\n", "x\n", was="a")) == "b: moved from a"
    assert "Only the ends of its lines differ." in said(_change("a", "x\r\n", "x\n")) and "It is empty." in said(_change("a", None, ""))
    assert said(_change("a", None, None, new=False, gone=False)) == "a: changed. It is no text, so it is not shown."
    assert said(_change("a", "x\n", "y\n", since=True)).startswith("a: 1 line added and 1 line removed. Changed again since, by you or another program")
    assert "\x1b" not in said(_change("a\x1b[2K", "x\n", "\x1b[31mred\n"))
    many = said(*(_change(f"f{i}.py", "x\n", "y\n") for i in range(30)))
    assert "30 files, too many to show at once. /diff FILE shows one." in many and "f29.py: 1 line added and 1 line removed" in many and "+ y" not in many


# --- the model ---

def test_the_model_can_be_changed(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # noqa: F811
    from kvlink.studio import servers

    other = Texts()
    monkeypatch.setattr(servers, "ports_here", lambda: [])
    monkeypatch.setattr(servers, "settings_file", lambda: tmp_path / "servers.json")
    servers.settings_file().write_text(json.dumps({"servers": [{"name": "Other", "address": other.url, "model": "m"}, {"name": "Away", "address": "http://127.0.0.1:9", "model": "gone"}]}))
    try:
        texts.says, other.says = ["FROM-THE-FIRST"], ["FROM-THE-OTHER"]
        said = window(ws, texts, "/load calc.py", "One?", "/model", "/model other", "Two?", "/model gone", "/model nobody", "/model 9", "/model")
        assert "Local models (> answers now):" in said and f"(Other, {other.url}): runs" in said and "gone  (Away, http://127.0.0.1:9): off" in said
        assert "m answers from now on. The loaded file goes along as text." in said or "m answers as before. The loaded file goes along as text." in said
        assert f"Questions now go to {other.url}, on this computer." in said and len(texts.asked) == len(other.asked) == 1
        assert "FROM-THE-FIRST" in json.dumps(other.asked[0]) and "return a - b" in json.dumps(other.asked[0])
        assert "No model server answers at http://127.0.0.1:9." in said and "No model in the list fits nobody." in said and "There is no number 9 in the list." in said
        assert servers.remembered(ws)[0].get("address") == other.url or "KVLINK_STATE_DIR" not in os.environ
    finally:
        other.server.shutdown()
        other.server.server_close()


# --- killed in the middle ---

@pytest.mark.parametrize("how", ["window", "one question"])
def test_a_killed_program_loses_neither_the_question_nor_what_was_done(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch, how: str) -> None:  # noqa: F811
    monkeypatch.setenv("KVLINK_STATE_DIR", str(ws.parent / "state"))  # the same for the program and for this test (conftest)
    waits = f"sleep 77.{os.getpid()}"
    texts.says = ["I repair it. " + REPAIR, "Now I try it. " + call("run_command", command=f"touch begun; {waits}"), "Going on."]
    t = Terminal(ws, texts) if how == "window" else None
    p = t.p if t else subprocess.Popen(
        [sys.executable, "-m", "kvlink.os_core.cli", "chat", "--workspace", str(ws), "--backend", texts.url, "-p", "Repair add"], stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={**os.environ, "PYTHONPATH": str(Path(cli.__file__).parents[2])}, start_new_session=True)
    try:
        if t:
            t.until(lambda: "kvdeck>" in t.said)
            t.types("Repair add")
            t.until((ws / "begun").exists)
        else:
            from test_starts import until

            until((ws / "begun").exists, 90)
        p.send_signal(signal.SIGKILL)
        p.wait(30)
    finally:
        p.kill()
        p.wait()
        if t:
            os.close(t.fd)
        subprocess.run(["pkill", "-f", waits], check=False)
    said = window(ws, texts, "/diff", "Go on", "/undo", more=("-c",))
    flat = " ".join(said.split())
    assert "This conversation goes on: 1 question so far, the last: Repair add" in said
    assert "KVDeck was ended in the middle of the last answer. Until then it had changed calc.py." in flat and f"Next came `touch begun; {waits}`. Whether it ran" in flat
    asked = json.dumps(texts.asked[-1]["messages"])
    assert "Repair add" in asked and "I repair it." in asked and "it had changed calc.py" in asked and "The person did not stop it" in asked
    assert "calc.py: 1 line added and 1 line removed" in said and "Taken back: calc.py." in said and (ws / "calc.py").read_text() == CODE
    assert "or /undo takes back" in flat
    k = page(ws, texts)
    try:
        going_on.Lines(k)  # it is taken in once
        turns = [t for thr in k.threads.values() for t in thr["turns"]]
        assert [t["user"] for t in turns] == ["Repair add", "Go on"] and turns[0]["receipt"]["taken_back"] == ["calc.py"]
    finally:
        k.close()


def test_what_was_taken_back_of_a_broken_answer_is_said(ws: Path, texts: Texts) -> None:  # noqa: F811
    texts.says = [REPAIR, "Done."]
    window(ws, texts, "Repair add")
    k = page(ws, texts)
    talk = talks.all_of(k)[0].id
    turn = k.threads[talk]["turns"][-1]
    turn["receipt"]["stopped"] = {"files": ["calc.py"], "ended": True, "done": "Until then it had changed calc.py."}
    k.time_machine.set_answer(turn["id"], turn["assistant"], turn["receipt"])
    k.close()
    assert 'Say "go on", or /undo takes back what the answer changed.' in " ".join(window(ws, texts, more=("-c",)).split())
    said = " ".join(window(ws, texts, "/undo", "/new", "/talks 1").split())
    assert 'You have taken back since what it changed. Say "go on".' in said and "or /undo" not in said


def test_a_new_window_names_the_answer_that_broke_off(ws: Path, texts: Texts) -> None:  # noqa: F811
    window(ws, texts, "First question?")
    k = page(ws, texts)
    tid = talks.all_of(k)[0].id
    lines = going_on.Lines(k)
    lines._put(tid, lines._turn({"question": "Second question?", "kind": "coding_agent", "since": 4e9}, "", {"ended": True}), "Second question?")
    k.close()
    said = " ".join(window(ws, texts, "/talks 1").split())
    assert "KVDeck was ended in the middle of its answer to: Second question?" in said and "/talks 1 goes on there" in said
    assert 'KVDeck was ended in the middle of the last answer. Say "go on".' in said


# --- the first screen ---

def test_a_stranger_reads_where_it_is_and_what_will_happen(ws: Path, texts: Texts) -> None:  # noqa: F811
    said = window(ws, texts, "/help")
    first = said[:said.index("kvdeck> ")]
    assert f"Project: {ws}" in first.replace("\n", " ").replace("  ", " ") or str(ws) in first.replace("\n", "")
    flat = " ".join(first.split())
    assert "runs commands without asking" in flat and "/undo takes it back" in flat and "/settings commands ask" in flat and "% full" not in flat
    assert max(map(len, said[len(first):].splitlines())) <= 100  # what counts where there is no terminal
    ours = re.compile(r"brick|\bbus\b|\bmount|\bW0\b|\bT[0-4]\b|steer|SessionTree|kvcore|round=", re.I)
    assert not ours.search(said.replace(str(ws), "")), said
    again = window(ws, texts, "One?")
    assert "runs commands without asking" in " ".join(again[:again.index("kvdeck> ")].split())  # still nothing was asked before
    later = window(ws, texts)
    assert "runs commands without asking" not in " ".join(later.split()) and "/talks shows the earlier ones" in later


def test_without_a_model_server_the_first_line_says_so(ws: Path) -> None:  # noqa: F811
    out = io.StringIO()
    assert cli.run_chat_launcher(["--workspace", str(ws), "--backend", "http://127.0.0.1:9"], stdin=io.StringIO(), stdout=out) == 2
    said = out.getvalue()
    assert said.startswith("Tried http://127.0.0.1:9 and no model server answered.") and "CANARY" not in said and said.endswith("The chat was not started.\n")

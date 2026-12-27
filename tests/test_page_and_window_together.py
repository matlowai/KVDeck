"""Two KVDecks on one project, the page and the window of `kvdeck chat`: what one writes, takes out or changes counts for the other, and nothing comes back.

Real kernels and one real store, a pretended model. Most tests have both kernels in this program; the last ones have two programs."""
from __future__ import annotations

import io
import json
import os
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from kvlink.os_core import cli
from kvlink.studio import cloud_chat, going_on, old_answers, second_look, stopping, talks
from kvlink.studio.kernel import CONVERSATION_GONE, StudioKernel
from test_chat_studio_agent import CODE, REPAIR, call, page, ws  # noqa: F401
from test_chat_studio_window import Terminal, studios, window  # noqa: F401
from test_cuts import cut
from test_graph_forgets_hidden import hide
from test_stop_answer import until
from test_terminal_conversation import Texts, texts  # noqa: F401


def opened(ws: Path, texts: Texts) -> StudioKernel:  # noqa: F811
    k = page(ws, texts)
    k.lines = going_on.Lines(k)  # type: ignore[attr-defined]
    return k


@pytest.fixture()
def two(ws: Path, texts: Texts) -> Iterator[tuple[Any, Any]]:  # noqa: F811
    a, b = opened(ws, texts), opened(ws, texts)
    yield a, b
    a.close()
    b.close()


def ask(k: Any, tid: str, question: str, stops: Callable[[str, Any], None] = lambda *_: None) -> None:
    with k.lines.begin(stopping.Answer(tid), question, "coding_agent") as line:
        for event in k.run_coding_agent_turn(question, thread_id=tid, auto_approve_writes=True, auto_approve_commands=True):
            line.say(*event)
            stops(event[0], line)


def asked(k: Any, tid: str) -> list[str]:
    return [t["user"] for t in (k.threads.get(tid) or {}).get("turns", [])]


def begun(k: Any, texts: Texts, n: int = 3) -> str:  # noqa: F811
    """A conversation with Q0?, Q1?, ... and ANSWER-0, ANSWER-1, ..."""
    tid = k.create_thread(title="New Chat", select=False)["id"]
    texts.says = [f"ANSWER-{i}" for i in range(20)]
    for i in range(n):
        ask(k, tid, f"Q{i}?")
    return tid


def sent(texts: Texts) -> str:  # noqa: F811
    return json.dumps(texts.asked[-1]["messages"])


def stored(k: Any, tid: str) -> list[str]:
    return [t["user"] for t in k.time_machine.load_all_threads([tid]).get(tid, {"turns": []})["turns"]]


def after_a_start(ws: Path, texts: Texts, look: Callable[[StudioKernel], Any]) -> Any:  # noqa: F811
    k = opened(ws, texts)
    try:
        return look(k)
    finally:
        k.close()


def an_ended_program() -> dict[str, Any]:
    p = subprocess.Popen([sys.executable, "-c", ""])
    p.wait()
    return {"pid": p.pid, "started": "1"}


def note(k: Any, tid: str, question: str = "Killed?", answer: str = "ans_x", **more: Any) -> Path:
    """As a program leaves it that was killed in the middle of an answer."""
    file = k.lines._folder / f"{answer}.json"
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps({"id": answer, "thread_id": tid, "question": question, "kind": "coding_agent", "since": time.time(), "text": "T", "behind": [], "stored": True,
                                "by": an_ended_program(), **more}))
    return file


# --- a project of an earlier version, whose numbers have gaps ---

def with_a_gap(k: Any, tid: str) -> None:
    """Between its questions one had failed: it took a number and was never stored."""
    k.time_machine._conn.execute("UPDATE turn_frames SET turn_index = 2 WHERE thread_id = ? AND turn_index = 1", (tid,))
    k.time_machine._conn.commit()


def test_a_failed_question_that_is_asked_again_takes_no_good_answer_along(ws: Path, texts: Texts) -> None:  # noqa: F811
    old = opened(ws, texts)
    tid = begun(old, texts, 2)
    with_a_gap(old, tid)
    old.close()
    k = opened(ws, texts)
    with k.lines.begin(stopping.Answer(tid), "Again?", "coding_agent") as line:
        line.error = "no server"
    assert asked(k, tid) == stored(k, tid) == ["Q0?", "Q1?", "Again?"]
    ask(k, tid, "Again?")
    assert asked(k, tid) == stored(k, tid) == ["Q0?", "Q1?", "Again?"] and "stopped" not in k.threads[tid]["turns"][-1]["receipt"]
    k.close()


def test_new_answers_come_after_the_others_also_in_an_older_project(ws: Path, texts: Texts) -> None:  # noqa: F811
    old = opened(ws, texts)
    tid = begun(old, texts, 2)
    old.time_machine._conn.execute("UPDATE turn_frames SET turn_index = 6 WHERE turn_index = 1")
    old.time_machine._conn.commit()
    old.close()
    k = opened(ws, texts)
    for q in "XYZ":
        ask(k, tid, q)
    k.close()
    assert after_a_start(ws, texts, lambda k: asked(k, tid)) == ["Q0?", "Q1?", "X", "Y", "Z"]


def test_going_back_and_a_fork_in_an_older_project_take_what_stands_there(ws: Path, texts: Texts) -> None:  # noqa: F811
    old = opened(ws, texts)
    tid = begun(old, texts, 3)
    old.time_machine._conn.execute("UPDATE turn_frames SET turn_index = turn_index + 4 WHERE turn_index > 0")
    old.time_machine._conn.commit()
    old.close()
    k = opened(ws, texts)
    child = k.fork_thread(tid, turn_count=2)["id"]
    assert asked(k, child) == stored(k, child) == ["Q0?", "Q1?"]
    k.rewind_thread(tid, 2)
    assert asked(k, tid) == stored(k, tid) == ["Q0?", "Q1?"]
    k.undo_event()
    assert asked(k, tid) == stored(k, tid) == ["Q0?", "Q1?", "Q2?"]
    k.close()


# --- deleted, cut back, renamed ---

def test_what_is_deleted_on_the_page_stays_deleted(two: tuple[Any, Any], ws: Path, texts: Texts) -> None:  # noqa: F811
    a, b = two
    tid = begun(a, texts)
    talks.take_in(b)
    assert len(asked(b, tid)) == 3
    a.delete_thread(tid)
    b._persist_thread_context(tid)  # as /new does first
    talks.take_in(a)
    n = len(texts.asked)
    with pytest.raises(RuntimeError, match=CONVERSATION_GONE):
        ask(b, tid, "More?")
    talks.take_in(a)
    assert tid not in a.threads and tid not in b.threads and len(texts.asked) == n and stored(a, tid) == []
    assert after_a_start(ws, texts, lambda k: tid in k.threads) is False


def test_an_answer_whose_conversation_is_deleted_meanwhile_does_not_bring_it_back(two: tuple[Any, Any], texts: Texts) -> None:  # noqa: F811
    a, b = two
    tid = begun(a, texts)
    talks.take_in(b)
    ask(b, tid, "More?", lambda *_: a.delete_thread(tid) if tid in a.threads else None)
    talks.take_in(a)
    talks.take_in(b)
    assert tid not in a.threads and tid not in b.threads
    assert a.time_machine._conn.execute("SELECT COUNT(*) FROM turn_frames WHERE thread_id = ?", (tid,)).fetchone()[0] == 0
    assert not list(b.lines._folder.glob("*.json"))


def test_what_an_agent_has_put_aside_stays_there_and_comes_back_whole(two: tuple[Any, Any], texts: Texts) -> None:  # noqa: F811
    a, b = two
    tid = begun(a, texts)
    talks.take_in(b)
    ask(b, tid, "More?", lambda *_: a.delete_thread(tid, aside=True) if tid in a.threads else None)  # it is just being answered in the window
    for k in two:
        talks.take_in(k)
        assert tid not in k.threads
    assert [row["id"] for row in a.conversations_aside()] == [tid]
    a.undo_event()
    talks.take_in(b)
    assert asked(a, tid) == asked(b, tid) == ["Q0?", "Q1?", "Q2?", "More?"]


class Typed(io.StringIO):
    """Lines that a person types in the window. A function between them is what happens on the page meanwhile."""

    def __init__(self, *steps: Any) -> None:
        super().__init__()
        self.steps = list(steps)

    def readline(self, *_: Any) -> str:
        while self.steps:
            step = self.steps.pop(0)
            if not callable(step):
                return f"{step}\n"
            step()
        return ""

    def __iter__(self) -> Iterator[str]:
        return iter(self.readline, "")


def typed(ws: Path, texts: Texts, *steps: Any) -> str:  # noqa: F811
    out = io.StringIO()
    assert cli.main(["chat", "--workspace", str(ws), "--backend", texts.url, "--no-tui"], stdin=Typed(*steps, "/quit"), stdout=out) == 0
    return out.getvalue()


@pytest.mark.parametrize("then", ["/new", "More?", "/quit", "/talks"])
def test_the_window_says_that_its_conversation_was_deleted(ws: Path, texts: Texts, then: str) -> None:  # noqa: F811
    p = opened(ws, texts)
    texts.says = ["ANSWER-0", "ANSWER-1", "ANSWER-2"]
    seen: list[str] = []

    def delete() -> None:
        p.lines.look()
        seen.append(next(t for t, x in p.threads.items() if x["turns"]))
        p.delete_thread(seen[0])

    said = typed(ws, texts, "My secret question?", delete, then, *(["More?"] if then == "More?" else []))
    p.lines.look()
    assert seen[0] not in p.threads and after_a_start(ws, texts, lambda k: seen[0] in k.threads) is False
    if then == "More?":
        flat = " ".join(said.split())
        assert "This conversation was deleted on the page. Your question was not sent. If you ask it again, it begins a new conversation." in flat
        assert len(texts.asked) == 2 and "My secret question?" not in sent(texts) and [t.name for t in talks.all_of(p)] == ["More?"]
    if then == "/new":
        assert "This conversation was deleted on the page. New conversation." in said and "goes back to it" not in said
    if then == "/talks":
        assert "There is no conversation in this project yet." in said
    p.close()


def test_what_was_cut_back_on_the_page_is_not_sent_by_the_window(two: tuple[Any, Any], texts: Texts) -> None:  # noqa: F811
    a, b = two
    tid = begun(a, texts)
    talks.take_in(b)
    a.rewind_thread(tid, 1)
    ask(b, tid, "More?")
    assert "ANSWER-0" in sent(texts) and "ANSWER-1" not in sent(texts) and "ANSWER-2" not in sent(texts)
    talks.take_in(a)
    assert asked(a, tid) == asked(b, tid) == ["Q0?", "More?"]
    a.undo_event()  # what was asked since stays
    talks.take_in(b)
    assert asked(a, tid) == asked(b, tid) == stored(a, tid) == ["Q0?", "Q1?", "Q2?", "More?"]


def both_answer(a: Any, b: Any, tid: str) -> None:
    """Both questions begin before either answer is there."""
    first, second = (k.lines.begin(stopping.Answer(tid), q, "coding_agent") for k, q in ((a, "A?"), (b, "B?")))
    x, y = first.__enter__(), second.__enter__()
    with stopping.becomes(x.turn_id):  # each has a thread of its own in the real program
        for event in a.run_coding_agent_turn("A?", thread_id=tid):
            x.say(*event)
    first.__exit__(None, None, None)
    with stopping.becomes(y.turn_id):
        for event in b.run_coding_agent_turn("B?", thread_id=tid):
            y.say(*event)
    second.__exit__(None, None, None)


def test_going_back_after_two_answers_at_once(two: tuple[Any, Any], texts: Texts) -> None:  # noqa: F811
    a, b = two
    tid = begun(a, texts)
    talks.take_in(b)
    both_answer(a, b, tid)
    talks.take_in(a)
    talks.take_in(b)
    assert asked(a, tid) == asked(b, tid) == stored(a, tid) == ["Q0?", "Q1?", "Q2?", "A?", "B?"]
    a.rewind_thread(tid, 4)
    b.time_machine.set_meta("x", "1")
    talks.take_in(a)
    talks.take_in(b)
    assert asked(a, tid) == asked(b, tid) == stored(a, tid) == ["Q0?", "Q1?", "Q2?", "A?"]


def test_the_name_the_pin_and_the_files_of_the_page_stay(two: tuple[Any, Any], ws: Path, texts: Texts) -> None:  # noqa: F811
    a, b = two
    for name in ("one", "two", "three"):
        (ws / f"{name}.py").write_text(f"{name.upper()} = 1\n")
    tid = begun(a, texts)
    for k in two:  # both have it open
        talks.take_in(k)
        k.select_thread(tid)
        k.mount_file("one.py")
        k._persist_thread_context(tid)
    a.rename_thread(tid, "My name for it")
    a.pin_thread(tid)
    a.mount_file("two.py")
    a._persist_thread_context(tid)
    ask(b, tid, "More?")
    row = a.time_machine.load_all_threads([tid])[tid]
    assert (row["title"], row["pinned"], row["mounted_brick_ids"]) == ("My name for it", True, ["one.py", "two.py"])
    assert b.threads[tid]["title"] == "My name for it"
    b.mount_file("three.py")  # now both have changed the list
    b.evict_brick("one.py", actor="human")
    b._persist_thread_context(tid)
    talks.take_in(a)
    a._persist_thread_context(tid)
    assert after_a_start(ws, texts, lambda k: k.threads[tid]["mounted_brick_ids"]) == ["two.py", "three.py"]


def test_the_window_opens_a_conversation_with_the_files_that_the_page_has_loaded_since(ws: Path, texts: Texts) -> None:  # noqa: F811
    (ws / "other.py").write_text("OTHER = 1\n")
    p = opened(ws, texts)
    tid = begun(p, texts, 1)
    p.select_thread(tid)

    def load() -> None:
        p.mount_file("other.py")
        p._persist_thread_context(tid)

    said = typed(ws, texts, "/talks", load, "/talks 1", "/files")
    assert "The files of this conversation are loaded now: other.py." in said
    p.close()


def test_the_notes_of_the_model_go_along(two: tuple[Any, Any], texts: Texts) -> None:  # noqa: F811
    """Also out again, with the answers that the page has taken back."""
    a, b = two
    tid = begun(a, texts, 1)
    for k in two:
        talks.take_in(k)
        k.select_thread(tid)
    def noting(k: Any, question: str, words: str) -> None:
        """The model writes it down in the middle of its answer."""
        left = [words]
        ask(k, tid, question, lambda *_: k.commit_turn(turn_index=1, turn_summary="looked", keep_facts=[left.pop()]) if left else None)

    noting(a, "More?", "NOTE-OF-THE-PAGE")
    noting(b, "More?", "NOTE-OF-THE-WINDOW")
    ask(a, tid, "And now?")
    assert "NOTE-OF-THE-PAGE" in sent(texts) and "NOTE-OF-THE-WINDOW" in sent(texts)
    a.rewind_thread(tid, 1)
    ask(b, tid, "And now?")
    assert "NOTE-OF" not in sent(texts)
    noting(b, "Look?", "OWN-NOTE")
    ask(b, tid, "Once more?")
    assert "OWN-NOTE" in sent(texts) and "NOTE-OF" not in sent(texts)


def test_a_fork_stands_there_once(two: tuple[Any, Any], texts: Texts) -> None:  # noqa: F811
    a, b = two
    tid = begun(a, texts)
    child = a.fork_thread(tid)["id"]
    b.time_machine.set_meta("x", "1")
    talks.take_in(a)
    talks.take_in(b)
    assert asked(a, child) == asked(b, child) == ["Q0?", "Q1?", "Q2?"]


@pytest.mark.parametrize("fork", [False, True])
def test_a_lane_that_was_taken_back_does_not_return(two: tuple[Any, Any], texts: Texts, fork: bool) -> None:  # noqa: F811
    a, b = two
    tid = begun(a, texts, 1)
    a.select_thread(tid)
    a.mount_file("calc.py")

    def promoted() -> str:
        run = a.run_swarm_fanout("Lane?", [{"id": "a", "brick_ids": [x["id"] for x in a.active_bricks if x.get("file")]}])
        return a.promote_swarm_lane(run["run_id"], "a", fork_thread=fork)["thread_id"]

    there = promoted()
    assert asked(a, there) == stored(b, there) == ["Q0?", "Lane?"]
    a.undo_event()
    talks.take_in(b)
    b.time_machine.set_meta("x", "1")
    talks.take_in(a)
    assert stored(b, tid) == asked(a, tid) == asked(b, tid) == ["Q0?"] and (there in a.threads) == (there in b.threads) == (not fork)
    if fork:
        a.select_thread(tid)
        there = promoted()
        ask(b, there, "Goes on?")  # then it is not part of that step any more
        talks.take_in(a)
        a.undo_event()
        assert asked(a, there) == stored(b, there) == ["Q0?", "Lane?", "Goes on?"]


def test_the_state_is_read_in_the_middle_of_a_delete(two: tuple[Any, Any], texts: Texts) -> None:  # noqa: F811
    a, b = two
    tid = begun(a, texts)
    really = a.time_machine.delete_thread

    def slow(gone: str) -> None:
        b.time_machine.set_meta("x", "2")
        talks.take_in(a)
        really(gone)

    a.time_machine.delete_thread = slow
    a.delete_thread(tid)
    talks.take_in(a)
    assert tid not in a.threads


def test_what_is_only_in_memory_stays(two: tuple[Any, Any], texts: Texts) -> None:  # noqa: F811
    """As an answer of a cloud service on its older way, which is never stored."""
    a, b = two
    tid = begun(a, texts, 1)
    a.threads[tid]["turns"].append({"id": "turn_only", "user": "Only here?", "assistant": "Yes.", "receipt": {}, "ts": time.time()})
    talks.take_in(b)
    ask(b, tid, "More?")
    talks.take_in(a)
    assert asked(a, tid) == ["Q0?", "Only here?", "More?"]


def test_undo_on_the_page_is_known_in_the_window(two: tuple[Any, Any], ws: Path, texts: Texts) -> None:  # noqa: F811
    a, b = two
    tid = a.create_thread(title="New Chat", select=False)["id"]
    texts.says = [REPAIR, "I changed it.", "Second."]
    ask(a, tid, "Repair")
    talks.take_in(b)
    assert a.agent_runs.undo(a.threads[tid]["turns"][-1]["receipt"]["run"])["ok"] and (ws / "calc.py").read_text() == CODE
    ask(b, tid, "And now?")
    assert "taken back what this answer changed in: calc.py" in sent(texts)


def test_the_version_that_is_chosen_on_the_page_counts_in_the_window(two: tuple[Any, Any], texts: Texts) -> None:  # noqa: F811
    a, b = two
    tid = begun(a, texts, 1)
    talks.take_in(b)
    second_look.keep(a, tid, a.threads[tid]["turns"][0]["id"], {"texts": ["ANSWER-0", "THE-SECOND"], "shown": 1, "files": [], "behind": []})
    ask(b, tid, "More?")
    assert "THE-SECOND" in sent(texts) and "ANSWER-0" not in sent(texts)


# --- killed in the middle ---

def test_two_starts_at_once_take_a_broken_answer_in_once(two: tuple[Any, Any], texts: Texts, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    a, b = two
    tid = begun(a, texts)
    talks.take_in(b)
    note(a, tid)
    note(a, "", "Before its conversation was made?", "ans_y", stored=False)
    gate, put = threading.Barrier(2), going_on.Lines._put

    def together(self: Any, *args: Any, **more: Any) -> None:
        gate.wait(30)
        put(self, *args, **more)

    monkeypatch.setattr(going_on.Lines, "_put", together)
    both = [threading.Thread(target=k.lines._take_in) for k in two]
    for t in both:
        t.start()
    for t in both:
        t.join(60)
    talks.take_in(a)
    talks.take_in(b)
    for k in two:
        every = [q for t in k.threads for q in asked(k, t)]
        assert every.count("Killed?") == every.count("Before its conversation was made?") == 1 and "Killed?" in asked(k, tid)
    assert not list(a.lines._folder.glob("*.json")) and stored(a, tid).count("Killed?") == 1


def test_killed_after_the_answer_was_stored(ws: Path, texts: Texts) -> None:  # noqa: F811
    k = opened(ws, texts)
    tid, kept = k.create_thread(title="New Chat", select=False)["id"], {}
    ask(k, tid, "Q0?", lambda name, line: kept.update({line._note: line._note.read_text()}))
    (file, text), = kept.items()
    k.close()
    file.write_text(json.dumps({**json.loads(text), "by": an_ended_program()}))
    for _ in range(2):
        turns = after_a_start(ws, texts, lambda k: k.threads[tid]["turns"])
        assert [t["user"] for t in turns] == ["Q0?"] and "stopped" not in turns[0]["receipt"] and not file.exists()


def test_an_open_page_shows_the_question_of_a_window_that_was_killed(two: tuple[Any, Any], texts: Texts) -> None:  # noqa: F811
    a, b = two
    tid = begun(a, texts, 1)
    note(b, tid)
    a.lines.look()
    assert asked(a, tid) == stored(a, tid) == ["Q0?", "Killed?"]


def test_what_another_program_answers_now_is_left_alone(two: tuple[Any, Any], texts: Texts) -> None:  # noqa: F811
    a, b = two
    tid = begun(a, texts, 1)
    with a.lines.begin(stopping.Answer(tid), "Runs?", "coding_agent") as line:
        b.lines.look()
        assert asked(b, tid) == ["Q0?"] and line._note.exists() and b.lines.elsewhere() == {tid}
    b.lines.look()
    assert asked(b, tid) == ["Q0?", "Runs?"] and b.lines.elsewhere() == set()


@pytest.mark.parametrize("answered", [False, True], ids=["no answer", "an answer"])
def test_a_store_that_is_held_by_another_program_loses_nothing(two: tuple[Any, Any], ws: Path, texts: Texts, answered: bool) -> None:  # noqa: F811
    a, _ = two
    tid = begun(a, texts, 1)
    a.time_machine._conn.execute("PRAGMA busy_timeout=100")
    held = sqlite3.connect(a.time_machine_path, isolation_level=None, check_same_thread=False)

    def hold(name: str = "", _: Any = None) -> None:
        if not held.in_transaction and name in ("", "token", "content"):
            held.execute("BEGIN IMMEDIATE")

    if answered:
        with pytest.raises(sqlite3.OperationalError):
            ask(a, tid, "Lost?", hold)
    else:
        with a.lines.begin(stopping.Answer(tid), "Lost?", "coding_agent") as line:
            hold()
            line.error = "no server"
    assert held.in_transaction and asked(a, tid) == ["Q0?", "Lost?"] and stored(a, tid) == ["Q0?"]
    kept, = a.lines._folder.glob("*.json")
    text = kept.read_text()
    held.execute("ROLLBACK")
    held.close()
    a.lines.look()  # it is tried again
    assert stored(a, tid) == ["Q0?", "Lost?"] and not kept.exists() and asked(a, tid) == ["Q0?", "Lost?"]
    a.time_machine.delete_frames(tid, [a.threads[tid]["turns"][-1]["id"]])  # or this KVDeck ends before that
    kept.write_text(json.dumps({**json.loads(text), "by": an_ended_program()}))
    turn = after_a_start(ws, texts, lambda k: k.threads[tid]["turns"][-1])
    assert turn["user"] == "Lost?" and (turn["assistant"] == "ANSWER-1" and "stopped" not in turn["receipt"] if answered else turn["receipt"]["stopped"]["error"] == "no server")


def test_undo_is_only_offered_if_it_can_do_it(ws: Path, texts: Texts) -> None:  # noqa: F811
    """The page was open first, so the steps of the window went with it."""
    p, w = opened(ws, texts), opened(ws, texts)
    tid, kept = w.create_thread(title="New Chat", select=False)["id"], {}
    texts.says = [REPAIR, "Done."]
    ask(w, tid, "Repair", lambda name, line: kept.update(json.loads(line._note.read_text())) if name == "tool_result" else None)
    w.rewind_thread(tid, 0)
    note(p, tid, **{**kept, "by": an_ended_program()})
    w.close()
    said = " ".join(typed(ws, texts, "/talks 1", "/undo").split())
    assert "Until then it had changed calc.py." in said and "or /undo takes back" not in said
    assert "/undo cannot take back what it changed: another KVDeck was open on this project" in said and (ws / "calc.py").read_text() != CODE
    p.close()


# --- what a model hears of it ---

@pytest.mark.parametrize("how", ["command", "write", "renamed"])
@pytest.mark.parametrize("away", ["hidden", "cut", "forgotten"])
def test_no_model_gets_the_name_or_the_words_of_a_file_that_is_away_now(ws: Path, texts: Texts, how: str, away: str) -> None:  # noqa: F811
    """A real run, whose note is kept as a kill leaves it. The person may see all of it."""
    words = "the merger is on Friday"
    a = opened(ws, texts)
    tid, kept = a.create_thread(title="New Chat", select=False)["id"], {}
    texts.says = [call("write_file", path="plan.txt", content=f"{words}\nThe rest.\n") if how == "write" else call("run_command", command=f"printf '{words}\\nThe rest.\\n' > plan.txt"), "Done."]
    ask(a, tid, "Write it", lambda name, line: kept.update(json.loads(line._note.read_text())) if name == "tool_result" else None)
    assert "Friday" in json.dumps(kept) and kept["behind"] == []
    a.rewind_thread(tid, 0)
    note(a, tid, **{**kept, "text": "I write it.", "by": an_ended_program()})
    a.close()
    b = opened(ws, texts)
    texts.says = []
    ask(b, tid, "Before?")
    assert "Until then it had changed plan.txt" in sent(texts) and "Friday" not in sent(texts)  # the command is not told in any case
    name = "plan.txt"
    if how == "renamed":
        b.list_files(actor="human")
        (ws / name).rename(ws / "later.txt")
        name = "later.txt"
        b.list_files(actor="human")
    if away == "hidden":
        hide(b, locked_paths=[name])
    else:
        brick = b.mount_file(name)["brick"]["id"]
        cut(b, words, name) if away == "cut" else b.forget_brick(brick)
    b.select_thread(b.create_thread(title="Other", select=False)["id"])  # so that nothing is loaded and named because of that
    b.active_bricks = [x for x in b.active_bricks if x.get("file") != name]
    b.vault_bricks.clear()
    talks_so_far = [m["content"] for m in cloud_chat._so_far(b, tid, b.model_view(tid))[0]]
    ask(b, tid, "Next?")
    agent = sent(texts)
    list(b.stream_chat("Next?", thread_id=tid, enable_tools=False))
    chat = sent(texts)
    list(b.stream_chat("Next?", thread_id=tid, context_mode="legacy", enable_tools=False))
    linear = sent(texts)
    for said in (agent, chat, linear, json.dumps(talks_so_far)):
        about = said[said.index("Write it"):]
        assert "Friday" not in about and "plan.txt" not in about and "later.txt" not in about, about[:900]
        assert (old_answers.WITHHELD in about) == (away == "hidden") and ("Until then it had changed 1 file" in about) == (away != "hidden"), about[:900]
    state = json.dumps(next(t for t in b.get_state(actor="agent", view=b.model_view(tid))["threads"] if t["id"] == tid)["turns"][0])
    assert "Friday" not in state
    mark = b.threads[tid]["turns"][0]["receipt"]["stopped"]
    assert "plan.txt" in mark["done"] and (how == "write" or words in mark["done"])
    b.close()


# --- two programs ---

PAGE = """
import json, sys, threading
from pathlib import Path
from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.server import create_server
http = create_server(port=0, workspace=Path(sys.argv[1]), adapter_override=OpenAIFallbackAdapter(base_url=sys.argv[2]))
print(json.dumps([http.server_port, http.kernel.guardrails.human_token]), flush=True)
http.serve_forever(0.02)
"""


class Page:
    """The page's server, as a program of its own, asked as the page asks it."""

    def __init__(self, ws: Path, server: Any) -> None:  # noqa: F811
        self.p = subprocess.Popen([sys.executable, "-c", PAGE, str(ws), server.url], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                  env={**os.environ, "PYTHONPATH": str(Path(cli.__file__).parents[2])})
        assert self.p.stdout is not None
        while not (line := self.p.stdout.readline()).startswith("["):
            assert self.p.poll() is None, "the page's server has ended"
        self.port, token = json.loads(line)
        self.headers = {"Content-Type": "application/json", "X-Studio-Human-Token": token, "Host": f"127.0.0.1:{self.port}"}

    def __call__(self, path: str, body: Any = None, how: str = "POST") -> str:
        import http.client

        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=90)
        c.request("GET" if body is None else how, f"/api/studio/{path}", None if body is None else json.dumps(body), self.headers)
        reply = c.getresponse()
        out = reply.read().decode()
        assert reply.status == 200, out[:500]
        c.close()
        return out

    def talks(self) -> dict[str, list[str]]:
        return {t["id"]: [x["user"] for x in t["turns"]] for t in json.loads(self("state"))["threads"] if t["turns"]}

    def ask(self, tid: str, question: str) -> None:
        self("chat", {"message": question, "thread_id": tid, "context_mode": "legacy"})


def test_page_and_window_as_two_programs(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """They answer in turn, the page goes back and deletes, the window is killed in the middle of an answer."""
    monkeypatch.setenv("KVLINK_STATE_DIR", str(ws.parent / "state"))
    waits = f"sleep 76.{os.getpid()}"
    page_, t = Page(ws, texts), Terminal(ws, texts)

    def in_the_window(line: str, there: str) -> None:
        before = len(t.said)
        t.types(line)
        t.until(lambda: there in " ".join(t.said[before:].split()) and t.said.rstrip().endswith("kvdeck>"))

    try:
        t.until(lambda: "kvdeck>" in t.said)
        texts.says = ["ANSWER-W1", "ANSWER-P1", "ANSWER-W2", "ANSWER-P2", "ANSWER-W3"]
        in_the_window("Window one?", "ANSWER-W1")
        (tid, _), = page_.talks().items()
        page_.ask(tid, "Page one?")
        assert "ANSWER-W1" in sent(texts)
        in_the_window("Window two?", "ANSWER-W2")
        assert "ANSWER-P1" in sent(texts)
        page_.ask(tid, "Page two?")
        assert "ANSWER-W2" in sent(texts) and page_.talks() == {tid: ["Window one?", "Page one?", "Window two?", "Page two?"]}
        page_("threads/rewind", {"thread_id": tid, "turn_index": 1})
        in_the_window("Window three?", "ANSWER-W3")
        assert "ANSWER-W1" in sent(texts) and not any(f"ANSWER-{x}" in sent(texts) for x in ("P1", "W2", "P2"))
        assert page_.talks() == {tid: ["Window one?", "Window three?"]}
        page_("threads/delete", {"thread_id": tid})
        n = len(texts.asked)
        in_the_window("Window four?", "This conversation was deleted on the page. Your question was not sent.")
        assert len(texts.asked) == n and page_.talks() == {}
        texts.says = ["I repair it. " + REPAIR, "Now I try it. " + call("run_command", command=f"touch begun; {waits}")]
        t.types("Window five?")
        t.until((ws / "begun").exists)
        t.p.send_signal(signal.SIGKILL)
        t.p.wait(30)
        until(lambda: list(page_.talks().values()) == [["Window five?"]], 30)  # at once, without a new start
        (new, _), = page_.talks().items()
        texts.says = ["ANSWER-P3"]
        page_.ask(new, "Page three?")
        assert "it had changed calc.py" in sent(texts) and "touch begun" not in sent(texts)
        page_.p.send_signal(signal.SIGKILL)
        page_.p.wait(30)
        said = window(ws, texts, "/talks")
        assert "2 questions" in said and "Window five?" in said and "Window one?" not in said
    finally:
        for p in (page_.p, t.p):
            p.kill()
            p.wait()
        os.close(t.fd)
        subprocess.run(["pkill", "-f", waits], check=False)

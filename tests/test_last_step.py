"""How a run of tools ends: no fixed number of rounds, and an answer at the end. Pretended models, no network, no GPU."""
from __future__ import annotations

import io
import json
import os
import pty
import select
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterator

import pytest

from kvlink.os_core import cli
from kvlink.os_core.runtime import KVOSRuntime
from kvlink.studio import last_step
from kvlink.studio.agent_policy import CodingAgentRunner

from test_limits_studio import Model, call, studio  # noqa: F401

SAME, ROOM = last_step.WHY[last_step.SAME], last_step.WHY[last_step.ROOM]
NOTES = 40


@pytest.fixture()
def notes(studio: Any) -> Any:  # noqa: F811
    ws, make = studio
    for i in range(NOTES):
        (ws / f"n{i:02}.md").write_text(f"The code is CODE{i:02}X.\n")
    return ws, make


def read(i: int) -> str:
    return call("read_workspace_file", path=f"n{i:02}.md")


def test_the_chat_of_studio_reads_forty_files_one_by_one(notes: Any) -> None:
    ws, make = notes
    k = make([*map(read, range(NOTES)), "All read."])
    done = list(k.stream_chat("Read all notes"))[-1][1]["turn"]
    assert done["assistant"].endswith("All read.") and "Stopped" not in done["assistant"] and "last_step" not in done["receipt"]
    assert [i for i in range(NOTES) if f"CODE{i:02}X" not in k.adapter.asked[-1]] == [] and "LAST STEP" not in str(k.adapter.asked)


@pytest.mark.parametrize("mode", ["legacy", "kv_os"])
def test_the_same_call_again_and_again_ends_with_an_answer(notes: Any, mode: str) -> None:
    ws, make = notes
    k = make([read(1), read(2), read(2), read(2), "CODE02X. The first note is missing."])
    done = list(k.stream_chat("Read", context_mode=mode))[-1][1]["turn"]
    assert len(k.adapter.asked) == 5 and done["assistant"] == "CODE02X. The first note is missing." and done["receipt"]["last_step"] == "same_call"
    assert SAME in k.adapter.asked[-1] and "say what" in k.adapter.asked[-1] and "CODE02X" in k.adapter.asked[-1]
    assert "read_workspace_file(path)" in k.adapter.asked[-2] and "read_workspace_file(path)" not in k.adapter.asked[-1]


def test_who_calls_even_then_is_told_to_have_stopped(notes: Any) -> None:
    ws, make = notes
    k = make([read(1)])
    events = list(k.stream_chat("Read"))
    assert len(k.adapter.asked) == 4 and sum(e == "tool_call" for e, _ in events) == 3
    assert f"(Stopped: {SAME}. The last tool call was not run.)" in events[-1][1]["turn"]["assistant"]


def test_a_call_whose_result_changes_goes_on(notes: Any) -> None:
    ws, make = notes
    k = make([*[read(1)] * 6, "Done."])
    n = 0
    for e, _ in k.stream_chat("Watch n01.md"):
        if e == "tool_result":
            n += 1
            (ws / "n01.md").write_text(f"Now it is {n}.\n")
    assert n == 6 and "LAST STEP" not in str(k.adapter.asked)


@pytest.mark.parametrize("mode", ["legacy", "kv_os"])
def test_without_room_for_more_it_answers_with_what_it_has(notes: Any, mode: str) -> None:
    ws, make = notes
    for i in range(NOTES):
        (ws / f"n{i:02}.md").write_text(f"The code is CODE{i:02}X.\n" + "word " * 4_000)
    k = make([*map(read, range(NOTES))], window=120_000)
    real = Model.stream_completion

    def answer(self: Any, *a: Any, **kw: Any) -> Iterator[dict[str, Any]]:
        if "LAST STEP" in str(kw["messages"]):
            self.replies.insert(0, "Some notes are missing.")
        yield from real(self, *a, **kw)

    k.adapter.stream_completion = answer.__get__(k.adapter)
    done = list(k.stream_chat("Read all notes", context_mode=mode))[-1][1]["turn"]
    assert done["receipt"]["last_step"] == "no_room" and done["assistant"] == "Some notes are missing."
    assert ROOM in k.adapter.asked[-1] and 3 < len(k.adapter.asked) < 20 and all(len(a) // 4 < 120_000 - 65_536 for a in k.adapter.asked)


def test_a_number_that_a_caller_names_still_holds(notes: Any) -> None:
    ws, make = notes
    k = make([read(1), read(2), "Two of forty."])
    done = list(k.stream_chat("Read all", max_rounds=3))[-1][1]["turn"]
    assert done["assistant"] == "Two of forty." and done["receipt"]["last_step"] == "round_limit" and len(k.adapter.asked) == 3


def test_what_counts_as_the_same() -> None:
    def rounds(*results: Any, args: Any = lambda i: {"path": "a"}) -> list[bool]:
        r = last_step.Repeats()
        return [r.again([("read", args(i), res)]) for i, res in enumerate(results)]

    assert rounds("x", "x", "x") == [False, False, True] and rounds("x", "x", "y", "x", "x") == [False] * 5
    assert rounds("x", "x", "x", args=lambda i: {"path": i}) == [False] * 3
    assert rounds(*({"out": f"3 failed in 0.1{i}s", "wall_ms": i} for i in range(3)))[-1]  # the clock is no news
    assert not rounds(*({"out": f"{i} failed in 0.1s"} for i in range(3)))[-1]
    both = last_step.Repeats()
    assert [both.again([("read", {}, "x"), ("bash", {}, i)]) for i in range(4)] == [False] * 4  # something new came besides
    assert not last_step.Repeats().again([])


# The terminal


def look(i: int) -> str:
    return call("read", path=f"n{i:02}.md")


def terminal(ws: Path, replies: list[str], **how: Any) -> tuple[Any, Any, str]:
    model = Model(replies)
    rt = KVOSRuntime(ws, model, offline=True, enable_time_machine=False, state_dir=ws.parent / "terminal", **how)
    out = io.StringIO()
    try:
        cli.run_one_shot(rt, "Read all notes", stdout=out)
        return model, rt.session_tree.head, out.getvalue()
    finally:
        rt.close()


def test_the_terminal_reads_forty_files_one_by_one(notes: Any) -> None:
    model, kept, seen = terminal(notes[0], [*map(look, range(NOTES)), "All read."])
    assert kept.assistant_text == "All read." and "CODE39X" in model.asked[-1] and "No more tool calls" not in seen


def test_the_terminal_ends_a_circle_with_an_answer(notes: Any) -> None:
    model, kept, seen = terminal(notes[0], [look(1), look(2), look(2), look(2), "Two of forty."])
    assert kept.assistant_text == "Two of forty." and len(model.asked) == 5 and f"No more tool calls: {SAME}" in seen
    last = model.asked[-1].partition("### USER REQUEST")[2]
    assert SAME in last and "CODE02X" in last and "CODE01X" in last and "AVAILABLE KV-OS TOOLS" in model.asked[-2] and "AVAILABLE KV-OS TOOLS" not in last


def test_the_terminal_says_when_even_then_no_answer_came(notes: Any) -> None:
    model, kept, seen = terminal(notes[0], [look(1)])
    assert len(model.asked) == 4 and f"(Stopped after 3 rounds of tool calls, before a final answer: {SAME}." in seen
    assert "Stopped after 3 rounds" in kept.assistant_text and "<tool_call>" not in kept.assistant_text


def test_calls_that_cannot_be_read_end_too(notes: Any) -> None:
    broken = "<tool_call>{broken</tool_call>"
    model, kept, _ = terminal(notes[0], [broken, broken, broken, "I could not look."])
    assert kept.assistant_text == "I could not look." and len(model.asked) == 4 and last_step.WHY[last_step.UNREADABLE] in model.asked[-1]


def test_a_word_of_the_person_starts_the_count_anew(notes: Any) -> None:
    ws, _ = notes
    model = Model([*[look(1)] * 5, "Done."])
    rt = KVOSRuntime(ws, model, offline=True, enable_time_machine=False, state_dir=ws.parent / "terminal")
    try:
        for ev in rt.run_agent_loop("Read"):
            if ev["type"] == "tool_call" and ev["round"] == 3:
                rt.steer("Once more, please.")
        assert len(model.asked) == 6 and rt.session_tree.head.assistant_text == "Done." and "LAST STEP" not in str(model.asked)
    finally:
        rt.close()


STOPPED_BY_ESC = """
import sys, time
from kvlink.os_core.runtime import KVOSRuntime
from kvlink.os_core.tui import KVDeckTUI
from test_limits_studio import Model

class Slow(Model):
    def stream_completion(self, *a, **kw):
        if "onward" in str(kw["messages"]):
            yield {"type": "content", "delta": "Second answer."}
            return
        for i in range(400):
            yield {"type": "content", "delta": f"word{i} "}
            time.sleep(0.05)

rt = KVOSRuntime(sys.argv[1], Slow(["x"]), offline=True, enable_time_machine=False, no_session=True)
KVDeckTUI(rt, ansi=False, force_stdlib=True).run_repl()
print("KEPT", [n.assistant_text[-45:] for n in rt.session_tree.branch_path() if n.user_text])
"""


@pytest.mark.skipif(sys.platform == "win32", reason="needs a terminal of Unix")
def test_esc_stops_the_answer_in_a_real_terminal(tmp_path: Path) -> None:
    here = Path(__file__).resolve().parent
    ours, theirs = pty.openpty()
    env = {**os.environ, "PYTHONPATH": f"{here.parent}{os.pathsep}{here}", "TERM": "dumb"}
    p = subprocess.Popen([sys.executable, "-c", STOPPED_BY_ESC, str(tmp_path)], stdin=theirs, stdout=theirs, stderr=theirs, env=env, start_new_session=True,
                         preexec_fn=lambda: __import__("fcntl").ioctl(0, __import__("termios").TIOCSCTTY, 0))
    os.close(theirs)
    seen = ""

    def until(what: str) -> None:
        nonlocal seen
        end = time.monotonic() + 20
        while what not in seen:
            assert select.select([ours], [], [], max(0.0, end - time.monotonic()))[0], seen
            try:
                seen += os.read(ours, 4096).decode(errors="replace")
            except OSError:
                break
        assert what in seen, seen

    try:
        until("kvdeck> ")
        os.write(ours, b"Count.\n")
        until("word3 ")
        os.write(ours, b"\x1b")
        until("steer (blank to stay idle)>")
        assert "word300" not in seen
        os.write(ours, b"\nonward\n")
        until("Second answer.")
        os.write(ours, b"/quit\n")
        until("KEPT")
        until("Second answer.']")
        assert "The person stopped this answer here.]" in seen.partition("KEPT")[2]
    finally:
        p.kill()
        p.wait()
        os.close(ours)


# The coding agent


def test_the_clock_stands_still_while_a_question_is_open(notes: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, make = notes
    k = make([call("run_command", command="echo one"), call("run_command", command="echo two"), "Both ran."])
    real, waits = k.request_tool_approval_blocking, []

    def yes_after_a_while(tool: str, args: Any, timeout_s: float = 60.0) -> bool:
        waits.append(timeout_s)
        threading.Timer(1.4, lambda: [(a.update(status="approved"), a["_event"].set()) for a in k.pending_approvals.values()]).start()
        return real(tool, args, timeout_s=timeout_s)

    monkeypatch.setattr(k, "request_tool_approval_blocking", yes_after_a_while)
    done = list(CodingAgentRunner(k, timeout_s=2.0, interactive_approvals=True).run("Say both"))[-1][1]
    assert [e["ok"] for e in done["tool_events"]] == [True, True] and done["ok"] and not done["timed_out"] and done["final_text"] == "Both ran."
    assert done["wall_s"] > 2.8 and min(waits) >= 2.0  # each question may stay open as long as a turn

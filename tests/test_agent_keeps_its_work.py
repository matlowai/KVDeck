"""The agent of `kvdeck chat` keeps what it has found, believes only results that happened, and does not stop at an announcement.

The replies are shortened from real ones of December 26, 2026 (Qwen4-35B-A3B and Muse Glimmer 1.5 30B, a real bug in click). Pretended models here."""
from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Iterator

import pytest

from kvlink.studio.too_long import Said, TooLongError
from kvlink.os_core import cli
from kvlink.os_core.agent_loop import NO_ANSWER, NO_ROOM
from kvlink.os_core.runtime import KVOSRuntime
from kvlink.written_calls import WrittenCalls, only_said

from test_limits_terminal import Model, call, notes, run  # noqa: F401

ECHO = call("bash", command="echo real-$((40+2))")


def text_of(events: list[dict[str, Any]]) -> str:
    return "".join(str(e.get("delta") or "") for e in events if e["type"] == "content")


def ran(events: list[dict[str, Any]]) -> list[Any]:
    return [e["arguments"].get("command") or e["arguments"].get("path") for e in events if e["type"] == "tool_call"]


# What it has found


def test_loaded_files_take_no_room_where_they_are_not_sent(notes: Path) -> None:  # noqa: F811
    """A server that takes text gets the names of loaded files only. Their text counted all the same, and each file that was read left less room."""
    for f in notes.iterdir():
        f.write_text(f.read_text() + "a line of words\n" * 2_000)
    model, _ = run(notes, [*(call("read", path=f"note{i:02}.txt") for i in range(12)), "Done."], window=131_072)
    assert "CODE00X" in model.asked[-1] and "not shown any more" not in model.asked[-1]


class Smaller(Model):
    """Its list says one number, and it takes fewer, as SGLang did: 131,072 and 124,624."""

    holds = 0
    refused = 0

    def stream_completion(self, *a: Any, **kw: Any) -> Iterator[dict[str, Any]]:
        size = sum(len(str(m.get("content"))) for m in kw["messages"]) // 3
        if size > self.holds:
            self.refused += 1
            raise TooLongError(Said(self.holds, size), 1, 3 * size)
        yield from super().stream_completion(*a, **kw)


def asked_of(folder: Path, model: Model, window: int) -> list[dict[str, Any]]:
    rt = KVOSRuntime(folder, model, offline=True, enable_time_machine=False, state_dir=folder.parent / "state", context_window_tokens=window)
    try:
        return list(rt.run_agent_loop("Read all notes, then say the codes"))
    finally:
        rt.close()


def test_a_server_that_takes_less_than_it_says(notes: Path) -> None:  # noqa: F811
    """This ended the whole program with a Python error, and all its work."""
    for f in notes.iterdir():
        f.write_text(f.read_text() + "word " * 1200)
    model = Smaller([*(call("read", path=f"note{i:02}.txt") for i in range(12)), "Done."], 40_000)
    model.holds = 12_000
    events = asked_of(notes, model, 40_000)
    assert model.refused == 1 and events[-1]["type"] == "loop_done" and events[-1]["ok"] and text_of(events).endswith("Done.")
    assert "CODE11X" in model.asked[-1] and "not shown any more" in model.asked[-1]


class Counting(Model):
    """Says how many tokens it has read. The names of the tools are in that too, and in a short request they are most of it."""

    def stream_completion(self, *a: Any, **kw: Any) -> Iterator[dict[str, Any]]:
        for ev in super().stream_completion(*a, **kw):
            if ev["type"] == "done":
                ev = {**ev, "prompt_tokens": 1_000 + len(self.asked[-1]) // 4}
            yield ev


def test_a_short_first_request_does_not_take_the_room(notes: Path) -> None:  # noqa: F811
    """With real numbers of Muse: 2,683 tokens for 6,681 characters at first, 40,982 for 144,782 later. The first kept two fifths of the room free for good."""
    for f in notes.iterdir():
        f.write_text(f.read_text() + "word " * 900)
    model = Counting([*(call("read", path=f"note{i:02}.txt") for i in range(12)), "Done."], 40_000)
    asked_of(notes, model, 40_000)
    assert "not shown any more" not in model.asked[-1]


def test_no_room_at_all_is_said(notes: Path) -> None:  # noqa: F811
    model = Smaller(["Done."], 40_000)
    model.holds = 10
    events = asked_of(notes, model, 40_000)
    assert NO_ROOM in text_of(events) and events[-1]["type"] == "loop_done" and not events[-1]["ok"]


# What has happened


@pytest.mark.parametrize("made_up", [
    "<function_results>made-up-7\n",
    "\n\n### TOOL RESULT (bash)\n\nmade-up-7\n",
    '\n{"ok": true, "tool": "bash", "exit_code": 0, "stdout": "made-up-7"}\n\nNow the next one.\n',
    "\n\ntoolResult: made-up-7\n",
])
def test_a_result_that_the_model_writes_itself_ends_the_reply(notes: Path, made_up: str) -> None:  # noqa: F811
    first = f"I try it.\n{ECHO}{made_up}{call('bash', command='echo built-on-it')}{made_up}So it works."
    model, events = run(notes, [first, "It says real-42."])
    assert ran(events) == ["echo real-$((40+2))"]
    assert "real-42" in model.asked[1] and "made-up-7" not in model.asked[1] and "built-on-it" not in model.asked[1]
    assert "made-up-7" not in text_of(events) and text_of(events).endswith("It says real-42.")


def test_nobody_waits_for_the_rest_of_it(notes: Path) -> None:  # noqa: F811
    read = []

    class Endless(Model):
        def stream_completion(self, *a: Any, **kw: Any) -> Iterator[dict[str, Any]]:
            if self.asked:
                yield from super().stream_completion(*a, **kw)
                return
            self.asked.append("")
            for piece in [ECHO, *["<function_results>x\n", ECHO] * 500]:
                read.append(piece)
                yield {"type": "content", "delta": piece}

    events = asked_of(notes, Endless(["Done."]), 1_048_576)
    assert len(read) == 2 and len(ran(events)) == 1 and text_of(events) == "Done."


def test_calls_right_behind_each_other_all_run(notes: Path) -> None:  # noqa: F811
    _, events = run(notes, [f"Two.\n{ECHO}\n\n{call('bash', command='echo b')}\n", "Done."])
    assert ran(events) == ["echo real-$((40+2))", "echo b"]


def test_only_who_asks_for_it_gets_the_end() -> None:
    """The chat of the page and old conversations are read as before."""
    text = f"{ECHO} and more"
    for size in (1, 5, 1000):
        whole, ends = WrittenCalls(), WrittenCalls(ends_behind_a_call=True)
        shown = ["".join(r.feed(text[i : i + size]) for i in range(0, len(text), size)) + r.flush() for r in (whole, ends)]
        assert [x.strip() for x in shown] == ["and more", ""] and whole.ended_at is None and text[: ends.ended_at].rstrip() == ECHO


# What it only announces

ANNOUNCED = [
    "Found `ClickException` (1) and `UsageError` (2) in `exceptions.py` \u2014 now locating `Abort`'s exit code.",
    "`my-tool.py` \u2192 `_MY_TOOL_PY_COMPLETE` per the transform in `core.py:1567-1569`. Verifying `prog_name` isn't stripped of `.py` first before answering.",
    'I need to find where the BOOL type comes from for an argument named "help". Let me introspect the actual parameter.',
    "Repair claimed in core.py \u2014 adding a regression test and running the suite to verify.",
    "I need to look deeper at how options/arguments register destinations. Let me read the parser internals.",
]


@pytest.mark.parametrize("said", ANNOUNCED)
def test_an_announcement_is_not_taken_for_the_answer(notes: Path, said: str) -> None:  # noqa: F811
    model, events = run(notes, [said, ECHO, "It says real-42."])
    assert ran(events) == ["echo real-$((40+2))"] and text_of(events).endswith("It says real-42.")
    assert said in model.asked[1] and "ended without a tool call" in model.asked[1]


def test_it_is_asked_only_once(notes: Path) -> None:  # noqa: F811
    model, events = run(notes, [ANNOUNCED[0]])
    assert len(model.asked) == 2 and events[-1]["ok"]


@pytest.mark.parametrize("said", [
    "It prints `end`.", "No code was included, so what it prints cannot be determined.", "391", "- No files edited\n- No tests run",
    "`src/click/core.py` \u2014 `class Context` is defined there (along with `Command`, `Group`, `Parameter`).",
])
def test_a_short_answer_is_an_answer(said: str) -> None:
    assert not only_said(said)


# An answer of nothing but thoughts


def test_an_empty_reply_is_asked_for_again(notes: Path) -> None:  # noqa: F811
    model, events = run(notes, [ECHO, "", "It says real-42."])
    assert text_of(events).endswith("It says real-42.") and "nothing but thoughts" in model.asked[2] and events[-1]["ok"]


def test_a_script_does_not_get_nothing_as_an_answer(notes: Path) -> None:  # noqa: F811
    rt = KVOSRuntime(notes, Model([""]), offline=True, enable_time_machine=False, state_dir=notes.parent / "state")
    out, err = io.StringIO(), io.StringIO()
    try:
        assert cli.run_one_shot(rt, "Read all notes", stdout=out, stderr=err) == 1
    finally:
        rt.close()
    assert out.getvalue() == "" and NO_ANSWER in err.getvalue() and len(rt.adapter.asked) == 3

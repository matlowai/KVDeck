"""Several questions at once on a full card: each takes files off that another one is just about to send.

CPU only. The real Studio and the real client run against the pretended server of test_full_card.py, which refuses a question
with a file that is not on the card, as the real one does.
"""
from __future__ import annotations

import io
import threading
import time
import urllib.error
from typing import Any, Iterator

import pytest

from kvlink.studio.adapters import ServerBusyError

from test_full_card import FILE, NAMES, Server, ask, k  # noqa: F401  (k is a fixture)


class Busy(Server):
    """An answer holds its own copy of the text of its files for a moment."""

    lasts = 0.03

    def begin(self) -> None:
        self.answers, self.gone, self.gate = {}, 0, threading.RLock()

    def used(self) -> int:
        return super().used() + sum(FILE * n for n in list(getattr(self, "answers", {}).values()))

    def post(self, path: str, body: dict, timeout: float = 0) -> tuple[int, dict]:
        for _ in range(40):  # as the real client: it asks again for some seconds, longer than most answers take
            try:
                with self.gate:
                    return super().post(path, body, timeout)
            except ServerBusyError:
                time.sleep(0.01)
        raise ServerBusyError()

    def answer(self, *a: Any, brick_ids: Any = None, messages: Any = (), **kw: Any) -> Iterator[dict]:
        me, ids = object(), list(brick_ids or ())
        time.sleep(0.01)  # the way to the server: others go on meanwhile
        with self.gate:
            if away := [h for h in ids if self.held.get(h, {}).get("tier") != "vram"]:
                self.gone += 1
                code, why = (409, "is offloaded to ram") if away[0] in self.held else (400, "unknown brick_id")
                raise urllib.error.HTTPError("u", code, why, {}, io.BytesIO(why.encode()))  # type: ignore[arg-type]
            self.answers[me] = len(ids)
            self.said.append({"bricks": ids, "messages": [dict(m) for m in messages]})
        try:
            yield {"type": "content", "delta": "ok"}
            time.sleep(self.lasts)
            yield {"type": "done", "finish_reason": "stop"}
        finally:
            with self.gate:
                del self.answers[me]


@pytest.fixture()
def busy(k) -> Any:  # noqa: F811
    k.server.__class__ = Busy
    k.server.begin()
    k.server.pages = 1_100
    k.adapter.stream_completion, k.adapter._post = k.server.answer, k.server.post  # the fixture holds those of the simple server
    return k


def right(events: list[tuple[str, dict]]) -> bool:
    return any(e == "content" and p.get("delta") == "ok" for e, p in events) and any(e == "done" and p.get("ok") is not False for e, p in events)


def test_nobody_gets_an_error_because_of_our_own_moves(busy) -> None:
    out: list[Any] = [None] * 24
    start = threading.Barrier(8)

    def one(i: int) -> None:
        start.wait()
        for n in range(3):
            try:
                out[3 * i + n] = right(ask(busy, f"What does {NAMES[(i + n) % 8]} say?", ephemeral=True))
            except Exception as e:  # noqa: BLE001
                out[3 * i + n] = repr(e)

    threads = [threading.Thread(target=one, args=(i,), daemon=True) for i in range(8)]
    [t.start() for t in threads]
    end = time.monotonic() + 100
    [t.join(max(0.0, end - time.monotonic())) for t in threads]
    assert out == [True] * 24
    assert busy.server.gone  # it did happen
    assert busy._room_lock.acquire(timeout=1)  # nobody has kept the turn
    busy._room_lock.release()


def lose(k: Any, times: int) -> list[bool]:  # noqa: F811
    """Another question takes a file of the next requests off the card, just before they arrive. Returns who had the turn then."""
    real, seen = k.adapter.stream_completion, []

    def answer(*a: Any, brick_ids: Any = None, **kw: Any) -> Iterator[dict]:
        free: list[bool] = []
        other = threading.Thread(target=lambda: free.append(k._room_lock.acquire(blocking=False)) or (free[0] and k._room_lock.release()))
        other.start()
        other.join()
        seen.append(not free[0])
        if len(seen) <= times:
            raise urllib.error.HTTPError("u", 400, "Bad Request", {}, io.BytesIO(b'unknown brick_id "x" in BrickRegistry'))  # type: ignore[arg-type]
        yield from real(*a, brick_ids=brick_ids, **kw)

    k.adapter.stream_completion = answer
    return seen


def test_after_the_first_loss_it_is_its_turn_and_what_happened_is_still_told(busy) -> None:
    seen = lose(busy, 1)
    events = ask(busy)
    assert seen == [False, True] and right(events)
    assert sum(e == "mount" for e, _ in events) == 2  # as before, one for every try
    assert [e for e, _ in events].index("content") > max(n for n, (e, _) in enumerate(events) if e == "mount")


def test_a_loss_at_the_last_try_does_not_end_the_question(busy, monkeypatch) -> None:
    calls = []
    real = busy.adapter.stream_completion

    def answer(*a: Any, brick_ids: Any = None, **kw: Any) -> Iterator[dict]:
        calls.append(1)
        if len(calls) < 3:
            raise ServerBusyError()
        if len(calls) == 3:
            raise urllib.error.HTTPError("u", 409, "Conflict", {}, io.BytesIO(b"is offloaded to ram"))  # type: ignore[arg-type]
        yield from real(*a, brick_ids=brick_ids, **kw)

    busy.adapter.stream_completion = answer
    assert right(ask(busy)) and len(calls) == 4


def test_a_file_that_somebody_else_takes_every_time_ends_in_the_error_and_gives_the_turn_back(busy) -> None:
    seen = lose(busy, 99)
    with pytest.raises(urllib.error.HTTPError):
        ask(busy)
    assert len(seen) <= 4
    got = []
    other = threading.Thread(target=lambda: got.append(busy._room_lock.acquire(timeout=1)) or busy._room_lock.release())
    other.start()
    other.join()
    assert got == [True]


def test_the_coding_agent_has_its_turn_too(busy) -> None:
    seen = lose(busy, 1)
    events = list(busy.run_coding_agent_turn("say ok", auto_approve_writes=True))
    assert seen[:2] == [False, True] and not any(e == "error" for e, _ in events)
    assert busy.server.said


def free_for_others(k: Any) -> bool:  # noqa: F811
    got: list[bool] = []
    other = threading.Thread(target=lambda: got.append(k._room_lock.acquire(timeout=0.5)) or (got[0] and k._room_lock.release()))
    other.start()
    other.join()
    return got[0]


@pytest.mark.parametrize("who", ["chat", "agent"])
def test_the_turn_is_over_as_soon_as_the_answer_begins(busy, who) -> None:
    lose(busy, 1)
    real, begun = busy.adapter.stream_completion, []

    def answer(*a: Any, brick_ids: Any = None, **kw: Any) -> Iterator[dict]:
        for n, event in enumerate(real(*a, brick_ids=brick_ids, **kw)):
            if n:  # the first one has been taken, and somebody wants the next
                begun.append(free_for_others(busy))
            yield event

    busy.adapter.stream_completion = answer
    list(busy.stream_chat("hello", context_mode="kv_os") if who == "chat" else busy.run_coding_agent_turn("say ok", auto_approve_writes=True))
    assert begun and all(begun)


def test_storing_is_not_given_up_because_others_move_files(busy, monkeypatch) -> None:
    busy.server.pages = 100_000  # nothing is aside, else the question has its turn anyway
    real, seen = busy._sync_kv, []

    def moved(*a: Any, **kw: Any) -> Any:
        got: list[bool] = []
        other = threading.Thread(target=lambda: got.append(busy._room_lock.acquire(blocking=False)) or (got[0] and busy._room_lock.release()))
        other.start()
        other.join()
        seen.append(not got[0])
        if got[0]:  # another question can move files, and does
            raise RuntimeError("Studio bus changed while extracting the Helios plan")
        return real(*a, **kw)

    monkeypatch.setattr(busy, "_sync_kv", moved)
    assert right(ask(busy)) and seen == [False, False, False, True]

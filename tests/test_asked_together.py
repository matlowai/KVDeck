"""Several questions at the same moment on a card that is nearly full.

CPU only. The real Studio and the real client run against the pretended server of test_full_card.py. Here it also holds what a
running answer holds on the real one: one copy of the text of its files, shared by all that go with the same files, a state, and its own text.
"""
from __future__ import annotations

import threading
import time
from typing import Any, Iterator

import pytest

from kvlink.studio import asked, stopping
from kvlink.studio.adapters import ServerBusyError
from kvlink.studio.asked import Asked
from kvlink.studio.full_card import Room, Turn

from test_full_card import FILE, NAMES, Server, aside, ask, k, lines, loaded  # noqa: F401  (k is a fixture)

OWN = 60  # pages of its own that an answer really takes here, less than KVDeck reckons


class Many(Server):
    """Answers take a while and hold their pages for so long."""

    lasts = 0.05

    def begin(self) -> None:
        self.running, self.refused, self.most, self.gate = {}, 0, 0, threading.RLock()

    def held_by(self, answers: list) -> int:
        return sum(FILE * len(d) for d in set(answers)) + (FILE + OWN) * len(answers)

    def used(self) -> int:
        return super().used() + self.held_by(list(getattr(self, "running", {}).values()))

    def metrics(self) -> dict:
        with self.gate:
            return {**super().metrics(), "flare_active_requests": len(self.running)}

    def answer(self, *a: Any, brick_ids: Any = None, messages: Any = (), **kw: Any) -> Iterator[dict]:
        me, deck = object(), frozenset(brick_ids or ())
        with self.gate:
            if Server.used(self) + self.held_by([*self.running.values(), deck]) > self.pages:
                self.refused += 1
                raise ServerBusyError()
            self.said.append({"bricks": list(brick_ids or []), "messages": [dict(m) for m in messages]})
            self.running[me] = deck
            self.most = max(self.most, len(self.running))
        try:
            yield {"type": "content", "delta": "ok"}
            time.sleep(self.lasts)
            yield {"type": "done", "finish_reason": "stop"}
        finally:
            with self.gate:
                del self.running[me]


@pytest.fixture()
def many(k) -> Any:  # noqa: F811
    k.server.__class__ = Many
    k.server.begin()
    k.server.pages = 2_400
    k.adapter.stream_completion, k.adapter.metrics = k.server.answer, k.server.metrics  # the fixture holds those of the simple server
    return k


def storing_takes(k: Any, seconds: float) -> None:  # noqa: F811
    k._asked._storings, k._asked._storing_s = 1, seconds


def free(k: Any, pages: int) -> None:  # noqa: F811
    """Others fill the card up to so many pages."""
    k.server.others += k.server.pages - k.server.used() - pages


def together(k: Any, n: int = 8) -> list[list[tuple[str, dict]]]:  # noqa: F811
    start, out = threading.Barrier(n), [[] for _ in range(n)]

    def one(i: int) -> None:
        start.wait()
        out[i] = ask(k, f"question {i}", ephemeral=True)

    threads = [threading.Thread(target=one, args=(i,)) for i in range(n)]
    [t.start() for t in threads]
    [t.join(60) for t in threads]
    return out


def right(events: list[tuple[str, dict]]) -> bool:
    return any(e == "content" and p.get("delta") == "ok" for e, p in events) and not any(e == "error" for e, _ in events)


def test_eight_at_once_on_a_nearly_full_card_are_not_refused_and_nothing_leaves(many) -> None:
    free(many, 900)  # one alone fits with the room for its answer; the eight would need 1,120
    storing_takes(many, 5.0)
    got = together(many)
    assert all(map(right, got)) and many.server.refused == 0
    assert aside(many) == [] and not any(map(lines, got)) and loaded(many) == sorted(NAMES)
    assert many.server.most >= 2  # they do not simply go one after the other


def test_beside_answers_that_run_the_servers_own_number_counts(many) -> None:
    """Every answer that runs holds more than KVDeck knows of. The pages look free, and the server says that they cannot be had."""
    more, simple = 60, many.server.metrics

    def metrics() -> dict:
        with many.server.gate:
            said, hidden = simple(), more * len(many.server.running)
            now = said["flare_free_kv_pages"]
            return {**said, "flare_cached_kv_pages_idle": hidden, "flare_obtainable_kv_pages": now}

    held = many.server.held_by
    many.server.held_by = lambda answers: held(answers) + more * len(many.server.running)
    many.adapter.metrics = metrics
    free(many, 1_000)
    storing_takes(many, 5.0)
    got = together(many)
    assert all(map(right, got)) and many.server.refused == 0 and aside(many) == []


def test_with_room_for_all_nobody_waits(many) -> None:
    many.server.pages, many.server.lasts = 20_000, 1.0
    storing_takes(many, 30.0)
    t = time.monotonic()
    got = together(many)
    assert all(map(right, got)) and many.server.most == 8 and time.monotonic() - t < 20


def test_one_question_alone_waits_for_nothing_and_makes_room_as_before(many, monkeypatch) -> None:
    monkeypatch.setattr(asked.Asked, "need", lambda *a: pytest.fail("nobody else is asking"))
    storing_takes(many, 60.0)
    free(many, 900)
    assert right(ask(many)) and aside(many) == []
    free(many, 600)
    t = time.monotonic()
    told = lines(ask(many))
    assert told and aside(many) and time.monotonic() - t < 30


def test_behind_a_long_answer_files_leave_once_waiting_has_cost_as_much_as_storing_them(many) -> None:
    storing_takes(many, 0.4)
    free(many, 100)  # the copy of the files is there already; its own text and state need 168, so one file has to go
    many._asked.comes("a long one", many._stored_files())
    many._asked.runs("a long one")
    t = time.monotonic()
    events = ask(many)
    assert right(events) and lines(events) and time.monotonic() - t >= 0.4


@pytest.mark.parametrize("asked_before", ["nobody", "myself", "another"])
def test_who_makes_room_makes_it_for_those_too_that_are_about_to_be_sent(many, asked_before: str) -> None:
    free(many, 600)
    if asked_before != "nobody":
        many._asked.comes("me" if asked_before == "myself" else "another", ["a file of its own"])
    many.make_room(key="me")
    n, there = len(loaded(many)), many.server.pages - many.server.used()
    if asked_before == "another":  # a copy each, and 168 beside it
        assert there >= 2 * (n * FILE + 168) and n < 6
    else:  # its copy, and the room for one answer
        assert there >= n * FILE + 400 and n >= 6


def test_the_wait_grows_with_the_files_that_would_have_to_leave_and_is_none_where_nothing_was_measured(many) -> None:
    storing_takes(many, 2.0)
    many._asked.comes("before", many._stored_files())
    many._asked.runs("before")
    waits = []
    for pages in (200, 100, 40):  # 168 are needed, a file that leaves gives 120
        free(many, pages)
        waits.append(many._worth_waiting("me"))
    assert waits == [0, 2.0, 4.0]
    many._asked._storings = 0
    assert many._worth_waiting("me") is None
    many._asked.ends("before")
    assert many._worth_waiting("me") is None


def test_only_files_that_were_really_stored_are_measured(many, monkeypatch) -> None:
    n, real = many._asked._storings, many.adapter.extract_brick
    assert n >= len(NAMES) and many._asked.one_storing > 0

    def new_file(name: str) -> None:
        (many.workspace_root / name).write_text("birch = 1  # it stands by the river\n" * 200, encoding="utf-8")
        many.mount_file(name)
        ask(many)

    new_file("one.py")
    assert many._asked._storings > n
    n = many._asked._storings
    monkeypatch.setattr(many.adapter, "extract_brick", lambda *a, **kw: {**real(*a, **kw), "cached": True})  # as if it were there already
    new_file("two.py")
    assert many._asked._storings == n


def test_an_answer_that_ends_lets_the_next_one_go_at_once(many) -> None:
    storing_takes(many, 30.0)
    free(many, 60)
    many._asked.comes("before", many._stored_files())
    many._asked.runs("before")

    def over() -> None:
        many.server.others -= 1_000
        many._asked.ends("before")

    timer = threading.Timer(0.3, over)
    timer.start()
    t = time.monotonic()
    events = ask(many)
    timer.join()
    assert right(events) and not lines(events) and 0.3 <= time.monotonic() - t < 10


def test_an_agent_that_works_between_two_answers_holds_nobody_up(many) -> None:
    many._asked.comes("agent", ["a"])
    stream = many._opened(iter([{"type": "content"}, {"type": "done"}]), last=False, tries=1, turn=Turn(None), key="agent")
    assert many._asked.beside("me") and many._asked._runs == {"agent"}  # the server counts it from here on
    assert len(list(stream)) == 2 and not many._asked.beside("me")
    many._asked.comes("agent", ["a"])
    stream = many._opened(iter([{"type": "content"}, {"type": "done"}]), last=False, tries=1, turn=Turn(None), key="agent")
    next(stream)
    stream.close()  # stopped in the middle
    assert not many._asked.beside("me")


def test_nobody_is_left_in_the_list_after_an_answer_or_an_error(many) -> None:
    ask(many)
    many.adapter.stream_completion = lambda *a, brick_ids=None, **kw: (_ for _ in ()).throw(RuntimeError("gone"))
    with pytest.raises(RuntimeError, match="gone"):
        ask(many)
    assert many._asked._files == {}


def test_questions_with_the_same_files_share_one_copy() -> None:
    room = Room({"flare_total_kv_pages": 9_000, "flare_free_kv_pages": 9_000, "flare_kv_page_tokens": 64, "flare_snapshot_capacity": 80, "flare_free_snapshots": 79, "flare_snapshot_backing_pages": 100})
    a, each = Asked(), 100 + asked.OWN_TOKENS // 64
    assert a.need("me", "xy", 500, room) == 500 + each
    a.comes("same", "yx")
    assert a.need("me", "xy", 500, room) == 500 + 2 * each  # asked at the same time
    a.runs("same")
    assert a.need("me", "xy", 500, room) == each  # it is there already
    a.comes("other", "xyz")
    assert a.need("me", "xy", 500, room) == 500 + 2 * each  # the copy of the other one is still to come
    a.runs("other")
    a.ends("same")
    assert a.need("me", "xy", 500, room) == 500 + each


@pytest.mark.parametrize("news", ["runs", "ends"])
def test_who_waits_hears_at_once_that_another_answer_runs_or_has_ended(news: str) -> None:
    a = Asked()
    a.comes("other", ["f"])
    timer = threading.Timer(0.2, getattr(a, news), ("other",))
    timer.start()
    t = time.monotonic()
    with a.news() as wait:
        wait(30.0)
    timer.join()
    assert time.monotonic() - t < 15


def test_stop_ends_the_waiting() -> None:
    a, answer = Asked(), stopping.Answer("t")
    threading.Timer(0.2, answer.stop).start()
    t = time.monotonic()
    with stopping.belongs_to(answer), a.news() as wait:
        wait(20.0)
    assert time.monotonic() - t < 10

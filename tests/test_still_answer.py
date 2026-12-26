"""An answer that the server has set aside, because stored files hold every page of the card, goes on or ends with a reason.

CPU only. The real kernel, chat and client run against the pretended server of test_full_card.py. The answers come over a real
connection: words, then only the empty line that Flare writes when nothing has come for a while, until pages are free.
"""
from __future__ import annotations

import contextlib
import functools
import json
import select
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterator

import pytest

from kvlink.studio import full_card
from kvlink.studio.adapters import SET_ASIDE, HeliosAdapter
from kvlink.studio.chat_stream import QUIET, ChatStream

from test_cuts import no_graphics_card  # noqa: F401
from test_full_card import FILE, NAMES, aside, k, lines, loaded  # noqa: F401
from test_full_card_chat import refuses, rt  # noqa: F401

STOOD = full_card.GOES_ON


class Flare:
    """Answers that need `need` free pages for their second half. `active`: names that it says are running."""

    def __init__(self, memory: Any) -> None:
        self.memory, self.need, self.standing, self.active, self.quiet, self.ended = memory, 2 * FILE, set(), [], 0, 0
        self.on_quiet: Any = lambda n: None
        self.fills: Any = 0  # so many pages stay free when the first answer begins
        self.lock = threading.Lock()
        self.together = threading.Barrier(1)  # so many stand before the first empty line is written
        flare = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                pass

            def do_POST(self) -> None:
                name = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["kvlink_agent_id"]
                with flare.lock:
                    if flare.fills is not None:  # the question had room; from now on there is none for the answer
                        flare.memory.others += flare.memory.pages - flare.memory.used() - flare.fills
                        flare.fills = None
                self.send_response(200)
                self.end_headers()
                try:
                    self.say({"choices": [{"index": 0, "delta": {"content": "first half, "}}]})
                    with flare.lock:
                        flare.standing.add(name)
                    flare.together.wait(20)
                    n = 0
                    while flare.pages_free() < flare.need:
                        n += 1
                        assert n < 400, "it stands for ever"
                        self.wfile.write(b":\n\n")
                        self.wfile.flush()
                        flare.quiet += 1
                        flare.on_quiet(n)
                        if select.select([self.connection], [], [], 0.03)[0]:  # the client has gone; Flare sees that at once, too
                            raise ConnectionResetError
                    with flare.lock:
                        flare.standing.discard(name)
                    self.say({"choices": [{"index": 0, "delta": {"content": "second half"}}]})
                    self.say({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
                    self.wfile.write(b"data: [DONE]\n\n")
                except OSError:
                    flare.ended += 1
                finally:
                    with flare.lock:
                        flare.standing.discard(name)

            def say(self, event: dict) -> None:
                self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
                self.wfile.flush()

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.daemon_threads = True
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def pages_free(self) -> int:
        return self.memory.pages - self.memory.used()

    def serve(self, ad: HeliosAdapter, monkeypatch: pytest.MonkeyPatch) -> None:
        metrics = ad.metrics
        monkeypatch.setattr(ad, "metrics", lambda: {**metrics(), SET_ASIDE: len(self.standing)})
        monkeypatch.setattr(ad, "list_active_slots", lambda: {"supported": True, "active": [{"agent_id": a} for a in self.active]})
        monkeypatch.setattr(ad, "base_url", f"http://127.0.0.1:{self.http.server_port}")
        monkeypatch.setattr(ad, "stream_completion", lambda *a, **kw: HeliosAdapter.stream_completion(ad, *a, **kw))


@pytest.fixture()
def flare(k, monkeypatch: pytest.MonkeyPatch) -> Iterator[Flare]:  # noqa: F811
    it = Flare(k.server)
    it.serve(k.adapter, monkeypatch)
    k.server.pages = k.server.used() + 6 * full_card.SPARE_PAGES  # a small card with room, until `fill`
    yield it
    it.http.shutdown()
    it.http.server_close()


def ask(k, text: str = "hello") -> list[tuple[str, dict]]:  # noqa: F811
    return list(k.stream_chat(text, context_mode="kv_os", ephemeral=True))


def words(events: list[tuple[str, dict]]) -> str:
    return "".join(p["delta"] for e, p in events if e == "content")


def test_files_leave_and_the_answer_goes_on_with_one_line(k, flare) -> None:  # noqa: F811
    events = ask(k)
    assert words(events) == "first half, second half"
    told = lines(events)
    assert len(told) == 1 and told[0].startswith("Card full: ") and told[0].endswith(STOOD) and aside(k)
    order = [e if e != "content" else p["delta"] for e, p in events if e in ("content", "card_full")]
    assert order == ["first half, ", "card_full", "second half"]
    assert k.undo_stack[-1]["id"] == k.room_told[-1]["undo_event_id"] and not k.adapter._standing


def test_the_agent_goes_on_too(k, flare) -> None:  # noqa: F811
    events = list(k.run_coding_agent_turn("say hello", context_mode="kv_os", max_rounds=1))
    told = [p["text"] for e, p in events if e == "context_relief" and p.get("action") == "card_full"]
    assert [t for t in told if t.endswith(STOOD)] and "second half" in json.dumps([p for e, p in events if e in ("content", "final", "done")], default=str)


def test_what_is_kept_but_not_loaded_leaves_first(k, flare, monkeypatch) -> None:  # noqa: F811
    for n in NAMES[6:]:
        k.evict_brick(k.ids[n])
    assert len(k._parked) == 2
    monkeypatch.setattr(full_card.Room, "for_answer", lambda room, tokens: 2 * FILE)  # what one file gives back
    events = ask(k)
    assert words(events) == "first half, second half" and not aside(k) and loaded(k) == NAMES[:6]
    assert lines(events) == [full_card.let_go_text()] and len(k._parked) == 1


def test_pinned_and_named_files_stay_and_the_answer_ends_with_the_reason(k, flare) -> None:  # noqa: F811
    for n in NAMES[2:]:
        k.pin_brick(k.ids[n])
    events = ask(k, "compare tree00.py with tree01.py")
    said = words(events)
    assert said.startswith("first half, ") and "second half" not in said and "graphics card is full" in said and "6 pinned" in said and "unpin" in said
    assert loaded(k) == NAMES and not aside(k) and not lines(events)
    time.sleep(0.2)
    assert not flare.standing  # the connection is closed, so the server gives its room back


def test_nothing_ends_while_another_answer_runs(k, flare) -> None:  # noqa: F811
    for n in NAMES:
        k.pin_brick(k.ids[n])
    flare.active = ["somebody"]
    flare.on_quiet = lambda n: n == 8 and setattr(k.server, "others", 0)  # that one ends and gives its room back
    events = ask(k)
    assert words(events) == "first half, second half" and lines(events) == [full_card.WAITS] and not aside(k)


def test_an_answer_of_ours_that_runs_is_not_the_one_that_stands(k, flare, monkeypatch) -> None:  # noqa: F811
    """A stranger's answer stands, and ours is only slow: it reads a long text."""
    monkeypatch.setattr(k.adapter, "list_active_slots", lambda: {"supported": True, "active": [{"agent_id": a} for a in k.adapter.own_answers()]})
    flare.on_quiet = lambda n: n == 8 and setattr(k.server, "others", 0)
    events = ask(k)
    assert words(events) == "first half, second half" and not lines(events) and not aside(k)


@pytest.mark.parametrize("missing", ["number", "list"])
def test_a_server_that_does_not_say_it_is_left_alone(k, flare, monkeypatch, missing) -> None:  # noqa: F811
    if missing == "number":
        metrics = k.adapter.metrics
        monkeypatch.setattr(k.adapter, "metrics", lambda: {n: v for n, v in metrics().items() if n != SET_ASIDE})
    else:
        monkeypatch.setattr(k.adapter, "list_active_slots", lambda: {"supported": False, "active": []})
    flare.on_quiet = lambda n: n == 8 and setattr(k.server, "others", 0)
    events = ask(k)
    assert words(events) == "first half, second half" and not lines(events) and not aside(k)


def test_an_answer_that_flows_asks_the_server_nothing_more(k, flare) -> None:  # noqa: F811
    asked = []
    k.adapter.when_it_stands = lambda *a: asked.append(a)
    seen = []
    k.adapter._stands = lambda *a: seen.append(a)
    flare.need = 0
    assert words(list(k.stream_chat("hello", context_mode="kv_os", ephemeral=True))) == "first half, second half"
    assert not asked and not seen


def test_when_the_numbers_promise_room_but_it_stands_something_leaves_at_the_second_time(k, flare) -> None:  # noqa: F811
    k.server.pages = 60_000
    flare.fills = 20_000
    flare.need = 20_000 + FILE
    events = ask(k)
    assert words(events) == "first half, second half" and len(aside(k)) == 1 and flare.quiet >= 2


def test_several_stand_at_once_and_all_go_on(k, flare) -> None:  # noqa: F811
    got: list[str] = []
    threads = [threading.Thread(target=lambda: got.append(words(ask(k)))) for _ in range(5)]
    [t.start() for t in threads], [t.join(60) for t in threads]
    assert got == ["first half, second half"] * 5 and not k.adapter._standing


def test_if_nothing_can_leave_only_one_ends_and_its_room_does_for_the_others(k, flare) -> None:  # noqa: F811
    for n in NAMES:
        k.pin_brick(k.ids[n])
    flare.together = threading.Barrier(3)
    real = Flare.pages_free
    flare.pages_free = lambda: real(flare) + (2 * FILE if flare.ended else 0)  # type: ignore[method-assign]
    got: list[str] = []

    threads = [threading.Thread(target=lambda: got.append(words(ask(k)))) for _ in range(3)]
    [t.start() for t in threads], [t.join(60) for t in threads]
    whole = [g for g in got if g == "first half, second half"]
    assert len(got) == 3 and len(whole) == 2 and all("graphics card is full" in g for g in got if g not in whole)


def test_the_terminal_chat_goes_on_too(rt, monkeypatch) -> None:  # noqa: F811
    it = Flare(rt.server)
    it.serve(rt.adapter, monkeypatch)
    rt.server.pages = rt.server.used() + 6 * full_card.SPARE_PAGES
    events = list(rt.run_turn("hello"))
    assert "".join(e["delta"] for e in events if e["type"] == "content") == "first half, second half"
    told = [e["text"] for e in events if e["type"] == "card_full"]
    assert STOOD in told[0] and told[0].endswith("/back brings them back.") and rt.room.aside()
    assert not [e for e in events if e["type"] == "told"]
    it.http.server_close()


def test_the_terminal_chat_ends_with_the_reason(rt, monkeypatch) -> None:  # noqa: F811
    it = Flare(rt.server)
    it.serve(rt.adapter, monkeypatch)
    rt.server.pages = rt.server.used() + 6 * full_card.SPARE_PAGES
    rt._pinned.update(rt._mounted)
    from kvlink.studio.cloud_models import BrokeOff

    with pytest.raises(BrokeOff, match="graphics card is full"):
        list(rt.run_turn("hello"))
    it.http.server_close()


def test_only_who_asks_for_it_hears_of_empty_lines() -> None:
    answer = [b":\n", b"\n", b'data: {"choices": [{"delta": {"content": "a"}}]}\n', b"\n", b": keep-alive\n", b"data: [DONE]\n"]
    assert QUIET not in list(ChatStream(answer)) and list(ChatStream(answer, says_quiet=True)).count(QUIET) == 2


def test_when_one_that_stood_has_gone_the_others_count_anew(monkeypatch) -> None:
    """Its pages may be on their way back at that moment, and the next empty line is only milliseconds away."""
    ad = HeliosAdapter(base_url="http://127.0.0.1:9")
    calls: list[tuple[int, bool]] = []
    ad.when_it_stands = lambda times, waits: calls.append((times, waits)) or True
    monkeypatch.setattr(ad, "metrics", lambda: {SET_ASIDE: 2})
    monkeypatch.setattr(ad, "list_active_slots", lambda: {"supported": True, "active": []})
    monkeypatch.setattr(ad, "_open_stream", lambda req, timeout: contextlib.nullcontext(time.sleep(0.01) or b":\n" for _ in range(9)))
    first, last = (ad.stream_completion("m", [{"role": "user", "content": "hello"}]) for _ in range(2))
    for stream in (first, last, first, last):
        assert next(stream) == {"type": "told"}
    assert calls == [(1, False), (1, False), (2, True), (2, False)]  # the last one is the one that may end
    last.close()
    next(first), next(first)
    assert calls[4:] == [(1, False), (2, False)]


def test_the_agents_time_limit_strikes_while_the_server_is_silent(k, flare, monkeypatch) -> None:  # noqa: F811
    """Its empty lines keep the connection alive, so nothing else would ever end this wait."""
    monkeypatch.setattr(k.adapter, "metrics", lambda m=k.adapter.metrics: {**m(), SET_ASIDE: 0})  # it waits for another reason than room
    monkeypatch.setattr(k.adapter, "stream_completion", functools.partial(HeliosAdapter.stream_completion, k.adapter))
    began = time.monotonic()
    events = list(k.run_coding_agent_turn("say hello", context_mode="kv_os", max_rounds=1, timeout_s=1.0))
    assert time.monotonic() - began < 8, "it waited for the server"  # the pretended server gives up after 12 seconds
    assert any(e == "timeout" for e, _ in events)
    stop = time.monotonic() + 5
    while not flare.ended and time.monotonic() < stop:
        time.sleep(0.02)
    assert flare.ended == 1, "the server goes on writing for nobody"

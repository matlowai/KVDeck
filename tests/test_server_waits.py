"""A model server that waits for room itself, and says how much there is.

CPU only. The real client asks a pretended Flare over real connections.
"""
from __future__ import annotations

import contextlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterator

import pytest

from kvlink.studio import adapters, at_once
from kvlink.studio.adapters import HeliosAdapter, ServerBusyError
from kvlink.studio.card_pages import ROOM
from kvlink.studio.cloud_models import BrokeOff
from kvlink.studio.full_card import Room
from kvlink.studio.kernel import StudioKernel

from test_at_once import Asked, k, until, waiting  # noqa: F401  (k is a fixture)

NO_ROOM = {"error": {"type": "server_error", "code": "capacity_exhausted", "message": "20 KV pages needed, 7 can be had"}}
METRICS = "flare_total_kv_pages 1000\nflare_free_kv_pages 300\nflare_cached_kv_pages_idle 800\nflare_kv_page_tokens 64\nflare_active_requests 3\nflare_obtainable_kv_pages 200\n"


class Flare:
    def __init__(self) -> None:
        self.came: list[dict[str, Any]] = []
        self.room: Any = 400  # None: an older server
        self.refuses = 0
        self.events: list[dict[str, Any]] = [
            {"choices": [{"delta": {"content": "yes"}}]}, {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ]
        flare = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                pass

            def send(self, code: int, raw: bytes) -> None:
                self.send_response(code)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path == "/metrics":
                    return self.send(200, METRICS.encode())
                if self.path == "/v1/kv/bricks":
                    arena = {"free_pages": 300} if flare.room is None else {"free_pages": 300, "room_pages": flare.room}
                    rows = [{"brick_id": "a", "tier": "vram", "n_pages": 50, "n_tokens": 3200}]
                    return self.send(200, json.dumps({"bricks": rows, "arena": arena}).encode())
                return self.send(404, b"{}")

            def do_POST(self) -> None:
                flare.came.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                if len(flare.came) <= flare.refuses:
                    return self.send(503, json.dumps(NO_ROOM).encode())
                self.send(200, b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in flare.events) + b"data: [DONE]\n\n")

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.http.serve_forever, daemon=True).start()


@pytest.fixture()
def flare() -> Iterator[Flare]:
    f = Flare()
    yield f
    f.http.shutdown()
    f.http.server_close()


@pytest.fixture()
def ad(flare: Flare) -> HeliosAdapter:
    return HeliosAdapter(base_url=f"http://127.0.0.1:{flare.http.server_port}")


def ask(ad: HeliosAdapter, bricks: Any = ("a",)) -> str:
    said = ad.stream_completion(model_id="qwen4", messages=[{"role": "user", "content": "?"}], brick_ids=list(bricks) or None, tail_only=True, compose_mode="naive_last")
    return "".join(str(e.get("delta") or "") for e in said if e.get("type") == "content")


def test_the_servers_own_count_is_taken_and_nothing_is_added(ad: HeliosAdapter, flare: Flare) -> None:
    said = ad.metrics()
    room = Room(said)
    assert said[ROOM] == 400 and int(room.free) == room.free.card == 400 and room.held_now == 0
    flare.room = None
    room = Room(ad.metrics())  # an older one: all pages without the file and a state for each answer that runs, and its number beside them
    assert ROOM not in ad.metrics() and int(room.free) < 1000 and room.held_now > 0


def test_a_server_that_can_wait_is_asked_once_and_told_how_long(ad: HeliosAdapter, flare: Flare) -> None:
    ad.metrics()
    assert ask(ad) == "yes"
    assert len(flare.came) == 1 and 7.0 < flare.came[0]["kvlink_wait_seconds"] <= sum(adapters.BUSY_PAUSES) == 7.75
    assert flare.came[0]["kvlink_brick_ids"] == ["a"] and flare.came[0]["messages"]
    ask(ad, ())
    assert "kvlink_wait_seconds" not in flare.came[1], "without files there is nothing to join"


def test_when_it_says_no_files_leave_at_once(ad: HeliosAdapter, flare: Flare) -> None:
    ad.metrics()
    flare.refuses = 99
    began = time.monotonic()
    with pytest.raises(ServerBusyError):
        ask(ad)
    assert len(flare.came) == 1 and time.monotonic() - began < 3


def test_an_older_server_is_asked_again_after_pauses(ad: HeliosAdapter, flare: Flare, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(adapters, "BUSY_PAUSES", (0.01, 0.01))
    flare.room, flare.refuses = None, 2
    ad.metrics()
    assert ask(ad) == "yes"
    assert len(flare.came) == 3 and not any("kvlink_wait_seconds" in r for r in flare.came)


def test_a_question_that_waited_for_another_one_has_had_a_part_of_its_time(ad: HeliosAdapter, flare: Flare) -> None:
    ad.metrics()
    with at_once.Reader(ad.one_reads, "text", {4: "key"}) as reader:
        reader.asked_at -= 5
        ask(ad)
        reader.asked_at -= 60
        ask(ad)
    assert 2.0 < flare.came[0]["kvlink_wait_seconds"] <= 2.75 and flare.came[1]["kvlink_wait_seconds"] == 0


@pytest.mark.parametrize("waits", [True, False])
def test_who_waits_behind_a_refused_question_goes_on_when_files_have_made_room(ad: HeliosAdapter, flare: Flare, monkeypatch: pytest.MonkeyPatch, waits: bool) -> None:
    """Else each of them would be refused too, and would move files of its own. With pauses here they go on at once, as before."""
    monkeypatch.setattr(adapters, "BUSY_PAUSES", (0.01,))
    flare.room, flare.refuses = 400 if waits else None, 99
    ad.metrics()
    with at_once.Reader(ad.one_reads, "text", {4: "key"}) as reader:
        with contextlib.suppress(ServerBusyError):
            ask(ad)
        assert reader.over.is_set() is not waits
    assert reader.over.is_set()


def test_no_room_before_the_first_word_is_a_refusal_and_after_it_a_broken_answer(ad: HeliosAdapter, flare: Flare) -> None:
    flare.events = [NO_ROOM]
    with pytest.raises(ServerBusyError):
        ask(ad)
    flare.events = [{"choices": [{"delta": {"content": "half"}}]}, NO_ROOM]
    with pytest.raises(BrokeOff):
        ask(ad)


class FullCard:
    """The numbers say that there is room, but the first question finds no place for its state (others are there). It fits once something has
    left the card, and `back` seconds after that, when the card is done with those pages."""

    def __init__(self, k: StudioKernel, monkeypatch: pytest.MonkeyPatch, limit: float, back: float) -> None:  # noqa: F811
        self.flare, self.back, self.left_at, self.moves = k.flare, back, None, []
        self.waited: dict[str, float] = {}  # question -> seconds behind another question and in the server
        self.refused: list[str] = []
        monkeypatch.setattr(adapters, "BUSY_PAUSES", (limit,))
        self.flare.numbers = METRICS.replace("total_kv_pages 1000", "total_kv_pages 900000").replace("obtainable_kv_pages 200", "obtainable_kv_pages 800000")
        self.flare.arena, self.flare.joins = {"room_pages": 800_000}, self.joins
        post, asks = self.flare.post, k.adapter.one_reads.ask

        def leaves(path: str, body: dict, *more: Any) -> tuple[int, dict]:
            if path in ("/v1/kv/offload", "/v1/kv/evict"):
                self.moves.append((path, list(body.get("brick_ids") or ())))
                self.left_at = self.left_at or time.monotonic()
            return post(path, body, *more)

        def ask(request: Any, **how: Any) -> Any:
            began = time.monotonic()
            reader = asks(request, **how)
            self.more(next(q for q in self.flare.names if q in request["messages"][-1]["content"]), began)
            return reader

        self.flare.post, k.adapter.one_reads.ask = leaves, ask

    def more(self, question: str, began: float) -> None:
        self.waited[question] = self.waited.get(question, 0.0) + time.monotonic() - began

    def joins(self, question: str, body: dict) -> int:
        began = time.monotonic()
        end = began + body["kvlink_wait_seconds"]
        try:
            while self.left_at is None or time.monotonic() < self.left_at + self.back:
                if any(h not in self.flare.held or h in self.flare.parked for h in body["kvlink_brick_ids"]):
                    return 409
                if time.monotonic() >= end:
                    self.refused.append(question)
                    return 503
                time.sleep(0.002)
            return 200
        finally:
            self.more(question, began)


@pytest.mark.parametrize("leaves", ["a loaded file", "a file that is only kept"])
def test_the_first_waits_in_the_server_and_is_refused_with_seven_behind_it(k: StudioKernel, monkeypatch: pytest.MonkeyPatch, leaves: str) -> None:  # noqa: F811
    """Nobody waits longer than the one limit, and what the pages need that have just left. Files are moved once, not once for each."""
    limit, back = 3.0, 0.5
    assert Asked(k, "Q39").right  # from here on every brick has the model's name
    if leaves == "a file that is only kept":
        k.evict_brick(next(b["id"] for b in k.active_bricks if b.get("file") == "three.md"))  # nothing stands behind it
        k.sync_kv()
        assert k.kept.handles()
    k.adapter.one_reads._read.clear()
    k.flare.came.clear()
    k.adapter._server_waits = True
    card = FullCard(k, monkeypatch, limit, back)
    first = Asked(k, "Q00")
    until(lambda: k.flare.came == ["Q00"], "the first has not left")
    others = [Asked(k, f"Q{i:02d}") for i in range(1, 8)]
    until(lambda: waiting(k) == 7, "they do not wait")
    assert first.right and all(o.right for o in others), [o.error for o in (first, *others)]
    print("WAITED", leaves, "refused", card.refused, "moves", len(card.moves), {q: round(t, 2) for q, t in sorted(card.waited.items())})
    assert card.refused == ["Q00"], "the others knew that there was no room, or had no time left for pages on their way"
    assert len(card.moves) == 1, card.moves
    assert max(card.waited.values()) < limit + back + 1.5

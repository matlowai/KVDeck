"""A question that an older model server has let in and that will never get a word is taken back, and files make room for it.

CPU only. The real client asks a pretended Flare over real connections; it writes only the empty line of a server that has nothing to say.
"""
from __future__ import annotations

import json
import select
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterator

import pytest

from kvlink.studio import adapters, full_card
from kvlink.studio.adapters import HeliosAdapter, ServerBusyError
from kvlink.studio.card_pages import ON_ITS_WAY
from kvlink.studio.stopping import Answers, Stopped

from test_cuts import no_graphics_card  # noqa: F401
from test_full_card import NAMES, aside, ask, k, lines, loaded  # noqa: F401  (k is a fixture)
from test_full_card_chat import refuses, rt  # noqa: F401


class Silent:
    """Answers questions only when `may_begin`. Until then an empty line comes now and then, as from Flare after 15 seconds."""

    def __init__(self) -> None:
        self.came, self.gone, self.may_begin, self.lines = 0, 0, lambda: False, 0
        self.on_line: Any = lambda n: None
        self.lock = threading.Lock()
        it = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                pass

            def do_POST(self) -> None:
                self.rfile.read(int(self.headers["Content-Length"]))
                with it.lock:
                    it.came += 1
                self.send_response(200)
                self.end_headers()
                try:
                    while not it.may_begin():
                        self.wfile.write(b":\n\n")
                        self.wfile.flush()
                        with it.lock:
                            it.lines += 1
                            assert it.lines < 2_000, "it waits for ever"
                            it.on_line(it.lines)
                        if select.select([self.connection], [], [], 0.02)[0]:
                            raise ConnectionResetError
                    for event in ({"delta": {"content": "yes"}}, {"delta": {}, "finish_reason": "stop"}):
                        self.wfile.write(b"data: " + json.dumps({"choices": [{"index": 0, **event}]}).encode() + b"\n\n")
                    self.wfile.write(b"data: [DONE]\n\n")
                except OSError:
                    with it.lock:
                        it.gone += 1

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.daemon_threads = True
        threading.Thread(target=self.http.serve_forever, args=(0.01,), daemon=True).start()
        self.url = f"http://127.0.0.1:{self.http.server_port}"


@pytest.fixture()
def silent(monkeypatch: pytest.MonkeyPatch) -> Iterator[Silent]:
    monkeypatch.setattr(adapters, "BUSY_PAUSES", (0.01, 0.01))
    it = Silent()
    yield it
    it.may_begin = lambda: True
    it.http.shutdown()
    it.http.server_close()


WAITS = {"flare_total_kv_pages": 9, "flare_active_requests": 0, "flare_pending_requests": 1}


def question(ad: HeliosAdapter) -> str:
    said = ad.stream_completion(model_id="m", messages=[{"role": "user", "content": "?"}], brick_ids=["a"], tail_only=True, compose_mode="naive_last")
    return "".join(str(e.get("delta") or "") for e in said if e.get("type") == "content")


def test_a_question_that_waits_while_nobody_is_answered_counts_as_refused(silent, monkeypatch) -> None:
    ad = HeliosAdapter(base_url=silent.url)
    monkeypatch.setattr(ad, "metrics", lambda: WAITS)
    with pytest.raises(ServerBusyError):
        question(ad)
    assert silent.came == 1 and not ad._unanswered


@pytest.mark.parametrize("why, more", [
    ("somebody is answered, whose end gives room", {"flare_active_requests": 1}),
    ("it is read already", {"flare_pending_requests": 0}),
    ("pages are on their way", {ON_ITS_WAY: 3}),
    ("the server does not say who is answered", {"flare_active_requests": None}),
])
def test_it_waits_on_as_long_as_something_may_come(silent, monkeypatch, why: str, more: dict) -> None:
    ad = HeliosAdapter(base_url=silent.url)
    monkeypatch.setattr(ad, "metrics", lambda: {n: v for n, v in {**WAITS, **more}.items() if v is not None})
    silent.may_begin = lambda: silent.lines >= 8
    assert question(ad) == "yes" and silent.came == 1, why


def test_between_two_answers_nobody_is_answered_for_a_moment(silent, monkeypatch) -> None:
    ad, looks = HeliosAdapter(base_url=silent.url), []

    def metrics() -> dict:
        looks.append(1)
        return {**WAITS, "flare_active_requests": len(looks) % 2 ^ 1}  # never twice in a row

    monkeypatch.setattr(ad, "metrics", metrics)
    silent.may_begin = lambda: len(looks) >= 8
    assert question(ad) == "yes" and silent.came == 1


def test_a_server_that_says_no_by_itself_is_not_asked(silent, monkeypatch) -> None:
    ad = HeliosAdapter(base_url=silent.url)
    ad._server_waits = True
    monkeypatch.setattr(ad, "metrics", lambda: pytest.fail("one look more"))
    ad.when_it_stands = None
    silent.may_begin = lambda: silent.lines >= 8
    assert question(ad) == "yes"


def test_of_several_that_wait_one_makes_room_for_the_others(silent, monkeypatch) -> None:
    """Its files take a moment to leave, and the others get their empty line meanwhile."""
    monkeypatch.setattr(adapters, "BUSY_PAUSES", (0.01, 60.0))  # nobody sleeps so long here: only the time between two that are taken back
    ad = HeliosAdapter(base_url=silent.url)
    monkeypatch.setattr(ad, "metrics", lambda: WAITS)
    gone_at: list[int] = []

    def may_begin() -> bool:
        if silent.gone and not gone_at:
            gone_at.append(silent.lines)
        return bool(gone_at) and silent.lines > gone_at[0] + 30

    silent.may_begin = may_begin
    got: list[str] = []

    def one() -> None:
        try:
            got.append(question(ad))
        except ServerBusyError:
            got.append("no room")

    threads = [threading.Thread(target=one) for _ in range(4)]
    [t.start() for t in threads], [t.join(60) for t in threads]
    assert sorted(got) == ["no room", "yes", "yes", "yes"]


@pytest.fixture()
def waits(k, silent, monkeypatch) -> Any:  # noqa: F811
    """The simple server of test_full_card.py, whose questions wait until so many pages are free."""
    metrics = k.adapter.metrics
    monkeypatch.setattr(k.adapter, "metrics", lambda: {**metrics(), "flare_active_requests": 0, "flare_pending_requests": 1})
    monkeypatch.setattr(k.adapter, "base_url", silent.url)
    monkeypatch.setattr(k.adapter, "stream_completion", lambda *a, brick_ids=None, **kw: HeliosAdapter.stream_completion(k.adapter, *a, brick_ids=brick_ids, **kw))
    k.server.pages = k.server.used() + 6 * full_card.SPARE_PAGES  # by the numbers there is room, so nothing leaves before
    free = k.server.pages - k.server.used()
    silent.may_begin = lambda: k.server.pages - k.server.used() > free
    return k


def test_files_leave_for_a_question_that_waits_in_vain_and_it_is_answered(waits, silent) -> None:
    events = ask(waits, "hello again")
    assert "".join(p["delta"] for e, p in events if e == "content") == "yes" and silent.came == 2 and silent.gone == 1
    assert len(aside(waits)) == 1 and len(lines(events)) == 1 and lines(events)[0].startswith("Card full: 1 file ")


def test_if_nothing_may_leave_the_person_reads_that_the_card_is_full(waits, silent) -> None:
    for n in NAMES:
        waits.pin_brick(waits.ids[n])
    with pytest.raises(full_card.CardFullError, match="graphics card is full.*8 pinned.*unpin"):
        ask(waits, "hello again")
    assert silent.came == 1 and loaded(waits) == NAMES


def test_a_question_that_was_stopped_meanwhile_is_not_taken_back(monkeypatch) -> None:
    ad, looks, answers = HeliosAdapter(base_url="http://127.0.0.1:9"), [], Answers()
    monkeypatch.setattr(adapters, "BUSY_PAUSES", (0.01, 0.01))
    with answers.begin("t") as answer:
        monkeypatch.setattr(ad, "metrics", lambda: looks.append(1) or answer.stop() or WAITS)
        with pytest.raises(Stopped):
            ad._waits_in_vain()
    assert len(looks) == 1


def told_and_taken_back(asked: list[int], often: int) -> Any:
    """Room was made for the question, and the person was told; then it was taken back after all."""

    def answer(*a: Any, brick_ids: Any = None, **kw: Any) -> Iterator[dict]:
        asked.append(len(brick_ids or ()))
        yield {"type": "told"}
        if len(asked) <= often:
            raise ServerBusyError()
        yield {"type": "content", "delta": "yes"}
        yield {"type": "done", "finish_reason": "stop"}

    return answer


def test_a_question_that_was_told_a_line_is_asked_again_all_the_same(k, monkeypatch) -> None:  # noqa: F811
    asked: list[int] = []
    monkeypatch.setattr(k.adapter, "stream_completion", told_and_taken_back(asked, 1))
    events = ask(k, "hello again")
    assert "".join(p["delta"] for e, p in events if e == "content") == "yes" and len(asked) == 2 and asked[1] < asked[0]
    assert len(aside(k)) == 1 and len(lines(events)) == 1


def test_for_the_last_refusal_no_file_leaves(k, monkeypatch) -> None:  # noqa: F811
    asked: list[int] = []
    monkeypatch.setattr(k.adapter, "stream_completion", told_and_taken_back(asked, 99))
    with pytest.raises(ServerBusyError):
        ask(k, "hello again")
    assert len(asked) == 3 and len(NAMES) - len(aside(k)) == asked[-1] - (asked[0] - len(NAMES))  # all that was sent last is still there


def test_the_terminal_chat_asks_again_too(rt, monkeypatch) -> None:  # noqa: F811
    asked: list[int] = []
    monkeypatch.setattr(rt.adapter, "stream_completion", told_and_taken_back(asked, 1))
    events = list(rt.run_turn("hello"))
    assert "".join(e["delta"] for e in events if e["type"] == "content") == "yes" and len(asked) == 2 and rt.room.aside()


@pytest.mark.parametrize("in_vain", [True, False])
def test_those_that_wait_for_this_one_go_on_only_after_the_looks(silent, monkeypatch, in_vain: bool) -> None:
    """Else they are being answered at the second look, and this one waits for another 15 seconds."""
    ad, seen = HeliosAdapter(base_url=silent.url), []
    monkeypatch.setattr(ad, "metrics", lambda: seen.append("look") or {**WAITS, "flare_active_requests": int(not in_vain)})
    for name in ("goes_slowly", "refused"):
        monkeypatch.setattr(ad.one_reads, name, lambda name=name: seen.append(name))
    silent.may_begin = lambda: "goes_slowly" in seen
    if in_vain:
        with pytest.raises(ServerBusyError):
            question(ad)
        assert seen == ["look", "look", "refused"], "they go on when files have made room"
    else:
        assert question(ad) == "yes" and seen[:2] == ["look", "goes_slowly"]

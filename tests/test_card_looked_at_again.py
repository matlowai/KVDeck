"""An older model server lets a question wait without end that finds no room for its own text. No reckoning of KVDeck may lead there.

CPU only. The real kernel, chat and client run against a pretended server that counts its pages as a real one did in two runs of
December 26, 2026 (WARMIND-Qwen4-35B, limit 29.5 GiB, 46 files of Django): there a question waited for ever with 7 and 57 pages left.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import pytest

from kvlink import host_memory
from kvlink.studio import full_card, stopping
from kvlink.studio.adapters import HeliosAdapter, ServerBusyError
from kvlink.studio.card_pages import ON_ITS_WAY, ROOM, STORED_STATES, STORED_TEXT
from kvlink.studio.full_card import Room
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel

from test_cuts import no_graphics_card  # noqa: F401
from test_full_card import FILE, NAMES, aside, ask, k, lines, loaded  # noqa: F401  (k is a fixture)
from test_full_card_chat import refuses, rt  # noqa: F401
from test_parked_files import Server as Memory

TOTAL, FILES = 8832, 46  # 45 files and the map of the project
SPARE = TOTAL // full_card.SPARE_SHARE  # 1,472 pages are meant to stay free for the answer
OWN = 90 + 147  # what a question took at least beside the joined copy: its own text and one state
# Pages that states keep for good, by the number of stored files, as the server's own number said once the others had gone. The average
# over all places in use says 116 for a file; the first five that left gave 86 each, the eight after them 120.
KEEP = {"D9": ((46, 6832), (41, 6400), (33, 5440), (0, 0)), "D12": ((46, 6701), (42, 6208), (36, 5376), (0, 0))}
PAGES = 23  # of text in a file: they had 1,073 and 1,074 together
FEW = ((46, 6980), (0, 6880))  # states that lie nearly all on the same pages: a file that leaves gives its text and hardly more


class Older(Memory):
    """A server that does not say how much room it has in all, and refuses only what does not fit when the files are joined."""

    def begin(self, keep: tuple[tuple[int, int], ...]) -> None:
        self.keep = keep
        self.total, self.last, self.lies_on_files = 100_000, [], True
        self.beside: list[int] = []  # after each joining: what can still be had
        self.asked, self.running, self.newer, self.late, self.holds = 0, 0, False, 0, 0

    def post(self, path: str, body: dict, timeout: float = 0) -> tuple[int, dict]:
        code, said = super().post(path, body, timeout)
        if path == "/v1/kv/extract":
            size = {"n_tokens": 64 * PAGES, "n_pages": PAGES}
            self.held[body["brick_id"]].update(size)
            said = {**said, **size}
        return code, said

    def text(self) -> int:
        return sum(b["n_pages"] for b in self.held.values() if b["tier"] == "vram")

    def states(self) -> int:
        on = sum(b["tier"] == "vram" for b in self.held.values())
        for (n, high), (m, low) in zip(self.keep, self.keep[1:]):
            if on >= m:
                return low + (high - low) * (on - m) // (n - m)
        raise AssertionError(on)

    def copy(self) -> int:
        """Pages of the last joined copy, as the server counts them. It goes when one of its files goes."""
        there = all(self.held.get(h, {}).get("tier") == "vram" for h in self.last)
        return sum(self.held[h]["n_pages"] for h in self.last) if there else 0

    def room(self) -> int:
        """What can be had, without the joined copies."""
        return self.total - self.text() - self.states() - (80 if self.lies_on_files and self.copy() else self.copy())

    def metrics(self) -> dict:
        self.asked += 1
        on, now = sum(b["tier"] == "vram" for b in self.held.values()), self.room()
        coming = min(self.late, 1) * 600  # the card is not done with them yet
        self.late = max(0, self.late - 1)
        waiting, self.holds = min(self.holds, 1), max(0, self.holds - 1)  # a question that was taken back and that it has not let go of yet
        old = max(0, min(784, now - 63))  # states of old questions, which it gives up by itself
        said = {
            "flare_total_kv_pages": self.total, "flare_device_kv_pages": self.total, "flare_host_kv_pages": 0, "flare_kv_page_tokens": 64,
            "flare_free_kv_pages": now - old - coming, "flare_obtainable_kv_pages": now - coming, ON_ITS_WAY: coming,
            "flare_cached_kv_pages_pinned": self.text() + self.copy(), "flare_cached_kv_pages_idle": 1064, "flare_snapshot_capacity": 78,
            "flare_free_snapshots": 78 - on - 20 * old // 784, "flare_snapshot_backing_pages": self.states() + old,
            "flare_active_requests": self.running, "flare_pending_requests": waiting, STORED_TEXT: self.text(), STORED_STATES: on,
        }
        return {**said, ROOM: now + self.copy()} if self.newer else said

    def answer(self, *a: Any, brick_ids: Any = None, **kw: Any) -> Iterator[dict]:
        deck = list(brick_ids or [])
        if deck != self.last or not self.copy():
            need = sum(self.held[h]["n_pages"] for h in deck)
            if self.last:
                self.last = []  # an old copy that nobody reads is given up
                self.lies_on_files = False
            if need > self.room():
                raise ServerBusyError()
            self.last = deck
        self.beside.append(self.room())
        yield from super().answer(*a, brick_ids=brick_ids, **kw)


def deck(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keep: Any) -> StudioKernel:
    ws, st = tmp_path / "ws", tmp_path / "state"
    ws.mkdir()
    names = [f"leaf{i:02d}.py" for i in range(FILES - 1)]
    for n in names:
        (ws / n).write_text("".join(f"{n[:-3]}_{i:03d} = {i}  # it grows by the river\n" for i in range(60)), encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(host_memory, "MEMINFO_PATH", str(tmp_path / "meminfo"))
    server, ad = Older(tmp_path / "meminfo"), HeliosAdapter(base_url="http://127.0.0.1:9")
    server.begin(keep)
    for name, does in (("_post", server.post), ("list_engine_bricks", server.bricks), ("stream_completion", server.answer), ("metrics", server.metrics)):
        monkeypatch.setattr(ad, name, does)
    monkeypatch.setattr(ad, "health", lambda *a, **kw: {"ok": True, "live": True, "model_id": "m", "gpu_metrics": ad.metrics()})
    kernel = StudioKernel(ws, adapter=ad, guardrails=GuardrailsEngine(ws, audit_path=st / "a.jsonl"), state_dir=st)
    kernel.server, kernel.ids = server, {n: kernel.mount_file(n)["brick"]["id"] for n in names}  # type: ignore[attr-defined]
    ask(kernel, "hello")
    assert len(server.last) == FILES and server.text() == FILES * PAGES
    server.total, server.beside = TOTAL, []
    return kernel


@pytest.fixture()
def older(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[StudioKernel]:
    kernel = deck(tmp_path, monkeypatch, request.param)
    yield kernel
    kernel.close()


real_runs = pytest.mark.parametrize("older", list(KEEP.values()), ids=["D9", "D12"], indirect=True)
hardly_anything_comes_free = pytest.mark.parametrize("older", [FEW], ids=["wrong"], indirect=True)


def out(k: StudioKernel) -> int:  # noqa: F811
    """So many times files were moved off the card."""
    return sum(line.get("text", "").startswith("Card full: ") for line in k.room_told)


@real_runs
def test_the_second_question_of_the_real_runs_has_all_the_room_that_is_meant_for_it(older) -> None:
    room = Room(older.server.metrics())
    assert int(room.free) - older.server.text() == older.server.room()  # the same files: this much was left, and they need no copy
    assert room.shared == older.server.text() - 80
    events = ask(older, "hello again")
    assert any(e == "content" for e, _ in events)
    assert older.server.beside == [older.server.room()] and older.server.beside[0] >= SPARE  # it was 354 to 576
    assert 8 <= len(aside(older)) <= 14 and out(older) <= 3  # 13 and 10 files left in the real runs, one after the other


@hardly_anything_comes_free
def test_where_the_reckoning_is_wrong_it_goes_on_until_the_servers_own_number_says_enough(older) -> None:
    room = Room(older.server.metrics())
    want = older.server.text() + SPARE
    leave = -(-(want - room.free) // (2 * PAGES + room.state))  # so many would have done by the reckoning
    assert TOTAL - 2 * PAGES * (FILES - leave) - (6980 - 2 * leave) < OWN  # with that the question would wait for ever
    events = ask(older, "hello again")
    assert any(e == "content" for e, _ in events) and older.server.beside == [older.server.room()]
    assert older.server.beside[0] >= SPARE - PAGES  # KVDeck does not count the copy of the map
    assert out(older) == len(lines(events)) <= 7  # each round takes at least twice as many as the one before had to


@hardly_anything_comes_free
def test_if_nothing_is_enough_it_ends_after_few_looks_and_the_server_decides(older) -> None:
    older.server.keep = ((46, 6832), (0, 6831))
    older.server.total = 7_300
    before = older.server.asked
    older.make_room()
    assert 1 <= len(loaded(older)) <= 2 and out(older) <= 7 and older.server.asked - before <= 3 * out(older)


@hardly_anything_comes_free
def test_beside_an_answer_that_runs_only_what_a_question_needs_to_begin_is_made_free(older) -> None:
    """The rest comes back when that answer ends."""
    older.server.running = 1
    older.make_room()
    beside, copy = len(aside(older)), older.server.text()
    assert older.server.room() - copy >= OWN  # it can begin
    older.server.running = 0
    older.make_room()
    assert len(aside(older)) > beside and older.server.room() - older.server.text() >= SPARE


@hardly_anything_comes_free
def test_room_to_begin_is_kept_where_the_whole_room_cannot_be_had(older) -> None:
    for n in list(older.ids)[:-20]:
        older.pin_brick(older.ids[n])
    older.server.total = 8_700
    older.make_room()
    left = older.server.room() - older.server.text()
    assert OWN <= left < SPARE and len(loaded(older)) >= 30  # of 45, and 25 are pinned: no more leave than that takes


@real_runs
def test_pages_that_are_on_their_way_are_waited_for_and_no_more_files_leave_for_them(older, monkeypatch) -> None:
    slept: list[float] = []
    monkeypatch.setattr(stopping, "sleep", slept.append)
    move = older._put_aside

    def then_late(*a: Any, **kw: Any) -> None:
        move(*a, **kw)
        older.server.late = 2  # two looks long 600 pages are missing

    monkeypatch.setattr(older, "_put_aside", then_late)
    older.make_room()
    files = len(aside(older))
    assert slept[:2] == list(full_card.COMES_BACK) and older.server.room() - older.server.text() >= SPARE
    assert files <= 14  # as without the delay; 600 pages more would be four files


@real_runs
def test_a_question_that_was_taken_back_is_let_go_of_before_files_leave(older, monkeypatch) -> None:
    """Until then its copy cannot be had, and three times as many files would leave for it."""
    slept: list[float] = []
    monkeypatch.setattr(stopping, "sleep", slept.append)
    older.server.total = TOTAL + 400
    older.server.holds = 1
    older.make_room(refused=1)
    files = len(aside(older))
    assert slept == [full_card.COMES_BACK[0]] and older.server.room() - older.server.text() >= SPARE - PAGES
    older.server.holds, slept[:] = 9, []
    older.server.total -= 2_500
    older.make_room(refused=1)
    assert slept[:2] == list(full_card.COMES_BACK) and files <= 10  # it does not wait for ever


@hardly_anything_comes_free
def test_after_stop_no_more_files_leave(older, monkeypatch) -> None:
    move, moved = older._put_aside, []

    def then_stop(*a: Any, **kw: Any) -> None:
        move(*a, **kw)
        moved.append(len(aside(older)))
        stopping.current().stop()  # type: ignore[union-attr]

    monkeypatch.setattr(older, "_put_aside", then_stop)
    with older.answers.begin("t"), pytest.raises(stopping.Stopped):
        older.make_room()
    assert moved == [len(aside(older))] and older.server.room() - older.server.text() < SPARE  # another round would have come


@hardly_anything_comes_free
def test_stop_while_it_waits_for_pages_leaves_all_files_where_they_are(older, monkeypatch) -> None:
    monkeypatch.setattr(stopping, "sleep", lambda seconds: stopping.current().stop())  # type: ignore[union-attr]
    older.server.holds = 9
    with older.answers.begin("t"), pytest.raises(stopping.Stopped):
        older.make_room(refused=1)
    assert aside(older) == []


@real_runs
def test_a_server_that_counts_its_room_itself_is_looked_at_once(older) -> None:
    older.server.newer = True
    move, looks = older._put_aside, []

    def then_count(*a: Any, **kw: Any) -> None:
        looks.append(older.server.asked)
        move(*a, **kw)
        looks.append(older.server.asked)

    older._put_aside, before = then_count, older.server.asked
    older.make_room()
    assert aside(older) and [n - before for n in looks[:1]] == [1] and older.server.asked == looks[1] and len(looks) == 2
    room = Room(older.server.metrics())
    assert not room.guessed and room.shared == 0


@real_runs
def test_files_that_came_back_need_a_copy_of_their_own(older) -> None:
    """The old copy lies on the pages of the files: for other files it gives nothing. Counted as room, it would let the question go out."""
    older.server.total = (TOTAL - older.server.room()) * full_card.SPARE_SHARE // (full_card.SPARE_SHARE - 1) + 2  # just enough for the same files
    assert older.make_room() is False
    older._joined_last = frozenset()  # the last question had others
    older.make_room()
    assert aside(older) and older.server.room() - older.server.text() >= SPARE


def test_what_a_joined_copy_really_holds() -> None:
    said = {  # after the first question of D9: 1,073 pages counted, 80 there
        "flare_total_kv_pages": 8832, "flare_device_kv_pages": 8832, "flare_free_kv_pages": 63, "flare_kv_page_tokens": 64, "flare_obtainable_kv_pages": 847,
        "flare_cached_kv_pages_pinned": 2146, "flare_snapshot_capacity": 78, "flare_free_snapshots": 12, "flare_snapshot_backing_pages": 7616,
        "flare_active_requests": 0, STORED_TEXT: 1073, STORED_STATES: 46,
    }
    assert Room(said).shared == 993 and Room(said).free == 847 + 1073
    # after the second one: files had left, so the copy is a real one, and giving it up brought 1,066 pages for its 959
    real = {**said, "flare_free_kv_pages": 64, "flare_obtainable_kv_pages": 510, "flare_cached_kv_pages_pinned": 1931, "flare_snapshot_backing_pages": 6656, STORED_TEXT: 972}
    assert Room(real).shared == 0 and Room(real).free == 510 + 959
    for who in ("flare_active_requests", "flare_swapped_requests", "flare_pending_requests"):  # somebody may read it, or will
        assert Room({**said, who: 1}).free <= 847 and Room({**said, who: 1}).shared == 0
    assert Room({**said, ROOM: 900}).shared == 0


@hardly_anything_comes_free
def test_a_later_round_with_nothing_left_to_go_ends_no_answer(older) -> None:
    """An answer that stood still has its room, or what can be had of it. The server says how it goes on."""
    for n in list(older.ids)[:-4]:
        older.pin_brick(older.ids[n])
    assert older.make_room(still=1) is True and len(aside(older)) >= 3
    with pytest.raises(full_card.CardFullError):  # but if none could leave at all, it is said
        older.make_room(still=1)


@pytest.fixture()
def thin(rt) -> Any:  # noqa: F811
    """The terminal chat before an older server on which a file that leaves gives nothing back, only the joined copy gets smaller."""
    server, simple = rt.server, rt.server.metrics
    server.pages, server.others, server.now, server.more = 2_400, 0, 420, {}

    def metrics() -> dict:
        on = sum(b["tier"] == "vram" for b in server.held.values())
        return {**simple(), "flare_free_kv_pages": 0, "flare_obtainable_kv_pages": server.now, STORED_TEXT: FILE * on, STORED_STATES: on,
                "flare_cached_kv_pages_pinned": FILE * on, "flare_active_requests": 0, **{n: v(on) if callable(v) else v for n, v in server.more.items()}}

    rt.adapter.metrics = metrics
    assert Room(metrics()).for_answer(262_144) == 400 and Room(metrics()).state == FILE
    return rt


def test_the_terminal_chat_looks_again_too(thin) -> None:
    assert thin.room.make_room()  # 300 pages are missing, and a file seems to give 80
    assert len(thin.room.aside()) == 7 and len(thin.room._moves) == 3  # all but the newest


def test_the_terminal_chat_makes_only_room_to_begin_beside_an_answer_that_runs(thin) -> None:
    thin.server.more = {"flare_active_requests": 1}
    assert thin.room.make_room()
    assert len(thin.room.aside()) == 4 and len(thin.room._moves) == 1


def test_the_terminal_chat_stops_as_soon_as_a_question_can_begin_where_not_more_can_be_had(thin) -> None:
    thin._pinned |= set(list(thin._mounted)[-5:])
    assert thin.room.make_room()  # 68 pages to begin are missing: a file seems to give 80 and gives 40
    assert len(thin.room.aside()) == 2


def test_the_terminal_chat_knows_that_a_copy_may_lie_on_the_files(thin) -> None:
    thin.server.now, thin.server.pages = 500, 2_400
    thin.server.more = {"flare_cached_kv_pages_pinned": lambda on: 2 * FILE * on, "flare_snapshot_backing_pages": lambda on: 2_400 - FILE * on, "flare_free_snapshots": 434}
    room = Room(thin.adapter.metrics())
    assert room.shared >= FILE * len(NAMES)
    seen: list[int] = []
    move = thin.room._put_aside
    thin.room._put_aside = lambda lids, more="": (seen.append(len(lids)), move(lids, more))
    list(thin.run_turn("hello"))
    assert len(thin.room.joined) == len(NAMES)
    assert not thin.room.make_room(), "the same files need no other copy"
    same, thin.room.joined = thin.room.joined, frozenset({"another file"})
    assert thin.room.make_room() and seen, "others do"
    seen.clear()
    for lid in thin.room.aside():
        thin.reload_brick(lid)
    thin.room.joined = same
    thin.server.now = 350
    thin.room.make_room()
    assert seen[0] >= 5  # 10 pages short for the same files; but files leave, and then the copy is a real one: 330


def test_the_numbers_are_those_of_this_moment_and_say_what_is_on_its_way(monkeypatch) -> None:
    ad = HeliosAdapter(base_url="http://127.0.0.1:9")
    said = b'flare_total_kv_pages 100\nflare_free_kv_pages 3\nflare_kv_page_tokens 64\nflare_obtainable_kv_pages 9\nflare_kv_pages{holder="free"} 3\nflare_kv_pages{holder="retiring"} 5\n'

    class Reply:
        def __enter__(self): return self
        def __exit__(self, *a): return None
        def read(self): return said

    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **kw: Reply())
    arena: dict[str, int] = {"obtainable_pages": 7}  # the one in the metrics can be a look old while somebody is answered
    monkeypatch.setattr(ad, "list_engine_bricks", lambda: {"supported": True, "data": {"bricks": [], "arena": arena}})
    room = Room(ad.metrics())
    assert room.free == 7 and room.comes_back and room.guessed
    arena.clear()
    assert ad.metrics()["flare_obtainable_kv_pages"] == 9

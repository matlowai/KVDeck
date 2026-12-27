"""A model server that keeps the model states of files in the computer's memory (Flare's --kv-cache-extend): text is counted against
the card, all together against both. CPU only, no server; the numbers of `REAL` are from a real one (December 26, 2026)."""
from __future__ import annotations

import pytest

from kvlink.studio import adapters, full_card
from kvlink.studio.agent_policy import KVOSPolicy
from kvlink.studio.card_pages import STORED_STATES, STORED_TEXT, Pages, free_pages, most, where_text
from kvlink.studio.found_files import pick
from kvlink.studio.full_card import CardFullError, Room, full_text
from kvlink.studio.kept import Kept

from test_full_card import FILE, NAMES, Server, aside, ask, k, lines, loaded  # noqa: F401  (k is a fixture)

PAGE = adapters.KV_BYTES_PER_PAGE
# limit 30 GiB, 40 files with 125,888 tokens, their states in the computer's memory
REAL = {
    "flare_total_kv_pages": 18750, "flare_device_kv_pages": 9536, "flare_host_kv_pages": 9214, "flare_free_kv_pages": 12241,
    "flare_free_device_kv_pages": 7569, "flare_free_host_kv_pages": 4672, "flare_kv_page_tokens": 64,
    "flare_cached_kv_pages_pinned": 1967, "flare_cached_kv_pages_idle": 0, "flare_snapshot_capacity": 165, "flare_free_snapshots": 125,
    "flare_snapshot_backing_pages": 4542,
}


def off(pages: int, **more: int) -> dict:
    """The same card with all on it."""
    return {"flare_total_kv_pages": pages, "flare_free_kv_pages": pages, "flare_kv_page_tokens": 64, **more}


def files(n: int, tokens: int = 1_400) -> list[dict]:
    return [{"id": str(i), "tokens": tokens} for i in range(n)]


def test_free_pages_of_the_card_are_not_mixed_with_those_of_the_memory() -> None:
    free = free_pages(REAL)
    assert free == (12241, 7569, 9536, 9214)
    room = Room(REAL)
    assert room.state == 114 and room.for_answer(262_144) == 9536 // 6  # a sixth of the card, not of both
    text = [{"id": "a", "tokens": 64 * 4_000}]  # with its copy 8,000 pages of text: more than the card has
    assert int(room.for_bricks(text)) < room.free and room.short(room.for_bricks(text)) == 8_000 - 7_569


def test_states_take_the_memory_and_then_the_card() -> None:
    room = Room(REAL)
    few, many = room.for_bricks(files(40)), room.for_bricks(files(100))
    assert few.card == 40 * 44 and room.short(few) < 0
    assert many.card == 100 * 44 < room.free.card  # their text would fit, their states do not
    assert room.short(many) == 100 * (44 + 114) - 12241


def test_what_leaves_gives_text_to_the_card_and_its_state_to_both() -> None:
    room = Room(REAL)
    gone = room.freed_by(files(2), {})
    assert (int(gone), gone.card) == (2 * (44 + 114), 2 * 44)
    alone = Room({**REAL, "flare_host_kv_pages": 0}).freed_by(files(2), {})
    assert (int(alone), alone.card) == (2 * (44 + 114),) * 2  # with all on the card a state that leaves gives the card its pages
    want = Pages(room.free) + Pages(100, 100)  # a hundred pages of text too many
    assert room.short(want) == 100 and room.short(want, gone) == 100 - 88
    assert room.short(want, room.freed_by(files(3), {})) <= 0


def test_a_server_with_all_on_the_card_is_counted_as_before() -> None:
    room = Room({**off(10_000, flare_cached_kv_pages_idle=536), "flare_free_kv_pages": 9_000})
    assert room.free == 9_536 and room.short(room.for_bricks(files(10))) == 10 * (44 + 92) - 9_536
    assert most(Pages(5, 1), Pages(3, 2), 1) == 5 and most(Pages(5, 1), Pages(3, 2)).card == 2


def test_old_questions_and_joined_copies_are_room_and_stored_files_are_not() -> None:
    # Seen after 60 questions: 60 files, 94,592 tokens. The server's own counters call 77 pages free, 46,926 idle (of 23,438 there are)
    # and 6,567 pinned, because it keeps the joined copies of old decks. It gives those up when something needs room.
    said = {
        "flare_total_kv_pages": 23438, "flare_device_kv_pages": 8704, "flare_host_kv_pages": 14734, "flare_free_kv_pages": 77,
        "flare_free_device_kv_pages": 23, "flare_free_host_kv_pages": 54, "flare_cached_kv_pages_pinned": 6567, "flare_kv_page_tokens": 64,
        "flare_cached_kv_pages_idle": 46926, "flare_snapshot_capacity": 207, "flare_free_snapshots": 92, "flare_snapshot_backing_pages": 14158,
    }
    assert free_pages(said)[:2] == (23438, 8704 - 6567)  # a server without a list of its files
    said |= {STORED_TEXT: 1478, STORED_STATES: 60}
    assert free_pages(said)[:2] == (23438 - 1478 - 60 * 124, 8704 - 1478)
    said |= {"flare_request_kv_pages": 2_000, "flare_reserved_kv_pages": 100, "flare_active_requests": 1, "flare_kvlink_held_front_pages": 5}
    assert free_pages(said)[:2] == (23438 - 3583 - 61 * 124, 8704 - 3583)
    # and with all on the card
    alone = {**said, "flare_total_kv_pages": 23438, "flare_device_kv_pages": 23438, "flare_host_kv_pages": 0}
    assert free_pages(alone)[:2] == (23438 - 3583 - 61 * 124,) * 2


# December 26, 2026, limit 29.5 GiB, 45 files stored, nobody asks: the moment before a question that then waited for ever with 7 pages left.
TIGHT = {
    "flare_total_kv_pages": 8832, "flare_device_kv_pages": 8832, "flare_host_kv_pages": 0, "flare_free_kv_pages": 335, "flare_kv_page_tokens": 64,
    "flare_obtainable_kv_pages": 1055, "flare_cached_kv_pages_pinned": 1057, "flare_cached_kv_pages_idle": 1064, "flare_snapshot_capacity": 78,
    "flare_free_snapshots": 17, "flare_snapshot_backing_pages": 7424, "flare_active_requests": 0, STORED_TEXT: 1057, STORED_STATES: 45,
}
# The same on another deck, with the joined copy of the question before still there. This one was left with 57 pages.
TIGHT_WITH_COPY = {
    **TIGHT, "flare_free_kv_pages": 59, "flare_obtainable_kv_pages": 974, "flare_cached_kv_pages_pinned": 2148, "flare_cached_kv_pages_idle": 1146,
    "flare_free_snapshots": 12, "flare_snapshot_backing_pages": 7616, STORED_TEXT: 1074, STORED_STATES: 46,
}
# What a question alone took beside the joined copy until its first words, in 77 of them on such a card: 315 pages in the middle, 1,025 at
# most. That is its own text (5,500 tokens, 87 pages) and one or more states of up to 147 pages.
BEFORE_THE_FIRST_WORD = 1_025


@pytest.mark.parametrize("said, files_", [(TIGHT, 45), (TIGHT_WITH_COPY, 46)])
def test_what_kvdeck_keeps_free_is_enough_for_a_question_to_begin(said: dict, files_: int) -> None:
    room = Room(said)
    copy = said[STORED_TEXT]
    real = said["flare_obtainable_kv_pages"] + said["flare_cached_kv_pages_pinned"] - copy
    assert room.free == real and room.for_answer(262_144) == 1472 >= BEFORE_THE_FIRST_WORD
    missing = room.short(copy + room.for_answer(262_144))
    assert missing > 0 and real + missing - copy >= BEFORE_THE_FIRST_WORD  # so much leaves that the copy fits, and the beginning beside it
    # What leaves gives back less than the average state says: 47 pages each was the least that was seen.
    one = 2 * copy // files_ + room.state
    leave = -(-missing // one)
    assert real + leave * (2 * copy // files_ + 47) - copy * (files_ - leave) // files_ >= BEFORE_THE_FIRST_WORD


def test_states_that_share_pages_are_not_taken_for_small_ones() -> None:
    # 61 states lie over 7,424 pages, 122 each. The 45 of the files keep 6,574 when the others go, 146 each. So 2,285 seemed to be there.
    room = Room(TIGHT)
    assert room.free == room.free.card == 1055
    deck = [{"id": str(i), "tokens": 64 * 1057 // 45, "helios_brick_id": "b", "residency": "VRAM_ACTIVE"} for i in range(45)]
    assert room.short(room.for_bricks(deck)) > 0  # not even the joined copy fits: files have to leave
    # a joined copy that nobody reads is given up, and the server does not count it
    assert Room({**TIGHT, "flare_cached_kv_pages_pinned": 1057 + 700}).free == 1755
    # while somebody is answered it may be read: only the server's own number is sure
    assert Room({**TIGHT, "flare_cached_kv_pages_pinned": 1057 + 700, "flare_active_requests": 1}).free == 1055
    # never less than what is free, and never more than what stored files leave
    assert Room({**TIGHT, "flare_obtainable_kv_pages": 100}).free == 335
    assert Room({**TIGHT, "flare_obtainable_kv_pages": 8000}).free == 8832 - 1057 - 45 * 122


class Overlaps(Server):
    """An older server: it does not say how much room it has in all, places of old questions make its states look small, and a question
    that is joined and finds no room for its own text waits for ever."""

    waits_for_ever = 0

    def metrics(self) -> dict:
        on = sum(b["tier"] == "vram" for b in self.held.values())
        return {
            **super().metrics(), STORED_TEXT: FILE * on, STORED_STATES: on, "flare_cached_kv_pages_pinned": FILE * on, "flare_active_requests": 0,
            "flare_obtainable_kv_pages": self.pages - self.used(), "flare_free_snapshots": 494 - on - 4,
        }

    def answer(self, *a, brick_ids=None, **kw):
        copy = FILE * len(brick_ids or [])
        self.waits_for_ever += self.used() + copy <= self.pages < self.used() + copy + FILE + 60
        yield from super().answer(*a, brick_ids=brick_ids, **kw)


def test_a_question_alone_never_goes_out_where_its_own_text_finds_no_room(k) -> None:  # noqa: F811
    k.server.__class__ = Overlaps
    k.adapter.stream_completion, k.adapter.metrics = k.server.answer, k.server.metrics  # the fixture holds those of the simple server
    k.server.pages = 1_040  # eight files hold 640, their copy takes 320, a state and the question 100
    events = ask(k, "hello again")
    assert k.server.waits_for_ever == 0 and any(e == "content" for e, _ in events)
    assert 0 < len(aside(k)) <= 3 and len(loaded(k)) == len(NAMES) - len(aside(k))


def test_the_client_asks_the_server_what_its_files_hold(monkeypatch) -> None:
    ad = adapters.HeliosAdapter(base_url="http://127.0.0.1:9")
    said = b"flare_total_kv_pages 100\nflare_free_kv_pages 3\nflare_kv_page_tokens 64\nflare_host_kv_pages 40\n"

    class Reply:
        def __enter__(self): return self
        def __exit__(self, *a): return None
        def read(self): return said

    rows = [{"brick_id": "a", "tier": "vram", "n_pages": 7}, {"brick_id": "b", "tier": "vram", "n_pages": 5, "state_stripped": True},
            {"brick_id": "c", "tier": "ram", "n_pages": 50}]
    monkeypatch.setattr(adapters.urllib.request, "urlopen", lambda *a, **kw: Reply())
    monkeypatch.setattr(ad, "list_engine_bricks", lambda: {"supported": True, "data": {"bricks": rows}})
    assert {k: ad.metrics()[k] for k in (STORED_TEXT, STORED_STATES)} == {STORED_TEXT: 12, STORED_STATES: 1}
    monkeypatch.setattr(ad, "list_engine_bricks", lambda: {"supported": False})
    assert STORED_TEXT not in ad.metrics() and ad.metrics()["flare_host_kv_pages"] == 40


def test_the_words_name_card_and_memory_apart() -> None:
    assert where_text(off(100), PAGE) == ""
    assert where_text(REAL, PAGE) == (
        "On the card: 1.3 GiB used, 4.9 GiB can be had for the text of files and for answers. "
        "In the computer's memory: 2.9 GiB of 6.0 GiB used, first of all for the model states of the files."
    )
    # as seen while a deck grew: the joined copies of its earlier states are text too
    grown = {**REAL, "flare_free_device_kv_pages": 0, "flare_free_host_kv_pages": 31, "flare_snapshot_backing_pages": 5_000, "flare_cached_kv_pages_pinned": 9_500}
    assert "At least 2.7 GiB of it is text that no longer fitted the card" in where_text(grown, PAGE) and "slower" not in where_text(REAL, PAGE)
    room = Room(REAL)
    assert "about 5.8 GiB on the card, and 4.9 GiB are free there" in full_text(room, Pages(9_000, 9_000), 3, 0, 0, PAGE)
    assert "With their model states" in full_text(room, Pages(13_000, 7_000), 80, 0, 0, PAGE)
    assert "and 5.8 GiB are free." in full_text(Room(off(9_000)), 9_500, 3, 0, 0, PAGE)


class Two(Server):
    """The pretended server of test_full_card with its states in the computer's memory: `memory` pages."""

    memory = 0

    def used(self) -> int:
        on = sum(b["tier"] == "vram" for b in self.held.values())
        return self.others + FILE * on + max(0, FILE * on - self.memory)

    def metrics(self) -> dict:
        said, on = super().metrics(), sum(b["tier"] == "vram" for b in self.held.values())
        if not self.memory or not said:
            return said
        there = max(0, self.memory - FILE * on)
        return {
            **said, "flare_total_kv_pages": self.pages + self.memory, "flare_device_kv_pages": self.pages, "flare_host_kv_pages": self.memory,
            "flare_free_kv_pages": self.pages - self.used() + there, "flare_free_device_kv_pages": self.pages - self.used(),
            "flare_free_host_kv_pages": there, "flare_cached_kv_pages_pinned": FILE * on + self.others,
        }


def two(k, memory: int) -> None:  # noqa: F811
    k.server.__class__, k.server.memory = Two, memory
    k.adapter.metrics = k.server.metrics  # the client asks it in the new way too
    k._metrics_cache_ts = 0.0


@pytest.mark.parametrize("memory", [100_000, 0])
def test_the_studio_makes_room_on_the_card_and_not_in_the_sum(k, memory) -> None:  # noqa: F811
    """Text for eight files and their copies is there but for one file. Much free memory must not hide that, and nothing else leaves."""
    two(k, memory)
    room = Room(k.server.metrics())
    want = room.for_bricks(k._files_on_card()) + room.for_answer(262_144)
    k.server.others += room.free.card - want.card + FILE
    events = ask(k)
    assert len(aside(k)) == 1 and len(loaded(k)) == len(NAMES) - 1 and len(lines(events)) == 1
    assert k.server.used() <= k.server.pages


def test_the_memory_window_says_it_too(k) -> None:  # noqa: F811
    two(k, 1_000)
    shown = k.get_vram_map_snapshot()
    assert shown["where"].startswith("On the card: ") and shown["kv_pages_in_memory"] == 1_000
    assert shown["kv_pages_on_card"] == k.server.pages and shown["free_kv_pages_on_card"] == k.server.pages - k.server.used()
    k._metrics_cache_ts = 0.0
    assert k._get_cached_arena_pages() == (k.server.pages - k.server.used(), k.server.pages)


def test_one_more_file_is_asked_of_the_card(k) -> None:  # noqa: F811
    """The kernel's own question, for files that a model or another agent loads."""
    two(k, 100_000)
    room = Room(k.server.metrics())
    want = room.for_bricks([*k._files_on_card(), {"tokens": 64 * FILE}]) + room.for_answer(262_144)
    k.server.others += room.free.card - want.card
    assert k.room_for_one_more(64 * FILE)
    k.server.others += 1
    assert not k.room_for_one_more(64 * FILE)


def test_a_free_request_needs_the_card_too(monkeypatch) -> None:
    ad = adapters.HeliosAdapter(base_url="http://127.0.0.1:9")
    said = {**REAL, "flare_free_device_kv_pages": 10, "flare_free_request_slots": 1, "flare_pending_requests": 0}
    monkeypatch.setattr(ad, "metrics", lambda: said)
    assert ad.has_room_for(640) and not ad.has_room_for(641)
    monkeypatch.setattr(ad, "metrics", lambda: {**said, "flare_host_kv_pages": 0})
    assert ad.has_room_for(641)


def test_files_found_for_a_question_need_the_card_for_their_text() -> None:
    hits = [{"path": "a.py", "est_tokens": 1_400}, {"path": "b.py", "est_tokens": 1_400}]
    chosen, _, no_room = pick(hits, set(), 10**6, Pages(10_000, 60), 64, 107)
    assert [w.path for w in chosen] == ["a.py"] and no_room == ["b.py"]
    assert len(pick(hits, set(), 10**6, 2 * (44 + 107), 64, 107)[0]) == 2  # all on the card: one number


def test_the_coding_agent_counts_the_card_and_keeps_no_more_of_it_free_than_it_has(k) -> None:  # noqa: F811
    two(k, 100_000)
    k.server.pages = 3_000
    policy = KVOSPolicy(k, [], room_ctx=1_048_576, output_floor=262_144)
    files_ = sum(full_card.pages_of(b, 64) for b in policy._loaded_bricks())
    _, short, state, _ = policy._too_much()
    assert short == 3_000 // 6 + files_ - (3_000 - k.server.used()) and state == 0  # a state that leaves the memory gives the card nothing
    two(k, 0)
    assert policy._too_much()[2] == FILE


def test_what_is_only_kept_leaves_until_the_card_has_room() -> None:
    """Their states lie in the computer's memory and give the card nothing, so more of them have to go."""
    gone: list[str] = []
    asked = []

    class Adapter:
        def metrics(self) -> dict:
            asked.append(1)
            return {**REAL, "flare_free_device_kv_pages": 100 + 22 * len(gone), "flare_cached_kv_pages_pinned": 9_436 - 22 * len(gone)}

    book = Kept.__new__(Kept)
    book._k = type("K", (), {"adapter": Adapter()})()
    book.made = {str(i): type("M", (), {"brick": {"tokens": 1_400}})() for i in range(9)}
    book.handles = lambda: [h for h in book.made if h not in gone]
    book._states_short = lambda room: 0
    book.drop = gone.extend
    room = book.give(166, Room(Adapter().metrics()))
    assert len(gone) == 3 and room.short(166) == 0 and len(asked) == 2  # reckoned at once, not one after the other


def test_a_card_that_is_full_ends_with_the_right_numbers(k) -> None:  # noqa: F811
    two(k, 100_000)
    room = Room(k.server.metrics())
    with pytest.raises(CardFullError, match="on the card, and .* free there"):
        raise CardFullError(full_text(room, Pages(room.free.card + 1), 8, 0, 0, PAGE))

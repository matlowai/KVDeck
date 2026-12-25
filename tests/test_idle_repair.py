"""When nobody asks, KVDeck stores files again whose front is no longer good. That must end, and must not store for nothing."""
from __future__ import annotations

import pytest

from kvlink.studio import kernel as kernel_module

from test_full_card import FILE, NAMES, aside, k, loaded, says  # noqa: F401  (fixtures)


@pytest.fixture
def quiet(k, monkeypatch):
    """Nobody asks: every timer that is set runs at once, one after the other. Returns how many ran and which bricks were stored, in order."""
    due: list = []

    class Timer:
        daemon = True

        def __init__(self, delay, do) -> None:
            self.do = do

        def start(self) -> None:
            due.append(self)

        def cancel(self) -> None:
            if self in due:
                due.remove(self)

    monkeypatch.setattr(kernel_module.threading, "Timer", Timer)
    stored: list[str] = []
    real = k.server.post

    def post(path, body, timeout=0):
        if path == "/v1/kv/extract":
            stored.append(body["brick_id"])
        return real(path, body, timeout)

    monkeypatch.setattr(k.server, "post", post)

    def run(most: int = 200) -> tuple[int, list[str]]:
        n = 0
        stored.clear()
        k._arm_front_refresh()
        while due and n < most:
            due.pop(0).do()
            n += 1
        return n, list(stored)

    return run


def left_behind(k, files: int = 3) -> None:
    """The first files leave, as when room was made for a question. What was stored behind them wants another front."""
    for n in NAMES[:files]:
        k.evict_brick(k.ids[n])
    k.adapter.let_go(k, [*k._parked.values(), *k._spares])
    k._parked, k._spares = {}, {}


def room_for(k, files: int) -> None:
    k.server.others += k.server.pages - k.server.used() - 2 * FILE * files


def test_with_room_every_file_is_stored_once(k, says, quiet) -> None:
    left_behind(k)
    n, stored = quiet()
    assert n < 20 and len(stored) == len(set(stored)) and loaded(k) == NAMES[3:]


@pytest.mark.parametrize("free", [0, 1, 3])
def test_a_full_card_ends_it_and_no_file_leaves(k, says, quiet, free) -> None:
    """As on December 25, 2026, 13:08: 13 files were stored, lost and stored again, with nobody asking."""
    left_behind(k)
    room_for(k, free)
    here, held = loaded(k), {h for h, b in k.server.held.items() if b["tier"] == "vram"}
    rounds = [quiet() for _ in range(3)]
    every = [x for _, s in rounds for x in s]
    assert len(every) == len(set(every)) and loaded(k) == here and not aside(k)


def test_files_that_were_never_stored_do_not_come_and_go_with_it(k, says, quiet) -> None:
    left_behind(k)
    with k.defer_kv_sync():
        late_files(k)
    room_for(k, 4)
    here = loaded(k)
    rounds = [quiet() for _ in range(3)]
    every = [x for _, s in rounds for x in s]
    assert len(every) == len(set(every)) and loaded(k) == here and not aside(k)


def late_files(k) -> None:
    """A question ended because the card was full: its files are in the deck, but not on the server."""
    for i in range(6):
        (k.workspace_root / f"late{i}.py").write_text(f"late{i}_leaf = 1  # it grows by the river\n" * 260, encoding="utf-8")
        k.mount_file(f"late{i}.py")


def test_nothing_is_stored_only_to_be_lost(k, says, quiet) -> None:
    """One timer tried two repairs: the first stored the files of the question, the second the others, and a refusal took them all."""
    left_behind(k)
    with k.defer_kv_sync():
        late_files(k)
    room_for(k, 4)
    with k._lock:
        k._front_waiting = [k.ids[NAMES[-1]]]
    here, (_, stored) = loaded(k), quiet()
    assert not set(stored) - set(k.server.held) and loaded(k) == here and not aside(k)


def test_the_same_files_do_not_come_and_go_after_every_question(k, says, quiet) -> None:
    with k.defer_kv_sync():
        old = (k.workspace_root / NAMES[0]).read_text(encoding="utf-8")
        k.write_file(NAMES[0], old.split("\n", 3)[3], actor="human")  # the files behind it still hold the first three lines
        late_files(k)
    room_for(k, 4)
    with k._lock:
        k._front_waiting = [k.ids[NAMES[-1]]]
    here = loaded(k)
    stored = [x for _ in range(3) for x in quiet()[1]]  # the timer is started at the end of every question
    assert len(stored) == len(set(stored)) and loaded(k) == here and not aside(k)


def test_a_server_that_needs_more_than_its_numbers_say_is_asked_once(k, says, quiet, monkeypatch) -> None:
    left_behind(k)
    (k.workspace_root / "after.py").write_text("after_leaf = 1  # it grows by the river\n" * 260, encoding="utf-8")
    here, real, asked = loaded(k), k.server.post, []

    def post(path, body, timeout=0):
        if path == "/v1/kv/extract":
            asked.append(body["brick_id"])  # an older server is asked for eight seconds, as with everything else
            if k.server.pages - k.server.used() < 100_000:
                raise kernel_module.ServerBusyError()
        return real(path, body, timeout)

    monkeypatch.setattr(k.server, "post", post)
    rounds = [quiet()[0] for _ in range(3)]
    assert len(asked) in (1, 6) and len(set(asked)) == 1 and loaded(k) == here and not aside(k)
    assert k.idle_work.line() == "no files are stored again now, the card has no room"
    k.server.pages += 100_000  # others have left
    n, stored = quiet()
    assert n < 20 and stored and len(stored) == len(set(stored)) and k.idle_work.line().startswith("while nobody asked, ")


def test_the_overview_says_what_was_done(k, says, quiet) -> None:
    from kvlink.studio.coding_workspace_api import build_overview_snapshot

    left_behind(k)
    n = len(quiet()[1])
    assert n == 5 and build_overview_snapshot(k)["workspace"]["idle_work"].startswith(f"while nobody asked, {n} files were stored again in a better place, last at ")

"""The quiet compile after a deleted line, at the edges: Forget in between, a brick that rests, a server that is busy."""
from __future__ import annotations

import time

import pytest

from kvlink.studio import brick_fronts as bf
from kvlink.studio.kernel import StudioKernel
from test_brick_fronts import add, front, k, text_of  # noqa: F401
from test_deleted_lines import SECRET, deck, quiet, stored  # noqa: F401


def test_forget_of_another_file_before_the_quiet_moment(deck):
    (deck.workspace_root / "daisy.md").write_text(text_of("daisy"), encoding="utf-8"); add(deck, "daisy"); quiet(deck)
    deck.write_file("ash.md", text_of("ash"), actor="human")
    daisy = next(b["id"] for b in deck.active_bricks if b.get("file") == "daisy.md")
    deck.forget_brick(daisy); quiet(deck)
    assert SECRET not in stored(deck)


def test_forget_of_a_taken_out_file_before_the_quiet_moment(deck):
    (deck.workspace_root / "daisy.md").write_text(text_of("daisy"), encoding="utf-8"); add(deck, "daisy"); quiet(deck)
    daisy = next(b["id"] for b in deck.active_bricks if b.get("file") == "daisy.md"); deck.evict_brick(daisy); quiet(deck)
    deck.write_file("ash.md", text_of("ash"), actor="human")
    deck.forget_brick(daisy); quiet(deck)
    assert SECRET not in stored(deck)


def test_a_brick_at_rest_is_tried_again_by_itself(deck):
    birch, cedar = (next(b["id"] for b in deck.active_bricks if b.get("file") == f"{n}.md") for n in ("birch", "cedar"))
    now = time.monotonic(); deck._repairs[birch] = [now] * bf.MAX_REPAIRS; deck._repairs[cedar] = [now] * bf.MAX_REPAIRS
    deck.write_file("ash.md", text_of("ash"), actor="human"); quiet(deck)
    assert SECRET in stored(deck)                  # they rest, so the text is still there
    assert deck._front_timer is not None, "nobody will try again until something changes"


def test_a_compile_that_fails_is_tried_again_by_itself(deck, monkeypatch):
    deck.write_file("ash.md", text_of("ash"), actor="human")
    def broken(*a, **k):
        raise RuntimeError("busy")
    monkeypatch.setattr(deck.adapter, "extract_brick", broken); deck._front_timer.cancel(); deck._refresh_when_idle(); monkeypatch.undo()
    assert deck._front_timer is not None, "nobody will try again until something changes"


def test_a_very_short_line(k):
    (k.workspace_root / "ash.md").write_text(text_of("ash") + "\nx=7\n", encoding="utf-8"); add(k, "ash", "birch", "cedar"); quiet(k)
    assert "\nx=7\n" in front(k, "cedar")
    k.write_file("ash.md", text_of("ash"), actor="human"); quiet(k)
    assert "\nx=7\n" not in stored(k)


def test_a_line_that_moves_to_another_file_goes_too(deck):
    deck.write_file("ash.md", text_of("ash"), actor="human"); deck.write_file("birch.md", text_of("birch") + f"\n{SECRET}\n", actor="human"); quiet(deck)
    deck.write_file("birch.md", text_of("birch"), actor="human"); quiet(deck)
    assert SECRET not in stored(deck)


def test_studio_closed_before_the_quiet_moment(deck: StudioKernel) -> None:
    """The old text lies in the state folder until Studio is opened again. The README says so."""
    folder = deck._fronts._dir
    deck.write_file("ash.md", text_of("ash"), actor="human")
    deck.close()
    assert not deck._front_timer.is_alive() and SECRET in "".join(p.read_text(encoding="utf-8") for p in folder.iterdir())


def step(k: StudioKernel) -> float:
    """What the timer does now, by hand. Returns how long it waits for the next time, 0 for never."""
    k._front_timer.cancel()
    k._refresh_when_idle()
    return k._front_timer.interval if k._front_timer else 0


def test_the_next_try_waits_for_the_shortest_rest(deck: StudioKernel) -> None:
    birch, cedar = (next(b["id"] for b in deck.active_bricks if b.get("file") == f"{n}.md") for n in ("birch", "cedar"))
    now = time.monotonic()
    deck._repairs[birch] = [now] * bf.MAX_REPAIRS
    deck._repairs[cedar] = [now - bf.REPAIR_WINDOW + 100] * bf.MAX_REPAIRS
    deck.write_file("ash.md", text_of("ash"), actor="human")
    assert 90 < step(deck) <= 100
    deck._repairs[cedar] = [now - bf.REPAIR_WINDOW + 5] * bf.MAX_REPAIRS
    assert step(deck) == bf.IDLE_SECONDS == 20, "never sooner than that"
    deck._repairs.clear()
    quiet(deck)
    assert SECRET not in stored(deck)


def test_after_three_failures_it_waits_for_a_change(deck: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    deck.write_file("ash.md", text_of("ash"), actor="human")
    tries = []

    def broken(*a, **k):
        tries.append(1)
        raise RuntimeError("busy")
    with monkeypatch.context() as m:
        m.setattr(deck.adapter, "extract_brick", broken)
        assert [step(deck), step(deck), step(deck)] == [20, 20, 0] and len(tries) == 3
    deck.write_file("birch.md", text_of("birch") + "one more line of the birch\n", actor="human")
    assert deck._front_timer is not None
    quiet(deck)
    assert SECRET not in stored(deck)


def test_a_success_in_between_starts_the_count_again(deck: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    deck.write_file("ash.md", text_of("ash"), actor="human")
    good, busy, waits = deck.adapter.extract_brick, [True, True, False, True, True, False], []

    def sometimes(*a, **k):
        if len(waits) < len(busy) and busy[len(waits)]:
            raise RuntimeError("busy")
        return good(*a, **k)
    monkeypatch.setattr(deck.adapter, "extract_brick", sometimes)
    while deck._front_timer is not None and len(waits) < 20:
        waits.append(step(deck))
    assert waits == [20, 20, 1, 20, 20, 0] and SECRET not in stored(deck)

"""After an edit that takes a line out, the old text leaves the stored fronts by itself, and nobody waits for it."""
from __future__ import annotations

from pathlib import Path

import pytest

from kvlink.studio import brick_fronts as bf
from kvlink.studio.kernel import StudioKernel
from test_brick_fronts import FrontAdapter, add, compiled, front, k, make, text_of  # noqa: F401

SECRET = "door_code = 'zebra-4711'"
WITH = text_of("ash") + f"\n{SECRET}\n"


def stored(k: StudioKernel) -> str:
    """All that the store of fronts holds, in memory and on disk."""
    s = k._fronts
    every = [*s.recs.values(), *(r for rows in s.older.values() for r in rows), *(r for rows in s.threads.values() for r in rows.values())]
    texts = [s.text(p["sha"]) or "" for r in every for p in (r["slot0"], *r["files"])]
    disk = [p.read_text(encoding="utf-8") for p in [s._path, *s._dir.iterdir()]]
    return "\n".join([*texts, *s._texts.values(), *disk])


def quiet(k: StudioKernel) -> list[str]:
    """What the timer does while nobody asks."""
    done: list[str] = []
    for _ in range(50):  # a brick that rests sets the timer again and again
        if k._front_timer is None:
            break
        k._front_timer.cancel()  # by hand, not beside the real timer
        before = len(k.adapter.compiled)
        k._refresh_when_idle()
        done += k.adapter.compiled[before:]
    return done


@pytest.fixture()
def deck(k: StudioKernel) -> StudioKernel:
    (k.workspace_root / "ash.md").write_text(WITH, encoding="utf-8")
    add(k, "ash", "birch", "cedar")
    quiet(k)
    assert SECRET in front(k, "birch") and SECRET in front(k, "cedar") and SECRET in stored(k)
    return k


def test_a_deleted_line_leaves_after_the_answer(deck: StudioKernel) -> None:
    ash = next(b["id"] for b in deck.active_bricks if b.get("file") == "ash.md")
    now = compiled(deck, lambda: deck.write_file("ash.md", text_of("ash"), actor="human"))
    assert now == [ash], "the edit itself reads only the edited file again"
    assert SECRET in front(deck, "cedar"), "today's front stays in use until there is time"
    assert deck._front_timer is not None and deck._front_timer.interval == bf.OLD_LINES_SECONDS == 5
    assert len(quiet(deck)) == 2
    assert SECRET not in stored(deck) and SECRET not in front(deck, "birch") + front(deck, "cedar")
    assert deck._front_timer is None and compiled(deck, deck.sync_kv) == []


def test_without_the_new_rule_it_stays(deck: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    """So the test above can fail."""
    monkeypatch.setattr(bf.FrontStore, "has_old_lines", lambda *a: False)
    deck.write_file("ash.md", text_of("ash"), actor="human")
    assert quiet(deck) == [] and SECRET in stored(deck)


def test_an_edit_that_only_adds_lines_starts_nothing(deck: StudioKernel) -> None:
    deck.write_file("ash.md", WITH + "one more line of the ash\n", actor="human")
    assert deck._front_timer is None and SECRET in front(deck, "cedar")


def test_it_gives_way_to_a_question(deck: StudioKernel) -> None:
    deck.write_file("ash.md", text_of("ash"), actor="human")
    deck.adapter.compiled.clear()
    deck._pinned_generations["g"] = {}
    deck._refresh_when_idle()
    assert deck.adapter.compiled == [] and deck._front_timer is not None
    deck._pinned_generations.clear()
    deck._refresh_when_idle()
    assert len(deck.adapter.compiled) == 1, "one file at a time, so that a question waits for one at most"
    assert deck._front_timer is not None


def test_a_compile_that_fails_leaves_the_brick_in_use(deck: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    deck.write_file("ash.md", text_of("ash"), actor="human")
    before = front(deck, "birch"), front(deck, "cedar")

    def broken(*a, **k):
        raise RuntimeError("the model server is busy")
    monkeypatch.setattr(deck.adapter, "extract_brick", broken)
    assert deck.repair_old_lines() is None
    monkeypatch.undo()
    deck.sync_kv()
    assert (front(deck, "birch"), front(deck, "cedar")) == before
    quiet(deck)
    assert SECRET not in stored(deck)


def test_a_file_that_was_taken_out_loses_its_front_at_once(deck: StudioKernel) -> None:
    cedar = next(b["id"] for b in deck.active_bricks if b.get("file") == "cedar.md")
    deck.evict_brick(cedar)
    assert cedar in deck._fronts.recs
    deck.write_file("ash.md", text_of("ash"), actor="human")
    assert cedar not in deck._fronts.recs and cedar not in deck._parked
    quiet(deck)
    assert SECRET not in stored(deck)
    deck.mount_file("cedar.md")
    assert SECRET not in front(deck, "cedar") and "MARK-ash" in front(deck, "cedar")


def test_the_edited_file_was_taken_out(deck: StudioKernel) -> None:
    """It is read again when it comes back; then the lines are gone from the others too."""
    ash = next(b["id"] for b in deck.active_bricks if b.get("file") == "ash.md")
    deck.evict_brick(ash)
    (deck.workspace_root / "ash.md").write_text(text_of("ash"), encoding="utf-8")
    deck.mount_file("ash.md")
    quiet(deck)
    assert SECRET not in stored(deck)


def test_the_edited_file_is_taken_out_before_the_quiet_moment(deck: StudioKernel) -> None:
    ash = next(b["id"] for b in deck.active_bricks if b.get("file") == "ash.md")
    deck.write_file("ash.md", text_of("ash"), actor="human")
    deck.evict_brick(ash)
    assert len(quiet(deck)) == 2 and deck._front_timer is None and SECRET not in stored(deck)


def test_the_edited_file_goes_along_as_plain_text(deck: StudioKernel) -> None:
    """A file that has become short is in the deck, but in no brick."""
    deck.write_file("ash.md", "# ash\nMARK-ash-r0.\n", actor="human")
    quiet(deck)
    assert deck._front_timer is None and SECRET not in stored(deck)


def test_a_repair_that_is_no_use_is_not_tried_for_ever(deck: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    deck.write_file("ash.md", text_of("ash"), actor="human")
    monkeypatch.setattr(bf.FrontStore, "behind_old_lines", lambda self, bodies: sorted(i for i in bodies if i in self.recs))
    n = 0
    while deck._front_timer is not None and n < 40:
        deck._front_timer.cancel()
        deck._refresh_when_idle()
        n += 1
    assert deck._front_timer is None and n <= 5
    deck.write_file("birch.md", text_of("birch", 1), actor="human")
    assert deck._front_timer is not None, "something has changed, so it is worth another try"


def test_the_pause_is_short_between_two_files_and_long_after_a_change(deck: StudioKernel) -> None:
    deck.write_file("ash.md", text_of("ash"), actor="human")
    assert deck._front_timer.interval == bf.OLD_LINES_SECONDS
    deck._front_timer.cancel()
    deck._refresh_when_idle()
    assert deck._front_timer.interval == bf.REPAIR_SECONDS
    deck.write_file("birch.md", text_of("birch", 1), actor="human")
    assert deck._front_timer.interval == bf.OLD_LINES_SECONDS


def test_a_saved_conversation(deck: StudioKernel) -> None:
    deck._fronts.save_thread("other", [b["id"] for b in deck.active_bricks])
    deck.write_file("ash.md", text_of("ash"), actor="human")
    assert all(SECRET not in (deck._fronts.text(p["sha"]) or "") for r in deck._fronts.threads["other"].values() for p in r["files"])
    quiet(deck)
    assert SECRET not in stored(deck)


def test_a_restart_before_the_quiet_moment(tmp_path: Path) -> None:
    k = make(tmp_path)
    (k.workspace_root / "ash.md").write_text(WITH, encoding="utf-8")
    add(k, "ash", "birch", "cedar")
    k.write_file("ash.md", text_of("ash"), actor="human")
    assert SECRET in stored(k)
    k.close()
    again = make(tmp_path)
    try:
        assert isinstance(again.adapter, FrontAdapter)
        add(again, "ash", "birch", "cedar")
        quiet(again)
        assert SECRET not in stored(again)
    finally:
        again.close()


def test_a_closed_studio_compiles_nothing(deck: StudioKernel) -> None:
    deck.write_file("ash.md", text_of("ash"), actor="human")
    deck.close()
    deck.adapter.compiled.clear()
    assert deck.repair_old_lines() is None and deck.adapter.compiled == []


# --- An agent that is refused beside a cut learns where it can go on ------------------------------

def test_a_refused_agent_learns_which_lines_it_can_change(k: StudioKernel) -> None:
    text = "".join(f"Row {i} of the plan says {i * 7} trees grow here.\n" for i in range(1, 31))
    (k.workspace_root / "ash.md").write_text(text, encoding="utf-8")
    k.mount_file("ash.md")
    hidden = "Row 15 of the plan says 105 trees grow here."
    assert k.cut_from_editor("ash.md", text.index(hidden), text.index(hidden) + len(hidden), hidden)["ok"]
    no = k.edit_beside_cuts("ash.md", "Row 16 of the plan", "Row sixteen of the plan")
    assert "Lines you can change: 1 to " in no["error"] and hidden not in no["error"]
    seen = k.text_for_model("ash.md")[0].split("\n")
    ranges = no["error"].split("Lines you can change: ")[1].split(". ")[0].split(", ")
    free = [n for r in ranges for n in range(int(r.split(" to ")[0]), int(r.split(" to ")[-1]) + 1)]
    assert len(free) > 20
    for n in free:  # what it says holds
        if seen[n - 1].strip():
            assert "updated" in k.edit_beside_cuts("ash.md", seen[n - 1], seen[n - 1] + " And more."), n
    for n in set(range(1, len(seen) + 1)) - set(free):
        if seen[n - 1].strip():
            assert k.edit_beside_cuts("ash.md", seen[n - 1], seen[n - 1] + " And more.").get("error"), n


def test_a_small_file_has_no_free_line(k: StudioKernel) -> None:
    text = "one birch\nPASSWORD = hunter2\ntwo birches\n"
    (k.workspace_root / "ash.md").write_text(text, encoding="utf-8")
    k.mount_file("ash.md")
    assert k.cut_from_editor("ash.md", 10, 28, "PASSWORD = hunter2")["ok"]
    assert "No whole line" in k.edit_beside_cuts("ash.md", "one birch", "a birch")["error"]

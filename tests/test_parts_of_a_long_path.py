"""Two parts of a file in a deep folder are two things: in the deck, after Forget, Undo and a restart, and in the lists. CPU only.

Until December 27, 2026 the number of a part was its name cut at 40 characters, so a long path left nothing of the part in it. Decks,
sets and conversations with such numbers are opened here as that version left them (`before`).
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Iterator

import pytest

from kvlink.studio import forgotten_since, graph, part_ids
from kvlink.studio.graph import StudioGraph
from kvlink.studio.kept import Neighbours
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.part_ids import slugify_id

from test_cuts import FILE, LOST, SECRET
from test_deck_after_restart import Studio, ask, hide
from test_file_tree import node
from test_forget_everywhere import forget, two  # noqa: F401
from test_os_brick_fronts import serve  # noqa: F401
from test_undo_after_restart import again

DEEP = "research/experiments/attention_kernels/variants/block_sparse_router.py"
NEXT = "research/experiments/attention_kernels/variants/block_dense_router.py"
FIRST, SECOND = "ALPHA_7421", "OMEGA_9035"
TEXT = f"{FIRST} = 1\n" + "# the ash grows by the river\n" * 40 + f"{SECOND} = 2\n" + "# the birch grows on the hill\n" * 40
HALF = TEXT.index(SECOND)
ONE, TWO = {"start_char": 0, "end_char": 100}, {"start_char": HALF, "end_char": HALF + 100}


def put(s: Studio, name: str, words: str = TEXT) -> str:
    (s.ws / name).parent.mkdir(parents=True, exist_ok=True)
    (s.ws / name).write_text(words, encoding="utf-8")
    return name


@pytest.fixture()
def s(tmp_path: Path) -> Iterator[Studio]:
    studio = Studio(tmp_path)
    put(studio, DEEP), put(studio, NEXT, TEXT.replace(FIRST, "GAMMA_1").replace(SECOND, "DELTA_2"))
    yield studio
    for k in studio.open:
        k.close()


def old_id(prefix: str, name: str) -> str:
    """As the versions until December 27, 2026 made it."""
    return f"{prefix}_{re.sub(r'[^a-zA-Z0-9_]+', '_', name).strip('_').lower()[:40] or 'item'}"


@pytest.fixture()
def before(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Loads a part as the older version did."""
    def load(k: StudioKernel, name: str, **part: Any) -> str:
        with monkeypatch.context() as m:
            m.setattr(StudioGraph, "id_of_part", lambda self, rel, label, held=(): old_id("subdoc", f"{rel}_{label}"), raising=False)
            return str(k.mount_subdoc(name, **part)["brick"]["id"])
    return load


def load(k: StudioKernel, name: str = DEEP, **part: Any) -> str:
    return str(k.mount_subdoc(name, **part)["brick"]["id"])


def parts(k: StudioKernel) -> dict[str, str]:
    """What is loaded: number -> the text."""
    return {str(b["id"]): str(b["content"]) for b in k.active_bricks if b.get("kind") == "subdoc"}


def move(s: Studio, old: str, new: str) -> None:
    """As another program does it."""
    (s.ws / new).parent.mkdir(parents=True, exist_ok=True)
    os.rename(s.ws / old, s.ws / new)


def keep(k: StudioKernel) -> str:
    return str(k.save_snapshot("x")["snapshot"]["id"])


def words(k: StudioKernel) -> set[str]:
    return {w for w in (FIRST, SECOND, "GAMMA_1", "DELTA_2") if any(w in t for t in parts(k).values())}


# --- what was lost ---


def test_the_second_part_does_not_take_the_place_of_the_first(s: Studio) -> None:
    a, b = load(s.k, **ONE), load(s.k, **TWO)
    assert a != b and words(s.k) == {FIRST, SECOND}
    said = ask(s.k)
    assert FIRST in said and SECOND in said
    ents = {e["id"]: e["content"] for e in s.k.graph.snapshot()["entities"].values() if e["kind"] == "subdoc"}
    assert FIRST in ents[a] and SECOND in ents[b]
    assert len({b["title"] for b in s.k.active_bricks if b.get("kind") == "subdoc"}) == 2


def test_a_second_press_takes_out_nothing_else(s: Studio) -> None:
    """`..._0_10` is a piece of `..._0_100`."""
    small, large = load(s.k, "ash.md", start_char=0, end_char=10), load(s.k, "ash.md", start_char=0, end_char=100)
    s.k.evict_brick(small)
    assert small in large and s.k.evict_brick(small)["ok"] is False and set(parts(s.k)) == {large}
    s.k.evict_brick("chars_0_100")  # by a piece of the number, as before
    assert not parts(s.k)


def test_the_same_part_is_loaded_once(s: Studio) -> None:
    assert load(s.k, **ONE) == load(s.k, **ONE) and len(parts(s.k)) == 1
    assert load(s.k, slice_key=SECOND) == load(s.k, slice_key=SECOND.lower())  # the same place, so the same text
    assert len(parts(s.k)) == 2


@pytest.mark.parametrize("names", [
    (DEEP, NEXT), ("notes/a-b.md", "notes/a_b.md"), ("notes/a b.md", "notes/a+b.md"), ("Notes.md", "notes.md"),
    ("剧本/第一章.md", "剧本/第二章.md"), ("Глава один.md", "Глава два.md"), ("müller.md", "möller.md"),
], ids=["long", "- and _", "space and +", "large letters", "Chinese", "Cyrillic", "umlauts"])
def test_parts_of_two_files_whose_names_look_alike(s: Studio, names: tuple[str, str]) -> None:
    put(s, names[0], TEXT), put(s, names[1], TEXT.replace(FIRST, "GAMMA_1"))
    ids = [load(s.k, n, **ONE) for n in names]
    assert len(set(ids)) == 2 and words(s.k) == {FIRST, "GAMMA_1"}
    whole = [s.k.mount_file(n)["brick"]["id"] for n in names]
    assert len({*whole, *ids}) == 4
    assert [s.k.graph.get_entity(i)["uri"] for i in whole] == [f"file://{n}" for n in names]


def test_entries_of_a_json_file_whose_names_look_alike(s: Studio) -> None:
    put(s, "runs.json", json.dumps({"a-b": [FIRST], "a.b": [SECOND], "A-B": ["GAMMA_1"]}))
    for key in ("a-b", "a.b", "A-B"):
        load(s.k, "runs.json", slice_key=key)
    assert words(s.k) == {FIRST, SECOND, "GAMMA_1"} and len(parts(s.k)) == 3


def test_forget_takes_out_the_part_that_was_named(s: Studio) -> None:
    a, b = load(s.k, **ONE), load(s.k, **TWO)
    s.k.forget_brick(b)
    assert words(s.k) == {FIRST} and a in parts(s.k)
    said = ask(s.k)
    assert FIRST in said and SECOND not in said
    k = again(s, killed=False)
    assert words(k) == {FIRST} and k.standing_notices() == []


def test_take_out_and_put_back_and_undo_mean_the_part_that_was_named(s: Studio) -> None:
    a, b = load(s.k, **ONE), load(s.k, **TWO)
    s.k.evict_brick(a)
    assert words(s.k) == {SECOND} and a in s.k.vault_bricks
    s.k.mount_entity(a)
    assert words(s.k) == {FIRST, SECOND}
    s.k.undo_event(), s.k.undo_event()
    assert set(parts(s.k)) == {a, b}
    s.k.undo_event()
    assert set(parts(s.k)) == {a} and words(s.k) == {FIRST}


@pytest.mark.parametrize("killed", [True, False])
def test_both_are_there_after_a_restart_and_undo_goes_on(s: Studio, killed: bool) -> None:
    a, b = load(s.k, **ONE), load(s.k, **TWO)
    k = again(s, killed)
    assert set(parts(k)) == {a, b} and words(k) == {FIRST, SECOND}
    assert k.undo_event()["ok"] and words(k) == {FIRST}


def test_a_set_brings_back_both(s: Studio) -> None:
    load(s.k, **ONE), load(s.k, **TWO)
    snap = s.k.save_snapshot("both")["snapshot"]["id"]
    for i in list(parts(s.k)):
        s.k.evict_brick(i)
    res = s.k.restore_snapshot(snap)
    assert words(s.k) == {FIRST, SECOND} and res["skipped_missing"] == []


def test_a_conversation_brings_back_both_and_a_restart_after_that_too(s: Studio) -> None:
    ids = {load(s.k, **ONE), load(s.k, **TWO)}
    first = s.k.active_thread_id
    s.k.create_thread(title="other")
    s.k.vault_bricks.clear()  # only the graph knows them
    s.k.select_thread(first)
    assert set(parts(s.k)) == ids and words(s.k) == {FIRST, SECOND}
    assert {b["slice_label"] for b in s.k.active_bricks if b.get("kind") == "subdoc"} == {"chars:0..100", f"chars:{HALF}..{HALF + 100}"}
    k = again(s)
    assert words(k) == {FIRST, SECOND} and k.standing_notices() == []


def test_after_an_edit_a_part_keeps_its_number_and_takes_no_other_place(s: Studio) -> None:
    a = load(s.k, slice_key=SECOND)
    s.k.write_file(DEEP, "# a new first line\n" + TEXT, actor="human")
    assert load(s.k, slice_key=SECOND) == a and len(parts(s.k)) == 1


def test_a_renamed_file_and_a_new_one_under_its_old_name(s: Studio) -> None:
    a = load(s.k, **ONE)
    s.k.graph.move_file(DEEP, "research/router.py")
    b = load(s.k, **ONE)
    assert a != b and s.k.graph.get_entity(a)["uri"] == "file://research/router.py" and s.k.graph.get_entity(b)["uri"] == f"file://{DEEP}"


# A file can come to a name by a rename too. When that was is not kept, so the time at which a file was first seen does not say who had the name.

DRAFT = TEXT.replace(FIRST, "GAMMA_1").replace(SECOND, "DELTA_2")


def new_names(s: Studio, *pairs: tuple[str, str]) -> None:
    for old, new in pairs:
        move(s, old, new), s.k.list_files(actor="human", include_hashes=False)


def seen(s: Studio, *names: str) -> None:
    """Studio gets to know them, one after the other."""
    for name in names:
        s.k.evict_brick(s.k.mount_file(name)["brick"]["id"])
        time.sleep(0.002)


@pytest.mark.parametrize("folder", ["", f"{Path(DEEP).parent}/"], ids=["short", "deep"])
@pytest.mark.parametrize("first", ["final", "draft"])
@pytest.mark.parametrize("when", ["before", "after", "still loaded"])
def test_a_set_and_undo_when_a_draft_has_taken_the_name_of_the_final_text(s: Studio, folder: str, first: str, when: str) -> None:
    final, old, draft = f"{folder}final.md", f"{folder}final_old.md", f"{folder}draft.md"
    put(s, final), put(s, draft, DRAFT)
    seen(s, *sorted((final, draft), reverse=first == "final"))
    names = (final, old), (draft, final)
    if when != "before":
        new_names(s, *names)
    a = load(s.k, final, **ONE)
    snap = keep(s.k)
    if when != "still loaded":
        s.k.evict_brick(a)
    if when == "before":
        new_names(s, *names)
    file, word = (old, FIRST) if when == "before" else (final, "GAMMA_1")
    s.k.restore_snapshot(snap)
    assert words(s.k) == {word} and [b["file"] for b in s.k.active_bricks if b.get("kind") == "subdoc"] == [file]
    s.k.mount_file("ash.md")
    k = again(s)
    assert k.undo_event()["ok"] and words(k) == {word}
    assert {b["file"] for b in k.active_bricks if b.get("file")} == {file}


@pytest.mark.parametrize("first", ["a.md", "b.md"])
@pytest.mark.parametrize("timeless", [False, True], ids=["", "a set without its time"])
def test_a_set_after_two_files_have_swapped_their_names(s: Studio, first: str, timeless: bool) -> None:
    put(s, "a.md"), put(s, "b.md", DRAFT)
    seen(s, *sorted(("a.md", "b.md"), reverse=first == "b.md"))
    a = load(s.k, "a.md", **ONE)
    snap = keep(s.k)
    if timeless:
        s.k._change_snapshots(lambda sets, made: ([{**x, "created_at": 0} for x in sets], made))
    s.k.evict_brick(a)
    new_names(s, ("a.md", "c.md"), ("b.md", "a.md"), ("c.md", "b.md"))
    s.k.restore_snapshot(snap)
    assert words(s.k) == {FIRST} and [b["file"] for b in s.k.active_bricks if b.get("kind") == "subdoc"] == ["b.md"]


def test_undo_brings_the_whole_file_and_its_part_after_a_draft_has_taken_the_name(s: Studio) -> None:
    put(s, "final.md"), put(s, "draft.md", DRAFT)
    seen(s, "draft.md", "final.md")
    new_names(s, ("final.md", "final_old.md"), ("draft.md", "final.md"))
    whole = s.k.mount_file("final.md")["brick"]["id"]
    load(s.k, "final.md", **ONE), s.k.evict_brick(whole, exact_only=True)
    k = again(s)
    assert k.undo_event()["ok"] and {b["file"] for b in k.active_bricks if b.get("file")} == {"final.md"} and words(k) == {"GAMMA_1"}


@pytest.mark.parametrize("name", [DEEP, "ash.md"])
def test_a_pinned_part_stays_pinned_when_it_is_loaded_again(s: Studio, name: str) -> None:
    word = FIRST if name == DEEP else "WORD_ash"
    s.k.pin_brick(load(s.k, name, slice_key=word), pinned=True)
    put(s, name, "one\ntwo\n" + (s.ws / name).read_text())
    a = load(s.k, name, slice_key=word)
    assert [b["pinned"] for b in s.k.active_bricks if b["id"] == a] == [True] and s.k.graph.get_entity(a)["pinned"]
    s.k.evict_brick(a), load(s.k, name, slice_key=word)
    assert [b["pinned"] for b in s.k.active_bricks if b["id"] == a] == [False], "it was taken out in between"


def test_the_same_word_after_a_change_outside_is_the_same_part(s: Studio) -> None:
    """A word stands for the first place that has it. After the change that place is another one."""
    runs = [{"id": "foo", "x": FIRST}, {"id": "bar", "x": SECOND}]
    put(s, "runs.json", json.dumps(runs))
    for name, word in ((DEEP, SECOND), ("ash.md", "WORD_ash"), ("runs.json", "foo")):
        a = load(s.k, name, slice_key=word)
        old = (s.ws / name).read_text()
        put(s, name, json.dumps([{"id": "new"}, *runs]) if name == "runs.json" else f"one\ntwo\n{old}")
        for same in {word, word if name == "runs.json" else word.swapcase()}:
            assert load(s.k, name, slice_key=same) == a and len(parts(s.k)) == 1
        s.k.evict_brick(a)
    load(s.k, "runs.json", slice_key="foo"), load(s.k, "runs.json", slice_key="bar")
    assert len(parts(s.k)) == 2


def test_two_places_of_one_word_are_two_parts(s: Studio) -> None:
    put(s, DEEP, TEXT + f"{SECOND} = 3\n" + "# more\n" * 40)
    later = len(TEXT)
    a, b = load(s.k, slice_key=SECOND), load(s.k, start_char=later, end_char=later + 100)
    put(s, DEEP, "# one\n" + TEXT + f"{SECOND} = 3\n" + "# more\n" * 40)
    assert load(s.k, slice_key=SECOND) == a and set(parts(s.k)) == {a, b}


def test_a_part_that_a_set_brings_out_of_the_graph_is_there_after_a_restart(s: Studio) -> None:
    """The set was made in another conversation, so here nothing has the part but the graph."""
    s.k.create_thread(title="second")
    ids = {load(s.k, **ONE), load(s.k, slice_key=SECOND)}
    snap = keep(s.k)
    for i in ids:
        s.k.evict_brick(i, exact_only=True)
    s.k.vault_bricks.clear()
    s.k.restore_snapshot(snap)
    assert set(parts(s.k)) == ids
    k = again(s)
    assert set(parts(k)) == ids and words(k) == {FIRST, SECOND} and k.standing_notices() == []


@pytest.mark.parametrize("how", ["a set", "a conversation"])
def test_a_part_out_of_the_graph_has_the_name_that_its_file_has_now(s: Studio, how: str) -> None:
    s.k.mount_file(DEEP), load(s.k, **ONE)
    snap, first = keep(s.k), s.k.active_thread_id
    s.k.create_thread(title="other")
    for b in list(s.k.active_bricks):
        s.k.evict_brick(b["id"], exact_only=True)
    s.k.vault_bricks.clear()
    move(s, DEEP, "moved/other.py"), s.k.list_files(actor="human", include_hashes=False)
    s.k.restore_snapshot(snap) if how == "a set" else s.k.select_thread(first)
    assert {b["file"] for b in s.k.active_bricks if b.get("kind") == "subdoc"} == {"moved/other.py"}


# --- the numbers ---


@pytest.mark.parametrize("name", ["src/main.py", "README.md", "a.md_chars:0..100", "x" * 40, "docs/Some Notes (old).txt", "...", "tests/test_a-b.py"])
def test_a_name_that_is_not_cut_keeps_its_number(name: str) -> None:
    assert slugify_id("ent", name) == old_id("ent", name)


def test_a_part_of_a_short_path_keeps_its_number(s: Studio) -> None:
    assert load(s.k, "ash.md", start_char=0, end_char=100) == "subdoc_ash_md_chars_0_100"
    assert s.k.mount_file("ash.md")["brick"]["id"] == "ent_ash_md"


def test_cut_names_differ_and_do_not_begin_like_the_old_ones() -> None:
    names = [f"{DEEP}_chars:{n}..{n + 100}" for n in range(3000)]
    ids = {slugify_id("subdoc", n) for n in names}
    old = {old_id("subdoc", n) for n in names}
    assert len(ids) == 3000 and len(old) == 1
    assert not any(i.startswith(o) or o in i for i in ids for o in old)  # `evict_brick` looks for a piece of the number, a server for its beginning
    assert all(re.fullmatch(r"[a-z0-9_]+", i) for i in ids)


def test_names_without_latin_letters_have_the_same_numbers_in_whatever_order_they_come() -> None:
    names = ["剧本/第一章.md", "剧本/第二章.md", "Глава один.md", "Глава два.md", "müller.md", "möller.md"]
    assert len({old_id("ent", n) for n in names}) == 2 and len({slugify_id("ent", n) for n in names}) == 6


def test_two_equal_marks_still_give_two_numbers(s: Studio, monkeypatch: pytest.MonkeyPatch) -> None:
    real = part_ids.mark_of
    monkeypatch.setattr(part_ids, "mark_of", lambda name: real(name) if chr(0) in name else "0" * part_ids.MARK)
    assert load(s.k, **ONE) != load(s.k, **TWO) and words(s.k) == {FIRST, SECOND}
    assert s.k.mount_file(DEEP)["brick"]["id"] != s.k.mount_file(NEXT)["brick"]["id"]


def test_a_file_that_comes_with_the_number_of_another_gets_its_own(s: Studio) -> None:
    """The writing desk makes numbers in the browser when scenes are put in order."""
    g = s.k.graph
    a, b = (g.upsert_entity({"id": old_id("ent", n), "kind": "file", "title": n, "uri": f"file://{n}"})["id"] for n in (DEEP, NEXT))
    assert a != b and g.get_entity(a)["uri"] == f"file://{DEEP}" and g.get_entity(b)["uri"] == f"file://{NEXT}"
    assert g.upsert_entity({"id": old_id("ent", NEXT), "kind": "file", "title": "x", "uri": f"file://{NEXT}"})["id"] == b
    g.entities[f"{a}_2"] = graph.Entity(id=f"{a}_2", kind="file", title="c.py", uri="file://c.py")  # as an older version numbered it
    assert g.upsert_entity({"id": a, "kind": "file", "title": "c.py", "uri": "file://c.py"})["id"] == f"{a}_2"


# --- numbers from before ---


def test_a_part_from_before_keeps_its_number(s: Studio, before: Any) -> None:
    old = before(s.k, DEEP, **ONE)
    k = again(s)
    assert set(parts(k)) == {old} and words(k) == {FIRST}
    assert load(k, **ONE) == old and len(parts(k)) == 1
    new = load(k, **TWO)
    assert new != old and words(k) == {FIRST, SECOND}
    k.undo_event()
    assert set(parts(k)) == {old}


def test_opening_an_older_project_writes_nothing_into_its_graph(s: Studio, before: Any) -> None:
    before(s.k, DEEP, **ONE), s.k.mount_file("ash.md")
    s.k.close()
    file = s.k.graph.graph_path
    was = json.loads(file.read_text())
    k = again(s)
    now = json.loads(file.read_text())
    assert now["entities"].keys() == was["entities"].keys() and now["edges"] == was["edges"] and words(k) == {FIRST}


def test_undo_keeps_a_part_whose_file_was_renamed_though_a_new_file_has_its_old_name(s: Studio) -> None:
    s.k.mount_file(DEEP), load(s.k, **ONE), s.k.mount_file("ash.md")
    move(s, DEEP, "moved/other.py"), s.k.list_files(actor="human", include_hashes=False)
    put(s, DEEP, "GAMMA_1 = 1\n" + TEXT), s.k.list_files(actor="human", include_hashes=False)
    s.k.index_file(DEEP, "GAMMA_1 = 1\n" + TEXT)
    k = again(s)
    assert words(k) == {FIRST}
    assert k.undo_event()["ok"] and words(k) == {FIRST}  # `ash.md` is out
    assert [b["file"] for b in k.active_bricks if b.get("kind") == "subdoc"] == ["moved/other.py"]


def test_undo_of_before_brings_back_the_part_that_was_there(s: Studio, before: Any) -> None:
    """Both had one number, so the older version kept two steps with the same number for two texts."""
    assert before(s.k, DEEP, **ONE) == before(s.k, DEEP, **TWO) and words(s.k) == {SECOND}
    k = again(s)
    assert words(k) == {SECOND}
    assert k.undo_event()["ok"] and words(k) == {FIRST}


def test_a_set_of_before_brings_back_its_own_part(s: Studio, before: Any) -> None:
    s.k.pin_brick(before(s.k, DEEP, **ONE))
    snap = s.k.save_snapshot("first")["snapshot"]["id"]
    for d in s.k.snapshots[-1]["bricks"]:
        d.pop("asked", None)  # as it was kept then
    before(s.k, DEEP, **TWO)
    res = s.k.restore_snapshot(snap)
    assert words(s.k) == {FIRST} and res["skipped_missing"] == [] and len(res["restored_ids"]) == 1
    assert [b["pinned"] for b in s.k.active_bricks if b.get("kind") == "subdoc"] == [True]
    s.k.undo_event()
    assert words(s.k) == {SECOND}


def test_a_set_of_before_names_a_part_that_is_not_there_any_more(s: Studio, before: Any) -> None:
    before(s.k, DEEP, slice_key=FIRST)
    snap = s.k.save_snapshot("first")["snapshot"]["id"]
    before(s.k, DEEP, **TWO)
    put(s, DEEP, TEXT.replace(FIRST, "nothing"))
    res = s.k.restore_snapshot(snap)
    assert words(s.k) == set() and len(res["skipped_missing"]) == 1 and FIRST in res["skipped_missing"][0]
    assert res["missing"] == res["skipped_missing"]  # the page says these


@pytest.mark.parametrize("known", [True, False], ids=["followed", "nobody looked yet"])
@pytest.mark.parametrize("new", ["moved/other_name.py", f"moved/{Path(DEEP).name}"], ids=["another name", "another folder"])
@pytest.mark.parametrize("part", [{"slice_key": FIRST}, ONE], ids=["a word", "a place"])
def test_a_set_of_before_finds_its_part_in_a_renamed_file(s: Studio, before: Any, new: str, known: bool, part: dict[str, Any]) -> None:
    s.k.evict_brick(s.k.mount_file(DEEP)["brick"]["id"])
    before(s.k, DEEP, **part)
    snap = keep(s.k)
    before(s.k, DEEP, **TWO)
    move(s, DEEP, new)
    if known:
        s.k.list_files(actor="human", include_hashes=False)
    res = s.k.restore_snapshot(snap)
    assert FIRST in "".join(parts(s.k).values()) and res["skipped_missing"] == [] and len(parts(s.k)) == 1
    assert [b["file"] for b in s.k.active_bricks if b.get("kind") == "subdoc"] == [new]


def test_sets_of_before_and_after_a_rename_mean_the_file_of_their_time(s: Studio, before: Any) -> None:
    """The file got another name, a new one has its old name, and a part of that one took the number."""
    s.k.mount_file(DEEP)
    before(s.k, DEEP, **ONE)
    first = keep(s.k)
    move(s, DEEP, "moved/other.py"), s.k.list_files(actor="human", include_hashes=False)
    put(s, DEEP, TEXT.replace(FIRST, "GAMMA_1").replace(SECOND, "DELTA_2"))
    for b in list(s.k.active_bricks):
        s.k.evict_brick(b["id"], exact_only=True)
    s.k.vault_bricks.clear()
    time.sleep(0.01)
    s.k.mount_file(DEEP)
    before(s.k, DEEP, **ONE)
    second = keep(s.k)
    s.k.restore_snapshot(first)
    assert words(s.k) == {FIRST}
    before(s.k, DEEP, **TWO)
    s.k.restore_snapshot(second)
    assert words(s.k) == {"GAMMA_1"}


@pytest.mark.parametrize("names", [("notes/a-b.md", "notes/a_b.md"), ("剧本/第一章.md", "剧本/第二章.md")], ids=["- and _", "Chinese"])
@pytest.mark.parametrize("whole", [False, True], ids=["a part", "the whole file"])
def test_a_set_of_before_loads_nothing_of_another_file(s: Studio, before: Any, names: tuple[str, str], whole: bool) -> None:
    put(s, names[0], TEXT), put(s, names[1], TEXT.replace(FIRST, "GAMMA_1"))
    number = before(s.k, names[0], **ONE)
    snap = keep(s.k)
    assert before(s.k, names[1], **ONE) == number
    if whole:  # the older graph gave the whole file this number
        s.k.active_bricks = [{**b, "kind": "file", "title": names[1], "content": "GAMMA_1 whole"} if b["id"] == number else b for b in s.k.active_bricks]
    s.k.restore_snapshot(snap)
    assert words(s.k) == {FIRST} and not [b for b in s.k.active_bricks if "GAMMA_1" in b["content"]]


def test_a_set_of_before_loads_no_whole_file_for_a_part_of_it(s: Studio, before: Any) -> None:
    name = put(s, "剧本/第一章.md")
    number = before(s.k, name, **ONE)
    snap = keep(s.k)
    s.k.active_bricks = [{**b, "kind": "file", "title": name, "content": TEXT} if b["id"] == number else b for b in s.k.active_bricks]
    s.k.restore_snapshot(snap)
    assert words(s.k) == {FIRST} and not [b for b in s.k.active_bricks if SECOND in b["content"]]


def test_a_whole_file_does_not_get_the_number_of_a_part_of_it(s: Studio, before: Any) -> None:
    names = put(s, "剧本/第一章.md"), put(s, "剧本/第二章.md", TEXT.replace(FIRST, "GAMMA_1"))
    number = [before(s.k, n, **ONE) for n in names][0]
    assert s.k.mount_file(names[1])["brick"]["id"] != number


@pytest.mark.parametrize("keys", [("a-b", "a.b"), ("A-B", "a-b")])
def test_entries_of_json_that_had_one_number(s: Studio, before: Any, keys: tuple[str, str]) -> None:
    put(s, "runs.json", json.dumps({keys[0]: [FIRST], keys[1]: [SECOND]}))
    assert before(s.k, "runs.json", slice_key=keys[0]) == old_id("subdoc", f"runs.json_{keys[0]}")
    snap = keep(s.k)
    before(s.k, "runs.json", slice_key=keys[1])
    s.k.restore_snapshot(snap)
    assert words(s.k) == {FIRST}
    s.k.undo_event()
    k = again(s)
    assert words(k) == {SECOND}
    assert k.undo_event()["ok"] and words(k) == {FIRST}


def test_a_hidden_file_of_a_set_of_before_is_called_hidden(s: Studio, before: Any) -> None:
    before(s.k, DEEP, **ONE)
    snap = keep(s.k)
    before(s.k, NEXT, **ONE)
    hide(s.k, NEXT)
    res = s.k.restore_snapshot(snap)
    assert words(s.k) == {FIRST} and res["skipped_denied"] == []  # the hidden one has its number now
    s.k.undo_event()
    hide(s.k, DEEP)
    res = s.k.restore_snapshot(snap)
    assert words(s.k) == set() and (res["skipped_denied"], res["skipped_missing"], res["missing"]) == ([DEEP], [], [])


def test_a_hidden_file_that_the_graph_does_not_know_is_called_hidden_too(s: Studio, before: Any) -> None:
    before(s.k, DEEP, **ONE)
    snap = keep(s.k)
    before(s.k, NEXT, **ONE)
    hide(s.k, DEEP)
    s.k.graph.remove_entity(next(e.id for e in s.k.graph.entities.at(f"file://{DEEP}") if e.kind == "file"))
    res = s.k.restore_snapshot(snap)
    assert words(s.k) == set() and (res["skipped_denied"], res["missing"]) == ([DEEP], [])


def test_a_part_of_a_set_of_before_stays_out_if_a_cut_does_not_fit_any_more(s: Studio, before: Any) -> None:
    put(s, DEEP, FILE)
    before(s.k, DEEP, **ONE)
    snap = keep(s.k)
    before(s.k, DEEP, start_char=100, end_char=200)
    at = FILE.index(SECRET)
    assert s.k.cut_from_editor(DEEP, at, at + len(SECRET), SECRET)["ok"]
    s.k.write_file(DEEP, LOST, actor="human")
    res = s.k.restore_snapshot(snap)
    assert parts(s.k) == {} and (res["skipped_cut"], res["missing"]) == ([DEEP], [])


def test_a_set_looks_for_renamed_files_only_if_a_number_means_something_else(s: Studio, monkeypatch: pytest.MonkeyPatch) -> None:
    load(s.k, **ONE), load(s.k, **TWO)
    snap = keep(s.k)

    def look(*a: Any, **k: Any) -> Any:
        raise AssertionError("that is a look at the whole graph, or at the whole folder, for every row")

    monkeypatch.setattr(StudioGraph, "path_now", look)
    monkeypatch.setattr(part_ids, "bring", look)
    s.k.restore_snapshot(snap)
    assert words(s.k) == {FIRST, SECOND}


def test_a_set_looks_through_the_folder_once_for_files_that_are_gone(s: Studio, before: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    names = [put(s, f"lab_{i}/{DEEP}", f"{TEXT}# {i}\n") for i in range(4)]
    seen(s, *names)
    for name in names:
        before(s.k, name, **ONE)
    snap = keep(s.k)
    for name in names:
        s.k.evict_brick(before(s.k, name, **TWO))
    os.remove(s.ws / names[0]), os.remove(s.ws / names[1]), move(s, names[2], "moved/part.py")
    looks: list[int] = []
    real = StudioKernel.list_files
    monkeypatch.setattr(StudioKernel, "list_files", lambda self, *a, **k: looks.append(1) or real(self, *a, **k))
    res = s.k.restore_snapshot(snap)
    assert {b["file"] for b in s.k.active_bricks if b.get("kind") == "subdoc"} == {"moved/part.py", names[3]} and len(res["missing"]) == 2
    assert len(looks) == 1


@pytest.mark.parametrize("part", [{"slice_key": FIRST}, ONE], ids=["a word", "a place"])
def test_a_set_of_before_does_not_bring_back_a_part_that_was_forgotten(s: Studio, before: Any, part: dict[str, Any]) -> None:
    before(s.k, DEEP, **part)
    snap = s.k.save_snapshot("first")["snapshot"]["id"]
    before(s.k, DEEP, **TWO)
    s.k.forget_brick(load(s.k, **part))
    res = s.k.restore_snapshot(snap)
    assert words(s.k) == set() and res["forgotten"] == [DEEP]


def test_a_forgotten_part_stays_out_of_sets_though_another_part_was_loaded_since(s: Studio, before: Any) -> None:
    number = before(s.k, DEEP, **ONE)
    snap = keep(s.k)
    s.k.forget_brick(number)
    before(s.k, DEEP, **TWO)
    for note in (None, {DEEP: time.time()}):  # as it is noted now, and as the older version did, which did not say what was loaded
        if note:
            s.k.time_machine.set_meta(forgotten_since.KEY, json.dumps(note))
        res = s.k.restore_snapshot(snap)
        assert words(s.k) == set() and res["forgotten"] == [DEEP] and "Load it by name" in res["forgotten_line"]
        s.k.undo_event()


def test_a_part_of_a_forgotten_file_stays_out_of_sets_though_another_part_was_loaded_since(s: Studio, before: Any) -> None:
    number = before(s.k, DEEP, **ONE)
    snap = keep(s.k)
    s.k.evict_brick(number), s.k.vault_bricks.clear()
    s.k.forget_brick(s.k.mount_file(DEEP)["brick"]["id"])
    before(s.k, DEEP, **TWO)
    res = s.k.restore_snapshot(snap)
    assert words(s.k) == set() and res["forgotten"] == [DEEP]


@pytest.mark.parametrize("new_one", [False, True], ids=["renamed", "and a new file under the old name"])
def test_a_forgotten_part_stays_out_of_sets_after_its_file_was_renamed(s: Studio, before: Any, new_one: bool) -> None:
    s.k.evict_brick(s.k.mount_file(DEEP)["brick"]["id"])
    before(s.k, DEEP, **ONE)
    snap = keep(s.k)
    move(s, DEEP, "moved/other.py"), s.k.list_files(actor="human", include_hashes=False)
    if new_one:
        put(s, DEEP, "GAMMA_1\n"), s.k.mount_file(DEEP)
    s.k.forget_brick(load(s.k, "moved/other.py", **ONE))
    load(s.k, "moved/other.py", **TWO)
    res = s.k.restore_snapshot(snap)
    assert words(s.k) == set() and res["forgotten"] == ["moved/other.py"]


@pytest.mark.parametrize("name", [DEEP, "ash.md"])
def test_forgotten_and_loaded_again_counts_for_the_part_that_was_loaded(s: Studio, name: str) -> None:
    put(s, name)
    a, b = load(s.k, name, **ONE), load(s.k, name, **TWO)
    snap = keep(s.k)
    s.k.forget_brick(a)
    load(s.k, name, slice_key="birch")
    res = s.k.restore_snapshot(snap)
    assert set(parts(s.k)) == {b} and res["forgotten"] == [name]
    load(s.k, name, **ONE)  # by hand: now it is wanted again, as with whole files
    s.k.evict_brick(a), s.k.evict_brick(b)
    res = s.k.restore_snapshot(snap)
    assert set(parts(s.k)) == {a, b} and res["forgotten"] == []
    k = again(s)
    assert set(parts(k)) == {a, b} and k.standing_notices() == []


def test_the_whole_file_loaded_by_hand_brings_its_forgotten_part_into_sets_again(s: Studio) -> None:
    a = load(s.k, **ONE)
    snap = keep(s.k)
    s.k.forget_brick(a)
    s.k.evict_brick(s.k.mount_file(DEEP)["brick"]["id"])
    assert s.k.restore_snapshot(snap)["forgotten"] == []


def test_a_part_taken_out_and_put_back_after_it_was_forgotten_elsewhere_is_wanted(s: Studio) -> None:
    a = load(s.k, **ONE)
    snap = keep(s.k)
    s.k.forget_brick(a)
    s.k.evict_brick(load(s.k, slice_key=SECOND))
    b = next(i for i in s.k.vault_bricks)
    s.k.forgotten_since.write([DEEP], time.time(), None, forgotten_since.part_names(s.k.vault_bricks[b]))
    s.k.mount_entity(b)
    assert s.k.forgotten_since.any_of([DEEP], 0.0, [SECOND]) is False and s.k.restore_snapshot(snap)["forgotten"] == [DEEP]


def test_what_an_older_version_noted_as_loaded_again_goes_on_counting(s: Studio) -> None:
    """It wrote only the name of the file. A part that is loaded after that does not make the note void."""
    a = load(s.k, **ONE)
    s.k.forget_brick(a)
    s.k.forgotten_since.write([DEEP], time.time() + 0.001, None, ["other"])
    load(s.k, **ONE)
    s.k.time_machine.set_meta(forgotten_since.KEY, json.dumps({DEEP: time.time() + 0.002}))
    time.sleep(0.01)
    assert set(parts(again(s))) == {a}
    s.k.forgotten_since.write([DEEP], time.time(), None, ["third"])
    b = load(s.k, **TWO)
    assert set(parts(again(s))) == {a, b}


def test_a_set_of_before_loads_no_other_entry_with_the_word_in_its_name(s: Studio, before: Any) -> None:
    name = put(s, "research/experiments/attention_kernels/results/runs.json", json.dumps([{"id": "foo", "x": FIRST}, {"id": "bar", "x": SECOND}]))
    before(s.k, name, slice_key="foo")
    snap = s.k.save_snapshot("foo")["snapshot"]["id"]
    before(s.k, name, slice_key="bar")
    s.k.restore_snapshot(snap)
    assert words(s.k) == {FIRST}
    s.k.undo_event()
    put(s, name, json.dumps([{"id": "foobar", "x": "GAMMA_1"}, {"id": "bar", "x": SECOND}]))
    res = s.k.restore_snapshot(snap)
    assert "GAMMA_1" not in words(s.k) and res["skipped_missing"] == ["runs.json [[0:foo]]"]


def test_a_part_that_was_taken_out_before_stays_when_the_graph_has_another_one_under_its_number(s: Studio, before: Any) -> None:
    """Two windows of the older version on one project: this one had taken out the first part, the other one loaded the second."""
    old = before(s.k, DEEP, **ONE)
    s.k.evict_brick(old)
    s.k.graph.upsert_entity({"id": old, "kind": "subdoc", "title": "x", "uri": f"file://{DEEP}", "meta": {"slice_label": f"chars:{HALF}..{HALF + 100}"}, "content": SECOND})
    new = load(s.k, **TWO)
    assert new != old and FIRST in s.k.vault_bricks[old]["content"] and words(s.k) == {SECOND}


def test_a_file_from_before_keeps_its_number(s: Studio) -> None:
    old = old_id("ent", DEEP)
    s.k.graph.upsert_entity({"id": old, "kind": "file", "title": "x", "uri": f"file://{DEEP}", "meta": {"path": DEEP}})
    assert s.k.mount_file(DEEP)["brick"]["id"] == old and s.k.mount_file(NEXT)["brick"]["id"] != old


def test_what_is_written_down_of_a_forgotten_part_names_that_part_only() -> None:
    def named(i: str) -> list[str]:
        return forgotten_since.part_names({"kind": "subdoc", "id": i, "slice_key": "k"})

    assert named(old_id("subdoc", f"{DEEP}_x")) == ["k"]
    new = slugify_id("subdoc", f"{DEEP}_x")
    assert named(new) == ["k", new] and named("subdoc_a_md_k") == ["k", "subdoc_a_md_k"]


def test_other_projects_with_this_text_are_found_whatever_number_they_gave_it() -> None:
    """Forget says which other KVDeck still has the text. One with an older graph has the file under the older number."""
    n = Neighbours.__new__(Neighbours)
    n._who, n._claim = ("studio", "here", "/here"), lambda path: None
    old, body, other = f"sl_{old_id('ent', DEEP)}_", "a" * 12, "b" * 12
    has = {"kept": [], "lets_go": True, "loaded": []}
    n._others = lambda server: [(Path("1"), {**has, "who": ("studio", "there", "/there"), "behind": [old + body]}),
                                (Path("2"), {**has, "who": ("studio", "third", "/third"), "behind": [old + other]}),
                                (Path("3"), {**has, "who": ("studio", "here", "/here"), "behind": [old + other]})]
    alike = [f"sl_{i}_" for i in part_ids.every_id("ent", DEEP)]
    assert [name for _, name, _, _ in n.who_has("x", ["sl_ent_1_"], body, alike)] == ["there"]  # the third and our own have another file there
    assert n.who_has("x", ["sl_ent_1_"], "", alike) == []


def test_a_chat_finds_a_deep_file_that_the_page_has(two: Any) -> None:  # noqa: F811
    deep = two.ws / DEEP
    deep.parent.mkdir(parents=True)
    deep.write_text(TEXT, encoding="utf-8")
    page, chat = two.studio(), two.chat()
    page.mount_file(DEEP)
    chat.mount_file_text(DEEP, TEXT)
    two.asks(page), two.asks(chat)
    assert "open in another KVDeck too (the page" in forget(chat, DEEP)["output"]


def test_forget_on_the_page_asks_for_all_numbers_that_others_may_have(two: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    (two.ws / DEEP).parent.mkdir(parents=True)
    (two.ws / DEEP).write_text(TEXT, encoding="utf-8")
    page, asked = two.studio(), []
    monkeypatch.setattr(Neighbours, "who_has", lambda self, server, names, body="", alike=(): asked.append(alike) or [])
    for kind, name in (("subdoc", f"{DEEP}_chars:0..100"), ("ent", DEEP)):
        page.forget_brick(load(page, **ONE) if kind == "subdoc" else str(page.mount_file(DEEP)["brick"]["id"]))
        assert [re.sub("_$", "", a[a.index(kind) :]) for a in asked[-1]] == [old_id(kind, name), slugify_id(kind, name)]


def test_a_cut_does_not_give_a_part_the_number_of_one_that_was_taken_out(s: Studio, before: Any) -> None:
    """After a cut a part is named by its place. The graph has that place under the number of a part that lies among the taken-out ones."""
    def cut(name: str) -> dict[str, Any]:
        i = load(s.k, name, slice_key=SECOND)
        at = TEXT.index("birch")
        assert s.k.cut_from_editor(name, at, at + 5, (s.ws / name).read_text()[at : at + 5])["ok"]
        return next(b for b in s.k.active_bricks if b.get("file") == name and b["id"] != i)

    put(s, NEXT, TEXT.replace("birch", "aspen"))
    label = cut(NEXT)["slice_label"]
    old = before(s.k, DEEP, **ONE)
    s.k.evict_brick(old)
    s.k.graph.upsert_entity({"id": old, "kind": "subdoc", "title": "x", "uri": f"file://{DEEP}", "meta": {"slice_label": label}, "content": SECOND})
    part = cut(DEEP)
    assert part["slice_label"] == label and part["id"] != old and old in s.k.vault_bricks


def test_a_comment_on_a_file_that_the_graph_does_not_know_has_the_number_that_the_file_will_get(s: Studio) -> None:
    put(s, "a-b.md"), put(s, "a_b.md")
    first = s.k.mount_file("a-b.md")["brick"]["id"]
    note = s.k.add_comment("a_b.md", "note", actor="human")["entity_id"]
    assert note != first and s.k.mount_file("a_b.md")["brick"]["id"] == note


# --- in the lists ---


def test_the_lists_say_which_part_it_is(s: Studio) -> None:
    put(s, "runs.json", json.dumps({"summary": [FIRST]}))
    load(s.k, **ONE), load(s.k, **TWO), load(s.k, slice_key=SECOND), load(s.k, "runs.json", slice_key="summary")
    bricks = [{k: v for k, v in b.items() if k != "content"} for b in s.k.active_bricks if b.get("kind") == "subdoc"]
    out = node("""
      const { memoryRows, memoryHtml, partName } = await import("./studio_v2/modules/memory_list.js");
      const rows = memoryRows(%s); out.parts = rows.map((r) => r.part); out.html = memoryHtml(rows, 1000, rows);
      out.none = partName({ kind: "file", file: "a" }); out.cut = partName({ kind: "file", sliced: true, file: "a" }); out.bare = partName({ kind: "subdoc", file: "a" });""" % json.dumps(bricks))
    assert len(set(out["parts"])) == 4 and {"characters 0 to 100", f"characters {HALF} to {HALF + 100}", "summary"} < set(out["parts"])
    assert any(p.startswith(f"{SECOND}, characters ") for p in out["parts"])
    assert out["html"].count("characters 0 to 100") >= 4  # in the row and its tip, loaded and taken out
    assert (out["none"], out["cut"], out["bare"]) == ("", "a part", "a part")
    look = (ROOT / "studio_v2/styles/workspaces.css").read_text(encoding="utf-8")
    assert "-webkit-line-clamp: 2" in next(x for x in look.splitlines() if ".memory-part {" in x)  # a long word takes two lines, the tip has all of it


ROOT = Path(__file__).resolve().parents[1]


def test_scenes_that_the_graph_does_not_know_get_their_own_numbers_when_they_are_put_in_order(s: Studio) -> None:
    """The writing desk asks the graph for each scene. Here the answers are those of the real graph, one after the other."""
    page = (ROOT / "studio/skins/chronicler/skin.js").read_text(encoding="utf-8")
    make = re.search(r"function slugifyId\([\s\S]*?\n}\n", page)
    order = re.search(r"\n  async function persistSceneReorder\([\s\S]*?\n  }\n", page)
    assert make and order and 'ent?.id || `path:${f.path}`' in page
    asked = node("""
      const wanted = [], ordered = []; let activeTab = "";
      const sdk = { getState: () => ({ entities: { root: {} } }), refreshState: async () => {}, graph: { upsertEntity: async (e) => { wanted.push(e); return { entity: { id: "n" + wanted.length } }; }, reorder: async (p, ids) => ordered.push(...ids) } };
      const findEntityForPath = () => null, setStatus = () => {}, renderBinderList = () => {}, renderCorkboard = () => {}, renderOutliner = () => {};
      %s %s
      await persistSceneReorder("root", %s.map((path) => ({ path, name: "x", entityId: `path:${path}` }))); out.asked = wanted; out.ordered = ordered;""" % (
        make[0], order[0], json.dumps([DEEP, NEXT])))
    assert asked["ordered"] == ["n1", "n2"]
    got = [s.k.graph.upsert_entity(e) for e in asked["asked"]]
    assert len({e["id"] for e in got}) == 2 and {e["uri"] for e in s.k.graph.snapshot()["entities"].values()} >= {f"file://{DEEP}", f"file://{NEXT}"}


def test_a_lens_does_not_take_the_place_of_one_with_a_similar_name() -> None:
    page = (ROOT / "studio/shell.js").read_text(encoding="utf-8")
    press = re.search(r'\$\("#btn-new-lens"\)\?\.addEventListener\("click", (async \(\) => \{[\s\S]*?\n  \})\);', page)
    assert press
    out = node("""
      const lenses = []; let name; const openPromptDialog = async () => name;
      const sdk = { getState: () => ({ lenses, activeBricks: [] }), refreshState: async () => {}, lenses: { save: async (l) => lenses.push(l) } };
      const press = %s; for (name of ["First Look", "First-Look", "First Look", "\u5267\u672c", "First-Look", "\u5267\u672c"]) { await press(); await new Promise((r) => setTimeout(r, 3)); }
      out.ids = lenses.map((l) => l.id);""" % press[1])
    ids = out["ids"]
    assert ids[0] == ids[2] == "first_look" and ids[1].startswith("first_look_") and ids[3].startswith("lens_")
    assert ids[4] == ids[1] and ids[5] == ids[3]  # saved again: the same lens


# --- other names that were cut in the same way ---


def test_two_tool_servers_whose_names_look_alike(tmp_path: Path) -> None:
    from kvlink.studio.mcp_client import StudioMCPClientManager

    m = StudioMCPClientManager(config_path=tmp_path / "mcp.json", workspace_root=tmp_path)
    long = "Tools for the review of attention kernels, number "
    names = ["My.Server", "My Server", f"{long}1", f"{long}2"]
    ids = [m.add_server(name=n, command=["true"])["id"] for n in names]
    assert ids[0] == "my_server" and len(set(ids)) == 4 and all(len(i) <= 48 for i in ids)
    assert [m.add_server(name=n, command=["false"])["id"] for n in names] == ids  # the same name: the same server, changed
    assert m.add_server(name="MY.SERVER", command=["true"])["id"] == "my_server"


def test_two_long_commands_that_begin_alike_keep_both_outputs(s: Studio) -> None:
    from kvlink.studio.agent_policy import KVOSPolicy

    policy = KVOSPolicy(s.k, [])
    long = "echo " + "word " * 40
    for n in ("one", "two"):
        policy.record_tool_outcome({"name": "run_command", "arguments": {"command": long + n}}, {"ok": True, "raw_text": f"result {n}", "summary": ""})
    assert sorted(map(str, policy.command_t3_outputs.values())) == ["result one", "result two"]


def test_two_kept_states_whose_names_look_alike(tmp_path: Path) -> None:
    from kvlink.studio.memory_core import _sanitize_slug

    assert _sanitize_slug("v1 final") == "v1_final" and _sanitize_slug("", "snap") == "snap" and _sanitize_slug("a" * 96) == "a" * 96
    assert len({_sanitize_slug(n, "snap") for n in ("первый", "второй", "a" * 96 + "1", "a" * 96 + "2", "snap")}) == 5


def test_two_answers_of_one_run_whose_tasks_look_alike(tmp_path: Path) -> None:
    from kvlink.studio.sidecar_pipeline import SidecarOrchestrator

    pipe = SidecarOrchestrator(audit_dir=tmp_path)
    kept = [pipe._save_audit_capture(run_id="sc_1", stage="s", batch_label=f"fallback_{'summary_of_the_conversation_' * 2}{n}", url="", request_payload={},
                                     raw_response_body=f"answer {n}", parsed_response=None) for n in (1, 2)]
    assert [json.loads(Path(str(p)).read_text())["raw_body"] for p in kept] == ["answer 1", "answer 2"]


def test_a_number_is_found_without_a_look_at_all_parts_of_the_project(s: Studio, monkeypatch: pytest.MonkeyPatch) -> None:
    load(s.k, **ONE)

    def everything(self: Any, *a: Any) -> Any:
        raise AssertionError("with 100,000 parts that would take its time at every load")

    with monkeypatch.context() as m:
        for look in ("values", "items", "__iter__"):
            m.setattr(type(s.k.graph.entities), look, everything, raising=False)
        s.k.graph.id_of_part(DEEP, "chars:0..100"), s.k.graph.id_of_part(DEEP, "chars:5..100")

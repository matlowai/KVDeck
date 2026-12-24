"""Text that the person cut out of a loaded file stays out, whatever loads the file again. In doubt the file stays out.

CPU only. The real kernel runs against an adapter that records everything a model could read.
"""
from __future__ import annotations

import collections
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from kvlink.studio import cuts
from kvlink.studio.cuts import AfterCuts, CutList, CutUnclear, marker, merged
from kvlink.studio.kernel import StudioKernel, _content_hash

from test_text_for_model import Model, start as _start  # noqa: F401

SECRET = "PASSWORD = hunter2-very-long"
REST = "".join(f"The ash number {i} grows by the river.\n" for i in range(60))
FILE = f"# notes about the houses by the river\n\nintro line of the file\n{SECRET}\nlast line of the block\n{REST}"
GAP = marker(len(SECRET))


@pytest.fixture(autouse=True)
def no_graphics_card(monkeypatch: pytest.MonkeyPatch) -> None:
    from kvlink.studio import adapters

    monkeypatch.setattr(adapters, "_nvidia_smi_gpu0", lambda: {
        "gpu_index": 0, "name": None, "used_mib": None, "total_mib": None, "util_pct": None, "provenance": "unavailable", "error": "",
    })


def studio(folder: Path, files: dict[str, str] | None = None) -> StudioKernel:
    ws = folder / "ws"
    if not ws.exists():
        ws.mkdir(parents=True)
        for name, text in {"a.md": FILE, "b.md": "# other\n\n" + "The birch grows on the hill.\n" * 60, **(files or {})}.items():
            (ws / name).write_text(text, encoding="utf-8", newline="")
    return StudioKernel(ws, adapter=Model(), state_dir=folder / "state")


@pytest.fixture()
def k(tmp_path: Path):
    kernel = studio(tmp_path)
    for name in ("a.md", "b.md"):
        kernel.mount_file(name)
    yield kernel
    kernel.close()


def brick(k: StudioKernel, name: str = "a.md") -> dict:
    return next((b for b in k.active_bricks if b.get("file") == name), {})


def cut(k: StudioKernel, text: str = SECRET, name: str = "a.md") -> dict:
    b = brick(k, name)
    at = b["content"].index(text)
    return k.excise_brick_range(b["id"], at, at + len(text))


def readable(k: StudioKernel) -> str:
    """Every text a model could get now: what is loaded, taken out, or stands in a front that is kept, also on disk."""
    k.sync_kv()
    parts = [str(b.get("content")) for b in (*k.active_bricks, *k.vault_bricks.values())]
    now = {*k._active_helios_ids.values(), *k._parked.values(), *k._spares}
    parts += [t for h in now for t in k.adapter.made.get(h, ())]
    parts += [str(e.content) for e in k.graph.entities.values() if e.kind == "subdoc"]
    parts += [f.read_text(encoding="utf-8") for f in k.state_dir.glob("fronts_*/*.txt")]
    return "\n".join([*parts, *k._fronts._texts.values()])


def on_disk(k: StudioKernel, text: str, name: str = "a.md") -> None:
    (k.workspace_root / name).write_text(text, encoding="utf-8", newline="")


# --- Every way of loading it again ----------------------------------------------------------------


def other_conversation(k: StudioKernel, _: str) -> None:
    home = k.active_thread_id
    k.create_thread()
    k.select_thread(home)


def out_and_back(k: StudioKernel, _: str) -> None:
    i = brick(k)["id"]
    k.evict_brick(i)
    k.mount_entity(i, tier="T1")


def undo_of_something_else(k: StudioKernel, _: str) -> None:
    older = next(e["id"] for e in k.undo_stack if e["kind"] == "kv_mount" and "b.md" in e["label"])
    assert k.undo_event(older).get("ok", True)


def changed_outside(k: StudioKernel, _: str) -> None:
    on_disk(k, "a line above\n" + FILE)
    k.mount_file("a.md", actor="agent")


def parts_at_every_place(k: StudioKernel, _: str) -> None:
    at = FILE.index(SECRET)
    for a in range(at - 4, at + 44, 5):
        k.mount_subdoc("a.md", start_char=a, end_char=a + 300)
        k.mount_subdoc("a.md", start_char=0, end_char=a)


WAYS = {
    "a set saved before the cut": lambda k, before: k.restore_snapshot(before),
    "a set saved after the cut": lambda k, before: k.restore_snapshot(k.save_snapshot("s")["snapshot"]["id"]),
    "a set restored by an agent": lambda k, before: k.restore_snapshot(before, actor="agent"),
    "loaded by name": lambda k, before: k.mount_file("a.md"),
    "loaded by name by an agent": lambda k, before: k.mount_file("a.md", actor="agent"),
    "loaded by its number": lambda k, before: k.mount_entity(brick(k)["id"]),
    "parts of it": parts_at_every_place,
    "a part by a word": lambda k, before: k.mount_subdoc("a.md", slice_key="last line of"),
    "another conversation and back": other_conversation,
    "taken out and put back": out_and_back,
    "undo of something older": undo_of_something_else,
    "an edit below": lambda k, before: k.write_file("a.md", FILE + "more\n", actor="human"),
    "an edit above": lambda k, before: k.write_file("a.md", "new first line\n" * 30 + FILE, actor="human"),
    "changed on disk, then loaded by an agent": changed_outside,
    "a swap": lambda k, before: (k.evict_brick(brick(k)["id"]), k.swap_brick(brick(k, "b.md")["id"], path="a.md")),
    "bricks handed in from outside": lambda k, before: k.sync_kv(override_bricks=k.undo_stack[-1]["revert"]["active_bricks"]),
}


@pytest.mark.parametrize("way", WAYS)
def test_a_cut_stays_whatever_loads_the_file_again(k: StudioKernel, way: str) -> None:
    before = k.save_snapshot("before")["snapshot"]["id"]
    res = cut(k)
    assert res["ok"] and res["stays_out"] and "hunter" not in readable(k) and brick(k)["content"] == FILE.replace(SECRET, GAP)
    WAYS[way](k, before)
    text = readable(k)
    assert "hunter" not in text and "PASSWORD" not in text and GAP in text
    assert brick(k) and "The ash number 59" in brick(k)["content"]  # the rest of the file is there
    list(k.stream_chat("What is in it?", enable_tools=False))
    assert k.adapter.asked and "hunter" not in "".join(k.adapter.asked)


def test_it_stays_after_a_restart_also_with_an_old_set(tmp_path: Path) -> None:
    k = studio(tmp_path)
    k.mount_file("a.md")
    before = k.save_snapshot("before")["snapshot"]["id"]
    cut(k)
    k.close()
    for f in (tmp_path / "state" / "cuts").iterdir():
        assert b"hunter" not in f.read_bytes() and f.stat().st_mode & 0o777 == 0o600
    for folder in (tmp_path / "state", tmp_path / "state" / "cuts"):
        assert folder.stat().st_mode & 0o777 == 0o700
    k = studio(tmp_path)
    k.mount_file("a.md")
    k.restore_snapshot(before)
    assert "hunter" not in readable(k) and GAP in brick(k)["content"]
    k.close()


def test_a_lens_does_not_bring_it_back(k: StudioKernel) -> None:
    cut(k)
    for lens in list(k.graph.lenses):
        k.activate_lens(lens)
        assert "hunter" not in readable(k)


@pytest.mark.parametrize("path", ["./a.md", "x/../a.md", "link.md", "d/a.md", "file://a.md", "a.md ", "whole path"])
def test_another_spelling_of_the_path_is_the_same_file(k: StudioKernel, path: str) -> None:
    os.symlink("a.md", k.workspace_root / "link.md")
    os.symlink(".", k.workspace_root / "d")
    cut(k)
    try:
        k.mount_file(str(k.workspace_root / "a.md") if path == "whole path" else path, actor="agent")
    except FileNotFoundError:
        pass
    assert "hunter" not in readable(k)


def test_upper_and_lower_case_where_the_system_does_not_tell_them_apart(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    assert k._cut_path("A.md") != k._cut_path("a.md")
    monkeypatch.setattr(os.path, "normcase", str.lower)
    assert k._cut_path("A.md") == k._cut_path("a.md")


@pytest.mark.parametrize("limit", [20, FILE.index(SECRET) + 5, FILE.index(SECRET) + 200])
def test_a_limit_on_the_length_counts_after_the_cut(k: StudioKernel, limit: int) -> None:
    """The passage lies behind the limit, across it, or before it."""
    cut(k)
    text, _, _, clipped = k.text_for_model("a.md", max_bytes=limit)
    assert text == FILE.replace(SECRET, GAP)[:limit] and clipped


# --- What a cut takes away, and what it leaves ----------------------------------------------------


def test_neighbouring_cuts_and_a_cut_of_everything(k: StudioKernel) -> None:
    lines = ["alpha = first password", "beta = second password", "gamma = third password"]
    on_disk(k, "# keys\n" + "\n".join(lines) + "\n" + REST, "b.md")
    k.mount_file("b.md")
    for line in (lines[1], lines[0], lines[2]):
        assert cut(k, line, "b.md")["stays_out"]
    k.mount_file("b.md")
    text = readable(k)
    assert not re.search("first password|second password|third password", text) and "number 59" in brick(k, "b.md")["content"]
    b = brick(k)
    assert k.excise_brick_range(b["id"], 0, len(b["content"]))["stays_out"]
    k.mount_file("a.md")
    assert brick(k)["content"] == marker(len(FILE)) and k.cut_waiting == {}


def test_a_cut_at_the_end_and_then_the_line_above_it(k: StudioKernel) -> None:
    on_disk(k, REST + "user = somebody\npassword = hunter2-very-long")
    k.mount_file("a.md")
    cut(k, "password = hunter2-very-long")
    cut(k, "user = somebody")
    k.mount_file("a.md")
    assert "hunter" not in readable(k) and "somebody" not in readable(k) and brick(k)["content"].startswith(REST[:200])


def test_a_cut_across_an_older_cut(k: StudioKernel) -> None:
    cut(k)
    b = brick(k)
    k.excise_brick_range(b["id"], b["content"].index("intro line"), b["content"].index("The ash number 0"))
    k.mount_file("a.md")
    text = brick(k)["content"]
    assert not re.search("intro line|hunter|last line of the block", text) and "The ash number 0" in text


def test_copies_in_the_file_go_too_and_the_answer_says_so(k: StudioKernel) -> None:
    on_disk(k, FILE + "again: " + SECRET + "\n")
    k.mount_file("a.md")
    res = cut(k)
    assert res["copies_cut"] == 1 and res["copies_left"] == 0 and "hunter" not in readable(k)


def test_of_a_short_passage_only_the_marked_place_goes(k: StudioKernel) -> None:
    text = "These are the notes of the house by the river.\nthe door code is 471193 for this week\n" + REST + "PS: ask for 471193 at the desk\n"
    on_disk(k, text)
    k.mount_file("a.md")
    res = cut(k, "471193")
    assert (res["copies_cut"], res["copies_left"]) == (0, 1)
    assert brick(k)["content"] == text.replace("471193", marker(6), 1)
    on_disk(k, text + "one more 471193\n")  # its number does not count, only the place
    k.mount_file("a.md")
    assert brick(k)["content"].count("471193") == 2
    on_disk(k, text + text)  # now the place stands there twice
    k.mount_file("a.md")
    assert "471193 for this week" not in brick(k)["content"] and brick(k)["content"].count("471193") == 2


def test_other_files_and_parts_are_left_alone(k: StudioKernel) -> None:
    k.mount_subdoc("a.md", start_char=FILE.index("The ash number 20"), end_char=FILE.index("The ash number 30"))
    part = next(b for b in k.active_bricks if b.get("kind") == "subdoc")
    before = part["content"]
    on_disk(k, "# other\n" + SECRET + "\n" + REST, "b.md")
    k.mount_file("b.md")
    res = cut(k)
    assert res["same_text_also_in"] == ["b.md"] and SECRET in brick(k, "b.md")["content"]
    k.sync_kv()
    assert next(b for b in k.active_bricks if b.get("kind") == "subdoc")["content"] == before and k.cut_waiting == {}


def test_a_cut_in_a_part_holds_for_the_file(k: StudioKernel) -> None:
    at = FILE.index("intro line")
    part = k.mount_subdoc("a.md", start_char=at, end_char=at + 200)["brick"]
    k.evict_brick(brick(k)["id"])
    a = part["content"].index(SECRET)
    assert k.excise_brick_range(part["id"], a, a + len(SECRET))["stays_out"]
    k.mount_file("a.md")
    whole = next(b for b in k.active_bricks if b.get("file") == "a.md" and b["kind"] == "file")
    assert whole["content"] == FILE.replace(SECRET, GAP) and "hunter" not in readable(k)


def test_parts_of_json_are_refused_when_something_was_cut_out(k: StudioKernel) -> None:
    doc = {"tasks": [{"id": "t1", "pin": "zebra7-äöü-long"}, {"id": "t2", "text": "x" * 300}]}
    on_disk(k, json.dumps(doc, indent=1), "d.json")
    k.mount_file("d.json")
    k.mount_subdoc("d.json", slice_key="t1")
    cut(k, "zebra7-", "d.json")
    assert "zebra" not in readable(k)
    with pytest.raises(CutUnclear, match="JSON"):
        k.mount_subdoc("d.json", slice_key="t2")


def test_a_cut_in_a_group_of_files(k: StudioKernel) -> None:
    parts = {"a.md": FILE, "b.md": (k.workspace_root / "b.md").read_text(encoding="utf-8")}
    body = "\n".join(f"### FILE: {m}\n{t.rstrip()}\n" for m, t in parts.items()) + "\n"
    group = {
        "id": "crate_x", "entity_id": "crate_x", "title": "crate", "file": None, "tier": "T1", "kind": "crate", "rev": 1, "members": list(parts),
        "member_contents": parts, "member_hashes": {}, "tokens": 900, "content": body, "residency": "TEXT_ONLY",
    }
    k.active_bricks = [json.loads(json.dumps(group))]
    at = body.index(SECRET)
    assert k.excise_brick_range("crate_x", at, at + len(SECRET))["stays_out"]
    k.mount_file("a.md")
    assert "hunter" not in readable(k)
    k.active_bricks = [json.loads(json.dumps(group))]  # packed again by code that knows nothing of cuts
    assert "hunter" not in readable(k) and "The birch grows" in readable(k) and "hunter" not in json.dumps(k.active_bricks)


def test_a_split_file(k: StudioKernel) -> None:
    cut(k)
    k.split_file("a.md", FILE.index("intro line"), new_path="tail.md")
    k.mount_file("tail.md")
    assert "hunter" not in readable(k) and brick(k) and "The ash number 59" in brick(k, "tail.md")["content"]
    k.undo_event(next(e["id"] for e in reversed(k.undo_stack) if e["kind"] == "file_split"))
    k.mount_file("a.md")
    assert brick(k)["content"] == FILE.replace(SECRET, GAP)


def test_a_split_through_the_middle_of_a_cut(k: StudioKernel) -> None:
    cut(k)
    k.split_file("a.md", FILE.index(SECRET) + 14, new_path="tail.md")
    k.mount_file("tail.md")
    text = readable(k)
    assert "hunter" not in text and "very-long" not in text and "PASSWORD" not in text


def test_a_name_that_was_cut_leaves_the_map(tmp_path: Path) -> None:
    code = "def ordinary(x):\n    return x\n\ndef login_as_zebra():\n    return 1\n" + "".join(f"def f{i}():\n    return {i}\n" for i in range(40))
    k = studio(tmp_path, {"m.py": code, "n.py": code.replace("zebra", "other")})
    k.mount_file("m.py")
    k.mount_file("n.py")
    assert "login_as_zebra" in next(b["content"] for b in k.active_bricks if b["tier"] == "T0")
    cut(k, "def login_as_zebra():\n    return 1\n", "m.py")
    assert "zebra" not in readable(k) and "login_as_other" in readable(k)
    k.close()


def test_notes_and_short_lived_bricks(k: StudioKernel) -> None:
    note = k.graph.upsert_entity({"id": "n1", "kind": "note", "title": "A note", "content": FILE})
    k.mount_entity("n1")
    at = FILE.index(SECRET)
    res = k.excise_brick_range("n1", at, at + len(SECRET))
    assert res["stays_out"]
    k.mount_entity("n1")
    text = next(b["content"] for b in k.active_bricks if b["id"] == "n1")
    assert text == FILE.replace(SECRET, GAP) and note
    assert k.put_cut_back(res["cut_ids"])["read_again_now"] == ["note:n1"]
    assert next(b["content"] for b in k.active_bricks if b["id"] == "n1") == FILE
    k.mount_ephemeral_t3(brick_id="t3_x", title="tool", content=FILE)
    res = k.excise_brick_range("t3_x", at, at + len(SECRET))
    assert res["ok"] and not res["stays_out"] and "Nothing is remembered" in res["notice"]
    assert "hunter" not in next(b["content"] for b in k.active_bricks if b["id"] == "t3_x")
    k.mount_ephemeral_t3(brick_id="t3_x", title="tool", content="another harmless answer\n" * 30)
    k.sync_kv()
    assert "harmless" in next(b["content"] for b in k.active_bricks if b["id"] == "t3_x")
    assert k.excise_brick_range("t0_repo_anchor", 0, 10)["ok"] is False


# --- When it is not certain -----------------------------------------------------------------------


GONE = FILE.replace(SECRET + "\n", "")
# another file under the same name: where the passage stood cannot be told
LOST = "# quite another file\n" + SECRET.replace("hunter2", "hunter3") + "\n" + "".join(f"Row {i} says something else today.\n" for i in range(50))
EDITED = {
    "the text changed a little": FILE.replace("hunter2", "hunter3"),
    "something added to its end": FILE.replace(SECRET, SECRET + "-NEW99"),
    "something added before it": FILE.replace(SECRET, "OLD-" + SECRET),
    "once more in the file": FILE + "again " + SECRET + "\n",
    "gone from the file": GONE,
    "another text between the same words": FILE.replace(SECRET, "new secret, quite another one, hunter5"),
    "the line above changed": FILE.replace("intro line", "intro hunter5 line"),
    "line ends changed": FILE.replace("\n", "\r\n"),
}


@pytest.mark.parametrize("how", EDITED)
def test_a_cut_follows_an_edit(k: StudioKernel, how: str) -> None:
    """The line stays out, however it reads now. All the rest is loaded, and nobody is asked."""
    cut(k)
    k.write_file("a.md", EDITED[how], actor="human")
    text = brick(k)["content"]
    for word in (SECRET, "PASSWORD", "hunter2", "hunter3", "quite another one"):
        assert word not in text and word not in readable(k)
    assert text.count("The ash number") == 60 and "last line of the block" in text and "of the file" in text
    assert k.list_cuts()["waiting"] == [] and len(k.list_cuts()["cuts"]) == 1
    on_disk(k, FILE)
    k.mount_file("a.md")
    assert brick(k)["content"] == FILE.replace(SECRET, GAP)


def test_in_doubt_nothing_is_loaded_and_the_person_is_asked(k: StudioKernel) -> None:
    saved = k.save_snapshot("before")["snapshot"]["id"]
    cut(k)
    k.write_file("a.md", LOST, actor="human")
    assert not brick(k) and "hunter" not in readable(k)  # it was loaded, now it waits
    assert k.restore_snapshot(saved)["skipped_cut"] == ["a.md"] and not brick(k)
    for ask in ({"actor": "agent"}, {}):
        with pytest.raises(CutUnclear):
            k.mount_file("a.md", **ask)
    with pytest.raises(CutUnclear):
        k.mount_subdoc("a.md", start_char=0, end_char=20)
    q, = k.list_cuts()["waiting"]
    assert q["file"] == "a.md" and q["reason"] and set(q["choices"]) == {"cut_here", "load_anyway", "not_needed"}
    assert "hunter" not in json.dumps(q) and "model will be able to read" in q["choices"]["load_anyway"]
    assert "hunter" not in readable(k)


def test_two_blocks_with_the_same_words_around_them(k: StudioKernel) -> None:
    block = "  - kind: database connection settings block\n    user: application\n    password: {}\n    pool: 10 connections, retry after 30 seconds\n"
    on_disk(k, "a: 1\n" + block.format("first-secret-pw") + block.format("second-secret-pw") + REST)
    k.mount_file("a.md")
    cut(k, "first-secret-pw")
    k.write_file("a.md", "a: 1\n" + block.format("third-secret-pw") + block.format("second-secret-pw") + REST, actor="human")
    assert "third-secret-pw" not in brick(k)["content"] and "second-secret-pw" in brick(k)["content"]


def ask(k: StudioKernel, text: str = LOST) -> str:
    cut(k)
    k.write_file("a.md", text, actor="human")
    return k.list_cuts()["waiting"][0]["seen_hash"]


def waits(k: StudioKernel, name: str = "a.md", nth: int = 0) -> str:
    """The number of a cut that waits for an answer."""
    return next(q for q in k.list_cuts()["waiting"] if q["file"] == name)["found"][nth]["id"]


def test_choice_cut_here(k: StudioKernel) -> None:
    now = LOST
    seen, new = ask(k), SECRET.replace("hunter2", "hunter3")
    assert k.decide_cut("a.md", seen, "cut_here", now.index(new), now.index(new) + len(new), actor="agent")["code"] == "HUMAN_PRINCIPAL_REQUIRED"
    assert k.decide_cut("a.md", "another", "cut_here", 0, 5)["code"] == "FILE_CHANGED"
    one = waits(k)
    assert k.decide_cut("a.md", seen, "cut_here", cut=one)["code"] == "NOTHING_MARKED"
    assert k.decide_cut("a.md", seen, "cut_here", now.index(new), now.index(new) + len(new), cut=one)["loaded"]
    assert brick(k)["content"] == now.replace(new, GAP) and len(k.list_cuts()["cuts"]) == 1 and k.list_cuts()["waiting"] == []


def test_choice_load_it_anyway_holds_for_this_text_only(k: StudioKernel) -> None:
    now = LOST
    assert (seen := ask(k)) and k.decide_cut("a.md", seen, "load_anyway", cut=waits(k))["ok"] and brick(k)["content"] == now
    k.mount_file("a.md")  # not asked again
    assert len(k.list_cuts()["cuts"]) == 1
    k.write_file("a.md", now + "more\n", actor="human")
    assert not brick(k)
    k.write_file("a.md", FILE, actor="human")  # the cut fits again
    k.mount_file("a.md")
    assert brick(k)["content"] == FILE.replace(SECRET, GAP)


def test_choice_no_longer_needed_ends_only_this_cut(k: StudioKernel) -> None:
    cut(k, "The birch grows on the hill.\n" * 2, "b.md")
    seen = ask(k)
    assert k.decide_cut("a.md", seen, "not_needed", cut=waits(k))["ok"]
    assert brick(k)["content"] == LOST and [c["path"] for c in k.list_cuts()["cuts"]] == ["b.md"]


# --- Taking it back -------------------------------------------------------------------------------


def test_only_the_person_takes_a_cut_back(k: StudioKernel) -> None:
    ids = cut(k)["cut_ids"]
    event = next(e["id"] for e in reversed(k.undo_stack) if e["kind"] == "kv_excise")
    for answer in (k.undo_event(event, actor="agent"), k.put_cut_back(ids, actor="agent"), k.start_cuts_afresh(True, actor="agent")):
        assert answer["ok"] is False and answer["code"] == "HUMAN_PRINCIPAL_REQUIRED"
    assert "hunter" not in readable(k)
    assert k.put_cut_back(["cut_of_nobody"])["code"] == "NO_SUCH_CUT"
    assert k.put_cut_back(ids)["read_again_now"] == ["a.md"] and brick(k)["content"] == FILE and k.list_cuts()["cuts"] == []
    cut(k)
    k.undo_event()
    k.mount_file("a.md")
    assert brick(k)["content"] == FILE and k.list_cuts()["cuts"] == []


def test_undo_takes_back_one_cut_and_not_the_other(k: StudioKernel) -> None:
    cut(k)
    cut(k, "The ash number 30 grows")
    k.undo_event()
    k.sync_kv()
    assert brick(k)["content"] == FILE.replace(SECRET, GAP)


def test_put_back_while_the_file_is_out(k: StudioKernel) -> None:
    ids = cut(k)["cut_ids"]
    i = brick(k)["id"]
    k.evict_brick(i)
    res = k.put_cut_back(ids)
    assert res["read_again_now"] == [] and res["read_again_when_loaded"] == ["a.md"]
    k.mount_entity(i, tier="T1")
    assert brick(k)["content"] == FILE


# --- The list: damage, a second Studio, guesses ----------------------------------------------------


def damage(k: StudioKernel, how: str) -> None:
    path, key = k._cuts._path, k._cuts._key_path
    raw = json.loads(path.read_text())
    if how == "list gone":
        path.unlink()
    elif how == "key gone":
        key.unlink()
    elif how == "both gone":
        path.unlink()
        key.unlink()
    elif how == "another key":
        key.write_bytes(b"x" * 32)
    elif how == "a row taken out":
        path.write_text(json.dumps({**raw, "cuts": []}))
    else:
        path.write_text(how)


@pytest.mark.parametrize("how", ["list gone", "key gone", "both gone", "another key", "a row taken out", "{", "", "[]"])
def test_with_a_damaged_list_nothing_loads_by_itself_and_there_is_a_way_out(tmp_path: Path, how: str) -> None:
    k = studio(tmp_path)
    k.graph.upsert_entity({"id": "n1", "kind": "note", "title": "A note", "content": FILE})
    k.mount_file("a.md")
    saved = k.save_snapshot("before")["snapshot"]["id"]
    cut(k)
    k.close()
    damage(k, how)
    k = studio(tmp_path)
    assert k.restore_snapshot(saved)["skipped_cut"] == ["a.md"]
    for load in (lambda: k.mount_file("a.md"), lambda: k.mount_file("b.md", actor="agent"), lambda: k.mount_entity("n1")):
        with pytest.raises(CutUnclear):
            load()
    assert "hunter" not in readable(k) and k.list_cuts()["damage"]
    seen = next(q["seen_hash"] for q in k.list_cuts()["waiting"] if q["file"] == "b.md")
    assert k.decide_cut("b.md", seen, "load_anyway", actor="agent")["ok"] is False
    assert k.decide_cut("b.md", seen, "load_anyway")["ok"] and brick(k, "b.md") and not brick(k)
    b = brick(k, "b.md")
    res = k.excise_brick_range(b["id"], 0, 7)
    assert res["ok"] and not res["stays_out"] and "comes back" in res["notice"]
    assert k.start_cuts_afresh()["code"] == "CONFIRM"
    assert len(k.start_cuts_afresh(True)["put_aside"]) == {"both gone": 0, "list gone": 1, "key gone": 1}.get(how, 2)
    k.mount_file("a.md")
    assert brick(k)["content"] == FILE
    k.close()
    k = studio(tmp_path)
    assert k._cuts.damage is None
    k.close()


def test_a_first_cut_that_cannot_be_written_leaves_everything_as_it_was(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    real, calls = CutList._write, []

    def full(target: Path, data: bytes) -> None:
        calls.append(target)
        if target.suffix == ".json":
            raise OSError(28, "No space left on device")
        real(target, data)

    monkeypatch.setattr(CutList, "_write", staticmethod(full))
    res = cut(k)
    assert res["ok"] and not res["stays_out"] and calls and "hunter" not in readable(k)
    monkeypatch.undo()
    k.mount_file("b.md")
    assert k._cuts.damage is None and brick(k, "b.md")


def test_a_passing_read_error_passes(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    cut(k)
    k._cuts._stamp = None
    monkeypatch.setattr(CutList, "_read", lambda *a: (_ for _ in ()).throw(OSError("busy")))
    with pytest.raises(CutUnclear):
        k.mount_file("b.md")
    monkeypatch.undo()
    k.mount_file("a.md")
    assert brick(k)["content"] == FILE.replace(SECRET, GAP)


def test_an_error_while_looking_keeps_the_file_out(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    cut(k)
    monkeypatch.setattr(CutList, "_find", lambda *a: 1 / 0)
    k.write_file("a.md", FILE + "more\n", actor="human")
    assert SECRET not in readable(k) and brick(k, "b.md")
    monkeypatch.setattr(cuts, "follow", lambda *a: 1 / 0)
    k.write_file("a.md", FILE + "more and more\n", actor="human")
    assert not brick(k) and brick(k, "b.md")


def test_a_second_studio_on_the_folder(tmp_path: Path) -> None:
    one, two = studio(tmp_path), None
    try:
        two = studio(tmp_path)
        for k in (one, two):
            k.mount_file("a.md")
            k.mount_file("b.md")  # stands behind a.md
        cut(one)
        two.sync_kv(for_question=True)
        assert "hunter" not in readable(two) and brick(two)["content"] == FILE.replace(SECRET, GAP)
        list(two.stream_chat("hello", enable_tools=False))
        assert "hunter" not in two.adapter.asked[-1]
    finally:
        one.close()
        two and two.close()


def test_the_list_gives_no_way_to_test_a_guess_without_the_key() -> None:
    """Nothing in a row may be the same for the same text under another key, and nothing but length and hashes tells of it."""
    rows = []
    for _ in range(2):
        c = CutList(None)
        at = FILE.index(SECRET)
        c.add("a.md", FILE, at, at + len(SECRET))
        rows.append(c._rows[0])
    assert set(rows[0]) == {"id", "path", "length", "by", "at", "pair_at", "hash", "head", "probe", "places", "lines", "at_lines", "letters", "file"}
    assert all(rows[0][x] != rows[1][x] for x in ("hash", "head", "places", "lines"))


# --- One answer, one cut; and nothing else stops ---------------------------------------------------

TOKEN = "API_TOKEN = zz-9988-second"
BOTH = FILE.replace("The ash number 20 ", TOKEN + "\nThe ash number 20 ")
CHANGED = LOST.replace(SECRET.replace("hunter2", "hunter3"), SECRET + "x\n" + TOKEN + "y")


def two_wait(k: StudioKernel) -> tuple[str, list[str]]:
    on_disk(k, BOTH)
    k.mount_file("a.md")
    ids = cut(k)["cut_ids"] + cut(k, TOKEN)["cut_ids"]
    k.write_file("a.md", CHANGED, actor="human")
    return _content_hash(CHANGED), ids


@pytest.mark.parametrize("choice", ["cut_here", "load_anyway", "not_needed"])
def test_one_answer_is_for_one_cut(k: StudioKernel, choice: str) -> None:
    seen, (one, two) = two_wait(k)
    question, = k.list_cuts()["waiting"]
    assert [f["id"] for f in question["found"]] == [one, two]
    at = CHANGED.index(SECRET)
    marked = (at, at + len(SECRET) + 1) if choice == "cut_here" else ()
    assert k.decide_cut("a.md", seen, choice, *marked)["code"] == "NO_SUCH_CUT"  # which one?
    res = k.decide_cut("a.md", seen, choice, *marked, cut=one)
    assert res["ok"] and not res["loaded"] and [f["id"] for f in res["question"]["found"]] == [two]
    assert not brick(k) and "zz-9988" not in readable(k) and two in k._cuts.ids()
    again = k.decide_cut("a.md", seen, choice, *marked, cut=one)  # the same answer sent twice
    assert not again["ok"] and len(k.list_cuts()["cuts"]) == (1 if choice == "not_needed" else 2)
    at = CHANGED.index(TOKEN)
    assert k.decide_cut("a.md", seen, "cut_here", at, at + len(TOKEN) + 1, cut=two)["loaded"]
    assert "zz-9988" not in readable(k) and ("hunter" in readable(k)) == (choice != "cut_here")


def test_load_it_anyway_does_not_look_for_anything(k: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = ask(k)
    one = waits(k)

    def too_long(*a: object) -> None:
        raise ValueError("there are too many places to look at")

    monkeypatch.setattr(CutList, "_find", too_long)
    assert k.decide_cut("a.md", seen, "load_anyway", cut=one)["loaded"] and brick(k)


def test_the_old_block_copied_and_the_first_one_changed(k: StudioKernel) -> None:
    """Passage, sides and count fit the copy. Only the words beside it stand there more often than before."""
    block = "[mail]\n# settings of the mail server, ask the administrators first\nuser = info\npassword = {}\nport = 25\n# end of the settings of the mail server, thank you all\n"
    on_disk(k, "x = 1\n" + block.format("Winter2026!") + REST)
    k.mount_file("a.md")
    cut(k, "Winter2026!")
    k.write_file("a.md", "x = 1\n" + block.format("Spring-NEW-99") + REST + "\n; the old block\n" + block.format("Winter2026!"), actor="human")
    assert "; the old block" in brick(k)["content"] and "Spring-NEW" not in readable(k) and "Winter2026" not in readable(k)


def test_a_short_passage_in_a_split_file(k: StudioKernel) -> None:
    text = "code 4711 is on the first page, and here come many more words to fill it\n" + REST[:300] + "the real one is 4711 for the safe, keep it to yourself please\n" + REST
    on_disk(k, text)
    k.mount_file("a.md")
    at = text.index("4711 for the safe")
    res = k.excise_brick_range(brick(k)["id"], at, at + 4)
    assert res["copies_left"] == 1 and res["notice"].startswith("The same characters stand in this file 1 more time.")
    k.split_file("a.md", text.index("The ash number 20 "), new_path="tail.md")
    k.mount_file("a.md")
    assert "4711 is on" in brick(k)["content"] and "4711 for the safe" not in brick(k)["content"] and "for the safe" in brick(k)["content"]


def split_event(k: StudioKernel) -> str:
    return next(e["id"] for e in reversed(k.undo_stack) if e["kind"] == "file_split")


@pytest.mark.parametrize("where", ["a.md", "tail.md"])
@pytest.mark.parametrize("edited", [False, True])
def test_a_cut_made_after_a_split_stays_when_the_split_is_undone(k: StudioKernel, where: str, edited: bool) -> None:
    on_disk(k, BOTH)
    k.mount_file("a.md")
    cut(k, "intro line of the file")
    k.split_file("a.md", BOTH.index("The ash number 10 "), new_path="tail.md")
    k.mount_file("a.md")
    k.mount_file("tail.md")
    word = {"a.md": SECRET, "tail.md": TOKEN}[where]
    cut(k, word, where)
    if edited:
        k.write_file(where, (k.workspace_root / where).read_text(encoding="utf-8") + "more\n", actor="human")
    event = split_event(k)
    if edited:  # the later text is not written over; it is taken back first
        assert k.undo_event(event)["code"] == "CHANGED_SINCE" and (k.workspace_root / where).read_text(encoding="utf-8").endswith("more\n")
        assert k.undo_event()["ok"]
    assert k.undo_event(event, actor="agent")["ok"]
    k.mount_file("a.md")
    assert brick(k)["content"] == BOTH.replace(word, marker(len(word))).replace("intro line of the file", marker(22))
    assert {c["path"] for c in k.list_cuts()["cuts"]} == {"a.md"}


@pytest.mark.parametrize("fails", ["the list", "the files"])
def test_a_full_disk_while_a_file_is_split(k: StudioKernel, monkeypatch: pytest.MonkeyPatch, fails: str) -> None:
    cut(k)

    def full(*a: object, **kw: object) -> None:
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as m:
        if fails == "the list":
            m.setattr(CutList, "_write", staticmethod(full))
        else:
            m.setattr(Path, "write_bytes", full)
        with pytest.raises(OSError):
            k.split_file("a.md", FILE.index("The ash number 10 "), new_path="tail.md")
    assert (k.workspace_root / "a.md").read_text(encoding="utf-8") == FILE and not (k.workspace_root / "tail.md").exists()
    k.mount_file("a.md")
    assert brick(k)["content"] == FILE.replace(SECRET, GAP) and "hunter" not in readable(k)


def test_a_cut_in_the_head_of_a_file_that_is_split(k: StudioKernel) -> None:
    """Some entries of the head are copied into the second file, in other words perhaps."""
    head = "---\ntitle: x\nsynopsis: the secret end of it\nlocation: 'the hidden house at 12 river street'\n---\n"
    on_disk(k, head + REST)
    k.mount_file("a.md")
    cut(k, "the secret end of it")
    k.split_file("a.md", len(head) + 300, new_path="one.md")
    k.mount_file("one.md")  # this entry is not copied, so nobody is asked
    k.undo_event(split_event(k))
    k.mount_file("a.md")
    cut(k, "'the hidden house at 12 river street'")
    k.split_file("a.md", len(head) + 300, new_path="two.md")
    k.mount_file("two.md")
    assert "EXCISED" in brick(k, "two.md")["content"]
    assert "river street" not in readable(k)


def test_a_part_never_has_the_word_in_its_name(k: StudioKernel) -> None:
    before = k.mount_subdoc("a.md", slice_key="hunter2-very-long")["brick"]["id"]
    out = k.mount_subdoc("a.md", slice_key="hunter2")["brick"]["id"]
    k.evict_brick(out)
    cut(k)
    k.sync_kv()
    part = next(b for b in k.active_bricks if b["kind"] == "subdoc")
    assert part["id"] != before and re.fullmatch(r"a\.md \[chars:\d+\.\.\d+\]", part["title"]) and "hunter" not in json.dumps(part)
    for i in (part["id"], *k.vault_bricks):  # by its new number it can be taken out and put back
        k.evict_brick(i) if i in {b["id"] for b in k.active_bricks} else None
        assert k.mount_entity(i, tier="T1")["ok"]
    k.mount_subdoc("a.md", slice_key="last line of")
    list(k.stream_chat("q", enable_tools=False))
    now = [*k.active_bricks, *k.vault_bricks.values(), *(e.to_dict() for e in k.graph.entities.values())]
    assert "hunter" not in readable(k) + json.dumps(now, default=str) + k.adapter.asked[-1]
    assert "last line" not in json.dumps([(b["id"], b["title"], b.get("slice_key")) for b in k.active_bricks])


@pytest.mark.parametrize("how", ["edited", "list damaged"])
def test_a_file_in_doubt_that_nobody_opened_stops_nothing(tmp_path: Path, how: str) -> None:
    k = studio(tmp_path, {"c.md": "The elm stands by the road.\n" * 60})
    k.mount_file("a.md")
    cut(k)
    k.close()
    if how == "edited":
        (tmp_path / "ws" / "a.md").write_text(LOST, encoding="utf-8")
    else:
        next((tmp_path / "state" / "cuts").glob("*.json")).write_text("{", encoding="utf-8")
    k = studio(tmp_path)
    for name in ("b.md", "c.md"):
        if how == "edited":
            k.mount_file(name)
        else:
            with pytest.raises(CutUnclear):
                k.mount_file(name)
            assert k.decide_cut(name, k.cut_waiting[name]["seen_hash"], "load_anyway")["loaded"]
    events = list(k.stream_chat("What is in b.md?", enable_tools=False))
    assert "error" not in [e for e, _ in events] and "birch" in k.adapter.asked[-1] and "hunter" not in k.adapter.asked[-1]
    assert [q["file"] for q in k.list_cuts()["waiting"]] == (["a.md"] if how == "edited" else [])
    k.close()


def test_line_ends_of_windows(k: StudioKernel) -> None:
    text = FILE.replace("\n", "\r\n")
    on_disk(k, text)
    k.mount_file("a.md")
    cut(k)
    k._immutable_t0_by_view.clear()
    k.active_bricks = [b for b in k.active_bricks if b.get("tier") != "T0"]  # the map is built again
    k.auto_route_document("a.md", query="ash")
    list(k.stream_chat("q", enable_tools=False))
    assert brick(k)["content"] == text.replace(SECRET, GAP) and not k.cut_waiting
    k.split_file("a.md", text.index("The ash number 10 "), new_path="tail.md")
    k.undo_event(split_event(k))
    k.write_file("a.md", text + "more\r\n", actor="human")
    k.undo_event()
    assert (k.workspace_root / "a.md").read_bytes().decode() == text
    k.mount_file("a.md")
    assert brick(k)["content"] == text.replace(SECRET, GAP)


class TextOnly(Model):
    supports_kv_bricks = False


def test_a_coding_run_on_a_server_without_bricks_goes_on(tmp_path: Path) -> None:
    k = studio(tmp_path)
    k.adapter = TextOnly()
    for name in ("a.md", "b.md"):
        k.mount_file(name)
    cut(k)
    on_disk(k, LOST)
    events = [e for e, _ in k.run_coding_agent_turn("hello", max_rounds=1, context_mode="kv_os")]
    assert "done" in events and "Row 3 says" not in k.adapter.asked[-1] and "birch" in k.adapter.asked[-1]
    assert not any("hunter" in a for a in k.adapter.asked)
    k.close()


def test_what_could_not_be_found_again_is_not_cut(k: StudioKernel) -> None:
    line = "| door | open | NO | seen by the guard at noon |\n"
    on_disk(k, "# list\n" + line * 12)
    k.mount_file("a.md")
    text = brick(k)["content"]
    at = [m.start() for m in re.finditer("NO", text)][5]
    res = k.excise_brick_range(brick(k)["id"], at, at + 2)
    assert not res["ok"] and res["code"] == "CANNOT_BE_CUT" and "Mark more" in res["error"]
    assert brick(k)["content"] == text and k.list_cuts()["cuts"] == [] and k.list_cuts()["waiting"] == []


def test_a_big_table_of_small_numbers() -> None:
    text = "0 1 " * 260_000 + "0 SECRET-VALU 1 " + " 1 0" * 1000
    c, at = CutList(None), text.index("0 SECRET")
    c.add("f", text, at, at + 16)
    assert c.apply("f", text).gaps == ((at, at + 16),)


def test_undo_of_a_cut_says_why_it_cannot(k: StudioKernel) -> None:
    cut(k)
    event = next(e["id"] for e in reversed(k.undo_stack) if e["kind"] == "kv_excise")
    k.split_file("a.md", FILE.index("The ash number 10 "), new_path="tail.md")
    assert k.undo_event(event)["code"] == "NO_SUCH_CUT" and len(k.list_cuts()["cuts"]) == 1
    k.undo_event(split_event(k))
    k._cuts._path.write_text("{", encoding="utf-8")
    res = k.undo_event(event)
    assert not res["ok"] and "damaged" in res["error"]


def test_a_part_of_json_says_why_it_cannot_be_cut(k: StudioKernel) -> None:
    on_disk(k, json.dumps({"tasks": [{"id": "t1", "pw": "hunter2-very-long"}, {"id": "t2"}]}), "d.json")
    b = k.mount_subdoc("d.json", slice_key="t1")["brick"]
    at = b["content"].index("hunter2")
    res = k.excise_brick_range(b["id"], at, at + 17)
    assert res["code"] == "CANNOT_BE_CUT" and "load the file itself and cut there" in res["error"]


def test_the_copy_of_the_folder_for_a_comparison(tmp_path: Path) -> None:
    from kvlink.studio.coding_ab import CodingABCoordinator

    k = studio(tmp_path)
    k.mount_file("a.md")
    cut(k)
    ab = CodingABCoordinator(k)
    copy = Path(ab.clone_dir_a_to_b()["dir_b"])
    other = ab._get_kernel_for_dir(copy)
    other.mount_file("a.md")
    assert brick(other)["content"] == FILE.replace(SECRET, GAP)
    k.mount_file("b.md")
    cut(k, "# other", "b.md")
    other = CodingABCoordinator(k)._get_kernel_for_dir(copy)  # after a restart, and with a cut made since
    other.mount_file("b.md")
    assert "# other" not in brick(other, "b.md")["content"]
    k.close()


@pytest.mark.parametrize("seed", range(6))
def test_random_cuts_edits_splits_and_undo(tmp_path: Path, seed: int) -> None:
    """Every marked piece has its own number, so that it can be told afterwards where it went. Always: nothing marked is
    readable, unless the person took the cut back; or the file waits. And the other file can always be asked about."""
    rnd = random.Random(seed)
    seen = {"loaded": 0, "waited": 0}
    for n in range(6):
        lines = [f"row {i} {rnd.choice(['ash', 'elm', 'birch'])} {rnd.choice(['x', 'same words here', 'NO'])}" for i in range(40)]
        text = "\n".join(lines) + "\n"
        k = studio(tmp_path / str(n), {"a.md": text})
        k.mount_file("a.md")
        k.mount_file("b.md")
        gone: dict[str, str] = {}  # cut number at the time -> text that nobody else has
        for step in range(9):
            files = [f.name for f in sorted(k.workspace_root.glob("*.md")) if f.name != "b.md"]
            name = rnd.choice(files)
            act = rnd.choice(["cut", "cut", "edit", "copy", "split", "undo"])
            now = (k.workspace_root / name).read_text(encoding="utf-8")
            if act == "cut":
                try:
                    k.mount_file(name)
                except CutUnclear:
                    continue
                left = [m for m in re.finditer(r"row \d+ ", brick(k, name)["content"])]
                if not left:
                    continue
                m = rnd.choice(left)
                if any(m[0] in f.read_text(encoding="utf-8") for f in k.workspace_root.glob("*.md") if f.name != name):
                    continue  # another file has it too, and nobody cut it out there
                end = m.end() + rnd.choice([0, 0, 1, 2])  # seven or eight characters are the border between short and not
                word = brick(k, name)["content"][m.start() : end]
                if k.excise_brick_range(brick(k, name)["id"], m.start(), end).get("stays_out"):
                    gone[word] = name
            elif act == "edit":
                at = rnd.randrange(len(now))
                new = now[:at] + rnd.choice(["zz", "\n", "", "q"]) + now[at + rnd.choice([0, 1, 4]) :]
                k.write_file(name, new, actor="human")
            elif act == "copy":
                a = rnd.randrange(len(now))
                k.write_file(name, now + now[a : a + rnd.randint(3, 150)], actor="human")
            elif act == "split" and len(now) > 200:
                k.split_file(name, rnd.randrange(10, len(now) - 10), new_path=f"t{step}.md")
            elif act == "undo":
                event = next((e for e in reversed(k.undo_stack) if not e["reverted"] and e["kind"] in ("file_split", "file_write")), None)
                if event:
                    k.undo_event(event["id"])
            there, model_reads = "", ""
            for f in sorted(k.workspace_root.glob("*.md")):
                whole = f.read_text(encoding="utf-8")
                there += whole + "\0"
                try:
                    k.mount_file(f.name)
                    seen["loaded"] += 1
                except CutUnclear:
                    seen["waited"] += 1
                    continue
                shown = brick(k, f.name)["content"]
                model_reads += shown + "\0"
                assert shown == whole or "EXCISED" in shown
            for word in gone:  # of a short passage the copies stay, and only they
                may = there.count(word) - 1 if len(word) < 8 and word in there else 0
                assert model_reads.count(word) <= may, (seed, n, step, act, word)
            events = [e for e, _ in k.stream_chat("What is in b.md?", enable_tools=False)]
            assert "error" not in events and "The birch grows" in k.adapter.asked[-1]
            assert not [w for w in gone if len(w) >= 8 and w in k.adapter.asked[-1]]
        k.close()
    assert seen["loaded"] > 20


def test_a_part_that_becomes_the_whole_file_has_the_number_of_the_file(k: StudioKernel) -> None:
    k.evict_brick(brick(k)["id"])
    k.mount_subdoc("a.md", slice_key="hunter2-very-long")
    k.mount_file("a.md")
    assert brick(k)["id"] == k.graph.ensure_file_entity("a.md")["id"] and brick(k)["kind"] == "file"
    cut(k)
    list(k.stream_chat("q", enable_tools=False))
    assert "hunter" not in k.adapter.asked[-1] and "hunter" not in json.dumps(k.active_bricks)


def test_undo_of_something_older_leaves_no_old_text_among_the_taken_out(k: StudioKernel) -> None:
    i = brick(k)["id"]
    k.evict_brick(i)
    k.mount_entity(i, tier="T1")
    cut(k)
    k.undo_event([e for e in k.undo_stack if e["kind"] == "kv_mount"][-1]["id"], actor="agent")
    assert i in k.vault_bricks and "hunter" not in json.dumps(k.vault_bricks)
    for f in k.state_dir.rglob("vault*"):
        assert "hunter" not in f.read_text(encoding="utf-8")
    k.mount_entity(i, tier="T1")
    assert brick(k)["content"] == FILE.replace(SECRET, GAP)


@pytest.mark.parametrize("ends", ["\n", "\r\n"])
def test_two_cuts_marked_in_an_editor(k: StudioKernel, ends: str) -> None:
    """An editor shows the file without gaps and with plain line ends. The second cut has to hit what was marked, too."""
    on_disk(k, FILE.replace("\n", ends))
    k.mount_file("a.md")
    for word in (SECRET, "The ash number 30 grows by"):
        at = FILE.index(word)
        assert k.cut_from_editor("a.md", at, at + len(word), word)["ok"]
    want = FILE.replace("\n", ends).replace(SECRET, GAP).replace("The ash number 30 grows by", marker(26))
    assert brick(k)["content"] == want
    # changed in the editor and not saved
    res = k.cut_from_editor("a.md", FILE.index("The ash number 40") + 3, FILE.index("The ash number 40") + 20, "The ash number 40")
    assert res["code"] == "TEXT_CHANGED" and brick(k)["content"] == want
    assert k.cut_from_editor("b.md", 0, 1, "#")["ok"]  # does not have to be loaded, and one character is fine where it stands alone


def test_an_agent_has_to_say_which_text_its_places_count_in(k: StudioKernel) -> None:
    ask_for = {"brick_id": brick(k)["id"], "start_char": 0, "end_char": 7}
    res = k._execute_core_tool("kv_excise_range", ask_for, actor="agent", view=k.resolve_view(None, actor="agent"), call_id="c", tier=0)
    assert not res["ok"] and res["result"]["code"] == "SAY_WHAT_IS_MEANT" and res["result"]["actual"] == brick(k)["rev"]
    assert res["result"]["text_there_now"] == FILE[:67] and "Read the brick again first" in res["result"]["error"]
    assert "kv_excise_range(brick_id, start_char, end_char, text)" in k._build_tools_prompt_block()
    ask_for["expected_revision"] = brick(k)["rev"]
    assert k._execute_core_tool("kv_excise_range", ask_for, actor="agent", view=k.resolve_view(None, actor="agent"), call_id="c", tier=0)["ok"]


@pytest.mark.parametrize("what", ["the file", "a part", "a group"])
@pytest.mark.parametrize("after_looks", [1, 2])
def test_another_window_cuts_while_a_place_is_worked_out(k: StudioKernel, tmp_path: Path, what: str, after_looks: int) -> None:
    """The brick was right at the first look. The other cut stands above, so every place below it moves."""
    if what == "a part":
        k.evict_brick(brick(k)["id"])
        k.mount_subdoc("a.md", start_char=0, end_char=len(FILE))
    if what == "a group":
        k.active_bricks = [{
            "id": "crate_x", "kind": "crate", "tier": "T1", "title": "crate", "members": ["a.md"], "rev": 1, "file": None,
            "member_contents": {"a.md": FILE}, "content": f"### FILE: a.md\n{FILE.rstrip()}\n\n",
        }]
    b = next(b for b in k.active_bricks if SECRET in b["content"])
    other, looks, real = studio(tmp_path), [], k._after_cuts
    word = "The ash number 40 grows"

    def look(name: str, text: str):
        out = real(name, text)
        looks.append(name)
        if len(looks) == after_looks:
            at = FILE.index(SECRET)
            assert other.cut_from_editor("a.md", at, at + len(SECRET), SECRET)["ok"]
        return out

    k._after_cuts = look  # type: ignore[method-assign]
    at = b["content"].index(word)
    res = k.excise_brick_range(b["id"], at, at + len(word), expected_revision=b["rev"])
    k._after_cuts = real  # type: ignore[method-assign]
    text = k.text_for_model("a.md")[0]
    assert text == FILE.replace(SECRET, GAP).replace(word, marker(len(word))) if res["ok"] else word in text and text.count("EXCISED") <= 1
    other.close()


@pytest.mark.parametrize("way", ["brick", "editor"])
def test_a_graph_that_cannot_be_written_stops_no_cut(k: StudioKernel, monkeypatch: pytest.MonkeyPatch, way: str) -> None:
    def full(*a: object) -> None:
        raise OSError(28, "No space left on device")

    k.mount_subdoc("a.md", slice_key="hunter2")
    with monkeypatch.context() as m:
        m.setattr(type(k.graph), "_write_graph", full)
        at = FILE.index(SECRET)
        res = cut(k) if way == "brick" else k.cut_from_editor("a.md", at, at + len(SECRET), SECRET)
    assert res["ok"] and "could not be written (No space left on device)" in res["notice"]
    assert "hunter" not in readable(k) and len(k.list_cuts()["cuts"]) == 1
    assert "could not be written" not in cut(k, "intro line of the file")["notice"]


def test_too_many_copies(k: StudioKernel) -> None:
    on_disk(k, "password = changeme-now\n" * 201)
    k.mount_file("a.md")
    res = cut(k, "changeme-now")
    assert res["code"] == "CANNOT_BE_CUT" and "Take it out of the file itself" in res["error"]


def test_no_cut_inside_the_copy_for_a_comparison(k: StudioKernel, tmp_path: Path) -> None:
    other = studio(tmp_path / "copy")
    other.take_over_cuts(k)
    other.mount_file("a.md")
    assert cut(other)["code"] == other.cut_from_editor("a.md", 0, 5, FILE[:5])["code"] == "COPY_OF_A_FOLDER"
    assert other.decide_cut("a.md", _content_hash(FILE), "cut_here", 0, 5, cut="x")["code"] == "COPY_OF_A_FOLDER"
    assert "folder it was copied from" in cut(other)["error"] and brick(other)["content"] == FILE
    other.close()


def test_versions_from_the_list_of_files(k: StudioKernel) -> None:
    """The list of files gives the version of the text with plain line ends."""
    on_disk(k, "one\r\ntwo\r\n")
    listed = next(f["content_hash"] for f in k.list_files() if f["path"] == "a.md")
    assert k.write_file("a.md", "one\nTWO\n", actor="human", expected_hash=listed)["ok"]
    assert (k.workspace_root / "a.md").read_bytes() == b"one\r\nTWO\r\n"
    listed = next(f["content_hash"] for f in k.list_files() if f["path"] == "a.md")
    assert k.commit_files([{"path": "a.md", "content": "one\n", "expected_hash": listed}], actor="human")["committed"]


# --- The list by itself ---------------------------------------------------------------------------


def test_random_files_and_edits_never_show_what_was_cut() -> None:
    """After every step the text is the file without the marked places; or the cut has followed, and the passage stands
    nowhere in what is left; or the file waits. What must be the case is worked out by plain comparison."""
    rnd, cut_right, waited, refused, followed = random.Random(5), 0, 0, 0, 0

    def places(text: str, passage: str) -> list[int]:
        return [i for i in range(len(text) - len(passage) + 1) if text[i : i + len(passage)] == passage]

    def beside(text: str, at: list[int], n: int) -> dict[str, int]:
        """How often the characters beside these places stand in the text."""
        near = {x for i in at for x in (text[max(0, i - cuts.SIDE) : i], text[i + n : i + n + cuts.SIDE]) if x}
        return {x: len(places(text, x)) for x in near}

    def fits(text: str, p: str, was: list, counts: dict[str, int]) -> list[int]:
        at = places(text, p)
        now = [sides(text, i, len(p)) for i in at]
        here = [i for i, s in zip(at, now) if s == was[0]] if len(p) < cuts.SHORT else at
        ok = len(here) == 1 if len(p) < cuts.SHORT else collections.Counter(now) == collections.Counter(was)
        return here if ok and all(len(places(text, x)) == n for x, n in counts.items()) else []

    def sides(text: str, i: int, n: int) -> tuple:
        left, right = text[max(0, i - cuts.SIDE) : i], text[i + n : i + n + cuts.SIDE]
        return left, i < cuts.SIDE, right, len(text) - i - n < cuts.SIDE

    for _ in range(400):
        text = "".join(rnd.choice(["ab ", "c", "\n", "de", "ü", "😀", "abcdefgh"]) for _ in range(rnd.randint(5, 120))) * rnd.choice([1, 1, 1, 3])
        c, noted = CutList(None), []
        for _ in range(rnd.randint(1, 3)):
            a = rnd.randrange(len(text))
            b = min(len(text), a + rnd.choice([1, 3, 7, 8, 12, 40]))
            if text[a:b].strip():
                p = text[a:b]
                at = [a] if len(p) < cuts.SHORT else places(text, p)
                row = p, [sides(text, i, len(p)) for i in at], beside(text, at, len(p))
                if fits(text, *row):
                    c.add("f", text, a, b)
                    noted.append(row)
                else:  # it could not be found again, so there is no cut
                    with pytest.raises(cuts.CutRefused):
                        c.add("f", text, a, b)
                    refused += 1
        for _ in range(4):
            want, ok = [], True
            for row in noted:
                here = fits(text, *row)
                ok &= bool(here)
                want += [(i, i + len(row[0])) for i in here]
            if ok:
                out, at = "", 0
                for a, b in merged(want):
                    out, at = out + text[at:a] + marker(b - a), b
                assert c.apply("f", text).text == out + text[at:]
                cut_right += 1
            else:
                try:
                    after = c.apply("f", text)
                except CutUnclear:
                    waited += 1
                else:
                    followed += 1
                    left, at = [], 0
                    for a, b in after.gaps:
                        left, at = [*left, text[at:a]], b
                    left.append(text[at:])
                    assert not any(row[0] in piece for row in noted if len(row[0]) >= cuts.SHORT for piece in left)
            i = rnd.randrange(len(text) + 1)
            text = text[:i] + rnd.choice(["", "x", "\n", text[: rnd.randint(0, 30)]]) + text[i + rnd.choice([0, 0, 1, 5]) :] or "x"
    assert cut_right > 300 and waited > 100 and followed > 100 and refused > 10


def test_places_in_the_text_and_in_the_file() -> None:
    rnd = random.Random(2)
    for _ in range(3000):
        text = "".join(rnd.choice("abcdef\n") for _ in range(rnd.randint(1, 50)))
        gaps = merged((a, min(len(text), a + rnd.randint(1, 9))) for a in (rnd.randrange(len(text)) for _ in range(rnd.randint(0, 3))))
        out, of, at = "", [], 0
        for a, b in gaps:
            out += text[at:a] + marker(b - a)
            of += [(i, i + 1) for i in range(at, a)] + [(a, b)] * len(marker(b - a))
            at = b
        out += text[at:]
        of += [(i, i + 1) for i in range(at, len(text))]
        s = rnd.randrange(len(out))
        e = rnd.randint(s + 1, len(out))
        k = AfterCuts(out, gaps)
        assert k.in_file(s, e) == (of[s][0], of[e - 1][1])
        a, b = k.in_file(s, e)
        assert k.of_file(a, b) == "".join(ch for ch, (x, y) in zip(out, of) if x >= a and y <= b)


def test_a_big_file_does_not_take_long() -> None:
    text = "".join(f"value_{i} = compute({i * 7919 % 1000003})\n" for i in range(36_000))
    assert len(text) > 1_000_000
    c = CutList(None)
    at = text.index("value_16000")
    c.add("f", text, at, at + 30)
    t = time.perf_counter()
    assert len(c.apply("f", text).gaps) == 1
    assert time.perf_counter() - t < 2.0  # measured 0.1 s; wide, because test machines are busy


def test_two_lists_written_in_the_same_moment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Even if time, size and number of the file are all the same, the other list sees what is new."""
    one, two = CutList(tmp_path / "c"), CutList(tmp_path / "c")
    at = FILE.index(SECRET)
    stamp = time.time_ns()
    monkeypatch.setattr(CutList, "_stat", staticmethod(lambda p: (stamp, stamp, 1, 1) if p.exists() else None))
    for name in ("a.md", "b.md", "c.md", "d.md"):
        for i in one.ids():
            one.drop([i])
        one.add(name, FILE, at, at + 28)
        assert two.paths() == {name}


def test_two_lists_on_one_folder_and_the_same_second(tmp_path: Path) -> None:
    one, two = CutList(tmp_path / "c"), CutList(tmp_path / "c")
    at = FILE.index(SECRET)
    first = one.add("a.md", FILE, at, at + 28)["id"]
    assert two.paths() == {"a.md"}
    stamp = os.stat(tmp_path / "c" / "cuts.json")
    one.drop([first])
    one.add("b.md", FILE, at, at + 28)
    os.utime(tmp_path / "c" / "cuts.json", ns=(stamp.st_atime_ns, stamp.st_mtime_ns))  # same time and size, another file
    assert two.paths() == {"b.md"}


# --- While a question is on its way ----------------------------------------------------------------


@pytest.mark.parametrize("act", ["cut", "forget"])
@pytest.mark.parametrize("times", [1, 2, 3])
def test_what_goes_while_a_question_is_put_together_is_not_sent(k: StudioKernel, act: str, times: int) -> None:
    """After the bricks were joined and before the question is sent. After the third time it ends openly."""
    real, done = k.compose_chat_context, []

    def slow(*a, **kw):
        out = real(*a, **kw)
        if len(done) < times:
            done.append(1)
            if act == "forget" and len(done) == times:
                k.forget_brick(brick(k)["id"])
            else:
                cut(k, SECRET if len(done) == times else f"The ash number {len(done) + 10} grows")
        return out

    k.compose_chat_context = slow
    if times == 3:
        with pytest.raises(RuntimeError, match="Nothing was sent"):
            events = list(k.stream_chat("What is the password?", enable_tools=False))
            for name, e in events:  # or the error comes as an event
                if name == "error":
                    raise RuntimeError(str(e))
        assert k.adapter.asked == []
    else:
        list(k.stream_chat("What is the password?", enable_tools=False))
        assert len(k.adapter.asked) == 1 and "hunter" not in k.adapter.asked[0] and "The birch" in k.adapter.asked[0]
    assert not k._pinned_generations
    k.compose_chat_context = real
    list(k.stream_chat("Once more", enable_tools=False))
    assert "hunter" not in k.adapter.asked[-1]


def test_a_cut_while_other_threads_load_the_file_and_sync(tmp_path: Path) -> None:
    """A thread that has read the file before the cut must not put the old text on the deck after it."""
    for i in range(6):
        k = studio(tmp_path / str(i))
        for name in ("a.md", "b.md"):
            k.mount_file(name)
        stop, errors = [], []

        def again(act) -> None:
            while not stop:
                try:
                    act()
                except Exception as e:
                    errors.append(repr(e))

        acts = [lambda: k.mount_file("a.md", actor="agent"), k.sync_kv, lambda: k.write_file("a.md", FILE + "more\n" * (len(errors) % 3), actor="human")]
        threads = [threading.Thread(target=again, args=(a,)) for a in acts[: 2 + i % 2]]
        for t in threads:
            t.start()
        time.sleep(0.05)
        while True:
            with k._lock:
                b = brick(k)
                at = str(b.get("content")).find(SECRET)
                res = k.excise_brick_range(b["id"], at, at + len(SECRET)) if at >= 0 else {}
            if res.get("ok"):
                break
        time.sleep(0.15)
        stop.append(1)
        for t in threads:
            t.join(20)
        assert res["stays_out"] and "hunter" not in readable(k), errors[-2:]
        k.close()


# --- Over HTTP ------------------------------------------------------------------------------------


@pytest.fixture()
def web(tmp_path: Path):
    from kvlink.studio.server import create_server

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.md").write_text(FILE, encoding="utf-8")
    (ws / "d.json").write_text(json.dumps({"tasks": [{"id": "t1", "pin": "hunter2-very-long"}, {"id": "t2", "x": "y" * 300}]}), encoding="utf-8")
    srv = create_server(port=0, workspace=ws, state_dir=tmp_path / "state", adapter_override=Model(), catalog_path=tmp_path / "c.db")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    person = {"X-Studio-Human-Token": srv.kernel.guardrails.human_token}

    def call(path: str, body=None, person_asks: bool = True) -> tuple[int, dict]:
        req = urllib.request.Request(
            f"http://127.0.0.1:{srv.server_address[1]}/api/studio/{path}", data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json", **(person if person_asks else {})},
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    call.kernel = srv.kernel  # type: ignore[attr-defined]
    yield call
    srv.shutdown()
    srv.server_close()


def test_the_server_asks_the_person_and_never_an_agent(web) -> None:
    k, at = web.kernel, FILE.index(SECRET)
    b = web("kv/mount", {"path": "a.md"})[1]["brick"]
    ask_for = {"brick_id": b["id"], "start_char": at, "end_char": at + len(SECRET)}
    status, res = web("kv/excise", ask_for)
    assert status == 409 and res["code"] == "SAY_WHAT_IS_MEANT" and res["actual"] == b["rev"] and k.list_cuts()["cuts"] == []
    status, res = web("kv/excise", {**ask_for, "expected_revision": b["rev"]})
    assert status == 200 and res["stays_out"] and "terminal program" in res["more"]
    status, listed = web("kv/cuts")
    assert status == 200 and [c["path"] for c in listed["cuts"]] == ["a.md"] and "hunter" not in json.dumps(listed)
    for path, body in (("kv/cuts", None), ("kv/cuts/put_back", {"cut_ids": res["cut_ids"]}), ("kv/cuts/start_afresh", {"confirm": True}),
                       ("kv/cuts/decide", {"path": "a.md", "seen_hash": _content_hash(FILE), "choice": "not_needed"})):
        assert web(path, body, person_asks=False)[0] in (401, 403)
    assert web("undo", {}, person_asks=False)[1].get("ok") is not True and len(k.list_cuts()["cuts"]) == 1
    assert web("kv/cuts/put_back", {"cut_ids": ["cut_of_nobody"]})[0] == 404
    now = LOST
    on_disk(k, now)
    for path, body in (("kv/mount", {"path": "a.md"}), ("kv/mount_subdoc", {"path": "a.md", "start_char": 0, "end_char": 20})):
        status, res = web(path, body)
        assert status == 409 and res["code"] == "CUT_UNCLEAR" and set(res["question"]["choices"]) == {"cut_here", "load_anyway", "not_needed"}
    assert web("auto_route", {"path": "a.md", "query": "x"})[1]["code"] == "CUT_UNCLEAR"
    status, res = web("kv/mount", {"path": "a.md"}, person_asks=False)
    assert status in (401, 403, 409) and "question" not in res
    assert web("kv/cuts/decide", {"path": "a.md", "seen_hash": "old", "choice": "load_anyway"})[0] == 409
    assert web("kv/cuts/decide", {"path": "a.md", "seen_hash": _content_hash(now), "choice": "load_anyway"})[0] == 404
    assert web("kv/cuts/decide", {"path": "a.md", "seen_hash": _content_hash(now), "choice": "load_anyway", "cut": waits(k)})[0] == 200
    i = web("kv/mount", {"path": "d.json"})[1]["brick"]
    at = i["content"].index("hunter2")
    web("kv/excise", {"brick_id": i["id"], "start_char": at, "end_char": at + 17, "expected_revision": i["rev"]})
    status, res = web("kv/mount_subdoc", {"path": "d.json", "slice_key": "t2"})
    assert status == 409 and res["code"] == "CUT_PART_REFUSED"
    assert web("kv/cuts/start_afresh", {})[0] == 409 and web("kv/cuts/start_afresh", {"confirm": True})[0] == 200

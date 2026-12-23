"""A file and parts of it, loaded together: after an edit none of them keeps the old text, wherever it was put away.

CPU only. The real kernel runs against an adapter that records everything a model could read.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from kvlink.studio import adapters
from kvlink.studio.kernel import StudioKernel

from test_brick_fronts import FrontAdapter

OLD, FRESH = "first line of the file", "THE NEW FIRST LINE"
TEXT = f"# notes\n\n{OLD}\n" + "".join(f"The ash number {i} grows by the river.\n" for i in range(60))
NEW = TEXT.replace(OLD, FRESH)


class Model(FrontAdapter):
    """Keeps what every question carried, with the text of the joined bricks."""

    def __init__(self) -> None:
        super().__init__()
        self.asked: list[str] = []

    def health(self, *a, **kw):
        return {"live": True, "reachable": True, "online": True, "ok": True, "model_id": "m"}

    def stream_completion(self, *a, brick_ids=None, **kw):
        joined = [self.made[h][1] for h in brick_ids or self.joined if h in self.made]
        self.asked.append(json.dumps(kw.get("messages"), default=str) + "\n".join(joined))
        yield {"type": "content", "delta": "ok"}
        yield {"type": "done", "finish_reason": "stop"}


@pytest.fixture()
def k(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(adapters, "_nvidia_smi_gpu0", lambda: {
        "gpu_index": 0, "name": None, "used_mib": None, "total_mib": None, "util_pct": None, "provenance": "unavailable", "error": "",
    })
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.md").write_text(TEXT, encoding="utf-8")
    (ws / "b.md").write_text("The birch grows on the hill.\n" * 60, encoding="utf-8")
    kernel = StudioKernel(ws, adapter=Model(), state_dir=tmp_path / "state")
    yield kernel
    kernel.close()


def bricks(k) -> list[tuple[str, str]]:
    return [(b["kind"], b["content"]) for b in k.active_bricks if b.get("file") == "a.md"]


def sent(k) -> str:
    list(k.stream_chat("hello", enable_tools=False))
    return k.adapter.asked[-1]


def whole(k) -> str:
    return k.mount_file("a.md")["brick"]["id"]


def part(k, a: int = 0, b: int = 300) -> str:
    return k.mount_subdoc("a.md", start_char=a, end_char=b)["brick"]["id"]


def by_word(k) -> str:
    return k.mount_subdoc("a.md", slice_key="line")["brick"]["id"]


LOADED = {
    "the file": lambda k: whole(k),
    "the file, then a part": lambda k: (whole(k), part(k)),
    "a part, then the file": lambda k: (part(k), whole(k)),
    "a part": lambda k: part(k),
    "two parts": lambda k: (part(k), part(k, 10, 400)),
    "the file and two parts": lambda k: (whole(k), part(k), by_word(k)),
    "the file, taken out": lambda k: k.evict_brick(whole(k)),
    "the file taken out, a part loaded": lambda k: k.evict_brick(whole(k)) and part(k),
    "a part taken out, the file loaded": lambda k: k.evict_brick(part(k, 5, 200)) and whole(k),
}


def outside(k) -> None:
    (k.workspace_root / "a.md").write_text(NEW, encoding="utf-8")
    k.mount_file("a.md")


EDITS = {
    "written": lambda k: k.write_file("a.md", NEW, actor="human"),
    "written, not loaded by itself": lambda k: k.write_file("a.md", NEW, actor="human", auto_mount_hot=False),
    "committed": lambda k: k.commit_files([{"path": "a.md", "content": NEW}], actor="human"),
    "from a coding run": lambda k: ((k.workspace_root / "a.md").write_text(NEW, encoding="utf-8"), k._replace_checkpoint_source("a.md", NEW)),
    "changed outside, then loaded": outside,
}


@pytest.mark.parametrize("edit", EDITS)
@pytest.mark.parametrize("loaded", LOADED)
def test_after_an_edit_nothing_of_the_file_has_the_old_text(k, loaded: str, edit: str) -> None:
    LOADED[loaded](k)
    k.mount_file("b.md")
    if edit == "from a coding run" and not bricks(k):
        pytest.skip("a coding run only renews what is loaded")
    EDITS[edit](k)
    assert OLD not in repr(bricks(k)) and OLD not in sent(k)
    wholes = [kind for kind, text in bricks(k) if text == NEW]
    assert wholes in ([], ["file"])  # the whole text stands there once, and as the file
    for i in [*k.vault_bricks, *(e.id for e in list(k.graph.entities.values()) if e.kind == "subdoc")]:  # put back, or loaded by number
        k.mount_entity(i, tier="T1")
    assert OLD not in repr(bricks(k)) and OLD not in sent(k) and FRESH in repr(bricks(k))


def test_a_part_is_cut_out_of_the_new_text_by_what_was_asked_for(k) -> None:
    whole(k)
    a, b = part(k, 0, 40), by_word(k)
    k.write_file("a.md", "a new line above\n" * 30 + NEW.replace("THE NEW FIRST LINE", "another line"), actor="human")
    now = {x["id"]: x for x in k.active_bricks}
    text = (k.workspace_root / "a.md").read_text(encoding="utf-8")
    assert now[a]["content"] == f"### BRICK: a.md [chars:0..40]\n{text[:40]}\n"
    label = now[b]["slice_label"]
    assert label.startswith("line@") and now[b]["title"] == f"a.md [{label}]" and text[:300] in now[b]["content"]


def test_a_part_that_is_not_there_any_more_leaves(k) -> None:
    (k.workspace_root / "d.json").write_text(json.dumps({"tasks": [{"id": "t1", "x": OLD}, {"id": "t2", "x": "y" * 300}]}), encoding="utf-8")
    k.mount_file("d.json")
    ids = [k.mount_subdoc("d.json", slice_key=key)["brick"]["id"] for key in ("t1", "t2")]
    k.write_file("d.json", json.dumps({"tasks": [{"id": "t2", "x": "z" * 300}]}), actor="human")
    loaded = {b["id"]: b["content"] for b in k.active_bricks}
    assert ids[0] not in loaded and "zzz" in loaded[ids[1]] and OLD not in sent(k)
    assert k.graph.get_entity(ids[0]) is None
    k.write_file("d.json", "{ broken", actor="human")  # half written: no part of it can be made
    assert ids[1] not in {b["id"] for b in k.active_bricks} and "zzz" not in sent(k)


def test_an_edit_that_leaves_a_part_as_it_was_compiles_only_the_file(k) -> None:
    whole(k)
    p = part(k, 0, 200)
    k.mount_file("b.md")
    k.sync_kv()
    k.adapter.compiled.clear()
    k.write_file("a.md", TEXT + "one more line\n", actor="human")
    k.sync_kv()
    assert p not in k.adapter.compiled and len(set(k.adapter.compiled)) == 1


def test_loading_the_file_takes_the_place_of_a_part_and_is_the_file_then(k) -> None:
    p = part(k)
    whole(k)
    assert bricks(k) == [("file", TEXT)] and k.active_bricks[-1]["id"] == p and "slice_label" not in k.active_bricks[-1]
    part(k, 10, 90)
    whole(k)
    assert sorted(kind for kind, _ in bricks(k)) == ["file", "subdoc"]


# --- Cuts and other bricks that name the file ------------------------------------------------------

SECRET = "hunter2-password"
WITH = "first line of the house by the river\n" * 12 + f"key = {SECRET}\n" + "".join(f"line {i} says something else\n" for i in range(200))
LATER = WITH + "one more line at the end\n"


@pytest.fixture()
def c(k):
    (k.workspace_root / "a.md").write_text(WITH, encoding="utf-8")
    return k


def cut(k, i: str) -> str:
    b = next(b for b in k.active_bricks if b["id"] == i)
    at = b["content"].index(SECRET)
    assert k.excise_brick_range(i, at, at + len(SECRET))["ok"]
    return i


def out(k, i: str) -> str:
    k.evict_brick(i)
    return i


def edit(k, text: str = LATER) -> None:
    k.write_file("a.md", text, actor="human", auto_mount_hot=False)


def back(k, i: str) -> None:
    k.mount_entity(i, tier="T1")


def test_a_cut_brick_that_is_out_stays_as_it_is_when_only_the_rest_of_the_file_changed(c) -> None:
    """The cut part holds the beginning, the edit is at the end. And no edit at all, with the file loaded and cut as well."""
    p = out(c, cut(c, part(c, 0, 700)))
    edit(c)
    back(c, p)
    assert SECRET not in repr(bricks(c)) and "EXCISED" in repr(bricks(c)) and SECRET not in sent(c)
    out(c, p)
    cut(c, whole(c))
    back(c, p)
    assert SECRET not in repr(bricks(c)) and SECRET not in sent(c) and len(bricks(c)) == 2


@pytest.mark.parametrize("which", ["file", "part"])
def test_a_cut_brick_whose_text_changed_leaves_and_says_so(c, which: str) -> None:
    i = out(c, cut(c, whole(c) if which == "file" else part(c, 0, 700)))
    edit(c, "a line above\n" + LATER)
    with pytest.raises(KeyError, match="has changed since you cut"):
        back(c, i)
    c._save_persisted_vault()
    c.vault_bricks = {}
    c._load_persisted_vault()  # as after a restart
    with pytest.raises(KeyError, match="has changed since you cut"):
        back(c, i)
    assert SECRET not in repr(c.vault_bricks) and SECRET not in repr(bricks(c)) and SECRET not in sent(c)
    whole(c)  # asked for by name: then it is loaded, as before
    assert [text for _, text in bricks(c)] == ["a line above\n" + LATER]


def test_a_loaded_part_with_a_cut_beside_the_file(c) -> None:
    whole(c)
    p = cut(c, part(c, 0, 700))
    edit(c)
    assert "EXCISED" in dict((b["id"], b["content"]) for b in c.active_bricks)[p]
    edit(c, "a line above\n" + LATER)
    assert p not in {b["id"] for b in c.active_bricks} and SECRET not in repr(c.vault_bricks)
    with pytest.raises(KeyError, match="has changed since you cut"):
        back(c, p)


FAR = (1500, 2500)  # a part without the secret
TODAY = pytest.mark.xfail(strict=True, reason="loading or editing the file reads it whole again; the list of cuts will change that")
ROWS = {
    "part cut, edit": (lambda c: (cut(c, part(c, 0, 700)), edit(c)), TODAY),
    "two parts, first cut, edit": (lambda c: (p := part(c, 0, 700), part(c, *FAR), cut(c, p), edit(c)), TODAY),
    "two parts, second cut, edit": (lambda c: (part(c, *FAR), cut(c, part(c, 0, 700)), edit(c)), TODAY),
    "file and cut part, edit": (lambda c: (whole(c), cut(c, part(c, 0, 700)), edit(c)), TODAY),
    "file cut, out, back": (lambda c: back(c, out(c, cut(c, whole(c)))), ()),
    "file cut, out, edit, back": (lambda c: (w := out(c, cut(c, whole(c))), edit(c), back(c, w)), ()),
    "part cut, out, back": (lambda c: back(c, out(c, cut(c, part(c, 0, 700)))), ()),
    "part cut, out, edit, back": (lambda c: (p := out(c, cut(c, part(c, 0, 700))), edit(c), back(c, p)), ()),
    "both cut, another part loaded": (lambda c: (w := whole(c), p := part(c, 0, 700), cut(c, w), cut(c, p), part(c, *FAR)), ()),
    "cut part out, file loaded and cut, part back": (lambda c: (p := out(c, cut(c, part(c, 0, 700))), cut(c, whole(c)), back(c, p)), ()),
}


@pytest.mark.parametrize("row", [pytest.param(name, marks=mark) for name, (_, mark) in ROWS.items()])
def test_cut_text_comes_back_nowhere_it_did_not_before(c, row: str) -> None:
    try:
        ROWS[row][0](c)
    except KeyError as e:
        assert "has changed since you cut" in str(e)
    assert SECRET not in repr(bricks(c)) and SECRET not in sent(c)


def test_a_note_about_the_file_is_not_the_file(k) -> None:
    k.graph.upsert_entity({"id": "n1", "kind": "note", "title": "About a.md", "content": "What I think of it.\n" * 40, "meta": {"source_file": "a.md"}})
    k.mount_entity("n1")
    whole(k)
    k.write_file("a.md", NEW, actor="human")
    k.evict_brick("n1")
    k.write_file("a.md", NEW + "more\n", actor="human")
    k.mount_entity("n1", tier="T1")
    note = next(b for b in k.active_bricks if b["id"] == "n1")
    assert note["file"] == "a.md" and note["content"].startswith("What I think") and note["kind"] == "note"


def test_a_shortened_big_file_that_is_out_is_read_again(k) -> None:
    """A coding run loads only a digest of a big file. It cannot be made anew here, so the old one leaves."""
    i = k.mount_file("a.md", content_override=f"digest: {OLD}\n" * 40)["brick"]["id"]
    k.evict_brick(i)
    k.write_file("a.md", NEW, actor="human", auto_mount_hot=False)
    k.mount_entity(i, tier="T1")
    assert OLD not in repr(bricks(k)) and bricks(k)[0][1] == NEW

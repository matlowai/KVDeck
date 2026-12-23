"""A save looks only at the files that the change can matter to, and the links are the same as if everything was looked at.
CPU only; work is counted, not timed."""
from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from kvlink.studio.graph import StudioGraph
from kvlink.studio.link_tables import Entities


def put(g: StudioGraph, rel: str, text: str) -> str:
    p = g.workspace_root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return g.ensure_file_entity(rel, content=text)["id"]


def edges(g: StudioGraph) -> list[dict]:
    return [e.to_dict() for e in g.edges]


def looked(g: StudioGraph) -> int:
    return g._tables.looked


@pytest.mark.parametrize("n", [100, 400])
def test_the_work_grows_with_the_files_and_not_with_their_square(tmp_path: Path, n: int) -> None:
    g = StudioGraph(tmp_path, auto_persist=False)
    for i in range(n):
        put(g, f"src/m{i}.py", f"import json\nimport m{abs(i - 1)}\nimport m{i + 1}\n")  # half of them name a file that is not there yet
    assert looked(g) <= 3 * n
    assert len(g.edges) == 2 * (n - 1)  # each one with its neighbours
    before = looked(g)
    put(g, "src/m50.py", "import json\nimport m3\n")
    assert looked(g) - before == 1
    before = looked(g)
    g.move_file("src/m3.py", "src/other.py")
    assert looked(g) - before <= 4  # the file, and those that name it


def test_a_name_that_two_sheets_have_is_asked_of_the_disk_each_time(tmp_path: Path) -> None:
    g = StudioGraph(tmp_path, auto_persist=False)
    put(g, "characters/ada.md", "# Ada\n")
    put(g, "cast/ada.md", "# Ada\n")
    scene = put(g, "scenes/one.md", "---\npov: Ada\n---\n# One\n")
    assert g.edges == []
    (tmp_path / "cast/ada.md").unlink()  # nobody tells Studio
    put(g, "notes.md", "# Something else\n")
    assert [(e.to_id, e.rel) for e in g.edges] == [(scene, "appears_in")]


def test_a_long_row_of_changes_gives_the_links_that_a_fresh_look_gives(tmp_path: Path) -> None:
    pick = random.Random(3)
    g = StudioGraph(tmp_path, auto_persist=False)
    names = [f"{d}/{n}" for d in ("src", "lib", "characters", "scenes") for n in ("ada", "bo", "ada_lee", "utils", "__init__", "one")]
    for step in range(400):
        rel = pick.choice(names)
        a, b = (Path(pick.choice(names)).stem for _ in range(2))
        op = pick.randrange(9)
        ids = list(g.entities)
        if op < 4:
            if rel.startswith(("src", "lib")):
                put(g, rel + ".py", f"import {a}\nfrom {b} import x\nfrom lib.{a} import y\n")
            else:
                put(g, rel + ".md", f"---\npov: {a.replace('_', ' ')}\ncharacters: [{b}]\ndepends_on: [{a}, {rel.split('/')[0]}/{b}]\n---\n# {b} x\n")
        elif op == 4 and ids:
            g.remove_entity(pick.choice(ids))
        elif op == 5 and ids:
            g.add_edge(pick.choice(ids), pick.choice(ids), pick.choice(["imports", "appears_in", "depends_on"]))
        elif op == 6 and g.edges:
            e = pick.choice(g.edges)
            g.remove_edge(e.from_id, e.to_id, e.rel)
        elif op == 7 and ids:
            g.upsert_entity({"id": f"part_{step % 5}", "kind": "subdoc", "title": a, "uri": g.entities[pick.choice(ids)].uri})
        elif ids:
            old = g.entities[pick.choice(ids)].uri[7:]
            g.move_file(old, f"{Path(old).parent.as_posix()}/{a}{step}{Path(old).suffix}")
        kept = g._sync_derived_file_edges_locked()  # the next save would do this
        now = edges(g)
        g._tables = None  # everything again
        assert not g._sync_derived_file_edges_locked() and edges(g) == now, step
        assert op in (4, 6) or not kept


def test_entities_note_every_way_in_and_out() -> None:
    e = Entities()
    e["a"], e["b"] = 1, 2
    e.touched.clear()
    assert e.pop("a") == 1 and e.pop("a", None) is None and e.touched == {"a": True}
    e["a"] = 3  # it comes back, at the end
    assert e.touched["a"] is True and sorted(e, key=e.place.__getitem__) == ["b", "a"] == list(e)
    for change in (lambda: e.update({"c": 1}), lambda: e.setdefault("c", 1), e.clear, e.popitem):
        with pytest.raises(TypeError):
            change()
    assert json.dumps(e) == '{"b": 2, "a": 3}'

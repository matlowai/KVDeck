"""What was cut out of a note is not in the graph or the state that an agent gets."""
from __future__ import annotations

import json
import urllib.request

from kvlink.studio.kernel import CallerView, StudioKernel
from test_cut_from_editor import web  # noqa: F401
from test_cuts import FILE as OTHER, SECRET as WORD, k, no_graphics_card  # noqa: F401


FILE, SECRET = OTHER.replace("hunter", "zebra"), WORD.replace("hunter", "zebra")  # the file of the fixture holds the other word


def test_a_cut_in_a_note(k: StudioKernel) -> None:
    k.graph.upsert_entity({"id": "note_1", "kind": "note", "title": "My note", "content": FILE})
    b = k.mount_entity("note_1")["brick"]
    agent = CallerView(principal="agent", view_id="x")
    assert SECRET in json.dumps(k.get_visible_graph(view=agent))
    at = b["content"].index(SECRET)
    assert k.excise_brick_range("note_1", at, at + len(SECRET), expected_revision=b["rev"])["ok"]
    for got in (k.get_visible_graph(view=agent), k.get_state(view=agent)):
        text = json.dumps(got, default=str)
        assert "zebra" not in text and "last line of the block" in text
    assert k.get_visible_graph(actor="human")["entities"]["note_1"]["content"] == FILE, "the person sees the note as it is"
    k.graph.upsert_entity({"id": "note_1", "kind": "note", "title": "My note", "content": "\n".join(reversed(FILE.split("\n")))})
    assert "zebra" not in json.dumps(k.get_visible_graph(view=agent))


def test_over_http(web) -> None:  # noqa: F811
    k = web.k
    (k.workspace_root / "a.md").write_text(OTHER, encoding="utf-8")
    k.graph.upsert_entity({"id": "note_1", "kind": "note", "title": "My note", "content": FILE})
    for b, word in ((k.mount_entity("note_1")["brick"], SECRET), (k.mount_file("a.md")["brick"], WORD)):
        at = b["content"].index(word)
        assert k.excise_brick_range(b["id"], at, at + len(word), expected_revision=b["rev"])["ok"]
    for path in ("graph", "state"):
        with urllib.request.urlopen(f"{web.url}/api/studio/{path}", timeout=20) as r:  # without a token, so as an agent
            text = r.read().decode()
        assert "zebra" not in text and "hunter" not in text and "last line of the block" in text

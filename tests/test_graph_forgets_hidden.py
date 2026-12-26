"""The graph file lay in the project until December 26, 2026, and in many it still does. It says nothing of the text of hidden files, and marks of others tell nothing without a key."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from kvlink.studio.graph import StudioGraph
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from test_hidden_from_models import TextOnly

SECRET, OPEN = "# ZANZIBAR heading\n\nText of it, long enough to be marked by the graph.\n", "# Open heading\n\nA text for everybody, and it is long enough.\n"


@pytest.fixture
def start(tmp_path: Path) -> Any:
    (tmp_path / "w/vault").mkdir(parents=True)
    (tmp_path / "w/vault/plan.md").write_text(SECRET)
    (tmp_path / "w/open.md").write_text(OPEN)

    def start(state: str = "s") -> StudioKernel:
        st = tmp_path / state
        st.mkdir(exist_ok=True)
        return StudioKernel(tmp_path / "w", adapter=TextOnly(), state_dir=st, guardrails=GuardrailsEngine(tmp_path / "w", audit_path=st / "a.jsonl", floor_path=st / "none"))
    return start


def index(k: StudioKernel) -> None:
    for name in ("vault/plan.md", "open.md"):
        k.index_file(name, (k.workspace_root / name).read_text())


def plain(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def hide(k: StudioKernel, **rules: Any) -> None:
    k.update_guardrails_policy({**k.guardrails.get_policy(), **rules}, headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")


@pytest.mark.parametrize("rules", [{"locked_paths": ["vault/plan.md"]}, {"rules": [{"pattern": "vault/**", "mode": "deny"}]}])
def test_a_file_that_is_hidden_leaves_the_graph_file(start: Any, rules: dict[str, Any]) -> None:
    k = start()
    index(k)
    raw = k.graph.graph_path.read_text()
    assert "ZANZIBAR" in raw and plain(SECRET) not in raw and plain(OPEN) not in raw
    hide(k, **rules)
    raw = k.graph.graph_path.read_text()
    assert plain(SECRET) not in raw
    ent = next(e for e in json.loads(raw)["entities"].values() if e["uri"] == "file://vault/plan.md")
    assert "ZANZIBAR" not in raw and set(ent["meta"]) == {"path", "ext"} and "mark" not in ent["seen"] and "Open heading" in raw
    index(k)  # the person opens it
    assert "ZANZIBAR" not in k.graph.graph_path.read_text()
    hide(k, locked_paths=[], rules=[])
    index(k)
    assert "ZANZIBAR" in k.graph.graph_path.read_text()


def test_an_old_file_is_changed_without_reading_the_texts(start: Any, monkeypatch: Any) -> None:
    k = start()
    index(k)
    path = k.graph.graph_path
    k.close()
    old = json.loads(path.read_text())
    for e in old["entities"].values():
        if e["uri"].startswith("file://") and "seen" in e:
            e["seen"].pop("kept")
            e["seen"]["mark"] = plain(SECRET if "plan" in e["uri"] else OPEN)
    path.write_text(json.dumps(old))
    (k.workspace_root / ".kvstudio").mkdir()
    (k.workspace_root / ".kvstudio/guardrails.json").write_text(json.dumps({"locked_paths": ["vault/plan.md"]}))
    monkeypatch.setattr(StudioKernel, "_index_file", lambda *a, **k: pytest.fail("read again"))
    k = start()
    raw = path.read_text()
    assert "ZANZIBAR" not in raw and plain(SECRET) not in raw and plain(OPEN) not in raw
    assert next(e for e in k.graph.entities.values() if e.uri == "file://open.md").seen["mark"] == plain(OPEN)
    (k.workspace_root / "open.md").rename(k.workspace_root / "other.md")
    k.close()
    k = start()  # and the file is known again by it
    k.list_files(actor="human")
    assert any(e.uri == "file://other.md" and e.also == ["open.md"] for e in k.graph.entities.values())
    k.close()


def test_a_hidden_file_that_is_renamed_keeps_its_links(start: Any) -> None:
    k = start()
    index(k)
    at = {e.uri: e.id for e in k.graph.entities.values()}
    k.graph.add_edge(at["file://open.md"], at["file://vault/plan.md"], "contains")
    hide(k, locked_paths=["vault/plan.md"])
    k.close()
    for _ in range(2):
        k = start()
        k.list_files(actor="human")
        k.close()
    (k.workspace_root / "vault/plan.md").rename(k.workspace_root / "boat.md")
    k = start()
    k.list_files(actor="human")
    boat = next(e for e in k.graph.entities.values() if e.uri == "file://boat.md")
    assert boat.id == at["file://vault/plan.md"] and boat.also == ["vault/plan.md"]
    assert [(e.from_id, e.to_id) for e in k.graph.edges] == [(at["file://open.md"], boat.id)]
    raw = k.graph.graph_path.read_text()
    assert k.guardrails.is_locked_path("boat.md") and "ZANZIBAR" not in raw and plain(SECRET) not in raw
    k.close()


def test_another_computer_and_a_graph_without_a_key(start: Any) -> None:
    k = start()
    index(k)
    k.close()
    (k.workspace_root / ".kvstudio").mkdir()
    shutil.copy(k.graph.graph_path, k.workspace_root / ".kvstudio/graph.json")  # as an earlier version left it, and Git took it along
    there = start("another")
    seen = next(e for e in there.graph.entities.values() if e.uri == "file://open.md").seen
    assert "mark" not in seen and seen["size"]
    alone = StudioGraph(there.workspace_root)
    alone.ensure_file_entity("open.md", OPEN)
    assert plain(OPEN) not in alone.graph_path.read_text()

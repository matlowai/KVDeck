"""Studio lists, finds and loads source files of all usual languages, and still no key stores, state files or build junk."""
from __future__ import annotations

import pytest

from kvlink.text_files import TEXT_ENDINGS, TEXT_NAMES
from test_hidden_from_models import k, rule  # noqa: F401  (k is the fixture)

SOURCES = {
    "srv/room.go": "package srv\n\nfunc OpenDoor(key string) bool {\n\treturn key != \"\"\n}\n",
    "app/Main.java": "class Main {\n    void openWindow() {}\n}\n",
    "native/grid.cc": "int fillCells(int v) { return v; }\n",
    "lib/pump.rb": "def start_pump\n  1\nend\n",
    "app/Lamp.kt": "fun lightLamp() = 1\n",
    "web/tool.cjs": "module.exports.makeTool = () => 1\n",
    "docs/guide.rst": "Guide\n=====\n",
    "go.mod": "module example.org/srv\n",
}
NOT_LISTED = (
    "prod.tfvars", "infra.tfstate", "db.conf", "app.ini", "app.properties", ".netrc", "id_rsa", "store.kdbx", "run.log", "a.lock",
    "target/x.timestamp", "target/x.d", "target/output", "data.csv", "app.js.map", ".gitignore",
)


@pytest.fixture
def p(k):
    for name, text in {**SOURCES, **dict.fromkeys(NOT_LISTED, "start_pump password=1\n")}.items():
        f = k.workspace_root / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
    return k


def test_the_list_shows_sources_and_no_junk(p) -> None:
    for who in ("human", "agent"):
        seen = {f["path"] for f in p.list_files(actor=who)}
        assert set(SOURCES) <= seen and not set(NOT_LISTED) & seen


@pytest.mark.parametrize("q, first", [
    ("OpenDoor", "srv/room.go"), ("openWindow", "app/Main.java"), ("fillCells", "native/grid.cc"), ("start_pump", "lib/pump.rb"),
    ("lightLamp", "app/Lamp.kt"), ("what does web/tool.cjs do", "web/tool.cjs"), ("what is in Lamp.kt", "app/Lamp.kt"),
])
def test_the_search_finds_them(p, q: str, first: str) -> None:
    hits = [h["path"] for h in p.mem_search_query(q, view=p.model_view())["hits"]]
    assert hits[0] == first and not set(NOT_LISTED) & set(hits)


def test_they_can_be_loaded_and_the_rules_hold_for_them(p) -> None:
    p.mount_file("srv/room.go", tier="T1", actor="human")
    assert "OpenDoor" in str(p.compose_chat_context("What does OpenDoor do?"))
    rule(p, rules=[*p.guardrails.get_policy()["rules"], {"pattern": "app/**", "mode": "deny"}])
    assert not [f for f in p.list_files(actor="agent") if f["path"].startswith("app/")]
    assert "app/Main.java" not in [h["path"] for h in p.mem_search_query("openWindow", view=p.model_view())["hits"]]


def test_the_list_itself() -> None:
    assert all(e == e.lower() and e.startswith(".") and len(e) > 1 for e in TEXT_ENDINGS) and not any("." in n for n in TEXT_NAMES - {"go.mod"})
    assert not TEXT_ENDINGS & {".env", ".pem", ".key", ".tfvars", ".tfstate", ".conf", ".ini", ".cfg", ".properties", ".log", ".lock", ".d", ".map"}

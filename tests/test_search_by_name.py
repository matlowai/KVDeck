"""mem.search: what a question names (a path, Class.part, a definition, a user) stands before what only shares words with it."""
from __future__ import annotations

import pytest

from test_hidden_from_models import HIDE, k  # noqa: F401  (k is the fixture)

FILES = {
    "app/core.py": "class Engine:\n    def start(self, speed=3):\n        return speed\n\n    def stop(self):\n        return None\n",
    "app/other.py": "class Motor:\n    def start(self):\n        return 'engine start start start engine'\n",
    "app/user.py": "from app.core import Engine\n\ndef run_all():\n    return Engine().start(speed=4)\n",
    "app/talk.py": "# engine start stop speed: which function, which file, start of the engine\n" * 20 + "x = 1\n",
    "app/tool.py": "def make_plan(parts):\n    return parts\n",
    "app/late.py": "import app.tool\n\ndef evening():\n    return app.tool.make_plan([])\n",
    "web/panel.ts": "export function openPanel(id: string) {\n  return id\n}\n",
}


@pytest.fixture
def p(k):
    for name, text in FILES.items():
        f = k.workspace_root / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
    return k


def found(kernel, q: str) -> list[str]:
    return [h["path"] for h in kernel.mem_search_query(q, view=kernel.model_view())["hits"]]


@pytest.mark.parametrize("q, first", [
    ("What does `Engine.start` return?", "app/core.py"),
    ("default speed of Motor.start in the engine file", "app/other.py"),
    ("Which file defines the function `make_plan`?", "app/tool.py"),
    ("what is wrong in app/late.py with the engine start", "app/late.py"),
    ("openPanel", "web/panel.ts"),
])
def test_named_things_come_first(p, q: str, first: str) -> None:
    assert found(p, q)[0] == first


def test_users_come_right_after_the_definition(p) -> None:
    hits = p.mem_search_query("Which functions call `make_plan`?", view=p.model_view())["hits"]
    assert [h["path"] for h in hits[:2]] == ["app/tool.py", "app/late.py"] and "make_plan([])" in hits[1]["snippet"]


def test_plain_words_are_ranked_as_before(p) -> None:
    assert all("named" not in h["rrf_breakdown"] for h in p.mem_search_query("how does the engine start", view=p.model_view())["hits"])


@pytest.mark.parametrize("how", HIDE)
def test_a_hidden_file_is_not_found_by_its_names_and_not_counted(p, how: str) -> None:
    f = p.workspace_root / "src/x.md"
    f.write_text(f.read_text() + "\nuses make_plan and Engine.start\n")
    HIDE[how](p)
    f.write_text(f.read_text() + ("" if how != "tag" else "\nuses make_plan and Engine.start\n"))
    q = "`make_plan` in src/x.md, `Engine.start`"
    before = p.mem_search_query(q, view=p.model_view())["hits"]
    assert before and "src/x.md" not in [h["path"] for h in before]
    f.unlink()
    after = p.mem_search_query(q, view=p.model_view())["hits"]
    assert [(h["path"], h["rrf_breakdown"].get("named")) for h in before] == [(h["path"], h["rrf_breakdown"].get("named")) for h in after]

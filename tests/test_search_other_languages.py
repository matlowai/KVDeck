"""mem.search finds where a name is defined in Rust, TypeScript and C++ too, also constants and methods."""
from __future__ import annotations

import time

import pytest

from kvlink.studio import code_names
from test_hidden_from_models import HIDE, k  # noqa: F401  (k is the fixture)

FILES = {
    "sim/clock.rs": "use std::fmt;\n\npub(crate) const SECONDS_PER_YEAR: f64 = 31_557_600.0;\n\npub struct Clock;\n\nimpl fmt::Debug for Clock {\n    fn tick_once(&self) -> u8 {\n        1\n    }\n}\n",
    "sim/other.rs": "pub struct Watch;\n\nimpl Watch {\n    pub fn tick_once(&self) -> u8 {\n        2\n    }\n}\n",
    "web/store.ts": "export const PAGE_LIMIT = 50;\n\nexport class Store {\n  private async loadPage(\n    id: string,\n    page = 1,\n  ): Promise<void> {\n    await this.get(id);\n  }\n}\n",
    "native/grid.cpp": "#include \"grid.h\"\n\nstatic constexpr int kCellCount = 64;\n\nvoid Grid::fillCells(int value)\n{\n    (void)value;\n}\n",
    "native/grid.h": "class Grid {\npublic:\n    void fillCells(int value);\n};\n",
    "talk/uses.md": "SECONDS_PER_YEAR tick_once PAGE_LIMIT loadPage kCellCount fillCells\n" * 12,
}


@pytest.fixture
def p(k):
    for name, text in FILES.items():
        f = k.workspace_root / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
    return k


def hits(kernel, q: str) -> list[dict]:
    return kernel.mem_search_query(q, view=kernel.model_view())["hits"]


@pytest.mark.parametrize("q, first, shown", [
    ("SECONDS_PER_YEAR", "sim/clock.rs", "31_557_600"),
    ("Watch::tick_once", "sim/other.rs", "tick_once"),
    ("Which file defines `Clock::tick_once`?", "sim/clock.rs", "tick_once"),
    ("PAGE_LIMIT", "web/store.ts", "50"),
    ("parameters of `Store.loadPage`", "web/store.ts", "loadPage"),
    ("kCellCount", "native/grid.cpp", "64"),
    ("`Grid::fillCells`", "native/grid.cpp", "fillCells"),
])
def test_the_definition_comes_first(p, q: str, first: str, shown: str) -> None:
    top = hits(p, q)[0]
    assert top["path"] == first and shown in top["snippet"]


def test_a_call_is_not_a_definition() -> None:
    for path, text in (("a.rs", "    tick_once();\n"), ("a.ts", "    loadPage(1);\n  if (loadPage(1)) {\n"), ("a.cpp", "    return fillCells(1);\n    fillCells(2);\n")):
        for name in ("tick_once", "loadPage", "fillCells"):
            assert code_names.first_definition(path, text, name) is None, (path, name)


@pytest.mark.parametrize("how", HIDE)
def test_a_hidden_definition_is_not_given_away(p, how: str) -> None:
    f = p.workspace_root / "src/x.md"
    f.write_text(f.read_text() + "\nSECONDS_PER_YEAR\n")
    HIDE[how](p)
    assert "src/x.md" not in [h["path"] for h in hits(p, "SECONDS_PER_YEAR")]


def test_long_and_strange_lines_cost_no_time() -> None:
    for path in ("a.rs", "a.ts", "a.cpp"):
        for text in ("a " * 150_000 + "Name", "Name(" * 40_000, "  Name(\n" + "x,\n" * 60_000, "template <" * 20_000 + "Name", "((((" * 40_000 + "Name(" + "(" * 40_000):
            start = time.perf_counter()
            list(code_names.definitions(path, text, "Name"))
            assert time.perf_counter() - start < 1.5, (path, text[:12])

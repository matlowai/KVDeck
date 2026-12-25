"""F12, Ctrl+click and Ctrl+Shift+O in the editor: where a name begins and what begins in a file. CPU only."""
from __future__ import annotations

import http.client
import json

import pytest

from kvlink.studio import definitions
from kvlink.studio.kernel import CallerView
from test_chat_and_marks_beside_the_code import node
from test_cut_from_editor import web  # noqa: F401
from test_undo_of_a_run import kernel  # noqa: F401

PERSON = CallerView(principal="human", view_id="human")
FILES = {
    "src/core/boost.js": "export class Boost {\n  static get power() {\n    return 2;\n  }\n}\n",
    "src/core/sacrifice.js": "export class Sacrifice {\n  static get canBuy() {\n    return true;\n  }\n}\n",
    "src/core/other.js": "export class Other {\n  static get canBuy() {\n    return false;\n  }\n}\nexport function lonely(a) {\n  return a;\n}\n",
    "src/ui/Row.vue": "<script>\nexport default {\n  methods: {\n    press() {\n    }\n  }\n};\n</script>\n",
    "src/ui/Tab.vue": '<script>\nimport { Boost } from "../core/boost";\nimport Row from "./Row";\nimport { Sacrifice } from "../core/sacrifice";\nexport default { data: () => Boost.power + lonely(1) };\n</script>\n<template><Row /></template>\n',
    "tests/boost.test.js": "class Boost {\n}\n",
    "src/lib.rs": "mod grid;\nuse grid::Grid;\nfn main() { let g = Grid::new(); }\n",
    "src/grid.rs": "pub struct Grid {\n}\nimpl Grid {\n    pub fn new() -> Self {\n        Grid {}\n    }\n}\n",
}


@pytest.fixture
def places(kernel):  # noqa: F811
    for name, text in FILES.items():
        (kernel.workspace_root / name).parent.mkdir(parents=True, exist_ok=True)
        (kernel.workspace_root / name).write_text(text)
    return lambda name, path, line=1, **more: [(p["path"], p["line"]) for p in definitions.defined(kernel, PERSON, name, path, line, **more)]


def test_what_the_file_uses_comes_first(places) -> None:
    assert places("Boost", "src/ui/Tab.vue", 5) == [("src/core/boost.js", 1)]  # and not the class of the same name in a test
    assert places("Row", "src/ui/Tab.vue", 7) == [("src/ui/Row.vue", 1)]  # a component is named by its file
    assert places("Grid", "src/lib.rs", 3)[0] == ("src/grid.rs", 1)


def test_what_stands_before_the_point_decides(places) -> None:
    assert places("canBuy", "src/ui/Tab.vue", owner="Sacrifice") == [("src/core/sacrifice.js", 2)]
    assert places("canBuy", "src/ui/Tab.vue") == [("src/core/sacrifice.js", 2)]  # linked
    assert places("canBuy", "src/core/boost.js") == [("src/core/other.js", 2), ("src/core/sacrifice.js", 2)]


def test_no_link_and_no_place(places) -> None:
    assert places("lonely", "src/ui/Tab.vue", 5) == [("src/core/other.js", 6)]
    assert places("nowhere", "src/ui/Tab.vue") == []


def test_in_the_same_file_the_last_one_above_as_it_stands_in_the_editor(places) -> None:
    text = "function a() {\n  const x = {\n  };\n}\nfunction b() {\n  const x = {\n  };\n  x;\n}\n"
    assert places("x", "src/new.js", 8, text=text)[0] == ("src/new.js", 6)
    assert places("x", "src/new.js", 3, text=text)[0] == ("src/new.js", 2)


def test_what_begins_in_a_file() -> None:
    assert [(p["name"], p["line"]) for p in definitions.outline("a.js", FILES["src/core/other.js"])] == [("Other", 1), ("canBuy", 2), ("lonely", 6)]
    assert [p["name"] for p in definitions.outline("a.md", "# One\ntext\n## Two\n")] == ["One", "Two"]


def test_only_the_page_of_the_person_may_ask(web) -> None:  # noqa: F811
    def ask(**head):
        c = http.client.HTTPConnection("127.0.0.1", int(web.url.rpartition(":")[2]), timeout=120)
        c.request("POST", "/api/studio/files/defined", json.dumps({"path": "a.js", "text": "function f() {\n}\n"}), {"Content-Type": "application/json", "Origin": web.url, **head})
        r = c.getresponse()
        return r.status, json.loads(r.read())

    code, said = ask(**{"X-Studio-Human-Token": web.token})
    assert code == 200 and said["places"] == [{"name": "f", "line": 1}]
    assert ask()[0] == 403


def test_the_name_at_the_cursor() -> None:
    got = node("""
      const { nameAt } = await import("./studio_v2/modules/code_box.js");
      out.all = [["  if (Boost.power > 2)", 13], ["a?.b$c", 4], ["<my-button @click>", 5], ["x = a-b > c", 6], ["  ( )", 3]].map(([line, at]) => nameAt(line, at));""")
    assert got["all"] == [{"name": "power", "owner": "Boost"}, {"name": "b$c", "owner": "a"}, {"name": "my-button", "owner": ""}, {"name": "b", "owner": ""}, None]

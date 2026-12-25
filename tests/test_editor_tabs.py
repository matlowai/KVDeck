"""The tabs above the editor: which file has one, what closes, what is asked, what is remembered. And the editor when a file is closed. CPU only."""
from __future__ import annotations

import pytest

from test_cut_from_editor import web  # noqa: F401
from test_file_tree import node
from test_unsaved_text import FILES, runner

START = """
  const { createEditorTabs } = await import("./studio_v2/modules/editor_tabs.js");
  const said = [], left = []; let may = true;
  const make = () => { const t = createEditorTabs({ host: () => el("tabs"), store, leave: async (p) => { left.push(p); return may; },
    show: (what) => { said.push(what); if (what.path) t.file(what.path); if (what.view) t.view(what.view, what.view); } }); return t; };
  const see = () => [...el("tabs").innerHTML.matchAll(/class="ws-tab code-tab([^"]*)"[^>]*data-tab="([^"]+)"/g)].map((m) => m[2] + (m[1].includes("passing") ? " ~" : "") + (m[1].includes("unsaved") ? " *" : "") + (m[1].includes("active") ? " <" : ""));
  const tabs = make(); tabs.wire(); tabs.recall("/p");
"""


def test_a_look_takes_over_the_last_look() -> None:
    out = node(START + """
      tabs.file("a.js"); tabs.file("b.js"); out.look = see(); tabs.keep("b.js"); tabs.file("c.js"); out.two = see();
      tabs.unsaved(["c.js"]); tabs.file("d.js"); out.typed = see(); tabs.keep("e.js"); tabs.file("e.js"); out.early = see(); tabs.file("b.js"); out.again = see();""")
    assert out["look"] == ["b.js ~ <"] and out["two"] == ["b.js", "c.js ~ <"] and out["typed"] == ["b.js", "c.js *", "d.js ~ <"]
    assert out["early"] == ["b.js", "c.js *", "d.js ~", "e.js <"] and out["again"] == ["b.js <", "c.js *", "d.js ~", "e.js"]


def test_closing_goes_back_to_the_last_one_and_asks_for_unsaved_text() -> None:
    out = node(START + """
      for (const p of ["a.js", "b.js", "c.js"]) { tabs.file(p); tabs.keep(p); } tabs.file("a.js"); tabs.view("preview", "Preview"); out.all = see();
      await tabs.close("/view/preview"); out.back = see(); tabs.unsaved(["a.js"]); may = false; out.no = await tabs.close("a.js"); out.stays = see();
      may = true; await tabs.close("a.js"); out.gone = see(); await tabs.close("b.js"); out.quiet = said.length; await tabs.close("c.js"); out.last = [see(), said.at(-1)]; out.asked = left;""")
    assert out["all"] == ["a.js", "/view/preview <", "b.js", "c.js"] and out["back"] == ["a.js <", "b.js", "c.js"]
    assert out["no"] is False and out["stays"] == ["a.js * <", "b.js", "c.js"] and out["gone"] == ["b.js", "c.js <"]
    assert out["last"] == [[], {}] and out["asked"] == ["a.js", "a.js"]


def test_a_new_name_equal_names_and_a_reload() -> None:
    out = node(START + """
      tabs.file("x/index.js"); tabs.keep("x/index.js"); tabs.file("y/index.js"); out.from = [...el("tabs").innerHTML.matchAll(/code-tab-from">([^<]*)/g)].map((m) => m[1]);
      tabs.file("y/new.js", "y/index.js"); out.named = see(); tabs.view("arena", "Arena");
      const later = make(); out.last = later.recall("/p"); out.kept = see(); out.other = [later.recall("/q"), see()];""")
    assert out["from"] == ["x", "y"] and out["named"] == ["x/index.js", "y/new.js ~ <"]
    assert out["last"] == "y/new.js" and out["kept"] == ["x/index.js", "y/new.js ~"] and out["other"] == ["", []]


@pytest.fixture
def page(web):  # noqa: F811
    return runner(web, "code_ide")


def test_the_editor_closes_saves_and_drops(page) -> None:
    out = page("""
      type("mine"); emitLocal("close_file", {}); out.dropped = [text.value, marked(), disk()]; await open("a.md"); out.fresh = [text.value, line()];
      type("mine 2"); await open("b.md"); out.saved = await new Promise((done) => emitLocal("save_file", { path: "a.md", done })); out.disk = [disk(), marked()];
      type("mine 3"); fs.writeFileSync(`${WS}/a.md`, "theirs"); out.no = await new Promise((done) => emitLocal("save_file", { path: "a.md", done })); out.both = [disk(), text.value];""")
    assert out["dropped"] == ["", [], FILES["a.md"]] and out["fresh"] == [FILES["a.md"], None]
    assert out["saved"] is True and out["disk"] == ["mine 2", []] and out["no"] is False and out["both"] == ["theirs", "mine 3"]


def test_a_text_that_somebody_else_wrote_is_shown_unless_something_is_typed(page) -> None:
    out = page("""
      fs.writeFileSync(`${WS}/a.md`, "theirs"); emitLocal("files_changed", {}); await until(() => text.value === "theirs"); out.shown = [text.value, at(2).textContent];
      type("mine"); fs.writeFileSync(`${WS}/a.md`, "again theirs"); emitLocal("files_changed", {}); await rest(300); out.mine = [text.value, disk()];""")
    assert out["shown"] == ["theirs", "a.md was changed outside this editor. This is the new text"] and out["mine"] == ["mine", "again theirs"]

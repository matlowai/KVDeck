"""New, rename, move, delete in the tree, and replace in the search, as the page does them: what is asked, what is sent, what goes along. CPU only."""
from __future__ import annotations

import pytest

from test_cut_from_editor import web  # noqa: F401
from test_file_tree import node
from test_unsaved_text import runner

# The questions and the lines at the edge of the page are answered and noted here; all else is the real page.
HAND = r"""
  const { register } = await import("node:module");
  globalThis.ASKED = []; globalThis.TOLD = []; globalThis.ANSWER = {};
  register("data:text/javascript," + encodeURIComponent(`
    const stub = (text) => "data:text/javascript," + encodeURIComponent(text);
    export const resolve = (name, ctx, next) => {
      if (name === "./ask.js") return { url: stub("export const ask = async (text, buttons) => { ASKED.push([text, ...buttons.map((b) => b[0])]); return ANSWER.yes ? buttons[0][1] : null; }; export const askName = async (q) => { ASKED.push([q.text, q.value.slice(0, q.from), q.value.slice(q.from, q.to)]); for (const name of ANSWER.names.splice(0)) { try { await q.run(name); return; } catch (err) { ASKED.push(err.message); } } };"), shortCircuit: true };
      if (name === "./utils.js" && ctx.parentURL.endsWith("files_by_hand.js")) return { url: stub("export const showToast = (text, bad, more) => TOLD.push([text, Boolean(bad), more]);"), shortCircuit: true };
      return next(name, ctx);
    };`));
  const { createFilesByHand, nameNow, marked } = await import("./studio_v2/modules/files_by_hand.js");
  const sent = [], did = []; let unsaved = [], say = {};
  globalThis.fetch = async (url, init = {}) => { const what = String(url).split("/").pop(); sent.push([what, JSON.parse(init.body || "null")]); did.push(what);
    const body = typeof say[what] === "function" ? say[what](sent.at(-1)[1]) : say[what]; const ok = !body.error; return { ok, status: ok ? 200 : 409, headers: { get: () => "application/json" }, json: async () => body, text: async () => JSON.stringify(body) }; };
  const hand = createFilesByHand({ changed: async () => did.push("changed"), settled: async () => did.push("settled"), renamed: (n) => did.push(n), gone: (p, back) => did.push(["gone", p, Boolean(back)]), reveal: (p, { open }) => did.push(["reveal", p, Boolean(open)]), unsaved: () => unsaved });
"""


def test_the_marked_part_and_the_names_below_a_folder() -> None:
    out = node(HAND + """
      const part = (p, f) => p.slice(...marked(p, f));
      out.marked = [part("a/b.test.js"), part("a/.env"), part("Makefile"), part("a/v1.2", true)];
      out.now = ["src", "src/a", "srcs/a", "a"].map(nameNow("src", "lib"));""")
    assert out["marked"] == ["b.test", ".env", "Makefile", "v1.2"] and out["now"] == ["lib", "lib/a", "srcs/a", "a"]


def test_rename_waits_for_the_save_and_takes_the_tab_along() -> None:
    out = node(HAND + """
      say.rename = ({ to }) => (to === "src/there.js" ? { error: "There is something called src/there.js already." } : { ok: true, path: to, undo: "u1", text: "Renamed." }); say.undo = { ok: true, label: "Renamed" };
      ANSWER.names = ["src/there.js", "src/new.js"]; await hand.rename({ path: "src/old.js", kind: "file" });
      out.asked = ASKED.slice(); out.sent = sent.slice(); out.did = did.slice(); out.told = TOLD.map(([t, bad, more]) => [t, bad, more?.button]);
      did.length = 0; await TOLD[0][2].run(); out.back = [did.slice(), sent.at(-1)[1], TOLD.at(-1)[0]]; await TOLD[0][2].run(); out.once = sent.length;
      unsaved = ["x/y.js"]; ANSWER.names = ["x"]; await hand.rename({ path: "src/old.js", kind: "file" }); out.over = [ASKED.at(-1), sent.length];""")
    assert out["asked"] == [["Rename or move old.js", "src/", "old"], "There is something called src/there.js already."]
    assert out["sent"][-1] == ["rename", {"path": "src/old.js", "to": "src/new.js"}]
    assert out["did"] == ["settled", "rename", "settled", "rename", [{"from": "src/old.js", "to": "src/new.js"}], "changed", ["reveal", "src/new.js", False]]
    assert out["told"] == [["Renamed.", False, "Undo"]]
    assert out["back"] == [["settled", "undo", "changed"], {"event_id": "u1"}, "Taken back: Renamed"] and out["once"] == 3
    assert out["over"] == ["An open tab still has text for x that is not saved. Save it or close the tab first.", 3]


def test_delete_asks_with_the_words_of_the_server_and_names_unsaved_text() -> None:
    out = node(HAND + """
      say.delete = ({ path, look, for_good }) => (look ? { text: `Delete ${path}?`, for_good: path === "big" } : { ok: true, path, undo: for_good ? "" : "u2", text: "Deleted." });
      await hand.remove({ path: "a.js" }); out.no = sent.map((s) => s[1]);
      ANSWER.yes = true; unsaved = ["src/a.js", "srcs/b.js"]; await hand.remove({ path: "src" }); await hand.remove({ path: "big" });
      out.asked = ASKED; out.sent = sent.slice(1).map((s) => s[1]); out.gone = did.filter((d) => d[0] === "gone"); out.told = TOLD.map((t) => [t[0], t[2]?.button]);
      say.undo = { ok: true, label: "Deleted src" }; did.length = 0; await hand.back(); out.back = did; await hand.back(); out.empty = [sent.length, TOLD.at(-1)[0]];""")
    assert out["no"] == [{"path": "a.js", "look": True}]
    assert out["asked"] == [["Delete a.js?", "Delete", "Cancel"], ["Delete src? The text in a.js that is not saved stays open in its tab.", "Delete", "Cancel"], ["Delete big?", "Delete for good", "Cancel"]]
    assert out["sent"][1:] == [{"path": "src", "for_good": False}, {"path": "big", "look": True}, {"path": "big", "for_good": True}] or out["sent"] == [
        {"path": "src", "look": True}, {"path": "src", "for_good": False}, {"path": "big", "look": True}, {"path": "big", "for_good": True}]
    assert out["gone"] == [["gone", "src", False], ["gone", "big", False]] and out["told"] == [["Deleted.", "Undo"], ["Deleted.", None]]
    assert out["back"] == ["settled", "undo", ["gone", "src", True], "changed"] and out["empty"][1] == "Nothing was done here that could be taken back."


def test_what_stays_of_a_deletion_keeps_its_tabs() -> None:
    out = node(HAND + """
      say.delete = ({ path, look }) => (look ? { text: "?", for_good: true } : { ok: true, path, undo: null, text: "Only a part of a was deleted.", stays: true });
      ANSWER.yes = true; await hand.remove({ path: "a" }); out.did = did; out.told = TOLD.map((t) => t[0]);""")
    assert not any(d[0] == "gone" for d in out["did"]) and out["told"] == ["Only a part of a was deleted."]


def test_two_unsaved_texts_for_one_name() -> None:
    """The file of one is gone, and somewhere else another file gets its name. Told twice, the second time changes nothing."""
    from test_editor_tabs import START
    out = node(HAND + START + """
      const { nameForBoth } = await import("./studio_v2/modules/files_by_hand.js"); const now = nameNow("a.md", "b.md");
      const one = nameForBoth(now, ["a.md", "b.md", "c.md"], ["b (2).md"]); out.names = ["a.md", "b.md", "c.md"].map(one.now); out.free = [...one.free];
      out.again = ["b.md", "b (3).md"].map(nameForBoth(now, ["b.md", "b (3).md"], []).now); out.alone = nameForBoth(now, ["b.md"], []).now("b.md");
      for (const p of ["a.md", "b.md"]) { tabs.file(p); tabs.keep(p); } tabs.renamed(one.now); tabs.unsaved(["b.md", "b (3).md"]); out.tabs = see();""")
    assert out["names"] == ["b.md", "b (3).md", "c.md"] and out["free"] == [["b.md", "b (3).md"]] and out["again"] == ["b.md", "b (3).md"] and out["alone"] == "b.md"
    assert out["tabs"] == ["b.md *", "b (3).md * <"]


def test_a_row_is_dragged_into_a_folder() -> None:
    out = node(HAND + """
      say.rename = ({ to }) => ({ ok: true, path: to, undo: "u", text: "" }); ANSWER.yes = true;
      const row = { path: "a/b", kind: "folder" };
      for (const to of ["a", "a/b", "a/b/c", "", "x"]) await hand.move(row, to);
      out.sent = sent.map((s) => s[1].to); out.asked = ASKED.map((a) => a[0]);""")
    assert out["sent"] == ["b", "x/b"] and out["asked"] == ["Move a/b into the project's own folder?", "Move a/b into x?"]


def test_keys_and_buttons_of_the_tree() -> None:
    out = node("""
      answer = { root: "/p", files: ["a/one.js", "two.js"].map((path) => ({ path })), empty: ["void", "a/none"] };
      const did = [], hand = Object.fromEntries(["make", "rename", "remove", "move", "back", "openMenu", "closeMenu"].map((n) => [n, (row, x) => did.push([n, row?.path ?? row, ...(n === "make" ? [x] : [])])]));
      El.prototype.getBoundingClientRect = () => ({ left: 0, bottom: 0 }); El.prototype.contains = () => true;
      const drawer = createWorkspaceFilesDrawer({ store, hand }); drawer.wire(); await drawer.sync(true);
      const press = (k, more = {}) => list.on.keydown({ key: k, preventDefault() {}, ...more });
      out.rows = names(); press("F2"); press("Delete"); press("Backspace", { metaKey: true }); press("F10", { shiftKey: true }); press("ContextMenu"); press("z", { ctrlKey: true }); press("Z", { ctrlKey: true, shiftKey: true }); press("Backspace");
      for (const id of ["btn-files-new", "btn-folders-new"]) { el(id).on.mousedown(); el(id).on.click(); }
      out.did = did; drawer.renamed((p) => (p === "a" ? "b" : p.replace(/^a\\//, "b/"))); answer = { root: "/p", files: [{ path: "b/one.js" }, { path: "two.js" }] }; await drawer.again(); out.after = names();""")
    assert out["rows"] == ["1 a", "2 none", "2 one.js", "1 void", "1 two.js"]
    assert out["did"] == [["rename", "a"], ["remove", "a"], ["remove", "a"], ["openMenu", "a"], ["openMenu", "a"], ["back", None], ["make", "a", False], ["make", "a", True]]
    assert out["after"] == ["1 b", "2 one.js", "1 two.js"]


def test_tabs_get_the_new_name_where_they_are() -> None:
    from test_editor_tabs import START
    out = node(START + """
      for (const p of ["src/a.js", "b.js", "lib/a.js"]) { tabs.file(p); tabs.keep(p); } tabs.file("src/a.js"); tabs.unsaved(["src/a.js"]);
      const quiet = said.length; tabs.renamed((p) => p.replace(/^src\\//, "lib/")); tabs.unsaved(["lib/a.js"]); out.see = see(); out.quiet = said.length === quiet; out.paths = tabs.paths();
      out.kept = make().recall("/p");""")
    assert out["see"] == ["lib/a.js * <", "b.js"] and out["quiet"] and out["paths"] == ["lib/a.js", "b.js"] and out["kept"] == "lib/a.js"


@pytest.fixture
def page(web):  # noqa: F811
    return runner(web, "code_ide")


def test_text_that_is_not_saved_goes_along_and_is_saved_under_the_new_name(page) -> None:
    """One file is open, the other one is not. The old names stay free: nothing writes them again."""
    out = page("""
      const by = async (what, body) => (await (await fetch(`/api/studio/files/by_hand/${what}`, { method: "POST", headers: { "Content-Type": "application/json", "X-Studio-Human-Token": TOKEN }, body: JSON.stringify(body) })).json());
      const rename = async (from, name) => { const wait = []; emitLocal("saves_settled", wait); await Promise.all(wait); const r = await by("rename", { path: from, to: name }); emitLocal("files_renamed", { to: (p) => (p === from ? name : p) }); await rest(); return r; };
      type("mine a"); await open("b.md"); type("mine b");
      out.ok = [(await rename("b.md", "n/b.md")).ok, (await rename("a.md", "n/a.md")).ok]; out.seen = [text.value, at(4).textContent, line(), marks.at(-1)];
      await save(); out.b = [disk("n/b.md"), disk("b.md")]; await open("n/a.md"); out.a = [text.value, line()]; await save(); out.saved = [disk("n/a.md"), disk("a.md"), marks.at(-1)];
      await rename("n/a.md", "z.md"); type("later"); await save(); out.clean = [disk("z.md"), disk("n/a.md")];""")
    assert out["clean"] == ["later", None]
    assert out["ok"] == [True, True] and out["seen"][0] == "mine b" and out["seen"][1].startswith("n/b.md") and out["seen"][2] is None and sorted(out["seen"][3]) == ["n/a.md", "n/b.md"]
    assert out["b"] == ["mine b", None] and out["a"][0] == "mine a" and out["saved"] == ["mine a", None, []]


def test_both_texts_stay_in_the_editor(page) -> None:
    out = page("""
      const { nameForBoth, nameNow } = await import(`file://${ROOT}/studio_v2/modules/files_by_hand.js`);
      type("mine a"); await open("b.md"); type("mine b"); fs.unlinkSync(`${WS}/b.md`); fs.renameSync(`${WS}/a.md`, `${WS}/b.md`);
      const { now } = nameForBoth(nameNow("a.md", "b.md"), ["a.md", "b.md"], []); emitLocal("files_renamed", { to: now }); await rest();
      out.b = [text.value, at(4).textContent, [...marks.at(-1)].sort()]; await open("b.md"); out.a = text.value; await save(); out.disk = disk("b.md"); await open("b (2).md"); out.still = text.value;""")
    assert out["b"][0] == out["still"] == "mine b" and out["b"][1].startswith("b (2).md") and out["b"][2] == ["b (2).md", "b.md"] and out["a"] == out["disk"] == "mine a"


SEARCH = HAND + """
  const { createSearchPane } = await import("./studio_v2/modules/search_pane.js");
  const files = [{ path: "a.js", mark: "m1", stays: "", hits: [[1, 1, 3, "foo", 0, "bar"], [2, 1, 3, "foo<b>", 0, "ba\\n"], [3, 1, 3, "foo", 0, "bar"]] }, { path: "b.js", mark: "m2", stays: "", hits: [[1, 1, 3, "foo", 0, "bar"]] }, { path: "link.js", mark: "m3", stays: "is a link", hits: [[1, 1, 3, "foo", 0, "bar"]] }];
  asked = ""; const post = globalThis.fetch; globalThis.fetch = async (url, init = {}) => { if (init.method === "POST") return post(url, init); asked = String(url); const body = structuredClone({ files, more: false }); return { ok: true, status: 200, headers: { get: () => "application/json" }, json: async () => body, text: async () => JSON.stringify(body) }; };
  const pane = createSearchPane({ onOpen() {}, unsaved: () => unsaved, hand: { tell: async (r) => did.push(r.text) } }); pane.wire(); const l = el("search-list"), go = el("btn-search-replace");
  el("search-switches").querySelector = () => null; el("search-switches").on.click({ target: { closest: (q) => (q === "[data-replace]" ? {} : null) } });
  el("search-query").value = "foo"; el("search-with").value = "bar"; await pane.run();
  const leave = (i) => l.on.click({ target: { closest: (q) => (q === "[data-leave]" ? {} : { id: `search-row-${i}` }) } });
"""


def test_replace_counts_what_it_will_do_and_sends_just_that() -> None:
    out = node(SEARCH + """
      out.asked = asked; out.html = l.html; out.all = go.textContent; leave(2); out.one = go.textContent; leave(4); out.file = go.textContent; leave(4); leave(6); out.link = go.textContent;
      unsaved = ["b.js"]; pane.draw(); out.typed = [go.textContent, l.html.includes("is not saved yet")]; unsaved = [];
      ANSWER.yes = true; say.replace = ({ look }) => (look ? { ok: true, text: "For .env Undo works only until KVDeck ends." } : { ok: true, undo: "u", text: "Replaced." }); pane.draw(); await go.on.click(); out.question = ASKED.at(-1)[0]; out.sent = sent.at(-1); out.told = did.at(-1);
      leave(0); leave(4); out.none = [go.textContent, go.disabled];""")
    assert "replace=1" in out["asked"] and "put=bar" in out["asked"]
    assert "<del>foo</del>&lt;b&gt;" in out["html"] and "<ins>ba⏎</ins>&lt;b&gt;" in out["html"] and "is a link" in out["html"]
    assert out["all"] == "Replace 4 in 2 files" and out["one"] == "Replace 3 in 2 files" and out["file"] == "Replace 2 in 1 file" and out["link"] == "Replace 3 in 2 files" and out["typed"] == ["Replace 2 in 1 file", True]
    assert out["question"] == "Replace 3 places in 2 files with “bar”? For .env Undo works only until KVDeck ends." and out["told"] == "Replaced."
    assert out["sent"] == ["replace", {"query": "foo", "put": "bar", "case": False, "word": False, "regex": False, "files": [
        {"path": "a.js", "mark": "m1", "hits": 3, "skip": [1]}, {"path": "b.js", "mark": "m2", "hits": 1, "skip": []}]}]
    assert out["none"] == ["Replace", True]


def test_places_that_were_left_out_of_another_text() -> None:
    """A place has a number, and in a changed file that is another place. So the whole file waits until the person looks again."""
    out = node(SEARCH + """
      leave(2); files[0].mark = "new"; await pane.run(true); out.waits = [go.textContent, l.html.includes("has changed, look again")]; files[0].mark = "m1"; await pane.run(true); out.back = go.textContent;
      files[0].mark = "new"; await pane.run(true); leave(0); out.again = go.textContent; el("search-query").value = "fo"; leave(2); await pane.run(); out.other = go.textContent;""")
    assert out["waits"] == ["Replace 1 in 1 file", True] and out["back"] == "Replace 3 in 2 files" and out["again"] == "Replace 4 in 2 files" and out["other"] == "Replace 4 in 2 files"


def test_replace_waits_for_the_answer_to_what_stands_in_the_fields() -> None:
    out = node(SEARCH + """
      ANSWER.yes = true; el("search-with").value = "baz"; const under = pane.run(); await go.on.click(); out.early = sent.length; await under;""")
    assert out["early"] == 0

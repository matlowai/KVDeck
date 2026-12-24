"""Text that was typed and not saved stays in the page when another file, another view or the other editor is opened.

Both editors run whole in node, with a pretended page and the real server. CPU only.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from test_cut_from_editor import web  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
FILES = {"a.md": "# Pier\n\nThe text of a.\n", "b.md": "# Boat\n\nThe text of b.\n", "main.py": "print(1)\n"}

PAGE = r"""
import fs from "node:fs";
import { register } from "node:module";
const { BASE, TOKEN, ROOT, WS, SKIN, WHAT } = process.env;
register("data:text/javascript," + encodeURIComponent(`export const resolve = (name, ctx, next) => next(name.startsWith("/") ? ${JSON.stringify(`file://${ROOT}/studio`)} + name : name, ctx);
  export const load = (url, ctx, next) => next(url, url.startsWith("file:") ? { ...ctx, format: "module" } : ctx);`));
class El {
  constructor() { this.kids = []; this.on = {}; this.found = new Map(); this.dataset = {}; this.style = {}; this.value = ""; this.textContent = ""; this.html = "";
    const names = new Set(); this.classList = { add: (n) => names.add(n), remove: (n) => names.delete(n), contains: (n) => names.has(n), toggle: (n, on = !names.has(n)) => { names[on ? "add" : "delete"](n); return on; } }; }
  set innerHTML(t) { this.html = t; } get innerHTML() { return this.html; }
  querySelector(q) { if (!this.found.has(q)) this.found.set(q, new El()); return this.found.get(q); }
  // The two buttons for one or many scenes, and the boxes of the many, which the page writes as text
  querySelectorAll(q) {
    if (q === "[data-prose-mode]") return (this.modes ||= ["single", "scrivenings"].map((m) => Object.assign(new El(), { dataset: { proseMode: m } })));
    if (q !== ".scriv-scriv-textarea") return [];
    this.boxes = [...this.html.matchAll(/data-scriv-ta="([^"]+)"[^>]*>([^<]*)</g)].map(([, path, value]) => Object.assign(new El(), { value, dataset: { scrivTa: path } }));
    return this.boxes;
  }
  replaceChildren(...k) { this.kids = k; } get firstChild() { return this.kids[0]; }
  addEventListener(n, f) { this.on[n] = f; } removeEventListener() {} dispatchEvent(e) { return this.on[e.type]?.(e); }
  appendChild(k) { return k; } append() {} remove() {} setAttribute() {} getAttribute() { return null; } focus() {} setSelectionRange() {} scrollIntoView() {}
  getContext() { return new Proxy({}, { get: () => () => ({ addColorStop() {} }), set: () => true }); } getBoundingClientRect() { return { width: 0, height: 0 }; } closest() { return null; }
}
const byId = new Map(), el = (id) => byId.get(id) || byId.set(id, new El()).get(id);
globalThis.window = Object.assign(new El(), { __STUDIO_HUMAN_TOKEN__: TOKEN, location: { origin: BASE }, matchMedia: () => ({ matches: false, addEventListener() {} }) });
globalThis.document = Object.assign(new El(), { body: new El(), head: new El(), documentElement: new El(), getElementById: el, createElement: () => new El() });
globalThis.localStorage = { getItem: () => null, setItem() {}, removeItem() {} };
globalThis.requestAnimationFrame = () => 0; globalThis.cancelAnimationFrame = () => {}; globalThis.CSS = { escape: (s) => s };
globalThis.ResizeObserver = class { observe() {} disconnect() {} };
const real = fetch, sent = [];
globalThis.fetch = (url, init = {}) => { if (init.method && init.method !== "GET") sent.push([String(url), init.body]); return real(BASE + url, { ...init, headers: { ...init.headers, Origin: BASE } }); };
const { createSkinSdkShim } = await import(`file://${ROOT}/studio_v2/modules/skin_sdk_shim.js`);
const { createWorkspaceFilesDrawer } = await import(`file://${ROOT}/studio_v2/modules/workspace_files.js`);
const { sdk, dispatchSseEvent, emitLocal } = createSkinSdkShim({ state: { studioState: { entities: {}, edges: [], activeBricks: [] } } });
const rest = (ms = 60) => new Promise((r) => setTimeout(r, ms));
const until = async (yes) => { for (let i = 0; i < 100 && !yes(); i++) await rest(20); };
const drawer = createWorkspaceFilesDrawer({}), marks = [];
sdk.ui.onLocal("unsaved_files", ({ paths }) => { marks.push(paths); drawer.setUnsaved?.(paths); });
const ID = { code_ide: ["#ide-textarea", "#ide-save-conflict", "#ide-status-left", "#ide-btn-save", "#ide-filepath"], chronicler: ["#scriv-prose-textarea", "#scriv-save-conflict", "#scriv-status-left", "#scriv-btn-save", "#scriv-doc-title"] };
let skin, box, text, host, handle;
async function start(name) {
  handle?.unmount();
  skin = name; box = new El();
  handle = await (await import(`/skins/${name}/skin.js`)).mount(sdk, box, {});
  [text, host] = ID[name].slice(0, 2).map((q) => box.querySelector(q));
}
const at = (i) => box.querySelector(ID[skin][i]);
const open = async (path) => { at(2).textContent = ""; emitLocal("open_file", { path }); await until(() => /^Open|not there/.test(at(2).textContent)); await rest(); };
const type = (t) => { text.value = t; text.on.input(); };
const save = async () => { at(3).on.click(); at(2).textContent = ""; await until(() => /Saved|MID-BUS|Not saved|error/i.test(at(2).textContent)); await rest(); };
const disk = (n = "a.md") => { try { return fs.readFileSync(`${WS}/${n}`, "utf8"); } catch { return null; } };
const line = () => (host.hidden === false ? host.kids[0].textContent : null), buttons = () => (host.hidden === false ? host.kids.slice(1).map((b) => b.textContent) : []);
const click = async (label) => { await host.kids.slice(1).find((b) => b.textContent.startsWith(label)).on.click(); await rest(); };
const marked = () => { drawer.render(); return [...el("workspace-files-list").innerHTML.matchAll(/data-ws-open-file="([^"]+)"[^>]*>(?:(?!<\/button>).)*is-unsaved/g)].map((m) => m[1]); };
const inBinder = () => box.querySelector("#scriv-binder-list").innerHTML.split("<button").filter((b) => b.includes("Not saved yet")).map((b) => /data-path="([^"]+)"/.exec(b)[1]);
const out = {};
await drawer.sync(true);
await start(SKIN);
await open("a.md");
const old = text.value;
await eval(`(async () => { ${WHAT} })()`);
console.log("OUT" + JSON.stringify(out));
process.exit(0);
"""


def runner(web, skin: str):  # noqa: F811
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    root = web.k.workspace_root
    for name, text in FILES.items():
        (root / name).write_text(text)
        web.k.index_file(name, text)

    def run(what: str) -> dict:
        env = {"PATH": os.environ["PATH"], "BASE": web.url, "TOKEN": web.token, "ROOT": str(ROOT), "WS": str(root), "SKIN": skin, "WHAT": what}
        done = subprocess.run(["node", "--input-type=module", "-e", PAGE], env=env, capture_output=True, text=True, timeout=60)
        assert done.returncode == 0, done.stderr[-2000:]
        return json.loads(next(ln for ln in done.stdout.splitlines() if ln.startswith("OUT"))[3:])

    return run


@pytest.fixture(params=["code_ide", "chronicler"])
def page(request, web):  # noqa: F811
    return runner(web, request.param)


@pytest.fixture
def story(web):  # noqa: F811
    return runner(web, "chronicler")


YOURS = "This is your text. It is not saved yet."


def test_another_file_and_back(page) -> None:
    out = page("""
      type("mine"); await open("b.md"); out.b = [text.value, line()]; type("mine b");
      await open("a.md"); out.a = [text.value, line(), buttons(), at(4).textContent.endsWith("•"), marked(), disk()];
      await save(); out.saved = [disk(), line(), marked()];
      await open("b.md"); out.b2 = text.value; await open("a.md"); out.a2 = [text.value, line()];""")
    assert out["b"] == [FILES["b.md"], None]
    assert out["a"] == ["mine", YOURS, ["Show the text from disk"], True, ["a.md", "b.md"], FILES["a.md"]]
    assert out["saved"] == ["mine", None, ["b.md"]] and out["b2"] == "mine b" and out["a2"] == ["mine", None]


def test_whoever_saves_before_leaving_sees_nothing_new(page) -> None:
    out = page("""
      const seen = [];
      const look = () => seen.push(line(), ...marked());
      type(old + "1"); await save(); look(); await open("b.md"); look(); await open("a.md"); look(); out.text = text.value === old + "1";
      type("x"); type(text.value.replace("x", old + "1")); await open("b.md"); look();  // typed and taken back
      fs.writeFileSync(`${WS}/a.md`, "theirs"); await open("a.md"); look(); out.fresh = text.value;
      Object.assign(out, { seen, saves: sent.filter(([u]) => u === "/api/studio/file").length });""")
    assert out == {"text": True, "fresh": "theirs", "seen": [None] * 5, "saves": 1}


def test_the_text_from_disk_and_back_and_dropped(page) -> None:
    out = page("""
      type("mine"); await open("b.md"); await open("a.md");
      await click("Show the text from disk"); out.disk = [text.value === old, line(), buttons(), marked()];
      await open("b.md"); await open("a.md"); out.again = [text.value === old, buttons()];  // leaving now does not lose it either
      await click("Show my text"); out.mine = [text.value, line(), marked()];
      await click("Show the one"); await click("Drop my text"); out.dropped = [text.value === old, line(), marked()];
      await open("b.md"); await open("a.md"); out.after = [text.value === old, line(), disk() === old];""")
    both = ["Show my text again", "Drop my text"]
    assert out["disk"] == [True, "This is the text from disk.", both, ["a.md"]] and out["again"] == [True, both]
    assert out["mine"] == ["mine", YOURS, ["a.md"]] and out["dropped"] == [True, None, []] and out["after"] == [True, None, True]


def test_the_file_changed_on_disk_meanwhile(page) -> None:
    out = page("""
      type("mine"); await open("b.md"); fs.writeFileSync(`${WS}/a.md`, "theirs"); await open("a.md"); out.back = [text.value, line()];
      await save(); out.refused = [disk(), text.value, line()];
      await open("b.md"); await open("a.md"); await save(); out.still = [disk(), line()];
      await click("Load the text"); out.theirs = [text.value, marked()]; await click("Show my text"); await save(); out.saved = [disk(), line(), marked()];""")
    changed = "Not saved: a.md was changed outside this editor. Your text is still here."
    assert out["back"] == ["mine", YOURS] and out["refused"] == ["theirs", "mine", changed] and out["still"] == ["theirs", changed]
    assert out["theirs"] == ["theirs", ["a.md"]] and out["saved"] == ["mine", None, []]


def test_the_file_is_gone_and_its_text_can_still_be_reached(page) -> None:
    out = page("""
      type("mine"); await open("b.md"); fs.unlinkSync(`${WS}/a.md`); await drawer.sync(true); out.marked = marked();
      await open("a.md"); out.back = [text.value, line(), buttons()];
      await save(); out.refused = [disk(), buttons()]; await click("Make a.md again"); out.made = [disk(), marked()];
      type("mine 2"); await open("b.md"); await open("a.md"); fs.unlinkSync(`${WS}/a.md`); await click("Show the text from disk"); out.kept = [text.value, marked()];
      type("more"); await open("b.md"); await open("a.md"); await click("Drop my text"); await drawer.sync(true); out.dropped = [marked(), line()];
      await open("b.md"); await open("a.md"); out.none = [text.value, /failed/i.test(at(2).textContent)];""")
    assert out["marked"] == ["a.md"] and out["back"] == ["mine", YOURS + " a.md is not there any more.", ["Drop my text"]]
    assert out["refused"] == [None, ["Make a.md again"]] and out["made"] == ["mine", []] and out["dropped"] == [[], None]
    assert out["kept"] == ["mine 2", ["a.md"]] and out["none"] == [FILES["b.md"], True]


def test_a_new_name_takes_the_mark_along(page) -> None:
    out = page("""
      type("mine"); fs.renameSync(`${WS}/a.md`, `${WS}/pier.md`); await save(); out.line = [line(), marked()];
      await click("Save as pier.md"); await rest(300); out.saved = [disk(), disk("pier.md"), marked()];
      type("mine 2"); fs.renameSync(`${WS}/pier.md`, `${WS}/quay.md`); await open("b.md"); await drawer.sync(true); out.old = marked();
      await open("pier.md"); await save(); fs.appendFileSync(`${WS}/quay.md`, " theirs"); await click("Save as quay.md"); await rest(300); await click("Load the text"); out.loaded = [text.value, marked()];
      await click("Show my text"); await save(); out.end = [disk("pier.md"), disk("quay.md"), marked()];""")
    assert out["line"] == ["Not saved: a.md is pier.md now. Your text is still here.", ["a.md"]] and out["saved"] == [None, "mine", []]
    assert out["old"] == ["pier.md"] and out["loaded"] == ["mine theirs", ["quay.md"]] and out["end"] == [None, "mine 2", []]


def test_the_other_editor_and_a_closed_panel(page) -> None:
    out = page("""
      const other = SKIN === "code_ide" ? "chronicler" : "code_ide";
      type("mine"); await start(other); await open("a.md"); out.other = [text.value, line()]; type("mine 2");
      await start(SKIN); out.marked = marked(); await open("a.md"); out.back = [text.value, line()]; await save(); out.saved = disk();""")
    assert out == {"other": ["mine", YOURS], "marked": ["a.md"], "back": ["mine 2", YOURS], "saved": "mine 2"}


def test_an_agent_opens_a_file_and_the_person_goes_on_typing(page) -> None:
    out = page("""
      type("mine"); emitLocal("open_file", { path: "b.md" }); type("mine, and more while b.md was on its way"); await until(() => text.value.includes("text of b")); await rest();
      await open("a.md"); out.back = text.value; type("mine 2"); await open("a.md"); out.same = [text.value, sent.some(([, body]) => /mine/.test(body))];""")
    assert out == {"back": "mine, and more while b.md was on its way", "same": ["mine 2", False]}


def test_leaving_while_the_save_is_under_way(page) -> None:
    out = page("""
      type("mine"); at(3).on.click(); type("mine 2"); await open("b.md"); await until(() => disk() === "mine"); await rest(300); out.marked = marked();
      await open("a.md"); out.back = text.value; await save(); out.saved = [disk(), line(), marked()];""")
    assert out == {"marked": ["a.md"], "back": "mine 2", "saved": ["mine 2", None, []]}


@pytest.mark.parametrize("reason", ["undo", "file_split", "files_commit"])
def test_a_push_event_leaves_the_text_alone(story, reason: str) -> None:
    out = story("""
      const push = async () => { dispatchSseEvent("state_sync", { reason: "%s" }); await rest(400); };
      type("mine"); await push(); out.typed = text.value;
      fs.unlinkSync(`${WS}/a.md`); await push(); out.gone = text.value; out.list = inBinder();
      fs.writeFileSync(`${WS}/a.md`, "theirs"); await open("b.md"); fs.writeFileSync(`${WS}/b.md`, "new b"); await push(); out.ordinary = text.value;""" % reason)
    assert out == {"typed": "mine", "gone": "mine", "list": ["a.md"], "ordinary": "new b"}


MANY = r"""
      const scroll = box.querySelector("#scriv-scrivenings-scroll"), of = (p) => scroll.boxes.find((b) => b.dataset.scrivTa === p);
      const show = async (mode) => { box.modes[mode === "single" ? 0 : 1].on.click(); await rest(200); };
      const typeIn = (p, t) => { of(p).value = t; of(p).on.input(); }, press = async (id) => { box.querySelector(id).on.click(); await rest(500); };
"""


def test_the_view_with_many_scenes_shows_what_was_typed_in_the_single_one(story) -> None:
    out = story(MANY + """
      type("mine"); await show("scrivenings"); out.many = of("a.md").value; typeIn("a.md", "mine 2"); typeIn("b.md", "mine b"); out.list = inBinder();
      await show("single"); out.single = [text.value, line()];
      await show("scrivenings"); await press("#scriv-scriv-save-all"); out.saved = [disk(), disk("b.md"), inBinder()];
      await show("single"); out.after = [text.value, line(), at(4).textContent.endsWith("•")];""")
    assert out["many"] == "mine" and sorted(out["list"]) == ["a.md", "b.md"] and out["single"] == ["mine 2", YOURS]
    assert out["saved"] == ["mine 2", "mine b", []] and out["after"] == ["mine 2", None, False]


def test_many_scenes_are_typed_in_and_the_panel_is_closed(story) -> None:
    out = story(MANY + """
      await show("scrivenings"); typeIn("b.md", "mine b"); await start("code_ide"); out.marked = marked(); await open("b.md"); out.b = text.value;""")
    assert out == {"marked": ["b.md"], "b": "mine b"}


def test_reload_in_the_view_with_many_scenes_keeps_the_typed_text_behind_it(story) -> None:
    out = story(MANY + """
      type("mine"); await show("scrivenings"); await press("#scriv-scriv-reload"); out.many = [of("a.md").value === old, inBinder()];
      await show("single"); out.single = [text.value === old, line()]; await click("Show my text"); out.mine = text.value;""")
    assert out == {"many": [True, ["a.md"]], "single": [True, "This is the text from disk."], "mine": "mine"}


def test_the_table_and_the_cards_have_the_mark_too(story) -> None:
    out = story("""
      const has = (what) => [...box.found.values()].some((e) => e.html.includes(what) && e.html.includes("Not saved yet"));
      emitLocal("tab_changed", { tabId: "outliner" }); emitLocal("tab_changed", { tabId: "corkboard" }); out.before = [has("scriv-outliner-row"), has("scriv-index-card")];
      type("mine"); emitLocal("tab_changed", { tabId: "outliner" }); emitLocal("tab_changed", { tabId: "corkboard" }); out.after = [has("scriv-outliner-row"), has("scriv-index-card")];""")
    assert out == {"before": [False, False], "after": [True, True]}

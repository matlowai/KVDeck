"""The list of what the model has in its memory, and the pane beside the talk without an editor and a terminal of its own. CPU only."""
from __future__ import annotations

import re
from pathlib import Path

from test_file_tree import node

V2 = Path(__file__).resolve().parents[1] / "studio_v2"


def test_the_list_says_file_size_and_room() -> None:
    got = node("""
      const { memoryRows, memoryHtml } = await import("./studio_v2/modules/memory_list.js");
      const rows = memoryRows([
        { id: "map", tier: "T0", file: null, tokens: 768, pinned: true, evictable: false, title: "game Map (T0 Anchor)" },
        { id: "a", tier: "T1", file: "src/a.js", tokens: 12608, pinned: true, evictable: true }, { id: "b", tier: "T2", file: "src/<b>.js", tokens: 60, kind: "subdoc", evictable: true }]);
      out.rows = rows.map((r) => [r.name, r.tokens, r.stays, r.part]); out.html = memoryHtml(rows, 1048576); out.none = memoryHtml([], 0);""")
    assert got["rows"] == [["a.js", 12608, True, ""], ["Map of the project", 768, True, ""], ["<b>.js", 60, False, "a part"]]
    assert "13,436 of 1,048,576 tokens" in got["html"] and "13.4k of 1049k" in got["html"] and "<b>.js" not in got["html"] and got["html"].count("data-memory-out") == 2  # the map stays
    assert 'data-memory-keep="a" aria-pressed="true"' in got["html"] and "Nothing yet" in got["none"] and " of " not in got["none"].split("</summary>")[0]


def test_a_file_can_be_forgotten_from_the_list_loaded_or_taken_out() -> None:
    got = node("""
      const { memoryHtml, memoryRows, createMemoryList } = await import("./studio_v2/modules/memory_list.js");
      const loaded = [{ id: "map", tier: "T0", tokens: 9, evictable: false }, { id: "a", file: "src/a.js", tokens: 5 }];
      out.html = memoryHtml(memoryRows(loaded), 100, memoryRows([{ id: "g", file: "<gone>.js", tokens: 3 }])); out.none = memoryHtml(memoryRows(loaded), 100);
      const did = []; let press; const host = { addEventListener: (what, f) => { if (what === "click") press = f; }, set innerHTML(v) { out.drawn = v; }, querySelector: () => null };
      globalThis.document = { getElementById: () => host, activeElement: null };
      const memory = createMemoryList({ onMore: (id) => did.push(["more", id]), onBack: (id) => did.push(["back", id]), onTakeOut: () => did.push(["out"]) });
      memory.wire(); memory.set(loaded, 100, [{ id: "g", file: "gone.js" }, { id: "talk", title: "no file" }]);
      for (const dataset of [{ memoryMore: "a" }, { memoryMore: "g" }, { memoryBack: "g" }]) press({ target: { closest: () => ({ dataset }) } });
      out.did = did;""")
    assert got["html"].count("data-memory-more") == 2 and 'data-memory-more="map"' not in got["html"] and "&lt;gone&gt;.js" in got["html"]
    assert "Taken out" not in got["none"] and got["drawn"].count("data-memory-back") == 1
    assert got["did"] == [["more", "a"], ["more", "g"], ["back", "g"]]


WINDOW = """
      const made = (tagName) => { const el = { tagName, style: {}, kids: [], attrs: {}, listeners: {}, append(...k) { this.kids.push(...k); }, setAttribute(k, v) { this.attrs[k] = v; },
        addEventListener(k, f) { this.listeners[k] = f; }, showModal() { this.open = true; }, show() { this.open = "beside"; }, close() { this.open = false; this.listeners.close?.(); }, remove() { this.gone = true; } }; return el; };
      const boxes = []; const doc = { createElement: made, getElementById: () => null, body: { append: (b) => boxes.push(b) } };
      const every = (el) => [el, ...(el.kids || []).flatMap(every)]; const button = (box, text) => every(box).find((e) => e.tagName === "button" && e.textContent === text);
      const fs = await import("node:fs"); const url = (code) => "data:text/javascript," + encodeURIComponent(code); globalThis.setTimeout = () => 0;
      const keptUrl = url(fs.readFileSync("studio/kept_by_undo.js", "utf8"));
      const { openFileActions, FORGET, TAKE_OUT } = await import(url(fs.readFileSync("studio/forget_file.js", "utf8").replace("/kept_by_undo.js", keptUrl)));
      const did = [], said = []; const wait = () => new Promise((r) => setImmediate(r));
      const open = (more) => { openFileActions({ id: "ent_a", name: "a.js", say: (t, bad) => said.push([t, Boolean(bad)]), changed: () => did.push("drawn"),
        takeOut: async (id) => { did.push("out " + id); }, forget: async (id) => { did.push("forget " + id); return { forgotten: "a.js", read_again: ["b", "c"] }; }, ...more }, doc); return boxes.at(-1); };
"""


def test_the_window_says_what_goes_and_what_stays_and_forgets_with_the_second_press() -> None:
    got = node(WINDOW + """
      let box = open({}); out.words = every(box).map((e) => e.textContent).filter(Boolean); out.same = [FORGET, TAKE_OUT];
      const b = button(box, "Forget"); b.onclick(); await wait(); out.first = [...did]; out.now = b.textContent; b.onclick(); await wait(); await wait(); out.second = [...did]; out.closed = box.gone;
      did.length = 0; button(open({}), "Take out").onclick(); await wait(); await wait(); out.taken = [...did];
      box = open({ takeOut: undefined, forget: async () => { throw new Error("The disk is full"); } }); out.only = every(box).filter((e) => e.tagName === "button").map((e) => e.textContent);
      button(box, "Forget").onclick(); button(box, "Forget for good").onclick(); await wait(); await wait(); out.said = said;""")
    assert set(got["same"]) <= set(got["words"]) and got["words"][0] == "a.js"
    assert got["first"] == [] and got["now"] == "Forget for good" and got["second"] == ["forget ent_a", "drawn"] and got["closed"]
    assert got["taken"] == ["out ent_a", "drawn"] and got["only"] == ["Close", "Forget"]
    assert got["said"] == [["a.js is forgotten. 2 files that were stored behind it are stored anew.", False], ["a.js is taken out", False], ["The disk is full", True]]
    assert "Undo" in got["same"][0] and "its record on this computer" in got["same"][0]


def test_the_page_says_that_it_looks_and_then_which_notes_stay() -> None:
    got = node(WINDOW + """
      let end; const notes = { lines: ["3 notes go", "1 other note stays"], stay: [{ text: "<b>short", where: "Studio, 'Main'" }] };
      let box = open({ forget: () => new Promise((r) => { end = () => r({ forgotten: "a.js", notes }); }) });
      const n = boxes.length; button(box, "Forget").onclick(); button(box, "Forget for good").onclick(); await wait();
      const now = boxes[n]; out.now = [now.open, Boolean(now.gone), every(now).map((e) => e.textContent)]; end(); await wait(); await wait();
      out.later = [Boolean(now.gone), boxes[n + 1].open, every(boxes[n + 1]).map((e) => e.textContent).filter(Boolean)];
      box = open({ forget: async () => { throw new Error("no"); } }); button(box, "Forget").onclick(); button(box, "Forget for good").onclick(); await wait(); await wait(); out.last = [Boolean(boxes.at(-1).gone), boxes.at(-1).id];""")
    assert got["now"][:2] == ["beside", False] and any("You can go on meanwhile" in t for t in got["now"][2] if t)  # not in front of the page
    assert got["later"] == [True, True, ["Notes about a.js", "Close", "3 notes go", "1 other note stays", "<b>short", "Studio, 'Main'"]]
    assert got["last"] == [True, "forget-now"]


def test_both_pages_have_it_and_skins_do_not() -> None:
    old = (V2.parent / "studio/shell.js").read_text(encoding="utf-8")
    assert old.count("data-more=") == 2 and 'from "/forget_file.js"' in old
    assert "/forget_file.js" in (V2 / "modules/code_view.js").read_text(encoding="utf-8")
    assert "forget" not in (V2 / "modules/skin_sdk_shim.js").read_text(encoding="utf-8").lower()


def test_the_pane_beside_the_talk_calls_only_what_there_is() -> None:
    """Split and Ctrl+Shift+M with no tab open show the changes."""
    got = node("""
      globalThis.document = { getElementById: () => null, body: { classList: { add() {}, remove() {} } } };
      const { createRightSplitStageController } = await import("./studio_v2/modules/right_split_stage.js"); let n = 0;
      const pane = createRightSplitStageController({ state: {}, onReview: () => { n += 1; } }); pane.togglePane(); pane.toggleMaximize(); out.n = n; out.api = Object.keys(pane);""")
    assert got["n"] == 2 and "openFileTab" not in got["api"]
    app = (V2 / "app.js").read_text(encoding="utf-8")
    assert not set(re.findall(r"rightSplit\??\.(\w+)", app)) - set(got["api"])

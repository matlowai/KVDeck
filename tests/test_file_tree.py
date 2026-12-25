"""The files beside the code view as a tree: what is a row, what is counted, how keys and presses work, and what the server names. CPU only."""
from __future__ import annotations

import json
import shutil
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pytest

from test_cut_from_editor import web  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]

PAGE = r"""
class El {
  constructor() { this.on = {}; this.html = ""; this.scrollTop = 0; this.clientHeight = 0; this.value = ""; this.is = {}; this.classList = { toggle() {}, add() {}, remove() {}, contains: () => false }; }
  set innerHTML(t) { this.html = t; } get innerHTML() { return this.html; }
  addEventListener(n, f) { this.on[n] = f; } setAttribute(n, v) { this.is[n] = v; } focus() {}
}
const byId = {}, el = (id) => (byId[id] ??= new El());
globalThis.window = { location: { href: "" }, addEventListener() {} };
globalThis.document = { getElementById: el, createElement: () => new El(), addEventListener() {} };
const kept = {}; const store = { getItem: (k) => kept[k] ?? null, setItem: (k, v) => { kept[k] = v; } };
let answer = {}, asked = [];
globalThis.fetch = async (url) => { asked.push(String(url)); const body = String(url).includes("/folder?") ? { names: answer.inside } : answer; return { ok: true, status: 200, headers: { get: () => "application/json" }, json: async () => body, text: async () => JSON.stringify(body) }; };
const { buildTree, rowsOf, openAtFirst, countAbove } = await import("./studio_v2/modules/file_tree.js");
const { createWorkspaceFilesDrawer } = await import("./studio_v2/modules/workspace_files.js");
const list = el("workspace-files-list");
const names = () => [...list.html.matchAll(/aria-level="(\d)"[^>]*?(aria-expanded="\w+")?[^>]*>(?:<span class="ws-file-arrow">›<\/span>)?<span class="ws-file-name">([^<]*)/g)].map((m) => `${m[1]} ${m[3]}`);
const key = (k) => list.on.keydown({ key: k, preventDefault() {} });
const at = () => /is-focused[^>]*title="([^"]*)"/.exec(list.html)?.[1];
const rest = (ms = 20) => new Promise((r) => setTimeout(r, ms));
const out = {};
"""


def node(what: str) -> dict:
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    done = subprocess.run(["node", "--input-type=module", "-e", PAGE + what + "\nconsole.log(JSON.stringify(out));"], capture_output=True, text=True, timeout=60, cwd=ROOT)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.splitlines()[-1])


def test_rows_of_a_tree() -> None:
    out = node("""
      const files = ["src/core/a.js", "src/core/b10.js", "src/core/b9.js", "docs/guide/deep/x.md", "README.md", "src/index.js"].map((path) => ({ path }));
      const tree = buildTree(files, ["node_modules/", "logo.png", "src/pic.png", "README.md"]);
      const see = (open, words) => rowsOf(tree, new Set(open), words).map((r) => `${"  ".repeat(r.depth)}${r.name}${r.kind === "folder" ? `/ ${r.count}` : ""}${r.quiet || r.unread ? " quiet" : ""}`);
      out.closed = see([]); out.open = see(["src", "src/core"]); out.found = see([], "B src"); out.none = see([], "nothing");
      out.first = [...openAtFirst(tree, 7)]; out.all = [...openAtFirst(tree, 100)]; out.count = [...countAbove(["src/core/a.js", "src/index.js", "README.md"])];""")
    assert out["closed"] == ["docs/guide/deep/ 1", "node_modules/ 0 quiet", "src/ 4", "logo.png quiet", "README.md"]
    assert out["open"][2:] == ["src/ 4", "  core/ 3", "    a.js", "    b9.js", "    b10.js", "  index.js", "  pic.png quiet", "logo.png quiet", "README.md"]
    assert out["found"] == ["src/ 4", "  core/ 3", "    b9.js", "    b10.js"] and out["none"] == []
    assert out["first"] == [] and out["all"] == ["docs/guide/deep", "src", "src/core"]
    assert out["count"] == [["src", 2], ["src/core", 1]]


def test_many_files_and_only_the_rows_in_sight() -> None:
    out = node("""
      answer = { root: "/p", files: Array.from({ length: 5000 }, (_, i) => ({ path: `src/m${i % 50}/f${i}.js` })) };
      list.clientHeight = 480; const drawer = createWorkspaceFilesDrawer({ store }); drawer.wire(); await drawer.sync(true);
      out.closed = names(); el("btn-files-open-all").on.click(); out.drawn = names().length; out.high = /height:(\\d+)px/.exec(list.html)[1];
      list.scrollTop = 24 * 5051 - 480; list.on.scroll(); out.last = names().at(-1); key("End"); out.end = at();
      list.scrollTop = 0; drawer.show("src/m7/f7.js"); out.active = [list.scrollTop > 0, /is-active[^>]*data-ws-open-file="([^"]+)"/.exec(list.html)[1]];
      el("btn-files-close-all").on.click(); out.again = names();""")
    assert out["closed"] == ["1 src"] and out["drawn"] < 60 and int(out["high"]) == 24 * 5051
    assert out["last"] == "3 f4999.js" and out["end"] == "src/m49/f4999.js" and out["active"] == [True, "src/m7/f7.js"] and out["again"] == ["1 src"]


def test_keys_presses_and_what_is_remembered() -> None:
    out = node("""
      const opened = [], loads = []; answer = { root: "/p", files: ["a/one.js", "a/two.js", "b/three.js", "zoo.js"].map((path) => ({ path })), rest: ["node_modules/"], inside: ["node_modules/vue/", "node_modules/x.js"] };
      list.clientHeight = 48; const make = () => createWorkspaceFilesDrawer({ store, onOpenFile: (p, how) => opened.push([p, how.stay]), onLoad: async (p, on) => loads.push([p, on]) });
      let drawer = make(); drawer.wire(); await drawer.sync(true); list.clientHeight = 2400;
      key("ArrowRight"); out.right = names(); key("ArrowRight"); out.in = at(); key("Enter"); key("ArrowDown"); key(" "); key("ArrowLeft"); out.up = at(); key("ArrowLeft"); out.shut = names().length;
      key("z"); out.letter = at(); out.opened = opened.slice(); await rest(1100); key("n"); key("Enter"); await rest(); out.inside = names(); out.asked = asked.at(-1);
      drawer = make(); await drawer.sync(true); await rest(); out.after = names();
      const press = (dataset, up) => ({ target: { closest: (q) => (q.includes("data-ws-load") ? (dataset ? { dataset } : null) : up) }, stopPropagation() {} });
      await list.on.click(press({ wsLoad: "zoo.js" })); await list.on.click(press({ wsUnload: "zoo.js" })); out.loads = loads;""")
    assert out["right"] == ["1 a", "2 one.js", "2 two.js", "1 b", "1 node_modules", "1 zoo.js"] and out["in"] == "a/one.js"
    assert out["opened"] == [["a/one.js", False], ["a/two.js", True]] and out["up"] == "a" and out["shut"] == 4 and out["letter"] == "zoo.js"
    assert out["inside"] == ["1 a", "1 b", "1 node_modules", "2 vue", "2 x.js", "1 zoo.js"] and out["asked"].endswith("/folder?path=node_modules")
    assert out["after"] == out["inside"] and out["loads"] == [["zoo.js", True], ["zoo.js", False]]


def test_signs_in_the_tree() -> None:
    out = node("""
      answer = { root: "/p", files: [{ path: "a/one.js" }, { path: "a/two.js", hidden: "Hidden from models." }, { path: "b.md", hidden: "It was renamed. It stays hidden." }] };
      const drawer = createWorkspaceFilesDrawer({ store }); await drawer.sync(true);
      drawer.setLoaded([{ file: "a/one.js", tier: "T1" }, { file: null }]); drawer.setUnsaved(["a/one.js", "gone.js"]); drawer.setChanged(new Map([["b.md", { sign: "M", words: "Changed" }]]));
      out.html = list.html; drawer.setLoaded([]); out.off = list.html.includes('data-ws-load="a/one.js"');""")
    html = out["html"]
    assert 'aria-label="1 of 2 files are in the model\'s memory"' in html.replace("&#39;", "'")
    assert 'data-ws-unload="a/one.js"' in html and 'data-ws-load="a/two.js"' not in html and html.count("is-unsaved") == 2 and 'data-ws-open-file="gone.js"' in html
    assert ">hidden</span>" in html and "It was renamed. It stays hidden.</div>" in html and 'aria-label="Changed"' in html and out["off"]


def get(web, path: str, human: bool = True) -> tuple[int, dict]:  # noqa: F811
    req = urllib.request.Request(web.url + path, headers={"X-Studio-Human-Token": web.token} if human else {})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_the_server_names_what_else_lies_there_for_the_person_only(web) -> None:  # noqa: F811
    root = web.k.workspace_root
    for name in ("app.py", "logo.png", "node_modules/vue/index.js", "node_modules/a.js", ".git/config", ".kvstudio/x"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("x = 1\n")
    code, got = get(web, "/api/studio/files?rest=1")
    assert code == 200 and set(got["rest"]) == {"logo.png", "node_modules/"} and "app.py" in [f["path"] for f in got["files"]]
    assert "rest" not in get(web, "/api/studio/files")[1]
    code, got = get(web, "/api/studio/files?rest=1", human=False)
    assert got.get("rest") == []
    folder = "/api/studio/files/folder?path="
    assert get(web, folder + "node_modules")[1]["names"] == ["node_modules/a.js", "node_modules/vue/"]
    assert get(web, folder + "node_modules", human=False)[0] == 403
    for bad in ("..", "/etc", "nothing_here", "app.py"):
        assert get(web, folder + urllib.parse.quote(bad))[0] == 404, bad


def test_a_file_with_windows_line_ends_is_not_changed_by_opening_it(web) -> None:  # noqa: F811
    from test_unsaved_text import runner

    run = runner(web, "code_ide")
    (web.k.workspace_root / "a.md").write_bytes(b"one\r\ntwo\r\n")
    out = run("""out.opened = [text.value, at(4).textContent, marked()]; type(text.value.replace("two", "2")); await save(); out.end = [disk(), marked()];""")
    assert out == {"opened": ["one\ntwo\n", "a.md", []], "end": ["one\r\n2\r\n", []]}

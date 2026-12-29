"""The editor of the code view: what it tells the page, that the plain field goes on without it, and that the packed file is the one it says.

CodeMirror itself needs a real browser and is not tried here. CPU only.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from test_cut_from_editor import web  # noqa: F401
from test_unsaved_text import runner

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "studio_v2/vendor"


def node(program: str) -> object:
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    done = subprocess.run(["node", "--input-type=module", "-e", program], capture_output=True, text=True, timeout=60, cwd=ROOT)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout)


def test_small_things_that_need_no_page() -> None:
    out = node("""
      const { smallestChange, indentOf, inputTypeOf } = await import("./studio_v2/modules/code_box.js");
      const texts = ["", "a", "abc", "abXc", "aabbaa", "aaaa", "x\\ny\\n", "x\\nz\\ny\\n"], wrong = [];
      for (const a of texts) for (const b of texts) {
        const c = smallestChange(a, b);
        if ((c ? a.slice(0, c.from) + c.insert + a.slice(c.to) : a) !== b || (a === b) !== !c) wrong.push([a, b, c]);
      }
      console.log(JSON.stringify({ wrong, one: smallestChange("abc", "abXc"),
        indent: ["a\\n  b\\n    c\\n  d\\n", "a\\n    b\\n", "a\\n\\tb\\n", "a\\nb\\n", "/*\\n * a\\n */\\nx\\n    y\\n"].map(indentOf),
        types: ["input.type", "input.type.compose", "delete.backward", "input.paste", "", undefined].map(inputTypeOf) }));""")
    assert out == {"wrong": [], "one": {"from": 2, "to": 2, "insert": "X"}, "indent": ["  ", "    ", "\t", "  ", "    "],
                   "types": ["insertText", "insertText", "deleteContentBackward", "", "", ""]}


def test_the_packed_file_is_the_one_that_its_recipe_names() -> None:
    data, recipe = (VENDOR / "codemirror.js").read_bytes(), (VENDOR / "codemirror.md").read_text()
    assert hashlib.sha256(data).hexdigest() in recipe and f"{len(data):,} bytes" in recipe
    licence = (VENDOR / "codemirror.LICENSE").read_text()
    for name in re.findall(r"^\| ((?:@codemirror|@lezer|@marijn)/[\w-]+|crelt|style-mod|w3c-keyname) \|", recipe, re.M):
        assert name in licence, name
    assert "Permission is hereby granted" in licence


def test_nothing_is_fetched_from_the_net() -> None:
    code = "".join((ROOT / "studio_v2/modules" / name).read_text() for name in ("code_box.js", "code_box_look.js"))
    assert "http" not in code and "../vendor/codemirror.js" in code


def test_every_file_ending_has_one_language() -> None:
    names = ["a.js", "b.vue", "c.scss", "d.tsx", "e.h", "f.html", "Dockerfile", "g.toml", "h.yml", "i.sh", "k.cs", "l.unknown", "CMakeLists.txt", "README.md"]
    out = node(f"""
      const cm = await import("./studio_v2/vendor/codemirror.js");
      const found = {json.dumps(names)}.map((n) => cm.LanguageDescription.matchFilename(cm.languages, n));
      for (const one of cm.languages) await one.load();
      console.log(JSON.stringify(found.map((f) => f?.name || null)));""")
    assert out == ["JavaScript", "Vue", "SCSS", "TSX", "C", "HTML", "Dockerfile", "TOML", "YAML", "Shell", "C#", None, "CMake", "Markdown"]


BOX = """
  const calls = [], real = (await import("/skins/code_ide/skin.js")).mount;
  const again = async (codeBox) => { handle?.unmount(); box = new El(); handle = await real(sdk, box, { codeBox }); [text, host] = ID.code_ide.slice(0, 2).map((q) => box.querySelector(q)); };
  const pretended = async (field, told) => { calls.told = told; return new Proxy({}, { get: (_, name) => name === "then" ? undefined : (...a) => { calls.push([name, ...a]); } }); };
"""


def test_the_view_tells_the_editor_what_it_shows(web) -> None:  # noqa: F811
    out = runner(web, "code_ide")(BOX + """
      await again(pretended); await open("main.py"); out.opened = calls.filter(([n]) => ["opened", "setWrap"].includes(n));
      calls.told.place({ line: 1, column: 3, cursors: 1, selected: 0, language: "Python", indent: "    " }); out.place = box.querySelector("#ide-status-right").textContent;
      calls.told.wrapping(true); out.wrap = box.querySelector("#ide-btn-wrap").classList.contains("btn-accent");
      await open("a.md"); out.prose = calls.at(-1)[0] === "setTier" && calls.some(([n, on]) => n === "setWrap" && on === true);
      type("mine"); await save(); out.saved = disk(); out.gutter = [box.querySelector("#ide-gutter").hidden, box.querySelector("#ide-gutter").innerHTML];
      handle.unmount(); handle = null; out.end = calls.at(-1);""")
    assert out == {"opened": [["opened", "main.py"], ["setWrap", False]], "place": "Ln 1, Col 3 · Spaces: 4 · Python", "wrap": True, "prose": True,
                   "saved": "mine", "gutter": [True, ""], "end": ["destroy"]}


def test_a_save_asks_not_to_wait_for_the_model_server(web) -> None:  # noqa: F811
    out = runner(web, "code_ide")(BOX + """
      const later = () => sent.filter(([u]) => u === "/api/studio/file").map(([, body]) => JSON.parse(body).store_later);
      await again(pretended); await open("a.md"); type("mine"); await save(); await again(async () => null); await open("a.md"); type("mine too"); await save();
      out.later = later(); out.disk = disk();""")
    assert out == {"later": [True, False], "disk": "mine too"}


def test_a_text_that_somebody_else_has_changed_moves_only_what_differs() -> None:
    """The coding agent writes lines above and below the cursor: the cursor stays at its words between them."""
    out = node("""
      const cm = await import("./studio_v2/vendor/codemirror.js"), { changesBetween } = await import("./studio_v2/modules/code_box.js");
      const many = Array.from({ length: 3000 }, (_, i) => `line ${i}`), old = many.join("\\n"), at = old.indexOf("line 1500");
      const now = [...many.slice(0, 5), "new", ...many.slice(5, 2990), "line x", ...many.slice(2992), "end", ""].join("\\n");
      const wrong = [], moved = (a, b, anchor) => cm.EditorState.create({ doc: a, selection: { anchor } }).update({ changes: changesBetween(cm, a, b) }).state;
      const texts = ["", "a", "a\\n", "\\n\\n", "a\\nb\\nc", "b\\nc\\n", "x\\nb\\ny\\n", old, now];
      for (const a of texts) for (const b of texts) if (moved(a, b, 0).doc.toString() !== b) wrong.push([a.slice(0, 9), b.slice(0, 9)]);
      const { doc, selection } = moved(old, now, at);
      console.log(JSON.stringify({ wrong, line: doc.lineAt(selection.main.head).text }));""")
    assert out == {"wrong": [], "line": "line 1500"}


def test_enter_ends_the_line_when_the_offer_would_change_nothing() -> None:
    """The finished word stands among the offers too, whether from the text or from the language."""
    out = node("""
      const { changesNothing } = await import("./studio_v2/modules/code_box.js");
      const { EditorState, EditorSelection, completionKeymap } = await import("./studio_v2/vendor/codemirror.js");
      const state = EditorState.create({ doc: "# hostname", selection: { anchor: 10 } });
      const take = (word, from) => (view) => { view.dispatch({ changes: { from, to: 10, insert: word }, selection: { anchor: from + word.length } }); return true; };
      const said = [take("hostname", 2), take("hostnames", 2), take("Hostname", 2), (view) => { view.dispatch(view.state.update({ changes: { from: 10, insert: "()" } })); return true; }, () => false];
      console.log(JSON.stringify({ nothing: said.map((t) => changesNothing(t, { state })), text: state.doc.toString(),
        keys: ["Enter", "Escape"].map((key) => typeof completionKeymap.find((k) => k.key === key)?.run) }));""")
    assert out == {"nothing": [True, False, False, False, False], "text": "# hostname", "keys": ["function", "function"]}


def test_the_list_of_words_does_not_come_by_itself_among_plain_words() -> None:
    out = node("""
      const { amongWords } = await import("./studio_v2/modules/code_box.js"), cm = await import("./studio_v2/vendor/codemirror.js");
      const at = async (path, doc) => {
        const found = cm.LanguageDescription.matchFilename(cm.languages, path), state = cm.EditorState.create({ doc, extensions: found ? await found.load() : [] });
        return amongWords(cm, path, { state, pos: doc.length });
      };
      console.log(JSON.stringify(await Promise.all([["a.md", "The harb"], ["a.txt", "harb"], ["a.py", "x = 1  # the harb"], ["a.js", "/* the harb"], ["a.sh", "ls # harb"],
        ["a.py", "x = harb"], ["a.py", 'd["harb'], ["a.js", "const a = harb"], ["a.sh", "harb"], ["a.odd", "harb"]].map((a) => at(...a)))));""")
    assert out == [True] * 5 + [False] * 5


def test_without_the_editor_the_plain_field_goes_on(web) -> None:  # noqa: F811
    out = runner(web, "code_ide")(BOX + """
      await again(async () => null); await open("a.md"); type("mine"); await save(); out.saved = [disk(), box.querySelector("#ide-gutter").innerHTML.includes("gutter-line")];""")
    assert out == {"saved": ["mine", True]}


def test_the_person_sees_which_lines_are_hidden_and_a_model_does_not(web) -> None:  # noqa: F811
    text = "one\r\ntwo\r\nthree of them\r\nfour of them\r\nfive\r\n"
    (web.k.workspace_root / "c.md").write_bytes(text.encode())
    assert "hidden_lines" not in web.k.read_file("c.md")  # nothing is hidden yet
    plain = text.replace("\r\n", "\n")
    start = plain.index("three")
    end = plain.index("five")
    web.k.cut_from_editor("c.md", start, end, plain[start:end])
    assert web.k.read_file("c.md")["hidden_lines"] == [[3, 4]]
    seen = web.k.read_file("c.md", actor="agent")
    assert "hidden_lines" not in seen and "three" not in seen["content"]

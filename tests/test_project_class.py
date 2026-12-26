"""`.kvstudio/class.json` says which fields make links and what to check. The same code serves a story, research and code. Without
the file everything is as before. CPU only."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from kvlink.studio.project_class import read_rules
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.server import create_server
from test_renamed_files import eid, links, lock, make

STORY = {
    "links": [
        {"field": "characters", "kind": "appears_in", "folders": ["characters"], "from": "target"},
        {"field": "pays", "kind": "pays", "folders": ["promises"]},
    ],
    "order": "chapter",
    "checks": [
        {"name": "Unknown name", "form": "unknown", "field": "characters"},
        {"name": "No viewpoint", "form": "missing", "field": "pov", "in": ["scenes"]},
        {"name": "Never paid", "form": "alone", "kind": "pays", "in": ["promises"]},
        {"name": "Paid too early", "form": "early", "kind": "pays"},
    ],
}
STORY_FILES = {
    "characters/ada.md": "# Ada\n\nShe owns a boat.\n",
    "promises/the_gun.md": "---\nchapter: 2\n---\n# The gun\n",
    "promises/the_letter.md": "---\nchapter: 5\n---\n# The letter\n",
    "promises/the_debt.md": "---\nchapter: 1\n---\n# The debt\n",
    "scenes/one.md": "---\nchapter: 1\npov: Ada\ncharacters: [Ada, Bob]\n---\n# One\n",
    "scenes/three.md": "---\nchapter: 3\ncharacters: [Ada]\npays: [the gun, the letter]\n---\n# Three\n",
}


def project(tmp_path: Path, files: dict[str, str], rules: object = None) -> StudioKernel:
    ws = tmp_path / "ws"
    for rel, text in files.items():
        (ws / rel).parent.mkdir(parents=True, exist_ok=True)
        (ws / rel).write_text(text)
    (ws / ".kvstudio").mkdir()
    if rules is not None:
        write(ws, rules)
    return make(ws, tmp_path / "state")


def write(ws: Path, rules: object) -> None:
    (ws / ".kvstudio/class.json").write_text(rules if isinstance(rules, str) else json.dumps(rules))


@pytest.fixture
def story(tmp_path: Path):
    k = project(tmp_path, STORY_FILES, STORY)
    yield k
    k.close()


def found(k: StudioKernel) -> set[tuple[str, str, str]]:
    return {(f["check"], f["path"], f["quote"]) for f in k.check_project()["findings"]}


ALL = {
    ("Unknown name", "scenes/one.md", "Bob"), ("No viewpoint", "scenes/three.md", ""), ("Never paid", "promises/the_debt.md", ""),
    ("Paid too early", "scenes/three.md", ""),
}


def test_a_story(story: StudioKernel) -> None:
    assert found(story) == ALL  # files that nobody has opened yet
    early = next(f for f in story.check_project()["findings"] if f["form"] == "early")
    assert early["text"] == "Stands at 3, but needs promises/the_letter.md, which stands at 5"
    three = eid(story, "scenes/three.md")
    assert {(three, "pays", eid(story, f"promises/{n}.md")) for n in ("the_gun", "the_letter")} <= links(story)


def test_research(tmp_path: Path) -> None:
    k = project(tmp_path, {
        "claims/fast.md": "---\nevidence: [runs/a.md]\n---\n# It is fast\n", "claims/small.md": "# It is small\n",
        "claims/new.md": "---\nevidence: runs/a.md, runs/lost.md\n---\n# It is new\n", "runs/a.md": "# Run a\n",
    }, {
        "links": [{"field": "evidence", "kind": "rests_on"}],
        "checks": [{"name": "No evidence", "form": "alone", "kind": "rests_on", "in": ["claims"]},
                   {"name": "Evidence is gone", "form": "unknown", "field": "evidence"}],
    })
    assert found(k) == {("No evidence", "claims/small.md", ""), ("Evidence is gone", "claims/new.md", "runs/lost.md")}
    k.close()


def test_code(tmp_path: Path) -> None:
    k = project(tmp_path, {
        "src/store.py": "def load():\n    return 1\n", "src/lonely.py": "import store\n", "tests/test_store.py": "import store\n",
        "docs/plan.md": "---\nfor: src/store.py\n---\n# Plan\n",
    }, {
        "links": [{"field": "for", "kind": "describes"}],
        "checks": [{"name": "No test", "form": "alone", "kind": "imports", "in": ["src"], "other": ["tests"]}],
    })
    assert found(k) == {("No test", "src/lonely.py", "")}
    assert (eid(k, "docs/plan.md"), "describes", eid(k, "src/store.py")) in links(k)
    k.close()


def test_without_the_file_all_is_as_before(tmp_path: Path) -> None:
    k = project(tmp_path, {**STORY_FILES, "scenes/four.md": "---\ndepends_on: one\npays: [the gun]\ncharacters: Ada\nlocation: Ada\n---\n"})
    for rel, text in (*STORY_FILES.items(), ("scenes/four.md", (k.workspace_root / "scenes/four.md").read_text())):
        k.index_file(rel, text)
    ada, one, three, four = (eid(k, p) for p in ("characters/ada.md", "scenes/one.md", "scenes/three.md", "scenes/four.md"))
    assert links(k) == {(ada, "appears_in", one), (ada, "appears_in", three), (ada, "appears_in", four), (four, "depends_on", one)}
    assert "fields" not in k.graph.graph_path.read_text() and '"rules"' not in k.graph.graph_path.read_text()
    assert k.check_project() == {"checks": [], "damage": "", "findings": []}
    k.close()


def test_a_class_that_only_checks_keeps_the_links_that_studio_makes(tmp_path: Path) -> None:
    k = project(tmp_path, STORY_FILES, {"checks": STORY["checks"][:2]})
    assert found(k) == {x for x in ALL if x[0] in ("Unknown name", "No viewpoint")}
    k.close()


def test_a_repaired_text_and_a_changed_file(story: StudioKernel) -> None:
    found(story)
    p = story.workspace_root / "scenes/one.md"
    p.write_text(p.read_text().replace(", Bob", ""))  # by another program
    assert found(story) == {x for x in ALL if x[2] != "Bob"}


def test_an_answer_stays_while_the_words_stay(story: StudioKernel) -> None:
    def of(check: str) -> dict:
        return next(f for f in story.check_project()["findings"] if f["check"] == check)

    note = story.answer_finding(of("Unknown name")["mark"], "wanted", "He never comes on stage")
    story.answer_finding(of("Paid too early")["mark"], "real")
    assert found(story) == {x for x in ALL if x[0] in ("No viewpoint", "Never paid")}
    kept = {c["check"]["name"]: c for c in story.list_comments(actor="human")}
    assert kept["Unknown name"]["resolved"] and not kept["Paid too early"]["resolved"]
    assert kept["Unknown name"]["text"].endswith("He never comes on stage") and kept["Unknown name"]["quote"] == "Bob"
    # Under another name of the file the answer still counts.
    os.rename(story.workspace_root / "scenes/one.md", story.workspace_root / "scenes/first.md")
    assert not any(f["check"] == "Unknown name" for f in story.check_project()["findings"])
    # Other numbers are another finding.
    p = story.workspace_root / "scenes/three.md"
    p.write_text(p.read_text().replace("chapter: 3", "chapter: 4"))
    assert ("Paid too early", "scenes/three.md", "") in found(story)
    story.resolve_comment(note["id"], delete=True)
    assert ("Unknown name", "scenes/first.md", "Bob") in found(story)
    with pytest.raises(KeyError):
        story.answer_finding("nothing", "real")
    with pytest.raises(ValueError):
        story.answer_finding(of("Never paid")["mark"], "perhaps")


def test_a_note_does_not_tell_a_model_about_a_hidden_file(story: StudioKernel) -> None:
    lock(story, locked_paths=["promises/the_letter.md"])
    f = next(f for f in story.check_project()["findings"] if f["form"] == "early")
    story.answer_finding(f["mark"], "real")
    seen = story.list_comments("scenes/three.md", actor="agent")
    assert len(seen) == 1 and "letter" not in json.dumps(seen) and "5" not in seen[0]["text"] and "mark" not in seen[0]["check"]


def test_what_was_cut_out_is_not_shown_as_missing_and_not_kept(tmp_path: Path) -> None:
    pad = "".join(f"Line {i} is about the harbour.\n" for i in range(12))
    text = f"---\nchapter: 1\nsecret: ZEBRA lives here now\n---\n# One\n\n{pad}"
    k = project(tmp_path, {"scenes/one.md": text}, {"checks": [{"name": "No secret", "form": "missing", "field": "secret", "in": ["scenes"]}]})
    at = text.index("ZEBRA")
    k.mount_file("scenes/one.md")
    k.cut_from_editor("scenes/one.md", at, at + 20, text[at : at + 20])
    assert found(k) == set() and "ZEBRA" not in k.graph.graph_path.read_text()
    k.close()


def test_links_of_a_rule_that_is_gone_go_and_those_of_a_person_stay(story: StudioKernel) -> None:
    found(story)
    three, debt = eid(story, "scenes/three.md"), eid(story, "promises/the_debt.md")
    story.graph.add_edge(three, debt, "pays")
    write(story.workspace_root, {"links": STORY["links"][:1]})
    story.index_file("scenes/one.md", STORY_FILES["scenes/one.md"])
    assert {x for x in links(story) if x[1] == "pays"} == {(three, "pays", debt)}


@pytest.mark.parametrize("rules, says", [
    ("{", "Expecting"), ("[]", "braces"), ({"links": [{"field": "a", "kind": "contains"}]}, "Studio itself"),
    ({"links": [{"field": "A b!", "kind": "x"}]}, "small letters"), ({"checks": [{"name": "x", "form": "run"}]}, "form"),
    ({"checks": [{"name": "x", "form": "missing", "field": "pov"}]}, '"in"'),
    ({"checks": [{"name": "x", "form": "early", "kind": "depends_on"}]}, '"order"'),
    ({"checks": [{"name": "x", "form": "unknown", "field": "pays"}]}, "no link"), ("[" * 100_000, ""),
])
def test_a_damaged_file_is_named_and_takes_no_links_away(story: StudioKernel, rules: object, says: str) -> None:
    found(story)
    before = links(story)
    write(story.workspace_root, rules)
    out = story.check_project()
    assert says in out["damage"] and "class.json is not used" in out["damage"]
    story.index_file("scenes/three.md", STORY_FILES["scenes/three.md"])
    assert links(story) == before
    state2 = story.workspace_root.parent / "state2"
    shutil.copytree(story.state_dir / "graph", state2 / "graph")
    again = make(story.workspace_root, state2)  # Studio starts with it
    again.index_file("scenes/three.md", STORY_FILES["scenes/three.md"])
    assert links(again) >= {x for x in before if x[1] == "pays"}
    write(story.workspace_root, STORY)
    assert {(f["check"], f["path"], f["quote"]) for f in again.check_project()["findings"]} == ALL and links(again) == before
    again.close()


def test_an_unchanged_project_is_not_read_again(story: StudioKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    before = found(story)
    monkeypatch.setattr(story, "_index_file", lambda *a: pytest.fail("read"))
    assert found(story) == before


def test_agents_cannot_read_or_write_the_file(story: StudioKernel) -> None:
    assert not story.model_may_see(".kvstudio/class.json")
    with pytest.raises(Exception):
        story.write_file(".kvstudio/class.json", "{}", actor="agent")


def test_the_examples_in_the_docs() -> None:
    page = (Path(__file__).resolve().parents[1] / "docs/PROJECT_CLASSES.md").read_text()
    examples = [part.split("```")[0] for part in page.split("```json\n")[1:]]
    assert [len(read_rules(e).checks) for e in examples] == [4, 2]


# The list in Chronicler, with the page's own calls and a real server. Only the few elements that it touches are written here.
PAGE = r"""
import fs from "node:fs";
const { BASE, TOKEN, ROOT } = process.env;
globalThis.window = { __STUDIO_HUMAN_TOKEN__: TOKEN, location: { origin: BASE } };
globalThis.document = { getElementById: () => null, querySelector: () => null, addEventListener() {}, documentElement: { dataset: {} } };
globalThis.localStorage = { getItem: () => null, setItem() {} };
const real = fetch;
globalThis.fetch = (url, init = {}) => real(BASE + url, { ...init, headers: { ...init.headers, Origin: BASE } });
const { createSkinSdkShim } = await import(ROOT + "/studio_v2/modules/skin_sdk_shim.js");
const { sdk } = createSkinSdkShim({ state: { studioState: {} } });
let hidden = true, run, html = "", answers = [], links = [];
const opened = [];
const button = { classList: { toggle: (_, on) => { hidden = on; } }, addEventListener: (_, f) => { run = f; } };
const host = { set innerHTML(t) { html = t; answers = []; }, querySelectorAll: (q) => q !== ".scriv-check-answer" ?
  (links = [...html.matchAll(/scriv-check-open" data-path="([^"]+)"/g)].map((m) => ({ dataset: { path: m[1] }, addEventListener(_, f) { this.click = f; } }))) :
  [...html.matchAll(/data-mark="(\w+)" data-answer="([a-z ]+)"/g)].map((m) => ({ dataset: { mark: m[1], answer: m[2] }, addEventListener: (_, f) => answers.push(f) })) };
const container = { querySelector: (q) => (q === "#scriv-checks-run" ? button : host) };
const escHtml = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/"/g, "&quot;");
const said = [], setStatus = (t) => said.push(t), openScene = (path) => opened.push(path);
sdk.ui = { ...sdk.ui, openTab: (tab) => opened.push(tab) };
let proseMode;
const skin = fs.readFileSync(new URL(ROOT + "/studio/skins/chronicler/skin.js"), "utf8");
const part = skin.slice(skin.indexOf("  // The checks of `.kvstudio"), skin.indexOf('  container.querySelector("#scriv-outliner-refresh")?.addEventListener('));
await eval(`(async () => { ${part}\n await new Promise((r) => setTimeout(r, 300)); })()`);
await run();
const first = html, count = answers.length;
if (answers[1]) await answers[1]();  // "On purpose" for the first one
const last = html, after = answers.length;
links[0]?.click();
const [note] = (await sdk.comments.list()).comments;
if (note) await sdk.comments.resolve(note.id, { delete: true });
await run();
const back = answers.length;
fs.writeFileSync(process.env.RULES, "{ no");
await run();
console.log(JSON.stringify({ opened, back, damaged: html, hidden, first, count, after, last, said }));
process.exit(0);
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
@pytest.mark.parametrize("rules, shown", [(STORY, True), (None, False)])
def test_the_list_in_chronicler(tmp_path: Path, rules: object, shown: bool) -> None:
    project(tmp_path, STORY_FILES, rules).close()
    srv = create_server(port=0, workspace=tmp_path / "ws", backend="http://127.0.0.1:9", state_dir=tmp_path / "s", floor_path=tmp_path / "f.json")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        env = dict(os.environ, BASE=base, RULES=str(tmp_path / "ws/.kvstudio/class.json"), TOKEN=srv.kernel.guardrails.human_token, ROOT=Path(__file__).resolve().parents[1].as_uri())
        got = subprocess.run(["node", "--input-type=module", "-e", PAGE], env=env, capture_output=True, text=True, timeout=60)
        assert got.returncode == 0, got.stderr
        with pytest.raises(urllib.error.HTTPError) as no:  # without the person's token
            urllib.request.urlopen(urllib.request.Request(f"{base}/api/studio/checks/run", b"{}", {"Content-Type": "application/json"}))
        assert no.value.code == 403
    finally:
        srv.shutdown()
        srv.kernel.close()
    out = json.loads(got.stdout.splitlines()[-1])
    assert out["hidden"] is not shown and out["said"] == []
    assert (out["count"], out["after"]) == ((12, 9) if shown else (0, 0))
    assert ("&quot;Bob&quot; fits no file" in out["first"]) is shown and ("found nothing new" in out["last"]) is not shown
    assert out["opened"] == (["binder", "scenes/three.md"] if shown else []) and out["back"] == (12 if shown else 0)
    assert "class.json is not used" in out["damaged"]


def test_a_check_speaks_in_the_words_of_the_project(tmp_path: Path) -> None:
    said = {"unknown": "{name} has no sheet. {weird} {0}", "missing": "Through  whose\neyes?", "alone": "x" * 500, "early": "Pays {file} too soon"}
    plain = project(tmp_path / "plain", STORY_FILES, STORY)
    own = project(tmp_path / "own", STORY_FILES, {**STORY, "checks": [{**c, "say": said[c["form"]]} for c in STORY["checks"]]})
    try:
        before, after = plain.check_project()["findings"], own.check_project()["findings"]
    finally:
        plain.close()
        own.close()
    text = {f["form"]: f["text"] for f in after}
    assert text == {"unknown": "Bob has no sheet. {weird} {0}", "missing": "Through whose eyes?", "alone": "x" * 160,
                    "early": "Pays promises/the_letter.md too soon"}
    assert [(f["note"], f["quote"], f["check"]) for f in before] == [(f["note"], f["quote"], f["check"]) for f in after]

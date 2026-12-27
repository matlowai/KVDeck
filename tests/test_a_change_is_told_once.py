"""What the agent changed stood in up to five places of the page at once. Now the open list "Changes" says it alone. CPU only."""
from __future__ import annotations

import json

import pytest

from kvlink import git_safe
from test_first_place import node as page_node
from test_page_first_round import needs_node
from test_page_second_round import EDIT
from test_undo_of_a_run import call, kernel, run  # noqa: F401


def test_the_row_above_the_box_says_nothing_when_nothing_changed() -> None:
    got = page_node("""const { buildPreComposerBarState: bar } = await import(process.argv[1]);
      const git = { is_git_repo: true, files_changed: 3, insertions: 9, deletions: 1 }, on = { layoutMode: "engineering" }, some = ({ show, files }) => [show, files];
      const works = { git, background_tasks: { running_count: 1 } };
      console.log(JSON.stringify([bar({ git }, on), bar(works, on), bar({ git: { is_git_repo: true, files_changed: 0 } }, on)].map(some)));""", "overview_hud.js")
    assert got == [[True, True], [True, True], [False, False]]


def test_the_list_has_the_way_back_for_the_whole_run() -> None:
    got = page_node(r"""
      const { createAgentFiles } = await import(process.argv[1]); const { createChanges } = await import(process.argv[1].replace("agent_files", "changes"));
      const on = [], did = [], list = { scrollTop: 0, innerHTML: "", querySelector: () => null }, parts = { ".change-list": list, ".change-file": {} };
      const host = { isConnected: true, querySelector: (q) => parts[q], addEventListener: (_, f) => on.push(f) };
      const changes = createChanges({ say() {}, call: async (url) => (url.includes("git") ? { files: [], branch: "" } : { files: [], read: [], works: false }) });
      const f = createAgentFiles({ changes, pane: { show: (t) => t.meta.show(host), close() {}, shown: () => true }, edit() {}, diffIn: () => ({ show() {}, clear() {}, line: () => 1 }) });
      const press = (dataset) => { const target = { closest: () => ({ dataset }), disabled: false }; on.forEach((fn) => fn({ target })); }, tick = () => new Promise((r) => setTimeout(r, 5));
      f.open(); f.setRuns([{ text: "The agent changed <a>.js.", button: "Undo all of it", run: async () => did.push("undo"), close: async () => did.push("close") }]);
      const html = list.innerHTML; press({ run: "0" }); await tick(); press({ runClose: "0" }); await tick();
      console.log(JSON.stringify({ html, did, after: list.innerHTML.includes("Undo all of it") }));""", "agent_files.js")
    assert "The agent changed &lt;a&gt;.js." in got["html"] and got["html"].index("Undo all of it") < got["html"].index("By the agent")
    assert got["did"] == ["undo", "close"] and not got["after"]


# --- what a command made and Git ignores ---

BUILD = "mkdir -p out && echo 1 > out/a.js && echo 1 > out/b.js && echo new > made.txt"


@pytest.fixture
def ignoring(kernel):  # noqa: F811
    root = kernel.workspace_root
    (root / ".gitignore").write_text("out/\nlocal.txt\n")
    (root / "local.txt").write_text("1\n")
    git_safe.new(root, "start", {f"GIT_{who}_{what}": v for who in ("AUTHOR", "COMMITTER") for what, v in (("NAME", "sam"), ("EMAIL", "s@example.com"))})
    return kernel


def aside(k) -> dict:
    return {f["path"]: bool(f.get("aside")) for f in k.agent_runs.waiting()["files"]}


def line(k) -> list:
    return [n["text"] for n in k.agent_runs.notices()]


def test_a_build_that_git_ignores_stands_aside(ignoring) -> None:
    run(ignoring, EDIT, call("run_command", command=BUILD))
    assert aside(ignoring) == {"src/a.py": False, "made.txt": False, "out/a.js": True, "out/b.js": True}
    assert line(ignoring) == ["The agent changed src/a.py and made made.txt."]
    run(ignoring, call("edit_file", path="src/a.py", old_text="A = 2", new_text="A = 3"), call("run_command", command="echo 2 > out/a.js"))  # built again: still nobody's work
    assert line(ignoring)[0] == "The agent changed src/a.py." and aside(ignoring)["out/a.js"]


def test_an_ignored_file_that_was_there_before_is_told(ignoring) -> None:
    run(ignoring, call("run_command", command="echo 2 > local.txt"))
    assert aside(ignoring) == {"local.txt": False} and line(ignoring) == ["The agent changed local.txt."]


def test_an_ignored_file_that_the_agent_wrote_itself_is_told(ignoring) -> None:
    run(ignoring, call("write_file", path="out/by_hand.js", content="1\n"))
    assert aside(ignoring) == {"out/by_hand.js": False} and line(ignoring) == ["The agent made out/by_hand.js."]


def test_without_git_all_is_told(kernel) -> None:  # noqa: F811
    run(kernel, call("run_command", command=BUILD))
    assert not any(aside(kernel).values()) and len(aside(kernel)) == 3


@needs_node
def test_the_list_counts_and_opens_what_the_agent_edited() -> None:
    got = page_node(r"""
      const { createChanges, changesHtml } = await import(process.argv[1]); const { createAgentFiles } = await import(process.argv[1].replace("changes.js", "agent_files.js"));
      const row = (path, command, aside) => ({ path, was: "", new: false, gone: false, held: "", added: 1, removed: 0, command, aside });
      const files = [row("out/a.js", true, true), row("made.txt", true), row("src/a.py", false)], shown = [];
      const changes = createChanges({ say() {}, call: async (url) => (url.includes("git") ? { files: [], branch: "" } : { files, read: [], works: false }) });
      const parts = { ".change-list": { scrollTop: 0, innerHTML: "", querySelector: () => null }, ".change-file": {} }, host = { isConnected: true, querySelector: (q) => parts[q], addEventListener() {} };
      const f = createAgentFiles({ changes, pane: { show: (t) => t.meta.show(host), close() {}, shown: () => true }, edit() {}, diffIn: () => ({ show: (p) => shown.push(p), clear() {}, line: () => 1 }) });
      f.open(); f.wrote(["out/a.js"]); await new Promise((r) => setTimeout(r, 5));
      const html = changesHtml(changes); console.log(JSON.stringify([changes.count(), shown.at(-1), html.includes("By the agent (2)"), html.includes("Git ignores them (1)"), html.indexOf("src/a.py") < html.indexOf("made.txt")]));""", "changes.js")
    assert got == [2, "src/a.py", True, True, True]


@needs_node
@pytest.mark.parametrize("text, html", [
    ("**The ship is the *Daniel Boley*, and more**", "<strong>The ship is the <em>Daniel Boley</em>, and more</strong>"), ("**a** b **c**", "<strong>a</strong> b <strong>c</strong>"),
    ("_The Petrel_", "<em>The Petrel</em>"), ("a_b_c and __init__.py", "a_b_c and __init__.py"), ("2*3*4 **a", "2*3*4 **a"), ("`_x_`", "<code>_x_</code>"),
])
def test_marks_inside_marks(text: str, html: str) -> None:
    assert page_node("const { answerHtml } = await import(process.argv[1]); console.log(JSON.stringify(answerHtml(" + json.dumps(text) + ")));", "answer_text.js") == f"<p>{html}</p>"

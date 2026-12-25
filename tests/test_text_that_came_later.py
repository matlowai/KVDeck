"""A text that somebody else wrote in the meantime is not written over: by Undo, by Save in an open editor, by an agent.

And in all ordinary cases nothing is asked and nothing is refused. CPU only; the pages' code runs in node with the real server.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from kvlink.studio import second_try
from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.kernel import RevisionConflictError, StudioKernel, _content_hash
from test_cut_from_editor import web  # noqa: F401
from test_renamed_files import make
from test_second_try import call, model, turn

ROOT = Path(__file__).resolve().parents[1]
OLD = "# Pier\n\n" + "".join(f"Line {i} of the scene at the pier.\n" for i in range(12))
MINE, THEIRS = OLD + "My line.\n", OLD + "Their line.\n"


@pytest.fixture
def k(tmp_path: Path):
    (tmp_path / "ws").mkdir()
    for name, text in {"a.md": OLD, "store.py": "def load(x):\n    return x\n", "main.py": "import store\n\nprint(store.load(1))\n"}.items():
        (tmp_path / "ws" / name).write_text(text)
    kernel = make(tmp_path / "ws", tmp_path / "state")
    for name in ("a.md", "store.py", "main.py"):
        kernel.index_file(name, (kernel.workspace_root / name).read_text())
    yield kernel
    kernel.close()


@pytest.fixture
def box(k) -> CodingToolbox:
    return CodingToolbox(k, mode="kv_os", auto_approve_writes=True, auto_approve_commands=True)


def there(k: StudioKernel, name: str = "a.md") -> str:
    return (k.workspace_root / name).read_text()


def put(k: StudioKernel, text: str, name: str = "a.md") -> None:
    (k.workspace_root / name).write_text(text)


def all_files(k: StudioKernel) -> dict[str, str]:
    return {p.name: p.read_text() for p in k.workspace_root.iterdir() if p.is_file()}


# --- Undo -----------------------------------------------------------------------------------------

STEPS = {
    "save": lambda k: k.write_file("a.md", MINE),
    "many": lambda k: k.commit_files([{"path": "a.md", "content": MINE}, {"path": "store.py", "content": "x = 1\n"}]),
    "split": lambda k: k.split_file("a.md", 60, new_path="b.md"),
    "agent": lambda k: CodingToolbox(k, auto_approve_writes=True).edit_file(path="a.md", old_text="Line 3", new_text="Row 3"),
}


@pytest.mark.parametrize("step", STEPS)
def test_undo_leaves_a_later_text_alone(k, step: str) -> None:
    STEPS[step](k)
    after = all_files(k)
    put(k, THEIRS)
    no = k.undo_event()
    assert no["code"] == "CHANGED_SINCE" and no["error"].startswith("a.md was changed after this step, so Undo leaves it ")
    assert all_files(k) == {**after, "a.md": THEIRS}  # of several files none
    put(k, after["a.md"])
    assert k.undo_event()["ok"] and there(k) == OLD and not (k.workspace_root / "b.md").exists()


def test_undo_leaves_the_second_half_of_a_split_alone(k) -> None:
    STEPS["split"](k)
    put(k, "An hour of work.\n", "b.md")
    assert k.undo_event()["code"] == "CHANGED_SINCE" and there(k, "b.md") == "An hour of work.\n" and there(k) != OLD


def test_undo_does_not_make_a_renamed_file_again(k) -> None:
    k.write_file("a.md", MINE)
    os.rename(k.workspace_root / "a.md", k.workspace_root / "pier.md")
    assert k.undo_event()["error"] == "a.md was deleted or renamed after this step, so Undo leaves it as it is. There is no other step to undo."
    assert not (k.workspace_root / "a.md").exists() and there(k, "pier.md") == MINE


FORMAT = "sed -i 's/ of the/  of  the/' a.md"


def agent_edit(box: CodingToolbox, old: str, new: str) -> None:
    assert box.execute("edit_file", {"path": "a.md", "old_text": old, "new_text": new})["ok"]


@pytest.mark.parametrize("command, left", [(FORMAT, "  of  the"), ("rm a.md", None), ("true", " of the"), (FORMAT + "; false", "  of  the")])
def test_what_the_agents_command_did_to_its_edit_goes_with_it(k, box, command: str, left) -> None:
    agent_edit(box, "Line 3", "Row 3")
    box.execute("run_command", {"command": command})
    assert (k.workspace_root / "a.md").exists() is (left is not None) and (left is None or left in there(k))
    assert k.undo_event()["ok"] and there(k) == OLD
    assert k.undo_event()["error"] == "No undoable event found"


def test_a_foreign_change_before_the_command_is_not_taken_along(k, box) -> None:
    agent_edit(box, "Line 3", "Row 3")
    put(k, there(k) + "Their line.\n")
    before = there(k)
    box.execute("run_command", {"command": FORMAT})
    assert "  of  the" in there(k) and k.undo_event()["ok"] and there(k) == before  # only what the command did
    assert "Their line." in before and k.undo_event()["code"] == "CHANGED_SINCE" and there(k) == before


def test_a_foreign_change_after_the_command_is_not_taken_along(k, box) -> None:
    agent_edit(box, "Line 3", "Row 3")
    box.execute("run_command", {"command": FORMAT})
    put(k, there(k) + "Their line.\n")
    assert k.undo_event()["code"] == "CHANGED_SINCE" and "Their line." in there(k)


@pytest.mark.parametrize("between", [False, True])
def test_two_edits_and_a_formatter_go_back_one_by_one(k, box, between: bool) -> None:
    agent_edit(box, "Line 3", "Row 3")
    if between:
        box.execute("run_command", {"command": FORMAT})
    first = there(k)
    agent_edit(box, "Line 5", "Row 5")
    box.execute("run_command", {"command": FORMAT + "; echo formatted >> a.md"})
    assert k.undo_event()["ok"] and there(k) == first
    assert k.undo_event()["ok"] and there(k) == OLD


def test_a_save_in_studio_while_the_command_runs_keeps_its_own_step(k, box) -> None:
    agent_edit(box, "Line 3", "Row 3")
    agents, steps = there(k), k.steps_that_stand()
    k.write_file("a.md", MINE)
    k.command_belongs_to(steps)
    assert k.undo_event()["ok"] and there(k) == agents
    assert k.undo_event()["ok"] and there(k) == OLD


@pytest.mark.parametrize("second", ["off", "on"])
def test_a_whole_run_with_a_formatter_can_be_taken_back(k, second: str) -> None:
    k.update_studio_config({"second_try": second})
    k.undo_stack.clear()
    model(k, call("edit_file", path="a.md", old_text="Line 3", new_text="Row 3"), call("run_command", command=FORMAT), "Done.")
    turn(k)
    assert "Row 3  of  the" in there(k)
    while k.undo_event()["ok"]:
        pass
    assert there(k) == OLD


def test_the_sentence_of_undo_is_true(k) -> None:
    """How many files are left alone, only those not named before, and whether the next press goes on."""
    k.write_file("a.md", "0\n")
    k.write_file("store.py", "x = 0\n")
    k.write_file("main.py", "y = 0\n")
    k.write_file("a.md", "1\n")
    k.commit_files([{"path": "store.py", "content": "x = 1\n"}, {"path": "new.py", "content": "z = 1\n"}])
    for name in ("a.md", "store.py"):
        put(k, "theirs\n", name)
    one = k.undo_event(k.undo_stack[0]["id"])  # asked for by itself: nothing about a step before
    assert one["error"] == "a.md was changed after this step, so Undo leaves it as it is."
    assert k.undo_event()["error"] == "store.py was changed after this step, so Undo leaves it and 2 more as they are. Press Undo again for the step before."
    assert k.undo_event()["ok"] and "print" in there(k, "main.py")
    k.write_file("last.py", "a = 1\n")
    last = k.undo_event()  # this one, and after it the first save of store.py, which was not reached before
    assert last["ok"] and k.undo_event()["error"] == "store.py was changed after this step, so Undo leaves it as it is. There is no other step to undo."
    assert k.undo_event()["error"] == "No undoable event found"
    assert there(k) == there(k, "store.py") == "theirs\n"


def test_a_new_file_that_was_written_in_stays(k) -> None:
    k.write_file("new.md", "One.\n")
    put(k, "One.\nTwo.\n", "new.md")
    assert not k.undo_event()["ok"] and there(k, "new.md") == "One.\nTwo.\n"


def test_undo_in_the_ordinary_case_goes_back_step_by_step(k) -> None:
    for i in range(3):
        k.write_file("a.md", OLD + f"{i}\n")
    assert [(k.undo_event()["ok"], there(k)) for _ in range(3)] == [(True, OLD + "1\n"), (True, OLD + "0\n"), (True, OLD)]
    assert k.undo_event()["error"] == "No undoable event found"


def test_a_change_in_the_very_moment_of_undo(k, monkeypatch) -> None:
    k.write_file("a.md", MINE)
    real = Path.write_bytes

    def late(self, data):  # after the check, while the new text is being written beside the file
        put(k, THEIRS)
        return real(self, data)

    monkeypatch.setattr(Path, "write_bytes", late)
    assert k.undo_event()["code"] == "CHANGED_SINCE" and there(k) == THEIRS and not list(k.workspace_root.glob("*.tmp"))


@pytest.mark.parametrize("save", [
    lambda k: k.write_file("a.md", MINE), lambda k: k.write_file("a.md", MINE, expected_hash=_content_hash(OLD)),
    lambda k: k.commit_files([{"path": "store.py", "content": "x = 1\n"}, {"path": "a.md", "content": MINE, "expected_hash": _content_hash(OLD)}]),
    lambda k: k.split_file("a.md", 60, new_path="b.md"),
])
def test_a_change_in_the_very_moment_of_a_save(k, monkeypatch, save) -> None:
    real, store = Path.write_bytes, there(k, "store.py")

    def late(self, data):
        if "a.md" in self.name:
            put(k, THEIRS)
        return real(self, data)

    monkeypatch.setattr(Path, "write_bytes", late)
    with pytest.raises(RevisionConflictError):
        save(k)
    assert there(k) == THEIRS and there(k, "store.py") == store and not list(k.workspace_root.glob("*.tmp")) and not k.undo_stack and not (k.workspace_root / "b.md").exists()


@pytest.mark.parametrize("step", ["save", "many", "split"])
def test_a_step_without_a_note_of_what_it_wrote(k, step: str) -> None:
    """It can still be taken back, and what stood there is a step of its own."""
    STEPS[step](k)
    del k.undo_stack[-1]["revert"]["wrote"]
    put(k, THEIRS)
    back = k.undo_event()
    assert back["ok"] and there(k) == OLD and "The next Undo brings back what stood there" in back["label"]
    assert k.undo_event()["ok"] and there(k) == THEIRS


def test_links_follow_undo(k) -> None:
    def links() -> set:
        name = {e.id: e.uri[7:] for e in k.graph.entities.values()}
        return {(name[e.from_id], name[e.to_id]) for e in k.graph.edges if e.rel != "contains"}

    before = links()
    assert ("main.py", "store.py") in before
    k.write_file("main.py", "print('nothing to import')\n")
    assert not links()
    k.undo_event()
    assert links() == before
    k.commit_files([{"path": "main.py", "content": "print('nothing to import')\n"}])
    k.undo_event()
    assert links() == before
    k.write_file("two.py", "import store\n")
    k.undo_event()
    assert links() == before


def test_undo_of_a_closed_note_keeps_the_notes_that_came_later(k) -> None:
    one = k.add_comment("a.md", "Too much rain", actor="human")["id"]
    k.resolve_comment(one)
    k.add_comment("a.md", "And no boats", actor="human")
    assert k.undo_event()["ok"]
    # sorted: notes made in the same millisecond stand in any order
    assert sorted((c["text"], c["resolved"]) for c in k.list_comments(actor="human")) == [("And no boats", False), ("Too much rain", False)]
    k.resolve_comment(one, delete=True)
    k.undo_event()
    assert sorted(c["text"] for c in k.list_comments(actor="human")) == ["And no boats", "Too much rain"]


# --- An agent that writes a whole file --------------------------------------------------------------

def whole(box: CodingToolbox, text: str = OLD + "Agent.\n", path: str = "a.md") -> dict:
    return box.execute("write_file", {"path": path, "content": text})


def test_a_whole_file_over_a_change_that_the_agent_has_not_seen(k, box) -> None:
    box.execute("read_file", {"path": "a.md"})
    put(k, THEIRS)
    for _ in range(2):  # asking again does not help
        no = whole(box)
        assert not no["ok"] and "changed after you last read it" in no["error"] and "Read the file again" in no["error"] and there(k) == THEIRS
    box.execute("read_file", {"path": "a.md"})
    assert whole(box, THEIRS + "Agent.\n")["ok"] and there(k) == THEIRS + "Agent.\n"


def test_a_change_beside_the_agents_own_edit_is_not_forgotten(k, box) -> None:
    box.execute("read_file", {"path": "a.md"})
    put(k, THEIRS)
    edit = box.execute("edit_file", {"path": "a.md", "old_text": "Line 3", "new_text": "Row 3"})
    assert edit["ok"] and not whole(box)["ok"] and "Their line." in there(k)


def test_a_person_saves_in_studio_while_the_agent_works_with_the_loaded_file(k, box) -> None:
    k.mount_file("a.md")
    box.knows_what_is_loaded()
    k.write_file("a.md", MINE)
    assert "changed after you last read it" in whole(box)["error"] and there(k) == MINE


@pytest.mark.parametrize("mode, loaded", [("kv_os", True), ("kv_os", False), ("legacy", False)])
def test_in_a_whole_run_the_model_is_told_and_reads_again(k, mode: str, loaded: bool) -> None:
    def write(text: str) -> str:
        return call("write_file", path="a.md", content=text)

    if loaded:
        k.mount_file("a.md")
    first = [] if loaded else [call("read_file", path="a.md")]
    sent = model(k, *first, lambda: put(k, THEIRS) or write(OLD + "Agent.\n"), call("read_file", path="a.md"), write(THEIRS + "Agent.\n"), "Done.")
    turn(k, context_mode=mode)
    assert there(k) == THEIRS + "Agent.\n"
    told = ["a.md changed after you last read it" in json.dumps(m) for m in sent]
    assert told[: len(first) + 2] == [False] * (len(first) + 1) + [True] and "Their line." in json.dumps(sent[len(first) + 2])


def test_nobody_is_asked_for_a_yes_to_a_write_that_is_refused(k) -> None:
    asked = []
    k.request_tool_approval_blocking = lambda tool, args, **_: asked.append(args) or True
    box = CodingToolbox(k, interactive_approvals=True)
    box.execute("read_file", {"path": "main.py"})
    put(k, "import store  # theirs\n", "main.py")
    assert not whole(box, "x = 1\n", "main.py")["ok"] and not asked


@pytest.mark.parametrize("before", [
    lambda k, b: None,  # never read
    lambda k, b: b.execute("read_file", {"path": "a.md"}),
    lambda k, b: (b.execute("read_file", {"path": "a.md"}), whole(b, MINE)),
    lambda k, b: (b.execute("read_file", {"path": "a.md"}), b.execute("edit_file", {"path": "a.md", "old_text": "Line 3", "new_text": "Row 3"})),
    lambda k, b: (b.execute("read_file", {"path": "a.md"}), b.execute("run_command", {"command": "sed -i 's/ of the/  of  the/' a.md"})),  # as a formatter
    lambda k, b: (whole(b, "def f( a ):\n  return a\n", "f.py"), b.execute("run_command", {"command": "sed -i 's/( a )/(a)/' f.py && rm a.md"})),
    lambda k, b: (b.execute("read_file", {"path": "a.md"}), b.execute("run_command", {"command": "mv a.md x && echo new > a.md"})),
    lambda k, b: (b.execute("read_file", {"path": "a.md"}), os.utime(k.workspace_root / "a.md", (5, 5))),
    lambda k, b: (k.mount_file("a.md"), b.knows_what_is_loaded(), b.execute("run_command", {"command": "echo more >> a.md"})),
    lambda k, b: (put(k, OLD.replace("\n", "\r\n")), b.execute("read_file", {"path": "a.md"}), whole(b, MINE)),
    lambda k, b: ((k.workspace_root / "a.md").write_bytes(b"\xef\xbb\xbfodd \xff\n"), b.execute("read_file", {"path": "a.md"}), whole(b, MINE)),
])
def test_an_agents_own_changes_do_not_stand_in_its_way(k, box, before) -> None:
    before(k, box)
    for text in (OLD + "Agent.\n", "short\n"):
        assert whole(box, text)["ok"] and there(k).replace("\ufeff", "") == text
    assert whole(box, "x = 1\n", "f.py")["ok"]


def test_a_formatter_over_a_file_with_somebody_elses_change(k, box) -> None:
    box.execute("read_file", {"path": "a.md"})
    put(k, THEIRS)
    box.execute("run_command", {"command": "echo formatted >> a.md"})
    assert not whole(box)["ok"] and "Their line." in there(k)


def test_the_second_try_may_write_what_was_set_back(k, box) -> None:
    box.log = second_try.RunLog(box)
    box.execute("read_file", {"path": "a.md"})
    whole(box)
    box.log.set_aside("t")
    assert there(k) == OLD and whole(box, MINE)["ok"]
    box.log.let_go()


# --- Save in an open editor -------------------------------------------------------------------------

PAGE = r"""
import fs from "node:fs";
const { BASE, TOKEN, ROOT, WS, SKIN, WHAT } = process.env;
globalThis.window = { __STUDIO_HUMAN_TOKEN__: TOKEN, location: { origin: BASE } };
class El {
  constructor() { this.kids = []; this.on = {}; this.hidden = true; this.textContent = ""; }
  replaceChildren(...k) { this.kids = k; }
  get firstChild() { return this.kids[0]; }
  addEventListener(n, f) { this.on[n] = f; }
  dispatchEvent(e) { this.on[e.type]?.(e); }
}
globalThis.document = { getElementById: () => null, querySelector: () => null, addEventListener() {}, documentElement: { dataset: {} }, createElement: () => new El() };
globalThis.localStorage = { getItem: () => null, setItem() {} };
const real = fetch, sent = [];
globalThis.fetch = (url, init = {}) => { if (init.method === "PUT") sent.push(JSON.parse(init.body)); return real(BASE + url, { ...init, headers: { ...init.headers, Origin: BASE } }); };
const { createSkinSdkShim } = await import(ROOT + "/studio_v2/modules/skin_sdk_shim.js");
const { mountSaveConflict } = await import("data:text/javascript," + encodeURIComponent(fs.readFileSync(ROOT + "/studio/save_conflict.js", "utf8")));
const { sdk } = createSkinSdkShim({ state: { studioState: {} } });
sdk.refreshState = async () => {};
const host = new El(), textarea = Object.assign(new El(), { value: "", classList: { toggle() {} } }), statusLeft = {};
const container = { querySelector: (q) => (q.includes("save-conflict") ? host : null) };
const setStatus = (t) => { statusLeft.textContent = t; }, nothing = () => {}, later = async () => {};
const skin = fs.readFileSync(ROOT + `/studio/skins/${SKIN}/skin.js`, "utf8");
const cut = (a, b) => skin.slice(skin.indexOf(a), skin.indexOf(b, skin.indexOf(a)));
const guard = cut("  const saveConflict = ", "\n\n");
const page = SKIN === "code_ide"
  ? new Function("mountSaveConflict", "container", "textarea", "statusLeft", "sdk", "nothing",
      `let currentFile = null, highlightRange, activeTab = "editor"; const updateEditorHeader = nothing, renderGutter = nothing, refreshPreview = nothing, setWrap = nothing, box = null;
      const undoHere = { opened() {}, saved() {} };  // has its own tests
      ${guard}\n${cut("  async function openFile", "  async function exciseSelection")}
      return { open: openFile, save: saveCurrentFile, file: () => currentFile };`)(mountSaveConflict, container, textarea, statusLeft, sdk, nothing)
  : new Function("mountSaveConflict", "container", "textarea", "setStatus", "sdk", "nothing", "later",
      `let currentScene = null, highlightInfo, proseMode = "single", inspectorCollapsed, currentSceneComments = []; const docMetaCache = new Map();
      const showScenesList = nothing, renderHighlightBanner = nothing, updateProseStageVisibility = nothing, syncFrontmatterInspectorFromText = nothing,
        updateProseStats = nothing, loadCommentsForCurrentScene = later, parseFrontmatter = () => ({}), onPhone = () => false, updateHeader = nothing,
        renderBinderList = nothing, scanManuscriptWorkspace = later;
      const undoHere = { opened() {}, saved() {} };  // has its own tests
      ${guard}\n${cut("  async function openScene", "  function renderHighlightBanner")}
      return { open: openScene, save: saveCurrentScene, file: () => currentScene };`)(mountSaveConflict, container, textarea, setStatus, sdk, nothing, later);
const disk = (n = "a.md") => { try { return fs.readFileSync(`${WS}/${n}`, "utf8"); } catch { return null; } };
const line = () => (host.hidden ? null : host.kids[0].textContent), buttons = () => (host.hidden ? [] : host.kids.slice(1).map((b) => b.textContent));
const click = async (label) => { await host.kids.slice(1).find((b) => b.textContent.startsWith(label)).on.click(); await new Promise((r) => setTimeout(r, 50)); };
const undo = async () => (await (await fetch("/api/studio/undo", { method: "POST", headers: { "Content-Type": "application/json", "X-Studio-Human-Token": TOKEN }, body: "{}" })).json()).ok;
const out = {};
await page.open("a.md");
const old = textarea.value;
await eval(`(async () => { ${WHAT} })()`);
console.log(JSON.stringify(out));
process.exit(0);
"""


@pytest.fixture(params=["code_ide", "chronicler"])
def page(request, web):  # noqa: F811
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    root = web.k.workspace_root
    (root / "a.md").write_text(OLD)
    web.k.index_file("a.md", OLD)

    def run(what: str) -> dict:
        env = {"PATH": os.environ["PATH"], "BASE": web.url, "TOKEN": web.token, "ROOT": str(ROOT), "WS": str(root), "SKIN": request.param, "WHAT": what}
        done = subprocess.run(["node", "--input-type=module", "-e", PAGE], env=env, capture_output=True, text=True, timeout=60)
        assert done.returncode == 0, done.stderr[-2000:]
        return json.loads(done.stdout.splitlines()[-1])

    return run


def test_saving_in_the_ordinary_case_asks_nothing(page) -> None:
    out = page("""
      const lines = [];
      for (const t of ["1", "2"]) { textarea.value = old + t; await page.save(); lines.push(line()); }
      textarea.value = old + "3"; const one = page.save(); textarea.value = old + "4"; await Promise.all([one, page.save()]);  // quickly one after the other
      fs.utimesSync(`${WS}/a.md`, 5, 5); textarea.value = old + "5"; await page.save(); lines.push(line());
      fs.writeFileSync(`${WS}/a.md`, old + "6"); textarea.value = old + "6"; await page.save(); lines.push(line());  // the same text already stands there
      Object.assign(out, { lines, disk: disk() === old + "6", hashes: sent.every((b) => b.expected_hash && b.expected_revision === null), status: statusLeft.textContent });""")
    assert out["lines"] == [None] * 4 and out["disk"] and out["hashes"] and "Saved a.md" in out["status"]


def test_the_file_changed_outside_and_mine_is_kept(page) -> None:
    out = page("""
      fs.writeFileSync(`${WS}/a.md`, "theirs"); textarea.value = "mine"; await page.save();
      Object.assign(out, { disk: disk(), typed: textarea.value, line: line(), buttons: buttons() });
      await page.save(); out.again = disk();
      await click("Keep mine"); out.kept = [disk(), line()];
      textarea.value = "mine 2"; await page.save(); out.next = [disk(), line()];
      await undo(); await undo(); out.undone = disk();""")
    assert out["disk"] == out["again"] == "theirs" and out["typed"] == "mine" and out["buttons"] == ["Load the text from disk", "Keep mine"]
    assert out["line"] == "Not saved: a.md was changed outside this editor. Your text is still here."
    assert out["kept"] == ["mine", None] and out["next"] == ["mine 2", None] and out["undone"] == "theirs"


def test_the_file_changed_outside_and_is_loaded(page) -> None:
    out = page("""
      fs.writeFileSync(`${WS}/a.md`, "theirs"); textarea.value = "mine"; await page.save();
      await click("Load the text"); out.loaded = [textarea.value, disk(), buttons()];
      await click("Show my text again"); out.back = textarea.value;
      await click("Show the one"); out.forth = textarea.value;
      textarea.value += " and more"; await page.save(); out.saved = [disk(), line()];""")
    assert out["loaded"] == ["theirs", "theirs", ["Show my text again", "Drop my text"]] and out["back"] == "mine" and out["forth"] == "theirs"
    assert out["saved"] == ["theirs and more", None]


def test_it_changes_once_more_before_the_answer(page) -> None:
    out = page("""
      fs.writeFileSync(`${WS}/a.md`, "theirs"); textarea.value = "mine"; await page.save();
      fs.writeFileSync(`${WS}/a.md`, "theirs 2"); await click("Keep mine"); out.first = [disk(), buttons().length];
      await click("Keep mine"); out.then = disk();""")
    assert out == {"first": ["theirs 2", 2], "then": "mine"}


def test_the_file_was_renamed_outside(page) -> None:
    out = page("""
      fs.renameSync(`${WS}/a.md`, `${WS}/pier.md`); textarea.value = "mine"; await page.save();
      Object.assign(out, { made: disk(), typed: textarea.value, line: line(), buttons: buttons() });
      await click("Save as pier.md"); out.then = [disk(), disk("pier.md"), page.file().path, line()];
      textarea.value = "mine 2"; await page.save(); out.next = disk("pier.md");""")
    assert out["made"] is None and out["typed"] == "mine" and out["buttons"] == ["Save as pier.md", "Make a.md again"]
    assert out["line"] == "Not saved: a.md is pier.md now. Your text is still here."
    assert out["then"] == [None, "mine", "pier.md", None] and out["next"] == "mine 2"


@pytest.mark.parametrize("indexed", [True, False])
@pytest.mark.parametrize("answer", ["Keep mine", "Load the text"])
def test_the_file_was_renamed_and_changed_outside(web, page, indexed: bool, answer: str) -> None:  # noqa: F811
    text = "The ferry came in late, long after the last lamps on the quay had gone out.\nMara waited.\n"  # no heading that Studio could go by
    if indexed:
        web.k.index_file("a.md", OLD)
    else:
        web.k.graph.remove_entity(web.k.graph.ensure_file_entity("a.md")["id"])
        put(web.k, text)
    out = page("""
      const more = "Their line.\\n";
      fs.renameSync(`${WS}/a.md`, `${WS}/pier.md`); fs.appendFileSync(`${WS}/pier.md`, more);
      textarea.value = old + " Mine."; await page.save();
      Object.assign(out, { made: disk(), line: line(), buttons: buttons() });
      await click("%s"); out.then = [disk(), disk("pier.md") === old + more, disk("pier.md") === old + " Mine.", textarea.value === old + more, page.file().path];
      out.buttons2 = buttons();
      if ("%s" === "Keep mine") { await undo(); out.back = disk("pier.md") === old + more; }""" % (answer, answer))
    assert out["made"] is None and out["buttons"] == ["Load the text from disk", "Keep mine"]
    assert out["line"] == "Not saved: a.md is pier.md now, and was changed there. Your text is still here."
    if answer == "Keep mine":
        assert out["then"] == [None, False, True, False, "pier.md"] and out["buttons2"] == [] and out["back"]
    else:
        assert out["then"] == [None, True, False, True, "pier.md"] and out["buttons2"] == ["Show my text again", "Drop my text"]


@pytest.mark.parametrize("to, save_as, again", [
    ("part_two/chapter_fifteen.md", "Save as chapter_fifteen.md", "Make a.md again"), ("part_two/a.md", "Save as part_two/a.md", "Make a.md again"),
])
def test_the_buttons_are_short(page, to: str, save_as: str, again: str) -> None:
    out = page("""
      fs.mkdirSync(`${WS}/part_two`); fs.renameSync(`${WS}/a.md`, `${WS}/%s`); textarea.value = "mine"; await page.save();
      Object.assign(out, { line: line(), buttons: buttons() });""" % to)
    assert out == {"line": f"Not saved: a.md is {to} now. Your text is still here.", "buttons": [save_as, again]}


def test_the_file_was_deleted_outside(page) -> None:
    out = page("""
      fs.unlinkSync(`${WS}/a.md`); textarea.value = "mine"; await page.save();
      Object.assign(out, { made: disk(), line: line(), buttons: buttons() });
      await click("Make a.md again"); out.then = [disk(), line()];""")
    assert out["made"] is None and "is not there any more" in out["line"] and out["buttons"] == ["Make a.md again"]
    assert out["then"] == ["mine", None]


def test_a_renamed_file_that_studio_never_indexed_is_known_by_its_text(k) -> None:
    put(k, OLD + "Not in the graph.\n", "loose.md")
    was = _content_hash(there(k, "loose.md"))
    os.rename(k.workspace_root / "loose.md", k.workspace_root / "found.md")
    with pytest.raises(RevisionConflictError) as no:
        k.write_file("loose.md", "x", expected_hash=was)
    assert no.value.conflicts[0]["moved_to"] == "found.md" and no.value.conflicts[0]["current_hash"] is None


SHORT = "Rain.\n"


@pytest.mark.parametrize("how, sure", [
    ("opened", True), ("saved in Studio", True), ("not opened", False), ("deleted, and the number went to another file", False), ("two names", False),
])
def test_a_short_file_is_known_by_its_number(k, how: str, sure: bool) -> None:
    put(k, SHORT, "s.md")
    if how == "saved in Studio":
        k.write_file("s.md", SHORT + "x\n")
    elif how != "not opened":
        k.read_file("s.md", actor="human")
    was = _content_hash(there(k, "s.md"))
    os.rename(k.workspace_root / "s.md", k.workspace_root / "t.md")
    if how == "two names":
        os.link(k.workspace_root / "t.md", k.workspace_root / "u.md")
    if how.startswith("deleted"):
        put(k, "An altogether different text that somebody wrote.\n", "t.md")
    with pytest.raises(RevisionConflictError) as no:
        k.write_file("s.md", SHORT + "Mine.\n", expected_hash=was)
    assert no.value.conflicts[0].get("moved_to") == ("t.md" if sure else None) and "moved_hash" not in no.value.conflicts[0]


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_toast_stands_as_long_as_it_takes_to_read() -> None:
    done = subprocess.run(["node", "--input-type=module", "-e", """
      const times = [], here = new Set();
      globalThis.setTimeout = (_, ms) => times.push(ms);
      globalThis.document = { getElementById: () => ({ appendChild: (e) => here.add(e) }), createElement: () => ({ remove() { here.delete(this); } }) };
      const { showToast } = await import(process.env.ROOT + "/studio_v2/modules/utils.js");
      for (const n of [5, 100, 900]) showToast("x".repeat(n));
      const [first] = here; first.onclick();
      console.log(JSON.stringify([times, here.size]));"""], env={"PATH": os.environ["PATH"], "ROOT": str(ROOT)}, capture_output=True, text=True, timeout=60)
    assert json.loads(done.stdout or "null") == [[3400, 6000, 12000], 2], done.stderr[-2000:]

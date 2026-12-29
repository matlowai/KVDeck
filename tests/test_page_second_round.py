"""What the second round of real work on the page of version 2 found. CPU only, no network."""
from __future__ import annotations

from pathlib import Path

import pytest

from kvlink.studio import too_long
from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.cloud_models import beneath
from kvlink.studio.idle_work import storing
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.undo_marks import last_steps
from test_page_first_round import needs_node, node
from test_broken_off import CUT, piece, server  # noqa: F401
from test_undo_of_a_run import call, kernel, run, text  # noqa: F401

EDIT = call("edit_file", path="src/a.py", old_text="A = 1", new_text="A = 2")
NOTE = "changed on disk, read again"


def heard(k) -> list[tuple[str, dict]]:
    """Everything the page is told from now on."""
    out, tell = [], k.emit

    def emit(name, payload=None, *a, **kw):
        sent = tell(name, payload, *a, **kw)
        if sent:  # {}: many files are loaded as one step, and nobody hears of each
            out.append((name, payload or {}))
        return sent

    k.emit = emit
    return out


# --- Undo and Changes keep what an agent has written ---


def test_going_back_leaves_the_changes_of_the_agent_in_undo(kernel) -> None:  # noqa: F811
    """Going back loads every file anew. Each was a step of its own, so with many files the agent's work left the list of 80."""
    tid = kernel.active_thread_id
    run(kernel, EDIT)
    for i in range(50):
        (kernel.workspace_root / f"m{i}.txt").write_text(f"{i}\n")
        kernel.mount_file(f"m{i}.txt")
    kernel.adapter.answers = ["one"]
    list(kernel.stream_chat("hello", thread_id=tid))
    before = [e["id"] for e in kernel.undo_stack]
    told = heard(kernel)
    turns = len(kernel.threads[tid]["turns"])
    for _ in range(3):
        kernel.rewind_thread(tid, turns)
    assert [e["kind"] for e in kernel.undo_stack if e["id"] not in before] == ["thread_rewind"] * 3
    assert "src/a.py" in {f["path"] for f in kernel.agent_runs.waiting()["files"]}
    assert len([1 for name, _ in told if name in ("state_sync", "kv_mount")]) < 20  # it was one and more for each file, and the page asked for everything each time
    assert {b.get("file") for b in kernel.active_bricks} >= {f"m{i}.txt" for i in range(50)}


def test_loaded_files_push_no_change_of_a_file_out_of_undo() -> None:
    wrote = [{"kind": "file_write", "run": "r1", "id": 1}, {"kind": "multi_file_commit", "id": 2}]
    loads = [{"kind": "kv_mount", "id": 100 + i} for i in range(200)]
    kept = last_steps([*wrote, *loads])
    assert kept == [*wrote, *loads[-80:]]
    many = [{"kind": "file_write", "id": i} for i in range(100)]
    assert last_steps([*many, *loads[:5]]) == [*many[-80:], *loads[:5]]
    half = [{"kind": "file_write", "run": "r1", "id": i} for i in range(100)]
    assert last_steps(half) == half  # a run is there whole


@needs_node
def test_the_question_stands_in_the_box_while_kvdeck_goes_back() -> None:
    got = node(r"""
      const { questionInBox } = await import("./studio_v2/modules/question_back.js");
      const box = { value: "a draft", readOnly: false, dispatchEvent() {}, focus() { this.focused = true; } }, out = [];
      const see = () => out.push([box.value, box.readOnly]);
      await questionInBox(box, "Why?", async () => { see(); return true; }); see(); out.push(box.focused);
      box.value = "a draft";
      await questionInBox(box, "Why?", async () => false); see();
      await questionInBox(box, "Why?", async () => { throw new Error("no"); }).catch((e) => out.push(e.message)); see();
      console.log(JSON.stringify(out));""")
    assert got == [["Why?", True], ["Why?", False], True, ["a draft", False], "no", ["a draft", False]]


# --- the small notes ---


def notes(told) -> list[str]:
    return [p["text"] for name, p in told if name == "notice" and NOTE in p.get("text", "")]


def test_what_the_agent_writes_is_not_told_as_changed_on_disk(kernel) -> None:  # noqa: F811
    kernel.mount_file("src/a.py")
    kernel.mount_file("src/b.py")
    kernel.read_changed_files()
    told, look = heard(kernel), kernel.read_changed_files
    stream = kernel.adapter.stream_completion
    kernel.adapter.stream_completion = lambda *a, **k: (look(), stream(*a, **k))[1]  # the page asks for the state while it works
    run(kernel, EDIT, call("run_command", command="echo 'B = 3' > src/b.py"))
    look()
    assert text(kernel, "a") == "A = 2\n" and text(kernel, "b") == "B = 3\n" and notes(told) == []
    (kernel.workspace_root / "src/b.py").write_text("B = 'mine'\n")
    look()
    assert notes(told) == [f"src/b.py: {NOTE}"]
    assert kernel.agent_runs.undo_files(["src/a.py"])["ok"]
    look()
    assert text(kernel, "a") == "A = 1\n" and len(notes(told)) == 1


def test_what_somebody_else_writes_while_the_agent_works_is_told_after_it(kernel) -> None:  # noqa: F811
    kernel.mount_file("src/c.py")
    kernel.read_changed_files()
    told, stream = heard(kernel), kernel.adapter.stream_completion

    def answer(*a, **k):
        (kernel.workspace_root / "src/c.py").write_text("C = 'mine'\n")
        kernel.read_changed_files()
        assert notes(told) == []
        return stream(*a, **k)

    kernel.adapter.stream_completion = answer
    run(kernel, EDIT)
    kernel.read_changed_files()
    assert notes(told) == [f"src/c.py: {NOTE}"]


def test_the_line_after_a_run_says_one_second() -> None:
    assert "takes about 1 second. " in storing(1, 0.6) and "about 1 second. " in storing(1, 0.1) and "about 12 seconds. " in storing(3, 12.2)


def test_the_line_about_files_that_stay_out_names_three_of_many() -> None:
    """All of them stand in the fold under the answer."""
    def line(n: int) -> str:
        out = too_long.LeftOut(lambda bricks: list(bricks))
        bricks = [{"id": f"b{i}", "file": f"f{i}.py"} for i in range(n)]
        assert out.leave(too_long.TooLongError(too_long.Said(100_000, 200_000), 65_536, 400_000), bricks, lambda b: 4)
        out.bricks = {b["id"]: b for b in bricks}
        return out.line([b["file"] for b in bricks] + ["other.py"])

    assert "without 4 of 5: f0.py, f1.py, f2.py, f3.py. They stay loaded." in line(4)
    assert "without 34 of 35: f0.py, f1.py, f10.py and 31 more. They stay loaded." in line(34)


# --- an answer that breaks off in a code block ---


@pytest.mark.parametrize("written, closed", [
    ("Look:\n```python\nx = 1", "Look:\n```python\nx = 1\n```\n\nNOTE"),
    ("Look:\n~~~~\n```\nx", "Look:\n~~~~\n```\nx\n~~~~\n\nNOTE"),
    ("Look:\n```python\nx = 1\n```\nand", "Look:\n```python\nx = 1\n```\nand\n\nNOTE"),
    ("````md\n```\n````", "````md\n```\n````\n\nNOTE"),
    ("", "NOTE"),
])
def test_the_note_stands_under_the_code_and_not_in_it(written: str, closed: str) -> None:
    assert beneath(written, "NOTE") == closed


def test_a_server_that_breaks_off_in_a_code_block(server, tmp_path) -> None:  # noqa: F811
    server.replies = [piece(content="Look:\n\n```python\nx = 1\n") + CUT]
    (tmp_path / "ws").mkdir()
    k = StudioKernel(workspace_root=tmp_path / "ws", adapter=OpenAIFallbackAdapter(base_url=server.url), state_dir=tmp_path / "state")
    list(k.stream_chat("Show me", context_mode="legacy"))
    turn, = k.threads[k.active_thread_id]["turns"]
    k.close()
    assert turn["receipt"].get("broke_off") and turn["assistant"].count("```") == 2
    assert turn["assistant"].split("```")[2].startswith("\n\nThe server at ")


# --- Changes ---


def test_what_a_command_wrote_and_what_was_put_back(kernel) -> None:  # noqa: F811
    """A build wrote files, and the agent put some of them back: the lines count what is different, and Changes knows what was edited."""
    root = kernel.workspace_root
    (root / "out").mkdir()
    for i in range(6):
        (root / "out" / f"{i}.html").write_text("old\n")
    run(kernel, EDIT, call("run_command", command="for f in out/*.html; do echo new > $f; done"), call("run_command", command="for i in 0 1 2 3; do echo old > out/$i.html; done"))
    files = {f["path"]: f["command"] for f in kernel.agent_runs.waiting()["files"]}
    assert files == {"src/a.py": False, "out/4.html": True, "out/5.html": True}
    said, = [n["text"] for n in kernel.agent_runs.notices()]
    assert said == "The agent changed src/a.py, out/4.html and 1 more."
    receipt = kernel.threads[kernel.active_thread_id]["turns"][-1]["receipt"]
    assert sorted(f for e in receipt["tool_events"] for f in e.get("not_loaded") or ()) == ["out/4.html", "out/5.html"]


@needs_node
def test_edited_files_stand_before_those_of_a_command() -> None:
    got = node(r"""
      const { changesHtml, createChanges } = await import("./studio_v2/modules/changes.js");
      const row = (path, command) => ({ path, command, added: 1, removed: 0 });
      const list = (files, git = []) => ({ files: () => files, count: () => files.length, read: () => [], works: () => false, git: () => git.map((path) => ({ path, added: 1, deleted: 0, status: "M" })) });
      const a = [row("out/1.html", true), row("src/a.py", false), row("out/2.html", true)];
      const say = (html) => html.replace(/<details[^>]*data-fold="(\w+) command"( open)?>/g, "[$1$2 ").replace(/<\/details>/g, "]").match(/\[\w+( open)? |\]|data-change="[^"]+"|Written by a command \(\d+\)/g).join(" ").replace(/data-change=/g, "");
      const c = createChanges({ call: async (at) => (at.includes("git") ? null : { files: a, read: [], works: false }) });
      await c.load();
      console.log(JSON.stringify([say(changesHtml(list(a))), say(changesHtml(list(a), "agent out/2.html")), say(changesHtml(list([a[0], a[2]]))),
        say(changesHtml(list(a, ["out/1.html", "z.py"]), "", { git: true })), c.first()]));""")
    fold = 'Written by a command (2) "out/1.html" "out/2.html" ]'
    assert got == [
        f'"src/a.py" [agent  {fold}', f'"src/a.py" [agent open  {fold}', '"out/1.html" "out/2.html"',
        f'"src/a.py" [agent  {fold} "z.py" [git  Written by a command (1) "out/1.html" ]', "src/a.py",
    ]


@needs_node
def test_a_file_that_waits_for_the_person_after_a_merge_is_told_apart() -> None:
    got = node(r"""
      const { changesHtml } = await import("./studio_v2/modules/changes.js");
      const git = ["M ", "UU", "AA", "DU", "A ", " D"].map((status) => ({ path: `f${status.trim()}.py`, added: 1, deleted: 0, status }));
      const html = changesHtml({ files: () => [], count: () => 0, read: () => [], works: () => false, git: () => git }, "", { git: true });
      console.log(JSON.stringify([...html.matchAll(/data-change="f(\w+)\.py"(?:(?!<\/button>)[^])*/g)].map(([row, is]) => [is, /change-what">(\w+)/.exec(row)?.[1] || ""])));""")
    assert got == [["M", ""], ["UU", "conflict"], ["AA", "conflict"], ["DU", "conflict"], ["A", "new"], ["D", "deleted"]]


# --- what is loaded, beside the box ---


@needs_node
def test_the_words_beside_the_box() -> None:
    got = node(r"""
      const { loadedWords, roomLine } = await import("./studio_v2/modules/loaded_line.js");
      const b = [{ id: "t0", tier: "T0" }, { id: "1", file: "a.py" }, { id: "2", file: "a.py", kind: "subdoc" }, { id: "g", members: ["b.py", "c.py"] }];
      const at = (usedTokens, contextLimit, storesFiles) => roomLine({ usedTokens, contextLimit, storesFiles });
      console.log(JSON.stringify([loadedWords([]), loadedWords(b.slice(0, 2)), loadedWords(b), loadedWords(b, { without: true }),
        at(70, 100).show, at(80, 0).show, at(800, 1000, true), at(1500, 1000, false).message, at(1500, 1000, false).level]));""")
    assert got[:6] == ["No files loaded", "1 file loaded", "3 files loaded", "3 files loaded, not sent along", False, False]
    assert got[6]["message"] == "The loaded files take 800 tokens, and the model takes 1,000 in all. The conversation needs room beside them."
    assert got[7] == "The loaded files take 1,500 tokens, and the model takes 1,000 in all. KVDeck leaves some of them out of each question and says which."
    assert got[6]["level"] != got[8]


@needs_node
def test_news_that_comes_while_the_page_asks_is_one_more_look() -> None:
    got = node(r"""
      const { oneAtATime } = await import("./studio_v2/modules/one_at_a_time.js");
      let n = 0, free, fail = false;
      const look = oneAtATime(() => { n++; if (fail) throw new Error("x"); return new Promise((done) => (free = done)); });
      const tick = () => new Promise((r) => setTimeout(r, 0)), out = [];
      const all = [look(), look(), look()]; for (let i = 0; i < 50; i++) look();
      out.push(n); free(); await tick(); out.push(n); free(); await Promise.all(all); out.push(n);
      look(); out.push(n); free(); await tick();
      fail = true; out.push(await look().catch((e) => e.message)); fail = false; look(); out.push(n); free();
      console.log(JSON.stringify(out));""")
    assert got == [1, 2, 2, 3, "x", 5]


def test_the_page_has_no_inner_words_at_the_full_line() -> None:
    from pathlib import Path

    html = (Path(__file__).resolve().parents[1] / "studio_v2" / "index.html").read_text()
    for gone in ("Wrap &amp; Reflect", ".kvb bricks", "(SHY)"):
        assert gone not in html
    for there in ('id="btn-loaded"', 'id="btn-loaded-plus"', 'id="loaded-list"', 'id="btn-context-wrap-show"'):
        assert html.count(there) == 1


def test_the_menu_at_the_models_name_speaks_plainly() -> None:
    page, menu = (Path(__file__).resolve().parents[1] / "studio_v2" / n for n in ("index.html", "modules/pipeline_topology.js"))
    menu = menu.read_text(encoding="utf-8").split("export function renderPipelineManager", 1)[0]
    assert "What goes along with a question" in menu and "More about models and voice" in menu
    assert not [w for w in ("Context Policy", "Full Pipeline") if w in menu + page.read_text(encoding="utf-8")]

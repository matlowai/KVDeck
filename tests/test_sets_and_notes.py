"""Saved sets and conversations keep their files through a rename or an absence, and a note stays at its passage."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from test_cut_from_editor import web  # noqa: F401  (a Studio server with a pretended model server)

ROOT = Path(__file__).resolve().parents[1]
TEXT = "# Pier\n\n" + "".join(f"Line {i} of the scene at the pier.\n" for i in range(12)) + "Rain fell on the boats.\n"
OTHER = "# Harbour\n\nThe sun came out again over the bay and stayed there.\n"


@pytest.fixture()
def k(web):
    ws = web.k.workspace_root
    (ws / "a.md").write_text(TEXT)
    (ws / "b.md").write_text(OTHER)
    return web.k


def files(k) -> list[str]:
    return sorted(b["file"] for b in k.active_bricks if b.get("file"))


def away(k, name: str) -> None:
    os.rename(k.workspace_root / name, k.workspace_root.parent / "elsewhere")


def back(k, name: str) -> None:
    os.rename(k.workspace_root.parent / "elsewhere", k.workspace_root / name)


def saved(k) -> str:
    k.mount_file("a.md")
    k.mount_file("b.md")
    sid = k.save_snapshot("set")["snapshot"]["id"]
    k.evict_mounted_bricks()
    return sid


def two_conversations(k) -> tuple[str, str]:
    first = k.active_thread_id
    k.mount_file("a.md")
    k.mount_file("b.md")
    second = k.create_thread(title="other")["id"]
    k.evict_mounted_bricks()
    return first, second


@pytest.mark.parametrize("taken", [False, True])
def test_a_set_follows_a_file_that_was_renamed_outside(k, taken: bool) -> None:
    sid = saved(k)
    os.rename(k.workspace_root / "a.md", k.workspace_root / "pier.md")
    if taken:  # another file has the old name now; the set means the one it was saved with
        k.list_files(actor="human")
        (k.workspace_root / "a.md").write_text("A new file under the old name, with other words in it.\n")
    r = k.restore_snapshot(sid)
    assert files(k) == ["b.md", "pier.md"] and r["missing"] == []


def test_a_set_names_what_is_missing_and_keeps_it(k) -> None:
    sid = saved(k)
    away(k, "a.md")
    assert k.restore_snapshot(sid)["missing"] == ["a.md"] and files(k) == ["b.md"]
    back(k, "a.md")
    assert k.restore_snapshot(sid)["missing"] == [] and files(k) == ["a.md", "b.md"]


def test_a_conversation_follows_a_file_that_was_renamed_outside(k) -> None:
    first, second = two_conversations(k)
    os.rename(k.workspace_root / "a.md", k.workspace_root / "pier.md")
    assert k.select_thread(first)["missing"] == [] and files(k) == ["b.md", "pier.md"]
    k.select_thread(second)
    assert k.select_thread(first)["missing"] == [] and files(k) == ["b.md", "pier.md"]


def test_a_conversation_never_forgets_a_missing_file(k) -> None:
    first, second = two_conversations(k)
    away(k, "a.md")
    for _ in range(3):
        k.select_thread(first)
        assert files(k) == ["b.md"]
        k.select_thread(second)
    k.select_thread(first)
    back(k, "a.md")  # it comes back while the conversation is open, and nobody loads it
    k.select_thread(second)
    assert k.select_thread(first)["missing"] == [] and files(k) == ["a.md", "b.md"]
    k.select_thread(second)
    assert k.select_thread(first)["missing"] == [] and files(k) == ["a.md", "b.md"]


def test_a_file_that_goes_while_the_conversation_is_open_is_kept(k) -> None:
    first, second = two_conversations(k)
    k.select_thread(first)
    away(k, "a.md")
    k.compose_chat_context("What happens?")
    assert files(k) == ["b.md"]
    k.select_thread(second)
    back(k, "a.md")
    k.select_thread(first)
    assert files(k) == ["a.md", "b.md"]


def test_a_file_that_the_person_unloads_stays_unloaded(k) -> None:
    first, second = two_conversations(k)
    k.select_thread(first)
    k.apply_ids(action="evict", ids=[b["id"] for b in k.active_bricks if b.get("file") == "a.md"], actor="human")
    k.select_thread(second)
    assert k.select_thread(first)["missing"] == [] and files(k) == ["b.md"]
    away(k, "b.md")
    k.compose_chat_context("What happens?")
    assert k.evict_brick("b.md", actor="human")["ok"]  # "not on disk now, and it shall not come back"
    k.select_thread(second)
    assert k.select_thread(first)["missing"] == []


def test_a_missing_file_is_named_once(k) -> None:
    first, second = two_conversations(k)

    def told() -> list[str]:
        k.select_thread(second)
        return k.select_thread(first)["missing"]

    away(k, "a.md")
    assert [told(), told(), told()] == [["a.md"], [], []] and files(k) == ["b.md"]
    back(k, "a.md")
    assert told() == [] and files(k) == ["a.md", "b.md"]
    away(k, "a.md")
    assert told() == ["a.md"]
    back(k, "a.md")  # seen to be back, though nobody loaded it
    k.select_thread(second)
    away(k, "a.md")
    assert told() == ["a.md"]


@pytest.mark.parametrize("what", ["set", "conversation"])
def test_a_new_file_under_the_old_name_with_nothing_listed_since(k, what: str) -> None:
    if what == "set":
        sid = saved(k)
    else:
        first, _ = two_conversations(k)
    os.rename(k.workspace_root / "a.md", k.workspace_root / "pier.md")
    (k.workspace_root / "a.md").write_text("A new file under the old name, with other words in it.\n")
    k.restore_snapshot(sid) if what == "set" else k.select_thread(first)
    assert files(k) == ["b.md", "pier.md"]


@pytest.mark.parametrize("copied", [False, True])
def test_a_file_that_an_editor_wrote_anew_is_the_same_file(k, copied: bool) -> None:
    sid = saved(k)
    if copied:
        shutil.copy(k.workspace_root / "a.md", k.workspace_root / "copy.md")
    new = k.workspace_root / "a.tmp"
    new.write_text(TEXT + "One more line.\n")
    os.replace(new, k.workspace_root / "a.md")
    k.restore_snapshot(sid)
    assert files(k) == ["a.md", "b.md"]


def test_names_of_missing_files_are_for_the_person(k) -> None:
    first, second = two_conversations(k)
    away(k, "a.md")
    after = k.event_journal.replay_after(0, principal="human")["events"][-1]["cursor"]
    assert k.select_thread(first)["missing"] == ["a.md"]
    told = k.event_journal.replay_after(after, principal="human")["events"]
    assert "a.md" not in json.dumps(told)
    k.select_thread(second)  # the list of a conversation, which a model may read, is what was loaded
    assert k.threads[first]["mounted_brick_ids"] == ["b.md"]


# --- Notes ------------------------------------------------------------------------------------------

def note(k, quote: str = "Rain fell on the boats.", line: int = 15, end: int | None = None) -> None:
    k.add_comment("a.md", "Too much rain", quote=quote, start_line=line, end_line=end or line, actor="human")


def read(k, actor: str = "human") -> dict:
    return k.list_comments("a.md", actor=actor)[0]


def sidecar(k) -> bytes:
    return b"".join(p.read_bytes() for p in sorted(k.comments_dir.glob("*.json")))


@pytest.mark.parametrize("ends", ["\n", "\r\n"])
def test_a_note_goes_with_its_passage(k, ends: str) -> None:
    note(k, "Line 11 of the scene at the pier. Rain fell", 14, 15)  # as the page takes it: line ends become blanks
    before = sidecar(k)
    (k.workspace_root / "a.md").write_bytes(("New first line\nand second\n" + TEXT).replace("\n", ends).encode())
    c = read(k)
    assert (c["start_line"], c["end_line"]) == (16, 17) and "passage_gone" not in c
    assert sidecar(k) == before


def test_of_two_passages_the_nearer_one_is_meant(k) -> None:
    note(k)
    lines = ["filler"] * 40
    lines[2] = lines[19] = "Rain fell on the boats."
    (k.workspace_root / "a.md").write_text("\n".join(lines))
    assert read(k)["start_line"] == 20


@pytest.mark.parametrize("quote, line, end", [("Rain fell on the boats.", 15, 15), ("Rain fell on the boats.", 14, 15), ("", 7, 7)])
def test_a_note_whose_text_did_not_move_is_as_before(k, quote: str, line: int, end: int) -> None:
    if line == 14:  # the person marked from an empty line on
        (k.workspace_root / "a.md").write_text(TEXT.replace("Rain fell", "\nRain fell"))
        line, end = 15, 16
    note(k, quote, line, end)
    c = read(k)
    assert (c["start_line"], c["end_line"]) == (line, end) and "passage_gone" not in c


def test_a_note_whose_passage_is_gone_is_kept_and_says_so(k) -> None:
    note(k)
    before = sidecar(k)
    (k.workspace_root / "a.md").write_text("Other text.\n")
    c = read(k)
    assert c["passage_gone"] is True and c["text"] == "Too much rain" and c["start_line"] == 15 and sidecar(k) == before
    (k.workspace_root / "a.md").write_text(TEXT)
    assert "passage_gone" not in read(k)


def test_a_model_gets_the_notes_as_they_were_noted(k) -> None:
    note(k)
    (k.workspace_root / "a.md").write_text("Other text.\n")
    c = read(k, actor="agent")
    assert "passage_gone" not in c and c["start_line"] == 15


# --- The pages' own code, in node, with a pretended server answer -----------------------------------

def node(script: str) -> dict:
    out = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, timeout=60, cwd=ROOT)
    assert "ANSWER" in out.stdout, out.stderr[-1500:]
    return json.loads(out.stdout.split("ANSWER", 1)[1])


def piece(file: str, pattern: str) -> str:
    return json.dumps(re.search(pattern, (ROOT / file).read_text(encoding="utf-8")).group(0))


needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")


@needs_node
def test_the_new_page_names_what_is_missing() -> None:
    got = node("""
const f = %s;
const lines = new Map();
const notices = { add: (t, about) => lines.set(about, t), drop: (about) => lines.delete(about) };
let answer;
const api = { selectThread: async () => answer };
const state = { studioState: { activeThreadId: "t" } };
const none = () => {};
const run = new Function("state", "api", "notices", "showToast", "refreshLightState", "switchDoor", "$", "voiceStage", "renderChatMessages",
  f + "return changeThread('t');");
const go = async (missing) => { answer = { ok: true, missing }; await run(state, api, notices, (t) => lines.set("toast", t), none, none, () => null, null, none); return [...lines.values()]; };
console.log("ANSWER" + JSON.stringify({ gone: await go(["a.md", "notes/b.md"]), fine: await go([]) }));
""" % piece("studio_v2/app.js", r"\nasync function changeThread\([\s\S]*?\n\}\n"))
    assert got == {"gone": ["Not found: a.md, notes/b.md. Kept in this conversation."], "fine": []}


@needs_node
def test_the_old_page_names_what_is_missing() -> None:
    got = node("""
const source = %s + %s;
const said = [], clicks = [];
const button = { dataset: { snapRestore: "s", tid: "t" }, addEventListener: (_, f) => clicks.push(f) };
const host = { querySelectorAll: (q) => (q === "[data-snap-restore]" || q === "[data-tid]" ? [button] : []) };
let answer;
const sdk = { snapshots: { restore: async () => answer }, chat: { selectThread: async () => answer }, refreshState: async () => {} };
const env = { sdk, host, showBreadcrumb: (t) => said.push(t), openSnapshotDiffs: new Map(), editingThreadId: null, fmtTokens: (n) => n,
  window: { dispatchEvent() {} }, CustomEvent: class {} };
const missing = source.match(/\\nconst notFound = [\\s\\S]*?;\\n/)?.[0] ?? "";
new Function(...Object.keys(env), source)(...Object.values(env));
const out = [];
for (const names of [["a.md"], []]) {
  answer = { snapshot: { name: "set" }, thread: { title: "Chat" }, missing: names };
  for (const f of clicks) await f();
  out.push(said.splice(0));
}
console.log("ANSWER" + JSON.stringify(out));
""" % (piece("studio/shell.js", r"\nconst notFound = [^\n]*\n"), json.dumps(
        "".join(json.loads(piece("studio/shell.js", p)) for p in (
            r"  host\.querySelectorAll\(\"\[data-snap-restore\]\"\)[\s\S]*?\n  \}\);\n",
            r"  host\.querySelectorAll\(\"\[data-tid\]\"\)[\s\S]*?\n  \}\);\n")))))
    assert got[0][0] == 'Restored snapshot "set" · Not found: a.md. Kept in the set.'
    assert got[0][1].endswith(" · Not found: a.md. Kept in this conversation.")
    assert not any("Not found" in line for line in got[1])


@needs_node
def test_chronicler_says_passage_gone_and_offers_no_jump() -> None:
    got = node("""
const f = %s;
const list = { innerHTML: "", querySelectorAll: () => [] };
const container = { querySelector: (q) => (q === "#scriv-cmt-list" ? list : null) };
const notes = [
  { id: "1", path: "a.md", text: "x", quote: "Rain", start_line: 15, end_line: 15, passage_gone: true },
  { id: "2", path: "a.md", text: "y", quote: "Sun", start_line: 3, end_line: 3 },
];
new Function("container", "currentSceneComments", "escHtml", f + "renderMarginComments();")(container, notes, (s) => String(s));
console.log("ANSWER" + JSON.stringify(list.innerHTML.split('data-cmt-id=').slice(1)));
""" % piece("studio/skins/chronicler/skin.js", r"\n  function renderMarginComments\(\) \{[\s\S]*?\n  \}\n"))
    assert "passage gone" in got[0] and "scriv-cmt-jump" not in got[0] and "Rain" in got[0]
    assert "passage gone" not in got[1] and "📍 L3" in got[1]

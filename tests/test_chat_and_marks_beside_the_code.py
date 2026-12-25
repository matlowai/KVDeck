"""The one conversation that moves beside the code, the marks at changed lines, and notices that take one line. CPU only."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

V2 = Path(__file__).resolve().parents[1] / "studio_v2"


def node(what: str) -> dict:
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    done = subprocess.run(["node", "--input-type=module", "-e", f"const out = {{}};{what}\nconsole.log(JSON.stringify(out));"], capture_output=True, text=True, timeout=120, cwd=V2.parent)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.splitlines()[-1])


def test_marks_at_changed_lines_go_along_with_typing() -> None:
    got = node("""
      const cm = await import("./studio_v2/vendor/codemirror.js"); const { newLines } = await import("./studio_v2/modules/code_box.js");
      const before = "a\\nb\\nc\\nd\\ne\\nf\\ng\\nh\\n";
      const by = (text) => { const s = cm.EditorState.create({ doc: text, extensions: cm.unifiedMergeView({ original: before, mergeControls: false }) }); return s; };
      const told = (s) => [...newLines(cm.getChunks(s)?.chunks || [], cm.Text.of(before.split("\\n")), s.doc)].map(([at, kind]) => [s.doc.lineAt(at).number, kind]);
      out.same = told(by(before)); out.three = told(by("a\\nB\\nc\\nd\\nnew\\nnew\\ne\\nf\\nh\\n"));
      const s = by(before); out.typed = told(s.update({ changes: { from: 0, insert: "first\\n" } }).state); out.all = told(by(""));""")
    assert got["same"] == [] and got["three"] == [[2, "changed"], [5, "added"], [6, "added"], [9, "gone"]]
    assert got["typed"] == [[1, "added"]] and got["all"]


def test_there_is_one_conversation_and_it_moves() -> None:
    page = (V2 / "index.html").read_text(encoding="utf-8")
    assert page.count('id="chat-form"') == 1 and "workspace-chat-form" not in page and "Chat Drawer" not in page
    got = node("""
      const kept = {}; globalThis.localStorage = { getItem: (k) => kept[k] ?? null, setItem: (k, v) => { kept[k] = v; } };
      const part = (id, classes = []) => { const set = new Set(classes); const el = { id, children: [], parentElement: null, style: {}, offsetWidth: 400, scrollHeight: 900, scrollTop: 100, clientHeight: 300,
        classList: { contains: (c) => set.has(c), toggle: (c, on) => (on ? set.add(c) : set.delete(c)) }, contains: () => false, setAttribute() {}, addEventListener() {}, focus() {},
        append(x) { x.parentElement = el; }, prepend(x) { x.parentElement = el; } }; return el; };
      const all = Object.fromEntries(["workspace-chat-drawer", "chat-workspace-split", "chat-stage", "chat-messages", "chat-input"].map((id) => [id, part(id)]));
      all["chat-workspace-split"].append(all["chat-stage"]); all["workspace-chat-drawer"].classList.toggle("is-hidden", true);
      globalThis.document = { getElementById: (id) => all[id] || null, activeElement: null }; globalThis.window = globalThis; globalThis.innerWidth = 1470; globalThis.matchMedia = () => ({ matches: false, addEventListener() {} });
      const { createChatBeside } = await import("./studio_v2/modules/chat_beside.js"); let there = false, moved = 0;
      const chat = createChatBeside({ inWorkspace: () => there, moved: () => { moved += 1; } }); const where = () => all["chat-stage"].parentElement.id;
      chat.wire(); out.steps = [where()]; there = true; chat.place(); out.steps.push(where()); chat.toggle(false); out.steps.push(where()); chat.toggle(true); there = false; chat.place(); out.steps.push(where());
      out.moved = moved; out.at = all["chat-messages"].scrollTop; out.kept = kept["kvdeck_v2_chat_beside"];""")
    home, beside = "chat-workspace-split", "workspace-chat-drawer"
    assert got["steps"] == [home, beside, home, home] and got["moved"] == 4 and got["at"] == 100 and got["kept"] == "1"


def test_lines_after_a_run_are_quiet() -> None:
    """They take one line, and none in the code view, where "Changes" and the terminals say the same."""
    style = (V2 / "styles" / "workspaces.css").read_text(encoding="utf-8")
    assert ".notice-quiet { display: none; }" in style and "white-space: nowrap" in style.split(".notice-quiet span {")[1].split("}")[0]
    kvlink = V2.parent / "kvlink" / "studio"
    assert (kvlink / "agent_runs.py").read_text(encoding="utf-8").count('"quiet": True') == 2 and '"quiet": True' in (kvlink / "terminals.py").read_text(encoding="utf-8")

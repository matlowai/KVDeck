"""The left side of the page in plain words: a conversation has a name that says what it is about, and stands there once."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

PAGE = Path(__file__).resolve().parents[1] / "studio_v2"


def _run(module: str, page: str) -> object:
    ran = subprocess.run(["node", "--input-type=module", "-e", page, (PAGE / "modules" / module).as_uri()], capture_output=True, text=True, timeout=60)
    assert ran.returncode == 0, ran.stderr[-1500:]
    return json.loads(ran.stdout)


def test_a_conversation_is_called_after_its_first_question() -> None:
    got = _run("layout_modes.js", """
      const { talkName, groupThreadsByProject } = await import(process.argv[1]);
      const long = "Make me a tiny voxel game\\n that runs in the browser: walk around";
      const talks = [{ id: "a", title: "Main Workbench", project_id: "code_default", turns: [{ user: long }] }, { id: "b", title: "New Chat", turns: [] },
        { id: "c", title: "My plan", project_id: "novel", turns: [{ user: "x" }] }];
      const { projects } = groupThreadsByProject(talks, { defaultProject: "voxel" });
      console.log(JSON.stringify([talks.map(talkName), projects.map((p) => [p.name, p.threads.length])]));""")
    assert got == [["Make me a tiny voxel game that runs in the brow\u2026", "New chat", "My plan"], [["voxel", 2], ["novel", 1]]]


def test_the_page_says_what_the_server_does_with_files() -> None:
    got = _run("utils.js", """
      const { formatTierDisplay } = await import(process.argv[1]);
      console.log(JSON.stringify(["tier_0_http", "tier_1_native_kv", "tier_2_direct_neural_audio"].map((t) => formatTierDisplay({ operational_tier: t })).map((t) => [t.short, t.hint.length > 40])));""")
    assert got == [["Loaded files go as text", True], ["Loaded files are stored", True], ["Loaded files are stored", True]]
    assert "tierInfo.hint" in (PAGE / "app.js").read_text()


def test_no_inner_names_on_the_left() -> None:
    page = (PAGE / "index.html").read_text()
    assert "01_soul)" not in page and "sidebar-sessions" not in page

"""What a newcomer met on the page of version 2, first part: lines at the top that lay over buttons, a missing model server that was told in
inner words, a count that stayed old, a yes that was asked for the wrong reason, and an Undo that held back files that were as before. CPU only."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from kvlink.studio import hardware
from test_agent_writes import edit, k, line, sh  # noqa: F401
from test_undo_and_yes_repairs import asked, git, put
from test_yes_for_run import played

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "studio_v2"
needs_node = pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")


def node(program: str):
    got = subprocess.run(["node", "--input-type=module", "-e", program], capture_output=True, text=True, timeout=30, cwd=ROOT)
    assert got.returncode == 0, got.stderr
    return json.loads(got.stdout)


def rule(file: str, selector: str) -> str:
    """The first block of this selector in a style file."""
    return re.search(rf"(?m)^\s*{re.escape(selector)}\s*\{{([^}}]*)\}}", (V2 / "styles" / file).read_text(encoding="utf-8"))[1]


# --- the lines at the top ---


def test_nothing_lies_under_the_lines_at_the_top() -> None:
    """The page, and whatever else is fixed to its upper edge, begins below them."""
    assert "padding-top: var(--notices, 0px)" in rule("layout.css", "body") and "calc(100vh - var(--notices, 0px))" in rule("layout.css", ".app-layout")
    assert "top: var(--notices, 0px)" in rule("drawer_inspector.css", ".drawer") and "inset: var(--notices, 0px) 0 0" in rule("settings_modal.css", ".modal-backdrop")
    assert "top: var(--notices, 0px)" in (V2 / "styles" / "layout.css").read_text().split("max-width: 768px")[1].split("}")[0]
    assert "100dvh) - var(--notices, 0px)" in rule("phone.css", ".app-layout, .v2-workspace-stage")


def test_a_long_line_does_not_push_its_buttons_out_of_sight() -> None:
    assert "grid-template-columns:minmax(0,1fr)" in (V2 / "modules" / "notices.js").read_text(encoding="utf-8")


def test_on_a_phone_the_buttons_of_changes_do_not_lie_on_the_list() -> None:
    assert "flex: none" in rule("phone.css", ".split-head")


# --- no model server, no KVDeck ---


@needs_node
def test_what_went_wrong_is_said_in_plain_words() -> None:
    got = node("""
      const { troubleOf } = await import("./studio_v2/modules/trouble.js");
      const said = ["Backend (openai) offline: [Errno 111] Connection refused", "NetworkError when attempting to fetch resource.", "Failed to fetch", "the text is too long", ""];
      console.log(JSON.stringify(said.map((s) => troubleOf(s, { server: "http://127.0.0.1:8080" }))));""")
    assert got[0]["text"].startswith("No model server answers at http://127.0.0.1:8080. Start one") and got[0]["raw"].startswith("Backend (openai)")
    assert all(g["text"].startswith("KVDeck does not answer.") for g in got[1:3])
    assert got[3]["text"] == "That did not work: the text is too long" and got[4]["text"]
    app = (V2 / "app.js").read_text(encoding="utf-8")
    assert "[Request error" not in app and "[Error:" not in app


@needs_node
def test_files_do_not_go_anywhere_while_no_model_server_is_there() -> None:
    got = node("""
      const { formatTierDisplay } = await import("./studio_v2/modules/utils.js");
      console.log(JSON.stringify([{ live: false }, { live: true }, undefined].map((deployment) => formatTierDisplay({ operational_tier: "tier_0_http", deployment }).short)));""")
    assert got == ["No model server", "Loaded files go as text", "Loaded files go as text"]


@needs_node
def test_a_page_that_came_before_kvdeck_starts_by_itself() -> None:
    got = node("""
      const { startLater } = await import("./studio_v2/modules/trouble.js");
      const said = [], begun = [], later = (go, ms) => { begun.push(ms); go(); };
      let tries = 0;
      const start = (first) => { tries += 1; if (tries < 4) startLater(new TypeError("Failed to fetch"), () => start(false), { say: (t) => said.push(t), first, later }); };
      start(true);
      const refused = startLater(Object.assign(new Error("no"), { status: 403 }), () => begun.push("never"), { say: (t) => said.push(t), later });
      console.log(JSON.stringify({ said, begun, tries, refused }));""")
    assert got["tries"] == 4 and got["begun"] == [3000] * 3 and not got["refused"]
    assert len(got["said"]) == 2 and "tries again by itself" in got["said"][0] and "did not let this page in" in got["said"][1]
    assert "startLater(err, () => bootstrap(false)" in (V2 / "app.js").read_text(encoding="utf-8")


# --- the row above the box ---


@needs_node
def test_the_count_is_read_again_if_files_changed_meanwhile() -> None:
    got = node("""
      const bar = { classList: { toggle() {} }, innerHTML: "" };
      globalThis.document = { getElementById: (id) => id === "pre-composer-diff-bar" ? bar : null, addEventListener() {}, cookie: "" };
      globalThis.window = globalThis; globalThis.location = { origin: "http://x", search: "", href: "http://x/" };
      const { api } = await import("./studio_v2/modules/api_client.js");
      const { createOverviewHudController } = await import("./studio_v2/modules/overview_hud.js");
      let files = 189, open, asked = 0;
      api.getOverview = () => { asked += 1; const n = files; return asked === 1 ? new Promise((done) => (open = () => done({ git: { files_changed: n } }))) : Promise.resolve({ git: { files_changed: n } }); };
      const state = { layoutMode: "engineering" }, hud = createOverviewHudController({ state });
      const first = hud.refresh(); files = 10; hud.refresh(); open(); await first;
      console.log(JSON.stringify([asked, state.overview.git.files_changed, bar.innerHTML]));""")
    assert got[:2] == [2, 10] and "10 files changed" in got[2] and "running" not in got[2]


# --- the reason for a question, and Undo ---


def test_a_question_says_that_a_pattern_fits_and_why_the_file_is_special(k) -> None:  # noqa: F811
    """The first command is one that an agent really sent: the file that it was stopped for stood nowhere in it. It only reads, so nobody is asked now; the same pattern in a command that writes says why."""
    put(k, ".pre-commit-config.yaml", "a: b\n")
    said = asked(k, "python -c \"\nimport fnmatch\nprint('fnmatch .gitignore vs **/.*:', fnmatch.fnmatch('.gitignore','**/.*'))\n\"")
    assert said == ""
    said = asked(k, "touch **/.*")
    assert said == "**/.* in it also fits .pre-commit-config.yaml, and there agents have to ask, because it runs by itself later."
    assert asked(k, "touch .pre-commit-config.yaml") == "It names .pre-commit-config.yaml, and there agents have to ask, because it runs by itself later."


def test_a_file_that_is_as_before_holds_nothing_back(k) -> None:  # noqa: F811
    """A command changed tracked files and `git checkout` brought them back. What else the run made can go: no text is lost by it."""
    git(k)
    played(k, sh("echo x > app.py && echo made > made.txt"), sh("git checkout app.py"))
    assert (k.workspace_root / "app.py").read_text() == "x = 1\n"
    k.agent_runs.keep_files(["app.py"])
    waiting = {f["path"]: f for f in k.agent_runs.waiting()["files"]}
    assert waiting["made.txt"]["held"] == ""
    got = k.agent_runs.undo_files(["made.txt"])
    assert got["ok"], got
    assert not (k.workspace_root / "made.txt").exists()


# --- the models that KVDeck names for a computer ---


def test_the_command_for_a_model_names_files_that_are_there() -> None:
    """The weights as GGUF are in places of their own, and a large one is in parts: all of them have to come."""
    for tier in hardware.MODEL_TIER_CATALOG:
        assert tier["model_repo"].endswith("-GGUF"), tier["model_repo"]
    got = hardware.build_hf_install_proposal(tier_id="workstation_48g", weights_dir="/w")
    assert "00001-of-00002.gguf" in got["recommended_cli"] and "00002-of-00002.gguf" in got["recommended_cli"]
    folder = got["recommended_cli"].split("--local-dir ")[1]
    assert got["target_path"] == f"{folder}/{got['filename']}"
    for name in ("../a.gguf", "x/../../a.gguf", "x/a.gguf"):
        with pytest.raises(ValueError):
            hardware.build_hf_install_proposal(repo_id="org/model", filename=name)

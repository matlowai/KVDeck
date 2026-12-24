"""Wave B verification tests for KVDeck Studio v2:
Layer 1 Guardrails & Audit, Flow `/` Slash Commands & `@path` Autocomplete,
5 Voiced Yellow-Orb Tutorials (26 .mp3 clips + penguin avatar),
Global Ctrl+K Command Palette, Ephemeral Chat, Blind-Friendly A11y & Watchdog Dot.
"""

from __future__ import annotations

import json
import subprocess
import threading
import urllib.request
from pathlib import Path

from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.server import StudioHTTPServer

REPO_ROOT = Path(__file__).resolve().parents[1]
STUDIO_V2_DIR = REPO_ROOT / "studio_v2"


def _run_node_module(script: str) -> dict:
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    return json.loads(proc.stdout.strip())


def test_wave_b_js_syntax_and_loc_budget():
    js_files = sorted(STUDIO_V2_DIR.glob("*.js")) + sorted((STUDIO_V2_DIR / "modules").glob("*.js"))
    for jf in js_files:
        proc = subprocess.run(["node", "--check", str(jf)], capture_output=True, text=True)
        assert proc.returncode == 0, f"node --check failed for {jf}: {proc.stderr}"

    for name in (
        "guardrails_panel.js",
        "slash_commands.js",
        "tutorial_scripts.js",
        "tutorial_engine.js",
        "command_palette.js",
        "a11y_voice.js",
    ):
        loc = len((STUDIO_V2_DIR / "modules" / name).read_text(encoding="utf-8").splitlines())
        assert loc <= 450, f"{name} exceeded 450 LOC modular cap ({loc} lines)"


def test_wave_b_guardrails_slash_atpath_and_palette_logic():
    out = _run_node_module(
        """
        import { buildUpdatedGuardrailPolicy } from "./studio_v2/modules/guardrails_panel.js";
        import {
          SLASH_COMMANDS,
          filterSlashCommands,
          atName,
          extractAtPathQuery,
          filterWorkspacePaths,
          parseSlashInvocation,
        } from "./studio_v2/modules/slash_commands.js";
        import { fuzzyFilterCommands } from "./studio_v2/modules/command_palette.js";

        const basePol = { default_mode: "ro", rules: [], deny_tags: ["secret"] };
        const p1 = buildUpdatedGuardrailPolicy(basePol, { defaultMode: "rw", addRule: { glob: "secrets/**", mode: "deny" }, addDenyTag: "spoiler_locked" });
        const p2 = buildUpdatedGuardrailPolicy(p1, { removeRuleIndex: 0 });

        const slashAll = SLASH_COMMANDS.map((c) => c.cmd);
        const slashMount = filterSlashCommands("/mo");
        const parsed = parseSlashInvocation("/mount src/main.py");
        const atMatch = extractAtPathQuery("Please inspect @src/ma", 22);
        const inQuotes = extractAtPathQuery('See @"my pl');
        if (inQuotes.query !== "my pl" || inQuotes.startIndex !== 4) throw new Error(JSON.stringify(inQuotes));
        if (atName("my plan.md") !== '@"my plan.md"' || atName("a.md") !== "@a.md") throw new Error("atName");
        const atFiltered = filterWorkspacePaths([{ path: "src/main.py" }, { path: "README.md" }], atMatch.query);

        const pal = fuzzyFilterCommands(
          [
            { id: "ws:chronicler", label: "Chronicler Manuscript", category: "Workspaces", keywords: "novel book" },
            { id: "door:guardrails", label: "Guardrails & Security Audit", category: "Doors", keywords: "security" },
          ],
          "chron",
        );

        console.log(JSON.stringify({
          p1,
          p2,
          slashAll,
          slashMount: slashMount.map((c) => c.cmd),
          parsed,
          atMatch,
          atFiltered,
          palIds: pal.map((x) => x.id),
        }));
        """
    )

    assert out["p1"]["default_mode"] == "rw"
    assert len(out["p1"]["rules"]) == 1 and out["p1"]["rules"][0]["mode"] == "deny"
    assert "spoiler_locked" in out["p1"]["deny_tags"]
    assert len(out["p2"]["rules"]) == 0
    for required_cmd in (
        "/mount",
        "/unmount",
        "/kql",
        "/lens",
        "/soul",
        "/retcon",
        "/compare",
        "/council",
        "/voice",
        "/sigkv",
        "/sleep",
        "/guardrails",
        "/tutorials",
        "/chronicler",
        "/code",
        "/graph",
        "/3d",
    ):
        assert required_cmd in out["slashAll"]
    assert "/mount" in out["slashMount"]
    assert out["parsed"]["cmd"] == "/mount" and out["parsed"]["arg"] == "src/main.py"
    assert out["atMatch"]["query"] == "src/ma"
    assert out["atFiltered"] == ["src/main.py"]
    assert out["palIds"] == ["ws:chronicler"]


def test_wave_b_tutorials_26_clips_and_a11y_watchdog():
    out = _run_node_module(
        """
        import { V2_TUTORIALS, listAllTutorialAudioClips, PENGUIN_AVATAR_URL } from "./studio_v2/modules/tutorial_scripts.js";
        import { stripThinkBlocksForSpeech, computeWatchdogDotState, createSfxSynth } from "./studio_v2/modules/a11y_voice.js";

        const clips = listAllTutorialAudioClips();
        const stripped = stripThinkBlocksForSpeech("<think>20000 secret internal tokens</think>Hello Dylan! <think>unclosed");
        const withSummary = stripThinkBlocksForSpeech("<think>abc</think>Done.", { thinkTokens: 42, readThinkingSummary: true });

        const wdGreen = computeWatchdogDotState({ defcon: "GREEN", metrics: { mem_available_gib: 48.2 }, alerts: [] });
        const wdLowMem = computeWatchdogDotState({ defcon: "GREEN", metrics: { mem_available_gib: 11.4 }, alerts: [] });
        const wdRed = computeWatchdogDotState({ defcon: "RED", metrics: { mem_available_gib: 10.0 }, alerts: [{ code: "RAM", message: "Critical RAM" }] });
        const sfx = createSfxSynth();

        console.log(JSON.stringify({
          tutCount: V2_TUTORIALS.length,
          clips,
          penguin: PENGUIN_AVATAR_URL,
          stripped,
          withSummary,
          wdGreen,
          wdLowMem,
          wdRed,
          sfxPatterns: sfx.patterns,
        }));
        """
    )

    assert out["tutCount"] == 5
    assert len(out["clips"]) == 26
    assert out["penguin"] == "/assets/archmage_penguin_64.png"
    assert (REPO_ROOT / "studio" / "assets" / "archmage_penguin_64.png").is_file()
    for clip in out["clips"]:
        rel = clip.lstrip("/")
        assert (REPO_ROOT / "studio" / rel).is_file(), f"Missing tutorial clip {clip}"

    assert out["stripped"] == "Hello Dylan!"
    assert "Thought for 42 tokens. Done." == out["withSummary"]
    assert out["wdGreen"]["showAlert"] is False
    assert out["wdLowMem"]["showAlert"] is True and out["wdLowMem"]["severity"] == "amber"
    assert out["wdRed"]["showAlert"] is True and out["wdRed"]["severity"] == "red"
    assert set(["mic_start", "mount_ok", "stream_done", "think_pulse", "error"]).issubset(set(out["sfxPatterns"]))


def test_wave_b_live_server_guardrails_watchdog_and_v2_anchors(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "notes.md").write_text("Wave B test workspace.\n", encoding="utf-8")
    guardrails = GuardrailsEngine(workspace_root=ws, audit_path=tmp_path / "audit.jsonl")
    kernel = StudioKernel(
        workspace_root=ws,
        guardrails=guardrails,
        state_dir=tmp_path / "state",
        studio_ui_dir=REPO_ROOT / "studio",
        auto_persist=False,
    )
    srv = StudioHTTPServer(("127.0.0.1", 0), kernel, chimera_mode="loopback_echo")
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        token = guardrails.human_token

        html = urllib.request.urlopen(f"{base}/v2/", timeout=5).read().decode("utf-8")
        for anchor in (
            'id="btn-ephemeral-toggle"',
            'id="slash-menu"',
            'id="at-path-menu"',
            'id="composer-hairline-strip"',
            'id="btn-hairline-policy"',
            'id="btn-hairline-coding-agent"',
            'id="btn-hairline-tools"',
            'id="btn-hairline-sync"',
            'id="btn-hairline-undo"',
            'id="door-guardrails"',
            'id="cmd-palette-backdrop"',
            'id="v2-tut-orb"',
            'id="v2-tutorial-hud"',
            'id="v2-sr-live-region"',
            'id="watchdog-alert-pill"',
        ):
            assert anchor in html, f"Missing Wave B anchor {anchor} in /v2/index.html"

        # Verify GET /api/studio/guardrails & GET /api/studio/watchdog/status work cleanly
        req_gr = urllib.request.Request(f"{base}/api/studio/guardrails", headers={"X-Studio-Human-Token": token})
        gr_data = json.loads(urllib.request.urlopen(req_gr, timeout=5).read().decode("utf-8"))
        assert "policy" in gr_data and "recent_audit" in gr_data

        req_wd = urllib.request.Request(f"{base}/api/studio/watchdog/status", headers={"X-Studio-Human-Token": token})
        wd_data = json.loads(urllib.request.urlopen(req_wd, timeout=5).read().decode("utf-8"))
        assert wd_data.get("ok") is True and "defcon" in wd_data

        # Verify tutorial audio clips are served cleanly
        clip_resp = urllib.request.urlopen(f"{base}/assets/tutorial_vo/t1_s1.mp3", timeout=5)
        assert clip_resp.status == 200 and len(clip_resp.read()) > 100
    finally:
        srv.shutdown()
        srv.server_close()

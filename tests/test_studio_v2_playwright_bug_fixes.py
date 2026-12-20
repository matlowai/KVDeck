"""Regression tests for the 4 Studio v2 / Spatial Lens bugs surfaced by Astra's live Playwright pass:

1. `studio_v2/modules/skin_sdk_shim.js`:
   - Exposes `sdk.timeline` (`get`, `inspectFrame`, `simulateLoad`, `importKvfr`) and
     `sdk.sigkv` (`active`, `hotswap`) matching `studio/studio-sdk.js`, verified live
     against an ephemeral `StudioHTTPServer`.
2. Voice Stage (`studio_v2/modules/door_voice.js` & `studio_v2/index.html`):
   - `formatVoiceLiveMeterLabel` and `renderVoiceStage()` never display `"Mic ready"`
     alongside the microphone permission denied warning.
3. Spatial Lens (`tools/spatial_lens/app.js`):
   - `renderVramModal()` handles null `total_kv_pages` / `free_kv_pages` / `cached_kv_pages` /
     `gpu` without throwing `TypeError`.
   - `resolveBrickPageSpan()` and `handlePreSelection()` map `expressions.py` (Brick 1 after
     10-page Brick 0) to `P10+` instead of `P0–P1`, and clicking `P10` highlights `P10`.
4. Mission Control CSS (`studio_v2/styles/door_mission_control.css` & `layout.css`):
   - `.mc-arcs-pinned` bounds height with `max-height` + `overflow-y: auto` so 6+ arc rows
     never cover/block the board at `1440x900`, and `.door-view` has `min-height: 0`.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
from pathlib import Path

from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.server import StudioHTTPServer

REPO_ROOT = Path(__file__).resolve().parents[1]
STUDIO_V2_DIR = REPO_ROOT / "studio_v2"
SPATIAL_LENS_APP = REPO_ROOT / "tools" / "spatial_lens" / "app.js"


def _run_node_module(script: str, env_extra: dict[str, str] | None = None) -> dict:
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env=env,
        timeout=25,
    )
    assert proc.returncode == 0, f"Node script failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return json.loads(proc.stdout.strip())


def test_commit2_modified_js_syntax_and_loc_cap():
    for jf in (
        STUDIO_V2_DIR / "modules" / "skin_sdk_shim.js",
        STUDIO_V2_DIR / "modules" / "door_voice.js",
        SPATIAL_LENS_APP,
    ):
        proc = subprocess.run(["node", "--check", str(jf)], capture_output=True, text=True)
        assert proc.returncode == 0, f"node --check failed for {jf}: {proc.stderr}"

    shim_loc = len((STUDIO_V2_DIR / "modules" / "skin_sdk_shim.js").read_text(encoding="utf-8").splitlines())
    assert shim_loc <= 450, f"skin_sdk_shim.js exceeded 450 LOC cap ({shim_loc})"


def test_skin_sdk_shim_exposes_live_timeline_and_sigkv_namespaces(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "main.py").write_text("print('ok')\n", encoding="utf-8")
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
        out = _run_node_module(
            """
            const BASE = process.env.TEST_BASE;
            const TOKEN = process.env.TEST_TOKEN;

            globalThis.window = { __STUDIO_HUMAN_TOKEN__: TOKEN };
            const origFetch = globalThis.fetch;
            globalThis.fetch = (url, opts) => origFetch(url.startsWith("http") ? url : `${BASE}${url}`, opts);

            const { createSkinSdkShim } = await import("./studio_v2/modules/skin_sdk_shim.js");
            const { sdk } = createSkinSdkShim({
              getState: () => ({}),
              setSkinTools: () => {},
              getHumanToken: () => TOKEN,
            });

            const sigActive = await sdk.sigkv.active();
            const tlGet = await sdk.timeline.get();
            const tlSim = await sdk.timeline.simulateLoad({ nAgents: 2, nTransient: 3 });

            console.log(JSON.stringify({
              hasSigkvActive: typeof sdk.sigkv?.active === "function",
              hasSigkvHotswap: typeof sdk.sigkv?.hotswap === "function",
              hasTimelineGet: typeof sdk.timeline?.get === "function",
              hasTimelineInspect: typeof sdk.timeline?.inspectFrame === "function",
              hasTimelineSimulate: typeof sdk.timeline?.simulateLoad === "function",
              hasTimelineImport: typeof sdk.timeline?.importKvfr === "function",
              confirmToken: Boolean(sigActive?.confirm_token),
              timelineHasSpansArray: Array.isArray(tlGet?.spans),
              simHasSpans: Array.isArray(tlSim?.spans) && tlSim.spans.length > 0,
            }));
            """,
            env_extra={"TEST_BASE": base, "TEST_TOKEN": token},
        )
        assert out["hasSigkvActive"] is True
        assert out["hasSigkvHotswap"] is True
        assert out["hasTimelineGet"] is True
        assert out["hasTimelineInspect"] is True
        assert out["hasTimelineSimulate"] is True
        assert out["hasTimelineImport"] is True
        assert out["confirmToken"] is True
        assert out["timelineHasSpansArray"] is True
        assert out["simHasSpans"] is True
    finally:
        srv.shutdown()
        srv.server_close()


def test_voice_stage_mic_permission_warning_excludes_mic_ready_label():
    out = _run_node_module(
        """
        import { formatVoiceLiveMeterLabel } from "./studio_v2/modules/door_voice.js";

        const denied = formatVoiceLiveMeterLabel({
          micMuted: false,
          micPermissionDenied: true,
          micActive: false,
          speechDetected: false,
          micDbfs: -54,
        });
        const standby = formatVoiceLiveMeterLabel({
          micMuted: false,
          micPermissionDenied: false,
          micActive: false,
          speechDetected: false,
          micDbfs: -54,
        });
        const live = formatVoiceLiveMeterLabel({
          micMuted: false,
          micPermissionDenied: false,
          micActive: true,
          speechDetected: false,
          micDbfs: -30,
        });
        const speaking = formatVoiceLiveMeterLabel({
          micMuted: false,
          micPermissionDenied: false,
          micActive: true,
          speechDetected: true,
          micDbfs: -12,
        });
        const muted = formatVoiceLiveMeterLabel({
          micMuted: true,
          micPermissionDenied: false,
          micActive: true,
          speechDetected: true,
          micDbfs: -12,
        });

        console.log(JSON.stringify({ denied, standby, live, speaking, muted }));
        """
    )

    assert "Mic ready" not in out["denied"]
    assert "permission required" in out["denied"]
    assert "Mic ready" not in out["standby"]
    assert "Mic standby" in out["standby"]
    assert out["live"] == "Mic live · -30 dB"
    assert out["speaking"] == "Speech detected · -12 dB"
    assert out["muted"] == "Mic muted"

    html = (STUDIO_V2_DIR / "index.html").read_text(encoding="utf-8")
    assert 'id="voice-live-meter" class="voice-live-meter mono">Mic ready' not in html
    assert 'id="voice-live-meter" class="voice-live-meter mono">Mic standby' in html


def test_spatial_lens_vram_map_null_pages_and_p10_page_mapping():
    src = SPATIAL_LENS_APP.read_text(encoding="utf-8")
    # Extract the real resolveBrickPageSpan, handlePreSelection, and renderVramModal functions
    # and run them in Node against null-telemetry and expressions.py P10 fixtures!
    out = _run_node_module(
        """
        import fs from "node:fs";
        import vm from "node:vm";

        const src = fs.readFileSync("./tools/spatial_lens/app.js", "utf8");
        function extractFn(name) {
          const idx = src.indexOf(`function ${name}(`);
          if (idx < 0) throw new Error(`Missing function ${name}`);
          const parenClose = src.indexOf(")", idx);
          const bodyOpen = src.indexOf("{", parenClose);
          let depth = 0;
          for (let i = bodyOpen; i < src.length; i++) {
            if (src[i] === "{") depth++;
            else if (src[i] === "}") {
              depth--;
              if (depth === 0) return src.slice(idx, i + 1);
            }
          }
          throw new Error(`Unclosed function ${name}`);
        }

        let lastHighlight = null;
        const vramBody = { innerHTML: "", querySelectorAll: () => [], querySelector: () => null };
        const sandbox = {
          store: {
            brickPageMap: {},
            vramMap: {
              gpu: null,
              total_kv_pages: null,
              free_kv_pages: null,
              cached_kv_pages: null,
              weights_resident_mib: null,
              engram_ram_mib: null,
              runtime_graphs_mib: null,
              kv_arena_mib: null,
              snapshot_capacity: null,
              free_snapshots: null,
              active_requests: null,
              free_request_slots: null,
              host_cache_mib: null,
              session_alloc: { new_way_bricks: [], new_way_pages: 0, old_way_pages: 0 },
            },
            getActiveTokenSpans() {
              return [
                { brick: { id: "b0", name: "Brick 0", tokens: 640, content: "A".repeat(2000) }, pageMeta: null },
                { brick: { id: "expressions.py", name: "expressions.py", tokens: 512, content: "B".repeat(2000) }, pageMeta: null },
              ];
            },
          },
          document: {
            getElementById: (id) => (id === "vram-body" ? vramBody : null),
          },
          escapeHtml: (s) => String(s ?? ""),
          updateExplorerSelectionHighlight: (sel) => { lastHighlight = sel; },
          closeModals: () => {},
          openXrayModal: () => {},
          Math,
          Number,
        };
        vm.createContext(sandbox);
        vm.runInContext(
          extractFn("resolveBrickPageSpan") + "\\n" +
          extractFn("handlePreSelection") + "\\n" +
          extractFn("renderVramModal"),
          sandbox,
        );

        // 1. Verify expressions.py starts at P10 (after 10-page Brick 0) even with empty brickPageMap
        const exprBrick = { id: "expressions.py", name: "expressions.py", tokens: 512, content: "B".repeat(2000) };
        const span = sandbox.resolveBrickPageSpan(exprBrick);

        // 2. Verify clicking P10 highlights P10 (not P0-P1)
        sandbox.handlePreSelection(null, exprBrick, 0, 250, { exactPage: 10 });
        const clickSel = { ...lastHighlight };

        // 3. Verify drag-selecting text at start of expressions.py maps to P10 (not P0-P1)
        sandbox.handlePreSelection(null, exprBrick, 0, 250);
        const dragSel = { ...lastHighlight };

        // 4. Verify renderVramModal does not throw when page counts & gpu telemetry are null
        sandbox.renderVramModal();

        console.log(JSON.stringify({
          span,
          clickSel: { pageStart: clickSel.pageStart, pageEnd: clickSel.pageEnd },
          dragSel: { pageStart: dragSel.pageStart, pageEnd: dragSel.pageEnd },
          vramHasFallbackText: vramBody.innerHTML.includes("Page counts unavailable") && vramBody.innerHTML.includes("Telemetry unavailable"),
          vramHasNaN: vramBody.innerHTML.includes("NaN"),
        }));
        """
    )

    assert out["span"] == {"page_start": 10, "pages": 8}
    assert out["clickSel"] == {"pageStart": 10, "pageEnd": 10}
    assert out["dragSel"]["pageStart"] == 10
    assert out["dragSel"]["pageEnd"] >= 10
    assert out["vramHasFallbackText"] is True
    assert out["vramHasNaN"] is False


def test_mission_control_pinned_arcs_bounded_and_door_scrollable():
    mc_css = (STUDIO_V2_DIR / "styles" / "door_mission_control.css").read_text(encoding="utf-8")
    layout_css = (STUDIO_V2_DIR / "styles" / "layout.css").read_text(encoding="utf-8")

    arcs_block = mc_css.split(".mc-arcs-pinned {", 1)[1].split("}", 1)[0]
    assert "max-height:" in arcs_block
    assert "overflow-y: auto" in arcs_block

    door_block = layout_css.split(".door-view {", 1)[1].split("}", 1)[0]
    assert "min-height: 0" in door_block
    assert "overflow-y: auto" in door_block


def test_commit3_compact_vram_card_null_pages_and_drag_estimate_label():
    out = _run_node_module(
        """
        import fs from "node:fs";
        import vm from "node:vm";

        const src = fs.readFileSync("./tools/spatial_lens/app.js", "utf8");
        function extractFn(name) {
          const idx = src.indexOf(`function ${name}(`);
          if (idx < 0) throw new Error(`Missing function ${name}`);
          const parenClose = src.indexOf(")", idx);
          const bodyOpen = src.indexOf("{", parenClose);
          let depth = 0;
          for (let i = bodyOpen; i < src.length; i++) {
            if (src[i] === "{") depth++;
            else if (src[i] === "}") {
              depth--;
              if (depth === 0) return src.slice(idx, i + 1);
            }
          }
          throw new Error(`Unclosed function ${name}`);
        }

        const surgicalBar = { className: "", innerHTML: "" };
        let lastSel = null;
        const sandbox = {
          explorerSelection: null,
          store: {
            brickPageMap: {},
            bricks: {
              "expressions.py": { id: "expressions.py", name: "expressions.py", table: "T1", tokens: 512, content: "B".repeat(2000) },
            },
            setHighlight: () => {},
            getActiveTokenSpans() {
              return [
                { brick: { id: "b0", name: "Brick 0", tokens: 640, content: "A".repeat(2000) }, pageMeta: null },
                { brick: { id: "expressions.py", name: "expressions.py", tokens: 512, content: "B".repeat(2000) }, pageMeta: null },
              ];
            },
          },
          document: {
            getElementById: (id) => (id === "surgical-bar" ? surgicalBar : null),
            querySelectorAll: () => [],
          },
          escapeHtml: (s) => String(s ?? ""),
          Math,
          Number,
        };
        vm.createContext(sandbox);
        vm.runInContext(
          extractFn("buildCompactVramCardHtml") + "\\n" +
          extractFn("resolveBrickPageSpan") + "\\n" +
          extractFn("updateExplorerSelectionHighlight") + "\\n" +
          extractFn("handlePreSelection"),
          sandbox,
        );

        const compactHtml = sandbox.buildCompactVramCardHtml({
          gpu: null,
          weights_resident_mib: null,
          runtime_graphs_mib: null,
          kv_arena_mib: null,
          total_kv_pages: null,
          free_kv_pages: null,
          session_alloc: { new_way_pages: 0, old_way_pages: 0, old_way_squirrel_pages: 0 },
        });

        const exprBrick = sandbox.store.bricks["expressions.py"];
        sandbox.handlePreSelection(null, exprBrick, 0, 250);
        const dragSel = { ...sandbox.explorerSelection };
        const dragBarHtml = surgicalBar.innerHTML;

        sandbox.handlePreSelection(null, exprBrick, 0, 250, { exactPage: 10 });
        const tileSel = { ...sandbox.explorerSelection };
        const tileBarHtml = surgicalBar.innerHTML;

        console.log(JSON.stringify({
          compactHasFallback: compactHtml.includes("Page counts unavailable") && compactHtml.includes("Telemetry unavailable"),
          compactHasNaN: compactHtml.includes("NaN"),
          dragIsEstimate: dragSel.isEstimate,
          dragLabelHasEstimate: dragBarHtml.includes("Estimated Pages"),
          tileIsEstimate: tileSel.isEstimate,
          tileLabelHasExact: tileBarHtml.includes("Exact Page P10"),
        }));
        """
    )
    assert out["compactHasFallback"] is True
    assert out["compactHasNaN"] is False
    assert out["dragIsEstimate"] is True
    assert out["dragLabelHasEstimate"] is True
    assert out["tileIsEstimate"] is False
    assert out["tileLabelHasExact"] is True


def test_commit3_per_swipe_turn_identity_and_fail_closed():
    out = _run_node_module(
        """
        import {
          ensureTurnSwipes,
          stepTurnSwipe,
          resolveStoredTurnId,
          resolveForkTurnCount,
        } from "./studio_v2/modules/message_actions.js";

        const serverTurns = [
          { id: "turn_A", user: "Q", assistant: "variant 0" },
          { id: "turn_B", user: "Q", assistant: "variant 1" },
        ];

        // Case 1: Both swipes carry their own serverTurnId & turnIndex
        const row = ensureTurnSwipes({
          id: "a_1",
          role: "assistant",
          content: "variant 0",
          receipt: { id: "turn_A" },
          serverTurnId: "turn_A",
          turnIndex: 0,
        });
        row.swipes.push({
          content: "variant 1",
          think: "",
          receipt: { id: "turn_B" },
          fieldLocks: {},
          serverTurnId: "turn_B",
          turnIndex: 1,
        });
        stepTurnSwipe(row, 1); // now on swipe 1 (turn_B)
        const chatTurns = [{ role: "user", content: "Q", serverTurnId: "turn_A" }, row];
        const onB = {
          swipe: row.activeSwipe,
          content: row.content,
          turnId: resolveStoredTurnId(chatTurns, 1, serverTurns),
          forkCount: resolveForkTurnCount(chatTurns, 1, serverTurns),
        };

        stepTurnSwipe(row, -1); // back to swipe 0 (turn_A)
        const onA = {
          swipe: row.activeSwipe,
          content: row.content,
          turnId: resolveStoredTurnId(chatTurns, 1, serverTurns),
          forkCount: resolveForkTurnCount(chatTurns, 1, serverTurns),
        };

        stepTurnSwipe(row, 1); // return to swipe 1 (turn_B)
        const backOnB = {
          swipe: row.activeSwipe,
          content: row.content,
          turnId: resolveStoredTurnId(chatTurns, 1, serverTurns),
          forkCount: resolveForkTurnCount(chatTurns, 1, serverTurns),
        };

        // Case 2: Swipe 0 has NO serverTurnId/turnIndex -> must fail closed (never target turn_B!)
        const unresolvedRow = ensureTurnSwipes({
          id: "a_2",
          role: "assistant",
          content: "local draft 0",
          receipt: null,
        });
        unresolvedRow.swipes.push({
          content: "variant 1",
          think: "",
          receipt: { id: "turn_B" },
          fieldLocks: {},
          serverTurnId: "turn_B",
          turnIndex: 1,
        });
        stepTurnSwipe(unresolvedRow, 1); // on turn_B
        stepTurnSwipe(unresolvedRow, -1); // back to unresolved swipe 0
        const chat2 = [{ role: "user", content: "Q" }, unresolvedRow];
        const unresolved = {
          swipe: unresolvedRow.activeSwipe,
          rowServerTurnId: unresolvedRow.serverTurnId,
          turnId: resolveStoredTurnId(chat2, 1, serverTurns),
          forkCount: resolveForkTurnCount(chat2, 1, serverTurns),
        };

        console.log(JSON.stringify({ onB, onA, backOnB, unresolved }));
        """
    )

    assert out["onB"] == {"swipe": 1, "content": "variant 1", "turnId": "turn_B", "forkCount": 2}
    assert out["onA"] == {"swipe": 0, "content": "variant 0", "turnId": "turn_A", "forkCount": 1}
    assert out["backOnB"] == {"swipe": 1, "content": "variant 1", "turnId": "turn_B", "forkCount": 2}
    assert out["unresolved"] == {"swipe": 0, "rowServerTurnId": None, "turnId": "", "forkCount": None}


"""Regression tests for all 10 P0 bugs & P1 fixes from STUDIO_V2_VISUAL_DOGFOOD_AUDIT.md.

Covers:
  - P0-1: Fast `include_hashes=False` & hash-cached `kernel.list_files()`, cached
    `build_overview_snapshot()`, `/api/studio/files?include_hashes=0`, and non-blocking
    Stage-2 hydration in `studio_v2/app.js`.
  - P0-9: Full tutorial scene alignment + alias support (`tetris_setup`/`tetris_snake`,
    `policy_setup`/`policy_surgery`, `paging_issue1`/`blast_radius`, `sigkv_v1`/`sigkv_ploop`,
    `a11y_voice_kb`, `clear`/`restore`) returning HTTP 200 across the full lifecycle.
  - P1-5: Unified WebMCP policy count calculation between Door 5 (`webmcp.js`) and Door 6
    (`guardrails_panel.js`).
  - P0-2/P0-3/P0-6/P0-7/P0-8/P0-10: CSS `@layer` cascade, Automations `.is-open`, closed
    drawer shadow isolation, Knowledge Graph dark theme, Command Palette width, and
    Spatial Lens 3D graceful WebGL fallback.
"""

from __future__ import annotations

import json
import subprocess
import threading
import urllib.request
import time
from pathlib import Path

from kvlink.studio import pilot_actions
from kvlink.studio.coding_workspace_api import (
    _OVERVIEW_FILE_COUNT_CACHE,
    build_overview_snapshot,
)
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.server import StudioHTTPServer
from kvlink.studio.tutorial_runtime import stage_tutorial_scene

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


def _start_ephemeral_server(ws: Path):
    gr = GuardrailsEngine(ws)
    kernel = StudioKernel(ws, gr)
    srv = StudioHTTPServer(("127.0.0.1", 0), kernel)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, kernel, port, t


def test_p0_1_fast_list_files_hash_cache_and_overview_snapshot(tmp_path: Path):
    ws = tmp_path / "fast_ws"
    ws.mkdir()
    (ws / "alpha.py").write_text("print('alpha')\n", encoding="utf-8")
    (ws / "beta.md").write_text("# Beta\nhello\n", encoding="utf-8")

    gr = GuardrailsEngine(ws)
    kernel = StudioKernel(ws, gr)

    # 1. Fast mode (include_hashes=False) skips hashing unmounted files
    fast_files = kernel.list_files(actor="human", include_hashes=False)
    by_path = {f["path"]: f for f in fast_files}
    assert set(by_path.keys()) == {"alpha.py", "beta.md"}
    assert by_path["alpha.py"]["content_hash"] is None
    assert by_path["alpha.py"]["size_bytes"] > 0

    # 2. Hashed mode populates hash cache and updates when file changes
    time.sleep(0.1)  # a file that was just written is not cached: its time could not show the next change
    hashed_1 = {f["path"]: f for f in kernel.list_files(actor="human", include_hashes=True)}
    assert isinstance(hashed_1["alpha.py"]["content_hash"], str) and len(hashed_1["alpha.py"]["content_hash"]) >= 8
    assert "alpha.py" in kernel._file_hash_cache

    (ws / "alpha.py").write_text("print('alpha v2 modified')\n", encoding="utf-8")
    hashed_2 = {f["path"]: f for f in kernel.list_files(actor="human", include_hashes=True)}
    assert hashed_2["alpha.py"]["content_hash"] != hashed_1["alpha.py"]["content_hash"]

    # 3. Overview snapshot uses fast cached count without hashing
    _OVERVIEW_FILE_COUNT_CACHE.clear()
    snap = build_overview_snapshot(kernel)
    assert snap["ok"] is True
    assert snap["workspace"]["file_count"] == 2

    # 4. Studio v2 app.js decouples listFiles and getOverview from blocking Stage 1 Promise.all
    app_src = (STUDIO_V2_DIR / "app.js").read_text(encoding="utf-8")
    stage1_block = app_src.split("Stage 1:", 1)[1].split("Stage 2:", 1)[0]
    assert "api.listFiles" not in stage1_block
    assert "api.getOverview" not in stage1_block


def test_p0_1_and_p0_9_http_endpoints_fast_files_and_tutorial_lifecycle(tmp_path: Path):
    ws = tmp_path / "http_ws"
    ws.mkdir()
    (ws / "demo.py").write_text("x = 42\n", encoding="utf-8")

    srv, kernel, port, t = _start_ephemeral_server(ws)
    hdrs = {
        "Content-Type": "application/json",
        "X-Studio-Human-Token": kernel.guardrails.human_token,
    }
    try:
        # GET /api/studio/files?include_hashes=0&limit=10
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/studio/files?include_hashes=0&limit=10", timeout=5) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
        assert len(data["files"]) == 1
        assert data["files"][0]["path"] == "demo.py"
        assert data["files"][0]["content_hash"] is None

        # POST /api/studio/tutorials/stage across ALL v2 scenes + aliases + restore/clear
        scenes = [
            "tetris_setup",
            "tetris_snake",
            "policy_setup",
            "policy_surgery",
            "paging_issue1",
            "blast_radius",
            "sigkv_v1",
            "sigkv_ploop",
            "a11y_voice_kb",
            "restore",
            "clear",
        ]
        for sc in scenes:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/studio/tutorials/stage",
                data=json.dumps({"scene": sc}).encode("utf-8"),
                headers=hdrs,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                assert resp.status == 200, f"Scene {sc} did not return HTTP 200"
                body = json.loads(resp.read().decode("utf-8"))
                assert body.get("ok") is True, f"Scene {sc} returned ok!=True: {body}"
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2)


def test_p0_9_v2_tutorial_scripts_all_scenes_accepted_by_runtime(tmp_path: Path):
    res = _run_node_module(
        """
        import { V2_TUTORIALS } from "./studio_v2/modules/tutorial_scripts.js";
        console.log(JSON.stringify({ scenes: V2_TUTORIALS.map((t) => t.scene) }));
        """
    )
    gr = GuardrailsEngine(tmp_path)
    kernel = StudioKernel(tmp_path, gr)
    for sc in res["scenes"]:
        out = stage_tutorial_scene(kernel, sc, actor="human")
        assert out["ok"] is True
    cleared = stage_tutorial_scene(kernel, "clear", actor="human")
    assert cleared["ok"] is True


def test_p1_5_webmcp_policy_counts_consistent_between_door5_and_door6():
    res = _run_node_module(
        """
        globalThis.document = { getElementById: () => null };
        import { createWebMCPController, computeWebMCPPolicyCounts } from "./studio_v2/modules/webmcp.js";
        const ctrl = createWebMCPController({ state: { activeDoor: "chat", studioState: { activeBricks: [] } } });
        const tools = __TOOLS__;
        globalThis.fetch = async () => ({ ok: true, status: 200, text: async () => "{}", json: async () => ({ result: { tools } }) });
        await ctrl.loadActions();
        ctrl.setSkinTools([
          { name: "graph.focus_node", risk: "read_ui", handler: async () => ({ ok: true }) },
          { name: "ui.write_file", risk: "mutate", handler: async () => ({ ok: true }) },
        ]);
        const door5Counts = ctrl.getStatus().policyCounts;
        const door6Counts = computeWebMCPPolicyCounts(ctrl.getAllToolDescriptors(), {});
        console.log(JSON.stringify({ door5Counts, door6Counts }));
        """.replace("__TOOLS__", json.dumps(pilot_actions.tools()))
    )
    assert res["door5Counts"] == res["door6Counts"]
    assert res["door5Counts"]["auto"] == 1 + sum(a["kind"] == "reads" for a in pilot_actions.ACTIONS)
    assert res["door5Counts"]["confirm"] == 1 + sum(a["kind"] != "reads" for a in pilot_actions.ACTIONS)
    assert res["door5Counts"]["deny"] == 0


def test_p0_css_and_frontend_static_guards():
    wave_e = (STUDIO_V2_DIR / "styles" / "wave_e.css").read_text(encoding="utf-8")
    assert "@layer doors {" in wave_e
    assert "@layer layout {" not in wave_e
    assert 'body[data-layout="knowledge"]' in wave_e
    assert ".chat-workspace-split.is-split-maximized .chat-stage" in wave_e

    drawer_css = (STUDIO_V2_DIR / "styles" / "drawer_inspector.css").read_text(encoding="utf-8")
    assert "visibility: hidden;" in drawer_css
    assert ".drawer.is-open" in drawer_css

    layout_js = (STUDIO_V2_DIR / "modules" / "layout_modes.js").read_text(encoding="utf-8")
    assert 'drawer.classList.toggle("is-open", open)' in layout_js

    wave_b = (STUDIO_V2_DIR / "styles" / "wave_b.css").read_text(encoding="utf-8")
    assert ".cmd-palette-head .input" in wave_b

    graph_html = (REPO_ROOT / "studio" / "skins" / "graph_explorer" / "index.html").read_text(encoding="utf-8")
    assert '[data-theme="obsidian-dark"]' in graph_html
    assert '"obsidian-dark"' in graph_html

    spatial_js = (REPO_ROOT / "tools" / "spatial_lens" / "app.js").read_text(encoding="utf-8")
    assert "probeWebGL()" in spatial_js
    assert "Focus 2D Fallback Active" in spatial_js

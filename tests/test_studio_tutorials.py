"""Verification tests for KVLink Studio Interactive Penguin Tutorials, Glow Beacons, Helper Agent & Wheel Packaging."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from kvlink.studio.adapters import MIN_THINKING_MAX_TOKENS
from kvlink.studio.docs_kb import CompanionKBIndex
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.server import create_server
from kvlink.studio.tutorial_runtime import (
    STUDIO_UI_TARGETS,
    run_tutorial_helper,
    stage_tutorial_scene,
)

REPO = Path(__file__).resolve().parents[1]
STUDIO = REPO / "studio"


class _MockLiveHelperAdapter:
    """Mock live LLM adapter asserting hard >=65,536 floor and returning structured UI glow actions."""

    name = "mock_helper_llm"
    model_id = "WARMIND-Qwen4-35B-A3B-MOCK"
    supports_kv_bricks = False
    supports_brick_ids = False

    def __init__(self) -> None:
        self.last_max_tokens = 0
        self._cnt = 0

    def health(self) -> dict[str, Any]:
        return {"live": True, "ok": True, "model_id": self.model_id}

    def extract_brick(self, brick_id: str, body_text: str, system_prompt: str = "", primer_text: str = "", model_id: str = "default") -> dict[str, Any]:
        self._cnt += 1
        tok = max(64, len(body_text) // 4)
        return {"ok": True, "brick_id": brick_id, "helios_brick_id": f"h_{brick_id}_{self._cnt}", "tokens": tok, "pages": max(1, (tok + 63) // 64), "extract_ms": 1.0}

    def mount_bus(self, brick_ids: list[str], compose_mode: str = "naive_last", gamma: float = 0.65) -> dict[str, Any]:
        return {"ok": True, "checkpoint_id": "ckpt_tut", "compose_ms": 0.9, "compose_mode": compose_mode, "total_tokens": len(brick_ids) * 256, "total_pages": len(brick_ids) * 4}

    def evict_brick(self, brick_id: str) -> dict[str, Any]:
        return {"ok": True, "brick_id": brick_id}

    def vram_map(self) -> dict[str, Any]:
        return {"bricks": [], "total_pages": 0}

    def stream_completion(self, *, model_id: str, messages: list[dict[str, Any]], max_tokens: int = 65536, **kwargs: Any):
        self.last_max_tokens = int(max_tokens)
        payload = {
            "reply": "The Slot Ribbon shows each independently compiled KV brick behind T0, and I lit it up for you!",
            "actions": [
                {"type": "glow", "targets": ["studio.context_ribbon", "studio.perf_meter", "invalid.target"], "note": "Live LLM glow"},
                {"type": "open_tab", "tab": "kv_inspector"},
                {"type": "run_arbitrary_shell", "cmd": "rm -rf /"},  # MUST be stripped by allowlist sanitizer!
            ],
        }
        yield {"type": "content", "delta": json.dumps(payload)}
        yield {"type": "done", "completion_tokens": 42, "finish_reason": "stop"}


class TestStudioTutorialsAndPackaging(unittest.TestCase):
    def test_tutorials_assets_syntax_zero_hex_and_zero_host_leaks(self) -> None:
        js_path = STUDIO / "tutorials.js"
        css_path = STUDIO / "tutorials.css"
        html_path = STUDIO / "index.html"
        shell_path = STUDIO / "shell.js"
        sdk_path = STUDIO / "studio-sdk.js"
        webmcp_path = STUDIO / "webmcp_bridge.js"
        runtime_path = REPO / "kvlink" / "studio" / "tutorial_runtime.py"

        for p in (js_path, css_path, html_path, shell_path, sdk_path, webmcp_path, runtime_path):
            self.assertTrue(p.exists(), f"Missing {p}")
            txt = p.read_text(encoding="utf-8")
            self.assertNotIn("/mnt/", txt, f"Host /mnt/ path leaked in {p.name}")
            self.assertNotIn("/home/", txt, f"Host /home/ path leaked in {p.name}")

        css_txt = css_path.read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"#[0-9a-fA-F]{3,8}\b", css_txt), "Found hardcoded hex in tutorials.css")
        self.assertIn("prefers-reduced-motion", css_txt)
        self.assertIn('data-a11y-motion="reduce"', css_txt)
        self.assertIn("tutGlowPulse", css_txt)
        self.assertIn("tut-pointer-arrow", css_txt)
        self.assertIn("tut-arrow-reached", css_txt)
        self.assertIn("tutArrowBobDown", css_txt)
        self.assertIn("tutArrowBobUp", css_txt)
        self.assertIn("tutArrowBobLeft", css_txt)
        self.assertIn("tutArrowBobRight", css_txt)
        self.assertIn("tut-yellow-orb", css_txt)
        self.assertIn("tut-orb-evade", css_txt)
        self.assertIn("tut-orb-ripple", css_txt)
        self.assertIn("tut-audio-launch-bar", css_txt)
        self.assertIn("tut-coach-action-pill", css_txt)

        js_txt = js_path.read_text(encoding="utf-8")
        self.assertIn("positionCoachDockNoOverlap", js_txt)
        self.assertIn("buildPointerArrowSvg", js_txt)
        self.assertIn("markTargetReached", js_txt)
        self.assertIn("activeArrowCount", js_txt)
        self.assertIn("moveOrbToElement", js_txt)
        self.assertIn("updateOrbProximity", js_txt)
        self.assertIn("playVoiceClip", js_txt)
        self.assertIn("toggleVoicePlayPause", js_txt)
        self.assertIn("tut-hub-voice-chk", js_txt)
        self.assertIn("bindRealUiListenersForStep", js_txt)
        self.assertIn("try_interactive", js_txt)

        if shutil.which("node"):
            for jsf in (js_path, shell_path, sdk_path, webmcp_path):
                res = subprocess.run(["node", "--check", str(jsf)], capture_output=True, text=True)
                self.assertEqual(res.returncode, 0, f"node --check failed on {jsf.name}: {res.stderr}")

    def test_tutorials_html_shell_wiring_and_recovery_actions(self) -> None:
        html = (STUDIO / "index.html").read_text(encoding="utf-8")
        shell = (STUDIO / "shell.js").read_text(encoding="utf-8")
        js = (STUDIO / "tutorials.js").read_text(encoding="utf-8")

        for dom_id in (
            'href="/tutorials.css"',
            'id="btn-open-tutorials"',
            'id="btn-welcome-tutorials"',
            'id="btn-welcome-helper"',
            'id="tutorial-coach-dock"',
            'id="tutorial-glow-layer"',
            'id="tutorial-orb-layer"',
            'id="tut-yellow-orb"',
            'id="btn-tut-autoplay"',
            'id="btn-tut-voice-playpause"',
            'id="btn-tut-voice"',
            'id="btn-tut-skip"',
            'id="tut-coach-action-pill"',
            'id="tut-helper-box"',
            'id="tut-helper-form"',
            'id="tutorial-hub-overlay"',
            'id="tutorial-complete-overlay"',
        ):
            self.assertIn(dom_id, html, f"Missing {dom_id} in studio/index.html")

        for sym in (
            'import { initTutorials } from "/tutorials.js"',
            '"#tutorial-hub-overlay"',
            '"#tutorial-complete-overlay"',
            '"act_open_tutorials"',
            '"act_open_tutorial_helper"',
            "sendChatPrompt:",
        ):
            self.assertIn(sym, shell, f"Missing {sym} in studio/shell.js")

        for track_id in (
            "penguin_tetris_snake_swap",
            "penguin_store_policy_surgery",
            "penguin_flagship_swarm_paging",
            "sigkv_hotswap_and_coding_ab",
            "a11y_voice_kb_and_helper",
        ):
            self.assertIn(track_id, js)
        for hub_action in ("restore_prior", "another_tutorial", "load_project", "fresh_session"):
            self.assertIn(hub_action, js)

    def test_ephemeral_penguin_scenes_zero_disk_pollution_and_clean_clear(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp).resolve()
            (ws / "README.md").write_text("# User Repo\n", encoding="utf-8")
            before_files = sorted(p.relative_to(ws).as_posix() for p in ws.rglob("*") if p.is_file())
            kernel = StudioKernel(workspace_root=ws, adapter=_MockLiveHelperAdapter())

            # Agent principal must be rejected
            with self.assertRaises(PermissionError):
                stage_tutorial_scene(kernel, "tetris_setup", actor="agent")

            # Run full Penguin Video #2 sequence (Tetris -> Snake -> Evict -> Reload -> Clear)
            r1 = stage_tutorial_scene(kernel, "tetris_setup", actor="human")
            self.assertTrue(r1["ok"])
            self.assertTrue(any(b["id"] == "tut:slot4_game" and "Mini-Tetris" in b["content"] for b in kernel.active_bricks))

            r2 = stage_tutorial_scene(kernel, "tetris_to_snake_swap", actor="human")
            self.assertTrue(r2["ok"])
            self.assertTrue(any(b["id"] == "tut:slot4_game" and "Mini-Snake" in b["content"] for b in kernel.active_bricks))

            r3 = stage_tutorial_scene(kernel, "snake_evict_ram", actor="human")
            self.assertTrue(r3["ok"])
            self.assertFalse(any(b["id"] == "tut:slot4_game" for b in kernel.active_bricks))
            self.assertIn("tut:slot4_game", kernel.vault_bricks)

            r4 = stage_tutorial_scene(kernel, "snake_reload_ram", actor="human")
            self.assertTrue(r4["ok"])
            self.assertTrue(any(b["id"] == "tut:slot4_game" for b in kernel.active_bricks))

            # Store policy, paging + W0, and SIGKV v1->v2 A3_new_notice_sig scenes
            for sc in ("policy_setup", "policy_swap_flash50", "policy_evict", "paging_issue1", "paging_issue2_offload", "sigkv_v1", "sigkv_v2_a3_notice"):
                rs = stage_tutorial_scene(kernel, sc, actor="human")
                self.assertTrue(rs["ok"], f"Scene {sc} failed: {rs}")
                if sc == "sigkv_v2_a3_notice":
                    self.assertIn("verify_session", str(rs.get("ast_signature") or ""))
                    self.assertEqual(rs["regime"]["regime"], "A3_new_notice_sig")

            # Clear removes 100% of ephemeral tutorial bricks
            rc = stage_tutorial_scene(kernel, "clear", actor="human")
            self.assertTrue(rc["ok"])
            self.assertFalse(any(b.get("tutorial_ephemeral") for b in kernel.active_bricks))
            self.assertFalse(any(v.get("tutorial_ephemeral") for v in kernel.vault_bricks.values()))

            # Hard invariant: ZERO user workspace files created or modified on disk!
            after_files = sorted(
                p.relative_to(ws).as_posix()
                for p in ws.rglob("*")
                if p.is_file() and ".kvstudio" not in p.parts
            )
            self.assertEqual(before_files, after_files)

    def test_helper_agent_offline_and_live_llm_with_64k_floor_and_action_sanitizer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp).resolve()
            (ws / "README.md").write_text("# Demo\n", encoding="utf-8")
            adapter = _MockLiveHelperAdapter()
            kernel = StudioKernel(workspace_root=ws, adapter=adapter)

            # 1. Deterministic zero-VRAM local bridge mode (works in ANY browser, offline or online!)
            r_loop = run_tutorial_helper(kernel, "What does p_loop do? Make it glow!", use_llm=False, actor="human")
            self.assertTrue(r_loop["ok"])
            self.assertFalse(r_loop["llm_used"])
            self.assertTrue(any(a["type"] == "open_loop_popover" for a in r_loop["actions"]))
            self.assertTrue(any(a["type"] == "glow" and "studio.loop_oscilloscope" in a["targets"] for a in r_loop["actions"]))

            r_ab = run_tutorial_helper(kernel, "Open Coding A/B and compare Legacy", use_llm=False, actor="human")
            self.assertTrue(any(a["type"] == "open_tab" and a["tab"] == "coding_ab" for a in r_ab["actions"]))

            r_ts = run_tutorial_helper(kernel, "Stage Mini-Tetris to Mini-Snake demo", use_llm=False, actor="human")
            self.assertTrue(any(a["type"] == "stage_scene" and a["scene"] == "tetris_setup" for a in r_ts["actions"]))

            # 2. Live LLM mode enforces hard >=65,536 floor AND strips disallowed actions/targets!
            r_llm = run_tutorial_helper(kernel, "Explain the Slot Ribbon and highlight it", use_llm=True, actor="human")
            self.assertTrue(r_llm["ok"])
            self.assertTrue(r_llm["llm_used"])
            self.assertGreaterEqual(adapter.last_max_tokens, MIN_THINKING_MAX_TOKENS)
            self.assertFalse(any(a["type"] == "run_arbitrary_shell" for a in r_llm["actions"]))
            glow_act = next(a for a in r_llm["actions"] if a["type"] == "glow")
            self.assertEqual(glow_act["targets"], ["studio.context_ribbon", "studio.perf_meter"])
            self.assertNotIn("invalid.target", glow_act["targets"])

    def test_tutorial_http_endpoints_enforce_human_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp).resolve()
            (ws / "README.md").write_text("# HTTP Test\n", encoding="utf-8")
            srv = create_server(host="127.0.0.1", port=0, workspace=ws, adapter_type="openai", backend="http://127.0.0.1:1")
            port = srv.server_address[1]
            token = srv.kernel.guardrails.human_token
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                base = f"http://127.0.0.1:{port}"
                with urllib.request.urlopen(f"{base}/api/studio/tutorials/targets", timeout=3) as r:
                    data = json.loads(r.read().decode("utf-8"))
                    self.assertTrue(data["ok"])
                    self.assertIn("studio.context_ribbon", data["targets"])
                    self.assertEqual(len(data["targets"]), len(STUDIO_UI_TARGETS))

                # Agent principal rejected (403)
                req_bad = urllib.request.Request(
                    f"{base}/api/studio/tutorials/stage?actor=agent",
                    data=json.dumps({"scene": "tetris_setup"}).encode("utf-8"),
                    headers={"Content-Type": "application/json", "X-Studio-Human-Token": token},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req_bad, timeout=3)
                self.assertEqual(ctx.exception.code, 403)

                # Human principal succeeds
                req_ok = urllib.request.Request(
                    f"{base}/api/studio/tutorials/helper",
                    data=json.dumps({"question": "make p_loop glow", "use_llm": False}).encode("utf-8"),
                    headers={"Content-Type": "application/json", "X-Studio-Human-Token": token},
                    method="POST",
                )
                with urllib.request.urlopen(req_ok, timeout=3) as r:
                    hdata = json.loads(r.read().decode("utf-8"))
                    self.assertTrue(hdata["ok"])
                    self.assertTrue(any(a["type"] == "glow" for a in hdata["actions"]))

                # Baked MiniMax-H3 p302 tutorial narration MP3s serve with audio/mpeg MIME + HTTP Range (206)
                vo_dir = STUDIO / "assets" / "tutorial_vo"
                mp3s = sorted(vo_dir.glob("*.mp3"))
                self.assertGreaterEqual(len(mp3s), 26, f"Expected >=26 tutorial MP3 clips in {vo_dir}")
                with urllib.request.urlopen(f"{base}/assets/tutorial_vo/t1_s1.mp3", timeout=3) as r:
                    self.assertEqual(r.status, 200)
                    self.assertIn("audio/mpeg", r.headers.get("Content-Type") or "")
                    self.assertEqual(r.headers.get("Accept-Ranges"), "bytes")
                    full_bytes = r.read()
                    self.assertGreater(len(full_bytes), 5000)

                req_range = urllib.request.Request(
                    f"{base}/assets/tutorial_vo/t1_s1.mp3",
                    headers={"Range": "bytes=0-1023"},
                )
                with urllib.request.urlopen(req_range, timeout=3) as r:
                    self.assertEqual(r.status, 206)
                    self.assertEqual(r.headers.get("Accept-Ranges"), "bytes")
                    self.assertEqual(r.headers.get("Content-Range"), f"bytes 0-1023/{len(full_bytes)}")
                    chunk = r.read()
                    self.assertEqual(len(chunk), 1024)
                    self.assertEqual(chunk, full_bytes[:1024])

                # Launch-time audio default flags injected cleanly into index.html
                with urllib.request.urlopen(f"{base}/", timeout=3) as r:
                    idx_html = r.read().decode("utf-8")
                    self.assertIn("window.__STUDIO_TUTORIAL_AUDIO_DEFAULT__ = true;", idx_html)
                    self.assertIn("window.__STUDIO_TUTORIAL_AUDIO_EXPLICIT__ = false;", idx_html)
            finally:
                srv.shutdown()
                srv.server_close()

            # Verify --mute-tutorial-audio / tutorial_audio_default=False flag propagation
            srv_muted = create_server(
                host="127.0.0.1",
                port=0,
                workspace=ws,
                adapter_type="openai",
                backend="http://127.0.0.1:1",
                tutorial_audio_default=False,
                tutorial_audio_explicit=True,
            )
            port_m = srv_muted.server_address[1]
            th_m = threading.Thread(target=srv_muted.serve_forever, daemon=True)
            th_m.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port_m}/", timeout=3) as r:
                    idx_m = r.read().decode("utf-8")
                    self.assertIn("window.__STUDIO_TUTORIAL_AUDIO_DEFAULT__ = false;", idx_m)
                    self.assertIn("window.__STUDIO_TUTORIAL_AUDIO_EXPLICIT__ = true;", idx_m)
            finally:
                srv_muted.shutdown()
                srv_muted.server_close()

    def test_wheel_packaging_includes_assets_and_companion_kb(self) -> None:
        pyproj = (REPO / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('"kvlink._studio_assets.assets"', pyproj)
        self.assertIn('"kvlink._studio_assets.assets.tutorial_vo"', pyproj)
        self.assertIn('"kvlink._docs_assets"', pyproj)
        self.assertIn('"studio_help_kb.md"', pyproj)

        with tempfile.TemporaryDirectory() as tmp:
            kb = CompanionKBIndex(db_path=Path(tmp) / "kb.db")
            res = kb.search("Interactive Studio Tutorials", top_k=5)
            hits = res.get("hits") if isinstance(res, dict) else res
            self.assertTrue(hits, f"Expected Companion KB to index Interactive Studio Tutorials, got {res}")
            self.assertTrue(any("tutorial" in str(h.get("heading", "")).lower() for h in hits))


if __name__ == "__main__":
    unittest.main()

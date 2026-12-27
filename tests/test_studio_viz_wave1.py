#!/usr/bin/env python3
"""Unit & Wiring Tests for KVLink Studio Visualization Upgrade — Wave 1 (Items #1, #2, #3).

Covers:
  1. Item #1 (Live Reasoning Oscilloscope):
     - `adapters.py:extract_loop_telemetry_event` preserves `wait_governor_applied`,
       `wait_governor_spared_high_conf`, `phase1_nov8_hits`, `phase1_nov8_window`,
       extra `phase1_nov8_*` / `phase1_h20_*` / `wait_governor_*` fields, `p_loop`,
       `h_top20`, and `loop_hits`.
     - Configurable `loop_breaker_mode` (`off` | `monitor` | `nudge`) in `HeliosAdapter`,
       `StudioKernel`, and `POST /api/studio/loop-breaker` (including 400 validation &
       403 human-token auth guard).
     - Bounded 64-sample `reasoningTelemetry` ring buffer on `GET /api/studio/state` and
       live SSE emission during streaming completions.
  2. Item #2 (Shared-VRAM Page Reuse & Mid-Bus Blast-Radius Slot Ribbon):
     - `HeliosAdapter.mount_bus()` preserves `shared_pages_reused`, `allocated_pages`,
       and `view_cache_hit`, while `OpenAIFallbackAdapter.mount_bus()` provides graceful
       defaults (`0`, `0`, `False`).
     - `StudioKernel` tracks `sharedVramStats`, cumulative `tokens_recompute_avoided`,
       `busSlotRibbon`, and enriched `lastBusMutation` fields (`front_untouched_tokens`,
       `back_untouched_tokens`, `patched_tokens`, `compose_ms`, `shared_pages_reused`,
       `allocated_pages`, `view_cache_hit`) on `GET /api/studio/state`.
  3. Item #3 (Everyday-Chat `W0` Working Memory + Arena Sprawl Tape):
     - `GET /api/studio/state` exposes enriched `workingMemory` (`item_count`, `tokens`,
       `budget_tokens`, `pinned_items`, `recent_events`, `sections`).
     - JS/HTML/CSS wiring checks verifying `viz_oscilloscope.js`, `viz_slot_ribbon.js`,
       `viz_w0_memory.js`, `#loop-pill` popover hooks, `#slot-ribbon-bar`, `#sprawl-tape`,
       `R1-0 WFG` badge, `#w0-memory-rail-card`, theme-variable CSS block, and valid
       ES-module syntax via `node --check`.
"""
from __future__ import annotations

import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kvlink.studio.adapters import (
    DEFAULT_LOOP_BREAKER_MODE,
    VALID_LOOP_BREAKER_MODES,
    HeliosAdapter,
    OpenAIFallbackAdapter,
    extract_loop_telemetry_event,
    validate_loop_breaker_mode,
)
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.server import create_server


class _MockHeliosState:
    def __init__(self) -> None:
        self.last_chat_payload: dict = {}
        self.mount_calls: int = 0
        self.next_mount_resp: dict = {
            "checkpoint_id": "ckpt_helios_reuse_1",
            "compose_ms": 0.42,
            "total_tokens": 512,
            "total_pages": 8,
            "shared_pages_reused": 6,
            "allocated_pages": 2,
            "view_cache_hit": True,
            "io_mode": "vram-cow",
        }


def _start_mock_helios_server() -> tuple[ThreadingHTTPServer, _MockHeliosState, str]:
    state = _MockHeliosState()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            return

        def _send_json(self, code: int, obj: dict) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                self._send_json(200, {"data": [{"id": "qwen4-mock-helios"}]})
                return
            if self.path == "/v1/lora/status":
                self._send_json(404, {"error": "not enabled"})
                return
            if self.path == "/v1/kv/bricks":
                self._send_json(404, {"error": "not enabled"})
                return
            if self.path == "/metrics":
                txt = (
                    "flare_total_kv_pages 1024\n"
                    "flare_free_kv_pages 900\n"
                    "flare_cached_kv_pages 64\n"
                    "flare_kv_page_tokens 64\n"
                    "flare_wait_governor_applied_total 3\n"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(txt)))
                self.end_headers()
                self.wfile.write(txt)
                return
            self._send_json(404, {"error": self.path})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            body = json.loads(raw.decode("utf-8"))

            if self.path == "/v1/kv/extract":
                self._send_json(200, {
                    "brick_id": body.get("brick_id"),
                    "n_tokens": 256,
                    "n_pages": 4,
                    "extract_ms": 3.5,
                })
                return

            if self.path == "/v1/kv/mount":
                state.mount_calls += 1
                self._send_json(200, dict(state.next_mount_resp))
                return

            if self.path == "/v1/kv/evict":
                self._send_json(200, {"ok": True, "evicted": 1, "remaining": 0})
                return

            if self.path == "/v1/chat/completions":
                state.last_chat_payload = dict(body)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()

                chunks = [
                    {
                        "choices": [{"delta": {"reasoning_content": "Checking edge cases..."}}],
                        "kvlink_loop": {
                            "p_loop": 0.28,
                            "peak_p_loop": 0.28,
                            "consec_hits": 1,
                            "phase1_nov8_hits": 2,
                            "phase1_nov8_window": 12,
                            "phase1_h20_mean": 1.42,
                            "h_top20": 1.42,
                            "wait_governor_applied": 0,
                            "wait_governor_spared_high_conf": 1,
                            "mode": body.get("loop_breaker_mode", "monitor"),
                            "profile": "python",
                            "reasoning_tokens": 120,
                        },
                    },
                    {
                        "choices": [{"delta": {"reasoning_content": " Wait, let me double check..."}}],
                        "kvlink_loop": {
                            "p_loop": 0.74,
                            "peak_p_loop": 0.74,
                            "consec_hits": 4,
                            "phase1_nov8_hits": 7,
                            "phase1_nov8_window": 12,
                            "phase1_nov8_ratio": 0.583,
                            "phase1_h20_last": 0.61,
                            "h_top20": 0.61,
                            "wait_governor_applied": 2,
                            "wait_governor_spared_high_conf": 1,
                            "triggered": True,
                            "nudge_close_think": body.get("loop_breaker_mode") in ("nudge", "nudge_close_think"),
                            "mode": body.get("loop_breaker_mode", "off"),
                            "profile": "python",
                            "reasoning_tokens": 256,
                        },
                    },
                    {
                        "choices": [{"delta": {"content": "Verified answer."}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 512, "completion_tokens": 32},
                    },
                ]
                for ch in chunks:
                    self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            self._send_json(404, {"error": self.path})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    host, port = srv.server_address
    return srv, state, f"http://{host}:{port}"


class TestWave1AdaptersTelemetry(unittest.TestCase):
    def test_extract_loop_telemetry_preserves_wfg_and_phase1_fields(self) -> None:
        raw_chunk = {
            "kvlink_loop": {
                "p_loop": 0.68123,
                "peak_p_loop": 0.79,
                "consec_hits": 3,
                "loop_hits": 6,
                "phase1_nov8_hits": 6,
                "phase1_nov8_window": 12,
                "phase1_nov8_entropy_gate": True,
                "phase1_h20_mean": 0.91234,
                "phase1_h20_min": 0.44,
                "wait_governor_applied": 2,
                "wait_governor_spared_high_conf": 4,
                "wait_governor_last_reason": "low_entropy_wait_streak",
                "mode": "nudge",
                "profile": "pooled_multilang",
                "reasoning_tokens": 840,
            }
        }
        ev = extract_loop_telemetry_event(raw_chunk)
        self.assertIsNotNone(ev)
        assert ev is not None
        self.assertEqual(ev["type"], "loop_telemetry")
        self.assertAlmostEqual(ev["p_loop"], 0.6812, places=4)
        self.assertAlmostEqual(ev["peak_p_loop"], 0.79, places=4)
        self.assertEqual(ev["wait_governor_applied"], 2)
        self.assertEqual(ev["wait_governor_spared_high_conf"], 4)
        self.assertEqual(ev["wait_governor_last_reason"], "low_entropy_wait_streak")
        self.assertEqual(ev["phase1_nov8_hits"], 6)
        self.assertEqual(ev["phase1_nov8_window"], 12)
        self.assertTrue(ev["phase1_nov8_entropy_gate"])
        self.assertAlmostEqual(ev["h_top20"], 0.9123, places=4)
        self.assertAlmostEqual(ev["phase1_h20_min"], 0.44, places=4)
        self.assertEqual(ev["loop_hits"], 6)
        self.assertEqual(ev["mode"], "nudge")
        self.assertEqual(ev["profile"], "pooled_multilang")

    def test_extract_loop_telemetry_from_top_level_wfg_fields(self) -> None:
        ev = extract_loop_telemetry_event({
            "wait_governor_applied": 1,
            "wait_governor_spared_high_conf": 3,
            "phase1_nov8_hits": 4,
            "phase1_nov8_window": 12,
            "h_top20": 1.15,
        })
        self.assertIsNotNone(ev)
        assert ev is not None
        self.assertEqual(ev["wait_governor_applied"], 1)
        self.assertEqual(ev["wait_governor_spared_high_conf"], 3)
        self.assertEqual(ev["phase1_nov8_hits"], 4)
        self.assertEqual(ev["phase1_nov8_window"], 12)
        self.assertAlmostEqual(ev["h_top20"], 1.15, places=4)

    def test_configurable_loop_breaker_mode_in_helios_adapter(self) -> None:
        self.assertEqual(VALID_LOOP_BREAKER_MODES, ("off", "monitor", "nudge"))
        self.assertEqual(validate_loop_breaker_mode("NUDGE"), "nudge")
        with self.assertRaises(ValueError):
            validate_loop_breaker_mode("turbo")

        ad = HeliosAdapter("http://127.0.0.1:8010")
        self.assertEqual(ad.loop_breaker_mode, DEFAULT_LOOP_BREAKER_MODE)
        p0 = ad.build_completion_payload("qwen4", [{"role": "user", "content": "hi"}])
        # Nobody has chosen anything: thinking that repeats itself is ended
        self.assertEqual(p0["loop_breaker_mode"], "nudge_close_think")
        self.assertTrue(p0["include_loop_telemetry"])

        expected_wire = {"off": ("off", False), "monitor": ("off", True), "nudge": ("nudge_close_think", True)}
        for mode, (wire_mode, want_telem) in expected_wire.items():
            ad.set_loop_breaker_mode(mode)
            payload = ad.build_completion_payload("qwen4", [{"role": "user", "content": "hi"}])
            self.assertEqual(payload["loop_breaker_mode"], wire_mode)
            self.assertEqual(payload["include_loop_telemetry"], want_telem)
            self.assertEqual(ad.capabilities()["loop_breaker_mode"], mode)

        # Explicit per-call override also works
        p_ov = ad.build_completion_payload("qwen4", [{"role": "user", "content": "hi"}], loop_breaker_mode="off")
        self.assertEqual(p_ov["loop_breaker_mode"], "off")
        self.assertFalse(p_ov["include_loop_telemetry"])

    def test_mount_bus_preserves_shared_vram_fields_and_fallback_defaults(self) -> None:
        # OpenAIFallbackAdapter graceful defaults
        oai = OpenAIFallbackAdapter()
        b1 = oai.extract_brick("doc1", "hello world " * 40, "sys", model_id="m1")
        m_oai = oai.mount_bus([b1["helios_brick_id"]])
        self.assertEqual(m_oai["shared_pages_reused"], 0)
        self.assertEqual(m_oai["allocated_pages"], 0)
        self.assertIs(m_oai["view_cache_hit"], False)

        # HeliosAdapter preserves live KvMountResponse fields
        srv, mock_state, url = _start_mock_helios_server()
        try:
            ad = HeliosAdapter(base_url=url)
            res = ad.mount_bus(["sl_a_1", "sl_b_2"])
            self.assertEqual(res["shared_pages_reused"], 6)
            self.assertEqual(res["allocated_pages"], 2)
            self.assertIs(res["view_cache_hit"], True)

            # Prometheus metrics also preserves wait_governor metrics
            gm = ad.metrics()
            self.assertEqual(gm.get("flare_wait_governor_applied_total"), 3)

            # Streaming completion propagates wire loop_breaker_mode & WFG fields to done_ev
            ad.set_loop_breaker_mode("nudge")
            evs = list(ad.stream_completion("qwen4-mock-helios", [{"role": "user", "content": "test"}]))
            self.assertEqual(mock_state.last_chat_payload["loop_breaker_mode"], "nudge_close_think")
            loop_evs = [e for e in evs if e.get("type") == "loop_telemetry"]
            self.assertEqual(len(loop_evs), 2)
            self.assertEqual(loop_evs[1]["wait_governor_applied"], 2)
            self.assertEqual(loop_evs[1]["wait_governor_spared_high_conf"], 1)
            self.assertEqual(loop_evs[1]["phase1_nov8_hits"], 7)
            self.assertEqual(loop_evs[1]["phase1_nov8_window"], 12)
            done_ev = next(e for e in evs if e.get("type") == "done")
            self.assertEqual(done_ev["wait_governor_applied"], 2)
            self.assertEqual(done_ev["wait_governor_spared_high_conf"], 1)
            self.assertEqual(done_ev["phase1_nov8_hits"], 7)
            self.assertEqual(done_ev["phase1_nov8_window"], 12)
            self.assertAlmostEqual(done_ev["h_top20"], 0.61, places=2)
        finally:
            srv.shutdown()
            srv.server_close()


class TestWave1ServerAndKernelState(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.ws = self.base / "ws"
        self.ws.mkdir()
        (self.ws / "pkg").mkdir()
        (self.ws / "pkg" / "front.py").write_text("FRONT_A = 1\n" * 90, encoding="utf-8")
        (self.ws / "pkg" / "mid.py").write_text("MID_V1 = 2\n" * 90, encoding="utf-8")
        (self.ws / "pkg" / "back.py").write_text("BACK_C = 3\n" * 90, encoding="utf-8")
        self.state_dir = self.base / "state"
        self.state_dir.mkdir()
        self.helios_srv, self.helios_state, self.helios_url = _start_mock_helios_server()
        self.studio_srv = create_server(
            host="127.0.0.1",
            port=0,
            workspace=self.ws,
            backend=self.helios_url,
            adapter_type="helios",
            state_dir=self.state_dir,
            audit_path=self.state_dir / "audit.jsonl",
        )
        self.studio_thread = threading.Thread(target=self.studio_srv.serve_forever, daemon=True)
        self.studio_thread.start()
        self.port = self.studio_srv.server_address[1]
        self.token = self.studio_srv.kernel.guardrails.human_token

    def tearDown(self) -> None:
        self.studio_srv.shutdown()
        self.studio_srv.server_close()
        self.helios_srv.shutdown()
        self.helios_srv.server_close()
        self._tmp.cleanup()

    def _req(self, method: str, path: str, body: dict | None = None, *, with_token: bool = True) -> tuple[int, dict]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        headers = {"Host": f"127.0.0.1:{self.port}"}
        if with_token:
            headers["X-Studio-Human-Token"] = self.token
        raw = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            raw = json.dumps(body).encode("utf-8")
        conn.request(method, path, body=raw, headers=headers)
        resp = conn.getresponse()
        data = json.loads(resp.read().decode("utf-8"))
        conn.close()
        return resp.status, data

    def test_loop_breaker_endpoint_validation_and_state_exposure(self) -> None:
        # Unauthenticated POST rejected (403)
        st_unauth, _ = self._req("POST", "/api/studio/loop-breaker", {"mode": "nudge"}, with_token=False)
        self.assertEqual(st_unauth, 403)

        # Invalid mode rejected (400)
        st_bad, bad = self._req("POST", "/api/studio/loop-breaker", {"mode": "invalid_mode"})
        self.assertEqual(st_bad, 400)
        self.assertEqual(bad.get("code"), "INVALID_LOOP_BREAKER_MODE")

        # Missing mode rejected (400)
        st_empty, _ = self._req("POST", "/api/studio/loop-breaker", {})
        self.assertEqual(st_empty, 400)

        # Valid transitions: off -> monitor -> nudge
        for mode in ("off", "monitor", "nudge"):
            st_ok, res = self._req("POST", "/api/studio/loop-breaker", {"mode": mode})
            self.assertEqual(st_ok, 200)
            self.assertTrue(res["ok"])
            self.assertEqual(res["mode"], mode)
            self.assertEqual(res["loop_breaker_mode"], mode)
            self.assertEqual(res["reasoningTelemetry"]["mode"], mode)

        # Ring buffer bounded at 64 samples
        k = self.studio_srv.kernel
        for i in range(70):
            k.record_reasoning_telemetry(
                p_loop=round(min(0.99, i * 0.01), 4),
                h_top20=1.25,
                nov8_hits=i % 12,
                nov8_window=12,
                wait_governor_applied=1 if i == 65 else 0,
                wait_governor_spared_high_conf=1 if i == 66 else 0,
                emit_sse=False,
            )

        st_get, state = self._req("GET", "/api/studio/state")
        self.assertEqual(st_get, 200)
        rt = state["reasoningTelemetry"]
        self.assertEqual(rt["mode"], "nudge")
        self.assertEqual(len(rt["samples"]), 64)
        self.assertEqual(rt["totals"]["samples_recorded"], 70)
        self.assertEqual(rt["totals"]["wait_governor_applied"], 1)
        self.assertEqual(rt["totals"]["wait_governor_spared_high_conf"], 1)
        self.assertEqual(rt["nov8_window"], 12)

    def test_shared_vram_slot_ribbon_and_working_memory_in_state(self) -> None:
        k = self.studio_srv.kernel
        for rel in ("pkg/front.py", "pkg/mid.py", "pkg/back.py"):
            k.mount_file(rel, tier="T1", actor="human")

        # Perform a mid-bus patch on pkg/mid.py
        wres = k.write_file(
            "pkg/mid.py",
            "MID_V2_PATCHED = 99\n" * 90,
            actor="human",
            auto_mount_hot=True,
            preserve_slot=True,
        )
        self.assertTrue(wres["ok"])
        mbr = wres["mid_bus_receipt"]
        self.assertEqual(mbr["action"], "mid_bus_patch")
        self.assertEqual(mbr["mutation_action"], "swap")
        self.assertGreater(mbr["front_untouched_tokens"], 0)
        self.assertGreater(mbr["back_untouched_tokens"], 0)
        self.assertGreater(mbr["patched_tokens"], 0)
        self.assertEqual(mbr["shared_pages_reused"], 6)
        self.assertEqual(mbr["allocated_pages"], 2)
        self.assertIs(mbr["view_cache_hit"], True)

        # Pin a fact into W0 Working Memory and verify enriched snapshot
        k.update_working_memory([
            {"op": "add", "section": "verified_facts", "text": "Helios reuses 6 physical KV pages on mid-bus edits", "source_file": "pkg/mid.py"},
        ], actor="human")

        st_code, state = self._req("GET", "/api/studio/state")
        self.assertEqual(st_code, 200)

        # Item #2: sharedVramStats & busSlotRibbon
        sv = state["sharedVramStats"]
        self.assertGreaterEqual(sv["mount_count"], 4)
        self.assertEqual(sv["last_shared_pages_reused"], 6)
        self.assertEqual(sv["last_allocated_pages"], 2)
        self.assertIs(sv["last_view_cache_hit"], True)
        self.assertGreater(sv["tokens_recompute_avoided"], 0)

        ribbon = state["busSlotRibbon"]
        self.assertGreaterEqual(len(ribbon["slots"]), 3)
        self.assertEqual(ribbon["shared_pages_reused"], 6)
        self.assertEqual(ribbon["allocated_pages"], 2)
        self.assertIs(ribbon["view_cache_hit"], True)
        self.assertGreater(ribbon["tokens_recompute_avoided"], 0)
        self.assertIsNotNone(ribbon["last_mutation"])

        # Item #3: workingMemory
        wm = state["workingMemory"]
        self.assertGreaterEqual(wm["revision"], 1)
        self.assertEqual(wm["item_count"], 1)
        self.assertGreater(wm["tokens"], 0)
        self.assertEqual(wm["budget_tokens"], 600)
        self.assertEqual(len(wm["pinned_items"]), 1)
        self.assertGreaterEqual(len(wm["recent_events"]), 1)
        self.assertEqual(wm["recent_events"][-1]["kind"], "promote")

    def test_streaming_chat_records_reasoning_telemetry_live(self) -> None:
        k = self.studio_srv.kernel
        k.set_loop_breaker_mode("nudge")
        evs = list(k.stream_chat("Inspect loop telemetry", enable_tools=False, max_tokens=65536))
        loop_evs = [payload for name, payload in evs if name == "loop_telemetry"]
        self.assertEqual(len(loop_evs), 2)
        self.assertEqual(loop_evs[-1]["wait_governor_applied"], 2)
        self.assertEqual(loop_evs[-1]["phase1_nov8_hits"], 7)

        rt = k.get_state()["reasoningTelemetry"]
        self.assertGreaterEqual(len(rt["samples"]), 2)
        self.assertEqual(rt["latest"]["wait_governor_applied"], 2)
        self.assertEqual(rt["latest"]["phase1_nov8_hits"], 7)
        self.assertEqual(rt["mode"], "nudge")


class TestWave1FrontendWiringAndSyntax(unittest.TestCase):
    def test_wave1_js_html_css_wiring_and_no_host_paths(self) -> None:
        studio_dir = REPO_ROOT / "studio"
        index_html = (studio_dir / "index.html").read_text(encoding="utf-8")
        shell_js = (studio_dir / "shell.js").read_text(encoding="utf-8")
        sdk_js = (studio_dir / "studio-sdk.js").read_text(encoding="utf-8")
        styles_css = (studio_dir / "styles.css").read_text(encoding="utf-8")
        skin_js = (studio_dir / "skins" / "code_ide" / "skin.js").read_text(encoding="utf-8")
        arena_js = (studio_dir / "skins" / "code_ide" / "arena_panel.js").read_text(encoding="utf-8")

        viz_osc = studio_dir / "viz_oscilloscope.js"
        viz_rib = studio_dir / "viz_slot_ribbon.js"
        viz_w0 = studio_dir / "viz_w0_memory.js"
        self.assertTrue(viz_osc.is_file(), "Missing studio/viz_oscilloscope.js")
        self.assertTrue(viz_rib.is_file(), "Missing studio/viz_slot_ribbon.js")
        self.assertTrue(viz_w0.is_file(), "Missing studio/viz_w0_memory.js")

        # Item #1 hooks
        self.assertIn('id="loop-pill"', index_html)
        self.assertIn('id="loop-osc-popover"', index_html)
        self.assertIn("/viz_oscilloscope.js", shell_js)
        self.assertIn("/api/studio/loop-breaker", sdk_js)
        self.assertIn("R1-0 WFG", arena_js)

        # Item #2 hooks
        self.assertIn('id="slot-ribbon-bar"', index_html)
        self.assertIn('id="ribbon-blast-pills"', index_html)
        self.assertIn("/viz_slot_ribbon.js", shell_js)
        self.assertIn("renderSharedVramChipsHtml", skin_js)

        # Item #3 hooks
        self.assertIn('id="w0-memory-rail-card"', index_html)
        self.assertIn("/viz_w0_memory.js", shell_js)
        self.assertIn('id="sprawl-tape"', arena_js)
        self.assertIn("paged_out", arena_js)
        self.assertIn("est_prompt_tokens", arena_js)

        # Wave 1 CSS marker block
        self.assertIn("/* === WAVE 1: OSCILLOSCOPE + SLOT RIBBON + W0 === */", styles_css)
        self.assertIn("/* === END WAVE 1 === */", styles_css)

        # Hygiene: zero host-specific mount/home paths embedded in Wave 1 JS/test files
        mnt_prefix = "/" + "mnt/"
        home_prefix = "/" + "home/"
        for fpath in (viz_osc, viz_rib, viz_w0, Path(__file__)):
            txt = fpath.read_text(encoding="utf-8")
            self.assertNotIn(mnt_prefix, txt, f"Host path leak in {fpath.name}")
            self.assertNotIn(home_prefix, txt, f"Host path leak in {fpath.name}")

    def test_node_syntax_check_on_all_wave1_js_files(self) -> None:
        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin, "node is required for JS syntax verification")
        js_files = [
            REPO_ROOT / "studio" / "viz_oscilloscope.js",
            REPO_ROOT / "studio" / "viz_slot_ribbon.js",
            REPO_ROOT / "studio" / "viz_w0_memory.js",
            REPO_ROOT / "studio" / "studio-sdk.js",
            REPO_ROOT / "studio" / "shell.js",
            REPO_ROOT / "studio" / "skins" / "code_ide" / "skin.js",
            REPO_ROOT / "studio" / "skins" / "code_ide" / "arena_panel.js",
        ]
        for js_path in js_files:
            proc = subprocess.run(
                [node_bin, "--check", str(js_path)],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"node --check failed on {js_path.name}: {proc.stderr}",
            )

    def test_wave1_js_runtime_svg_chips_and_arena_reducer(self) -> None:
        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin)
        js_script = """
import { renderOscilloscopeSvg } from './studio/viz_oscilloscope.js';
import { renderSharedVramChipsHtml } from './studio/viz_slot_ribbon.js';
import { reduceArenaState } from './studio/skins/code_ide/arena_panel.js';

const idleSvg = renderOscilloscopeSvg([], { threshold: 0.65, mode: 'monitor' });
if (!idleSvg.includes('Awaiting live reasoning stream')) throw new Error('idle SVG missing hint');

const activeSvg = renderOscilloscopeSvg([
  { p_loop: 0.22, h_top20: 1.5, wait_governor_applied: 0, wait_governor_spared_high_conf: 1 },
  { p_loop: 0.78, h_top20: 0.55, wait_governor_applied: 2, wait_governor_spared_high_conf: 0, triggered: true },
], { threshold: 0.65, mode: 'nudge' });
if (!activeSvg.includes('<polyline') || !activeSvg.includes('R1-0 WFG applied')) {
  throw new Error('active oscilloscope SVG missing dual traces or WFG marker');
}

const chipsHtml = renderSharedVramChipsHtml({
  lastMount: { shared_pages_reused: 12, allocated_pages: 4, view_cache_hit: true },
  sharedVramStats: { cumulative_shared_pages_reused: 24, tokens_recompute_avoided: 4096, view_cache_hits: 3, reuse_ratio_pct: 75 },
  lastBusMutation: { action: '<script>mid_bus_patch</script>', front_untouched_tokens: 1024, back_untouched_tokens: 2048, compose_ms: 0.6 },
});
if (!chipsHtml.includes('Shared Pages Reused') || !chipsHtml.includes('HIT') || chipsHtml.includes('<script>')) {
  throw new Error('shared VRAM chips missing data or failed XSS escaping');
}

const arena = reduceArenaState([
  { type: 'turn_start', t_ms: 10, turn_index: 1, lane: 'sprawl', message: 'Fix bug 1' },
  { type: 'turn_start', t_ms: 12, turn_index: 1, lane: 'kvos', message: 'Fix bug 1' },
  { type: 'tool_result', t_ms: 20, turn_index: 1, lane: 'sprawl', name: 'read_file', step_index: 1, est_prompt_tokens: 12000 },
  { type: 'loop_telemetry', t_ms: 25, turn_index: 1, lane: 'kvos', p_loop: 0.71, wait_governor_applied: 1, wait_governor_spared_high_conf: 2, phase1_nov8_hits: 5, phase1_nov8_window: 12 },
  { type: 'done', t_ms: 30, turn_index: 1, lane: 'kvos', prompt_tokens: 4000, paged_out: true },
  { type: 'turn_start', t_ms: 40, turn_index: 2, lane: 'kvos', message: 'Fix bug 2' },
], Infinity);
if (arena.kvos.turns[0].wfg_applied !== 1 || arena.kvos.turns[0].wfg_spared !== 2 || arena.kvos.turns[0].nov8_hits !== 5) {
  throw new Error('arena reducer did not preserve R1-0 WFG telemetry');
}
if (!arena.kvos.turns[0].paged_out || arena.sprawl.stepTokenBurn.length !== 1 || arena.sprawl.stepTokenBurn[0].tokens !== 12000) {
  throw new Error('arena reducer did not preserve paged_out or per-step est_prompt_tokens');
}
console.log('WAVE1_JS_OK');
"""
        proc = subprocess.run(
            [node_bin, "--input-type=module", "-e", js_script],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, f"Node runtime check failed: {proc.stderr}")
        self.assertIn("WAVE1_JS_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()

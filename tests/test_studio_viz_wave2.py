#!/usr/bin/env python3
"""Zero-GPU Unit & Contract Tests for KVLink Studio Visualization Upgrade Wave 2.

Covers:
  1. Item #4 (`SIGKV` Live Multi-Agent Slot Monitor & Hot-Swap Console):
     - Exact Helios `GET /v1/kv/active` (`KvActiveResponse`) & `POST /v1/kv/hotswap`
       (`KvHotSwapRequest` / `KvHotSwapResponse`) wire contract in `HeliosAdapter`.
     - Graceful HTTP 404 & offline/unreachable handling (zero tracebacks) + OpenAI/llama.cpp stubs.
     - Studio `GET /api/studio/sigkv/active` & `POST /api/studio/sigkv/hotswap` confirm-token gate,
       invalid `excise_think_mode` / splice-bound rejection, Sterile Cockpit (`thinking_open=false`)
       lock + explicit `force_sterile_override=true`, bounded `hotswap_history`, and principal scoping.
  2. Item #5 (4-Zone Virtual KV Address Ruler + `FreePages`/`SnapshotSlots` Leak-Watch Sparkline):
     - `PerfMonitor` bounded 60-sample `vram_conservation_history`, monotonic idle leak-drift detection,
       legitimate mount non-false-alarm, recovery, and snapshot-slot low-water mark alerts.
     - 4-Zone `virtualAddressZones` page-range (`[page_start..page_end)`) & `ΔL == 0` slab fill % / slack math
       across Zone 0 (T0), Zone 1 (Static Pool), Zone 2 (Dynamic/Hot-Patched), and Zone 3 (T2 + decode tail).
  3. Frontend JS/HTML/CSS wiring, theme-token hygiene, and `node --check` syntax validation.
"""
from __future__ import annotations

import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kvlink.studio.adapters import HeliosAdapter, OpenAIFallbackAdapter
from kvlink.studio.guardrails import CallerView, GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.llama_adapter import LlamaCppAdapter
from kvlink.studio.perf import MAX_CONSERVATION_SAMPLES, PerfMonitor
from kvlink.studio.server import create_server


class _MockHeliosSigkvState:
    """Mutable state backing a local mock Helios HTTP server for deterministic contract tests."""

    def __init__(self) -> None:
        self.expose_sigkv: bool = True
        self.active_slots: list[dict[str, Any]] = [
            {
                "agent_id": "agent_a",
                "slot": 0,
                "phase": "decoding",
                "prompt_tokens": 32000,
                "consumed_tokens": 32410,
                "generated_tokens": 410,
                "thinking_open": True,
                "checkpoint_id": "ckpt_001",
                "shared_pages_count": 500,
                "private_pages_count": 12,
                "hotswap_count": 0,
            },
            {
                "agent_id": "agent_sterile",
                "slot": 1,
                "phase": "decoding",
                "prompt_tokens": 16000,
                "consumed_tokens": 16256,
                "generated_tokens": 256,
                "thinking_open": False,
                "checkpoint_id": "ckpt_002",
                "shared_pages_count": 250,
                "private_pages_count": 4,
                "hotswap_count": 1,
            },
        ]
        self.captured_hotswap_requests: list[dict[str, Any]] = []
        self.metrics_free_pages: int = 1800
        self.metrics_total_pages: int = 2048
        self.metrics_free_snapshots: int = 14
        self.metrics_snapshot_capacity: int = 16
        self.metrics_active_requests: int = 0


def _start_mock_helios_server(state: _MockHeliosSigkvState) -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, code: int, obj: Any) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                self._send_json(200, {"data": [{"id": "qwen4-35b-a3b-dpov4"}]})
                return
            if self.path == "/v1/lora/status":
                self._send_json(404, {"error": "not found"})
                return
            if self.path == "/v1/kv/bricks":
                self._send_json(
                    200,
                    {
                        "bricks": [],
                        "arena": {
                            "total_pages": state.metrics_total_pages,
                            "free_pages": state.metrics_free_pages,
                            "prefix_cached_pages": 64,
                            "snapshot_backing_pages": 32,
                            "kvlink_brick_pages": 32,
                            "kvlink_brick_count": 2,
                        },
                        "nvme_enabled": False,
                    },
                )
                return
            if self.path == "/metrics":
                txt = "\n".join(
                    [
                        f"flare_total_kv_pages {state.metrics_total_pages}",
                        f"flare_free_kv_pages {state.metrics_free_pages}",
                        "flare_cached_kv_pages 64",
                        "flare_kv_page_tokens 64",
                        f"flare_snapshot_capacity {state.metrics_snapshot_capacity}",
                        f"flare_free_snapshots {state.metrics_free_snapshots}",
                        "flare_snapshot_backing_pages 32",
                        f"flare_active_requests {state.metrics_active_requests}",
                        "flare_free_request_slots 8",
                    ]
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(txt)))
                self.end_headers()
                self.wfile.write(txt)
                return
            if self.path == "/v1/kv/active":
                if not state.expose_sigkv:
                    self._send_json(404, {"error": "route not found"})
                    return
                self._send_json(200, {"active": state.active_slots})
                return
            self._send_json(404, {"error": f"unknown GET {self.path}"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            body = json.loads(raw.decode("utf-8"))
            if self.path == "/v1/kv/hotswap":
                if not state.expose_sigkv:
                    self._send_json(404, {"error": "route not found"})
                    return
                state.captured_hotswap_requests.append(body)
                targets = (
                    [s["agent_id"] for s in state.active_slots]
                    if body.get("all")
                    else list(body.get("agent_ids") or [])
                )
                excised = 0
                if body.get("excise_think_mode") == "splice_pages":
                    excised = max(0, int(body.get("excise_page_end") or 0) - int(body.get("excise_page_start") or 0))
                elif body.get("excise_think_mode") == "rewind_to_prompt":
                    excised = 12
                injected = 40 if body.get("inject_text") else 0
                results = []
                for aid in targets:
                    slot = next((s for s in state.active_slots if s["agent_id"] == aid), None)
                    p_cons = int(slot["consumed_tokens"]) if slot else 32410
                    p_gen = int(slot["generated_tokens"]) if slot else 410
                    shared = int(slot["shared_pages_count"]) if slot else 500
                    results.append(
                        {
                            "agent_id": aid,
                            "status": "ok",
                            "paused_at_consumed_tokens": p_cons,
                            "paused_at_generated_tokens": p_gen,
                            "new_checkpoint_id": f"ckpt_swapped_{aid}",
                            "new_consumed_tokens": p_cons + injected,
                            "injected_tokens": injected,
                            "excised_pages": excised,
                            "shared_pages_reused": shared,
                            "allocated_pages": max(0, int(body.get("page_end") or 0) - int(body.get("page_start") or 0)),
                            "hotswap_ms": 10.2,
                            "error": None,
                        }
                    )
                self._send_json(200, {"results": results, "total_ms": 10.5})
                return
            self._send_json(404, {"error": f"unknown POST {self.path}"})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}"


class TestHeliosSigkvAdapterContract(unittest.TestCase):
    """Verify exact Helios `KvActiveResponse` / `KvHotSwapRequest` / `KvHotSwapResponse` contract."""

    def setUp(self) -> None:
        self.mock_state = _MockHeliosSigkvState()
        self.srv, self.base_url = _start_mock_helios_server(self.mock_state)

    def tearDown(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()

    def test_list_active_slots_and_hotswap_exact_schema(self) -> None:
        adapter = HeliosAdapter(base_url=self.base_url)

        act = adapter.list_active_slots()
        self.assertTrue(act["ok"])
        self.assertTrue(act["supported"])
        self.assertEqual(act["status"], 200)
        self.assertEqual(len(act["active"]), 2)
        s0 = act["active"][0]
        self.assertEqual(s0["agent_id"], "agent_a")
        self.assertEqual(s0["slot"], 0)
        self.assertEqual(s0["phase"], "decoding")
        self.assertEqual(s0["prompt_tokens"], 32000)
        self.assertEqual(s0["consumed_tokens"], 32410)
        self.assertEqual(s0["generated_tokens"], 410)
        self.assertTrue(s0["thinking_open"])
        self.assertEqual(s0["checkpoint_id"], "ckpt_001")
        self.assertEqual(s0["shared_pages_count"], 500)
        self.assertEqual(s0["private_pages_count"], 12)
        self.assertEqual(s0["hotswap_count"], 0)
        self.assertTrue(adapter.capabilities()["supports_sigkv"])

        req_payload = {
            "agent_ids": ["agent_a"],
            "all": False,
            "page_start": 12,
            "page_end": 42,
            "replacement_brick_id": "brick_v2",
            "inject_text": "<kv_update slot='12..42'>updated</kv_update>",
            "excise_think_mode": "none",
            "excise_page_start": None,
            "excise_page_end": None,
        }
        hs = adapter.hotswap_slot(req_payload)
        self.assertTrue(hs["ok"])
        self.assertTrue(hs["supported"])
        self.assertEqual(hs["total_ms"], 10.5)
        self.assertEqual(len(hs["results"]), 1)
        r0 = hs["results"][0]
        self.assertEqual(r0["agent_id"], "agent_a")
        self.assertEqual(r0["status"], "ok")
        self.assertEqual(r0["paused_at_consumed_tokens"], 32410)
        self.assertEqual(r0["paused_at_generated_tokens"], 410)
        self.assertEqual(r0["new_checkpoint_id"], "ckpt_swapped_agent_a")
        self.assertEqual(r0["new_consumed_tokens"], 32450)
        self.assertEqual(r0["injected_tokens"], 40)
        self.assertEqual(r0["excised_pages"], 0)
        self.assertEqual(r0["shared_pages_reused"], 500)
        self.assertEqual(r0["allocated_pages"], 30)
        self.assertAlmostEqual(r0["hotswap_ms"], 10.2)
        self.assertIsNone(r0["error"])

        # Verify wire payload sent to Helios matches exact KvHotSwapRequest field names byte-for-byte
        self.assertEqual(len(self.mock_state.captured_hotswap_requests), 1)
        sent = self.mock_state.captured_hotswap_requests[0]
        self.assertEqual(
            set(sent.keys()),
            {
                "agent_ids",
                "all",
                "page_start",
                "page_end",
                "replacement_brick_id",
                "inject_text",
                "excise_think_mode",
                "excise_page_start",
                "excise_page_end",
            },
        )
        self.assertEqual(sent, req_payload)

    def test_404_and_offline_and_fallback_stubs_graceful(self) -> None:
        # 1. Pre-SIGKV Helios returning 404
        self.mock_state.expose_sigkv = False
        adapter = HeliosAdapter(base_url=self.base_url)
        act404 = adapter.list_active_slots()
        self.assertTrue(act404["ok"])
        self.assertFalse(act404["supported"])
        self.assertEqual(act404["status"], 404)
        self.assertEqual(act404["active"], [])

        hs404 = adapter.hotswap_slot({"agent_ids": ["agent_a"], "excise_think_mode": "none"})
        self.assertFalse(hs404["ok"])
        self.assertFalse(hs404["supported"])
        self.assertEqual(hs404["status"], 404)

        # 2. Offline / unreachable port (zero tracebacks)
        dead = HeliosAdapter(base_url="http://127.0.0.1:1")
        act_dead = dead.list_active_slots()
        self.assertFalse(act_dead["ok"])
        self.assertFalse(act_dead["supported"])
        self.assertEqual(act_dead["active"], [])
        self.assertTrue(act_dead["error"])

        hs_dead = dead.hotswap_slot({"agent_ids": ["agent_a"], "excise_think_mode": "none"})
        self.assertFalse(hs_dead["ok"])
        self.assertFalse(hs_dead["supported"])

        # 3. OpenAI & llama.cpp safe stubs
        for stub in (OpenAIFallbackAdapter(), LlamaCppAdapter()):
            sa = stub.list_active_slots()
            self.assertFalse(sa["supported"])
            self.assertEqual(sa["active"], [])
            sh = stub.hotswap_slot({"agent_ids": ["agent_a"], "excise_think_mode": "none"})
            self.assertFalse(sh["ok"])
            self.assertFalse(sh["supported"])


class TestStudioSigkvHttpRoutes(unittest.TestCase):
    """Test `/api/studio/sigkv/active` and `/api/studio/sigkv/hotswap` security & Sterile Cockpit guards."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self._tmp.name) / "ws"
        self.ws.mkdir()
        (self.ws / "main.py").write_text("def compute(x):\n    return x * 2\n", encoding="utf-8")
        self.mock_state = _MockHeliosSigkvState()
        self.helios_srv, self.helios_url = _start_mock_helios_server(self.mock_state)
        self.studio_srv = create_server(
            host="127.0.0.1",
            port=0,
            workspace=self.ws,
            backend=self.helios_url,
            adapter_type="helios",
            audit_path=Path(self._tmp.name) / "audit.jsonl",
            state_dir=Path(self._tmp.name) / "state",
        )
        self.port = self.studio_srv.server_address[1]
        self.token = self.studio_srv.kernel.guardrails.human_token
        self.t = threading.Thread(target=self.studio_srv.serve_forever, daemon=True)
        self.t.start()

    def tearDown(self) -> None:
        self.studio_srv.shutdown()
        self.studio_srv.server_close()
        self.helios_srv.shutdown()
        self.helios_srv.server_close()
        self._tmp.cleanup()

    def _req(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        *,
        with_human_token: bool = True,
    ) -> tuple[int, dict[str, Any]]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        headers: dict[str, str] = {"Host": f"127.0.0.1:{self.port}"}
        if with_human_token:
            headers["X-Studio-Human-Token"] = self.token
        raw = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            raw = json.dumps(body).encode("utf-8")
        conn.request(method, path, body=raw, headers=headers)
        resp = conn.getresponse()
        data = json.loads(resp.read().decode("utf-8"))
        status = resp.status
        conn.close()
        return status, data

    def test_confirm_token_mode_validation_and_sterile_cockpit_guard(self) -> None:
        # 1. Agent / unauthenticated GET /api/studio/sigkv/active hides confirm_token & history
        st_agent, data_agent = self._req("GET", "/api/studio/sigkv/active", with_human_token=False)
        self.assertEqual(st_agent, 200)
        self.assertTrue(data_agent["supported"])
        self.assertIsNone(data_agent["confirm_token"])
        self.assertEqual(data_agent["hotswap_history"], [])

        # 2. Human GET /api/studio/sigkv/active returns confirm_token + active slots
        st, data = self._req("GET", "/api/studio/sigkv/active")
        self.assertEqual(st, 200)
        self.assertTrue(data["supported"])
        self.assertEqual(len(data["active"]), 2)
        confirm_token = data["confirm_token"]
        self.assertTrue(isinstance(confirm_token, str) and confirm_token.startswith("sigkv_"))

        # 3. Missing or wrong confirm_token rejected with 403
        st_bad_tok, res_bad_tok = self._req(
            "POST",
            "/api/studio/sigkv/hotswap",
            {
                "confirm_token": "sigkv_wrong_token",
                "agent_ids": ["agent_a"],
                "page_start": 0,
                "page_end": 4,
                "replacement_brick_id": "brick_v2",
                "excise_think_mode": "none",
            },
        )
        self.assertEqual(st_bad_tok, 403)
        self.assertEqual(res_bad_tok["code"], "INVALID_CONFIRM_TOKEN")

        # 4. Invalid excise_think_mode rejected with 400
        st_bad_mode, res_bad_mode = self._req(
            "POST",
            "/api/studio/sigkv/hotswap",
            {
                "confirm_token": confirm_token,
                "agent_ids": ["agent_a"],
                "excise_think_mode": "nuke_everything",
            },
        )
        self.assertEqual(st_bad_mode, 400)
        self.assertEqual(res_bad_mode["code"], "INVALID_EXCISE_THINK_MODE")

        # 5. splice_pages without valid excise bounds rejected with 400
        st_bad_splice, res_bad_splice = self._req(
            "POST",
            "/api/studio/sigkv/hotswap",
            {
                "confirm_token": confirm_token,
                "agent_ids": ["agent_a"],
                "excise_think_mode": "splice_pages",
                "excise_page_start": 5,
                "excise_page_end": 2,
            },
        )
        self.assertEqual(st_bad_splice, 400)
        self.assertEqual(res_bad_splice["code"], "INVALID_EXCISE_BOUNDS")

        # 6. Sterile Cockpit guard rejects thinking_open == false unless force_sterile_override=True
        st_lock, res_lock = self._req(
            "POST",
            "/api/studio/sigkv/hotswap",
            {
                "confirm_token": confirm_token,
                "agent_ids": ["agent_sterile"],
                "page_start": 4,
                "page_end": 12,
                "replacement_brick_id": "brick_v2",
                "excise_think_mode": "none",
            },
        )
        self.assertEqual(st_lock, 409)
        self.assertEqual(res_lock["code"], "STERILE_COCKPIT_LOCKED")
        self.assertEqual(res_lock["locked_agents"], ["agent_sterile"])
        self.assertEqual(len(self.mock_state.captured_hotswap_requests), 0)

        # 7. Interruptible slot (thinking_open == true) succeeds & records receipt
        st_ok, res_ok = self._req(
            "POST",
            "/api/studio/sigkv/hotswap",
            {
                "confirm_token": confirm_token,
                "agent_ids": ["agent_a"],
                "all": False,
                "page_start": 12,
                "page_end": 42,
                "replacement_brick_id": "brick_v2",
                "inject_text": "<kv_update>new spec</kv_update>",
                "excise_think_mode": "rewind_to_prompt",
            },
        )
        self.assertEqual(st_ok, 200)
        self.assertTrue(res_ok["ok"])
        self.assertEqual(res_ok["results"][0]["shared_pages_reused"], 500)
        self.assertEqual(res_ok["results"][0]["allocated_pages"], 30)
        self.assertEqual(res_ok["results"][0]["excised_pages"], 12)
        self.assertEqual(len(res_ok["hotswap_history"]), 1)
        # Studio-only fields must NOT leak onto wire request to Helios
        wire_sent = self.mock_state.captured_hotswap_requests[-1]
        self.assertNotIn("confirm_token", wire_sent)
        self.assertNotIn("force_sterile_override", wire_sent)

        # 8. Explicit force_sterile_override=True unlocks Sterile Cockpit slot cleanly
        st_ovr, res_ovr = self._req(
            "POST",
            "/api/studio/sigkv/hotswap",
            {
                "confirm_token": confirm_token,
                "agent_ids": ["agent_sterile"],
                "page_start": 4,
                "page_end": 12,
                "replacement_brick_id": "brick_v3",
                "excise_think_mode": "splice_pages",
                "excise_page_start": 0,
                "excise_page_end": 3,
                "force_sterile_override": True,
            },
        )
        self.assertEqual(st_ovr, 200)
        self.assertTrue(res_ovr["ok"])
        self.assertEqual(res_ovr["results"][0]["agent_id"], "agent_sterile")
        self.assertEqual(res_ovr["results"][0]["excised_pages"], 3)
        self.assertTrue(res_ovr["receipt"]["force_sterile_override"])
        self.assertEqual(len(res_ovr["hotswap_history"]), 2)

        # 9. Narrowed agent actor cannot trigger POST /api/studio/sigkv/hotswap even with token
        st_na, _ = self._req(
            "POST",
            "/api/studio/sigkv/hotswap?actor=agent",
            {"confirm_token": confirm_token, "agent_ids": ["agent_a"], "excise_think_mode": "none"},
        )
        self.assertEqual(st_na, 403)

    def test_vram_conservation_history_via_http_endpoints(self) -> None:
        # Poll /api/studio/kv/vram_map across 4 monotonically dropping idle snapshots -> leak_alert
        for free_p in (1800, 1790, 1780, 1770):
            self.mock_state.metrics_free_pages = free_p
            st, vm = self._req("GET", "/api/studio/kv/vram_map")
            self.assertEqual(st, 200)
            self.assertIn("vram_conservation_history", vm)
            self.assertIn("virtual_address_zones", vm)
            self.assertEqual(len(vm["virtual_address_zones"]), 4)

        self.assertGreaterEqual(len(vm["vram_conservation_history"]), 4)
        self.assertEqual(vm["vram_conservation_status"]["leak_status"], "leak_alert")
        self.assertEqual(vm["vram_conservation_status"]["drift_pages"], 30)

        st_perf, perf = self._req("GET", "/api/studio/perf")
        self.assertEqual(st_perf, 200)
        self.assertIn("vram_conservation_history", perf)
        self.assertIn("virtual_address_zones", perf)
        self.assertEqual(perf["vram_conservation_status"]["leak_status"], "leak_alert")

        st_state, state = self._req("GET", "/api/studio/state")
        self.assertEqual(st_state, 200)
        self.assertIn("virtualAddressZones", state)
        self.assertEqual(len(state["virtualAddressZones"]), 4)
        self.assertIn("vramConservationHistory", state)
        self.assertEqual(state["vramConservationStatus"]["leak_status"], "leak_alert")


class TestConservationSparklineAndAddressZones(unittest.TestCase):
    """Test Item #5: PerfMonitor conservation leak detector & 4-Zone virtualAddressZones math."""

    def test_perf_monitor_conservation_ring_buffer_and_leak_detector(self) -> None:
        pm = PerfMonitor()
        self.assertEqual(pm.conservation_max_samples, MAX_CONSERVATION_SAMPLES)

        # Unavailable telemetry returns None (never fabricates fake rows)
        self.assertIsNone(pm.record_vram_conservation())
        self.assertEqual(pm.get_vram_conservation_history(), [])

        # Steady idle samples -> ok, 0 drift
        for i in range(3):
            s = pm.record_vram_conservation(
                free_kv_pages=1800,
                total_kv_pages=2048,
                free_snapshots=14,
                total_snapshots=16,
                pinned_bricks=2,
                active_requests=0,
                ts=1000.0 + i,
            )
            assert s is not None
            self.assertEqual(s["drift_pages"], 0)
            self.assertEqual(s["leak_status"], "ok")

        # Legitimate mount (pinned_bricks rises 2 -> 4, free drops 1800 -> 1700) -> NOT a leak!
        s_mount = pm.record_vram_conservation(
            free_kv_pages=1700,
            total_kv_pages=2048,
            free_snapshots=14,
            total_snapshots=16,
            pinned_bricks=4,
            active_requests=0,
            ts=1005.0,
        )
        assert s_mount is not None
        self.assertEqual(s_mount["drift_pages"], 0)
        self.assertEqual(s_mount["leak_status"], "ok")

        # Monotonic idle free_kv_pages leak across constant pinned_bricks=4
        s_drop1 = pm.record_vram_conservation(
            free_kv_pages=1692,
            total_kv_pages=2048,
            free_snapshots=14,
            total_snapshots=16,
            pinned_bricks=4,
            active_requests=0,
            ts=1006.0,
        )
        s_drop2 = pm.record_vram_conservation(
            free_kv_pages=1684,
            total_kv_pages=2048,
            free_snapshots=14,
            total_snapshots=16,
            pinned_bricks=4,
            active_requests=0,
            ts=1007.0,
        )
        s_drop3 = pm.record_vram_conservation(
            free_kv_pages=1676,
            total_kv_pages=2048,
            free_snapshots=14,
            total_snapshots=16,
            pinned_bricks=4,
            active_requests=0,
            ts=1008.0,
        )
        assert s_drop1 and s_drop2 and s_drop3
        self.assertEqual(s_drop1["drift_pages"], 8)
        self.assertEqual(s_drop2["drift_pages"], 16)
        self.assertEqual(s_drop2["leak_status"], "watch")
        self.assertEqual(s_drop3["drift_pages"], 24)
        self.assertEqual(s_drop3["monotonic_drop_streak"], 3)
        self.assertEqual(s_drop3["leak_status"], "leak_alert")

        # Plateau at leaked level persists leak_alert until pages are actually reclaimed
        s_plateau = pm.record_vram_conservation(
            free_kv_pages=1676,
            total_kv_pages=2048,
            free_snapshots=14,
            total_snapshots=16,
            pinned_bricks=4,
            active_requests=0,
            ts=1008.5,
        )
        assert s_plateau is not None
        self.assertEqual(s_plateau["drift_pages"], 24)
        self.assertEqual(s_plateau["monotonic_drop_streak"], 3)
        self.assertEqual(s_plateau["leak_status"], "leak_alert")

        # Recovery back to baseline clears drift & returns ok
        s_rec = pm.record_vram_conservation(
            free_kv_pages=1700,
            total_kv_pages=2048,
            free_snapshots=14,
            total_snapshots=16,
            pinned_bricks=4,
            active_requests=0,
            ts=1009.0,
        )
        assert s_rec is not None
        self.assertEqual(s_rec["drift_pages"], 0)
        self.assertEqual(s_rec["leak_status"], "ok")

        # Snapshot slot low-water mark alerts (watch <= 25%, leak_alert <= 10%)
        s_snap_watch = pm.record_vram_conservation(
            free_kv_pages=1700,
            total_kv_pages=2048,
            free_snapshots=3,
            total_snapshots=16,
            pinned_bricks=4,
            active_requests=0,
            ts=1010.0,
        )
        s_snap_alert = pm.record_vram_conservation(
            free_kv_pages=1700,
            total_kv_pages=2048,
            free_snapshots=1,
            total_snapshots=16,
            pinned_bricks=4,
            active_requests=0,
            ts=1011.0,
        )
        assert s_snap_watch and s_snap_alert
        self.assertEqual(s_snap_watch["leak_status"], "watch")
        self.assertEqual(s_snap_alert["leak_status"], "leak_alert")

        # Ring buffer stays bounded at MAX_CONSERVATION_SAMPLES (60)
        for i in range(75):
            pm.record_vram_conservation(
                free_kv_pages=1700,
                total_kv_pages=2048,
                free_snapshots=14,
                total_snapshots=16,
                pinned_bricks=4,
                active_requests=0,
                ts=2000.0 + i,
            )
        hist = pm.get_vram_conservation_history()
        self.assertEqual(len(hist), MAX_CONSERVATION_SAMPLES)
        snap = pm.snapshot()
        self.assertEqual(len(snap["vram_conservation_history"]), MAX_CONSERVATION_SAMPLES)
        self.assertEqual(snap["vram_conservation_status"]["leak_status"], "ok")

    def test_four_zone_virtual_address_map_and_slab_fill_math(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "ws"
            ws.mkdir()
            (ws / "static_a.py").write_text("x = 1\n" * 40, encoding="utf-8")
            (ws / "patched_b.py").write_text("y = 2\n" * 40, encoding="utf-8")
            (ws / "hot_c.py").write_text("z = 3\n" * 40, encoding="utf-8")

            guard = GuardrailsEngine(ws, audit_path=Path(td) / "audit.jsonl")
            kernel = StudioKernel(
                ws,
                adapter=OpenAIFallbackAdapter(),
                guardrails=guard,
                auto_persist=False,
                state_dir=Path(td) / "state",
            )

            # Seed deterministic bricks & brick_page_map across all 4 zones:
            # Zone 0: T0 (200 tokens -> 4 pages * 64 = 256 cap -> 78.1% fill, 56t slack)
            # Zone 1: T1 static (320 tokens -> 5 pages * 64 = 320 cap -> 100.0% fill, 0t slack)
            # Zone 2: T1 mutated rev=2 (150 tokens -> 3 pages * 64 = 192 cap -> 78.1% fill, 42t slack)
            # Zone 3: T2 hot dock (100 tokens -> 2 pages * 64 = 128 cap -> 78.1% fill) + active <think> tail (96t in 2p -> 75.0% fill)
            kernel.active_bricks = [
                {"id": "t0_repo_anchor", "title": "T0 Repo Map", "tier": "T0", "tokens": 200, "pages": 4, "rev": 1, "content": "# T0 Repo Map\n"},
                {"id": "b_static", "title": "static_a.py", "file": "static_a.py", "tier": "T1", "tokens": 320, "pages": 5, "rev": 1, "content": "x = 1\n" * 40},
                {"id": "b_patched", "title": "patched_b.py", "file": "patched_b.py", "tier": "T1", "tokens": 150, "pages": 3, "rev": 2, "content": "y = 2\n" * 40},
                {"id": "b_hot", "title": "hot_c.py", "file": "hot_c.py", "tier": "T2", "tokens": 100, "pages": 2, "rev": 1, "content": "z = 3\n" * 40},
            ]
            kernel.brick_page_map = {
                "t0_repo_anchor": {"id": "t0_repo_anchor", "tokens": 200, "pages": 4, "page_start": 0, "page_end": 4},
                "b_static": {"id": "b_static", "tokens": 320, "pages": 5, "page_start": 4, "page_end": 9},
                "b_patched": {"id": "b_patched", "tokens": 150, "pages": 3, "page_start": 9, "page_end": 12},
                "b_hot": {"id": "b_hot", "tokens": 100, "pages": 2, "page_start": 12, "page_end": 14},
            }

            zones = kernel.build_virtual_address_zones(
                view=CallerView(principal="human", view_id="human"),
                vram_map={"kv_page_tokens": 64},
                active_slots=[
                    {
                        "agent_id": "agent_a",
                        "slot": 0,
                        "generated_tokens": 96,
                        "private_pages_count": 2,
                        "thinking_open": True,
                        "hotswap_count": 0,
                    }
                ],
            )
            self.assertEqual(len(zones), 4)
            z0, z1, z2, z3 = zones

            # Zone 0: T0 Anchor [0..4)
            self.assertEqual((z0["zone"], z0["page_start"], z0["page_end"], z0["pages"]), (0, 0, 4, 4))
            self.assertEqual(z0["slab_capacity_tokens"], 256)
            self.assertAlmostEqual(z0["fill_pct"], round(200 / 256 * 100, 1))
            self.assertEqual(z0["slack_tokens"], 56)

            # Zone 1: Shared Static Pool [4..9)
            self.assertEqual((z1["zone"], z1["page_start"], z1["page_end"], z1["pages"]), (1, 4, 9, 5))
            self.assertAlmostEqual(z1["fill_pct"], 100.0)
            self.assertEqual(z1["slack_tokens"], 0)
            self.assertEqual([it["id"] for it in z1["items"]], ["b_static"])

            # Zone 2: Dynamic / Hot-Patched [9..12)
            self.assertEqual((z2["zone"], z2["page_start"], z2["page_end"], z2["pages"]), (2, 9, 12, 3))
            self.assertEqual(z2["slab_capacity_tokens"], 192)
            self.assertAlmostEqual(z2["fill_pct"], round(150 / 192 * 100, 1))
            self.assertAlmostEqual(z2["slack_pct"], round(100.0 - z2["fill_pct"], 1))
            self.assertEqual([it["id"] for it in z2["items"]], ["b_patched"])

            # Zone 3: Private Ephemeral Tail [12..16) -> T2 (2p, 100t) + decode tail (2p, 96t) = 4p, 196t / 256 cap
            self.assertEqual((z3["zone"], z3["page_start"], z3["page_end"], z3["pages"]), (3, 12, 16, 4))
            self.assertEqual(z3["tokens"], 196)
            self.assertEqual(z3["slab_capacity_tokens"], 256)
            self.assertAlmostEqual(z3["fill_pct"], round(196 / 256 * 100, 1))
            self.assertEqual([it["kind"] for it in z3["items"]], ["brick", "decode_tail"])

            # Verify get_state() & get_perf_snapshot() expose virtualAddressZones cleanly
            st = kernel.get_state(actor="human")
            self.assertIn("virtualAddressZones", st)
            self.assertEqual(len(st["virtualAddressZones"]), 4)
            self.assertIn("vramConservationHistory", st)
            perf_snap = kernel.get_perf_snapshot()
            self.assertIn("virtual_address_zones", perf_snap)
            self.assertIn("vram_conservation_history", perf_snap)


class TestWave2FrontendWiringAndSyntax(unittest.TestCase):
    """Verify JS syntax (`node --check`), HTML/skin wiring, CSS theme tokens, and zero host path leaks."""

    def test_js_files_pass_node_check(self) -> None:
        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("node binary not available in PATH")
        js_files = [
            REPO_ROOT / "studio" / "viz_sigkv_console.js",
            REPO_ROOT / "studio" / "viz_addr_ruler.js",
            REPO_ROOT / "studio" / "studio-sdk.js",
            REPO_ROOT / "studio" / "shell.js",
            REPO_ROOT / "studio" / "skins" / "code_ide" / "skin.js",
        ]
        for jf in js_files:
            self.assertTrue(jf.is_file(), f"Missing JS file: {jf}")
            res = subprocess.run([node_bin, "--check", str(jf)], capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, f"node --check failed on {jf.name}: {res.stderr}")

    def test_html_skin_and_css_wave2_contract(self) -> None:
        index_html = (REPO_ROOT / "studio" / "index.html").read_text(encoding="utf-8")
        skin_js = (REPO_ROOT / "studio" / "skins" / "code_ide" / "skin.js").read_text(encoding="utf-8")
        shell_js = (REPO_ROOT / "studio" / "shell.js").read_text(encoding="utf-8")
        styles_css = (REPO_ROOT / "studio" / "styles.css").read_text(encoding="utf-8")

        # Topbar active streams pill & click wiring
        self.assertIn('id="sigkv-active-pill"', index_html)
        self.assertIn("#sigkv-active-pill", shell_js)
        self.assertIn("updateSigkvTopbarPill", shell_js)

        # KV Inspector hosts: SIGKV console at top, Conservation sparkline in Bar 1, 4-Zone ruler above Page Explorer
        self.assertIn('id="kv-sigkv-console-host"', skin_js)
        self.assertIn('id="kv-conservation-sparkline-host"', skin_js)
        self.assertIn('id="kv-addr-ruler-host"', skin_js)
        self.assertLess(skin_js.index('id="kv-sigkv-console-host"'), skin_js.index('id="vram-graph-body"'))
        self.assertLess(skin_js.index('id="kv-addr-ruler-host"'), skin_js.index('id="kv-page-explorer"'))

        # Marked Wave-2 CSS block at the bottom of styles.css with zero hardcoded hex colors
        start_marker = "/* === WAVE 2: SIGKV CONSOLE + ADDR RULER === */"
        end_marker = "/* === END WAVE 2 === */"
        self.assertIn(start_marker, styles_css)
        self.assertIn(end_marker, styles_css)
        block = styles_css.split(start_marker, 1)[1].split(end_marker, 1)[0]
        self.assertEqual(
            re.findall(r"#[0-9a-fA-F]{3,8}\b", block),
            [],
            "Wave-2 CSS block must use Studio theme CSS variables only (no hardcoded hex colors)",
        )

        # Zero host path leakage across new Wave-2 modules
        forbidden_prefixes = ("/" + "mnt/", "/" + "home/")
        for rel in (
            "studio/viz_sigkv_console.js",
            "studio/viz_addr_ruler.js",
            "tests/test_studio_viz_wave2.py",
        ):
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            for pref in forbidden_prefixes:
                self.assertNotIn(pref, txt, f"Host path leaked in {rel}")


if __name__ == "__main__":
    unittest.main()

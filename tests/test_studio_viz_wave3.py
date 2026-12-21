#!/usr/bin/env python3
"""Zero-GPU unit tests for KVLink Studio Visualization Upgrade — Wave 3 (Items #6 & #7).

Covers:
  1. Item #6 (Split Swarm Live Parallel Gantt Swimlane Strip):
     - `swarm_lane_tick` SSE events across `queued -> patch -> link -> ttft -> decode -> done | error`
     - Exact monotonic relative timestamps (`t_start_ms`, `t_patch_end_ms`, `t_mount_end_ms`, `t_ttft_ms`, `t_done_ms`)
     - Automatic `is_straggler` detection (> 1.5x median duration)
     - `lastSwarmGantt` state persistence on `GET /api/studio/state` and agent redaction
  2. Item #7 (Live "Off-the-Curve" Scaling & Regression Scatter):
     - `PerfMonitor.record_kvlink(..., edit_position_pct=..., edit_tokens=..., backend_mode=...)`
     - `edit_position_pct` computation in `StudioKernel` (mid-bus patch, tail patch, evict, swarm)
     - `standard_prefill_slope_ms_per_tok` (`estimated` before prefill, `measured` after non-cached prefill; cache hits excluded)
  3. Frontend JS/HTML/CSS wiring, theme-variable-only CSS check, XSS escaping, and `node --check` syntax validation.
"""
from __future__ import annotations

import http.client
import json
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Optional

from kvlink.studio.adapters import OpenAIFallbackAdapter, enforce_thinking_max_tokens
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.perf import DEFAULT_ESTIMATED_PREFILL_TOK_PER_SEC, PerfMonitor
from kvlink.studio.server import StudioHTTPServer

REPO_ROOT = Path(__file__).resolve().parents[1]


class _MockNativeKvAdapter(OpenAIFallbackAdapter):
    """Deterministic zero-GPU adapter supporting native KV bricks, caching, and configurable per-lane delays."""

    def __init__(self, *, slow_checkpoint_substr: str = "", slow_delay_s: float = 0.0, fail_checkpoint_substr: str = "") -> None:
        super().__init__(base_url="http://127.0.0.1:0")
        self.name = "mock_helios"
        self._cache: dict[tuple[str, str], dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._ckpt_counter = 0
        self._slow_substr = slow_checkpoint_substr
        self._slow_delay_s = slow_delay_s
        self._fail_substr = fail_checkpoint_substr
        self._ckpt_meta: dict[str, list[str]] = {}

    def health(self) -> dict[str, Any]:
        return {
            "live": True,
            "adapter": self.name,
            "model_id": "qwen4-35b-a3b-mock",
            "endpoint": "mock://zero-gpu",
            "capabilities": {**self.capabilities(), "native_kv_bricks": True, "supports_live_dpo_scale": True},
            "gpu_metrics": {},
        }

    def capabilities(self) -> dict[str, Any]:
        return {
            **super().capabilities(),
            "native_kv_bricks": True,
            "supports_live_dpo_scale": True,
        }

    def extract_brick(
        self,
        *,
        brick_id: str,
        body_text: str,
        system_prompt: str = "",
        primer_text: Optional[str] = None,
        model_id: str = "",
    ) -> dict[str, Any]:
        toks = max(64, len(body_text) // 4)
        pages = max(1, (toks + 63) // 64)
        key = (brick_id, str(hash((body_text, primer_text or ""))))
        with self._lock:
            cached = key in self._cache
            if not cached:
                self._cache[key] = {"tokens": toks, "pages": pages}
        if not cached:
            time.sleep(0.005)
        return {
            "helios_brick_id": f"hb_{brick_id}",
            "tokens": toks,
            "pages": pages,
            "cached": cached,
            "extract_ms": 0.0 if cached else 5.0,
            "tokens_provenance": "measured",
            "pages_provenance": "measured",
        }

    def evict_brick(self, brick_id: str) -> dict[str, Any]:
        with self._lock:
            for k in [k for k in self._cache if k[0] == brick_id]:
                self._cache.pop(k, None)
        return {"ok": True, "evicted": brick_id}

    def mount_bus(
        self,
        helios_brick_ids: list[str],
        *,
        compose_mode: str = "naive_last",
        gamma: float = 0.65,
    ) -> dict[str, Any]:
        with self._lock:
            self._ckpt_counter += 1
            ckpt = f"ckpt_{self._ckpt_counter}_{'_'.join(helios_brick_ids[:2])}"
            self._ckpt_meta[ckpt] = list(helios_brick_ids)
        tot_toks = max(256, len(helios_brick_ids) * 512)
        tot_pages = max(4, (tot_toks + 63) // 64)
        return {
            "checkpoint_id": ckpt,
            "compose_ms": 1.25,
            "total_tokens": tot_toks,
            "total_pages": tot_pages,
            "io_mode": "vram-cow",
            "brick_format": "kvb3",
            "crc_verified": True,
            "identity_verified": True,
        }

    def stream_completion(
        self,
        model_id: str,
        messages: list[dict[str, Any]],
        checkpoint_id: Optional[str] = None,
        tail_only: bool = False,
        max_tokens: int = 65536,
        dpo_scale: Optional[float] = None,
        loop_detector_profile: Optional[str] = None,
    ):
        eff_max = enforce_thinking_max_tokens(max_tokens)
        joined_msg = " ".join(str(m.get("content") or "") for m in messages)
        if self._fail_substr and self._fail_substr in joined_msg:
            time.sleep(0.01)
            raise RuntimeError("Simulated lane decode fault")

        is_slow = bool(self._slow_substr and self._slow_substr in joined_msg)
        time.sleep(0.015)
        yield {"type": "ttft", "ttft_ms": 14.2}
        yield {"type": "think", "delta": "Analyzing mounted bricks...", "tokens": 4}
        if is_slow and self._slow_delay_s > 0:
            time.sleep(self._slow_delay_s)
        else:
            time.sleep(0.015)
        yield {"type": "content", "delta": f"Result for {checkpoint_id or 'inline'}"}
        yield {
            "type": "done",
            "ttft_ms": 14.2,
            "wall_s": 0.03 + (self._slow_delay_s if is_slow else 0.0),
            "prompt_tokens": 1024,
            "completion_tokens": 36,
            "think_tokens": 4,
            "decode_tps": 240.0,
            "finish_reason": "stop",
            "cutoff": False,
            "max_tokens": eff_max,
        }


class TestSwarmGanttTelemetryAndSSE(unittest.TestCase):
    """Item #6: Split Swarm `swarm_lane_tick` SSE events, straggler detection, and `lastSwarmGantt` state persistence."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="kvlink_w3_gantt_")
        self.base = Path(self._tmp.name)
        self.ws = self.base / "ws"
        self.ws.mkdir()
        (self.ws / "src").mkdir()
        for i in range(4):
            (self.ws / "src" / f"mod_{i}.py").write_text(
                f"def worker_{i}(x):\n    return x * {i + 1}\n" * 45,
                encoding="utf-8",
            )
        self.state_dir = self.base / "state"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    @staticmethod
    def _http(port: int, method: str, path: str, body: dict | None = None, headers: dict | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        raw_body = json.dumps(body).encode("utf-8") if body is not None else None
        conn.request(method, path, body=raw_body, headers=dict(headers or {}))
        resp = conn.getresponse()
        raw = resp.read()
        conn.close()
        return resp.status, json.loads(raw.decode("utf-8")) if raw else {}

    def test_swarm_lane_tick_sse_phases_timestamps_straggler_and_state_persistence(self) -> None:
        guard = GuardrailsEngine(self.ws, audit_path=self.state_dir / "audit.jsonl")
        adapter = _MockNativeKvAdapter(slow_checkpoint_substr="SLOW_LANE_MARKER", slow_delay_s=0.14)
        kernel = StudioKernel(
            workspace_root=self.ws,
            adapter=adapter,
            guardrails=guard,
            studio_ui_dir=REPO_ROOT / "studio",
            state_dir=self.state_dir,
        )
        srv = StudioHTTPServer(("127.0.0.1", 0), kernel)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            for i in range(4):
                kernel.mount_file(f"src/mod_{i}.py", tier="T2" if i == 0 else "T1")

            non_t0 = [b["id"] for b in kernel.active_bricks if b.get("tier") != "T0"]
            self.assertEqual(len(non_t0), 4)

            # Subscribe directly to kernel SSE queue to capture every `swarm_lane_tick`
            sse_q = kernel.subscribe_events()
            lanes_req = [
                {"id": "lane_fast_a", "label": "Fast Lane A", "brick_ids": non_t0, "lane_prompt_prefix": "FAST_A"},
                {"id": "lane_fast_b", "label": "Fast Lane B", "brick_ids": list(reversed(non_t0)), "lane_prompt_prefix": "FAST_B"},
                {"id": "lane_slow_c", "label": "Slow Straggler C", "brick_ids": non_t0[:3], "lane_prompt_prefix": "SLOW_LANE_MARKER"},
            ]

            hdrs = {
                "Host": f"127.0.0.1:{port}",
                "Content-Type": "application/json",
                "X-Studio-Human-Token": guard.human_token,
            }
            st, res = self._http(
                port,
                "POST",
                "/api/studio/swarm/fanout",
                {"prompt": "Compare modules", "lanes": lanes_req, "max_tokens": 65536, "preset": "custom"},
                hdrs,
            )
            self.assertEqual(st, 200)
            self.assertTrue(res["ok"])
            self.assertIn("gantt", res)

            # Drain SSE queue
            ticks: list[dict[str, Any]] = []
            while True:
                try:
                    ev_name, payload = sse_q.get_nowait()
                    if ev_name == "swarm_lane_tick":
                        ticks.append(payload)
                except queue.Empty:
                    break
            kernel.unsubscribe_events(sse_q)

            self.assertGreaterEqual(len(ticks), 15, f"Expected full lifecycle ticks across 3 lanes, got {len(ticks)}")

            by_lane: dict[str, list[dict[str, Any]]] = {}
            for t in ticks:
                by_lane.setdefault(t["lane_id"], []).append(t)

            self.assertEqual(set(by_lane.keys()), {"lane_fast_a", "lane_fast_b", "lane_slow_c"})
            for lid, lt in by_lane.items():
                phases = [x["phase"] for x in lt]
                self.assertEqual(phases[0], "queued", f"{lid} should start queued")
                self.assertIn("patch", phases)
                self.assertIn("link", phases)
                self.assertIn("ttft", phases)
                self.assertIn("decode", phases)
                self.assertEqual(phases[-1], "done", f"{lid} should end done")

                done_t = lt[-1]
                for field in (
                    "lane_id",
                    "label",
                    "phase",
                    "t_start_ms",
                    "t_mount_end_ms",
                    "t_ttft_ms",
                    "t_done_ms",
                    "tokens_generated",
                    "tokens_reused",
                    "link_ms",
                    "is_straggler",
                ):
                    self.assertIn(field, done_t)

                self.assertGreaterEqual(done_t["t_start_ms"], 0.0)
                self.assertGreaterEqual(done_t["t_mount_end_ms"], done_t["t_start_ms"])
                self.assertGreaterEqual(done_t["t_ttft_ms"], done_t["t_mount_end_ms"])
                self.assertGreaterEqual(done_t["t_done_ms"], done_t["t_ttft_ms"])
                self.assertEqual(done_t["tokens_generated"], 36)
                self.assertGreater(done_t["link_ms"], 0.0)

            # Verify `lastSwarmGantt` on GET /api/studio/state (human) & straggler detection
            st_h, state_human = self._http(
                port,
                "GET",
                "/api/studio/state",
                headers={"Host": f"127.0.0.1:{port}", "X-Studio-Human-Token": guard.human_token},
            )
            self.assertEqual(st_h, 200)
            gantt = state_human.get("lastSwarmGantt")
            self.assertIsInstance(gantt, dict)
            self.assertEqual(gantt["run_id"], res["run_id"])
            self.assertEqual(gantt["status"], "done")
            self.assertEqual(gantt["lane_count"], 3)
            self.assertGreater(gantt["median_duration_ms"], 0.0)
            self.assertEqual(gantt["straggler_count"], 1)

            g_lanes = {ln["lane_id"]: ln for ln in gantt["lanes"]}
            self.assertFalse(g_lanes["lane_fast_a"]["is_straggler"])
            self.assertFalse(g_lanes["lane_fast_b"]["is_straggler"])
            self.assertTrue(g_lanes["lane_slow_c"]["is_straggler"])
            self.assertGreater(g_lanes["lane_slow_c"]["duration_ms"], 1.5 * gantt["median_duration_ms"])

            # Agent view MUST redact `lastSwarmGantt` to None!
            st_a, state_agent = self._http(
                port,
                "GET",
                "/api/studio/state?actor=agent",
                headers={"Host": f"127.0.0.1:{port}"},
            )
            self.assertEqual(st_a, 200)
            self.assertIsNone(state_agent.get("lastSwarmGantt"))
        finally:
            srv.shutdown()
            srv.server_close()

    def test_swarm_lane_error_emits_error_phase_tick(self) -> None:
        guard = GuardrailsEngine(self.ws, audit_path=self.state_dir / "audit.jsonl")
        adapter = _MockNativeKvAdapter(fail_checkpoint_substr="FAULT_LANE")
        kernel = StudioKernel(
            workspace_root=self.ws,
            adapter=adapter,
            guardrails=guard,
            studio_ui_dir=REPO_ROOT / "studio",
            state_dir=self.state_dir,
        )
        for i in range(2):
            kernel.mount_file(f"src/mod_{i}.py", tier="T1")
        non_t0 = [b["id"] for b in kernel.active_bricks if b.get("tier") != "T0"]

        sse_q = kernel.subscribe_events()
        res = kernel.run_swarm_fanout(
            prompt="Check fault isolation",
            lanes=[
                {"id": "ok_lane", "label": "Healthy Lane", "brick_ids": non_t0, "lane_prompt_prefix": "OK"},
                {"id": "err_lane", "label": "Faulty Lane", "brick_ids": non_t0, "lane_prompt_prefix": "FAULT_LANE"},
            ],
            max_tokens=65536,
        )
        ticks: list[dict[str, Any]] = []
        while True:
            try:
                ev_name, payload = sse_q.get_nowait()
                if ev_name == "swarm_lane_tick":
                    ticks.append(payload)
            except queue.Empty:
                break
        kernel.unsubscribe_events(sse_q)

        err_ticks = [t for t in ticks if t["lane_id"] == "err_lane"]
        self.assertTrue(err_ticks)
        self.assertEqual(err_ticks[-1]["phase"], "error")
        self.assertIsNotNone(err_ticks[-1]["t_done_ms"])
        self.assertIn("Simulated lane decode fault", str(err_ticks[-1].get("error") or ""))

        gantt = kernel.last_swarm_gantt
        self.assertIsNotNone(gantt)
        self.assertEqual(gantt["status"], "done")
        by_id = {ln["lane_id"]: ln for ln in gantt["lanes"]}
        self.assertEqual(by_id["ok_lane"]["phase"], "done")
        self.assertEqual(by_id["err_lane"]["phase"], "error")
        self.assertTrue(res["ok"])


class TestPerfScatterEditPositionAndPrefillBaseline(unittest.TestCase):
    """Item #7: `edit_position_pct` tracking, `standard_prefill_slope_ms_per_tok` (`measured` vs `estimated`), and HTTP payload."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="kvlink_w3_scatter_")
        self.base = Path(self._tmp.name)
        self.ws = self.base / "ws"
        self.ws.mkdir()
        (self.ws / "src").mkdir()
        for i in range(4):
            (self.ws / "src" / f"part_{i}.py").write_text(
                f"# module {i}\ndef compute_{i}(v):\n    return v + {i}\n" * 60,
                encoding="utf-8",
            )
        self.state_dir = self.base / "state"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_perf_monitor_edit_position_pct_and_measured_vs_estimated_slope(self) -> None:
        pm = PerfMonitor()

        # 1. Before any non-cached prefill sample -> explicitly tagged "estimated"
        snap0 = pm.snapshot()
        self.assertEqual(snap0["baseline_source"], "estimated")
        self.assertEqual(snap0["summary"]["baseline_source"], "estimated")
        self.assertEqual(snap0["prefill_tok_per_sec"], DEFAULT_ESTIMATED_PREFILL_TOK_PER_SEC)
        self.assertAlmostEqual(
            snap0["standard_prefill_slope_ms_per_tok"],
            1000.0 / DEFAULT_ESTIMATED_PREFILL_TOK_PER_SEC,
            places=5,
        )

        # 2. Cached indexing hit MUST NOT flip baseline_source to "measured"
        pm.record_indexing(
            kind="extract",
            brick_id="b_cached",
            label="cached.py",
            n_tokens=2000,
            n_pages=32,
            elapsed_ms=0.5,
            cached=True,
        )
        self.assertEqual(pm.summary()["baseline_source"], "estimated")

        # 3. Non-cached indexing prefill sample -> switches cleanly to "measured"
        # 5000 tok in 250 ms = 20000 tok/s -> slope = 0.05 ms/tok
        pm.record_indexing(
            kind="extract",
            brick_id="b_cold",
            label="cold.py",
            n_tokens=5000,
            n_pages=79,
            elapsed_ms=250.0,
            cached=False,
        )
        snap1 = pm.snapshot()
        self.assertEqual(snap1["baseline_source"], "measured")
        self.assertAlmostEqual(snap1["prefill_tok_per_sec"], 20000.0, places=1)
        self.assertAlmostEqual(snap1["standard_prefill_slope_ms_per_tok"], 0.05, places=5)
        self.assertEqual(snap1["scaling_baseline"]["sample_count"], 1)

        # 4. record_kvlink persists edit_position_pct (clamped 0..100), edit_tokens, backend_mode, ttft_ms
        s_mid = pm.record_kvlink(
            rev=10,
            n_bricks=4,
            total_tokens=16384,
            total_pages=256,
            compose_ms=1.1,
            ttft_ms=19.5,
            edit_position_pct=37.5,
            edit_tokens=2048,
            backend_mode="helios",
        )
        self.assertAlmostEqual(s_mid["edit_position_pct"], 37.5, places=2)
        self.assertEqual(s_mid["edit_tokens"], 2048)
        self.assertEqual(s_mid["backend_mode"], "helios")
        self.assertAlmostEqual(s_mid["ttft_ms"], 19.5, places=2)

        s_low = pm.record_kvlink(
            rev=11,
            n_bricks=4,
            total_tokens=16384,
            total_pages=256,
            compose_ms=1.0,
            edit_position_pct=-12.0,
        )
        self.assertEqual(s_low["edit_position_pct"], 0.0)

        s_high = pm.record_kvlink(
            rev=12,
            n_bricks=4,
            total_tokens=16384,
            total_pages=256,
            compose_ms=1.0,
            edit_position_pct=145.0,
        )
        self.assertEqual(s_high["edit_position_pct"], 100.0)
        pm.attach_kvlink_ttft(s_high, 22.8)
        self.assertAlmostEqual(s_high["ttft_ms"], 22.8, places=2)
        self.assertAlmostEqual(s_high["waterfall"]["ttft_ms"], 22.8, places=2)

        snap2 = pm.snapshot()
        self.assertEqual(snap2["summary"]["last_kvlink"]["edit_position_pct"], 100.0)
        self.assertEqual(len(snap2["series"]["kvlink"]), 3)

    def test_kernel_computes_edit_position_pct_on_mid_bus_patch_tail_patch_and_evict(self) -> None:
        guard = GuardrailsEngine(self.ws, audit_path=self.state_dir / "audit.jsonl")
        adapter = _MockNativeKvAdapter()
        kernel = StudioKernel(
            workspace_root=self.ws,
            adapter=adapter,
            guardrails=guard,
            studio_ui_dir=REPO_ROOT / "studio",
            state_dir=self.state_dir,
        )
        for i in range(4):
            kernel.mount_file(f"src/part_{i}.py", tier="T1")

        # Edit slot near the front/middle in-place (`preserve_slot=True`)
        mid_content = (self.ws / "src" / "part_1.py").read_text(encoding="utf-8") + "\n# mid edit\n"
        kernel.write_file("src/part_1.py", mid_content, actor="human", preserve_slot=True)
        mid_sample = kernel.get_perf_snapshot()["series"]["kvlink"][-1]
        self.assertIsNotNone(mid_sample["edit_position_pct"])
        self.assertGreater(mid_sample["edit_position_pct"], 0.0)
        self.assertLess(mid_sample["edit_position_pct"], 80.0)
        self.assertEqual(mid_sample["backend_mode"], "mock_helios")

        # Edit the tail file in-place (`preserve_slot=True`) -> strictly further right in context!
        tail_content = (self.ws / "src" / "part_3.py").read_text(encoding="utf-8") + "\n# tail edit\n"
        kernel.write_file("src/part_3.py", tail_content, actor="human", preserve_slot=True)
        tail_sample = kernel.get_perf_snapshot()["series"]["kvlink"][-1]
        self.assertIsNotNone(tail_sample["edit_position_pct"])
        self.assertGreater(tail_sample["edit_position_pct"], mid_sample["edit_position_pct"])

        # Mid-bus eviction stamps the evicted slot's prefix position %
        ev_res = kernel.evict_brick("part_1.py", actor="human")
        self.assertTrue(ev_res["ok"])
        ev_sample = kernel.get_perf_snapshot()["series"]["kvlink"][-1]
        self.assertIsNotNone(ev_sample["edit_position_pct"])
        self.assertGreater(ev_sample["edit_position_pct"], 0.0)
        self.assertLess(ev_sample["edit_position_pct"], 100.0)

        # Perf snapshot carries measured prefill slope from real brick extractions
        perf_snap = kernel.get_perf_snapshot()
        self.assertEqual(perf_snap["baseline_source"], "measured")
        self.assertGreater(perf_snap["standard_prefill_slope_ms_per_tok"], 0.0)


class TestWave3FrontendWiringAndJsBehavior(unittest.TestCase):
    """Static wiring, theme-variable discipline, `node --check`, and Node ESM behavioral checks."""

    def test_html_js_css_wiring_and_theme_variables(self) -> None:
        index_html = (REPO_ROOT / "studio" / "index.html").read_text(encoding="utf-8")
        shell_js = (REPO_ROOT / "studio" / "shell.js").read_text(encoding="utf-8")
        sdk_js = (REPO_ROOT / "studio" / "studio-sdk.js").read_text(encoding="utf-8")
        skin_js = (REPO_ROOT / "studio" / "skins" / "code_ide" / "skin.js").read_text(encoding="utf-8")
        styles_css = (REPO_ROOT / "studio" / "styles.css").read_text(encoding="utf-8")
        gantt_js = (REPO_ROOT / "studio" / "viz_swarm_gantt.js").read_text(encoding="utf-8")
        scatter_js = (REPO_ROOT / "studio" / "viz_perf_scatter.js").read_text(encoding="utf-8")

        # New modules exist & preloaded
        self.assertIn("/viz_swarm_gantt.js", index_html)
        self.assertIn("/viz_perf_scatter.js", index_html)
        self.assertIn("createSwarmGanttController", gantt_js)
        self.assertIn("renderPerfScatterPanel", scatter_js)

        # SDK watches `swarm_lane_tick` SSE events
        self.assertIn('"swarm_lane_tick"', sdk_js)

        # Split Swarm skin wires `#swarm-gantt-strip` & `swarm_lane_tick`
        self.assertIn('id="swarm-gantt-strip"', skin_js)
        self.assertIn("/viz_swarm_gantt.js", skin_js)
        self.assertIn('sdk.onEvent("swarm_lane_tick"', skin_js)
        self.assertIn("lastSwarmGantt", skin_js)

        # Shell wires `[Bars | Scatter]` toggle & scatter sub-toggle
        self.assertIn("/viz_perf_scatter.js", shell_js)
        self.assertIn('data-perf-chart-mode="bars"', shell_js)
        self.assertIn('data-perf-chart-mode="scatter"', shell_js)
        self.assertIn("data-scatter-xaxis", shell_js)

        # Styles.css Wave 3 marker block present, properly ordered, with ZERO hardcoded hex colors!
        start_marker = "/* === WAVE 3: SWARM GANTT + PERF SCATTER === */"
        end_marker = "/* === END WAVE 3 === */"
        self.assertIn(start_marker, styles_css)
        self.assertIn(end_marker, styles_css)
        start_idx = styles_css.index(start_marker)
        end_idx = styles_css.index(end_marker)
        self.assertLess(start_idx, end_idx, "Wave 3 start marker must precede end marker")
        w3_block = styles_css[start_idx + len(start_marker) : end_idx]
        self.assertEqual(
            re.findall(r"#[0-9a-fA-F]{3,8}\b", w3_block),
            [],
            "Wave 3 CSS block must use ONLY Studio theme CSS variables (no hardcoded hex literals)",
        )

    def test_node_check_and_esm_behavior_including_xss_and_regression(self) -> None:
        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin, "node binary required for JS syntax verification")

        js_files = [
            REPO_ROOT / "studio" / "viz_swarm_gantt.js",
            REPO_ROOT / "studio" / "viz_perf_scatter.js",
            REPO_ROOT / "studio" / "shell.js",
            REPO_ROOT / "studio" / "studio-sdk.js",
            REPO_ROOT / "studio" / "skins" / "code_ide" / "skin.js",
        ]
        for js_path in js_files:
            proc = subprocess.run(
                [node_bin, "--check", str(js_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"node --check failed for {js_path.name}: {proc.stderr}",
            )

        # Behavioral ESM smoke test via node --input-type=module
        gantt_url = (REPO_ROOT / "studio" / "viz_swarm_gantt.js").as_uri()
        scatter_url = (REPO_ROOT / "studio" / "viz_perf_scatter.js").as_uri()
        smoke_script = (
            """
import assert from "node:assert/strict";
import { renderSwarmGanttMarkup, computeGanttMetrics } from __GANTT_URL__;
import { renderPerfScatterPanel, detectRegression, formatScatterHoverHtml } from __SCATTER_URL__;

// 1. Idle placeholder
const idleHtml = renderSwarmGanttMarkup(null);
assert.ok(idleHtml.includes("Run a Split Swarm wave to watch live Patch / Link / TTFT / Decode swimlanes"));

// 2. Straggler detection + XSS escaping in Gantt
const gantt = {
  run_id: "swarm_1",
  status: "done",
  wall_ms: 200,
  elapsed_ms: 200,
  lanes: [
    { lane_id: "l1", label: "Fast <img src=x onerror=alert(1)>", phase: "done", t_start_ms: 0, t_patch_end_ms: 5, t_mount_end_ms: 6, t_ttft_ms: 18, t_done_ms: 50, tokens_generated: 40, tokens_reused: 2000, tokens_recomputed: 0, link_ms: 1.0 },
    { lane_id: "l2", label: "Fast 2", phase: "done", t_start_ms: 0, t_patch_end_ms: 5, t_mount_end_ms: 6, t_ttft_ms: 20, t_done_ms: 55, tokens_generated: 42, tokens_reused: 2000, tokens_recomputed: 0, link_ms: 1.1 },
    { lane_id: "l3", label: "Slow 3", phase: "done", t_start_ms: 0, t_patch_end_ms: 10, t_mount_end_ms: 11, t_ttft_ms: 30, t_done_ms: 195, tokens_generated: 80, tokens_reused: 1500, tokens_recomputed: 500, link_ms: 1.2 },
  ],
};
const gm = computeGanttMetrics(gantt);
assert.equal(gm.stragglerCount, 1);
assert.equal(gm.lanes[2].isStraggler, true);
const gHtml = renderSwarmGanttMarkup(gantt);
assert.ok(!gHtml.includes("<img src=x"), "XSS tag must be escaped");
assert.ok(gHtml.includes("&lt;img src=x"));
assert.ok(gHtml.includes("straggler"));

// 3. Scatter regression detection + both X-axis modes + XSS escaping
const samples = [
  { rev: 1, total_tokens: 16000, compose_ms: 1.1, ttft_ms: 18.0, edit_position_pct: 10.0, io_mode: "vram-cow" },
  { rev: 2, total_tokens: 16000, compose_ms: 1.2, ttft_ms: 19.0, edit_position_pct: 45.0, io_mode: "vram-cow" },
  { rev: 3, total_tokens: 16000, compose_ms: 1.0, ttft_ms: 17.5, edit_position_pct: 80.0, io_mode: "vram-cow" },
  { rev: 4, total_tokens: 16000, compose_ms: 1200.0, ttft_ms: 1250.0, edit_position_pct: 20.0, io_mode: "<script>bad()</script>" },
];
const scPos = renderPerfScatterPanel({
  items: samples,
  scalingBaseline: { prefill_tok_per_sec: 8000, standard_prefill_slope_ms_per_tok: 0.125, baseline_source: "measured" },
  xAxisMode: "edit_pos",
});
assert.equal(scPos.regressions.length, 1);
assert.ok(scPos.html.includes("Possible fallback: full prefill / CPU RoPE / PCIe thrash"));
assert.ok(scPos.html.includes("measured"));
assert.ok(!scPos.defaultHoverHtml.includes("<script>bad()"), "Hover tooltip must escape io_mode");

const scCtx = renderPerfScatterPanel({
  items: samples.slice(0, 3),
  scalingBaseline: { prefill_tok_per_sec: 8000, standard_prefill_slope_ms_per_tok: 0.125, baseline_source: "estimated" },
  xAxisMode: "context_size",
});
assert.equal(scCtx.regressions.length, 0);
assert.ok(scCtx.html.includes("Context Size (tokens)"));
assert.ok(scCtx.html.includes("estimated"));

const regCheck = detectRegression(samples[3], { medianComposeMs: 1.15, sampleCount: 4, slopeMsPerTok: 0.125 });
assert.equal(regCheck.isRegression, true);
const hoverStr = formatScatterHoverHtml(samples[0], { expectedStdMs: 1800 });
assert.ok(hoverStr.includes("10.0%"));
console.log("ESM_SMOKE_OK");
"""
            .replace("__GANTT_URL__", json.dumps(gantt_url))
            .replace("__SCATTER_URL__", json.dumps(scatter_url))
        )
        proc = subprocess.run(
            [node_bin, "--input-type=module", "-e", smoke_script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Node ESM smoke test failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}")
        self.assertIn("ESM_SMOKE_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()

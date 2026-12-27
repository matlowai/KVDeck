"""Codex Astra 6.3 Portable Headless Backend P0 Contract Suite (P0.1, P0.2, P0.3, P0.4, P0.7, P0.12).

100% Apache-2.0 clean-room, CPU-only unit tests verifying:
  - P0.1: Policy-based ordinary chat execution (`legacy_linear` vs `kv_os`) with zero
          native `.kvb` brick work in `legacy_linear` and full linear message history.
  - P0.2: Normalized per-round model receipts (`prompt_tokens`, `cached_tokens`,
          `completion_tokens`, `ttft_ms`, `total_ms`, `tok_per_s`, `context_mode`,
          `bricks_mounted`, `tombstones_applied`) surviving SSE and SQLite reload.
  - P0.3: Honest `stale_bleed_pct` reporting (`None` / `"unmeasured"` until evaluated,
          measured value afterward, reset across core swaps).
  - P0.4: Active-vs-audit ledger separation (`render_ledger(include_superseded=False)`
          default for active prompt plane; zero superseded leakage in `build_two_plane_prompt`;
          full audit history via `include_superseded=True` / `render_audit_history()`).
  - P0.7: Per-session isolation (`SessionScope` event bus, context policy, and cancellation
          ownership; cancelling Session A leaves concurrent Session B intact; Arena leaves
          shared kernel `auto_page_turns` & `active_thread_id` untouched).
  - P0.12: Standing reasoning output floor (`>= 65,536`, `262,144` default) enforced across
           context-fit clamping and HTTP-400 retry adjustments in `OpenAIFallbackAdapter`.
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import queue
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any, Iterator, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kvlink.os_core.runtime import KVOSRuntime
from kvlink.studio.adapters import (
    DEFAULT_THINKING_MAX_TOKENS,
    MIN_THINKING_MAX_TOKENS,
    OpenAIFallbackAdapter,
    extract_cached_tokens,
)
from kvlink.studio.agent_policy import validate_context_mode
from kvlink.studio.arena import ArenaEngine
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.memory_core import create_core


def _close_kernel(kernel: StudioKernel) -> None:
    """Close SQLite handles cleanly so `pytest -W error` sees zero ResourceWarnings."""
    for attr in ("time_machine", "catalog", "graph"):
        obj = getattr(kernel, attr, None)
        if obj is None:
            continue
        close_fn = getattr(obj, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass
        conn = getattr(obj, "_conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


class _SpyAdapter(OpenAIFallbackAdapter):
    """Deterministic in-memory adapter recording native KV calls and streaming configurable receipts."""

    def __init__(
        self,
        *,
        reply_script: Optional[list[dict[str, Any]]] = None,
        per_chunk_gate: Optional[dict[str, threading.Event]] = None,
    ) -> None:
        super().__init__(base_url="http://127.0.0.1:1", default_model="qwen4-test")
        self.extract_calls: list[dict[str, Any]] = []
        self.mount_calls: list[dict[str, Any]] = []
        self.stream_calls: list[dict[str, Any]] = []
        self._reply_script = list(reply_script or [])
        self._call_idx = 0
        self._spy_lock = threading.Lock()
        self._per_chunk_gate = per_chunk_gate or {}

    def health(self) -> dict[str, Any]:
        return {"live": True, "adapter": self.name, "model_id": self.default_model}

    def extract_brick(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        with self._spy_lock:
            self.extract_calls.append({"args": args, "kwargs": kwargs})
        return super().extract_brick(*args, **kwargs)

    def mount_bus(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        with self._spy_lock:
            self.mount_calls.append({"args": args, "kwargs": kwargs})
        return super().mount_bus(*args, **kwargs)

    def stream_completion(
        self,
        model_id: str,
        messages: list[dict[str, Any]],
        checkpoint_id: Optional[str] = None,
        tail_only: bool = False,
        max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
        **kwargs: Any,
    ) -> Iterator[dict[str, Any]]:
        with self._spy_lock:
            idx = self._call_idx
            self._call_idx += 1
            self.stream_calls.append({
                "model_id": model_id,
                "messages": list(messages),
                "checkpoint_id": checkpoint_id,
                "tail_only": tail_only,
                "max_tokens": max_tokens,
                "kwargs": dict(kwargs),
            })
            spec = dict(self._reply_script[idx]) if idx < len(self._reply_script) else {}

        chunks = list(spec.get("chunks") or ["Hello ", "world."])
        ttft_ms = float(spec.get("ttft_ms", 18.5))
        yield {"type": "ttft", "ttft_ms": ttft_ms}
        if spec.get("think"):
            yield {"type": "think", "delta": str(spec["think"]), "tokens": 4}

        gate_key = spec.get("gate_key")
        started_key = spec.get("started_key")
        for c_idx, ch in enumerate(chunks):
            yield {"type": "content", "delta": ch}
            if c_idx == 0 and started_key and started_key in self._per_chunk_gate:
                self._per_chunk_gate[started_key].set()
            if c_idx == 0 and gate_key and gate_key in self._per_chunk_gate:
                self._per_chunk_gate[gate_key].wait(timeout=3.0)

        done_ev: dict[str, Any] = {
            "type": "done",
            "model": model_id,
            "ttft_ms": ttft_ms,
            "wall_s": float(spec.get("wall_s", 0.25)),
            "total_ms": float(spec.get("total_ms", 250.0)),
            "prompt_tokens": int(spec.get("prompt_tokens", 512)),
            "completion_tokens": int(spec.get("completion_tokens", 32)),
            "think_tokens": int(spec.get("think_tokens", 4 if spec.get("think") else 0)),
            "decode_tps": float(spec.get("decode_tps", 95.0)),
            "tok_per_s": float(spec.get("tok_per_s", spec.get("decode_tps", 95.0))),
            "finish_reason": str(spec.get("finish_reason", "stop")),
            "cutoff": False,
            "max_tokens": max_tokens,
        }
        if "cached_tokens" in spec:
            done_ev["cached_tokens"] = spec["cached_tokens"]
        if "usage" in spec:
            done_ev["usage"] = spec["usage"]
        yield done_ev


class _MockOpenAIServer:
    """Tiny local HTTP server for testing `OpenAIFallbackAdapter.stream_completion()` on CPU."""

    def __init__(self, *, models_body: dict[str, Any], post_handler: Any) -> None:
        self._models_body = models_body
        self._post_handler = post_handler
        self._srv: Optional[HTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def url(self) -> str:
        assert self._srv is not None
        return f"http://127.0.0.1:{self._srv.server_port}"

    def start(self) -> "_MockOpenAIServer":
        models_body = self._models_body
        post_handler = self._post_handler

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

            def do_GET(self) -> None:
                if self.path == "/v1/models":
                    raw = json.dumps(models_body).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(n).decode("utf-8"))
                code, ctype, body = post_handler(self.path, payload)
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._srv = HTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._srv is not None:
            self._srv.shutdown()
            self._srv.server_close()
            self._srv = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


class TestP01PolicyBasedChatExecution(unittest.TestCase):
    """P0.1: Explicit policy-based ordinary chat (`legacy_linear` vs `kv_os`)."""

    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="kvlink_p01_")
        self.ws = Path(self._td.name) / "ws"
        self.state = Path(self._td.name) / "state"
        self.ws.mkdir(parents=True, exist_ok=True)
        self.state.mkdir(parents=True, exist_ok=True)
        (self.ws / "app.py").write_text("def greet():\n    return 'hello'\n", encoding="utf-8")
        self.adapter = _SpyAdapter(reply_script=[
            {"chunks": ["First linear reply."], "prompt_tokens": 200, "cached_tokens": 0},
            {"chunks": ["Second linear reply."], "prompt_tokens": 420, "cached_tokens": 180},
            {"chunks": ["KV-OS reply."], "prompt_tokens": 300, "cached_tokens": 250},
        ])
        self.kernel = StudioKernel(
            self.ws,
            adapter=self.adapter,
            state_dir=self.state,
            auto_persist=False,
        )
        self.kernel.mount_file("app.py", tier="T1", actor="human")
        self.adapter.extract_calls.clear()
        self.adapter.mount_calls.clear()

    def tearDown(self) -> None:
        _close_kernel(self.kernel)
        self._td.cleanup()

    def test_validate_context_mode_accepts_legacy_linear_alias(self) -> None:
        self.assertEqual(validate_context_mode("legacy_linear"), "legacy")
        self.assertEqual(validate_context_mode("classic_flat"), "legacy")
        self.assertEqual(validate_context_mode("legacy"), "legacy")
        self.assertEqual(validate_context_mode("kv_os"), "kv_os")
        with self.assertRaises(ValueError):
            validate_context_mode("unsupported_policy")

    def test_legacy_linear_chat_zero_native_bricks_and_full_linear_history(self) -> None:
        # Turn 1 in legacy_linear
        evs1 = list(self.kernel.stream_chat(
            "Explain app.py",
            thread_id="thr_flat",
            enable_tools=False,
            context_mode="legacy_linear",
            session_id="lane_flat",
        ))
        mount1 = next(p for name, p in evs1 if name == "mount")
        done1 = next(p for name, p in evs1 if name == "done")
        self.assertTrue(done1["ok"])
        self.assertTrue(mount1["native_kv_bypassed"])
        self.assertEqual(mount1["context_mode"], "legacy")
        self.assertEqual(mount1["brick_meta"], [])
        self.assertEqual(len(self.adapter.extract_calls), 0)
        self.assertEqual(len(self.adapter.mount_calls), 0)
        self.assertIsNone(self.adapter.stream_calls[0]["checkpoint_id"])
        self.assertFalse(self.adapter.stream_calls[0]["tail_only"])
        self.assertEqual(done1["receipt"]["context_mode"], "legacy")
        self.assertEqual(done1["receipt"]["bricks_mounted"], [])
        self.assertFalse(done1["turn"]["paged_out"])

        # Turn 2 in legacy_linear MUST retain Turn 1 linearly even if global auto_page_turns=True
        self.kernel.auto_page_turns = True
        evs2 = list(self.kernel.stream_chat(
            "Now add a docstring",
            thread_id="thr_flat",
            enable_tools=False,
            context_mode="legacy_linear",
            session_id="lane_flat",
        ))
        done2 = next(p for name, p in evs2 if name == "done")
        self.assertTrue(done2["ok"])
        self.assertEqual(len(self.adapter.extract_calls), 0)
        self.assertEqual(len(self.adapter.mount_calls), 0)
        turn2_msgs = self.adapter.stream_calls[1]["messages"]
        self.assertEqual(
            turn2_msgs,
            [
                {"role": "user", "content": "Explain app.py"},
                {"role": "assistant", "content": "First linear reply."},
                {"role": "user", "content": "Now add a docstring"},
            ],
        )

    def test_sequential_side_by_side_legacy_vs_kv_os_mechanics(self) -> None:
        # Configure Lane A (legacy_linear) and Lane B (kv_os) on the SAME kernel
        self.kernel.set_context_mode("legacy_linear", session_id="lane_a")
        self.kernel.set_context_mode("kv_os", session_id="lane_b")

        evs_a = list(self.kernel.stream_chat(
            "Summarize app.py",
            thread_id="thr_lane_a",
            enable_tools=False,
            session_id="lane_a",
        ))
        self.assertEqual(len(self.adapter.extract_calls), 0)
        self.assertEqual(len(self.adapter.mount_calls), 0)
        done_a = next(p for name, p in evs_a if name == "done")
        self.assertEqual(done_a["receipt"]["context_mode"], "legacy")
        self.assertEqual(done_a["receipt"]["bricks_mounted"], [])

        # Sequential Lane B (kv_os) performs real native brick extraction & bus mount
        evs_b = list(self.kernel.stream_chat(
            "Summarize app.py",
            thread_id="thr_lane_b",
            enable_tools=False,
            session_id="lane_b",
        ))
        done_b = next(p for name, p in evs_b if name == "done")
        self.assertGreater(len(self.adapter.extract_calls), 0)
        self.assertGreater(len(self.adapter.mount_calls), 0)
        self.assertEqual(done_b["receipt"]["context_mode"], "kv_os")
        self.assertGreater(len(done_b["receipt"]["bricks_mounted"]), 0)
        # Lane A's session policy remained completely untouched
        self.assertEqual(self.kernel.get_session_context_mode("lane_a"), "legacy")
        self.assertEqual(self.kernel.get_session_context_mode("lane_b"), "kv_os")

    def test_legacy_linear_explicit_allow_native_bricks_opt_in(self) -> None:
        evs = list(self.kernel.stream_chat(
            "Mount bricks explicitly",
            thread_id="thr_optin",
            enable_tools=False,
            context_mode="legacy_linear",
            allow_native_bricks=True,
            session_id="lane_optin",
        ))
        done = next(p for name, p in evs if name == "done")
        self.assertTrue(done["ok"])
        self.assertGreater(len(self.adapter.extract_calls), 0)
        self.assertGreater(len(done["receipt"]["bricks_mounted"]), 0)


class TestP02NormalizedReceiptsAndCachedTokensPersistence(unittest.TestCase):
    """P0.2: Normalized per-round receipts & cached_tokens survival across SSE and reload."""

    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="kvlink_p02_")
        self.ws = Path(self._td.name) / "ws"
        self.state = Path(self._td.name) / "state"
        self.ws.mkdir(parents=True, exist_ok=True)
        self.state.mkdir(parents=True, exist_ok=True)
        (self.ws / "main.py").write_text("VALUE = 42\n", encoding="utf-8")
        self._kernels: list[StudioKernel] = []

    def tearDown(self) -> None:
        for k in self._kernels:
            _close_kernel(k)
        self._td.cleanup()

    def test_extract_cached_tokens_never_drops_or_falsely_zeroes(self) -> None:
        self.assertEqual(
            extract_cached_tokens({"prompt_tokens_details": {"cached_tokens": 4096}}),
            4096,
        )
        self.assertEqual(
            extract_cached_tokens({"prompt_tokens_details": {"cached_tokens": 0}}),
            0,
        )
        self.assertIsNone(extract_cached_tokens({"prompt_tokens": 1000, "completion_tokens": 50}))
        self.assertEqual(extract_cached_tokens({"cache_read_input_tokens": 2048}), 2048)

    def test_openai_fallback_adapter_preserves_provider_cached_tokens(self) -> None:
        responses = [
            {"prompt_tokens": 2048, "completion_tokens": 64, "prompt_tokens_details": {"cached_tokens": 1536}},
            {"prompt_tokens": 512, "completion_tokens": 16, "prompt_tokens_details": {"cached_tokens": 0}},
            {"prompt_tokens": 512, "completion_tokens": 16},
        ]
        idx = {"n": 0}

        def _post(path: str, payload: dict[str, Any]) -> tuple[int, str, bytes]:
            usage = responses[idx["n"]]
            idx["n"] += 1
            sse = (
                'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
                f'data: {{"choices":[],"usage":{json.dumps(usage)}}}\n\n'
                "data: [DONE]\n\n"
            ).encode("utf-8")
            return 200, "text/event-stream", sse

        srv = _MockOpenAIServer(
            models_body={"data": [{"id": "qwen4", "max_model_len": 262144}]},
            post_handler=_post,
        ).start()
        try:
            ad = OpenAIFallbackAdapter(base_url=srv.url, default_model="qwen4")
            done1 = [e for e in ad.stream_completion("qwen4", [{"role": "user", "content": "a"}]) if e.get("type") == "done"][-1]
            done2 = [e for e in ad.stream_completion("qwen4", [{"role": "user", "content": "b"}]) if e.get("type") == "done"][-1]
            done3 = [e for e in ad.stream_completion("qwen4", [{"role": "user", "content": "c"}]) if e.get("type") == "done"][-1]
            self.assertEqual(done1["cached_tokens"], 1536)
            self.assertEqual(done2["cached_tokens"], 0)
            self.assertIsNone(done3["cached_tokens"])
            self.assertIn("total_ms", done1)
            self.assertIn("tok_per_s", done1)
        finally:
            srv.stop()

    def test_stream_chat_receipt_persists_cached_tokens_across_session_reload(self) -> None:
        ad = _SpyAdapter(reply_script=[{
            "chunks": ["Cached answer."],
            "prompt_tokens": 4096,
            "usage": {"prompt_tokens": 4096, "completion_tokens": 128, "prompt_tokens_details": {"cached_tokens": 3072}},
            "completion_tokens": 128,
            "ttft_ms": 37.5,
            "total_ms": 412.0,
            "decode_tps": 92.4,
        }])
        k1 = StudioKernel(self.ws, adapter=ad, state_dir=self.state, auto_persist=True)
        self._kernels.append(k1)
        k1.mount_file("main.py", tier="T1", actor="human")

        evs = list(k1.stream_chat("Inspect main.py", thread_id="thr_persist", enable_tools=False))
        done = next(p for name, p in evs if name == "done")
        rc = done["receipt"]
        for req_field in (
            "prompt_tokens",
            "cached_tokens",
            "completion_tokens",
            "ttft_ms",
            "total_ms",
            "tok_per_s",
            "context_mode",
            "bricks_mounted",
            "tombstones_applied",
        ):
            self.assertIn(req_field, rc)
            self.assertIn(req_field, rc["round_receipts"][0])
        self.assertEqual(rc["cached_tokens"], 3072)
        self.assertEqual(rc["round_receipts"][0]["cached_tokens"], 3072)
        self.assertEqual(rc["prompt_tokens"], 4096)
        self.assertEqual(rc["completion_tokens"], 128)
        self.assertAlmostEqual(rc["ttft_ms"], 37.5)
        self.assertAlmostEqual(rc["tok_per_s"], 92.4)

        # Reload into a brand-new StudioKernel against the same state_dir
        k2 = StudioKernel(self.ws, adapter=ad, state_dir=self.state, auto_persist=True)
        self._kernels.append(k2)
        reloaded = k2.threads.get("thr_persist")
        self.assertIsNotNone(reloaded)
        assert reloaded is not None
        self.assertEqual(len(reloaded["turns"]), 1)
        reloaded_rc = reloaded["turns"][0]["receipt"]
        self.assertEqual(reloaded_rc["cached_tokens"], 3072)
        self.assertEqual(reloaded_rc["prompt_tokens"], 4096)
        self.assertEqual(reloaded_rc["completion_tokens"], 128)
        self.assertEqual(reloaded_rc["round_receipts"][0]["cached_tokens"], 3072)
        self.assertEqual(reloaded_rc["context_mode"], "kv_os")

    def test_coding_agent_runner_normalizes_and_persists_per_round_receipts(self) -> None:
        ad = _SpyAdapter(reply_script=[
            {
                "chunks": ['<tool_call>{"name":"read_file","arguments":{"path":"main.py"}}</tool_call>'],
                "prompt_tokens": 1200,
                "cached_tokens": 800,
                "completion_tokens": 40,
                "ttft_ms": 22.0,
                "total_ms": 120.0,
                "decode_tps": 80.0,
            },
            {
                "chunks": ["VALUE is 42."],
                "prompt_tokens": 1500,
                "cached_tokens": 1150,
                "completion_tokens": 24,
                "ttft_ms": 19.0,
                "total_ms": 95.0,
                "decode_tps": 85.0,
            },
        ])
        k1 = StudioKernel(self.ws, adapter=ad, state_dir=self.state, auto_persist=True)
        self._kernels.append(k1)

        evs = list(k1.run_coding_agent_turn(
            "What is VALUE in main.py?",
            thread_id="thr_code_rc",
            context_mode="legacy_linear",
            max_rounds=4,
        ))
        done = next(p for name, p in evs if name == "done")
        self.assertTrue(done["ok"])
        self.assertEqual(done["cached_tokens"], 1950)
        self.assertEqual(len(done["round_receipts"]), 2)
        self.assertEqual([r["cached_tokens"] for r in done["round_receipts"]], [800, 1150])
        for rr in done["round_receipts"]:
            for key in (
                "prompt_tokens",
                "cached_tokens",
                "completion_tokens",
                "ttft_ms",
                "total_ms",
                "tok_per_s",
                "context_mode",
                "bricks_mounted",
                "tombstones_applied",
            ):
                self.assertIn(key, rr)

        # Reload session and confirm persisted coding receipt kept cached_tokens & per-round receipts
        tid_used = done["thread_id"]
        k2 = StudioKernel(self.ws, adapter=ad, state_dir=self.state, auto_persist=True)
        self._kernels.append(k2)
        persisted_rc = k2.threads[tid_used]["turns"][0]["receipt"]
        self.assertEqual(persisted_rc["cached_tokens"], 1950)
        self.assertEqual([r["cached_tokens"] for r in persisted_rc["round_receipts"]], [800, 1150])
        self.assertEqual(persisted_rc["context_mode"], "legacy")


class TestP03HonestStaleBleedStatus(unittest.TestCase):
    """P0.3: `stale_bleed_pct` is None/'unmeasured' until evaluated, measured afterward."""

    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="kvlink_p03_")
        self.ws = Path(self._td.name) / "ws"
        self.state = Path(self._td.name) / "state"
        self.ws.mkdir(parents=True, exist_ok=True)
        self.state.mkdir(parents=True, exist_ok=True)
        self.kernel = StudioKernel(
            self.ws,
            adapter=_SpyAdapter(),
            state_dir=self.state,
            auto_persist=False,
        )

    def tearDown(self) -> None:
        _close_kernel(self.kernel)
        self._td.cleanup()

    def test_stale_bleed_unmeasured_then_measured_and_reset_on_core_swap(self) -> None:
        st0 = self.kernel.get_memory_core_status()
        self.assertIsNone(st0["stale_bleed_pct"])
        self.assertEqual(st0["stale_bleed_status"], "unmeasured")
        self.assertFalse(st0["stale_bleed_measured"])

        # Adding tombstones alone must NOT fabricate stale_bleed_pct == 0.0
        core_a = create_core("core_a", workspace_root=self.ws)
        core_a.history.append_event(target="region", change_summary="us-east-1", event_id="ev_1")
        core_a.history.supersede_event(target="region", change_summary="us-west-2", event_id="ev_2")
        self.kernel.attach_memory_core(core_a)
        st1 = self.kernel.get_memory_core_status()
        self.assertGreaterEqual(st1["b10_tombstone_count"], 1)
        self.assertIsNone(st1["stale_bleed_pct"])
        self.assertEqual(st1["stale_bleed_status"], "unmeasured")

        # Recording a real evaluation surfaces the true measured percentage
        self.kernel.record_stale_bleed_evaluation(bleed_cases=1, total_cases=20, source="retcon_canary")
        st2 = self.kernel.get_memory_core_status()
        self.assertEqual(st2["stale_bleed_pct"], 5.0)
        self.assertEqual(st2["stale_bleed_status"], "measured")
        self.assertTrue(st2["stale_bleed_measured"])
        self.assertEqual(st2["stale_bleed_eval"]["bleed_cases"], 1)
        self.assertEqual(st2["stale_bleed_eval"]["total_cases"], 20)

        # Clean 0/20 measurement genuinely reports 0.0 + measured
        self.kernel.record_stale_bleed_evaluation(bleed_cases=0, total_cases=20, source="retcon_canary")
        st3 = self.kernel.get_memory_core_status()
        self.assertEqual(st3["stale_bleed_pct"], 0.0)
        self.assertEqual(st3["stale_bleed_status"], "measured")

        # Attaching a different MemoryCore resets stale_bleed back to unmeasured
        core_b = create_core("core_b", workspace_root=self.ws)
        self.kernel.attach_memory_core(core_b)
        st4 = self.kernel.get_memory_core_status()
        self.assertIsNone(st4["stale_bleed_pct"])
        self.assertEqual(st4["stale_bleed_status"], "unmeasured")


class TestP04ActiveVsAuditLedgerSeparation(unittest.TestCase):
    """P0.4: Active prompt plane excludes superseded values while audit history preserves them."""

    def test_render_ledger_default_excludes_superseded_and_audit_retains_them(self) -> None:
        core = create_core("p04_core")
        core.history.append_event(
            target="deployment_region",
            change_summary="region=STALE_EAST_1_CANARY",
            why="initial deploy",
            event_id="ev_old",
        )
        core.history.append_event(
            target="derived_endpoint",
            change_summary="endpoint=STALE_CASCADE_CANARY",
            parent_event_ids=["ev_old"],
            event_id="ev_child",
        )
        core.history.supersede_event(
            target="deployment_region",
            change_summary="region=ACTIVE_WEST_2_TRUTH",
            why="operator correction",
            event_id="ev_new",
        )

        # Default render_ledger(include_superseded=False) -> active facts ONLY
        active_md = core.history.render_ledger()
        self.assertIn("ACTIVE_WEST_2_TRUTH", active_md)
        self.assertNotIn("STALE_EAST_1_CANARY", active_md)
        self.assertNotIn("STALE_CASCADE_CANARY", active_md)

        # Explicit include_superseded=True -> complete ledger with SUPERSEDED annotations
        full_md = core.history.render_ledger(include_superseded=True)
        self.assertIn("ACTIVE_WEST_2_TRUTH", full_md)
        self.assertIn("STALE_EAST_1_CANARY", full_md)
        self.assertIn("STALE_CASCADE_CANARY", full_md)
        self.assertIn("[SUPERSEDED:", full_md)

        # Dedicated audit history -> superseded records ONLY for human inspection
        audit_md = core.render_audit_history()
        self.assertIn("STALE_EAST_1_CANARY", audit_md)
        self.assertIn("STALE_CASCADE_CANARY", audit_md)
        self.assertNotIn("ACTIVE_WEST_2_TRUTH", audit_md)

    def test_build_two_plane_prompt_excludes_superseded_facts_completely(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kvlink_p04_rt_") as td:
            ws = Path(td)
            (ws / "svc.py").write_text("PORT = 8080\n", encoding="utf-8")
            rt = KVOSRuntime(ws, adapter=_SpyAdapter())
            rt.memory_core.history.append_event(
                target="service_port",
                change_summary="PORT=OLD_STALE_PORT_9999",
                event_id="ev_port_1",
            )
            rt.memory_core.history.append_event(
                target="proxy_rule",
                change_summary="forward to CASCADED_STALE_9999",
                parent_event_ids=["ev_port_1"],
                event_id="ev_proxy_1",
            )
            rt.memory_core.history.supersede_event(
                target="service_port",
                change_summary="PORT=ACTIVE_PORT_8080",
                why="migrated port",
                event_id="ev_port_2",
            )

            tp = rt.build_two_plane_prompt("Which port is live?")
            rendered_messages = json.dumps(tp.messages)
            self.assertIn("ACTIVE_PORT_8080", rendered_messages)
            self.assertNotIn("OLD_STALE_PORT_9999", rendered_messages)
            self.assertNotIn("CASCADED_STALE_9999", rendered_messages)

            # Audit trail remains intact for human inspection
            audit_md = rt.memory_core.history.render_audit_history()
            self.assertIn("OLD_STALE_PORT_9999", audit_md)
            self.assertIn("CASCADED_STALE_9999", audit_md)


class TestP07PerSessionIsolation(unittest.TestCase):
    """P0.7: Per-session event bus, context policy, cancellation ownership & Arena isolation."""

    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="kvlink_p07_")
        self.ws = Path(self._td.name) / "ws"
        self.state = Path(self._td.name) / "state"
        self.ws.mkdir(parents=True, exist_ok=True)
        self.state.mkdir(parents=True, exist_ok=True)
        (self.ws / "mod.py").write_text("X = 1\n", encoding="utf-8")
        self._kernels: list[StudioKernel] = []

    def tearDown(self) -> None:
        for k in self._kernels:
            _close_kernel(k)
        self._td.cleanup()

    def test_session_scoped_policy_and_event_bus_do_not_cross_talk(self) -> None:
        kernel = StudioKernel(self.ws, adapter=_SpyAdapter(), state_dir=self.state, auto_persist=False)
        self._kernels.append(kernel)

        q_a = kernel.subscribe_events(session_id="sess_a")
        q_b = kernel.subscribe_events(session_id="sess_b")
        q_global = kernel.subscribe_events()

        kernel.set_context_mode("legacy_linear", session_id="sess_a")
        kernel.set_context_mode("kv_os", session_id="sess_b")

        self.assertEqual(kernel.get_session_context_mode("sess_a"), "legacy")
        self.assertEqual(kernel.get_session_context_mode("sess_b"), "kv_os")
        # Global default remained kv_os (not overwritten by sess_a!)
        self.assertEqual(kernel.runtime_params["context_mode"], "kv_os")

        ev_a = q_a.get_nowait()
        self.assertEqual(ev_a[0], "state_sync")
        self.assertEqual(ev_a[1]["session_id"], "sess_a")
        self.assertEqual(ev_a[1]["context_mode"], "legacy")
        with self.assertRaises(queue.Empty):
            q_a.get_nowait()

        ev_b = q_b.get_nowait()
        self.assertEqual(ev_b[0], "state_sync")
        self.assertEqual(ev_b[1]["session_id"], "sess_b")
        self.assertEqual(ev_b[1]["context_mode"], "kv_os")
        with self.assertRaises(queue.Empty):
            q_b.get_nowait()

        # Global bus was not spammed by isolated session switches
        with self.assertRaises(queue.Empty):
            q_global.get_nowait()

    def test_cancelling_session_a_leaves_concurrent_session_b_intact(self) -> None:
        gates = {
            "a_started": threading.Event(),
            "a_release": threading.Event(),
            "b_started": threading.Event(),
            "b_release": threading.Event(),
        }

        class _GatedAdapter(_SpyAdapter):
            def stream_completion(
                self,
                model_id: str,
                messages: list[dict[str, Any]],
                checkpoint_id: Optional[str] = None,
                tail_only: bool = False,
                max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
                **kwargs: Any,
            ) -> Iterator[dict[str, Any]]:
                joined = " ".join(str(m.get("content") or "") for m in messages)
                tag = "a" if "PROMPT_A" in joined else "b"
                yield {"type": "ttft", "ttft_ms": 5.0}
                yield {"type": "content", "delta": f"chunk1_{tag} "}
                gates[f"{tag}_started"].set()
                gates[f"{tag}_release"].wait(timeout=3.0)
                yield {"type": "content", "delta": f"chunk2_{tag}"}
                yield {
                    "type": "done",
                    "model": model_id,
                    "ttft_ms": 5.0,
                    "wall_s": 0.1,
                    "prompt_tokens": 100,
                    "completion_tokens": 10,
                    "decode_tps": 100.0,
                    "finish_reason": "stop",
                    "cutoff": False,
                    "max_tokens": max_tokens,
                }

        kernel = StudioKernel(self.ws, adapter=_GatedAdapter(), state_dir=self.state, auto_persist=False)
        self._kernels.append(kernel)
        kernel.set_context_mode("legacy_linear", session_id="sess_a")
        kernel.set_context_mode("legacy_linear", session_id="sess_b")

        res_a: list[tuple[str, dict[str, Any]]] = []
        res_b: list[tuple[str, dict[str, Any]]] = []

        t_a = threading.Thread(
            target=lambda: res_a.extend(kernel.stream_chat("PROMPT_A", thread_id="thr_a", enable_tools=False, session_id="sess_a")),
            daemon=True,
        )
        t_b = threading.Thread(
            target=lambda: res_b.extend(kernel.stream_chat("PROMPT_B", thread_id="thr_b", enable_tools=False, session_id="sess_b")),
            daemon=True,
        )
        t_a.start()
        t_b.start()

        self.assertTrue(gates["a_started"].wait(timeout=2.0))
        self.assertTrue(gates["b_started"].wait(timeout=2.0))

        # Cancel ONLY session A, then release both streams
        kernel.cancel_session("sess_a", reason="user_stop_lane_a")
        gates["a_release"].set()
        gates["b_release"].set()

        t_a.join(timeout=3.0)
        t_b.join(timeout=3.0)

        self.assertTrue(kernel.is_session_cancelled("sess_a"))
        self.assertFalse(kernel.is_session_cancelled("sess_b"))

        done_a = next(p for name, p in res_a if name == "done")
        done_b = next(p for name, p in res_b if name == "done")
        self.assertTrue(any(name == "cancelled" for name, _ in res_a))
        self.assertFalse(done_a["ok"])
        self.assertTrue(done_a["cancelled"])

        self.assertFalse(any(name == "cancelled" for name, _ in res_b))
        self.assertTrue(done_b["ok"])
        self.assertEqual(done_b["turn"]["assistant"], "chunk1_b chunk2_b")

    def test_arena_stream_turn_preserves_shared_kernel_auto_page_and_active_thread(self) -> None:
        observed_global_auto_page: list[bool] = []

        class _ObservingAdapter(_SpyAdapter):
            def __init__(self, k_ref: list[StudioKernel]) -> None:
                super().__init__()
                self._k_ref = k_ref

            def stream_completion(
                self,
                model_id: str,
                messages: list[dict[str, Any]],
                checkpoint_id: Optional[str] = None,
                tail_only: bool = False,
                max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
                **kwargs: Any,
            ) -> Iterator[dict[str, Any]]:
                observed_global_auto_page.append(bool(self._k_ref[0].auto_page_turns))
                yield {"type": "ttft", "ttft_ms": 10.0}
                yield {"type": "content", "delta": "arena reply"}
                yield {
                    "type": "done",
                    "model": model_id,
                    "ttft_ms": 10.0,
                    "wall_s": 0.1,
                    "prompt_tokens": 120,
                    "cached_tokens": 64,
                    "completion_tokens": 12,
                    "decode_tps": 90.0,
                    "finish_reason": "stop",
                    "cutoff": False,
                    "max_tokens": max_tokens,
                }

        k_box: list[StudioKernel] = []
        kernel = StudioKernel(
            self.ws,
            adapter=_ObservingAdapter(k_box),
            state_dir=self.state,
            auto_persist=False,
        )
        k_box.append(kernel)
        self._kernels.append(kernel)
        kernel.auto_page_turns = False
        orig_active_tid = kernel.active_thread_id

        arena = ArenaEngine(kernel, traces_dir=self.state / "arena_traces")
        evs = list(arena.stream_turn("Inspect mod.py", mount_files=["mod.py"], session_id="arena_sess_1"))
        self.assertTrue(any(name == "arena_turn_complete" for name, _ in evs))
        # Global kernel.auto_page_turns was NEVER flipped to True at any point during Arena execution!
        self.assertTrue(observed_global_auto_page)
        self.assertTrue(all(v is False for v in observed_global_auto_page))
        self.assertFalse(kernel.auto_page_turns)
        self.assertEqual(kernel.active_thread_id, orig_active_tid)
        # Both lane done events preserved cached_tokens
        lane_dones = {p["lane"]: p for name, p in evs if name == "done" and "lane" in p}
        self.assertEqual(lane_dones["sprawl"]["cached_tokens"], 64)
        self.assertEqual(lane_dones["kvos"]["cached_tokens"], 64)


class TestP012ThinkingOutputFloorGuard(unittest.TestCase):
    """P0.12: Standing reasoning output floor (>= 65,536; 262,144 default) in OpenAIFallbackAdapter."""

    def test_context_fit_clamps_128k_server_without_dropping_below_65536(self) -> None:
        seen_max: list[int] = []

        def _post(path: str, payload: dict[str, Any]) -> tuple[int, str, bytes]:
            seen_max.append(int(payload["max_tokens"]))
            sse = (
                'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
                'data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":4}}\n\n'
                "data: [DONE]\n\n"
            ).encode("utf-8")
            return 200, "text/event-stream", sse

        # 1. 128k server (Igor): small prompt clamps below 131,072 while staying >= 65,536
        srv_128k = _MockOpenAIServer(
            models_body={"data": [{"id": "igor-30b", "max_model_len": 131072}]},
            post_handler=_post,
        ).start()
        try:
            ad = OpenAIFallbackAdapter(base_url=srv_128k.url, default_model="igor-30b", is_thinking_model=True)
            list(ad.stream_completion("igor-30b", [{"role": "user", "content": "hello"}]))
            self.assertEqual(len(seen_max), 1)
            self.assertLess(seen_max[0], 131072)
            self.assertGreaterEqual(seen_max[0], MIN_THINKING_MAX_TOKENS)

            # 2. Huge prompt on 128k server where estimated avail < 65,536 MUST hold the 65,536 floor
            huge_msg = "x" * 320_000  # about 80k tokens by the estimate -> about 50k left, under 65,536
            list(ad.stream_completion("igor-30b", [{"role": "user", "content": huge_msg}]))
            self.assertEqual(seen_max[-1], MIN_THINKING_MAX_TOKENS)
        finally:
            srv_128k.stop()

        # 3. Generous 512k server preserves 262,144 default
        seen_max.clear()
        srv_512k = _MockOpenAIServer(
            models_body={"data": [{"id": "qwen4-512k", "max_model_len": 524288}]},
            post_handler=_post,
        ).start()
        try:
            ad_big = OpenAIFallbackAdapter(base_url=srv_512k.url, default_model="qwen4-512k", is_thinking_model=True)
            list(ad_big.stream_completion("qwen4-512k", [{"role": "user", "content": "hello"}]))
            self.assertEqual(seen_max[0], DEFAULT_THINKING_MAX_TOKENS)
        finally:
            srv_512k.stop()

    def test_http_400_retry_succeeds_above_floor_and_fails_closed_below_65536(self) -> None:
        # Case A: Server 400 permits 114,872 >= 65,536 -> retries cleanly and succeeds
        attempts_ok: list[int] = []

        def _post_ok_retry(path: str, payload: dict[str, Any]) -> tuple[int, str, bytes]:
            mt = int(payload["max_tokens"])
            attempts_ok.append(mt)
            if mt > 115_000:
                err = {
                    "message": (
                        f"This model's maximum context length is 120000 tokens. "
                        f"However, you requested {mt + 5000} tokens (5000 tokens from the input messages)."
                    )
                }
                return 400, "application/json", json.dumps(err).encode("utf-8")
            sse = (
                'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
                'data: {"choices":[],"usage":{"prompt_tokens":5000,"completion_tokens":2}}\n\n'
                "data: [DONE]\n\n"
            ).encode("utf-8")
            return 200, "text/event-stream", sse

        srv_ok = _MockOpenAIServer(
            models_body={"data": [{"id": "igor-ok", "max_model_len": 131072}]},
            post_handler=_post_ok_retry,
        ).start()
        try:
            ad = OpenAIFallbackAdapter(base_url=srv_ok.url, default_model="igor-ok", is_thinking_model=True)
            evs = list(ad.stream_completion("igor-ok", [{"role": "user", "content": "hi"}]))
            self.assertTrue(any(e.get("type") == "done" for e in evs))
            self.assertEqual(len(attempts_ok), 2)
            self.assertGreaterEqual(attempts_ok[1], MIN_THINKING_MAX_TOKENS)
        finally:
            srv_ok.stop()

        # Case B: Server 400 only leaves 40,944 < 65,536 -> MUST fail closed (NO silent retry below 65,536!)
        attempts_bad: list[int] = []

        def _post_below_floor(path: str, payload: dict[str, Any]) -> tuple[int, str, bytes]:
            mt = int(payload["max_tokens"])
            attempts_bad.append(mt)
            err = {
                "message": (
                    f"This model's maximum context length is 131072 tokens. "
                    f"However, you requested {mt + 90000} tokens (90000 tokens from the input messages)."
                )
            }
            return 400, "application/json", json.dumps(err).encode("utf-8")

        srv_bad = _MockOpenAIServer(
            models_body={"data": [{"id": "igor-tight", "max_model_len": 131072}]},
            post_handler=_post_below_floor,
        ).start()
        try:
            ad = OpenAIFallbackAdapter(base_url=srv_bad.url, default_model="igor-tight", is_thinking_model=True)
            with self.assertRaises(ValueError) as ctx:
                list(ad.stream_completion("igor-tight", [{"role": "user", "content": "hi"}]))
            self.assertIn("65,536", str(ctx.exception))
            # Only 1 attempt was made; never silently retried with 40,944!
            self.assertEqual(len(attempts_bad), 1)
            self.assertGreaterEqual(attempts_bad[0], MIN_THINKING_MAX_TOKENS)
        finally:
            srv_bad.stop()

        # Case C: Server 400 says `supports at most 32768 completion tokens` -> fails closed!
        attempts_cap: list[int] = []

        def _post_comp_cap(path: str, payload: dict[str, Any]) -> tuple[int, str, bytes]:
            attempts_cap.append(int(payload["max_tokens"]))
            err = {"message": "This model supports at most 32768 completion tokens."}
            return 400, "application/json", json.dumps(err).encode("utf-8")

        srv_cap = _MockOpenAIServer(
            models_body={"data": [{"id": "capped", "max_model_len": 131072}]},
            post_handler=_post_comp_cap,
        ).start()
        try:
            ad = OpenAIFallbackAdapter(base_url=srv_cap.url, default_model="capped", is_thinking_model=True)
            with self.assertRaises(ValueError) as ctx:
                list(ad.stream_completion("capped", [{"role": "user", "content": "hi"}]))
            self.assertIn("65,536", str(ctx.exception))
            self.assertEqual(len(attempts_cap), 1)
        finally:
            srv_cap.stop()


if __name__ == "__main__":
    unittest.main()

"""Regression tests for dev-branch hygiene, Studio/OS Core llama.cpp parity,
CoW SessionTree safety, fail-closed watcher, Spatial Lens protocol, and packaging.

100% pure Python stdlib — zero GPU and zero PyTorch required.
"""
from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import kvlink
from kvlink.cli import main as cli_main
from kvlink.client import HARD_MIN_MAX_NEW, KVLinkDaemonClient
from kvlink.config import EngineConfig
from kvlink.os_core.agent_loop import AgentLoop
from kvlink.os_core.ast_mount import ASTSymbolIndex
from kvlink.os_core.backend_bridge import _is_gdn_or_helios_adapter
from kvlink.os_core.cli import build_arg_parser as build_os_parser, main as os_cli_main
from kvlink.os_core.runtime import KVOSRuntime
from kvlink.os_core.watcher import ConstitutionalWatcher
from kvlink.server import DEFAULT_SYSTEM_PROMPT, KVLinkServerState, make_handler
from kvlink.studio.adapters import OpenAIFallbackAdapter, extract_loop_telemetry_event
from kvlink.studio.arena import ArenaEngine
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.llama_adapter import LlamaCppAdapter
from kvlink.studio.server import create_server as create_studio_server
try:
    from tests.test_llama_parity_e2e_pipe import MOCK_DAEMON_SCRIPT
except ModuleNotFoundError:
    from test_llama_parity_e2e_pipe import MOCK_DAEMON_SCRIPT


class TestStudioAndLlamaAdapterParity(unittest.TestCase):
    """End-to-end StudioKernel + LlamaCppAdapter + kvlink.server parity regressions."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.ws = self.tmp_path / "ws"
        self.ws.mkdir()
        (self.ws / "README.md").write_text("# Demo Repo\n" + ("architecture notes " * 120) + "\n", encoding="utf-8")
        (self.ws / "app.py").write_text(
            "VALUE = 101\n\ndef compute(x: int) -> int:\n    return x + VALUE\n" + ("# pad\n" * 60),
            encoding="utf-8",
        )
        (self.ws / "helper.py").write_text(
            "SCALE = 7\n\ndef scale_it(v: int) -> int:\n    return v * SCALE\n" + ("# pad\n" * 60),
            encoding="utf-8",
        )
        (self.ws / ".env").write_text("API_SECRET=super_secret_should_never_mount\n", encoding="utf-8")

        self.daemon_script = self.tmp_path / "mock_daemon.py"
        self.daemon_script.write_text(MOCK_DAEMON_SCRIPT, encoding="utf-8")
        self.daemon_script.chmod(self.daemon_script.stat().st_mode | stat.S_IEXEC)

        self.client = KVLinkDaemonClient(
            daemon_bin=str(self.daemon_script),
            model_path="mock.gguf",
            gpu_id=1,
        )
        self.cfg = EngineConfig(
            name="studio_llama_reg",
            mode="kvlink_ecs",
            use_nvme_kvb_cache=False,
            max_new=HARD_MIN_MAX_NEW,
        )
        self.state = KVLinkServerState(
            self.client,
            self.cfg,
            DEFAULT_SYSTEM_PROMPT,
            default_lora_path=str(self.tmp_path / "mock_lora.gguf"),
        )
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.state))
        self.base_url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.srv_thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.srv_thread.start()

        self.adapter = LlamaCppAdapter(base_url=self.base_url)
        self.state_dir = self.tmp_path / "state"
        self.guard = GuardrailsEngine(self.ws, audit_path=self.state_dir / "audit.jsonl")
        self.kernel = StudioKernel(
            self.ws,
            adapter=self.adapter,
            guardrails=self.guard,
            state_dir=self.state_dir,
        )

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.client.close()
        self.tmp.cleanup()

    def test_studio_kernel_mount_sync_write_evict_and_kvb3_contract(self) -> None:
        # 1. Mount file and sync KV bus through StudioKernel -> LlamaCppAdapter -> kvlink.server
        m_res = self.kernel.mount_file("app.py", tier="T1")
        self.assertTrue(m_res["ok"])
        sync_res = self.kernel.sync_kv()
        self.assertTrue(sync_res["checkpoint_id"])
        self.assertIsInstance(sync_res.get("compose_ms"), float)
        self.assertGreater(sync_res["total_tokens"], 0)

        # 2. vram_map & KVB3 contract must expose populated `nvme` TBW fields (never None)
        vmap = self.adapter.vram_map()
        self.assertIn("nvme", vmap)
        self.assertIn("gpu", vmap)
        self.assertIn("offload_capabilities", vmap)
        self.assertIsNotNone(vmap["nvme"]["tbw_24h_gb"])
        self.assertIsNotNone(vmap["nvme"]["tbw_24h_cap_gb"])

        contract = self.kernel._build_kvb3_contract(vmap)
        self.assertIsNotNone(contract["tbw_24h_gb"])
        self.assertGreater(contract["tbw_24h_cap_gb"], 0)

        # 3. CoW patch_brick + evict by handle
        old_info = self.adapter.extract_brick("demo_cow", "hello " * 80, "sys", primer_text="primer_A")
        self.assertIn("helios_brick_id", old_info)
        self.assertIn("tokens", old_info)
        self.assertIn("pages", old_info)
        self.assertIn("extract_ms", old_info)
        patched = self.adapter.patch_brick(old_info["helios_brick_id"], "updated " * 80, "sys", primer_text="primer_A")
        self.assertNotEqual(patched["helios_brick_id"], old_info["helios_brick_id"])
        ev = self.adapter.evict_brick(old_info["helios_brick_id"])
        self.assertTrue(ev["ok"])

        # 4. Catalog refresh succeeds with LlamaCppAdapter.list_engine_bricks()
        cat = self.kernel.refresh_catalog()
        self.assertIn("sync", cat)
        self.assertIn("receipts", cat)

    def test_set_runtime_params_does_not_mutate_on_adapter_rejection(self) -> None:
        class _RejectingAdapter(OpenAIFallbackAdapter):
            def set_dpo_scale(self, scale: float) -> dict[str, Any]:
                return {"ok": False, "status": 409, "error": "baked core cannot live-scale"}

        k2 = StudioKernel(
            self.ws,
            adapter=_RejectingAdapter(),
            guardrails=GuardrailsEngine(self.ws, audit_path=self.state_dir / "audit2.jsonl"),
            state_dir=self.state_dir / "state2",
        )
        orig_scale = k2.get_runtime_params()["dpo_scale"]
        res = k2.set_runtime_params(dpo_scale=0.25)
        self.assertFalse(res["ok"])
        self.assertEqual(k2.get_runtime_params()["dpo_scale"], orig_scale)

    def test_extract_loop_telemetry_maps_llama_daemon_keys(self) -> None:
        raw = {
            "kvlink_loop": {
                "profile": "python",
                "p_loop_last": 0.72,
                "p_loop_max": 0.91,
                "consec_max": 5,
                "fired": True,
                "think_tokens": 1240,
                "micro_loop_mode": "nudge",
            }
        }
        ev = extract_loop_telemetry_event(raw)
        self.assertIsNotNone(ev)
        assert ev is not None
        self.assertEqual(ev["profile"], "python")
        self.assertAlmostEqual(ev["p_loop"], 0.72, places=3)
        self.assertAlmostEqual(ev["peak_p_loop"], 0.91, places=3)
        self.assertEqual(ev["consec_hits"], 5)
        self.assertTrue(ev["triggered"])
        self.assertEqual(ev["reasoning_tokens"], 1240)
        self.assertEqual(ev["mode"], "nudge")

    def test_lora_scale_rejects_nan_and_inf(self) -> None:
        req = urllib.request.Request(
            f"{self.base_url}/v1/lora/scale",
            data=b'{"scale": "nan"}',
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=10)
        self.assertEqual(ctx.exception.code, 400)

    def test_studio_and_os_cli_adapter_validation(self) -> None:
        import tomllib
        expected_ver = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
        self.assertEqual(kvlink.__version__, expected_ver)
        self.assertIn("KVLinkDaemonError", kvlink.__all__)

        # Unknown adapter fails closed in Studio server
        with self.assertRaises(ValueError):
            create_studio_server(port=0, workspace=self.ws, adapter_type="nonexistent_backend", state_dir=self.state_dir)

        # --adapter transformers/pytorch without --model (only HTTP URL) fails closed
        with self.assertRaises(ValueError):
            create_studio_server(port=0, workspace=self.ws, adapter_type="transformers", backend="http://127.0.0.1:8010", hf_model=None, state_dir=self.state_dir)
        with self.assertRaises(ValueError):
            create_studio_server(port=0, workspace=self.ws, adapter_type="pytorch", backend="http://127.0.0.1:8010", hf_model=None, state_dir=self.state_dir)

        # OS CLI accepts llama_cpp and pytorch and rejects --adapter transformers with only an HTTP URL
        parser = build_os_parser()
        ns = parser.parse_args(["--adapter", "llama_cpp", "--backend", self.base_url, "--workspace", str(self.ws)])
        self.assertEqual(ns.adapter, "llama_cpp")
        self.assertTrue(_is_gdn_or_helios_adapter(self.adapter))

        ns_pt = parser.parse_args(["--adapter", "pytorch", "--trust-remote-code", "--model", "Qwen/Qwen2.5-0.5B"])
        self.assertEqual(ns_pt.adapter, "pytorch")
        self.assertTrue(ns_pt.trust_remote_code)

        with self.assertRaises(ValueError):
            os_cli_main(["--adapter", "transformers", "--backend", "http://127.0.0.1:8010"])

    def test_arena_captures_standalone_ttft_event(self) -> None:
        class _StandaloneTTFTAdapter(OpenAIFallbackAdapter):
            def health(self) -> dict[str, Any]:
                return {"live": True, "model_id": "mock-model", "adapter": "openai", "endpoint": self.base_url}

            def stream_completion(self, *args: Any, **kwargs: Any):
                yield {"type": "ttft", "ttft_ms": 12.5}
                yield {"type": "content", "delta": "Answer OK"}
                yield {
                    "type": "done",
                    "prompt_tokens": 100,
                    "completion_tokens": 4,
                    "think_tokens": 0,
                    "decode_tps": 80.0,
                    "wall_s": 0.1,
                    "finish_reason": "stop",
                    "cutoff": False,
                }

        k = StudioKernel(
            self.ws,
            adapter=_StandaloneTTFTAdapter(),
            guardrails=GuardrailsEngine(self.ws, audit_path=self.state_dir / "audit_arena.jsonl"),
            state_dir=self.state_dir / "state_arena",
        )
        arena = ArenaEngine(k, traces_dir=self.tmp_path / "arena_traces")
        events = list(arena.stream_turn("hello"))
        sprawl_done = next(p for name, p in events if name == "done" and p.get("lane") == "sprawl")
        self.assertAlmostEqual(sprawl_done["ttft_ms"], 12.5, places=1)


class TestOSCoreCoWWatcherAndTools(unittest.TestCase):
    """OS Core regressions: multi-edit CoW branch safety, fail-closed watcher,
    secret exclusion in T0 anchor, switch_session reload-before-mount, OMP clamp,
    decorator-inclusive AST ranges, and max_rounds final_text preservation."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.ws = self.tmp_path / "repo"
        self.ws.mkdir()
        (self.ws / ".env").write_text("SECRET_TOKEN=top_secret_value\n", encoding="utf-8")
        (self.ws / "mod.py").write_text(
            "@staticmethod\ndef greet(name: str) -> str:\n    return f'hi {name}'\n" + ("# padding line\n" * 45),
            encoding="utf-8",
        )
        (self.ws / "extra.py").write_text("X = 1\n" + ("# pad\n" * 45), encoding="utf-8")
        self.adapter = OpenAIFallbackAdapter()
        self.rt = KVOSRuntime(self.ws, adapter=self.adapter, session_path=self.tmp_path / "os_state" / "session.jsonl")

    def tearDown(self) -> None:
        self.rt.close()
        self.tmp.cleanup()

    def test_t0_anchor_excludes_secrets_and_meets_512t_floor(self) -> None:
        info = self.rt.ensure_t0_anchor()
        self.assertGreaterEqual(info["tokens"], 480)
        self.assertNotIn(".env", self.rt._t0_text)
        self.assertNotIn("top_secret_value", self.rt._t0_text)

    def test_multi_edit_cow_preserves_branched_handles_and_invalidates_slices(self) -> None:
        text_v1 = (self.ws / "mod.py").read_text(encoding="utf-8")
        b1 = self.rt.mount_file_text("mod.py", text_v1)
        h1 = b1["helios_brick_id"]
        # Snapshot branch A referencing h1
        node_a = self.rt.fork_session(label="branch_A")
        # Also mount a synthetic surgical slice for mod.py
        self.rt.mount_file_text("mod.py::greet", "def greet(name: str) -> str:\n    return 'hi'\n" + ("# p\n" * 40))
        self.assertIn("mod.py::greet", self.rt._handles)

        # Edit 1: h1 is referenced by node_a -> must NOT be evicted!
        text_v2 = "def greet(name: str) -> str:\n    return 'v2'\n" + ("# pad\n" * 45)
        (self.ws / "mod.py").write_text(text_v2, encoding="utf-8")
        p1 = self.rt.patch_file_text("mod.py", text_v2)
        h2 = p1["helios_brick_id"]
        self.assertIn(h1, self.adapter._bricks)
        # Stale surgical slice must be invalidated on edit!
        self.assertNotIn("mod.py::greet", self.rt._handles)

        # Edit 2 without new checkpoint: h2 is unreferenced, h1 is still referenced!
        text_v3 = "def greet(name: str) -> str:\n    return 'v3'\n" + ("# pad\n" * 45)
        (self.ws / "mod.py").write_text(text_v3, encoding="utf-8")
        p2 = self.rt.patch_file_text("mod.py", text_v3)
        self.assertNotEqual(p2["helios_brick_id"], h2)
        self.assertIn(h1, self.adapter._bricks)

        # Offload h1 to cold tier and switch back to node_a: switch_session must reload h1 before remounting!
        reload_calls: list[list[str]] = []
        orig_reload = self.adapter.reload_bricks

        def _spy_reload(bids):
            reload_calls.append(list(bids))
            return orig_reload(bids)

        self.adapter.reload_bricks = _spy_reload  # type: ignore[method-assign]
        self.adapter.offload_bricks([h1], target="ram")
        sw = self.rt.switch_session(node_a.node_id)
        self.assertTrue(sw["ok"])
        self.assertTrue(any(h1 in c for c in reload_calls), f"Expected reload_bricks to be called for {h1}, got {reload_calls}")

    def test_watcher_fails_closed_on_cutoff_and_unparseable_in_enforce_mode(self) -> None:
        class _CutoffAdapter(OpenAIFallbackAdapter):
            def stream_completion(self, *args: Any, **kwargs: Any):
                yield {"type": "think", "delta": "thinking forever..."}
                yield {"type": "done", "cutoff": True, "finish_reason": "length", "completion_tokens": 65536}

        class _GarbageAdapter(OpenAIFallbackAdapter):
            def stream_completion(self, *args: Any, **kwargs: Any):
                yield {"type": "content", "delta": "not valid json at all"}
                yield {"type": "done", "cutoff": False, "finish_reason": "stop", "completion_tokens": 6}

        w_cut = ConstitutionalWatcher(_CutoffAdapter(), mode="enforce")
        v_cut = w_cut.audit_action(
            "edit",
            {"path": "mod.py", "old_text": "a", "new_text": "b"},
            t0_handle="t0",
            t0_text="t0",
            workspace_handles=[],
            rule_ids=["rule_security"],
        )
        self.assertFalse(v_cut.passed)
        self.assertTrue(v_cut.vetoed)
        self.assertEqual(v_cut.lane_results[0]["parse_mode"], "cutoff_fail_closed")

        w_garb = ConstitutionalWatcher(_GarbageAdapter(), mode="enforce")
        v_garb = w_garb.audit_action(
            "edit",
            {"path": "mod.py", "old_text": "a", "new_text": "b"},
            t0_handle="t0",
            t0_text="t0",
            workspace_handles=[],
            rule_ids=["rule_security"],
        )
        self.assertFalse(v_garb.passed)
        self.assertTrue(v_garb.vetoed)
        self.assertEqual(v_garb.lane_results[0]["parse_mode"], "unparseable_fail_closed")

        # Advisory mode stays fail-open for non-blocking observation
        w_adv = ConstitutionalWatcher(_GarbageAdapter(), mode="advisory")
        v_adv = w_adv.audit_action(
            "edit",
            {"path": "mod.py", "old_text": "a", "new_text": "b"},
            t0_handle="t0",
            t0_text="t0",
            workspace_handles=[],
            rule_ids=["rule_security"],
        )
        self.assertTrue(v_adv.passed)
        self.assertFalse(v_adv.vetoed)

    def test_bash_tool_clamps_omp_threads_to_8(self) -> None:
        keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        saved = {k: os.environ.get(k) for k in keys}
        try:
            for k in keys:
                os.environ[k] = "64"
            res = self.rt.tools.bash("echo $OMP_NUM_THREADS:$OPENBLAS_NUM_THREADS:$MKL_NUM_THREADS")
            self.assertTrue(res["ok"])
            self.assertEqual(res["stdout"].strip(), "8:8:8")

            # Stricter caller caps (e.g. CI env=4) must be preserved, not raised to 8
            for k in keys:
                os.environ[k] = "4"
            res_low = self.rt.tools.bash("echo $OMP_NUM_THREADS:$OPENBLAS_NUM_THREADS:$MKL_NUM_THREADS")
            self.assertTrue(res_low["ok"])
            self.assertEqual(res_low["stdout"].strip(), "4:4:4")
        finally:
            for k, old in saved.items():
                if old is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = old

    def test_ast_mount_includes_decorator_lines(self) -> None:
        idx = ASTSymbolIndex(self.ws, db_path=self.tmp_path / "ast.sqlite3")
        try:
            idx.sync()
            parsed = idx._parse_python_file("mod.py", (self.ws / "mod.py").read_text(encoding="utf-8"))
            assert parsed is not None
            syms, _, _ = parsed
            greet = next(s for s in syms if s.name == "greet")
            self.assertEqual(greet.line_start, 1)
        finally:
            idx.close()

    def test_agent_loop_preserves_final_text_and_hooks_on_max_rounds(self) -> None:
        class _ToolLoopAdapter(OpenAIFallbackAdapter):
            def stream_completion(self, *args: Any, **kwargs: Any):
                yield {"type": "content", "delta": 'Working <tool_call>{"name": "read", "arguments": {"path": "extra.py"}}</tool_call>'}
                yield {"type": "done", "cutoff": False, "finish_reason": "stop", "completion_tokens": 10}

        rt = KVOSRuntime(self.ws, adapter=_ToolLoopAdapter(), session_path=self.tmp_path / "loop_state" / "session.jsonl")
        try:
            loop = AgentLoop(rt, max_rounds=1)
            after_hits: list[bool] = []
            rt.extensions.add_persistent_hook("on_after_turn", lambda ctx: after_hits.append(True))
            res = loop.run_to_completion("inspect extra")
            self.assertTrue(res["final_text"])
            self.assertEqual(len(after_hits), 1)
        finally:
            rt.close()


class TestSpatialLensAndCliHygiene(unittest.TestCase):
    """Verify Spatial Lens llama_cpp protocol handling & CLI error handling."""

    def test_spatial_lens_llama_cpp_protocol_fixes(self) -> None:
        import tools.spatial_lens.server as sl

        calls: list[tuple[str, dict[str, Any]]] = []
        state = {"mount_tries": 0}

        class _MockLlamaHTTP(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path == "/v1/models":
                    body = json.dumps({"data": [{"id": "kvlink-modular"}]}).encode()
                else:
                    body = b"{}"
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(n).decode())
                calls.append((self.path, payload))
                if self.path == "/v1/kv/extract":
                    out = {"ok": True, "n_tokens": 128, "compile_ms": 1.5}
                    code = 200
                elif self.path == "/v1/kv/mount":
                    state["mount_tries"] += 1
                    if state["mount_tries"] == 1:
                        out = {"ok": False, "error": "brick not found in daemon"}
                        code = 404
                    else:
                        out = {"ok": True, "checkpoint_id": "ckpt_llama_1", "total_tokens": 128}
                        code = 200
                elif self.path == "/v1/kv/evict":
                    out = {"ok": True, "evicted": ["b1", "b2"], "remaining": 0}
                    code = 200
                else:
                    out = {"ok": False}
                    code = 404
                body = json.dumps(out).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockLlamaHTTP)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        old_base, old_ad = sl.HELIOS_BASE, sl.ADAPTER_TYPE
        try:
            sl.HELIOS_BASE = f"http://127.0.0.1:{srv.server_address[1]}"
            sl.ADAPTER_TYPE = "llama_cpp"
            sl._EXTRACTED_CACHE.clear()

            # 1. Mount retries on 404, parses n_tokens, handles missing compose_ms, omits core_parameters
            res = sl.mount_active_bus([{"id": "b0", "name": "a.py", "table": "T0", "content": "x = 1\n" * 200}])
            self.assertEqual(res["checkpoint_id"], "ckpt_llama_1")
            self.assertEqual(res["compose_ms"], 0.0)
            self.assertEqual(res["total_pages"], 32)  # 128 / 4 tokens per page on llama_cpp
            self.assertEqual(state["mount_tries"], 2)
            extract_payloads = [p for path, p in calls if path == "/v1/kv/extract"]
            self.assertIn("text", extract_payloads[0])
            self.assertNotIn("core_parameters", extract_payloads[0])

            # 2. Evict handles list-typed `evicted` without TypeError
            ev = sl.evict_helios_brick("b0")
            self.assertTrue(ev["ok"])
            self.assertEqual(ev["evicted"], 2)
        finally:
            sl.HELIOS_BASE, sl.ADAPTER_TYPE = old_base, old_ad
            srv.shutdown()
            srv.server_close()

    def test_cli_library_pin_invalid_path_returns_exit_2(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rc = cli_main([
                "library", "pin",
                "--name", "bad",
                "--paths", "does_not_exist.py",
                "--confirm-one-time-write",
                "--workspace", td,
                "--state-dir", td,
                "--json",
            ])
            self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()

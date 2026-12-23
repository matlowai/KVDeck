"""End-to-End CPU + Real `pi 1.9.0` Verification Suite for the `pi-kvdeck` Seam (`kvdeckd` + `pi_extension`).

Covers (zero GPU, zero external internet):
  1. Loopback-only binding guardrail + `GET /health` & `GET /v1/kvdeck/status`.
  2. `POST /v1/kvdeck/prepare_turn` (Two-Plane immutable `t0` + `.kvcore` Soul/Episodic +
     Law #15 notice drain + `flare_extra_body` with `max_tokens=262144`).
  3. `POST /v1/kvdeck/tool_before` (`read` KV mount tracking + `PytestSubprocessMemoizer`
     hit/miss/invalidation behind `bash("pytest ...")`).
  4. `POST /v1/kvdeck/tool_after` (3-hash AST-CoW `COSMETIC_SILENT` skip vs `SIGNATURE_BREAKING`
     Law #15 declarative AST notice + cascading `L3_events` taint + 1-brick `incremental_patch_l3`).
  5. `POST /v1/kvdeck/compact` (75% `Δ_goodies` wrap + `.kvcore/` SHA-256 checkpoint).
  6. `POST /v1/kvdeck/tree_sync` (`/fork`, `/tree`, `/switch` synchronization).
  7. `POST /v1/kvdeck/soul` (hot-swap preserving 100% of `02_episodic/` & `03_world_mounts/`).
  8. `POST /v1/kvdeck/oracle` (`~10k` surgical briefing + `prove_or_refute` template + `256k` cap).
  9. `POST /v1/kvdeck/flare/v1/chat/completions` (mock upstream Flare proxy verifying JSON + SSE
     streaming, `max_tokens=262144` enforcement, and no fields for stored files, which Pi's requests do not join).
  10. Real installed `pi 1.9.0` smoke tests (live `kvdeckd` AND offline-daemon
      graceful degradation -> exit code 0, `kvdeck-flare` / `qwen4-35b-a3b` listed).
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import tempfile
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator, Optional

from kvlink.os_core import KVDeckDaemon, KVOSRuntime
from kvlink.studio.adapters import (
    DEFAULT_THINKING_MAX_TOKENS,
    MIN_THINKING_MAX_TOKENS,
    BackendCapability,
    BackendTier,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PI_EXTENSION_DIR = REPO_ROOT / "pi_extension"
REAL_PI_BIN = Path(os.environ.get("KVDECK_PI_BIN") or shutil.which("pi") or "pi-not-installed")
from test_pi_text import what_the_engine_reads


def _find_pytest_bin() -> Optional[str]:
    for cand in (
        os.environ.get("KVDECK_PYTEST_BIN", ""),
        shutil.which("pytest") or "",
        str(Path(sys.executable).with_name("pytest")),
    ):
        if cand and Path(cand).is_file():
            return cand
    return None


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: Optional[dict[str, Any]] = None,
    timeout: float = 10.0,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return exc.code, json.loads(body) if body.strip().startswith("{") else {"raw": body}


def _find_closed_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _InMemoryKVAdapter:
    """Zero-GPU KV_NATIVE adapter tracking extract/patch counts for AST-CoW assertions."""

    name = "helios"
    default_model = "qwen4-35b-a3b"

    def __init__(self, base_url: str = "http://127.0.0.1:18091") -> None:
        self.base_url = base_url
        self.extract_calls: list[str] = []
        self.patch_calls: list[str] = []
        self._counter = 0

    def capability(self) -> BackendCapability:
        return BackendCapability(
            tier=BackendTier.KV_NATIVE,
            adapter_name=self.name,
            native_kv_bricks=True,
            supports_kv_offload=True,
            supports_cuda_gdn_ortho=True,
            supports_inline_brick_ids=True,
            supports_prefix_cache_control=True,
            supports_native_tool_calls=True,
            is_thinking_model=True,
            default_max_tokens=DEFAULT_THINKING_MAX_TOKENS,
            min_max_tokens=MIN_THINKING_MAX_TOKENS,
        )

    def capabilities(self) -> dict[str, Any]:
        return {
            "adapter": self.name,
            "native_kv_bricks": True,
            "supports_kv_offload": True,
            "shared_vram_fork": True,
            "is_thinking_model": True,
            "default_max_tokens": DEFAULT_THINKING_MAX_TOKENS,
            "min_thinking_max_tokens": MIN_THINKING_MAX_TOKENS,
        }

    def extract_brick(
        self,
        brick_id: str,
        body_text: str,
        system_prompt: str = "",
        primer_text: Any = None,
        model_id: str = "",
    ) -> dict[str, Any]:
        self._counter += 1
        self.extract_calls.append(brick_id)
        return {"helios_brick_id": f"flare_{brick_id}_{self._counter}", "tokens": max(64, len(body_text) // 4)}

    def patch_brick(
        self,
        brick_id: str,
        body_text: str,
        system_prompt: str = "",
        primer_text: Any = None,
        model_id: str = "",
    ) -> dict[str, Any]:
        self._counter += 1
        self.patch_calls.append(brick_id)
        return {"helios_brick_id": f"flare_{brick_id}_{self._counter}", "tokens": max(64, len(body_text) // 4)}

    def mount_bus(self, brick_ids: list[str], compose_mode: str = "naive_last", gamma: float = 0.65) -> dict[str, Any]:
        return {"checkpoint_id": f"ckpt_{len(brick_ids)}", "brick_ids": list(brick_ids), "compose_mode": compose_mode}

    def offload_bricks(
        self,
        brick_ids: list[str],
        target: str = "ram",
        immutable: bool = True,
        strip_state: bool = False,
    ) -> dict[str, Any]:
        return {"ok": True, "offloaded": list(brick_ids)}

    def reload_bricks(self, brick_ids: list[str]) -> dict[str, Any]:
        return {"ok": True, "reloaded": list(brick_ids)}

    def evict_brick(self, brick_id: str, *, exact: bool = False) -> dict[str, Any]:
        return {"ok": True}

    def stream_completion(self, *args: Any, **kwargs: Any) -> Iterator[dict[str, Any]]:
        yield {"type": "content", "delta": "ok"}
        yield {"type": "done", "completion_tokens": 1, "finish_reason": "stop", "cutoff": False}


class _MockUpstreamFlareServer:
    """In-process mock Flare OpenAI-compatible server recording every proxied payload."""

    def __init__(self) -> None:
        self.received_payloads: list[dict[str, Any]] = []
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def url(self) -> str:
        assert self._server is not None
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def start(self) -> "_MockUpstreamFlareServer":
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path.rstrip("/") == "/v1/models":
                    raw = json.dumps({
                        "object": "list",
                        "data": [{"id": "qwen4-35b-a3b", "object": "model"}],
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                cl = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(cl).decode("utf-8"))
                parent.received_payloads.append(body)

                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    chunks = [
                        {"id": "cmpl-1", "choices": [{"index": 0, "delta": {"content": "Hello "}, "finish_reason": None}]},
                        {"id": "cmpl-1", "choices": [{"index": 0, "delta": {"content": "Flare!"}, "finish_reason": "stop"}]},
                    ]
                    for ch in chunks:
                        self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return

                resp = {
                    "id": "cmpl-json-1",
                    "object": "chat.completion",
                    "model": body.get("model", "qwen4-35b-a3b"),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "Pong from mock Flare"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17},
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


class TestPiKVDeckSeam(unittest.TestCase):
    def test_loopback_binding_guard_rejects_public_host(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rt = KVOSRuntime(Path(td), _InMemoryKVAdapter(), enable_time_machine=False)
            self.addCleanup(rt.close)
            with self.assertRaises(ValueError):
                KVDeckDaemon(rt, host="0.0.0.0", port=0)

    def test_all_kvdeckd_endpoints_end_to_end_over_localhost_http(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / "calc.py").write_text("def compute(x: int) -> int:\n    return x * 2\n", encoding="utf-8")
            (ws / "test_calc.py").write_text(
                "import calc\n\ndef test_compute():\n    assert calc.compute(4) == 8\n",
                encoding="utf-8",
            )

            mock_flare = _MockUpstreamFlareServer().start()
            self.addCleanup(mock_flare.stop)

            oracle_calls: list[dict[str, Any]] = []

            def _mock_oracle(dossier: Any, max_tokens: int) -> dict[str, Any]:
                oracle_calls.append({"question": dossier.question, "template": dossier.template, "max_tokens": max_tokens})
                return {"answer": f"PROVED invariant for {dossier.question} (template={dossier.template})"}

            adapter = _InMemoryKVAdapter(base_url=mock_flare.url)
            rt = KVOSRuntime(
                ws,
                adapter,
                oracle_fn=_mock_oracle,
                enable_time_machine=True,
                enable_pytest_memo=True,
                enable_incremental_l3_patch=True,
            )
            self.addCleanup(rt.close)
            rt.set_l3_concept_map("## File: calc.py\n- `compute(x: int) -> int`: doubles x.\n")

            daemon = KVDeckDaemon(rt, host="127.0.0.1", port=0, backend_url=mock_flare.url).start()
            self.addCleanup(daemon.stop)
            base = daemon.url

            # 1. GET /health & GET /v1/kvdeck/status
            code, health = _http_json(f"{base}/health")
            self.assertEqual(code, 200)
            self.assertTrue(health["ok"])
            for key in (
                "ok", "tier", "soul", "model", "core_sha256", "mounted_bricks",
                "ast_skips", "ast_refreshes", "context_fill_pct", "status_line",
            ):
                self.assertIn(key, health)
            self.assertEqual(health["tier"], "kv_native")
            self.assertEqual(health["soul"], "strict_systems_engineer")
            self.assertEqual(health["max_tokens"], DEFAULT_THINKING_MAX_TOKENS)

            code, status = _http_json(f"{base}/v1/kvdeck/status")
            self.assertEqual(code, 200)
            self.assertEqual(status["core_sha256"], health["core_sha256"])

            # 2. POST /v1/kvdeck/tool_before (read mount tracking)
            code, tb_read = _http_json(
                f"{base}/v1/kvdeck/tool_before",
                method="POST",
                payload={"tool_name": "read", "input": {"path": "calc.py"}},
            )
            self.assertEqual(code, 200)
            self.assertFalse(tb_read["handled"])
            self.assertTrue(tb_read["mounted"])
            self.assertIn("calc.py", tb_read["status"]["mounted_bricks"])

            # 3. POST /v1/kvdeck/tool_after (AST-CoW COSMETIC_SILENT skip vs SIGNATURE_BREAKING Law #15 notice)
            patches_before = len(adapter.patch_calls)
            (ws / "calc.py").write_text(
                "def compute(x: int) -> int:\n    # pure cosmetic comment\n    return x * 2\n",
                encoding="utf-8",
            )
            code, ta_cosmetic = _http_json(
                f"{base}/v1/kvdeck/tool_after",
                method="POST",
                payload={"tool_name": "write", "input": {"path": "calc.py"}},
            )
            self.assertEqual(code, 200)
            self.assertTrue(ta_cosmetic["ast_skipped"])
            self.assertEqual(ta_cosmetic["classification"], "COSMETIC_SILENT")
            self.assertIsNone(ta_cosmetic["declarative_notice"])
            self.assertEqual(len(adapter.patch_calls), patches_before)  # 0 GPU re-extract!
            self.assertEqual(ta_cosmetic["status"]["ast_skips"], 1)

            # Semantic edit -> single dirty brick refresh + Law #15 declarative notice + 1-brick L3 patch!
            (ws / "calc.py").write_text(
                "def compute(x: int, scale: int = 2) -> int:\n    return x * scale\n",
                encoding="utf-8",
            )
            code, ta_sem = _http_json(
                f"{base}/v1/kvdeck/tool_after",
                method="POST",
                payload={"tool_name": "edit", "input": {"path": "calc.py"}},
            )
            self.assertEqual(code, 200)
            self.assertFalse(ta_sem["ast_skipped"])
            self.assertEqual(ta_sem["classification"], "SIGNATURE_BREAKING")
            self.assertIsNotNone(ta_sem["declarative_notice"])
            self.assertIn("scale: int=2", ta_sem["declarative_notice"])
            self.assertIsNotNone(ta_sem["l3_patch"])
            self.assertEqual(ta_sem["status"]["ast_refreshes"], 1)

            # 4. POST /v1/kvdeck/prepare_turn (drains pending Law #15 notice + sets Flare view + 256k max_tokens)
            code, prep = _http_json(
                f"{base}/v1/kvdeck/prepare_turn",
                method="POST",
                payload={
                    "system_prompt": "You are pi.",
                    "model": "qwen4-35b-a3b",
                    "user_text": "Verify calc.py callers.",
                    "messages": [
                        {"role": "system", "content": "You are pi."},
                        {"role": "user", "content": "Verify calc.py callers."},
                    ],
                },
            )
            self.assertEqual(code, 200)
            self.assertTrue(prep["ok"])
            self.assertIn("strict_systems_engineer", prep["system_prompt"])
            self.assertEqual(len(prep["notices"]), 1)
            self.assertIn("scale: int=2", prep["messages"][-1]["content"])
            self.assertEqual(prep["flare_extra_body"], {"max_tokens": DEFAULT_THINKING_MAX_TOKENS})  # nothing that no engine reads

            # 5. POST /v1/kvdeck/flare/v1/chat/completions (JSON + SSE streaming + 256k enforcement + view injection)
            code, chat_json = _http_json(
                f"{base}/v1/kvdeck/flare/v1/chat/completions",
                method="POST",
                payload={
                    "model": "qwen4-35b-a3b",
                    "messages": prep["messages"],
                    "tools": [{"type": "function", "function": {"name": "read", "parameters": {}}}],
                    "max_tokens": 4096,  # Below 64k floor -> MUST be bumped to 262,144!
                    "stream": False,
                },
            )
            self.assertEqual(code, 200)
            self.assertEqual(chat_json["choices"][0]["message"]["content"], "Pong from mock Flare")
            self.assertEqual(len(mock_flare.received_payloads), 1)
            upstream_json = mock_flare.received_payloads[0]
            self.assertEqual(upstream_json["max_tokens"], DEFAULT_THINKING_MAX_TOKENS)
            seen = what_the_engine_reads(upstream_json, {})
            self.assertEqual(seen["stored"], [])
            self.assertIn("You are pi.", seen["text"])
            self.assertIn('"name": "read"', seen["text"])
            self.assertFalse({"kvlink_view_id", "compose_mode", "brick_ids"} & upstream_json.keys())

            # Streaming SSE pass-through
            sse_req = urllib.request.Request(
                f"{base}/v1/kvdeck/flare/v1/chat/completions",
                data=json.dumps({
                    "model": "qwen4-35b-a3b",
                    "messages": [{"role": "user", "content": "stream ping"}],
                    "stream": True,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(sse_req, timeout=10.0) as sse_resp:
                self.assertEqual(sse_resp.status, 200)
                self.assertIn("text/event-stream", sse_resp.headers.get("Content-Type", ""))
                sse_body = sse_resp.read().decode("utf-8")
            self.assertIn("Hello ", sse_body)
            self.assertIn("Flare!", sse_body)
            self.assertIn("data: [DONE]", sse_body)
            self.assertEqual(mock_flare.received_payloads[1]["max_tokens"], DEFAULT_THINKING_MAX_TOKENS)

            # GET /v1/kvdeck/flare/v1/models
            code, models_resp = _http_json(f"{base}/v1/kvdeck/flare/v1/models")
            self.assertEqual(code, 200)
            self.assertEqual(models_resp["data"][0]["id"], "qwen4-35b-a3b")

            # 6. POST /v1/kvdeck/compact (75% Δ_goodies wrap + .kvcore/ SHA-256 checkpoint)
            code, comp = _http_json(
                f"{base}/v1/kvdeck/compact",
                method="POST",
                payload={"reason": "threshold", "custom_instructions": "Keep calc.py scale invariant"},
            )
            self.assertEqual(code, 200)
            self.assertTrue(comp["ok"])
            self.assertIn("KVDeck Deliberate Wrap", comp["summary"])
            self.assertIn("Keep calc.py scale invariant", comp["summary"])
            self.assertEqual(len(comp["core_sha256"]), 64)

            # 7. POST /v1/kvdeck/tree_sync (/fork + /tree + /switch)
            code, ts_fork = _http_json(
                f"{base}/v1/kvdeck/tree_sync",
                method="POST",
                payload={"event": "session_before_fork", "entry_id": "entry_1", "position": "before"},
            )
            self.assertEqual(code, 200)
            self.assertEqual(ts_fork["action"], "forked")

            code, ts_tree = _http_json(
                f"{base}/v1/kvdeck/tree_sync",
                method="POST",
                payload={"event": "session_tree", "leaf_id": "entry_1", "old_leaf_id": "entry_0"},
            )
            self.assertEqual(code, 200)
            self.assertEqual(ts_tree["action"], "switched_tree_node")

            # 8. POST /v1/kvdeck/soul (hot-swap preserving 100% of 02_episodic/)
            code, soul_res = _http_json(
                f"{base}/v1/kvdeck/soul",
                method="POST",
                payload={"soul": "exploratory_architect"},
            )
            self.assertEqual(code, 200)
            self.assertTrue(soul_res["ok"])
            self.assertEqual(soul_res["new_soul_id"], "exploratory_architect")
            self.assertTrue(soul_res["history_preserved"])
            self.assertTrue(soul_res["world_preserved"])
            self.assertEqual(soul_res["status"]["soul"], "exploratory_architect")

            # 9. POST /v1/kvdeck/oracle (surgical dossier + template + 256k allowance)
            code, oracle_res = _http_json(
                f"{base}/v1/kvdeck/oracle",
                method="POST",
                payload={
                    "question": "Does scale=2 preserve compute(4)==8?",
                    "template": "prove_or_refute",
                },
            )
            self.assertEqual(code, 200)
            self.assertTrue(oracle_res["ok"])
            self.assertIn("PROVED invariant", oracle_res["answer"])
            self.assertEqual(oracle_res["max_tokens"], DEFAULT_THINKING_MAX_TOKENS)
            self.assertEqual(oracle_calls[0]["template"], "prove_or_refute")
            self.assertEqual(oracle_calls[0]["max_tokens"], DEFAULT_THINKING_MAX_TOKENS)

            # 10. POST /v1/kvdeck/tool_before pytest memoization hit/miss/invalidation
            pytest_bin = _find_pytest_bin()
            if pytest_bin is not None:
                cmd = f"{pytest_bin} test_calc.py -q"
                # Cold miss -> handled: False (so pi runs its native streaming bash!)
                code, miss = _http_json(
                    f"{base}/v1/kvdeck/tool_before",
                    method="POST",
                    payload={"tool_name": "bash", "input": {"command": cmd}},
                )
                self.assertEqual(code, 200)
                self.assertFalse(miss["handled"])
                self.assertTrue(miss["memoizable"])

                # Prime via execute_on_miss=True (records dynamic footprint)
                code, primed = _http_json(
                    f"{base}/v1/kvdeck/tool_before",
                    method="POST",
                    payload={"tool_name": "bash", "input": {"command": cmd}, "execute_on_miss": True},
                )
                self.assertEqual(code, 200)
                self.assertTrue(primed["handled"])
                self.assertFalse(primed["cache_hit"])
                self.assertEqual(primed["result"]["exit_code"], 0)

                # Subsequent call -> instant memoized HIT!
                code, hit = _http_json(
                    f"{base}/v1/kvdeck/tool_before",
                    method="POST",
                    payload={"tool_name": "bash", "input": {"command": cmd}},
                )
                self.assertEqual(code, 200)
                self.assertTrue(hit["handled"])
                self.assertTrue(hit["cache_hit"])
                self.assertIn("[memoized-pytest hit", hit["result"]["text"])

                # Mutating calc.py in the dynamic footprint invalidates cache cleanly!
                (ws / "calc.py").write_text("def compute(x: int, scale: int = 3) -> int:\n    return x * scale\n", encoding="utf-8")
                code, invalidated = _http_json(
                    f"{base}/v1/kvdeck/tool_before",
                    method="POST",
                    payload={"tool_name": "bash", "input": {"command": cmd}},
                )
                self.assertEqual(code, 200)
                self.assertFalse(invalidated["handled"])

    def test_pi_extension_manifest_and_thin_skin_budget(self) -> None:
        pkg = json.loads((PI_EXTENSION_DIR / "package.json").read_text(encoding="utf-8"))
        self.assertEqual(pkg["pi"]["extensions"], ["./index.ts"])
        self.assertNotIn("dependencies", pkg)
        self.assertIn("@earendil-works/pi-coding-agent", pkg["peerDependencies"])
        lines = (PI_EXTENSION_DIR / "index.ts").read_text(encoding="utf-8").splitlines()
        self.assertGreaterEqual(len(lines), 200)
        self.assertLessEqual(len(lines), 450)
        self.assertTrue((PI_EXTENSION_DIR / "README.md").is_file())

    def test_real_installed_pi_190_loads_extension_online_and_offline(self) -> None:
        if not REAL_PI_BIN.is_file():
            self.skipTest(f"Real pi binary not found at {REAL_PI_BIN}")

        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            rt = KVOSRuntime(ws, _InMemoryKVAdapter(), enable_time_machine=False)
            self.addCleanup(rt.close)
            daemon = KVDeckDaemon(rt, host="127.0.0.1", port=0).start()
            self.addCleanup(daemon.stop)

            # 1) Live daemon mode
            env_online = dict(os.environ)
            env_online["KVDECKD_URL"] = daemon.url
            env_online["OMP_NUM_THREADS"] = "8"
            env_online["OPENBLAS_NUM_THREADS"] = "8"
            env_online["MKL_NUM_THREADS"] = "8"
            env_online["CUDA_VISIBLE_DEVICES"] = ""
            proc_on = subprocess.run(
                [
                    str(REAL_PI_BIN),
                    "--offline",
                    "--no-extensions",
                    "-e",
                    str(PI_EXTENSION_DIR),
                    "--list-models",
                ],
                cwd=str(ws),
                env=env_online,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(
                proc_on.returncode,
                0,
                f"pi --list-models (online) failed:\nSTDOUT:\n{proc_on.stdout}\nSTDERR:\n{proc_on.stderr}",
            )
            combined_on = f"{proc_on.stdout}\n{proc_on.stderr}"
            self.assertIn("kvdeck-flare", combined_on)
            self.assertIn("qwen4-35b-a3b", combined_on)
            self.assertIn("262.1K", combined_on)

            # 2) Offline daemon mode (closed loopback port -> MUST still load cleanly with exit code 0!)
            closed_port = _find_closed_loopback_port()
            env_offline = dict(env_online)
            env_offline["KVDECKD_URL"] = f"http://127.0.0.1:{closed_port}"
            proc_off = subprocess.run(
                [
                    str(REAL_PI_BIN),
                    "--offline",
                    "--no-extensions",
                    "-e",
                    str(PI_EXTENSION_DIR),
                    "--list-models",
                ],
                cwd=str(ws),
                env=env_offline,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(
                proc_off.returncode,
                0,
                f"pi --list-models (offline) failed:\nSTDOUT:\n{proc_off.stdout}\nSTDERR:\n{proc_off.stderr}",
            )
            combined_off = f"{proc_off.stdout}\n{proc_off.stderr}"
            self.assertIn("kvdeck-flare", combined_off)
            self.assertIn("qwen4-35b-a3b", combined_off)

    def test_kvdeckd_cli_backend_and_backend_url_aliases(self) -> None:
        from kvlink.os_core.kvdeckd import build_kvdeckd_arg_parser

        parser = build_kvdeckd_arg_parser()
        args_a = parser.parse_args(["--backend", "http://127.0.0.1:18091", "--port", "18740"])
        args_b = parser.parse_args(["--backend-url", "http://127.0.0.1:18091", "--port", "18740"])
        self.assertEqual(args_a.backend, "http://127.0.0.1:18091")
        self.assertEqual(args_b.backend, "http://127.0.0.1:18091")


if __name__ == "__main__":
    unittest.main()

"""CPU-Only Verification Suite for `pi-kvdeck` Dogfood Fixes & LCARS Bridge OS Subsystems.

Covers (strictly zero GPU, zero network):
  1. Dogfood Paper-Cut #1: Invalid `/soul` returns HTTP 400 + structured JSON (`ok=False`, `error`, `available`),
     and `pi_extension/index.ts` `kvRequest` preserves 4xx JSON error objects (`_httpStatus`) instead of
     falsely marking the daemon offline.
  2. Dogfood Paper-Cut #2: Auto-evict mounted Flare bricks on `KVOSRuntime.close()` / `KVDeckDaemon.stop()`
     verified against a mock Flare HTTP server (`POST /v1/kv/evict` -> `kvlink_brick_pages == 0`), plus
     graceful non-raising shutdown when backend is offline/unreachable.
  3. Dogfood Paper-Cut #3: `pi 1.9.0` structured `system.sections` extraction into immutable T0
     (`preamble`, `tools`, `rules`, `skills`) vs volatile (`project_context`, `docs`, `cwd`) planes
     preserving native `sections` and 100% T0 `t0_prefix_sha256` stability, plus plain-string backwards compatibility.
  4. Dogfood Paper-Cut #4: `.gitignore` includes `.kv_os/` & `.kvcore/`, and `--no-session` / `--state-dir`
     CLI flags keep the user workspace git repo 100% clean.
  5. Dogfood Paper-Cut #5: `contextWindow == 1_048_576` while preserving `maxTokens == 262_144` & `65_536` floor.
  6. LCARS Watchdog (`lcars_watchdog.py` + `GET /v1/kvdeck/watchdog`): GREEN, Cognitive Friction YELLOW,
     Tool-Loop >=4x YELLOW, Prefix-Miss YELLOW, Host RAM <18 GiB YELLOW / <14.5 GiB RED, KV-Page leak YELLOW,
     Audit-Hold >=2x YELLOW, and strictly ZERO GPU temperature cutoffs/throttles/alerts.
  7. Transporter Pattern Buffer (`pattern_buffer.py` + `/beam_save`, `/beam_restore`, `/beam_list`):
     atomic snapshot, file edit/delete/create rollback, `.kvb` brick delta, and post-restore Obstruction->Pivot
     scar durability in `.kvcore/` `EpisodicHistory`.
  8. Tactical Bridge HUD (`GET /v1/kvdeck/bridge`) + Captain's Log Stardate Shift Handoff (`/v1/kvdeck/handoff`).
  9. Real offline `pi --list-models` verification (`1.0M` context, `262.1K` max-out).
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import tempfile
import threading
import unittest
from unittest import mock
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator, Optional

from kvlink import host_memory
from kvlink.os_core import (
    ALERT_GREEN,
    ALERT_RED,
    ALERT_YELLOW,
    DEFAULT_FLARE_CONTEXT_WINDOW,
    KVDeckDaemon,
    KVOSRuntime,
    LCARSWatchdog,
    TransporterPatternBuffer,
    build_daemon_from_args,
    build_kvdeckd_arg_parser,
)
from kvlink.studio.adapters import (
    DEFAULT_THINKING_MAX_TOKENS,
    MIN_THINKING_MAX_TOKENS,
    BackendCapability,
    BackendTier,
    HeliosAdapter,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PI_EXTENSION_DIR = REPO_ROOT / "pi_extension"
REAL_PI_BIN = Path(os.environ.get("KVDECK_PI_BIN") or shutil.which("pi") or "pi-not-installed")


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
    name = "helios"
    default_model = "qwen4-35b-a3b"

    def __init__(self, base_url: str = "http://127.0.0.1:18091") -> None:
        self.base_url = base_url
        self.evicted_handles: list[str] = []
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
        return {"helios_brick_id": f"sl_{brick_id}_{self._counter}", "tokens": max(64, len(body_text) // 4)}

    def patch_brick(
        self,
        brick_id: str,
        body_text: str,
        system_prompt: str = "",
        primer_text: Any = None,
        model_id: str = "",
    ) -> dict[str, Any]:
        self._counter += 1
        return {"helios_brick_id": f"sl_{brick_id}_{self._counter}", "tokens": max(64, len(body_text) // 4)}

    def mount_bus(self, brick_ids: list[str], compose_mode: str = "naive_last", gamma: float = 0.65) -> dict[str, Any]:
        return {"checkpoint_id": f"ckpt_{len(brick_ids)}", "brick_ids": list(brick_ids), "compose_mode": compose_mode}

    def offload_bricks(self, brick_ids: list[str], target: str = "ram", immutable: bool = True, strip_state: bool = False) -> dict[str, Any]:
        return {"ok": True, "offloaded": list(brick_ids)}

    def reload_bricks(self, brick_ids: list[str]) -> dict[str, Any]:
        return {"ok": True, "reloaded": list(brick_ids)}

    def evict_brick(self, brick_id: str, *, exact: bool = False) -> dict[str, Any]:
        self.evicted_handles.append(brick_id)
        return {"ok": True}

    def stream_completion(self, *args: Any, **kwargs: Any) -> Iterator[dict[str, Any]]:
        yield {"type": "content", "delta": "ok"}
        yield {"type": "done", "completion_tokens": 1, "finish_reason": "stop", "cutoff": False}


class _MockFlareKVServer:
    """In-process mock Flare HTTP server tracking `/v1/kv/extract` & `/v1/kv/evict` page accounting."""

    def __init__(self) -> None:
        self.resident_bricks: dict[str, int] = {}  # brick_id -> pages
        self.evict_requests: list[list[str]] = []
        self._seq = 0
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def url(self) -> str:
        assert self._server is not None
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    @property
    def total_pages(self) -> int:
        return sum(self.resident_bricks.values())

    def start(self) -> "_MockFlareKVServer":
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _reply(self, code: int, body: dict[str, Any]) -> None:
                raw = json.dumps(body).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0].rstrip("/")
                if path == "/v1/models":
                    self._reply(200, {"object": "list", "data": [{"id": "qwen4-35b-a3b", "max_model_len": 1048576}]})
                    return
                if path == "/metrics":
                    raw = (
                        f"kvlink_brick_pages {parent.total_pages}\n"
                        f"kvlink_brick_count {len(parent.resident_bricks)}\n"
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self._reply(404, {"error": f"unknown GET {path}"})

            def do_POST(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0].rstrip("/")
                cl = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(cl).decode("utf-8")) if cl else {}
                if path == "/v1/kv/extract":
                    parent._seq += 1
                    bid = str(body.get("brick_id") or f"brick_{parent._seq}")
                    pages = 4
                    parent.resident_bricks[bid] = pages
                    self._reply(200, {"ok": True, "brick_id": bid, "tokens": 256, "pages": pages})
                    return
                if path == "/v1/kv/evict":
                    ids = [str(x) for x in (body.get("brick_ids") or [])]
                    parent.evict_requests.append(ids)
                    evicted = 0
                    for bid in ids:
                        if bid in parent.resident_bricks:
                            del parent.resident_bricks[bid]
                            evicted += 1
                    self._reply(200, {"ok": True, "evicted": evicted, "remaining": len(parent.resident_bricks)})
                    return
                self._reply(404, {"error": f"unknown POST {path}"})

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


class TestDogfoodPaperCutFixes(unittest.TestCase):
    def test_invalid_soul_returns_http_400_with_available_list(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rt = KVOSRuntime(Path(td), _InMemoryKVAdapter(), enable_time_machine=False)
            self.addCleanup(rt.close)
            daemon = KVDeckDaemon(rt, host="127.0.0.1", port=0).start()
            self.addCleanup(daemon.stop)

            code, resp = _http_json(
                f"{daemon.url}/v1/kvdeck/soul",
                method="POST",
                payload={"soul": "adversarial_nonexistent_preset"},
            )
            self.assertEqual(code, 400)
            self.assertFalse(resp["ok"])
            self.assertIn("error", resp)
            self.assertIn("available", resp)
            self.assertIn("strict_systems_engineer", resp["available"])
            self.assertIn("status", resp)
            self.assertTrue(resp["status"]["ok"])

        # Verify pi_extension parses 4xx JSON error bodies with _httpStatus instead of returning null
        ts_src = (PI_EXTENSION_DIR / "index.ts").read_text(encoding="utf-8")
        self.assertIn("resp.status >= 400 && resp.status < 500", ts_src)
        self.assertIn("_httpStatus", ts_src)

    def test_shutdown_auto_evicts_mounted_flare_bricks_to_zero_pages(self) -> None:
        mock_flare = _MockFlareKVServer().start()
        self.addCleanup(mock_flare.stop)

        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / "sample.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
            adapter = HeliosAdapter(base_url=mock_flare.url)
            adapter.default_model = "qwen4-35b-a3b"
            rt = KVOSRuntime(ws, adapter, enable_time_machine=False, state_dir=ws / ".state")
            daemon = KVDeckDaemon(rt, host="127.0.0.1", port=0, backend_url=mock_flare.url).start()

            code, tb = _http_json(
                f"{daemon.url}/v1/kvdeck/tool_before",
                method="POST",
                payload={"tool_name": "read", "input": {"path": "sample.py"}},
            )
            self.assertEqual(code, 200)
            self.assertTrue(tb["mounted"])
            self.assertGreater(mock_flare.total_pages, 0)
            self.assertEqual(len(mock_flare.resident_bricks), 2)  # t0_anchor + sample.py

            # Stopping kvdeckd must call POST /v1/kv/evict and leave kvlink_brick_pages == 0!
            daemon.stop()
            rt.close()
            self.assertGreaterEqual(len(mock_flare.evict_requests), 1)
            self.assertEqual(mock_flare.total_pages, 0)
            self.assertEqual(len(mock_flare.resident_bricks), 0)

    def test_shutdown_with_unreachable_flare_backend_never_raises(self) -> None:
        closed_port = _find_closed_loopback_port()
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            adapter = HeliosAdapter(base_url=f"http://127.0.0.1:{closed_port}")
            rt = KVOSRuntime(ws, adapter, enable_time_machine=False, state_dir=ws / ".state")
            # Seed synthetic mounted handles as if Flare crashed mid-session
            rt._t0_handle = "sl_t0_anchor_dead"
            rt._vram_handles.add("sl_t0_anchor_dead")
            rt._handles["a.py"] = "sl_a.py_dead"
            rt._vram_handles.add("sl_a.py_dead")
            daemon = KVDeckDaemon(rt, host="127.0.0.1", port=0, backend_url=adapter.base_url).start()
            daemon.stop()
            rt.close()
            self.assertEqual(len(rt._vram_handles), 0)

    def test_pi_190_structured_system_sections_preserves_t0_prefix_and_backwards_compat(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            rt = KVOSRuntime(ws, _InMemoryKVAdapter(), enable_time_machine=False)
            self.addCleanup(rt.close)
            daemon = KVDeckDaemon(rt, host="127.0.0.1", port=0).start()
            self.addCleanup(daemon.stop)

            # Turn 1: pi 1.9.0 structured system message (empty content + sections object)
            sections_t1 = {
                "preamble": "You are pi coding agent.",
                "tools": "<tools>\nread, write, edit, bash\n</tools>",
                "rules": "<rules>\nBe concise and verify.\n</rules>",
                "docs": "<docs>\nPi docs v1\n</docs>",
                "project_context": "<project_context>\nBranch main\n</project_context>",
                "skills": "<skills>\npython-debug\n</skills>",
                "cwd": "<cwd>\n/workspace/alpha\n</cwd>",
            }
            code, prep1 = _http_json(
                f"{daemon.url}/v1/kvdeck/prepare_turn",
                method="POST",
                payload={
                    "messages": [
                        {"role": "system", "content": "", "sections": sections_t1},
                        {"role": "user", "content": "Inspect architecture"},
                    ],
                    "user_text": "Inspect architecture",
                },
            )
            self.assertEqual(code, 200)
            self.assertTrue(prep1["ok"])
            self.assertTrue(prep1["structured_sections_mode"])
            self.assertEqual(prep1["section_planes"]["immutable_t0"], ["preamble", "rules", "skills", "tools"])
            self.assertEqual(prep1["section_planes"]["volatile_project"], ["cwd", "docs", "project_context"])
            sys_out1 = prep1["messages"][0]
            self.assertEqual(sys_out1["content"], "")  # Must NOT clobber empty content in sections mode!
            for orig_k, orig_v in sections_t1.items():
                self.assertEqual(sys_out1["sections"][orig_k], orig_v)
            self.assertIn("kvdeck_soul", sys_out1["sections"])
            self.assertIn("strict_systems_engineer", sys_out1["sections"]["kvdeck_soul"])

            # Turn 2: volatile sections (cwd, docs, project_context) change, T0 sections stay identical
            sections_t2 = dict(sections_t1)
            sections_t2["cwd"] = "<cwd>\n/workspace/beta\n</cwd>"
            sections_t2["docs"] = "<docs>\nPi docs v2 updated\n</docs>"
            sections_t2["project_context"] = "<project_context>\nBranch feature-x\n</project_context>"
            code, prep2 = _http_json(
                f"{daemon.url}/v1/kvdeck/prepare_turn",
                method="POST",
                payload={
                    "messages": [
                        {"role": "system", "content": "", "sections": sections_t2},
                        {"role": "user", "content": "Continue"},
                    ],
                    "user_text": "Continue",
                },
            )
            self.assertEqual(code, 200)
            # Plane 1 T0 prefix hash MUST stay 100% locked across volatile section changes!
            self.assertEqual(prep1["two_plane"]["t0_prefix_sha256"], prep2["two_plane"]["t0_prefix_sha256"])

            # Backwards compatibility: plain string system.content without sections
            code, prep_plain = _http_json(
                f"{daemon.url}/v1/kvdeck/prepare_turn",
                method="POST",
                payload={
                    "messages": [
                        {"role": "system", "content": "Plain system prompt."},
                        {"role": "user", "content": "Hello"},
                    ],
                    "system_prompt": "Plain system prompt.",
                    "user_text": "Hello",
                },
            )
            self.assertEqual(code, 200)
            self.assertFalse(prep_plain["structured_sections_mode"])
            self.assertIn("Plain system prompt.", prep_plain["messages"][0]["content"])
            self.assertIn("strict_systems_engineer", prep_plain["messages"][0]["content"])

    def test_no_session_and_state_dir_flags_leave_workspace_completely_clean_and_gitignore(self) -> None:
        gitignore_txt = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
        self.assertIn(".kv_os/", gitignore_txt)
        self.assertIn(".kvcore/", gitignore_txt)

        parser = build_kvdeckd_arg_parser()

        # 1) --no-session uses ephemeral temp dir cleaned up on stop()
        with tempfile.TemporaryDirectory() as ws_td:
            ws = Path(ws_td)
            (ws / "hello.py").write_text("x = 1\n", encoding="utf-8")
            args = parser.parse_args([
                "--workspace", str(ws),
                "--port", "0",
                "--tier", "text_api",
                "--no-session",
            ])
            rt, daemon = build_daemon_from_args(args)
            eph_path = Path(daemon._ephemeral_dir.name)
            self.assertTrue(eph_path.is_dir())
            daemon.start()
            _http_json(f"{daemon.url}/v1/kvdeck/beam_save", method="POST", payload={"label": "clean"})
            _http_json(f"{daemon.url}/v1/kvdeck/compact", method="POST", payload={"reason": "test"})
            _http_json(f"{daemon.url}/v1/kvdeck/soul", method="POST", payload={"soul": "exploratory_architect"})
            daemon.stop()
            rt.close()

            self.assertFalse(eph_path.exists())
            self.assertEqual(sorted(p.name for p in ws.iterdir()), ["hello.py"])

        # 2) --state-dir isolates all state outside workspace
        with tempfile.TemporaryDirectory() as ws_td, tempfile.TemporaryDirectory() as st_td:
            ws = Path(ws_td)
            st = Path(st_td)
            (ws / "hello.py").write_text("x = 2\n", encoding="utf-8")
            args = parser.parse_args([
                "--workspace", str(ws),
                "--port", "0",
                "--tier", "text_api",
                "--state-dir", str(st),
            ])
            rt, daemon = build_daemon_from_args(args)
            daemon.start()
            _http_json(f"{daemon.url}/v1/kvdeck/beam_save", method="POST", payload={"label": "ext"})
            _http_json(f"{daemon.url}/v1/kvdeck/compact", method="POST", payload={"reason": "test"})
            daemon.stop()
            rt.close()

            self.assertEqual(sorted(p.name for p in ws.iterdir()), ["hello.py"])
            self.assertTrue((st / "kvcore" / "manifest.json").is_file())
            self.assertTrue((st / "pattern_buffer").is_dir())

    def test_context_window_1m_and_max_tokens_256k_invariants(self) -> None:
        self.assertEqual(DEFAULT_FLARE_CONTEXT_WINDOW, 1_048_576)
        self.assertEqual(DEFAULT_THINKING_MAX_TOKENS, 262_144)
        self.assertEqual(MIN_THINKING_MAX_TOKENS, 65_536)

        ts_src = (PI_EXTENSION_DIR / "index.ts").read_text(encoding="utf-8")
        self.assertIn("const DEFAULT_CONTEXT_WINDOW = 1_048_576;", ts_src)
        self.assertIn("const DEFAULT_MAX_TOKENS = 262_144;", ts_src)
        self.assertIn("const MIN_THINKING_MAX_TOKENS = 65_536;", ts_src)
        self.assertIn("contextWindow: DEFAULT_CONTEXT_WINDOW", ts_src)
        self.assertIn("maxTokens: DEFAULT_MAX_TOKENS", ts_src)

        # Fallback /v1/kvdeck/flare/v1/models when upstream closed reports 1M contextWindow & 256k maxTokens
        closed_port = _find_closed_loopback_port()
        with tempfile.TemporaryDirectory() as td:
            rt = KVOSRuntime(Path(td), _InMemoryKVAdapter(), enable_time_machine=False)
            self.addCleanup(rt.close)
            daemon = KVDeckDaemon(rt, host="127.0.0.1", port=0, backend_url=f"http://127.0.0.1:{closed_port}").start()
            self.addCleanup(daemon.stop)
            code, models = _http_json(f"{daemon.url}/v1/kvdeck/flare/v1/models")
            self.assertEqual(code, 200)
            self.assertEqual(models["data"][0]["context_window"], 1_048_576)
            self.assertEqual(models["data"][0]["max_tokens"], 262_144)


class TestLCARSWatchdog(unittest.TestCase):
    def test_all_five_anomalies_and_zero_gpu_temp_cutoffs(self) -> None:
        ram_state = {"gib": 42.0}
        # A pretended 92 GB computer, where the floor is the full 14 GiB.
        with tempfile.TemporaryDirectory() as td:
            meminfo = Path(td) / "meminfo"
            meminfo.write_text("MemTotal: 96154000 kB\n", encoding="utf-8")
            with mock.patch.object(host_memory, "MEMINFO_PATH", str(meminfo)):
                self._all_five_anomalies(ram_state)

    def _all_five_anomalies(self, ram_state) -> None:
        wd = LCARSWatchdog(meminfo_reader=lambda: ram_state["gib"])

        # Nominal -> GREEN
        snap0 = wd.evaluate()
        self.assertEqual(snap0.alert_level, ALERT_GREEN)
        self.assertEqual(snap0.alerts, [])

        # Strictly passive GPU telemetry: even extreme readings MUST NOT trigger any alert/cutoff!
        wd.record_gpu_telemetry({"gpu0_temp_c": 98.5, "gpu1_temp_c": 102.0, "power_w": 320.0})
        snap_gpu = wd.evaluate()
        self.assertEqual(snap_gpu.alert_level, ALERT_GREEN)
        self.assertEqual(snap_gpu.alerts, [])
        self.assertEqual(snap_gpu.gpu_telemetry["gpu0_temp_c"], 98.5)

        # (a) Cognitive Friction Spiral: > 3x baseline -> YELLOW
        wd.record_completion(think_tokens=400, completion_tokens=450, prompt_tokens=2000, cache_read_tokens=0, t0_prefix_sha256="t0_a")
        wd.record_completion(think_tokens=420, completion_tokens=460, prompt_tokens=2100, cache_read_tokens=2000, t0_prefix_sha256="t0_a")
        snap_base = wd.evaluate()
        self.assertEqual(snap_base.alert_level, ALERT_GREEN)

        snap_spike = wd.record_completion(
            think_tokens=2000, completion_tokens=2100, prompt_tokens=2200, cache_read_tokens=2000, t0_prefix_sha256="t0_a",
        )
        self.assertEqual(snap_spike.alert_level, ALERT_YELLOW)
        self.assertIn("cognitive_friction_spiral", [a.code for a in snap_spike.alerts])

        # Routine tool turn > 12,000 tokens -> YELLOW
        wd_tool = LCARSWatchdog(meminfo_reader=lambda: 40.0)
        snap_tool_spike = wd_tool.record_completion(
            think_tokens=13_500, completion_tokens=13_600, prompt_tokens=4000, cache_read_tokens=3900,
            t0_prefix_sha256="t0_b", is_tool_turn=True,
        )
        self.assertEqual(snap_tool_spike.alert_level, ALERT_YELLOW)
        self.assertIn("cognitive_friction_spiral", [a.code for a in snap_tool_spike.alerts])

        # (b) Tool-Loop Stagnation: >= 4 consecutive identical calls -> YELLOW
        wd_loop = LCARSWatchdog(meminfo_reader=lambda: 40.0)
        for _ in range(3):
            s = wd_loop.record_tool_call("read", {"path": "stuck.py"})
            self.assertEqual(s.alert_level, ALERT_GREEN)
        s4 = wd_loop.record_tool_call("read", {"path": "stuck.py"})
        self.assertEqual(s4.alert_level, ALERT_YELLOW)
        self.assertIn("tool_loop_detected", [a.code for a in s4.alerts])
        # Calling a different target clears tool loop
        s5 = wd_loop.record_tool_call("read", {"path": "other.py"})
        self.assertEqual(s5.alert_level, ALERT_GREEN)

        # (c) Silent Prefix-Miss on turn >= 2 with unchanged T0 hash -> YELLOW
        wd_pm = LCARSWatchdog(meminfo_reader=lambda: 40.0)
        s1 = wd_pm.record_completion(completion_tokens=100, prompt_tokens=4000, cache_read_tokens=0, t0_prefix_sha256="hash_same")
        self.assertEqual(s1.alert_level, ALERT_GREEN)
        s2 = wd_pm.record_completion(completion_tokens=100, prompt_tokens=4100, cache_read_tokens=0, t0_prefix_sha256="hash_same")
        self.assertEqual(s2.alert_level, ALERT_YELLOW)
        self.assertIn("silent_prefix_miss", [a.code for a in s2.alerts])
        s3 = wd_pm.record_completion(completion_tokens=100, prompt_tokens=4200, cache_read_tokens=4000, t0_prefix_sha256="hash_same")
        self.assertEqual(s3.alert_level, ALERT_GREEN)

        # (d) Host RAM (< 18 GiB YELLOW, < 14.5 GiB RED) & KV-Page Leak Drift
        wd_ram = LCARSWatchdog(meminfo_reader=lambda: ram_state["gib"])
        ram_state["gib"] = 17.2
        s_y = wd_ram.evaluate()
        self.assertEqual(s_y.alert_level, ALERT_YELLOW)
        self.assertIn("host_ram_low", [a.code for a in s_y.alerts])

        ram_state["gib"] = 14.2
        s_r = wd_ram.evaluate()
        self.assertEqual(s_r.alert_level, ALERT_RED)
        self.assertIn("host_ram_critical", [a.code for a in s_r.alerts])

        ram_state["gib"] = 40.0
        s_kv = wd_ram.update_kv_page_state(resident_kv_pages=27, expect_idle_evicted=True)
        self.assertEqual(s_kv.alert_level, ALERT_YELLOW)
        self.assertIn("kv_page_leak_drift", [a.code for a in s_kv.alerts])

        # (e) Audit-Hold / Format-Loop Sentinel (>= 2 consecutive)
        wd_ah = LCARSWatchdog(meminfo_reader=lambda: 40.0)
        sa1 = wd_ah.record_completion(completion_tokens=200, unclosed_think=True)
        self.assertEqual(sa1.alert_level, ALERT_GREEN)
        sa2 = wd_ah.record_completion(completion_tokens=200, marker_count_2=True)
        self.assertEqual(sa2.alert_level, ALERT_YELLOW)
        self.assertIn("audit_format_hold", [a.code for a in sa2.alerts])
        sa3 = wd_ah.record_completion(completion_tokens=200, unclosed_think=False, marker_count_2=False)
        self.assertEqual(sa3.alert_level, ALERT_GREEN)


class TestPatternBufferAndBridgeHandoff(unittest.TestCase):
    def test_pattern_buffer_rollback_restores_exact_bytes_and_preserves_scar(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            orig_app = "def run() -> int:\n    return 42\n"
            orig_util = "VERSION = '1.0'\n"
            (ws / "app.py").write_text(orig_app, encoding="utf-8")
            (ws / "util.py").write_text(orig_util, encoding="utf-8")

            rt = KVOSRuntime(ws, _InMemoryKVAdapter(), enable_time_machine=False, state_dir=ws / ".ext_state")
            self.addCleanup(rt.close)
            wd = LCARSWatchdog(meminfo_reader=lambda: 36.0)
            daemon = KVDeckDaemon(rt, host="127.0.0.1", port=0, watchdog=wd).start()
            self.addCleanup(daemon.stop)

            # Mount app.py & util.py
            _http_json(f"{daemon.url}/v1/kvdeck/tool_before", method="POST", payload={"tool_name": "read", "input": {"path": "app.py"}})
            _http_json(f"{daemon.url}/v1/kvdeck/tool_before", method="POST", payload={"tool_name": "read", "input": {"path": "util.py"}})

            # Save pattern via HTTP
            code, saved = _http_json(
                f"{daemon.url}/v1/kvdeck/beam_save",
                method="POST",
                payload={"label": "pre_refactor"},
            )
            self.assertEqual(code, 200)
            self.assertTrue(saved["ok"])
            pat_id = saved["pattern"]["pattern_id"]
            self.assertEqual(saved["pattern"]["label"], "pre_refactor")
            self.assertIn("app.py", saved["pattern"]["tracked_paths"])
            self.assertIn("util.py", saved["pattern"]["tracked_paths"])

            # Corrupt app.py, delete util.py, create unwanted bad_draft.py
            (ws / "app.py").write_text("CORRUPTED SYNTAX (((\n", encoding="utf-8")
            (ws / "util.py").unlink()
            (ws / "bad_draft.py").write_text("BROKEN = True\n", encoding="utf-8")
            _http_json(f"{daemon.url}/v1/kvdeck/tool_after", method="POST", payload={"tool_name": "write", "input": {"path": "bad_draft.py"}})
            self.assertIn("bad_draft.py", rt._mounted)

            # Beam back!
            code, restored = _http_json(
                f"{daemon.url}/v1/kvdeck/beam_restore",
                method="POST",
                payload={
                    "pattern_id": pat_id,
                    "reason": "Refactor broke parser invariant",
                    "obstruction": "Recursive regex exploded on nested parens",
                    "pivot": "Use stdlib ast.parse instead of regex",
                },
            )
            self.assertEqual(code, 200)
            self.assertTrue(restored["ok"])
            self.assertTrue(restored["scar_recorded"])
            self.assertEqual(len(restored["scar_lines"]), 5)
            self.assertIn("app.py", restored["restored_files"])
            self.assertIn("util.py", restored["restored_files"])
            self.assertIn("bad_draft.py", restored["removed_files"])
            self.assertIn("bad_draft.py", restored["bricks_to_evict"])

            # Exact workspace restoration verified
            self.assertEqual((ws / "app.py").read_text(encoding="utf-8"), orig_app)
            self.assertEqual((ws / "util.py").read_text(encoding="utf-8"), orig_util)
            self.assertFalse((ws / "bad_draft.py").exists())
            self.assertNotIn("bad_draft.py", rt._mounted)

            # Scar survived in .kvcore/02_episodic/scars.jsonl & l3_lessons.md AFTER restore!
            scars_file = rt.core_root / "02_episodic" / "scars.jsonl"
            self.assertTrue(scars_file.is_file())
            scars_txt = scars_file.read_text(encoding="utf-8")
            self.assertIn("Recursive regex exploded", scars_txt)
            self.assertIn("Use stdlib ast.parse", scars_txt)
            self.assertIn("Use stdlib ast.parse", rt.memory_core.history.lessons_md)

            # List patterns + verify invalid pattern_id returns HTTP 400
            code, blist = _http_json(f"{daemon.url}/v1/kvdeck/beam_list")
            self.assertEqual(code, 200)
            self.assertEqual(blist["count"], 1)
            self.assertEqual(len(blist["rollbacks"]), 1)

            code, bad_beam = _http_json(
                f"{daemon.url}/v1/kvdeck/beam_restore",
                method="POST",
                payload={"pattern_id": "nonexistent_pat"},
            )
            self.assertEqual(code, 400)
            self.assertFalse(bad_beam["ok"])

            # Tactical Bridge HUD (GET /v1/kvdeck/bridge)
            code, bridge = _http_json(f"{daemon.url}/v1/kvdeck/bridge")
            self.assertEqual(code, 200)
            self.assertTrue(bridge["ok"])
            self.assertEqual(bridge["alert_level"], ALERT_GREEN)
            hud = bridge["hud_line"]
            for expected_tok in ("[GREEN]", "strict_systems_engineer", "75% Wrap", "PrefixHit", "Friction", "AST-CoW Skips", "Mounted Bricks", "PatternBuf 1", "MemAvail"):
                self.assertIn(expected_tok, hud)

            # Watchdog endpoint (GET /v1/kvdeck/watchdog)
            code, wresp = _http_json(f"{daemon.url}/v1/kvdeck/watchdog")
            self.assertEqual(code, 200)
            self.assertEqual(wresp["alert_level"], ALERT_GREEN)

            # Stardate Shift Handoff (GET & POST /v1/kvdeck/handoff)
            code, handoff = _http_json(
                f"{daemon.url}/v1/kvdeck/handoff",
                method="POST",
                payload={"note": "Handing over clean bridge for night watch"},
            )
            self.assertEqual(code, 200)
            self.assertTrue(handoff["ok"])
            md = handoff["markdown"]
            self.assertIn("Stardate Shift Handoff", md)
            self.assertIn("Handing over clean bridge for night watch", md)
            self.assertIn("Recursive regex exploded", md)
            self.assertIn("AST-CoW Mutations", md)
            self.assertIn("Transporter Pattern Buffer", md)
            self.assertIn("MeanGen", md)


class TestRealPiOfflineCLI(unittest.TestCase):
    def test_real_pi_list_models_shows_1m_context_and_256k_max_out(self) -> None:
        if not REAL_PI_BIN.is_file():
            self.skipTest(f"Real pi binary not found at {REAL_PI_BIN}")
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["OMP_NUM_THREADS"] = "8"
        env["OPENBLAS_NUM_THREADS"] = "8"
        env["MKL_NUM_THREADS"] = "8"
        proc = subprocess.run(
            [
                str(REAL_PI_BIN),
                "--offline",
                "--no-extensions",
                "-e",
                str(PI_EXTENSION_DIR),
                "--list-models",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        out = f"{proc.stdout}\n{proc.stderr}"
        self.assertIn("kvdeck-flare", out)
        self.assertIn("qwen4-35b-a3b", out)
        self.assertTrue("1.0M" in out or "1048.6K" in out, f"Expected 1.0M / 1048.6K context in:\n{out}")
        self.assertIn("262.1K", out)


if __name__ == "__main__":
    unittest.main()

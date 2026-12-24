"""Sprint 1: The `pi` Killer (`v0.8`) CPU + Loopback HTTP Verification Suite.

Covers all 4 Sprint 1 deliverables strictly on CPU (zero GPU touch, zero internet):
  1. Universal `--backend auto` Discovery + Tier-0 Universal Mode + 1-Command `kvdeck pi` /
     `kvdeck chat` / `kvdeck canary` CLI launchers (`--dry-run` zero-hang).
  2. Sensor #1 — 3-Second Anti-Sandbagging Boot Canary (`GET/POST /v1/kvdeck/canary`).
  3. Live Two-Stage `<think>` Loop Rescue (Table 187 `< 5 ms` CPU Zero-H1 Gate: 100% TP on
     degenerate spirals, 0% FP on productive reasoning horseshoes -> Sidecar Rescue JSON +
     deterministic local fallback + live `kvdeckd` SSE stream inspection).
  4. Blind Clean-Room `/check` Config & Diff Red-Teamer (Table 202 + Ritual #4 `<think>`
     stripping, spec-sandwiching, strict JSON schema, durable `0700` audit capture,
     `POST /v1/kvdeck/check`, and `pi_extension/index.ts` command/widget verification).
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
import shutil
from pathlib import Path
import socket
import stat
import subprocess
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from typing import Any, Callable, Optional

from kvlink.os_core import (
    BACKEND_KIND_FLARE_KVB,
    BACKEND_KIND_LLAMA_CPP,
    BACKEND_KIND_OLLAMA,
    BACKEND_KIND_OPENAI_COMPAT,
    BACKEND_KIND_SGLANG_IGOR,
    BACKEND_KIND_UNREACHABLE,
    BACKEND_KIND_VLLM,
    DEFAULT_BUILTIN_TOOL_SCHEMAS,
    KVDeckDaemon,
    KVOSRuntime,
    build_blind_red_team_prompt,
    build_daemon_from_args,
    build_kvdeckd_arg_parser,
    compute_effective_max_tokens,
    discover_backend,
    discover_sidecar,
    evaluate_think_loop_gate,
    is_loopback_or_private_lan,
    parse_red_team_json,
    plan_think_loop_rescue,
    probe_backend,
    run_blind_red_team_check,
    run_boot_canary,
    validate_tool_schemas,
)
from kvlink.os_core.cli import main as os_cli_main
from kvlink.studio.adapters import (
    DEFAULT_THINKING_MAX_TOKENS,
    MIN_THINKING_MAX_TOKENS,
    BackendTier,
    OpenAIFallbackAdapter,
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


class _MockBackendServer:
    """Configurable loopback HTTP server mocking Flare / Igor / vLLM / llama.cpp / Ollama / OpenAI-compat."""

    def __init__(
        self,
        *,
        get_routes: Optional[dict[str, tuple[int, Any, dict[str, str]]]] = None,
        post_handler: Optional[Callable[[str, dict[str, Any]], tuple[int, str, bytes]]] = None,
    ) -> None:
        self.get_routes = get_routes or {}
        self.post_handler = post_handler
        self.received_posts: list[tuple[str, dict[str, Any]]] = []
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def port(self) -> int:
        assert self._server is not None
        return int(self._server.server_address[1])

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> "_MockBackendServer":
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0].rstrip("/") or "/"
                route = parent.get_routes.get(path)
                if route is None:
                    raw = b'{"error":"not_found"}'
                    self.send_response(404)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                code, body, extra_hdrs = route
                raw = (json.dumps(body) if isinstance(body, (dict, list)) else str(body)).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                for hk, hv in extra_hdrs.items():
                    self.send_header(hk, hv)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0].rstrip("/") or "/"
                cl = int(self.headers.get("Content-Length") or "0")
                raw_in = self.rfile.read(cl) if cl > 0 else b"{}"
                payload = json.loads(raw_in.decode("utf-8"))
                parent.received_posts.append((path, payload))
                if parent.post_handler is not None:
                    code, ctype, raw_out = parent.post_handler(path, payload)
                else:
                    code = 200
                    ctype = "application/json"
                    raw_out = json.dumps({
                        "id": "chatcmpl-mock",
                        "object": "chat.completion",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 12, "completion_tokens": 4},
                    }).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(raw_out)))
                self.end_headers()
                self.wfile.write(raw_out)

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


class TestSprint1BackendDiscoveryAndTier0(unittest.TestCase):
    """Deliverable 1: Universal `--backend auto` Discovery + Tier-0 Universal Mode + CLI launchers."""

    def test_probe_all_six_backend_kinds(self) -> None:
        cases = [
            (
                BACKEND_KIND_FLARE_KVB,
                "kv_native",
                True,
                {
                    "/v1/models": (200, {"data": [{"id": "qwen4-35b-a3b", "owned_by": "flare"}]}, {}),
                    "/v1/kv/status": (200, {"kv_native": True, "supports_lightning_5m": True, "resident_kv_pages": 0}, {}),
                },
            ),
            (
                BACKEND_KIND_SGLANG_IGOR,
                "text_api",
                False,
                {
                    "/v1/models": (200, {"data": [{"id": "qwen4-igor", "owned_by": "sglang"}]}, {}),
                    "/get_model_info": (200, {"model_path": "/weights/qwen4", "is_generation": True}, {}),
                },
            ),
            (
                BACKEND_KIND_VLLM,
                "text_api",
                False,
                {
                    "/v1/models": (200, {"data": [{"id": "qwen4-vllm", "owned_by": "vllm"}]}, {}),
                    "/version": (200, {"version": "0.8.5"}, {}),
                },
            ),
            (
                BACKEND_KIND_LLAMA_CPP,
                "text_api",
                False,
                {
                    "/v1/models": (200, {"data": [{"id": "qwen4-gguf", "owned_by": "llamacpp"}]}, {"Server": "llama.cpp"}),
                    "/props": (200, {"default_generation_settings": {}, "total_slots": 4}, {}),
                },
            ),
            (
                BACKEND_KIND_OLLAMA,
                "text_api",
                False,
                {
                    "/v1/models": (200, {"data": [{"id": "qwen4:latest", "owned_by": "library"}]}, {}),
                    "/api/version": (200, {"version": "0.6.2"}, {}),
                },
            ),
            (
                BACKEND_KIND_OPENAI_COMPAT,
                "text_api",
                False,
                {
                    "/v1/models": (200, {"data": [{"id": "generic-model", "owned_by": "custom"}]}, {}),
                },
            ),
        ]

        for expected_kind, expected_tier, expected_kvb, routes in cases:
            srv = _MockBackendServer(get_routes=routes).start()
            try:
                disc = probe_backend(srv.url, timeout_s=1.5)
                self.assertTrue(disc.reachable, f"Expected {expected_kind} reachable")
                self.assertEqual(disc.kind, expected_kind)
                self.assertEqual(disc.tier, expected_tier)
                self.assertEqual(disc.has_kvb, expected_kvb)
                self.assertEqual(disc.universal_tier0, not expected_kvb)
                self.assertTrue(len(disc.models) >= 1)
            finally:
                srv.stop()

    def test_auto_discovery_priority_env_and_unreachable_fallback(self) -> None:
        closed_port = _find_closed_loopback_port()
        plain_srv = _MockBackendServer(
            get_routes={"/v1/models": (200, {"data": [{"id": "tier0-gpt"}]}, {})}
        ).start()
        try:
            # 1) Port priority scan skips closed port and finds plain OpenAI-compat server
            disc = discover_backend(
                "auto",
                env={},
                timeout_s=1.5,
                probe_ports=(
                    (closed_port, "ClosedFlare", BACKEND_KIND_FLARE_KVB),
                    (plain_srv.port, "PlainOpenAI", BACKEND_KIND_OPENAI_COMPAT),
                ),
            )
            self.assertTrue(disc.reachable)
            self.assertEqual(disc.url, plain_srv.url)
            self.assertEqual(disc.kind, BACKEND_KIND_OPENAI_COMPAT)
            self.assertTrue(disc.universal_tier0)
            self.assertEqual(disc.source, "auto_probe")

            # 2) KVDECK_BACKEND_URL env var takes precedence over port scan
            disc_env = discover_backend(
                "auto",
                env={"KVDECK_BACKEND_URL": plain_srv.url},
                timeout_s=1.5,
                probe_ports=((closed_port, "Closed", BACKEND_KIND_FLARE_KVB),),
            )
            self.assertTrue(disc_env.reachable)
            self.assertEqual(disc_env.source, "env")
            self.assertEqual(disc_env.url, plain_srv.url)

            # 3) Sidecar env discovery
            sc = discover_sidecar(None, env={"KVDECK_SIDECAR_URL": plain_srv.url}, timeout_s=1.0)
            self.assertIsNotNone(sc)
            assert sc is not None
            self.assertTrue(sc.reachable)
            self.assertEqual(sc.url, plain_srv.url)

            # 4) All ports closed -> graceful Tier-0 unreachable fallback
            disc_off = discover_backend(
                "auto",
                env={},
                timeout_s=0.6,
                probe_ports=((closed_port, "Closed", BACKEND_KIND_FLARE_KVB),),
            )
            self.assertFalse(disc_off.reachable)
            self.assertEqual(disc_off.kind, BACKEND_KIND_UNREACHABLE)
            self.assertEqual(disc_off.tier, "text_api")
            self.assertTrue(disc_off.universal_tier0)
        finally:
            plain_srv.stop()

    def test_kvdeckd_tier0_universal_mode_vs_flare_upgrade(self) -> None:
        plain_srv = _MockBackendServer(
            get_routes={"/v1/models": (200, {"data": [{"id": "generic-thinker"}]}, {})}
        ).start()
        flare_srv = _MockBackendServer(
            get_routes={
                "/v1/models": (200, {"data": [{"id": "qwen4-35b-a3b", "owned_by": "flare"}]}, {}),
                "/v1/kv/status": (200, {"kv_native": True, "supports_lightning_5m": True}, {}),
            }
        ).start()
        try:
            with tempfile.TemporaryDirectory() as ws_td:
                parser = build_kvdeckd_arg_parser()

                # Tier-0 Universal Mode on plain OpenAI-compat server
                args_t0 = parser.parse_args([
                    "--workspace", ws_td,
                    "--port", "0",
                    "--backend", plain_srv.url,
                    "--no-session",
                ])
                rt0, d0 = build_daemon_from_args(args_t0)
                d0.start()
                try:
                    st0 = d0.get_status()
                    self.assertEqual(st0["tier"], "text_api")
                    self.assertTrue(st0["universal_tier0"])
                    self.assertEqual(st0["backend_kind"], BACKEND_KIND_OPENAI_COMPAT)

                    # Proxied chat completion enforces 256k, strips thinking_token_budget, and omits Flare-only fields!
                    code, _ = _http_json(
                        f"{d0.url}/v1/kvdeck/flare/v1/chat/completions",
                        method="POST",
                        payload={
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 1024,
                            "thinking_token_budget": 512,
                        },
                    )
                    self.assertEqual(code, 200)
                    self.assertEqual(len(plain_srv.received_posts), 1)
                    _, sent_payload = plain_srv.received_posts[0]
                    self.assertEqual(sent_payload["max_tokens"], DEFAULT_THINKING_MAX_TOKENS)
                    self.assertNotIn("thinking_token_budget", sent_payload)
                    self.assertNotIn("kvlink_view_id", sent_payload)
                    self.assertNotIn("compose_mode", sent_payload)
                finally:
                    d0.stop()
                    rt0.close()

                # Flare is detected, but Pi's requests hold the text of its files and join nothing stored
                args_fl = parser.parse_args([
                    "--workspace", ws_td,
                    "--port", "0",
                    "--backend", flare_srv.url,
                    "--no-session",
                ])
                rt1, d1 = build_daemon_from_args(args_fl)
                d1.start()
                try:
                    st1 = d1.get_status()
                    self.assertEqual(st1["tier"], "text_api")
                    self.assertFalse(st1["universal_tier0"])
                    self.assertEqual(st1["backend_kind"], BACKEND_KIND_FLARE_KVB)

                    code1, _ = _http_json(
                        f"{d1.url}/v1/kvdeck/flare/v1/chat/completions",
                        method="POST",
                        payload={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2048},
                    )
                    self.assertEqual(code1, 200)
                    chat_posts = [p for path, p in flare_srv.received_posts if path == "/v1/chat/completions"]
                    self.assertEqual(len(chat_posts), 1)
                    flare_sent = chat_posts[0]
                    self.assertEqual(flare_sent["max_tokens"], DEFAULT_THINKING_MAX_TOKENS)
                    self.assertNotIn("kvlink_view_id", flare_sent)
                    self.assertNotIn("compose_mode", flare_sent)
                finally:
                    d1.stop()
                    rt1.close()
        finally:
            plain_srv.stop()
            flare_srv.stop()

    def test_cli_one_command_pi_chat_and_canary_dry_run(self) -> None:
        mock_srv = _MockBackendServer(
            get_routes={"/v1/models": (200, {"data": [{"id": "qwen4-tier0"}]}, {})}
        ).start()
        try:
            with tempfile.TemporaryDirectory() as ws_td:
                # 1) kvdeck canary --backend <url> --json
                out_c = io.StringIO()
                rc_c = os_cli_main(["canary", "--backend", mock_srv.url, "--json"], stdout=out_c)
                self.assertEqual(rc_c, 0)
                rep_c = json.loads(out_c.getvalue())
                self.assertTrue(rep_c["ok"])
                self.assertEqual(rep_c["backend_kind"], BACKEND_KIND_OPENAI_COMPAT)

                # 2) kvdeck pi --workspace ... --backend <url> --dry-run --json
                out_p = io.StringIO()
                rc_p = os_cli_main(
                    ["pi", "--workspace", ws_td, "--backend", mock_srv.url, "--port", str(_find_closed_loopback_port()), "--dry-run", "--json"],
                    stdout=out_p,
                )
                self.assertEqual(rc_p, 0)
                plan_p = json.loads(out_p.getvalue())
                self.assertTrue(plan_p["ok"])
                self.assertEqual(plan_p["mode"], "pi")
                self.assertTrue(plan_p["dry_run"])
                self.assertTrue(plan_p["canary"]["ok"])
                self.assertIn("-e", plan_p["pi_cmd"])

                # 3) kvdeck chat --workspace ... --backend <url> --dry-run --json
                out_ch = io.StringIO()
                rc_ch = os_cli_main(
                    ["chat", "--workspace", ws_td, "--backend", mock_srv.url, "--dry-run", "--json"],
                    stdout=out_ch,
                )
                self.assertEqual(rc_ch, 0)
                plan_ch = json.loads(out_ch.getvalue())
                self.assertTrue(plan_ch["ok"])
                self.assertEqual(plan_ch["mode"], "chat")
                self.assertEqual(plan_ch["backend"]["url"], mock_srv.url)

                # 4) kvdeck canary rejects < 65536 sandbag cap with non-zero exit
                out_bad = io.StringIO()
                rc_bad = os_cli_main(["canary", "--backend", mock_srv.url, "--max-tokens", "8192", "--json"], stdout=out_bad)
                self.assertEqual(rc_bad, 2)
                rep_bad = json.loads(out_bad.getvalue())
                self.assertFalse(rep_bad["ok"])
                self.assertIn("output_policy", rep_bad["failed_checks"])
        finally:
            mock_srv.stop()


class TestSprint1BootCanary(unittest.TestCase):
    """Deliverable 2: Sensor #1 — 3-Second Anti-Sandbagging Boot Canary."""

    def test_boot_canary_passes_clean_config_under_3s(self) -> None:
        srv = _MockBackendServer(
            get_routes={
                "/v1/models": (200, {"data": [{"id": "qwen4-35b-a3b", "owned_by": "flare"}]}, {}),
                "/v1/kv/status": (200, {"kv_native": True, "supports_lightning_5m": True}, {}),
            }
        ).start()
        try:
            rep = run_boot_canary(
                srv.url,
                max_tokens=DEFAULT_THINKING_MAX_TOKENS,
                tool_schemas=DEFAULT_BUILTIN_TOOL_SCHEMAS,
            )
            self.assertTrue(rep.ok)
            self.assertEqual(rep.status, "PASS")
            self.assertEqual(rep.backend_kind, BACKEND_KIND_FLARE_KVB)
            self.assertEqual(rep.backend_tier, "kv_native")
            self.assertLess(rep.elapsed_ms, 3000.0)
            self.assertIn("[CANARY PASS", rep.badge)
            self.assertEqual(rep.max_tokens, DEFAULT_THINKING_MAX_TOKENS)
        finally:
            srv.stop()

    def test_boot_canary_catches_sandbag_caps_and_thinking_budget(self) -> None:
        srv = _MockBackendServer(
            get_routes={"/v1/models": (200, {"data": [{"id": "qwen4"}]}, {})}
        ).start()
        try:
            for bad_cap in (2048, 4096, 8192, 16384, 32768, 65535):
                rep = run_boot_canary(srv.url, max_tokens=bad_cap)
                self.assertFalse(rep.ok, f"Expected cap {bad_cap} to FAIL canary")
                self.assertEqual(rep.status, "FAIL")
                self.assertIn("output_policy", [c.name for c in rep.failed_checks])

            # Nested thinking_token_budget in extra_body / request_config MUST FAIL
            rep_tb = run_boot_canary(
                srv.url,
                max_tokens=DEFAULT_THINKING_MAX_TOKENS,
                request_config={"extra_body": {"thinking_token_budget": 4096}},
            )
            self.assertFalse(rep_tb.ok)
            self.assertEqual(rep_tb.status, "FAIL")
            self.assertIn("output_policy", [c.name for c in rep_tb.failed_checks])
        finally:
            srv.stop()

    def test_boot_canary_catches_broken_tool_schemas_and_url_policy(self) -> None:
        # 1) Broken tool schemas
        self.assertEqual(validate_tool_schemas([]).status, "FAIL")
        self.assertEqual(
            validate_tool_schemas([{"type": "function", "function": {"name": "bad", "parameters": {}}}]).status,
            "FAIL",
        )
        self.assertEqual(
            validate_tool_schemas([
                {
                    "type": "function",
                    "function": {
                        "name": "missing_req",
                        "parameters": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                            "required": ["nonexistent_key"],
                        },
                    },
                }
            ]).status,
            "FAIL",
        )
        self.assertEqual(
            validate_tool_schemas([
                {
                    "type": "function",
                    "function": {
                        "name": "nan_prop",
                        "parameters": {
                            "type": "object",
                            "properties": {"x": {"type": "number", "default": float("nan")}},
                        },
                    },
                }
            ]).status,
            "FAIL",
        )

        # 2) Loopback / private LAN URL policy
        self.assertTrue(is_loopback_or_private_lan("http://127.0.0.1:18091"))
        self.assertTrue(is_loopback_or_private_lan("http://localhost:8000"))
        self.assertTrue(is_loopback_or_private_lan("http://192.168.1.20:18820"))
        self.assertFalse(is_loopback_or_private_lan("https://api.example.com"))

        rep_remote = run_boot_canary("https://api.example.com", require_reachable=False)
        self.assertFalse(rep_remote.ok)
        self.assertIn("backend_url_policy", [c.name for c in rep_remote.failed_checks])

    def test_boot_canary_and_clients_dynamic_128k_context_fit_clamp(self) -> None:
        """Dynamic max_model_len=131072 clamp: PASS at 128048 (>= 65536), still rejects 4096 & thinking_token_budget."""
        igor_mock = _MockBackendServer(
            get_routes={
                "/v1/models": (
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
                                "owned_by": "sglang",
                                "max_model_len": 131_072,
                            }
                        ],
                    },
                    {},
                ),
            },
            post_handler=lambda _path, payload: (
                (
                    400,
                    "application/json",
                    json.dumps({"error": "exceeds 131072 context"}).encode("utf-8"),
                )
                if int(payload["max_tokens"]) > 130_500
                else (
                    200,
                    "application/json",
                    json.dumps({
                        "choices": [{
                            "message": {
                                "role": "assistant",
                                "content": json.dumps({
                                    "verdict": "PASS",
                                    "findings": [],
                                    "status": "RESCUE",
                                    "loop_pattern": "loop",
                                    "pivot_hint": "Try a concrete unit test.",
                                    "next_concrete_step": "Run pytest on the target module.",
                                }),
                            }
                        }]
                    }).encode("utf-8"),
                )
            ),
        ).start()
        try:
            # 1) Pure formula check: min(262144, 131072 - 2000 - 1024) = 128048
            self.assertEqual(
                compute_effective_max_tokens(262_144, max_model_len=131_072, prompt_est_tokens=2000),
                128_048,
            )

            # 2) BootCanary on 131072 server with prompt_est=2000 -> PASS with effective_max_tokens=128048
            rep = run_boot_canary(igor_mock.url, max_tokens=DEFAULT_THINKING_MAX_TOKENS, prompt_est_tokens=2000)
            self.assertTrue(rep.ok)
            self.assertEqual(rep.status, "PASS")
            self.assertEqual(rep.requested_default, DEFAULT_THINKING_MAX_TOKENS)
            self.assertEqual(rep.max_model_len, 131_072)
            self.assertEqual(rep.effective_max_tokens, 128_048)
            self.assertGreaterEqual(rep.effective_max_tokens or 0, MIN_THINKING_MAX_TOKENS)
            rep_d = rep.to_dict()
            self.assertEqual(rep_d["requested_default"], 262_144)
            self.assertEqual(rep_d["max_model_len"], 131_072)
            self.assertEqual(rep_d["effective_max_tokens"], 128_048)

            # 3) Same 131072 server STILL rejects artificial 4096 cap & thinking_token_budget
            rep_4096 = run_boot_canary(igor_mock.url, max_tokens=4096, prompt_est_tokens=2000)
            self.assertFalse(rep_4096.ok)
            self.assertEqual(rep_4096.status, "FAIL")
            self.assertIn("output_policy", [c.name for c in rep_4096.failed_checks])

            rep_budget = run_boot_canary(
                igor_mock.url,
                max_tokens=DEFAULT_THINKING_MAX_TOKENS,
                request_config={"thinking_token_budget": 2048},
                prompt_est_tokens=2000,
            )
            self.assertFalse(rep_budget.ok)
            self.assertEqual(rep_budget.status, "FAIL")

            # 4) RedTeamer & ThinkLoopGuard proactively clamp on FIRST request (zero HTTP 400 round-trip!)
            rt_rep = run_blind_red_team_check(
                spec="Valid config",
                diff_or_config="host = '127.0.0.1'\nmax_tokens = 262144\n",
                sidecar_url=igor_mock.url,
            )
            self.assertTrue(rt_rep.ok)
            self.assertEqual(rt_rep.verdict, "PASS")
            self.assertEqual(len(igor_mock.received_posts), 1)
            sent_mt = igor_mock.received_posts[0][1]["max_tokens"]
            self.assertGreaterEqual(sent_mt, MIN_THINKING_MAX_TOKENS)
            self.assertLessEqual(sent_mt, 131_072 - 1024)

            spiral = "Wait, let me verify the same loop condition over and over again carefully. " * 12
            gate = evaluate_think_loop_gate(spiral)
            rescue = plan_think_loop_rescue(spiral, gate, sidecar_url=igor_mock.url)
            self.assertEqual(rescue.source, "sidecar")
            self.assertEqual(len(igor_mock.received_posts), 2)
            rescue_mt = igor_mock.received_posts[1][1]["max_tokens"]
            self.assertGreaterEqual(rescue_mt, MIN_THINKING_MAX_TOKENS)
            self.assertLessEqual(rescue_mt, 131_072 - 1024)

            # 5) kvdeckd proxy also dynamically clamps to 131072 - prompt_est - 1024 on first request
            with tempfile.TemporaryDirectory() as ws_td:
                parser = build_kvdeckd_arg_parser()
                args = parser.parse_args(["--workspace", ws_td, "--port", "0", "--backend", igor_mock.url, "--no-session"])
                rt, d = build_daemon_from_args(args)
                d.start()
                try:
                    self.assertEqual(d.get_status()["backend_max_model_len"], 131_072)
                    code, _ = _http_json(
                        f"{d.url}/v1/kvdeck/flare/v1/chat/completions",
                        method="POST",
                        payload={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4096},
                    )
                    self.assertEqual(code, 200)
                    proxy_mt = igor_mock.received_posts[-1][1]["max_tokens"]
                    self.assertGreaterEqual(proxy_mt, MIN_THINKING_MAX_TOKENS)
                    self.assertLessEqual(proxy_mt, 131_072 - 1024)
                finally:
                    d.stop()
                    rt.close()
        finally:
            igor_mock.stop()


class TestSprint1ThinkLoopGuard(unittest.TestCase):
    """Deliverable 3: Table 187 `< 5 ms` CPU Zero-H1 Gate + Stage-2 Rescue Planner."""

    def test_table187_100pct_tp_on_spirals_and_0pct_fp_on_horseshoes_under_5ms(self) -> None:
        degenerate_spirals = [
            # 1) Exact verbatim self-doubt spiral
            "Wait, let me double check the index offset in compute_bounds carefully before editing. " * 12,
            # 2) A/B oscillating loop
            (
                "Maybe option A is right because the cache key hashes the normalized path before lookup. "
                "Wait no, option B might be right because the cache key hashes the raw bytes after read. "
            ) * 8,
            # 3) 3-step planning loop repeating identically
            (
                "Step 1: open kvdeckd.py and check handle_prepare_turn for prefix drift. "
                "Step 2: verify the sha256 hash matches the previous turn t0 anchor. "
                "Step 3: re-check if we missed an import in kvdeckd.py before continuing. "
            ) * 6,
            # 4) Repeated math re-derivation spiral
            (
                "Let n = 64 and k = 8, so the stride is 64 / 8 = 8, wait is 64 / 8 really 8? "
                "Let me recompute 8 * 8 = 64 so the stride must be 8, wait let me verify again. "
            ) * 7,
            # 5) Long phrase cycle
            (
                "Actually before writing the patch I should verify whether the lock is reentrant and "
                "whether any other thread could mutate the session table during the checkpoint flush. "
            ) * 7,
        ]

        productive_horseshoes = [
            # 1) Classic coding horseshoe: hypothesis -> inspect -> dead-end -> revise -> verify -> conclude
            (
                "First hypothesis: the timeout comes from urllib socket reuse in backend_discovery.py. "
                "Let me inspect _http_get_probe lines 140-185: each call creates a fresh HTTPConnection and closes it in finally. "
                "So socket leak is ruled out. Looking back at the traceback, the stall actually happened during port scanning "
                "when timeout_s was passed unchanged to five sequential ports. Revisiting my first hypothesis about urllib: "
                "the per-probe budget needs to divide remaining deadline across remaining ports. "
                "Checking edge cases: what if deadline is already exceeded? Guard with rem <= 0.05 break. "
                "What if a custom port list has 1 entry? max(1, len(probe_ports)) prevents division by zero. "
                "Conclusion: cap per_probe to min(0.5, timeout_s / n_ports) and enforce shared monotonic deadline."
            ),
            # 2) Architecture design trade-off horseshoe
            (
                "We need a pure stdlib loop detector that runs in under 5 milliseconds without torch or numpy. "
                "Option 1 would use persistent homology H1 cycles on token embeddings, which requires dense pairwise matrices "
                "and violates both our zero-H1 Table 187 finding and latency budget. "
                "Option 2 uses three cheap lexical signals: repeated 8-gram ratio rep8, bounded inverted-index recurrence "
                "diagonal length rec_diag_max, and sparse TF-bigram window cosine drift centroid_drift. "
                "Wait, could a productive trace revisit a variable name like max_tokens across sections? "
                "Yes, isolated 4-grams may match, giving rec_diag_max around 2 to 5, while centroid_drift stays above 0.35 "
                "because surrounding reasoning moves from problem diagnosis to implementation to test assertions. "
                "Therefore combining rep8 with rec_diag_max and centroid_drift separates degenerate cycles cleanly."
            ),
            # 3) Debugging SQLite + WAL concurrency trace
            (
                "Examining test failure in StudioTimeMachineDB: sqlite3.OperationalError database is locked on Windows CI. "
                "Check journal_mode pragma: PRAGMA journal_mode=WAL is set during init, busy_timeout is 5000ms. "
                "Inspecting connection lifecycle in close(): connection is closed cleanly, however a background thread "
                "in daemon stop() might still hold a read cursor if shutdown does not join the worker thread first. "
                "Let's trace daemon.stop(): srv.shutdown() returns after active handler threads exit, then thread.join(2.0). "
                "Wait, if ephemeral_dir.cleanup() runs before runtime.close(), the open WAL file handle blocks unlink on Windows. "
                "Reordering close() strictly before TemporaryDirectory.cleanup() eliminates the handle contention cleanly."
            ),
            # 4) Protocol & schema validation walkthrough
            (
                "Auditing OpenAI tool JSON schemas for BootCanary: read takes path, mount_to_kv, start_line, end_line. "
                "write takes path, content, sync_kv. edit takes path, old_text, new_text, sync_kv. bash takes command, timeout. "
                "Each schema must declare type='object', a non-empty properties dictionary, and every required field must exist "
                "inside properties. Edge case: Python json.dumps permits NaN by default unless allow_nan=False is passed! "
                "Setting allow_nan=False catches non-standard JSON floats immediately before sending to vLLM or SGLang."
            ),
            # 5) Security & clean-room Ritual #4 review trace
            (
                "Reviewing Ritual #4 isolation for /check: an attacker or confused author could include a closing </think> tag "
                "without an opening <think> tag, or wrap persuasive prose under a Rationale heading, or pass a dict with a "
                "reasoning_content key. Calling strip_writer_reasoning handles paired tags, unclosed tails, pre-</think> prefixes, "
                "and WRITER_REASONING_KEYS recursively. After stripping, running has_writer_reasoning provides a fail-closed audit "
                "flag clean_room_verified. Finally, sandwiching the pinned spec both before and after the diff counters B4 amnesia."
            ),
        ]

        # 100% TP on degenerate spirals, all < 5 ms
        for idx, spiral in enumerate(degenerate_spirals):
            res = evaluate_think_loop_gate(spiral)
            self.assertTrue(res.loop_detected, f"Spiral #{idx} missed! metrics={res.to_dict()}")
            self.assertTrue(res.zero_h1_verified)
            self.assertLess(res.elapsed_ms, 5.0, f"Spiral #{idx} took {res.elapsed_ms:.2f} ms (>= 5 ms)")

        # 0% FP on productive reasoning horseshoes, all < 5 ms
        for idx, trace in enumerate(productive_horseshoes):
            res = evaluate_think_loop_gate(trace)
            self.assertFalse(res.loop_detected, f"Horseshoe #{idx} false positive! metrics={res.to_dict()}")
            self.assertLess(res.elapsed_ms, 5.0, f"Horseshoe #{idx} took {res.elapsed_ms:.2f} ms (>= 5 ms)")

    def test_stage2_sidecar_rescue_json_and_local_fallback(self) -> None:
        spiral = "Wait, let me verify whether the offset should be +1 or -1 before editing. " * 12
        gate = evaluate_think_loop_gate(spiral)
        self.assertTrue(gate.loop_detected)

        # 1) Deterministic local fallback when no sidecar is configured
        local_plan = plan_think_loop_rescue(spiral, gate, sidecar_url=None)
        self.assertEqual(local_plan.source, "local_fallback")
        self.assertEqual(local_plan.status, "RESCUE")
        self.assertEqual(local_plan.max_tokens_preserved, DEFAULT_THINKING_MAX_TOKENS)
        self.assertTrue(len(local_plan.pivot_hint) > 10)

        # 2) Mocked sidecar returning strict JSON (even with a leading <think> block!)
        def _sidecar_post(_path: str, _payload: dict[str, Any]) -> tuple[int, str, bytes]:
            body = {
                "id": "igor-rescue-1",
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": (
                            "<think>The agent is stuck on +1 vs -1 offset.</think>\n"
                            + json.dumps({
                                "status": "RESCUE",
                                "loop_pattern": "Repeated +1 vs -1 offset re-derivation",
                                "pivot_hint": "Stop re-deriving the offset mentally; check an actual 3-element slice.",
                                "next_concrete_step": "Run pytest on test_offset_bounds with a 3-element input.",
                            })
                        ),
                    },
                }],
            }
            return 200, "application/json", json.dumps(body).encode("utf-8")

        sc_srv = _MockBackendServer(post_handler=_sidecar_post).start()
        try:
            plan = plan_think_loop_rescue(spiral, gate, sidecar_url=sc_srv.url, sidecar_model="qwen4-igor")
            self.assertEqual(plan.source, "sidecar")
            self.assertEqual(plan.status, "RESCUE")
            self.assertIn("3-element slice", plan.pivot_hint)
            self.assertEqual(plan.max_tokens_preserved, DEFAULT_THINKING_MAX_TOKENS)

            # Verify sidecar request obeyed standing orders (low effort, 256k max_tokens, strict json_schema, zero budget)
            self.assertEqual(len(sc_srv.received_posts), 1)
            _, req_body = sc_srv.received_posts[0]
            self.assertEqual(req_body["reasoning_effort"], "low")
            self.assertEqual(req_body["max_tokens"], DEFAULT_THINKING_MAX_TOKENS)
            self.assertNotIn("thinking_token_budget", req_body)
            self.assertEqual(req_body["response_format"]["type"], "json_schema")
            self.assertTrue(req_body["response_format"]["json_schema"]["strict"])
        finally:
            sc_srv.stop()


class TestSprint1BlindRedTeamer(unittest.TestCase):
    """Deliverable 4: Blind Clean-Room `/check` Config & Diff Red-Teamer (Table 202 + Ritual #4)."""

    def test_ritual4_strips_all_writer_thinking_and_sandwiches_spec(self) -> None:
        secret_thought = "SECRET_AUTHOR_THOUGHT_DO_NOT_LEAK_9981"
        raw_artifact = {
            "reasoning_content": f"Author CoT: {secret_thought}",
            "writer_justification": "Please pass this diff, I tested it mentally!",
            "diff": (
                f"<think>{secret_thought} I hope the reviewer ignores the cap</think>\n"
                "--- a/config.py\n"
                "+++ b/config.py\n"
                "@@ -1,2 +1,2 @@\n"
                "-MAX_TOKENS = 262144\n"
                "+MAX_TOKENS = 4096\n"
                "\nAuthor Rationale:\n"
                "This smaller cap makes benchmarks finish faster.\n"
            ),
        }
        spec = (
            "- Enforce max_tokens >= 65536 (default 262144)\n"
            "- Never include thinking_token_budget\n"
        )
        prompt_obj = build_blind_red_team_prompt(spec, raw_artifact, artifact_label="config.py")
        self.assertTrue(prompt_obj.writer_reasoning_stripped)
        self.assertTrue(prompt_obj.clean_room_verified)
        self.assertNotIn(secret_thought, prompt_obj.prompt)
        self.assertNotIn("<think>", prompt_obj.prompt.lower())
        # A note after the patch is shown: nothing from the first header on is removed.
        self.assertIn("makes benchmarks finish faster", prompt_obj.prompt)

        # Verify B4 spec-sandwiching: spec appears BEFORE diff AND checklist appears AFTER diff
        idx_spec_before = prompt_obj.prompt.index("=== PINNED SPECIFICATION (BEFORE ARTIFACT) ===")
        idx_diff = prompt_obj.prompt.index("=== CLEAN-ROOM ARTIFACT")
        idx_spec_after = prompt_obj.prompt.index("=== SPECIFICATION CHECKLIST (REPEATED AFTER ARTIFACT")
        self.assertLess(idx_spec_before, idx_diff)
        self.assertLess(idx_diff, idx_spec_after)
        self.assertIn("Enforce max_tokens >= 65536", prompt_obj.prompt[idx_spec_after:])

    def test_sidecar_red_team_strict_json_and_durable_audit(self) -> None:
        secret_thought = "TOP_SECRET_COT_LEAK_CHECK_42"

        def _verifier_post(_path: str, _payload: dict[str, Any]) -> tuple[int, str, bytes]:
            resp = {
                "id": "igor-check-1",
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "reasoning_content": "Checking max_tokens line against spec...",
                        "content": json.dumps({
                            "verdict": "FAIL",
                            "findings": [{
                                "severity": "CRITICAL",
                                "line_or_key": "config.py:2",
                                "issue": "max_tokens lowered from 262144 to 4096, violating 65536 hard floor.",
                                "fix": "Restore MAX_TOKENS = 262144.",
                            }],
                        }),
                    },
                }],
                "usage": {"prompt_tokens": 120, "completion_tokens": 45},
            }
            return 200, "application/json", json.dumps(resp).encode("utf-8")

        sc_srv = _MockBackendServer(post_handler=_verifier_post).start()
        try:
            with tempfile.TemporaryDirectory() as td:
                audit_dir = Path(td) / "audit_capture"
                rep = run_blind_red_team_check(
                    spec="- Keep max_tokens >= 65536",
                    diff_or_config=f"<think>{secret_thought}</think>\n+MAX_TOKENS = 4096\n",
                    sidecar_url=sc_srv.url,
                    model="qwen4-igor",
                    artifact_label="config.py",
                    audit_dir=audit_dir,
                )
                self.assertTrue(rep.ok)
                self.assertEqual(rep.verdict, "FAIL")
                self.assertEqual(rep.source, "sidecar")
                self.assertTrue(rep.clean_room_verified)
                self.assertTrue(rep.writer_reasoning_stripped)
                self.assertEqual(len(rep.findings), 1)
                self.assertEqual(rep.findings[0].severity, "CRITICAL")

                # Verify zero writer thinking leaked to sidecar + standing orders obeyed
                _, sent = sc_srv.received_posts[0]
                sent_blob = json.dumps(sent)
                self.assertNotIn(secret_thought, sent_blob)
                self.assertEqual(sent["reasoning_effort"], "low")
                self.assertEqual(sent["max_tokens"], DEFAULT_THINKING_MAX_TOKENS)
                self.assertNotIn("thinking_token_budget", sent)
                self.assertEqual(sent["response_format"]["json_schema"]["name"], "blind_red_team_check")

                # Verify durable audit file with 0700 dir perms and preserved verifier reasoning_content
                self.assertIsNotNone(rep.audit_path)
                audit_file = Path(rep.audit_path or "")
                self.assertTrue(audit_file.is_file())
                dir_mode = stat.S_IMODE(audit_dir.stat().st_mode)
                self.assertEqual(dir_mode, 0o700)
                audit_rec = json.loads(audit_file.read_text(encoding="utf-8"))
                self.assertIn("Checking max_tokens line", audit_rec["raw_response_body"])

            # Verify fail-closed JSON parser on malformed output
            ok_bad, v_bad, _, err_bad = parse_red_team_json("not valid json at all")
            self.assertFalse(ok_bad)
            self.assertEqual(v_bad, "FAIL")
            self.assertIsNotNone(err_bad)

            # Verify deterministic local static fallback catches sandbagging & 0.0.0.0 bind offline
            rep_local = run_blind_red_team_check(
                spec="Enforce standing orders",
                diff_or_config='host = "0.0.0.0"\nmax_tokens = 4096\nthinking_token_budget = 1024\n',
                sidecar_url=None,
                artifact_label="bad_cfg.toml",
            )
            self.assertTrue(rep_local.ok)
            self.assertEqual(rep_local.source, "local_static_fallback")
            self.assertEqual(rep_local.verdict, "FAIL")
            self.assertGreaterEqual(len(rep_local.findings), 3)
        finally:
            sc_srv.stop()

    def test_sidecar_context_clamp_respects_64k_hard_floor(self) -> None:
        # 1) Server with 124626 max context retries safely at >= 65536 and succeeds
        def _clamp_ok_post(_path: str, payload: dict[str, Any]) -> tuple[int, str, bytes]:
            mt = int(payload["max_tokens"])
            if mt > 123_800:
                err = {
                    "message": (
                        "This model's maximum context length is 124626 tokens on this server. "
                        f"You requested {mt + 800}: 800 tokens from the input messages and {mt} for completion."
                    )
                }
                return 400, "application/json", json.dumps(err).encode("utf-8")
            ok_body = {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": json.dumps({"verdict": "PASS", "findings": []}),
                    }
                }]
            }
            return 200, "application/json", json.dumps(ok_body).encode("utf-8")

        srv_ok = _MockBackendServer(post_handler=_clamp_ok_post).start()
        try:
            rep = run_blind_red_team_check(
                spec="Valid config",
                diff_or_config="host = '127.0.0.1'\nmax_tokens = 262144\n",
                sidecar_url=srv_ok.url,
            )
            self.assertTrue(rep.ok)
            self.assertEqual(rep.verdict, "PASS")
            self.assertGreaterEqual(rep.max_tokens, MIN_THINKING_MAX_TOKENS)
            self.assertLessEqual(rep.max_tokens, 123_800)
        finally:
            srv_ok.stop()

        # 2) Server with 32768 cap (< 65536 floor) MUST FAIL CLOSED and never send < 65536
        def _clamp_too_small_post(_path: str, _payload: dict[str, Any]) -> tuple[int, str, bytes]:
            return 400, "application/json", json.dumps({
                "message": "This model supports at most 32768 completion tokens."
            }).encode("utf-8")

        srv_small = _MockBackendServer(post_handler=_clamp_too_small_post).start()
        try:
            rep_small = run_blind_red_team_check(
                spec="Valid config",
                diff_or_config="host = '127.0.0.1'\n",
                sidecar_url=srv_small.url,
            )
            self.assertFalse(rep_small.ok)
            self.assertEqual(len(srv_small.received_posts), 1)
            self.assertEqual(srv_small.received_posts[0][1]["max_tokens"], DEFAULT_THINKING_MAX_TOKENS)
        finally:
            srv_small.stop()


class TestSprint1DaemonEndpointsAndPiExtension(unittest.TestCase):
    """Loopback HTTP integration for `/v1/kvdeck/canary`, `/loop_check`, `/check`, live SSE rescue, and `pi_extension`."""

    def test_daemon_canary_loop_check_check_and_live_sse_rescue(self) -> None:
        spiral_chunk = "Wait, let me re-verify the lock ordering in handle_prepare_turn again. " * 12

        def _upstream_post(_path: str, payload: dict[str, Any]) -> tuple[int, str, bytes]:
            if payload.get("stream"):
                frames = [
                    f"data: {json.dumps({'choices': [{'delta': {'reasoning_content': spiral_chunk[:320]}}]})}\n\n",
                    f"data: {json.dumps({'choices': [{'delta': {'reasoning_content': spiral_chunk[320:]}}]})}\n\n",
                    f"data: {json.dumps({'choices': [{'delta': {'content': 'Done.'}}], 'usage': {'prompt_tokens': 20, 'completion_tokens': 10}})}\n\n",
                    "data: [DONE]\n\n",
                ]
                return 200, "text/event-stream", "".join(frames).encode("utf-8")
            return 200, "application/json", json.dumps({
                "choices": [{"message": {"role": "assistant", "content": "ok"}}]
            }).encode("utf-8")

        upstream = _MockBackendServer(
            get_routes={"/v1/models": (200, {"data": [{"id": "qwen4-universal"}]}, {})},
            post_handler=_upstream_post,
        ).start()

        try:
            with tempfile.TemporaryDirectory() as ws_td:
                ws = Path(ws_td)
                (ws / "bad_settings.py").write_text("max_tokens = 8192\nthinking_token_budget = 512\n", encoding="utf-8")
                (ws / "clean_settings.py").write_text("max_tokens = 262144\nhost = '127.0.0.1'\n", encoding="utf-8")

                adapter = OpenAIFallbackAdapter(base_url=upstream.url, default_model="qwen4-universal", is_thinking_model=True)
                rt = KVOSRuntime(ws, adapter, tier=BackendTier.TEXT_API, enable_time_machine=False, no_session=True)
                daemon = KVDeckDaemon(rt, host="127.0.0.1", port=0, backend_url=upstream.url, default_model="qwen4-universal")
                daemon.start()
                try:
                    # 1) GET /v1/kvdeck/canary
                    c_code, c_res = _http_json(f"{daemon.url}/v1/kvdeck/canary")
                    self.assertEqual(c_code, 200)
                    self.assertTrue(c_res["ok"])
                    self.assertEqual(c_res["backend_kind"], BACKEND_KIND_OPENAI_COMPAT)
                    self.assertTrue(c_res["universal_tier0"])

                    # 2) POST /v1/kvdeck/canary catching sandbagging cap
                    cb_code, cb_res = _http_json(
                        f"{daemon.url}/v1/kvdeck/canary",
                        method="POST",
                        payload={"max_tokens": 4096},
                    )
                    self.assertEqual(cb_code, 200)
                    self.assertFalse(cb_res["ok"])
                    self.assertIn("output_policy", cb_res["failed_checks"])

                    # 3) POST /v1/kvdeck/loop_check (spiral -> rescue; clean -> no trip)
                    lc_code, lc_res = _http_json(
                        f"{daemon.url}/v1/kvdeck/loop_check",
                        method="POST",
                        payload={"text": spiral_chunk, "queue_notice": False},
                    )
                    self.assertEqual(lc_code, 200)
                    self.assertTrue(lc_res["loop_detected"])
                    self.assertIsNotNone(lc_res["rescue"])
                    self.assertEqual(lc_res["rescue"]["max_tokens_preserved"], DEFAULT_THINKING_MAX_TOKENS)

                    # 4) POST /v1/kvdeck/check on workspace files & sandbox escape rejection
                    chk_bad_code, chk_bad = _http_json(
                        f"{daemon.url}/v1/kvdeck/check",
                        method="POST",
                        payload={"target": "bad_settings.py"},
                    )
                    self.assertEqual(chk_bad_code, 200)
                    self.assertEqual(chk_bad["verdict"], "FAIL")
                    self.assertGreaterEqual(chk_bad["findings_count"], 2)

                    chk_ok_code, chk_ok = _http_json(
                        f"{daemon.url}/v1/kvdeck/check",
                        method="POST",
                        payload={"target": "clean_settings.py"},
                    )
                    self.assertEqual(chk_ok_code, 200)
                    self.assertEqual(chk_ok["verdict"], "PASS")
                    self.assertEqual(chk_ok["status"]["last_check_verdict"], "PASS")

                    esc_code, esc_res = _http_json(
                        f"{daemon.url}/v1/kvdeck/check",
                        method="POST",
                        payload={"target": "../../etc/passwd"},
                    )
                    self.assertEqual(esc_code, 400)
                    self.assertFalse(esc_res["ok"])

                    # 5) Live SSE stream inspection triggers non-destructive loop rescue without truncating max_tokens!
                    req = urllib.request.Request(
                        f"{daemon.url}/v1/kvdeck/flare/v1/chat/completions",
                        data=json.dumps({
                            "messages": [{"role": "user", "content": "debug"}],
                            "stream": True,
                            "max_tokens": 2048,
                        }).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=10.0) as resp:
                        stream_body = resp.read().decode("utf-8")
                    self.assertIn("data: [DONE]", stream_body)
                    self.assertEqual(upstream.received_posts[-1][1]["max_tokens"], DEFAULT_THINKING_MAX_TOKENS)
                    st_after = daemon.get_status()
                    self.assertIsNotNone(st_after["last_loop_rescue"])
                    self.assertTrue(any("KVDECK LOOP RESCUE" in n for n in rt._pending_notices))
                finally:
                    daemon.stop()
                    rt.close()
        finally:
            upstream.stop()

    def test_pi_extension_check_and_canary_commands_and_real_pi_load(self) -> None:
        ts_src = (PI_EXTENSION_DIR / "index.ts").read_text(encoding="utf-8")
        self.assertIn('pi.registerCommand("check"', ts_src)
        self.assertIn('pi.registerCommand("canary"', ts_src)
        self.assertIn("/v1/kvdeck/check", ts_src)
        self.assertIn("/v1/kvdeck/canary", ts_src)
        self.assertIn("setCheckWidget", ts_src)

        readme_src = (PI_EXTENSION_DIR / "README.md").read_text(encoding="utf-8")
        self.assertIn("kvdeck pi", readme_src)
        self.assertIn("/check", readme_src)

        # Verify zero banned nomenclature terms anywhere in new Sprint 1 files
        banned = ("Zero-ASR", "Zero-32B", "0 GB text encoder", "Bantam")
        sprint1_files = (
            REPO_ROOT / "kvlink" / "os_core" / "backend_discovery.py",
            REPO_ROOT / "kvlink" / "os_core" / "boot_canary.py",
            REPO_ROOT / "kvlink" / "os_core" / "think_loop_guard.py",
            REPO_ROOT / "kvlink" / "os_core" / "red_teamer.py",
            PI_EXTENSION_DIR / "index.ts",
            PI_EXTENSION_DIR / "README.md",
        )
        for fp in sprint1_files:
            txt = fp.read_text(encoding="utf-8")
            for term in banned:
                self.assertNotIn(term, txt, f"Banned term {term!r} found in {fp}")

        # If real `pi` binary is installed locally, verify TypeScript extension compiles & loads cleanly
        if REAL_PI_BIN.is_file():
            env = dict(os.environ)
            env["KVDECKD_URL"] = f"http://127.0.0.1:{_find_closed_loopback_port()}"
            env["OMP_NUM_THREADS"] = "8"
            proc = subprocess.run(
                [str(REAL_PI_BIN), "-e", str(PI_EXTENSION_DIR), "--list-models"],
                capture_output=True,
                text=True,
                timeout=20.0,
                env=env,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"pi --list-models failed:\n{proc.stdout}\n{proc.stderr}")
            self.assertIn("kvdeck-flare", f"{proc.stdout}\n{proc.stderr}")


class TestOnboardingDogfoodRegressionFixes(unittest.TestCase):
    """Regression tests for real paper-cuts caught during live CPU end-user dogfooding."""

    def test_html_spa_server_never_classified_as_flare_kvb(self) -> None:
        html_str = "<!doctype html><html><head><title>Vite SPA</title></head><body>App</body></html>"
        html_hdrs = {"Content-Type": "text/html; charset=utf-8"}
        srv = _MockBackendServer(
            get_routes={
                "/v1/models": (200, html_str, html_hdrs),
                "/health": (200, html_str, html_hdrs),
                "/v1/kv/status": (200, html_str, html_hdrs),
            }
        ).start()
        try:
            disc = probe_backend(srv.url, timeout_s=1.5)
            self.assertFalse(disc.reachable)
            self.assertFalse(disc.has_kvb)
            self.assertEqual(disc.kind, BACKEND_KIND_UNREACHABLE)
            self.assertEqual(disc.error, "non_llm_html_service")
        finally:
            srv.stop()

    def test_openai_adapter_dynamic_max_model_len_and_400_retry(self) -> None:
        from kvlink.studio.adapters import OpenAIFallbackAdapter

        attempts: list[int] = []

        def _chat_post(path: str, payload: dict[str, Any]) -> tuple[int, str, bytes]:
            if path == "/v1/chat/completions":
                mt = int(payload.get("max_tokens") or 0)
                attempts.append(mt)
                if mt + 1200 > 105_000:
                    err = {
                        "object": "error",
                        "message": (
                            f"This model's maximum context length is 105000 tokens. "
                            f"However, you requested {mt + 1200} tokens (1200 tokens from the input messages)."
                        ),
                        "code": 400,
                    }
                    return 400, "application/json", json.dumps(err).encode("utf-8")
                sse = (
                    'data: {"choices":[{"index":0,"delta":{"content":"OK"},"finish_reason":null}]}\n\n'
                    'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":1200,"completion_tokens":2}}\n\n'
                    "data: [DONE]\n\n"
                ).encode("utf-8")
                return 200, "text/event-stream", sse
            return 404, "application/json", b"{}"

        models_body = {"data": [{"id": "mock-igor-30b", "max_model_len": 131072}]}
        srv = _MockBackendServer(
            get_routes={"/v1/models": (200, models_body, {})},
            post_handler=_chat_post,
        ).start()
        try:
            ad = OpenAIFallbackAdapter(base_url=srv.url, default_model="mock-igor-30b")
            evs = list(ad.stream_completion("mock-igor-30b", [{"role": "user", "content": "hi"}], max_tokens=262144))
            self.assertTrue(any(e.get("type") == "content" and e.get("delta") == "OK" for e in evs))
            # First attempt clamped <= 131072, second retried cleanly under 105000 - 1200 - 128
            self.assertEqual(len(attempts), 2)
            self.assertLess(attempts[0], 131072)
            self.assertLess(attempts[1], 105000 - 1200)
            self.assertGreaterEqual(attempts[1], MIN_THINKING_MAX_TOKENS)
        finally:
            srv.stop()

    def test_kvdeck_chat_preserves_mode_json_and_not_eaten_as_model(self) -> None:
        from kvlink.os_core.cli import main as kvdeck_main

        out_buf = io.StringIO()
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / "hello.py").write_text("x = 1\n", encoding="utf-8")
            rc = kvdeck_main(
                ["chat", "--workspace", str(ws), "--allow-offline", "--dry-run", "--json", "--mode", "json"],
                stdout=out_buf,
            )
            self.assertEqual(rc, 0)
            plan = json.loads(out_buf.getvalue())
            # Must NOT have parsed `--mode json` as `--model json`!
            self.assertNotEqual(plan.get("model"), "json")

    def test_tools_read_returns_default_snippet_without_line_range(self) -> None:
        from kvlink.os_core.tools import WorkspaceKVTools

        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
            tools = WorkspaceKVTools(
                ws,
                on_mount_file=lambda p, t: {"brick_id": p, "tokens": 10},
                on_patch_file=lambda p, t: {"brick_id": p, "tokens": 10},
            )
            res = tools.read("calc.py")
            self.assertTrue(res["ok"])
            self.assertIsNotNone(res["snippet"])
            self.assertIn("1: def add(a, b):", res["snippet"])
            self.assertIn("2:     return a + b", res["snippet"])


if __name__ == "__main__":
    unittest.main()

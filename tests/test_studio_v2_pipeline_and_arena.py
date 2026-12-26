#!/usr/bin/env python3
"""Verification Suite for Studio v2 Wave A:
  1. Honest 4-slot Pipeline Topology (`GET /api/studio/pipeline/topology`),
     live `neural_link` vs `tts_pipeline` vs `affect_linked_tts` vs `off`,
     and explicit `HIDDEN_SIZE_MISMATCH` compatibility warnings.
  2. Live Backbone Hot-Swap (`POST /api/studio/backend/select`, `POST /api/studio/backend/probe`)
     and Chimera Pipeline Select (`POST /api/studio/chimera/pipeline/select` + `/v1/ear/reload`),
     enforcing loopback/LAN URL guard & standing `262144` / `>= 65536` floor.
  3. Arena Compare Parallel C2 non-mutating per-lane chat overrides (`POST /api/studio/chat`)
     + persistent K=32 Elo ledger (`POST /api/studio/compare/vote`, `GET /api/studio/compare/elo`).
  4. All 8 WCAG themes & modular CSS/JS assets served 200, `node --check` on every module,
     zero banned terms, zero dead `/api/studio/*` routes, closure token isolation,
     and Node.js verification of `arena_elo.js`, `pipeline_topology.js`, and `theme_manager.js`.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock
import urllib.error
import urllib.request
from typing import Any, Iterator, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kvlink.studio.adapters import (
    BackendCapability,
    BackendTier,
    DEFAULT_THINKING_MAX_TOKENS,
    MIN_THINKING_MAX_TOKENS,
    OpenAIFallbackAdapter,
)
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.server import StudioHTTPServer

STUDIO_V2_DIR = REPO_ROOT / "studio_v2"
SERVER_PY = REPO_ROOT / "kvlink" / "studio" / "server.py"


class _StubBackendAdapter(OpenAIFallbackAdapter):
    def __init__(self, *, model_id: str = "Qwen4-35B-A3B", base_url: str = "http://127.0.0.1:18091") -> None:
        super().__init__(base_url=base_url, default_model=model_id)
        self.name = "stub_qwen4"
        self.n_ctx = 262_144
        self.captured_messages: list[list[dict[str, Any]]] = []

    def capability(self) -> BackendCapability:
        return BackendCapability(
            tier=BackendTier.TEXT_API,
            adapter_name=self.name,
            native_kv_bricks=False,
            supports_kv_offload=False,
            supports_cuda_gdn_ortho=False,
            supports_inline_brick_ids=False,
            supports_oracle_escalation=False,
            is_thinking_model=True,
            default_max_tokens=DEFAULT_THINKING_MAX_TOKENS,
            min_max_tokens=MIN_THINKING_MAX_TOKENS,
        )

    def health(self) -> dict[str, Any]:
        return {
            "live": True,
            "adapter": self.name,
            "model_id": self.default_model,
            "n_ctx": self.n_ctx,
            "capabilities": {"native_kv_bricks": False, "n_ctx": self.n_ctx},
        }

    def stream_completion(
        self,
        model_id: str,
        messages: list[dict[str, Any]],
        checkpoint_id: Optional[str] = None,
        tail_only: bool = False,
        max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
        **_kw: Any,
    ) -> Iterator[dict[str, Any]]:
        self.captured_messages.append(list(messages))
        sys_txt = " ".join(str(m.get("content") or "") for m in messages if m.get("role") == "system")
        tag = "sys:" + sys_txt[:48] if sys_txt else "plain"
        yield {"type": "ttft", "ttft_ms": 11.5}
        yield {"type": "think", "delta": "Checking request.", "tokens": 3}
        yield {"type": "content", "delta": f"ok({model_id}|{tag})"}
        yield {
            "type": "done",
            "ttft_ms": 11.5,
            "wall_s": 0.04,
            "prompt_tokens": 128,
            "cached_tokens": 64,
            "completion_tokens": 12,
            "decode_tps": 88.0,
            "cutoff": False,
        }


def _start_studio_server(
    tmp_dir: Path,
    adapter: Optional[OpenAIFallbackAdapter] = None,
    *,
    chimera_mode: str = "auto",
) -> tuple[StudioHTTPServer, int, str]:
    ws = tmp_dir / "ws"
    (ws / "src").mkdir(parents=True, exist_ok=True)
    (ws / "src" / "app.py").write_text("VALUE = 42\n", encoding="utf-8")
    guardrails = GuardrailsEngine(workspace_root=ws, audit_path=tmp_dir / "audit.jsonl")
    kernel = StudioKernel(
        workspace_root=ws,
        adapter=adapter or _StubBackendAdapter(),
        guardrails=guardrails,
        state_dir=tmp_dir / "state",
        studio_ui_dir=REPO_ROOT / "studio",
        auto_persist=False,
    )
    srv = StudioHTTPServer(("127.0.0.1", 0), kernel, chimera_mode=chimera_mode)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, port, guardrails.human_token


def _start_local_mock_sidecar(model_id: str = "meta-models/Muse-Glimmer-1.5-30B-NVFP4") -> tuple[ThreadingHTTPServer, int, list[dict[str, Any]]]:
    recorded: list[dict[str, Any]] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path in ("/v1/models", "/models"):
                body = json.dumps({"data": [{"id": model_id}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(200)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            raw = self.rfile.read(length).decode("utf-8", errors="replace") if length else "{}"
            try:
                parsed = json.loads(raw)
            except Exception:
                parsed = {"raw": raw}
            recorded.append({"path": self.path, "body": parsed})
            if self.path == "/v1/ear/reload":
                resp = json.dumps({"ok": True, "reloaded": True, "adapter_id": parsed.get("adapter_id")}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
                return
            self.send_response(404)
            self.end_headers()

    mock_srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = mock_srv.server_address[1]
    t = threading.Thread(target=mock_srv.serve_forever, daemon=True)
    t.start()
    return mock_srv, port, recorded


def _http_json(
    port: int,
    method: str,
    path: str,
    *,
    body: Optional[dict[str, Any]] = None,
    token: Optional[str] = None,
) -> tuple[int, dict[str, Any]]:
    url = f"http://127.0.0.1:{port}{path}"
    headers: dict[str, str] = {"Host": f"127.0.0.1:{port}"}
    if token:
        headers["X-Studio-Human-Token"] = token
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        return exc.code, json.loads(raw) if raw.strip().startswith("{") else {"raw": raw}


def _raw_get(port: int, path: str) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
    try:
        conn.request("GET", path, headers={"Host": f"127.0.0.1:{port}"})
        resp = conn.getresponse()
        body = resp.read()
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, hdrs, body
    finally:
        conn.close()


def _stream_chat(port: int, token: str, body: dict[str, Any]) -> tuple[int, str]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=8.0)
    try:
        conn.request(
            "POST",
            "/api/studio/chat",
            body=json.dumps(body).encode("utf-8"),
            headers={
                "Host": f"127.0.0.1:{port}",
                "Content-Type": "application/json",
                "X-Studio-Human-Token": token,
            },
        )
        resp = conn.getresponse()
        return resp.status, resp.read().decode("utf-8")
    finally:
        conn.close()


class TestPipelineTopologyAndHotSwap(unittest.TestCase):
    def test_honest_topology_link_types_and_hidden_size_mismatch_warning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mock_srv, mock_port, recorded = _start_local_mock_sidecar()
            srv, port, token = _start_studio_server(Path(td), chimera_mode="auto")
            try:
                # 1. Read-only topology open to Studio frontend (no token required for GET)
                st, topo = _http_json(port, "GET", "/api/studio/pipeline/topology")
                self.assertEqual(st, 200)
                self.assertEqual(topo["schema"], "kvdeck.pipeline.topology.v1")
                self.assertEqual(topo["audio_in"]["link_type"], "off")
                self.assertEqual(topo["audio_out"]["link_type"], "off")
                self.assertEqual(topo["reflex"]["link_type"], "cpu_fallback")
                self.assertEqual([b["id"] for b in topo["brain"]["available_backbones"]], ["boot_active"])  # nobody has named another

                # 2. Hot-swap LLM backbone to Igor (6656-d) pointing at local mock sidecar
                mock_url = f"http://127.0.0.1:{mock_port}"
                st, sel = _http_json(
                    port,
                    "POST",
                    "/api/studio/backend/select",
                    body={
                        "backbone_id": "igor_muse_glimmer_30b",
                        "adapter": "openai",
                        "backend_url": mock_url,
                        "model_id": "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
                        "igor_audio_url": mock_url,
                        "max_tokens": 4096,  # Must be clamped up to 65536 floor!
                    },
                    token=token,
                )
                self.assertEqual(st, 200)
                self.assertTrue(sel["ok"])
                self.assertEqual(sel["max_tokens"], MIN_THINKING_MAX_TOKENS)
                self.assertEqual(sel["topology"]["brain"]["active"]["hidden_size"], 6656)
                self.assertEqual(sel["capabilities"]["schema"], "kvdeck.capabilities.v1")

                # 3. Attach 2048-d Qwen4 PlatoEar adapter against 6656-d Igor + live MOSS-TTS-Realtime mouth
                st, pipe = _http_json(
                    port,
                    "POST",
                    "/api/studio/chimera/pipeline/select",
                    body={
                        "adapter_id": "platoear_v5_moss_to_qwen4",
                        "ear_url": mock_url,
                        "mouth_mode": "moss_realtime",
                        "mouth_url": mock_url,
                        "mouth_enabled": True,
                        "reload_sidecar": True,
                    },
                    token=token,
                )
                self.assertEqual(st, 200)
                self.assertTrue(pipe["ok"])
                self.assertTrue(pipe["sidecar_reload"]["ok"])
                self.assertTrue(any(r["path"] == "/v1/ear/reload" for r in recorded))

                t2 = pipe["topology"]
                # Audio IN is neural_link, Audio OUT is honestly tts_pipeline (NOT neural_link!)
                self.assertEqual(t2["audio_in"]["link_type"], "neural_link")
                self.assertEqual(t2["audio_out"]["link_type"], "tts_pipeline")
                self.assertIn("TTS Pipeline", t2["audio_out"]["badge_label"])
                # Explicit hidden_size mismatch warning (2048 vs 6656)
                warn_codes = [w["code"] for w in t2["compatibility_warnings"]]
                self.assertIn("HIDDEN_SIZE_MISMATCH", warn_codes)

                # 4. Activate SteerSpeech dial -> Audio OUT upgrades to affect_linked_tts,
                #    and switching Ear to 6656-d Igor adapter clears HIDDEN_SIZE_MISMATCH!
                st, pipe2 = _http_json(
                    port,
                    "POST",
                    "/api/studio/chimera/pipeline/select",
                    body={
                        "adapter_id": "platoear_v5_moss_to_igor",
                        "steering_scales": {"warm": 0.45},
                    },
                    token=token,
                )
                self.assertEqual(st, 200)
                t3 = pipe2["topology"]
                self.assertEqual(t3["audio_out"]["link_type"], "affect_linked_tts")
                self.assertNotIn("HIDDEN_SIZE_MISMATCH", [w["code"] for w in t3["compatibility_warnings"]])

                # 5. Disable mouth -> honestly reports off
                st, pipe3 = _http_json(
                    port,
                    "POST",
                    "/api/studio/chimera/pipeline/select",
                    body={"mouth_mode": "off"},
                    token=token,
                )
                self.assertEqual(st, 200)
                self.assertEqual(pipe3["topology"]["audio_out"]["link_type"], "off")

                # 6. Probe endpoint works on loopback and rejects public URLs
                st, probe_ok = _http_json(
                    port,
                    "POST",
                    "/api/studio/backend/probe",
                    body={"backend_url": mock_url},
                    token=token,
                )
                self.assertEqual(st, 200)
                self.assertTrue(probe_ok["live"])
                self.assertIn("meta-models/Muse-Glimmer-1.5-30B-NVFP4", probe_ok["models"])

                for bad_url in ("https://evil.example.com", "http://8.8.8.8:8080"):
                    st_bad, _ = _http_json(
                        port,
                        "POST",
                        "/api/studio/backend/select",
                        body={"adapter": "openai", "backend_url": bad_url, "model_id": "x"},
                        token=token,
                    )
                    self.assertEqual(st_bad, 400, f"Public URL {bad_url} must be rejected")
                    st_pbad, _ = _http_json(
                        port,
                        "POST",
                        "/api/studio/backend/probe",
                        body={"backend_url": bad_url},
                        token=token,
                    )
                    self.assertEqual(st_pbad, 400, f"Public probe URL {bad_url} must be rejected")
            finally:
                srv.shutdown()
                srv.server_close()
                mock_srv.shutdown()
                mock_srv.server_close()

    def test_live_igor_topology_label_and_ear_health_probe_and_reasoning_effort(self) -> None:
        from kvlink.studio.pipeline_topology import clear_ear_health_cache

        clear_ear_health_cache()

        class _IgorHealthMockHandler(BaseHTTPRequestHandler):
            def log_message(self, _fmt: str, *_args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path in ("/v1/models", "/models"):
                    body = json.dumps({"data": [{"id": "meta-models/Muse-Glimmer-1.5-30B-NVFP4"}]}).encode("utf-8")
                elif self.path == "/health":
                    body = json.dumps(
                        {
                            "ok": True,
                            "platoear_checkpoint": "/weights/platoear_v5_moss_to_igor_bridge.safetensors",
                            "platoear_checkpoint_stage": "v5",
                        }
                    ).encode("utf-8")
                else:
                    body = b"{}"
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        mock_srv = ThreadingHTTPServer(("127.0.0.1", 0), _IgorHealthMockHandler)
        mock_port = mock_srv.server_address[1]
        threading.Thread(target=mock_srv.serve_forever, daemon=True).start()

        try:
            with tempfile.TemporaryDirectory() as td:
                ws = Path(td) / "ws"
                ws.mkdir()
                guardrails = GuardrailsEngine(workspace_root=ws, audit_path=Path(td) / "audit.jsonl")
                # Boot with placeholder default_model="qwen4-thinking", while live /v1/models returns Muse-Glimmer!
                adapter = OpenAIFallbackAdapter(
                    base_url=f"http://127.0.0.1:{mock_port}",
                    default_model="qwen4-thinking",
                )
                kernel = StudioKernel(
                    workspace_root=ws,
                    adapter=adapter,
                    guardrails=guardrails,
                    state_dir=Path(td) / "state",
                    studio_ui_dir=REPO_ROOT / "studio",
                    auto_persist=False,
                )
                srv = StudioHTTPServer(
                    ("127.0.0.1", 0),
                    kernel,
                    chimera_mode="live",
                    chimera_ear_url=f"http://127.0.0.1:{mock_port}/v1/ear/project",
                    chimera_igor_audio_url=f"http://127.0.0.1:{mock_port}/generate",
                )
                port = srv.server_address[1]
                token = guardrails.human_token
                threading.Thread(target=srv.serve_forever, daemon=True).start()
                try:
                    st, topo = _http_json(port, "GET", "/api/studio/pipeline/topology")
                    self.assertEqual(st, 200)
                    self.assertEqual(
                        topo["brain"]["active"]["label"],
                        f"Muse-Glimmer-1.5-30B-NVFP4 (127.0.0.1:{mock_port} · 6656-d)",
                    )
                    self.assertNotIn("qwen4-thinking", topo["brain"]["active"]["label"].lower())
                    self.assertEqual(topo["brain"]["active"]["hidden_size"], 6656)
                    self.assertTrue(topo["brain"]["active"]["thinking_off_supported"])
                    self.assertEqual(topo["audio_in"]["ear_version"], "v5")
                    self.assertEqual(topo["audio_in"]["hidden_size"], 6656)
                    self.assertEqual(topo["audio_in"]["badge_label"], "Neural Link · PlatoEar v5")
                    self.assertEqual(
                        topo["audio_in"]["pairing_label"],
                        "PlatoEar v5 (MOSS-0.6B → Muse-Glimmer-1.5-30B)",
                    )
                    self.assertEqual(topo["audio_in"]["checkpoint"], "platoear_v5_moss_to_igor_bridge.safetensors")
                    self.assertEqual(topo["compatibility_warnings"], [])
                    self.assertEqual(topo["voice_reasoning_effort"], "low")
                    self.assertEqual(topo["greeting_mode"], "static")
                    self.assertTrue(bool(topo["greeting_text"]))

                    # Update voice_reasoning_effort + greeting_mode/greeting_text cleanly & reject invalid values
                    st_up, res_up = _http_json(
                        port,
                        "POST",
                        "/api/studio/chimera/pipeline/select",
                        body={
                            "voice_reasoning_effort": "medium",
                            "greeting_mode": "llm_dynamic",
                            "greeting_text": "Yo Dylan, locked and ready.",
                        },
                        token=token,
                    )
                    self.assertEqual(st_up, 200)
                    self.assertEqual(res_up["topology"]["voice_reasoning_effort"], "medium")
                    self.assertEqual(res_up["topology"]["greeting_mode"], "llm_dynamic")
                    self.assertEqual(res_up["topology"]["greeting_text"], "Yo Dylan, locked and ready.")

                    st_bad, _ = _http_json(
                        port,
                        "POST",
                        "/api/studio/chimera/pipeline/select",
                        body={"voice_reasoning_effort": "ludicrous"},
                        token=token,
                    )
                    self.assertEqual(st_bad, 400)

                    st_bad_g, _ = _http_json(
                        port,
                        "POST",
                        "/api/studio/chimera/pipeline/select",
                        body={"greeting_mode": "invalid_greeting_mode"},
                        token=token,
                    )
                    self.assertEqual(st_bad_g, 400)
                finally:
                    srv.shutdown()
                    srv.server_close()
        finally:
            mock_srv.shutdown()
            mock_srv.server_close()
            clear_ear_health_cache()

    def test_dual_cli_flags_no_hijack_and_coordinated_brain_ear_hotswap(self) -> None:
        from kvlink.chimera.chimerad import _is_flare_qwen4_direct_audio_route
        from kvlink.studio.pipeline_topology import clear_ear_health_cache

        clear_ear_health_cache()
        mock_srv, mock_port, recorded = _start_local_mock_sidecar()
        mock_url = f"http://127.0.0.1:{mock_port}"
        try:
            with tempfile.TemporaryDirectory() as td:
                ws = Path(td) / "ws"
                ws.mkdir()
                guardrails = GuardrailsEngine(workspace_root=ws, audit_path=Path(td) / "audit.jsonl")
                # Boot with Muse-Glimmer (Igor 6656-d) active AND BOTH CLI audio URL flags supplied!
                adapter = OpenAIFallbackAdapter(
                    base_url=mock_url,
                    default_model="meta-models/Muse-Glimmer-1.5-30B-NVFP4",
                )
                kernel = StudioKernel(
                    workspace_root=ws,
                    adapter=adapter,
                    guardrails=guardrails,
                    state_dir=Path(td) / "state",
                    studio_ui_dir=REPO_ROOT / "studio",
                    auto_persist=False,
                )
                igor_cli_url = f"{mock_url}/generate"
                # Exercise the real models handshake on a second isolated origin.
                # Both explicit and automatic swaps must avoid the operator's live port.
                from unittest.mock import patch
                from kvlink.studio import servers

                q4_server, q4_port, _ = _start_local_mock_sidecar("WARMIND-Qwen4-35B-A3B-DUO")
                self.addCleanup(q4_server.server_close)
                self.addCleanup(q4_server.shutdown)
                qwen4_cli_url = f"http://127.0.0.1:{q4_port}"
                servers_file = Path(td) / "servers.json"
                servers_file.write_text(json.dumps({"servers": [
                    {"id": "igor_muse_glimmer_30b", "address": mock_url, "model": "meta-models/Muse-Glimmer-1.5-30B-NVFP4", "audio_address": igor_cli_url},
                    {"id": "qwen4_flare_kvos", "address": qwen4_cli_url, "model": "WARMIND-Qwen4-35B-A3B-DUO", "adapter": "helios"},
                ]}))
                registry = patch.object(servers, "settings_file", lambda: servers_file)
                registry.start()
                self.addCleanup(registry.stop)
                srv = StudioHTTPServer(
                    ("127.0.0.1", 0),
                    kernel,
                    chimera_mode="live",
                    chimera_ear_url=f"{mock_url}/v1/ear/project",
                    chimera_igor_audio_url=igor_cli_url,
                    chimera_qwen4_audio_url=qwen4_cli_url,
                )
                port = srv.server_address[1]
                token = guardrails.human_token
                threading.Thread(target=srv.serve_forever, daemon=True).start()
                try:
                    # 1. Active Brain (Muse-Glimmer 6656-d) MUST NOT be hijacked by --chimera-qwen4-audio-url!
                    st, topo = _http_json(port, "GET", "/api/studio/pipeline/topology")
                    self.assertEqual(st, 200)
                    active_brain = topo["brain"]["active"]
                    self.assertEqual(active_brain["hidden_size"], 6656)
                    self.assertEqual(active_brain["direct_audio_protocol"], "sglang_precomputed_embeddings")
                    self.assertEqual(active_brain["direct_audio_url"], igor_cli_url)
                    self.assertTrue(active_brain["thinking_off_supported"])
                    self.assertIsNone(srv.chimera.endpoints.qwen4_audio_url)
                    self.assertFalse(srv.chimera._flare_audio_enabled)
                    self.assertEqual(srv.chimera.endpoints.igor_audio_url, igor_cli_url)
                    self.assertFalse(
                        _is_flare_qwen4_direct_audio_route(
                            qwen4_audio_url=qwen4_cli_url,
                            flare_audio_url=qwen4_cli_url,
                            flare_audio_enabled=True,
                            igor_audio_url=igor_cli_url,
                            brain_model="meta-models/Muse-Glimmer-1.5-30B-NVFP4",
                            audio_hidden_size=6656,
                        )
                    )

                    # Catalog override applied strictly to Qwen4 preset entry
                    qwen4_preset = next(
                        (b for b in topo["brain"]["available_backbones"] if b["id"] == "qwen4_flare_kvos"),
                        None,
                    )
                    self.assertIsNotNone(qwen4_preset)
                    self.assertEqual(qwen4_preset["direct_audio_url"], qwen4_cli_url)

                    # Both v6.1 Omni adapters are exposed with complete self-describing metadata
                    adapters = {a["adapter_id"]: a for a in topo["audio_in"]["available_adapters"]}
                    self.assertIn("platoear_v61_omni_moss_to_igor", adapters)
                    self.assertIn("platoear_v61_omni_moss_to_qwen4", adapters)
                    igor_ad = adapters["platoear_v61_omni_moss_to_igor"]
                    qwen_ad = adapters["platoear_v61_omni_moss_to_qwen4"]
                    self.assertEqual(igor_ad["target_hidden_size"], 6656)
                    self.assertEqual(igor_ad["target_backbone_family"], "muse_glimmer")
                    self.assertEqual(igor_ad["direct_audio_protocol"], "sglang_precomputed_embeddings")
                    self.assertTrue(igor_ad["enforce_unit_rms"])
                    self.assertTrue(str(igor_ad["checkpoint_path"]).endswith("platoear_v61_omni_moss_to_igor_bridge.safetensors"))
                    self.assertEqual(qwen_ad["target_hidden_size"], 2048)
                    self.assertEqual(qwen_ad["target_backbone_family"], "qwen4")
                    self.assertEqual(qwen_ad["direct_audio_protocol"], "flare_audio_embeds")
                    self.assertFalse(qwen_ad["enforce_unit_rms"])
                    self.assertTrue(str(qwen_ad["checkpoint_path"]).endswith("platoear_v61_omni_moss_to_qwen4_bridge.safetensors"))

                    # 2. Swap Brain to Qwen4 (2048-d) via POST /api/studio/pipeline/swap_backbone
                    #    -> auto-updates Chimera route AND auto-reloads Ear sidecar with v6.1 2048-d adapter!
                    recorded.clear()
                    st_sw, sw_q4 = _http_json(
                        port,
                        "POST",
                        "/api/studio/pipeline/swap_backbone",
                        body={
                            "backbone_id": "qwen4_flare_kvos",
                            "backend_url": qwen4_cli_url,
                        },
                        token=token,
                    )
                    self.assertEqual(st_sw, 200)
                    self.assertEqual(sw_q4["hidden_size"], 2048)
                    self.assertEqual(sw_q4["topology"]["brain"]["active"]["hidden_size"], 2048)
                    self.assertEqual(sw_q4["topology"]["brain"]["active"]["backend_url"], qwen4_cli_url)
                    self.assertEqual(sw_q4["direct_audio_protocol"], "flare_audio_embeds")
                    self.assertEqual(sw_q4["direct_audio_url"], qwen4_cli_url)
                    self.assertEqual(srv.chimera.endpoints.qwen4_audio_url, qwen4_cli_url)
                    self.assertIsNone(srv.chimera.endpoints.igor_audio_url)
                    self.assertEqual(sw_q4["auto_synced_ear"]["adapter_id"], "platoear_v61_omni_moss_to_qwen4")
                    self.assertEqual(sw_q4["auto_synced_ear"]["target_hidden_size"], 2048)
                    self.assertFalse(sw_q4["auto_synced_ear"]["enforce_unit_rms"])
                    self.assertTrue(sw_q4["auto_synced_ear"]["reloaded"])
                    ear_reloads = [r for r in recorded if r["path"] == "/v1/ear/reload"]
                    self.assertEqual(len(ear_reloads), 1)
                    self.assertEqual(ear_reloads[0]["body"]["adapter_id"], "platoear_v61_omni_moss_to_qwen4")
                    self.assertEqual(ear_reloads[0]["body"]["target_hidden_size"], 2048)
                    self.assertFalse(ear_reloads[0]["body"]["enforce_unit_rms"])
                    self.assertNotIn(
                        "HIDDEN_SIZE_MISMATCH",
                        [w["code"] for w in sw_q4["topology"]["compatibility_warnings"]],
                    )

                    # 3. Swap Brain back to Igor (6656-d) -> auto-reloads v6.1 6656-d adapter!
                    recorded.clear()
                    st_ig, sw_ig = _http_json(
                        port,
                        "POST",
                        "/api/studio/pipeline/swap_backbone",
                        body={
                            "backbone_id": "igor_muse_glimmer_30b",
                            "backend_url": mock_url,
                        },
                        token=token,
                    )
                    self.assertEqual(st_ig, 200)
                    self.assertEqual(sw_ig["direct_audio_protocol"], "sglang_precomputed_embeddings")
                    self.assertEqual(sw_ig["auto_synced_ear"]["adapter_id"], "platoear_v61_omni_moss_to_igor")
                    self.assertEqual(sw_ig["auto_synced_ear"]["target_hidden_size"], 6656)
                    self.assertTrue(sw_ig["auto_synced_ear"]["enforce_unit_rms"])
                    self.assertTrue(sw_ig["auto_synced_ear"]["reloaded"])

                    # 4. Manual `adapter_override` on swap_backbone honors explicit user choice (v5 instead of v6.1)
                    recorded.clear()
                    st_ov, sw_ov = _http_json(
                        port,
                        "POST",
                        "/api/studio/pipeline/swap_backbone",
                        body={
                            "backbone_id": "igor_muse_glimmer_30b",
                            "backend_url": mock_url,
                            "adapter_override": "platoear_v5_moss_to_igor",
                        },
                        token=token,
                    )
                    self.assertEqual(st_ov, 200)
                    self.assertEqual(sw_ov["auto_synced_ear"]["adapter_id"], "platoear_v5_moss_to_igor")
                    self.assertTrue(sw_ov["auto_synced_ear"]["adapter_override_used"])

                    # 5. Swap Ear via POST /api/studio/pipeline/swap_ear:
                    #    a) auto_sync_brain=False returns structured mismatch_fix
                    st_m, ear_m = _http_json(
                        port,
                        "POST",
                        "/api/studio/pipeline/swap_ear",
                        body={
                            "adapter_id": "platoear_v61_omni_moss_to_qwen4",
                            "auto_sync_brain": False,
                        },
                        token=token,
                    )
                    self.assertEqual(st_m, 200)
                    self.assertIsNone(ear_m["auto_swapped_brain"])
                    self.assertTrue(ear_m["mismatch_fix"]["available"])
                    self.assertEqual(ear_m["mismatch_fix"]["recommended_backbone_id"], "qwen4_flare_kvos")
                    self.assertEqual(ear_m["mismatch_fix"]["action_endpoint"], "/api/studio/pipeline/swap_backbone")

                    #    b) default auto_sync_brain=True automatically swaps Brain to match 2048-d Ear!
                    st_e2b, ear_sync = _http_json(
                        port,
                        "POST",
                        "/api/studio/pipeline/swap_ear",
                        body={"adapter_id": "platoear_v61_omni_moss_to_qwen4"},
                        token=token,
                    )
                    self.assertEqual(st_e2b, 200)
                    self.assertIsNotNone(ear_sync["auto_swapped_brain"])
                    self.assertEqual(ear_sync["auto_swapped_brain"]["backbone_id"], "qwen4_flare_kvos")
                    self.assertEqual(ear_sync["topology"]["brain"]["active"]["hidden_size"], 2048)
                    self.assertIsNone(ear_sync["mismatch_fix"])
                    self.assertNotIn(
                        "HIDDEN_SIZE_MISMATCH",
                        [w["code"] for w in ear_sync["topology"]["compatibility_warnings"]],
                    )
                finally:
                    srv.shutdown()
                    srv.server_close()
        finally:
            mock_srv.shutdown()
            mock_srv.server_close()
            clear_ear_health_cache()

    def test_self_describing_safetensors_and_json_metadata_loader_and_boot_dedup(self) -> None:
        import struct
        from kvlink.studio.pipeline_topology import (
            build_pipeline_topology,
            discover_platoear_adapters,
            read_platoear_adapter_metadata,
        )

        with tempfile.TemporaryDirectory() as td:
            ckpt_dir = Path(td) / "checkpoints"
            ckpt_dir.mkdir()

            # 1. Pure-stdlib safetensors file with embedded `__metadata__` + tensor shape (ZERO torch import!)
            st_igor = ckpt_dir / "platoear_v61_omni_moss_to_igor_custom_bridge.safetensors"
            hdr_igor = json.dumps(
                {
                    "__metadata__": {
                        "adapter_id": "platoear_v61_omni_moss_to_igor_custom",
                        "ear_version": "v6.1",
                        "target_hidden_size": "6656",
                        "target_backbone_family": "muse_glimmer",
                        "direct_audio_protocol": "sglang_precomputed_embeddings",
                        "enforce_unit_rms": "true",
                    },
                    "out_proj.weight": {"dtype": "BF16", "shape": [6656, 1024], "data_offsets": [0, 0]},
                }
            ).encode("utf-8")
            st_igor.write_bytes(struct.pack("<Q", len(hdr_igor)) + hdr_igor)

            # 2. Companion `.json` sidecar enriching a minimal safetensors file
            st_qwen = ckpt_dir / "platoear_v6_moss_to_qwen4_bridge.safetensors"
            hdr_qwen = json.dumps(
                {"out_proj.weight": {"dtype": "BF16", "shape": [2048, 1024], "data_offsets": [0, 0]}}
            ).encode("utf-8")
            st_qwen.write_bytes(struct.pack("<Q", len(hdr_qwen)) + hdr_qwen)
            st_qwen.with_suffix(".json").write_text(
                json.dumps(
                    {
                        "adapter_id": "platoear_v6_moss_to_qwen4_local",
                        "ear_version": "v6",
                        "target_backbone_family": "qwen4",
                        "direct_audio_protocol": "flare_audio_embeds",
                        "enforce_unit_rms": False,
                    }
                ),
                encoding="utf-8",
            )

            m_igor = read_platoear_adapter_metadata(st_igor)
            self.assertEqual(m_igor["adapter_id"], "platoear_v61_omni_moss_to_igor_custom")
            self.assertEqual(m_igor["target_hidden_size"], 6656)
            self.assertEqual(m_igor["target_backbone_family"], "muse_glimmer")
            self.assertEqual(m_igor["direct_audio_protocol"], "sglang_precomputed_embeddings")
            self.assertTrue(m_igor["enforce_unit_rms"])
            self.assertEqual(m_igor["checkpoint_path"], str(st_igor.resolve()))

            m_qwen = read_platoear_adapter_metadata(st_qwen)
            self.assertEqual(m_qwen["adapter_id"], "platoear_v6_moss_to_qwen4_local")
            self.assertEqual(m_qwen["target_hidden_size"], 2048)
            self.assertEqual(m_qwen["target_backbone_family"], "qwen4")
            self.assertEqual(m_qwen["direct_audio_protocol"], "flare_audio_embeds")
            self.assertFalse(m_qwen["enforce_unit_rms"])

            discovered = discover_platoear_adapters([ckpt_dir])
            self.assertEqual(len(discovered), 2)

            # 3. `boot_active` deduplication: `http://192.168.1.20:18820` running Muse-Glimmer
            #    MUST deduplicate against the same server in the person's settings file, whose name stays!
            ws = Path(td) / "ws"
            ws.mkdir()
            guardrails = GuardrailsEngine(workspace_root=ws, audit_path=Path(td) / "audit.jsonl")
            boot_adapter = _StubBackendAdapter(
                model_id="meta-models/Muse-Glimmer-1.5-30B-NVFP4",
                base_url="http://192.168.1.20:18820",
            )
            kernel = StudioKernel(
                workspace_root=ws,
                adapter=boot_adapter,
                guardrails=guardrails,
                state_dir=Path(td) / "state",
                studio_ui_dir=REPO_ROOT / "studio",
                auto_persist=False,
            )
            kernel.adapter_manifest_dirs.append(ckpt_dir)
            servers_file = Path(td) / "servers.json"
            servers_file.write_text(json.dumps({"servers": [
                {"id": "big", "name": "Big card", "address": "http://192.168.1.20:18820", "model": "meta-models/Muse-Glimmer-1.5-30B-NVFP4"},
                {"id": "small", "address": "http://127.0.0.1:18096", "model": "WARMIND-Qwen4-35B-A3B-DUO", "adapter": "helios"},
            ]}))
            named = mock.patch("kvlink.studio.servers.settings_file", lambda: servers_file)
            named.start()
            self.addCleanup(named.stop)
            topo = build_pipeline_topology(
                kernel,
                None,
                custom_backbones=kernel._custom_backbones,
                boot_backbone=kernel._boot_backbone,
                active_backbone_id=kernel._active_backbone_id,
            )
            backbones = topo["brain"]["available_backbones"]
            # Exactly 2 deduplicated entries (ZERO duplicate boot_active rows!)
            self.assertEqual(len(backbones), 2)
            ids = [b["id"] for b in backbones]
            self.assertEqual(ids, ["big", "small"])
            self.assertEqual(topo["brain"]["active"]["id"], "big")
            self.assertEqual(
                backbones[0]["label"],
                "Big card (192.168.1.20:18820)",
            )
            self.assertEqual(
                backbones[1]["label"],
                "WARMIND-Qwen4-35B-A3B-DUO (127.0.0.1:18096 · 2048-d)",
            )
            # Local discovered manifests also surfaced in topology `available_adapters`
            avail_ids = {a["adapter_id"] for a in topo["audio_in"]["available_adapters"]}
            self.assertIn("platoear_v61_omni_moss_to_igor_custom", avail_ids)
            self.assertIn("platoear_v6_moss_to_qwen4_local", avail_ids)


class TestArenaParallelOverridesAndElo(unittest.TestCase):
    def test_parallel_c2_chat_overrides_non_mutating_and_persistent_elo(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            adapter = _StubBackendAdapter()
            srv, port, token = _start_studio_server(Path(td), adapter=adapter)
            try:
                # Baseline global soul before Arena requests
                _, core_before = _http_json(port, "GET", "/api/studio/core/layers?format=canonical", token=token)
                soul_before = core_before["soul_id"]

                # Reject public backend_url_override
                st_bad, _ = _stream_chat(
                    port,
                    token,
                    {
                        "message": "hello",
                        "backend_url_override": "https://api.example.com",
                        "lane_id": "A",
                    },
                )
                self.assertEqual(st_bad, 400)

                # Fire 2 concurrent SSE streams (Parallel C2) with distinct non-mutating overrides
                req_a = {
                    "message": "Compare lane A",
                    "thread_id": "arena_lane_a",
                    "session_id": "cmp:test:A",
                    "context_mode": "legacy",
                    "soul_preset": "exploratory_architect",
                    "system_prompt_override": "LANE_A_SYSTEM_PROMPT",
                    "model_override": "Model-Lane-A",
                    "lane_id": "A",
                    "enable_tools": False,
                    "max_tokens": DEFAULT_THINKING_MAX_TOKENS,
                }
                req_b = {
                    "message": "Compare lane B",
                    "thread_id": "arena_lane_b",
                    "session_id": "cmp:test:B",
                    "context_mode": "kv_os",
                    "soul_preset": "minimalist_auditor",
                    "system_prompt_override": "LANE_B_SYSTEM_PROMPT",
                    "model_override": "Model-Lane-B",
                    "lane_id": "B",
                    "enable_tools": False,
                    "max_tokens": DEFAULT_THINKING_MAX_TOKENS,
                }
                with ThreadPoolExecutor(max_workers=2) as pool:
                    fa = pool.submit(_stream_chat, port, token, req_a)
                    fb = pool.submit(_stream_chat, port, token, req_b)
                    sta, ssea = fa.result()
                    stb, sseb = fb.result()

                self.assertEqual(sta, 200)
                self.assertEqual(stb, 200)
                self.assertIn("Model-Lane-A", ssea)
                self.assertIn("LANE_A_SYSTEM_PROMPT", ssea)
                self.assertIn('"lane_id": "A"', ssea)
                self.assertIn("Model-Lane-B", sseb)
                self.assertIn("LANE_B_SYSTEM_PROMPT", sseb)
                self.assertIn('"lane_id": "B"', sseb)

                # Workspace global soul MUST remain unmutated!
                _, core_after = _http_json(port, "GET", "/api/studio/core/layers?format=canonical", token=token)
                self.assertEqual(core_after["soul_id"], soul_before)

                # Persistent Elo voting (K=32)
                st, v1 = _http_json(
                    port,
                    "POST",
                    "/api/studio/compare/vote",
                    body={
                        "winner": "B",
                        "lane_a_id": "legacy|Qwen4",
                        "lane_b_id": "kv_os|Qwen4",
                        "lane_a_label": "Flat · Qwen4",
                        "lane_b_label": "KVDeck · Qwen4",
                        "blind_mode": True,
                        "slot_flip": False,
                    },
                    token=token,
                )
                self.assertEqual(st, 200)
                self.assertEqual(v1["schema"], "kvdeck.arena.elo.v1")
                self.assertAlmostEqual(v1["ratings"]["kv_os|Qwen4"]["rating"], 1516.0, places=2)
                self.assertAlmostEqual(v1["ratings"]["legacy|Qwen4"]["rating"], 1484.0, places=2)

                st, elo = _http_json(port, "GET", "/api/studio/compare/elo")
                self.assertEqual(st, 200)
                self.assertEqual(elo["total_votes"], 1)
                self.assertEqual(elo["leaderboard"][0]["id"], "kv_os|Qwen4")
                self.assertTrue(list((Path(td) / "state").glob("arena_elo_*.json")))
                self.assertFalse((Path(td) / "ws" / ".kvdeck_state").exists())
            finally:
                srv.shutdown()
                srv.server_close()


class TestStudioV2ModularAssetsThemesAndNode(unittest.TestCase):
    def test_8_themes_served_200_zero_banned_terms_zero_dead_routes_and_node_unit_checks(self) -> None:
        theme_files = [
            "obsidian-dark.css",
            "sage-light.css",
            "evergreen-dark.css",
            "midnight.css",
            "manila.css",
            "archmage-dark.css",
            "hc-dark.css",
            "hc-light.css",
        ]
        with tempfile.TemporaryDirectory() as td:
            srv, port, _token = _start_studio_server(Path(td))
            try:
                for tf in theme_files:
                    st, hdrs, body = _raw_get(port, f"/v2/themes/{tf}")
                    self.assertEqual(st, 200, f"Theme /v2/themes/{tf} returned {st}")
                    self.assertIn("text/css", hdrs.get("content-type", ""))
                    self.assertIn("--canvas", body.decode("utf-8"))

                for mod in sorted((STUDIO_V2_DIR / "modules").glob("*.js")):
                    st, hdrs, _ = _raw_get(port, f"/v2/modules/{mod.name}")
                    self.assertEqual(st, 200, f"Module /v2/modules/{mod.name} returned {st}")
                    self.assertIn("application/javascript", hdrs.get("content-type", ""))
            finally:
                srv.shutdown()
                srv.server_close()

        # Scan EVERY file under studio_v2 for banned terms and dead routes
        banned = [
            r"zero-asr",
            r"zero-32b",
            r"\bdeaf\b",
            r"\bbantam\b",
            r"\bdjango\b",
            r"studio/styles\.css",
            r"https?://cdn\.",
            r"fonts\.googleapis\.com",
            r"/mnt/",
        ]
        server_src = SERVER_PY.read_text(encoding="utf-8")
        exact_routes = set(re.findall(r'path\s*==\s*"(/api/studio/[^"]+)"', server_src))
        prefix_routes = re.findall(r'path\.startswith\("(/api/studio/[^"]+)"\)', server_src)

        all_v2_files = [
            p for p in STUDIO_V2_DIR.rglob("*") if p.is_file() and p.suffix in (".html", ".css", ".js")
        ]
        self.assertGreaterEqual(len(all_v2_files), 20)
        for fp in all_v2_files:
            txt = fp.read_text(encoding="utf-8")
            for pat in banned:
                self.assertIsNone(
                    re.search(pat, txt, flags=re.IGNORECASE),
                    f"Banned pattern {pat!r} found in {fp.relative_to(STUDIO_V2_DIR)}",
                )
            if fp.suffix == ".js":
                for m in re.finditer(r'["\'`](/api/studio/[^"\'`?#\s]+)', txt):
                    route = m.group(1).split("${", 1)[0]
                    ok = route in exact_routes or any(
                        route.startswith(p) or p.startswith(route) for p in prefix_routes
                    )
                    self.assertTrue(ok, f"Dead API route {route!r} in {fp.relative_to(STUDIO_V2_DIR)}")

        node = shutil.which("node")
        self.assertIsNotNone(node)
        for js in sorted(STUDIO_V2_DIR.rglob("*.js")):
            proc = subprocess.run([node, "--check", str(js)], capture_output=True, text=True, timeout=10)
            self.assertEqual(proc.returncode, 0, f"node --check failed on {js.name}:\n{proc.stderr}")

        # Verify zero stray "Send Turn" buttons on the text chat stage, and "Test Voice Output" lives inside Audio Settings popover (not center orb stage)
        html_src = (STUDIO_V2_DIR / "index.html").read_text(encoding="utf-8")
        chat_stage_block = html_src.split('id="voice-stage"', 1)[0]
        self.assertNotIn("Send Turn", chat_stage_block)
        voice_center_block = html_src.split('class="voice-center"', 1)[1].split('id="voice-settings-popover"', 1)[0]
        self.assertNotIn('id="btn-voice-test-mouth"', voice_center_block)
        voice_popover_block = html_src.split('id="voice-settings-popover"', 1)[1].split('class="voice-dock"', 1)[0]
        self.assertIn('id="btn-voice-test-mouth"', voice_popover_block)

        # Runtime Node.js verification: closure token isolation, Elo math, Blind masking, link badges, 8 themes, Wave A.5 voice prefs
        api_uri = (STUDIO_V2_DIR / "modules" / "api_client.js").resolve().as_uri()
        elo_uri = (STUDIO_V2_DIR / "modules" / "arena_elo.js").resolve().as_uri()
        pipe_uri = (STUDIO_V2_DIR / "modules" / "pipeline_topology.js").resolve().as_uri()
        theme_uri = (STUDIO_V2_DIR / "modules" / "theme_manager.js").resolve().as_uri()
        utils_uri = (STUDIO_V2_DIR / "modules" / "utils.js").resolve().as_uri()
        script = f"""
        globalThis.window = {{ __STUDIO_HUMAN_TOKEN__: "secret-test-token-123" }};
        const apiMod = await import({json.dumps(api_uri)});
        if (apiMod.getHumanToken() !== "secret-test-token-123") {{
          throw new Error("Token not captured into closure");
        }}
        if ("__STUDIO_HUMAN_TOKEN__" in globalThis.window) {{
          throw new Error("Token was NOT deleted from window!");
        }}
        delete globalThis.window;

        const eloMod = await import({json.dumps(elo_uri)});
        const u1 = eloMod.computeEloUpdate(1500, 1500, "A");
        if (u1.newA !== 1516 || u1.newB !== 1484) throw new Error("Bad Elo update: " + JSON.stringify(u1));
        const masked = eloMod.maskArenaMetricsForBlind(
          {{ ttft_ms: 18, tok_per_s: 90, cached_tokens: 12000, retcon_excised_count: 3 }},
          {{ blindMode: true, revealed: false }}
        );
        if (!masked.masked || masked.ttft !== "Hidden" || masked.cached !== "Hidden" || masked.retcon !== "Hidden") {{
          throw new Error("Blind mode failed to mask metrics: " + JSON.stringify(masked));
        }}
        const revealed = eloMod.maskArenaMetricsForBlind(
          {{ ttft_ms: 18, tok_per_s: 90, cached_tokens: 12000, retcon_excised_count: 3 }},
          {{ blindMode: true, revealed: true }}
        );
        if (revealed.masked || revealed.cached !== "12,000" || revealed.retcon !== "3") {{
          throw new Error("Reveal failed: " + JSON.stringify(revealed));
        }}
        const rcpt = eloMod.buildArenaReceiptV2({{
          roundId: "r1",
          maxTokens: 4096,
          laneA: {{ config: {{ policy: "legacy" }}, turns: [{{ role: "assistant", receipt: {{ completion_tokens: 50, think_tokens: 10, cutoff: false }} }}] }},
          laneB: {{ config: {{ policy: "kv_os" }}, turns: [{{ role: "assistant", receipt: {{ completion_tokens: 80, think_tokens: 20, cutoff: true }} }}] }},
        }});
        if (rcpt.schema !== "kvdeck.arena.receipt.v2" || rcpt.max_tokens_allowance !== 65536) {{
          throw new Error("Receipt floor failed: " + JSON.stringify(rcpt));
        }}
        if (rcpt.telemetry_summary.MeanGen !== 80 || rcpt.telemetry_summary.MaxGen !== 100 || rcpt.telemetry_summary.Cutoffs !== 1) {{
          throw new Error("Telemetry summary mismatch: " + JSON.stringify(rcpt.telemetry_summary));
        }}

        const pipeMod = await import({json.dumps(pipe_uri)});
        if (pipeMod.classifyLinkBadge("neural_link").dotClass !== "link-neural") throw new Error("Bad neural badge");
        if (pipeMod.classifyLinkBadge("tts_pipeline").dotClass !== "link-tts") throw new Error("Bad tts badge");
        if (pipeMod.classifyLinkBadge("affect_linked_tts").dotClass !== "link-affect") throw new Error("Bad affect badge");
        if (pipeMod.classifyLinkBadge("off").dotClass !== "link-off") throw new Error("Bad off badge");

        const themeMod = await import({json.dumps(theme_uri)});
        if (themeMod.STUDIO_THEMES.length !== 8 || !themeMod.VALID_THEME_IDS.has("archmage-dark") || !themeMod.VALID_THEME_IDS.has("hc-light")) {{
          throw new Error("Expected 8 WCAG themes");
        }}
        if (themeMod.getShowVoiceTranscript() !== true) {{
          throw new Error("showVoiceTranscript must default to true");
        }}

        const utilsMod = await import({json.dumps(utils_uri)});
        const liveBase = {{
          voiceSessionReady: {{
            direct_audio_brain_ready: true,
            mouth_ready: true,
            live_neural_verified: true,
            per_organ_modes: {{ ear: "live_neural", brain: "live_neural", mouth: "live_neural" }},
          }},
          orbState: "listening",
        }};
        if (utilsMod.resolveVoiceOrbPresentation({{ ...liveBase, echoMode: "full_duplex_aec" }}).showSendTurn !== false) {{
          throw new Error("showSendTurn must be false in full_duplex_aec");
        }}
        if (utilsMod.resolveVoiceOrbPresentation({{ ...liveBase, echoMode: "half_duplex_mute" }}).showSendTurn !== false) {{
          throw new Error("showSendTurn must be false in half_duplex_mute");
        }}
        if (utilsMod.resolveVoiceOrbPresentation({{ ...liveBase, echoMode: "push_to_talk" }}).showSendTurn !== true) {{
          throw new Error("showSendTurn must be true in push_to_talk");
        }}
        console.log("WAVE_A_NODE_OK");
        """
        proc = subprocess.run([node, "--input-type=module", "-e", script], capture_output=True, text=True, timeout=10)
        self.assertEqual(proc.returncode, 0, f"Wave A Node check failed:\n{proc.stderr}")
        self.assertIn("WAVE_A_NODE_OK", proc.stdout)

    def test_wave_a6_adaptive_aec_dsp_delay_erle_rejection_and_double_talk(self) -> None:
        aec_path = STUDIO_V2_DIR / "modules" / "adaptive_aec.js"
        self.assertTrue(aec_path.is_file(), "Missing studio_v2/modules/adaptive_aec.js")
        aec_lines = aec_path.read_text(encoding="utf-8").splitlines()
        self.assertLessEqual(
            len(aec_lines),
            380,
            f"adaptive_aec.js must be <= 380 LOC, got {len(aec_lines)}",
        )

        node = shutil.which("node")
        self.assertIsNotNone(node)
        aec_uri = aec_path.resolve().as_uri()
        dsp_uri = (STUDIO_V2_DIR / "modules" / "audio_dsp.js").resolve().as_uri()
        theme_uri = (STUDIO_V2_DIR / "modules" / "theme_manager.js").resolve().as_uri()

        dsp_script = f"""
        import {{
          createAdaptiveAec,
          formatAecStatusBadge,
          resampleTo16kFloat32,
        }} from {json.dumps(aec_uri)};
        import {{ createEpochSafeAudioReceiver }} from {json.dumps(dsp_uri)};
        import {{
          DEFAULT_VOICE_GREETING_MODE,
          DEFAULT_VOICE_GREETING_TEXT,
          getVoiceGreetingMode,
          getVoiceGreetingText,
          setVoiceGreetingMode,
          setVoiceGreetingText,
        }} from {json.dumps(theme_uri)};

        // Deterministic Mulberry32 PRNG
        function makeRng(seed) {{
          let a = seed >>> 0;
          return () => {{
            a = (a + 0x6D2B79F5) >>> 0;
            let t = Math.imul(a ^ (a >>> 15), 1 | a);
            t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
            return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
          }};
        }}

        // Non-stationary speech-like formant voice waveform
        function synthVoice(nSamples, sr, seed) {{
          const rng = makeRng(seed);
          const out = new Float32Array(nSamples);
          let y1 = 0, y2 = 0;
          for (let i = 0; i < nSamples; i += 1) {{
            const t = i / sr;
            const syl = 0.55 + 0.45 * Math.sin(2 * Math.PI * 3.7 * t + 0.5 * Math.sin(2 * Math.PI * 1.3 * t));
            const f0 = 130 + 55 * Math.sin(2 * Math.PI * 2.1 * t);
            const x = 0.55 * (rng() * 2 - 1) + 0.45 * (0.35 * Math.sin(2 * Math.PI * f0 * t) + 0.25 * Math.sin(2 * Math.PI * 2 * f0 * t));
            const y = 0.25 * x + 1.35 * y1 - 0.65 * y2;
            y2 = y1; y1 = y;
            out[i] = Math.max(-0.9, Math.min(0.9, syl * y * 0.42));
          }}
          return out;
        }}

        const summary = {{ delays: {{}}, rejections: {{}}, doubleTalk: null }};

        // 1. Delay estimation accuracy & ERLE across 45 ms (monitor) and 210 ms (box0-speakers tunnel)
        for (const targetDelayMs of [45, 210]) {{
          const rx = createEpochSafeAudioReceiver({{ defaultSampleRate: 24000, enableSpeakerOutput: false }});
          rx.handleJson({{ type: "session_ready", session_id: "aec_s1", epoch: 1 }});
          rx.handleJson({{ type: "speak_chunk", session_id: "aec_s1", epoch: 1, sample_rate: 24000, is_calibration_greeting: true }});

          const durS = 2.0;
          const far24 = synthVoice(Math.round(durS * 24000), 24000, 1000 + targetDelayMs);
          // Convert far24 to Int16LE binary WS payload and feed through rx.handleBinary()!
          const pcm16 = new Int16Array(far24.length);
          for (let i = 0; i < far24.length; i += 1) {{
            pcm16[i] = Math.max(-32768, Math.min(32767, Math.round(far24[i] * 32767)));
          }}
          rx.handleBinary(pcm16.buffer);

          const far16 = resampleTo16kFloat32(far24, 24000, 16000);
          const dSamp = Math.round((targetDelayMs / 1000) * 16000);
          const mic16 = new Float32Array(far16.length);
          for (let i = 0; i < far16.length; i += 1) {{
            mic16[i] = (i >= dSamp ? 0.6 * far16[i - dSamp] : 0) + (i >= dSamp + 10 ? 0.12 * far16[i - dSamp - 10] : 0);
          }}

          let falseDt = 0;
          for (let off = 0; off + 320 <= mic16.length; off += 320) {{
            const out = rx.processMicFrame(mic16.subarray(off, off + 320));
            if (out.doubleTalk) falseDt += 1;
          }}
          const snap = rx.getSnapshot();
          if (!snap.locked) throw new Error(`Delay ${{targetDelayMs}}ms failed to lock: ` + JSON.stringify(snap));
          if (Math.abs(snap.delayMs - targetDelayMs) > 2.0) {{
            throw new Error(`Delay ${{targetDelayMs}}ms accuracy > 2ms: got ${{snap.delayMs}}`);
          }}
          if (snap.nccPeak < 0.35 || snap.psr < 3.0 || snap.erleDb < 12.0) {{
            throw new Error(`Delay ${{targetDelayMs}}ms failed DSP thresholds: ` + JSON.stringify(snap));
          }}
          if (!snap.calibratedByGreeting) {{
            throw new Error(`Delay ${{targetDelayMs}}ms did not mark calibratedByGreeting`);
          }}
          if (falseDt !== 0) {{
            throw new Error(`Pure echo triggered ${{falseDt}} false double-talk frames at ${{targetDelayMs}}ms`);
          }}
          const badge = formatAecStatusBadge(snap);
          if (!badge.includes("AEC Locked") || !badge.includes("dB ERLE")) {{
            throw new Error("Bad locked AEC badge: " + badge);
          }}
          summary.delays[targetDelayMs] = {{
            delayMs: snap.delayMs,
            nccPeak: snap.nccPeak,
            psr: snap.psr,
            erleDb: snap.erleDb,
          }};
        }}

        // 2. False-lock rejection: uncorrelated voice, white noise, sine click, and periodic hum
        for (const kind of ["uncorrelated_voice", "white_noise", "sine_click", "periodic_hum"]) {{
          const aec = createAdaptiveAec();
          const durS = 1.6;
          const far24 = kind === "periodic_hum"
            ? (() => {{
                const b = new Float32Array(Math.round(durS * 24000));
                for (let i = 0; i < b.length; i += 1) b[i] = 0.4 * Math.sin(2 * Math.PI * 200 * i / 24000);
                return b;
              }})()
            : synthVoice(Math.round(durS * 24000), 24000, 4242);
          const far16 = resampleTo16kFloat32(far24, 24000, 16000);
          const n16 = far16.length;
          let mic16;
          if (kind === "uncorrelated_voice") {{
            mic16 = synthVoice(n16, 16000, 9999);
          }} else if (kind === "white_noise") {{
            const rng = makeRng(777);
            mic16 = new Float32Array(n16);
            for (let i = 0; i < n16; i += 1) mic16[i] = 0.45 * (rng() * 2 - 1);
          }} else if (kind === "sine_click") {{
            mic16 = new Float32Array(n16);
            for (let i = 0; i < n16; i += 1) {{
              mic16[i] = 0.5 * Math.sin(2 * Math.PI * 440 * i / 16000) + (i % 1600 === 0 ? 0.85 : 0);
            }}
          }} else {{
            mic16 = new Float32Array(n16);
            for (let i = 0; i < n16; i += 1) mic16[i] = i >= 800 ? 0.6 * far16[i - 800] : 0;
          }}
          aec.pushFarEnd(far24, 24000);
          for (let off = 0; off + 320 <= n16; off += 320) {{
            aec.processMicFrame(mic16.subarray(off, off + 320));
          }}
          const tel = aec.getTelemetry();
          const wNorm = aec.getWeights().reduce((acc, v) => acc + v * v, 0);
          if (tel.locked || wNorm !== 0) {{
            throw new Error(`False lock or filter poisoning on ${{kind}}: ` + JSON.stringify({{ tel, wNorm }}));
          }}
          summary.rejections[kind] = {{ locked: tel.locked, nccPeak: tel.nccPeak, psr: tel.psr, wNorm }};
        }}

        // 3. Double-talk barge-in pass-through: uncorrelated near-end speech on top of 0.6 * x[n - 180ms]
        {{
          const aec = createAdaptiveAec();
          const durS = 2.0;
          const far24 = synthVoice(Math.round(durS * 24000), 24000, 555);
          const far16 = resampleTo16kFloat32(far24, 24000, 16000);
          const near16 = synthVoice(far16.length, 16000, 888);
          const dSamp = Math.round(0.180 * 16000);
          const dtStart = Math.round(1.2 * 16000);
          const mic16 = new Float32Array(far16.length);
          for (let i = 0; i < far16.length; i += 1) {{
            mic16[i] = (i >= dSamp ? 0.6 * far16[i - dSamp] : 0) + (i >= dtStart ? 0.85 * near16[i] : 0);
          }}
          aec.pushFarEnd(far24, 24000);
          let weightsBefore = null;
          let dtFrames = 0;
          let frozenFrames = 0;
          let num = 0, denS = 0, denE = 0;
          for (let off = 0; off + 320 <= far16.length; off += 320) {{
            if (off === dtStart) weightsBefore = aec.getWeights();
            const out = aec.processMicFrame(mic16.subarray(off, off + 320));
            if (off >= dtStart) {{
              if (out.doubleTalk) dtFrames += 1;
              if (out.weightsFrozen) frozenFrames += 1;
              for (let j = 0; j < 320; j += 1) {{
                const s = 0.85 * near16[off + j];
                const e = out.residual[j];
                num += s * e; denS += s * s; denE += e * e;
              }}
            }}
          }}
          const weightsAfter = aec.getWeights();
          let maxWeightDiff = 0;
          for (let i = 0; i < weightsBefore.length; i += 1) {{
            maxWeightDiff = Math.max(maxWeightDiff, Math.abs(weightsAfter[i] - weightsBefore[i]));
          }}
          const nearCorr = num / Math.sqrt(denS * denE + 1e-12);
          if (dtFrames < 10 || frozenFrames < 10 || maxWeightDiff > 1e-6 || nearCorr < 0.90) {{
            throw new Error("Double-talk freeze/pass-through failed: " + JSON.stringify({{ dtFrames, frozenFrames, maxWeightDiff, nearCorr }}));
          }}
          summary.doubleTalk = {{ dtFrames, frozenFrames, maxWeightDiff, nearCorr: Number(nearCorr.toFixed(4)) }};
        }}

        // 4. Clean untouched pass-through when speaker is silent (unlocked OR after speaker ends)
        {{
          const aecPass = createAdaptiveAec();
          const userSpeech = synthVoice(320, 16000, 31337);
          const outQuiet = aecPass.processMicFrame(userSpeech);
          if (outQuiet.farEndActive || outQuiet.locked || outQuiet.doubleTalk) {{
            throw new Error("Quiet pass-through flags wrong: " + JSON.stringify(outQuiet));
          }}
          for (let i = 0; i < 320; i += 1) {{
            if (outQuiet.residual[i] !== userSpeech[i]) {{
              throw new Error(`Quiet pass-through modified sample ${{i}}: ${{outQuiet.residual[i]}} !== ${{userSpeech[i]}}`);
            }}
          }}
        }}

        // 5. Greeting localStorage prefs + calibrating badge
        const store = new Map();
        globalThis.localStorage = {{
          getItem: (k) => (store.has(k) ? store.get(k) : null),
          setItem: (k, v) => store.set(k, String(v)),
        }};
        if (getVoiceGreetingMode() !== DEFAULT_VOICE_GREETING_MODE || getVoiceGreetingText() !== DEFAULT_VOICE_GREETING_TEXT) {{
          throw new Error("Greeting defaults mismatch");
        }}
        setVoiceGreetingMode("llm_dynamic");
        setVoiceGreetingText("Hey Dylan!");
        if (getVoiceGreetingMode() !== "llm_dynamic" || getVoiceGreetingText() !== "Hey Dylan!") {{
          throw new Error("Greeting localStorage persistence failed");
        }}
        if (formatAecStatusBadge({{ locked: false, calibrating: true }}) !== "Calibrating on greeting…") {{
          throw new Error("Calibrating badge text mismatch");
        }}
        delete globalThis.localStorage;

        console.log("WAVE_A6_AEC_DSP_OK " + JSON.stringify(summary));
        """
        proc = subprocess.run([node, "--input-type=module", "-e", dsp_script], capture_output=True, text=True, timeout=15)
        self.assertEqual(proc.returncode, 0, f"Wave A.6 AEC DSP Node test failed:\n{proc.stderr}")
        self.assertIn("WAVE_A6_AEC_DSP_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()

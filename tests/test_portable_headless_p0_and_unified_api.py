"""Comprehensive Verification Suite for Codex Astra 6.3 Remaining P0s & Unified Portable Headless API.

Covers (100% CPU-ONLY, `-W error` clean):
  - P0.6  : Scoped authorization across private config, swipe snapshots, sidecars/organs, and WS upgrade
            (fail-closed 403 when auth enabled; frictionless local loopback dev mode when no token configured).
  - P0.8  : `ChimeraDaemon.create_direct_audio_session()` real provider descriptors, fail-closed
            `execution_mode` (`live_neural` vs `simulated` / `stub`), and end-to-end `provider_receipt`.
  - P0.9  : `RetconRollbackManager` native device-acknowledged verified rollback (`native_verified`) vs
            `native_acknowledged` vs `metadata_fallback` (`verified=False`).
  - P0.10 : Scoped `ShmBf16AudioSpanWriter` ownership `(session_id, turn_id)` — cancelling/closing Session A
            NEVER frees or corrupts Session B's live `/dev/shm` spans (`0`-leak teardown per session).
  - P0.11 : `studio/chimera_voice_ui.js` binary 24 kHz PCM16 receive & monotonic epoch-safe WS interruption
            targeting exact active `session_id` + dropping stale/foreign frames (verified via Node.js!).
  - P1.6  : `GET /api/studio/capabilities` + `/api/studio/v1/capabilities` operational tier strictly from
            individually verified live capabilities while preserving internal `BackendTier` metadata.
  - P1.4/5: Canonical 4-layer (`00_core / 01_soul / 02_episodic / 03_indexed`) `.kvcore/` translation +
            dedicated soul-only switch (`POST /api/studio/workspace/soul`) preserving `02_episodic` with 0 gen.
  - P1.10/11/13: Unified stream event envelope + bounded durable cursor replay (`?after_cursor` / `Last-Event-ID`)
            + request-level vs effective/acknowledged config (`GET /api/studio/config/effective` + turn receipts).
  - P1.16 : Matched comparison workspace isolation (`POST /api/studio/compare/run`) with explicit cache
            namespaces, independent immutable workspace revisions, and `execution_order="sequential_no_contention"`.
"""
from __future__ import annotations

import asyncio
import http.client
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Iterator, Mapping, Optional
import unittest
import urllib.error
import urllib.request

from kvlink.chimera import (
    ChimeraDaemon,
    DirectAudioSkydiveSession,
    DualMouthAdapter,
    OrganEndpointConfig,
    PlatoEarLaunchConfig,
    RetconRollbackManager,
    ShmBf16AudioSpanWriter,
    audit_direct_audio_hard_rule_8,
)
from kvlink.studio.adapters import (
    BackendCapability,
    BackendTier,
    DEFAULT_THINKING_MAX_TOKENS,
    MIN_THINKING_MAX_TOKENS,
    OpenAIFallbackAdapter,
)
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.memory_core import create_core
from kvlink.studio.portable_api import (
    UnifiedEventJournal,
    export_canonical_kvcore_bundle,
    import_canonical_kvcore_bundle,
    normalize_event_kind,
)
from kvlink.studio.server import StudioHTTPServer

REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeAdapter(OpenAIFallbackAdapter):
    """Deterministic zero-GPU adapter supporting configurable BackendTier & live capabilities."""

    def __init__(
        self,
        *,
        tier: BackendTier = BackendTier.TEXT_API,
        live: bool = True,
        native_kv_bricks: bool = False,
        supports_offload: bool = False,
        supports_sigkv: bool = False,
        has_oracle: bool = False,
        n_ctx: Optional[int] = 131_072,
    ) -> None:
        super().__init__(base_url="http://127.0.0.1:18099", default_model="Qwen4-35B-A3B")
        self.name = f"fake_{tier.value}"
        self._tier = tier
        self._live = live
        self._native_kv = native_kv_bricks
        self._offload = supports_offload
        self._sigkv = supports_sigkv
        self._has_oracle = has_oracle
        self.n_ctx = n_ctx
        self.calls: list[dict[str, Any]] = []
        self.extract_calls: list[str] = []

    def capability(self) -> BackendCapability:
        return BackendCapability(
            tier=self._tier,
            adapter_name=self.name,
            native_kv_bricks=self._native_kv,
            supports_kv_offload=self._offload,
            supports_cuda_gdn_ortho=self._native_kv,
            supports_inline_brick_ids=self._native_kv,
            supports_oracle_escalation=self._has_oracle,
            is_thinking_model=True,
            default_max_tokens=DEFAULT_THINKING_MAX_TOKENS,
            min_max_tokens=MIN_THINKING_MAX_TOKENS,
        )

    def capabilities(self) -> dict[str, Any]:
        return {
            "adapter": self.name,
            "native_kv_bricks": self._native_kv,
            "offload_bricks": self._offload,
            "sigkv": self._sigkv,
            "supports_oracle_escalation": self._has_oracle,
            "n_ctx": self.n_ctx,
        }

    def health(self) -> dict[str, Any]:
        return {
            "live": self._live,
            "adapter": self.name,
            "model_id": self.default_model,
            "n_ctx": self.n_ctx,
            "capabilities": self.capabilities(),
        }

    def extract_brick(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        bid = str(kwargs.get("brick_id") or (args[0] if args else "b"))
        self.extract_calls.append(bid)
        return super().extract_brick(*args, **kwargs)

    def stream_completion(
        self,
        model_id: str,
        messages: list[dict[str, Any]],
        checkpoint_id: Optional[str] = None,
        tail_only: bool = False,
        max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
        **_kw: Any,
    ) -> Iterator[dict[str, Any]]:
        self.calls.append(
            {
                "model_id": model_id,
                "checkpoint_id": checkpoint_id,
                "tail_only": tail_only,
                "max_tokens": max_tokens,
                "n_messages": len(messages),
            }
        )
        yield {"type": "ttft", "ttft_ms": 11.5}
        yield {"type": "content", "delta": f"ok:{'kv' if checkpoint_id else 'flat'}"}
        yield {
            "type": "done",
            "ttft_ms": 11.5,
            "wall_s": 0.02,
            "prompt_tokens": 128,
            "cached_tokens": 64 if checkpoint_id else 0,
            "completion_tokens": 12,
            "decode_tps": 90.0,
            "cutoff": False,
        }


def _start_studio_server(
    tmp_dir: Path,
    *,
    adapter: Any = None,
    human_token: Optional[str] = None,
    require_auth: Optional[bool] = None,
) -> tuple[StudioHTTPServer, int, str]:
    ws = tmp_dir / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "src").mkdir(exist_ok=True)
    (ws / "src" / "app.py").write_text("def greet():\n    return 'hello'\n", encoding="utf-8")

    guardrails = GuardrailsEngine(
        workspace_root=ws,
        human_token=human_token,
        audit_path=tmp_dir / "audit.jsonl",
    )
    kernel = StudioKernel(
        workspace_root=ws,
        adapter=adapter or _FakeAdapter(tier=BackendTier.TEXT_API, live=True),
        guardrails=guardrails,
        state_dir=tmp_dir / "state",
        studio_ui_dir=REPO_ROOT / "studio",
        auto_persist=False,
    )
    srv = StudioHTTPServer(
        ("127.0.0.1", 0),
        kernel,
        chimera_mode="loopback_echo",
        require_auth=require_auth,
    )
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, port, guardrails.human_token


def _http_json(
    port: int,
    method: str,
    path: str,
    *,
    body: Optional[dict[str, Any]] = None,
    token: Optional[str] = None,
    use_bearer: bool = False,
    origin: Optional[str] = None,
) -> tuple[int, dict[str, Any]]:
    url = f"http://127.0.0.1:{port}{path}"
    headers: dict[str, str] = {"Host": f"127.0.0.1:{port}"}
    if token:
        if use_bearer:
            headers["Authorization"] = f"Bearer {token}"
        else:
            headers["X-Studio-Human-Token"] = token
    if origin is not None:
        headers["Origin"] = origin
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            parsed = {"raw": raw}
        return exc.code, parsed


# ---------------------------------------------------------------------------
# P0.6 — Scoped Authorization on Private Config, Snapshots, Sidecars, Organs & WS
# ---------------------------------------------------------------------------


class TestP06ScopedAuthorization(unittest.TestCase):
    def test_protected_get_and_ws_fail_closed_when_auth_enabled(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            srv, port, token = _start_studio_server(Path(td))
            try:
                # Commit a swipe snapshot first with valid human auth
                c_c, _ = _http_json(
                    port,
                    "POST",
                    "/api/studio/snapshots/commit",
                    body={"message_id": "m1", "swipe_index": 0, "state": {"secret_note": "private"}},
                    token=token,
                )
                self.assertEqual(c_c, 200)

                protected_paths = [
                    "/api/studio/config",
                    "/api/studio/config/effective",
                    "/api/studio/sidecars/config",
                    "/api/studio/snapshots?message_id=m1&swipe_index=0",
                    "/api/studio/core/layers",
                    "/api/studio/chimera/status",
                    "/api/studio/chimera/config",
                    "/api/studio/chimera/organs",
                    "/api/studio/chimera/telemetry",
                    "/api/studio/chimera/flare_audio/health",
                    "/api/studio/chimera/lora",
                    "/ws/studio/chimera/direct_audio",
                ]
                for p in protected_paths:
                    # 1. Missing token -> 403 fail-closed
                    code_no, body_no = _http_json(port, "GET", p)
                    self.assertEqual(code_no, 403, f"Unauthenticated GET {p} should return 403, got {code_no}")
                    self.assertEqual(body_no.get("code"), "HUMAN_PRINCIPAL_REQUIRED")

                    # 2. Forged token -> 403 fail-closed
                    code_bad, _ = _http_json(port, "GET", p, token="forged_token_xyz")
                    self.assertEqual(code_bad, 403, f"Forged token GET {p} should return 403")

                    # 3. Valid token narrowed via ?actor=agent -> 403 fail-closed
                    sep = "&" if "?" in p else "?"
                    code_ag, _ = _http_json(port, "GET", f"{p}{sep}actor=agent", token=token)
                    self.assertEqual(code_ag, 403, f"Agent-narrowed GET {p} should return 403")

                    # 4. Disallowed Origin -> 403 even with valid token
                    code_org, _ = _http_json(port, "GET", p, token=token, origin="https://evil.example")
                    self.assertEqual(code_org, 403, f"Cross-origin GET {p} should return 403")

                # 5. Valid X-Studio-Human-Token & Authorization: Bearer succeed
                for p in protected_paths[:-1]:
                    c_ok, _ = _http_json(port, "GET", p, token=token)
                    self.assertEqual(c_ok, 200, f"Human GET {p} failed with {c_ok}")
                c_bearer, eff = _http_json(port, "GET", "/api/studio/config/effective", token=token, use_bearer=True)
                self.assertEqual(c_bearer, 200)
                self.assertTrue(eff["ok"])

                # 6. Raw WebSocket upgrade rejected without token, accepted with ?token=<token>
                async def _check_ws_auth() -> None:
                    import websockets

                    with self.assertRaises(Exception):
                        async with websockets.connect(
                            f"ws://127.0.0.1:{port}/ws/studio/chimera/direct_audio"
                        ):
                            pass

                    async with websockets.connect(
                        f"ws://127.0.0.1:{port}/ws/studio/chimera/direct_audio?token={token}"
                    ) as ws:
                        ready = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
                        self.assertEqual(ready["type"], "session_ready")
                        self.assertIn("provider_receipt", ready)

                asyncio.run(_check_ws_auth())
            finally:
                srv.shutdown()
                srv.server_close()

    def test_loopback_dev_mode_allows_unauthenticated_when_no_token_configured(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            srv, port, token = _start_studio_server(Path(td), human_token="", require_auth=False)
            try:
                self.assertEqual(token, "")
                c_cfg, cfg = _http_json(port, "GET", "/api/studio/config")
                self.assertEqual(c_cfg, 200)
                self.assertTrue(cfg["ok"])
                c_org, org = _http_json(port, "GET", "/api/studio/chimera/organs")
                self.assertEqual(c_org, 200)
                self.assertTrue(org["ok"])
                # Explicit ?actor=agent still fails closed even in loopback dev mode
                c_ag, _ = _http_json(port, "GET", "/api/studio/sidecars/config?actor=agent")
                self.assertEqual(c_ag, 403)
            finally:
                srv.shutdown()
                srv.server_close()


# ---------------------------------------------------------------------------
# P0.8 — Real Provider Descriptors, Explicit execution_mode & End-to-End Receipts
# ---------------------------------------------------------------------------


class TestP08ChimeraProvidersAndExecutionMode(unittest.TestCase):
    def test_stub_and_simulated_sessions_never_claim_live_neural(self) -> None:
        daemon = ChimeraDaemon(mode="loopback_echo")
        # Attempting to force execution_mode_override="live_neural" must fail-closed!
        sess = daemon.create_direct_audio_session(execution_mode_override="live_neural")
        self.assertEqual(sess.execution_mode, "stub")
        self.assertFalse(sess.live_neural_verified)
        ready = sess.build_session_ready_payload()
        self.assertEqual(ready["execution_mode"], "stub")
        self.assertFalse(ready["live_neural_verified"])
        self.assertEqual(set(ready["provider_descriptors"].keys()), {"ear", "reflex", "brain", "memory", "mouth", "world"})

        async def _run_turn() -> dict[str, Any]:
            try:
                await sess.commit_utterance(wait_for_completion=True)
                return sess.turn_history[-1]
            finally:
                await sess.close()

        summary = asyncio.run(_run_turn())
        self.assertEqual(summary["execution_mode"], "stub")
        self.assertFalse(summary["live_neural_verified"])
        rcpt = summary["provider_receipt"]
        self.assertEqual(rcpt["schema"], "kvdeck.chimera.provider_receipt.v1")
        self.assertTrue(rcpt["providers"]["brain"]["scripted_fallback"])
        self.assertTrue(rcpt["providers"]["mouth"]["synthetic_audio"])

    def test_fully_live_neural_providers_emit_verified_live_neural_receipt(self) -> None:
        daemon = ChimeraDaemon(
            mode="live",
            endpoints=OrganEndpointConfig(
                reflex_url="http://127.0.0.1:18102/reflex",
                mouth_url="http://127.0.0.1:18103/mouth",
            ),
            flare_audio_enabled=True,
        )
        daemon.ear_bridge.checkpoint_path = "platoear_v5_live.safetensors"

        async def _live_brain(ctx: dict[str, Any]) -> dict[str, Any]:
            return {
                "ok": True,
                "scripted_fallback": False,
                "brain_mode": "live_neural",
                "provider_id": "flare-qwen4-35b-audio",
                "max_tokens": ctx["max_tokens"],
                "content": "<think>Live direct neural audio span received.</think><say>Live response ready.</say>",
                "token_ids": [1, 2, 3],
                "tool_calls": [],
            }

        _live_brain.is_live_neural = True  # type: ignore[attr-defined]

        def _live_mouth(_text: str, _meta: dict[str, Any]) -> list[bytes]:
            return [b"\x10\x01" * 240]

        sess = daemon.create_direct_audio_session(
            brain_turn_fn=_live_brain,
            live_mouth_synth_fn=_live_mouth,
        )
        self.assertEqual(sess.execution_mode, "live_neural")
        self.assertTrue(sess.live_neural_verified)

        async def _run_turn() -> dict[str, Any]:
            try:
                await sess.commit_utterance(wait_for_completion=True)
                return sess.turn_history[-1]
            finally:
                await sess.close()

        summary = asyncio.run(_run_turn())
        self.assertEqual(summary["execution_mode"], "live_neural")
        self.assertTrue(summary["live_neural_verified"])
        self.assertFalse(summary["provider_receipt"]["providers"]["mouth"]["synthetic_audio"])
        self.assertFalse(summary["provider_receipt"]["providers"]["brain"]["scripted_fallback"])


# ---------------------------------------------------------------------------
# P0.9 — RetconRollbackManager Native Device Ack vs Metadata Fallback
# ---------------------------------------------------------------------------


class TestP09RetconRollbackProvenance(unittest.TestCase):
    def test_offline_manager_reports_metadata_fallback_unverified(self) -> None:
        mgr = RetconRollbackManager()
        snap = mgr.capture_pre_turn_snapshot(session_id="s1", turn_id=1)
        self.assertEqual(snap.capture_mode, "metadata_fallback")
        self.assertFalse(snap.device_acknowledged)
        mgr.advance_in_flight_generation(generated_tokens=20)
        ev = mgr.restore_pre_turn_snapshot(snap.snapshot_id)
        self.assertEqual(ev["rollback_mode"], "metadata_fallback")
        self.assertFalse(ev["verified"])
        self.assertFalse(ev["device_acknowledged"])
        self.assertEqual(ev["acknowledged_recurrent_layers"], 0)
        self.assertEqual(ev["badge_label"], "Local simulation")

    def test_native_ack_without_validation_vs_mismatch_vs_full_verified(self) -> None:
        # Case 1: device_acknowledged=True without state_validated -> native_acknowledged (verified=False!)
        def _ack_only(_path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            return 200, {
                "ok": True,
                "backend": "flare_cuda_gdn30",
                "device_acknowledged": True,
                "acknowledged_recurrent_layers": 30,
                "state_validated": False,
            }

        mgr_ack = RetconRollbackManager(snapshot_transport_fn=_ack_only)
        s1 = mgr_ack.capture_pre_turn_snapshot(session_id="s1", turn_id=1)
        r1 = mgr_ack.restore_pre_turn_snapshot(s1.snapshot_id)
        self.assertEqual(r1["rollback_mode"], "native_acknowledged")
        self.assertFalse(r1["verified"])
        self.assertTrue(r1["device_acknowledged"])
        self.assertEqual(r1["acknowledged_recurrent_layers"], 30)

        # Case 2: device claims state_validated=True BUT returns wrong KV token position -> fails validation!
        def _mismatch(_path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            return 200, {
                "ok": True,
                "backend": "flare_cuda_gdn30",
                "device_acknowledged": True,
                "acknowledged_recurrent_layers": 30,
                "state_validated": True,
                "restored_kv_token_pos": int(body.get("kv_token_pos", 0)) + 999,
            }

        mgr_bad = RetconRollbackManager(snapshot_transport_fn=_mismatch)
        s2 = mgr_bad.capture_pre_turn_snapshot(session_id="s2", turn_id=1)
        r2 = mgr_bad.restore_pre_turn_snapshot(s2.snapshot_id)
        self.assertFalse(r2["verified"])
        self.assertEqual(r2["rollback_mode"], "native_acknowledged")

        # Case 3: full native device ack + independent state validation matching pos & digest -> native_verified!
        def _verified(_path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            return 200, {
                "ok": True,
                "backend": "flare_cuda_gdn30",
                "device_acknowledged": True,
                "acknowledged_recurrent_layers": 30,
                "state_validated": True,
                "restored_kv_token_pos": body["kv_token_pos"],
                "restored_gdn_state_digest": body["gdn_state_digest"],
            }

        mgr_ok = RetconRollbackManager(snapshot_transport_fn=_verified)
        s3 = mgr_ok.capture_pre_turn_snapshot(session_id="s3", turn_id=1)
        mgr_ok.advance_in_flight_generation(generated_tokens=42)
        r3 = mgr_ok.restore_pre_turn_snapshot(s3.snapshot_id)
        self.assertEqual(r3["rollback_mode"], "native_verified")
        self.assertTrue(r3["verified"])
        self.assertTrue(r3["device_acknowledged"])
        self.assertTrue(r3["state_validated"])
        self.assertEqual(r3["badge_label"], "Native restore verified")


# ---------------------------------------------------------------------------
# P0.10 — Scoped ShmBf16AudioSpanWriter Ownership `(session_id, turn_id)`
# ---------------------------------------------------------------------------


class TestP010ScopedShmOwnership(unittest.TestCase):
    def test_cancelling_session_a_never_frees_session_b_spans(self) -> None:
        writer = ShmBf16AudioSpanWriter(expected_hidden_size=8)
        payload_a = b"\x00\x3f" * (4 * 8)
        payload_b1 = b"\x80\x3f" * (4 * 8)
        payload_b2 = b"\x00\x40" * (4 * 8)

        lease_a = writer.stage_span(payload_a, num_tokens=4, session_id="sess_A", turn_id=1)
        lease_b1 = writer.stage_span(payload_b1, num_tokens=4, session_id="sess_B", turn_id=1)
        lease_b2 = writer.stage_span(payload_b2, num_tokens=4, session_id="sess_B", turn_id=2)

        try:
            self.assertEqual(writer.active_count(session_id="sess_A"), 1)
            self.assertEqual(writer.active_count(session_id="sess_B"), 2)

            # Cancel/teardown Session A via DirectAudioSkydiveSession -> ONLY Session A cleaned!
            sess_a = DirectAudioSkydiveSession(session_id="sess_A", shm_writer=writer)
            barge = asyncio.run(sess_a.handle_barge_in(reason="user_interrupt_a"))
            self.assertEqual(barge["active_shm_spans"], 0)
            self.assertEqual(barge["total_writer_shm_spans"], 2)
            self.assertTrue(barge["shm_cleanup"]["cleanup_verified"])
            self.assertEqual(barge["shm_cleanup"]["foreign_spans_untouched"], 2)

            self.assertFalse(Path(lease_a.shm_path).exists())
            self.assertTrue(Path(lease_b1.shm_path).exists())
            self.assertTrue(Path(lease_b2.shm_path).exists())

            # Closing Session A again leaves Session B completely intact
            asyncio.run(sess_a.close())
            self.assertTrue(Path(lease_b1.shm_path).exists())
            self.assertTrue(Path(lease_b2.shm_path).exists())

            # Turn-scoped cleanup on Session B turn 1 preserves Session B turn 2
            t1_clean = writer.cleanup_session("sess_B", turn_id=1, reason="turn1_done")
            self.assertTrue(t1_clean["cleanup_verified"])
            self.assertFalse(Path(lease_b1.shm_path).exists())
            self.assertTrue(Path(lease_b2.shm_path).exists())

            # Full Session B cleanup verifies 0 leaks
            b_clean = writer.cleanup_session("sess_B", reason="session_b_close")
            self.assertTrue(b_clean["cleanup_verified"])
            self.assertEqual(b_clean["owned_active_spans"], 0)
            self.assertEqual(writer.active_count(), 0)
            self.assertFalse(Path(lease_b2.shm_path).exists())
        finally:
            writer.cleanup_all()


# ---------------------------------------------------------------------------
# P0.11 — chimera_voice_ui.js Binary PCM16 Receive & Epoch-Safe Interruption
# ---------------------------------------------------------------------------


class TestP011VoiceUiBinaryReceiveAndEpochInterruption(unittest.TestCase):
    def test_node_epoch_safe_binary_audio_receiver_and_barge_in(self) -> None:
        node = shutil.which("node")
        if not node:
            self.skipTest("node binary not available")

        voice_js = (REPO_ROOT / "studio" / "chimera_voice_ui.js").resolve().as_uri()
        script = f"""
        import {{ pcm16BytesToFloat32, createEpochSafeAudioReceiver }} from {json.dumps(voice_js)};

        const played = [];
        const stopped = [];
        const dropped = [];
        const rx = createEpochSafeAudioReceiver({{
          defaultSampleRate: 24000,
          onPlayPcm: (samples, meta) => played.push({{ len: samples.length, ...meta }}),
          onStopPlayback: (info) => stopped.push(info),
          onDropStale: (info) => dropped.push(info),
        }});

        // 1. Session ready binds exact WS session_id & initial epoch
        rx.handleJsonMessage({{ type: "session_ready", session_id: "ws_sess_42", epoch: 1 }});
        rx.handleJsonMessage({{ type: "speak_chunk", session_id: "ws_sess_42", turn_id: 1, epoch: 1, sample_rate: 24000 }});

        // 2. Binary PCM16 mouth frame is decoded and played (NOT discarded!)
        const pcm = new Int16Array([0, 16384, -16384, 32767]);
        const r1 = rx.handleBinaryFrame(pcm.buffer);
        if (!r1.accepted || played.length !== 1 || played[0].len !== 4 || played[0].sessionId !== "ws_sess_42") {{
          throw new Error("Binary PCM16 frame was not accepted: " + JSON.stringify({{ r1, played }}));
        }}

        // 3. Barge-in targets exact active WS session_id + monotonic epoch
        const intr = rx.buildInterruptPayload("user_spoke");
        if (intr.type !== "barge_in" || intr.session_id !== "ws_sess_42" || intr.epoch <= 1) {{
          throw new Error("Invalid interrupt payload: " + JSON.stringify(intr));
        }}
        if (stopped.length !== 1) throw new Error("Playback not stopped on interrupt");

        // 4. Stale binary audio frame from cancelled epoch 1 MUST be dropped!
        rx.handleJsonMessage({{ type: "speak_chunk", session_id: "ws_sess_42", turn_id: 1, epoch: 1 }});
        const rStale = rx.handleBinaryFrame(pcm.buffer);
        if (rStale.accepted || rStale.reason !== "stale_epoch") {{
          throw new Error("Stale epoch chunk was not dropped: " + JSON.stringify(rStale));
        }}

        // 5. Foreign session frame MUST be dropped!
        const rForeign = rx.handleBinaryFrame(pcm.buffer, {{ sessionId: "other_sess_99", epoch: 99 }});
        if (rForeign.accepted || rForeign.reason !== "foreign_session") {{
          throw new Error("Foreign session frame not dropped: " + JSON.stringify(rForeign));
        }}

        // 6. New turn with epoch > interrupt epoch resumes playback cleanly
        const nextEpoch = intr.epoch + 1;
        rx.handleJsonMessage({{ type: "snapshot_status", session_id: "ws_sess_42", epoch: nextEpoch }});
        rx.handleJsonMessage({{ type: "speak_chunk", session_id: "ws_sess_42", turn_id: 2, epoch: nextEpoch }});
        const rFresh = rx.handleBinaryFrame(pcm.buffer);
        if (!rFresh.accepted || played.length !== 2 || played[1].epoch !== nextEpoch) {{
          throw new Error("Fresh epoch frame failed: " + JSON.stringify({{ rFresh, played }}));
        }}

        console.log("P0_11_NODE_EPOCH_OK");
        """
        proc = subprocess.run([node, "--input-type=module", "-e", script], capture_output=True, text=True, timeout=10)
        self.assertEqual(proc.returncode, 0, f"Node P0.11 test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        self.assertIn("P0_11_NODE_EPOCH_OK", proc.stdout)

    def test_server_ignores_barge_in_for_foreign_session_id(self) -> None:
        sess = DirectAudioSkydiveSession(session_id="ws_sess_alpha")
        res = asyncio.run(
            sess.handle_control_message({"type": "barge_in", "session_id": "ws_sess_beta", "epoch": 3})
        )
        self.assertEqual(res["type"], "barge_in_ignored")
        self.assertEqual(res["reason"], "session_id_mismatch")
        asyncio.run(sess.close())


# ---------------------------------------------------------------------------
# P1.6 — Operational Capabilities Discovery (`GET /api/studio/capabilities`)
# ---------------------------------------------------------------------------


class TestP16CapabilitiesDiscovery(unittest.TestCase):
    def test_operational_tiers_computed_strictly_from_verified_live_capabilities(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 1. Tier 0 HTTP adapter
            srv0, port0, tok0 = _start_studio_server(
                Path(td) / "t0",
                adapter=_FakeAdapter(tier=BackendTier.TEXT_API, live=True, native_kv_bricks=False),
            )
            try:
                c, caps = _http_json(port0, "GET", "/api/studio/capabilities", token=tok0)
                self.assertEqual(c, 200)
                self.assertEqual(caps["schema"], "kvdeck.capabilities.v1")
                self.assertEqual(caps["operational_tier"], "tier_0_http")
                self.assertEqual(caps["operational_tier_level"], 0)
                self.assertEqual(caps["deployment"]["adapter_tier"], "text_api")
                self.assertTrue(caps["features"]["memory.core"]["verified"])
                self.assertTrue(caps["features"]["memory.search"]["verified"])
                self.assertEqual(caps["features"]["kv.native_mount"]["state"], "unsupported")
                self.assertFalse(caps["features"]["audio.direct"]["verified"])

                # /api/studio/v1/capabilities alias matches
                c_v1, caps_v1 = _http_json(port0, "GET", "/api/studio/v1/capabilities", token=tok0)
                self.assertEqual(c_v1, 200)
                self.assertEqual(caps_v1["operational_tier"], "tier_0_http")
            finally:
                srv0.shutdown()
                srv0.server_close()

            # 2. Offline KV_NATIVE adapter MUST stay tier_0_http (never falsely claim tier_1!)
            srv_off, port_off, tok_off = _start_studio_server(
                Path(td) / "t_off",
                adapter=_FakeAdapter(tier=BackendTier.KV_NATIVE, live=False, native_kv_bricks=True, supports_offload=True),
            )
            try:
                c, caps = _http_json(port_off, "GET", "/api/studio/capabilities", token=tok_off)
                self.assertEqual(c, 200)
                self.assertEqual(caps["operational_tier"], "tier_0_http")
                self.assertEqual(caps["deployment"]["adapter_tier"], "kv_native")
                self.assertFalse(caps["features"]["kv.native_mount"]["verified"])
            finally:
                srv_off.shutdown()
                srv_off.server_close()

            # 3. Live KV_NATIVE adapter -> tier_1_native_kv (and tier_2 when audio+rollback verified!)
            srv1, port1, tok1 = _start_studio_server(
                Path(td) / "t1",
                adapter=_FakeAdapter(
                    tier=BackendTier.KV_NATIVE,
                    live=True,
                    native_kv_bricks=True,
                    supports_offload=True,
                    supports_sigkv=True,
                ),
            )
            try:
                c, caps = _http_json(port1, "GET", "/api/studio/capabilities", token=tok1)
                self.assertEqual(c, 200)
                self.assertEqual(caps["operational_tier"], "tier_1_native_kv")
                self.assertEqual(caps["operational_tier_level"], 1)
                self.assertTrue(caps["features"]["kv.native_mount"]["verified"])
                self.assertTrue(caps["features"]["kv.offload.ram"]["verified"])
                self.assertTrue(caps["features"]["kv.sigkv"]["verified"])
                # Simulated Chimera MUST NOT promote to tier_2!
                self.assertFalse(caps["features"]["audio.gdn_restore"]["verified"])

                # Now wire live neural Chimera + device-verified rollback -> promotes cleanly to tier_2!
                def _verified_rb(_p: str, b: dict[str, Any]) -> tuple[int, dict[str, Any]]:
                    return 200, {
                        "ok": True,
                        "backend": "flare_cuda_gdn30",
                        "device_acknowledged": True,
                        "acknowledged_recurrent_layers": 30,
                        "state_validated": True,
                        "restored_kv_token_pos": b["kv_token_pos"],
                        "restored_gdn_state_digest": b["gdn_state_digest"],
                    }

                srv1.chimera.mode = "live"
                srv1.chimera._flare_audio_enabled = True
                srv1.chimera.endpoints = OrganEndpointConfig(
                    ear_url="http://127.0.0.1:18101/ear",
                    reflex_url="http://127.0.0.1:18102/reflex",
                    mouth_url="http://127.0.0.1:18103/mouth",
                )
                srv1.chimera.rollback_manager = RetconRollbackManager(snapshot_transport_fn=_verified_rb)
                sh = srv1.chimera.rollback_manager.capture_pre_turn_snapshot(session_id="s_t2", turn_id=1)
                srv1.chimera.rollback_manager.restore_pre_turn_snapshot(sh.snapshot_id)

                c2, caps2 = _http_json(port1, "GET", "/api/studio/capabilities", token=tok1)
                self.assertEqual(c2, 200)
                self.assertEqual(caps2["operational_tier"], "tier_2_direct_neural_audio")
                self.assertEqual(caps2["operational_tier_level"], 2)
                self.assertTrue(caps2["features"]["audio.direct"]["verified"])
                self.assertTrue(caps2["features"]["audio.gdn_restore"]["verified"])
            finally:
                srv1.shutdown()
                srv1.server_close()


# ---------------------------------------------------------------------------
# P1.4 & P1.5 — Canonical 4-Layer `.kvcore/` Translation & Soul-Only Swap
# ---------------------------------------------------------------------------


class TestP14AndP15CanonicalFourLayerAndSoulSwap(unittest.TestCase):
    def test_canonical_four_layer_api_and_bundle_roundtrip_and_soul_only_swap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            adapter = _FakeAdapter(tier=BackendTier.TEXT_API, live=True)
            srv, port, token = _start_studio_server(Path(td), adapter=adapter)
            try:
                # 1. Seed 02_episodic with causal history + lessons
                core = srv.kernel.sync_active_memory_core()
                core.supersede_event(target="src/app.py", change_summary="Added greet()", why="initial feature")
                core.history.lessons_md = "- Never drop episodic history on persona change.\n"

                # 2. Read canonical 4-layer representation (`00_core / 01_soul / 02_episodic / 03_indexed`)
                c_get, canon = _http_json(port, "GET", "/api/studio/core/layers?format=canonical", token=token)
                self.assertEqual(c_get, 200)
                self.assertEqual(canon["format"], "canonical")
                self.assertEqual(
                    set(canon["layers"].keys()),
                    {"00_core", "01_soul", "02_episodic", "03_indexed"},
                )

                # 3. Edit 03_indexed via PUT /api/studio/core/layers
                c_ed, ed = _http_json(
                    port,
                    "PUT",
                    "/api/studio/core/layers",
                    body={
                        "layer": "03_indexed",
                        "action": "upsert_term",
                        "data": {"term": "PlatoEar", "pronunciation": "PLAY-toh-ear", "notes": "Direct Neural Audio"},
                    },
                    token=token,
                )
                self.assertEqual(c_ed, 200)
                self.assertEqual(ed["canonical_layers"]["03_indexed"]["lexicon"]["count"], 1)

                # 4. Canonical bundle export/import round-trip
                bundle_info = export_canonical_kvcore_bundle(srv.kernel.active_memory_core, Path(td) / "exports", tag="v1")
                self.assertTrue(bundle_info["ok"])
                loaded_core, loaded_canon = import_canonical_kvcore_bundle(bundle_info["bundle_dir"])
                self.assertEqual(loaded_core.compute_core_sha256(), bundle_info["core_sha256"])
                self.assertEqual(set(loaded_canon["canonical_layers"].keys()), {"00_core", "01_soul", "02_episodic", "03_indexed"})

                # 5. Soul-only swap via POST /api/studio/workspace/soul preserves 02_episodic & triggers 0 generation!
                calls_before = len(adapter.calls)
                hist_hash_before = srv.kernel.active_memory_core.layer_hashes()["history"]
                c_sw, sw = _http_json(
                    port,
                    "POST",
                    "/api/studio/workspace/soul",
                    body={"soul_preset": "exploratory_architect"},
                    token=token,
                )
                self.assertEqual(c_sw, 200)
                self.assertTrue(sw["ok"])
                self.assertEqual(sw["operation"], "soul_only_swap")
                self.assertFalse(sw["generation_triggered"])
                self.assertTrue(sw["soul_changed"])
                self.assertTrue(sw["history_preserved"])
                self.assertTrue(sw["episodic_preserved"])
                self.assertTrue(sw["world_preserved"])
                self.assertTrue(sw["reflexes_preserved"])
                self.assertEqual(sw["new_layer_hashes"]["history"], hist_hash_before)
                self.assertEqual(len(adapter.calls), calls_before)
                # Episodic lessons & indexed lexicon survive soul swap!
                self.assertIn("Never drop episodic history", srv.kernel.active_memory_core.history.lessons_md)
                self.assertEqual(sw["canonical_layers"]["03_indexed"]["lexicon"]["count"], 1)
            finally:
                srv.shutdown()
                srv.server_close()


# ---------------------------------------------------------------------------
# P1.10, P1.11, P1.13 — Unified Events, Cursor Replay & Request-vs-Effective Config
# ---------------------------------------------------------------------------


class TestP110P111P113EventsCursorsAndEffectiveConfig(unittest.TestCase):
    def test_unified_event_envelope_cursor_replay_gap_and_principal_filter(self) -> None:
        self.assertEqual(normalize_event_kind("content"), "generation.text.delta")
        self.assertEqual(normalize_event_kind("token"), "generation.text.delta")
        self.assertEqual(normalize_event_kind("kv_mount"), "brick.bound")
        self.assertEqual(normalize_event_kind("soul.swapped"), "soul.swapped")

        journal = UnifiedEventJournal(capacity=16)
        e1 = journal.append("kv_mount", {"brick_id": "b1"}, session_id="s1", turn_id="t1", workspace_revision=3)
        e2 = journal.append("audit_alert", {"secret": "classified"}, session_id="s1", workspace_revision=3)
        e3 = journal.append("content", {"delta": "hello"}, session_id="s1", turn_id="t1", workspace_revision=4)

        self.assertEqual(e1["cursor"], 1)
        self.assertEqual(e1["event_id"], "evt_1")
        self.assertEqual(e1["kind"], "brick.bound")
        self.assertEqual(e3["kind"], "generation.text.delta")

        # Agent replay hides restricted audit_alert!
        rep_agent = journal.replay_after(0, session_id="s1", principal="agent")
        self.assertEqual([ev["cursor"] for ev in rep_agent["events"]], [1, 3])
        self.assertFalse(rep_agent["resync_required"])

        # Human replay sees all events after cursor 1
        rep_human = journal.replay_after(1, session_id="s1", principal="human")
        self.assertEqual([ev["cursor"] for ev in rep_human["events"]], [2, 3])

        # Evict ring buffer and confirm resync_required=True!
        for i in range(25):
            journal.append("state_sync", {"n": i})
        rep_gap = journal.replay_after(1, principal="human")
        self.assertTrue(rep_gap["resync_required"])

    def test_http_events_replay_and_effective_config_and_turn_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            adapter = _FakeAdapter(tier=BackendTier.TEXT_API, live=True, n_ctx=131_072)
            srv, port, token = _start_studio_server(Path(td), adapter=adapter)
            try:
                ev_a = srv.kernel.emit("kv_mount", {"brick_id": "b_alpha"})
                srv.kernel.emit("audit_alert", {"msg": "human_only"})
                ev_c = srv.kernel.emit("state_sync", {"reason": "after_mount"})

                # Replay via ?after_cursor=<cursor_a> as human vs agent
                c_h, rep_h = _http_json(port, "GET", f"/api/studio/events/replay?after_cursor={ev_a['cursor']}", token=token)
                self.assertEqual(c_h, 200)
                self.assertEqual(len(rep_h["events"]), 2)
                self.assertEqual(rep_h["events"][-1]["cursor"], ev_c["cursor"])

                c_a, rep_a = _http_json(port, "GET", f"/api/studio/events/replay?after_cursor={ev_a['cursor']}")
                self.assertEqual(c_a, 200)
                self.assertEqual(len(rep_a["events"]), 1)
                self.assertEqual(rep_a["events"][0]["cursor"], ev_c["cursor"])

                # Effective config endpoint detects floor override AND unsupported DPO on TEXT_API
                c_eff, eff = _http_json(
                    port,
                    "GET",
                    "/api/studio/config/effective?max_tokens=4096&context_mode=legacy_linear",
                    token=token,
                )
                self.assertEqual(c_eff, 200)
                mt_field = eff["fields"]["default_max_tokens"]
                self.assertEqual(mt_field["requested"], 4096)
                self.assertEqual(mt_field["effective"], MIN_THINKING_MAX_TOKENS)
                self.assertEqual(mt_field["status"], "overridden")
                self.assertEqual(mt_field["override_reason"], "standing_order_thinking_floor_65536")

                cm_field = eff["fields"]["context_mode"]
                self.assertEqual(cm_field["requested"], "legacy_linear")
                self.assertEqual(cm_field["effective"], "legacy")

                dpo_field = eff["fields"]["dpo_scale"]
                self.assertEqual(dpo_field["status"], "unsupported")
                self.assertFalse(dpo_field["supported"])

                # 128k server clamp detection
                c_128, eff_128 = _http_json(
                    port,
                    "GET",
                    "/api/studio/config/effective?max_tokens=262144&prompt_tokens=20000",
                    token=token,
                )
                self.assertEqual(c_128, 200)
                self.assertEqual(eff_128["fields"]["default_max_tokens"]["effective"], 131_072 - 20_000)
                self.assertEqual(eff_128["fields"]["default_max_tokens"]["override_reason"], "context_window_fit_clamp")

                # Turn receipt from stream_chat carries config_receipt!
                events = list(srv.kernel.stream_chat("Hello!", max_tokens=262144, context_mode="legacy"))
                done_ev = next(p for name, p in events if name == "done")
                rcpt = done_ev["turn"]["receipt"]
                self.assertIn("config_receipt", rcpt)
                self.assertEqual(rcpt["config_receipt"]["schema"], "kvdeck.config.effective.v1")
                self.assertEqual(rcpt["config_receipt"]["effective"]["context_mode"], "legacy")
            finally:
                srv.shutdown()
                srv.server_close()


# ---------------------------------------------------------------------------
# P1.16 — Matched Comparison Workspace Isolation & Single-GPU Fairness
# ---------------------------------------------------------------------------


class TestP116MatchedComparisonIsolation(unittest.TestCase):
    def test_compare_run_sequential_no_contention_and_isolated_immutable_manifests(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            adapter = _FakeAdapter(tier=BackendTier.KV_NATIVE, live=True, native_kv_bricks=True)
            srv, port, token = _start_studio_server(Path(td), adapter=adapter)
            try:
                c, res = _http_json(
                    port,
                    "POST",
                    "/api/studio/compare/run",
                    body={
                        "message": "Inspect greet() in src/app.py",
                        "mount_files": ["src/app.py"],
                    },
                    token=token,
                )
                self.assertEqual(c, 200)
                self.assertTrue(res["ok"])
                self.assertEqual(res["schema"], "kvdeck.compare.result.v1")
                self.assertEqual(res["execution_mode"], "sequential")
                self.assertEqual(res["execution_order"], "sequential_no_contention")
                self.assertTrue(res["single_gpu_fairness"])

                iso = res["isolation"]
                self.assertTrue(iso["verified_non_overlapping"])
                self.assertTrue(iso["manifests_matched"])
                self.assertTrue(iso["cache_isolation"]["isolated"])
                self.assertTrue(iso["cache_isolation"]["legacy_native_bricks_disabled"])
                self.assertNotEqual(
                    iso["cache_isolation"]["namespaces"]["sprawl"],
                    iso["cache_isolation"]["namespaces"]["kvos"],
                )
                self.assertNotEqual(
                    iso["workspaces"]["sprawl"]["session_id"],
                    iso["workspaces"]["kvos"]["session_id"],
                )
                self.assertTrue(iso["workspaces"]["sprawl"]["immutable"])
                self.assertTrue(iso["workspaces"]["kvos"]["immutable"])

                # Legacy flat lane got checkpoint_id=None; KV-OS lane executed independently
                self.assertGreaterEqual(len(adapter.calls), 2)
                self.assertIsNone(adapter.calls[0]["checkpoint_id"])
            finally:
                srv.shutdown()
                srv.server_close()


# ---------------------------------------------------------------------------
# Tier-0 Zero-Torch Import Hygiene & Positive Nomenclature Check
# ---------------------------------------------------------------------------


class TestTier0ImportHygieneAndPositiveNomenclature(unittest.TestCase):
    def test_tier0_portable_backend_imports_zero_torch_or_ml_deps(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, kvlink.studio.portable_api, kvlink.studio.kernel, kvlink.studio.server; "
                    "bad = [m for m in ('torch', 'transformers', 'numpy', 'whisper') if m in sys.modules]; "
                    "assert not bad, f'Unexpected heavy imports: {bad}'; "
                    "print('TIER0_CLEAN_STDLIB_OK')"
                ),
            ],
            cwd=str(REPO_ROOT),
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "8"},
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, f"STDERR:\n{proc.stderr}")
        self.assertIn("TIER0_CLEAN_STDLIB_OK", proc.stdout)

    def test_platoear_launcher_and_hard_rule_8_clean(self) -> None:
        cfg = PlatoEarLaunchConfig(dry_run=True)
        self.assertEqual(cfg.max_tokens, DEFAULT_THINKING_MAX_TOKENS)
        chimera_py = sorted((REPO_ROOT / "kvlink" / "chimera").glob("*.py"))
        audit = audit_direct_audio_hard_rule_8(chimera_py)
        self.assertTrue(audit["ast_audit_pass"])


if __name__ == "__main__":
    unittest.main()

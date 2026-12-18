#!/usr/bin/env python3
"""Unit & Loopback Integration Tests for the Chimera 6-Organ Operating Model.

Covers:
  1. 6-Organ Path-B ABI (`OrganRole`, `ProviderDescriptor`, `CapabilityClaim`,
     `Measured`, `CancellationToken`/`CancellationRegistry`, `SessionClock`,
     GPU-free construction, placement-free validation).
  2. Deterministic `<say>` spoken-text normalizer (`ci/pr_812_policy.yaml`,
     `aee0630`, `cap-rk12-r125`, markdown/brackets/control-tag stripping).
  3. `SpeculativeTurnState` FSM: rolling `T2` (`160–240 ms`) chunks, early
     `.kvcore/` pre-mount, `SIGKV` 3-regime course-correction (`SILENT_SWAP`,
     `A3_NEW_NOTICE_SIG`, `CANCEL_RESTART`), thinking-pause `<WAIT>` vs
     `<YIELD_SPEAK>`, full-duplex `BARGE_IN_FLUSH`, and `VoE alpha == 0.0`
     exact zero on calm turns.
  4. Loopback `StudioHTTPServer` `/api/studio/chimera/{status,turn,barge_in}`
     endpoints with `24 kHz` WAV verification & `.kvcore/` `B10` tombstones.
  5. Studio UI static/Node/theme contracts (zero hardcoded colors, zero eager
     `torch`, zero host paths, zero prohibited branding).
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
import io
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import wave

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kvlink.chimera import (
    ABI_VERSION,
    CancellationMode,
    CancellationRegistry,
    CancellationToken,
    CapabilityClaim,
    CapabilityState,
    ChimeraDaemon,
    DEFAULT_BRAIN_MAX_TOKENS,
    DEFAULT_MOUTH_SAMPLE_RATE,
    DegradationPolicy,
    DescriptorError,
    Evidence,
    EvidenceRef,
    HARD_MIN_BRAIN_MAX_TOKENS,
    HardwareRequirement,
    ListeningChunk,
    Measured,
    OrganEndpointConfig,
    OrganRole,
    SessionClock,
    SigkvRegime,
    SpeculativeListeningController,
    SpeculativeTurnConfig,
    SpeculativeTurnState,
    TurnYieldDecision,
    UnsupportedAction,
    analyze_pcm16_bytes,
    create_chimera_http_server,
    default_chimera_organ_descriptors,
    normalize_for_speech,
    normalize_say_stream_chunks,
    reduce_chimera_events,
    split_think_and_say,
    validate_no_placement_fields,
)
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.server import StudioHTTPServer


class TestChimeraSixOrganABI(unittest.TestCase):
    def test_six_organs_construct_gpu_free_without_backend(self) -> None:
        descs = default_chimera_organ_descriptors(loopback_mode=False)
        self.assertEqual(set(descs.keys()), set(OrganRole))
        self.assertEqual(len(descs), 6)
        for role, desc in descs.items():
            self.assertEqual(desc.abi_version, ABI_VERSION)
            self.assertEqual(desc.role, role)
            self.assertTrue(desc.degradation.constructs_without_backend)
            self.assertTrue(desc.degradation.reports_available)
            # Unlisted capability must honestly report UNSUPPORTED
            unlisted = desc.claim("nonexistent_magic_capability")
            self.assertIs(unlisted.state, CapabilityState.UNSUPPORTED)
            self.assertIs(unlisted.evidence, Evidence.UNSUPPORTED)

        # GPU-backed organs honestly report available=False when absent
        self.assertFalse(descs[OrganRole.EAR].available)
        self.assertFalse(descs[OrganRole.BRAIN].available)
        self.assertFalse(descs[OrganRole.MOUTH].available)
        self.assertFalse(descs[OrganRole.WORLD].available)
        # Pure CPU organs are available locally
        self.assertTrue(descs[OrganRole.REFLEX].available)
        self.assertTrue(descs[OrganRole.MEMORY].available)

    def test_capability_and_measured_validation_rules(self) -> None:
        ref = EvidenceRef("kvdeck", "docs/benchmarks/table60")
        ok_claim = CapabilityClaim(CapabilityState.INTRINSIC, Evidence.VERIFIED, refs=(ref,))
        self.assertEqual(ok_claim.to_dict()["evidence"], "verified")

        with self.assertRaises(DescriptorError):
            CapabilityClaim(CapabilityState.INTRINSIC, Evidence.OBSERVED)
        with self.assertRaises(DescriptorError):
            CapabilityClaim(CapabilityState.UNSUPPORTED, Evidence.CLAIMED)
        with self.assertRaises(DescriptorError):
            CapabilityClaim(CapabilityState.POLICY_DISABLED, Evidence.CLAIMED, reason="")
        with self.assertRaises(DescriptorError):
            Measured(10.0, Evidence.VERIFIED)
        with self.assertRaises(DescriptorError):
            Measured(10.0, Evidence.UNSUPPORTED)

        @dataclass(frozen=True)
        class _BadHardware:
            device_class: str
            gpu_index: int = 0

        with self.assertRaises(DescriptorError):
            validate_no_placement_fields(_BadHardware)

    def test_cancellation_registry_and_session_clock(self) -> None:
        reg = CancellationRegistry()
        t_brain = reg.register("turn_0001/brain", "brain")
        t_tts = reg.register("turn_0001/tts", "tts")
        t_safety = reg.register("turn_0001/safety", "protected_safety")

        self.assertIs(reg.get("turn_0001/brain"), t_brain)
        self.assertFalse(t_brain.cancelled)

        cancelled = reg.cancel_all(exclude_scopes=("protected_safety",), reason="user_barge_in")
        self.assertEqual(set(cancelled), {"turn_0001/brain", "turn_0001/tts"})
        self.assertTrue(t_brain.cancelled)
        self.assertTrue(t_tts.cancelled)
        self.assertEqual(t_tts.reason, "user_barge_in")
        self.assertFalse(t_safety.cancelled)
        # Idempotent cancel returns False on repeat
        self.assertFalse(t_brain.cancel("again"))

        clock = SessionClock("sess-1")
        s1 = clock.next_sequence()
        s2 = clock.next_sequence()
        self.assertEqual((s1, s2), (1, 2))
        self.assertGreaterEqual(clock.now_ms(), 0.0)
        # Host-duty rebase keeps sample offsets strictly monotonic across resets
        self.assertEqual(clock.rebase_sample_offset(1600), 1600)
        clock.advance_sample_base(3200)
        self.assertEqual(clock.rebase_sample_offset(400), 3600)


class TestSpokenTextNormalizer(unittest.TestCase):
    def test_operational_identifiers_and_markdown_stripped(self) -> None:
        self.assertEqual(normalize_for_speech("ci/pr_812_policy.yaml"), "the PR 812 policy file")
        self.assertEqual(normalize_for_speech("aee0630"), "commit A E E zero 6 3 zero")
        self.assertEqual(normalize_for_speech("cap-rk12-r125"), "profile cap R K 12 revision 125")
        self.assertEqual(normalize_for_speech("merge_queue_track"), "merge queue track")

        raw = (
            "<think>Internal check on `ci/pr_812_policy.yaml`.</think>\n"
            "<say>[urgent] Updated **merge_queue_track=track-pr812-r125** in `ci/pr_812_policy.yaml` "
            "at commit aee0630 [verified].</say>"
        )
        think, say = split_think_and_say(raw)
        self.assertIn("Internal check", think)
        self.assertNotIn("<think>", say)
        spoken = normalize_for_speech(raw)
        self.assertNotIn("`", spoken)
        self.assertNotIn("[", spoken)
        self.assertNotIn("]", spoken)
        self.assertNotIn("**", spoken)
        self.assertNotIn("urgent", spoken.lower())
        self.assertIn("the PR 812 policy file", spoken)
        self.assertIn("commit A E E zero 6 3 zero", spoken)
        self.assertIn("merge queue track", spoken)

        clauses = normalize_say_stream_chunks(raw, max_clause_chars=64)
        self.assertGreaterEqual(len(clauses), 1)
        self.assertTrue(all(len(c) > 0 for c in clauses))

    def test_lru_acronym_and_millisecond_unit_expansion(self) -> None:
        self.assertEqual(normalize_for_speech("evict_lru_page"), "evict L R U page")
        self.assertEqual(normalize_for_speech("timeout is 400ms"), "timeout is 400 milliseconds")
        self.assertEqual(normalize_for_speech("jitter 1ms vs 12.5 ms"), "jitter 1 millisecond vs 12.5 milliseconds")
        # Bracketed timing directives must be stripped cleanly without expanding into spoken words
        self.assertEqual(
            normalize_for_speech("Hold on. [beat:400ms] Shard timeout is 400ms. [pause 400ms] Done."),
            "Hold on. Shard timeout is 400 milliseconds. Done.",
        )

    def test_abi_file_and_trailing_ms_snake_case(self) -> None:
        self.assertEqual(normalize_for_speech("abi.py"), "the A B I file")
        self.assertEqual(normalize_for_speech("kvlink/chimera/abi.py"), "the A B I file")
        self.assertEqual(normalize_for_speech("shard_timeout_ms"), "shard timeout milliseconds")
        self.assertEqual(
            normalize_for_speech("Check abi.py and shard_timeout_ms=400ms."),
            "Check the A B I file and shard timeout milliseconds, 400 milliseconds.",
        )


class TestSpeculativeListeningController(unittest.TestCase):
    def test_standard_speculative_flow_and_voe_calm_zero(self) -> None:
        ctrl = SpeculativeListeningController()
        self.assertIs(ctrl.state, SpeculativeTurnState.LISTENING)

        # Digital silence rejected with zero state change
        t0 = ctrl.ingest_chunk(
            ListeningChunk(chunk_id="c0", duration_ms=200, transcript_delta="", rms=0.0, peak=0.0, vad_speech=False)
        )
        self.assertTrue(t0.rejected_silence)
        self.assertIs(t0.next_state, SpeculativeTurnState.LISTENING)
        self.assertEqual(t0.voe_alpha, 0.0)

        # Chunk 1 -> still buffering
        t1 = ctrl.ingest_chunk(
            ListeningChunk(chunk_id="c1", duration_ms=180, transcript_delta="Check", rms=0.07, peak=0.15, vad_speech=True, eou_prob=0.12)
        )
        self.assertIs(t1.next_state, SpeculativeTurnState.LISTENING)

        # Chunk 2 -> triggers early .kvcore/ pre-mount & SPECULATIVE_THINK
        t2 = ctrl.ingest_chunk(
            ListeningChunk(
                chunk_id="c2",
                duration_ms=220,
                transcript_delta="ci/pr_812_policy.yaml status",
                rms=0.08,
                peak=0.19,
                vad_speech=True,
                eou_prob=0.25,
                surprise_score=0.05,
            )
        )
        self.assertIs(t2.next_state, SpeculativeTurnState.SPECULATIVE_THINK)
        self.assertIn("ci/pr_812_policy.yaml", t2.premount_topics)
        self.assertEqual(t2.voe_alpha, 0.0)

        # Low-novelty continuation -> SILENT_SWAP
        t3 = ctrl.ingest_chunk(
            ListeningChunk(
                chunk_id="c3",
                duration_ms=200,
                transcript_delta="status check",
                rms=0.06,
                peak=0.14,
                vad_speech=True,
                eou_prob=0.35,
            )
        )
        self.assertIs(t3.sigkv_regime, SigkvRegime.SILENT_SWAP)
        self.assertIs(t3.next_state, SpeculativeTurnState.SPECULATIVE_THINK)

        # Complete utterance -> YIELD_SPEAK
        t4 = ctrl.ingest_chunk(
            ListeningChunk(
                chunk_id="c4",
                duration_ms=200,
                transcript_delta="now please.",
                rms=0.02,
                peak=0.05,
                vad_speech=False,
                eou_prob=0.91,
                silence_ms=350.0,
                is_final=True,
            )
        )
        self.assertIs(t4.yield_decision, TurnYieldDecision.YIELD_SPEAK)
        self.assertIs(t4.next_state, SpeculativeTurnState.YIELD_SPEAK)

    def test_thinking_pause_wait_vs_yield_speak(self) -> None:
        ctrl = SpeculativeListeningController()
        ctrl.ingest_chunk(
            ListeningChunk(chunk_id="p1", transcript_delta="Check ci/pr_812_policy.yaml and", vad_speech=True, eou_prob=0.20)
        )
        # User pauses silently for 400 ms after "and" -> MUST hold <WAIT>, not interrupt!
        pause = ctrl.ingest_chunk(
            ListeningChunk(
                chunk_id="p2",
                transcript_delta="um...",
                rms=0.01,
                peak=0.02,
                vad_speech=False,
                eou_prob=0.80,
                silence_ms=420.0,
            )
        )
        self.assertIs(pause.yield_decision, TurnYieldDecision.WAIT)
        self.assertNotEqual(pause.next_state, SpeculativeTurnState.YIELD_SPEAK)

        # User completes thought -> YIELD_SPEAK
        done = ctrl.ingest_chunk(
            ListeningChunk(
                chunk_id="p3",
                transcript_delta="report the active promo code.",
                rms=0.06,
                peak=0.15,
                vad_speech=False,
                eou_prob=0.88,
                silence_ms=380.0,
            )
        )
        self.assertIs(done.yield_decision, TurnYieldDecision.YIELD_SPEAK)
        self.assertIs(done.next_state, SpeculativeTurnState.YIELD_SPEAK)

    def test_sigkv_a3_notice_and_plot_twist_cancel_restart_and_barge_in(self) -> None:
        ctrl = SpeculativeListeningController()
        ctrl.ingest_chunk(
            ListeningChunk(chunk_id="s1", transcript_delta="Deploy build-501 to staging", vad_speech=True, eou_prob=0.20)
        )
        self.assertIs(ctrl.state, SpeculativeTurnState.SPECULATIVE_THINK)

        # New entity / constraint -> A3_NEW_NOTICE_SIG
        a3 = ctrl.ingest_chunk(
            ListeningChunk(chunk_id="s2", transcript_delta="with cap-rk12-r125 profile", vad_speech=True, eou_prob=0.30)
        )
        self.assertIs(a3.sigkv_regime, SigkvRegime.A3_NEW_NOTICE_SIG)
        self.assertIs(a3.next_state, SpeculativeTurnState.COURSE_CORRECT_SIGKV)

        # Plot twist -> CANCEL_RESTART cancelling prior speculative draft
        twist = ctrl.ingest_chunk(
            ListeningChunk(chunk_id="s3", transcript_delta="actually wait no, switch to FLASH50", vad_speech=True, eou_prob=0.45)
        )
        self.assertIs(twist.sigkv_regime, SigkvRegime.CANCEL_RESTART)
        self.assertIs(twist.next_state, SpeculativeTurnState.COURSE_CORRECT_SIGKV)
        self.assertGreaterEqual(len(twist.cancelled_keys), 1)
        self.assertIs(twist.yield_decision, TurnYieldDecision.WAIT)

        # Finalize into YIELD_SPEAK
        y = ctrl.ingest_chunk(
            ListeningChunk(chunk_id="s4", transcript_delta="immediately.", vad_speech=False, eou_prob=0.92, is_final=True)
        )
        self.assertIs(y.next_state, SpeculativeTurnState.YIELD_SPEAK)

        # Full-duplex Barge-In during speaking -> BARGE_IN_FLUSH
        bi = ctrl.ingest_chunk(
            ListeningChunk(chunk_id="s5", transcript_delta="Hold on!", rms=0.09, peak=0.22, vad_speech=True, surprise_score=0.90)
        )
        self.assertIs(bi.next_state, SpeculativeTurnState.BARGE_IN_FLUSH)
        self.assertIs(bi.yield_decision, TurnYieldDecision.BARGE_IN_FLUSH)
        self.assertGreaterEqual(len(bi.cancelled_keys), 1)

        # Event-sourced reducer parity
        events = [t.to_dict() for t in ctrl.transitions]
        reduced = reduce_chimera_events(events)
        self.assertEqual(reduced["state"], SpeculativeTurnState.BARGE_IN_FLUSH.value)
        self.assertGreaterEqual(reduced["sigkv_course_corrections"], 2)
        self.assertEqual(reduced["barge_in_count"], 1)


class TestStudioChimeraHTTPEndpoints(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        (self.root / "sample.py").write_text("PROMO = 'FLASH50'\n", encoding="utf-8")
        guardrails = GuardrailsEngine(self.root)
        adapter = HeliosAdapter(base_url="http://127.0.0.1:9")
        self.kernel = StudioKernel(
            workspace_root=self.root,
            adapter=adapter,
            guardrails=guardrails,
            studio_ui_dir=REPO_ROOT / "studio",
        )
        self.server = StudioHTTPServer(("127.0.0.1", 0), self.kernel)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.token = guardrails.human_token

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._tmp.cleanup()

    def _req(self, method: str, path: str, body: dict | None = None, *, with_token: bool = True) -> tuple[int, dict]:
        url = f"http://127.0.0.1:{self.port}{path}"
        headers = {"Host": f"127.0.0.1:{self.port}"}
        if with_token:
            headers["X-Studio-Human-Token"] = self.token
        data = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode("utf-8"))

    def test_studio_chimera_status_turn_barge_in_and_wav_24khz(self) -> None:
        code, st = self._req("GET", "/api/studio/chimera/status")
        self.assertEqual(code, 200)
        self.assertTrue(st["ok"])
        self.assertEqual(len(st["organs"]), 6)
        self.assertEqual(st["max_tokens"], DEFAULT_BRAIN_MAX_TOKENS)
        self.assertEqual(st["sample_rate_out"], DEFAULT_MOUTH_SAMPLE_RATE)

        # POST without human token must fail closed (403)
        unauth_code, _ = self._req(
            "POST", "/api/studio/chimera/turn", {"transcript": "hello"}, with_token=False
        )
        self.assertEqual(unauth_code, 403)

        # All-zero digital silence PCM16 rejected cleanly
        zero_pcm = base64.b64encode(b"\x00" * 6400).decode("ascii")
        self.assertTrue(analyze_pcm16_bytes(b"\x00" * 6400)["digital_silence"])
        sc, sres = self._req(
            "POST",
            "/api/studio/chimera/turn",
            {"pcm16_b64": zero_pcm, "is_final": False},
        )
        self.assertEqual(sc, 200)
        self.assertTrue(sres["rejected_silence"])

        # Real turn with non-zero PCM16 + B10 fact update (`active_promo=TURBO99`)
        tone_samples = struct.pack("<" + "h" * 800, *([4000, -4000] * 400))
        tone_b64 = base64.b64encode(tone_samples).decode("ascii")
        tc, tres = self._req(
            "POST",
            "/api/studio/chimera/turn",
            {
                "transcript": "Check ci/pr_812_policy.yaml commit aee0630 and active_promo=TURBO99.",
                "pcm16_b64": tone_b64,
                "is_final": True,
                "vad_speech": False,
                "eou_prob": 0.95,
            },
        )
        self.assertEqual(tc, 200)
        self.assertTrue(tres["ok"])
        self.assertEqual(tres["turn_state"], SpeculativeTurnState.YIELD_SPEAK.value)
        self.assertIn("the PR 812 policy file", tres["spoken_text"])
        self.assertIn("commit A E E zero 6 3 zero", tres["spoken_text"])
        self.assertTrue(any(f["key"] == "active_promo" and f["value"] == "TURBO99" for f in tres["b10_facts"]))
        self.assertTrue(any(t["superseded_value"] == "FLASH50" for t in tres["b10_tombstones"]))

        # Verify valid 24 kHz mono PCM16 WAV returned
        wav_bytes = base64.b64decode(tres["audio_wav_b64"])
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            self.assertEqual(wf.getframerate(), 24000)
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getsampwidth(), 2)
            self.assertGreater(wf.getnframes(), 1000)

        # Barge-in flushes mouth and cancels active turn tokens
        bc, bres = self._req("POST", "/api/studio/chimera/barge_in", {"reason": "test_barge_in"})
        self.assertEqual(bc, 200)
        self.assertTrue(bres["mouth_flushed"])
        self.assertEqual(bres["turn_state"], SpeculativeTurnState.BARGE_IN_FLUSH.value)
        self.assertGreaterEqual(len(bres["cancelled_keys"]), 1)

    def test_live_brain_reasoning_content_and_b10_tombstones(self) -> None:
        captured: list[dict] = []
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        class _LiveBrain(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/health":
                    body = json.dumps({"status": "ok"}).encode("utf-8")
                elif self.path == "/v1/models":
                    body = json.dumps({"object": "list", "data": [{"id": "WARMIND-Qwen4-35B-A3B-DUO"}]}).encode("utf-8")
                else:
                    body = b"{}"
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0") or 0)
                req_obj = json.loads(self.rfile.read(n).decode("utf-8"))
                captured.append(req_obj)
                resp = {
                    "id": "chatcmpl-test-1",
                    "model": "WARMIND-Qwen4-35B-A3B-DUO",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "reasoning_content": "Verify B10 active_promo=TURBO99 and ignore tombstoned FLASH50.",
                                "content": "<say>Active promo is TURBO99 for ci/pr_812_policy.yaml.</say>",
                            },
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 42,
                        "completion_tokens": 24,
                        "completion_tokens_details": {"reasoning_tokens": 12},
                    },
                }
                body = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        mock_srv = ThreadingHTTPServer(("127.0.0.1", 0), _LiveBrain)
        mport = mock_srv.server_address[1]
        mth = threading.Thread(target=mock_srv.serve_forever, daemon=True)
        mth.start()
        try:
            # Verify Studio auto-promotes Chimera to live brain when adapter is live
            live_adapter = HeliosAdapter(base_url=f"http://127.0.0.1:{mport}")
            live_kernel = StudioKernel(
                workspace_root=self.root,
                adapter=live_adapter,
                guardrails=GuardrailsEngine(self.root),
                studio_ui_dir=REPO_ROOT / "studio",
            )
            live_studio = StudioHTTPServer(("127.0.0.1", 0), live_kernel)
            try:
                self.assertEqual(live_studio.chimera.mode, "live")
                self.assertEqual(live_studio.chimera.endpoints.brain_url, f"http://127.0.0.1:{mport}/v1/chat/completions")
                self.assertEqual(live_studio.chimera.endpoints.brain_model, "WARMIND-Qwen4-35B-A3B-DUO")
                self.assertGreaterEqual(live_studio.chimera.endpoints.request_timeout_s, 60.0)

                turn = live_studio.chimera.process_turn(
                    {
                        "transcript": "What is the promo? active_promo=TURBO99",
                        "is_final": True,
                        "vad_speech": False,
                        "eou_prob": 0.95,
                    }
                )
                self.assertTrue(turn["ok"])
                self.assertEqual(turn["mode"], "live")
                self.assertIn("Verify B10 active_promo=TURBO99", turn["think"])
                self.assertIn("TURBO99", turn["say"])
                self.assertIn("the PR 812 policy file", turn["spoken_text"])
                self.assertEqual(turn["brain_telemetry"]["finish_reason"], "stop")
                self.assertFalse(turn["brain_telemetry"]["cutoff"])
                self.assertEqual(len(captured), 1)
                self.assertEqual(captured[0]["max_tokens"], DEFAULT_BRAIN_MAX_TOKENS)
                self.assertIn("SUPERSEDED/TOMBSTONED", captured[0]["messages"][0]["content"])
                self.assertIn("FLASH50", captured[0]["messages"][0]["content"])
            finally:
                live_kernel.close()
                live_studio.server_close()
        finally:
            mock_srv.shutdown()
            mock_srv.server_close()

    def test_standalone_chimerad_http_loopback_and_endpoint_guard(self) -> None:
        with self.assertRaises(ValueError):
            OrganEndpointConfig(brain_url="https://example.com/v1/chat/completions")
        with self.assertRaises(ValueError):
            OrganEndpointConfig(max_tokens=HARD_MIN_BRAIN_MAX_TOKENS - 1)

        srv = create_chimera_http_server("127.0.0.1", 0, daemon=ChimeraDaemon(mode="loopback_echo"))
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(data["ok"])
                self.assertEqual(len(data["organs"]), 6)
        finally:
            srv.shutdown()
            srv.server_close()


class TestChimeraFrontendAndHygieneContracts(unittest.TestCase):
    def test_zero_eager_torch_and_zero_host_paths_or_prohibited_branding(self) -> None:
        # Subprocess check: importing kvlink.chimera must NOT import torch
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, kvlink.chimera; assert 'torch' not in sys.modules, 'eager torch imported!'",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

        forbidden_brand = "ban" + "tam"
        forbidden_paths = ("/" + "mnt/w", "/" + "home/")
        files_to_scan = [
            REPO_ROOT / "kvlink" / "chimera" / "__init__.py",
            REPO_ROOT / "kvlink" / "chimera" / "abi.py",
            REPO_ROOT / "kvlink" / "chimera" / "spoken_normalizer.py",
            REPO_ROOT / "kvlink" / "chimera" / "speculative_controller.py",
            REPO_ROOT / "kvlink" / "chimera" / "chimerad.py",
            REPO_ROOT / "studio" / "chimera_voice_ui.js",
        ]
        for fpath in files_to_scan:
            txt = fpath.read_text(encoding="utf-8")
            self.assertNotIn(forbidden_brand, txt.lower(), f"Prohibited branding in {fpath.name}")
            for fp in forbidden_paths:
                self.assertNotIn(fp, txt, f"Host path leak {fp!r} in {fpath.name}")

    def test_studio_css_theme_compliance_and_node_js_checks(self) -> None:
        styles_css = (REPO_ROOT / "studio" / "styles.css").read_text(encoding="utf-8")
        start_m = "/* === CHIMERA VOICE LIVE MIC PANEL === */"
        end_m = "/* === END CHIMERA VOICE === */"
        self.assertIn(start_m, styles_css)
        self.assertIn(end_m, styles_css)
        block = styles_css.split(start_m, 1)[1].split(end_m, 1)[0]
        self.assertEqual(re.findall(r"#[0-9a-fA-F]{3,8}\b", block), [], "Hardcoded hex in Chimera CSS")
        self.assertEqual(re.findall(r"\b(?:rgb|rgba|hsl|hsla)\s*\(", block), [], "Hardcoded rgb/hsl in Chimera CSS")

        index_html = (REPO_ROOT / "studio" / "index.html").read_text(encoding="utf-8")
        for dom_id in (
            'id="btn-chimera-voice"',
            'id="chimera-voice-overlay"',
            'id="btn-chimera-mode-toggle"',
            'id="btn-chimera-ptt"',
            'id="btn-chimera-barge-in"',
            'id="chimera-waveform-canvas"',
            'id="chimera-state-strip"',
            'id="chimera-b10-badges"',
            'id="chimera-organs-strip"',
            'id="chimera-split-transcript"',
        ):
            self.assertIn(dom_id, index_html)

        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("node not installed")

        for jf in sorted((REPO_ROOT / "studio").glob("*.js")):
            res = subprocess.run([node_bin, "--check", str(jf)], capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, f"node --check failed on {jf.name}: {res.stderr}")

        # Pure Node renderer & XSS safety test
        mod_url = (REPO_ROOT / "studio" / "chimera_voice_ui.js").resolve().as_uri()
        js_code = f"""
        import {{
          renderChimeraStatePillHtml,
          renderChimeraOrgansHtml,
          renderChimeraB10BadgesHtml,
          renderChimeraTranscriptHtml,
          computeMeterReading,
          float32ToPcm16Base64,
        }} from {json.dumps(mod_url)};

        const pill = renderChimeraStatePillHtml({{
          state: "COURSE_CORRECT_SIGKV",
          sigkv_regime: "CANCEL_RESTART",
          yield_decision: "<WAIT>",
          voe_alpha: 0.0,
          premount_topics: ["<script>alert(1)</script>"],
        }});
        if (!pill.includes("SIGKV COURSE-CORRECT") || pill.includes("<script>")) {{
          throw new Error("State pill rendering/XSS failed: " + pill);
        }}

        const organs = renderChimeraOrgansHtml({{
          ear: {{ available: true, provider_id: "ear-1", cancellation_mode: "cooperative_generation" }},
        }});
        if (!organs.includes("EAR") || !organs.includes("WORLD")) {{
          throw new Error("Organs strip failed");
        }}

        const b10 = renderChimeraB10BadgesHtml(
          [{{ key: "active_promo", value: "FLASH50", revision: 2 }}],
          [{{ key: "active_promo", superseded_value: "SPRING20", replaced_by: "FLASH50" }}]
        );
        if (!b10.includes("FLASH50") || !b10.includes("SPRING20")) {{
          throw new Error("B10 badges failed");
        }}

        const tr = renderChimeraTranscriptHtml([
          {{ turn_id: "t1", user_transcript: "hi", think: "plan", say: "hello", spoken_text: "hello" }}
        ]);
        if (!tr.includes("Internal Reasoning") || !tr.includes("24 kHz TTS")) {{
          throw new Error("Transcript split failed");
        }}

        const meter = computeMeterReading(new Float32Array([0.5, -0.5, 0.5, -0.5]));
        if (Math.abs(meter.rms - 0.5) > 1e-6) throw new Error("RMS mismatch");
        const b64 = float32ToPcm16Base64(new Float32Array([0.25, -0.25, 0.25, -0.25]), 16000, 16000);
        if (!b64 || b64.length < 4) throw new Error("PCM16 b64 failed");
        console.log("CHIMERA_UI_NODE_OK");
        """
        nres = subprocess.run([node_bin, "--input-type=module", "-e", js_code], capture_output=True, text=True, check=False)
        self.assertEqual(nres.returncode, 0, f"Node test failed: {nres.stderr}")
        self.assertIn("CHIMERA_UI_NODE_OK", nres.stdout)


if __name__ == "__main__":
    unittest.main()

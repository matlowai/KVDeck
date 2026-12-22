#!/usr/bin/env python3
"""Comprehensive CPU Unit & Integration Tests for Unified Direct Neural Audio — PlatoEar (MOSS-0.6B → Qwen4-35B) `flare-h7-chimera-audio` Bridge.

Verifies:
  1. Unlink-safe BF16 `/dev/shm` payload packing, validation, and zero leaked SHM files
     (including fail-closed NaN/Inf, bad hidden_size, bad dtype, truncated bytes, OOB tokens).
  2. Exact `audio_embeds_spans` + `kvlink_brick_ids` + `max_tokens=262144` (ZERO
     `thinking_token_budget`) request serialization, loopback/LAN URL validation, and
     durable `.qwen-audit/` capture.
  3. Pluggable Ear Bridge (`v3` default + `v4` Universal Ear + custom spec) and pluggable
     `Duplex-JEPA` 80 ms Reflex (`v3b`, `v4` 5-way w/ `<IDLE>`, `v4b` Hybrid) + RetconShear.
  4. Table 165 `OnsetBreathChimeGuard` catching synthetic 744 Hz tonal chime & breath/hiss
     collapse with bounded auto-retry while passing clean voiced speech.
  5. Table 171 `SteerSpeech-CH3v3` safe dial clamp enforcing `alpha_max_angry <= 0.75` and
     exact `alpha == 0.0` object-identity bypass.
  6. 1-command launcher `--dry-run` CLI + `KVDeck Studio` `/api/studio/chimera/config` &
     `/api/studio/chimera/flare_audio/health` live endpoints.
  7. Hard Rule #8 AST/runtime anti-cheat (`0` Whisper/ASR imports), zero eager `torch`/`numpy`
     on `import kvlink.chimera`, zero hardcoded host paths, and zero prohibited branding.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kvlink.chimera import (
    DEFAULT_BRAIN_MAX_TOKENS,
    DEFAULT_EAR_BRIDGE_FILE,
    FLARE_AUDIO_HIDDEN_SIZE,
    FLARE_AUDIO_MAX_TOKENS,
    FLARE_AUDIO_PLACEHOLDER_TOKEN_ID,
    HARD_MIN_BRAIN_MAX_TOKENS,
    STEERSPEECH_ALPHA_MAX_ANGRY,
    DuplexJepaReflexHook,
    EarBridgeSpec,
    FlareAudioEmbedsClient,
    OnsetBreathChimeGuard,
    PluggableEarBridge,
    RetconShearB10Ledger,
    ShmBf16AudioSpanWriter,
    SteerSpeechCH3v3DialClamp,
    PlatoEarLaunchConfig,
    audit_direct_audio_hard_rule_8,
    build_direct_audio_anti_cheat_receipt,
    pack_bf16_audio_embeds,
    run_dry_run_pipeline,
    validate_bf16_bytes,
)
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.server import StudioHTTPServer


class TestBf16ShmWriterAndFailClosedValidation(unittest.TestCase):
    def _make_2d_embeds(self, rows: int, hidden: int = FLARE_AUDIO_HIDDEN_SIZE, val: float = 0.01) -> list[list[float]]:
        return [[val * (1.0 + 0.01 * ((r + c) % 7)) for c in range(hidden)] for r in range(rows)]

    def test_bf16_shm_roundtrip_and_zero_leaked_files_on_normal_and_error_exit(self) -> None:
        writer = ShmBf16AudioSpanWriter(expected_hidden_size=FLARE_AUDIO_HIDDEN_SIZE)
        arr = self._make_2d_embeds(6, FLARE_AUDIO_HIDDEN_SIZE, 0.012)

        # Normal context manager exit unlinks /dev/shm file
        with writer.stage_span(arr, tag="unit_ok") as lease:
            shm_path = Path(lease.shm_path)
            self.assertTrue(lease.shm_path.startswith("/dev/shm/"))
            self.assertTrue(shm_path.is_file())
            self.assertEqual(shm_path.stat().st_size, 6 * FLARE_AUDIO_HIDDEN_SIZE * 2)
            self.assertEqual(lease.num_tokens, 6)
            self.assertEqual(lease.hidden_size, FLARE_AUDIO_HIDDEN_SIZE)
            self.assertEqual(len(writer.active_paths()), 1)
            span_dict = lease.to_span_dict(placeholder_tag="<|chimera_audio_0|>")
            self.assertEqual(
                set(span_dict.keys()),
                {"num_tokens", "hidden_size", "dtype", "shm_path", "placeholder_tag", "placeholder_token_id"},
            )
            self.assertEqual(span_dict["dtype"], "bf16")
            self.assertEqual(span_dict["placeholder_token_id"], FLARE_AUDIO_PLACEHOLDER_TOKEN_ID)

        self.assertFalse(shm_path.exists())
        self.assertEqual(writer.active_paths(), ())

        # Exception inside context still unlinks /dev/shm file cleanly (0 leaks!)
        err_path: Path | None = None
        with self.assertRaises(RuntimeError):
            with writer.stage_span(arr, tag="unit_err") as lease2:
                err_path = Path(lease2.shm_path)
                self.assertTrue(err_path.is_file())
                raise RuntimeError("simulated transport crash")
        assert err_path is not None
        self.assertFalse(err_path.exists())
        self.assertEqual(writer.active_paths(), ())

    def test_fail_closed_rejects_nan_inf_bad_shape_bad_dtype_and_truncated_bytes(self) -> None:
        writer = ShmBf16AudioSpanWriter(expected_hidden_size=FLARE_AUDIO_HIDDEN_SIZE)

        # 1. NaN BF16 raw payload (0x7FC0)
        raw_nan = bytearray(2 * FLARE_AUDIO_HIDDEN_SIZE * 2)
        struct.pack_into("<H", raw_nan, 10, 0x7FC0)
        with self.assertRaisesRegex(ValueError, "non-finite.*NaN"):
            validate_bf16_bytes(bytes(raw_nan), num_tokens=2, hidden_size=FLARE_AUDIO_HIDDEN_SIZE)

        # 2. +Inf and -Inf BF16 raw payload (0x7F80 / 0xFF80)
        raw_inf = bytearray(2 * FLARE_AUDIO_HIDDEN_SIZE * 2)
        struct.pack_into("<H", raw_inf, 4, 0x7F80)
        with self.assertRaisesRegex(ValueError, "non-finite.*Inf"):
            writer.stage_span(bytes(raw_inf), num_tokens=2)

        # 3. NaN inside 2D float embeddings
        bad_seq = self._make_2d_embeds(2, FLARE_AUDIO_HIDDEN_SIZE, 0.01)
        bad_seq[1][7] = float("nan")
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            pack_bf16_audio_embeds(bad_seq)

        # 4. Bad hidden_size (1024 != 2048)
        bad_dim = self._make_2d_embeds(2, 1024, 0.01)
        with self.assertRaisesRegex(ValueError, "hidden_size"):
            writer.stage_span(bad_dim)

        # 5. Bad dtype (fp16 rejected; strictly bf16)
        good_seq = self._make_2d_embeds(2, FLARE_AUDIO_HIDDEN_SIZE, 0.01)
        with self.assertRaisesRegex(ValueError, "bf16"):
            writer.stage_span(good_seq, dtype="fp16")

        # 6. Truncated byte length
        trunc = b"\x00" * (2 * FLARE_AUDIO_HIDDEN_SIZE * 2 - 4)
        with self.assertRaisesRegex(ValueError, "byte length"):
            validate_bf16_bytes(trunc, num_tokens=2, hidden_size=FLARE_AUDIO_HIDDEN_SIZE)

        # 7. Token count bounds (0 and > 16384)
        with self.assertRaisesRegex(ValueError, "num_tokens"):
            validate_bf16_bytes(b"", num_tokens=0, hidden_size=FLARE_AUDIO_HIDDEN_SIZE)
        with self.assertRaisesRegex(ValueError, "num_tokens"):
            validate_bf16_bytes(b"\x00", num_tokens=FLARE_AUDIO_MAX_TOKENS + 1, hidden_size=FLARE_AUDIO_HIDDEN_SIZE)

        # 8. Clean /dev/shm dir validation
        with self.assertRaisesRegex(ValueError, "/dev/shm"):
            ShmBf16AudioSpanWriter(shm_dir="/tmp/not_shm")

        # Confirm ZERO leaked files after all rejected calls
        self.assertEqual(writer.active_paths(), ())


class TestFlareAudioClientAndStandingOrders(unittest.TestCase):
    def test_exact_wire_serialization_standing_256k_no_thinking_cap_and_audit(self) -> None:
        # Reject public internet URLs fail-closed
        with self.assertRaisesRegex(ValueError, "loopback or private LAN"):
            FlareAudioEmbedsClient(base_url="https://api.example.com:18091")

        # Reject < 65536 max_tokens floor
        with self.assertRaisesRegex(ValueError, "standing output floor"):
            FlareAudioEmbedsClient(base_url="http://127.0.0.1:18091", max_tokens=32768)

        with tempfile.TemporaryDirectory() as td:
            audit_dir = Path(td) / ".qwen-audit"
            client = FlareAudioEmbedsClient(
                base_url="http://127.0.0.1:18091",
                max_tokens=DEFAULT_BRAIN_MAX_TOKENS,
                audit_dir=audit_dir,
            )
            self.assertEqual(client.max_tokens, 262_144)

            # Reject thinking_token_budget in extra_body
            with self.assertRaisesRegex(ValueError, "thinking_token_budget"):
                client.build_chat_request(
                    audio_spans=[
                        {
                            "placeholder_tag": "<|chimera_audio_0|>",
                            "num_tokens": 4,
                            "hidden_size": FLARE_AUDIO_HIDDEN_SIZE,
                            "dtype": "bf16",
                            "shm_path": "/dev/shm/dummy.bf16",
                        }
                    ],
                    extra_body={"thinking_token_budget": 1024},
                )

            captured: dict = {}

            def _transport(url: str, payload: dict) -> tuple[int, str]:
                captured["url"] = url
                captured["payload"] = payload
                shm_p = Path(payload["audio_embeds_spans"][0]["shm_path"])
                captured["shm_existed_in_flight"] = shm_p.is_file()
                captured["shm_path"] = str(shm_p)
                return 200, json.dumps(
                    {
                        "id": "chatcmpl-test",
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "stop",
                                "token_ids": [10, 20, 30],
                                "message": {"role": "assistant", "content": "<say>Verified Direct Neural Audio via PlatoEar.</say>"},
                            }
                        ],
                        "usage": {"prompt_tokens": 32, "completion_tokens": 3},
                    }
                )

            embeds = [[0.01] * FLARE_AUDIO_HIDDEN_SIZE for _ in range(5)]
            res = client.send_audio_turn(
                embeds,
                use_shm=True,
                placeholder_tag="<|chimera_audio_0|>",
                kvlink_brick_ids=["soul_v1", "episodic_b10_01"],
                kvlink_tail_only=True,
                audit_tag="unit_turn",
                transport_fn=_transport,
            )

            self.assertTrue(res["ok"])
            self.assertEqual(captured["url"], "http://127.0.0.1:18091/v1/chat/completions")
            self.assertEqual(captured["payload"]["max_tokens"], 262_144)
            self.assertGreaterEqual(captured["payload"]["max_tokens"], HARD_MIN_BRAIN_MAX_TOKENS)
            self.assertNotIn("thinking_token_budget", captured["payload"])
            self.assertTrue(captured["payload"]["return_token_ids"])
            self.assertEqual(captured["payload"]["kvlink_brick_ids"], ["soul_v1", "episodic_b10_01"])
            self.assertTrue(captured["payload"]["kvlink_tail_only"])
            self.assertTrue(captured["shm_existed_in_flight"])
            self.assertFalse(Path(captured["shm_path"]).exists())
            self.assertEqual(client.shm_writer.active_paths(), ())

            # Verify durable .qwen-audit/ JSONL capture & anti_cheat_receipt
            audit_path = Path(res["audit_path"])
            self.assertTrue(audit_path.is_file())
            rows = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["wire_max_tokens"], 262_144)
            self.assertIsNone(rows[0]["thinking_token_budget"])
            self.assertEqual(rows[0]["kvlink_brick_ids"], ["soul_v1", "episodic_b10_01"])
            rcpt = res["anti_cheat_receipt"]
            self.assertTrue(rcpt["hard_rule_8_verified"])
            self.assertFalse(rcpt["whisper_imported"])
            self.assertEqual(rcpt["asr_calls"], 0)
            self.assertFalse(rcpt["caller_transcript_passed_to_llm"])
            self.assertTrue(rcpt["audio_embeds_via_flare_arena"])

            # Verify /v1/kv/extract audio-brick builder
            ext = client.build_kv_extract_request(
                brick_id="episodic_audio_01",
                audio_spans=captured["payload"]["audio_embeds_spans"],
            )
            self.assertEqual(ext["brick_id"], "episodic_audio_01")
            self.assertEqual(len(ext["audio_embeds_spans"]), 1)


class TestPluggableEarBridgeAndDuplexJepaReflex(unittest.TestCase):
    def test_pluggable_ear_bridge_v3_default_and_v4_universal_switch(self) -> None:
        ear = PluggableEarBridge()
        self.assertEqual(ear.active_version, "v3")
        self.assertEqual(ear.checkpoint_path, DEFAULT_EAR_BRIDGE_FILE)
        self.assertIn("v4", ear.list_versions())

        pcm16 = b"\x10\x04\xf0\xfb" * 1600  # 0.2 s @ 16 kHz
        raw_v3, n_tok_v3, h_v3 = ear.project_pcm16_to_bf16(pcm16, sample_rate=16_000)
        self.assertEqual(h_v3, FLARE_AUDIO_HIDDEN_SIZE)
        self.assertGreaterEqual(n_tok_v3, 3)
        self.assertEqual(len(raw_v3), n_tok_v3 * FLARE_AUDIO_HIDDEN_SIZE * 2)

        # Plug in v4 Universal Ear cleanly
        ear.select_bridge("v4")
        self.assertEqual(ear.active_version, "v4")
        self.assertEqual(ear.spec.frame_hz, 12.5)
        raw_v4, n_tok_v4, _ = ear.project_pcm16_to_bf16(pcm16, sample_rate=16_000)
        self.assertGreaterEqual(n_tok_v4, n_tok_v3)
        row_bytes = FLARE_AUDIO_HIDDEN_SIZE * 2
        # Boundary <audio_start> token (row 0) matches while interior audio token (row 1) differs by bridge
        self.assertEqual(raw_v3[:64], raw_v4[:64])
        self.assertNotEqual(raw_v3[row_bytes : row_bytes + 64], raw_v4[row_bytes : row_bytes + 64])

        # Register custom v5 experimental spec
        ear.register_spec(EarBridgeSpec(version="v5_exp", checkpoint_name="x5_v5_exp.safetensors", frame_hz=12.5))
        ear.select_bridge("v5_exp")
        self.assertEqual(ear.active_version, "v5_exp")

    def test_duplex_jepa_v3b_v4_v4b_idle_backchannel_barge_in_and_retconshear(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ledger = RetconShearB10Ledger(kvcore_dir=Path(td))
            for ver in ("v3b", "v4", "v4b"):
                hook = DuplexJepaReflexHook(version=ver, retconshear=ledger)
                # <IDLE> supported on v4 & v4b (5-way), falls back to WAIT on v3b (4-way)
                idle_d = hook.evaluate_frame_80ms(b"\x00" * 2560, is_chimera_speaking=False)
                if ver in ("v4", "v4b"):
                    self.assertEqual(idle_d.label, "IDLE")
                    self.assertFalse(idle_d.should_trigger_brain)
                else:
                    self.assertEqual(idle_d.label, "WAIT")

                # <BACKCHANNEL> while speaking -> NEVER cancels Mouth or commits RetconShear
                bc = hook.evaluate_frame_80ms(
                    b"\x00" * 2560,
                    is_chimera_speaking=True,
                    probs={"idle": 0.02, "wait": 0.08, "yield_speak": 0.04, "backchannel": 0.81, "barge_in": 0.05},
                )
                self.assertEqual(bc.label, "BACKCHANNEL")
                self.assertEqual(bc.action, "backchannel_continue")
                self.assertFalse(bc.should_cancel_mouth)
                self.assertFalse(bc.should_commit_retconshear)

                # <BARGE_IN> while speaking -> cancels Mouth AND triggers RetconShear commit
                bi = hook.evaluate_frame_80ms(
                    b"\x00" * 2560,
                    is_chimera_speaking=True,
                    probs={"idle": 0.01, "wait": 0.04, "yield_speak": 0.03, "backchannel": 0.05, "barge_in": 0.87},
                )
                self.assertEqual(bi.label, "BARGE_IN")
                self.assertEqual(bi.action, "barge_in_flush")
                self.assertTrue(bi.should_cancel_mouth)
                self.assertTrue(bi.should_commit_retconshear)

            rec = ledger.commit_shear(
                session_id="s1",
                turn_id=3,
                reply_text="One two three four five six",
                gen_token_ids=[1, 2, 3, 4, 5, 6],
                cut_time_s=0.30,
                total_audio_s=0.90,
                barge_probs={"barge_in": 0.87},
                duplex_version="v4",
            )
            self.assertGreater(rec["tokens_tombstoned"], 0)
            self.assertTrue((Path(td) / rec["ledger_file"]).is_file())


class TestMouthSafetyPackT165AndT171(unittest.TestCase):
    def _voiced_24k(self, dur_s: float = 0.64, f0: float = 185.0) -> list[float]:
        sr = 24_000
        n = int(round(dur_s * sr))
        two_pi = 2.0 * math.pi
        inv_sr = 1.0 / float(sr)
        out: list[float] = []
        for i in range(n):
            t = i * inv_sr
            env = 0.22 * (0.65 + 0.35 * math.sin(two_pi * 4.5 * t))
            sig = (
                0.45 * math.sin(two_pi * f0 * t)
                + 0.30 * math.sin(two_pi * (2.0 * f0) * t)
                + 0.22 * math.sin(two_pi * (3.0 * f0) * t)
                + 0.16 * math.sin(two_pi * (4.0 * f0) * t)
                + 0.10 * math.sin(two_pi * (5.0 * f0) * t)
            )
            out.append(env * sig)
        return out

    def _chime_744hz_24k(self, dur_s: float = 1.60) -> list[float]:
        sr = 24_000
        n = int(round(dur_s * sr))
        two_pi = 2.0 * math.pi
        inv_sr = 1.0 / float(sr)
        return [0.20 * math.sin(two_pi * 744.0 * (i * inv_sr)) for i in range(n)]

    def _breath_hiss_24k(self, dur_s: float = 1.60) -> list[float]:
        sr = 24_000
        n = int(round(dur_s * sr))
        rng = random.Random(165)
        return [0.08 * rng.gauss(0.0, 1.0) for _ in range(n)]

    def test_onset_breath_chime_guard_catches_chime_and_breath_and_passes_voiced(self) -> None:
        guard = OnsetBreathChimeGuard(sr=24_000, win_ms=160, max_locked_ms=1280, max_retries=2)

        # 1. Pure 744 Hz narrowband chime -> classified TONAL_CHIME + triggers collapse after 1280 ms
        chime = self._chime_744hz_24k(1.60)
        rep_chime = guard.classify_window(chime[: guard.win_samples])
        self.assertEqual(rep_chime.label, "TONAL_CHIME")
        emit_c, abort_c = guard.push_chunk(chime)
        self.assertIsNone(emit_c)
        self.assertTrue(abort_c)
        self.assertTrue(guard.collapse_detected)
        self.assertGreaterEqual(guard.n_chime_windows, 8)

        # 2. Broadband breath/whoosh/static -> classified BREATH_WHOOSH + triggers collapse
        guard.reset()
        breath = self._breath_hiss_24k(1.60)
        rep_breath = guard.classify_window(breath[: guard.win_samples])
        self.assertEqual(rep_breath.label, "BREATH_WHOOSH")
        emit_b, abort_b = guard.push_chunk(breath)
        self.assertIsNone(emit_b)
        self.assertTrue(abort_b)
        self.assertTrue(guard.collapse_detected)

        # 3. Clean voiced speech -> unlocked immediately & passes post-guard audit
        guard.reset()
        voiced = self._voiced_24k(0.64)
        rep_v = guard.classify_window(voiced[: guard.win_samples])
        self.assertEqual(rep_v.label, "VOICED_SPEECH")
        emit_v, abort_v = guard.push_chunk(voiced)
        self.assertIsNotNone(emit_v)
        self.assertFalse(abort_v)
        self.assertTrue(guard.unlocked)
        self.assertTrue(guard.audit_final_wav(emit_v)["clean_onset_pass"])

        # 4. Bounded auto-retry recovers automatically when attempt 0 collapses to chime & attempt 1 succeeds
        seen_calls: list[tuple[int, float]] = []

        def _flaky_synth(seed: int, temp: float):
            seen_calls.append((seed, temp))
            if len(seen_calls) == 1:
                yield self._chime_744hz_24k(1.60)
            else:
                yield self._voiced_24k(0.64)

        out_wav, retry_rep = guard.run_with_bounded_retry(_flaky_synth, base_seed=42, retry_temperature=0.32)
        self.assertTrue(retry_rep["ok"])
        self.assertEqual(retry_rep["retries_triggered"], 1)
        self.assertAlmostEqual(seen_calls[1][1], 0.32)
        self.assertGreater(len(out_wav), 0)
        self.assertTrue(retry_rep["post_audit"]["clean_onset_pass"])

    def test_steerspeech_ch3v3_clamp_enforces_angry_075_and_exact_alpha0_bypass(self) -> None:
        clamp = SteerSpeechCH3v3DialClamp()
        self.assertEqual(clamp.alpha_max_angry, STEERSPEECH_ALPHA_MAX_ANGRY)
        self.assertEqual(clamp.alpha_max_angry, 0.75)

        # Angry > 0.75 is strictly clamped to 0.75
        v_hi = clamp.clamp("angry", 1.0)
        self.assertTrue(v_hi.clamped)
        self.assertFalse(v_hi.identity_bypass)
        self.assertEqual(v_hi.effective_alpha, 0.75)

        v_ok = clamp.clamp("angry", 0.60)
        self.assertFalse(v_ok.clamped)
        self.assertEqual(v_ok.effective_alpha, 0.60)

        # Exact alpha == 0.0 -> identity bypass (returns EXACT same tensor/object -> KL == 0.0)
        class _Vec:
            def __init__(self, v: float) -> None:
                self.v = v

            def __rmul__(self, s: float) -> "_Vec":
                return _Vec(s * self.v)

            def __add__(self, other: "_Vec") -> "_Vec":
                return _Vec(self.v + other.v)

        hidden = _Vec(1.25)
        delta = _Vec(99.0)
        out0, v0 = clamp.apply_delta(hidden, delta, affect="angry", alpha=0.0)
        self.assertTrue(v0.identity_bypass)
        self.assertEqual(v0.effective_alpha, 0.0)
        self.assertIs(out0, hidden)

        # Non-zero valid steering applies effective_alpha * delta
        out_s, v_s = clamp.apply_delta(hidden, delta, affect="angry", alpha=1.0)
        self.assertAlmostEqual(out_s.v, 1.25 + 0.75 * 99.0, places=4)
        self.assertTrue(v_s.clamped)

        # Sad/urgent/excited stay clean up to 1.0
        for aff in ("sad", "urgent", "excited"):
            v = clamp.clamp(aff, 1.0)
            self.assertFalse(v.clamped)
            self.assertEqual(v.effective_alpha, 1.0)

        # Fail-closed on NaN, negative, or unknown affect
        with self.assertRaises(ValueError):
            clamp.clamp("angry", float("nan"))
        with self.assertRaises(ValueError):
            clamp.clamp("angry", -0.1)
        with self.assertRaises(ValueError):
            clamp.clamp("unknown_affect", 0.5)
        with self.assertRaises(ValueError):
            SteerSpeechCH3v3DialClamp(alpha_max_angry=0.95)


class TestLauncherDryRunStudioEndpointsAndHardRule8(unittest.TestCase):
    def test_launcher_dry_run_api_and_cli_smoke(self) -> None:
        cfg = PlatoEarLaunchConfig(
            dry_run=True,
            ear_bridge_version="v3",
            duplex_version="v4",
            steerspeech_affect="angry",
            steerspeech_alpha=1.0,
        )
        rep = run_dry_run_pipeline(cfg)
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["flare_wire"]["max_tokens"], 262_144)
        self.assertFalse(rep["flare_wire"]["has_thinking_token_budget"])
        self.assertTrue(rep["flare_wire"]["shm_exists_during_post"])
        self.assertTrue(rep["flare_wire"]["shm_removed_after_post"])
        self.assertEqual(rep["flare_wire"]["leaked_shm_files"], [])
        self.assertTrue(rep["mouth_safety_pack"]["onset_guard"]["ok"])
        self.assertEqual(rep["mouth_safety_pack"]["steerspeech_clamp"]["configured_verdict"]["effective_alpha"], 0.75)
        self.assertTrue(rep["anti_cheat_receipt"]["hard_rule_8_verified"])
        self.assertFalse(rep["anti_cheat_receipt"]["whisper_imported"])
        self.assertEqual(rep["anti_cheat_receipt"]["asr_calls"], 0)

        # Real CLI subprocess invocation (`python -m kvlink.chimera.launch_platoear --dry-run`)
        proc = subprocess.run(
            [sys.executable, "-m", "kvlink.chimera.launch_platoear", "--dry-run", "--ear-bridge-version", "v4"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        cli_json = json.loads(proc.stdout)
        self.assertTrue(cli_json["ok"])
        self.assertEqual(cli_json["ear_bridge"]["active_version"], "v4")
        self.assertTrue(cli_json["anti_cheat_receipt"]["hard_rule_8_verified"])

    def test_studio_server_exposes_flare_audio_and_safety_pack_health(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "app.py").write_text("X = 1\n", encoding="utf-8")
            guardrails = GuardrailsEngine(root)
            adapter = HeliosAdapter(base_url="http://127.0.0.1:9")
            kernel = StudioKernel(
                workspace_root=root,
                adapter=adapter,
                guardrails=guardrails,
                state_dir=root / ".studio_state",
                studio_ui_dir=REPO_ROOT / "studio",
                auto_persist=False,
            )
            server = StudioHTTPServer(("127.0.0.1", 0), kernel)
            port = server.server_address[1]
            token = guardrails.human_token
            th = threading.Thread(target=server.serve_forever, daemon=True)
            th.start()
            try:
                def _call(method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
                    headers = {
                        "Host": f"127.0.0.1:{port}",
                        "X-Studio-Human-Token": token,
                        "Origin": f"http://127.0.0.1:{port}",
                    }
                    data = None
                    if body is not None:
                        data = json.dumps(body).encode("utf-8")
                        headers["Content-Type"] = "application/json"
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}{path}", data=data, headers=headers, method=method
                    )
                    try:
                        with urllib.request.urlopen(req, timeout=5.0) as resp:
                            return resp.status, json.loads(resp.read().decode("utf-8"))
                    except urllib.error.HTTPError as exc:
                        return exc.code, json.loads(exc.read().decode("utf-8"))

                # 1. GET /api/studio/chimera/flare_audio/health
                code, h = _call("GET", "/api/studio/chimera/flare_audio/health")
                self.assertEqual(code, 200)
                self.assertTrue(h["ok"])
                self.assertEqual(h["flare_audio_embeds"]["max_tokens"], 262_144)
                self.assertIsNone(h["flare_audio_embeds"]["thinking_token_budget"])
                self.assertTrue(h["onset_breath_chime_guard"]["enabled"])
                self.assertEqual(h["steerspeech_ch3v3"]["alpha_max_angry"], 0.75)
                self.assertTrue(h["anti_cheat_receipt"]["hard_rule_8_verified"])

                # 2. POST /api/studio/chimera/config enables flare_audio + clamps angry alpha=1.0 -> 0.75
                code, upd = _call(
                    "POST",
                    "/api/studio/chimera/config",
                    {
                        "flare_audio_enabled": True,
                        "flare_audio_url": "http://127.0.0.1:18091",
                        "ear_bridge_version": "v4",
                        "duplex_jepa_version": "v4b",
                        "onset_guard_enabled": True,
                        "steerspeech_affect": "angry",
                        "steerspeech_alpha": 1.0,
                    },
                )
                self.assertEqual(code, 200)
                self.assertTrue(upd["flare_audio_embeds"]["active"])
                self.assertEqual(upd["ear_bridge"]["active_version"], "v4")
                self.assertEqual(upd["duplex_jepa"]["version"], "v4b")
                self.assertEqual(upd["steerspeech_ch3v3"]["active_dial"]["effective_alpha"], 0.75)
                self.assertTrue(upd["steerspeech_ch3v3"]["active_dial"]["clamped"])

                # 3. Fail-closed: public flare_audio_url rejected with HTTP 400
                bad_code, _ = _call(
                    "POST",
                    "/api/studio/chimera/config",
                    {"flare_audio_url": "https://public.example.com:18091"},
                )
                self.assertEqual(bad_code, 400)
            finally:
                server.shutdown()
                server.server_close()

    def test_hard_rule_8_ast_runtime_zero_eager_torch_numpy_and_hygiene(self) -> None:
        chimera_py_files = sorted((REPO_ROOT / "kvlink" / "chimera").glob("*.py"))
        self.assertGreaterEqual(len(chimera_py_files), 8)
        ast_res = audit_direct_audio_hard_rule_8(chimera_py_files)
        self.assertTrue(ast_res["ast_audit_pass"], f"Hard Rule #8 AST failure: {ast_res}")

        rcpt = build_direct_audio_anti_cheat_receipt(ast_audit=ast_res)
        self.assertTrue(rcpt["hard_rule_8_verified"])
        self.assertFalse(rcpt["whisper_imported"])
        self.assertEqual(rcpt["asr_calls"], 0)

        # Subprocess verification: `import kvlink.chimera` imports ZERO torch, ZERO numpy, ZERO whisper
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, kvlink.chimera; "
                "assert 'torch' not in sys.modules, 'eager torch!'; "
                "assert 'numpy' not in sys.modules, 'eager numpy!'; "
                "assert 'whisper' not in sys.modules, 'whisper imported!'",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

        # Zero hardcoded host paths or prohibited branding in new modules
        forbidden_brand = "ban" + "tam"
        for p in (
            REPO_ROOT / "kvlink" / "chimera" / "flare_audio_bridge.py",
            REPO_ROOT / "kvlink" / "chimera" / "launch_platoear.py",
        ):
            src = p.read_text(encoding="utf-8")
            self.assertNotIn("/mnt/" + "work", src)
            self.assertNotIn("/mnt/" + "weights", src)
            self.assertNotIn("/home/", src)
            self.assertNotIn(forbidden_brand, src.lower())

    def test_duplex_jepa_cpu_fallback_speech_then_silence_endpointing_and_http_reflex(self) -> None:
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        def _make_pcm_frame(ms: int, amp: float) -> bytes:
            n = int(16_000 * ms / 1000)
            buf = bytearray(n * 2)
            for i in range(n):
                val = int(round(amp * math.sin(2.0 * math.pi * 240.0 * (i / 16_000.0)) * 32767.0))
                struct.pack_into("<h", buf, i * 2, max(-32768, min(32767, val)))
            return bytes(buf)

        speech_20ms = _make_pcm_frame(20, 0.20)
        silence_20ms = b"\x00" * len(speech_20ms)

        # 1. Pure silence never triggers YIELD_SPEAK
        hook = DuplexJepaReflexHook(version="v5")
        for _ in range(40):
            dec = hook.evaluate_frame(silence_20ms, is_chimera_speaking=False)
            self.assertEqual(dec.label, "IDLE")
            self.assertFalse(dec.should_trigger_brain)

        # 2. Brief speech (< 160 ms, e.g. 80 ms) followed by silence resets cleanly without firing
        for _ in range(4):
            dec = hook.evaluate_frame(speech_20ms, is_chimera_speaking=False)
            self.assertEqual(dec.label, "WAIT")
            self.assertFalse(dec.should_trigger_brain)
        for _ in range(35):
            dec = hook.evaluate_frame(silence_20ms, is_chimera_speaking=False)
            self.assertFalse(dec.should_trigger_brain)

        # 3. Sustained speech (>= 160 ms) followed by sustained silence (>= 560 ms) triggers YIELD_SPEAK once and resets!
        for _ in range(10):  # 200 ms speech
            dec = hook.evaluate_frame(speech_20ms, is_chimera_speaking=False)
            self.assertEqual(dec.label, "WAIT")
            self.assertFalse(dec.should_trigger_brain)

        triggered = []
        for idx in range(30):  # up to 600 ms silence
            dec = hook.evaluate_frame(silence_20ms, is_chimera_speaking=False)
            if dec.should_trigger_brain:
                triggered.append((idx, dec))
        self.assertEqual(len(triggered), 1, f"Expected exactly 1 YIELD_SPEAK trigger, got {triggered}")
        fire_idx, fire_dec = triggered[0]
        self.assertEqual(fire_idx, 27)  # 28th frame * 20 ms = 560 ms
        self.assertEqual(fire_dec.label, "YIELD_SPEAK")
        self.assertGreaterEqual(fire_dec.probs["yield_speak"], hook.tau_yield)
        self.assertEqual(hook._speech_frames, 0)
        self.assertEqual(hook._silence_after_speech_frames, 0)

        # Subsequent silence after reset stays IDLE
        post_dec = hook.evaluate_frame(silence_20ms, is_chimera_speaking=False)
        self.assertEqual(post_dec.label, "IDLE")
        self.assertFalse(post_dec.should_trigger_brain)

        # 4. Optional reflex_http_url uses remote probs and falls back cleanly when unreachable
        received_bodies: list[dict[str, Any]] = []

        class _ReflexHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0") or 0)
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                received_bodies.append(body)
                out = json.dumps(
                    {
                        "label": "YIELD_SPEAK",
                        "probs": {"idle": 0.02, "wait": 0.06, "yield_speak": 0.88, "backchannel": 0.02, "barge_in": 0.02},
                        "sad_speech_prob": 0.91,
                        "should_trigger_brain": True,
                        "should_cancel_mouth": False,
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _ReflexHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            port = srv.server_address[1]
            http_hook = DuplexJepaReflexHook(
                version="v5",
                reflex_http_url=f"http://127.0.0.1:{port}/v1/reflex/tick",
                session_id="reflex-test",
            )
            dec = http_hook.evaluate_frame(speech_20ms, is_chimera_speaking=False)
            self.assertEqual(dec.label, "YIELD_SPEAK")
            self.assertTrue(dec.should_trigger_brain)
            self.assertEqual(len(received_bodies), 1)
            self.assertEqual(received_bodies[0]["session_id"], "reflex-test")
            self.assertEqual(received_bodies[0]["sample_rate"], 16_000)
        finally:
            srv.shutdown()
            srv.server_close()

        # After shutdown, unreachable reflex_http_url falls back cleanly to CPU endpointing without raising!
        fb_dec = http_hook.evaluate_frame(silence_20ms, is_chimera_speaking=False)
        self.assertEqual(fb_dec.label, "IDLE")
        self.assertFalse(fb_dec.should_trigger_brain)


if __name__ == "__main__":
    unittest.main()

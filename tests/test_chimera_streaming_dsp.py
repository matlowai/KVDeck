#!/usr/bin/env python3
"""Tests for Chimera Formant-Preserving WSOLA/PSOLA DSP, Persona Minter,
Sub-70ms `p6_c1` Incremental BPE Streaming, Producer-Thread Queue Bridge,
`TCP_NODELAY`, Studio Endpoints & UI Telemetry.
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import math
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
import wave

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None

from kvlink.chimera import (
    AudioStreamChunk,
    CancellationToken,
    ChimeraDaemon,
    DEFAULT_DSP_SAMPLE_RATE,
    DEFAULT_PERSONA_PRESETS,
    ProducerQueueAudioStreamer,
    StreamingTTSConfig,
    apply_biquad,
    apply_cosine_fade_out,
    apply_wsola_expressive_dial,
    cepstral_vtl_warp,
    compute_adaptive_max_frames,
    craft_persona_style_slots,
    craft_wsola_dial_v2_refs,
    detect_clicks,
    enable_tcp_nodelay,
    estimate_f0_track,
    float32_to_wav_bytes,
    iter_incremental_bpe_frames,
    measure_formant_envelope_shift_pct,
    mint_persona_variants,
    normalize_for_speech,
    psola_pitch_shift,
    wav_bytes_to_float32,
    wsola_time_scale,
)
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.server import StudioHTTPServer


def _make_synthetic_voiced_speech(
    sr: int = DEFAULT_DSP_SAMPLE_RATE,
    duration_s: float = 1.6,
    f0_hz: float = 135.0,
) -> "np.ndarray":
    """Build a realistic harmonic voiced signal with 3 resonant vocal-tract formants."""
    assert np is not None
    n = int(round(sr * duration_s))
    t = np.arange(n, dtype=np.float64) / float(sr)
    # Rich glottal-like harmonic buzz up to 3.8 kHz
    sig = np.zeros(n, dtype=np.float64)
    k = 1
    while k * f0_hz < 3800.0:
        sig += (1.0 / (k ** 0.85)) * np.sin(2.0 * math.pi * (k * f0_hz) * t)
        k += 1
    # Gentle syllable amplitude envelope
    env = 0.65 + 0.35 * np.sin(2.0 * math.pi * 2.5 * t)
    sig = (sig * env).astype(np.float32)
    # Shape vocal-tract formants (F1=550 Hz, F2=1450 Hz, F3=2600 Hz)
    sig = apply_biquad(sig, sr, "peaking", freq_hz=550.0, q=3.5, gain_db=10.0)
    sig = apply_biquad(sig, sr, "peaking", freq_hz=1450.0, q=4.0, gain_db=8.0)
    sig = apply_biquad(sig, sr, "peaking", freq_hz=2600.0, q=4.5, gain_db=5.0)
    pk = float(np.max(np.abs(sig))) + 1e-8
    return (0.45 * (sig / pk)).astype(np.float32)


def _median_voiced_f0(wav: "np.ndarray", sr: int = DEFAULT_DSP_SAMPLE_RATE) -> float:
    assert np is not None
    f0, voiced, _ = estimate_f0_track(wav, sr, fmin=65.0, fmax=360.0)
    assert np.any(voiced), "Expected voiced frames in synthetic speech"
    return float(np.median(f0[voiced]))


class _MockTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        words = [w for w in text.strip().split() if w]
        return [100 + i for i, _ in enumerate(words)]


class _MockMossStreamingSession:
    """Replicates MOSS-TTS-Realtime 32-char push_text stall vs instant push_text_tokens."""

    def __init__(self, *, prefill_text_len: int = 6, stall_chars: int = 32) -> None:
        self.prefill_text_len = prefill_text_len
        self.stall_chars = stall_chars
        self.push_text_calls = 0
        self.push_text_tokens_calls = 0
        self.first_frame_at_bpe_call: int | None = None
        self.first_frame_at_text_chars: int | None = None
        self._text_buf = ""
        self._bpe_count = 0
        self._emitted_frames = 0
        self.is_finished = False
        self._drain_remaining = 6

    def push_text_tokens(self, tokens: list[int]) -> list[dict]:
        self.push_text_tokens_calls += 1
        self._bpe_count += len(tokens)
        if self._bpe_count < self.prefill_text_len:
            return []
        self._emitted_frames += 1
        if self.first_frame_at_bpe_call is None:
            self.first_frame_at_bpe_call = self.push_text_tokens_calls
        return [{"frame": self._emitted_frames, "source": "bpe"}]

    def push_text(self, text_delta: str) -> list[dict]:
        self.push_text_calls += 1
        self._text_buf += text_delta
        if len(self._text_buf) < self.stall_chars:
            return []
        self._emitted_frames += 1
        if self.first_frame_at_text_chars is None:
            self.first_frame_at_text_chars = len(self._text_buf)
        return [{"frame": self._emitted_frames, "source": "text"}]

    def end_text(self) -> list[dict]:
        self._emitted_frames += 1
        return [{"frame": self._emitted_frames, "source": "end_text"}]

    def drain(self, max_steps: int = 4) -> list[dict]:
        if self._drain_remaining <= 0:
            self.is_finished = True
            return [{"eos": True}]
        take = min(max_steps, self._drain_remaining)
        self._drain_remaining -= take
        out = []
        for _ in range(take):
            self._emitted_frames += 1
            out.append({"frame": self._emitted_frames, "source": "drain"})
        if self._drain_remaining == 0:
            out.append({"eos": True})
            self.is_finished = True
        return out


class TestAdaptiveMaxFramesAndSpokenParity(unittest.TestCase):
    def test_compute_adaptive_max_frames_scaling_and_caps(self) -> None:
        # Short phrase respects floor (200)
        self.assertEqual(compute_adaptive_max_frames("Ready now."), 200)
        # 20 words -> 20 * 16 + 60 = 380
        phrase_20 = " ".join(f"word{i}" for i in range(20))
        self.assertEqual(compute_adaptive_max_frames(phrase_20), 380)
        # Slow style hint grants extra headroom
        self.assertGreaterEqual(compute_adaptive_max_frames(phrase_20, style_hint="whisper"), 480)
        # Very long phrase capped safely at max_frames=768
        phrase_100 = " ".join(f"word{i}" for i in range(100))
        self.assertEqual(compute_adaptive_max_frames(phrase_100), 768)
        with self.assertRaises(ValueError):
            compute_adaptive_max_frames("hello", min_frames=0)

    def test_spoken_normalizer_parity_with_dsp_and_streaming_terms(self) -> None:
        self.assertEqual(normalize_for_speech("ci/pr_812_policy.yaml"), "the PR 812 policy file")
        self.assertEqual(normalize_for_speech("aee0630"), "commit A E E zero 6 3 zero")
        self.assertEqual(normalize_for_speech("cap-rk12-r125"), "profile cap R K 12 revision 125")
        self.assertEqual(normalize_for_speech("wsola_ttfa_ms"), "W S O L A T T F A milliseconds")
        self.assertEqual(normalize_for_speech("psola_vtl_rvq"), "P S O L A V T L R V Q")


@unittest.skipIf(np is None, "numpy required for DSP tests")
class TestWsolaPsolaDspAndPersonaMinter(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sr = DEFAULT_DSP_SAMPLE_RATE
        cls.base_wav = _make_synthetic_voiced_speech(sr=cls.sr, duration_s=1.4, f0_hz=135.0)
        cls.base_f0 = _median_voiced_f0(cls.base_wav, cls.sr)

    def test_wsola_formant_preservation_and_click_free_continuity(self) -> None:
        fast = wsola_time_scale(self.base_wav, rate=1.14, sr=self.sr)
        slow = wsola_time_scale(self.base_wav, rate=0.92, sr=self.sr)

        # Accurate time-scaling ratio
        self.assertAlmostEqual(len(fast) / len(self.base_wav), 1.0 / 1.14, delta=0.04)
        self.assertAlmostEqual(len(slow) / len(self.base_wav), 1.0 / 0.92, delta=0.04)

        # Strictly formant-preserving (< 3% spectral envelope drift; zero chipmunk shift!)
        shift_fast = measure_formant_envelope_shift_pct(self.base_wav, fast, sr=self.sr)
        shift_slow = measure_formant_envelope_shift_pct(self.base_wav, slow, sr=self.sr)
        self.assertLess(abs(shift_fast["shift_pct"]), 3.0)
        self.assertLess(abs(shift_slow["shift_pct"]), 3.0)

        # Fundamental F0 preserved and zero clicks
        self.assertAlmostEqual(_median_voiced_f0(fast, self.sr), self.base_f0, delta=6.0)
        self.assertEqual(detect_clicks(fast, self.sr)[0], 0)
        self.assertEqual(detect_clicks(slow, self.sr)[0], 0)

        with self.assertRaises(ValueError):
            wsola_time_scale(self.base_wav, rate=5.0, sr=self.sr)

    def test_psola_pitch_shift_and_cepstral_vtl_warp(self) -> None:
        up = psola_pitch_shift(self.base_wav, sr=self.sr, semitones=+2.2, f0_range=(70.0, 260.0))
        down = psola_pitch_shift(self.base_wav, sr=self.sr, semitones=-2.0, f0_range=(70.0, 260.0))
        self.assertEqual(len(up), len(self.base_wav))
        self.assertEqual(len(down), len(self.base_wav))
        f0_up = _median_voiced_f0(up, self.sr)
        f0_down = _median_voiced_f0(down, self.sr)
        self.assertGreater(f0_up, self.base_f0 + 10.0)
        self.assertLess(f0_down, self.base_f0 - 10.0)
        self.assertEqual(detect_clicks(up, self.sr)[0], 0)
        self.assertEqual(detect_clicks(down, self.sr)[0], 0)

        # Cepstral VTL warp moves formant envelope downward (vtl>1) vs upward (vtl<1)
        longer_vt = cepstral_vtl_warp(self.base_wav, sr=self.sr, vtl_scale=1.08)
        shorter_vt = cepstral_vtl_warp(self.base_wav, sr=self.sr, vtl_scale=0.92)
        s_long = measure_formant_envelope_shift_pct(self.base_wav, longer_vt, sr=self.sr)
        s_short = measure_formant_envelope_shift_pct(self.base_wav, shorter_vt, sr=self.sr)
        self.assertLess(s_long["mod_formant_band_hz"], s_short["mod_formant_band_hz"])
        self.assertEqual(detect_clicks(longer_vt, self.sr)[0], 0)
        self.assertEqual(detect_clicks(shorter_vt, self.sr)[0], 0)

    def test_wsola_expressive_dial_and_18_reference_stems(self) -> None:
        urgent = apply_wsola_expressive_dial(self.base_wav, alpha=1.0, axis="calm_to_urgent", sr=self.sr)
        hushed = apply_wsola_expressive_dial(self.base_wav, alpha=1.0, axis="calm_to_hushed", sr=self.sr)
        self.assertGreater(float(np.sqrt(np.mean(urgent ** 2))), float(np.sqrt(np.mean(hushed ** 2))))
        self.assertEqual(detect_clicks(urgent, self.sr)[0], 0)
        self.assertEqual(detect_clicks(hushed, self.sr)[0], 0)

        refs = craft_wsola_dial_v2_refs(self.base_wav, sr=self.sr)
        self.assertEqual(len(refs), 18)
        self.assertIn("calm_to_urgent__1.00", refs)
        self.assertIn("blend__whispered_warning", refs)

    def test_mint_persona_variants_distinct_f0_and_vtl_profiles(self) -> None:
        minted = mint_persona_variants(
            self.base_wav,
            sr=self.sr,
            personas=("hero", "grumpy", "sage", "scout"),
            f0_range=(70.0, 260.0),
        )
        self.assertEqual(set(minted.keys()), {"hero", "grumpy", "sage", "scout"})
        f0s = {k: _median_voiced_f0(v, self.sr) for k, v in minted.items()}
        self.assertGreater(f0s["scout"], f0s["hero"] + 10.0)
        self.assertLess(f0s["sage"], f0s["hero"] - 8.0)
        self.assertLess(f0s["grumpy"], f0s["hero"] - 10.0)

        # Distinct vocal-tract formant envelopes (scout > hero > grumpy)
        c_scout = measure_formant_envelope_shift_pct(minted["hero"], minted["scout"], sr=self.sr)["mod_formant_band_hz"]
        c_grumpy = measure_formant_envelope_shift_pct(minted["hero"], minted["grumpy"], sr=self.sr)["mod_formant_band_hz"]
        self.assertGreater(c_scout, c_grumpy)

        # Zero clicks and clean abort fade-out
        for name, wav in minted.items():
            self.assertEqual(detect_clicks(wav, self.sr)[0], 0, f"Click detected in persona {name}")
        faded = apply_cosine_fade_out(minted["hero"], sr=self.sr, fade_ms=20.0)
        self.assertAlmostEqual(float(faded[-1]), 0.0, delta=1e-4)

        # Style slots + WAV roundtrip
        slots = craft_persona_style_slots(minted["sage"], sr=self.sr)
        self.assertEqual(set(slots.keys()), {"anchor_10s", "calm", "hushed", "urgent", "deadpan", "warm"})
        wav_bytes = float32_to_wav_bytes(minted["hero"], sr=self.sr)
        decoded, dec_sr = wav_bytes_to_float32(wav_bytes)
        self.assertEqual(dec_sr, self.sr)
        self.assertEqual(len(decoded), len(minted["hero"]))


class TestStreamingBpeAndProducerQueue(unittest.TestCase):
    def test_p6_c1_incremental_bpe_bypasses_32_char_push_text_stall(self) -> None:
        cfg_p6c1 = StreamingTTSConfig()
        self.assertEqual(cfg_p6c1.profile_id, "p6_c1")
        self.assertEqual(cfg_p6c1.prefill_text_len, 6)
        self.assertEqual(cfg_p6c1.first_chunk_frames, 1)
        self.assertEqual(cfg_p6c1.steady_chunk_frames, 4)
        self.assertTrue(cfg_p6c1.use_incremental_bpe_tokens)
        self.assertTrue(cfg_p6c1.tcp_nodelay)

        spoken = "one two three four five six seven eight nine ten eleven twelve"
        tok = _MockTokenizer()

        # p6_c1 path: uses push_text_tokens([tok]), emits chunk 1 immediately at token 6 (1 frame)
        sess_p6 = _MockMossStreamingSession(prefill_text_len=6, stall_chars=32)
        events_p6 = list(iter_incremental_bpe_frames(sess_p6, tok, spoken, config=cfg_p6c1))
        self.assertGreater(sess_p6.push_text_tokens_calls, 0)
        self.assertEqual(sess_p6.push_text_calls, 0)
        self.assertEqual(sess_p6.first_frame_at_bpe_call, 6)
        first_chunk = next(e for e in events_p6 if e["is_first"])
        self.assertEqual(len(first_chunk["frames"]), 1)
        self.assertTrue(events_p6[-1]["done"])
        self.assertFalse(events_p6[-1]["truncated"])

        # Legacy path: calls push_text() and stalls until >= 32 chars, first chunk waits for 2 frames
        cfg_legacy = cfg_p6c1.with_updates({"p6_c1_low_latency": False})
        self.assertFalse(cfg_legacy.use_incremental_bpe_tokens)
        self.assertEqual(cfg_legacy.first_chunk_frames, 2)
        sess_leg = _MockMossStreamingSession(prefill_text_len=6, stall_chars=32)
        events_leg = list(iter_incremental_bpe_frames(sess_leg, tok, spoken, config=cfg_legacy))
        self.assertEqual(sess_leg.push_text_tokens_calls, 0)
        self.assertGreater(sess_leg.push_text_calls, 0)
        self.assertGreaterEqual(sess_leg.first_frame_at_text_chars or 0, 32)
        first_leg = next(e for e in events_leg if e["is_first"])
        self.assertEqual(len(first_leg["frames"]), 2)

        # Instant cancellation via CancellationToken stops mid-stream cleanly
        sess_abort = _MockMossStreamingSession(prefill_text_len=6, stall_chars=32)
        ctok = CancellationToken("tts")
        emitted_before_abort = 0
        last_ev = None
        for ev in iter_incremental_bpe_frames(sess_abort, tok, spoken, config=cfg_p6c1, cancel_token=ctok):
            last_ev = ev
            if not ev["done"]:
                emitted_before_abort += 1
                ctok.cancel("user_barge_in")
        assert last_ev is not None
        self.assertEqual(emitted_before_abort, 1)
        self.assertTrue(last_ev["done"])
        self.assertTrue(last_ev["aborted"])

    def test_producer_queue_streamer_non_blocking_and_instant_abort(self) -> None:
        async def _run() -> None:
            streamer = ProducerQueueAudioStreamer(config=StreamingTTSConfig())
            ticks = 0

            async def _heartbeat() -> None:
                nonlocal ticks
                for _ in range(8):
                    await asyncio.sleep(0.005)
                    ticks += 1

            def _blocking_producer(abort_ev: threading.Event):
                for idx in range(1, 20):
                    if abort_ev.is_set():
                        yield AudioStreamChunk(
                            chunk_idx=idx,
                            pcm16_bytes=b"\x00\x00" * 16,
                            is_abort_tail=True,
                        )
                        return
                    time.sleep(0.012)
                    yield AudioStreamChunk(
                        chunk_idx=idx,
                        pcm16_bytes=b"\x10\x00" * 64,
                        is_first=(idx == 1),
                    )

            hb_task = asyncio.create_task(_heartbeat())
            received: list[AudioStreamChunk] = []
            async for ch in streamer.stream(_blocking_producer):
                received.append(ch)
                if len(received) == 3:
                    streamer.abort("barge_in_test")
            await hb_task

            self.assertGreaterEqual(ticks, 3, "AsyncIO event loop must stay unblocked during producer thread")
            self.assertTrue(streamer.aborted)
            self.assertIsNotNone(streamer.ttfa_ms)
            self.assertGreaterEqual(len(received), 3)
            self.assertLess(len(received), 10)

        asyncio.run(_run())

    def test_enable_tcp_nodelay_on_real_loopback_socket(self) -> None:
        self.assertFalse(enable_tcp_nodelay(None))
        srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv_sock.bind(("127.0.0.1", 0))
        srv_sock.listen(1)
        port = srv_sock.getsockname()[1]
        cli_sock = socket.create_connection(("127.0.0.1", port), timeout=2.0)
        acc_sock, _ = srv_sock.accept()
        try:
            self.assertTrue(enable_tcp_nodelay(cli_sock))
            self.assertTrue(enable_tcp_nodelay(acc_sock))
            self.assertNotEqual(cli_sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY), 0)
            self.assertNotEqual(acc_sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY), 0)
        finally:
            cli_sock.close()
            acc_sock.close()
            srv_sock.close()


class TestStudioChimeraConfigVoicePackAndUI(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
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
        self.kernel.close()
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
        except urllib.error.HTTPError as exc:
            try:
                return exc.code, json.loads(exc.read().decode("utf-8"))
            finally:
                exc.close()

    def test_studio_config_voice_pack_and_latency_telemetry(self) -> None:
        # Unauthenticated POST must fail closed
        c403, _ = self._req("POST", "/api/studio/chimera/config", {"wsola_expressive_dial": 0.5}, with_token=False)
        self.assertEqual(c403, 403)

        # Update streaming config
        c200, cfg = self._req(
            "POST",
            "/api/studio/chimera/config",
            {"p6_c1_low_latency": True, "wsola_expressive_dial": 0.65, "persona_preset": "sage"},
        )
        self.assertEqual(c200, 200)
        self.assertEqual(cfg["streaming_config"]["profile_id"], "p6_c1")
        self.assertAlmostEqual(cfg["streaming_config"]["wsola_expressive_dial"], 0.65, places=2)
        self.assertEqual(cfg["streaming_config"]["persona_preset"], "sage")

        # Mint voice persona from synthetic WAV
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(DEFAULT_DSP_SAMPLE_RATE)
            wf.writeframes(b"\x00\x04\x00\xfc" * 4000)
        wav_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        vc, vres = self._req(
            "POST",
            "/api/studio/chimera/voice_pack",
            {"source_name": "desk_mic_10s.wav", "persona_preset": "grumpy", "wav_b64": wav_b64},
        )
        self.assertEqual(vc, 200)
        self.assertTrue(vres["ok"])
        self.assertTrue(vres["voice_pack"]["custom_loaded"])
        self.assertEqual(vres["voice_pack"]["active_persona"], "grumpy")
        self.assertTrue(vres["preview_wav_b64"])

        # Turn emits ttfa, eos_to_pcm16, and adaptive_max_frames
        tc, tres = self._req(
            "POST",
            "/api/studio/chimera/turn",
            {"transcript": "Report current deployment health.", "is_final": True, "vad_speech": False, "eou_prob": 0.96},
        )
        self.assertEqual(tc, 200)
        self.assertGreaterEqual(tres["adaptive_max_frames"], 200)
        self.assertIn("ttfa", tres["timings_ms"])
        self.assertIn("eos_to_pcm16", tres["timings_ms"])
        self.assertEqual(tres["streaming_config"]["profile_id"], "p6_c1")

    def test_zero_eager_torch_or_numpy_and_ui_latency_pill_and_hygiene(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, kvlink.chimera; "
                "assert 'torch' not in sys.modules, 'eager torch!'; "
                "assert 'numpy' not in sys.modules, 'eager numpy!'",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

        # Hygiene scan across new/modified modules
        forbidden_brand = "ban" + "tam"
        forbidden_paths = ("/" + "mnt/w", "/" + "home/")
        for fpath in (
            REPO_ROOT / "kvlink" / "chimera" / "prosody_dsp.py",
            REPO_ROOT / "kvlink" / "chimera" / "streaming_tts.py",
            REPO_ROOT / "kvlink" / "chimera" / "chimerad.py",
            REPO_ROOT / "kvlink" / "chimera" / "__init__.py",
            REPO_ROOT / "studio" / "chimera_voice_ui.js",
        ):
            txt = fpath.read_text(encoding="utf-8")
            self.assertNotIn(forbidden_brand, txt.lower(), f"Prohibited branding in {fpath.name}")
            for fp in forbidden_paths:
                self.assertNotIn(fp, txt, f"Host path leak in {fpath.name}")

        # Verify new Studio DOM controls
        index_html = (REPO_ROOT / "studio" / "index.html").read_text(encoding="utf-8")
        for dom_id in (
            'id="chimera-latency-pill"',
            'id="chk-chimera-p6c1"',
            'id="range-chimera-wsola-dial"',
            'id="chimera-wsola-dial-val"',
            'id="select-chimera-persona"',
            'id="input-chimera-voice-wav"',
            'id="btn-chimera-mint-persona"',
        ):
            self.assertIn(dom_id, index_html)

        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("node not installed")
        mod_url = (REPO_ROOT / "studio" / "chimera_voice_ui.js").resolve().as_uri()
        js_code = f"""
        import {{ renderChimeraLatencyPillHtml }} from {json.dumps(mod_url)};
        const html = renderChimeraLatencyPillHtml(
          {{ ttfa_ms: 63.4, eos_to_pcm16_ms: 183.2, profile_id: "p6_c1" }},
          {{ wsola_expressive_dial: 0.75, persona_preset: "<img src=x onerror=alert(1)>" }}
        );
        if (!html.includes("63.4 ms") || !html.includes("183.2 ms") || !html.includes("0.75") || html.includes("<img")) {{
          throw new Error("Latency pill rendering/XSS failed: " + html);
        }}
        console.log("CHIMERA_LATENCY_PILL_OK");
        """
        nres = subprocess.run([node_bin, "--input-type=module", "-e", js_code], capture_output=True, text=True, check=False)
        self.assertEqual(nres.returncode, 0, f"Node test failed: {nres.stderr}")
        self.assertIn("CHIMERA_LATENCY_PILL_OK", nres.stdout)


if __name__ == "__main__":
    unittest.main()

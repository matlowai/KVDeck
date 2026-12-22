#!/usr/bin/env python3
"""Unit & integration tests for Stateful Streaming TTS (`/v1/mouth/stream`) and Neural Link X-Ray.

100% CPU-only (`pytest -v -p no:anyio -W error`). Covers:
  1. `IncrementalSpeechDeltaBuffer` (immediate flush on `"Hey! "`, zero `min_chars=24` stall)
     and `derive_mouth_stream_url`.
  2. `StatefulMouthStreamClient` full lifecycle:
       - `open` -> multi-chunk `push` -> `finish` (single continuous `stream_id`)
       - mid-turn `abort` on barge-in (idempotent teardown)
       - automatic backward-compatible fallback to `/v1/mouth/speak` on HTTP 404/405/501
  3. `DirectAudioSkydiveSession` + `DualMouthAdapter` end-to-end async voice turns:
       - continuous stateful streaming across multi-sentence LLM deltas
       - barge-in cancellation calling `/v1/mouth/stream` `action="abort"` + zero SHM leaks
       - seamless fallback to `/v1/mouth/speak` against an older sidecar
  4. Opt-in `Neural Link X-Ray` end-to-end gating:
       - zero overhead when off (`include_xray` omitted from `/v1/ear/project`, no `ear_xray` event)
       - enabled via WS `config` or `select_pipeline` (`include_xray=True`) -> `ear_xray` + `turn_complete`
  5. Studio v2 ES module & HTML calm-surface gating verification via Node.js.
"""
from __future__ import annotations

import asyncio
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from typing import Any, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kvlink.chimera.chimerad import ChimeraDaemon, OrganEndpointConfig
from kvlink.chimera.direct_audio_ws_server import (
    DirectAudioSkydiveSession,
    DualMouthAdapter,
)
from kvlink.chimera.flare_audio_bridge import (
    FLARE_AUDIO_HIDDEN_SIZE,
    PluggableEarBridge,
)
from kvlink.chimera.streaming_tts import (
    IncrementalSpeechDeltaBuffer,
    StatefulMouthStreamClient,
    _decode_mouth_response_pcm16,
    derive_mouth_stream_url,
)
from kvlink.studio.pipeline_topology import build_pipeline_topology

STUDIO_V2_DIR = REPO_ROOT / "studio_v2"


def _pcm16_tone(n_samples: int = 1920, amp: int = 3000) -> bytes:
    return b"".join(struct.pack("<h", amp if (i % 2 == 0) else -amp) for i in range(n_samples))


def _fake_bf16_b64(num_tokens: int = 12, hidden_size: int = FLARE_AUDIO_HIDDEN_SIZE) -> str:
    # BF16 1.0 == 0x3F80 (little-endian: b"\x80\x3f")
    raw = b"\x80\x3f" * (num_tokens * hidden_size)
    return base64.b64encode(raw).decode("ascii")


class _MockSidecarState:
    def __init__(self, *, support_mouth_stream: bool = True) -> None:
        self.support_mouth_stream = support_mouth_stream
        self.lock = threading.Lock()
        self.mouth_stream_calls: list[dict[str, Any]] = []
        self.mouth_speak_calls: list[dict[str, Any]] = []
        self.ear_project_calls: list[dict[str, Any]] = []
        self.open_streams: dict[str, dict[str, Any]] = {}
        self.stream_counter = 0
        self.aborted_stream_ids: list[str] = []


def _start_mock_sidecar(state: _MockSidecarState) -> tuple[ThreadingHTTPServer, int]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: Any) -> None:
            return

        def _send(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:
            cl = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(cl).decode("utf-8")) if cl > 0 else {}
            path = self.path.split("?", 1)[0]

            if path == "/v1/ear/project":
                with state.lock:
                    state.ear_project_calls.append(dict(body))
                res: dict[str, Any] = {
                    "ok": True,
                    "format": "processor_output",
                    "modality": "image",
                    "dtype": "bfloat16",
                    "num_tokens": 12,
                    "hidden_size": FLARE_AUDIO_HIDDEN_SIZE,
                    "effective_hz": 7.5,
                    "precomputed_embeddings_b64": _fake_bf16_b64(12, FLARE_AUDIO_HIDDEN_SIZE),
                }
                if body.get("include_xray"):
                    res["xray_tokens"] = [
                        {"idx": 0, "slot_type": "boundary", "label": "<audio_start>", "norm": 1.0, "rms": 0.022, "top_neighbors": []},
                        {"idx": 1, "slot_type": "prosody", "label": "PROS/0", "norm": 1.0, "rms": 0.022, "top_neighbors": [{"token": "[PROS]", "token_id": 10, "cosine": 0.06}]},
                        {"idx": 9, "slot_type": "speech", "label": "", "norm": 1.0, "rms": 0.022, "top_neighbors": [{"token": "part", "token_id": 949, "cosine": 0.43}, {"token": "party", "token_id": 4614, "cosine": 0.41}]},
                        {"idx": 10, "slot_type": "speech", "label": "", "norm": 1.0, "rms": 0.022, "top_neighbors": [{"token": "all", "token_id": 682, "cosine": 0.77}, {"token": "always", "token_id": 2744, "cosine": 0.51}]},
                        {"idx": 11, "slot_type": "speech", "label": "", "norm": 1.0, "rms": 0.022, "top_neighbors": [{"token": "long", "token_id": 1317, "cosine": 0.81}, {"token": "along", "token_id": 3235, "cosine": 0.49}]},
                    ]
                    res["xray_meta"] = {
                        "vocab_loaded": True,
                        "manifold": "Qwen4-35B-A3B",
                        "hidden_size": FLARE_AUDIO_HIDDEN_SIZE,
                        "num_tokens": 12,
                        "top_k": int(body.get("xray_top_k", 2)),
                        "compute_ms": 1.4,
                    }
                self._send(200, res)
                return

            if path == "/v1/mouth/stream":
                with state.lock:
                    state.mouth_stream_calls.append(dict(body))
                if not state.support_mouth_stream:
                    self._send(404, {"ok": False, "error": "Unknown POST route: /v1/mouth/stream"})
                    return
                action = str(body.get("action") or "").lower()
                if action == "open":
                    with state.lock:
                        state.stream_counter += 1
                        sid = f"mstream_test_{state.stream_counter}"
                        state.open_streams[sid] = {"deltas": [], "closed": False}
                    self._send(200, {
                        "ok": True,
                        "stream_id": sid,
                        "state": "open",
                        "sample_rate": int(body.get("sample_rate", 24_000)),
                        "provider_id": "mock_moss_tts_stream",
                    })
                    return
                if action == "push":
                    sid = str(body.get("stream_id") or "")
                    with state.lock:
                        st = state.open_streams.get(sid)
                        if st is None or st["closed"]:
                            self._send(404, {"ok": False, "error": f"Unknown stream {sid}"})
                            return
                        st["deltas"].append(str(body.get("text_delta", "")))
                        n_d = len(st["deltas"])
                    pcm_b64 = base64.b64encode(_pcm16_tone(1920, amp=2500 + n_d * 100)).decode("ascii")
                    self._send(200, {
                        "ok": True,
                        "stream_id": sid,
                        "state": "streaming",
                        "eof": False,
                        "sample_rate": 24_000,
                        "pcm16_b64": pcm_b64,
                        "ttfa_ms": 42.5,
                        "chunk_idx": n_d,
                        "provider_id": "mock_moss_tts_stream",
                    })
                    return
                if action == "finish":
                    sid = str(body.get("stream_id") or "")
                    with state.lock:
                        st = state.open_streams.get(sid)
                        if st is None or st["closed"]:
                            self._send(404, {"ok": False, "error": f"Unknown stream {sid}"})
                            return
                        st["closed"] = True
                    pcm_b64 = base64.b64encode(_pcm16_tone(960, amp=2200)).decode("ascii")
                    self._send(200, {
                        "ok": True,
                        "stream_id": sid,
                        "state": "closed",
                        "eof": True,
                        "sample_rate": 24_000,
                        "pcm16_b64": pcm_b64,
                        "ttfa_ms": 42.5,
                        "provider_id": "mock_moss_tts_stream",
                    })
                    return
                if action == "abort":
                    sid = str(body.get("stream_id") or "")
                    with state.lock:
                        st = state.open_streams.get(sid)
                        if st is not None:
                            st["closed"] = True
                        state.aborted_stream_ids.append(sid)
                    self._send(200, {"ok": True, "stream_id": sid, "aborted": True, "state": "aborted"})
                    return
                self._send(400, {"ok": False, "error": f"Bad action: {action}"})
                return

            if path == "/v1/mouth/speak":
                with state.lock:
                    state.mouth_speak_calls.append(dict(body))
                pcm_b64 = base64.b64encode(_pcm16_tone(1920, amp=3000)).decode("ascii")
                self._send(200, {
                    "ok": True,
                    "sample_rate": 24_000,
                    "pcm16_b64": pcm_b64,
                    "provider_id": "mock_moss_tts_speak",
                })
                return

            self._send(404, {"ok": False, "error": f"Unknown route: {path}"})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, port


class TestStatefulMouthStreamClient(unittest.TestCase):
    def test_derive_mouth_stream_url_and_incremental_delta_buffer(self) -> None:
        self.assertEqual(
            derive_mouth_stream_url("http://127.0.0.1:18830/v1/mouth/speak"),
            "http://127.0.0.1:18830/v1/mouth/stream",
        )
        self.assertEqual(
            derive_mouth_stream_url("http://127.0.0.1:18830/v1/mouth/stream"),
            "http://127.0.0.1:18830/v1/mouth/stream",
        )
        self.assertEqual(
            derive_mouth_stream_url("http://127.0.0.1:18830"),
            "http://127.0.0.1:18830/v1/mouth/stream",
        )

        # Short opening "Hey! " MUST flush immediately (zero 24-char artificial delay!)
        buf = IncrementalSpeechDeltaBuffer()
        self.assertEqual(buf.push("H"), [])
        self.assertEqual(buf.push("ey"), [])
        self.assertEqual(buf.push("! "), ["Hey! "])
        self.assertEqual(buf.push("How are you"), ["How ", "are "])
        self.assertEqual(buf.flush(), ["you"])
        self.assertEqual(buf.flush(), [])

    def test_stateful_stream_open_multi_push_finish_and_barge_in_abort(self) -> None:
        st = _MockSidecarState(support_mouth_stream=True)
        srv, port = _start_mock_sidecar(st)
        try:
            client = StatefulMouthStreamClient(mouth_url=f"http://127.0.0.1:{port}/v1/mouth/speak")
            # 1. Complete turn: open -> multi-chunk push -> finish
            handle = client.open_turn(steering_scales={"warm": 0.4}, sample_rate=24_000)
            self.assertEqual(handle.mode, "stateful_stream")
            self.assertTrue(client.stream_supported)
            self.assertIsNotNone(handle.stream_id)

            c1 = handle.push_delta("Hey! ")
            c2 = handle.push_delta("How are ")
            c3 = handle.push_delta("you today?")
            c_end = handle.finish()

            self.assertEqual(len(c1), 1)
            self.assertEqual(len(c2), 1)
            self.assertEqual(len(c3), 1)
            self.assertEqual(len(c_end), 1)
            self.assertTrue(handle.closed)
            self.assertEqual(len(st.mouth_speak_calls), 0)

            actions = [c["action"] for c in st.mouth_stream_calls]
            self.assertEqual(actions, ["open", "push", "push", "push", "finish"])
            sids = {c.get("stream_id") for c in st.mouth_stream_calls if c["action"] != "open"}
            self.assertEqual(sids, {handle.stream_id})

            # 2. Barge-in abort lifecycle (idempotent)
            handle2 = client.open_turn(steering_scales={}, sample_rate=24_000)
            _ = handle2.push_delta("Interrupt me ")
            abort_res = handle2.abort(reason="duplex_jepa_barge_in")
            self.assertTrue(abort_res.get("aborted"))
            self.assertIn(handle2.stream_id, st.aborted_stream_ids)
            # Subsequent pushes/finish/abort are clean no-ops
            self.assertEqual(handle2.push_delta("ignored"), [])
            self.assertEqual(handle2.finish(), [])
            handle2.abort(reason="second_abort_noop")
            self.assertEqual(st.aborted_stream_ids.count(handle2.stream_id), 1)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_automatic_fallback_to_mouth_speak_when_stream_endpoint_absent(self) -> None:
        st = _MockSidecarState(support_mouth_stream=False)
        srv, port = _start_mock_sidecar(st)
        try:
            client = StatefulMouthStreamClient(mouth_url=f"http://127.0.0.1:{port}/v1/mouth/speak")
            handle = client.open_turn(steering_scales={"calm": 0.25}, sample_rate=24_000)
            self.assertEqual(handle.mode, "fallback_speak")
            self.assertFalse(client.stream_supported)

            c1 = handle.push_delta("Hey! ")
            c2 = handle.push_delta("All good")
            c_end = handle.finish()
            self.assertEqual(len(c1), 1)
            self.assertEqual(len(c2), 0)
            self.assertEqual(len(c_end), 1)
            self.assertEqual([c["text"] for c in st.mouth_speak_calls], ["Hey!", "All good"])

            # Second turn skips probing /v1/mouth/stream again (cached capability)
            prev_stream_probes = len(st.mouth_stream_calls)
            handle2 = client.open_turn()
            self.assertEqual(handle2.mode, "fallback_speak")
            self.assertEqual(len(st.mouth_stream_calls), prev_stream_probes)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_decode_mouth_response_wav_with_extra_riff_chunks_before_data(self) -> None:
        pcm_expected = _pcm16_tone(128, amp=4321)
        # Build valid RIFF/WAVE with JUNK (odd size to test 2-byte alignment!), LIST/INFO, and fact chunks before data,
        # plus a trailing LIST chunk after data.
        fmt_payload = struct.pack("<HHIIHH", 1, 1, 24_000, 48_000, 2, 16)
        fmt_chunk = b"fmt " + struct.pack("<I", len(fmt_payload)) + fmt_payload
        junk_payload = b"ODD_JUNK_DATA"  # 13 bytes (odd -> requires 1-byte pad!)
        junk_chunk = b"JUNK" + struct.pack("<I", len(junk_payload)) + junk_payload + b"\x00"
        info_payload = b"INFO" + b"ISFT" + struct.pack("<I", 8) + b"KVDeck!\x00"
        list_chunk = b"LIST" + struct.pack("<I", len(info_payload)) + info_payload
        fact_payload = struct.pack("<I", 128)
        fact_chunk = b"fact" + struct.pack("<I", len(fact_payload)) + fact_payload
        data_chunk = b"data" + struct.pack("<I", len(pcm_expected)) + pcm_expected
        trailing_list = b"LIST" + struct.pack("<I", len(info_payload)) + info_payload
        body = b"WAVE" + fmt_chunk + junk_chunk + list_chunk + fact_chunk + data_chunk + trailing_list
        wav_bytes = b"RIFF" + struct.pack("<I", len(body)) + body

        # Hardcoded 44-byte slice would have been completely wrong here!
        self.assertNotEqual(wav_bytes[44:], pcm_expected)

        chunks = _decode_mouth_response_pcm16({"audio_wav_b64": base64.b64encode(wav_bytes).decode("ascii")})
        self.assertEqual(chunks, [pcm_expected])

        # Non-RIFF bytes in audio_wav_b64 MUST be rejected unless raw PCM is explicitly signaled
        with self.assertRaises(ValueError):
            _decode_mouth_response_pcm16({"audio_wav_b64": base64.b64encode(pcm_expected).decode("ascii")})

        # Explicitly signaled headerless raw PCM succeeds cleanly
        raw_chunks = _decode_mouth_response_pcm16(
            {"audio_wav_b64": base64.b64encode(pcm_expected).decode("ascii"), "raw_pcm": True}
        )
        self.assertEqual(raw_chunks, [pcm_expected])

    def test_stream_supported_cooldown_recovers_after_transient_404(self) -> None:
        fake_now = [1000.0]
        st = _MockSidecarState(support_mouth_stream=False)
        srv, port = _start_mock_sidecar(st)
        try:
            client = StatefulMouthStreamClient(
                mouth_url=f"http://127.0.0.1:{port}/v1/mouth/speak",
                retry_cooldown_s=60.0,
                clock_fn=lambda: fake_now[0],
            )
            # 1. Transient 404 -> fallback_speak + cooldown armed
            h1 = client.open_turn()
            self.assertEqual(h1.mode, "fallback_speak")
            self.assertFalse(client.stream_supported)
            self.assertEqual(client.stream_probe_retry_after, 1060.0)
            probes_after_1 = len(st.mouth_stream_calls)
            self.assertEqual(probes_after_1, 1)

            # 2. Sidecar recovers, but cooldown has NOT expired yet -> stays on fallback without probing
            st.support_mouth_stream = True
            fake_now[0] = 1030.0
            h2 = client.open_turn()
            self.assertEqual(h2.mode, "fallback_speak")
            self.assertEqual(len(st.mouth_stream_calls), probes_after_1)

            # 3. Once cooldown expires -> automatically re-probes and recovers to stateful_stream!
            fake_now[0] = 1060.0
            h3 = client.open_turn()
            self.assertEqual(h3.mode, "stateful_stream")
            self.assertTrue(client.stream_supported)
            self.assertIsNone(client.stream_probe_retry_after)
            self.assertEqual(len(st.mouth_stream_calls), probes_after_1 + 1)
            self.assertIsNotNone(h3.stream_id)
            h3.finish()
        finally:
            srv.shutdown()
            srv.server_close()

    def test_push_delta_thread_safety_concurrent_abort_and_finish(self) -> None:
        pcm_b64 = base64.b64encode(_pcm16_tone(128, amp=1500)).decode("ascii")

        # 1. Stateful stream: abort() MUST NOT deadlock when push_delta() is blocked in HTTP I/O,
        #    and an in-flight push returning 404 or stale audio after abort MUST cleanly return [].
        push_entered = threading.Event()
        release_push = threading.Event()
        abort_called = threading.Event()
        post_calls: list[dict[str, Any]] = []
        post_lock = threading.Lock()

        def _gated_stream_post(url: str, payload: Mapping[str, Any], _timeout: float) -> tuple[int, dict[str, Any]]:
            body = dict(payload)
            with post_lock:
                post_calls.append(body)
            action = body.get("action")
            if action == "open":
                return 200, {"ok": True, "stream_id": "sid_race_1", "sample_rate": 24_000, "provider_id": "mock_stream"}
            if action == "push":
                push_entered.set()
                release_push.wait(timeout=3.0)
                if abort_called.is_set():
                    return 404, {"ok": False, "error": "stream aborted"}
                return 200, {"ok": True, "pcm16_b64": pcm_b64, "ttfa_ms": 33.0, "provider_id": "mock_stream"}
            if action == "abort":
                abort_called.set()
                return 200, {"ok": True, "aborted": True, "stream_id": body.get("stream_id")}
            return 200, {"ok": True, "pcm16_b64": pcm_b64}

        client = StatefulMouthStreamClient(
            mouth_url="http://127.0.0.1:18830/v1/mouth/speak",
            post_json_fn=_gated_stream_post,
        )
        handle = client.open_turn(steering_scales={"warm": 0.3})
        push_result: dict[str, Any] = {}

        def _run_push() -> None:
            try:
                push_result["chunks"] = handle.push_delta("In flight ")
            except Exception as exc:  # pragma: no cover
                push_result["error"] = exc

        t_push = threading.Thread(target=_run_push, daemon=True)
        t_push.start()
        self.assertTrue(push_entered.wait(timeout=2.0), "push_delta did not enter HTTP post")

        # Abort while push_delta is mid-HTTP — must complete immediately without lock deadlock!
        abort_res = handle.abort(reason="barge_in_race")
        self.assertTrue(abort_res.get("aborted"))
        self.assertTrue(handle.aborted)
        self.assertTrue(handle.closed)

        release_push.set()
        t_push.join(timeout=2.0)
        self.assertFalse(t_push.is_alive())
        self.assertNotIn("error", push_result)
        self.assertEqual(push_result["chunks"], [])
        self.assertEqual(handle.audio_chunks_received, 0)
        # Subsequent push after abort is a clean no-op
        calls_before = len(post_calls)
        self.assertEqual(handle.push_delta("after abort"), [])
        self.assertEqual(len(post_calls), calls_before)

        # 2. Fallback speak mode: concurrent push_delta() + finish() never double-speak or lose counts
        speak_calls: list[dict[str, Any]] = []
        speak_lock = threading.Lock()

        def _fallback_post(url: str, payload: Mapping[str, Any], _timeout: float) -> tuple[int, dict[str, Any]]:
            if url.endswith("/v1/mouth/stream"):
                return 404, {"ok": False, "error": "no stream"}
            with speak_lock:
                speak_calls.append(dict(payload))
            return 200, {"ok": True, "pcm16_b64": pcm_b64, "ttfa_ms": 19.5, "provider_id": "mock_fallback"}

        fb_client = StatefulMouthStreamClient(
            mouth_url="http://127.0.0.1:18830/v1/mouth/speak",
            post_json_fn=_fallback_post,
        )
        fb_handle = fb_client.open_turn(
            steering_scales={"warm": 0.4},
            style_cue="whisper",
            temperature=0.72,
            max_frames=320,
            sample_rate=24_000,
        )
        self.assertEqual(fb_handle.mode, "fallback_speak")

        n_workers = 12
        start_barrier = threading.Barrier(n_workers + 1)
        errors: list[Exception] = []
        total_returned_chunks = 0
        chunks_lock = threading.Lock()

        def _push_worker(idx: int) -> None:
            nonlocal total_returned_chunks
            try:
                start_barrier.wait(timeout=2.0)
                res = fb_handle.push_delta(f"Sentence {idx}. ")
                with chunks_lock:
                    total_returned_chunks += len(res)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        def _finish_worker() -> None:
            nonlocal total_returned_chunks
            try:
                start_barrier.wait(timeout=2.0)
                res = fb_handle.finish("Final tail")
                with chunks_lock:
                    total_returned_chunks += len(res)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        workers = [threading.Thread(target=_push_worker, args=(i,), daemon=True) for i in range(n_workers)]
        workers.append(threading.Thread(target=_finish_worker, daemon=True))
        for w in workers:
            w.start()
        for w in workers:
            w.join(timeout=3.0)
            self.assertFalse(w.is_alive())

        self.assertEqual(errors, [])
        self.assertTrue(fb_handle.closed)
        self.assertEqual(fb_handle._fallback_buf, "")
        self.assertEqual(fb_handle.pushed_chunks, len(speak_calls))
        self.assertEqual(fb_handle.audio_chunks_received, total_returned_chunks)
        spoken_texts = [c["text"] for c in speak_calls]
        # Zero duplicate sentences spoken across concurrent push_delta + finish!
        self.assertEqual(len(spoken_texts), len(set(spoken_texts)))
        self.assertGreaterEqual(len(speak_calls), 1)
        # Verify prosody & synthesis controls were preserved in fallback_speak payload!
        first_call = speak_calls[0]
        self.assertEqual(first_call["steering_scales"], {"warm": 0.4})
        self.assertEqual(first_call["style_cue"], "whisper")
        self.assertAlmostEqual(first_call["temperature"], 0.72)
        self.assertEqual(first_call["max_frames"], 320)
        self.assertEqual(first_call["sample_rate"], 24_000)


class TestDirectAudioSessionStatefulMouthAndXray(unittest.TestCase):
    def test_session_streams_single_mouth_turn_and_gates_xray(self) -> None:
        st = _MockSidecarState(support_mouth_stream=True)
        srv, port = _start_mock_sidecar(st)
        try:
            async def _run() -> None:
                ear_url = f"http://127.0.0.1:{port}/v1/ear/project"
                mouth_url = f"http://127.0.0.1:{port}/v1/mouth/speak"
                client = StatefulMouthStreamClient(mouth_url=mouth_url)
                mouth = DualMouthAdapter(mode="moss_realtime", live_mouth_stream_client=client)
                ear = PluggableEarBridge(ear_http_url=ear_url, include_xray=False)

                reply = "Hey! Your neural link is ready, so say anything you like and I will answer."

                async def _streaming_brain(turn_ctx: dict[str, Any]) -> dict[str, Any]:
                    on_text = turn_ctx["on_text_delta"]
                    for chunk in re.findall(r"\S+\s*", reply):
                        await on_text(chunk)
                        await asyncio.sleep(0.005)
                    return {
                        "ok": True,
                        "brain_mode": "live_neural",
                        "provider_id": "test-brain",
                        "content": reply,
                        "token_ids": [1, 2, 3, 4],
                    }

                _streaming_brain.is_live_neural = True  # type: ignore[attr-defined]
                events: list[dict[str, Any]] = []
                audio_out: list[bytes] = []

                async def _send_json(ev: dict[str, Any]) -> None:
                    events.append(ev)

                async def _send_bytes(b: bytes) -> None:
                    audio_out.append(b)

                sess = DirectAudioSkydiveSession(
                    ear_bridge=ear,
                    mouth_adapter=mouth,
                    brain_turn_fn=_streaming_brain,
                    ear_mode="live_neural",
                    brain_mode="live_neural",
                    send_json_fn=_send_json,
                    send_bytes_fn=_send_bytes,
                    chunk_delay_s=0.0,
                    include_xray=False,
                )

                # Turn 1: X-Ray OFF -> zero include_xray sent, zero ear_xray events!
                await sess.commit_utterance(pcm16_override=_pcm16_tone(3200), wait_for_completion=True)
                self.assertEqual(len(st.ear_project_calls), 1)
                self.assertNotIn("include_xray", st.ear_project_calls[0])
                self.assertFalse(any(e.get("type") == "ear_xray" for e in events))
                self.assertGreater(len(audio_out), 0)

                # Verify single continuous stateful /v1/mouth/stream turn
                open_calls = [c for c in st.mouth_stream_calls if c["action"] == "open"]
                push_calls = [c for c in st.mouth_stream_calls if c["action"] == "push"]
                finish_calls = [c for c in st.mouth_stream_calls if c["action"] == "finish"]
                self.assertEqual(len(open_calls), 1)
                self.assertGreaterEqual(len(push_calls), 2)
                # The voice gets its first 12 words together, then the rest as it is written.
                self.assertEqual(len(push_calls[0]["text_delta"].split()), 12)
                self.assertEqual(open_calls[0]["prefill_text_len"], 12)
                self.assertEqual(len(finish_calls), 1)
                self.assertEqual(len(st.mouth_speak_calls), 0)

                turn1_complete = [e for e in events if e.get("type") == "turn_complete"][-1]
                self.assertEqual(turn1_complete["mouth_stream_mode"], "stateful_stream")
                self.assertNotIn("xray_tokens", turn1_complete)

                # Turn 2: Enable Neural Link X-Ray via WS config -> ear_xray emitted + turn_complete includes tokens!
                ack = await sess.handle_control_message({"type": "config", "include_xray": True})
                self.assertTrue(ack["include_xray"])
                events.clear()
                await sess.commit_utterance(pcm16_override=_pcm16_tone(3200), wait_for_completion=True)
                self.assertEqual(len(st.ear_project_calls), 2)
                self.assertTrue(st.ear_project_calls[1].get("include_xray"))

                xray_events = [e for e in events if e.get("type") == "ear_xray"]
                self.assertEqual(len(xray_events), 1)
                toks = xray_events[0]["xray_tokens"]
                self.assertEqual(toks[1]["slot_type"], "prosody")
                self.assertEqual(toks[2]["top_neighbors"][0]["token"], "part")
                self.assertAlmostEqual(toks[2]["top_neighbors"][0]["cosine"], 0.43, places=2)
                turn2_complete = [e for e in events if e.get("type") == "turn_complete"][-1]
                self.assertEqual(len(turn2_complete["xray_tokens"]), 5)

                await sess.close()

            asyncio.run(_run())
        finally:
            srv.shutdown()
            srv.server_close()

    def test_barge_in_aborts_active_stateful_mouth_stream(self) -> None:
        st = _MockSidecarState(support_mouth_stream=True)
        srv, port = _start_mock_sidecar(st)
        try:
            async def _run() -> None:
                ear_url = f"http://127.0.0.1:{port}/v1/ear/project"
                mouth_url = f"http://127.0.0.1:{port}/v1/mouth/speak"
                client = StatefulMouthStreamClient(mouth_url=mouth_url)
                mouth = DualMouthAdapter(mode="moss_realtime", live_mouth_stream_client=client)
                ear = PluggableEarBridge(ear_http_url=ear_url)
                first_chunk_sent = asyncio.Event()

                async def _slow_brain(turn_ctx: dict[str, Any]) -> dict[str, Any]:
                    on_text = turn_ctx["on_text_delta"]
                    await on_text("Hey! ")
                    await asyncio.sleep(0.05)
                    for i in range(12):
                        if turn_ctx["cancel_event"].is_set():
                            break
                        await on_text(f"word{i} ")
                        await asyncio.sleep(0.03)
                    return {"ok": True, "brain_mode": "live_neural", "content": "Hey!"}

                _slow_brain.is_live_neural = True  # type: ignore[attr-defined]

                async def _on_json(ev: dict[str, Any]) -> None:
                    if ev.get("type") == "speak_chunk":
                        first_chunk_sent.set()

                sess = DirectAudioSkydiveSession(
                    ear_bridge=ear,
                    mouth_adapter=mouth,
                    brain_turn_fn=_slow_brain,
                    ear_mode="live_neural",
                    brain_mode="live_neural",
                    send_json_fn=_on_json,
                    chunk_delay_s=0.01,
                )
                task = await sess.commit_utterance(pcm16_override=_pcm16_tone(3200), wait_for_completion=False)
                self.assertIsNotNone(task)
                await asyncio.wait_for(first_chunk_sent.wait(), timeout=5.0)

                barge_ev = await sess.handle_barge_in(reason="test_mid_turn_barge_in")
                self.assertEqual(barge_ev["type"], "barge_in_flush")
                self.assertEqual(barge_ev["active_shm_spans"], 0)
                self.assertGreaterEqual(len(st.aborted_stream_ids), 1)
                await sess.close()

            asyncio.run(_run())
        finally:
            srv.shutdown()
            srv.server_close()

    def test_chimerad_select_pipeline_and_topology_expose_xray_and_stream_protocol(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            daemon = ChimeraDaemon(
                mode="live",
                endpoints=OrganEndpointConfig(
                    ear_url="http://127.0.0.1:18830/v1/ear/project",
                    mouth_url="http://127.0.0.1:18830/v1/mouth/speak",
                    reflex_url="http://127.0.0.1:18830/v1/reflex/tick",
                    igor_audio_url="http://127.0.0.1:18820",
                ),
                audit_dir=Path(td),
            )
            topo0 = build_pipeline_topology(None, daemon)
            self.assertFalse(topo0["include_xray"])
            self.assertEqual(topo0["audio_out"]["streaming_protocol"], "stateful_stream")
            self.assertTrue(topo0["audio_out"]["stream_endpoint_url"].endswith("/v1/mouth/stream"))

            daemon.update_pipeline({"include_xray": True})
            topo1 = build_pipeline_topology(None, daemon)
            self.assertTrue(topo1["include_xray"])
            self.assertTrue(daemon.ear_bridge.include_xray)

            sess = daemon.create_direct_audio_session()
            self.assertTrue(sess.include_xray)
            self.assertTrue(sess.mouth.supports_stateful_stream)

    def test_session_end_to_end_fallback_to_mouth_speak(self) -> None:
        st = _MockSidecarState(support_mouth_stream=False)
        srv, port = _start_mock_sidecar(st)
        try:
            async def _run() -> None:
                ear_url = f"http://127.0.0.1:{port}/v1/ear/project"
                mouth_url = f"http://127.0.0.1:{port}/v1/mouth/speak"
                client = StatefulMouthStreamClient(mouth_url=mouth_url)
                mouth = DualMouthAdapter(mode="moss_realtime", live_mouth_stream_client=client)
                ear = PluggableEarBridge(ear_http_url=ear_url)

                async def _brain(turn_ctx: dict[str, Any]) -> dict[str, Any]:
                    await turn_ctx["on_text_delta"]("Hey! ")
                    await turn_ctx["on_text_delta"]("Fallback works cleanly.")
                    return {"ok": True, "brain_mode": "live_neural", "content": "Hey! Fallback works cleanly."}

                _brain.is_live_neural = True  # type: ignore[attr-defined]
                events: list[dict[str, Any]] = []

                async def _on_json(ev: dict[str, Any]) -> None:
                    events.append(ev)

                sess = DirectAudioSkydiveSession(
                    ear_bridge=ear,
                    mouth_adapter=mouth,
                    brain_turn_fn=_brain,
                    ear_mode="live_neural",
                    brain_mode="live_neural",
                    send_json_fn=_on_json,
                    chunk_delay_s=0.0,
                )
                await sess.commit_utterance(pcm16_override=_pcm16_tone(3200), wait_for_completion=True)
                self.assertFalse(client.stream_supported)
                self.assertGreaterEqual(len(st.mouth_speak_calls), 1)
                tc = [e for e in events if e.get("type") == "turn_complete"][-1]
                self.assertEqual(tc["mouth_stream_mode"], "fallback_speak")
                await sess.close()

            asyncio.run(_run())
        finally:
            srv.shutdown()
            srv.server_close()


class TestStudioV2NeuralXrayFrontend(unittest.TestCase):
    def test_neural_xray_module_gating_rendering_and_calm_html_defaults(self) -> None:
        html_src = (STUDIO_V2_DIR / "index.html").read_text(encoding="utf-8")
        self.assertIn('id="voice-xray-strip"', html_src)
        self.assertIn('class="voice-xray-strip dev-only is-hidden"', html_src)
        self.assertIn('id="inspector-xray-panel"', html_src)
        self.assertIn('class="inspector-xray-panel is-hidden"', html_src)

        xray_js = STUDIO_V2_DIR / "modules" / "neural_xray.js"
        self.assertTrue(xray_js.is_file())
        node = shutil.which("node")
        self.assertIsNotNone(node, "node binary is required for JS verification")

        for mod in (
            xray_js,
            STUDIO_V2_DIR / "modules" / "theme_manager.js",
            STUDIO_V2_DIR / "modules" / "settings_modal.js",
            STUDIO_V2_DIR / "modules" / "inspector_drawer.js",
            STUDIO_V2_DIR / "modules" / "door_voice.js",
            STUDIO_V2_DIR / "app.js",
        ):
            proc = subprocess.run([node, "--check", str(mod)], capture_output=True, text=True, timeout=10)
            self.assertEqual(proc.returncode, 0, f"node --check failed for {mod.name}:\n{proc.stderr}")

        xray_uri = xray_js.resolve().as_uri()
        theme_uri = (STUDIO_V2_DIR / "modules" / "theme_manager.js").resolve().as_uri()
        script = f"""
        import {{
          formatXrayTokenChip,
          renderNeuralXrayStripHtml,
          shouldShowNeuralXray,
        }} from {json.dumps(xray_uri)};
        import {{
          getDevMode,
          getNeuralLinkXray,
          initThemeAndPrefs,
        }} from {json.dumps(theme_uri)};

        // 1. Calm defaults: BOTH Developer Mode and Neural Link X-Ray are OFF by default
        if (getDevMode() !== false || getNeuralLinkXray() !== false) {{
          throw new Error("Expected devMode=false and neuralLinkXray=false by default");
        }}
        const initPrefs = initThemeAndPrefs();
        if (initPrefs.devMode !== false || initPrefs.neuralLinkXray !== false) {{
          throw new Error("initThemeAndPrefs must default devMode & neuralLinkXray to false");
        }}

        // 2. Strict gating: X-Ray renders ONLY when BOTH devMode and neuralLinkXray are true
        if (shouldShowNeuralXray({{ devMode: false, neuralLinkXray: false }})) throw new Error("Must be false");
        if (shouldShowNeuralXray({{ devMode: false, neuralLinkXray: true }})) throw new Error("Must stay hidden when devMode=false");
        if (shouldShowNeuralXray({{ devMode: true, neuralLinkXray: false }})) throw new Error("Must stay hidden when opt-in toggle is off");
        if (!shouldShowNeuralXray({{ devMode: true, neuralLinkXray: true }})) throw new Error("Must be true when both are enabled");

        // 3. Token formatting & HTML rendering with XSS escaping
        const prosChip = formatXrayTokenChip({{ idx: 1, slot_type: "prosody", label: "PROS/0", top_neighbors: [{{ token: "[PROS]", cosine: 0.04 }}] }});
        if (prosChip.slotType !== "prosody" || prosChip.displayText !== "[PROS/0]") {{
          throw new Error("Unexpected prosody chip: " + JSON.stringify(prosChip));
        }}
        const spChip = formatXrayTokenChip({{
          idx: 9,
          slot_type: "speech",
          top_neighbors: [
            {{ token: "part", token_id: 949, cosine: 0.43 }},
            {{ token: "party", token_id: 4614, cosine: 0.41 }},
          ],
        }});
        if (spChip.displayText !== "part/party" || spChip.cosineText !== "0.43" || spChip.cosineBand !== "mid") {{
          throw new Error("Unexpected speech chip: " + JSON.stringify(spChip));
        }}
        const html = renderNeuralXrayStripHtml({{
          turn_id: 3,
          effective_hz: 7.5,
          hidden_size: 2048,
          xray_meta: {{ manifold: "Qwen4-35B-A3B", vocab_loaded: true, compute_ms: 1.8 }},
          xray_tokens: [
            {{ idx: 1, slot_type: "prosody", label: "PROS/0", top_neighbors: [{{ token: "[PROS]", cosine: 0.05 }}] }},
            {{ idx: 9, slot_type: "speech", top_neighbors: [{{ token: "part", cosine: 0.43 }}, {{ token: "party", cosine: 0.41 }}] }},
            {{ idx: 10, slot_type: "speech", top_neighbors: [{{ token: "all", cosine: 0.77 }}] }},
            {{ idx: 11, slot_type: "speech", top_neighbors: [{{ token: "<script>long</script>", cosine: 0.81 }}] }},
          ],
        }}, {{ compact: true }});
        if (!html.includes("part/party") || !html.includes("0.43") || !html.includes("0.77") || !html.includes("0.81")) {{
          throw new Error("Missing expected X-Ray token values in rendered HTML");
        }}
        if (html.includes("<script>")) {{
          throw new Error("XSS escape failure in X-Ray HTML");
        }}
        console.log("NEURAL_XRAY_FRONTEND_OK");
        """
        proc = subprocess.run([node, "--input-type=module", "-e", script], capture_output=True, text=True, timeout=10)
        self.assertEqual(proc.returncode, 0, f"Node X-Ray check failed:\n{proc.stderr}")
        self.assertIn("NEURAL_XRAY_FRONTEND_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()

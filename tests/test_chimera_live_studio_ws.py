#!/usr/bin/env python3
"""Comprehensive CPU End-to-End Tests for Talk-to-Chimera Live Studio & Direct Neural Audio WS Engine.

Zero GPU touch (`CUDA_VISIBLE_DEVICES=""`). Verifies:
  1. `20 ms` atomic PCM16 WS framing (`320` samples / `640` bytes @ `16 kHz` mono) +
     dynamic `FrameTickAccumulator` driven by each organ's `config.json` (`20 ms` v5,
     `40 ms` 25 Hz, `80 ms` v4b + `8x10 ms` DSP sub-frames).
  2. Dynamic shape compatibility across `PlatoEar v3` (`[T/2+6, 2048]`), `PlatoEar v4`
     (`[T/2+6, 2048]`), and `PlatoEar v5` variable dynamic-zoom (`[L+10, 2048]`) via `config.json`.
  3. Abrupt WebSocket disconnect & mid-span `asyncio.CancelledError` -> `0` leaked
     `/dev/shm/kvdeck_platoear_*` segments + `reap_stale_shm_spans` dead-vs-live PID safety.
  4. 5x rapid consecutive mid-sentence barge-ins -> exact `PreTurnSnapshotHandle` 30-layer
     GDN + KV snapshot restore order, zero stale bleed, zero GDN epoch drift, zero async tool deadlock.
  5. `Chimera-Skydive` 4-channel async voice + parallel tool execution (non-blocking `Duplex-JEPA`
     ticks while tool executes, clean next-turn-boundary delivery).
  6. Studio REST/WS endpoints (`/ws/studio/chimera/direct_audio`, `/api/studio/chimera/organs`,
     `/api/studio/chimera/organs/select`, `/api/studio/chimera/telemetry`), `SteerSpeech` 8-dial
     clamping, `launch_chimera_studio --dry-run` CLI, `Moonshine`-removal check, Node pure UI
     helpers, and zero-banned-term firewall check.
"""
from __future__ import annotations

import asyncio
import base64
import json
import math
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Optional
import unittest
import urllib.error
import urllib.request
import uuid

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kvlink.chimera import (
    ATOMIC_WS_FRAME_BYTES,
    ATOMIC_WS_FRAME_MS,
    ATOMIC_WS_FRAME_SAMPLES,
    ATOMIC_WS_SAMPLE_RATE,
    DEFAULT_BRAIN_MAX_TOKENS,
    FLARE_AUDIO_HIDDEN_SIZE,
    FLARE_AUDIO_SHM_PREFIX,
    QWEN4_GDN_RECURRENT_LAYERS,
    STEERSPEECH_ALPHA_MAX_ANGRY,
    STEERSPEECH_DIAL_AXES,
    AsyncToolRequest,
    ChimeraStudioLaunchConfig,
    DirectAudioSkydiveSession,
    DirectAudioWsServer,
    DualMouthAdapter,
    DuplexJepaReflexHook,
    FrameTickAccumulator,
    PlatoEarCartridgeRegistry,
    PluggableEarBridge,
    RetconRollbackManager,
    RetconShearB10Ledger,
    ShmBf16AudioSpanWriter,
    SteerSpeechCH3v3DialClamp,
    count_shm_spans,
    reap_stale_shm_spans,
    run_chimera_studio_dry_run,
)
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.server import StudioHTTPServer


def _make_pcm16_tone(
    duration_s: float,
    *,
    sr: int = ATOMIC_WS_SAMPLE_RATE,
    amp: float = 0.25,
    f0_hz: float = 180.0,
    mod_hz: float = 0.0,
) -> bytes:
    n = int(round(duration_s * sr))
    out = bytearray(n * 2)
    two_pi = 2.0 * math.pi
    for i in range(n):
        t = i / float(sr)
        env = amp * (0.5 + 0.5 * math.sin(two_pi * mod_hz * t)) if mod_hz > 0 else amp
        sig = env * (0.65 * math.sin(two_pi * f0_hz * t) + 0.35 * math.sin(two_pi * 2.0 * f0_hz * t))
        val = max(-32767, min(32767, int(round(sig * 32767.0))))
        struct.pack_into("<h", out, i * 2, val)
    return bytes(out)


def _make_20ms_frame(amp: float = 0.20, f0_hz: float = 180.0) -> bytes:
    frame = _make_pcm16_tone(0.020, amp=amp, f0_hz=f0_hz)
    assert len(frame) == ATOMIC_WS_FRAME_BYTES
    return frame


class TestAtomic20msFramingAndDynamicTickAccumulator(unittest.TestCase):
    def test_20ms_atomic_framing_and_dynamic_organ_tick_accumulation(self) -> None:
        self.assertEqual(ATOMIC_WS_SAMPLE_RATE, 16_000)
        self.assertEqual(ATOMIC_WS_FRAME_MS, 20)
        self.assertEqual(ATOMIC_WS_FRAME_SAMPLES, 320)
        self.assertEqual(ATOMIC_WS_FRAME_BYTES, 640)

        frame_20ms = _make_20ms_frame()

        # 1. Duplex-JEPA v5 / PlatoEar v5: tick_ms = 20 (1 atomic frame -> 1 tick)
        acc_v5 = FrameTickAccumulator.from_organ_config({"tick_ms": 20}, strict_atomic_input=True)
        self.assertEqual(acc_v5.tick_ms, 20.0)
        self.assertEqual(acc_v5.frames_per_tick, 1)
        ticks = acc_v5.push_atomic_frame(frame_20ms)
        self.assertEqual(len(ticks), 1)
        self.assertEqual(len(ticks[0]), 640)

        # 2. Future 25 Hz organ: input_frame_rate_hz = 25 -> tick_ms = 40 (2 atomic frames -> 1 tick)
        acc_25hz = FrameTickAccumulator.from_organ_config({"input_frame_rate_hz": 25.0}, strict_atomic_input=True)
        self.assertEqual(acc_25hz.tick_ms, 40.0)
        self.assertEqual(acc_25hz.frames_per_tick, 2)
        self.assertEqual(acc_25hz.push_atomic_frame(frame_20ms), [])
        ticks_40 = acc_25hz.push_atomic_frame(frame_20ms)
        self.assertEqual(len(ticks_40), 1)
        self.assertEqual(len(ticks_40[0]), 1280)

        # 3. Duplex-JEPA v4b / PlatoEar v4: input_frame_rate_hz = 12.5 -> tick_ms = 80 (4 atomic frames -> 1 tick)
        acc_v4b = FrameTickAccumulator.from_organ_config({"input_frame_rate_hz": 12.5}, strict_atomic_input=True)
        self.assertEqual(acc_v4b.tick_ms, 80.0)
        self.assertEqual(acc_v4b.frames_per_tick, 4)
        for _ in range(3):
            self.assertEqual(acc_v4b.push_atomic_frame(frame_20ms), [])
        ticks_80 = acc_v4b.push_atomic_frame(frame_20ms)
        self.assertEqual(len(ticks_80), 1)
        self.assertEqual(len(ticks_80[0]), 2560)

        # Verify 8x10 ms DSP sub-frame slicing for PlatoEar v4
        dsp_subs = acc_v4b.iter_10ms_dsp_subframes(ticks_80[0])
        self.assertEqual(len(dsp_subs), 8)
        self.assertTrue(all(len(s) == 320 for s in dsp_subs))

        # Live hot-swap reconfiguration (80 ms -> 20 ms) with zero WS refactor
        acc_v4b.reconfigure_tick_ms(20.0)
        self.assertEqual(acc_v4b.frames_per_tick, 1)
        self.assertEqual(len(acc_v4b.push_atomic_frame(frame_20ms)), 1)

        # Strict atomic framing rejects wrong-sized frames fail-closed
        with self.assertRaises(ValueError):
            acc_v5.push_atomic_frame(b"\x00" * 100)
        with self.assertRaises(ValueError):
            acc_v5.reconfigure_tick_ms(30.0)  # not integer multiple of 20 ms


class TestDynamicPlatoEarCartridgeShapes(unittest.TestCase):
    def test_v3_v4_and_v5_dynamic_zoom_shapes_from_config_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            v3_cfg = {
                "display_name": "PlatoEar v3 (6.25 Hz · 52.4 MB)",
                "category": "Direct Neural Audio",
                "version": "v3_cfg",
                "architecture": "TemporalAudioToQwen4ProjectorV3",
                "weights_file": "platoear_v3_bridge.safetensors",
                "qwen_dim": 2048,
                "input_frame_rate_hz": 12.5,
                "output_frame_rate_hz": 6.25,
                "num_prosody_tokens": 4,
                "size_bf16_mb": 52.41,
            }
            v4_cfg = {
                "display_name": "PlatoEar v4 (Multi-Depth + 8x10ms DSP · 51.9 MB)",
                "category": "Direct Neural Audio",
                "version": "v4_cfg",
                "architecture": "TemporalAudioToQwen4ProjectorV4Universal",
                "weights_file": "platoear_v4_moss_to_qwen4_bridge.safetensors",
                "qwen_dim": 2048,
                "depth_indices": [8, 16, 24, 31],
                "dsp_subframes": 8,
                "input_frame_rate_hz": 12.5,
                "output_frame_rate_hz": 6.25,
                "num_prosody_tokens": 4,
                "size_bf16_mb": 51.89,
            }
            v5_cfg = {
                "display_name": "PlatoEar v5 (3.6-12.3 Hz Dynamic-Zoom + 8 Turn/JELAR)",
                "category": "Direct Neural Audio",
                "version": "v5_cfg",
                "architecture": "TemporalAudioToQwen4ProjectorV5DynamicZoom",
                "weights_file": "platoear_v5_dynamic_zoom_bridge.safetensors",
                "qwen_dim": 2048,
                "dynamic_zoom": True,
                "min_frame_rate_hz": 3.6,
                "max_frame_rate_hz": 12.3,
                "num_turn_jelar_tokens": 8,
                "tick_ms": 20.0,
                "size_bf16_mb": 54.0,
            }
            (root / "platoear_v3_config.json").write_text(json.dumps(v3_cfg), encoding="utf-8")
            (root / "platoear_v4_config.json").write_text(json.dumps(v4_cfg), encoding="utf-8")
            (root / "platoear_v5_config.json").write_text(json.dumps(v5_cfg), encoding="utf-8")

            reg = PlatoEarCartridgeRegistry(search_dirs=[root])
            versions = reg.list_versions()
            for v in ("v3_cfg", "v4_cfg", "v5_cfg"):
                self.assertIn(v, versions)

            bridge = PluggableEarBridge(version="v3_cfg", registry=reg)
            # 0.80 s @ 16 kHz = 10 MOSS frames (T=10 @ 12.5 Hz) -> T/2 = 5 -> [T/2 + 6, 2048] = [11, 2048]
            pcm_08s = _make_pcm16_tone(0.80, amp=0.25)

            raw_v3, n_v3, h_v3 = bridge.project_pcm16_to_bf16(pcm_08s)
            self.assertEqual((n_v3, h_v3), (11, 2048))
            self.assertEqual(len(raw_v3), 11 * 2048 * 2)
            self.assertEqual(bridge.tick_ms, 80.0)

            bridge.select_bridge("v4_cfg")
            raw_v4, n_v4, h_v4 = bridge.project_pcm16_to_bf16(pcm_08s)
            self.assertEqual((n_v4, h_v4), (11, 2048))
            self.assertEqual(bridge.spec.depth_indices, (8, 16, 24, 31))
            self.assertEqual(bridge.spec.dsp_subframes, 8)
            self.assertEqual(bridge.tick_ms, 80.0)

            # PlatoEar v5: variable dynamic zoom [L + 10, 2048] (quiet vs active speech -> distinct L!)
            bridge.select_bridge("v5_cfg")
            self.assertEqual(bridge.tick_ms, 20.0)
            self.assertTrue(bridge.spec.dynamic_zoom)
            self.assertEqual(bridge.spec.extra_tokens, 10)  # 2 boundary + 8 Turn/JELAR

            quiet_2s = _make_pcm16_tone(2.0, amp=0.005, f0_hz=150.0)
            active_2s = _make_pcm16_tone(2.0, amp=0.45, f0_hz=210.0, mod_hz=14.0)
            _, n_quiet, h_q = bridge.project_pcm16_to_bf16(quiet_2s)
            _, n_active, h_a = bridge.project_pcm16_to_bf16(active_2s)
            self.assertEqual((h_q, h_a), (2048, 2048))
            # L_quiet = n_quiet - 10, L_active = n_active - 10
            self.assertGreater(n_active, n_quiet)
            self.assertGreaterEqual(n_quiet - 10, int(round(2.0 * 3.6)))
            self.assertLessEqual(n_active - 10, int(round(2.0 * 12.3)))


class TestShmLeakPreventionAndAbruptDisconnect(unittest.TestCase):
    def test_mid_span_cancelled_error_and_abrupt_ws_disconnect_zero_shm_leaks(self) -> None:
        unique_prefix = f"{FLARE_AUDIO_SHM_PREFIX}test_{uuid.uuid4().hex[:8]}_"

        async def _run_cancel_and_disconnect() -> None:
            writer = ShmBf16AudioSpanWriter(prefix=unique_prefix, session_id="cancel_test")
            entered_span = asyncio.Event()
            observed_shm_path: list[str] = []

            async def _stalled_brain_turn(ctx: dict) -> dict:
                observed_shm_path.append(ctx["shm_path"])
                assert Path(ctx["shm_path"]).is_file(), "SHM span must exist while in-flight"
                entered_span.set()
                await asyncio.sleep(30.0)  # Simulates stalled GPU request
                return {"ok": True, "content": "<say>unreachable</say>", "token_ids": [1]}

            # Part A: In-process mid-span asyncio.CancelledError via abrupt session.close()
            sess = DirectAudioSkydiveSession(
                session_id="cancel_test",
                shm_writer=writer,
                brain_turn_fn=_stalled_brain_turn,
            )
            await sess.start()
            await sess.commit_utterance(pcm16_override=_make_pcm16_tone(0.24))
            await asyncio.wait_for(entered_span.wait(), timeout=2.0)
            self.assertEqual(writer.active_count(), 1)
            self.assertEqual(count_shm_spans(prefix=unique_prefix), 1)

            # Abruptly close session right in the middle of the active /dev/shm audio span!
            await sess.close()
            self.assertEqual(writer.active_count(), 0)
            self.assertEqual(writer.active_paths(), ())
            self.assertFalse(Path(observed_shm_path[0]).exists())
            self.assertEqual(count_shm_spans(prefix=unique_prefix), 0)

            # Part B: Real WebSocket abrupt TCP disconnect mid-span against DirectAudioWsServer
            ws_entered = asyncio.Event()
            ws_shm_paths: list[str] = []

            async def _stalled_ws_brain(ctx: dict) -> dict:
                ws_shm_paths.append(ctx["shm_path"])
                ws_entered.set()
                await asyncio.sleep(30.0)
                return {"ok": True, "content": "<say>unreachable</say>", "token_ids": [1]}

            def _factory() -> DirectAudioSkydiveSession:
                w = ShmBf16AudioSpanWriter(prefix=unique_prefix, session_id="ws_drop")
                return DirectAudioSkydiveSession(
                    session_id="ws_drop",
                    shm_writer=w,
                    brain_turn_fn=_stalled_ws_brain,
                )

            ws_srv = DirectAudioWsServer(host="127.0.0.1", port=0, shm_prefix=unique_prefix, session_factory=_factory)
            port = await ws_srv.start()
            try:
                import websockets

                ws = await websockets.connect(f"ws://127.0.0.1:{port}/ws/studio/chimera/direct_audio")
                ready_msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=2.0))
                self.assertEqual(ready_msg["type"], "session_ready")
                self.assertEqual(ready_msg["atomic_frame_ms"], 20)

                # Stream 4 x 20ms frames and commit utterance so server enters active SHM span
                for _ in range(4):
                    await ws.send(_make_20ms_frame())
                await ws.send(json.dumps({"type": "commit_utterance"}))
                await asyncio.wait_for(ws_entered.wait(), timeout=2.0)
                self.assertGreaterEqual(count_shm_spans(prefix=unique_prefix), 1)

                # Abruptly tear down underlying transport (simulating hard browser crash / cable pull)
                ws.transport.abort()
                # Wait briefly for server handler finally-block to unwind
                for _ in range(40):
                    if count_shm_spans(prefix=unique_prefix) == 0:
                        break
                    await asyncio.sleep(0.025)
                self.assertEqual(count_shm_spans(prefix=unique_prefix), 0)
                self.assertFalse(Path(ws_shm_paths[0]).exists())
            finally:
                await ws_srv.stop()
                self.assertIsNotNone(ws_srv.boot_reap_report)
                self.assertIsNotNone(ws_srv.shutdown_reap_report)

        asyncio.run(_run_cancel_and_disconnect())

    def test_startup_reaper_cleans_dead_pids_and_preserves_live_pids(self) -> None:
        unique_prefix = f"{FLARE_AUDIO_SHM_PREFIX}reap_{uuid.uuid4().hex[:8]}_"
        live_pid = os.getpid()
        dead_pid = 999998

        live_file = Path("/dev/shm") / f"{unique_prefix}{live_pid}_sess_live_aaaa1111.bf16"
        dead_file = Path("/dev/shm") / f"{unique_prefix}{dead_pid}_sess_dead_bbbb2222.bf16"
        try:
            live_file.write_bytes(b"\x00" * 64)
            dead_file.write_bytes(b"\x00" * 64)

            report = reap_stale_shm_spans(
                prefix=unique_prefix,
                max_age_sec=300.0,
                pid_alive_fn=lambda pid: pid == live_pid,
            )
            self.assertEqual(report["reaped_count"], 1)
            self.assertEqual(report["skipped_live_count"], 1)
            self.assertFalse(dead_file.exists())
            self.assertTrue(live_file.exists())
        finally:
            for p in (live_file, dead_file):
                try:
                    p.unlink()
                except FileNotFoundError:
                    pass


class TestFiveRapidBargeInsAndFourChannelSkydiveBus(unittest.TestCase):
    def test_five_rapid_consecutive_mid_sentence_barge_ins_gdn30_restore(self) -> None:
        unique_prefix = f"{FLARE_AUDIO_SHM_PREFIX}barge_{uuid.uuid4().hex[:8]}_"

        async def _run_stress() -> None:
            with tempfile.TemporaryDirectory() as td:
                kvcore_dir = Path(td) / ".kvcore"
                ledger = RetconShearB10Ledger(kvcore_dir=kvcore_dir)
                api_calls: list[tuple[str, dict]] = []

                def _mock_snapshot_api(path: str, body: dict) -> tuple[int, dict]:
                    api_calls.append((path, dict(body)))
                    return 200, {
                        "ok": True,
                        "snapshot_id": body["snapshot_id"],
                        "recurrent_layers": QWEN4_GDN_RECURRENT_LAYERS,
                        "backend": "flare_cow_gdn30",
                    }

                rollback = RetconRollbackManager(
                    recurrent_layers=QWEN4_GDN_RECURRENT_LAYERS,
                    retconshear_ledger=ledger,
                    snapshot_transport_fn=_mock_snapshot_api,
                )
                writer = ShmBf16AudioSpanWriter(prefix=unique_prefix, session_id="barge5")
                reflex = DuplexJepaReflexHook(version="v4b", retconshear=ledger)
                mouth = DualMouthAdapter(mode="moss_realtime")

                # Start a safe background tool BEFORE the 5 barge-ins to verify zero tool deadlock!
                bg_tool_finished = asyncio.Event()

                async def _bg_tool_runner(req: AsyncToolRequest) -> dict:
                    await asyncio.sleep(0.08)
                    bg_tool_finished.set()
                    return {"tool_ok": True, "name": req.tool_name}

                async def _brain_fn(ctx: dict) -> dict:
                    await asyncio.sleep(0.005)
                    tid = ctx["turn_id"]
                    return {
                        "ok": True,
                        "max_tokens": DEFAULT_BRAIN_MAX_TOKENS,
                        "content": f"<think>Turn {tid} plan.</think><say>This is a long sentence for turn {tid} that will be interrupted mid speech.</say>",
                        "token_ids": [tid * 100 + i for i in range(1, 9)],
                    }

                sess = DirectAudioSkydiveSession(
                    session_id="barge5",
                    reflex_hook=reflex,
                    shm_writer=writer,
                    rollback_manager=rollback,
                    mouth_adapter=mouth,
                    brain_turn_fn=_brain_fn,
                    tool_runner_fn=_bg_tool_runner,
                    chunk_delay_s=0.04,  # Keep speak channel mid-sentence long enough for barge-in
                )
                try:
                    await sess.start()
                    bg_tid = await sess.enqueue_tool_call("index_refresh", {"scope": "repo"}, safe_on_barge_in=True)

                    initial_kv_pos = rollback.status()["kv_token_pos"]
                    initial_gdn_digest = rollback.status()["gdn_state_digest"]

                    restored_epochs: list[int] = []
                    for i in range(1, 6):
                        await sess.commit_utterance(pcm16_override=_make_pcm16_tone(0.16))
                        # Wait until speak channel has entered mid-sentence playback
                        for _ in range(50):
                            if sess._is_speaking:
                                break
                            await asyncio.sleep(0.005)
                        self.assertTrue(sess._is_speaking, f"Turn {i} did not enter speak phase")

                        # Trigger <BARGE_IN> via 4x20ms Duplex-JEPA v4b tick with high barge_in prob
                        barge_probs = {
                            "idle": 0.01,
                            "wait": 0.02,
                            "yield_speak": 0.02,
                            "backchannel": 0.03,
                            "barge_in": 0.92,
                        }
                        for _ in range(4):
                            await sess.ingest_pcm_frame(_make_20ms_frame(amp=0.35), duplex_probs_override=barge_probs)

                        self.assertFalse(sess._is_speaking)
                        self.assertEqual(writer.active_count(), 0)
                        self.assertEqual(count_shm_spans(prefix=unique_prefix), 0)

                        rb_status = rollback.status()
                        last_rb = rb_status["last_rollback"]
                        self.assertIsNotNone(last_rb)
                        self.assertEqual(last_rb["restore_mode"], "cow_kv_and_30layer_gdn_recurrent_state")
                        self.assertFalse(last_rb["naive_kv_truncate_only"])
                        self.assertEqual(last_rb["gdn_recurrent_layers_restored"], 30)
                        self.assertEqual(last_rb["gdn_epoch_drift"], 0)
                        self.assertEqual(last_rb["restored_kv_token_pos"], initial_kv_pos)
                        self.assertEqual(last_rb["restored_gdn_state_digest"], initial_gdn_digest)
                        restored_epochs.append(last_rb["restored_to_epoch"])

                    # Exact monotonic snapshot restore order [1, 2, 3, 4, 5] & zero stale bleed
                    self.assertEqual(restored_epochs, [1, 2, 3, 4, 5])
                    self.assertEqual(rollback.status()["rollbacks_executed"], 5)
                    self.assertEqual(len(ledger.events), 5)

                    # Verify POST /v1/kv/snapshot & /v1/kv/snapshot/restore alternated cleanly 5x
                    paths_called = [p for p, _ in api_calls]
                    self.assertEqual(
                        paths_called,
                        ["/v1/kv/snapshot", "/v1/kv/snapshot/restore"] * 5,
                    )

                    # Safe background async tool MUST have completed without deadlock!
                    await asyncio.wait_for(bg_tool_finished.wait(), timeout=2.0)
                    # Final uninterrupted turn receives the completed tool result at turn boundary
                    sess.chunk_delay_s = 0.002
                    await sess.commit_utterance(pcm16_override=_make_pcm16_tone(0.16), wait_for_completion=True)
                    final_turn = sess.turn_history[-1]
                    self.assertEqual(len(final_turn["tool_results_delivered"]), 1)
                    self.assertEqual(final_turn["tool_results_delivered"][0]["tool_id"], bg_tid)
                finally:
                    await sess.close()
                    self.assertEqual(count_shm_spans(prefix=unique_prefix), 0)

        asyncio.run(_run_stress())

    def test_four_channel_async_voice_and_parallel_tool_execution(self) -> None:
        async def _run_parallel() -> None:
            tool_started = asyncio.Event()
            release_tool = asyncio.Event()

            async def _slow_tool(req: AsyncToolRequest) -> dict:
                tool_started.set()
                await release_tool.wait()
                return {"status": "compiled", "query": req.arguments.get("q")}

            # Use Duplex-JEPA v5 (20 ms tick!) so every 20 ms frame evaluates immediately
            reflex_v5 = DuplexJepaReflexHook(version="v5")
            sess = DirectAudioSkydiveSession(
                session_id="parallel_4ch",
                reflex_hook=reflex_v5,
                tool_runner_fn=_slow_tool,
                chunk_delay_s=0.002,
            )
            try:
                await sess.start()
                tid = await sess.enqueue_tool_call("code_search", {"q": "RetconRollbackManager"})
                await asyncio.wait_for(tool_started.wait(), timeout=2.0)

                # While tool is blocked in-flight, `listen` channel keeps ticking at 20 ms with zero blocking!
                t0 = time.perf_counter()
                ticks_processed = 0
                for _ in range(10):
                    decs = await sess.ingest_pcm_frame(
                        _make_20ms_frame(),
                        duplex_probs_override={
                            "idle": 0.05,
                            "wait": 0.85,
                            "yield_speak": 0.05,
                            "backchannel": 0.03,
                            "barge_in": 0.02,
                        },
                    )
                    ticks_processed += len(decs)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.assertEqual(ticks_processed, 10)
                self.assertLess(elapsed_ms, 500.0)
                self.assertIn(tid, sess._in_flight_tools)

                # Complete tool concurrently while listening, then commit utterance -> delivered at turn boundary!
                release_tool.set()
                for _ in range(40):
                    if len(sess._completed_tool_results) == 1:
                        break
                    await asyncio.sleep(0.01)
                self.assertEqual(len(sess._completed_tool_results), 1)

                await sess.commit_utterance(wait_for_completion=True)
                self.assertEqual(len(sess.turn_history), 1)
                delivered = sess.turn_history[0]["tool_results_delivered"]
                self.assertEqual(len(delivered), 1)
                self.assertEqual(delivered[0]["tool_id"], tid)
                self.assertEqual(delivered[0]["result"]["status"], "compiled")
            finally:
                await sess.close()

        asyncio.run(_run_parallel())


class TestStudioEndpointsLiveWsCockpitAndHygiene(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        (self.root / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
        self.guardrails = GuardrailsEngine(self.root)
        adapter = HeliosAdapter(base_url="http://127.0.0.1:9")
        self.kernel = StudioKernel(
            workspace_root=self.root,
            adapter=adapter,
            guardrails=self.guardrails,
            state_dir=self.root / ".studio_state",
            studio_ui_dir=REPO_ROOT / "studio",
            auto_persist=False,
        )
        self.server = StudioHTTPServer(("127.0.0.1", 0), self.kernel)
        self.port = self.server.server_address[1]
        self.token = self.guardrails.human_token
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._tmp.cleanup()

    def _api(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        url = f"http://127.0.0.1:{self.port}{path}"
        headers = {
            "Host": f"127.0.0.1:{self.port}",
            "X-Studio-Human-Token": self.token,
            "Origin": f"http://127.0.0.1:{self.port}",
        }
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def test_studio_organs_select_telemetry_and_live_rfc6455_ws(self) -> None:
        # 1. GET /api/studio/chimera/organs
        code, organs = self._api("GET", "/api/studio/chimera/organs")
        self.assertEqual(code, 200)
        self.assertTrue(organs["ok"])
        self.assertEqual(organs["ws_endpoint"], "/ws/studio/chimera/direct_audio")
        self.assertEqual(organs["ws_atomic_frame_ms"], 20)
        self.assertEqual(organs["max_tokens"], DEFAULT_BRAIN_MAX_TOKENS)
        ear_versions = [s["version"] for s in organs["organs"]["platoear"]]
        for v in ("v3", "v4", "v5"):
            self.assertIn(v, ear_versions)
        self.assertGreaterEqual(len(organs["organs"]["platokey"]), 2)
        self.assertEqual(len(organs["organs"]["steerspeech"]["axes"]), 8)

        # 2. POST /api/studio/chimera/organs/select: hot-swap to PlatoEar v5, Duplex v5 (20ms), H3 mouth & 8-dial clamp
        code, sel = self._api(
            "POST",
            "/api/studio/chimera/organs/select",
            {
                "ear_version": "v5",
                "duplex_version": "v5",
                "mouth_mode": "h3_32x32",
                "steering_scales": [0.5, 1.0, 0.4, 0.2, 0.0, 0.3, 0.0, 0.1],
            },
        )
        self.assertEqual(code, 200)
        self.assertTrue(sel["ok"])
        self.assertEqual(sel["ear_bridge"]["active_version"], "v5")
        self.assertEqual(sel["duplex_jepa"]["version"], "v5")
        self.assertEqual(sel["duplex_jepa"]["tick_ms"], 20.0)
        self.assertEqual(sel["mouth_mode"], "h3_32x32")
        # SteerSpeech clamp: calm -> 0.0, angry 1.0 -> 0.75!
        self.assertEqual(sel["steering"]["effective_scales"][0], 0.0)
        self.assertEqual(sel["steering"]["effective_scales"][1], STEERSPEECH_ALPHA_MAX_ANGRY)
        self.assertTrue(sel["steering"]["any_clamped"])

        # Reset all 8 dials to 0.0 -> exact identity bypass
        code, sel0 = self._api(
            "POST",
            "/api/studio/chimera/organs/select",
            {"steering_scales": [0.0] * len(STEERSPEECH_DIAL_AXES)},
        )
        self.assertEqual(code, 200)
        self.assertTrue(sel0["steering"]["all_identity_bypass"])

        # Fail-closed on invalid mouth mode / wrong dial count / traversal
        c_bad_m, _ = self._api("POST", "/api/studio/chimera/organs/select", {"mouth_mode": "invalid_mouth"})
        self.assertEqual(c_bad_m, 400)
        c_bad_d, _ = self._api("POST", "/api/studio/chimera/organs/select", {"steering_scales": [0.1, 0.2]})
        self.assertEqual(c_bad_d, 400)
        c_bad_p, _ = self._api("POST", "/api/studio/chimera/organs/select", {"ear_config_path": "../../etc/passwd"})
        self.assertEqual(c_bad_p, 400)

        # 3. GET /api/studio/chimera/telemetry
        code, telem = self._api("GET", "/api/studio/chimera/telemetry")
        self.assertEqual(code, 200)
        self.assertTrue(telem["ok"])
        self.assertEqual(telem["ws_atomic_frame_ms"], 20)
        self.assertEqual(
            set(telem["duplex_jepa_5state"]["probs"].keys()),
            {"idle", "wait", "yield_speak", "backchannel", "barge_in"},
        )
        self.assertEqual(telem["retconshear_gdn30"]["recurrent_layers"], 30)
        self.assertEqual(telem["shm_spans"]["active_tracked"], 0)
        self.assertIn("alert_level", telem["lcars_watchdog"])

        # 4. Non-WS GET to /ws/studio/chimera/direct_audio returns 426 Upgrade Required
        c_no_ws, no_ws = self._api("GET", "/ws/studio/chimera/direct_audio")
        self.assertEqual(c_no_ws, 426)
        self.assertFalse(no_ws["ok"])

        # 5. Live RFC-6455 WebSocket round-trip directly against StudioHTTPServer!
        async def _ws_e2e() -> None:
            import websockets

            async with websockets.connect(
                f"ws://127.0.0.1:{self.port}/ws/studio/chimera/direct_audio?token={self.token}"
            ) as ws:
                ready = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
                self.assertEqual(ready["type"], "session_ready")
                self.assertEqual(ready["atomic_frame_ms"], 20)
                self.assertEqual(ready["tick_ms"], 20.0)

                # Send 20 ms atomic PCM16 binary frame -> receive 5-state duplex_telemetry immediately!
                await ws.send(_make_20ms_frame())
                ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
                self.assertEqual(ev["type"], "duplex_telemetry")
                self.assertEqual(ev["tick_ms"], 20.0)
                self.assertIn("idle", ev["duplex_probs"])

                # Hot-swap to Duplex-JEPA v4b (80 ms) over WS control plane
                await ws.send(json.dumps({"type": "organ_swap", "duplex_version": "v4b", "mouth_mode": "moss_realtime"}))
                swap_ack = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
                self.assertEqual(swap_ack["type"], "organ_swap_ack")
                self.assertEqual(swap_ack["accumulator"]["tick_ms"], 80.0)
                self.assertEqual(swap_ack["accumulator"]["frames_per_tick"], 4)

                # Update SteerSpeech 8-dial clamp over WS
                await ws.send(json.dumps({"type": "dial_update", "steering_scales": [0.0, 0.95, 0, 0, 0, 0, 0, 0]}))
                dial_ack = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
                self.assertEqual(dial_ack["type"], "dial_update_ack")
                self.assertEqual(dial_ack["steering"]["effective_scales"][1], 0.75)

                # Query snapshot_status
                await ws.send(json.dumps({"type": "snapshot_status"}))
                snap_ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
                self.assertEqual(snap_ev["type"], "snapshot_status")
                self.assertEqual(snap_ev["rollback_manager"]["recurrent_layers"], 30)
                self.assertEqual(snap_ev["active_shm_spans"], 0)

        asyncio.run(_ws_e2e())

    def test_launch_chimera_studio_dry_run_cli_and_hygiene_firewall(self) -> None:
        # 1. Direct Python API dry-run
        rep = run_chimera_studio_dry_run(ChimeraStudioLaunchConfig(dry_run=True, ear_bridge_version="v5", duplex_version="v5"))
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["max_tokens"], 262_144)
        self.assertEqual(rep["atomic_ws_frame_ms"], 20)
        self.assertEqual(rep["active_shm_spans"], 0)
        self.assertTrue(rep["anti_cheat_receipt"]["hard_rule_8_verified"])

        # 2. Subprocess CLI `python -m kvlink.chimera.launch_chimera_studio --dry-run`
        proc = subprocess.run(
            [sys.executable, "-m", "kvlink.chimera.launch_chimera_studio", "--dry-run", "--ear-bridge-version", "v4"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        cli_out = json.loads(proc.stdout)
        self.assertTrue(cli_out["ok"])
        self.assertEqual(cli_out["max_tokens"], 262_144)

        # 3. Moonshine removal check across Studio UI files
        for rel in ("studio/voice_wizard.js", "studio/index.html", "studio/chimera_voice_ui.js", "studio/studio-sdk.js"):
            src = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("moonshine", src.lower(), f"Legacy Moonshine stub found in {rel}")
            self.assertNotIn("whisper", src.lower(), f"Forbidden whisper reference found in {rel}")

        # 4. Zero-banned-term firewall check across ALL new Python & edited Studio files
        banned_terms = (
            "Zero" + "-ASR",
            "Zero" + "-32B",
            "0 GB text" + " encoder",
            "de" + "af",
            "Ban" + "tam",
            "thinking_token" + "_budget",
        )
        new_files = (
            REPO_ROOT / "kvlink" / "chimera" / "direct_audio_ws_server.py",
            REPO_ROOT / "kvlink" / "chimera" / "launch_chimera_studio.py",
            REPO_ROOT / "studio" / "voice_wizard.js",
            REPO_ROOT / "studio" / "chimera_voice_ui.js",
        )
        for p in new_files:
            txt = p.read_text(encoding="utf-8")
            low = txt.lower()
            for term in banned_terms:
                self.assertNotIn(term.lower(), low, f"Banned term {term!r} found in {p.name}")
            self.assertNotIn("/mnt/" + "work", txt)
            self.assertNotIn("/mnt/" + "weights", txt)
            self.assertNotIn("/home/", txt)

        # 5. Node verification of new pure UI helpers + 20 ms PCM16 framing
        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin)
        chi_url = (REPO_ROOT / "studio" / "chimera_voice_ui.js").resolve().as_uri()
        wiz_url = (REPO_ROOT / "studio" / "voice_wizard.js").resolve().as_uri()
        js_code = f"""
        import {{
          renderDuplexJepaBarsHtml,
          renderSteerSpeechDialsHtml,
          renderCockpitTelemetryHtml,
          float32ToPcm16Bytes,
        }} from {json.dumps(chi_url)};
        import {{ getSpeechProviders }} from {json.dumps(wiz_url)};

        const providers = getSpeechProviders();
        const ids = providers.map(p => p.id);
        if (ids.includes("local_onnx_webgpu")) throw new Error("Legacy Moonshine provider still present!");
        if (!ids.includes("platoear_direct_neural_audio")) throw new Error("PlatoEar provider missing!");

        // 20 ms @ 48 kHz = 960 float samples -> 320 16 kHz Int16 samples = 640 bytes
        const pcm20 = float32ToPcm16Bytes(new Float32Array(960), 48000, 16000);
        if (pcm20.length !== 640) throw new Error("Expected 640 bytes for 20ms atomic frame, got " + pcm20.length);

        const bars5 = renderDuplexJepaBarsHtml(
          {{ idle: 0.85, wait: 0.05, yield_speak: 0.04, backchannel: 0.03, barge_in: 0.03 }},
          {{ tau_idle: 0.50, tau_yield: 0.45, tau_backchannel: 0.45, tau_barge: 0.45 }}
        );
        for (const lbl of ["IDLE", "WAIT", "YIELD", "BACKCHANNEL", "BARGE-IN", "85%"]) {{
          if (!bars5.includes(lbl)) throw new Error("5-state bars missing " + lbl);
        }}

        const dials = renderSteerSpeechDialsHtml([0.2, 1.0, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0]);
        if (!dials.includes("0.75*")) throw new Error("Angry dial clamp <= 0.75 missing");

        const telem = renderCockpitTelemetryHtml({{
          duplex_jepa_5state: {{ tick_ms: 20 }},
          retconshear_gdn30: {{ active_gdn_epoch: 5, rollbacks_executed: 5 }},
          shm_spans: {{ active_tracked: 0 }},
          lcars_watchdog: {{ alert_level: "GREEN", mem_available_gib: 64.2 }},
        }});
        for (const tok of ["Tick 20ms", "GDN-30 Ep 5", "/dev/shm: 0", "LCARS GREEN"]) {{
          if (!telem.includes(tok)) throw new Error("Telemetry badge missing " + tok);
        }}
        console.log("CHIMERA_LIVE_STUDIO_NODE_OK");
        """
        node_proc = subprocess.run([node_bin, "--input-type=module", "-e", js_code], capture_output=True, text=True, check=False)
        self.assertEqual(node_proc.returncode, 0, node_proc.stderr)
        self.assertIn("CHIMERA_LIVE_STUDIO_NODE_OK", node_proc.stdout)


class TestPlatoEarToIgorDirectAudioAndFailClosed(unittest.TestCase):
    def test_igor_direct_audio_request_builder_and_live_box0_sidecar_e2e_and_fail_closed(self) -> None:
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from kvlink.chimera.chimerad import (
            ChimeraDaemon,
            MUSE_GLIMMER_AUDIO_HIDDEN_SIZE,
            OrganEndpointConfig,
            build_igor_direct_audio_request,
        )
        from kvlink.studio.adapters import OpenAIFallbackAdapter
        from kvlink.studio.guardrails import GuardrailsEngine
        from kvlink.studio.kernel import StudioKernel
        from kvlink.studio.server import StudioHTTPServer

        # 1. Verify PlatoEar -> Igor precomputed_embeddings_b64 request construction
        n_tok = 4
        h_dim = MUSE_GLIMMER_AUDIO_HIDDEN_SIZE
        bf16_raw = struct.pack("<H", 0x3F80) * (n_tok * h_dim)
        precomp_b64 = base64.b64encode(bf16_raw).decode("ascii")
        precomp_payload = {
            "format": "processor_output",
            "modality": "image",
            "dtype": "bfloat16",
            "num_tokens": n_tok,
            "hidden_size": h_dim,
            "hash": 123456789,
            "hash_feature_digest": "ab" * 32,
            "precomputed_embeddings_b64": precomp_b64,
        }
        gen_url, gen_body = build_igor_direct_audio_request(
            precomp_payload,
            igor_audio_url="http://127.0.0.1:18820/generate",
            brain_model="meta-models/Muse-Glimmer-1.5-30B-NVFP4",
            max_tokens=262_144,
            available_ctx=130_000,
        )
        self.assertEqual(gen_url, "http://127.0.0.1:18820/generate")
        self.assertIn("<|patch|>", gen_body["text"])
        self.assertEqual(len(gen_body["image_data"]), 1)
        data_url = gen_body["image_data"][0]
        self.assertTrue(isinstance(data_url, str) and data_url.startswith("data:application/x-platoear-bf16;"))
        self.assertIn(f"num_tokens={n_tok}", data_url)
        self.assertIn("hidden_size=6656", data_url)
        self.assertTrue(data_url.endswith(f";base64,{precomp_b64}"))
        self.assertEqual(gen_body["sampling_params"]["max_new_tokens"], 130_000)
        self.assertNotIn("thinking_token_budget", gen_body)
        self.assertNotIn("thinking_token_budget", gen_body["sampling_params"])

        # 2. Spin up deterministic mock sidecar (ear + mouth + reflex + igor) & test full live WS turn + test_mouth!
        mock_hits: dict[str, list[dict[str, Any]]] = {
            "ear": [],
            "mouth": [],
            "reflex": [],
            "igor": [],
            "text_brain": [],
        }
        mouth_pcm_bytes = struct.pack("<h", 1800) * 960  # 40 ms @ 24 kHz
        mouth_pcm_b64 = base64.b64encode(mouth_pcm_bytes).decode("ascii")

        class _MockSidecarHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                pass

            def _reply(self, code: int, obj: dict[str, Any]) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0") or 0)
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                if self.path == "/v1/ear/project":
                    mock_hits["ear"].append(body)
                    self._reply(
                        200,
                        {
                            "ok": True,
                            "format": "processor_output",
                            "precomputed_embeddings_b64": precomp_b64,
                            "num_tokens": n_tok,
                            "hidden_size": h_dim,
                            "hash": 987654321,
                            "hash_feature_digest": "cd" * 32,
                            "effective_hz": 12.0,
                        },
                    )
                elif self.path == "/v1/mouth/speak":
                    mock_hits["mouth"].append(body)
                    self._reply(200, {"ok": True, "pcm16_b64": mouth_pcm_b64, "sample_rate": 24_000})
                elif self.path == "/v1/reflex/tick":
                    mock_hits["reflex"].append(body)
                    self._reply(
                        200,
                        {
                            "label": "YIELD_SPEAK",
                            "probs": {"idle": 0.02, "wait": 0.06, "yield_speak": 0.88, "backchannel": 0.02, "barge_in": 0.02},
                            "sad_speech_prob": 0.92,
                            "should_trigger_brain": True,
                            "should_cancel_mouth": False,
                        },
                    )
                elif self.path == "/generate":
                    mock_hits["igor"].append(body)
                    self._reply(
                        200,
                        {
                            "text": "<think>Internal reasoning over direct neural audio.</think>Hello Dylan, I heard you directly!",
                            "output_ids": [101, 102, 103, 104],
                            "meta_info": {"finish_reason": {"type": "stop"}},
                        },
                    )
                elif self.path == "/v1/chat/completions":
                    mock_hits["text_brain"].append(body)
                    self._reply(200, {"choices": [{"message": {"content": "SHOULD NOT BE CALLED"}}]})
                else:
                    self._reply(404, {"ok": False})

        sidecar_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockSidecarHandler)
        sidecar_port = sidecar_srv.server_address[1]
        threading.Thread(target=sidecar_srv.serve_forever, daemon=True).start()

        try:
            with tempfile.TemporaryDirectory() as td:
                ws_root = Path(td) / "ws"
                ws_root.mkdir()
                guardrails = GuardrailsEngine(ws_root, audit_path=Path(td) / "audit.jsonl")
                kernel = StudioKernel(
                    workspace_root=ws_root,
                    adapter=OpenAIFallbackAdapter(base_url=f"http://127.0.0.1:{sidecar_port}"),
                    guardrails=guardrails,
                    studio_ui_dir=REPO_ROOT / "studio",
                    state_dir=Path(td) / "state",
                )
                srv = StudioHTTPServer(
                    ("127.0.0.1", 0),
                    kernel,
                    chimera_mode="live",
                    chimera_ear_url=f"http://127.0.0.1:{sidecar_port}/v1/ear/project",
                    chimera_mouth_url=f"http://127.0.0.1:{sidecar_port}/v1/mouth/speak",
                    chimera_reflex_url=f"http://127.0.0.1:{sidecar_port}/v1/reflex/tick",
                    chimera_igor_audio_url=f"http://127.0.0.1:{sidecar_port}/generate",
                )
                port = srv.server_address[1]
                token = guardrails.human_token
                threading.Thread(target=srv.serve_forever, daemon=True).start()

                try:
                    # 2a. Human-scoped POST /api/studio/chimera/test_mouth fails closed without token, works with token
                    req_unauth = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/studio/chimera/test_mouth",
                        data=json.dumps({"text": "Test speaker"}).encode("utf-8"),
                        headers={"Content-Type": "application/json", "Host": f"127.0.0.1:{port}"},
                        method="POST",
                    )
                    with self.assertRaises(urllib.error.HTTPError) as ctx_err:
                        urllib.request.urlopen(req_unauth, timeout=5.0)
                    self.assertEqual(ctx_err.exception.code, 403)

                    req_auth = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/studio/chimera/test_mouth",
                        data=json.dumps({"text": "Test speaker"}).encode("utf-8"),
                        headers={
                            "Content-Type": "application/json",
                            "Host": f"127.0.0.1:{port}",
                            "X-Studio-Human-Token": token,
                        },
                        method="POST",
                    )
                    with urllib.request.urlopen(req_auth, timeout=5.0) as resp:
                        tm = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(tm["ok"])
                    self.assertTrue(tm["live_mouth"])
                    self.assertEqual(tm["pcm16_b64"], mouth_pcm_b64)

                    # 2b. Full RFC-6455 WS roundtrip: commit_utterance -> ear -> igor -> mouth -> binary PCM16 -> turn_complete!
                    async def _ws_live_igor() -> None:
                        import websockets

                        async with websockets.connect(
                            f"ws://127.0.0.1:{port}/ws/studio/chimera/direct_audio?token={token}"
                        ) as ws:
                            ready = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
                            self.assertEqual(ready["type"], "session_ready")
                            self.assertTrue(ready["direct_audio_brain_ready"])
                            self.assertTrue(ready["mouth_ready"])
                            self.assertTrue(ready["live_neural_verified"])

                            # Trigger turn via commit_utterance (verifies event loop is NOT blocked waiting for next frame!)
                            await ws.send(json.dumps({"type": "commit_utterance"}))

                            seen_types: list[str] = []
                            binary_chunks: list[bytes] = []
                            brain_reply_ev: Optional[dict[str, Any]] = None
                            turn_complete_ev: Optional[dict[str, Any]] = None
                            for _ in range(25):
                                msg = await asyncio.wait_for(ws.recv(), timeout=5.0)
                                if isinstance(msg, bytes):
                                    binary_chunks.append(msg)
                                    continue
                                ev = json.loads(msg)
                                seen_types.append(ev.get("type", ""))
                                if ev.get("type") == "brain_reply":
                                    brain_reply_ev = ev
                                elif ev.get("type") == "turn_complete":
                                    turn_complete_ev = ev
                                    break

                            self.assertIn("thinking", seen_types)
                            self.assertIsNotNone(brain_reply_ev)
                            self.assertEqual(brain_reply_ev["say"], "Hello Dylan, I heard you directly!")
                            self.assertNotIn("<think>", brain_reply_ev["say"])
                            self.assertGreaterEqual(len(binary_chunks), 1)
                            self.assertIsNotNone(turn_complete_ev)
                            self.assertTrue(turn_complete_ev["live_neural_verified"])
                            self.assertEqual(turn_complete_ev["audio_hidden_size"], 6656)

                            # Also verify WS test_mouth streams binary PCM16 + test_mouth_ack
                            await ws.send(json.dumps({"type": "test_mouth", "text": "Speaker check"}))
                            tm_bin = 0
                            tm_ack = None
                            for _ in range(15):
                                m = await asyncio.wait_for(ws.recv(), timeout=5.0)
                                if isinstance(m, bytes):
                                    tm_bin += 1
                                else:
                                    e = json.loads(m)
                                    if e.get("type") == "test_mouth_ack":
                                        tm_ack = e
                                        break
                            self.assertIsNotNone(tm_ack)
                            self.assertTrue(tm_ack["ok"])
                            self.assertGreaterEqual(tm_bin, 1)

                    asyncio.run(_ws_live_igor())
                    self.assertEqual(len(mock_hits["ear"]), 1)
                    # The turn is also written down afterwards, which is a second request.
                    replies = [b for b in mock_hits["igor"] if "Repeat the spoken sentence" not in json.dumps(b)]
                    self.assertEqual(len(replies), 1)
                    igor_img = mock_hits["igor"][0]["image_data"][0]
                    self.assertTrue(isinstance(igor_img, str) and igor_img.endswith(f";base64,{precomp_b64}"))
                    self.assertEqual(len(mock_hits["text_brain"]), 0)
                    audited = [e for e in srv.chimera._direct_audio_audit_log if e["route"] != "recording_question"]
                    self.assertEqual(len(audited), 1)
                    self.assertIn(
                        "<think>Internal reasoning over direct neural audio.</think>",
                        srv.chimera._direct_audio_audit_log[0]["raw_content"],
                    )
                    audit_jsonl = Path(td) / "state" / "chimera_direct_audio_audit.jsonl"
                    self.assertTrue(audit_jsonl.is_file())
                    self.assertIn("Internal reasoning over direct neural audio", audit_jsonl.read_text(encoding="utf-8"))
                finally:
                    srv.shutdown()
                    srv.server_close()

            # 3. Fail-closed check: mode="live" with text-only brain_url (NO PlatoEar/Igor audio) NEVER calls text_brain!
            daemon_text_only = ChimeraDaemon(
                mode="live",
                endpoints=OrganEndpointConfig(brain_url=f"http://127.0.0.1:{sidecar_port}/v1/chat/completions"),
                flare_audio_enabled=False,
            )
            sess_offline = daemon_text_only.create_direct_audio_session()
            self.assertFalse(sess_offline.build_session_ready_payload()["direct_audio_brain_ready"])

            async def _run_offline_turn() -> None:
                try:
                    await sess_offline.commit_utterance(wait_for_completion=True)
                finally:
                    await sess_offline.close()

            asyncio.run(_run_offline_turn())
            self.assertEqual(len(mock_hits["text_brain"]), 0, "MUST NEVER send fake placeholder text to text-only brain!")
            status_evs = [e for e in sess_offline.emitted_json_events if e.get("type") == "voice_status"]
            self.assertEqual(len(status_evs), 1)
            self.assertFalse(status_evs[0]["ready"])
            self.assertEqual(status_evs[0]["code"], "DIRECT_AUDIO_BRAIN_OFFLINE")
            self.assertEqual(len(sess_offline.emitted_audio_chunks), 0)

            tm_off = daemon_text_only.test_mouth({"text": "Hi"})
            self.assertFalse(tm_off["ok"])
            self.assertEqual(tm_off["code"], "MOUTH_OFFLINE")
        finally:
            sidecar_srv.shutdown()
            sidecar_srv.server_close()

    def test_sse_streaming_igor_muse_glimmer_thinking_and_sentence_chunked_tts_and_audit(self) -> None:
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from kvlink.chimera.chimerad import (
            MUSE_GLIMMER_AUDIO_HIDDEN_SIZE,
            build_igor_direct_audio_request,
        )
        from kvlink.chimera.spoken_normalizer import (
            SentenceStreamChunker,
            StreamingThoughtAnswerParser,
            split_think_and_say,
        )
        from kvlink.studio.adapters import OpenAIFallbackAdapter
        from kvlink.studio.guardrails import GuardrailsEngine
        from kvlink.studio.kernel import StudioKernel
        from kvlink.studio.server import StudioHTTPServer

        # 1. Verify Muse-Glimmer Reasoning strength & clean sys_prompt (no starter B10 fact spam)
        n_tok = 4
        h_dim = MUSE_GLIMMER_AUDIO_HIDDEN_SIZE
        bf16_raw = struct.pack("<H", 0x3F80) * (n_tok * h_dim)
        precomp_b64 = base64.b64encode(bf16_raw).decode("ascii")
        precomp_payload = {
            "num_tokens": n_tok,
            "hidden_size": h_dim,
            "hash_feature_digest": "ef" * 32,
            "precomputed_embeddings_b64": precomp_b64,
        }
        _, body_low = build_igor_direct_audio_request(
            precomp_payload,
            igor_audio_url="http://127.0.0.1:18820/generate",
            brain_model="meta-models/Muse-Glimmer-1.5-30B-NVFP4",
            b10_facts=[
                {"key": "policy_file", "value": "ci/pr_812_policy.yaml", "source": "kvcore_starter"},
                {"key": "active_promo", "value": "FLASH50", "source": "kvcore_starter"},
            ],
        )
        self.assertTrue(body_low["stream"])
        self.assertIn("Reasoning strength: 8.", body_low["text"])
        self.assertIn("Use active .kvcore/ facts ONLY when the user asks about them", body_low["text"])
        self.assertNotIn("ci/pr_812_policy.yaml", body_low["text"])
        self.assertNotIn("FLASH50", body_low["text"])
        self.assertTrue(body_low["text"].endswith("<|start|>assistant"))

        _, body_high = build_igor_direct_audio_request(
            precomp_payload,
            igor_audio_url="http://127.0.0.1:18820/generate",
            voice_reasoning_effort="high",
        )
        self.assertIn("Reasoning strength: 256.", body_high["text"])

        # 2. Verify StreamingThoughtAnswerParser & split_think_and_say on BOTH <think> and Muse-Glimmer to=self/to=user
        for sample, exp_think, exp_ans in (
            (
                " to=self<|message|>Checking user greeting.<|eom|><|start|>assistant to=user<|message|>Hello Dylan, ready to roll.<|eot|>",
                "Checking user greeting.",
                "Hello Dylan, ready to roll.",
            ),
            (
                "<think>Quick check.</think>All systems nominal!",
                "Quick check.",
                "All systems nominal!",
            ),
            (
                "<|start|>thought<|message|>Verify state.<|eot|><|start|>assistant to=user<|message|>State verified.<|eot|>",
                "Verify state.",
                "State verified.",
            ),
        ):
            t_s, a_s = split_think_and_say(sample)
            self.assertEqual(t_s, exp_think)
            self.assertEqual(a_s, exp_ans)
            p = StreamingThoughtAnswerParser()
            acc_t, acc_a = "", ""
            for i in range(0, len(sample), 5):  # Split right across delimiter boundaries!
                dt, da = p.feed(sample[i : i + 5])
                acc_t += dt
                acc_a += da
            dt, da = p.finish()
            acc_t += dt
            acc_a += da
            self.assertEqual(acc_t.strip(), exp_think)
            self.assertEqual(acc_a.strip(), exp_ans)

        # 3. Verify SentenceStreamChunker flushes >= 24 chars on sentence boundaries + tail
        sc = SentenceStreamChunker(min_chars=24)
        self.assertEqual(sc.push("Hi. "), [])  # < 24 chars held until combined sentence >= 24
        flushed = sc.push("This first complete sentence is ready now. Second sentence tail")
        self.assertEqual(flushed, ["Hi. This first complete sentence is ready now."])
        self.assertEqual(sc.flush(), ["Second sentence tail"])

        # 4. End-to-end SSE streaming /generate -> live brain_thinking_delta + brain_text_delta + sentence-chunked MOSS-TTS + audit!
        mouth_calls: list[dict[str, Any]] = []
        igor_mode = {"fail_500": False}
        mouth_pcm_bytes = struct.pack("<h", 1600) * 960
        mouth_pcm_b64 = base64.b64encode(mouth_pcm_bytes).decode("ascii")

        # Cumulative SGLang `/generate` SSE snapshots splitting Muse-Glimmer delimiters across chunks
        sse_fragments = [
            " to=se",
            "lf<|message|>Dylan just said hello ",
            "over direct neural audio.<|eo",
            "m|><|start|>assistant to=us",
            "er<|message|>Hey Dylan, I can hear you loud and clear. ",
            "Streaming text and voice are both live right now!<|eot|>",
        ]

        class _StreamingSidecarHandler(BaseHTTPRequestHandler):
            def log_message(self, _fmt: str, *_args: Any) -> None:
                pass

            def _reply_json(self, code: int, obj: dict[str, Any]) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0") or 0)
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                if self.path == "/v1/ear/project":
                    self._reply_json(
                        200,
                        {
                            "ok": True,
                            "precomputed_embeddings_b64": precomp_b64,
                            "num_tokens": n_tok,
                            "hidden_size": h_dim,
                            "hash_feature_digest": "ef" * 32,
                        },
                    )
                elif self.path == "/v1/mouth/speak":
                    mouth_calls.append(body)
                    self._reply_json(200, {"ok": True, "pcm16_b64": mouth_pcm_b64, "sample_rate": 24_000})
                elif self.path == "/generate":
                    if igor_mode["fail_500"]:
                        self._reply_json(500, {"error": "simulated backend hiccup"})
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    cum = ""
                    ids: list[int] = []
                    for idx, frag in enumerate(sse_fragments, start=1):
                        cum += frag
                        ids.append(500 + idx)
                        frame = json.dumps({"text": cum, "output_ids": list(ids)})
                        self.wfile.write(f"data: {frame}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                else:
                    self._reply_json(404, {"ok": False})

        sse_srv = ThreadingHTTPServer(("127.0.0.1", 0), _StreamingSidecarHandler)
        sse_port = sse_srv.server_address[1]
        threading.Thread(target=sse_srv.serve_forever, daemon=True).start()

        try:
            with tempfile.TemporaryDirectory() as td:
                ws_root = Path(td) / "ws"
                ws_root.mkdir()
                guardrails = GuardrailsEngine(ws_root, audit_path=Path(td) / "audit.jsonl")
                kernel = StudioKernel(
                    workspace_root=ws_root,
                    adapter=OpenAIFallbackAdapter(
                        base_url=f"http://127.0.0.1:{sse_port}",
                        default_model="meta-models/Muse-Glimmer-1.5-30B-NVFP4",
                    ),
                    guardrails=guardrails,
                    studio_ui_dir=REPO_ROOT / "studio",
                    state_dir=Path(td) / "state",
                )
                srv = StudioHTTPServer(
                    ("127.0.0.1", 0),
                    kernel,
                    chimera_mode="live",
                    chimera_ear_url=f"http://127.0.0.1:{sse_port}/v1/ear/project",
                    chimera_mouth_url=f"http://127.0.0.1:{sse_port}/v1/mouth/speak",
                    chimera_igor_audio_url=f"http://127.0.0.1:{sse_port}/generate",
                )
                port = srv.server_address[1]
                token = guardrails.human_token
                threading.Thread(target=srv.serve_forever, daemon=True).start()
                try:
                    async def _ws_stream_check() -> None:
                        import websockets

                        async with websockets.connect(
                            f"ws://127.0.0.1:{port}/ws/studio/chimera/direct_audio?token={token}"
                        ) as ws:
                            ready = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
                            self.assertEqual(ready["type"], "session_ready")

                            await ws.send(json.dumps({"type": "commit_utterance"}))
                            think_deltas: list[str] = []
                            text_deltas: list[str] = []
                            bin_chunks: list[bytes] = []
                            done_ev: Optional[dict[str, Any]] = None
                            for _ in range(60):
                                msg = await asyncio.wait_for(ws.recv(), timeout=5.0)
                                if isinstance(msg, bytes):
                                    bin_chunks.append(msg)
                                    continue
                                ev = json.loads(msg)
                                et = ev.get("type")
                                if et == "brain_thinking_delta":
                                    think_deltas.append(str(ev.get("delta") or ""))
                                elif et == "brain_text_delta":
                                    text_deltas.append(str(ev.get("delta") or ""))
                                elif et == "turn_complete":
                                    done_ev = ev
                                    break

                            self.assertGreaterEqual(len(think_deltas), 1)
                            self.assertGreaterEqual(len(text_deltas), 1)
                            full_think = "".join(think_deltas).strip()
                            full_text = "".join(text_deltas).strip()
                            self.assertIn("Dylan just said hello over direct neural audio.", full_think)
                            self.assertEqual(
                                full_text,
                                "Hey Dylan, I can hear you loud and clear. Streaming text and voice are both live right now!",
                            )
                            self.assertNotIn("to=self", full_text)
                            self.assertNotIn("Dylan just said hello", full_text)
                            self.assertGreaterEqual(len(bin_chunks), 2)
                            self.assertIsNotNone(done_ev)
                            self.assertGreaterEqual(done_ev["sentences_streamed"], 2)

                            # Error resilience: HTTP 500 must cleanly emit `error` (never leave client stuck on Thinking!)
                            igor_mode["fail_500"] = True
                            await ws.send(json.dumps({"type": "commit_utterance"}))
                            got_err = None
                            for _ in range(20):
                                msg = await asyncio.wait_for(ws.recv(), timeout=5.0)
                                if isinstance(msg, bytes):
                                    continue
                                ev = json.loads(msg)
                                if ev.get("type") == "error":
                                    got_err = ev
                                    break
                            self.assertIsNotNone(got_err)

                    asyncio.run(_ws_stream_check())

                    # Sentence-chunked streaming TTS called /v1/mouth/speak once per sentence, NEVER with thinking text!
                    self.assertGreaterEqual(len(mouth_calls), 2)
                    spoken_joined = " ".join(c.get("text", "") for c in mouth_calls)
                    self.assertIn("loud and clear", spoken_joined)
                    self.assertIn("live right now", spoken_joined)
                    self.assertNotIn("Dylan just said hello", spoken_joined)

                    # Durable local audit JSONL preserved the FULL raw Muse-Glimmer response + token IDs!
                    audit_jsonl = Path(td) / "state" / "chimera_direct_audio_audit.jsonl"
                    self.assertTrue(audit_jsonl.is_file())
                    audit_txt = audit_jsonl.read_text(encoding="utf-8")
                    self.assertIn("to=self<|message|>Dylan just said hello over direct neural audio.<|eom|>", audit_txt)
                    self.assertIn("506", audit_txt)
                finally:
                    srv.shutdown()
                    srv.server_close()
        finally:
            sse_srv.shutdown()
            sse_srv.server_close()

    def test_ws_voice_greeting_static_llm_dynamic_and_off(self) -> None:
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from kvlink.studio.adapters import OpenAIFallbackAdapter
        from kvlink.studio.guardrails import GuardrailsEngine
        from kvlink.studio.kernel import StudioKernel
        from kvlink.studio.server import StudioHTTPServer

        mouth_calls: list[dict[str, Any]] = []
        llm_calls: list[dict[str, Any]] = []
        mouth_pcm_bytes = struct.pack("<h", 1500) * 960  # 40 ms @ 24 kHz
        mouth_pcm_b64 = base64.b64encode(mouth_pcm_bytes).decode("ascii")

        class _GreetingMockHandler(BaseHTTPRequestHandler):
            def log_message(self, _fmt: str, *_args: Any) -> None:
                pass

            def _reply_json(self, code: int, obj: dict[str, Any]) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0") or 0)
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                if self.path == "/v1/mouth/speak":
                    mouth_calls.append(body)
                    self._reply_json(200, {"ok": True, "pcm16_b64": mouth_pcm_b64, "sample_rate": 24_000})
                elif self.path == "/generate":
                    llm_calls.append(body)
                    self._reply_json(
                        200,
                        {
                            "text": (
                                " to=self<|message|>Short warm greeting in character.<|eom|>"
                                "<|start|>assistant to=user<|message|>Hey Dylan, voice link is live.<|eot|>"
                            ),
                            "output_ids": [701, 702, 703, 704],
                        },
                    )
                else:
                    self._reply_json(404, {"ok": False})

        mock_srv = ThreadingHTTPServer(("127.0.0.1", 0), _GreetingMockHandler)
        mock_port = mock_srv.server_address[1]
        threading.Thread(target=mock_srv.serve_forever, daemon=True).start()

        try:
            with tempfile.TemporaryDirectory() as td:
                ws_root = Path(td) / "ws"
                ws_root.mkdir()
                guardrails = GuardrailsEngine(ws_root, audit_path=Path(td) / "audit.jsonl")
                kernel = StudioKernel(
                    workspace_root=ws_root,
                    adapter=OpenAIFallbackAdapter(
                        base_url=f"http://127.0.0.1:{mock_port}",
                        default_model="meta-models/Muse-Glimmer-1.5-30B-NVFP4",
                    ),
                    guardrails=guardrails,
                    studio_ui_dir=REPO_ROOT / "studio",
                    state_dir=Path(td) / "state",
                )
                srv = StudioHTTPServer(
                    ("127.0.0.1", 0),
                    kernel,
                    chimera_mode="live",
                    chimera_ear_url=f"http://127.0.0.1:{mock_port}/v1/ear/project",
                    chimera_mouth_url=f"http://127.0.0.1:{mock_port}/v1/mouth/speak",
                    chimera_igor_audio_url=f"http://127.0.0.1:{mock_port}/generate",
                )
                port = srv.server_address[1]
                token = guardrails.human_token
                threading.Thread(target=srv.serve_forever, daemon=True).start()
                try:
                    async def _run_greeting_modes() -> None:
                        import websockets

                        async with websockets.connect(
                            f"ws://127.0.0.1:{port}/ws/studio/chimera/direct_audio?token={token}"
                        ) as ws:
                            ready = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
                            self.assertEqual(ready["type"], "session_ready")
                            self.assertEqual(ready["greeting_mode"], "static")

                            # 1. Static greeting: instant mouth synth, ZERO LLM calls, tagged is_calibration_greeting=True
                            await ws.send(json.dumps({"type": "voice_greeting", "mode": "static", "text": "Yo Dylan!"}))
                            st_deltas: list[dict[str, Any]] = []
                            st_speak: list[dict[str, Any]] = []
                            st_bins: list[bytes] = []
                            st_ack = None
                            for _ in range(20):
                                m = await asyncio.wait_for(ws.recv(), timeout=5.0)
                                if isinstance(m, bytes):
                                    st_bins.append(m)
                                    continue
                                ev = json.loads(m)
                                if ev.get("type") == "brain_text_delta":
                                    st_deltas.append(ev)
                                elif ev.get("type") == "speak_chunk":
                                    st_speak.append(ev)
                                elif ev.get("type") == "voice_greeting_ack":
                                    st_ack = ev
                                    break
                            self.assertIsNotNone(st_ack)
                            self.assertTrue(st_ack["ok"])
                            self.assertEqual(st_ack["mode"], "static")
                            self.assertTrue(st_ack["is_calibration_greeting"])
                            self.assertEqual(st_ack["text"], "Yo Dylan!")
                            self.assertGreaterEqual(len(st_bins), 1)
                            self.assertTrue(all(d.get("is_calibration_greeting") for d in st_deltas))
                            self.assertTrue(all(s.get("is_calibration_greeting") for s in st_speak))
                            self.assertEqual(len(llm_calls), 0)
                            self.assertEqual(len(mouth_calls), 1)
                            self.assertEqual(mouth_calls[0]["text"], "Yo Dylan!")

                            # 2. LLM Dynamic greeting: Reasoning strength: 8 + 01_soul persona -> stripped spoken text -> mouth
                            await ws.send(json.dumps({"type": "voice_greeting", "mode": "llm_dynamic"}))
                            dyn_deltas: list[dict[str, Any]] = []
                            dyn_bins: list[bytes] = []
                            dyn_ack = None
                            for _ in range(25):
                                m = await asyncio.wait_for(ws.recv(), timeout=5.0)
                                if isinstance(m, bytes):
                                    dyn_bins.append(m)
                                    continue
                                ev = json.loads(m)
                                if ev.get("type") == "brain_text_delta":
                                    dyn_deltas.append(ev)
                                elif ev.get("type") == "voice_greeting_ack":
                                    dyn_ack = ev
                                    break
                            self.assertIsNotNone(dyn_ack)
                            self.assertTrue(dyn_ack["ok"])
                            self.assertEqual(dyn_ack["mode"], "llm_dynamic")
                            self.assertTrue(dyn_ack["is_calibration_greeting"])
                            self.assertEqual(dyn_ack["reasoning_strength"], 8)
                            self.assertEqual(dyn_ack["text"], "Hey Dylan, voice link is live.")
                            self.assertNotIn("Short warm greeting", dyn_ack["text"])
                            self.assertGreaterEqual(len(dyn_bins), 1)
                            self.assertTrue(all(d.get("is_calibration_greeting") for d in dyn_deltas))
                            self.assertEqual(len(llm_calls), 1)
                            self.assertIn("Reasoning strength: 8.", llm_calls[0]["text"])
                            self.assertGreaterEqual(llm_calls[0]["sampling_params"]["max_new_tokens"], 65536)
                            self.assertEqual(len(mouth_calls), 2)
                            self.assertEqual(mouth_calls[1]["text"], "Hey Dylan, voice link is live.")

                            # 3. Off mode: silent start, ZERO extra mouth/LLM calls
                            await ws.send(json.dumps({"type": "voice_greeting", "mode": "off"}))
                            off_ack = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
                            self.assertEqual(off_ack["type"], "voice_greeting_ack")
                            self.assertTrue(off_ack["ok"])
                            self.assertEqual(off_ack["mode"], "off")
                            self.assertTrue(off_ack["skipped"])
                            self.assertEqual(off_ack["chunks_emitted"], 0)
                            self.assertEqual(len(llm_calls), 1)
                            self.assertEqual(len(mouth_calls), 2)

                    asyncio.run(_run_greeting_modes())

                    # Local audit preserved raw thinking + token IDs for llm_dynamic greeting
                    audit_jsonl = Path(td) / "state" / "chimera_direct_audio_audit.jsonl"
                    self.assertTrue(audit_jsonl.is_file())
                    audit_txt = audit_jsonl.read_text(encoding="utf-8")
                    self.assertIn("voice_greeting_llm_dynamic", audit_txt)
                    self.assertIn("Short warm greeting in character.", audit_txt)
                    self.assertIn("704", audit_txt)
                finally:
                    srv.shutdown()
                    srv.server_close()
        finally:
            mock_srv.shutdown()
            mock_srv.server_close()

    def test_speech_gated_capture_resets_stale_noise_and_no_reply_rolls_back_silently(self) -> None:
        async def _run() -> None:
            # 1. Verify [NO_REPLY] skips TTS completely, restores pre-turn snapshot, and emits voice_turn_silent
            async def _no_reply_brain(_ctx: dict[str, Any]) -> dict[str, Any]:
                return {
                    "ok": True,
                    "brain_mode": "live",
                    "provider_id": "test-igor",
                    "content": " to=self<|message|>Just room fan hum and a click.<|eom|><|start|>assistant to=user<|message|>[NO_REPLY]",
                    "token_ids": [1, 2, 3],
                }

            sess = DirectAudioSkydiveSession(session_id="silent_noise_test", brain_turn_fn=_no_reply_brain)
            await sess.start()
            try:
                res = await sess.commit_utterance(pcm16_override=_make_pcm16_tone(0.30), wait_for_completion=True)
                self.assertIsNotNone(res)
                silent_evs = [e for e in sess.emitted_json_events if e.get("type") == "voice_turn_silent"]
                self.assertEqual(len(silent_evs), 1)
                self.assertTrue(silent_evs[0]["silent"])
                self.assertEqual(silent_evs[0]["say"], "")
                self.assertIn("room fan hum", silent_evs[0]["think"])
                self.assertEqual(len(sess.emitted_audio_chunks), 0)
                self.assertEqual(len([e for e in sess.emitted_json_events if e.get("type") == "turn_complete"]), 0)
            finally:
                await sess.close()

            # 2. Verify live reflex `in_speech=False` resets `_capturing_speech` & clears stale noise
            from kvlink.chimera.flare_audio_bridge import DuplexJepaReflexDecision

            seq = iter([
                DuplexJepaReflexDecision("v5", "WAIT", {"wait": 0.9}, "wait_listen", False, False, False, 0.03, in_speech=True, sad_confirmed_speech=True, sad_speech_prob=0.8),
                DuplexJepaReflexDecision("v5", "IDLE", {"idle": 0.9}, "idle_hold", False, False, False, 0.002, in_speech=False, sad_confirmed_speech=False, sad_speech_prob=0.05),
                DuplexJepaReflexDecision("v5", "WAIT", {"wait": 0.9}, "wait_listen", False, False, False, 0.04, in_speech=True, sad_confirmed_speech=True, sad_speech_prob=0.9),
            ])
            sess2 = DirectAudioSkydiveSession(session_id="capture_reset_test")
            sess2.reflex_hook.evaluate_frame = lambda *_a, **_kw: next(seq)  # type: ignore[method-assign]
            await sess2.start()
            try:
                await sess2.ingest_pcm_frame(_make_20ms_frame())
                self.assertTrue(sess2._capturing_speech)
                self.assertGreater(len(sess2._utterance_pcm), 0)
                # False-start click ends without commit -> buffer MUST reset cleanly!
                await sess2.ingest_pcm_frame(_make_20ms_frame())
                self.assertFalse(sess2._capturing_speech)
                self.assertEqual(len(sess2._utterance_pcm), 0)
                # Real utterance starts fresh with only the 1 pre-roll chunk + current tick
                await sess2.ingest_pcm_frame(_make_20ms_frame())
                self.assertTrue(sess2._capturing_speech)
                self.assertEqual(len(sess2._utterance_pcm), 2 * len(_make_20ms_frame()))
            finally:
                await sess2.close()

            # 3. Verify explicit Push-to-Talk (`ptt_start` -> raw frames -> `ptt_end`) bypasses auto-VAD
            captured_lens: list[int] = []

            async def _ptt_brain(ctx: dict[str, Any]) -> dict[str, Any]:
                captured_lens.append(int(ctx["num_tokens"]))
                return {"ok": True, "brain_mode": "live", "content": "<say>Heard PTT cleanly.</say>", "token_ids": [1, 2]}

            sess3 = DirectAudioSkydiveSession(session_id="ptt_mode_test", brain_turn_fn=_ptt_brain)
            # Even if box0 reflex says in_speech=False & should_trigger_brain=True mid-hold, PTT MUST NOT drop or cut early!
            sess3.reflex_hook.evaluate_frame = lambda *_a, **_kw: DuplexJepaReflexDecision(  # type: ignore[method-assign]
                "v5", "IDLE", {"idle": 0.99}, "idle_hold", False, False, True, 0.001, in_speech=False, sad_confirmed_speech=False, sad_speech_prob=0.01
            )
            await sess3.start()
            try:
                ack_start = await sess3.handle_control_message({"type": "ptt_start"})
                self.assertTrue(ack_start["active"])
                for _ in range(8):  # 160 ms > 3200 B threshold
                    await sess3.ingest_pcm_frame(_make_20ms_frame())
                self.assertEqual(len(sess3._utterance_pcm), 8 * len(_make_20ms_frame()))
                self.assertEqual(len(captured_lens), 0, "Auto-VAD MUST NOT commit before ptt_end!")
                ack_end = await sess3.handle_control_message({"type": "ptt_end", "wait": True})
                self.assertFalse(ack_end["active"])
                self.assertTrue(ack_end["committed"])
                self.assertEqual(len(captured_lens), 1)
            finally:
                await sess3.close()

        asyncio.run(_run())

    def test_build_flare_qwen4_direct_audio_request_contract_and_thinking_off(self) -> None:
        from kvlink.chimera.chimerad import (
            QWEN4_AUDIO_HIDDEN_SIZE,
            QWEN4_IM_END_TOKEN_ID,
            QWEN4_IM_START_TOKEN_ID,
            QWEN4_NEWLINE_TOKEN_ID,
            QWEN4_PLACEHOLDER_TOKEN_ID,
            QWEN4_ROLE_ASSISTANT_TOKEN_ID,
            QWEN4_THINK_OFF_PREFILL_IDS,
            build_flare_qwen4_direct_audio_request,
            build_igor_direct_audio_request,
        )

        # Build exact native ~0.015 RMS 2048-d BF16 payload (0x3C75 ~= +0.01495 in BF16!)
        num_tokens = 12
        bf16_u16 = 0x3C75
        raw_bf16 = struct.pack("<H", bf16_u16) * (num_tokens * QWEN4_AUDIO_HIDDEN_SIZE)
        b64_bf16 = base64.b64encode(raw_bf16).decode("ascii")
        precomp = {
            "precomputed_embeddings_b64": b64_bf16,
            "num_tokens": num_tokens,
            "hidden_size": QWEN4_AUDIO_HIDDEN_SIZE,
            "hash_feature_digest": "a" * 64,
        }

        seen_texts: list[str] = []

        def _fake_tokenize(text: str) -> list[int]:
            seen_texts.append(text)
            return [1001, 1002, 1003]

        # 1. Thinking: Off -> prefills <think>\n\n</think>\n right after <|im_start|>assistant\n
        url_off, body_off = build_flare_qwen4_direct_audio_request(
            precomp,
            flare_audio_url="http://127.0.0.1:18091",
            brain_model="WARMIND-Qwen4-35B-A3B-DUO",
            voice_reasoning_effort="off",
            b10_facts=[{"key": "owner", "value": "Dylan", "source": "voice_turn"}],
            stream=True,
            tokenize_fn=_fake_tokenize,
        )
        self.assertEqual(url_off, "http://127.0.0.1:18091/v1/chat/completions")
        self.assertEqual(body_off["model"], "WARMIND-Qwen4-35B-A3B-DUO")
        self.assertEqual(body_off["max_tokens"], 262_144)
        self.assertNotIn("thinking_token_budget", body_off)
        self.assertNotIn("messages", body_off)
        self.assertEqual(body_off["temperature"], 1.0)
        self.assertEqual(body_off["top_p"], 0.95)
        self.assertEqual(body_off["top_k"], 20)
        self.assertTrue(body_off["return_token_ids"])
        self.assertTrue(body_off["stream"])

        spans = body_off["audio_embeds_spans"]
        self.assertEqual(len(spans), 1)
        span0 = spans[0]
        self.assertEqual(span0["num_tokens"], num_tokens)
        self.assertEqual(span0["hidden_size"], 2048)
        self.assertEqual(span0["dtype"], "bf16")
        self.assertEqual(span0["placeholder_token_id"], QWEN4_PLACEHOLDER_TOKEN_ID)
        # Bit-exact preservation of native ~0.015 RMS BF16 bytes (ZERO unit-RMS distortion!)
        self.assertEqual(span0["data_b64"], b64_bf16)

        ids_off = body_off["prompt_token_ids"]
        start_idx = span0["start_idx"]
        self.assertEqual(
            ids_off[start_idx : start_idx + num_tokens],
            [QWEN4_PLACEHOLDER_TOKEN_ID] * num_tokens,
        )
        self.assertEqual(
            tuple(ids_off[-9:]),
            (
                QWEN4_IM_END_TOKEN_ID,
                QWEN4_NEWLINE_TOKEN_ID,
                QWEN4_IM_START_TOKEN_ID,
                QWEN4_ROLE_ASSISTANT_TOKEN_ID,
                QWEN4_NEWLINE_TOKEN_ID,
                *QWEN4_THINK_OFF_PREFILL_IDS,
            ),
        )
        self.assertIn("[NO_REPLY]", seen_texts[0])
        self.assertIn("Reasoning effort is set to off.", seen_texts[0])
        self.assertIn("owner=Dylan", seen_texts[0])

        # 2. Thinking: On ("low") -> stops at <|im_start|>assistant\n (no </think> prefill)
        _, body_on = build_flare_qwen4_direct_audio_request(
            precomp,
            flare_audio_url="http://127.0.0.1:18091/v1",
            brain_model="WARMIND-Qwen4-35B-A3B-DUO",
            voice_reasoning_effort="low",
            stream=True,
            tokenize_fn=_fake_tokenize,
        )
        ids_on = body_on["prompt_token_ids"]
        self.assertEqual(
            tuple(ids_on[-5:]),
            (
                QWEN4_IM_END_TOKEN_ID,
                QWEN4_NEWLINE_TOKEN_ID,
                QWEN4_IM_START_TOKEN_ID,
                QWEN4_ROLE_ASSISTANT_TOKEN_ID,
                QWEN4_NEWLINE_TOKEN_ID,
            ),
        )
        self.assertNotIn(248_069, ids_on)
        self.assertIn("Reasoning effort is set to low.", seen_texts[1])

        # 3. Fail-closed on non-2048 hidden_size (e.g. 6656 Igor dim sent to Qwen4 Flare)
        with self.assertRaises(ValueError):
            build_flare_qwen4_direct_audio_request(
                {
                    "precomputed_embeddings_b64": base64.b64encode(b"\x00\x00" * (2 * 6656)).decode("ascii"),
                    "num_tokens": 2,
                    "hidden_size": 6656,
                },
                flare_audio_url="http://127.0.0.1:18091",
                tokenize_fn=_fake_tokenize,
            )

        # 4. On Igor (Muse-Glimmer), true Thinking: Off prefills `<|start|>assistant to=user<|message|>`
        #    (skipping `to=self` completely -> 0 thinking tokens!), while Thinking: On ("low") ends with
        #    `<|start|>assistant` and `Reasoning strength: 8.`!
        igor_precomp = {
            "precomputed_embeddings_b64": base64.b64encode(b"\x00\x00" * (2 * 6656)).decode("ascii"),
            "num_tokens": 2,
            "hidden_size": 6656,
        }
        _, igor_off_body = build_igor_direct_audio_request(
            igor_precomp,
            igor_audio_url="http://127.0.0.1:18820/generate",
            voice_reasoning_effort="off",
        )
        self.assertTrue(
            igor_off_body["text"].endswith("<|start|>assistant to=user<|message|>"),
            f"Igor Thinking: Off prompt must end with to=user prefill, got: {igor_off_body['text'][-80:]!r}",
        )
        self.assertNotIn("Reasoning strength:", igor_off_body["text"])

        _, igor_on_body = build_igor_direct_audio_request(
            igor_precomp,
            igor_audio_url="http://127.0.0.1:18820/generate",
            voice_reasoning_effort="low",
        )
        self.assertTrue(igor_on_body["text"].endswith("<|start|>assistant"))
        self.assertIn("Reasoning strength: 8.", igor_on_body["text"])

        # 5. Stream parser in direct_answer_mode (`Thinking: Off`) emits chunks immediately without waiting for `to=user`
        from kvlink.chimera.spoken_normalizer import StreamingThoughtAnswerParser

        direct_parser = StreamingThoughtAnswerParser(initial_state="answer")
        emitted_think: list[str] = []
        emitted_ans: list[str] = []
        # Intentionally start with "T", "o" (prefix of "to=self<|message|>") to prove zero stall!
        for chunk in ("T", "o", "day is crystal clear, Dylan.", "<|eot|>"):
            td, ad = direct_parser.feed(chunk)
            if td:
                emitted_think.append(td)
            if ad:
                emitted_ans.append(ad)
        td_end, ad_end = direct_parser.finish()
        if td_end:
            emitted_think.append(td_end)
        if ad_end:
            emitted_ans.append(ad_end)
        self.assertEqual(emitted_think, [])
        self.assertEqual("".join(emitted_ans), "Today is crystal clear, Dylan.")
        self.assertGreaterEqual(len(emitted_ans), 3)

    def test_flare_qwen4_direct_audio_ws_streaming_thinking_off_on_and_no_reply(self) -> None:
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import urllib.request

        from kvlink.chimera.chimerad import (
            QWEN4_AUDIO_HIDDEN_SIZE,
            QWEN4_PLACEHOLDER_TOKEN_ID,
            QWEN4_THINK_OFF_PREFILL_IDS,
        )
        from kvlink.studio.adapters import OpenAIFallbackAdapter
        from kvlink.studio.guardrails import GuardrailsEngine
        from kvlink.studio.kernel import StudioKernel
        from kvlink.studio.server import StudioHTTPServer

        num_audio_tokens = 14
        raw_qwen4_bf16 = struct.pack("<H", 0x3C75) * (num_audio_tokens * QWEN4_AUDIO_HIDDEN_SIZE)
        b64_qwen4_bf16 = base64.b64encode(raw_qwen4_bf16).decode("ascii")
        flare_requests: list[dict[str, Any]] = []
        mouth_calls: list[dict[str, Any]] = []
        tokenize_calls: list[dict[str, Any]] = []
        turn_script_idx = [0]

        class _Qwen4FlareAndSidecarHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _reply_json(self, code: int, obj: dict[str, Any]) -> None:
                data = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                if self.path == "/health":
                    self._reply_json(
                        200,
                        {
                            "ok": True,
                            "platoear_checkpoint": "/srv/example/checkpoints/platoear_v5_prefixcured_r2_moss_to_qwen4_bridge.safetensors",
                            "platoear_checkpoint_stage": "platoear_v5_prefixcured_r2_moss_to_qwen4_bridge",
                            "platoear_ready": True,
                            "hidden_size": 2048,
                            "enforce_unit_rms": False,
                        },
                    )
                elif self.path == "/v1/models":
                    self._reply_json(200, {"data": [{"id": "WARMIND-Qwen4-35B-A3B-DUO"}]})
                else:
                    self._reply_json(404, {"ok": False})

            def do_POST(self) -> None:
                cl = int(self.headers.get("Content-Length", "0") or 0)
                body = json.loads(self.rfile.read(cl).decode("utf-8") or "{}")
                if self.path == "/v1/ear/project":
                    self._reply_json(
                        200,
                        {
                            "ok": True,
                            "num_tokens": num_audio_tokens,
                            "hidden_size": QWEN4_AUDIO_HIDDEN_SIZE,
                            "enforce_unit_rms": False,
                            "embed_rms_mean": 0.015,
                            "precomputed_embeddings_b64": b64_qwen4_bf16,
                            "hash_feature_digest": "b" * 64,
                        },
                    )
                elif self.path == "/v1/mouth/speak":
                    mouth_calls.append(body)
                    self._reply_json(
                        200,
                        {
                            "ok": True,
                            "sample_rate": 24000,
                            "pcm16_b64": base64.b64encode(_make_pcm16_tone(0.10)).decode("ascii"),
                        },
                    )
                elif self.path == "/tokenize":
                    tokenize_calls.append(body)
                    self._reply_json(
                        200,
                        {"count": 4, "max_model_len": 262144, "tokens": [501, 502, 503, 504]},
                    )
                elif self.path == "/v1/chat/completions":
                    flare_requests.append(body)
                    idx = turn_script_idx[0]
                    turn_script_idx[0] += 1
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    if idx == 0:
                        # Turn 1: Thinking OFF -> immediate visible words, 0 think tokens!
                        events = [
                            {"choices": [{"delta": {"content": "Hello Dylan, "}, "token_ids": [9001, 9002]}]},
                            {"choices": [{"delta": {"content": "Qwen4 direct neural audio is live."}, "token_ids": [9003, 9004]}]},
                        ]
                    elif idx == 1:
                        # Turn 2: Thinking ON -> streams reasoning_content + visible spoken text!
                        events = [
                            {"choices": [{"delta": {"reasoning_content": "User asked for status. "}, "token_ids": [9101]}]},
                            {"choices": [{"delta": {"content": "All systems are nominal."}, "token_ids": [9102, 9103]}]},
                        ]
                    else:
                        # Turn 3: Ambient noise -> <think> + [NO_REPLY] silent rollback!
                        events = [
                            {"choices": [{"delta": {"content": "<think>Just a keyboard click.</think>"}, "token_ids": [9201]}]},
                            {"choices": [{"delta": {"content": "[NO_REPLY]"}, "token_ids": [9202]}]},
                        ]
                    for ev in events:
                        self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                else:
                    self._reply_json(404, {"ok": False})

        mock_srv = ThreadingHTTPServer(("127.0.0.1", 0), _Qwen4FlareAndSidecarHandler)
        mock_port = mock_srv.server_address[1]
        threading.Thread(target=mock_srv.serve_forever, daemon=True).start()

        try:
            with tempfile.TemporaryDirectory() as td:
                ws_root = Path(td) / "ws"
                ws_root.mkdir()
                guardrails = GuardrailsEngine(ws_root, audit_path=Path(td) / "audit.jsonl")
                kernel = StudioKernel(
                    workspace_root=ws_root,
                    adapter=OpenAIFallbackAdapter(
                        base_url=f"http://127.0.0.1:{mock_port}",
                        default_model="WARMIND-Qwen4-35B-A3B-DUO",
                    ),
                    guardrails=guardrails,
                    studio_ui_dir=REPO_ROOT / "studio",
                    state_dir=Path(td) / "state",
                )
                srv = StudioHTTPServer(
                    ("127.0.0.1", 0),
                    kernel,
                    chimera_mode="live",
                    chimera_ear_url=f"http://127.0.0.1:{mock_port}/v1/ear/project",
                    chimera_mouth_url=f"http://127.0.0.1:{mock_port}/v1/mouth/speak",
                    chimera_qwen4_audio_url=f"http://127.0.0.1:{mock_port}",
                )
                port = srv.server_address[1]
                token = guardrails.human_token
                threading.Thread(target=srv.serve_forever, daemon=True).start()
                try:
                    # 1. Verify honest topology + toggle Thinking: Off via /api/studio/chimera/pipeline/select
                    req_sel = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/studio/chimera/pipeline/select",
                        data=json.dumps({"voice_reasoning_effort": "off"}).encode("utf-8"),
                        headers={
                            "Content-Type": "application/json",
                            "Authorization": f"Bearer {token}",
                        },
                        method="POST",
                    )
                    with urllib.request.urlopen(req_sel, timeout=5.0) as resp:
                        sel_res = json.loads(resp.read().decode("utf-8"))
                    topo = sel_res["topology"]
                    self.assertEqual(topo["voice_reasoning_effort"], "off")
                    self.assertFalse(topo["thinking_enabled"])
                    self.assertEqual(topo["thinking_badge"], "Thinking: Off")
                    self.assertEqual(topo["audio_in"]["badge_label"], "Neural Link · PlatoEar v5")
                    self.assertEqual(
                        topo["audio_in"]["pairing_label"],
                        "PlatoEar v5 (MOSS-0.6B → Qwen4-35B · 76.25 MB)",
                    )
                    self.assertEqual(topo["audio_in"]["hidden_size"], 2048)
                    self.assertEqual(topo["brain"]["active"]["model_id"], "WARMIND-Qwen4-35B-A3B-DUO")
                    self.assertEqual(topo["brain"]["active"]["direct_audio_protocol"], "flare_audio_embeds")
                    self.assertEqual(topo["brain"]["active"]["thinking_badge"], "Thinking: Off")
                    self.assertEqual(topo["compatibility_warnings"], [])

                    async def _run_three_turns() -> None:
                        import websockets

                        async with websockets.connect(
                            f"ws://127.0.0.1:{port}/ws/studio/chimera/direct_audio?token={token}"
                        ) as ws:
                            ready = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
                            self.assertEqual(ready["type"], "session_ready")
                            self.assertTrue(ready["live_neural_verified"])

                            # Turn 1 (Thinking: Off): 0 think deltas, immediate text + TTS audio!
                            await ws.send(_make_20ms_frame())
                            await ws.send(json.dumps({"type": "commit_utterance"}))
                            t1_think, t1_text, t1_bins, t1_done = [], [], [], None
                            for _ in range(30):
                                m = await asyncio.wait_for(ws.recv(), timeout=5.0)
                                if isinstance(m, bytes):
                                    t1_bins.append(m)
                                    continue
                                ev = json.loads(m)
                                if ev.get("type") == "brain_thinking_delta":
                                    t1_think.append(ev)
                                elif ev.get("type") == "brain_text_delta":
                                    t1_text.append(ev)
                                elif ev.get("type") == "turn_complete":
                                    t1_done = ev
                                    break
                            self.assertIsNotNone(t1_done)
                            self.assertEqual(len(t1_think), 0)
                            self.assertGreaterEqual(len(t1_text), 1)
                            self.assertGreaterEqual(len(t1_bins), 1)
                            self.assertEqual(t1_done["think"], "")
                            self.assertEqual(t1_done["say"], "Hello Dylan, Qwen4 direct neural audio is live.")

                            # Flip Thinking: On ("low") live mid-session!
                            srv.chimera.update_pipeline({"voice_reasoning_effort": "low"})

                            # Turn 2 (Thinking: On): streams thinking + spoken answer + TTS!
                            await ws.send(_make_20ms_frame())
                            await ws.send(json.dumps({"type": "commit_utterance"}))
                            t2_think, t2_text, t2_bins, t2_done = [], [], [], None
                            for _ in range(30):
                                m = await asyncio.wait_for(ws.recv(), timeout=5.0)
                                if isinstance(m, bytes):
                                    t2_bins.append(m)
                                    continue
                                ev = json.loads(m)
                                if ev.get("type") == "brain_thinking_delta":
                                    t2_think.append(ev)
                                elif ev.get("type") == "brain_text_delta":
                                    t2_text.append(ev)
                                elif ev.get("type") == "turn_complete":
                                    t2_done = ev
                                    break
                            self.assertIsNotNone(t2_done)
                            self.assertGreaterEqual(len(t2_think), 1)
                            self.assertIn("User asked for status.", t2_done["think"])
                            self.assertEqual(t2_done["say"], "All systems are nominal.")
                            self.assertGreaterEqual(len(t2_bins), 1)

                            mouth_before_t3 = len(mouth_calls)
                            # Turn 3 ([NO_REPLY] ambient noise): silent rollback, 0 mouth calls!
                            await ws.send(_make_20ms_frame())
                            await ws.send(json.dumps({"type": "commit_utterance"}))
                            t3_silent = None
                            for _ in range(20):
                                m = await asyncio.wait_for(ws.recv(), timeout=5.0)
                                if isinstance(m, bytes):
                                    self.fail("Ambient [NO_REPLY] turn must not emit TTS audio!")
                                ev = json.loads(m)
                                if ev.get("type") == "voice_turn_silent":
                                    t3_silent = ev
                                    break
                            self.assertIsNotNone(t3_silent)
                            self.assertTrue(t3_silent["silent"])
                            self.assertEqual(t3_silent["say"], "")
                            self.assertIn("keyboard click", t3_silent["think"])
                            self.assertEqual(len(mouth_calls), mouth_before_t3)

                    asyncio.run(_run_three_turns())

                    # Verify wire contracts sent to Flare across all 3 turns
                    self.assertEqual(len(flare_requests), 3)
                    self.assertGreaterEqual(len(tokenize_calls), 1)
                    req0 = flare_requests[0]
                    self.assertEqual(req0["max_tokens"], 262_144)
                    self.assertNotIn("thinking_token_budget", req0)
                    self.assertEqual(req0["temperature"], 1.0)
                    self.assertEqual(req0["top_p"], 0.95)
                    self.assertEqual(req0["top_k"], 20)
                    self.assertEqual(req0["audio_embeds_spans"][0]["hidden_size"], 2048)
                    self.assertEqual(req0["audio_embeds_spans"][0]["placeholder_token_id"], QWEN4_PLACEHOLDER_TOKEN_ID)
                    self.assertEqual(req0["audio_embeds_spans"][0]["data_b64"], b64_qwen4_bf16)
                    self.assertEqual(tuple(req0["prompt_token_ids"][-4:]), QWEN4_THINK_OFF_PREFILL_IDS)
                    self.assertNotEqual(tuple(flare_requests[1]["prompt_token_ids"][-4:]), QWEN4_THINK_OFF_PREFILL_IDS)

                    # Verify durable owner-only audit capture BEFORE TTS
                    audit_jsonl = Path(td) / "state" / "chimera_direct_audio_audit.jsonl"
                    self.assertTrue(audit_jsonl.is_file())
                    records = [json.loads(ln) for ln in audit_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
                    self.assertEqual(len(records), 3)
                    self.assertTrue(all(r["route"] == "platoear_v5_to_flare_qwen4_direct_audio" for r in records))
                    self.assertFalse(records[0]["thinking_enabled"])
                    self.assertTrue(records[1]["thinking_enabled"])
                    self.assertIn("9004", json.dumps(records[0]["token_ids"]))
                    self.assertIn("User asked for status.", records[1]["raw_content"])
                    self.assertIn("[NO_REPLY]", records[2]["raw_content"])
                finally:
                    srv.shutdown()
                    srv.server_close()
        finally:
            mock_srv.shutdown()
            mock_srv.server_close()


if __name__ == "__main__":
    unittest.main()

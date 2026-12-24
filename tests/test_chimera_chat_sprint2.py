#!/usr/bin/env python3
"""Comprehensive Unit & Loopback HTTP Verification Suite for Chimera Chat Sprint 2.

Covers all 5 Sprint 2 deliverables:
  1. 100% Clean-Room 3-Stage Batched Sidecar Orchestrator (`sidecar_pipeline.py` +
     `GET/POST /api/studio/sidecars/config` & `POST /api/studio/sidecars/run`):
     grouping by `(stage, sidecar_url, model)` into ONE OpenAI JSON-schema request
     (`reasoning_effort="low"`, `max_tokens=262144` default / `>=65536` floor, ZERO
     `thinking_token_budget`), bounded turn lookback (default `5`), loopback/private-LAN
     URL check, durable raw audit capture, and automatic per-task fallback retry.
  2. Swipe-Anchored Committed State Snapshots & Append-Only Prefix Guarantee
     (`state_snapshots.py` + `POST /api/studio/snapshots/{commit,rollback,lock}` +
     `GET /api/studio/snapshots`) + 60-Second Setup Wizard Compiler
     (`compile_kvcore_starter` + `POST /api/studio/wizard/compile_kvcore`) with
     deterministic 4-layer SHA-256 manifest, tolerant clamping & cast epistemic visibility.
  3. Table 201 `1.265 MB` `20 ms` Detached `SAD` (`confirm_ticks=2` snare-proof hysteresis)
     + `24 ms` `NonDestructiveMuteGate` on `<BACKCHANNEL>` / `<IDLE>` +
     `GET/POST /api/studio/chimera/lora` (`SteerSpeech` 8-dial clamp, `angry <= 0.75`,
     exact `alpha=0.0` identity bypass).
  4. Chat-First Studio UX + Wired Goodies: `GET /api/studio/watchdog/status` (LCARS Defcon),
     `POST /api/studio/memory/sleep_consolidate` actually invoking
     `hippocampal_index.decay_salience()`, lazy 0%-idle-GPU `/tools/spatial_lens/index.html`
     serving + path-traversal rejection, and Node pure-helper / XSS verification of
     `studio/chimera_chat_ux.js`.
  5. Hard Rule #8 AST audit + zero-banned-terms nomenclature hygiene across all
     modified/added `studio/` and `kvlink/` files.
"""
from __future__ import annotations

import asyncio
import json
import math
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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kvlink.chimera import (
    DEFAULT_MUTE_GATE_MS,
    STEERSPEECH_ALPHA_MAX_ANGRY,
    STEERSPEECH_DIAL_AXES,
    TABLE201_DETACHED_SAD_BARGE_IN_P50_MS,
    TABLE201_DETACHED_SAD_CHECKPOINT,
    TABLE201_DETACHED_SAD_CONFIRM_TICKS,
    TABLE201_DETACHED_SAD_HOP_MS,
    TABLE201_DETACHED_SAD_SIZE_MB,
    DetachedSadNoveltyGate,
    DirectAudioSkydiveSession,
    DualMouthAdapter,
    NonDestructiveMuteGate,
    audit_direct_audio_hard_rule_8,
)
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.memory_core import HARD_FLOOR_CORE_MAX_TOKENS, load_checkpoint
from kvlink.studio.server import StudioHTTPServer
from kvlink.studio.sidecar_pipeline import (
    CONTEXT_FIT_SAFETY_MARGIN,
    DEFAULT_LOOKBACK_TURNS,
    DEFAULT_SIDECAR_MAX_TOKENS,
    HARD_FLOOR_SIDECAR_MAX_TOKENS,
    SidecarOrchestrator,
    SidecarTaskSpec,
    compute_context_fit_max_tokens,
    derive_models_url,
    is_allowed_sidecar_url,
)
from kvlink.studio.state_snapshots import SwipeStateSnapshotStore, compile_kvcore_starter


def _make_20ms_pcm16(amplitude: float = 0.25, freq_hz: float = 220.0, sr: int = 16_000) -> bytes:
    n = int(round(sr * 0.020))
    buf = bytearray(n * 2)
    for i in range(n):
        v = amplitude * math.sin(2.0 * math.pi * freq_hz * (i / float(sr)))
        struct.pack_into("<h", buf, i * 2, int(round(max(-1.0, min(1.0, v)) * 32767.0)))
    return bytes(buf)


class TestSidecarOrchestrator(unittest.TestCase):
    def test_batch_grouping_bounded_lookback_standing_rules_and_audit_capture(self) -> None:
        recorded_calls: list[tuple[str, dict]] = []

        def fake_transport(url: str, payload: dict) -> dict:
            recorded_calls.append((url, payload))
            # Verify standing rules on every outgoing request
            self.assertEqual(payload["max_tokens"], DEFAULT_SIDECAR_MAX_TOKENS)
            self.assertGreaterEqual(payload["max_tokens"], 65_536)
            self.assertNotIn("thinking_token_budget", payload)
            self.assertEqual(payload["reasoning_effort"], "low")
            self.assertEqual(payload["response_format"]["type"], "json_schema")
            self.assertTrue(payload["response_format"]["json_schema"]["strict"])

            # Verify bounded lookback sliced 12 turns -> 5 turns
            user_msg = json.loads(payload["messages"][1]["content"])
            self.assertEqual(len(user_msg["recent_turns"]), DEFAULT_LOOKBACK_TURNS)

            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "memory_extractor": {
                                        "facts": [{"key": "city", "value": "Novosibirsk"}],
                                        "salient_summary": "User relocated to Novosibirsk.",
                                    },
                                    "continuity_check": {"consistent": True, "issues": []},
                                    "tone_slop_audit": {
                                        "tone_aligned": True,
                                        "repetition_flags": [],
                                        "coaching_note": "Crisp and grounded.",
                                    },
                                }
                            )
                        },
                        "token_ids": [101, 202, 303],
                    }
                ]
            }

        with tempfile.TemporaryDirectory() as tmp:
            orch = SidecarOrchestrator(
                default_sidecar_url="http://127.0.0.1:18820/v1/chat/completions",
                default_model="igor",
                transport_fn=fake_transport,
                audit_dir=Path(tmp) / "audit",
            )
            turns = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"Turn {i}"} for i in range(12)]
            res = orch.run_stage("post_turn", turns)

            self.assertTrue(res["ok"])
            # All 3 post_turn tasks sharing (post_turn, url, igor) batched into ONE request!
            self.assertEqual(len(recorded_calls), 1)
            self.assertEqual(len(res["batches"]), 1)
            self.assertEqual(res["batches"][0]["batched_count"], 3)
            self.assertEqual(res["batches"][0]["requests_sent"], 1)
            self.assertFalse(res["batches"][0]["fallback_triggered"])
            self.assertEqual(res["results"]["memory_extractor"]["facts"][0]["value"], "Novosibirsk")
            self.assertTrue(res["results"]["continuity_check"]["consistent"])
            self.assertTrue(res["results"]["tone_slop_audit"]["tone_aligned"])

            # Verify durable audit capture saved raw body + token_ids + SHA-256
            self.assertEqual(len(res["audit_files"]), 1)
            audit_data = json.loads(Path(res["audit_files"][0]).read_text(encoding="utf-8"))
            self.assertEqual(audit_data["token_ids"], [101, 202, 303])
            self.assertEqual(len(audit_data["raw_body_sha256"]), 64)
            self.assertIn("Novosibirsk", audit_data["raw_body"])

    def test_automatic_per_task_fallback_on_batch_parse_failure(self) -> None:
        calls: list[list[str]] = []

        def flaky_batch_transport(url: str, payload: dict) -> dict:
            user_msg = json.loads(payload["messages"][1]["content"])
            tids = [t["task_id"] for t in user_msg["tasks"]]
            calls.append(tids)
            # First batched call returns corrupted JSON -> forces per-task fallback!
            if len(tids) > 1:
                return {"choices": [{"message": {"content": "{not valid json at all"}}]}
            tid = tids[0]
            if tid == "memory_extractor":
                out = {tid: {"facts": [], "salient_summary": "Recovered via fallback"}}
            elif tid == "continuity_check":
                out = {tid: {"consistent": True, "issues": []}}
            else:
                out = {tid: {"tone_aligned": True, "repetition_flags": [], "coaching_note": "ok"}}
            return {"choices": [{"message": {"content": json.dumps(out)}}]}

        orch = SidecarOrchestrator(
            default_sidecar_url="http://127.0.0.1:18820/v1/chat/completions",
            transport_fn=flaky_batch_transport,
        )
        res = orch.run_stage("post_turn", [{"role": "user", "content": "Hello"}])
        self.assertTrue(res["ok"])
        self.assertTrue(res["batches"][0]["fallback_triggered"])
        # 1 failed batch + 3 individual fallback retries = 4 requests
        self.assertEqual(res["batches"][0]["requests_sent"], 4)
        self.assertEqual(len(calls), 4)
        self.assertEqual(res["results"]["memory_extractor"]["salient_summary"], "Recovered via fallback")

    def test_fail_closed_url_max_tokens_and_thinking_budget_guards(self) -> None:
        self.assertTrue(is_allowed_sidecar_url("http://127.0.0.1:18820/v1/chat/completions"))
        self.assertTrue(is_allowed_sidecar_url("http://192.168.1.20:18820/v1/chat/completions"))
        self.assertFalse(is_allowed_sidecar_url("https://api.public-example.com/v1/chat/completions"))

        orch = SidecarOrchestrator()
        with self.assertRaises(ValueError):
            orch.update_config({"default_sidecar_url": "https://evil.example.com/v1/chat/completions"})
        with self.assertRaises(ValueError):
            orch.update_config({"default_max_tokens": 8192})
        with self.assertRaises(ValueError):
            orch.update_config({"thinking_token_budget": 1024})
        with self.assertRaises(ValueError):
            SidecarTaskSpec.from_dict(
                {
                    "task_id": "bad",
                    "name": "Bad",
                    "stage": "post_turn",
                    "instructions": "test",
                    "thinking_token_budget": 2048,
                }
            )

    def test_dynamic_max_model_len_context_fit_clamp_for_128k_server(self) -> None:
        self.assertEqual(
            derive_models_url("http://192.168.1.20:18820/v1/chat/completions"),
            "http://192.168.1.20:18820/v1/models",
        )
        # 1. Unknown max_model_len -> keeps 262,144 default
        self.assertEqual(
            compute_context_fit_max_tokens(262_144, max_model_len=None, prompt_tokens_est=1200),
            262_144,
        )
        # 2. Generous 300k server -> keeps 262,144 default
        self.assertEqual(
            compute_context_fit_max_tokens(262_144, max_model_len=300_000, prompt_tokens_est=1200),
            262_144,
        )
        # 3. 128k (131,072) SGLang server -> clamps cleanly to max_model_len - prompt_est - 1024 (>= 65,536)
        fitted_128k = compute_context_fit_max_tokens(262_144, max_model_len=131_072, prompt_tokens_est=1500)
        self.assertEqual(fitted_128k, 131_072 - 1500 - CONTEXT_FIT_SAFETY_MARGIN)
        self.assertGreaterEqual(fitted_128k, HARD_FLOOR_SIDECAR_MAX_TOKENS)
        self.assertLessEqual(fitted_128k + 1500, 131_072)
        # 4. Never silently emits an artificial low cap (e.g. <= 4096) if context cannot fit 65,536 floor
        with self.assertRaises(ValueError):
            compute_context_fit_max_tokens(262_144, max_model_len=131_072, prompt_tokens_est=80_000)

        # 5. End-to-end orchestrator probe caching + automatic context-fit clamp on 131,072 server
        probe_calls: list[str] = []
        sent_payloads: list[dict] = []

        def fake_models_probe(models_url: str) -> dict:
            probe_calls.append(models_url)
            return {
                "object": "list",
                "data": [
                    {
                        "id": "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
                        "max_model_len": 131_072,
                    }
                ],
            }

        def fake_128k_transport(url: str, payload: dict) -> dict:
            sent_payloads.append(payload)
            # Server enforces strict SGLang rule: max_tokens must not exceed 131072!
            self.assertLess(payload["max_tokens"], 131_072)
            self.assertGreaterEqual(payload["max_tokens"], HARD_FLOOR_SIDECAR_MAX_TOKENS)
            self.assertNotIn("thinking_token_budget", payload)
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "state_context_injector": {
                                        "context_brief": "Fitted to 128k",
                                        "active_constraints": [],
                                        "epistemic_notes": [],
                                    }
                                }
                            )
                        }
                    }
                ]
            }

        # Notice: default_max_tokens stays 262,144; orchestrator auto-fits to 131,072!
        orch = SidecarOrchestrator(
            default_sidecar_url="http://192.168.1.20:18820/v1/chat/completions",
            transport_fn=fake_128k_transport,
            models_probe_fn=fake_models_probe,
        )
        r1 = orch.run_stage("pre_turn", [{"role": "user", "content": "Check status"}])
        r2 = orch.run_stage("pre_turn", [{"role": "user", "content": "Check again"}])
        self.assertTrue(r1["ok"])
        self.assertTrue(r2["ok"])
        # Cached per endpoint: /v1/models probed ONCE across 2 runs!
        self.assertEqual(len(probe_calls), 1)
        self.assertEqual(probe_calls[0], "http://192.168.1.20:18820/v1/models")
        self.assertEqual(r1["batches"][0]["backend_max_model_len"], 131_072)
        self.assertEqual(
            r1["batches"][0]["max_tokens"],
            131_072 - r1["batches"][0]["prompt_tokens_est"] - CONTEXT_FIT_SAFETY_MARGIN,
        )
        self.assertEqual(sent_payloads[0]["model"], "meta-models/Muse-Glimmer-1.5-30B-NVFP4")


class TestTable201SadAndMuteGate(unittest.TestCase):
    def test_table201_20ms_confirm_ticks_2_snare_proof_hysteresis(self) -> None:
        gate = DetachedSadNoveltyGate()
        self.assertEqual(gate.hop_ms, TABLE201_DETACHED_SAD_HOP_MS)
        self.assertEqual(gate.confirm_ticks, TABLE201_DETACHED_SAD_CONFIRM_TICKS)
        self.assertEqual(gate.checkpoint_file, TABLE201_DETACHED_SAD_CHECKPOINT)
        self.assertAlmostEqual(gate.size_mb, TABLE201_DETACHED_SAD_SIZE_MB, places=3)

        st0 = gate.status()
        self.assertEqual(st0["hop_ms"], 20.0)
        self.assertEqual(st0["confirm_ticks"], 2)
        self.assertEqual(st0["hysteresis_ms"], 40.0)
        self.assertEqual(st0["barge_in_p50_ms"], TABLE201_DETACHED_SAD_BARGE_IN_P50_MS)
        self.assertEqual(st0["unseen_flac_fp"], "0/24")

        tick_pcm = _make_20ms_pcm16(amplitude=0.35, freq_hz=260.0)

        # Isolated 20 ms snare transient (1 high tick followed by music) -> 0 FP!
        d1 = gate.evaluate(tick_pcm, 16_000, sad_prob_override=0.92, streaming_tick=True)
        self.assertFalse(d1.speech_confirmed)
        self.assertTrue(d1.snare_suppressed)
        self.assertTrue(d1.music_ducked)
        self.assertLessEqual(d1.effective_hz, 3.51)

        d2 = gate.evaluate(tick_pcm, 16_000, sad_prob_override=0.08, streaming_tick=True)
        self.assertFalse(d2.speech_confirmed)
        self.assertFalse(d2.snare_suppressed)
        self.assertTrue(d2.music_ducked)
        self.assertEqual(d2.consecutive_speech_ticks, 0)

        # Real speech: 2 consecutive 20 ms ticks (40 ms hysteresis) -> confirmed!
        s1 = gate.evaluate(tick_pcm, 16_000, sad_prob_override=0.88, streaming_tick=True)
        self.assertFalse(s1.speech_confirmed)
        self.assertTrue(s1.snare_suppressed)
        s2 = gate.evaluate(tick_pcm, 16_000, sad_prob_override=0.91, streaming_tick=True)
        self.assertTrue(s2.speech_confirmed)
        self.assertFalse(s2.snare_suppressed)
        self.assertFalse(s2.music_ducked)
        self.assertGreaterEqual(s2.effective_hz, 3.6)

    def test_24ms_non_destructive_mute_gate_on_backchannel_and_idle(self) -> None:
        gate = NonDestructiveMuteGate(gate_ms=DEFAULT_MUTE_GATE_MS, sample_rate=24_000)
        self.assertEqual(gate.gate_ms, 24.0)
        self.assertEqual(gate.ramp_samples, 576)  # 24 ms @ 24 kHz

        # 48 ms steady voiced PCM16 @ 24 kHz (1152 samples -> 2304 bytes)
        n_samples = 1152
        raw_pcm = bytearray(n_samples * 2)
        for i in range(n_samples):
            val = int(round(0.45 * math.sin(2.0 * math.pi * 220.0 * (i / 24_000.0)) * 32767.0))
            struct.pack_into("<h", raw_pcm, i * 2, val)
        raw_bytes = bytes(raw_pcm)

        # Engage mute on <BACKCHANNEL>
        self.assertTrue(gate.set_reflex_state("<BACKCHANNEL>"))
        gated, meta = gate.process_pcm16(raw_bytes)
        # Non-destructive: exact byte/sample length preserved!
        self.assertEqual(len(gated), len(raw_bytes))
        self.assertTrue(meta["non_destructive"])
        self.assertTrue(meta["muted"])
        # Second half of the 48 ms buffer (after the 24 ms smooth cosine ramp) must be silent!
        tail_vals = [abs(struct.unpack_from("<h", gated, i * 2)[0]) for i in range(600, n_samples)]
        self.assertEqual(max(tail_vals), 0)

        # <IDLE> keeps mute engaged; <YIELD_SPEAK> smoothly restores unity gain over 24 ms
        self.assertTrue(gate.set_reflex_state("<IDLE>"))
        self.assertFalse(gate.set_reflex_state("YIELD_SPEAK"))
        restored, meta_open = gate.process_pcm16(raw_bytes)
        self.assertEqual(len(restored), len(raw_bytes))
        self.assertFalse(meta_open["muted"])
        tail_open = [abs(struct.unpack_from("<h", restored, i * 2)[0]) for i in range(650, n_samples)]
        self.assertGreater(max(tail_open), 5000)

    def test_mute_gate_wired_in_direct_audio_skydive_session(self) -> None:
        async def _run() -> None:
            mouth = DualMouthAdapter(mode="moss_realtime")
            sess = DirectAudioSkydiveSession(mouth_adapter=mouth)
            frame = _make_20ms_pcm16()
            probs = {"idle": 0.02, "wait": 0.05, "yield_speak": 0.03, "backchannel": 0.85, "barge_in": 0.05}
            # A listener who murmurs must not silence a reply in progress.
            sess._begin_speaking()
            await sess.ingest_pcm_frame(frame, duplex_probs_override=probs)
            self.assertFalse(sess.mouth.mute_gate.muted)
            sess._is_speaking = False
            idle = {"idle": 0.85, "wait": 0.05, "yield_speak": 0.03, "backchannel": 0.02, "barge_in": 0.05}
            await sess.ingest_pcm_frame(frame, duplex_probs_override=idle)
            self.assertTrue(sess.mouth.mute_gate.muted)
            last_ev = sess.emitted_json_events[-1]
            self.assertEqual(last_ev["type"], "duplex_telemetry")
            self.assertTrue(last_ev["mute_gate"]["muted"])
            self.assertEqual(last_ev["mute_gate"]["gate_ms"], 24.0)
            await sess.close()

        asyncio.run(_run())


class TestStudioSprint2LoopbackHTTP(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        (self.root / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
        guardrails = GuardrailsEngine(self.root)
        adapter = HeliosAdapter(base_url="http://127.0.0.1:9")
        self.kernel = StudioKernel(
            workspace_root=self.root,
            adapter=adapter,
            guardrails=guardrails,
            state_dir=self.root / ".studio_state",
            studio_ui_dir=REPO_ROOT / "studio",
            auto_persist=False,
        )
        self.server = StudioHTTPServer(("127.0.0.1", 0), self.kernel)
        self.port = self.server.server_address[1]
        self.token = guardrails.human_token
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2.0)
        self.kernel.close()
        self._tmp.cleanup()

    def _api(
        self,
        method: str,
        path: str,
        body: dict | None = None,
        *,
        as_human: bool = True,
        actor: str | None = None,
    ) -> tuple[int, dict]:
        url = f"http://127.0.0.1:{self.port}{path}"
        headers = {"Host": f"127.0.0.1:{self.port}"}
        if as_human:
            headers["X-Studio-Human-Token"] = self.token
            headers["Origin"] = f"http://127.0.0.1:{self.port}"
        data = None
        if body is not None:
            payload = dict(body)
            if actor is not None:
                payload["actor"] = actor
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", errors="replace")
            try:
                return e.code, json.loads(raw)
            except Exception:
                return e.code, {"raw": raw}

    def _get_raw(self, path: str) -> tuple[int, str]:
        url = f"http://127.0.0.1:{self.port}{path}"
        req = urllib.request.Request(url, headers={"Host": f"127.0.0.1:{self.port}"}, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                return resp.status, resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8", errors="replace")

    def test_sidecars_http_config_and_run_endpoints(self) -> None:
        code, cfg0 = self._api("GET", "/api/studio/sidecars/config")
        self.assertEqual(code, 200)
        self.assertTrue(cfg0["ok"])
        self.assertEqual(cfg0["default_max_tokens"], 262_144)
        self.assertEqual(cfg0["default_lookback_turns"], 5)
        self.assertIsNone(cfg0["thinking_token_budget"])

        # Reject public internet URL and sub-64k max_tokens
        bad_url, _ = self._api(
            "POST",
            "/api/studio/sidecars/config",
            {"default_sidecar_url": "https://public.example.com/v1/chat/completions"},
        )
        self.assertEqual(bad_url, 400)
        bad_mt, _ = self._api("POST", "/api/studio/sidecars/config", {"default_max_tokens": 4096})
        self.assertEqual(bad_mt, 400)

        # Nobody has named a server: nothing is sent, and that is said
        turns = {"stage": "pre_turn", "turns": [{"role": "user", "content": "Status report"}]}
        sent: list[str] = []
        self.server.sidecar_orchestrator._transport_fn = lambda url, payload: sent.append(url) or {}
        code, run = self._api("POST", "/api/studio/sidecars/run", turns)
        self.assertEqual((code, run["skipped"], sent), (200, True, []))
        self.assertIn("No second model server is named", run["reason"])
        self.assertEqual(self._api("POST", "/api/studio/sidecars/config", {"default_sidecar_url": "http://127.0.0.1:9"})[0], 200)

        # Attach deterministic CPU transport and run pre_turn stage via HTTP
        self.server.sidecar_orchestrator._transport_fn = lambda url, payload: {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "state_context_injector": {
                                    "context_brief": "Bridge deck calm",
                                    "active_constraints": ["Append-only prefix"],
                                    "epistemic_notes": ["Lyra knows nav code"],
                                }
                            }
                        )
                    }
                }
            ]
        }
        code, run = self._api(
            "POST",
            "/api/studio/sidecars/run",
            {"stage": "pre_turn", "turns": [{"role": "user", "content": "Status report"}]},
        )
        self.assertEqual(code, 200)
        self.assertTrue(run["ok"])
        self.assertEqual(run["results"]["state_context_injector"]["context_brief"], "Bridge deck calm")

    def test_swipe_anchored_snapshots_commit_lock_rollback_and_prefix_invariance(self) -> None:
        core0 = self.kernel.sync_active_memory_core()
        prefix_sha_before = core0.compute_core_sha256()

        # 1. Commit swipe 0
        c1, r1 = self._api(
            "POST",
            "/api/studio/snapshots/commit",
            {
                "message_id": "msg_042",
                "swipe_index": 0,
                "state": {"location": "Observatory", "hp": 100},
                "field_locks": {"hp": True},
                "manual_overrides": {"weather": "clear"},
            },
        )
        self.assertEqual(c1, 200)
        self.assertTrue(r1["snapshot"]["committed"])
        self.assertEqual(r1["snapshot"]["prefix_sha256"], prefix_sha_before)
        self.assertEqual(r1["snapshot"]["effective_state"]["weather"], "clear")

        # 2. Automated sidecar draft tries to overwrite locked `hp` -> blocked!
        draft = self.server.state_snapshots.upsert_draft(
            "msg_042",
            0,
            {"hp": 1, "location": "Engine Room"},
            prefix_sha256=prefix_sha_before,
            source="sidecar",
        )
        self.assertIn("hp", draft["blocked_locked_fields"])
        self.assertEqual(draft["state"]["hp"], 100)
        self.assertEqual(draft["state"]["location"], "Engine Room")
        self.assertFalse(draft["committed"])

        # 3. Rollback restores last committed snapshot (`location == "Observatory"`)
        c_rb, r_rb = self._api(
            "POST",
            "/api/studio/snapshots/rollback",
            {"message_id": "msg_042", "swipe_index": 0},
        )
        self.assertEqual(c_rb, 200)
        self.assertTrue(r_rb["snapshot"]["committed"])
        self.assertEqual(r_rb["snapshot"]["state"]["location"], "Observatory")
        self.assertEqual(r_rb["snapshot"]["state"]["hp"], 100)

        # 4. Lock + manual override endpoint
        c_lk, r_lk = self._api(
            "POST",
            "/api/studio/snapshots/lock",
            {
                "message_id": "msg_042",
                "swipe_index": 0,
                "field_name": "location",
                "locked": True,
                "manual_overrides": {"location": "Bridge"},
            },
        )
        self.assertEqual(c_lk, 200)
        self.assertTrue(r_lk["snapshot"]["field_locks"]["location"])
        self.assertEqual(r_lk["snapshot"]["effective_state"]["location"], "Bridge")

        # Append-only prefix guarantee: immutable .kvcore/ SHA-256 NEVER mutated!
        prefix_sha_after = self.kernel.active_memory_core.compute_core_sha256()
        self.assertEqual(prefix_sha_before, prefix_sha_after)

        # 5. Unified GET /api/studio/snapshots routes swipe queries cleanly without being shadowed
        c_get1, r_get1 = self._api("GET", "/api/studio/snapshots?message_id=msg_042&swipe_index=0")
        self.assertEqual(c_get1, 200)
        self.assertTrue(r_get1["ok"])
        self.assertEqual(r_get1["snapshot"]["message_id"], "msg_042")
        self.assertEqual(r_get1["snapshot"]["effective_state"]["location"], "Bridge")

        # Alias swipe_id=0 works too
        c_get_alias, r_get_alias = self._api("GET", "/api/studio/snapshots?message_id=msg_042&swipe_id=0")
        self.assertEqual(c_get_alias, 200)
        self.assertEqual(r_get_alias["snapshot"]["key"], "msg_042#0")

        # List swipe snapshots by message_id
        c_list_mid, r_list_mid = self._api("GET", "/api/studio/snapshots?message_id=msg_042")
        self.assertEqual(c_list_mid, 200)
        self.assertTrue(any(s.get("key") == "msg_042#0" for s in r_list_mid["snapshots"]))

        # Bare GET /api/studio/snapshots preserves backward-compatible session snapshots list
        c_bare, r_bare = self._api("GET", "/api/studio/snapshots")
        self.assertEqual(c_bare, 200)
        self.assertTrue(r_bare["ok"])
        self.assertIsInstance(r_bare["snapshots"], list)

    def test_60s_wizard_compiler_deterministic_4_layer_sha256_and_clamping(self) -> None:
        answers = {
            "persona_name": "Ariadne Guide",
            "persona_description": "Calm orbital navigator and epistemic archivist.",
            "tone": "nonexistent_tone_should_clamp",
            "voice_pack": "invalid_voice",
            "default_max_tokens": 12000,  # tolerantly clamped up to 65536
            "voe_tau_deadzone": 0.60,
            "voe_tau_escalate": 0.20,  # tolerantly raised to >= deadzone
            "memory_rules": "Keep exact file paths.\nTrack cast knowledge strictly.",
            "characters": [
                {"name": "Lyra", "role": "Pilot", "epistemic_visibility": "party_only", "notes": "Knows docking code"},
                {"name": "Orin", "role": "Archivist", "epistemic_visibility": "private"},
            ],
            "lexicon": [{"term": "PlatoEar", "pronunciation": "Play-toh Ear", "notes": "Direct Neural Audio bridge"}],
        }

        with tempfile.TemporaryDirectory() as tmp:
            out_a = compile_kvcore_starter(answers, save_root=Path(tmp) / "a")
            out_b = compile_kvcore_starter(answers, save_root=Path(tmp) / "b")
            # Determinism: exact identical core_sha256 & layer_hashes!
            self.assertEqual(out_a["core_sha256"], out_b["core_sha256"])
            self.assertEqual(out_a["layer_hashes"], out_b["layer_hashes"])
            self.assertTrue(out_a["sha256_verified"])
            self.assertEqual(set(out_a["layers"].keys()), {"01_soul", "02_episodic", "03_lexicon", "04_procedural"})
            self.assertEqual(out_a["layers"]["01_soul"]["default_max_tokens"], HARD_FLOOR_CORE_MAX_TOKENS)
            self.assertEqual(out_a["layers"]["01_soul"]["tone"], "warm")
            self.assertEqual(out_a["layers"]["01_soul"]["voice_pack"], "hero")
            self.assertGreaterEqual(len(out_a["clamped_warnings"]), 4)

            # Verify on-disk bundle passes strict load_checkpoint SHA-256 verification
            reloaded = load_checkpoint(out_a["bundle_dir"])
            self.assertEqual(reloaded.compute_core_sha256(), out_a["core_sha256"])

        # Loopback HTTP POST /api/studio/wizard/compile_kvcore
        code, resp = self._api(
            "POST",
            "/api/studio/wizard/compile_kvcore",
            {"answers": answers, "apply_to_active": True, "save": True},
        )
        self.assertEqual(code, 200)
        self.assertTrue(resp["ok"])
        self.assertTrue(resp["sha256_verified"])
        self.assertEqual(self.kernel.active_memory_core.soul.name, "Ariadne Guide")

        # Fail-closed character epistemic_visibility: mistyped restricted strings NEVER coerce to 'public'
        for bad_vis in ("privte", "party-only", "bogus_vis"):
            bad_answers = dict(answers)
            bad_answers["characters"] = [
                {"name": "Orin", "role": "Archivist", "epistemic_visibility": bad_vis},
            ]
            with self.assertRaises(ValueError) as ctx_err:
                compile_kvcore_starter(bad_answers)
            self.assertIn("party_only", str(ctx_err.exception))
            self.assertIn("private", str(ctx_err.exception))

            c_bad, r_bad = self._api(
                "POST",
                "/api/studio/wizard/compile_kvcore",
                {"answers": bad_answers, "apply_to_active": False, "save": False},
            )
            self.assertEqual(c_bad, 400)
            self.assertFalse(r_bad["ok"])
            self.assertEqual(r_bad["code"], "INVALID_WIZARD_KVCORE")

    def test_chimera_lora_endpoint_safe_8_dial_scaling(self) -> None:
        c0, r0 = self._api("GET", "/api/studio/chimera/lora")
        self.assertEqual(c0, 200)
        self.assertTrue(r0["ok"])
        self.assertEqual(len(r0["axes"]), 8)
        self.assertTrue(r0["all_identity_bypass"])
        self.assertEqual(r0["max_abs_kl"], 0.0)
        self.assertEqual(r0["alpha_max_angry"], STEERSPEECH_ALPHA_MAX_ANGRY)

        # Angry 1.0 clamped to 0.75, calm 0.9 clamped to 0.0 exact bypass
        c1, r1 = self._api(
            "POST",
            "/api/studio/chimera/lora",
            {"steering_scales": {"calm": 0.9, "angry": 1.0, "warm": 0.45}},
        )
        self.assertEqual(c1, 200)
        self.assertTrue(r1["any_clamped"])
        self.assertFalse(r1["all_identity_bypass"])
        self.assertEqual(r1["effective_scales"][STEERSPEECH_DIAL_AXES.index("calm")], 0.0)
        self.assertEqual(r1["effective_scales"][STEERSPEECH_DIAL_AXES.index("angry")], 0.75)
        self.assertAlmostEqual(r1["effective_scales"][STEERSPEECH_DIAL_AXES.index("warm")], 0.45, places=4)

        # Reset restores exact alpha=0.0 identity bypass (max_abs_kl == 0.0)
        c2, r2 = self._api("POST", "/api/studio/chimera/lora", {"reset": True})
        self.assertEqual(c2, 200)
        self.assertTrue(r2["all_identity_bypass"])
        self.assertEqual(r2["max_abs_kl"], 0.0)

        # Invalid vector rejected fail-closed (400)
        c_bad, _ = self._api("POST", "/api/studio/chimera/lora", {"steering_scales": [0.1, 0.2]})
        self.assertEqual(c_bad, 400)

    def test_watchdog_status_sleep_consolidate_invokes_decay_salience_and_spatial_lens(self) -> None:
        # 1. GET /api/studio/watchdog/status
        cw, rw = self._api("GET", "/api/studio/watchdog/status")
        self.assertEqual(cw, 200)
        self.assertTrue(rw["ok"])
        self.assertIn(rw["defcon"], ("GREEN", "YELLOW", "RED"))
        self.assertIn("metrics", rw)
        self.assertIn("alerts", rw)

        # 2. POST /api/studio/memory/sleep_consolidate MUST actually invoke hippocampal_index.decay_salience()
        hippo = self.kernel.hippocampal_index
        hippo.register_brick(
            brick_id="brick:alpha",
            file_paths=["app.py"],
            body_text="def alpha_fn(): return 1\n",
            salience=2.0,
        )
        hippo.register_brick(
            brick_id="brick:beta",
            file_paths=["beta.py"],
            body_text="def beta_fn(): return 2\n",
            salience=1.5,
        )
        spy_calls: list[tuple[float, object]] = []
        orig_decay = hippo.decay_salience

        def _wrapped_decay(factor: float = 0.95, *, brick_ids=None) -> int:
            spy_calls.append((factor, brick_ids))
            return orig_decay(factor=factor, brick_ids=brick_ids)

        hippo.decay_salience = _wrapped_decay  # type: ignore[method-assign]
        try:
            cs, rs = self._api(
                "POST",
                "/api/studio/memory/sleep_consolidate",
                {"decay_factor": 0.80, "distill_to_soul": False},
            )
        finally:
            hippo.decay_salience = orig_decay  # type: ignore[method-assign]

        self.assertEqual(cs, 200)
        self.assertTrue(rs["ok"])
        self.assertEqual(len(spy_calls), 1, "sleep_consolidate MUST call hippocampal_index.decay_salience()")
        self.assertAlmostEqual(spy_calls[0][0], 0.80, places=4)
        self.assertGreaterEqual(rs["decayed_bricks"], 2)
        self.assertLess(rs["mean_salience_after"], rs["mean_salience_before"])
        self.assertEqual(len(rs["core_sha256"]), 64)

        # 3. Lazy 3D Bus (`/tools/spatial_lens/index.html`) serves 200 & rejects traversal
        c_lens, html_lens = self._get_raw("/tools/spatial_lens/index.html")
        self.assertEqual(c_lens, 200)
        self.assertIn("<html", html_lens.lower())
        c_trav, _ = self._get_raw("/tools/spatial_lens/../../etc/passwd")
        self.assertIn(c_trav, (400, 403, 404))

        # 4. Zero-GPU /health, /api/health, /api/gpu_vram_map, and /favicon.ico return 200/204 (zero 404s)
        st_h, body_h = self._api("GET", "/health", as_human=False)
        self.assertEqual(st_h, 200)
        self.assertTrue(body_h["ok"])

        st_ah, body_ah = self._api("GET", "/api/health", as_human=False)
        self.assertEqual(st_ah, 200)
        self.assertTrue(body_ah["ok"])
        self.assertTrue(body_ah["zero_gpu_mode"])

        st_vm, body_vm = self._api("GET", "/api/gpu_vram_map", as_human=False)
        self.assertEqual(st_vm, 200)
        self.assertIsInstance(body_vm, dict)

        st_fav, _ = self._get_raw("/favicon.ico")
        self.assertEqual(st_fav, 204)


class TestStudioUXHygieneAndHardRule8(unittest.TestCase):
    def test_chat_first_dom_hooks_node_helpers_hard_rule_8_and_zero_banned_terms(self) -> None:
        index_html = (REPO_ROOT / "studio" / "index.html").read_text(encoding="utf-8")
        chat_ux_js = (REPO_ROOT / "studio" / "chimera_chat_ux.js").read_text(encoding="utf-8")

        # Verify all Sprint 2 Chat-First DOM hooks exist
        for hook in (
            'id="lcars-watchdog-pill"',
            'id="btn-toggle-brain-telemetry"',
            'id="btn-open-spatial-lens"',
            'id="rail-tab-kvcore"',
            'id="rail-panel-kvcore"',
            'id="btn-open-kvcore-wizard"',
            'id="btn-sleep-consolidate"',
            'id="kvcore-wizard-overlay"',
            'id="spatial-lens-overlay"',
            'id="spatial-lens-iframe"',
            'data-src="/tools/spatial_lens/index.html"',
            'id="chimera-audio-fallback-banner"',
        ):
            self.assertIn(hook, index_html, f"Missing Sprint 2 DOM hook {hook}")

        # Verify lazy 0%-idle-GPU iframe has NO eager src attribute
        iframe_tag_match = re.search(r"<iframe[^>]*id=\"spatial-lens-iframe\"[^>]*>", index_html)
        self.assertIsNotNone(iframe_tag_match)
        self.assertNotIn(" src=", iframe_tag_match.group(0))

        # Hard Rule #8 static AST audit across all Sprint 2 Python modules
        py_files = [
            REPO_ROOT / "kvlink" / "studio" / "sidecar_pipeline.py",
            REPO_ROOT / "kvlink" / "studio" / "state_snapshots.py",
            REPO_ROOT / "kvlink" / "studio" / "server.py",
            REPO_ROOT / "kvlink" / "chimera" / "flare_audio_bridge.py",
            REPO_ROOT / "kvlink" / "chimera" / "direct_audio_ws_server.py",
            REPO_ROOT / "kvlink" / "chimera" / "chimerad.py",
        ]
        ast_audit = audit_direct_audio_hard_rule_8(py_files)
        self.assertTrue(ast_audit["ast_audit_pass"], f"Hard Rule #8 AST audit failed: {ast_audit}")

        # Zero-banned-terms hygiene check across ALL modified/added studio/ & kvlink/ files
        banned_patterns = [
            ("zero" + "-asr", re.compile(r"zero-asr", re.IGNORECASE)),
            ("zero" + "-32b", re.compile(r"zero-32b", re.IGNORECASE)),
            ("0 gb " + "text encoder", re.compile(r"0\s*gb\s+text\s+encoder", re.IGNORECASE)),
            ("de" + "af", re.compile(r"\bdeaf\b", re.IGNORECASE)),
            ("ban" + "tam", re.compile(r"bantam", re.IGNORECASE)),
        ]
        all_checked_files = py_files + [
            REPO_ROOT / "studio" / "index.html",
            REPO_ROOT / "studio" / "chimera_chat_ux.js",
            REPO_ROOT / "studio" / "shell.js",
            REPO_ROOT / "studio" / "styles.css",
        ]
        for fpath in all_checked_files:
            txt = fpath.read_text(encoding="utf-8")
            for label, pat in banned_patterns:
                self.assertIsNone(
                    pat.search(txt),
                    f"Banned term {label!r} found in {fpath.relative_to(REPO_ROOT)}",
                )

        # Node pure-helper & XSS verification for studio/chimera_chat_ux.js
        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin, "node is required for JS verification")
        ux_url = (REPO_ROOT / "studio" / "chimera_chat_ux.js").resolve().as_uri()
        js_code = f"""
        import {{
          renderWatchdogPillState,
          buildSpatialLensFrameState,
          parseCastLinesForWizard,
          renderSleepConsolidationHtml,
          renderKvCoreSidebarHtml,
          renderAudioFallbackBannerHtml,
        }} from {json.dumps(ux_url)};

        const wd = renderWatchdogPillState({{ defcon: "YELLOW", alerts: [{{ code: "ram", message: "Low RAM" }}], metrics: {{ mem_available_gib: 16.5 }} }});
        if (wd.defcon !== "YELLOW" || wd.cssClass !== "lcars-defcon-yellow" || !wd.label.includes("16.5G")) {{
          throw new Error("Watchdog pill failed: " + JSON.stringify(wd));
        }}

        const closedLens = buildSpatialLensFrameState(false);
        const openLens = buildSpatialLensFrameState(true);
        if (closedLens.idleGpuPct !== 0 || closedLens.src !== "about:blank" || openLens.src !== "/tools/spatial_lens/index.html") {{
          throw new Error("Spatial lens state failed");
        }}

        const cast = parseCastLinesForWizard("Lyra | Pilot | party_only\\nOrin | Archivist | private");
        if (cast.length !== 2 || cast[0].epistemic_visibility !== "party_only") {{
          throw new Error("Cast parser failed");
        }}

        const sb = renderKvCoreSidebarHtml({{
          core_sha256: "deadbeef12345678",
          layers: {{
            "01_soul": {{ name: "Soul <script>bad()</script>", voice_pack: "sage", default_max_tokens: 262144, principles: ["Stay true"] }},
            "02_episodic": {{ facts: [{{ key: "k1", value: "<b>v1</b>" }}], tombstone_count: 1 }},
            "03_lexicon": {{ count: 2 }},
            "04_procedural": {{ count: 1 }},
          }},
        }}, {{ decayed_bricks: 3, decay_factor: 0.9, mean_salience_before: 1.5, mean_salience_after: 1.35, core_sha256: "deadbeef12345678" }});
        if (sb.includes("<script>") || sb.includes("<b>v1</b>") || !sb.includes("SHY Sleep OK")) {{
          throw new Error("Sidebar XSS or sleep rendering failed");
        }}

        const fb = renderAudioFallbackBannerHtml({{ mode: "loopback", flare_audio_embeds: {{ active: false }} }});
        if (!fb.includes("Audio-Free HTTP Chat Active") || !fb.includes("Text/Tools Mode (attach GPU organs anytime)")) {{
          throw new Error("Audio-free fallback banner or Text/Tools Mode pill missing");
        }}
        console.log("SPRINT2_CHIMERA_CHAT_UX_NODE_OK");
        """
        proc = subprocess.run([node_bin, "--input-type=module", "-e", js_code], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("SPRINT2_CHIMERA_CHAT_UX_NODE_OK", proc.stdout)
        self.assertIn("renderWatchdogPillState", chat_ux_js)

    def test_modal_focus_trap_supports_single_arg_installer(self) -> None:
        shell_js = (REPO_ROOT / "studio" / "shell.js").read_text(encoding="utf-8")
        # Dual-signature trapModalFocus supports 1-arg installer used by Chimera modals
        self.assertIn("if (!ev)", shell_js)
        self.assertIn('removeEventListener("keydown", onKeyDown)', shell_js)

    def test_openai_fallback_real_usage_stream_options_fallback_and_model_override(self) -> None:
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from kvlink.studio.adapters import OpenAIFallbackAdapter

        seen_payloads: list[dict] = []
        reject_stream_opts_once = {"reject": False}

        class _UsageHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:  # noqa: A002
                pass

            def do_GET(self) -> None:
                if self.path == "/v1/models":
                    body = json.dumps({"data": [{"id": "default-model", "max_model_len": 32768}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(n).decode("utf-8"))
                seen_payloads.append(payload)
                if reject_stream_opts_once["reject"] and "stream_options" in payload:
                    err = json.dumps({"error": {"message": "Extra inputs are not permitted: stream_options"}}).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return
                chunks = [
                    'data: {"choices":[{"delta":{"content":"Hi "}}]}\n\n',
                    'data: {"choices":[{"delta":{"content":"there"},"finish_reason":"stop"}]}\n\n',
                    'data: {"choices":[],"usage":{"prompt_tokens":123,"completion_tokens":45}}\n\n',
                    "data: [DONE]\n\n",
                ]
                raw = "".join(chunks).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        srv = HTTPServer(("127.0.0.1", 0), _UsageHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{srv.server_port}"
            adapter = OpenAIFallbackAdapter(base_url=url, default_model="default-model")
            evs = list(adapter.stream_completion("custom-override-model", [{"role": "user", "content": "ping"}]))
            done = [e for e in evs if e.get("type") == "done"][-1]
            self.assertEqual(seen_payloads[-1]["model"], "custom-override-model")
            self.assertEqual(seen_payloads[-1].get("stream_options"), {"include_usage": True})
            # Must use real usage tokens (123 / 45), NOT SSE chunk count (2)!
            self.assertEqual(done["prompt_tokens"], 123)
            self.assertEqual(done["completion_tokens"], 45)
            self.assertEqual(done["model"], "custom-override-model")

            # Graceful retry if server rejects stream_options with HTTP 400
            seen_payloads.clear()
            reject_stream_opts_once["reject"] = True
            evs2 = list(adapter.stream_completion("custom-2", [{"role": "user", "content": "ping"}]))
            done2 = [e for e in evs2 if e.get("type") == "done"][-1]
            self.assertEqual(len(seen_payloads), 2)
            self.assertIn("stream_options", seen_payloads[0])
            self.assertNotIn("stream_options", seen_payloads[1])
            self.assertEqual(done2["completion_tokens"], 45)
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2.0)

    def test_cli_chat_print_mode_skips_boot_canary_by_default(self) -> None:
        from unittest import mock
        from kvlink.os_core import cli as os_cli
        from kvlink.os_core.backend_discovery import DiscoveredBackend

        fake_disc = DiscoveredBackend(
            url="http://127.0.0.1:8010",
            kind="openai",
            tier="text_api",
            reachable=True,
            default_model="test-model",
            max_model_len=65536,
        )
        with (
            mock.patch.object(os_cli, "discover_backend", return_value=fake_disc),
            mock.patch.object(os_cli, "run_boot_canary") as mock_canary,
            mock.patch.object(os_cli, "_main_legacy", return_value=0) as mock_legacy,
        ):
            rc = os_cli.run_chat_launcher(["--backend", "http://127.0.0.1:8010", "-p", "hello"])
            self.assertEqual(rc, 0)
            mock_canary.assert_not_called()
            mock_legacy.assert_called_once()

            # Explicit --canary opts back in on -p
            mock_canary.return_value = mock.Mock(ok=True, to_dict=lambda: {"ok": True, "badge": "[CANARY PASS]"})
            rc2 = os_cli.run_chat_launcher(["--backend", "http://127.0.0.1:8010", "--canary", "-p", "hello"])
            self.assertEqual(rc2, 0)
            mock_canary.assert_called_once()

    def test_sdk_max_tokens_262144_model_passthrough_slot_ribbon_dynamic_ctx_and_chimera_standby(self) -> None:
        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin)
        sdk_src = (REPO_ROOT / "studio" / "studio-sdk.js").read_text(encoding="utf-8")
        self.assertIn("Number(opts.maxTokens || 262144)", sdk_src)
        self.assertIn("payload.model = reqModel", sdk_src)

        ribbon_url = (REPO_ROOT / "studio" / "viz_slot_ribbon.js").resolve().as_uri()
        chi_url = (REPO_ROOT / "studio" / "chimera_voice_ui.js").resolve().as_uri()
        js_code = f"""
        import {{ resolveContextWindowTokens, formatContextWindowLabel }} from {json.dumps(ribbon_url)};
        import {{ renderChimeraStatePillHtml, renderSteerSpeechDialsHtml }} from {json.dumps(chi_url)};

        // Dynamic n_ctx formatting with 196k fallback only when unknown
        if (formatContextWindowLabel(resolveContextWindowTokens({{ adapter: {{ max_model_len: 32768 }} }})) !== "32k") {{
          throw new Error("Expected 32k for max_model_len=32768");
        }}
        if (formatContextWindowLabel(resolveContextWindowTokens({{ adapter: {{ max_model_len: 262144 }} }})) !== "256k") {{
          throw new Error("Expected 256k for max_model_len=262144");
        }}
        if (formatContextWindowLabel(resolveContextWindowTokens({{ adapter: {{}} }})) !== "196k") {{
          throw new Error("Expected 196k fallback when n_ctx unknown");
        }}

        // Chimera default pill is STANDBY · MIC OFF when mic is off
        const standby = renderChimeraStatePillHtml({{ state: "LISTENING" }}, {{ micActive: false }});
        if (!standby.includes("STANDBY · MIC OFF") || standby.includes(">LISTENING<")) {{
          throw new Error("Expected STANDBY · MIC OFF when micActive=false: " + standby);
        }}
        const liveMic = renderChimeraStatePillHtml({{ state: "LISTENING" }}, {{ micActive: true }});
        if (!liveMic.includes(">LISTENING<")) {{
          throw new Error("Expected LISTENING when micActive=true: " + liveMic);
        }}

        // Angry slider has max="0.75" directly on the range input
        const dials = renderSteerSpeechDialsHtml([0, 0.5, 0, 0, 0, 0, 0, 0]);
        if (!dials.includes('id="range-chimera-steer-angry"') || !dials.includes('max="0.75"')) {{
          throw new Error("Angry slider max=0.75 missing: " + dials);
        }}
        console.log("PORTABLE_CONTRACT_AND_UX_NODE_OK");
        """
        proc = subprocess.run([node_bin, "--input-type=module", "-e", js_code], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("PORTABLE_CONTRACT_AND_UX_NODE_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()

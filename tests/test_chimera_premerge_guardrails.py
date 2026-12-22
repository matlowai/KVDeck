#!/usr/bin/env python3
"""Pre-Merge Guardrail Unit Tests for `feat/chimera-live-studio` (Tables 184, 191, 193).

100% CPU-only (`CUDA_VISIBLE_DEVICES=""`). Verifies:
  1. Table 191 Fail-Closed Invalid-Brick Unmount Rule:
     - Corrupt `.kvb3` schema / CRC32C / BLAKE2b tamper -> unmounts cleanly (`seq_len == 0`).
     - Wrong-key or missing-key `Keyed-2R` brick -> unmounts cleanly (`seq_len == 0`).
     - Zero-filled QSA `.kvb3` or decoded payload -> rejected fail-closed (`seq_len == 0`).
     - Decode exception -> unmounts cleanly (`seq_len == 0`).
     - Staged KV handles AND 30-layer GDN handles are ALWAYS cleared on failure;
       `zero_fill_qsa_fallback` is ALWAYS `False`; active invalid mount count is ALWAYS `0`.
     - End-to-end `StudioKernel.mount_pinned_library`, Studio HTTP `409` fail-closed route,
       and `DirectAudioSkydiveSession` WS `mount_kvb_brick` co-activation safety.
  2. Duplex-JEPA v5 (`20 ms / 50 Hz`, `63.8 ms` barge-in, `387 KB`,
     `MATLOWAI/chimera-duplex-jepa-80ms-reflex`) clean defaults across WS server,
     `ChimeraDaemon`, launcher, Studio REST/WS, and UI — while staying dynamically driven
     by each organ's `config.json` `tick_ms`.
  3. Table 193 Optional Strictly Detached `SAD x Novelty` Music-Proof Input Gate:
     - Crushes steady background music intros to `3.40-3.51 Hz` (`music_ducked=True`).
     - Preserves full speech-span density (`>= 6.0 Hz`) on syllabic speech.
     - Bit-for-bit prosody token invariance (`detached=True`, `prosody_head_touched=False`).
     - Clean toggle via config, REST, WS, and Studio UI telemetry (`effective_hz`, `sad_speech_prob`).
  4. Locked positive nomenclature firewall (`PlatoEar`, `Direct Neural Audio`, `PlatoKey`,
     `PlatoKey-VL`, `audio-free`) with zero banned terms.
"""
from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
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
    DEFAULT_DETACHED_SAD_GATE_ENABLED,
    DEFAULT_DUPLEX_JEPA_VERSION,
    DUPLEX_JEPA_V5_BARGE_IN_MS,
    DUPLEX_JEPA_V5_REPO_ID,
    DUPLEX_JEPA_V5_SIZE_KB,
    DUPLEX_JEPA_V5_TICK_HZ,
    DUPLEX_JEPA_V5_TICK_MS,
    TABLE191_POLICY_ID,
    ChimeraDaemon,
    ChimeraStudioLaunchConfig,
    DetachedSadNoveltyGate,
    DirectAudioSkydiveSession,
    DuplexJepaReflexHook,
    FailClosedBrickMountGuard,
    FrameTickAccumulator,
    PluggableEarBridge,
    compute_keyed_2r_mac,
    is_zero_filled_qsa_payload,
    run_chimera_studio_dry_run,
    verify_keyed_2r_key,
)
from kvlink.kvb_format import (
    Kvb3SectionSpec,
    KvbSectionKind,
    read_kvb3,
    write_kvb3,
)
from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.brick_mount_guard import (
    REASON_CORRUPT_SCHEMA,
    REASON_DECODE_FAILED,
    REASON_KEYED_2R_KEY_MISMATCH,
    REASON_KEYED_2R_MISSING_KEY,
    REASON_MISSING_ARTIFACT,
    REASON_ZERO_FILLED_QSA_FORBIDDEN,
)
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.primers import get_canonical_primer
from kvlink.studio.server import StudioHTTPServer


def _build_valid_kvb3(
    dst: Path,
    *,
    n_tokens: int = 4096,
    zero_fill_qsa: bool = False,
) -> dict:
    """Create a valid (or deliberately zero-filled QSA) KVB3 brick on disk."""
    n_bytes = 256
    k_payload = bytes(n_bytes) if zero_fill_qsa else bytes(((i * 37 + 13) & 0xFF) or 1 for i in range(n_bytes))
    v_payload = bytes(n_bytes) if zero_fill_qsa else bytes(((i * 53 + 29) & 0xFF) or 1 for i in range(n_bytes))
    sections = [
        Kvb3SectionSpec(
            kind=int(KvbSectionKind.ATTN_K),
            layer=0,
            dtype=1,
            row_bytes=64,
            row_tokens=1024,
            rows=4,
            payload=k_payload,
        ),
        Kvb3SectionSpec(
            kind=int(KvbSectionKind.ATTN_V),
            layer=0,
            dtype=1,
            row_bytes=64,
            row_tokens=1024,
            rows=4,
            payload=v_payload,
        ),
    ]
    return write_kvb3(
        dst,
        sections,
        n_tokens=n_tokens,
        encoding_id=1,
        model_arch_id=b"\x11" * 16,
        primer_hash=get_canonical_primer("canon:code_py:v1").primer_hash,
        params_hash=b"\x33" * 16,
    )


def _synth_steady_music_intro(duration_s: float = 2.0, sr: int = 16_000) -> bytes:
    """Generate a steady harmonic background-music chord bed (continuous energy, low speech modulation)."""
    n = int(round(duration_s * sr))
    out = bytearray(n * 2)
    two_pi = 2.0 * math.pi
    for i in range(n):
        t = i / float(sr)
        sig = 0.30 * (
            0.40 * math.sin(two_pi * 220.0 * t)
            + 0.30 * math.sin(two_pi * 277.18 * t)
            + 0.20 * math.sin(two_pi * 329.63 * t)
            + 0.10 * math.sin(two_pi * 440.0 * t)
        )
        val = max(-32767, min(32767, int(round(sig * 32767.0))))
        struct.pack_into("<h", out, i * 2, val)
    return bytes(out)


def _synth_syllabic_speech(duration_s: float = 2.0, sr: int = 16_000) -> bytes:
    """Generate syllable-modulated speech-like bursts with consonant/vowel transitions & pauses."""
    n = int(round(duration_s * sr))
    out = bytearray(n * 2)
    two_pi = 2.0 * math.pi
    for i in range(n):
        t = i / float(sr)
        # 4.5 Hz syllabic rhythm with inter-syllabic dips + alternating voiced/fricative bursts
        cyc = (t * 4.5) % 1.0
        if cyc < 0.22:
            env = 0.01  # inter-syllabic pause
            sig = 0.0
        elif cyc < 0.36:
            env = 0.32  # brief high-ZCR consonant onset
            sig = math.sin(two_pi * 2900.0 * t) * math.cos(two_pi * 1730.0 * t)
        else:
            env = 0.42 * math.sin(math.pi * ((cyc - 0.36) / 0.64))
            sig = 0.60 * math.sin(two_pi * 175.0 * t) + 0.40 * math.sin(two_pi * 350.0 * t)
        val = max(-32767, min(32767, int(round(env * sig * 32767.0))))
        struct.pack_into("<h", out, i * 2, val)
    return bytes(out)


class TestTable191FailClosedInvalidBrickUnmount(unittest.TestCase):
    def test_corrupt_wrong_key_zero_filled_and_decode_failures_always_unmount_seq_len_zero(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kvdeck_t191_") as td:
            root = Path(td)
            valid_kvb3 = root / "valid_4k.kvb3"
            _build_valid_kvb3(valid_kvb3, n_tokens=4096, zero_fill_qsa=False)
            parsed_valid = read_kvb3(valid_kvb3, verify_sections=True)
            payload_hash_hex = parsed_valid.superblock.payload_hash.hex()
            first_sec_off = parsed_valid.sections[0].offset

            zero_kvb3 = root / "zero_qsa_4k.kvb3"
            _build_valid_kvb3(zero_kvb3, n_tokens=4096, zero_fill_qsa=True)

            corrupt_kvb3 = root / "corrupt_4k.kvb3"
            corrupt_kvb3.write_bytes(b"NOT_A_VALID_KVB3_BRICK" * 200)

            tampered_kvb3 = root / "tampered_4k.kvb3"
            raw_bytes = bytearray(valid_kvb3.read_bytes())
            raw_bytes[first_sec_off + 16] ^= 0xFF  # Flip payload bit inside section 0 to trip CRC32C / BLAKE2b
            tampered_kvb3.write_bytes(bytes(raw_bytes))

            guard = FailClosedBrickMountGuard()
            evicted: list[str] = []

            good_key = "keyed2r-secret-alpha-2026"
            bad_key = "keyed2r-wrong-key-9999"
            good_mac = compute_keyed_2r_mac(payload_hash_hex, good_key, brick_id="brick_4k")
            ok_check, _ = verify_keyed_2r_key(payload_hash_hex, expected_mac=good_mac, provided_key=good_key, brick_id="brick_4k")
            self.assertTrue(ok_check)

            # 1. Valid Keyed-2R brick mounts cleanly with seq_len == 4096
            res_ok = guard.verify_and_mount(
                "brick_4k",
                kvb_path=valid_kvb3,
                keyed_2r_expected_mac=good_mac,
                keyed_2r_key=good_key,
                require_keyed_2r=True,
                staged_kv_handle={"pages": 64},
                staged_gdn_handle={"layers": 30},
            )
            self.assertTrue(res_ok.ok)
            self.assertEqual(res_ok.seq_len, 4096)
            self.assertFalse(res_ok.unmounted)
            self.assertFalse(res_ok.zero_fill_qsa_fallback)
            self.assertTrue(res_ok.keyed_2r_verified)
            self.assertEqual(guard.total_mounted_seq_len, 4096)

            # 2. Wrong Keyed-2R key -> MUST unmount previously mounted brick cleanly (seq_len == 0)!
            res_wrong = guard.verify_and_mount(
                "brick_4k",
                kvb_path=valid_kvb3,
                keyed_2r_expected_mac=good_mac,
                keyed_2r_key=bad_key,
                require_keyed_2r=True,
                staged_kv_handle={"pages": 64},
                staged_gdn_handle={"layers": 30},
                evict_fn=evicted.append,
            )
            self.assertFalse(res_wrong.ok)
            self.assertTrue(res_wrong.unmounted)
            self.assertEqual(res_wrong.seq_len, 0)
            self.assertFalse(res_wrong.zero_fill_qsa_fallback)
            self.assertTrue(res_wrong.staged_kv_handle_cleared)
            self.assertTrue(res_wrong.staged_gdn_handle_cleared)
            self.assertEqual(res_wrong.reason_code, REASON_KEYED_2R_KEY_MISMATCH)
            self.assertEqual(guard.active_brick_ids, ())
            self.assertEqual(guard.total_mounted_seq_len, 0)
            self.assertFalse(guard.has_staged_handles("brick_4k"))
            self.assertIn("brick_4k", evicted)

            # 3. Missing Keyed-2R key -> fails closed with seq_len == 0
            res_missing_key = guard.verify_and_mount(
                "brick_missing_key",
                kvb_path=valid_kvb3,
                keyed_2r_expected_mac=good_mac,
                keyed_2r_key=None,
                require_keyed_2r=True,
                staged_kv_handle={"pages": 64},
                staged_gdn_handle={"layers": 30},
            )
            self.assertFalse(res_missing_key.ok)
            self.assertTrue(res_missing_key.unmounted)
            self.assertEqual(res_missing_key.seq_len, 0)
            self.assertEqual(res_missing_key.reason_code, REASON_KEYED_2R_MISSING_KEY)
            self.assertFalse(guard.has_staged_handles("brick_missing_key"))

            # 4. Corrupt schema & tampered CRC32C payload -> fail closed with seq_len == 0
            for label, path in (("corrupt_b", corrupt_kvb3), ("tampered_b", tampered_kvb3)):
                r = guard.verify_and_mount(
                    label,
                    kvb_path=path,
                    staged_kv_handle={"pages": 64},
                    staged_gdn_handle={"layers": 30},
                )
                self.assertFalse(r.ok)
                self.assertTrue(r.unmounted)
                self.assertEqual(r.seq_len, 0)
                self.assertFalse(r.zero_fill_qsa_fallback)
                self.assertEqual(r.reason_code, REASON_CORRUPT_SCHEMA)
                self.assertFalse(guard.has_staged_handles(label))

            # 5. Missing file -> fails closed with seq_len == 0
            res_missing = guard.verify_and_mount("missing_b", kvb_path=root / "does_not_exist.kvb3")
            self.assertFalse(res_missing.ok)
            self.assertTrue(res_missing.unmounted)
            self.assertEqual(res_missing.seq_len, 0)
            self.assertEqual(res_missing.reason_code, REASON_MISSING_ARTIFACT)

            # 6. Zero-filled QSA .kvb3 AND zero-filled in-memory payload -> FORBIDDEN (no attention sink!)
            self.assertTrue(is_zero_filled_qsa_payload(bytes(128)))
            self.assertFalse(is_zero_filled_qsa_payload(b"\x00\x01\x00"))
            res_zero_file = guard.verify_and_mount("zero_file_b", kvb_path=zero_kvb3)
            self.assertFalse(res_zero_file.ok)
            self.assertTrue(res_zero_file.unmounted)
            self.assertEqual(res_zero_file.seq_len, 0)
            self.assertFalse(res_zero_file.zero_fill_qsa_fallback)
            self.assertEqual(res_zero_file.reason_code, REASON_ZERO_FILLED_QSA_FORBIDDEN)

            res_zero_mem = guard.verify_and_mount("zero_mem_b", qsa_payload=bytes(4096), seq_len=4096)
            self.assertFalse(res_zero_mem.ok)
            self.assertTrue(res_zero_mem.unmounted)
            self.assertEqual(res_zero_mem.seq_len, 0)
            self.assertEqual(res_zero_mem.reason_code, REASON_ZERO_FILLED_QSA_FORBIDDEN)

            # 7. Decode exception OR decode returning zero-filled QSA -> unmounts cleanly (seq_len == 0)
            def _boom(_ctx: dict) -> dict:
                raise RuntimeError("Keyed-2R inverse Hadamard failed")

            res_dec_err = guard.verify_and_mount(
                "decode_err_b",
                kvb_path=valid_kvb3,
                decode_fn=_boom,
                staged_kv_handle={"pages": 64},
                staged_gdn_handle={"layers": 30},
            )
            self.assertFalse(res_dec_err.ok)
            self.assertTrue(res_dec_err.unmounted)
            self.assertEqual(res_dec_err.seq_len, 0)
            self.assertEqual(res_dec_err.reason_code, REASON_DECODE_FAILED)
            self.assertFalse(guard.has_staged_handles("decode_err_b"))

            res_dec_zero = guard.verify_and_mount(
                "decode_zero_b",
                kvb_path=valid_kvb3,
                decode_fn=lambda _ctx: {"ok": True, "qsa_k": bytes(64), "qsa_v": bytes(64)},
            )
            self.assertFalse(res_dec_zero.ok)
            self.assertTrue(res_dec_zero.unmounted)
            self.assertEqual(res_dec_zero.seq_len, 0)
            self.assertEqual(res_dec_zero.reason_code, REASON_ZERO_FILLED_QSA_FORBIDDEN)

            # Final invariant: zero active invalid mounts & total_mounted_seq_len == 0!
            st = guard.status()
            self.assertEqual(st["policy"], TABLE191_POLICY_ID)
            self.assertFalse(st["zero_fill_qsa_allowed"])
            self.assertEqual(st["active_brick_count"], 0)
            self.assertEqual(st["total_mounted_seq_len"], 0)
            self.assertEqual(st["staged_kv_handles_count"], 0)
            self.assertEqual(st["staged_gdn_handles_count"], 0)

    def test_studio_kernel_and_http_pinned_library_fail_closed_unmount_on_wrong_key_and_tamper(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kvdeck_studio_t191_") as td:
            root = Path(td)
            ws = root / "ws"
            ws.mkdir()
            (ws / "mod.py").write_text("def compute(): return 42\n", encoding="utf-8")

            good_kvb3 = root / "pack_4k.kvb3"
            _build_valid_kvb3(good_kvb3, n_tokens=4096, zero_fill_qsa=False)

            evicted_ids: list[str] = []

            class _MockAdapter(OpenAIFallbackAdapter):
                def register_kvb3(self, brick_id, kvb3_path, *, primer_hash_hex="", state_stripped=True):
                    return {"ok": True, "status": 200, "supported": True, "state_stripped": state_stripped, "snapshot_slots": 0}

                def evict_brick(self, brick_id, *, exact=False):
                    evicted_ids.append(brick_id)
                    return {"ok": True, "evicted": brick_id}

            guardrails = GuardrailsEngine(ws)
            kernel = StudioKernel(
                workspace_root=ws,
                adapter=_MockAdapter(),
                guardrails=guardrails,
                state_dir=root / "state",
                studio_ui_dir=REPO_ROOT / "studio",
                auto_persist=False,
            )
            server = StudioHTTPServer(("127.0.0.1", 0), kernel)
            port = server.server_address[1]
            token = guardrails.human_token
            th = threading.Thread(target=server.serve_forever, daemon=True)
            th.start()
            try:
                def _api(method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
                    url = f"http://127.0.0.1:{port}{path}"
                    hdrs = {"Host": f"127.0.0.1:{port}", "X-Studio-Human-Token": token, "Origin": f"http://127.0.0.1:{port}"}
                    raw = None
                    if body is not None:
                        raw = json.dumps(body).encode("utf-8")
                        hdrs["Content-Type"] = "application/json"
                    req = urllib.request.Request(url, data=raw, headers=hdrs, method=method)
                    try:
                        with urllib.request.urlopen(req, timeout=5.0) as resp:
                            return resp.status, json.loads(resp.read().decode("utf-8"))
                    except urllib.error.HTTPError as exc:
                        return exc.code, json.loads(exc.read().decode("utf-8"))

                # Pin valid Keyed-2R KVB3 pack
                st_pin, pin_data = _api(
                    "POST",
                    "/api/studio/kv/pinned_libraries",
                    {
                        "name": "Keyed2R Pack",
                        "paths": ["mod.py"],
                        "kvb3_path": str(good_kvb3),
                        "keyed_2r_key": "correct-key-191",
                        "confirm_one_time_write": True,
                    },
                )
                self.assertEqual(st_pin, 200)
                pid = pin_data["library"]["id"]

                # Mount with correct Keyed-2R key succeeds (200)
                st_ok, ok_mt = _api("POST", f"/api/studio/kv/pinned_libraries/{pid}/mount", {"keyed_2r_key": "correct-key-191"})
                self.assertEqual(st_ok, 200)
                self.assertTrue(ok_mt["ok"])
                self.assertEqual(ok_mt["mount_mode"], "kvb3_odirect_stripped")
                self.assertGreater(len(kernel.active_bricks), 0)

                # Mount with WRONG Keyed-2R key -> 409 fail-closed UNMOUNT (seq_len=0, active_bricks purged!)
                st_bad, bad_mt = _api("POST", f"/api/studio/kv/pinned_libraries/{pid}/mount", {"keyed_2r_key": "wrong-key-999"})
                self.assertEqual(st_bad, 409)
                self.assertFalse(bad_mt["ok"])
                self.assertTrue(bad_mt["unmounted"])
                self.assertEqual(bad_mt["seq_len"], 0)
                self.assertFalse(bad_mt["zero_fill_qsa_fallback"])
                self.assertEqual(bad_mt["reason_code"], REASON_KEYED_2R_KEY_MISMATCH)
                self.assertEqual(kernel.active_bricks, [])
                self.assertEqual(kernel.brick_mount_guard.total_mounted_seq_len, 0)
                self.assertIn(f"kvb3:{pid}", evicted_ids)

                # Tamper with on-disk .kvb3 section payload after pinning -> 409 fail-closed UNMOUNT even with right key!
                sec0_off = read_kvb3(good_kvb3, verify_sections=True).sections[0].offset
                tampered = bytearray(good_kvb3.read_bytes())
                tampered[sec0_off + 8] ^= 0xAA
                good_kvb3.write_bytes(bytes(tampered))
                st_tamp, tamp_mt = _api("POST", f"/api/studio/kv/pinned_libraries/{pid}/mount", {"keyed_2r_key": "correct-key-191"})
                self.assertEqual(st_tamp, 409)
                self.assertFalse(tamp_mt["ok"])
                self.assertTrue(tamp_mt["unmounted"])
                self.assertEqual(tamp_mt["seq_len"], 0)
                self.assertFalse(tamp_mt["zero_fill_qsa_fallback"])
                self.assertEqual(kernel.active_bricks, [])
                self.assertEqual(kernel.brick_mount_guard.total_mounted_seq_len, 0)
            finally:
                server.shutdown()
                server.server_close()

    def test_ws_session_mount_kvb_brick_fails_closed_without_affecting_platoear(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory(prefix="kvdeck_ws_t191_") as td:
                corrupt = Path(td) / "bad.kvb3"
                corrupt.write_bytes(b"CORRUPT_HEADER_BYTES")
                sess = DirectAudioSkydiveSession(session_id="ws_t191")
                try:
                    resp = await sess.handle_control_message(
                        {
                            "type": "mount_kvb_brick",
                            "brick_id": "kvb_corrupt_4k",
                            "kvb_path": str(corrupt),
                        }
                    )
                    self.assertEqual(resp["type"], "brick_unmount_fail_closed")
                    self.assertFalse(resp["ok"])
                    self.assertTrue(resp["unmounted"])
                    self.assertEqual(resp["seq_len"], 0)
                    self.assertFalse(resp["zero_fill_qsa_fallback"])
                    self.assertEqual(sess.brick_guard.total_mounted_seq_len, 0)
                    self.assertEqual(sess.brick_guard.active_brick_ids, ())
                    telem = sess.get_telemetry()
                    self.assertEqual(telem["brick_mount_guard"]["total_mounted_seq_len"], 0)
                    self.assertFalse(telem["brick_mount_guard"]["zero_fill_qsa_allowed"])
                finally:
                    await sess.close()

        asyncio.run(_run())


class TestDuplexJepaV5DefaultsAndDetachedSadNoveltyGate(unittest.TestCase):
    def test_duplex_jepa_v5_defaults_and_dynamic_organ_config_override(self) -> None:
        self.assertEqual(DEFAULT_DUPLEX_JEPA_VERSION, "v5")
        self.assertEqual(DUPLEX_JEPA_V5_TICK_MS, 20.0)
        self.assertEqual(DUPLEX_JEPA_V5_TICK_HZ, 50.0)
        self.assertAlmostEqual(DUPLEX_JEPA_V5_SIZE_KB, 387.29, places=2)
        self.assertAlmostEqual(DUPLEX_JEPA_V5_BARGE_IN_MS, 63.8, places=1)
        self.assertEqual(DUPLEX_JEPA_V5_REPO_ID, "MATLOWAI/chimera-duplex-jepa-80ms-reflex")

        hook = DuplexJepaReflexHook()
        st = hook.status()
        self.assertEqual(st["version"], "v5")
        self.assertEqual(st["tick_ms"], 20.0)
        self.assertEqual(st["tick_hz"], 50.0)
        self.assertEqual(st["repo_id"], DUPLEX_JEPA_V5_REPO_ID)
        self.assertAlmostEqual(st["size_kb"], 387.29, places=2)
        self.assertAlmostEqual(st["barge_in_ms"], 63.8, places=1)

        # FrameTickAccumulator defaults to 20 ms (1 atomic frame) yet stays dynamically driven by config.json
        acc_default = FrameTickAccumulator()
        self.assertEqual(acc_default.tick_ms, 20.0)
        self.assertEqual(acc_default.frames_per_tick, 1)

        acc_from_empty_cfg = FrameTickAccumulator.from_organ_config({})
        self.assertEqual(acc_from_empty_cfg.tick_ms, 20.0)

        acc_from_80ms_cfg = FrameTickAccumulator.from_organ_config({"tick_ms": 80})
        self.assertEqual(acc_from_80ms_cfg.tick_ms, 80.0)
        self.assertEqual(acc_from_80ms_cfg.frames_per_tick, 4)

        # DirectAudioSkydiveSession, ChimeraDaemon & launcher default cleanly to Duplex-JEPA v5
        sess = DirectAudioSkydiveSession()
        self.assertEqual(sess.reflex_hook.version, "v5")
        self.assertEqual(sess.accumulator.tick_ms, 20.0)
        self.assertTrue(sess.ear_bridge.detached_sad_gate)

        daemon = ChimeraDaemon(mode="loopback_echo")
        self.assertEqual(daemon.duplex_reflex.version, "v5")
        self.assertEqual(daemon.duplex_reflex.tick_ms, 20.0)
        organs = daemon.list_organs()
        self.assertEqual(organs["active"]["duplex_version"], "v5")
        self.assertEqual(organs["active"]["duplex_tick_ms"], 20.0)
        self.assertEqual(organs["active"]["duplex_tick_hz"], 50.0)
        self.assertTrue(organs["active"]["detached_sad_gate"])
        self.assertEqual(organs["organs"]["duplex_jepa"][0]["version"], "v5")
        self.assertEqual(organs["organs"]["duplex_jepa"][0]["repo_id"], DUPLEX_JEPA_V5_REPO_ID)

        launch_cfg = ChimeraStudioLaunchConfig(dry_run=True)
        self.assertEqual(launch_cfg.duplex_version, "v5")
        self.assertTrue(launch_cfg.detached_sad_gate)
        rep = run_chimera_studio_dry_run(launch_cfg)
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["telemetry"]["reflex"]["version"], "v5")
        self.assertEqual(rep["telemetry"]["accumulator"]["tick_ms"], 20.0)

    def test_table193_detached_sad_x_novelty_music_proof_gate_and_prosody_invariance(self) -> None:
        self.assertTrue(DEFAULT_DETACHED_SAD_GATE_ENABLED)
        music_pcm = _synth_steady_music_intro(2.0)
        speech_pcm = _synth_syllabic_speech(2.0)

        # 1. Enabled detached SAD x Novelty crushes music intro to ~3.40-3.51 Hz while keeping speech high
        gate_on = DetachedSadNoveltyGate(enabled=True)
        dec_music = gate_on.evaluate(music_pcm, 16_000)
        self.assertTrue(dec_music.enabled)
        self.assertTrue(dec_music.detached)
        self.assertFalse(dec_music.prosody_head_touched)
        self.assertTrue(dec_music.music_ducked)
        self.assertLess(dec_music.sad_speech_prob, 0.45)
        self.assertGreaterEqual(dec_music.effective_hz, 3.40)
        self.assertLessEqual(dec_music.effective_hz, 3.51)

        dec_speech = gate_on.evaluate(speech_pcm, 16_000)
        self.assertFalse(dec_speech.music_ducked)
        self.assertGreaterEqual(dec_speech.sad_speech_prob, 0.45)
        self.assertGreaterEqual(dec_speech.effective_hz, 6.0)
        self.assertFalse(dec_speech.prosody_head_touched)

        # 2. Disabled gate bypasses music ducking cleanly
        gate_off = DetachedSadNoveltyGate(enabled=False)
        dec_music_off = gate_off.evaluate(music_pcm, 16_000)
        self.assertFalse(dec_music_off.enabled)
        self.assertFalse(dec_music_off.music_ducked)
        self.assertGreater(dec_music_off.effective_hz, 5.0)

        # 3. Bit-for-bit prosody token invariance across detached_sad_gate=True vs False!
        ear_on = PluggableEarBridge(version="v5", detached_sad_gate=True)
        ear_off = PluggableEarBridge(version="v5", detached_sad_gate=False)
        raw_on, n_on, h_on = ear_on.project_pcm16_to_bf16(music_pcm)
        raw_off, n_off, h_off = ear_off.project_pcm16_to_bf16(music_pcm)
        self.assertEqual((h_on, h_off), (2048, 2048))
        # Music intro produces fewer tokens when gated (~3.45 Hz) than unguarded
        self.assertLess(n_on, n_off)
        self.assertTrue(ear_on.sad_gate.status()["music_ducked"])
        self.assertLessEqual(ear_on.sad_gate.status()["effective_hz"], 3.51)

        # Verify trailing 8 Turn/JELAR + <audio_end> rows are BIT-FOR-BIT identical (prosody head untouched!)
        row_bytes = 2048 * 2
        tail_rows = 9  # 8 Turn/JELAR + 1 <audio_end>
        self.assertEqual(raw_on[-tail_rows * row_bytes :], raw_off[-tail_rows * row_bytes :])
        self.assertEqual(raw_on[:row_bytes], raw_off[:row_bytes])  # <audio_start> identical too

        # 4. Live WS session telemetry includes effective_hz & sad_speech_prob and toggles cleanly
        async def _ws_gate() -> None:
            sess = DirectAudioSkydiveSession(detached_sad_gate=True)
            try:
                await sess.ingest_pcm_frame(music_pcm[:640])
                telem_ev = [e for e in sess.emitted_json_events if e.get("type") == "duplex_telemetry"][-1]
                self.assertIn("sad_gate", telem_ev)
                self.assertIn("effective_hz", telem_ev)
                self.assertIn("sad_speech_prob", telem_ev)
                self.assertTrue(telem_ev["sad_gate"]["detached"])
                self.assertFalse(telem_ev["sad_gate"]["prosody_head_touched"])

                ack = await sess.handle_control_message({"type": "config", "detached_sad_gate": False})
                self.assertFalse(ack["sad_gate"]["enabled"])
                self.assertFalse(sess.ear_bridge.detached_sad_gate)

                ack2 = await sess.handle_control_message({"type": "organ_swap", "detached_sad_gate": True})
                self.assertTrue(ack2["sad_gate"]["enabled"])
                self.assertTrue(sess.ear_bridge.detached_sad_gate)
            finally:
                await sess.close()

        asyncio.run(_ws_gate())

    def test_studio_ui_v5_default_sad_gate_telemetry_and_positive_nomenclature(self) -> None:
        index_html = (REPO_ROOT / "studio" / "index.html").read_text(encoding="utf-8")
        self.assertIn('<option value="v5" selected>', index_html)
        self.assertIn('id="chk-chimera-detached-sad-gate"', index_html)

        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin)
        chi_url = (REPO_ROOT / "studio" / "chimera_voice_ui.js").resolve().as_uri()
        js_code = f"""
        import {{ renderCockpitTelemetryHtml }} from {json.dumps(chi_url)};
        const htmlOn = renderCockpitTelemetryHtml({{
          duplex_jepa_5state: {{ tick_ms: 20 }},
          sad_gate: {{ enabled: true, effective_hz: 3.45, sad_speech_prob: 0.12, music_ducked: true }},
          retconshear_gdn30: {{ active_gdn_epoch: 1, rollbacks_executed: 0 }},
          shm_spans: {{ active_tracked: 0 }},
          lcars_watchdog: {{ alert_level: "GREEN" }},
        }});
        for (const tok of ["Tick 20ms", "SAD 0.12", "3.45 Hz", "Music Gate"]) {{
          if (!htmlOn.includes(tok)) throw new Error("Missing active SAD telemetry token: " + tok);
        }}
        const htmlOff = renderCockpitTelemetryHtml({{
          sad_gate: {{ enabled: false, effective_hz: 8.1, sad_speech_prob: 0.12, music_ducked: false }},
        }});
        if (!htmlOff.includes("Tick 20ms") || !htmlOff.includes("SAD Gate Off")) {{
          throw new Error("Expected default Tick 20ms and SAD Gate Off badge");
        }}
        console.log("PREMERGE_UI_OK");
        """
        proc = subprocess.run([node_bin, "--input-type=module", "-e", js_code], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("PREMERGE_UI_OK", proc.stdout)

        # Locked positive nomenclature firewall across all pre-merge guardrail files
        banned_terms = (
            "Zero" + "-ASR",
            "Zero" + "-32B",
            "0 GB text" + " encoder",
            "de" + "af",
            "Ban" + "tam",
            "moon" + "shine",
            "whis" + "per",
        )
        guarded_files = (
            REPO_ROOT / "kvlink" / "studio" / "brick_mount_guard.py",
            REPO_ROOT / "kvlink" / "chimera" / "direct_audio_ws_server.py",
            REPO_ROOT / "kvlink" / "chimera" / "launch_chimera_studio.py",
            REPO_ROOT / "studio" / "chimera_voice_ui.js",
            REPO_ROOT / "studio" / "voice_wizard.js",
            REPO_ROOT / "tests" / "test_chimera_premerge_guardrails.py",
        )
        for path in guarded_files:
            txt = path.read_text(encoding="utf-8")
            low = txt.lower()
            for term in banned_terms:
                self.assertNotIn(term.lower(), low, f"Banned term {term!r} found in {path.name}")


if __name__ == "__main__":
    unittest.main()

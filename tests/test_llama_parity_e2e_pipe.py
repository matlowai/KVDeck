"""End-to-end subprocess-pipe integration tests for the llama.cpp KVLink parity stack.

Exercises the REAL:
  1. `KVLinkDaemonClient` subprocess `Popen` + JSON-lines stdin/stdout pipe + `call_stream()`
  2. `kvlink.server` `ThreadingHTTPServer` (`/v1/kv/*`, `/v1/lora/{status,scale}`, `/v1/chat/completions` SSE, `/metrics`)
  3. `kvlink.studio.llama_adapter.LlamaCppAdapter` (Wave U4.2/U5/U6.3 contract)
  4. `kvlink.cli` (`library register` fail-closed `.kvb3` registration against live HTTP server)
  5. `KVLinkEngine(curator=HeuristicCuratorPolicy())` & Law #2 `pack_world_cohesive_bricks`

100% CPU-only / zero GPU required.
"""
from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kvlink.cli import main as cli_main
from kvlink.client import HARD_MIN_MAX_NEW, KVLinkDaemonClient, KVLinkDaemonError
from kvlink.config import EngineConfig
from kvlink.ecs import TableKind
from kvlink.join_table import HeuristicCuratorPolicy
from kvlink.kvb_format import (
    ENCODING_LLAMA_CPP_GGML,
    Kvb3Brick,
    Kvb3SectionSpec,
    Kvb3Superblock,
    KvbSectionKind,
    hash_identity_tag,
    write_kvb3,
)
from kvlink.server import DEFAULT_SYSTEM_PROMPT, KVLinkServerState, make_handler
from kvlink.studio.llama_adapter import LlamaCppAdapter
from kvlink.systems import KVLinkEngine, pack_world_cohesive_bricks

MOCK_DAEMON_SCRIPT = r'''#!/usr/bin/env python3
import json
import os
import sys

# Capture CLI args & env to verify EPYC 8-thread cap and --micro-loop-pack-dir forwarding
argv = sys.argv[1:]
pack_dir = ""
nvme_dir = ""
for i, a in enumerate(argv):
    if a == "--micro-loop-pack-dir" and i + 1 < len(argv):
        pack_dir = argv[i + 1]
    elif a == "--nvme-offload-dir" and i + 1 < len(argv):
        nvme_dir = argv[i + 1]

def emit(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()

bricks = {}
primer_tokens = 0
last_req = {}

emit({
    "ok": True,
    "event": "ready",
    "model": "mock-qwen4-35b-a3b",
    "reader_n_ctx": 131072,
    "writer_n_ctx": 65536,
    "omp_threads": os.environ.get("OMP_NUM_THREADS", ""),
    "pack_dir": pack_dir,
    "ssd_offload_enabled": bool(nvme_dir),
})

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    op = req.get("op", "")
    last_req = req
    if op == "quit":
        emit({"ok": True, "op": "quit"})
        break
    elif op == "set_primer":
        primer_tokens = max(512, len(req.get("text", "")) // 4)
        emit({"ok": True, "op": "set_primer", "primer_tokens": primer_tokens, "primer_ms": 1.2, "writer_hash": "deadbeef00000001"})
    elif op == "writer_hash":
        emit({"ok": True, "op": "writer_hash", "writer_hash": "deadbeef00000001"})
    elif op == "compile_brick":
        bid = req["id"]
        nt = max(64, len(req.get("text", "")) // 4)
        bricks[bid] = {"id": bid, "brick_id": bid, "tokens": nt, "n_tokens": nt, "tier": "ram", "state_stripped": False, "ram_bytes": nt * 1024}
        emit({"ok": True, "op": "compile_brick", "id": bid, "tokens": nt, "compile_ms": 2.5, "writer_hash": "deadbeef00000001"})
    elif op == "free_brick":
        bid = req["id"]
        ex = bid in bricks
        bricks.pop(bid, None)
        emit({"ok": True, "op": "free_brick", "id": bid, "existed": ex})
    elif op == "list_bricks":
        emit({
            "ok": True,
            "op": "list_bricks",
            "bricks": list(bricks.values()),
            "arena": {
                "ram_bricks": len(bricks),
                "nvme_bricks": 0,
                "total_ram_bytes": sum(b["ram_bytes"] for b in bricks.values()),
                "total_disk_bytes": 0,
                "resident_tokens": 0,
                "reader_n_ctx": 131072,
                "ssd_offload_enabled": bool(nvme_dir),
                "tbw_24h_bytes": 0,
                "tbw_cap_bytes": 20 * 1024**3,
                "cuda_fastpath_available": False,
                "cuda_sm_version": 0,
            },
        })
    elif op == "evict_bricks":
        ev = []
        for bid in req.get("brick_ids", []):
            if bid in bricks:
                bricks.pop(bid)
                ev.append(bid)
        emit({"ok": True, "op": "evict_bricks", "evicted": ev, "remaining": len(bricks)})
    elif op == "offload_bricks":
        if req.get("target") == "nvme" and not nvme_dir:
            emit({"ok": False, "http_status": 403, "error": "SSD offload disabled by default (SSD=OFF)"})
            continue
        out = []
        for bid in req.get("brick_ids", []):
            if bid in bricks:
                if req.get("strip_state"):
                    bricks[bid]["state_stripped"] = True
                out.append({"id": bid, "tier": "ram", "state_stripped": bricks[bid]["state_stripped"]})
        emit({"ok": True, "op": "offload_bricks", "bytes_written": 0, "bytes_freed": 65536, "tbw_24h_bytes": 0, "bricks": out})
    elif op == "register_kvb3":
        bid = req.get("id") or req.get("brick_id", "")
        path = req.get("path") or req.get("kvb3_path", "")
        if not os.path.isfile(path):
            emit({"ok": False, "http_status": 400, "error": f"missing file: {path}"})
            continue
        bricks[bid] = {"id": bid, "brick_id": bid, "tokens": 128, "n_tokens": 128, "tier": "ram", "state_stripped": bool(req.get("state_stripped", False)), "ram_bytes": 131072}
        emit({
            "ok": True,
            "op": "register_kvb3",
            "id": bid,
            "tokens": 128,
            "read_ms": 0.4,
            "verify_ms": 0.1,
            "io_mode": "buffered",
            "idx_k_contiguous": True,
            "state_stripped": bool(req.get("state_stripped", False)),
        })
    elif op == "link_and_step":
        max_new = int(req.get("max_new", 65536))
        if max_new < 65536:
            emit({"ok": False, "http_status": 400, "error": "max_new < 65536"})
            continue
        prof = req.get("loop_breaker_profile") or "pooled_multilang"
        lora_sc = float(req.get("lora_scale", 1.0))
        want_stream = bool(req.get("stream_tokens", False))
        if want_stream:
            emit({"ok": True, "type": "token", "delta": "<think>checking "})
            emit({"ok": True, "type": "token", "delta": f"profile={prof} scale={lora_sc:.2f}</think>"})
            emit({"ok": True, "type": "token", "delta": "PATCH_OK"})
        emit({
            "ok": True,
            "type": "done",
            "op": "link_and_step",
            "linked_tokens": 256,
            "tail_tokens": 32,
            "asm_ms": 1.1,
            "seq_cp_hit": False,
            "ttft_ms": 3.4,
            "gen_tokens": 12,
            "gen_ms": 15.0,
            "gen_tps": 800.0,
            "closed_think": True,
            "cutoff": False,
            "loop_breaker_mode": req.get("loop_breaker_mode", "off"),
            "loop_breaker_triggers": 0,
            "kvlink_loop": {
                "profile": prof,
                "p_loop_max": 0.04,
                "p_loop_last": 0.02,
                "fired": False,
                "think_tokens": 8,
            },
            "lora_scale": lora_sc,
            "writer_hash": "deadbeef00000001",
            "final_ans": "PATCH_OK",
            "raw_text": f"<think>checking profile={prof} scale={lora_sc:.2f}</think>PATCH_OK",
        })
    else:
        emit({"ok": False, "http_status": 400, "error": f"unsupported op: {op}"})
'''


class TestLlamaParitySubprocessE2E(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.daemon_script = self.tmp_path / "mock_kvlink_daemon.py"
        self.daemon_script.write_text(MOCK_DAEMON_SCRIPT, encoding="utf-8")
        self.daemon_script.chmod(self.daemon_script.stat().st_mode | stat.S_IEXEC)

        self.pack_dir = self.tmp_path / "detector_pack"
        self.pack_dir.mkdir()

        self.client = KVLinkDaemonClient(
            daemon_bin=str(self.daemon_script),
            model_path="mock.gguf",
            gpu_id=1,
            micro_loop_pack_dir=str(self.pack_dir),
        )
        self.cfg = EngineConfig(
            name="e2e_pipe_test",
            mode="kvlink_ecs",
            use_nvme_kvb_cache=False,
            max_new=HARD_MIN_MAX_NEW,
        )
        self.state = KVLinkServerState(
            self.client,
            self.cfg,
            DEFAULT_SYSTEM_PROMPT,
            default_lora_path=str(self.tmp_path / "mock_dpo_v4.gguf"),
        )
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.state))
        self.port = self.httpd.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.srv_thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.srv_thread.start()

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.client.close()
        self.tmp.cleanup()

    def test_01_real_subprocess_pipe_env_and_ssd_off_403(self) -> None:
        # Verify EPYC 8-thread cap & --micro-loop-pack-dir reached the real child process
        self.assertEqual(self.client.ready_info["omp_threads"], "8")
        self.assertEqual(self.client.ready_info["pack_dir"], str(self.pack_dir))
        self.assertFalse(self.client.ready_info["ssd_offload_enabled"])

        # Verify structured KVLinkDaemonError carries HTTP 403 across real pipes
        with self.assertRaises(KVLinkDaemonError) as ctx:
            self.client.offload_bricks(["b1"], target="nvme", immutable=True)
        self.assertEqual(ctx.exception.http_status, 403)

    def test_02_llama_adapter_wave_u63_inline_bricks_sse_and_lora_scale(self) -> None:
        adapter = LlamaCppAdapter(base_url=self.base_url, loop_detector_profile="js-ts")
        h = adapter.health()
        self.assertTrue(h["live"])

        # Live /v1/lora/status & /v1/lora/scale parity (Helios ed702869 / Wave U5)
        code, st = adapter._get_json("/v1/lora/status")
        self.assertEqual(code, 200)
        self.assertTrue(st["loaded"])
        self.assertAlmostEqual(st["scale"], 0.35, places=3)

        sc_res = adapter.set_dpo_scale(0.42)
        self.assertTrue(sc_res["ok"])
        self.assertAlmostEqual(sc_res["dpo_scale"], 0.42, places=3)
        self.assertEqual(sc_res["lora_patch"]["scale"], 0.42)

        # Extract brick -> stream via Wave U6.3 atomic inline `brick_ids` (no redundant mount!)
        ex = adapter.extract_brick("b_auth", "def check_token(tok): return bool(tok)\n" * 30, "You are helpful.")
        self.assertTrue(ex["ok"])

        events = list(adapter.stream_completion(
            model_id="kvlink-ecs",
            messages=[{"role": "user", "content": "Inspect check_token"}],
            brick_ids=["b_auth"],
            compose_mode="decay_blend",
            tail_only=True,
            max_tokens=HARD_MIN_MAX_NEW,
            loop_detector_profile="js-ts",
        ))
        think_text = "".join(e["delta"] for e in events if e["type"] == "think")
        content_text = "".join(e["delta"] for e in events if e["type"] == "content")
        done_evs = [e for e in events if e["type"] == "done"]
        self.assertIn("profile=javascript", think_text)
        self.assertIn("scale=0.42", think_text)
        self.assertEqual(content_text, "PATCH_OK")
        self.assertEqual(len(done_evs), 1)
        self.assertEqual(done_evs[0]["kvlink_loop"]["profile"], "javascript")

        # Offload to RAM (strip_state=True) and reject NVMe when SSD=OFF
        off_ram = adapter.offload_bricks(["b_auth"], target="ram", immutable=True, strip_state=True)
        self.assertTrue(off_ram["ok"])
        off_nvme = adapter.offload_bricks(["b_auth"], target="nvme", immutable=True, strip_state=True)
        self.assertFalse(off_nvme["ok"])
        self.assertEqual(off_nvme["status"], 403)

    def test_03_cli_library_register_kvb3_roundtrip_and_tamper_reject(self) -> None:
        kvb_path = self.tmp_path / "canon_lib.kvb3"
        toks = b"\x01\x00\x00\x00" * 128
        write_kvb3(
            kvb_path,
            [Kvb3SectionSpec(kind=KvbSectionKind.TOKENS, layer=0, dtype=0, rows=128, row_bytes=4, row_tokens=1, payload=toks)],
            n_tokens=128,
            encoding_id=ENCODING_LLAMA_CPP_GGML,
            orig_pos_offset=512,
            model_arch_id=hash_identity_tag("qwen4-35b-a3b"),
            primer_hash=hash_identity_tag("canon:code_py:v1"),
            params_hash=hash_identity_tag("kv=q8_0"),
            content_hash=hash_identity_tag("lib_payload_v1"),
        )

        # Valid fail-closed CLI registration against live HTTP server
        rc = cli_main([
            "library", "register", "lib:canon:py", str(kvb_path),
            "--backend", self.base_url,
            "--model-id", "qwen4-35b-a3b",
            "--primer-hash", "canon:code_py:v1",
            "--params-hash", "kv=q8_0",
            "--encoding-id", str(ENCODING_LLAMA_CPP_GGML),
            "--require-identity",
            "--json",
        ])
        self.assertEqual(rc, 0)

        # Identity mismatch must fail closed BEFORE hitting backend
        rc_bad = cli_main([
            "library", "register", "lib:canon:wrong", str(kvb_path),
            "--backend", self.base_url,
            "--model-id", "qwen4-35b-a3b",
            "--primer-hash", "canon:wrong_primer",
            "--params-hash", "kv=q8_0",
            "--encoding-id", str(ENCODING_LLAMA_CPP_GGML),
            "--require-identity",
            "--json",
        ])
        self.assertEqual(rc_bad, 2)

    def test_04_curator_policy_and_law2_cohesive_pack_in_systems(self) -> None:
        eng = KVLinkEngine(self.client, DEFAULT_SYSTEM_PROMPT, curator=HeuristicCuratorPolicy())
        eng.world.upsert("f_cold", TableKind.T2_LIVE_CODE, "pkg/unrelated.py", "def render_css(): return 'blue'\n" * 60, pinned=True)
        eng.world.upsert("f_hot", TableKind.T2_LIVE_CODE, "pkg/auth.py", "def verify_jwt_signature(token): return token\n" * 60, pinned=True)

        # Law #2 cohesive packer groups sibling `pkg/*.py` files cleanly
        packed = pack_world_cohesive_bricks(eng.world, target_chars=18000, max_chars=32000)
        self.assertEqual(len(packed), 1)
        self.assertEqual(sorted(packed[0]["members"]), ["pkg/auth.py", "pkg/unrelated.py"])

        # HeuristicCuratorPolicy inside PagerSystem.select() orders prompt-overlapping `f_hot` LAST (Law #8)
        selected = eng.pager_sys.select(
            eng.world,
            None,
            prompt="Fix verify_jwt_signature bug in pkg/auth.py",
            curator=eng.curator,
            use_token_pager=True,
            token_budget=8192,
        )
        self.assertEqual([e.id for e in selected], ["f_cold", "f_hot"])


if __name__ == "__main__":
    unittest.main()

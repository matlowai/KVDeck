#!/usr/bin/env python3
"""Zero-GPU parity test suite for llama.cpp <-> Flare/Helios feature parity.

Tests:
  1. C++ <-> Python bit-exact KVB3 v3.0 wire parity (both directions!)
  2. All 8 Helios-compatible `/v1/kv/*` routes + Prometheus `/metrics`
  3. Storage governance: `SSD=OFF` (HTTP 403), TBW cap (HTTP 429), KVB3 corrupt (400) vs identity mismatch (409), offloaded mount (409)
  4. `kvlink-ecs` `/v1/chat/completions` regression (`KeyError: 'think'` fixed!)
  5. Real OpenAI SSE streaming (`stream: true`) end-to-end through `LlamaCppAdapter.stream_completion()`
  6. Native Studio `LlamaCppAdapter` full `KVBackendAdapter` contract & `--adapter llama_cpp` wiring
  7. Engine Laws in `systems.py` (Law #1 zero off-domain pad, Law #7 single-file guard, Law #8 prompt-overlap ordering, orphan brick free)
"""
from __future__ import annotations

import json
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kvlink import (
    ENCODING_LLAMA_CPP_GGML,
    HARD_MIN_MAX_NEW,
    BinderSystem,
    CompileSystem,
    EngineConfig,
    KVLinkDaemonError,
    Kvb3SectionSpec,
    KvbIdentity,
    KvbSectionKind,
    PagerSystem,
    TableKind,
    WorldKernel,
    hash_identity_tag,
    read_kvb3,
    write_kvb3,
)
from kvlink.join_table import has_off_domain_primer
from kvlink.server import KVLinkServerState, make_handler
from kvlink.studio.llama_adapter import LlamaCppAdapter
from kvlink.studio.server import create_server


class FakeParityDaemonClient:
    """Full Flare-parity mock of `KVLinkDaemonClient` for zero-GPU HTTP/SSE/Studio testing."""

    def __init__(self, ssd_enabled: bool = False, tbw_cap_bytes: int = 1000) -> None:
        self.ready_info = {"model": "Qwen4-35B-A3B-UD-Q6_K_XL", "reader_n_ctx": 131072}
        self.ssd_enabled = ssd_enabled
        self.tbw_cap_bytes = tbw_cap_bytes
        self.tbw_used = 0
        self.bricks: Dict[str, Dict[str, Any]] = {}
        self.last_link_kwargs: Dict[str, Any] = {}
        self.last_resident_kwargs: Dict[str, Any] = {}
        self.freed: List[str] = []

    def writer_hash(self) -> str:
        return "0xfeedface00000001"

    def set_primer(self, text: str, keep_b0: bool = True, **kwargs: Any) -> Dict[str, Any]:
        return {"ok": True, "primer_ms": 1.2, "primer_tokens": 600, "writer_hash": self.writer_hash()}

    def compile_brick(self, brick_id: str, text: str, **kwargs: Any) -> Dict[str, Any]:
        toks = max(4, len(text) // 4)
        ram_b = toks * 64
        self.bricks[brick_id] = {
            "brick_id": brick_id,
            "tier": "ram",
            "format": "live",
            "n_tokens": toks,
            "orig_pos_offset": 600,
            "ram_bytes": ram_b,
            "disk_bytes": 0,
            "vram_bytes": 0,
            "state_stripped": False,
            "immutable": bool(kwargs.get("immutable", True)),
            "build_ms": 2.5,
            "access_count": 1,
            "gdsf_h": 0.0,
            "nvme_path": "",
            "primer_hash": "",
        }
        return {
            "ok": True,
            "tokens": toks,
            "ram_bytes": ram_b,
            "compile_ms": 2.5,
            "compile_tok_s": 50000.0,
            "writer_hash": self.writer_hash(),
        }

    def free_brick(self, brick_id: str) -> Dict[str, Any]:
        self.freed.append(brick_id)
        self.bricks.pop(brick_id, None)
        return {"ok": True}

    def list_bricks(self) -> Dict[str, Any]:
        ram_b = sum(b["ram_bytes"] for b in self.bricks.values() if b["tier"] == "ram")
        disk_b = sum(b["disk_bytes"] for b in self.bricks.values() if b["tier"] == "nvme")
        return {
            "ok": True,
            "op": "list_bricks",
            "bricks": list(self.bricks.values()),
            "arena": {
                "ram_bricks": sum(1 for b in self.bricks.values() if b["tier"] == "ram"),
                "nvme_bricks": sum(1 for b in self.bricks.values() if b["tier"] == "nvme"),
                "total_bricks": len(self.bricks),
                "total_ram_bytes": ram_b,
                "total_disk_bytes": disk_b,
                "ram_floor_bytes": 14 * 1024**3,
                "mem_available_bytes": 48 * 1024**3,
                "ssd_offload_enabled": self.ssd_enabled,
                "tbw_24h_bytes": self.tbw_used,
                "tbw_cap_bytes": self.tbw_cap_bytes,
                "resident_tokens": 0,
                "reader_n_ctx": 131072,
                "cuda_fastpath_available": False,
                "cuda_sm_version": 0,
            },
        }

    def evict_bricks(self, brick_ids=None, prefix="", all_bricks=False, delete_files=False) -> Dict[str, Any]:
        evicted = []
        for bid in list(self.bricks.keys()):
            if all_bricks or (prefix and bid.startswith(prefix)) or (brick_ids and bid in brick_ids):
                self.bricks.pop(bid)
                evicted.append(bid)
        return {"ok": True, "op": "evict_bricks", "evicted": evicted, "freed_ram_bytes": 0}

    def offload_bricks(self, brick_ids: List[str], target: str = "ram", immutable: bool = True, strip_state: bool = True, drop_ram=None) -> Dict[str, Any]:
        if target == "nvme":
            if not self.ssd_enabled:
                raise KVLinkDaemonError("offload_bricks", {"ok": False, "http_status": 403, "error": "SSD offload disabled"})
            if not immutable:
                raise KVLinkDaemonError("offload_bricks", {"ok": False, "http_status": 400, "error": "immutable required"})
        written = 0
        out = []
        for bid in brick_ids:
            if bid not in self.bricks:
                raise KVLinkDaemonError("offload_bricks", {"ok": False, "http_status": 404, "error": f"unknown {bid}"})
            b = self.bricks[bid]
            if target == "ram":
                if strip_state:
                    b["state_stripped"] = True
            else:
                if self.tbw_used + b["ram_bytes"] > self.tbw_cap_bytes:
                    raise KVLinkDaemonError("offload_bricks", {"ok": False, "http_status": 429, "error": "TBW cap exceeded"})
                written += b["ram_bytes"]
                self.tbw_used += b["ram_bytes"]
                b["disk_bytes"] = b["ram_bytes"]
                b["tier"] = "nvme"
                b["ram_bytes"] = 0
                b["state_stripped"] = strip_state
            out.append(dict(b))
        return {"ok": True, "op": "offload_bricks", "target": target, "bytes_written": written, "bytes_freed": written, "tbw_24h_bytes": self.tbw_used, "bricks": out}

    def reload_bricks(self, brick_ids: List[str]) -> Dict[str, Any]:
        out = []
        for bid in brick_ids:
            if bid not in self.bricks:
                raise KVLinkDaemonError("reload_bricks", {"ok": False, "http_status": 404, "error": f"unknown {bid}"})
            b = self.bricks[bid]
            b["tier"] = "ram"
            b["ram_bytes"] = b["disk_bytes"] or 256
            out.append(dict(b))
        return {"ok": True, "op": "reload_bricks", "bricks": out}

    def register_kvb3(self, brick_id: str, kvb3_path: str, **kwargs: Any) -> Dict[str, Any]:
        p = Path(kvb3_path)
        if not p.exists():
            raise KVLinkDaemonError("register_kvb3", {"ok": False, "http_status": 400, "error": "missing file"})
        try:
            exp_id = None
            if kwargs.get("require_identity") or kwargs.get("primer_hash"):
                exp_id = KvbIdentity(
                    encoding_id=int(kwargs.get("expected_encoding_id", 1)),
                    primer_hash=bytes.fromhex(kwargs["primer_hash"]) if kwargs.get("primer_hash") else None,
                    model_arch_id=bytes.fromhex(kwargs["model_arch_id"]) if kwargs.get("model_arch_id") else None,
                    params_hash=bytes.fromhex(kwargs["params_hash"]) if kwargs.get("params_hash") else None,
                )
            kb = read_kvb3(p, expected_identity=exp_id, require_identity=bool(kwargs.get("require_identity", False)))
        except Exception as exc:
            code = 409 if "identity" in str(exc).lower() or "mismatch" in str(exc).lower() and "crc" not in str(exc).lower() and "payload_hash" not in str(exc).lower() else 400
            raise KVLinkDaemonError("register_kvb3", {"ok": False, "http_status": code, "error": str(exc)})
        self.bricks[brick_id] = {
            "brick_id": brick_id,
            "tier": "ram",
            "format": "kvb3",
            "n_tokens": kb.superblock.n_tokens,
            "orig_pos_offset": kb.superblock.orig_pos_offset,
            "ram_bytes": kb.superblock.file_bytes,
            "disk_bytes": kb.superblock.file_bytes,
            "vram_bytes": 0,
            "state_stripped": bool(kwargs.get("state_stripped", False)),
            "immutable": True,
            "build_ms": 1.0,
            "access_count": 1,
            "gdsf_h": 0.0,
            "nvme_path": str(p),
            "primer_hash": kb.superblock.primer_hash.hex(),
        }
        return {
            "ok": True,
            "op": "register_kvb3",
            "brick_id": brick_id,
            "tokens": kb.superblock.n_tokens,
            "read_ms": 0.4,
            "verify_ms": 0.1,
            "io_mode": "o_direct",
            "idx_k_contiguous": True,
            "state_stripped": bool(kwargs.get("state_stripped", False)),
        }

    def overwrite_span(self, start_cell: int, brick_id: str) -> Dict[str, Any]:
        return {"ok": True, "op": "overwrite_span", "brick_id": brick_id, "start_cell": start_cell, "tokens": 128}

    def link_and_step(self, **kwargs: Any) -> Dict[str, Any]:
        self.last_link_kwargs = dict(kwargs)
        return {
            "ok": True,
            "type": "done",
            "op": "link_and_step",
            "linked_tokens": 1024,
            "tail_tokens": 64,
            "asm_ms": 12.3,
            "seq_cp_hit": False,
            "ttft_ms": 18.5,
            "gen_tokens": 42,
            "gen_ms": 400.0,
            "gen_tps": 105.0,
            "closed_think": True,
            "cutoff": False,
            "loop_breaker_triggers": 0,
            "kvlink_loop": {
                "p_loop_max": 0.12,
                "p_loop_last": 0.08,
                "fired": False,
                "phase1_nov8_2k": 0.88,
                "phase1_h20_2k": 0.55,
                "wait_gov_interventions": 1 if kwargs.get("wait_governor") else 0,
            },
            "writer_hash": self.writer_hash(),
            "final_ans": "42",
            "raw_text": "checking mounted file...</think>\n42",
        }

    def iter_link_and_step(self, **kwargs: Any) -> Iterator[Dict[str, Any]]:
        done = self.link_and_step(**kwargs)
        for piece in ("checking ", "mounted file...", "</think>\n", "42"):
            yield {"type": "token", "delta": piece}
        yield done


def _http_req(port: int, method: str, path: str, body: Optional[Dict[str, Any]] = None) -> tuple[int, str]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8")


def test_cpp_python_kvb3_cross_wire_parity() -> None:
    cpp_bin = ROOT / "build" / "test_kvlink_llama_cpp"
    assert cpp_bin.exists(), f"Build C++ unit binary first: {cpp_bin}"
    tmp = Path(tempfile.mkdtemp(prefix="kvlink_xwire_"))
    try:
        # Direction 1: C++ writes KVB3 -> Python read_kvb3 verifies CRC32C, BLAKE2b-128 & 4-tuple identity!
        p_cpp = tmp / "from_cpp.kvb3"
        subprocess.run([str(cpp_bin), "--export-kvb3", str(p_cpp)], check=True)
        exp_id = KvbIdentity(
            encoding_id=ENCODING_LLAMA_CPP_GGML,
            model_arch_id=hash_identity_tag("qwen4-test"),
            primer_hash=hash_identity_tag("primer-v1"),
            params_hash=hash_identity_tag("params-v1"),
        )
        kb = read_kvb3(p_cpp, expected_identity=exp_id, require_identity=True, verify_sections=True)
        assert kb.superblock.n_tokens == 4
        assert kb.superblock.orig_pos_offset == 512
        assert kb.telemetry["header_crc_ok"] is True

        # Direction 2: Python writes KVB3 -> C++ validate_kvb3_buffer verifies bit-exact!
        p_py = tmp / "from_py.kvb3"
        write_kvb3(
            p_py,
            [
                Kvb3SectionSpec(KvbSectionKind.TOKENS, 0xFFFF, 0, 4, 1, 4, struct.pack("<4i", 1, 2, 3, 4)),
                Kvb3SectionSpec(KvbSectionKind.IDX_K, 3, 8, 32, 1, 4, b"\x11" * 128),
                Kvb3SectionSpec(KvbSectionKind.ATTN_K, 3, 8, 64, 1, 4, b"\x22" * 256),
                Kvb3SectionSpec(KvbSectionKind.ATTN_V, 3, 8, 64, 1, 4, b"\x33" * 256),
            ],
            n_tokens=4,
            encoding_id=ENCODING_LLAMA_CPP_GGML,
            orig_pos_offset=512,
            model_arch_id=exp_id.model_arch_id or b"\x00" * 16,
            primer_hash=exp_id.primer_hash or b"\x00" * 16,
            params_hash=exp_id.params_hash or b"\x00" * 16,
        )
        subprocess.run([str(cpp_bin), "--verify-kvb3", str(p_py)], check=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("[PASS] test_cpp_python_kvb3_cross_wire_parity")


def test_http_kv_parity_sse_and_studio_llama_adapter() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="kvlink_http_parity_"))
    try:
        # Prepare a real KVB3 file for /v1/kv/register_kvb3 tests
        good_kvb3 = tmp / "pinned.kvb3"
        primer_h = hash_identity_tag("canon:code_py:v1")
        write_kvb3(
            good_kvb3,
            [Kvb3SectionSpec(KvbSectionKind.TOKENS, 0xFFFF, 0, 4, 1, 4, struct.pack("<4i", 10, 20, 30, 40))],
            n_tokens=4,
            encoding_id=ENCODING_LLAMA_CPP_GGML,
            primer_hash=primer_h,
        )

        fake = FakeParityDaemonClient(ssd_enabled=False, tbw_cap_bytes=512)
        cfg = EngineConfig(name="parity_srv", max_new=HARD_MIN_MAX_NEW, use_nvme_kvb_cache=False)
        state = KVLinkServerState(fake, cfg, "sys", default_lora_path="/tmp/dpo_v4.gguf")
        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            # 1. Native Studio LlamaCppAdapter health, capabilities, extract, mount, list, vram_map
            adapter = LlamaCppAdapter(
                base_url=f"http://127.0.0.1:{port}",
                lora_path="/tmp/dpo_v4.gguf",
                dpo_scale=0.35,
                wait_governor={"enabled": True, "min_tokens": 2048, "max_raw_prob": 0.80, "logit_bias": -2.0},
            )
            h = adapter.health()
            assert h["live"] is True and h["adapter"] == "llama_cpp"
            caps = adapter.capabilities()
            assert caps["native_kv_bricks"] is True and caps["supports_live_dpo_scale"] is True and caps["supports_wait_governor"] is True

            ex = adapter.extract_brick("b_alpha", "def alpha(): return 42\n" * 40, "sys")
            assert ex["ok"] is True and ex["n_tokens"] > 0

            mnt = adapter.mount_bus(["b_alpha"], compose_mode="decay_blend", gamma=0.55)
            assert mnt["ok"] is True and mnt["checkpoint_id"].startswith("kvlink-cp-")

            # 2. Real SSE streaming end-to-end through LlamaCppAdapter.stream_completion()!
            evs = list(adapter.stream_completion(
                model_id="kvlink-ecs",
                messages=[{"role": "user", "content": "What does alpha return?"}],
                checkpoint_id=mnt["checkpoint_id"],
                tail_only=True,
                max_tokens=HARD_MIN_MAX_NEW,
            ))
            ev_types = [e["type"] for e in evs]
            assert "ttft" in ev_types and "think" in ev_types and "content" in ev_types and "done" in ev_types
            content_joined = "".join(e["delta"] for e in evs if e["type"] == "content")
            assert "42" in content_joined
            assert fake.last_link_kwargs["lora_scale"] == 0.35
            assert fake.last_link_kwargs["gdn_decay_gamma"] == 0.55
            assert fake.last_link_kwargs["wait_governor"]["enabled"] is True

            # 3. SSD=OFF default -> HTTP 403 on NVMe offload!
            off_nvme = adapter.offload_bricks(["b_alpha"], target="nvme", immutable=True)
            assert off_nvme["ok"] is False and off_nvme["status"] == 403

            # RAM state-strip offload -> HTTP 200
            off_ram = adapter.offload_bricks(["b_alpha"], target="ram", strip_state=True)
            assert off_ram["ok"] is True and off_ram["bricks"][0]["state_stripped"] is True

            # Enable SSD + test TBW cap -> HTTP 429 on large brick
            fake.ssd_enabled = True
            fake.tbw_cap_bytes = 10  # tiny cap forces 429
            off_tbw = adapter.offload_bricks(["b_alpha"], target="nvme", immutable=True)
            assert off_tbw["ok"] is False and off_tbw["status"] == 429

            # Raise TBW cap -> offload succeeds -> mounting offloaded brick returns 409 -> reload succeeds!
            fake.tbw_cap_bytes = 10_000_000
            off_ok = adapter.offload_bricks(["b_alpha"], target="nvme", immutable=True)
            assert off_ok["ok"] is True
            code_mnt, _ = _http_req(port, "POST", "/v1/kv/mount", {"brick_ids": [ex["helios_brick_id"]]})
            assert code_mnt == 409
            rel = adapter.reload_bricks(["b_alpha"])
            assert rel["ok"] is True

            # 4. register_kvb3 -> 200 on good identity, 409 on wrong primer_hash, 400 on missing/corrupt
            reg_ok = adapter.register_kvb3("lib_pack", str(good_kvb3), primer_hash_hex=primer_h.hex(), state_stripped=True)
            assert reg_ok["ok"] is True and reg_ok["idx_k_contiguous"] is True
            reg_409 = adapter.register_kvb3("lib_bad", str(good_kvb3), primer_hash_hex="00" * 16, state_stripped=True)
            assert reg_409["ok"] is False and reg_409["status"] == 409
            reg_400 = adapter.register_kvb3("lib_miss", str(tmp / "nope.kvb3"))
            assert reg_400["ok"] is False and reg_400["status"] == 400

            # 5. Prometheus /metrics + Studio vram_map()
            m_code, m_body = _http_req(port, "GET", "/metrics")
            assert m_code == 200 and "kvlink_ram_bricks" in m_body and "flare_host_cache_memory_bytes" in m_body
            vm = adapter.vram_map()
            assert vm["live"] is True and vm["arena"]["ram_bricks"] >= 2

            # 6. Regression test for fixed `KeyError: 'think'` on `/v1/chat/completions` in kvlink-ecs mode!
            code_ecs, ecs_raw = _http_req(port, "POST", "/kvlink/workspace/upsert", {
                "id": "code:demo.py",
                "table": "T2_LIVE_CODE",
                "title": "demo.py",
                "content": "\n".join(f"def fn_{i}(x): return x + {i}" for i in range(60)),
                "pinned": True,
            })
            assert code_ecs == 200
            code_chat, chat_raw = _http_req(port, "POST", "/v1/chat/completions", {
                "model": "kvlink-ecs",
                "messages": [{"role": "user", "content": "What is fn_1?"}],
                "max_tokens": HARD_MIN_MAX_NEW,
                "lora_scale": 0.45,
            })
            assert code_chat == 200, f"ECS chat failed ({code_chat}): {chat_raw}"
            chat_j = json.loads(chat_raw)
            assert chat_j["choices"][0]["message"]["content"] == "42"
            assert "kvlink_loop" in chat_j and "loop_breaker_triggers" in chat_j["kvlink_telemetry"]

            # 7. Evict & Studio create_server(..., adapter_type="llama_cpp") wiring
            ev_r = adapter.evict_brick("b_alpha")
            assert ev_r["ok"] is True
            studio_srv = create_server(host="127.0.0.1", port=0, workspace=ROOT, backend=f"http://127.0.0.1:{port}", adapter_type="llama_cpp")
            try:
                assert studio_srv.kernel.adapter.name == "llama_cpp"
            finally:
                studio_srv.server_close()
        finally:
            srv.shutdown()
            srv.server_close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("[PASS] test_http_kv_parity_sse_and_studio_llama_adapter")


def test_systems_engine_laws_and_orphan_cleanup() -> None:
    w = WorldKernel()
    big_a = "\n".join(f"def alpha_{i}(x): return x + {i}" for i in range(55))
    big_b = "\n".join(f"def registry_clear_cache_{i}(x): return x * {i}" for i in range(55))
    w.upsert("code:alpha.py", TableKind.T2_LIVE_CODE, "alpha.py", big_a, pinned=True)

    # Law #1: T0 primer MUST have zero off-domain padding (no oceanography/dendrochronology!)
    bsys = BinderSystem()
    t0_txt = bsys.render_t0_registry(w, "You are a code assistant.")
    assert len(t0_txt) >= 2400
    assert not has_off_domain_primer(t0_txt), "Law #1 violation: off-domain primer detected!"

    # Law #7: single-file back join binder returns "" when <= 1 entity & no edges/ledger
    assert bsys.render_back_join_binder(w, None, ["code:alpha.py"]) == ""

    # Law #8: prompt-overlap ranking places target file LAST before join-table
    w.upsert("code:registry.py", TableKind.T2_LIVE_CODE, "registry.py", big_b, pinned=True)
    pager = PagerSystem()
    ordered = pager.select(w, active_fold_id=None, prompt="Fix bug in registry.py registry_clear_cache_1")
    assert ordered[-1].id == "code:registry.py"

    # Orphan daemon brick cleanup on WorldKernel.remove()
    fake = FakeParityDaemonClient()
    csys = CompileSystem()
    csys.sync(w, fake, bsys, "sys", use_nvme_kvb_cache=False)
    old_bid = w.entities["code:alpha.py"].compiled_brick_id
    assert old_bid is not None
    w.remove("code:alpha.py")
    st2 = csys.sync(w, fake, bsys, "sys", use_nvme_kvb_cache=False)
    assert old_bid in st2["freed_orphan_bricks"] and old_bid in fake.freed
    print("[PASS] test_systems_engine_laws_and_orphan_cleanup")


if __name__ == "__main__":
    test_cpp_python_kvb3_cross_wire_parity()
    test_http_kv_parity_sse_and_studio_llama_adapter()
    test_systems_engine_laws_and_orphan_cleanup()
    print("ALL_LLAMA_PARITY_TESTS_PASSED")

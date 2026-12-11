#!/usr/bin/env python3
"""Zero-GPU unit test suite for KVLink v0.3 (WorldKernel, Salsa Early Cutoff, Law #5/#6, Watcher, Server Auto-Compaction & 64k Guard)."""
from __future__ import annotations

import json
import shutil
import struct
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kvlink import (
    HARD_MIN_MAX_NEW,
    BinderSystem,
    CompileSystem,
    EngineConfig,
    KVLinkDaemonClient,
    PagerSystem,
    TableKind,
    WorkspaceFileWatcher,
    WorldKernel,
    build_balanced_brick0,
    build_rich_join_table,
    CuratorCandidate,
    HeuristicCuratorPolicy,
    extract_local_mismatch_window,
    pack_cohesive_files,
    rank_files_by_prompt_overlap,
    verify_referential_integrity,
    ENCODING_LLAMA_CPP_GGML,
    KVB3_ALIGN,
    Kvb3SectionSpec,
    KvbFormatError,
    KvbIdentity,
    KvbIdentityError,
    KvbSectionKind,
    SECTION_FLAG_OPTIONAL,
    compute_token_primer_hash,
    crc32c,
    detect_kvb_format,
    find_contiguous_idx_k_range,
    hash_identity_tag,
    kvb1_to_kvb3,
    order_sections_idx_k_first,
    read_kvb3,
    write_kvb3,
)
from kvlink.server import KVLinkServerState, make_handler


class FakeDaemonClient:
    """Deterministic in-memory mock of KVLinkDaemonClient for fast zero-GPU CI tests."""

    def __init__(self, fail_next_patch_overflow: bool = False) -> None:
        self.ready_info = {"model": "mock-qwen4-35b"}
        self.primer_calls = 0
        self.compiled: Dict[str, str] = {}
        self.freed: List[str] = []
        self.resident_opens: List[List[Dict[str, str]]] = []
        self.resident_patches: List[List[Dict[str, str]]] = []
        self.fail_next_patch_overflow = fail_next_patch_overflow
        self._hash = "0xdeadbeef00000001"

    def writer_hash(self) -> str:
        return self._hash

    def set_primer(self, text: str, keep_b0: bool = True) -> Dict[str, Any]:
        self.primer_calls += 1
        return {"ok": True, "primer_ms": 1.0, "primer_tokens": 512, "writer_hash": self._hash}

    def compile_brick(self, brick_id: str, text: str) -> Dict[str, Any]:
        self.compiled[brick_id] = text
        return {"ok": True, "tokens": max(1, len(text) // 4), "compile_ms": 2.0, "compile_tok_s": 5000.0, "writer_hash": self._hash}

    def free_brick(self, brick_id: str) -> Dict[str, Any]:
        self.freed.append(brick_id)
        self.compiled.pop(brick_id, None)
        return {"ok": True}

    def save_brick(self, brick_id: str, path: str) -> Dict[str, Any]:
        Path(path).write_bytes(b"mock-kvb-bytes" * 8)
        return {"ok": True, "bytes": 112, "save_ms": 0.4, "brick_format": "kvb1"}

    def load_brick(self, brick_id: str, path: str) -> Dict[str, Any]:
        sz = Path(path).stat().st_size if Path(path).exists() else 0
        self.compiled[brick_id] = f"<loaded:{path}>"
        return {
            "ok": True,
            "tokens": 320,
            "bytes": sz,
            "load_ms": 1.25,
            "read_ms": 1.1,
            "verify_ms": 0.15,
            "upload_ms": 0.0,
            "io_mode": "pread",
            "brick_format": "kvb3",
        }

    def resident_open(self, system_text: str, files: List[Dict[str, str]], slack_tokens: int = 256) -> Dict[str, Any]:
        self.resident_opens.append(files)
        toks = sum(max(4, len(f["text"]) // 4) + slack_tokens for f in files)
        return {"ok": True, "repo_tokens": toks, "open_ms": 12.3, "resident_hash": "0xres0001"}

    def resident_patch(self, patches: List[Dict[str, str]]) -> Dict[str, Any]:
        if self.fail_next_patch_overflow:
            self.fail_next_patch_overflow = False
            raise RuntimeError("kvlink-daemon error for resident_patch: {'error': 'slot_overflow for foo.py', 'ok': False}")
        self.resident_patches.append(patches)
        return {"ok": True, "patch_ms": 3.4, "resident_hash": "0xres0002", "patches": patches}


def test_salsa_early_cutoff_and_stale_propagation() -> None:
    w = WorldKernel()
    w.upsert("spec:v1", TableKind.T1_REFERENCE, "SPEC.md", "Rule 1: x = 10")
    w.upsert("code:a.py", TableKind.T2_LIVE_CODE, "a.py", "def f(x: int) -> int:\n    return x + 1\n")
    w.link("code:a.py", "must_match", "spec:v1")
    w.schema_dirty = False

    # Cosmetic comment-only edit in a.py must trigger Salsa early cutoff (schema_dirty stays False!)
    _, inv = w.upsert("code:a.py", TableKind.T2_LIVE_CODE, "a.py", "def f(x: int) -> int:\n    # cosmetic comment\n    return x + 1\n")
    assert not inv and not w.schema_dirty and w.early_cutoffs == 1

    # Behavioral literal/contract edit in a.py MUST invalidate T0 (Law #18 d_contract!)
    _, inv_contract = w.upsert("code:a.py", TableKind.T2_LIVE_CODE, "a.py", "def f(x: int) -> int:\n    return x + 2\n")
    assert inv_contract and w.schema_dirty
    w.schema_dirty = False

    # Signature edit in a.py MUST invalidate T0 schema!
    _, inv2 = w.upsert("code:a.py", TableKind.T2_LIVE_CODE, "a.py", "def f(x: int, y: int) -> int:\n    return x + y\n")
    assert inv2 and w.schema_dirty

    # Mutating spec:v1 must flag dependent code:a.py as [STALE]!
    w.upsert("spec:v1", TableKind.T1_REFERENCE, "SPEC.md", "Rule 1: x = 99")
    assert w.entities["code:a.py"].stale_since_rev is not None

    # Removing entity cleans folds & edges cleanly
    w.set_fold("fold:main", "goal", ["spec:v1", "code:a.py"])
    assert w.remove("code:a.py") is True
    assert "code:a.py" not in w.entities
    assert "code:a.py" not in w.folds["fold:main"].members
    assert len(w.edges) == 0


def test_engine_law5_min_brick_tokens_routing() -> None:
    w = WorldKernel()
    w.upsert("code:tiny.py", TableKind.T2_LIVE_CODE, "tiny.py", "X = 42\n")
    big_code = "\n".join(f"def helper_{i}(x: int) -> int:\n    return x + {i}" for i in range(60))
    w.upsert("code:big.py", TableKind.T2_LIVE_CODE, "big.py", big_code)

    fake = FakeDaemonClient()
    comp = CompileSystem()
    stats = comp.sync(w, fake, BinderSystem(), "sys", use_nvme_kvb_cache=False, min_brick_tokens=256)
    assert "code:tiny.py" in stats["inline_tail_entities"]
    assert w.entities["code:tiny.py"].compiled_brick_id is None
    assert w.entities["code:big.py"].compiled_brick_id is not None
    assert len(stats["compiled_bricks"]) == 1 and stats["compiled_bricks"][0]["entity"] == "code:big.py"


def test_token_budgeted_pager() -> None:
    w = WorldKernel()
    w.upsert("code:hot.py", TableKind.T2_LIVE_CODE, "hot.py", "x = 1\n" * 40, pinned=True)
    w.entities["code:hot.py"].compiled_tokens = 200
    for i in range(5):
        eid = f"ref:cold_{i}.py"
        w.upsert(eid, TableKind.T1_REFERENCE, f"cold_{i}.py", "y = 2\n" * 400, heat=0.1)
        w.entities[eid].compiled_tokens = 2000
        w.link("code:hot.py", "depends_on", eid)
    w.set_fold("fold:active", "fix hot", ["code:hot.py"])

    pager = PagerSystem()
    mounted = pager.select(w, active_fold_id="fold:active", use_token_pager=True, token_budget=3000)
    mounted_ids = [e.id for e in mounted]
    assert "code:hot.py" in mounted_ids
    assert len(mounted_ids) <= 3  # hot (200) + at most 1 cold (2000) fits under 3000t budget!


def test_workspace_file_watcher() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="kvlink_unit_watch_"))
    try:
        (tmp / "mod.py").write_text("VAL = 1\n", encoding="utf-8")
        w = WorldKernel()
        watcher = WorkspaceFileWatcher(tmp, w)
        ev1 = watcher.scan_once()
        assert len(ev1) == 1 and ev1[0].kind == "created"
        assert watcher.scan_once() == []  # unchanged -> 0 events
        (tmp / "mod.py").write_text("VAL = 2\n", encoding="utf-8")
        ev2 = watcher.scan_once()
        assert len(ev2) == 1 and ev2[0].kind == "modified"
        (tmp / "mod.py").unlink()
        ev3 = watcher.scan_once()
        assert len(ev3) == 1 and ev3[0].kind == "deleted" and "code:mod.py" not in w.entities
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_server_law6_auto_compaction_and_64k_http_guard() -> None:
    fake = FakeDaemonClient(fail_next_patch_overflow=True)
    cfg = EngineConfig(name="unit_srv", max_new=HARD_MIN_MAX_NEW)
    state = KVLinkServerState(fake, cfg, "sys")

    # Engine Law #6: open_resident automatically prepends patchable Slot-0 __repo_map__ on multi-file repos
    # Engine Law #7: single-file repos skip redundant Slot-0 __repo_map__!
    state.open_resident([{"id": "solo.py", "text": "SOLO = 1\n"}])
    assert fake.resident_opens[0][0]["id"] == "solo.py"

    state.open_resident([
        {"id": "foo.py", "text": "FOO_CONST = 1\n"},
        {"id": "bar.py", "text": "BAR_CONST = 2\n"},
    ])
    assert fake.resident_opens[1][0]["id"] == "__repo_map__"
    assert "FOO_CONST" in fake.resident_opens[1][0]["text"]

    # Transparent auto-compaction on slot_overflow!
    pres = state.patch_resident([{"id": "foo.py", "text": "FOO_CONST = 2\nNEW_SYM = 99\n"}])
    assert pres["auto_compacted"] is True
    assert state.resident_compactions == 1
    assert len(fake.resident_opens) == 3
    assert "NEW_SYM" in fake.resident_opens[2][0]["text"]

    # Subsequent patch stays on fast in-place path!
    pres2 = state.patch_resident([{"id": "foo.py", "text": "FOO_CONST = 3\nNEW_SYM = 100\n"}])
    assert pres2["auto_compacted"] is False
    assert fake.resident_patches[-1][0]["id"] == "__repo_map__"

    # HTTP 400 enforcement of >= 65536 (64k) output ceiling on /v1/chat/completions & /kvlink/resident/step
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        for path, body in [
            ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8192}),
            ("/kvlink/resident/step", {"prompt": "hi", "max_new": 16384}),
            ("/kvlink/session/step", {"question": "hi", "max_new": 32768}),
        ]:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}{path}",
                data=json.dumps(body).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            try:
                urllib.request.urlopen(req, timeout=5)
                raise AssertionError(f"Expected HTTP 400 on {path}")
            except urllib.error.HTTPError as e:
                assert e.code == 400, f"Expected 400 on {path}, got {e.code}"
    finally:
        srv.shutdown()
        srv.server_close()


def test_resident_directory_sync_and_http_endpoints() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="kvlink_unit_resdir_"))
    try:
        big_pad = "\n".join(f"def pad_{i}(x): return x + {i}" for i in range(45)) + "\n"
        (tmp / "alpha.py").write_text("ALPHA_VAL = 10\ndef run_alpha():\n    return ALPHA_VAL\n" + big_pad, encoding="utf-8")
        (tmp / "beta.py").write_text("BETA_VAL = 20\n" + big_pad, encoding="utf-8")
        (tmp / "tiny_cfg.py").write_text("TINY_FLAG = 'V1'\n", encoding="utf-8")

        fake = FakeDaemonClient()
        cfg = EngineConfig(name="unit_resdir", max_new=HARD_MIN_MAX_NEW)
        state = KVLinkServerState(fake, cfg, "sys")

        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            def post(path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}{path}",
                    data=json.dumps(payload).encode("utf-8"),
                    method="POST",
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    return json.loads(resp.read().decode("utf-8"))

            r_open = post("/kvlink/resident/open_dir", {"root_dir": str(tmp), "slack_tokens": 256})
            assert r_open["ok"] is True
            assert sorted(r_open["result"]["mounted_files"]) == ["alpha.py", "beta.py", "tiny_cfg.py"]
            assert r_open["result"]["inline_small_files"] == ["tiny_cfg.py"]  # Unified Engine Law #5!
            assert len(fake.resident_opens) == 1

            # Clean tree -> fast noop (<1 ms, 0 daemon patches)
            r_noop = post("/kvlink/resident/sync_dir", {})
            assert r_noop["result"]["action"] == "noop"
            assert r_noop["result"]["has_changes"] is False
            assert len(fake.resident_patches) == 0

            # Edit tiny_cfg.py -> 0 ms inline tail update (0 GPU patches!)
            (tmp / "tiny_cfg.py").write_text("TINY_FLAG = 'V2'\n", encoding="utf-8")
            r_tiny = post("/kvlink/resident/sync_dir", {})
            assert r_tiny["result"]["action"] == "inline_tail_zero_ms"
            assert "V2" in state.render_resident_inline_tail()
            assert len(fake.resident_patches) == 0

            # Edit large alpha.py -> fast in-place L1 patch + Law #6 Slot-0 map refresh
            (tmp / "alpha.py").write_text("ALPHA_VAL = 99\ndef run_alpha():\n    return ALPHA_VAL\n" + big_pad, encoding="utf-8")
            r_mod = post("/kvlink/resident/sync_dir", {})
            assert r_mod["result"]["action"] == "in_place_patch"
            assert r_mod["result"]["modified"] == ["alpha.py"]
            assert len(fake.resident_patches) == 1
            assert fake.resident_patches[0][0]["id"] == "__repo_map__"
            assert fake.resident_patches[0][1]["id"] == "alpha.py"

            # Add large gamma.py -> clean topology compaction
            (tmp / "gamma.py").write_text("GAMMA_NEW = 777\n" + big_pad, encoding="utf-8")
            r_add = post("/kvlink/resident/sync_dir", {})
            assert r_add["result"]["action"] == "compacted_topology"
            assert r_add["result"]["created"] == ["gamma.py"]
            assert len(fake.resident_opens) == 2
            assert "GAMMA_NEW" in fake.resident_opens[1][0]["text"]

            # Delete large beta.py -> clean topology compaction
            (tmp / "beta.py").unlink()
            r_del = post("/kvlink/resident/sync_dir", {})
            assert r_del["result"]["action"] == "compacted_topology"
            assert r_del["result"]["deleted"] == ["beta.py"]
            assert len(fake.resident_opens) == 3
            assert "beta.py" not in state.resident_files
        finally:
            srv.shutdown()
            srv.server_close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_h2_rich_join_table_and_h6_cohesive_packer() -> None:
    files = [
        ("pkg/a.py", "import os\nfrom pkg.b import Worker\nMAX_LIMIT = 42\nclass Engine:\n    def run(self): pass\n    def stop(self): pass\ndef boot(): return Engine()\n"),
        ("pkg/b.py", "class Worker:\n    def step(self): pass\n"),
        ("other/c.py", "X = 1\n" * 6000),
    ]
    jt = build_rich_join_table(files)
    assert "LIVE LINKAGE JOIN-TABLE" in jt
    assert "class Engine[run,stop]" in jt
    assert "def boot()" in jt
    assert "MAX_LIMIT" in jt
    assert "imports:" in jt

    packed = pack_cohesive_files(files, target_chars=18000, max_chars=32000)
    # pkg/a.py and pkg/b.py pack together into 1 cohesive package brick; other/c.py stays intact!
    assert len(packed) == 2
    assert sorted(packed[0]["members"]) == ["other/c.py"]
    assert sorted(packed[1]["members"]) == ["pkg/a.py", "pkg/b.py"]

    # Engine Law #8: Earned-Signal Open-Tab Last ordering places prompt-mentioned file last!
    ordered, hot = rank_files_by_prompt_overlap(
        "Fix bug in registry.py where clear_cache skips swappable settings",
        [("apps/registry.py", "def clear_cache(): pass\n"), ("apps/config.py", "def load(): pass\n"), ("apps/utils.py", "x = 1\n")],
    )
    assert ordered[-1][0] == "apps/registry.py"
    assert "apps/registry.py" in hot


def test_law9_balanced_brick0_integrity_and_curator_policy() -> None:
    files = [
        ("pkg/alpha.py", "class AlphaEngine:\n    def start(self): return 1\n    def stop(self): return 0\n" + "\n".join(f"def a_{i}(x): return x + {i}" for i in range(40))),
        ("pkg/beta.py", "class BetaWorker:\n    def run(self): return 2\n" + "\n".join(f"def b_{i}(x): return x * {i}" for i in range(40))),
        ("pkg/gamma.py", "def gamma_entry(val):\n    return val + 99\n" + "\n".join(f"def g_{i}(x): return x - {i}" for i in range(40))),
    ]
    # Law #7 single-file guard: build_balanced_brick0 returns "" on <=1 file
    assert build_balanced_brick0([files[0]], repo="demo") == ""

    # Law #9 round-robin balanced Brick-0 + Law #1 (>= 512t in-domain) + zero phantoms
    b0 = build_balanced_brick0(files, repo="demo")
    binder = build_rich_join_table(files, stale_flags={"pkg/beta.py": "edited"}, ruled_out=["bad_path_A"])
    assert "[STALE: edited]" in binder
    assert "[RULED_OUT_DEAD_ENDS]" in binder
    # Stage 35B regression: passive delimiter footer (no imperative walkthrough trigger)
    assert "### END LIVE LINKAGE JOIN-TABLE" in binder
    assert "Use the exact mounted file paths" not in binder
    report = verify_referential_integrity(b0, binder, files)
    assert report.ok, f"Expected clean integrity report, got {report}"
    assert report.brick0_symbol_coverage == 1.0 and not report.starved_brick0_symbols

    # Stage 35B regression: M=44 adaptive Brick-0 scaling eliminates symbol starvation & old cap triggers ok=False
    files_44 = [
        (
            f"src/m/mod_{i:02d}.py",
            f"class Mod{i:02d}:\n    def tag_code_{i:02d}(self) -> str:\n        return 'SIG-{i}'\n"
            f"    def weight_val_{i:02d}(self) -> int:\n        return {10 + i}\n",
        )
        for i in range(44)
    ]
    b0_44 = build_balanced_brick0(files_44, repo="m44")
    binder_44 = build_rich_join_table(files_44)
    rep_44 = verify_referential_integrity(b0_44, binder_44, files_44)
    assert rep_44.ok and rep_44.brick0_symbol_coverage == 1.0 and not rep_44.starved_brick0_symbols, f"M=44 adaptive Brick-0 failed: {rep_44}"
    b0_44_starved = build_balanced_brick0(files_44, repo="m44", max_chars=2750)
    rep_44_starved = verify_referential_integrity(b0_44_starved, binder_44, files_44)
    assert not rep_44_starved.ok and len(rep_44_starved.starved_brick0_symbols) > 0, f"Expected starved M=44 detection, got {rep_44_starved}"

    # Verify phantom file detection catches dropped/hallucinated file headers
    bad_report = verify_referential_integrity(b0 + "\n## pkg/ghost.py\n  class Ghost\n", binder, files)
    assert not bad_report.ok and "pkg/ghost.py" in bad_report.phantom_files

    # Verify HeuristicCuratorPolicy matches Cross-Backend Contract §2.1
    curator = HeuristicCuratorPolicy()
    cands = [CuratorCandidate(file_id=fid, content=src) for fid, src in files] + [
        CuratorCandidate(file_id="pkg/tiny.py", content="FLAG = 1\n")
    ]
    dec = curator.rank_and_select(
        prompt="Fix gamma_entry in pkg/gamma.py",
        candidates=cands,
        token_budget=16000,
        open_tabs=["pkg/gamma.py"],
    )
    assert dec.mounted_files[-1][0] == "pkg/gamma.py"
    assert [fid for fid, _ in dec.inline_tail_files] == ["pkg/tiny.py"]
    assert curator.should_fetch_or_evict({"dflash2_survival": 0.2, "qsa_jaccard_churn": 0.8}, ["pkg/gamma.py"])["action"] == "dead_branch_rewind"

    # Verify extract_local_mismatch_window IDE bounce-back helper
    tmp = Path(tempfile.mkdtemp(prefix="kvlink_unit_mismatch_"))
    try:
        (tmp / "mod.py").write_text("def compute(x):\n    y = x + 1\n    return y * 2\n", encoding="utf-8")
        bad_sr = "mod.py\n<<<<<<< SEARCH\ndef compute(x):\n    y = x + 999\n=======\ndef compute(x):\n    y = x + 2\n>>>>>>> REPLACE"
        win = extract_local_mismatch_window(tmp, bad_sr, context_lines=2)
        assert "EXACT CURRENT LINES IN `mod.py`" in win and "y = x + 1" in win
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_kvb3_format_roundtrip_crc_and_fail_closed_checks() -> None:
    # Verify Castagnoli CRC32C against standard RFC 3720 check vector ("123456789" -> 0xE3069283)
    assert crc32c(b"123456789") == 0xE3069283

    tmp = Path(tempfile.mkdtemp(prefix="kvlink_unit_kvb3_"))
    try:
        model_id = hash_identity_tag("Qwen4-35B-A3B-UD-Q6_K_XL")
        primer_h = hash_identity_tag("primer:v1")
        params_h = hash_identity_tag("q8_0:lora=none")
        content_h = hash_identity_tag("alpha.py:v1")

        tok_payload = struct.pack("<4i", 101, 102, 103, 104)
        k_payload = bytes((i * 19 + 3) & 0xFF for i in range(4 * 544))
        v_payload = bytes((i * 29 + 7) & 0xFF for i in range(4 * 544))
        opt_payload = b"extra-future-meta"

        p3 = tmp / "sample.kvb3"
        meta = write_kvb3(
            p3,
            [
                Kvb3SectionSpec(KvbSectionKind.TOKENS, 0xFFFF, 0, 4, 1, 4, tok_payload),
                Kvb3SectionSpec(KvbSectionKind.ATTN_K, 3, 8, 544, 1, 4, k_payload),
                Kvb3SectionSpec(KvbSectionKind.ATTN_V, 3, 8, 544, 1, 4, v_payload),
                Kvb3SectionSpec(999, 0xFFFF, 0, len(opt_payload), 1, 1, opt_payload, flags=SECTION_FLAG_OPTIONAL),
            ],
            n_tokens=4,
            encoding_id=ENCODING_LLAMA_CPP_GGML,
            align_tokens=4,
            orig_pos_offset=512,
            model_arch_id=model_id,
            primer_hash=primer_h,
            params_hash=params_h,
            content_hash=content_h,
        )
        assert meta["bytes"] % KVB3_ALIGN == 0
        assert detect_kvb_format(p3) == "kvb3"

        good_id = KvbIdentity(model_arch_id=model_id, primer_hash=primer_h, params_hash=params_h, encoding_id=ENCODING_LLAMA_CPP_GGML)
        br = read_kvb3(p3, expected_identity=good_id, verify_sections=True)
        assert br.superblock.n_tokens == 4
        assert br.superblock.orig_pos_offset == 512
        assert len(br.sections) == 3  # unknown optional section cleanly skipped!
        assert br.telemetry["skipped_optional_sections"] == 1
        assert br.telemetry["header_crc_ok"] is True
        assert br.telemetry["identity_ok"] is True
        assert br.sections[1].payload == k_payload

        # Fail-closed identity mismatches MUST raise KvbIdentityError
        for bad_id in (
            KvbIdentity(model_arch_id=hash_identity_tag("wrong-model")),
            KvbIdentity(primer_hash=hash_identity_tag("wrong-primer")),
            KvbIdentity(params_hash=hash_identity_tag("wrong-params")),
            KvbIdentity(encoding_id=2),
        ):
            try:
                read_kvb3(p3, expected_identity=bad_id)
                raise AssertionError(f"Expected KvbIdentityError for {bad_id}")
            except KvbIdentityError:
                pass

        # Flipped payload byte MUST fail CRC32C verification
        p_flip = tmp / "flipped.kvb3"
        raw = bytearray(p3.read_bytes())
        raw[br.sections[1].offset + 10] ^= 0x01
        p_flip.write_bytes(raw)
        try:
            read_kvb3(p_flip, expected_identity=good_id, verify_sections=True)
            raise AssertionError("Expected KvbFormatError on flipped payload byte")
        except KvbFormatError:
            pass

        # Truncated file MUST fail closed
        p_trunc = tmp / "trunc.kvb3"
        p_trunc.write_bytes(p3.read_bytes()[:-4096])
        try:
            read_kvb3(p_trunc, expected_identity=good_id)
            raise AssertionError("Expected KvbFormatError on truncated KVB3")
        except KvbFormatError:
            pass

        # Unknown major version MUST fail closed
        p_ver = tmp / "badver.kvb3"
        raw_v = bytearray(p3.read_bytes())
        struct.pack_into("<H", raw_v, 8, 99)
        p_ver.write_bytes(raw_v)
        try:
            read_kvb3(p_ver)
            raise AssertionError("Expected KvbFormatError on unknown major version")
        except KvbFormatError:
            pass

        # KVB1 -> KVB3 conversion round-trip check
        p1 = tmp / "legacy.kvb"
        b1 = bytearray()
        b1.extend(struct.pack("<IIIIIIB", 0x4B564231, 1, 4, 128, 32, 16, 4))
        b1.extend(struct.pack("<Q", 4) + tok_payload)
        b1.extend(struct.pack("<QI", 1, 3))    # attn_layer_ids
        b1.extend(struct.pack("<Qi", 1, 8))    # attn_k_type
        b1.extend(struct.pack("<Qi", 1, 8))    # attn_v_type
        b1.extend(struct.pack("<QQ", 1, 544))  # attn_k_row_bytes
        b1.extend(struct.pack("<QQ", 1, 544))  # attn_v_row_bytes
        b1.extend(struct.pack("<Q", len(k_payload)) + k_payload)
        b1.extend(struct.pack("<Q", len(v_payload)) + v_payload)
        b1.extend(struct.pack("<Q", 0) * 3)    # idx vectors empty
        b1.extend(struct.pack("<Q", 0))        # recr_layer_ids empty
        b1.extend(struct.pack("<Q", 0))        # ple_layer_ids empty
        p1.write_bytes(b1)
        assert detect_kvb_format(p1) == "kvb1"

        p1_conv = tmp / "converted.kvb3"
        kvb1_to_kvb3(p1, p1_conv, model_arch_id=model_id, primer_hash=primer_h, params_hash=params_h, orig_pos_offset=512)
        br_conv = read_kvb3(p1_conv, expected_identity=good_id, verify_sections=True)
        assert br_conv.superblock.n_tokens == 4
        assert br_conv.superblock.orig_pos_offset == 512
        assert br_conv.sections[1].payload == k_payload
        assert br_conv.sections[2].payload == v_payload
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_phase0_nvme_load_telemetry_in_compile_system() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="kvlink_unit_nvme_"))
    try:
        big_code = "\n".join(f"def helper_{i}(x: int) -> int:\n    return x + {i}" for i in range(60))
        w = WorldKernel()
        w.upsert("code:big.py", TableKind.T2_LIVE_CODE, "big.py", big_code)
        fake = FakeDaemonClient()
        comp = CompileSystem(nvme_cache_dir=str(tmp))
        # Cold sync writes cache file
        s1 = comp.sync(w, fake, BinderSystem(), "sys", use_nvme_kvb_cache=True, min_brick_tokens=256)
        assert len(s1["compiled_bricks"]) == 1 and s1["nvme_load_total_bytes"] == 0

        # Fresh world with same content hits NVMe cache and records full Phase 0 telemetry!
        w2 = WorldKernel()
        w2.upsert("code:big.py", TableKind.T2_LIVE_CODE, "big.py", big_code)
        s2 = comp.sync(w2, fake, BinderSystem(), "sys", use_nvme_kvb_cache=True, min_brick_tokens=256)
        assert len(s2["nvme_loaded_bricks"]) == 1
        rec = s2["nvme_loaded_bricks"][0]
        assert rec["bytes"] == 112 and s2["nvme_load_total_bytes"] == 112
        assert rec["load_ms"] == 1.25 and s2["nvme_load_total_ms"] == 1.25
        assert rec["read_ms"] == 1.1 and rec["verify_ms"] == 0.15
        assert rec["io_mode"] == "pread" and rec["brick_format"] == "kvb3"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_cli_library_and_kvb3_parity() -> None:
    """Verify `python3 -m kvlink library|kvb` CLI 1:1 parity with StudioKernel pinned libraries & KVB3 checks."""
    import io
    from contextlib import redirect_stdout
    from kvlink.cli import main as cli_main
    from kvlink.studio.kernel import StudioKernel

    tmp_ws = Path(tempfile.mkdtemp(prefix="kvlink_unit_cli_ws_"))
    tmp_state = Path(tempfile.mkdtemp(prefix="kvlink_unit_cli_state_"))
    try:
        (tmp_ws / "docs").mkdir(parents=True)
        (tmp_ws / "docs" / "spec.md").write_text("# Spec\nKVLink KVB3 read-only pinned library.\n", encoding="utf-8")
        (tmp_ws / "core.py").write_text("VALUE = 42\ndef run(): return VALUE\n", encoding="utf-8")

        def run_cli(argv: List[str]) -> tuple[int, Dict[str, Any]]:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(argv)
            return rc, json.loads(buf.getvalue())

        # 1. Fail closed without --confirm-one-time-write
        rc_fail, out_fail = run_cli([
            "library", "pin", "--name", "Core Specs", "--paths", "docs", "core.py",
            "--workspace", str(tmp_ws), "--state-dir", str(tmp_state), "--json",
        ])
        assert rc_fail == 2 and out_fail["ok"] is False

        # 2. Pin cleanly via CLI -> StudioKernel MUST see exact sealed_readonly pack!
        rc_pin, out_pin = run_cli([
            "library", "pin", "--name", "Core Specs", "--paths", "docs", "core.py",
            "--note", "Static architecture docs", "--confirm-one-time-write",
            "--workspace", str(tmp_ws), "--state-dir", str(tmp_state), "--json",
        ])
        assert rc_pin == 0 and out_pin["ok"] is True
        pack_id = out_pin["library"]["id"]
        assert out_pin["library"]["file_count"] == 2
        assert out_pin["library"]["ongoing_read_wear_bytes"] == 0

        kernel = StudioKernel(tmp_ws, state_dir=tmp_state, auto_persist=True)
        s_libs = kernel.list_pinned_libraries()
        assert s_libs["total_pinned_packs"] == 1
        assert s_libs["libraries"][0]["id"] == pack_id
        assert s_libs["libraries"][0]["drift_status"] == "sealed_readonly"
        assert s_libs["libraries"][0]["source_sha256"] == out_pin["library"]["source_sha256"]

        # 3. CLI library verify passes when clean, fails closed when source drifts!
        rc_v1, out_v1 = run_cli(["library", "verify", pack_id, "--workspace", str(tmp_ws), "--state-dir", str(tmp_state), "--json"])
        assert rc_v1 == 0 and out_v1["ok"] is True

        (tmp_ws / "core.py").write_text("VALUE = 999\ndef run(): return VALUE\n", encoding="utf-8")
        rc_v2, out_v2 = run_cli(["library", "verify", pack_id, "--workspace", str(tmp_ws), "--state-dir", str(tmp_state), "--json"])
        assert rc_v2 == 2 and out_v2["ok"] is False
        assert out_v2["manifest_checks"][0]["drift_status"] == "stale_source_changed"
        assert kernel.list_pinned_libraries()["libraries"][0]["drift_status"] == "stale_source_changed"

        # 4. CLI kvb convert + inspect + verify (pass + fail-closed on wrong model-id)
        p1 = tmp_state / "cli_legacy.kvb"
        tok_payload = struct.pack("<4i", 1, 2, 3, 4)
        k_payload = bytes((i * 7 + 1) & 0xFF for i in range(4 * 544))
        v_payload = bytes((i * 11 + 2) & 0xFF for i in range(4 * 544))
        b1 = bytearray()
        b1.extend(struct.pack("<IIIIIIB", 0x4B564231, 1, 4, 128, 32, 16, 4))
        b1.extend(struct.pack("<Q", 4) + tok_payload)
        b1.extend(struct.pack("<QI", 1, 3))
        b1.extend(struct.pack("<Qi", 1, 8))
        b1.extend(struct.pack("<Qi", 1, 8))
        b1.extend(struct.pack("<QQ", 1, 544))
        b1.extend(struct.pack("<QQ", 1, 544))
        b1.extend(struct.pack("<Q", len(k_payload)) + k_payload)
        b1.extend(struct.pack("<Q", len(v_payload)) + v_payload)
        b1.extend(struct.pack("<Q", 0) * 5)
        p1.write_bytes(b1)

        p3 = tmp_state / "cli_out.kvb3"
        rc_c, out_c = run_cli(["kvb", "convert", str(p1), str(p3), "--model-id", "Qwen4-35B", "--orig-pos-offset", "512", "--json"])
        assert rc_c == 0 and out_c["ok"] is True

        rc_i, out_i = run_cli(["kvb", "inspect", str(p3), "--json"])
        assert rc_i == 0 and out_i["format"] == "kvb3" and out_i["orig_pos_offset"] == 512

        rc_ok, out_ok = run_cli(["kvb", "verify", str(p3), "--model-id", "Qwen4-35B", "--json"])
        assert rc_ok == 0 and out_ok["ok"] is True

        rc_bad, out_bad = run_cli(["kvb", "verify", str(p3), "--model-id", "WrongModel", "--json"])
        assert rc_bad == 2 and out_bad["ok"] is False

        # 5. Unpin cleanly
        rc_u, out_u = run_cli(["library", "unpin", pack_id, "--workspace", str(tmp_ws), "--state-dir", str(tmp_state), "--json"])
        assert rc_u == 0 and out_u["deleted_id"] == pack_id and out_u["remaining"] == 0
    finally:
        shutil.rmtree(tmp_ws, ignore_errors=True)
        shutil.rmtree(tmp_state, ignore_errors=True)


def test_kvb3_idx_k_first_token_primer_hash_and_require_identity() -> None:
    """Verify Mythos v1.1 KVB3 wire alignments: contiguous IDX_K-first, token primer_hash, and strict require_identity."""
    import io
    from contextlib import redirect_stdout
    from kvlink.cli import main as cli_main

    # 1. Token-level primer_hash sensitivity (tokenizer, chat prefix, token IDs, alignment)
    ph1 = compute_token_primer_hash("canon:code_py:v1", tokenizer_sha="tok_v1", primer_token_ids=[10, 20, 30], align_tokens=64)
    ph2 = compute_token_primer_hash("canon:code_py:v1", tokenizer_sha="tok_v1", primer_token_ids=[10, 20, 30], align_tokens=64)
    ph_tok = compute_token_primer_hash("canon:code_py:v1", tokenizer_sha="tok_v2", primer_token_ids=[10, 20, 30], align_tokens=64)
    ph_chat = compute_token_primer_hash("canon:code_py:v1", tokenizer_sha="tok_v1", primer_token_ids=[10, 20, 30], chat_prefix_token_ids=[1], align_tokens=64)
    assert ph1 == ph2 and len(ph1) == 16
    assert ph1 != ph_tok and ph1 != ph_chat

    tmp = Path(tempfile.mkdtemp(prefix="kvlink_unit_idxk_"))
    try:
        model_id = hash_identity_tag("Qwen4-35B-A3B")
        params_h = hash_identity_tag("q8_0:none")
        tok_pay = struct.pack("<4i", 10, 20, 30, 40)
        k_pay = bytes((i * 5 + 1) & 0xFF for i in range(4 * 544))
        v_pay = bytes((i * 7 + 2) & 0xFF for i in range(4 * 544))
        idx_pay_l3 = bytes((i * 11 + 3) & 0xFF for i in range(4 * 272))
        idx_pay_l7 = bytes((i * 13 + 7) & 0xFF for i in range(4 * 272))

        # Write KVB1 with 2 layers (3, 7) and convert -> kvb1_to_kvb3 MUST emit contiguous IDX_K-first!
        p1 = tmp / "two_layer.kvb"
        b1 = bytearray()
        b1.extend(struct.pack("<IIIIIIB", 0x4B564231, 1, 4, 128, 32, 16, 4))
        b1.extend(struct.pack("<Q", 4) + tok_pay)
        b1.extend(struct.pack("<QII", 2, 3, 7))
        b1.extend(struct.pack("<Qii", 2, 8, 8))
        b1.extend(struct.pack("<Qii", 2, 8, 8))
        b1.extend(struct.pack("<QQQ", 2, 544, 544))
        b1.extend(struct.pack("<QQQ", 2, 544, 544))
        b1.extend(struct.pack("<Q", len(k_pay)) + k_pay)
        b1.extend(struct.pack("<Q", len(k_pay)) + k_pay)
        b1.extend(struct.pack("<Q", len(v_pay)) + v_pay)
        b1.extend(struct.pack("<Q", len(v_pay)) + v_pay)
        b1.extend(struct.pack("<QII", 2, 3, 7))
        b1.extend(struct.pack("<Qii", 2, 8, 8))
        b1.extend(struct.pack("<QQQ", 2, 272, 272))
        b1.extend(struct.pack("<Q", len(idx_pay_l3)) + idx_pay_l3)
        b1.extend(struct.pack("<Q", len(idx_pay_l7)) + idx_pay_l7)
        b1.extend(struct.pack("<Q", 0))  # recr
        b1.extend(struct.pack("<Q", 0))  # ple
        p1.write_bytes(b1)

        p3 = tmp / "two_layer.kvb3"
        kvb1_to_kvb3(p1, p3, model_arch_id=model_id, primer_hash=ph1, params_hash=params_h, orig_pos_offset=512)

        # require_identity=True MUST fail closed on None or partial identity!
        for bad_id in (None, KvbIdentity(model_arch_id=model_id)):
            try:
                read_kvb3(p3, expected_identity=bad_id, require_identity=True)
                raise AssertionError(f"Expected KvbIdentityError for require_identity with {bad_id}")
            except KvbIdentityError:
                pass

        full_id = KvbIdentity(model_arch_id=model_id, primer_hash=ph1, params_hash=params_h, encoding_id=ENCODING_LLAMA_CPP_GGML)
        br = read_kvb3(p3, expected_identity=full_id, require_identity=True)
        # Verify section ordering is TOKENS -> IDX_K(3) -> IDX_K(7) -> ATTN_K(3) -> ATTN_K(7) -> ATTN_V(3) -> ATTN_V(7)
        kinds_layers = [(int(s.kind), int(s.layer)) for s in br.sections]
        assert kinds_layers == [
            (int(KvbSectionKind.TOKENS), 0xFFFF),
            (int(KvbSectionKind.IDX_K), 3),
            (int(KvbSectionKind.IDX_K), 7),
            (int(KvbSectionKind.ATTN_K), 3),
            (int(KvbSectionKind.ATTN_K), 7),
            (int(KvbSectionKind.ATTN_V), 3),
            (int(KvbSectionKind.ATTN_V), 7),
        ], f"Unexpected KVB3 section order: {kinds_layers}"
        rng = find_contiguous_idx_k_range(br)
        assert rng is not None and rng[2] == [3, 7] and rng[1] == 2 * KVB3_ALIGN

        # CLI verify --require-identity fails without full 4-tuple, passes with full 4-tuple
        def run_cli(argv: List[str]) -> tuple[int, Dict[str, Any]]:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(argv)
            return rc, json.loads(buf.getvalue())

        rc_fail, _ = run_cli(["kvb", "verify", str(p3), "--require-identity", "--json"])
        assert rc_fail == 2
        rc_ok, out_ok = run_cli([
            "kvb", "verify", str(p3), "--require-identity",
            "--model-id", model_id.hex(), "--primer-hash", ph1.hex(),
            "--params-hash", params_h.hex(), "--encoding-id", "1", "--json",
        ])
        assert rc_ok == 0 and out_ok["ok"] is True
        rc_ins, out_ins = run_cli(["kvb", "inspect", str(p3), "--json"])
        assert rc_ins == 0 and out_ins["idx_k_contiguous_range"]["layers"] == [3, 7]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_daemon_fail_closed_reader_n_ctx_and_writer_ctx_64k() -> None:
    """Verify #196 zero-truncation guard in kvlink_daemon.cpp & client.py:
    - Never silently shrink avail below max_new (65536 hard floor).
    - Fail closed when prompt_tokens + max_new + 16 > reader_n_ctx across all 3 generation ops.
    - Default writer_ctx / writer_n_ctx >= 65536 so large 37k+ repo bricks never clip."""
    import inspect
    from kvlink.client import KVLinkDaemonClient

    sig = inspect.signature(KVLinkDaemonClient.__init__)
    assert int(sig.parameters["writer_ctx"].default) >= 65536

    daemon_cpp = (ROOT / "backends" / "llama_cpp" / "daemon" / "kvlink_daemon.cpp").read_text(encoding="utf-8")
    assert "int32_t writer_n_ctx   = 65536;" in daemon_cpp
    assert daemon_cpp.count("required_n_ctx > (int64_t) reader_n_ctx") == 3
    assert daemon_cpp.count("const int32_t avail = max_new;") == 3
    assert "std::max(64, std::min(max_new" not in daemon_cpp


def main() -> None:
    tests = [
        test_salsa_early_cutoff_and_stale_propagation,
        test_engine_law5_min_brick_tokens_routing,
        test_token_budgeted_pager,
        test_workspace_file_watcher,
        test_server_law6_auto_compaction_and_64k_http_guard,
        test_resident_directory_sync_and_http_endpoints,
        test_h2_rich_join_table_and_h6_cohesive_packer,
        test_law9_balanced_brick0_integrity_and_curator_policy,
        test_kvb3_format_roundtrip_crc_and_fail_closed_checks,
        test_phase0_nvme_load_telemetry_in_compile_system,
        test_cli_library_and_kvb3_parity,
        test_kvb3_idx_k_first_token_primer_hash_and_require_identity,
        test_daemon_fail_closed_reader_n_ctx_and_writer_ctx_64k,
    ]
    for fn in tests:
        fn()
        print(f"  [PASS] {fn.__name__}")
    print(f"ALL {len(tests)}/{len(tests)} KVLINK UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()

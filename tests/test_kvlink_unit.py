#!/usr/bin/env python3
"""Zero-GPU unit test suite for KVLink v0.3 (WorldKernel, Salsa Early Cutoff, Law #5/#6, Watcher, Server Auto-Compaction & 64k Guard)."""
from __future__ import annotations

import json
import shutil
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

    # Body-only edit in a.py must trigger Salsa early cutoff (schema_dirty stays False!)
    _, inv = w.upsert("code:a.py", TableKind.T2_LIVE_CODE, "a.py", "def f(x: int) -> int:\n    return x + 2\n")
    assert not inv and not w.schema_dirty and w.early_cutoffs == 1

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
    report = verify_referential_integrity(b0, binder, files)
    assert report.ok, f"Expected clean integrity report, got {report}"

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
    ]
    for fn in tests:
        fn()
        print(f"  [PASS] {fn.__name__}")
    print(f"ALL {len(tests)}/{len(tests)} KVLINK UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()

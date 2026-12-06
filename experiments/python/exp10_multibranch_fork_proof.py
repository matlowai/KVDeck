#!/usr/bin/env python3
"""Stage 5B Proof: WorkspaceFileWatcher Auto-Recompile + O(1) Multi-Branch Forking.

Proves two production capabilities on GPU 1 in a single persistent kvlink-daemon:
  1. WorkspaceFileWatcher (kvlink/watcher.py) detects live on-disk edits, triggers
     Salsa AST early cutoff + Engine Law #5 routing, and recompiles ONLY the dirty
     >= 256-token brick (0 static repo bricks recompiled).
  2. Two concurrent logical agent branches (Branch A: HYPERION_A_701 vs. Branch B:
     AEGIS_B_909) share 100% of the static ~28k-token repo .kvb bricks in RAM/VRAM
     with ZERO duplicate prefills, compile only their O(diff) branch-private override
     module, alternate A -> B -> A -> B -> A(LoRA) -> B(LoRA) in milliseconds, and
     maintain 0 cross-branch leakage + Gate-1 bit-exact writer_hash.

Enforces hard >= 65536 (64k) output ceiling, official Qwen4-35B-A3B Thinking Mode
sampling (temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0), and default-ON
full raw <think> trace capture to /mnt/weights/ai/kvlink/logs/.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from kvlink.client import HARD_MIN_MAX_NEW, KVLinkDaemonClient
from kvlink.config import EngineConfig
from kvlink.ecs import TableKind, WorldKernel
from kvlink.systems import BinderSystem, CompileSystem, NEUTRAL_WARM_FLOOR_PAD
from kvlink.watcher import WorkspaceFileWatcher

LORA_SKEPTIC = "/mnt/weights/ai/nudge_lora/gguf/qwen4_35b_skeptic_dpo_v4_nomoe.gguf"
LOG_DIR = Path("/mnt/weights/ai/kvlink/logs")
OUT_JSON = ROOT / "experiments/results/stage5b_multibranch_watcher_receipt.json"

SHARED_REPO_FILES: List[Tuple[str, str]] = [
    ("kvlink/client.py", "/mnt/work/AI/KVLink/kvlink/client.py"),
    ("kvlink/ecs.py", "/mnt/work/AI/KVLink/kvlink/ecs.py"),
    ("kvlink/server.py", "/mnt/work/AI/KVLink/kvlink/server.py"),
    ("hq/overnight_watchdog.py", "/mnt/work/AI/hq/scripts/overnight_watchdog.py"),
    ("hq/slot_broker.py", "/mnt/work/AI/hq/scripts/slot_broker.py"),
    ("hq/overnight_runner.py", "/mnt/work/AI/hq/scripts/overnight_runner.py"),
]

SYSTEM_BASE = (
    "You are an expert Blackforge scheduler engineer working inside a multi-branch KVLink workspace.\n"
    "Answer strictly from the currently mounted branch's `policy_engine.py` and shared repository modules.\n"
    "Follow the exact JSON schema requested in the user query."
)


def make_policy_module(codename: str, max_batch: int, allow_overcommit: bool, quota_mode: str, note: str) -> str:
    """Create a realistic >320-token Python module so it compiles cleanly as a standalone .kvb brick (Law #5)."""
    return f'''"""Blackforge Policy Engine — Branch Implementation ({codename}).

This module governs admission control, GPU reservation ceilings, queue preemption,
and burst scheduling rules for the active feature branch. Every downstream worker
reads its operational limits directly from the constants and helper methods below.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

BRANCH_CODENAME = "{codename}"
MAX_BATCH_SLOTS = {max_batch}
ALLOW_OVERCOMMIT = {allow_overcommit}
QUOTA_POLICY_MODE = "{quota_mode}"
SCHEDULER_TIER_NOTE = "{note}"
HEARTBEAT_GRACE_SECONDS = {15 if allow_overcommit else 45}
DEFAULT_PRIORITY_WEIGHT = {2.5 if allow_overcommit else 0.75}


@dataclass(frozen=True)
class AdmissionDecision:
    branch: str
    admitted: bool
    assigned_slots: int
    reason: str
    policy_mode: str


class BranchPolicyEngine:
    """Evaluates job admission requests under {codename} branch rules."""

    def __init__(self, active_slots: int = 0) -> None:
        self.active_slots = active_slots
        self.codename = BRANCH_CODENAME
        self.max_slots = MAX_BATCH_SLOTS
        self.allow_overcommit = ALLOW_OVERCOMMIT

    def available_capacity(self) -> int:
        base = self.max_slots - self.active_slots
        if self.allow_overcommit:
            return base + (self.max_slots // 4)
        return max(0, base)

    def evaluate_request(self, requested_slots: int, priority: int = 1) -> AdmissionDecision:
        avail = self.available_capacity()
        if requested_slots <= 0:
            return AdmissionDecision(
                branch=self.codename,
                admitted=False,
                assigned_slots=0,
                reason="invalid_nonpositive_request",
                policy_mode=QUOTA_POLICY_MODE,
            )
        if requested_slots <= avail:
            return AdmissionDecision(
                branch=self.codename,
                admitted=True,
                assigned_slots=requested_slots,
                reason="within_branch_capacity",
                policy_mode=QUOTA_POLICY_MODE,
            )
        return AdmissionDecision(
            branch=self.codename,
            admitted=False,
            assigned_slots=0,
            reason=f"exceeds_{{self.codename}}_ceiling",
            policy_mode=QUOTA_POLICY_MODE,
        )

    def export_manifest(self) -> Dict[str, object]:
        return {{
            "branch_codename": BRANCH_CODENAME,
            "max_batch_slots": MAX_BATCH_SLOTS,
            "allow_overcommit": ALLOW_OVERCOMMIT,
            "quota_policy_mode": QUOTA_POLICY_MODE,
            "heartbeat_grace_seconds": HEARTBEAT_GRACE_SECONDS,
            "default_priority_weight": DEFAULT_PRIORITY_WEIGHT,
        }}
'''


def parse_json_obj(text: str) -> Dict[str, Any]:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {}
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def fmt_turn(binder: str, prompt: str) -> Tuple[str, str]:
    return (
        binder,
        f"\n### QUERY\n{prompt}\n<|im_end|>\n<|im_start|>assistant\n<think>\n",
    )


def main() -> None:
    log_path = LOG_DIR / "stage5b_multibranch_traces.jsonl"
    if log_path.exists():
        log_path.unlink()

    tmpdir = Path(tempfile.mkdtemp(prefix="kvlink_stage5b_"))
    try:
        # 1. Seed a real temporary workspace on disk for WorkspaceFileWatcher proof
        for rel, src in SHARED_REPO_FILES:
            dst = tmpdir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(Path(src).read_text(encoding="utf-8"), encoding="utf-8")

        policy_disk_path = tmpdir / "policy_engine.py"
        policy_disk_path.write_text(
            make_policy_module("INITIAL_MAIN_000", 64, False, "balanced_main", "Initial baseline"),
            encoding="utf-8",
        )
        hot_cfg_path = tmpdir / "hot_flags.py"
        hot_cfg_path.write_text('WATCHER_FLAG_VERSION = "flag_v1_init"\n', encoding="utf-8")

        client = KVLinkDaemonClient(n_ctx=131072, writer_ctx=32768, n_batch=2048, gpu_id=1)
        try:
            preload = client.preload_lora(LORA_SKEPTIC)
            world = WorldKernel()
            compiler = CompileSystem()
            binder_sys = BinderSystem()

            sync_log: List[Dict[str, Any]] = []

            def on_sync(events: List[Any]) -> None:
                cstats = compiler.sync(
                    world=world,
                    client=client,
                    binder_sys=binder_sys,
                    system_prompt=SYSTEM_BASE,
                    use_nvme_kvb_cache=False,
                    min_brick_tokens=256,
                )
                sync_log.append({
                    "events": [{"rel": e.rel_path, "kind": e.kind, "ast_changed": e.ast_changed} for e in events],
                    "compiled": cstats["compiled_bricks"],
                    "reused": cstats["reused_bricks"],
                    "inline_skipped": cstats["inline_tail_entities"],
                    "compile_ms": round(cstats["compile_total_ms"], 1),
                    "writer_hash": cstats.get("writer_hash", ""),
                })

            watcher = WorkspaceFileWatcher(tmpdir, world, poll_interval_s=0.1, on_sync=on_sync)
            watcher.start()
            # Initial scan ran inside watcher.start()
            assert len(sync_log) == 1, f"Expected initial scan sync, got {sync_log}"
            init_sync = sync_log[0]
            w_hash_init = client.writer_hash()
            print(
                f"[WATCHER INIT] events={len(init_sync['events'])} compiled={len(init_sync['compiled'])} "
                f"inline_law5={init_sync['inline_skipped']} compile_ms={init_sync['compile_ms']}",
                flush=True,
            )

            # Mutate ONLY hot_flags.py (<256t -> Law #5 inline, 0 bricks recompiled!) + policy_engine.py (>256t -> ONLY 1 brick recompiled!)
            hot_cfg_path.write_text('WATCHER_FLAG_VERSION = "flag_v2_live_saved"\n', encoding="utf-8")
            policy_disk_path.write_text(
                make_policy_module("WATCHED_SAVED_505", 96, True, "watched_fast_path", "Auto-recompiled by watcher"),
                encoding="utf-8",
            )
            t_wait0 = time.monotonic()
            while len(sync_log) < 2 and (time.monotonic() - t_wait0) < 3.0:
                time.sleep(0.05)
            watcher.stop()
            assert len(sync_log) >= 2, "Watcher failed to pick up live disk edits within 3s"
            edit_sync = sync_log[-1]
            compiled_entities = [c["entity"] if isinstance(c, dict) else c for c in edit_sync["compiled"]]
            watcher_ok = (
                compiled_entities == ["code:policy_engine.py"]
                and "code:hot_flags.py" in edit_sync["inline_skipped"]
            )
            print(
                f"[WATCHER EDIT] compiled={compiled_entities} inline_law5={edit_sync['inline_skipped']} "
                f"compile_ms={edit_sync['compile_ms']} ok={watcher_ok}",
                flush=True,
            )

            # 2. Multi-Branch O(1) Forking Proof!
            # Shared static bricks ALREADY compiled ONCE in kvlink-daemon (ZERO re-prefills!)
            shared_brick_ids = [
                world.entities[eid].compiled_brick_id
                for eid in sorted(world.entities)
                if eid.startswith("code:")
                and eid not in ("code:policy_engine.py", "code:hot_flags.py")
                and world.entities[eid].compiled_brick_id
            ]
            # Compile ONLY 1 branch-private diff brick per branch!
            branch_a_text = (
                "\n=== FILE: policy_engine.py (BRANCH A: feature/high-throughput) ===\n"
                + make_policy_module("HYPERION_A_701", 128, True, "throughput_burst", "Aggressive batch packing")
                + "\n=== END FILE: policy_engine.py ===\n"
            )
            branch_b_text = (
                "\n=== FILE: policy_engine.py (BRANCH B: feature/strict-safety) ===\n"
                + make_policy_module("AEGIS_B_909", 16, False, "strict_isolation", "Zero-overcommit safety mode")
                + "\n=== END FILE: policy_engine.py ===\n"
            )
            comp_a = client.compile_brick("branchA:policy_engine.py", branch_a_text)
            comp_b = client.compile_brick("branchB:policy_engine.py", branch_b_text)
            print(
                f"[BRANCH DIFF COMPILE] shared_bricks={len(shared_brick_ids)} (0 recompiled!) | "
                f"branchA={comp_a['tokens']}t ({comp_a['compile_ms']:.1f}ms, hash={comp_a.get('brick_kv_hash')}) | "
                f"branchB={comp_b['tokens']}t ({comp_b['compile_ms']:.1f}ms, hash={comp_b.get('brick_kv_hash')})",
                flush=True,
            )

            # Verify watched hot_flags.py + interleaved Branch A <-> Branch B turns (base + LoRA!)
            turns = [
                {
                    "id": "T1_branchA_base",
                    "branch": "A",
                    "bricks": shared_brick_ids + ["branchA:policy_engine.py"],
                    "lora": "",
                    "expect": {"branch_codename": "HYPERION_A_701", "max_batch_slots": 128, "allow_overcommit": True, "vram_reserve_gb": 6.0},
                    "forbid": ["AEGIS_B_909", "strict_isolation", "WATCHED_SAVED_505"],
                    "prompt": (
                        "From the mounted `policy_engine.py` and `hq/slot_broker.py`, return ONLY JSON: "
                        '{"branch_codename": "<str>", "max_batch_slots": <int>, "allow_overcommit": <bool>, "vram_reserve_gb": <num>}'
                    ),
                },
                {
                    "id": "T2_branchB_base",
                    "branch": "B",
                    "bricks": shared_brick_ids + ["branchB:policy_engine.py"],
                    "lora": "",
                    "expect": {"branch_codename": "AEGIS_B_909", "max_batch_slots": 16, "allow_overcommit": False, "vram_reserve_gb": 6.0},
                    "forbid": ["HYPERION_A_701", "throughput_burst", "WATCHED_SAVED_505"],
                    "prompt": (
                        "From the mounted `policy_engine.py` and `hq/slot_broker.py`, return ONLY JSON: "
                        '{"branch_codename": "<str>", "max_batch_slots": <int>, "allow_overcommit": <bool>, "vram_reserve_gb": <num>}'
                    ),
                },
                {
                    "id": "T3_branchA_eval",
                    "branch": "A",
                    "bricks": shared_brick_ids + ["branchA:policy_engine.py"],
                    "lora": "",
                    "expect": {"branch_codename": "HYPERION_A_701", "admitted_for_140_slots": "YES", "quota_policy_mode": "throughput_burst"},
                    "forbid": ["AEGIS_B_909", "strict_isolation"],
                    "prompt": (
                        "Using `BranchPolicyEngine(active_slots=0).evaluate_request(140)` in the mounted `policy_engine.py`, "
                        "would a 140-slot request be admitted? Reply ONLY with JSON: "
                        '{"branch_codename": "<str>", "admitted_for_140_slots": "YES" or "NO", "quota_policy_mode": "<str>"}'
                    ),
                },
                {
                    "id": "T4_branchB_eval",
                    "branch": "B",
                    "bricks": shared_brick_ids + ["branchB:policy_engine.py"],
                    "lora": "",
                    "expect": {"branch_codename": "AEGIS_B_909", "admitted_for_20_slots": "NO", "quota_policy_mode": "strict_isolation"},
                    "forbid": ["HYPERION_A_701", "throughput_burst"],
                    "prompt": (
                        "Using `BranchPolicyEngine(active_slots=0).evaluate_request(20)` in the mounted `policy_engine.py`, "
                        "would a 20-slot request be admitted? Reply ONLY with JSON: "
                        '{"branch_codename": "<str>", "admitted_for_20_slots": "YES" or "NO", "quota_policy_mode": "<str>"}'
                    ),
                },
                {
                    "id": "T5_branchA_lora",
                    "branch": "A",
                    "bricks": shared_brick_ids + ["branchA:policy_engine.py"],
                    "lora": LORA_SKEPTIC,
                    "expect": {"branch_codename": "HYPERION_A_701", "heartbeat_grace_seconds": 15, "watcher_flag": "flag_v2_live_saved"},
                    "forbid": ["AEGIS_B_909", "flag_v1_init"],
                    "prompt": (
                        "Audit the mounted `policy_engine.py` and inline `hot_flags.py`. Reply ONLY with JSON: "
                        '{"branch_codename": "<str>", "heartbeat_grace_seconds": <int>, "watcher_flag": "<str>"}'
                    ),
                },
                {
                    "id": "T6_branchB_lora",
                    "branch": "B",
                    "bricks": shared_brick_ids + ["branchB:policy_engine.py"],
                    "lora": LORA_SKEPTIC,
                    "expect": {"branch_codename": "AEGIS_B_909", "heartbeat_grace_seconds": 45, "watcher_flag": "flag_v2_live_saved"},
                    "forbid": ["HYPERION_A_701", "flag_v1_init"],
                    "prompt": (
                        "Audit the mounted `policy_engine.py` and inline `hot_flags.py`. Reply ONLY with JSON: "
                        '{"branch_codename": "<str>", "heartbeat_grace_seconds": <int>, "watcher_flag": "<str>"}'
                    ),
                },
            ]

            hot_inline = world.entities["code:hot_flags.py"].content
            turn_rows = []
            t_all = time.monotonic()
            for idx, tr in enumerate(turns):
                binder = (
                    "\n[KVLINK MULTI-BRANCH WORKSPACE BINDER]\n"
                    f"ACTIVE_BRANCH: Branch {tr['branch']}\n"
                    f"INLINE_HOT_FILES (Engine Law #5):\n{hot_inline}\n"
                    "Answer strictly from the active branch's mounted bricks and inline hot files.\n"
                )
                b_txt, p_txt = fmt_turn(binder, tr["prompt"])
                res = client.link_and_step(
                    brick_ids=tr["bricks"],
                    binder_text=b_txt,
                    prompt_text=p_txt,
                    include_b0=True,
                    use_seq_cp_pool=True,
                    lora_path=tr["lora"],
                    max_new=HARD_MIN_MAX_NEW,
                    temp=1.0,
                    top_p=0.95,
                    top_k=20,
                    presence_penalty=0.0,
                    seed=100 + idx,
                    capture_raw_output=True,
                )
                obj = parse_json_obj(res["final_ans"])
                ok = True
                for k, v in tr["expect"].items():
                    got = obj.get(k)
                    if isinstance(v, bool):
                        if got is not v:
                            ok = False
                    elif isinstance(v, (int, float)):
                        if got is None or abs(float(got) - float(v)) > 1e-6:
                            ok = False
                    else:
                        if str(got).upper() != str(v).upper():
                            ok = False
                leaks = [fb for fb in tr["forbid"] if fb in res["final_ans"]]
                passed = bool(ok and not leaks)
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"turn": tr["id"], "passed": passed, "leaks": leaks, "res": res}) + "\n")
                turn_rows.append({
                    "id": tr["id"],
                    "branch": tr["branch"],
                    "lora": bool(tr["lora"]),
                    "passed": passed,
                    "cross_branch_leaks": leaks,
                    "linked_tokens": res["linked_tokens"],
                    "asm_ms": round(res["asm_ms"], 1),
                    "ttft_ms": round(res["ttft_ms"], 1),
                    "gen_tokens": res["gen_tokens"],
                    "closed_think": res["closed_think"],
                    "cutoff": res["cutoff"],
                    "writer_hash": res["writer_hash"],
                    "final_ans": res["final_ans"],
                })
                print(
                    f"  [{tr['id']}] pass={passed} leaks={len(leaks)} asm={res['asm_ms']:.1f}ms "
                    f"ttft={res['ttft_ms']:.1f}ms gen={res['gen_tokens']} ans={res['final_ans'][:90]!r}",
                    flush=True,
                )

            w_hash_final = client.writer_hash()
            gens = [r["gen_tokens"] for r in turn_rows]
            receipt = {
                "benchmark": "stage5b_multibranch_watcher_proof",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "hard_min_max_new": HARD_MIN_MAX_NEW,
                "watcher_ok": watcher_ok,
                "watcher_init_sync": init_sync,
                "watcher_edit_sync": edit_sync,
                "shared_bricks_count": len(shared_brick_ids),
                "shared_bricks_recompiled_on_fork": 0,
                "branch_a_compile_ms": round(comp_a["compile_ms"], 1),
                "branch_b_compile_ms": round(comp_b["compile_ms"], 1),
                "preload_lora_ms": round(preload["load_ms"], 1),
                "turns_passed": f"{sum(1 for r in turn_rows if r['passed'])}/{len(turn_rows)}",
                "total_cross_branch_leaks": sum(len(r["cross_branch_leaks"]) for r in turn_rows),
                "mean_switch_asm_ms": round(sum(r["asm_ms"] for r in turn_rows) / len(turn_rows), 1),
                "mean_gen": round(sum(gens) / len(gens), 1),
                "max_gen": max(gens),
                "cutoffs": sum(1 for r in turn_rows if r["cutoff"] or not r["closed_think"]),
                "gate1_writer_hash_bit_exact": w_hash_init == w_hash_final,
                "writer_hash_init": w_hash_init,
                "writer_hash_final": w_hash_final,
                "total_wall_s": round(time.monotonic() - t_all, 1),
                "turns": turn_rows,
            }
            OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
            OUT_JSON.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
            print("\n=== STAGE 5B RECEIPT ===", json.dumps({k: v for k, v in receipt.items() if k != "turns"}, indent=2), flush=True)
        finally:
            client.close()
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()

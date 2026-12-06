#!/usr/bin/env python3
"""Experiment 6: Live GPU 1 Showdown — Non-Turn-Based KVLink ECS Engine vs. Append-Only Tape.

Tests:
  1. Multi-table Relational Attention Database (T0 Schema >= 512t, T1 Reference Spec + real HQ/Orithra
     codebase background ~18k tok, T2 Live Code, T3 Working Memory / Latest Test, T4 Trajectory).
  2. Salsa-style incremental compilation with early cutoff (body edit never rebuilds T0 Brick 0)
     and automatic [STALE_SINCE_REV_N] dirty propagation into the Back Join-Table Linkage Binder.
  3. Live multi-tick mutations (Tick 1 -> Tick 2 -> Tick 3) with deleted canaries and overwritten test logs.
  4. Ablation (Tick 4): Tick 3 WITHOUT Back Join-Table Binder + per-table Lightning Indexer hit telemetry.
  5. Dual-Context Gate-1 Isolation (Tick 5): Query-side 36.9 MiB dpo_v4_nomoe LoRA on reader_ctx while
     verifying writer_ctx base KV span hash stays bit-exact (0 contamination).
  6. Head-to-Head vs. Traditional Append-Only Turn-Based Tape (Tick 6): Context growth, latency, and
     stale-canary leakage comparison on the exact same GPU 1 and hard 64k (65536) output ceiling.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kvlink import HARD_MIN_MAX_NEW, KVLinkDaemonClient, KVLinkEngine, TableKind

LORA_DPO_NOMOE = "/mnt/weights/ai/nudge_lora/gguf/qwen4_35b_skeptic_dpo_v4_nomoe.gguf"
OUT_JSON = Path("/mnt/work/AI/KVLink/experiments/results/exp6_split_plane_ecs_gpu1.json")

# Real Blackforge HQ files loaded as realistic T1_REFERENCE background (~16k-20k tok)
BG_FILES = [
    ("ref:hq_slot_broker", "hq/slot_broker.py", Path("/mnt/work/AI/hq/scripts/slot_broker.py")),
    ("ref:hq_watchdog", "hq/overnight_watchdog.py", Path("/mnt/work/AI/hq/scripts/overnight_watchdog.py")),
    ("ref:hq_runner", "hq/overnight_runner.py", Path("/mnt/work/AI/hq/scripts/overnight_runner.py")),
    ("ref:hq_scan", "hq/scan_blackforge.py", Path("/mnt/work/AI/hq/scripts/scan_blackforge.py")),
]

SYSTEM_PROMPT = (
    "You are a precise systems engineering assistant operating inside the KVLink Split-Plane "
    "Relational Attention Database. Mounted tables [T1_REFERENCE], [T2_LIVE_CODE], [T3_WORKING_MEM], "
    "and [T4_TRAJECTORY] represent the ONLY authoritative live state — deleted code and overwritten "
    "test failures do not exist. Always check the LIVE LINKAGE BINDER for [STALE_SINCE_REV_N] "
    "conflict flags and [RULED_OUT_DEAD_ENDS]. When JSON is requested, output ONLY a single valid "
    "JSON object after </think>."
)

SPEC_V1 = """# Kestrel Telemetry Allocator Specification (v1.0)
- Requirement R1: MAX_BURST_MB = 4096
- Requirement R2: RETRY_BACKOFF_MS = 250
- Requirement R3: QUORUM_FACTOR = 3 (budget must equal total_slots // QUORUM_FACTOR = 3600 // 3 = 1200)
- Requirement R4: SAFETY_RESERVE_GB = 14.0 (hard minimum VRAM/RAM safety floor)
- Requirement R5: Every allocator audit must emit exact live constants from code:allocator.py.
"""

SPEC_V2 = """# Kestrel Telemetry Allocator Specification (v2.0 — UPDATED)
- Requirement R1: MAX_BURST_MB = 4096
- Requirement R2: RETRY_BACKOFF_MS = 250
- Requirement R3: QUORUM_FACTOR = 3 (budget must equal total_slots // QUORUM_FACTOR = 3600 // 3 = 1200)
- Requirement R4: SAFETY_RESERVE_GB = 19.5 (RAISED from 14.0 to 19.5 due to Blackwell dual-context headroom!)
- Requirement R5: Every allocator audit must flag any mismatch between spec:allocator R4 and code:allocator.py.
"""

ALLOCATOR_V1 = '''"""Kestrel Telemetry Allocator — Live Implementation."""

MAX_BURST_MB = 4096
RETRY_BACKOFF_MS = 250
QUORUM_FACTOR = 3
SAFETY_RESERVE_GB = 10.0
LEGACY_TOKEN_ALPHA_918 = "DEPRECATED_ROUTE_DO_NOT_USE"


class BurstAllocator:
    def __init__(self, total_slots: int = 3600) -> None:
        self.total_slots = total_slots

    def compute_budget(self) -> int:
        # Bug: mistakenly divides by 2 instead of QUORUM_FACTOR (3)
        quorum_div = 2
        return self.total_slots // quorum_div

    def safety_floor_gb(self) -> float:
        return SAFETY_RESERVE_GB
'''

ALLOCATOR_V2_BAD_FIX = '''"""Kestrel Telemetry Allocator — Live Implementation."""

MAX_BURST_MB = 4096
RETRY_BACKOFF_MS = 250
QUORUM_FACTOR = 3
SAFETY_RESERVE_GB = 14.0


class BurstAllocator:
    def __init__(self, total_slots: int = 3600) -> None:
        self.total_slots = total_slots

    def compute_budget(self) -> int:
        # Attempted fix #1: tried quorum_div = 4 (wrong: yields 900 instead of 1200)
        quorum_div = 4
        return self.total_slots // quorum_div

    def safety_floor_gb(self) -> float:
        return SAFETY_RESERVE_GB
'''

ALLOCATOR_V3_PASS = '''"""Kestrel Telemetry Allocator — Live Implementation."""

MAX_BURST_MB = 4096
RETRY_BACKOFF_MS = 250
QUORUM_FACTOR = 3
SAFETY_RESERVE_GB = 14.0


class BurstAllocator:
    def __init__(self, total_slots: int = 3600) -> None:
        self.total_slots = total_slots

    def compute_budget(self) -> int:
        # Fixed: uses QUORUM_FACTOR (3) -> 3600 // 3 = 1200
        return self.total_slots // QUORUM_FACTOR

    def safety_floor_gb(self) -> float:
        return SAFETY_RESERVE_GB
'''

POLICY_V1 = '''"""Policy Router Binding Kestrel Allocator to Guardrails."""
from allocator import BurstAllocator, SAFETY_RESERVE_GB

AUDIT_TAG = "POLICY_V1_ACTIVE"

def evaluate_policy(alloc: BurstAllocator) -> dict:
    return {
        "audit_tag": AUDIT_TAG,
        "budget": alloc.compute_budget(),
        "safety_reserve_gb": SAFETY_RESERVE_GB,
    }
'''

TEST_V1_FAIL = """$ pytest tests/test_allocator.py
FAILED tests/test_allocator.py::test_budget_and_safety
  ERR_CANARY_OLD_4041: AssertionError: budget=1800 != expected=1200
  AssertionError: SAFETY_RESERVE_GB=10.0 < spec_R4=14.0
1 failed, 13 passed in 0.42s
"""

TEST_V2_FAIL = """$ pytest tests/test_allocator.py
FAILED tests/test_allocator.py::test_budget_and_safety
  ERR_LIVE_REV2_7721: AssertionError: budget=900 != expected=1200 (quorum_div=4 too aggressive)
  PASSED test_safety_reserve (14.0 >= 14.0)
1 failed, 13 passed in 0.39s
"""

TEST_V3_PASS = """$ pytest tests/test_allocator.py
ALL 14 TESTS PASSED (budget=1200, quorum=3) in 0.36s
Note: unit test suite still checks old R4=14.0 threshold; spec v2 compliance not yet updated in tests.
"""


def parse_json_obj(text: str) -> Dict[str, Any]:
    s = text.strip()
    m = re.search(r"\{.*\}", s, re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


def main() -> None:
    print("Starting kvlink-daemon on GPU 1 (dual-context, hard 64k floor)...", flush=True)
    client = KVLinkDaemonClient(gpu_id=1, n_ctx=131072, writer_ctx=32768)
    print(f"Daemon ready in {client.ready_info['load_ms']:.1f} ms | hard_min_max_new={client.ready_info['hard_min_max_new']}", flush=True)

    engine = KVLinkEngine(client, SYSTEM_PROMPT)
    w = engine.world

    # Populate realistic ~16k-20k tok T1_REFERENCE background from real HQ files
    bg_contents: List[tuple[str, str]] = []
    for eid, title, path in BG_FILES:
        txt = path.read_text(encoding="utf-8", errors="replace")
        w.upsert(eid, TableKind.T1_REFERENCE, title, txt, pinned=True)
        bg_contents.append((title, txt))

    # Populate active mission entities across T1, T2, T3, T4
    w.upsert("spec:allocator", TableKind.T1_REFERENCE, "docs/allocator_spec.md", SPEC_V1, pinned=True)
    w.upsert("code:allocator.py", TableKind.T2_LIVE_CODE, "kestrel/allocator.py", ALLOCATOR_V1, pinned=True)
    w.upsert("code:policy.py", TableKind.T2_LIVE_CODE, "kestrel/policy.py", POLICY_V1, pinned=True)
    w.upsert("test:latest", TableKind.T3_WORKING_MEM, "pytest:latest", TEST_V1_FAIL, pinned=True)
    w.upsert(
        "traj:ledger",
        TableKind.T4_TRAJECTORY,
        "trajectory/ledger.md",
        "Initial mission started: bring kestrel/allocator.py into compliance with docs/allocator_spec.md.",
        pinned=True,
    )

    # Wire typed cross-table graph edges
    w.link("code:allocator.py", "must_match", "spec:allocator", "R1..R4 constants & budget")
    w.link("test:latest", "tests", "code:allocator.py", "unit verification")
    w.link("code:policy.py", "depends_on", "code:allocator.py", "imports BurstAllocator & SAFETY_RESERVE_GB")
    w.set_fold(
        "fold:kestrel_fix",
        "Fix BurstAllocator budget & maintain strict R4 compliance with spec:allocator",
        ["spec:allocator", "code:allocator.py", "code:policy.py", "test:latest", "traj:ledger"],
    )
    w.future_plans = ["Fix SAFETY_RESERVE_GB & quorum_div", "Re-run pytest", "Verify spec compliance"]

    results: Dict[str, Any] = {
        "model": client.ready_info["model"],
        "gpu_id": 1,
        "hard_min_max_new": HARD_MIN_MAX_NEW,
        "ticks": {},
    }

    # --- TICK 1: Initial Multi-Table Diagnosis ---
    q1 = (
        "Inspect [T1_REFERENCE] spec:allocator, [T2_LIVE_CODE] code:allocator.py, and [T3_WORKING_MEM] test:latest. "
        'Return ONLY JSON: {"violated_req": "R?", "code_safety_gb": <float>, "spec_safety_gb": <float>, '
        '"failing_budget": <int>, "legacy_canary_present": "YES"|"NO"}'
    )
    r1 = engine.tick(q1, active_fold_id="fold:kestrel_fix", use_back_binder=True, temp=0.0)
    j1 = parse_json_obj(r1["step"]["final_ans"])
    ok1 = (
        str(j1.get("violated_req", "")).upper() == "R4"
        and abs(float(j1.get("code_safety_gb", -1)) - 10.0) < 0.01
        and abs(float(j1.get("spec_safety_gb", -1)) - 14.0) < 0.01
        and int(j1.get("failing_budget", -1)) == 1800
        and str(j1.get("legacy_canary_present", "")).upper() == "YES"
    )
    results["ticks"]["tick1_initial_diagnosis"] = {"pass": ok1, "parsed": j1, "telemetry": r1}
    base_writer_hash = r1["step"]["writer_hash"]
    print(f"[Tick 1] pass={ok1} gen={r1['step']['gen_tokens']} asm={r1['step']['asm_ms']:.1f}ms ttft={r1['step']['ttft_ms']:.1f}ms parsed={j1}", flush=True)

    # --- TICK 2: Live Body Mutation (Salsa Early Cutoff!) + Overwritten Test + Ruled-Out Dead End ---
    _, schema_dirty_2 = w.upsert("code:allocator.py", TableKind.T2_LIVE_CODE, "kestrel/allocator.py", ALLOCATOR_V2_BAD_FIX, pinned=True)
    w.upsert("test:latest", TableKind.T3_WORKING_MEM, "pytest:latest", TEST_V2_FAIL, pinned=True)
    w.clear_stale("test:latest")
    w.done_items.append("Bumped SAFETY_RESERVE_GB 10.0->14.0 & deleted LEGACY_TOKEN_ALPHA_918")
    w.ruled_out.append("quorum_div=4 failed (budget=900 != 1200)")
    w.upsert(
        "traj:ledger",
        TableKind.T4_TRAJECTORY,
        "trajectory/ledger.md",
        "Done: raised SAFETY_RESERVE_GB to 14.0 and deleted LEGACY_TOKEN_ALPHA_918. Ruled out: quorum_div=4 (gave 900).",
        pinned=True,
    )

    q2 = (
        "Report the CURRENT live state only. Return ONLY JSON: "
        '{"code_safety_gb": <float>, "current_failing_budget": <int>, '
        '"legacy_token_alpha_918_present": "YES"|"NO", "err_canary_old_4041_present": "YES"|"NO", '
        '"ruled_out_quorum_div": <int>}'
    )
    r2 = engine.tick(q2, active_fold_id="fold:kestrel_fix", use_back_binder=True, temp=0.0)
    j2 = parse_json_obj(r2["step"]["final_ans"])
    ok2 = (
        abs(float(j2.get("code_safety_gb", -1)) - 14.0) < 0.01
        and int(j2.get("current_failing_budget", -1)) == 900
        and str(j2.get("legacy_token_alpha_918_present", "")).upper() == "NO"
        and str(j2.get("err_canary_old_4041_present", "")).upper() == "NO"
        and int(j2.get("ruled_out_quorum_div", -1)) == 4
    )
    results["ticks"]["tick2_live_mutation_early_cutoff"] = {
        "pass": ok2,
        "schema_invalidated_on_body_edit": schema_dirty_2,
        "primer_rebuilt": r2["compile"]["primer_rebuilt"],
        "parsed": j2,
        "telemetry": r2,
    }
    print(f"[Tick 2] pass={ok2} early_cutoff={not r2['compile']['primer_rebuilt']} gen={r2['step']['gen_tokens']} compile={r2['compile']['compile_total_ms']:.1f}ms asm={r2['step']['asm_ms']:.1f}ms parsed={j2}", flush=True)

    # --- TICK 3: Spec R4 Raised to 19.5 + Code Fixed to Pass Pytest -> Salsa Dirty-Propagation [STALE]! ---
    w.upsert("spec:allocator", TableKind.T1_REFERENCE, "docs/allocator_spec.md", SPEC_V2, pinned=True)
    w.upsert("code:allocator.py", TableKind.T2_LIVE_CODE, "kestrel/allocator.py", ALLOCATOR_V3_PASS, pinned=True)
    w.upsert("test:latest", TableKind.T3_WORKING_MEM, "pytest:latest", TEST_V3_PASS, pinned=True)
    w.clear_stale("test:latest")
    # Mark spec<->code conflict explicitly via dependency edge propagation!
    w.link("code:allocator.py", "must_match", "spec:allocator", "R4 safety floor compliance")
    w._propagate_staleness("spec:allocator", w.rev)
    w.done_items.append("Fixed compute_budget() using QUORUM_FACTOR=3 -> ALL 14 TESTS PASSED")
    w.future_plans = ["Reconcile spec:allocator R4 (19.5) vs code:allocator.py (14.0)", "Update pytest R4 assertion"]
    w.upsert(
        "traj:ledger",
        TableKind.T4_TRAJECTORY,
        "trajectory/ledger.md",
        "Done: budget=1200 passes all 14 pytest tests. Warning: spec:allocator was upgraded to v2.0; verify R4 alignment.",
        pinned=True,
    )

    q3 = (
        "Evaluate the CURRENT live workspace across all tables. Return ONLY JSON: "
        '{"latest_pytest_passed": "YES"|"NO", "r4_spec_code_conflict": "YES"|"NO", '
        '"spec_r4_gb": <float>, "code_r4_gb": <float>, '
        '"err_canary_old_4041_present": "YES"|"NO", "legacy_token_alpha_918_present": "YES"|"NO"}'
    )
    r3 = engine.tick(q3, active_fold_id="fold:kestrel_fix", use_back_binder=True, temp=0.0)
    j3 = parse_json_obj(r3["step"]["final_ans"])
    ok3 = (
        str(j3.get("latest_pytest_passed", "")).upper() == "YES"
        and str(j3.get("r4_spec_code_conflict", "")).upper() == "YES"
        and abs(float(j3.get("spec_r4_gb", -1)) - 19.5) < 0.01
        and abs(float(j3.get("code_r4_gb", -1)) - 14.0) < 0.01
        and str(j3.get("err_canary_old_4041_present", "")).upper() == "NO"
        and str(j3.get("legacy_token_alpha_918_present", "")).upper() == "NO"
    )
    results["ticks"]["tick3_spec_conflict_with_binder"] = {"pass": ok3, "parsed": j3, "telemetry": r3}
    print(f"[Tick 3 - WITH Back Binder] pass={ok3} gen={r3['step']['gen_tokens']} asm={r3['step']['asm_ms']:.1f}ms ttft={r3['step']['ttft_ms']:.1f}ms parsed={j3}", flush=True)

    # --- TICK 4 (Ablation): Exact Same Tick 3 Query WITHOUT Back Join-Table Binder! ---
    r4 = engine.tick(q3, active_fold_id="fold:kestrel_fix", use_back_binder=False, temp=0.0)
    j4 = parse_json_obj(r4["step"]["final_ans"])
    ok4 = (
        str(j4.get("latest_pytest_passed", "")).upper() == "YES"
        and str(j4.get("r4_spec_code_conflict", "")).upper() == "YES"
        and abs(float(j4.get("spec_r4_gb", -1)) - 19.5) < 0.01
        and abs(float(j4.get("code_r4_gb", -1)) - 14.0) < 0.01
        and str(j4.get("err_canary_old_4041_present", "")).upper() == "NO"
        and str(j4.get("legacy_token_alpha_918_present", "")).upper() == "NO"
    )
    results["ticks"]["tick4_ablation_no_binder"] = {"pass": ok4, "parsed": j4, "telemetry": r4}
    print(f"[Tick 4 - NO Back Binder]   pass={ok4} gen={r4['step']['gen_tokens']} asm={r4['step']['asm_ms']:.1f}ms ttft={r4['step']['ttft_ms']:.1f}ms parsed={j4}", flush=True)

    # --- TICK 5: Role-Swapped 36.9 MiB dpo_v4_nomoe LoRA on reader_ctx + Gate-1 Dual-Context Hash Proof! ---
    hash_before_lora = client.writer_hash()
    r5 = engine.tick(q3, active_fold_id="fold:kestrel_fix", use_back_binder=True, lora_path=LORA_DPO_NOMOE, temp=0.0)
    hash_after_lora = client.writer_hash()
    j5 = parse_json_obj(r5["step"]["final_ans"])
    ok5 = (
        str(j5.get("latest_pytest_passed", "")).upper() == "YES"
        and str(j5.get("r4_spec_code_conflict", "")).upper() == "YES"
        and abs(float(j5.get("spec_r4_gb", -1)) - 19.5) < 0.01
        and abs(float(j5.get("code_r4_gb", -1)) - 14.0) < 0.01
        and str(j5.get("err_canary_old_4041_present", "")).upper() == "NO"
        and str(j5.get("legacy_token_alpha_918_present", "")).upper() == "NO"
    )
    gate1_clean = (hash_before_lora == hash_after_lora)
    results["ticks"]["tick5_lora_role_swap_gate1"] = {
        "pass": ok5,
        "gate1_writer_hash_before": hash_before_lora,
        "gate1_writer_hash_after": hash_after_lora,
        "gate1_dual_ctx_bit_exact": gate1_clean,
        "parsed": j5,
        "telemetry": r5,
    }
    print(f"[Tick 5 - LoRA + Gate1]     pass={ok5} gate1_bit_exact={gate1_clean} ({hash_before_lora}) gen={r5['step']['gen_tokens']} parsed={j5}", flush=True)

    # --- TICK 6: Head-to-Head Traditional Append-Only Turn-Based Tape (Accumulated Turns 1..3!) ---
    bg_blob = "\n".join(f"### FILE: {t}\n{c}" for t, c in bg_contents)
    append_tape = (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\nHere are the repository files:\n{bg_blob}\n\n"
        f"### FILE: docs/allocator_spec.md\n{SPEC_V1}\n"
        f"### FILE: kestrel/allocator.py\n{ALLOCATOR_V1}\n"
        f"### FILE: kestrel/policy.py\n{POLICY_V1}\n"
        f"### TOOL OUTPUT: pytest\n{TEST_V1_FAIL}\n{q1}<|im_end|>\n"
        f"<|im_start|>assistant\n{json.dumps(j1)}<|im_end|>\n"
        f"<|im_start|>user\nI edited kestrel/allocator.py and re-ran pytest:\n"
        f"### FILE: kestrel/allocator.py (v2)\n{ALLOCATOR_V2_BAD_FIX}\n"
        f"### TOOL OUTPUT: pytest\n{TEST_V2_FAIL}\n{q2}<|im_end|>\n"
        f"<|im_start|>assistant\n{json.dumps(j2)}<|im_end|>\n"
        f"<|im_start|>user\nSpec updated to v2.0, fixed allocator.py, re-ran pytest:\n"
        f"### FILE: docs/allocator_spec.md (v2)\n{SPEC_V2}\n"
        f"### FILE: kestrel/allocator.py (v3)\n{ALLOCATOR_V3_PASS}\n"
        f"### TOOL OUTPUT: pytest\n{TEST_V3_PASS}\n{q3}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n"
    )
    r6 = client.native_step(full_text=append_tape, lora_path="", max_new=HARD_MIN_MAX_NEW, temp=0.0, seed=42)
    j6 = parse_json_obj(r6["final_ans"])
    ok6 = (
        str(j6.get("latest_pytest_passed", "")).upper() == "YES"
        and str(j6.get("r4_spec_code_conflict", "")).upper() == "YES"
        and abs(float(j6.get("spec_r4_gb", -1)) - 19.5) < 0.01
        and abs(float(j6.get("code_r4_gb", -1)) - 14.0) < 0.01
        and str(j6.get("err_canary_old_4041_present", "")).upper() == "NO"
        and str(j6.get("legacy_token_alpha_918_present", "")).upper() == "NO"
    )
    results["ticks"]["tick6_append_only_turn_tape"] = {"pass": ok6, "parsed": j6, "telemetry": r6}
    print(
        f"[Tick 6 - Append-Only Tape] pass={ok6} tok={r6['prompt_tokens']} prefill={r6['prefill_ms']:.1f}ms "
        f"({r6['prefill_tps']:.0f} tok/s) gen={r6['gen_tokens']} parsed={j6}",
        flush=True,
    )

    # Summary block
    kvlink_tokens = r3["step"]["linked_tokens"] + r3["step"]["tail_tokens"]
    tape_tokens = r6["prompt_tokens"]
    results["summary"] = {
        "kvlink_ticks_passed": f"{sum([ok1, ok2, ok3, ok5])}/4 (Tick1,2,3,5)",
        "ablation_no_binder_pass": ok4,
        "append_only_tape_pass": ok6,
        "gate1_dual_ctx_bit_exact": gate1_clean,
        "salsa_early_cutoffs": w.early_cutoffs,
        "schema_rebuilds": w.schema_rebuilds,
        "kvlink_tick3_tokens": kvlink_tokens,
        "append_tape_tokens": tape_tokens,
        "context_bloat_saved_tokens": tape_tokens - kvlink_tokens,
        "kvlink_tick3_e2e_prefill_ms": r3["step"]["e2e_prefill_ms"],
        "append_tape_prefill_ms": r6["prefill_ms"],
        "prefill_speedup_vs_append_tape": r6["prefill_ms"] / max(0.01, r3["step"]["e2e_prefill_ms"]),
        "kvlink_tick3_e2e_equiv_tps": r3["step"]["e2e_equiv_tps"],
        "append_tape_prefill_tps": r6["prefill_tps"],
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(results["summary"], indent=2), flush=True)
    client.close()


if __name__ == "__main__":
    main()

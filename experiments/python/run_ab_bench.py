#!/usr/bin/env python3
"""Stage 0/1 Feature-Flagged A/B Runner: Turn-Based Tape vs. KVLink ECS on GPU 1."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kvlink import HARD_MIN_MAX_NEW, EngineConfig, KVLinkDaemonClient
from kvlink.bench_harness import run_single_config

LORA_DPO_NOMOE = "/mnt/weights/ai/nudge_lora/gguf/qwen4_35b_skeptic_dpo_v4_nomoe.gguf"


def build_configs(preset: str) -> List[EngineConfig]:
    if preset == "stage0":
        return [
            EngineConfig(name="A0_turn_tape", mode="turn_tape", max_new=HARD_MIN_MAX_NEW),
            EngineConfig(
                name="A1_kvlink_ecs_full",
                mode="kvlink_ecs",
                use_back_binder=True,
                use_stale_flags=True,
                use_ledger_ruled_out=True,
                use_salsa_early_cutoff=True,
                max_new=HARD_MIN_MAX_NEW,
            ),
            EngineConfig(
                name="A2_kvlink_no_binder",
                mode="kvlink_ecs",
                use_back_binder=False,
                use_stale_flags=False,
                use_ledger_ruled_out=False,
                use_salsa_early_cutoff=True,
                max_new=HARD_MIN_MAX_NEW,
            ),
            EngineConfig(
                name="A3_kvlink_skeptic_audit",
                mode="kvlink_ecs",
                use_back_binder=True,
                use_stale_flags=True,
                use_ledger_ruled_out=True,
                use_salsa_early_cutoff=True,
                query_lora_path=LORA_DPO_NOMOE,
                query_lora_role="skeptic",
                max_new=HARD_MIN_MAX_NEW,
            ),
        ]
    if preset == "stage1_law4":
        return [
            EngineConfig(name="S1_turn_tape", mode="turn_tape", max_new=HARD_MIN_MAX_NEW),
            EngineConfig(
                name="S1_ecs_full_law4",
                mode="kvlink_ecs",
                use_back_binder=True,
                use_stale_flags=True,
                use_ledger_ruled_out=True,
                use_salsa_early_cutoff=True,
                max_new=HARD_MIN_MAX_NEW,
            ),
            EngineConfig(
                name="S1_ecs_no_binder",
                mode="kvlink_ecs",
                use_back_binder=False,
                use_stale_flags=False,
                use_ledger_ruled_out=False,
                use_salsa_early_cutoff=True,
                max_new=HARD_MIN_MAX_NEW,
            ),
            EngineConfig(
                name="S1_ecs_no_stale_flags",
                mode="kvlink_ecs",
                use_back_binder=True,
                use_stale_flags=False,
                use_ledger_ruled_out=True,
                use_salsa_early_cutoff=True,
                max_new=HARD_MIN_MAX_NEW,
            ),
        ]
    if preset == "stage2_speed":
        return [
            EngineConfig(
                name="S2_ecs_seqcp_nvme_lora",
                mode="kvlink_ecs",
                use_back_binder=True,
                use_stale_flags=True,
                use_ledger_ruled_out=True,
                use_salsa_early_cutoff=True,
                use_seq_cp_pool=True,
                use_nvme_kvb_cache=True,
                preload_lora=True,
                query_lora_path=LORA_DPO_NOMOE,
                query_lora_role="skeptic",
                max_new=HARD_MIN_MAX_NEW,
            ),
            EngineConfig(
                name="S2_ecs_token_pager_16k",
                mode="kvlink_ecs",
                use_back_binder=True,
                use_stale_flags=True,
                use_ledger_ruled_out=True,
                use_salsa_early_cutoff=True,
                use_seq_cp_pool=True,
                use_nvme_kvb_cache=True,
                use_token_pager=True,
                token_budget=16384,
                max_new=HARD_MIN_MAX_NEW,
            ),
        ]
    raise ValueError(f"Unknown preset: {preset}")


def print_table(runs: list) -> None:
    print("\n=== STAGE 0 A/B SCOREBOARD (Executable Closed-Loop pytest + Mid-Flight Spec Shift) ===")
    hdr = (
        f"{'Arm':24s} | {'PhA':3s} | {'PhB':3s} | {'Aud':3s} | {'Stale':5s} | {'Ticks':5s} | "
        f"{'Growth':7s} | {'Link/PF ms':10s} | {'Wall s':6s} | {'MeanGen':7s} | {'MaxGen':6s} | {'Cut':3s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in runs:
        print(
            f"{r['config']['name']:24s} | "
            f"{'YES' if r['phase_a_pytest_pass'] else 'NO ':3s} | "
            f"{'YES' if r['phase_b_pytest_pass'] else 'NO ':3s} | "
            f"{'YES' if r['phase_c_audit_pass'] else 'NO ':3s} | "
            f"{r['stale_canary_leaks']:5d} | "
            f"{r['ticks_total']:5d} | "
            f"{r['context_growth_tokens']:+7d} | "
            f"{r['total_prefill_or_link_ms']:10.1f} | "
            f"{r['total_wall_s']:6.1f} | "
            f"{r['mean_gen_tokens']:7.0f} | "
            f"{r['max_gen_tokens']:6d} | "
            f"{r['cutoffs_64k']:3d}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="stage0")
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--out-json", default="/mnt/work/AI/KVLink/experiments/results/stage0_ab_scoreboard.json")
    args = ap.parse_args()

    configs = build_configs(args.preset)
    print(f"Launching kvlink-daemon on GPU {args.gpu} for preset={args.preset} ({len(configs)} arms)...", flush=True)
    client = KVLinkDaemonClient(gpu_id=args.gpu, n_ctx=131072, writer_ctx=32768)
    print(f"Daemon ready in {client.ready_info['load_ms']:.1f} ms | hard_min_max_new={client.ready_info['hard_min_max_new']}", flush=True)

    runs = []
    try:
        for cfg in configs:
            print(f"\n>>> Running Arm: {cfg.name} (mode={cfg.mode}, binder={cfg.use_back_binder}, lora={cfg.query_lora_role or 'none'})", flush=True)
            res = run_single_config(client, cfg)
            runs.append(res)
    finally:
        client.close()

    print_table(runs)
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"preset": args.preset, "gpu": args.gpu, "runs": runs}, indent=2), encoding="utf-8")
    print(f"\nSaved receipt to {out_path}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Experiment 7 (Stage 3): Real 100k+ Token Monorepo Showdown — Turn Tape vs Full 100k KVLink vs Paged 24k KVLink.

Embeds the executable 3-phase `kestrel_grid/` coding + mid-flight spec shift benchmark inside
~101k tokens of real Blackforge HQ + KVLink Python/C++ source files (12 background files) and compares:
  - M0_turn_tape_100k     : Traditional append-only turn tape (~105k+ tokens re-prefilled every step)
  - M1_kvlink_full_100k   : KVLink ECS mounting all ~105k .kvb bricks + seq_cp pool + NVMe .kvb cache
  - M2_kvlink_paged_24k   : KVLink ECS with use_token_pager=True (24k active working-set budget via
                            graph-hop + heat virtual-memory paging over the 105k monorepo!)

Enforces hard >= 64k (65536) output floor (n_ctx=196608, writer_ctx=49152), official Qwen4-35B-A3B
Thinking Mode sampling (temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0), and default-ON full
raw <think> trace capture to /mnt/weights/ai/kvlink/logs/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kvlink import HARD_MIN_MAX_NEW, EngineConfig, KVLinkDaemonClient
from kvlink.bench_harness import run_single_config

MONOREPO_BG = [
    ("ref:hq_slot_broker", "hq/slot_broker.py", Path("/mnt/work/AI/hq/scripts/slot_broker.py")),
    ("ref:hq_watchdog", "hq/overnight_watchdog.py", Path("/mnt/work/AI/hq/scripts/overnight_watchdog.py")),
    ("ref:hq_runner", "hq/overnight_runner.py", Path("/mnt/work/AI/hq/scripts/overnight_runner.py")),
    ("ref:hq_scan", "hq/scan_blackforge.py", Path("/mnt/work/AI/hq/scripts/scan_blackforge.py")),
    ("ref:hq_status", "hq/overnight_status.py", Path("/mnt/work/AI/hq/scripts/overnight_status.py")),
    ("ref:hq_export_fold", "hq/export_orithra_fold.py", Path("/mnt/work/AI/hq/scripts/export_orithra_fold.py")),
    ("ref:kv_ecs", "kvlink/ecs.py", Path("/mnt/work/AI/KVLink/kvlink/ecs.py")),
    ("ref:kv_systems", "kvlink/systems.py", Path("/mnt/work/AI/KVLink/kvlink/systems.py")),
    ("ref:kv_daemon", "kvlink/kvlink_daemon.cpp", Path("/mnt/work/AI/KVLink/backends/llama_cpp/daemon/kvlink_daemon.cpp")),
    ("ref:kv_engine", "kvlink/llama-kv-bricks.cpp", Path("/mnt/work/AI/KVLink/backends/llama_cpp/engine/llama-kv-bricks.cpp")),
    ("ref:kv_phase45", "kvlink/kv-bricks-phase45.cpp", Path("/mnt/work/AI/KVLink/backends/llama_cpp/drivers/kv-bricks-phase45.cpp")),
    ("ref:kv_frontier", "kvlink/kv-bricks-warm-frontier.cpp", Path("/mnt/work/AI/KVLink/backends/llama_cpp/drivers/kv-bricks-warm-frontier.cpp")),
]

OUT_JSON = Path("/mnt/work/AI/KVLink/experiments/results/stage3_monorepo_100k_scoreboard.json")


def main() -> None:
    configs = [
        EngineConfig(name="M0_turn_tape_100k", mode="turn_tape", max_new=HARD_MIN_MAX_NEW),
        EngineConfig(
            name="M1_kvlink_full_100k",
            mode="kvlink_ecs",
            use_back_binder=True,
            use_stale_flags=True,
            use_ledger_ruled_out=True,
            use_salsa_early_cutoff=True,
            use_seq_cp_pool=True,
            use_nvme_kvb_cache=True,
            use_token_pager=False,
            max_new=HARD_MIN_MAX_NEW,
        ),
        EngineConfig(
            name="M2_kvlink_paged_24k",
            mode="kvlink_ecs",
            use_back_binder=True,
            use_stale_flags=True,
            use_ledger_ruled_out=True,
            use_salsa_early_cutoff=True,
            use_seq_cp_pool=True,
            use_nvme_kvb_cache=True,
            use_token_pager=True,
            token_budget=24000,
            max_new=HARD_MIN_MAX_NEW,
        ),
    ]

    print("Launching kvlink-daemon on GPU 1 (n_ctx=196608, writer_ctx=49152, hard 64k floor)...", flush=True)
    client = KVLinkDaemonClient(gpu_id=1, n_ctx=196608, writer_ctx=49152)
    print(f"Daemon ready in {client.ready_info['load_ms']:.1f} ms", flush=True)

    runs = []
    try:
        for cfg in configs:
            print(f"\n>>> Running Monorepo Arm: {cfg.name} (pager={cfg.use_token_pager}, budget={cfg.token_budget})", flush=True)
            res = run_single_config(client, cfg, bg_files=MONOREPO_BG)
            runs.append(res)
    finally:
        client.close()

    print("\n=== STAGE 3 100K MONOREPO SCOREBOARD ===")
    hdr = (
        f"{'Arm':22s} | {'PhA':3s} | {'PhB':3s} | {'Aud':3s} | {'Stale':5s} | {'Ticks':5s} | "
        f"{'PeakCtx':8s} | {'Growth':7s} | {'Link/PF ms':10s} | {'Wall s':6s} | {'MeanGen':7s} | {'MaxGen':6s} | {'Cut':3s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in runs:
        print(
            f"{r['config']['name']:22s} | "
            f"{'YES' if r['phase_a_pytest_pass'] else 'NO ':3s} | "
            f"{'YES' if r['phase_b_pytest_pass'] else 'NO ':3s} | "
            f"{'YES' if r['phase_c_audit_pass'] else 'NO ':3s} | "
            f"{r['stale_canary_leaks']:5d} | "
            f"{r['ticks_total']:5d} | "
            f"{r['peak_context_tokens']:8d} | "
            f"{r['context_growth_tokens']:+7d} | "
            f"{r['total_prefill_or_link_ms']:10.1f} | "
            f"{r['total_wall_s']:6.1f} | "
            f"{r['mean_gen_tokens']:7.0f} | "
            f"{r['max_gen_tokens']:6d} | "
            f"{r['cutoffs_64k']:3d}"
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"preset": "stage3_monorepo_100k", "gpu": 1, "runs": runs}, indent=2), encoding="utf-8")
    print(f"\nSaved receipt to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Pure-RoPE Composable RAG Prior-Art Head-to-Head & Scaling Benchmark (`n = 24` probes/scale).

Reproduces Act 4 of the KVLink Flagship Composable Memory video on pure dense-GQA RoPE
models (CacheBlend & EPIC's native architecture) with zero hardcoded host paths:

  - Free Colab T4 (15 GB) / 16 GB consumer GPU:
      python3 experiments/python/bench_prior_art_pure_rope.py \
        --model Qwen/Qwen2.5-3B-Instruct --scales 8192 16384 --out results_q25_3b.json

  - Exact 30k Flagship Video Reproduction (32+ GB VRAM, BF16):
      python3 experiments/python/bench_prior_art_pure_rope.py \
        --model Qwen/Qwen2.5-14B-Instruct --scales 8192 16384 30720 --out results_q25_14b.json

Evaluates identical weights & identical AST Back Join-Table tail across:
  - A0_gold_full_prefill:    Native contiguous full prefill (prefix-cache miss baseline)
  - A2_prompt_cache_cold:    Cold independently compiled chunks (no T0, no sink) + RoPE
  - A3a_naive_pic_0pct:      BOS-sink + RoPE (0% recompute, no T0, no BPE seam padder)
  - A3b_epic_boundary_k32:   EPIC-style (arXiv:2410.15332) boundary k=32 layerwise recompute
  - A4a_cacheblend_15pct:    CacheBlend-style (EuroSys '25) HKVD top-15% sparse recompute
  - A4b_cacheblend_5pct:     CacheBlend-style HKVD top-5% sparse recompute
  - A5_kvlink_full:          KVLink (Law #10 warm T0 + two-sided BPE padder + RoPE + Join-Table)
  - A5_kvlink_no_join_table: KVLink join-table ablation control

Hard Standing Order: enforces `--max-tokens >= 65536` (clamped safely to model max position
window when evaluating short-answer probes on 32k-context models) and saves incremental JSON
after every scale point.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

EXP_PATH = HERE / "exp_stage35a_composable_rag_scaling.py"
spec = importlib.util.spec_from_file_location("stage35a2", str(EXP_PATH))
assert spec and spec.loader, f"Could not load sibling harness: {EXP_PATH}"
s35 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s35)

HARD_MIN_MAX_TOKENS = 65536


def build_scaled_repo_n24(target_tokens: int, tokenizer: Any) -> tuple[list[tuple[str, str]], list[dict[str, Any]]]:
    """Generate 8 cohesive reordered synthetic Python modules scaled to `target_tokens` + 24 probes."""
    n_modules = 8
    sample_line = "    _SLOT_0_0042 = ('node_0_0042', 1042, 'ready', 0.43)\n"
    toks_per_line = max(1.0, float(len(tokenizer(sample_line, add_special_tokens=False)["input_ids"])))
    base_overhead_per_mod = 90.0
    t0_overhead = 700.0
    target_per_mod = max(220.0, (float(target_tokens) - t0_overhead) / n_modules)
    lines_per_mod = max(6, int((target_per_mod - base_overhead_per_mod) / toks_per_line))

    specs = [
        ("src/edge/gateway.py", "EdgeGateway", "canary_token", "ORION-8821-DELTA", "port_weight", 11),
        ("src/auth/verifier.py", "TokenVerifier", "signing_epoch", "COBALT-4419-SIGMA", "quorum_seats", 7),
        ("src/billing/meter.py", "UsageMeter", "currency_code", "ZETA-3141-MCR", "tier_factor", 5),
        ("src/storage/wal.py", "WalJournal", "magic_header", "QUARTZ-9092-WAL", "replica_min", 4),
        ("src/scheduler/queue.py", "WorkQueue", "scheduler_tag", "POLARIS-5520-Q", "max_retries", 6),
        ("src/telemetry/sink.py", "MetricSink", "export_bucket", "AURORA-7734-OTEL", "flush_batch", 9),
        ("src/policy/guard.py", "PolicyGuard", "audit_profile", "BASALT-6618-SEC", "strict_level", 3),
        ("src/runtime/cluster.py", "ClusterKernel", "build_stamp", "HELIOS-2026-KRN", "worker_slots", 8),
    ]

    files: list[tuple[str, str]] = []
    for mi, (fpath, cls_name, str_fn, str_val, int_fn, int_val) in enumerate(specs):
        filler = "\n".join(
            f"    _SLOT_{mi}_{li:04d} = ('node_{mi}_{li:04d}', {1000 + mi * 100 + li}, 'ready', {0.01 * ((li % 97) + 1):.2f})"
            for li in range(lines_per_mod)
        )
        body = (
            f"### FILE: {fpath}\n"
            f'"""Production module {cls_name} for distributed service workspace."""\n\n'
            f"class {cls_name}:\n"
            f"{filler}\n\n"
            f"    def {str_fn}(self) -> str:\n"
            f"        return '{str_val}'\n\n"
            f"    def {int_fn}(self) -> int:\n"
            f"        return {int_val}\n"
        )
        files.append((fpath, body))

    # Reorder modules intentionally ([3, 0, 5, 1, 6, 2, 7, 4]) -> 0% prefix-cache hit rate
    perm = [3, 0, 5, 1, 6, 2, 7, 4]
    reordered = [files[i] for i in perm]

    probes: list[dict[str, Any]] = []
    for slot_idx, orig_i in enumerate(perm):
        fpath, cls_name, str_fn, str_val, _, _ = specs[orig_i]
        probes.append({
            "id": f"s{slot_idx+1:02d}_{cls_name.lower()}_str",
            "category": "single_str",
            "slot_idx": slot_idx,
            "question": f"What exact string does `{cls_name}.{str_fn}()` return in `{fpath}`? Reply with ONLY the raw string without quotes.",
            "expected": str_val,
        })

    for slot_idx, orig_i in enumerate(perm):
        fpath, cls_name, _, _, int_fn, int_val = specs[orig_i]
        probes.append({
            "id": f"i{slot_idx+1:02d}_{cls_name.lower()}_int",
            "category": "single_int",
            "slot_idx": slot_idx,
            "question": f"What exact integer does `{cls_name}.{int_fn}()` return in `{fpath}`? Reply with ONLY the integer.",
            "expected": str(int_val),
        })

    pairs = [
        (3, 0),
        (3, 4),
        (0, 2),
        (5, 1),
        (1, 6),
        (6, 7),
        (2, 4),
        (5, 7),
    ]
    for pi, (ia, ib) in enumerate(pairs):
        fa, ca, _, _, fna, va = specs[ia]
        fb, cb, _, _, fnb, vb = specs[ib]
        probes.append({
            "id": f"x{pi+1:02d}_{ca.lower()}_{cb.lower()}_sum",
            "category": "cross_file_sum",
            "question": (
                f"Compute the exact integer sum `{ca}.{fna}() + {cb}.{fnb}()` "
                f"using `{fa}` and `{fb}`. Reply with ONLY the final integer."
            ),
            "expected": str(va + vb),
        })

    assert len(probes) == 24
    return reordered, probes


def add_median_kl(arm_res: dict[str, Any]) -> dict[str, Any]:
    kls = [float(r["kl_vs_gold"]) for r in arm_res.get("probes", [])]
    arm_res["median_kl_vs_gold"] = round(statistics.median(kls), 4) if kls else 0.0
    cats: dict[str, list[bool]] = {}
    for r in arm_res.get("probes", []):
        c = "single_str" if r["id"].startswith("s") else "single_int" if r["id"].startswith("i") else "cross_file_sum"
        cats.setdefault(c, []).append(bool(r["passed"]))
    arm_res["pass_by_category"] = {k: f"{sum(v)}/{len(v)}" for k, v in cats.items()}
    return arm_res


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Pure-RoPE Prior-Art Head-to-Head & Scaling (CacheBlend-style / EPIC-style / Naive / KVLink)"
    )
    ap.add_argument(
        "--model",
        default="Qwen/Qwen2.5-3B-Instruct",
        help="HF model ID or local path (default ungated Qwen2.5-3B for free T4; use Qwen/Qwen2.5-14B-Instruct for exact flagship 30k run)",
    )
    ap.add_argument("--model-label", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=HARD_MIN_MAX_TOKENS)
    ap.add_argument("--scales", nargs="+", type=int, default=[8192, 16384, 30720])
    ap.add_argument(
        "--out",
        default="stage35a_pure_rope_n24_receipt.json",
        help="Output JSON receipt path",
    )
    args = ap.parse_args()
    assert args.max_tokens >= HARD_MIN_MAX_TOKENS, f"--max-tokens must be >= {HARD_MIN_MAX_TOKENS}"

    s35.build_scaled_repo = build_scaled_repo_n24
    orig_eval = s35.eval_arm_on_probes

    def wrapped_eval(*a: Any, **kw: Any) -> Any:
        res, logits = orig_eval(*a, **kw)
        add_median_kl(res)
        return res, logits

    s35.eval_arm_on_probes = wrapped_eval

    out_path = Path(args.out)
    receipt: dict[str, Any] = {
        "benchmark": "stage35a_3_pure_rope_n24_prior_art_and_scaling",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hard_min_max_tokens": HARD_MIN_MAX_TOKENS,
        "n_probes_per_scale": 24,
        "methodology": {
            "purpose": (
                "Pure-RoPE home-turf control comparing KVLink against CacheBlend-style (r=15%, 5%), "
                "EPIC-style (k=32), Naive 0% reuse, and Gold full prefill across n=24 synthetic canary probes/scale "
                "(8 single-file string + 8 single-file int + 8 cross-file 2-hop sum)."
            ),
            "join_table_parity": (
                "All primary arms (A0, A2, A3a, A3b, A4a, A4b, A5) receive identical AST Back Join-Table tail (`binder`), "
                "plus explicit `A5_kvlink_no_join_table` ablation."
            ),
            "cacheblend_implementation": (
                "CacheBlend-style EuroSys '25 reimplementation: Check-Layer 0/1 HKVD (`||V_new - V_stored||_2`) "
                "top-r% selection + tiled sparse (`q_tile=512`) layerwise recomputation."
            ),
            "epic_implementation": (
                "EPIC-style arXiv:2410.15332 reimplementation: boundary k=32 tokens per non-initial chunk layerwise recomputation."
            ),
        },
        "tracks": [],
    }

    s35.run_model_track(
        args.model,
        args.scales,
        device=args.device,
        dtype_str=args.dtype,
        local_files_only=args.local_files_only,
        max_tokens=args.max_tokens,
        out_json=out_path,
        receipt_root=receipt,
    )
    if args.model_label and receipt.get("tracks"):
        receipt["tracks"][0]["model"] = args.model_label
        out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved Pure-RoPE n=24 receipt -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

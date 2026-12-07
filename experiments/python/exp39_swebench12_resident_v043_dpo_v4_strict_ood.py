#!/usr/bin/env python3
"""Stage 28B (GPU 1): Strict 100%-OOD `eval12` SWE-bench Verified on L1 Resident v0.4.3 (`BpeValidPagePadder`) + `kvlink_glue_dpo_v4_nomoe.gguf @ scale=0.35`!

Direct 1:1 paired comparison against Stage 23 (`base_v043`: 9/12, MaxGen=38,959) and Stage 26 (`v3 @ s=0.35`: 9/12, MaxGen=30,810)
using identical seeds (42..53), identical Law #6/#7/#8 + H2 Rich Join-Table + `BpeValidPagePadder` + `severe_only`,
and Gate-1 bit-exact resident hash verification across all 12 tasks.
Strict Zero-Leakage Guarantee: `v4` was trained on 75 pairs (43 RepoQA+LongBench v2 + 32 train54-disjoint SWE-bench pairs)
with 0/12 overlap with `eval12` (BOTH sympy 6/6 AND django 6/6 are 100.0% unseen OOD!) and 0/28 overlap with `ood28`.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, "/mnt/work/AI/hq/labs/kv_bricks")

from eval_swebench_results import apply_model_output
from prepare_swebench_verified import REPOS_DIR, VENV_DIR, apply_patch, checkout_clean, run_instance_tests

from kvlink.client import HARD_MIN_MAX_NEW, KVLinkDaemonClient
from kvlink.join_table import rank_files_by_prompt_overlap

PACK_PATH = Path("/mnt/weights/ai/datasets/kv_code_bench/prepared/swebench_verified_exec.json")
LORA_V4 = "/mnt/weights/ai/kvlink/loras/kvlink_glue_dpo_v4_nomoe.gguf"
LORA_SCALE = 0.35
LOG_PATH = Path("/mnt/weights/ai/kvlink/logs/stage28b_swebench12_resident_v043_dpo_v4_s035_traces.jsonl")
OUT_JSON = ROOT / "experiments/results/stage28b_swebench12_resident_v043_dpo_v4_s035_graded.json"

SYSTEM_BASE = (
    "<|im_start|>system\n"
    "You are an expert software engineer fixing real bugs in a Python repository mounted verbatim below.\n"
    "Produce exact, minimal SEARCH/REPLACE patches whose SEARCH blocks match the source files character-for-character.\n"
)


def parse_brick_path(br: str, idx: int) -> str:
    m = re.match(r"###\s*FILE:\s*([^\n]+)", br.strip())
    return m.group(1).strip() if m else f"f{idx:03d}.py"


def fmt_turn(prompt: str) -> str:
    return f"<|im_end|>\n<|im_start|>user\n{prompt}\n<|im_end|>\n<|im_start|>assistant\n<think>\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    tasks = json.loads(PACK_PATH.read_text(encoding="utf-8"))
    py = VENV_DIR / "bin" / "python"
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    done_ids = set()
    if args.resume and OUT_JSON.exists():
        prev = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        rows = prev.get("tasks", [])
        done_ids = {r["task_id"] for r in rows}
        print(f"Resuming Stage 28B with {len(rows)} completed tasks...", flush=True)
    elif LOG_PATH.exists():
        LOG_PATH.unlink()

    client = KVLinkDaemonClient(n_ctx=196608, writer_ctx=49152, n_batch=2048, gpu_id=1)
    try:
        preload = client.preload_lora(LORA_V4)
        print(f"Preloaded {LORA_V4} in {preload.get('load_ms', 0.0):.1f} ms (scale={LORA_SCALE})", flush=True)

        for idx, task in enumerate(tasks):
            tid = task["task_id"]
            if tid in done_ids:
                continue
            n_files = len(task["file_bricks"])
            q = task["questions"][0]
            parsed = [(parse_brick_path(br, i), br) for i, br in enumerate(task["file_bricks"])]
            ordered, hot_tabs = rank_files_by_prompt_overlap(q["prompt"], parsed) if n_files >= 2 else (parsed, [])

            files = []
            if n_files >= 2 and task.get("skeleton_map"):
                files.append({"id": "__repo_map__", "text": "\n" + task["skeleton_map"] + "\n"})
            for i, (fpath, br) in enumerate(ordered):
                files.append({"id": f"f{i:03d}_{Path(fpath).stem}", "text": "\n" + br + "\n"})

            ores = client.resident_open(system_text=SYSTEM_BASE, files=files, slack_tokens=256, pad_mode="bpe_valid")
            h_open = ores["resident_hash"]
            if n_files >= 2:
                rich_binder = "\n" + task.get("rich_binder", task.get("binder", "")) + "\n"
            else:
                rich_binder = "\n--- END OF REPOSITORY CONTEXT ---\nProduce exact, minimal verbatim SEARCH/REPLACE blocks.\n"

            t_warm = time.monotonic()
            res = client.resident_step(
                binder_text=rich_binder,
                prompt_text=fmt_turn(q["prompt"]),
                lora_path=LORA_V4,
                lora_scale=LORA_SCALE,
                max_new=HARD_MIN_MAX_NEW,
                temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0,
                seed=42 + idx,
                capture_raw_output=True,
                loop_breaker_mode="severe_only",
            )
            warm_wall_s = time.monotonic() - t_warm
            g1_ok = (res["resident_hash"] == h_open)

            repo_dir = REPOS_DIR / task["repo"].replace("/", "__")
            checkout_clean(repo_dir, task["base_commit"])
            ok_apply, reason = apply_model_output(repo_dir, task["touched_files"], res["final_ans"])
            passed = False
            test_tail = ""
            if ok_apply:
                apply_patch(repo_dir, task["test_patch"])
                passed, test_tail = run_instance_tests(task["repo"], repo_dir, py, task["FAIL_TO_PASS"], task["test_patch"])
            checkout_clean(repo_dir, task["base_commit"])

            with LOG_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "task_id": tid, "pad_mode": "bpe_valid", "lora": LORA_V4, "lora_scale": LORA_SCALE,
                    "gate1_bit_exact": g1_ok, "hot_tabs": hot_tabs,
                    "applied": ok_apply, "reason": reason, "passed": passed, "res": res,
                }) + "\n")

            row = {
                "task_id": tid,
                "repo": task["repo"],
                "n_files": n_files,
                "pad_mode": "bpe_valid",
                "lora_scale": LORA_SCALE,
                "gate1_bit_exact": g1_ok,
                "hot_tabs_earned": hot_tabs,
                "repo_tokens": ores["repo_tokens"],
                "cold_open_ms": round(ores["open_ms"], 1),
                "warm_ttft_ms": round(res["ttft_ms"], 1),
                "e2e_equiv_tps": round(res["e2e_equiv_tps"], 1),
                "gen_tps": round(res["gen_tps"], 1),
                "gen_tokens": res["gen_tokens"],
                "gen_ms": round(res["gen_ms"], 1),
                "closed_think": res["closed_think"],
                "cutoff": res["cutoff"],
                "lb_triggers": res.get("loop_breaker_triggers", 0),
                "warm_wall_s": round(warm_wall_s, 1),
                "applied": ok_apply,
                "apply_reason": reason,
                "passed": passed,
                "test_tail": test_tail[-250:],
            }
            rows.append(row)
            print(
                f"  [{idx+1:2d}/12 {tid:22s}] app={int(ok_apply)} ({reason:16s}) PASS={int(passed)} "
                f"ttft={res['ttft_ms']:5.1f}ms e2e={res['e2e_equiv_tps']:8.0f}t/s gen={res['gen_tokens']:5d} "
                f"cut={res['cutoff']} lb={row['lb_triggers']} g1={g1_ok}",
                flush=True,
            )

            gens = [r["gen_tokens"] for r in rows]
            walls = [r["warm_wall_s"] for r in rows]
            n_done = len(rows)
            n_pass = sum(1 for r in rows if r["passed"])
            n_app = sum(1 for r in rows if r["applied"])
            report = {
                "benchmark": "stage28b_swebench12_resident_v043_dpo_v4_s035_graded",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "pad_mode": "bpe_valid",
                "loop_breaker_mode": "severe_only",
                "lora_gguf": LORA_V4,
                "lora_scale": LORA_SCALE,
                "zero_eval12_leakage": True,
                "zero_ood28_leakage": True,
                "gate1_bit_exact_all": all(r["gate1_bit_exact"] for r in rows),
                "hard_min_max_new": HARD_MIN_MAX_NEW,
                "n_ctx": 196608,
                "sampling": {"temp": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0},
                "tasks_completed": n_done,
                "applied": f"{n_app}/{n_done}",
                "pass_at_1": f"{n_pass}/{n_done} ({100.0 * n_pass / n_done:.1f}%)",
                "sympy_pass_ood": f"{sum(1 for r in rows if 'sympy' in r['task_id'] and r['passed'])}/{sum(1 for r in rows if 'sympy' in r['task_id'])}",
                "django_pass_ood": f"{sum(1 for r in rows if 'django' in r['task_id'] and r['passed'])}/{sum(1 for r in rows if 'django' in r['task_id'])}",
                "cutoffs": sum(1 for r in rows if r["cutoff"] or not r["closed_think"]),
                "mean_gen": round(sum(gens) / n_done, 1),
                "median_gen": round(statistics.median(gens), 1),
                "max_gen": max(gens),
                "mean_cold_open_ms": round(sum(r["cold_open_ms"] for r in rows) / n_done, 1),
                "mean_warm_ttft_ms": round(sum(r["warm_ttft_ms"] for r in rows) / n_done, 1),
                "avg_e2e_tps": round(sum(r["e2e_equiv_tps"] for r in rows) / n_done, 1),
                "mean_gen_tps": round(sum(r["gen_tps"] for r in rows) / n_done, 1),
                "mean_warm_wall_s": round(sum(walls) / n_done, 1),
                "median_warm_wall_s": round(statistics.median(walls), 1),
                "total_warm_wall_s": round(sum(walls), 1),
                "tasks": rows,
            }
            OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    finally:
        client.close()


if __name__ == "__main__":
    main()

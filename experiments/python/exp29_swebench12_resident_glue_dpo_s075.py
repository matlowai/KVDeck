#!/usr/bin/env python3
"""Stage 19 (GPU 1): Full 12/12 External SWE-bench Verified on KVLink v0.4.2 L1 Resident + Zero-Leakage OOD Glue DPO LoRA (scale=0.75)!

Follows Stage 17B's 6/6 (100% real pytest Pass@1, -16.8% MedianGen, 6/6 Gate-1 bit-exact) OOD win:
  - Base KV (L1 Resident + Law #6/#7/#8 + H2 Rich Join-Table) built strictly on pure base weights
  - Hot-swaps `kvlink_glue_dpo_v1_nomoe.gguf` (36.91 MiB, r=8, No-MoE, ZERO SWE-bench pairs in training!)
    at optimal `scale=0.75` strictly on `reader_ctx` during query decode
  - Preloads LoRA once before timing so every warm TTFT reflects real steady-state latency
  - Verifies Gate-1 bit-exact `resident_hash` before & after every task
  - Reports Cold DB Open vs Warm TTFT / Warm Wall, Decode tok/s, MeanGen/MedianGen/MaxGen/Cutoffs, and real pytest Pass@1!
"""
from __future__ import annotations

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
LORA_GGUF = "/mnt/weights/ai/kvlink/loras/kvlink_glue_dpo_v1_nomoe.gguf"
LORA_SCALE = 0.75
LOG_PATH = Path("/mnt/weights/ai/kvlink/logs/stage19_swebench12_resident_glue_dpo_s075_traces.jsonl")
OUT_JSON = ROOT / "experiments/results/stage19_swebench12_resident_glue_dpo_s075_graded.json"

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
    tasks = json.loads(PACK_PATH.read_text(encoding="utf-8"))
    py = VENV_DIR / "bin" / "python"
    if LOG_PATH.exists():
        LOG_PATH.unlink()
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    client = KVLinkDaemonClient(n_ctx=196608, writer_ctx=49152, n_batch=2048, gpu_id=1)
    try:
        preload = client.preload_lora(LORA_GGUF)
        print(f"Preloaded {LORA_GGUF} in {preload.get('load_ms', 0.0):.1f} ms", flush=True)

        for idx, task in enumerate(tasks):
            tid = task["task_id"]
            n_files = len(task["file_bricks"])
            q = task["questions"][0]
            parsed = [(parse_brick_path(br, i), br) for i, br in enumerate(task["file_bricks"])]

            # Engine Law #8: Earned-Signal Open-Tab Last Ordering (ZERO oracle!)
            ordered, hot_tabs = rank_files_by_prompt_overlap(q["prompt"], parsed) if n_files >= 2 else (parsed, [])

            # Engine Law #7: Single-File Guard (skip redundant Slot-0 map & multi-file join-table when n_files == 1)
            files = []
            if n_files >= 2 and task.get("skeleton_map"):
                files.append({"id": "__repo_map__", "text": "\n" + task["skeleton_map"] + "\n"})
            for i, (fpath, br) in enumerate(ordered):
                files.append({"id": f"f{i:03d}_{Path(fpath).stem}", "text": "\n" + br + "\n"})

            # Cold L1 Resident Open (strictly on base weights!)
            ores = client.resident_open(system_text=SYSTEM_BASE, files=files, slack_tokens=256)
            h_open = ores["resident_hash"]

            if n_files >= 2:
                rich_binder = "\n" + task.get("rich_binder", task.get("binder", "")) + "\n"
            else:
                rich_binder = "\n--- END OF REPOSITORY CONTEXT ---\nProduce exact, minimal verbatim SEARCH/REPLACE blocks.\n"

            # Warm Query Step with Gate-1 hot-swapped OOD Glue DPO LoRA (scale=0.75)
            t_warm = time.monotonic()
            res = client.resident_step(
                binder_text=rich_binder,
                prompt_text=fmt_turn(q["prompt"]),
                lora_path=LORA_GGUF,
                lora_scale=LORA_SCALE,
                max_new=HARD_MIN_MAX_NEW,
                temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0,
                seed=42 + idx,
                capture_raw_output=True,
            )
            warm_wall_s = time.monotonic() - t_warm
            gate1_ok = (res["resident_hash"] == h_open)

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
                    "task_id": tid, "hot_tabs": hot_tabs, "lora_scale": LORA_SCALE,
                    "gate1_bit_exact": gate1_ok, "applied": ok_apply, "reason": reason,
                    "passed": passed, "res": res,
                }) + "\n")

            row = {
                "task_id": tid,
                "repo": task["repo"],
                "n_files": n_files,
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
                "gate1_bit_exact": gate1_ok,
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
                f"cut={res['cutoff']} g1={gate1_ok}",
                flush=True,
            )

            gens = [r["gen_tokens"] for r in rows]
            walls = [r["warm_wall_s"] for r in rows]
            n_done = len(rows)
            n_pass = sum(1 for r in rows if r["passed"])
            n_app = sum(1 for r in rows if r["applied"])
            report = {
                "benchmark": "stage19_swebench12_resident_glue_dpo_s075_graded",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "lora_gguf": LORA_GGUF,
                "lora_scale": LORA_SCALE,
                "zero_swebench_leakage": True,
                "hard_min_max_new": HARD_MIN_MAX_NEW,
                "n_ctx": 196608,
                "sampling": {"temp": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0},
                "tasks_completed": n_done,
                "applied": f"{n_app}/{n_done}",
                "pass_at_1": f"{n_pass}/{n_done} ({100.0 * n_pass / n_done:.1f}%)",
                "sympy_pass": f"{sum(1 for r in rows if 'sympy' in r['task_id'] and r['passed'])}/{sum(1 for r in rows if 'sympy' in r['task_id'])}",
                "django_pass": f"{sum(1 for r in rows if 'django' in r['task_id'] and r['passed'])}/{sum(1 for r in rows if 'django' in r['task_id'])}",
                "cutoffs": sum(1 for r in rows if r["cutoff"] or not r["closed_think"]),
                "gate1_bit_exact_all": all(r["gate1_bit_exact"] for r in rows),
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

#!/usr/bin/env python3
"""Stage 22B (GPU 1): Held-Out Zero-Leakage OOD `django 6/6` SWE-bench Showdown (`base_v041` vs `v2 s=0.50` vs `v2 s=0.75`)!

Evaluates `kvlink_glue_dpo_v2_nomoe.gguf` (trained on RepoQA + LongBench v2 + sympy, ZERO django data!)
strictly out-of-domain on all 6 real `django` SWE-bench Verified bugs:
  - Arms: `base_v041` (scale=0.0) vs `glue_dpo_v2_s050` (scale=0.50) vs `glue_dpo_v2_s075` (scale=0.75)
  - Shared single-open L1 Resident base KV per task -> verifies 100% Gate-1 bit-exact `resident_hash` invariance across all 3 arms!
  - Preloads `v2` LoRA once before timing, enforces hard >= 65536 ceiling, official Qwen4 sampling, and real `django runtests.py` grading!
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
LORA_V2 = "/mnt/weights/ai/kvlink/loras/kvlink_glue_dpo_v2_nomoe.gguf"
LOG_PATH = Path("/mnt/weights/ai/kvlink/logs/stage22b_django6_ood_v2_ab_traces.jsonl")
OUT_JSON = ROOT / "experiments/results/stage22b_django6_ood_v2_ab_receipt.json"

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


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = max(1, len(rows))
    gens = [r["gen_tokens"] for r in rows]
    return {
        "n": len(rows),
        "applied": f"{sum(1 for r in rows if r['applied'])}/{len(rows)}",
        "pass_at_1": f"{sum(1 for r in rows if r['passed'])}/{len(rows)}",
        "cutoffs": sum(1 for r in rows if r["cutoff"]),
        "gate1_bit_exact_all": all(r["gate1_bit_exact"] for r in rows),
        "mean_gen": round(sum(gens) / n, 1),
        "median_gen": round(statistics.median(gens), 1) if gens else 0.0,
        "max_gen": max(gens) if gens else 0,
        "mean_ttft_ms": round(sum(r["ttft_ms"] for r in rows) / n, 1),
        "total_wall_s": round(sum(r["wall_s"] for r in rows), 1),
    }


def main() -> None:
    all_tasks = json.loads(PACK_PATH.read_text(encoding="utf-8"))
    django_tasks = [t for t in all_tasks if "django" in t["task_id"].lower()]
    py = VENV_DIR / "bin" / "python"
    if LOG_PATH.exists():
        LOG_PATH.unlink()
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    arms = [
        ("base_v041", "", 0.0),
        ("glue_dpo_v2_s050", LORA_V2, 0.50),
        ("glue_dpo_v2_s075", LORA_V2, 0.75),
    ]
    arm_rows: Dict[str, List[Dict[str, Any]]] = {name: [] for name, _, _ in arms}

    client = KVLinkDaemonClient(n_ctx=196608, writer_ctx=49152, n_batch=2048, gpu_id=1)
    try:
        preload = client.preload_lora(LORA_V2)
        print(f"Preloaded {LORA_V2} in {preload.get('load_ms', 0.0):.1f} ms", flush=True)

        for idx, task in enumerate(django_tasks):
            tid = task["task_id"]
            n_files = len(task["file_bricks"])
            q = task["questions"][0]
            parsed = [(parse_brick_path(br, i), br) for i, br in enumerate(task["file_bricks"])]
            ordered, hot_tabs = rank_files_by_prompt_overlap(q["prompt"], parsed) if n_files >= 2 else (parsed, [])

            files = []
            if n_files >= 2 and task.get("skeleton_map"):
                files.append({"id": "__repo_map__", "text": "\n" + task["skeleton_map"] + "\n"})
            for i, (fpath, br) in enumerate(ordered):
                files.append({"id": f"f{i:03d}_{Path(fpath).stem}", "text": "\n" + br + "\n"})

            ores = client.resident_open(system_text=SYSTEM_BASE, files=files, slack_tokens=256)
            h_open = ores["resident_hash"]
            if n_files >= 2:
                rich_binder = "\n" + task.get("rich_binder", task.get("binder", "")) + "\n"
            else:
                rich_binder = "\n--- END OF REPOSITORY CONTEXT ---\nProduce exact, minimal verbatim SEARCH/REPLACE blocks.\n"

            for arm_name, lpath, lscale in arms:
                t0 = time.monotonic()
                res = client.resident_step(
                    binder_text=rich_binder,
                    prompt_text=fmt_turn(q["prompt"]),
                    lora_path=lpath,
                    lora_scale=lscale,
                    max_new=HARD_MIN_MAX_NEW,
                    temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0,
                    seed=42 + idx,
                    capture_raw_output=True,
                )
                wall_s = time.monotonic() - t0
                g1_ok = (res["resident_hash"] == h_open)

                repo_dir = REPOS_DIR / task["repo"].replace("/", "__")
                checkout_clean(repo_dir, task["base_commit"])
                ok_apply, reason = apply_model_output(repo_dir, task["touched_files"], res["final_ans"])
                passed = False
                if ok_apply:
                    apply_patch(repo_dir, task["test_patch"])
                    passed, _ = run_instance_tests(task["repo"], repo_dir, py, task["FAIL_TO_PASS"], task["test_patch"])
                checkout_clean(repo_dir, task["base_commit"])

                with LOG_PATH.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({
                        "arm": arm_name, "task_id": tid, "lora_scale": lscale,
                        "gate1_bit_exact": g1_ok, "applied": ok_apply, "reason": reason,
                        "passed": passed, "res": res,
                    }) + "\n")

                row = {
                    "task_id": tid,
                    "ttft_ms": round(res["ttft_ms"], 1),
                    "gen_tokens": res["gen_tokens"],
                    "cutoff": res["cutoff"],
                    "applied": ok_apply,
                    "reason": reason,
                    "passed": passed,
                    "gate1_bit_exact": g1_ok,
                    "wall_s": round(wall_s, 1),
                }
                arm_rows[arm_name].append(row)
                print(
                    f"  [{idx+1}/6 {tid:22s} | {arm_name:16s}] app={int(ok_apply)} PASS={int(passed)} "
                    f"gen={res['gen_tokens']:5d} cut={res['cutoff']} ttft={res['ttft_ms']:5.1f}ms g1={g1_ok}",
                    flush=True,
                )

            report = {
                "benchmark": "stage22b_django6_ood_v2_ab",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "lora_gguf": LORA_V2,
                "zero_django_leakage": True,
                "gate1_bit_exact_all": all(all(r["gate1_bit_exact"] for r in v) for v in arm_rows.values()),
                "summary": {k: summarize(v) for k, v in arm_rows.items()},
                "arms": arm_rows,
            }
            OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    finally:
        client.close()


if __name__ == "__main__":
    main()

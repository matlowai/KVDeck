#!/usr/bin/env python3
"""Stage 15B (GPU 1): Full 12/12 External SWE-bench Verified Re-Run with KVLink v0.4.1 Winning Agentic Stack!

Combines every empirically proven zero-oracle lever from Stages 10-15A:
  - L1 Checkpointed Resident Repo (+256 live slack, kpool=4 aligned, parse_special=false)
  - Engine Law #6: Patchable Slot-0 __repo_map__ (for multi-file repos)
  - Engine Law #7: Single-File Guard (skip redundant Slot-0 map & multi-file join-table when n_files == 1)
  - Hypothesis H2: Rich AST-Symbol + Cross-File Import Back Join-Table Binder
  - Engine Law #8: Earned-Signal "Open-Tab Last" Ordering (ZERO oracle — lexical/symbol overlap with issue text only!)

Runs all 12/12 real sympy + django bugs with hard >= 65536 ceiling (n_ctx=196608), official Qwen4 sampling,
and default-ON raw <think> trace capture, then immediately runs real pytest / django runtests.py FAIL_TO_PASS grading!
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, "/mnt/work/AI/hq/labs/kv_bricks")

from eval_swebench_results import apply_model_output
from prepare_swebench_verified import REPOS_DIR, VENV_DIR, apply_patch, checkout_clean, run_instance_tests

from kvlink.client import HARD_MIN_MAX_NEW, KVLinkDaemonClient
from kvlink.join_table import rank_files_by_prompt_overlap

PACK_PATH = Path("/mnt/weights/ai/datasets/kv_code_bench/prepared/swebench_verified_exec.json")
LOG_PATH = Path("/mnt/weights/ai/kvlink/logs/stage15b_swebench12_v041_opentab_traces.jsonl")
OUT_JSON = ROOT / "experiments/results/stage15b_swebench12_v041_opentab_graded.json"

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

            t0 = time.monotonic()
            ores = client.resident_open(system_text=SYSTEM_BASE, files=files, slack_tokens=256)
            if n_files >= 2:
                rich_binder = "\n" + task.get("rich_binder", task.get("binder", "")) + "\n"
            else:
                rich_binder = "\n--- END OF REPOSITORY CONTEXT ---\nProduce exact, minimal verbatim SEARCH/REPLACE blocks.\n"

            res = client.resident_step(
                binder_text=rich_binder,
                prompt_text=fmt_turn(q["prompt"]),
                max_new=HARD_MIN_MAX_NEW,
                temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0,
                seed=42 + idx,
                capture_raw_output=True,
            )
            wall_s = time.monotonic() - t0

            # Real pytest / django runtests.py execution grade!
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
                f.write(json.dumps({"task_id": tid, "hot_tabs": hot_tabs, "applied": ok_apply, "reason": reason, "passed": passed, "res": res}) + "\n")

            row = {
                "task_id": tid,
                "repo": task["repo"],
                "n_files": n_files,
                "hot_tabs_earned": hot_tabs,
                "repo_tokens": ores["repo_tokens"],
                "open_ms": round(ores["open_ms"], 1),
                "ttft_ms": round(res["ttft_ms"], 1),
                "e2e_equiv_tps": round(res["e2e_equiv_tps"], 1),
                "gen_tokens": res["gen_tokens"],
                "gen_ms": round(res["gen_ms"], 1),
                "closed_think": res["closed_think"],
                "cutoff": res["cutoff"],
                "wall_s": round(wall_s, 1),
                "applied": ok_apply,
                "apply_reason": reason,
                "passed": passed,
                "test_tail": test_tail[-250:],
            }
            rows.append(row)
            print(
                f"  [{idx+1:2d}/12 {tid:22s}] apply={int(ok_apply)} ({reason:18s}) PASS={int(passed)} "
                f"ttft={res['ttft_ms']:5.1f}ms e2e={res['e2e_equiv_tps']:8.0f}t/s gen={res['gen_tokens']:5d} cut={res['cutoff']} hot={hot_tabs}",
                flush=True,
            )

            gens = [r["gen_tokens"] for r in rows]
            n_done = len(rows)
            n_pass = sum(1 for r in rows if r["passed"])
            n_app = sum(1 for r in rows if r["applied"])
            report = {
                "benchmark": "stage15b_swebench12_v041_opentab_graded",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "hard_min_max_new": HARD_MIN_MAX_NEW,
                "n_ctx": 196608,
                "sampling": {"temp": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0},
                "tasks_completed": n_done,
                "applied": f"{n_app}/{n_done}",
                "pass_at_1": f"{n_pass}/{n_done} ({100.0 * n_pass / n_done:.1f}%)",
                "sympy_pass": f"{sum(1 for r in rows if 'sympy' in r['task_id'] and r['passed'])}/{sum(1 for r in rows if 'sympy' in r['task_id'])}",
                "django_pass": f"{sum(1 for r in rows if 'django' in r['task_id'] and r['passed'])}/{sum(1 for r in rows if 'django' in r['task_id'])}",
                "cutoffs": sum(1 for r in rows if r["cutoff"] or not r["closed_think"]),
                "mean_gen": round(sum(gens) / n_done, 1),
                "max_gen": max(gens),
                "mean_ttft_ms": round(sum(r["ttft_ms"] for r in rows) / n_done, 1),
                "avg_e2e_tps": round(sum(r["e2e_equiv_tps"] for r in rows) / n_done, 1),
                "total_wall_s": round(sum(r["wall_s"] for r in rows), 1),
                "tasks": rows,
            }
            OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    finally:
        client.close()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Execution-grade KVLink Stage 10 (L1 Resident Patch) SWE-bench Verified 12/12 patches
using the exact real pytest / django runtests.py FAIL_TO_PASS harness!

Also handles fenced `python:<path>` headers (e.g. sympy-24066) and compares both
strict `### FILE:` and tolerant fenced-header apply/Pass@1 rates.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, "/mnt/work/AI/hq/labs/kv_bricks")
from eval_swebench_results import apply_model_output, extract_search_replace_blocks
from prepare_swebench_verified import REPOS_DIR, VENV_DIR, apply_patch, checkout_clean, run_instance_tests

ROOT = Path("/mnt/work/AI/KVLink")
PACK_PATH = Path("/mnt/weights/ai/datasets/kv_code_bench/prepared/swebench_verified_exec.json")
IN_JSON = ROOT / "experiments/results/stage10_swebench12_resident_receipt.json"
OUT_JSON = ROOT / "experiments/results/stage10_swebench12_resident_pytest_graded.json"


def normalize_fenced_file_header(ans: str) -> str:
    """Convert ```python:path/to/file.py into ### FILE: path/to/file.py for grading comparison."""
    return re.sub(
        r"```[a-zA-Z0-9_-]*:([A-Za-z0-9_./-]+\.py)\s*\n",
        r"### FILE: \1\n```python\n",
        ans,
    )


def main() -> None:
    in_json = Path(sys.argv[1]) if len(sys.argv) > 1 else IN_JSON
    out_json = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT_JSON
    pack = {t["task_id"]: t for t in json.loads(PACK_PATH.read_text(encoding="utf-8"))}
    src = json.loads(in_json.read_text(encoding="utf-8"))
    py = VENV_DIR / "bin" / "python"

    rows = []
    passed_strict = 0
    applied_strict = 0
    passed_tol = 0
    applied_tol = 0

    for t in src["tasks"]:
        tid = t["task_id"]
        meta = pack[tid]
        repo_slug = meta["repo"]
        repo_dir = REPOS_DIR / repo_slug.replace("/", "__")
        ans = t.get("final_ans", "")

        # 1. Exact GPU-0 eval_swebench_results grader (strict)
        checkout_clean(repo_dir, meta["base_commit"])
        ok_apply, reason = apply_model_output(repo_dir, meta["touched_files"], ans)
        passed = False
        tail = ""
        if ok_apply:
            apply_patch(repo_dir, meta["test_patch"])
            passed, tail = run_instance_tests(repo_slug, repo_dir, py, meta["FAIL_TO_PASS"], meta["test_patch"])

        # 2. Tolerant fenced header (only differs if strict failed to parse file header)
        ok_apply_tol, reason_tol, passed_tol_i, tail_tol = ok_apply, reason, passed, tail
        if not ok_apply:
            norm_ans = normalize_fenced_file_header(ans)
            if norm_ans != ans:
                checkout_clean(repo_dir, meta["base_commit"])
                ok_apply_tol, reason_tol = apply_model_output(repo_dir, meta["touched_files"], norm_ans)
                if ok_apply_tol:
                    apply_patch(repo_dir, meta["test_patch"])
                    passed_tol_i, tail_tol = run_instance_tests(
                        repo_slug, repo_dir, py, meta["FAIL_TO_PASS"], meta["test_patch"]
                    )

        checkout_clean(repo_dir, meta["base_commit"])
        applied_strict += int(ok_apply)
        passed_strict += int(passed)
        applied_tol += int(ok_apply_tol)
        passed_tol += int(passed_tol_i)
        rows.append({
            "task_id": tid,
            "repo": repo_slug,
            "repo_tokens": t["repo_tokens"],
            "open_ms": t["open_ms"],
            "ttft_ms": t["ttft_ms"],
            "e2e_equiv_tps": t["e2e_equiv_tps"],
            "gen_tokens": t["gen_tokens"],
            "gen_ms": t["gen_ms"],
            "wall_s": t["wall_s"],
            "cutoff": t["cutoff"],
            "applied_strict": ok_apply,
            "apply_reason_strict": reason,
            "passed_strict": passed,
            "applied_tolerant": ok_apply_tol,
            "apply_reason_tolerant": reason_tol,
            "passed_tolerant": passed_tol_i,
            "test_tail": tail_tol[-300:],
        })
        print(
            f"  {tid:24s} | gen={t['gen_tokens']:5d} | strict_apply={int(ok_apply)} ({reason:18s}) PASS={int(passed)}"
            + (f" | tol_apply={int(ok_apply_tol)} PASS={int(passed_tol_i)}" if ok_apply_tol != ok_apply else ""),
            flush=True,
        )

    n = len(rows)
    gens = [r["gen_tokens"] for r in rows]
    summary = {
        "benchmark": out_json.stem,
        "source_receipt": in_json.name,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "n": n,
        "applied_strict": f"{applied_strict}/{n}",
        "pass_at_1_strict": f"{passed_strict}/{n} ({100.0 * passed_strict / n:.1f}%)",
        "applied_tolerant": f"{applied_tol}/{n}",
        "pass_at_1_tolerant": f"{passed_tol}/{n} ({100.0 * passed_tol / n:.1f}%)",
        "cutoffs": sum(1 for r in rows if r["cutoff"]),
        "mean_gen": round(sum(gens) / n, 1),
        "max_gen": max(gens),
        "mean_ttft_ms": round(sum(r["ttft_ms"] for r in rows) / n, 1),
        "avg_e2e_tps": round(sum(r["e2e_equiv_tps"] for r in rows) / n, 1),
        "mean_wall_s": round(sum(r["wall_s"] for r in rows) / n, 1),
        "tasks": rows,
    }
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nREAL PYTEST SUMMARY ({in_json.name}): strict={summary['pass_at_1_strict']} (apply {summary['applied_strict']}) | tolerant={summary['pass_at_1_tolerant']} (apply {summary['applied_tolerant']}) | cutoffs={summary['cutoffs']} | MeanGen={summary['mean_gen']}")


if __name__ == "__main__":
    main()

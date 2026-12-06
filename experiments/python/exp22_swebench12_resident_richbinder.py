#!/usr/bin/env python3
"""Stage 13B (GPU 1): External SWE-bench Verified (12/12) on KVLink L1 Resident Patch + H2 Rich AST+Import Back Join-Table Binder!

Direct apples-to-apples paired A/B against Stage 10 (bare binder: 7/12 real pytest Pass@1,
MeanGen=16,349, 285k tok/s) — swaps ONLY `task["binder"]` -> `task["rich_binder"]` (H2)!
Same model, same seeds (42+idx), same n_ctx=196608, same hard >= 65536 ceiling, same official Qwen4 sampling.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from kvlink.client import HARD_MIN_MAX_NEW, KVLinkDaemonClient

PACK_PATH = Path("/mnt/weights/ai/datasets/kv_code_bench/prepared/swebench_verified_exec.json")
LOG_PATH = Path("/mnt/weights/ai/kvlink/logs/stage13b_swebench12_resident_richbinder_traces.jsonl")
OUT_JSON = ROOT / "experiments/results/stage13b_swebench12_resident_richbinder_receipt.json"

SYSTEM_BASE = (
    "<|im_start|>system\n"
    "You are an expert software engineer fixing real bugs in a Python repository mounted verbatim below.\n"
    "Produce exact, minimal SEARCH/REPLACE patches whose SEARCH blocks match the source files character-for-character.\n"
)


def fmt_turn(prompt: str) -> str:
    return f"<|im_end|>\n<|im_start|>user\n{prompt}\n<|im_end|>\n<|im_start|>assistant\n<think>\n"


def main() -> None:
    tasks = json.loads(PACK_PATH.read_text(encoding="utf-8"))
    if LOG_PATH.exists():
        LOG_PATH.unlink()
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    client = KVLinkDaemonClient(n_ctx=196608, writer_ctx=49152, n_batch=2048, gpu_id=1)
    try:
        for idx, task in enumerate(tasks):
            tid = task["task_id"]
            n_files = len(task["file_bricks"])
            # Engine Law #7 (Single-File Guard): skip redundant Slot-0 skeleton & multi-file join table when n_files == 1!
            files = []
            if n_files >= 2 and task.get("skeleton_map"):
                files.append({"id": "__repo_map__", "text": "\n" + task["skeleton_map"] + "\n"})
            for i, br in enumerate(task["file_bricks"]):
                files.append({"id": f"f{i:03d}", "text": "\n" + br + "\n"})

            t0 = time.monotonic()
            ores = client.resident_open(system_text=SYSTEM_BASE, files=files, slack_tokens=256)
            q = task["questions"][0]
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
            with LOG_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"task_id": tid, "res": res}) + "\n")
            row = {
                "task_id": tid,
                "repo_tokens": ores["repo_tokens"],
                "open_ms": round(ores["open_ms"], 1),
                "ttft_ms": round(res["ttft_ms"], 1),
                "e2e_equiv_tps": round(res["e2e_equiv_tps"], 1),
                "gen_tokens": res["gen_tokens"],
                "gen_ms": round(res["gen_ms"], 1),
                "closed_think": res["closed_think"],
                "cutoff": res["cutoff"],
                "wall_s": round(wall_s, 1),
                "final_ans": res["final_ans"],
            }
            rows.append(row)
            print(
                f"  [{idx+1:2d}/12 {tid:22s}] ttft={res['ttft_ms']:5.1f}ms e2e={res['e2e_equiv_tps']:8.0f}t/s "
                f"gen={res['gen_tokens']:5d} cut={res['cutoff']} wall={wall_s:5.1f}s",
                flush=True,
            )

            gens = [r["gen_tokens"] for r in rows]
            report = {
                "benchmark": "stage13b_swebench12_resident_richbinder",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "hard_min_max_new": HARD_MIN_MAX_NEW,
                "n_ctx": 196608,
                "tasks_completed": len(rows),
                "cutoffs": sum(1 for r in rows if r["cutoff"] or not r["closed_think"]),
                "mean_gen": round(sum(gens) / len(gens), 1),
                "max_gen": max(gens),
                "mean_ttft_ms": round(sum(r["ttft_ms"] for r in rows) / len(rows), 1),
                "avg_e2e_tps": round(sum(r["e2e_equiv_tps"] for r in rows) / len(rows), 1),
                "total_wall_s": round(sum(r["wall_s"] for r in rows), 1),
                "tasks": rows,
            }
            OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
            OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    finally:
        client.close()


if __name__ == "__main__":
    main()

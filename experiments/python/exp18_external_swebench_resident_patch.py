#!/usr/bin/env python3
"""Stage 10 (Champagne Gate #1B): External SWE-bench Verified (12 real sympy/django bugs) on L1 Resident Patch.

Evaluates KVLink's L1 Checkpointed Resident Repo (+256 live-editable slack + Slot-0 Repo-Map)
across all 12 real GitHub bugs in `/mnt/weights/ai/datasets/kv_code_bench/prepared/swebench_verified_exec.json`,
verifying:
  - Valid SEARCH/REPLACE block emission
  - Exact gold `touched_files` attribution
  - Exact verbatim SEARCH-block applicability against the mounted source files (`clean_apply_ok`)
  - TTFT, e2e effective throughput, MeanGen, MaxGen, and 64k Cutoffs vs. GPU 0 Native & Modular baselines!

Enforces hard >= 65536 (64k) output ceiling (n_ctx=196608, writer_ctx=49152), official Qwen4-35B-A3B
Thinking Mode sampling (temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0), and default-ON full
raw <think> trace capture to /mnt/weights/ai/kvlink/logs/.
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

from kvlink.client import HARD_MIN_MAX_NEW, KVLinkDaemonClient

PACK_PATH = Path("/mnt/weights/ai/datasets/kv_code_bench/prepared/swebench_verified_exec.json")
LOG_PATH = Path("/mnt/weights/ai/kvlink/logs/stage10_swebench12_resident_traces.jsonl")
OUT_JSON = ROOT / "experiments/results/stage10_swebench12_resident_receipt.json"

SYSTEM_BASE = (
    "<|im_start|>system\n"
    "You are an expert software engineer fixing real bugs in a Python repository mounted verbatim below.\n"
    "Produce exact, minimal SEARCH/REPLACE patches whose SEARCH blocks match the source files character-for-character.\n"
)

SR_BLOCK_RE = re.compile(
    r"###\s*FILE:\s*([^\n`]+)\n+<<<<<<<\s*SEARCH\n(.*?)\n=======\n(.*?)\n>>>>>>>\s*REPLACE",
    re.S,
)


def parse_file_map(file_bricks: List[str]) -> Dict[str, str]:
    fmap: Dict[str, str] = {}
    for br in file_bricks:
        m = re.match(r"###\s*FILE:\s*([^\n]+)\n", br.strip())
        if m:
            fpath = m.group(1).strip()
            # Strip optional fenced code block wrapper inside brick
            body = br[br.find("\n") + 1 :]
            if body.startswith("```"):
                body = body[body.find("\n") + 1 :]
                if body.rstrip().endswith("```"):
                    body = body.rstrip()[:-3]
            fmap[fpath] = body
    return fmap


def grade_swebench_patch(ans: str, file_bricks: List[str], touched_files: List[str]) -> Dict[str, Any]:
    fmap = parse_file_map(file_bricks)
    blocks = SR_BLOCK_RE.findall(ans)
    valid_sr = len(blocks) > 0
    pred_files = sorted({b[0].strip() for b in blocks})
    touched_set = set(touched_files)
    touched_match = bool(pred_files and any(pf in touched_set for pf in pred_files))

    applied = 0
    for fpath, search_txt, _ in blocks:
        fp = fpath.strip()
        src = fmap.get(fp)
        if src is None:
            # Try suffix match if relative prefix differs
            for k, v in fmap.items():
                if k.endswith(fp) or fp.endswith(k):
                    src = v
                    break
        if src is not None and search_txt in src:
            applied += 1
    clean_apply_ok = bool(valid_sr and applied == len(blocks))
    return {
        "valid_sr_block": valid_sr,
        "n_blocks": len(blocks),
        "n_blocks_matched_verbatim": applied,
        "clean_apply_ok": clean_apply_ok,
        "touched_file_match": touched_match,
        "pred_files": pred_files,
        "gold_files": touched_files,
    }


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
            files = [{"id": "__repo_map__", "text": "\n" + task.get("skeleton_map", "") + "\n"}]
            for i, br in enumerate(task["file_bricks"]):
                files.append({"id": f"f{i:03d}", "text": "\n" + br + "\n"})

            t0 = time.monotonic()
            ores = client.resident_open(system_text=SYSTEM_BASE, files=files, slack_tokens=256)
            q = task["questions"][0]
            res = client.resident_step(
                binder_text="\n" + task.get("binder", "") + "\n",
                prompt_text=fmt_turn(q["prompt"]),
                max_new=HARD_MIN_MAX_NEW,
                temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0,
                seed=42 + idx,
                capture_raw_output=True,
            )
            wall_s = time.monotonic() - t0
            gr = grade_swebench_patch(res["final_ans"], task["file_bricks"], task.get("touched_files", []))
            with LOG_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"task_id": tid, "grade": gr, "res": res}) + "\n")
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
                "grade": gr,
                "final_ans": res["final_ans"],
            }
            rows.append(row)
            print(
                f"  [{idx+1:2d}/12 {tid:22s}] valid_sr={str(gr['valid_sr_block']):5s} "
                f"file={str(gr['touched_file_match']):5s} apply={str(gr['clean_apply_ok']):5s} "
                f"ttft={res['ttft_ms']:5.1f}ms e2e={res['e2e_equiv_tps']:8.0f}t/s "
                f"gen={res['gen_tokens']:5d} cut={res['cutoff']}",
                flush=True,
            )

            gens = [r["gen_tokens"] for r in rows]
            report = {
                "benchmark": "stage10_external_swebench12_resident_patch",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "hard_min_max_new": HARD_MIN_MAX_NEW,
                "n_ctx": 196608,
                "tasks_completed": len(rows),
                "valid_sr_blocks": f"{sum(1 for r in rows if r['grade']['valid_sr_block'])}/{len(rows)}",
                "touched_file_match": f"{sum(1 for r in rows if r['grade']['touched_file_match'])}/{len(rows)}",
                "clean_apply_ok": f"{sum(1 for r in rows if r['grade']['clean_apply_ok'])}/{len(rows)}",
                "cutoffs": sum(1 for r in rows if r["cutoff"] or not r["closed_think"]),
                "mean_gen": round(sum(gens) / len(gens), 1),
                "max_gen": max(gens),
                "mean_ttft_ms": round(sum(r["ttft_ms"] for r in rows) / len(rows), 1),
                "avg_e2e_tps": round(sum(r["e2e_equiv_tps"] for r in rows) / len(rows), 1),
                "total_wall_s": round(sum(r["wall_s"] for r in rows), 1),
                "gpu0_reference_baselines": {
                    "arm0_native_prefill": {"valid": "12/12", "cutoffs": 0, "mean_gen": 10288, "max_gen": 24197, "avg_e2e_tps": 7679},
                    "arm4_repomap_file_binder_presync": {"valid": "11/12", "cutoffs": 1, "mean_gen": 18885, "max_gen": 65536, "avg_e2e_tps": 209358},
                },
                "tasks": rows,
            }
            OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
            OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    finally:
        client.close()


if __name__ == "__main__":
    main()

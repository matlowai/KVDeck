#!/usr/bin/env python3
"""Stage 11 (External CodeBench Trifecta #3): LongBench v2 Code (12/12 up to 115k tok).

Apples-to-apples 64k-compliant, official-Qwen4-sampling head-to-head showdown across all 12
external GitHub repository comprehension MCQs in:
  `/mnt/weights/ai/datasets/kv_code_bench/prepared/longbench_v2_code_12q.json`

Compares:
  - L0_native_prefill      : Monolithic native_step (no slack, exact same prompt)
  - L2_resident_patch_law6 : KVLink L1 Checkpointed Resident Repo (+256 live-editable slack
                             per file + patchable Slot-0 __repo_map__ + Binder)

Enforces hard >= 65536 (64k) output ceiling (n_ctx=229376 so even 120k+ slack + 65536 fits),
official Qwen4-35B-A3B Thinking Mode sampling (temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0),
and default-ON full raw <think> trace capture to /mnt/weights/ai/kvlink/logs/.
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

PACK_PATH = Path("/mnt/weights/ai/datasets/kv_code_bench/prepared/longbench_v2_code_12q.json")
LOG_PATH = Path("/mnt/weights/ai/kvlink/logs/stage11_lbv2_12q_traces.jsonl")
OUT_JSON = ROOT / "experiments/results/stage11_lbv2_12q_showdown.json"

SYSTEM_BASE = (
    "<|im_start|>system\n"
    "You are an expert software engineer answering deep architectural and implementation questions "
    "about the real code repository mounted verbatim below.\n"
    "Verify every claim directly against the source code and end with the exact required line "
    "`FINAL_CHOICE: <A|B|C|D>`.\n"
)

STRICT_RE = re.compile(r"FINAL_CHOICE\s*:\s*`?\*?\*?([A-D])`?\*?\*?\b", re.IGNORECASE)
FALLBACK_RE = re.compile(
    r"(?:final\s*(?:answer|choice)|correct\s*(?:answer|option|choice))\s*(?:is|:)\s*`?\*?\*?([A-D])\b",
    re.IGNORECASE,
)


def parse_mcq(ans: str) -> Dict[str, Any]:
    strict_matches = STRICT_RE.findall(ans or "")
    if strict_matches:
        pred = strict_matches[-1].upper()
        return {"pred": pred, "strict_format": True}
    fb = FALLBACK_RE.findall(ans or "")
    if fb:
        return {"pred": fb[-1].upper(), "strict_format": False}
    lines = [ln.strip().strip("*` .()") for ln in (ans or "").splitlines() if ln.strip()]
    for ln in reversed(lines[-5:]):
        if ln.upper() in ("A", "B", "C", "D"):
            return {"pred": ln.upper(), "strict_format": False}
    return {"pred": "", "strict_format": False}


def fmt_turn(prompt: str) -> str:
    return f"<|im_end|>\n<|im_start|>user\n{prompt}\n<|im_end|>\n<|im_start|>assistant\n<think>\n"


def summarize_arm(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = max(1, len(rows))
    gens = [r["gen_tokens"] for r in rows]
    correct = sum(1 for r in rows if r["correct"])
    strict_ok = sum(1 for r in rows if r["correct"] and r["strict_format"])
    easy_rows = [r for r in rows if r["difficulty"] == "easy"]
    hard_rows = [r for r in rows if r["difficulty"] == "hard"]
    return {
        "n": len(rows),
        "accuracy": f"{correct}/{len(rows)} ({100.0 * correct / n:.1f}%)",
        "correct": correct,
        "strict_pass": strict_ok,
        "easy": f"{sum(1 for r in easy_rows if r['correct'])}/{len(easy_rows)}",
        "hard": f"{sum(1 for r in hard_rows if r['correct'])}/{len(hard_rows)}",
        "cutoffs": sum(1 for r in rows if r["cutoff"] or not r["closed_think"]),
        "mean_gen": round(sum(gens) / n, 1),
        "max_gen": max(gens) if gens else 0,
        "mean_ttft_ms": round(sum(r["ttft_ms"] for r in rows) / n, 1),
        "avg_e2e_tps": round(sum(r["e2e_equiv_tps"] for r in rows) / n, 1),
        "total_wall_s": round(sum(r["wall_s"] for r in rows), 1),
    }


def main() -> None:
    tasks = json.loads(PACK_PATH.read_text(encoding="utf-8"))
    if LOG_PATH.exists():
        LOG_PATH.unlink()
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    arm_rows: Dict[str, List[Dict[str, Any]]] = {
        "L0_native_prefill": [],
        "L2_resident_patch_law6": [],
    }

    client = KVLinkDaemonClient(n_ctx=229376, writer_ctx=49152, n_batch=2048, gpu_id=1)
    try:
        for idx, task in enumerate(tasks):
            tid = task["task_id"]
            diff = task.get("difficulty", "unknown")
            q = task["questions"][0]
            gold = q["answer"].strip().upper()
            skel = "\n" + task.get("skeleton_map", "") + "\n"
            binder = "\n" + task.get("binder", "") + "\n"
            turn = fmt_turn(q["prompt"])

            # Arm 1: L0_native_prefill (monolithic prompt, identical content, zero slack)
            full_text = (
                SYSTEM_BASE
                + skel
                + "".join("\n" + br + "\n" for br in task["file_bricks"])
                + binder
                + turn
            )
            t0 = time.monotonic()
            nres = client.native_step(
                full_text=full_text,
                max_new=HARD_MIN_MAX_NEW,
                temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0,
                seed=42 + idx,
                capture_raw_output=True,
            )
            wall_n = time.monotonic() - t0
            parsed_n = parse_mcq(nres["final_ans"])
            ok_n = parsed_n["pred"] == gold
            ptoks = nres.get("prompt_tokens", 0)
            ttft_n = nres.get("ttft_ms", 0.0)
            e2e_n = (ptoks / (ttft_n / 1000.0)) if ttft_n > 0 else 0.0
            with LOG_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"arm": "L0_native_prefill", "task_id": tid, "gold": gold, "parsed": parsed_n, "ok": ok_n, "res": nres}) + "\n")
            arm_rows["L0_native_prefill"].append({
                "task_id": tid,
                "difficulty": diff,
                "gold": gold,
                "pred": parsed_n["pred"],
                "correct": ok_n,
                "strict_format": parsed_n["strict_format"],
                "repo_tokens": ptoks,
                "ttft_ms": round(ttft_n, 1),
                "e2e_equiv_tps": round(e2e_n, 1),
                "gen_tokens": nres["gen_tokens"],
                "closed_think": nres["closed_think"],
                "cutoff": nres["cutoff"],
                "wall_s": round(wall_n, 1),
            })
            print(
                f"  [{idx+1:2d}/12 {tid:16s} {diff:4s}] L0_NATIVE   gold={gold} pred={parsed_n['pred'] or '-':1s} "
                f"ok={str(ok_n):5s} tok={ptoks:6d} ttft={ttft_n:7.1f}ms e2e={e2e_n:8.0f}t/s gen={nres['gen_tokens']:5d} cut={nres['cutoff']}",
                flush=True,
            )

            # Arm 2: L2_resident_patch_law6 (+256 live slack + Slot-0 __repo_map__ + Binder)
            files = [{"id": "__repo_map__", "text": skel}]
            for i, br in enumerate(task["file_bricks"]):
                files.append({"id": f"f{i:03d}", "text": "\n" + br + "\n"})
            t1 = time.monotonic()
            ores = client.resident_open(system_text=SYSTEM_BASE, files=files, slack_tokens=256)
            rres = client.resident_step(
                binder_text=binder,
                prompt_text=turn,
                max_new=HARD_MIN_MAX_NEW,
                temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0,
                seed=42 + idx,
                capture_raw_output=True,
            )
            wall_r = time.monotonic() - t1
            parsed_r = parse_mcq(rres["final_ans"])
            ok_r = parsed_r["pred"] == gold
            with LOG_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"arm": "L2_resident_patch_law6", "task_id": tid, "gold": gold, "parsed": parsed_r, "ok": ok_r, "open_ms": ores["open_ms"], "res": rres}) + "\n")
            arm_rows["L2_resident_patch_law6"].append({
                "task_id": tid,
                "difficulty": diff,
                "gold": gold,
                "pred": parsed_r["pred"],
                "correct": ok_r,
                "strict_format": parsed_r["strict_format"],
                "repo_tokens": ores["repo_tokens"],
                "open_ms": round(ores["open_ms"], 1),
                "ttft_ms": round(rres["ttft_ms"], 1),
                "e2e_equiv_tps": round(rres["e2e_equiv_tps"], 1),
                "gen_tokens": rres["gen_tokens"],
                "closed_think": rres["closed_think"],
                "cutoff": rres["cutoff"],
                "wall_s": round(wall_r, 1),
            })
            print(
                f"  [{idx+1:2d}/12 {tid:16s} {diff:4s}] L2_RESIDENT gold={gold} pred={parsed_r['pred'] or '-':1s} "
                f"ok={str(ok_r):5s} tok={ores['repo_tokens']:6d} ttft={rres['ttft_ms']:7.1f}ms e2e={rres['e2e_equiv_tps']:8.0f}t/s gen={rres['gen_tokens']:5d} cut={rres['cutoff']}",
                flush=True,
            )

            report = {
                "benchmark": "stage11_external_lbv2_12q_showdown",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "hard_min_max_new": HARD_MIN_MAX_NEW,
                "n_ctx": 229376,
                "sampling": {"temp": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0},
                "tasks_completed": idx + 1,
                "summary": {k: summarize_arm(v) for k, v in arm_rows.items()},
                "arms": arm_rows,
            }
            OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
            OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    finally:
        client.close()


if __name__ == "__main__":
    main()

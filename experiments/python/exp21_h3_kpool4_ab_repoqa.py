#!/usr/bin/env python3
"""Stage 13A (GPU 1): Clean Causal A/B of H3 (kpool=4 Block-Phase Alignment) + H2 (Rich AST+Import Back Join-Table) + H6 (Cohesive Packing).

Uses KVLink v0.4 `kvlink-daemon` (sync-fixed + parse_special=false + optional align_kpool4)
on external GitHub RepoQA (`Ciphey` 44-file 49k tok + `reactpy` 39-file 55k tok — the exact two
high-brick-count repos where Modular .kvb suffered seam-straddling indexer entropy!).

Three controlled Modular .kvb arms (exact official Qwen4 sampling, hard >= 65536 floor):
  - M0_unaligned_bare  : align_kpool4=False + bare binder (control)
  - M1_kpool4_bare     : align_kpool4=True  + bare binder (PURE H3 causal isolation!)
  - M2_kpool4_h2_h6    : align_kpool4=True  + H2 Rich AST+Import Join-Table + H6 Cohesive 4k-8k Packing!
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
from kvlink.join_table import build_rich_join_table, pack_cohesive_files

PACK_PATH = Path("/mnt/weights/ai/datasets/kv_code_bench/prepared/repoqa_4repos_40q.json")
LOG_PATH = Path("/mnt/weights/ai/kvlink/logs/stage13a_h3_kpool4_ab_traces.jsonl")
OUT_JSON = ROOT / "experiments/results/stage13a_h3_kpool4_ab_receipt.json"

TARGET_REPOS = {"Ciphey", "reactpy"}

SYSTEM_BASE = (
    "<|im_start|>system\n"
    "You are an expert code-search engineer inspecting a multi-file Python repository mounted below.\n"
    "Locate the exact function matching the user's description and end with:\n"
    "`FINAL_ANSWER: <file_path>::<function_name>`\n"
)


def parse_file_bricks(file_bricks: List[str]) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for i, br in enumerate(file_bricks):
        m = re.match(r"###\s*FILE:\s*([^\n]+)", br.strip())
        fid = m.group(1).strip() if m else f"file_{i:03d}.py"
        out.append((fid, br))
    return out


def grade_repoqa(ans: str, gold_func: str, gold_path: str) -> Dict[str, bool]:
    low = (ans or "").lower()
    func_ok = gold_func.lower() in low
    path_ok = gold_path.lower() in low or Path(gold_path).name.lower() in low
    strict_ok = func_ok and (gold_path.lower() in low)
    return {"func_ok": func_ok, "path_ok": path_ok, "strict_ok": strict_ok}


def fmt_turn(prompt: str) -> str:
    return f"<|im_end|>\n<|im_start|>user\n{prompt}\n<|im_end|>\n<|im_start|>assistant\n<think>\n"


def run_arm(
    client: KVLinkDaemonClient,
    task: Dict[str, Any],
    arm_name: str,
    align_kpool4: bool,
    use_rich_binder: bool,
    use_cohesive_pack: bool,
) -> Dict[str, Any]:
    tid = task["task_id"]
    parsed_files = parse_file_bricks(task["file_bricks"])
    primer_text = SYSTEM_BASE + "\n" + task.get("skeleton_map", "") + "\n"
    if len(primer_text) < 2400:
        # In-domain padding from rich join table (never off-domain prose!)
        primer_text += "\n" + build_rich_join_table(parsed_files, header_label="REPO STRUCTURAL INDEX")

    t0 = time.monotonic()
    pres = client.set_primer(primer_text, keep_b0=True, align_kpool4=align_kpool4)

    brick_ids: List[str] = []
    if use_cohesive_pack:
        packed = pack_cohesive_files(parsed_files, target_chars=18000, max_chars=32000)
        for idx, pk in enumerate(packed):
            bid = f"{arm_name}_{tid}_pk{idx:02d}"
            client.compile_brick(bid, "\n" + str(pk["text"]) + "\n", align_kpool4=align_kpool4)
            brick_ids.append(bid)
    else:
        for idx, (_, br_txt) in enumerate(parsed_files):
            bid = f"{arm_name}_{tid}_f{idx:03d}"
            client.compile_brick(bid, "\n" + br_txt + "\n", align_kpool4=align_kpool4)
            brick_ids.append(bid)
    compile_ms = (time.monotonic() - t0) * 1000.0

    binder = (
        build_rich_join_table(parsed_files, header_label=f"LIVE LINKAGE JOIN-TABLE ({tid})")
        if use_rich_binder
        else ("\n" + task.get("binder", "") + "\n")
    )

    q_rows = []
    for qi, q in enumerate(task["questions"]):
        res = client.link_and_step(
            brick_ids=brick_ids,
            binder_text=binder,
            prompt_text=fmt_turn(q["prompt"]),
            include_b0=True,
            use_seq_cp_pool=True,
            max_new=HARD_MIN_MAX_NEW,
            temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0,
            seed=42 + qi,
            capture_raw_output=True,
        )
        gr = grade_repoqa(res["final_ans"], q["target_name"], q.get("target_path", ""))
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"arm": arm_name, "repo": tid, "qid": q["qid"], "grade": gr, "res": res}) + "\n")
        q_rows.append({
            "qid": q["qid"],
            "func_ok": gr["func_ok"],
            "strict_ok": gr["strict_ok"],
            "linked_tokens": res["linked_tokens"],
            "asm_ms": round(res["asm_ms"], 1),
            "ttft_ms": round(res["ttft_ms"], 1),
            "e2e_equiv_tps": round(res["e2e_equiv_tps"], 1),
            "gen_tokens": res["gen_tokens"],
            "gen_ms": round(res["gen_ms"], 1),
            "closed_think": res["closed_think"],
            "cutoff": res["cutoff"],
        })
    for bid in brick_ids:
        client.free_brick(bid)

    wall_s = time.monotonic() - t0
    gens = [r["gen_tokens"] for r in q_rows]
    summary = {
        "repo": tid,
        "arm": arm_name,
        "n_bricks": len(brick_ids),
        "primer_tokens": pres["primer_tokens"],
        "align_kpool4": align_kpool4,
        "use_rich_binder": use_rich_binder,
        "use_cohesive_pack": use_cohesive_pack,
        "func_acc": f"{sum(1 for r in q_rows if r['func_ok'])}/{len(q_rows)}",
        "strict_acc": f"{sum(1 for r in q_rows if r['strict_ok'])}/{len(q_rows)}",
        "cutoffs": sum(1 for r in q_rows if r["cutoff"] or not r["closed_think"]),
        "mean_gen": round(sum(gens) / len(gens), 1),
        "max_gen": max(gens),
        "mean_ttft_ms": round(sum(r["ttft_ms"] for r in q_rows) / len(q_rows), 1),
        "avg_e2e_tps": round(sum(r["e2e_equiv_tps"] for r in q_rows) / len(q_rows), 1),
        "compile_ms": round(compile_ms, 1),
        "total_wall_s": round(wall_s, 1),
        "questions": q_rows,
    }
    print(
        f"  [{tid:10s} | {arm_name:18s} | {len(brick_ids):2d}B] "
        f"func={summary['func_acc']:5s} strict={summary['strict_acc']:5s} cut={summary['cutoffs']} "
        f"MeanGen={summary['mean_gen']:6.1f} MaxGen={summary['max_gen']:5d} "
        f"e2e={summary['avg_e2e_tps']:8.0f}t/s wall={wall_s:5.1f}s",
        flush=True,
    )
    return summary


def main() -> None:
    tasks = [t for t in json.loads(PACK_PATH.read_text(encoding="utf-8")) if any(k in t["task_id"] for k in TARGET_REPOS)]
    if LOG_PATH.exists():
        LOG_PATH.unlink()
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    arms = [
        ("M0_unaligned_bare", False, False, False),
        ("M1_kpool4_bare",    True,  False, False),
        ("M2_kpool4_h2_h6",   True,  True,  True),
    ]
    results = []
    client = KVLinkDaemonClient(n_ctx=196608, writer_ctx=49152, n_batch=2048, gpu_id=1)
    try:
        for task in tasks:
            for arm_name, k4, rb, cp in arms:
                results.append(run_arm(client, task, arm_name, k4, rb, cp))
                OUT_JSON.write_text(json.dumps({
                    "benchmark": "stage13a_h3_kpool4_h2_h6_ab_modular",
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "hard_min_max_new": HARD_MIN_MAX_NEW,
                    "sampling": {"temp": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0},
                    "runs": results,
                }, indent=2), encoding="utf-8")
    finally:
        client.close()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Stage 14 (GPU 1): Complete 40/40Q External RepoQA Showdown on KVLink v0.4 Modular .kvb (H3+H2+H6)!

Runs KVLink v0.4's unified Modular .kvb stack:
  - llama_synchronize(writer_ctx) (zero L31-L39 CUDA stream bleed)
  - parse_special=false on repository bricks (zero control-token injection)
  - H3: align_kpool4=True (len % 4 == 0 block-phase alignment, 0 ms cost)
  - H2: Rich AST-Symbol + Cross-File Import Back Join-Table Binder
  - H6: Cohesive 4k-8k package brick packing (target_chars=18000, max_chars=32000)

Evaluates ALL 4 external GitHub repositories (40 blind needle-function questions up to 110k+ tok):
  marshmallow-code/marshmallow, Ciphey/Ciphey, reactive-python/reactpy, psf/black.
Enforces hard >= 65536 ceiling (n_ctx=196608), official Qwen4 sampling, and default-ON raw <think> logging.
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
LOG_PATH = Path("/mnt/weights/ai/kvlink/logs/stage14_repoqa40_modular_v04_traces.jsonl")
OUT_JSON = ROOT / "experiments/results/stage14_repoqa40_modular_v04_receipt.json"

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


def main() -> None:
    tasks = json.loads(PACK_PATH.read_text(encoding="utf-8"))
    if LOG_PATH.exists():
        LOG_PATH.unlink()
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    repo_rows: List[Dict[str, Any]] = []
    all_qs: List[Dict[str, Any]] = []
    client = KVLinkDaemonClient(n_ctx=196608, writer_ctx=49152, n_batch=2048, gpu_id=1)
    try:
        for task in tasks:
            tid = task["task_id"]
            parsed_files = parse_file_bricks(task["file_bricks"])
            primer_text = SYSTEM_BASE + "\n" + task.get("skeleton_map", "") + "\n"
            if len(primer_text) < 2400:
                primer_text += "\n" + build_rich_join_table(parsed_files, header_label="REPO STRUCTURAL INDEX")

            t0 = time.monotonic()
            pres = client.set_primer(primer_text, keep_b0=True, align_kpool4=True)
            packed = pack_cohesive_files(parsed_files, target_chars=18000, max_chars=32000)
            brick_ids: List[str] = []
            for idx, pk in enumerate(packed):
                bid = f"v04_{tid}_pk{idx:02d}"
                client.compile_brick(bid, "\n" + str(pk["text"]) + "\n", align_kpool4=True)
                brick_ids.append(bid)
            compile_ms = (time.monotonic() - t0) * 1000.0

            binder = build_rich_join_table(parsed_files, header_label=f"LIVE LINKAGE JOIN-TABLE ({tid})")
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
                    f.write(json.dumps({"repo": tid, "qid": q["qid"], "grade": gr, "res": res}) + "\n")
                qrow = {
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
                }
                q_rows.append(qrow)
                all_qs.append(qrow)
            for bid in brick_ids:
                client.free_brick(bid)

            wall_s = time.monotonic() - t0
            gens = [r["gen_tokens"] for r in q_rows]
            rrow = {
                "repo": tid,
                "orig_files": len(parsed_files),
                "cohesive_bricks": len(brick_ids),
                "linked_tokens": q_rows[0]["linked_tokens"],
                "primer_tokens": pres["primer_tokens"],
                "func_acc": f"{sum(1 for r in q_rows if r['func_ok'])}/{len(q_rows)}",
                "strict_acc": f"{sum(1 for r in q_rows if r['strict_ok'])}/{len(q_rows)}",
                "cutoffs": sum(1 for r in q_rows if r["cutoff"] or not r["closed_think"]),
                "mean_gen": round(sum(gens) / len(gens), 1),
                "max_gen": max(gens),
                "mean_ttft_ms": round(sum(r["ttft_ms"] for r in q_rows) / len(q_rows), 1),
                "avg_e2e_tps": round(sum(r["e2e_equiv_tps"] for r in q_rows) / len(q_rows), 1),
                "compile_ms": round(compile_ms, 1),
                "wall_s": round(wall_s, 1),
                "questions": q_rows,
            }
            repo_rows.append(rrow)
            print(
                f"  [{tid:34s} | {len(parsed_files):2d}F->{len(brick_ids):2d}B | {rrow['linked_tokens']:6d}t] "
                f"func={rrow['func_acc']:5s} strict={rrow['strict_acc']:5s} cut={rrow['cutoffs']} "
                f"MeanGen={rrow['mean_gen']:6.1f} MaxGen={rrow['max_gen']:5d} e2e={rrow['avg_e2e_tps']:8.0f}t/s wall={wall_s:5.1f}s",
                flush=True,
            )

            all_gens = [r["gen_tokens"] for r in all_qs]
            report = {
                "benchmark": "stage14_repoqa40_modular_v04",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "hard_min_max_new": HARD_MIN_MAX_NEW,
                "sampling": {"temp": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0},
                "repos_completed": len(repo_rows),
                "total_q": len(all_qs),
                "func_acc": f"{sum(1 for r in all_qs if r['func_ok'])}/{len(all_qs)}",
                "strict_acc": f"{sum(1 for r in all_qs if r['strict_ok'])}/{len(all_qs)}",
                "cutoffs": sum(1 for r in all_qs if r["cutoff"] or not r["closed_think"]),
                "mean_gen": round(sum(all_gens) / len(all_gens), 1),
                "max_gen": max(all_gens),
                "mean_ttft_ms": round(sum(r["ttft_ms"] for r in all_qs) / len(all_qs), 1),
                "avg_e2e_tps": round(sum(r["e2e_equiv_tps"] for r in all_qs) / len(all_qs), 1),
                "total_wall_s": round(sum(r["wall_s"] for r in repo_rows), 1),
                "repos": repo_rows,
            }
            OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    finally:
        client.close()


if __name__ == "__main__":
    main()

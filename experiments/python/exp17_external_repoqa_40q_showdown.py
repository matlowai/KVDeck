#!/usr/bin/env python3
"""Stage 9 (Champagne Gate #1): Full 4-Repo External GitHub RepoQA (40Q up to 107k tok).

Evaluates KVLink's two post-syncfix / Law-#6 engines on the EXACT uncontrolled external
GitHub RepoQA 4-repo pack (`marshmallow`, `Ciphey`, `reactpy`, `psf/black`, 40Q total):
  - E2_resident_patch_law6 : L1 Checkpointed Resident Repo (+256 live-editable slack + Slot-0 map)
  - E1_modular_kvb_syncfix : Sync-Fixed Warm-Canonical .kvb + seq_cp warm pool + Repo-Map + Binder

Compares directly against `codebench_repoqa_40q_results.json` baselines:
  - arm0_native_prefill (Normal KV): 40/40 func, 40/40 strict, MeanGen=750, 7,286 tok/s
  - arm4_repomap_file_binder (pre-syncfix Modular .kvb): 37/40 func, 30/40 (75%) strict, MeanGen=2,338

Enforces hard >= 65536 (64k) output ceiling (n_ctx=196608, writer_ctx=49152), official
Qwen4-35B-A3B Thinking Mode sampling (temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0),
and default-ON full raw <think> trace capture to /mnt/weights/ai/kvlink/logs/.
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
from kvlink.systems import NEUTRAL_WARM_FLOOR_PAD

PACK_PATH = Path("/mnt/weights/ai/datasets/kv_code_bench/prepared/repoqa_4repos_40q.json")
LOG_DIR = Path("/mnt/weights/ai/kvlink/logs")
OUT_JSON = ROOT / "experiments/results/stage9_external_repoqa_40q_showdown.json"

SYSTEM_BASE = (
    "<|im_start|>system\n"
    "You are an expert software engineer locating exact functions in a repository mounted verbatim below.\n"
    "Locate the exact file path and function name from the source code and end with the exact requested `ANSWER:` line.\n"
)


def grade_repoqa(ans: str, target_path: str, target_name: str) -> Dict[str, bool]:
    # Extract ANSWER: <path> | <func> line if present, else fallback to full ans
    m = re.search(r"ANSWER\s*:\s*([^\n|]+)\|\s*([^\n]+)", ans, re.I)
    if m:
        pred_path = m.group(1).strip().strip("`'\" ")
        pred_func = m.group(2).strip().strip("`'\" ()")
        # Handle Class.method or bare method
        pred_func_tail = pred_func.split(".")[-1]
        func_hit = (pred_func == target_name) or (pred_func_tail == target_name)
        path_exact = (target_path in pred_path) or (pred_path.lstrip("./") == target_path.lstrip("./"))
    else:
        func_hit = bool(re.search(rf"\b{re.escape(target_name)}\b", ans))
        path_exact = target_path in ans
    return {
        "func_hit": func_hit,
        "path_exact": path_exact,
        "strict_pass": bool(func_hit and path_exact),
    }


def fmt_turn(prompt: str) -> str:
    return f"<|im_end|>\n<|im_start|>user\n{prompt}\n<|im_end|>\n<|im_start|>assistant\n<think>\n"


def eval_repo_resident(client: KVLinkDaemonClient, task: Dict[str, Any], log_p: Path) -> Dict[str, Any]:
    tid = task["task_id"]
    files = [{"id": "__repo_map__", "text": "\n" + task.get("skeleton_map", "") + "\n"}]
    for i, body in enumerate(task["file_bricks"]):
        files.append({"id": f"f{i:03d}", "text": "\n" + body + "\n"})

    t0 = time.monotonic()
    ores = client.resident_open(system_text=SYSTEM_BASE, files=files, slack_tokens=256)
    repo_tokens = ores["repo_tokens"]
    open_ms = ores["open_ms"]
    binder = "\n" + task.get("binder", "") + "\n"

    q_rows = []
    for qi, q in enumerate(task["questions"]):
        res = client.resident_step(
            binder_text=binder,
            prompt_text=fmt_turn(q["prompt"]),
            max_new=HARD_MIN_MAX_NEW,
            temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0,
            seed=42 + qi,
            capture_raw_output=True,
        )
        gr = grade_repoqa(res["final_ans"], q["target_path"], q["target_name"])
        with log_p.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"arm": "E2_resident_patch_law6", "repo": tid, "qid": q["qid"], "grade": gr, "res": res}) + "\n")
        q_rows.append({
            "qid": q["qid"], "target_path": q["target_path"], "target_name": q["target_name"],
            "ttft_ms": round(res["ttft_ms"], 1), "gen_tokens": res["gen_tokens"],
            "closed_think": res["closed_think"], "cutoff": res["cutoff"],
            "e2e_equiv_tps": round(res["e2e_equiv_tps"], 1),
            "grade": gr, "final_ans": res["final_ans"][-140:],
        })
        print(
            f"  [E2 {tid[:18]:18s} {q['qid'][:22]:22s}] func={str(gr['func_hit']):5s} strict={str(gr['strict_pass']):5s} "
            f"ttft={res['ttft_ms']:5.1f}ms gen={res['gen_tokens']:4d} cut={res['cutoff']}",
            flush=True,
        )
    wall_s = time.monotonic() - t0
    gens = [r["gen_tokens"] for r in q_rows]
    return {
        "repo": tid,
        "repo_tokens": repo_tokens,
        "open_ms": round(open_ms, 1),
        "n_q": len(q_rows),
        "func_hits": sum(1 for r in q_rows if r["grade"]["func_hit"]),
        "path_exact": sum(1 for r in q_rows if r["grade"]["path_exact"]),
        "strict_pass": sum(1 for r in q_rows if r["grade"]["strict_pass"]),
        "cutoffs": sum(1 for r in q_rows if r["cutoff"] or not r["closed_think"]),
        "mean_gen": round(sum(gens) / len(gens), 1),
        "max_gen": max(gens),
        "mean_ttft_ms": round(sum(r["ttft_ms"] for r in q_rows) / len(q_rows), 1),
        "avg_e2e_tps": round(sum(r["e2e_equiv_tps"] for r in q_rows) / len(q_rows), 1),
        "wall_s": round(wall_s, 1),
        "questions": q_rows,
    }


def eval_repo_modular(client: KVLinkDaemonClient, task: Dict[str, Any], log_p: Path) -> Dict[str, Any]:
    tid = task["task_id"]
    t0 = time.monotonic()
    skel = task.get("skeleton_map", "")
    primer = SYSTEM_BASE + "\n" + (skel if len(skel) >= 2400 else (NEUTRAL_WARM_FLOOR_PAD + "\n" + skel)) + "\n"
    p_res = client.set_primer(primer, keep_b0=True)

    bids: List[str] = []
    tc0 = time.monotonic()
    for i, body in enumerate(task["file_bricks"]):
        bid = f"{tid}_f{i:03d}"
        client.compile_brick(bid, "\n" + body + "\n")
        bids.append(bid)
    compile_ms = (time.monotonic() - tc0) * 1000.0 + p_res["primer_ms"]

    binder = "\n" + task.get("binder", "") + "\n"
    q_rows = []
    linked_toks = 0
    for qi, q in enumerate(task["questions"]):
        res = client.link_and_step(
            brick_ids=bids,
            binder_text=binder,
            prompt_text=fmt_turn(q["prompt"]),
            include_b0=True,
            use_seq_cp_pool=True,
            max_new=HARD_MIN_MAX_NEW,
            temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0,
            seed=42 + qi,
            capture_raw_output=True,
        )
        linked_toks = res["linked_tokens"]
        gr = grade_repoqa(res["final_ans"], q["target_path"], q["target_name"])
        with log_p.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"arm": "E1_modular_kvb_syncfix", "repo": tid, "qid": q["qid"], "grade": gr, "res": res}) + "\n")
        q_rows.append({
            "qid": q["qid"], "target_path": q["target_path"], "target_name": q["target_name"],
            "asm_ms": round(res["asm_ms"], 1), "ttft_ms": round(res["ttft_ms"], 1),
            "e2e_prefill_ms": round(res["e2e_prefill_ms"], 1), "seq_cp_hit": res["seq_cp_hit"],
            "gen_tokens": res["gen_tokens"], "closed_think": res["closed_think"], "cutoff": res["cutoff"],
            "e2e_equiv_tps": round(res["e2e_equiv_tps"], 1),
            "grade": gr, "final_ans": res["final_ans"][-140:],
        })
        print(
            f"  [E1 {tid[:18]:18s} {q['qid'][:22]:22s}] func={str(gr['func_hit']):5s} strict={str(gr['strict_pass']):5s} "
            f"hit={res['seq_cp_hit']} pf={res['e2e_prefill_ms']:5.1f}ms gen={res['gen_tokens']:4d} cut={res['cutoff']}",
            flush=True,
        )
    # Free bricks before next repo so host RAM stays clean!
    for bid in bids:
        client.free_brick(bid)

    wall_s = time.monotonic() - t0
    gens = [r["gen_tokens"] for r in q_rows]
    return {
        "repo": tid,
        "repo_tokens": linked_toks,
        "compile_ms": round(compile_ms, 1),
        "n_q": len(q_rows),
        "func_hits": sum(1 for r in q_rows if r["grade"]["func_hit"]),
        "path_exact": sum(1 for r in q_rows if r["grade"]["path_exact"]),
        "strict_pass": sum(1 for r in q_rows if r["grade"]["strict_pass"]),
        "cutoffs": sum(1 for r in q_rows if r["cutoff"] or not r["closed_think"]),
        "mean_gen": round(sum(gens) / len(gens), 1),
        "max_gen": max(gens),
        "mean_pf_ms": round(sum(r["e2e_prefill_ms"] for r in q_rows) / len(q_rows), 1),
        "avg_e2e_tps": round(sum(r["e2e_equiv_tps"] for r in q_rows) / len(q_rows), 1),
        "wall_s": round(wall_s, 1),
        "questions": q_rows,
    }


def aggregate(arm_name: str, repos: List[Dict[str, Any]]) -> Dict[str, Any]:
    nq = sum(r["n_q"] for r in repos)
    fh = sum(r["func_hits"] for r in repos)
    pe = sum(r["path_exact"] for r in repos)
    sp = sum(r["strict_pass"] for r in repos)
    cut = sum(r["cutoffs"] for r in repos)
    mg = sum(r["mean_gen"] * r["n_q"] for r in repos) / max(1, nq)
    xg = max((r["max_gen"] for r in repos), default=0)
    et = sum(r["avg_e2e_tps"] for r in repos) / max(1, len(repos))
    ws = sum(r["wall_s"] for r in repos)
    return {
        "arm": arm_name,
        "n_q": nq,
        "func_hits": f"{fh}/{nq} ({100.0*fh/max(1,nq):.1f}%)",
        "path_exact": f"{pe}/{nq} ({100.0*pe/max(1,nq):.1f}%)",
        "strict_pass": f"{sp}/{nq} ({100.0*sp/max(1,nq):.1f}%)",
        "cutoffs": cut,
        "mean_gen": round(mg, 1),
        "max_gen": xg,
        "avg_e2e_tps": round(et, 1),
        "total_wall_s": round(ws, 1),
        "repos": repos,
    }


def main() -> None:
    tasks = json.loads(PACK_PATH.read_text(encoding="utf-8"))
    log_e2 = LOG_DIR / "stage9_E2_resident_repoqa40q_traces.jsonl"
    log_e1 = LOG_DIR / "stage9_E1_modular_syncfix_repoqa40q_traces.jsonl"
    for lp in (log_e2, log_e1):
        if lp.exists():
            lp.unlink()

    e2_repos: List[Dict[str, Any]] = []
    e1_repos: List[Dict[str, Any]] = []

    client = KVLinkDaemonClient(n_ctx=196608, writer_ctx=49152, n_batch=2048, gpu_id=1)
    try:
        for task in tasks:
            print(f"\n================ REPO: {task['task_id']} ================", flush=True)
            r_e2 = eval_repo_resident(client, task, log_e2)
            e2_repos.append(r_e2)
            r_e1 = eval_repo_modular(client, task, log_e1)
            e1_repos.append(r_e1)

            # Save incremental checkpoint after every repo!
            report = {
                "benchmark": "stage9_external_repoqa_40q_showdown",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "hard_min_max_new": HARD_MIN_MAX_NEW,
                "n_ctx": 196608,
                "repos_completed": len(e2_repos),
                "arms": [
                    aggregate("E2_resident_patch_law6", e2_repos),
                    aggregate("E1_modular_kvb_syncfix", e1_repos),
                ],
                "gpu0_reference_baselines": {
                    "arm0_native_prefill": {"func": "40/40 (100.0%)", "strict": "40/40 (100.0%)", "cutoffs": 0, "mean_gen": 750, "avg_e2e_tps": 7286},
                    "arm4_pre_syncfix": {"func": "37/40 (92.5%)", "strict": "30/40 (75.0%)", "cutoffs": 0, "mean_gen": 2338, "avg_e2e_tps": 261165},
                },
            }
            OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
            OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(
                f"  >>> CHECKPOINT ({len(e2_repos)}/4 repos): "
                f"E2 Resident={report['arms'][0]['func_hits']} / strict={report['arms'][0]['strict_pass']} (MeanGen={report['arms'][0]['mean_gen']}) | "
                f"E1 ModularSync={report['arms'][1]['func_hits']} / strict={report['arms'][1]['strict_pass']} (MeanGen={report['arms'][1]['mean_gen']})",
                flush=True,
            )
    finally:
        client.close()


if __name__ == "__main__":
    main()

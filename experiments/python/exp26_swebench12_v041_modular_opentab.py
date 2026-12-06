#!/usr/bin/env python3
"""Stage 16 (GPU 1): Full 12/12 External SWE-bench Verified on KVLink v0.4.1 MODULAR .kvb Stack!

Completes the full 3-Benchmark × 2-Tier (L1 Resident vs Modular .kvb vs Gold Native) arXiv matrix!
Combines ALL 8 KVLink Engine Laws + Hypotheses H2/H3/H6 on sync-fixed, parse_special=false Modular .kvb:
  - llama_synchronize(writer_ctx) (zero L31-L39 CUDA stream bleed)
  - parse_special=false on repo bricks (zero control-token injection)
  - H3: align_kpool4=True (len % 4 == 0 block-phase alignment, 0 ms cost)
  - H2: Rich AST-Symbol + Cross-File Import Back Join-Table Binder
  - H6: Cohesive 4k-8k package brick packing (target_chars=18000, max_chars=32000)
  - Law #7: Single-File Guard (skip redundant multi-file join-table when n_files == 1)
  - Law #8: Earned-Signal "Open-Tab Last" Ordering (ZERO oracle — lexical overlap with issue text only!)
  - Real Agentic 1-Retry Warm-KV `edit_file` Mismatch Bounce-Back (~100 ms prefill if Turn 1 hits search_mismatch!)

Reports BOTH strict Turn-1 Pass@1 AND Agentic (+1 edit_file mismatch bounce-back) Pass@1 via real pytest / django runtests.py!
Enforces hard >= 65536 (64k) output ceiling (n_ctx=196608), official Qwen4 sampling, and default-ON full raw <think> logging.
"""
from __future__ import annotations

import difflib
import json
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, "/mnt/work/AI/hq/labs/kv_bricks")

from eval_swebench_results import apply_model_output, extract_search_replace_blocks
from prepare_swebench_verified import REPOS_DIR, VENV_DIR, apply_patch, checkout_clean, run_instance_tests

from kvlink.client import HARD_MIN_MAX_NEW, KVLinkDaemonClient
from kvlink.join_table import build_rich_join_table, pack_cohesive_files, rank_files_by_prompt_overlap

PACK_PATH = Path("/mnt/weights/ai/datasets/kv_code_bench/prepared/swebench_verified_exec.json")
LOG_PATH = Path("/mnt/weights/ai/kvlink/logs/stage16_swebench12_modular_v041_traces.jsonl")
OUT_JSON = ROOT / "experiments/results/stage16_swebench12_modular_v041_graded.json"

SYSTEM_BASE = (
    "<|im_start|>system\n"
    "You are an expert software engineer fixing real bugs in a Python repository mounted verbatim below.\n"
    "Produce exact, minimal SEARCH/REPLACE patches whose SEARCH blocks match the source files character-for-character.\n"
)


def parse_brick_path(br: str, idx: int) -> str:
    m = re.match(r"###\s*FILE:\s*([^\n]+)", br.strip())
    return m.group(1).strip() if m else f"f{idx:03d}.py"


def extract_local_mismatch_window(repo_dir: Path, ans: str, context_lines: int = 22) -> str:
    blocks = extract_search_replace_blocks(ans)
    snippets: List[str] = []
    for fpath, search_txt, _ in blocks[:2]:
        fp_clean = re.sub(r"^[ab]/", "", fpath or "").strip()
        fp = repo_dir / fp_clean
        if not fp_clean or not fp.exists():
            continue
        src_lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        q_lines = [ln.strip() for ln in search_txt.splitlines() if ln.strip()]
        if not q_lines or not src_lines:
            continue
        needle = "\n".join(q_lines[:3])
        best_ratio = -1.0
        best_i = 0
        win = max(1, min(6, len(q_lines)))
        for i in range(0, max(1, len(src_lines) - win + 1)):
            cand = "\n".join(ln.strip() for ln in src_lines[i : i + win])
            r = difflib.SequenceMatcher(None, needle, cand).ratio()
            if r > best_ratio:
                best_ratio = r
                best_i = i
        lo = max(0, best_i - context_lines)
        hi = min(len(src_lines), best_i + len(q_lines) + context_lines)
        numbered = "\n".join(f"{ln_no:4d} | {src_lines[ln_no - 1]}" for ln_no in range(lo + 1, hi + 1))
        snippets.append(f"### EXACT CURRENT LINES IN `{fp_clean}` (lines {lo + 1}..{hi}):\n```python\n{numbered}\n```")
    return "\n\n".join(snippets)


def fmt_turn(prompt: str) -> str:
    return f"<|im_end|>\n<|im_start|>user\n{prompt}\n<|im_end|>\n<|im_start|>assistant\n<think>\n"


def fmt_edit_retry(orig_prompt: str, prev_ans: str, feedback: str) -> str:
    return (
        f"<|im_end|>\n<|im_start|>user\n{orig_prompt}\n"
        f"<|im_end|>\n<|im_start|>assistant\n{prev_ans[:1800]}\n"
        f"<|im_end|>\n<|im_start|>user\n{feedback}\n"
        f"<|im_end|>\n<|im_start|>assistant\n<think>\n"
    )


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

            # Keep hot_tabs intact as the FINAL brick(s); cohesively pack remaining cold files (H6)!
            hot_set = set(hot_tabs)
            cold_files = [(fp, br) for fp, br in ordered if fp not in hot_set]
            hot_files = [(fp, br) for fp, br in ordered if fp in hot_set]

            # Warm in-domain Brick 0 (>= 512t floor, NEVER off-domain prose!)
            primer_text = SYSTEM_BASE + "\n" + task.get("skeleton_map", "") + "\n"
            if len(primer_text) < 2400:
                primer_text += "\n" + build_rich_join_table(ordered, header_label="REPO STRUCTURAL INDEX", min_files=1)

            t0 = time.monotonic()
            pres = client.set_primer(primer_text, keep_b0=True, align_kpool4=True)

            brick_ids: List[str] = []
            if cold_files:
                packed_cold = pack_cohesive_files(cold_files, target_chars=18000, max_chars=32000)
                for pi, pk in enumerate(packed_cold):
                    bid = f"s16_{tid}_c{pi:02d}"
                    client.compile_brick(bid, "\n" + str(pk["text"]) + "\n", align_kpool4=True)
                    brick_ids.append(bid)
            for hi, (_, hbr) in enumerate(hot_files):
                bid = f"s16_{tid}_h{hi:02d}"
                client.compile_brick(bid, "\n" + hbr + "\n", align_kpool4=True)
                brick_ids.append(bid)
            compile_ms = (time.monotonic() - t0) * 1000.0

            if n_files >= 2:
                rich_binder = "\n" + task.get("rich_binder", task.get("binder", "")) + "\n"
            else:
                rich_binder = "\n--- END OF REPOSITORY CONTEXT ---\nProduce exact, minimal verbatim SEARCH/REPLACE blocks.\n"

            res = client.link_and_step(
                brick_ids=brick_ids,
                binder_text=rich_binder,
                prompt_text=fmt_turn(q["prompt"]),
                include_b0=True,
                use_seq_cp_pool=True,
                max_new=HARD_MIN_MAX_NEW,
                temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0,
                seed=42 + idx,
                capture_raw_output=True,
            )

            repo_dir = REPOS_DIR / task["repo"].replace("/", "__")
            checkout_clean(repo_dir, task["base_commit"])
            ok_apply1, reason1 = apply_model_output(repo_dir, task["touched_files"], res["final_ans"])
            pass1 = False
            tail1 = ""
            if ok_apply1:
                apply_patch(repo_dir, task["test_patch"])
                pass1, tail1 = run_instance_tests(task["repo"], repo_dir, py, task["FAIL_TO_PASS"], task["test_patch"])

            # Real Agentic 1-Retry ONLY on edit_file mismatch (zero test peeking — pure syntax/apply bounce-back!)
            res2 = None
            ok_apply2, reason2, pass2, tail2 = ok_apply1, reason1, pass1, tail1
            if not ok_apply1:
                checkout_clean(repo_dir, task["base_commit"])
                win_txt = extract_local_mismatch_window(repo_dir, res["final_ans"], context_lines=22)
                fb = (
                    f"[TOOL FEEDBACK — edit_file FAILED: `{reason1}`]\n"
                    f"Your SEARCH block did not match the exact verbatim lines in the file on disk.\n"
                    f"{win_txt}\n\n"
                    f"Emit a corrected `### FILE: ...` + `<<<<<<< SEARCH ... ======= ... >>>>>>> REPLACE` patch "
                    f"whose SEARCH block matches the exact lines above character-for-character (without line numbers)."
                )
                res2 = client.link_and_step(
                    brick_ids=brick_ids,
                    binder_text=rich_binder,
                    prompt_text=fmt_edit_retry(q["prompt"], res["final_ans"], fb),
                    include_b0=True,
                    use_seq_cp_pool=True,
                    max_new=HARD_MIN_MAX_NEW,
                    temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0,
                    seed=142 + idx,
                    capture_raw_output=True,
                )
                checkout_clean(repo_dir, task["base_commit"])
                ok_apply2, reason2 = apply_model_output(repo_dir, task["touched_files"], res2["final_ans"])
                if ok_apply2:
                    apply_patch(repo_dir, task["test_patch"])
                    pass2, tail2 = run_instance_tests(task["repo"], repo_dir, py, task["FAIL_TO_PASS"], task["test_patch"])

            checkout_clean(repo_dir, task["base_commit"])
            for bid in brick_ids:
                client.free_brick(bid)
            wall_s = time.monotonic() - t0

            with LOG_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "task_id": tid, "n_bricks": len(brick_ids), "hot_tabs": hot_tabs,
                    "t1": {"apply": ok_apply1, "reason": reason1, "pass": pass1, "res": res},
                    "t2": None if res2 is None else {"apply": ok_apply2, "reason": reason2, "pass": pass2, "res": res2},
                }) + "\n")

            row = {
                "task_id": tid,
                "repo": task["repo"],
                "n_files": n_files,
                "n_bricks": len(brick_ids),
                "hot_tabs_earned": hot_tabs,
                "linked_tokens": res["linked_tokens"],
                "compile_ms": round(compile_ms, 1),
                "asm_ms": round(res["asm_ms"], 1),
                "ttft_ms": round(res["ttft_ms"], 1),
                "e2e_equiv_tps": round(res["e2e_equiv_tps"], 1),
                "gen_tokens": res["gen_tokens"],
                "cutoff": res["cutoff"],
                "applied_t1": ok_apply1,
                "reason_t1": reason1,
                "passed_t1": pass1,
                "edit_retry_used": res2 is not None,
                "retry_gen_tokens": 0 if res2 is None else res2["gen_tokens"],
                "applied_final": ok_apply2,
                "passed_final": pass1 or pass2,
                "wall_s": round(wall_s, 1),
            }
            rows.append(row)
            retry_tag = f" -> RETRY app={int(ok_apply2)} PASS={int(pass2)} (+{res2['gen_tokens']}t)" if res2 else ""
            print(
                f"  [{idx+1:2d}/12 {tid:22s} | {n_files:2d}F->{len(brick_ids):2d}B] "
                f"T1 app={int(ok_apply1)} PASS={int(pass1)} ttft={res['ttft_ms']:5.1f}ms e2e={res['e2e_equiv_tps']:8.0f}t/s "
                f"gen={res['gen_tokens']:5d} cut={res['cutoff']}{retry_tag}",
                flush=True,
            )

            gens = [r["gen_tokens"] for r in rows]
            n_done = len(rows)
            p1 = sum(1 for r in rows if r["passed_t1"])
            pf = sum(1 for r in rows if r["passed_final"])
            report = {
                "benchmark": "stage16_swebench12_modular_v041_graded",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "hard_min_max_new": HARD_MIN_MAX_NEW,
                "n_ctx": 196608,
                "sampling": {"temp": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0},
                "tasks_completed": n_done,
                "applied_t1": f"{sum(1 for r in rows if r['applied_t1'])}/{n_done}",
                "pass_at_1_strict": f"{p1}/{n_done} ({100.0 * p1 / n_done:.1f}%)",
                "applied_with_edit_retry": f"{sum(1 for r in rows if r['applied_final'])}/{n_done}",
                "pass_with_edit_retry": f"{pf}/{n_done} ({100.0 * pf / n_done:.1f}%)",
                "cutoffs": sum(1 for r in rows if r["cutoff"]),
                "mean_gen_t1": round(sum(gens) / n_done, 1),
                "median_gen_t1": round(statistics.median(gens), 1),
                "max_gen_t1": max(gens),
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

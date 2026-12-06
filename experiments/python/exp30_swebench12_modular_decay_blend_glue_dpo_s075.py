#!/usr/bin/env python3
"""Stage 20 (GPU 1): Full 12/12 External SWE-bench Verified on Tier-2 MODULAR .kvb (H4 DECAY_BLEND + Law #9) + Zero-Leakage OOD Glue DPO LoRA (scale=0.75)!

Tests cross-tier generalization of our 36.91 MiB zero-leakage OOD No-MoE DPO LoRA (`kvlink_glue_dpo_v1_nomoe.gguf @ scale=0.75`):
  - Bricks & Balanced Brick-0 compiled strictly on pure base weights (`writer_ctx`), verifying Gate-1 `writer_hash` bit-exact invariance!
  - Composed via `H4 DECAY_BLEND` (gamma=0.65, Law #7 single-file zero-seam `NAIVE_LAST`) + Law #8 Earned-Signal Open-Tab Last + H3 `kpool=4`
  - Query decode hot-swaps `kvlink_glue_dpo_v1_nomoe.gguf @ scale=0.75` strictly on `reader_ctx` (preloaded once at startup)
  - Direct paired comparison against Stage 18 (identical Modular .kvb base weights, identical seeds 42..53)!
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
from kvlink.join_table import (
    build_balanced_brick0,
    build_rich_join_table,
    extract_local_mismatch_window,
    rank_files_by_prompt_overlap,
    verify_referential_integrity,
)

PACK_PATH = Path("/mnt/weights/ai/datasets/kv_code_bench/prepared/swebench_verified_exec.json")
LORA_GGUF = "/mnt/weights/ai/kvlink/loras/kvlink_glue_dpo_v1_nomoe.gguf"
LORA_SCALE = 0.75
LOG_PATH = Path("/mnt/weights/ai/kvlink/logs/stage20_swebench12_modular_decay_glue_dpo_s075_traces.jsonl")
OUT_JSON = ROOT / "experiments/results/stage20_swebench12_modular_decay_glue_dpo_s075_graded.json"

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
        preload = client.preload_lora(LORA_GGUF)
        print(f"Preloaded {LORA_GGUF} in {preload.get('load_ms', 0.0):.1f} ms", flush=True)

        for idx, task in enumerate(tasks):
            tid = task["task_id"]
            n_files = len(task["file_bricks"])
            q = task["questions"][0]
            parsed = [(parse_brick_path(br, i), br) for i, br in enumerate(task["file_bricks"])]

            ordered, hot_tabs = rank_files_by_prompt_overlap(q["prompt"], parsed) if n_files >= 2 else (parsed, [])

            if n_files >= 2:
                b0_index = build_balanced_brick0(ordered, repo=task["repo"])
                rich_binder = build_rich_join_table(ordered, header_label="LIVE LINKAGE JOIN-TABLE", min_files=2)
                integrity = verify_referential_integrity(b0_index, rich_binder, ordered)
                assert integrity.ok, f"Law #9 integrity violation on {tid}: {integrity}"
                primer_text = SYSTEM_BASE + "\n" + b0_index
                include_b0 = True
                gdn_mode = "decay_blend"
            else:
                rich_binder = "\n--- END OF REPOSITORY CONTEXT ---\nProduce exact, minimal verbatim SEARCH/REPLACE blocks.\n"
                primer_text = SYSTEM_BASE + "\n" + ordered[0][1] + "\n"
                include_b0 = True
                gdn_mode = "naive_last"

            # Cold DB Build (strictly pure base weights on writer_ctx!)
            t0 = time.monotonic()
            pres = client.set_primer(primer_text, keep_b0=include_b0, align_kpool4=True)
            whash_pre = pres["writer_hash"]
            brick_ids: List[str] = []
            if n_files >= 2:
                for fi, (fp, br_txt) in enumerate(ordered):
                    bid = f"s20_{tid}_f{fi:02d}"
                    client.compile_brick(bid, "\n" + br_txt + "\n", align_kpool4=True)
                    brick_ids.append(bid)
            cold_build_ms = (time.monotonic() - t0) * 1000.0

            # Warm KVLink Compose + Generation with OOD Glue DPO LoRA (scale=0.75)
            t_warm = time.monotonic()
            res = client.link_and_step(
                brick_ids=brick_ids,
                binder_text=rich_binder,
                prompt_text=fmt_turn(q["prompt"]),
                include_b0=include_b0,
                use_seq_cp_pool=True,
                gdn_compose_mode=gdn_mode,
                lora_path=LORA_GGUF,
                lora_scale=LORA_SCALE,
                max_new=HARD_MIN_MAX_NEW,
                temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0,
                seed=42 + idx,
                capture_raw_output=True,
            )
            warm_wall_s = time.monotonic() - t_warm
            gate1_ok = (res.get("writer_hash") == whash_pre)

            repo_dir = REPOS_DIR / task["repo"].replace("/", "__")
            checkout_clean(repo_dir, task["base_commit"])
            ok_apply1, reason1 = apply_model_output(repo_dir, task["touched_files"], res["final_ans"])
            pass1 = False
            if ok_apply1:
                apply_patch(repo_dir, task["test_patch"])
                pass1, _ = run_instance_tests(task["repo"], repo_dir, py, task["FAIL_TO_PASS"], task["test_patch"])

            res2 = None
            ok_apply2, reason2, pass2 = ok_apply1, reason1, pass1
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
                    include_b0=include_b0,
                    use_seq_cp_pool=True,
                    gdn_compose_mode=gdn_mode,
                    lora_path=LORA_GGUF,
                    lora_scale=LORA_SCALE,
                    max_new=HARD_MIN_MAX_NEW,
                    temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0,
                    seed=142 + idx,
                    capture_raw_output=True,
                )
                checkout_clean(repo_dir, task["base_commit"])
                ok_apply2, reason2 = apply_model_output(repo_dir, task["touched_files"], res2["final_ans"])
                if ok_apply2:
                    apply_patch(repo_dir, task["test_patch"])
                    pass2, _ = run_instance_tests(task["repo"], repo_dir, py, task["FAIL_TO_PASS"], task["test_patch"])

            checkout_clean(repo_dir, task["base_commit"])
            for bid in brick_ids:
                client.free_brick(bid)

            with LOG_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "task_id": tid, "n_files": n_files, "gdn_mode": res.get("gdn_compose_mode", gdn_mode),
                    "lora_scale": LORA_SCALE, "gate1_bit_exact": gate1_ok,
                    "t1": {"apply": ok_apply1, "reason": reason1, "pass": pass1, "res": res},
                    "t2": None if res2 is None else {"apply": ok_apply2, "reason": reason2, "pass": pass2, "res": res2},
                }) + "\n")

            row = {
                "task_id": tid,
                "repo": task["repo"],
                "n_files": n_files,
                "gdn_compose_mode": res.get("gdn_compose_mode", gdn_mode),
                "hot_tabs_earned": hot_tabs,
                "linked_tokens": res["linked_tokens"],
                "cold_build_ms": round(cold_build_ms, 1),
                "warm_compose_ms": round(res["asm_ms"], 1),
                "warm_ttft_ms": round(res["ttft_ms"], 1),
                "warm_total_pf_ms": round(res["e2e_prefill_ms"], 1),
                "e2e_equiv_tps": round(res["e2e_equiv_tps"], 1),
                "gen_tps": round(res["gen_tps"], 1),
                "gen_tokens": res["gen_tokens"],
                "cutoff": res["cutoff"],
                "gate1_bit_exact": gate1_ok,
                "applied_t1": ok_apply1,
                "reason_t1": reason1,
                "passed_t1": pass1,
                "edit_retry_used": res2 is not None,
                "retry_gen_tokens": 0 if res2 is None else res2["gen_tokens"],
                "applied_final": ok_apply2,
                "passed_final": pass1 or pass2,
                "warm_wall_s": round(warm_wall_s, 1),
            }
            rows.append(row)
            retry_tag = f" -> RETRY app={int(ok_apply2)} PASS={int(pass2)} (+{res2['gen_tokens']}t)" if res2 else ""
            print(
                f"  [{idx+1:2d}/12 {tid:22s} | {n_files:2d}F {row['gdn_compose_mode']:11s}] "
                f"T1 app={int(ok_apply1)} PASS={int(pass1)} asm={res['asm_ms']:5.1f}ms ttft={res['ttft_ms']:5.1f}ms "
                f"e2e={res['e2e_equiv_tps']:8.0f}t/s gen={res['gen_tokens']:5d} cut={res['cutoff']} g1={gate1_ok}{retry_tag}",
                flush=True,
            )

            gens = [r["gen_tokens"] for r in rows]
            walls = [r["warm_wall_s"] for r in rows]
            n_done = len(rows)
            p1 = sum(1 for r in rows if r["passed_t1"])
            pf = sum(1 for r in rows if r["passed_final"])
            report = {
                "benchmark": "stage20_swebench12_modular_decay_glue_dpo_s075_graded",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "lora_gguf": LORA_GGUF,
                "lora_scale": LORA_SCALE,
                "zero_swebench_leakage": True,
                "hard_min_max_new": HARD_MIN_MAX_NEW,
                "n_ctx": 196608,
                "sampling": {"temp": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0},
                "tasks_completed": n_done,
                "applied_t1": f"{sum(1 for r in rows if r['applied_t1'])}/{n_done}",
                "pass_at_1_strict": f"{p1}/{n_done} ({100.0 * p1 / n_done:.1f}%)",
                "applied_with_edit_retry": f"{sum(1 for r in rows if r['applied_final'])}/{n_done}",
                "pass_with_edit_retry": f"{pf}/{n_done} ({100.0 * pf / n_done:.1f}%)",
                "cutoffs": sum(1 for r in rows if r["cutoff"]),
                "gate1_bit_exact_all": all(r["gate1_bit_exact"] for r in rows),
                "mean_gen_t1": round(sum(gens) / n_done, 1),
                "median_gen_t1": round(statistics.median(gens), 1),
                "max_gen_t1": max(gens),
                "mean_cold_build_ms": round(sum(r["cold_build_ms"] for r in rows) / n_done, 1),
                "mean_warm_compose_ms": round(sum(r["warm_compose_ms"] for r in rows) / n_done, 1),
                "mean_warm_ttft_ms": round(sum(r["warm_ttft_ms"] for r in rows) / n_done, 1),
                "mean_warm_total_pf_ms": round(sum(r["warm_total_pf_ms"] for r in rows) / n_done, 1),
                "avg_e2e_tps": round(sum(r["e2e_equiv_tps"] for r in rows) / n_done, 1),
                "mean_gen_tps": round(sum(r["gen_tps"] for r in rows) / n_done, 1),
                "mean_warm_wall_s": round(sum(walls) / n_done, 1),
                "median_warm_wall_s": round(statistics.median(walls), 1),
                "total_warm_wall_s": round(sum(walls), 1),
                "tasks": rows,
            }
            OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    finally:
        client.close()


if __name__ == "__main__":
    main()

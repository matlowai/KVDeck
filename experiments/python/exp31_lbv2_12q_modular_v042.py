#!/usr/bin/env python3
"""Stage 20 (GPU 1): Final Cell of the 3-Benchmark x 2-Tier arXiv Matrix!
Full 12/12 External LongBench v2 Code (up to 116.6k tok) on KVLink v0.4.2 Tier-2 MODULAR .kvb!

Completes the full 3x3 (Gold Native vs L1 Resident vs Modular .kvb across RepoQA 40Q, SWE-bench 12, LongBench v2 12):
  - H4 `DECAY_BLEND` (gamma=0.65, wired in kvlink-daemon v0.4.2)
  - Law #9: Round-Robin Balanced Tight Brick-0 (`build_balanced_brick0` + `verify_referential_integrity`)
  - Law #2 (H6): Cohesive 4k-8k package brick packing (target_chars=18000, max_chars=32000; giant files kept intact!)
  - Law #3 (H2): Rich AST-Symbol + Cross-File Import Back Join-Table Binder
  - Law #8: Earned-Signal "Open-Tab Last" Ordering (ZERO oracle — hottest 1-2 files placed LAST!)
  - Guards A-C: `llama_synchronize`, H3 `kpool=4` (`align_kpool4=True`), `parse_special=false`
  - Separates Cold DB Build (1x) vs Warm KVLink Compose (ms) vs Warm Total PF w/ TTFT per CROSS_BACKEND_CONTRACT.md §3
  - Hard >= 65536 (64k) output floor (`n_ctx=229376`, `writer_ctx=131072` for 314k-char giant file!), official Qwen4 sampling.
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

from kvlink.client import HARD_MIN_MAX_NEW, KVLinkDaemonClient
from kvlink.join_table import (
    build_balanced_brick0,
    build_rich_join_table,
    pack_cohesive_files,
    rank_files_by_prompt_overlap,
    verify_referential_integrity,
)

PACK_PATH = Path("/mnt/weights/ai/datasets/kv_code_bench/prepared/longbench_v2_code_12q.json")
LOG_PATH = Path("/mnt/weights/ai/kvlink/logs/stage20_lbv2_12q_modular_v042_traces.jsonl")
OUT_JSON = ROOT / "experiments/results/stage20_lbv2_12q_modular_v042_receipt.json"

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


def parse_brick_path(br: str, idx: int) -> str:
    m = re.match(r"###\s*FILE:\s*([^\n]+)", br.strip())
    return m.group(1).strip() if m else f"f{idx:03d}.py"


def parse_mcq(ans: str) -> Dict[str, Any]:
    strict_matches = STRICT_RE.findall(ans or "")
    if strict_matches:
        return {"pred": strict_matches[-1].upper(), "strict_format": True}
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


def main() -> None:
    resume = "--resume" in sys.argv
    tasks = json.loads(PACK_PATH.read_text(encoding="utf-8"))
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    done_ids = set()
    if resume and OUT_JSON.exists():
        prev = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        rows = list(prev.get("tasks", []))
        done_ids = {r["task_id"] for r in rows}
        print(f"Resuming Stage 20 with {len(rows)} completed tasks...", flush=True)
    else:
        if LOG_PATH.exists():
            LOG_PATH.unlink()

    client = KVLinkDaemonClient(n_ctx=229376, writer_ctx=131072, n_batch=2048, gpu_id=1)
    try:
        for idx, task in enumerate(tasks):
            tid = task["task_id"]
            if tid in done_ids:
                continue
            diff = task.get("difficulty", "unknown")
            q = task["questions"][0]
            gold = q["answer"].strip().upper()
            n_files = len(task["file_bricks"])
            parsed = [(parse_brick_path(br, i), br) for i, br in enumerate(task["file_bricks"])]

            # Engine Law #8: Earned-Signal Open-Tab Last Ordering (ZERO oracle!)
            ordered, hot_tabs = rank_files_by_prompt_overlap(q["prompt"], parsed) if n_files >= 2 else (parsed, [])
            hot_set = set(hot_tabs)
            cold_files = [(fp, br) for fp, br in ordered if fp not in hot_set]
            hot_files = [(fp, br) for fp, br in ordered if fp in hot_set]

            # Engine Law #9: Round-Robin Balanced Tight Brick-0 + H2 Rich Join-Table + Referential Integrity
            b0_index = build_balanced_brick0(ordered, repo=tid)
            rich_binder = build_rich_join_table(
                ordered, header_label="LIVE LINKAGE JOIN-TABLE", max_entries=max(128, len(ordered)), min_files=2
            )
            integrity = verify_referential_integrity(b0_index, rich_binder, ordered)
            assert integrity.ok, f"Law #9 integrity violation on {tid}: {integrity}"

            # Cold DB Build (1x per repo): Brick-0 + H6 Cohesive Cold Bricks + Intact Hot-Last Bricks
            t0 = time.monotonic()
            client.set_primer(SYSTEM_BASE + "\n" + b0_index, keep_b0=True, align_kpool4=True)
            brick_ids: List[str] = []
            if cold_files:
                packed_cold = pack_cohesive_files(cold_files, target_chars=18000, max_chars=32000)
                for pi, pk in enumerate(packed_cold):
                    bid = f"s20lb_{tid}_c{pi:02d}"
                    client.compile_brick(bid, "\n" + str(pk["text"]) + "\n", align_kpool4=True)
                    brick_ids.append(bid)
            for hi, (_, hbr) in enumerate(hot_files):
                bid = f"s20lb_{tid}_h{hi:02d}"
                client.compile_brick(bid, "\n" + hbr + "\n", align_kpool4=True)
                brick_ids.append(bid)
            cold_build_ms = (time.monotonic() - t0) * 1000.0

            # Warm KVLink Compose (H4 DECAY_BLEND) + Generation
            t_warm = time.monotonic()
            res = client.link_and_step(
                brick_ids=brick_ids,
                binder_text=rich_binder,
                prompt_text=fmt_turn(q["prompt"]),
                include_b0=True,
                use_seq_cp_pool=True,
                gdn_compose_mode="decay_blend",
                max_new=HARD_MIN_MAX_NEW,
                temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0,
                seed=42 + idx,
                capture_raw_output=True,
            )
            warm_wall_s = time.monotonic() - t_warm
            cold_plus_warm_s = (cold_build_ms / 1000.0) + warm_wall_s

            for bid in brick_ids:
                client.free_brick(bid)

            parsed_ans = parse_mcq(res["final_ans"])
            ok = parsed_ans["pred"] == gold
            with LOG_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "task_id": tid, "difficulty": diff, "gold": gold,
                    "parsed": parsed_ans, "ok": ok, "n_files": n_files,
                    "n_bricks": len(brick_ids), "hot_tabs": hot_tabs, "res": res,
                }) + "\n")

            row = {
                "task_id": tid,
                "difficulty": diff,
                "n_files": n_files,
                "n_bricks": len(brick_ids),
                "gdn_compose_mode": res.get("gdn_compose_mode", "decay_blend"),
                "gold": gold,
                "pred": parsed_ans["pred"],
                "correct": ok,
                "strict_format": parsed_ans["strict_format"],
                "linked_tokens": res["linked_tokens"],
                "cold_build_ms": round(cold_build_ms, 1),
                "warm_compose_ms": round(res["asm_ms"], 1),
                "warm_ttft_ms": round(res["ttft_ms"], 1),
                "warm_total_pf_ms": round(res["e2e_prefill_ms"], 1),
                "e2e_equiv_tps": round(res["e2e_equiv_tps"], 1),
                "gen_tps": round(res["gen_tps"], 1),
                "gen_tokens": res["gen_tokens"],
                "closed_think": res["closed_think"],
                "cutoff": res["cutoff"],
                "warm_wall_s": round(warm_wall_s, 1),
                "cold_plus_warm_wall_s": round(cold_plus_warm_s, 1),
            }
            rows.append(row)
            print(
                f"  [{idx+1:2d}/12 {tid:16s} {diff:4s} | {n_files:2d}F->{len(brick_ids):2d}B] "
                f"gold={gold} pred={parsed_ans['pred'] or '-':1s} ok={str(ok):5s} tok={res['linked_tokens']:6d} "
                f"asm={res['asm_ms']:5.1f}ms ttft={res['ttft_ms']:5.1f}ms e2e={res['e2e_equiv_tps']:8.0f}t/s "
                f"gen={res['gen_tokens']:5d} cut={res['cutoff']}",
                flush=True,
            )

            n_done = len(rows)
            gens = [r["gen_tokens"] for r in rows]
            walls = [r["warm_wall_s"] for r in rows]
            corr = sum(1 for r in rows if r["correct"])
            easy_rows = [r for r in rows if r["difficulty"] == "easy"]
            hard_rows = [r for r in rows if r["difficulty"] == "hard"]
            report = {
                "benchmark": "stage20_lbv2_12q_modular_v042_receipt",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "hard_min_max_new": HARD_MIN_MAX_NEW,
                "n_ctx": 229376,
                "writer_ctx": 131072,
                "sampling": {"temp": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0},
                "tasks_completed": n_done,
                "accuracy": f"{corr}/{n_done} ({100.0 * corr / n_done:.1f}%)",
                "correct": corr,
                "strict_pass": sum(1 for r in rows if r["correct"] and r["strict_format"]),
                "easy": f"{sum(1 for r in easy_rows if r['correct'])}/{len(easy_rows)}",
                "hard": f"{sum(1 for r in hard_rows if r['correct'])}/{len(hard_rows)}",
                "cutoffs": sum(1 for r in rows if r["cutoff"] or not r["closed_think"]),
                "mean_gen": round(sum(gens) / n_done, 1),
                "median_gen": round(statistics.median(gens), 1),
                "max_gen": max(gens),
                "mean_cold_build_ms": round(sum(r["cold_build_ms"] for r in rows) / n_done, 1),
                "mean_warm_compose_ms": round(sum(r["warm_compose_ms"] for r in rows) / n_done, 1),
                "mean_warm_ttft_ms": round(sum(r["warm_ttft_ms"] for r in rows) / n_done, 1),
                "mean_warm_total_pf_ms": round(sum(r["warm_total_pf_ms"] for r in rows) / n_done, 1),
                "avg_e2e_tps": round(sum(r["e2e_equiv_tps"] for r in rows) / n_done, 1),
                "mean_gen_tps": round(sum(r["gen_tps"] for r in rows) / n_done, 1),
                "mean_warm_wall_s": round(sum(walls) / n_done, 1),
                "median_warm_wall_s": round(statistics.median(walls), 1),
                "total_warm_wall_s": round(sum(walls), 1),
                "total_cold_plus_warm_wall_s": round(sum(r["cold_plus_warm_wall_s"] for r in rows), 1),
                "tasks": rows,
            }
            OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    finally:
        client.close()


if __name__ == "__main__":
    main()

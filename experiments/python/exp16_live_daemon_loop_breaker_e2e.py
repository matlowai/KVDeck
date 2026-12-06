#!/usr/bin/env python3
"""Stage 8B: Live End-to-End Verification of KVLink-Daemon's Online C++ <think> Loop-Breaker.

Proves two production invariants on GPU 1 (`kvlink-daemon` online C++ 10-gram x4 detector):
  1. ZERO FALSE POSITIVES: Across 4 normal multi-file repo queries with
     `loop_breaker_mode="nudge_close_think"`, `loop_breaker_triggers == 0` and 4/4 PASS.
  2. LIVE ONLINE CATCH & RESCUE: On the exact two seeds (`s=901, s=902`) of
     `S2_reread_spin_watchdog` that hit `gen=65536 (cut=True, 21 minutes!)` in Stage 8
     control (`I0_no_nudge`), the C++ daemon detects the repetition loop live mid-stream,
     injects the natural loop-breaker nudge directly into GPU KV, and recovers the exact
     answer (`hq/overnight_watchdog.py`, `88.0`, `20.0`) in ~100 tokens!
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
from kvlink.server import DEFAULT_RESIDENT_SYSTEM, RESIDENT_TAIL_ANCHOR, _build_resident_repo_map
from experiments.python.exp15_loop_breaker_intervention import CORPUS, SCENARIOS

LOG_PATH = Path("/mnt/weights/ai/kvlink/logs/stage8b_online_loop_breaker_traces.jsonl")
OUT_JSON = ROOT / "experiments/results/stage8b_online_loop_breaker_receipt.json"


def wrap(fid: str, body: str) -> str:
    return f"\n=== FILE: {fid} ===\n{body.rstrip()}\n=== END FILE: {fid} ===\n"


def parse_json_obj(text: str) -> Dict[str, Any]:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {}
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def main() -> None:
    if LOG_PATH.exists():
        LOG_PATH.unlink()
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    order = [fid for fid, _ in CORPUS]
    files_map = {fid: wrap(fid, Path(p).read_text(encoding="utf-8")) for fid, p in CORPUS}
    repo_map = _build_resident_repo_map(files_map, order)
    slots = [{"id": "__repo_map__", "text": repo_map}] + [{"id": fid, "text": files_map[fid]} for fid in order]

    client = KVLinkDaemonClient(n_ctx=131072, writer_ctx=32768, gpu_id=1)
    try:
        ores = client.resident_open(system_text=DEFAULT_RESIDENT_SYSTEM, files=slots, slack_tokens=256)
        print(f"[OPEN] repo_tokens={ores['repo_tokens']} open_ms={ores['open_ms']:.1f}ms", flush=True)

        # 1. Zero-False-Positive check on normal clean queries with loop_breaker_mode="nudge_close_think"
        normal_qs = [
            ("N1_watchdog", SCENARIOS[1]["prompt"], SCENARIOS[1]["check"]),
            ("N2_broker", SCENARIOS[0]["prompt"], SCENARIOS[0]["check"]),
            ("N3_arena", SCENARIOS[2]["prompt"], SCENARIOS[2]["check"]),
            ("N4_ecs",
             'In `kvlink/ecs.py`, what is the enum value of `TableKind.T2_LIVE_CODE`? Reply ONLY JSON: {"val": "<str>"}',
             lambda o: o.get("val") == "T2_LIVE_CODE"),
        ]
        normal_rows = []
        print("\n=== PART 1: ZERO-FALSE-POSITIVE CHECK (loop_breaker_mode='nudge_close_think') ===", flush=True)
        for i, (qid, prompt, chk) in enumerate(normal_qs):
            res = client.resident_step(
                binder_text=RESIDENT_TAIL_ANCHOR,
                prompt_text=f"<|im_end|>\n<|im_start|>user\n{prompt}\n<|im_end|>\n<|im_start|>assistant\n<think>\n",
                max_new=HARD_MIN_MAX_NEW,
                temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0,
                seed=950 + i,
                capture_raw_output=True,
                loop_breaker_mode="nudge_close_think",
            )
            ok = False
            try:
                ok = bool(chk(parse_json_obj(res["final_ans"])))
            except Exception:
                ok = False
            with LOG_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"part": "normal", "id": qid, "passed": ok, "res": res}) + "\n")
            normal_rows.append({
                "id": qid, "passed": ok, "gen_tokens": res["gen_tokens"],
                "lb_triggers": res["loop_breaker_triggers"], "lb_at_token": res["loop_breaker_at_token"],
                "ans": res["final_ans"][:100],
            })
            print(
                f"  [{qid:12s}] pass={str(ok):5s} lb_triggers={res['loop_breaker_triggers']} "
                f"gen={res['gen_tokens']:4d} ans={res['final_ans'][:70]!r}",
                flush=True,
            )

        # 2. Live online catch & rescue on exact S2_reread_spin_watchdog (s=901, 902 -> previously 65,536 cutoff!)
        # Testing BOTH online modes ("nudge_close_think" and "soft_nudge")!
        sc2 = SCENARIOS[1]
        rescue_rows = []
        print("\n=== PART 2: LIVE ONLINE C++ RESCUE OF 65,536-TOK LOOP SEEDS (s=901, 902) ===", flush=True)
        for mode in ("nudge_close_think", "soft_nudge"):
            for seed in (901, 902):
                prompt_text = (
                    f"<|im_end|>\n<|im_start|>user\n{sc2['prompt']}\n<|im_end|>\n"
                    f"<|im_start|>assistant\n<think>\n{sc2['trapped_think']}"
                )
                res = client.resident_step(
                    binder_text=RESIDENT_TAIL_ANCHOR,
                    prompt_text=prompt_text,
                    max_new=HARD_MIN_MAX_NEW,
                    temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0,
                    seed=seed,
                    capture_raw_output=True,
                    loop_breaker_mode=mode,
                )
                ok = False
                try:
                    ok = bool(sc2["check"](parse_json_obj(res["final_ans"])))
                except Exception:
                    ok = False
                with LOG_PATH.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"part": "rescue", "mode": mode, "seed": seed, "passed": ok, "res": res}) + "\n")
                rescue_rows.append({
                    "mode": mode, "seed": seed, "passed": ok,
                    "gen_tokens": res["gen_tokens"], "gen_ms": round(res["gen_ms"], 1),
                    "cutoff": res["cutoff"], "closed_think": res["closed_think"],
                    "lb_triggers": res["loop_breaker_triggers"], "lb_at_token": res["loop_breaker_at_token"],
                    "ans": res["final_ans"][:120],
                })
                print(
                    f"  [mode={mode:17s} s={seed}] pass={str(ok):5s} lb_triggers={res['loop_breaker_triggers']} "
                    f"at_tok={res['loop_breaker_at_token']:3d} gen={res['gen_tokens']:4d} ({res['gen_ms']:.0f}ms) "
                    f"cut={res['cutoff']} ans={res['final_ans'][:65]!r}",
                    flush=True,
                )

        receipt = {
            "benchmark": "stage8b_online_cpp_loop_breaker_e2e",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "hard_min_max_new": HARD_MIN_MAX_NEW,
            "normal_queries_passed": f"{sum(1 for r in normal_rows if r['passed'])}/{len(normal_rows)}",
            "normal_false_positive_triggers": sum(r["lb_triggers"] for r in normal_rows),
            "rescue_trials_passed": f"{sum(1 for r in rescue_rows if r['passed'])}/{len(rescue_rows)}",
            "rescue_triggers_fired": sum(r["lb_triggers"] for r in rescue_rows),
            "rescue_cutoffs": sum(1 for r in rescue_rows if r["cutoff"] or not r["closed_think"]),
            "normal_rows": normal_rows,
            "rescue_rows": rescue_rows,
        }
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        print("\n=== STAGE 8B ONLINE C++ LOOP-BREAKER RECEIPT ===", json.dumps({k: v for k, v in receipt.items() if not k.endswith("_rows")}, indent=2), flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()

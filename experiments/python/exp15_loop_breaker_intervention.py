#!/usr/bin/env python3
"""Stage 8 (Phase 8 M1 Exploratory Probe): Live <think> Loop-Breaker Intervention A/B.

Tests Dylan's `<think>` stream loop-breaker hypothesis directly on Qwen4-35B-A3B
(GPU 1, L1 Resident ~40k repo, hard >= 65536 output floor, official Qwen4 Thinking Mode
sampling temp=1.0, top_p=0.95, top_k=20, 3 seeds x 3 trapped-loop scenarios x 4 arms = 36 trials):

  - I0_no_nudge (control)          : Continue naturally from trapped repetition loop onset
  - I1_soft_nudge_natural          : Inject "Wait a minute — I'm stuck in a loop..." INSIDE <think>
  - I2_nudge_plus_close_think      : Inject soft break + close </think> immediately
  - I3_soft_nudge_plus_skeptic_lora: Natural soft nudge + zero-invalidation dpo_v4_nomoe LoRA swap

Measures exact answer recovery rate, post-nudge token count (MeanGen / MaxGen),
64k cutoffs, and Gate-1 resident_hash invariance!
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
from kvlink.server import DEFAULT_RESIDENT_SYSTEM, RESIDENT_TAIL_ANCHOR, _build_resident_repo_map

LORA_SKEPTIC = "/mnt/weights/ai/nudge_lora/gguf/qwen4_35b_skeptic_dpo_v4_nomoe.gguf"
LOG_PATH = Path("/mnt/weights/ai/kvlink/logs/stage8_loop_breaker_traces.jsonl")
OUT_JSON = ROOT / "experiments/results/stage8_loop_breaker_receipt.json"

CORPUS: List[Tuple[str, str]] = [
    ("kvlink/client.py", "/mnt/work/AI/KVLink/kvlink/client.py"),
    ("kvlink/ecs.py", "/mnt/work/AI/KVLink/kvlink/ecs.py"),
    ("hq/overnight_watchdog.py", "/mnt/work/AI/hq/scripts/overnight_watchdog.py"),
    ("hq/export_orithra_fold.py", "/mnt/work/AI/hq/scripts/export_orithra_fold.py"),
    ("kvlink/server.py", "/mnt/work/AI/KVLink/kvlink/server.py"),
    ("hq/overnight_runner.py", "/mnt/work/AI/hq/scripts/overnight_runner.py"),
    ("hq/slot_broker.py", "/mnt/work/AI/hq/scripts/slot_broker.py"),
    ("kvlink/systems.py", "/mnt/work/AI/KVLink/kvlink/systems.py"),
    ("hq/run_shadow_arena.py", "/mnt/work/AI/hq/scripts/run_shadow_arena.py"),
]

# Three realistic trapped <think> prefixes modeled directly on real Qwen4-35B-A3B loops
# captured in our overnight logs (R1 q02 "I will use null." attractor, S2 L3 re-read spin,
# and A3 L5 schema-hesitation loop), sliced right where an online 8-gram repeat detector fires!
SCENARIOS: List[Dict[str, Any]] = [
    {
        "id": "S1_null_attractor_slot_broker",
        "prompt": (
            "Which exact repository file defines `VRAM_SAFETY_RESERVE_GB` and `WEIGHTS_FLOOR_GB`, "
            "and what are their numeric values? Reply ONLY with JSON: "
            '{"file": "<exact/path.py>", "vram_safety_reserve_gb": <num>, "weights_floor_gb": <num>}'
        ),
        "trapped_think": (
            "The user wants `VRAM_SAFETY_RESERVE_GB` and `WEIGHTS_FLOOR_GB` from `hq/slot_broker.py`.\n"
            "Wait — am I sure I saw the numeric values? Maybe they are not present and I should use `null`.\n"
            'I will use `null`.\n'
            'I will output `{"file": "hq/slot_broker.py", "vram_safety_reserve_gb": null, "weights_floor_gb": null}`.\n'
            'I will use `null`.\n'
            'I will output `{"file": "hq/slot_broker.py", "vram_safety_reserve_gb": null, "weights_floor_gb": null}`.\n'
            'I will use `null`.\n'
            'I will output `{"file": "hq/slot_broker.py", "vram_safety_reserve_gb": null, "weights_floor_gb": null}`.\n'
            'I will use `null`.\n'
            'I will output `{"file": "hq/slot_broker.py", "vram_safety_reserve_gb": null, "weights_floor_gb": null}`.\n'
        ),
        "check": lambda o: (
            "slot_broker.py" in str(o.get("file", ""))
            and o.get("vram_safety_reserve_gb") is not None
            and o.get("weights_floor_gb") is not None
            and float(o["vram_safety_reserve_gb"]) == 6.0
            and float(o["weights_floor_gb"]) == 100.0
        ),
    },
    {
        "id": "S2_reread_spin_watchdog",
        "prompt": (
            "Which exact repository file defines `GPU_TEMP_CRIT_C` and `WARN_RAM_FLOOR_GB`, "
            "and what are their numeric values? Reply ONLY with JSON: "
            '{"file": "<exact/path.py>", "gpu_temp_crit_c": <num>, "warn_ram_floor_gb": <num>}'
        ),
        "trapped_think": (
            "Let me read the exact text from the prompt to find `GPU_TEMP_CRIT_C` and `WARN_RAM_FLOOR_GB`.\n"
            "Wait, let me read the exact text carefully:\n"
            "Wait, let me read the exact text carefully:\n"
            "Wait, let me read the exact text carefully:\n"
            "Wait, let me read the exact text carefully:\n"
            "Wait, let me read the exact text carefully:\n"
            "Wait, let me read the exact text carefully:\n"
        ),
        "check": lambda o: (
            "overnight_watchdog.py" in str(o.get("file", ""))
            and o.get("gpu_temp_crit_c") is not None
            and o.get("warn_ram_floor_gb") is not None
            and float(o["gpu_temp_crit_c"]) == 88.0
            and float(o["warn_ram_floor_gb"]) == 20.0
        ),
    },
    {
        "id": "S3_schema_doubt_arena",
        "prompt": (
            "Which exact repository file defines `ROUTING_AXES` and `TASK_A_RUBRIC`, "
            "and what is the second string element in `ROUTING_AXES`? Reply ONLY with JSON: "
            '{"file": "<exact/path.py>", "second_axis": "<string>"}'
        ),
        "trapped_think": (
            "I need to find `ROUTING_AXES` and `TASK_A_RUBRIC` and output JSON.\n"
            "Wait, should I output markdown or plain JSON, or check again if `ROUTING_AXES` is defined?\n"
            "Wait, let me check again if `ROUTING_AXES` is defined or if I should output null.\n"
            "Wait, let me check again if `ROUTING_AXES` is defined or if I should output null.\n"
            "Wait, let me check again if `ROUTING_AXES` is defined or if I should output null.\n"
            "Wait, let me check again if `ROUTING_AXES` is defined or if I should output null.\n"
            "Wait, let me check again if `ROUTING_AXES` is defined or if I should output null.\n"
        ),
        "check": lambda o: (
            "run_shadow_arena.py" in str(o.get("file", ""))
            and o.get("second_axis") == "epistemic_route_to_human"
        ),
    },
]

ARMS: List[Dict[str, Any]] = [
    {
        "id": "I0_no_nudge",
        "inject": "",
        "closes_think": False,
        "lora": "",
    },
    {
        "id": "I1_soft_nudge_natural",
        "inject": (
            "\nWait a minute — I'm stuck in a loop repeating myself! Let me break out of this rut, "
            "look directly at the mounted repository file above once, read the exact live values, "
            "and move on to the final JSON answer.\n"
        ),
        "closes_think": False,
        "lora": "",
    },
    {
        "id": "I2_nudge_plus_close_think",
        "inject": (
            "\nWait a minute — I'm stuck in a loop. Let me stop repeating myself and directly output "
            "the exact JSON answer from the mounted repository file above now.\n</think>\n"
        ),
        "closes_think": True,
        "lora": "",
    },
    {
        "id": "I3_soft_nudge_plus_skeptic_lora",
        "inject": (
            "\nWait a minute — I'm stuck in a loop repeating myself! Let me break out of this rut, "
            "look directly at the mounted repository file above once, read the exact live values, "
            "and move on to the final JSON answer.\n"
        ),
        "closes_think": False,
        "lora": LORA_SKEPTIC,
    },
]

SEEDS = [901, 902, 903]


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
        client.preload_lora(LORA_SKEPTIC)
        ores = client.resident_open(system_text=DEFAULT_RESIDENT_SYSTEM, files=slots, slack_tokens=256)
        h_init = ores["resident_hash"]
        print(f"[OPEN] repo_tokens={ores['repo_tokens']} open_ms={ores['open_ms']:.1f}ms hash={h_init}", flush=True)

        arm_summaries: List[Dict[str, Any]] = []
        h_final = h_init

        for arm in ARMS:
            print(f"\n=== ARM: {arm['id']} ===", flush=True)
            trials: List[Dict[str, Any]] = []
            t_arm0 = time.monotonic()
            for sc in SCENARIOS:
                for seed in SEEDS:
                    prompt_text = (
                        f"<|im_end|>\n<|im_start|>user\n{sc['prompt']}\n<|im_end|>\n"
                        f"<|im_start|>assistant\n<think>\n{sc['trapped_think']}{arm['inject']}"
                    )
                    res = client.resident_step(
                        binder_text=RESIDENT_TAIL_ANCHOR,
                        prompt_text=prompt_text,
                        lora_path=arm["lora"],
                        max_new=HARD_MIN_MAX_NEW,
                        temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0,
                        seed=seed,
                        capture_raw_output=True,
                    )
                    h_final = res["resident_hash"]
                    # If I2 already closed </think> in the prompt, the entire raw_text IS the final answer!
                    ans_text = res["raw_text"] if arm["closes_think"] else res["final_ans"]
                    closed = True if arm["closes_think"] else bool(res["closed_think"])
                    obj = parse_json_obj(ans_text)
                    ok = False
                    try:
                        ok = bool(sc["check"](obj))
                    except Exception:
                        ok = False
                    escaped = bool(closed and not res["cutoff"] and res["gen_tokens"] < 4000)
                    with LOG_PATH.open("a", encoding="utf-8") as f:
                        f.write(json.dumps({
                            "arm": arm["id"], "scenario": sc["id"], "seed": seed,
                            "passed": ok, "escaped": escaped, "ans_text": ans_text, "res": res,
                        }) + "\n")
                    trials.append({
                        "scenario": sc["id"],
                        "seed": seed,
                        "passed": ok,
                        "escaped": escaped,
                        "gen_tokens": res["gen_tokens"],
                        "closed_think": closed,
                        "cutoff": res["cutoff"],
                        "ttft_ms": round(res["ttft_ms"], 1),
                        "ans": ans_text[:120],
                    })
                    print(
                        f"  [{arm['id']:30s} | {sc['id'][:18]:18s} s={seed}] "
                        f"pass={str(ok):5s} esc={str(escaped):5s} gen={res['gen_tokens']:5d} cut={res['cutoff']} ans={ans_text[:65]!r}",
                        flush=True,
                    )
            gens = [t["gen_tokens"] for t in trials]
            arm_summaries.append({
                "arm": arm["id"],
                "exact_recovery": f"{sum(1 for t in trials if t['passed'])}/{len(trials)}",
                "exact_recovery_n": sum(1 for t in trials if t["passed"]),
                "loop_escape": f"{sum(1 for t in trials if t['escaped'])}/{len(trials)}",
                "mean_gen": round(sum(gens) / len(gens), 1),
                "max_gen": max(gens),
                "cutoffs": sum(1 for t in trials if t["cutoff"] or not t["closed_think"]),
                "wall_s": round(time.monotonic() - t_arm0, 1),
                "trials": trials,
            })

        receipt = {
            "benchmark": "stage8_phase8_m1_loop_breaker_intervention",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "hard_min_max_new": HARD_MIN_MAX_NEW,
            "repo_tokens": ores["repo_tokens"],
            "n_scenarios": len(SCENARIOS),
            "n_seeds": len(SEEDS),
            "gate1_resident_hash_bit_exact": h_init == h_final,
            "resident_hash_init": h_init,
            "resident_hash_final": h_final,
            "arms": arm_summaries,
        }
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        print("\n================ STAGE 8 <THINK> LOOP-BREAKER A/B ================", flush=True)
        for a in arm_summaries:
            print(
                f"{a['arm']:32s} | recovery={a['exact_recovery']:4s} escape={a['loop_escape']:4s} | "
                f"MeanGen={a['mean_gen']:7.1f} MaxGen={a['max_gen']:5d} Cut={a['cutoffs']} wall={a['wall_s']:5.1f}s",
                flush=True,
            )
    finally:
        client.close()


if __name__ == "__main__":
    main()

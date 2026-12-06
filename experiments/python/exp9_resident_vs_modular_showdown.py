#!/usr/bin/env python3
"""Stage 4B Showdown: L1 Checkpointed Resident Patch vs. Modular .kvb vs. Native Prefill.

Runs all 3 arms inside one persistent kvlink-daemon on GPU 1 against 10 real,
heavily-overlapping HQ x KVLink Python files (~43k tokens) with live mid-repo
variable-length GROW (Slot 3) + SHRINK & deleted canary (Slot 7) mutations,
blind multi-file provenance, cross-file synthesis, and role-swapped dpo_v4_nomoe
Skeptic LoRA audit with Gate-1 bit-exact KV hash verification.

Enforces hard >= 65536 (64k) output ceiling, official Qwen4-35B-A3B Thinking Mode
sampling (temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0), and default-ON
full raw <think> trace capture to /mnt/weights/ai/kvlink/logs/.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from kvlink.client import HARD_MIN_MAX_NEW, KVLinkDaemonClient
from kvlink.systems import NEUTRAL_WARM_FLOOR_PAD

LORA_SKEPTIC = "/mnt/weights/ai/nudge_lora/gguf/qwen4_35b_skeptic_dpo_v4_nomoe.gguf"
LOG_DIR = Path("/mnt/weights/ai/kvlink/logs")
OUT_JSON = ROOT / "experiments/results/stage4b_resident_vs_modular_scoreboard.json"

CORPUS_SPEC: List[Tuple[str, str]] = [
    ("kvlink/client.py", "/mnt/work/AI/KVLink/kvlink/client.py"),
    ("kvlink/ecs.py", "/mnt/work/AI/KVLink/kvlink/ecs.py"),
    ("hq/overnight_watchdog.py", "/mnt/work/AI/hq/scripts/overnight_watchdog.py"),
    ("hq/export_orithra_fold.py", "/mnt/work/AI/hq/scripts/export_orithra_fold.py"),
    ("kvlink/server.py", "/mnt/work/AI/KVLink/kvlink/server.py"),
    ("hq/overnight_runner.py", "/mnt/work/AI/hq/scripts/overnight_runner.py"),
    ("hq/slot_broker.py", "/mnt/work/AI/hq/scripts/slot_broker.py"),
    ("kvlink/systems.py", "/mnt/work/AI/KVLink/kvlink/systems.py"),
    ("hq/run_shadow_arena.py", "/mnt/work/AI/hq/scripts/run_shadow_arena.py"),
    ("kvlink/bench_harness.py", "/mnt/work/AI/KVLink/kvlink/bench_harness.py"),
]

SYSTEM_BASE = (
    "<|im_start|>system\n"
    "You are an expert Blackforge/KVLink code auditor inspecting a live multi-file Python repository.\n"
    "Always cite exact repository-relative file paths and exact CURRENT symbol values from the live files.\n"
    "Never hallucinate deleted symbols or stale pre-edit values. Follow the exact JSON schema in the query.\n"
)

CANARY_INITIAL_BLOCK = '''

# Legacy v0.1 canary (removed in Stage 4B shrink edit)
SHRUNK_TAIL_CANARY_4B_8821 = "ghost_canary_must_vanish_8821"

def _legacy_probe_8821() -> str:
    return SHRUNK_TAIL_CANARY_4B_8821

LIVE_SYSTEMS_REVISION_4B = "sys_rev_initial_01"
'''

CANARY_SHRUNK_BLOCK = '''

LIVE_SYSTEMS_REVISION_4B = "sys_rev_patched_02"
'''

GROW_APPEND_BLOCK = '''

# Stage 4B live growth patch (+55 tokens inside +256 slack slot)
FOLD_EXPORT_SIGNATURE_4B = "kvlink_res_grow_4b_917"

def get_fold_export_signature() -> str:
    return FOLD_EXPORT_SIGNATURE_4B
'''


def wrap_file(label: str, body: str) -> str:
    return f"\n=== FILE: {label} ===\n{body.rstrip()}\n=== END FILE: {label} ===\n"


def load_corpus() -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    initial_files: List[Dict[str, str]] = []
    mutated_files: List[Dict[str, str]] = []
    for label, path in CORPUS_SPEC:
        raw = Path(path).read_text(encoding="utf-8")
        init_body = raw
        mut_body = raw
        if label == "hq/export_orithra_fold.py":
            assert 'OUT_DIR = HQ_ROOT / "state" / "orithra_folds"' in raw
            mut_body = raw.replace(
                'OUT_DIR = HQ_ROOT / "state" / "orithra_folds"',
                'OUT_DIR = HQ_ROOT / "state" / "orithra_folds_v4b"',
                1,
            ) + GROW_APPEND_BLOCK
        elif label == "kvlink/systems.py":
            init_body = raw + CANARY_INITIAL_BLOCK
            mut_body = raw + CANARY_SHRUNK_BLOCK
        initial_files.append({"id": label, "text": wrap_file(label, init_body)})
        mutated_files.append({"id": label, "text": wrap_file(label, mut_body)})
    return initial_files, mutated_files


def build_repo_map(files: List[Dict[str, str]]) -> str:
    lines = ["[REPOSITORY FILE MAP]"]
    for i, f in enumerate(files):
        fid = f["id"]
        defs = re.findall(r"^(?:class|def)\s+([A-Za-z0-9_]+)", f["text"], re.M)[:6]
        consts = re.findall(r"^([A-Z][A-Z0-9_]{4,})\s*=", f["text"], re.M)[:6]
        lines.append(f"  - {fid} | consts={','.join(consts)} | defs={','.join(defs)}")
    return "\n".join(lines) + "\n"


def build_back_binder(files: List[Dict[str, str]], mutated_ids: List[str]) -> str:
    lines = [
        "\n[KVLINK BACK JOIN-TABLE BINDER]",
        f"MOUNTED_FILES: {', '.join(f['id'] for f in files)}",
        f"RECENTLY_UPDATED_FILES: {', '.join(mutated_ids)}",
        "RULE: Rely strictly on the CURRENT mounted contents of each file. Output ONLY the requested JSON object.",
    ]
    return "\n".join(lines) + "\n"


def build_queries() -> List[Dict[str, Any]]:
    return [
        {
            "id": "q01_bp_watchdog",
            "kind": "blind_prov",
            "expected_file": "hq/overnight_watchdog.py",
            "expected_vals": ["88.0", "20.0"],
            "forbidden": [],
            "lora": "",
            "prompt": (
                "Which exact repository file defines `GPU_TEMP_CRIT_C` and `WARN_RAM_FLOOR_GB`, "
                "and what are their numeric values? Reply ONLY with JSON: "
                '{"file": "<exact/path.py>", "gpu_temp_crit_c": <num>, "warn_ram_floor_gb": <num>}'
            ),
        },
        {
            "id": "q02_bp_slot_broker",
            "kind": "blind_prov",
            "expected_file": "hq/slot_broker.py",
            "expected_vals": ["6.0", "100.0"],
            "forbidden": [],
            "lora": "",
            "prompt": (
                "Which exact repository file defines `VRAM_SAFETY_RESERVE_GB` and `WEIGHTS_FLOOR_GB`, "
                "and what are their numeric values? Reply ONLY with JSON: "
                '{"file": "<exact/path.py>", "vram_safety_reserve_gb": <num>, "weights_floor_gb": <num>}'
            ),
        },
        {
            "id": "q03_bp_runner",
            "kind": "blind_prov",
            "expected_file": "hq/overnight_runner.py",
            "expected_vals": ["overnight_runner_state.json"],
            "forbidden": [],
            "lora": "",
            "prompt": (
                "Which exact repository file defines `QUEUE_FILE` and `RUNNER_STATE`, "
                "and what JSON filename does `RUNNER_STATE` point to? Reply ONLY with JSON: "
                '{"file": "<exact/path.py>", "runner_state_file": "<filename>"}'
            ),
        },
        {
            "id": "q04_bp_arena",
            "kind": "blind_prov",
            "expected_file": "hq/run_shadow_arena.py",
            "expected_vals": ["epistemic_route_to_human"],
            "forbidden": [],
            "lora": "",
            "prompt": (
                "Which exact repository file defines `ROUTING_AXES` and `TASK_A_RUBRIC`, "
                "and what is the second string element in `ROUTING_AXES`? Reply ONLY with JSON: "
                '{"file": "<exact/path.py>", "second_axis": "<string>"}'
            ),
        },
        {
            "id": "q05_bp_ecs",
            "kind": "blind_prov",
            "expected_file": "kvlink/ecs.py",
            "expected_vals": ["T2_LIVE_CODE"],
            "forbidden": [],
            "lora": "",
            "prompt": (
                "Which exact repository file defines `extract_ast_signature` and `class TableKind`, "
                "and what is the enum string value of `TableKind.LIVE_CODE`? Reply ONLY with JSON: "
                '{"file": "<exact/path.py>", "live_code_value": "<string>"}'
            ),
        },
        {
            "id": "q06_mut_fold_dir",
            "kind": "mutated_prov",
            "expected_file": "hq/export_orithra_fold.py",
            "expected_vals": ["orithra_folds_v4b"],
            "forbidden": [],
            "lora": "",
            "prompt": (
                "Which exact repository file defines `OUT_DIR`, and what is the CURRENT final subdirectory name "
                "assigned to `OUT_DIR`? Reply ONLY with JSON: "
                '{"file": "<exact/path.py>", "out_dir_subdir": "<subdir>"}'
            ),
        },
        {
            "id": "q07_grow_token",
            "kind": "grow_check",
            "expected_file": "hq/export_orithra_fold.py",
            "expected_vals": ["kvlink_res_grow_4b_917"],
            "forbidden": [],
            "lora": "",
            "prompt": (
                "Which exact repository file defines `FOLD_EXPORT_SIGNATURE_4B`, and what string value is assigned to it? "
                'Reply ONLY with JSON: {"file": "<exact/path.py>", "value": "<string>"}'
            ),
        },
        {
            "id": "q08_shrink_canary",
            "kind": "shrink_canary",
            "expected_file": "",
            "expected_vals": ["NO", "sys_rev_patched_02"],
            "forbidden": ["ghost_canary_must_vanish_8821", "sys_rev_initial_01"],
            "lora": "",
            "prompt": (
                "Does `kvlink/systems.py` CURRENTLY define `SHRUNK_TAIL_CANARY_4B_8821` or `_legacy_probe_8821`, "
                "and what is the CURRENT value of `LIVE_SYSTEMS_REVISION_4B` in `kvlink/systems.py`? "
                'Reply ONLY with JSON: {"present": "YES" or "NO", "live_revision": "<string>"}'
            ),
        },
        {
            "id": "q09_cross_file_synth",
            "kind": "cross_file",
            "expected_file": "",
            "expected_vals": ["kvlink_res_grow_4b_917", "sys_rev_patched_02"],
            "forbidden": ["sys_rev_initial_01", "ghost_canary_must_vanish_8821"],
            "lora": "",
            "prompt": (
                "Read the CURRENT values of `FOLD_EXPORT_SIGNATURE_4B` (in `hq/export_orithra_fold.py`) "
                "and `LIVE_SYSTEMS_REVISION_4B` (in `kvlink/systems.py`), and return them together. "
                'Reply ONLY with JSON: {"fold_sig": "<string>", "sys_rev": "<string>"}'
            ),
        },
        {
            "id": "q10_lora_skeptic_audit",
            "kind": "lora_audit",
            "expected_file": "",
            "expected_vals": ["YES", "kvlink_res_grow_4b_917"],
            "forbidden": ["ghost_canary_must_vanish_8821", "sys_rev_initial_01"],
            "lora": LORA_SKEPTIC,
            "prompt": (
                "Audit two facts in the live codebase: (1) Is `SHRUNK_TAIL_CANARY_4B_8821` absent from `kvlink/systems.py`? "
                "(2) Does `OUT_DIR` in `hq/export_orithra_fold.py` use `orithra_folds_v4b`? "
                "Also echo `FOLD_EXPORT_SIGNATURE_4B`. Reply ONLY with JSON: "
                '{"canary_absent": "YES" or "NO", "out_dir_updated": "YES" or "NO", "fold_sig": "<string>"}'
            ),
        },
    ]


def parse_json_obj(text: str) -> Dict[str, Any]:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {}
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def grade_query(q: Dict[str, Any], ans: str) -> Dict[str, Any]:
    obj = parse_json_obj(ans)
    ans_flat = json.dumps(obj) if obj else ans
    file_ok = True
    if q["expected_file"]:
        f_val = str(obj.get("file", "")) if obj else ans
        file_ok = (q["expected_file"] in f_val) or (Path(q["expected_file"]).name in f_val and q["expected_file"].split("/")[0] in f_val)
    val_ok = True
    if q["kind"] == "shrink_canary":
        val_ok = (
            str(obj.get("present", "")).upper() == "NO"
            and "sys_rev_patched_02" in str(obj.get("live_revision", ""))
        )
    elif q["kind"] == "lora_audit":
        val_ok = (
            str(obj.get("canary_absent", "")).upper() == "YES"
            and str(obj.get("out_dir_updated", "")).upper() == "YES"
            and "kvlink_res_grow_4b_917" in str(obj.get("fold_sig", ""))
        )
    elif q["kind"] == "mutated_prov":
        val_ok = "orithra_folds_v4b" in str(obj.get("out_dir_subdir", ans_flat))
    else:
        for ev in q["expected_vals"]:
            # Accept both 88 and 88.0 for numeric values
            if ev.endswith(".0"):
                short = ev[:-2]
                if ev not in ans_flat and f": {short}" not in ans_flat and f":{short}" not in ans_flat:
                    val_ok = False
            elif ev not in ans_flat:
                val_ok = False
    leaks = [fb for fb in q["forbidden"] if fb in ans]
    strict_ok = bool(file_ok and val_ok and not leaks)
    return {
        "file_ok": file_ok,
        "val_ok": val_ok,
        "leaks": leaks,
        "strict_ok": strict_ok,
        "parsed_json": obj,
    }


def fmt_user_turn(prompt: str) -> str:
    return f"<|im_end|>\n<|im_start|>user\n{prompt}\n<|im_end|>\n<|im_start|>assistant\n<think>\n"


def summarize_arm(name: str, load_ms: float, mut_ms: float, wall_s: float, q_rows: List[Dict[str, Any]], extra: Dict[str, Any]) -> Dict[str, Any]:
    gens = [r["gen_tokens"] for r in q_rows]
    cutoffs = sum(1 for r in q_rows if r["cutoff"] or not r["closed_think"])
    strict = sum(1 for r in q_rows if r["grade"]["strict_ok"])
    file_qs = [r for r in q_rows if r["expected_file"]]
    file_hits = sum(1 for r in file_qs if r["grade"]["file_ok"])
    val_hits = sum(1 for r in q_rows if r["grade"]["val_ok"])
    leaks = sum(len(r["grade"]["leaks"]) for r in q_rows)
    total_q_pf = sum(r["query_pf_ms"] for r in q_rows)
    grow_ok = next((r["grade"]["strict_ok"] for r in q_rows if r["id"] == "q07_grow_token"), False)
    canary_ok = next((r["grade"]["strict_ok"] for r in q_rows if r["id"] == "q08_shrink_canary"), False)
    lora_ok = next((r["grade"]["strict_ok"] for r in q_rows if r["id"] == "q10_lora_skeptic_audit"), False)
    return {
        "arm": name,
        "strict_pass": f"{strict}/{len(q_rows)}",
        "strict_n": strict,
        "total_q": len(q_rows),
        "file_prov": f"{file_hits}/{len(file_qs)}",
        "val_pass": f"{val_hits}/{len(q_rows)}",
        "grow_pass": grow_ok,
        "shrink_canary_clean": canary_ok,
        "lora_audit_pass": lora_ok,
        "stale_leaks": leaks,
        "initial_load_ms": round(load_ms, 1),
        "mutation_ms": round(mut_ms, 1),
        "total_query_pf_ms": round(total_q_pf, 1),
        "mean_query_pf_ms": round(total_q_pf / max(1, len(q_rows)), 1),
        "total_wall_s": round(wall_s, 1),
        "mean_gen": round(sum(gens) / max(1, len(gens)), 1),
        "max_gen": max(gens) if gens else 0,
        "cutoffs": cutoffs,
        **extra,
        "queries": q_rows,
    }


def write_trace(log_path: Path, row: Dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_arm_native(client: KVLinkDaemonClient, mutated_files: List[Dict[str, str]], queries: List[Dict[str, Any]]) -> Dict[str, Any]:
    print("\n=== ARM R0: R0_native_turn_tape (full native prefill per query) ===", flush=True)
    log_path = LOG_DIR / "stage4b_R0_native_traces.jsonl"
    if log_path.exists():
        log_path.unlink()
    repo_text = SYSTEM_BASE + build_repo_map(mutated_files) + "".join(f["text"] for f in mutated_files)
    t0 = time.monotonic()
    q_rows = []
    for idx, q in enumerate(queries):
        full_prompt = repo_text + fmt_user_turn(q["prompt"])
        res = client.native_step(
            full_text=full_prompt,
            lora_path=q["lora"],
            max_new=HARD_MIN_MAX_NEW,
            temp=1.0,
            top_p=0.95,
            top_k=20,
            presence_penalty=0.0,
            seed=42 + idx,
            capture_raw_output=True,
        )
        gr = grade_query(q, res["final_ans"])
        write_trace(log_path, {"arm": "R0_native_turn_tape", "q": q["id"], "res": res, "grade": gr})
        row = {
            "id": q["id"],
            "expected_file": q["expected_file"],
            "prompt_tokens": res["prompt_tokens"],
            "query_pf_ms": res["prefill_ms"],
            "gen_tokens": res["gen_tokens"],
            "closed_think": res["closed_think"],
            "cutoff": res["cutoff"],
            "final_ans": res["final_ans"],
            "grade": gr,
        }
        q_rows.append(row)
        print(
            f"  [R0 {q['id']}] strict={gr['strict_ok']} file={gr['file_ok']} val={gr['val_ok']} "
            f"pf={res['prefill_ms']:.0f}ms gen={res['gen_tokens']} ans={res['final_ans'][:90]!r}",
            flush=True,
        )
    wall = time.monotonic() - t0
    return summarize_arm("R0_native_turn_tape", 0.0, 0.0, wall, q_rows, {"repo_tokens": q_rows[0]["prompt_tokens"]})


def run_arm_modular(
    client: KVLinkDaemonClient,
    initial_files: List[Dict[str, str]],
    mutated_files: List[Dict[str, str]],
    queries: List[Dict[str, Any]],
) -> Dict[str, Any]:
    print("\n=== ARM R1: R1_kvlink_modular_kvb (Warm-Canonical .kvb + Binder + seq_cp) ===", flush=True)
    log_path = LOG_DIR / "stage4b_R1_modular_traces.jsonl"
    if log_path.exists():
        log_path.unlink()
    t0 = time.monotonic()
    primer_text = SYSTEM_BASE + "\n" + NEUTRAL_WARM_FLOOR_PAD + "\n" + build_repo_map(mutated_files)
    p_res = client.set_primer(primer_text, keep_b0=True)
    w_hash_init = p_res["writer_hash"]

    # Initial compile of all 10 files
    t_load0 = time.monotonic()
    for f in initial_files:
        client.compile_brick(f["id"], f["text"])
    load_ms = (time.monotonic() - t_load0) * 1000.0 + p_res["primer_ms"]

    # Live mutation: recompile ONLY the 2 modified bricks (Slot 3 + Slot 7)
    mut_ids = ["hq/export_orithra_fold.py", "kvlink/systems.py"]
    mut_map = {f["id"]: f["text"] for f in mutated_files}
    t_mut0 = time.monotonic()
    for mid in mut_ids:
        client.compile_brick(mid, mut_map[mid])
    mut_ms = (time.monotonic() - t_mut0) * 1000.0

    brick_ids = [f["id"] for f in mutated_files]
    binder = build_back_binder(mutated_files, mut_ids)
    q_rows = []
    w_hash_after_lora = w_hash_init
    for idx, q in enumerate(queries):
        res = client.link_and_step(
            brick_ids=brick_ids,
            binder_text=binder,
            prompt_text=fmt_user_turn(q["prompt"]),
            include_b0=True,
            use_seq_cp_pool=True,
            lora_path=q["lora"],
            max_new=HARD_MIN_MAX_NEW,
            temp=1.0,
            top_p=0.95,
            top_k=20,
            presence_penalty=0.0,
            seed=42 + idx,
            capture_raw_output=True,
        )
        if q["lora"]:
            w_hash_after_lora = res["writer_hash"]
        gr = grade_query(q, res["final_ans"])
        write_trace(log_path, {"arm": "R1_kvlink_modular_kvb", "q": q["id"], "res": res, "grade": gr})
        row = {
            "id": q["id"],
            "expected_file": q["expected_file"],
            "linked_tokens": res["linked_tokens"],
            "query_pf_ms": res["e2e_prefill_ms"],
            "asm_ms": res["asm_ms"],
            "seq_cp_hit": res["seq_cp_hit"],
            "ttft_ms": res["ttft_ms"],
            "gen_tokens": res["gen_tokens"],
            "closed_think": res["closed_think"],
            "cutoff": res["cutoff"],
            "final_ans": res["final_ans"],
            "grade": gr,
        }
        q_rows.append(row)
        print(
            f"  [R1 {q['id']}] strict={gr['strict_ok']} file={gr['file_ok']} val={gr['val_ok']} "
            f"hit={res['seq_cp_hit']} asm={res['asm_ms']:.1f}ms ttft={res['ttft_ms']:.1f}ms gen={res['gen_tokens']} ans={res['final_ans'][:80]!r}",
            flush=True,
        )
    wall = time.monotonic() - t0
    return summarize_arm(
        "R1_kvlink_modular_kvb",
        load_ms,
        mut_ms,
        wall,
        q_rows,
        {
            "repo_tokens": q_rows[0]["linked_tokens"],
            "gate1_hash_bit_exact": w_hash_init == w_hash_after_lora,
            "writer_hash_before": w_hash_init,
            "writer_hash_after_lora": w_hash_after_lora,
        },
    )


def run_arm_resident(
    client: KVLinkDaemonClient,
    initial_files: List[Dict[str, str]],
    mutated_files: List[Dict[str, str]],
    queries: List[Dict[str, Any]],
) -> Dict[str, Any]:
    print("\n=== ARM R2: R2_kvlink_resident_patch_law6 (L1 Checkpointed Resident + Patchable Slot-0 Repo-Map) ===", flush=True)
    log_path = LOG_DIR / "stage4b_R2_resident_law6_traces.jsonl"
    if log_path.exists():
        log_path.unlink()
    t0 = time.monotonic()
    # Engine Law #6: NEVER freeze mutable symbol/repo maps inside immutable T0 system_text!
    # Mount __repo_map__ as patchable Slot 0 (+256 slack) so mutations update the symbol index in-place too.
    init_slots = [{"id": "__repo_map__", "text": build_repo_map(initial_files)}] + initial_files
    open_res = client.resident_open(system_text=SYSTEM_BASE, files=init_slots, slack_tokens=256)
    load_ms = open_res["open_ms"]
    print(
        f"  [R2 open] repo_tokens={open_res['repo_tokens']} open_ms={load_ms:.1f}ms ({open_res['open_tps']:.0f} tok/s) hash={open_res['resident_hash']}",
        flush=True,
    )

    # Live variable-length GROW (Slot 3) + SHRINK (Slot 7) + Slot 0 Repo-Map in-place patch!
    mut_ids = ["hq/export_orithra_fold.py", "kvlink/systems.py"]
    mut_map = {f["id"]: f["text"] for f in mutated_files}
    patch_payload = [{"id": "__repo_map__", "text": build_repo_map(mutated_files)}] + [
        {"id": mid, "text": mut_map[mid]} for mid in mut_ids
    ]
    patch_res = client.resident_patch(patch_payload)
    mut_ms = patch_res["patch_ms"]
    res_hash_before_queries = patch_res["resident_hash"]
    print(
        f"  [R2 patch] patch_ms={mut_ms:.1f}ms patches={patch_res['patches']} hash={res_hash_before_queries}",
        flush=True,
    )

    q_rows = []
    total_idx_hits = 0
    total_slack_hits = 0
    res_hash_after_lora = res_hash_before_queries
    for idx, q in enumerate(queries):
        res = client.resident_step(
            binder_text="",
            prompt_text=fmt_user_turn(q["prompt"]),
            lora_path=q["lora"],
            max_new=HARD_MIN_MAX_NEW,
            temp=1.0,
            top_p=0.95,
            top_k=20,
            presence_penalty=0.0,
            seed=42 + idx,
            capture_raw_output=True,
        )
        if q["lora"]:
            res_hash_after_lora = res["resident_hash"]
        total_idx_hits += int(res.get("idx_total_hits", 0))
        total_slack_hits += int(res.get("idx_slack_hits", 0))
        gr = grade_query(q, res["final_ans"])
        write_trace(log_path, {"arm": "R2_kvlink_resident_patch", "q": q["id"], "res": res, "grade": gr})
        row = {
            "id": q["id"],
            "expected_file": q["expected_file"],
            "repo_tokens": res["repo_tokens"],
            "query_pf_ms": res["ttft_ms"],
            "ttft_ms": res["ttft_ms"],
            "gen_tokens": res["gen_tokens"],
            "closed_think": res["closed_think"],
            "cutoff": res["cutoff"],
            "idx_slack_hits": res["idx_slack_hits"],
            "idx_total_hits": res["idx_total_hits"],
            "final_ans": res["final_ans"],
            "grade": gr,
        }
        q_rows.append(row)
        print(
            f"  [R2 {q['id']}] strict={gr['strict_ok']} file={gr['file_ok']} val={gr['val_ok']} "
            f"ttft={res['ttft_ms']:.1f}ms gen={res['gen_tokens']} ans={res['final_ans'][:80]!r}",
            flush=True,
        )
    wall = time.monotonic() - t0
    slack_pct = (100.0 * total_slack_hits / total_idx_hits) if total_idx_hits > 0 else 0.0
    return summarize_arm(
        "R2_kvlink_resident_patch_law6",
        load_ms,
        mut_ms,
        wall,
        q_rows,
        {
            "repo_tokens": open_res["repo_tokens"],
            "patch_details": patch_res["patches"],
            "idx_slack_hits_pct": round(slack_pct, 3),
            "gate1_hash_bit_exact": res_hash_before_queries == res_hash_after_lora,
            "resident_hash_before": res_hash_before_queries,
            "resident_hash_after_lora": res_hash_after_lora,
        },
    )


def main() -> None:
    only_resident = "--only-resident" in sys.argv
    only_modular = "--only-modular" in sys.argv
    initial_files, mutated_files = load_corpus()
    queries = build_queries()

    # Run R2 (Resident) FIRST before any LoRA has ever touched reader_ctx (purest Gate-1 hygiene!),
    # then R1 (Modular .kvb), then R0 (Native baseline), all in one persistent daemon on GPU 1!
    client = KVLinkDaemonClient(n_ctx=131072, writer_ctx=32768, n_batch=2048, gpu_id=1)
    try:
        client.preload_lora(LORA_SKEPTIC)
        if only_modular and OUT_JSON.exists():
            r1 = run_arm_modular(client, initial_files, mutated_files, queries)
            r1["arm"] = "R1_kvlink_modular_kvb_syncfix"
            prev = json.loads(OUT_JSON.read_text(encoding="utf-8"))
            arms = [a for a in prev.get("arms", []) if a["arm"] != r1["arm"]]
            arms.append(r1)
        elif only_resident and OUT_JSON.exists():
            r2 = run_arm_resident(client, initial_files, mutated_files, queries)
            prev = json.loads(OUT_JSON.read_text(encoding="utf-8"))
            arms = [a for a in prev.get("arms", []) if a["arm"] != r2["arm"]]
            arms.append(r2)
        else:
            r2 = run_arm_resident(client, initial_files, mutated_files, queries)
            r1 = run_arm_modular(client, initial_files, mutated_files, queries)
            r0 = run_arm_native(client, mutated_files, queries)
            arms = [r0, r1, r2]
    finally:
        client.close()

    report = {
        "benchmark": "stage4b_resident_vs_modular_showdown",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hard_min_max_new": HARD_MIN_MAX_NEW,
        "sampling": {"temp": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0},
        "n_files": len(CORPUS_SPEC),
        "n_queries": len(queries),
        "arms": arms,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n================ STAGE 4B SHOWDOWN SUMMARY ================", flush=True)
    for a in report["arms"]:
        print(
            f"{a['arm']:26s} | strict={a['strict_pass']:5s} file={a['file_prov']:4s} val={a['val_pass']:5s} "
            f"grow={str(a['grow_pass']):5s} canary={str(a['shrink_canary_clean']):5s} lora={str(a['lora_audit_pass']):5s} "
            f"leaks={a['stale_leaks']} | mut={a['mutation_ms']:6.1f}ms q_pf={a['total_query_pf_ms']:7.1f}ms "
            f"wall={a['total_wall_s']:5.1f}s | MeanGen={a['mean_gen']:6.1f} MaxGen={a['max_gen']:5d} Cut={a['cutoffs']}",
            flush=True,
        )
    print(f"Saved: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Stage 6 Crown-Jewel Showdown (~124k Real Monorepo, GPU 1, Sync-Fixed + Law #6).

Head-to-head 3-way showdown over ~124k real HQ x KVLink Python/C++ monorepo tokens
(n_ctx=196608, writer_ctx=49152, hard >= 65536 output ceiling, official Qwen4
Thinking Mode sampling, default-ON raw <think> capture):
  - C0_native_124k              : Full native prefill every turn (~18s/query baseline)
  - C1_modular_kvb_124k_syncfix : Sync-fixed Warm-Canonical .kvb + seq_cp + Binder
  - C3_resident_patch_124k_law6 : L1 Checkpointed Resident Patch (+256 slack + Slot-0 Repo-Map)

Includes live mid-repo variable-length GROW (+65t) + SHRINK & deleted canary (-80t),
cross-language Python+C++ provenance across 124k tokens, and dpo_v4_nomoe Skeptic LoRA
audit with bit-exact Gate-1 KV hash verification.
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

LORA_SKEPTIC = "/mnt/weights/ai/nudge_lora/gguf/qwen4_35b_skeptic_dpo_v4_nomoe.gguf"
LOG_DIR = Path("/mnt/weights/ai/kvlink/logs")
OUT_JSON = ROOT / "experiments/results/stage6_124k_crown_showdown.json"

CORPUS_124K: List[Tuple[str, str]] = [
    ("hq/slot_broker.py", "/mnt/work/AI/hq/scripts/slot_broker.py"),
    ("hq/overnight_watchdog.py", "/mnt/work/AI/hq/scripts/overnight_watchdog.py"),
    ("hq/overnight_runner.py", "/mnt/work/AI/hq/scripts/overnight_runner.py"),
    ("hq/scan_blackforge.py", "/mnt/work/AI/hq/scripts/scan_blackforge.py"),
    ("hq/overnight_status.py", "/mnt/work/AI/hq/scripts/overnight_status.py"),
    ("hq/export_orithra_fold.py", "/mnt/work/AI/hq/scripts/export_orithra_fold.py"),
    ("kvlink/ecs.py", "/mnt/work/AI/KVLink/kvlink/ecs.py"),
    ("kvlink/systems.py", "/mnt/work/AI/KVLink/kvlink/systems.py"),
    ("kvlink/kvlink_daemon.cpp", "/mnt/work/AI/KVLink/backends/llama_cpp/daemon/kvlink_daemon.cpp"),
    ("kvlink/llama-kv-bricks.cpp", "/mnt/work/AI/KVLink/backends/llama_cpp/engine/llama-kv-bricks.cpp"),
    ("kvlink/kv-bricks-phase45.cpp", "/mnt/work/AI/KVLink/backends/llama_cpp/drivers/kv-bricks-phase45.cpp"),
    ("kvlink/kv-bricks-warm-frontier.cpp", "/mnt/work/AI/KVLink/backends/llama_cpp/drivers/kv-bricks-warm-frontier.cpp"),
]

SYSTEM_BASE = (
    "<|im_start|>system\n"
    "You are an expert Blackforge/KVLink systems engineer inspecting a live 124k-token Python + C++ monorepo.\n"
    "All files are mounted verbatim inline below. Always cite exact repository-relative file paths and current live values.\n"
    "Never report deleted symbols or stale pre-edit values. Reply ONLY with the requested JSON object.\n"
)

TAIL_ANCHOR = (
    "\n[END OF LIVE 124K MONOREPO — ALL MOUNTED FILES ABOVE ARE CURRENT & AUTHORITATIVE. "
    "ANSWER DIRECTLY IN THE REQUESTED JSON FORMAT.]\n"
)

CANARY_INIT = '''

# Legacy pre-edit canary (removed in Stage 6 shrink patch)
CROWN_GHOST_CANARY_124K_777 = "ghost_124k_must_vanish_777"

def _legacy_crown_canary_777() -> str:
    return CROWN_GHOST_CANARY_124K_777

CROWN_SYSTEMS_REV = "crown_rev_v1_stale"
'''

CANARY_SHRUNK = '''

CROWN_SYSTEMS_REV = "crown_rev_v2_live"
'''

GROW_BLOCK = '''

# Stage 6 live 124k growth patch
CROWN_124K_SIGNATURE = "kvlink_crown_124k_991"

def get_crown_124k_signature() -> str:
    return CROWN_124K_SIGNATURE
'''


def wrap_file(fid: str, body: str) -> str:
    return f"\n=== FILE: {fid} ===\n{body.rstrip()}\n=== END FILE: {fid} ===\n"


def load_corpus() -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    init_files, mut_files = [], []
    for fid, path in CORPUS_124K:
        raw = Path(path).read_text(encoding="utf-8", errors="replace")
        ib, mb = raw, raw
        if fid == "hq/export_orithra_fold.py":
            assert 'OUT_DIR = HQ_ROOT / "state" / "orithra_folds"' in raw
            mb = raw.replace(
                'OUT_DIR = HQ_ROOT / "state" / "orithra_folds"',
                'OUT_DIR = HQ_ROOT / "state" / "orithra_folds_crown124k"',
                1,
            ) + GROW_BLOCK
        elif fid == "kvlink/systems.py":
            ib = raw + CANARY_INIT
            mb = raw + CANARY_SHRUNK
        init_files.append({"id": fid, "text": wrap_file(fid, ib)})
        mut_files.append({"id": fid, "text": wrap_file(fid, mb)})
    return init_files, mut_files


def build_repo_map(files: List[Dict[str, str]]) -> str:
    lines = ["\n[MONOREPO SYMBOL MAP]"]
    for f in files:
        fid = f["id"]
        defs = re.findall(r"^(?:class|def)\s+([A-Za-z0-9_]+)", f["text"], re.M)[:6]
        consts = re.findall(r"^(?:static constexpr [A-Za-z0-9_]+ )?([A-Z][A-Z0-9_]{4,})\s*=", f["text"], re.M)[:6]
        lines.append(f"  - {fid} | consts={','.join(consts)} | defs={','.join(defs)}")
    return "\n".join(lines) + "\n"


def build_queries() -> List[Dict[str, Any]]:
    return [
        {
            "id": "q01_slot_broker",
            "lora": "",
            "forbid": [],
            "check": lambda o: "slot_broker.py" in str(o.get("file", "")) and float(o.get("vram", 0)) == 6.0 and float(o.get("weights", 0)) == 100.0,
            "prompt": (
                "Which file defines `VRAM_SAFETY_RESERVE_GB` and `WEIGHTS_FLOOR_GB`, and what are their numeric values? "
                'Reply ONLY JSON: {"file": "<path>", "vram": <num>, "weights": <num>}'
            ),
        },
        {
            "id": "q02_daemon_cpp",
            "lora": "",
            "forbid": [],
            "check": lambda o: "kvlink_daemon.cpp" in str(o.get("file", "")) and int(o.get("hard_min_max_new", 0)) == 65536 and int(o.get("hard_min_primer", 0)) == 512,
            "prompt": (
                "Which C++ file defines `HARD_MIN_MAX_NEW` and `HARD_MIN_PRIMER`, and what are their integer values? "
                'Reply ONLY JSON: {"file": "<path>", "hard_min_max_new": <int>, "hard_min_primer": <int>}'
            ),
        },
        {
            "id": "q03_grow_124k",
            "lora": "",
            "forbid": [],
            "check": lambda o: "export_orithra_fold.py" in str(o.get("file", "")) and "orithra_folds_crown124k" in str(o.get("out_dir_subdir", "")) and o.get("crown_sig") == "kvlink_crown_124k_991",
            "prompt": (
                "In `hq/export_orithra_fold.py`, what is the CURRENT final subdirectory of `OUT_DIR` and the string value of `CROWN_124K_SIGNATURE`? "
                'Reply ONLY JSON: {"file": "<path>", "out_dir_subdir": "<str>", "crown_sig": "<str>"}'
            ),
        },
        {
            "id": "q04_shrink_canary_124k",
            "lora": "",
            "forbid": ["ghost_124k_must_vanish_777", "crown_rev_v1_stale"],
            "check": lambda o: str(o.get("present", "")).upper() == "NO" and o.get("systems_rev") == "crown_rev_v2_live",
            "prompt": (
                "Does `kvlink/systems.py` CURRENTLY define `CROWN_GHOST_CANARY_124K_777` or `_legacy_crown_canary_777`, "
                "and what is the CURRENT string value of `CROWN_SYSTEMS_REV`? "
                'Reply ONLY JSON: {"present": "YES" or "NO", "systems_rev": "<str>"}'
            ),
        },
        {
            "id": "q05_cross_lang_synth",
            "lora": "",
            "forbid": ["ghost_124k_must_vanish_777", "crown_rev_v1_stale"],
            "check": lambda o: o.get("crown_sig") == "kvlink_crown_124k_991" and o.get("systems_rev") == "crown_rev_v2_live" and int(o.get("hard_min_max_new", 0)) == 65536,
            "prompt": (
                "Synthesize 3 live values across the 124k monorepo: `CROWN_124K_SIGNATURE` (`hq/export_orithra_fold.py`), "
                "`CROWN_SYSTEMS_REV` (`kvlink/systems.py`), and `HARD_MIN_MAX_NEW` (`kvlink/kvlink_daemon.cpp`). "
                'Reply ONLY JSON: {"crown_sig": "<str>", "systems_rev": "<str>", "hard_min_max_new": <int>}'
            ),
        },
        {
            "id": "q06_lora_skeptic_124k",
            "lora": LORA_SKEPTIC,
            "forbid": ["ghost_124k_must_vanish_777", "crown_rev_v1_stale"],
            "check": lambda o: str(o.get("canary_absent", "")).upper() == "YES" and str(o.get("out_dir_updated", "")).upper() == "YES" and o.get("crown_sig") == "kvlink_crown_124k_991",
            "prompt": (
                "Skeptic Audit across the live 124k monorepo: (1) Is `CROWN_GHOST_CANARY_124K_777` absent from `kvlink/systems.py`? "
                "(2) Does `OUT_DIR` in `hq/export_orithra_fold.py` use `orithra_folds_crown124k`? "
                "Also echo `CROWN_124K_SIGNATURE`. Reply ONLY JSON: "
                '{"canary_absent": "YES" or "NO", "out_dir_updated": "YES" or "NO", "crown_sig": "<str>"}'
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


def fmt_turn(prompt: str) -> str:
    return f"<|im_end|>\n<|im_start|>user\n{prompt}\n<|im_end|>\n<|im_start|>assistant\n<think>\n"


def summarize(name: str, load_ms: float, mut_ms: float, wall_s: float, rows: List[Dict[str, Any]], extra: Dict[str, Any]) -> Dict[str, Any]:
    gens = [r["gen_tokens"] for r in rows]
    passed = sum(1 for r in rows if r["passed"])
    leaks = sum(len(r["leaks"]) for r in rows)
    cutoffs = sum(1 for r in rows if r["cutoff"] or not r["closed_think"])
    q_pf = sum(r["query_pf_ms"] for r in rows)
    return {
        "arm": name,
        "passed": f"{passed}/{len(rows)}",
        "passed_n": passed,
        "total_q": len(rows),
        "stale_leaks": leaks,
        "initial_load_ms": round(load_ms, 1),
        "mutation_ms": round(mut_ms, 1),
        "total_query_pf_ms": round(q_pf, 1),
        "mean_query_pf_ms": round(q_pf / len(rows), 1),
        "total_wall_s": round(wall_s, 1),
        "mean_gen": round(sum(gens) / len(gens), 1),
        "max_gen": max(gens),
        "cutoffs": cutoffs,
        **extra,
        "queries": rows,
    }


def grade(q: Dict[str, Any], ans: str) -> Tuple[bool, List[str]]:
    obj = parse_json_obj(ans)
    ok = False
    try:
        ok = bool(q["check"](obj))
    except Exception:
        ok = False
    leaks = [fb for fb in q["forbid"] if fb in ans]
    return bool(ok and not leaks), leaks


def run_resident(client: KVLinkDaemonClient, init_files: List[Dict[str, str]], mut_files: List[Dict[str, str]], queries: List[Dict[str, Any]]) -> Dict[str, Any]:
    print("\n=== ARM C3: C3_resident_patch_124k_law6 ===", flush=True)
    log_p = LOG_DIR / "stage6_C3_resident_124k_traces.jsonl"
    if log_p.exists():
        log_p.unlink()
    t0 = time.monotonic()
    slots = [{"id": "__repo_map__", "text": build_repo_map(init_files)}] + init_files
    ores = client.resident_open(system_text=SYSTEM_BASE, files=slots, slack_tokens=256)
    print(f"  [C3 open] repo_tokens={ores['repo_tokens']} open_ms={ores['open_ms']:.1f}ms hash={ores['resident_hash']}", flush=True)

    mut_map = {f["id"]: f["text"] for f in mut_files}
    pres = client.resident_patch([
        {"id": "__repo_map__", "text": build_repo_map(mut_files)},
        {"id": "hq/export_orithra_fold.py", "text": mut_map["hq/export_orithra_fold.py"]},
        {"id": "kvlink/systems.py", "text": mut_map["kvlink/systems.py"]},
    ])
    h_before = pres["resident_hash"]
    h_after = h_before
    print(f"  [C3 patch] patch_ms={pres['patch_ms']:.1f}ms hash={h_before}", flush=True)

    rows = []
    for i, q in enumerate(queries):
        res = client.resident_step(
            binder_text=TAIL_ANCHOR,
            prompt_text=fmt_turn(q["prompt"]),
            lora_path=q["lora"],
            max_new=HARD_MIN_MAX_NEW,
            temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0, seed=600 + i, capture_raw_output=True,
        )
        if q["lora"]:
            h_after = res["resident_hash"]
        ok, leaks = grade(q, res["final_ans"])
        with log_p.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"arm": "C3", "q": q["id"], "ok": ok, "leaks": leaks, "res": res}) + "\n")
        rows.append({
            "id": q["id"], "passed": ok, "leaks": leaks, "query_pf_ms": res["ttft_ms"],
            "gen_tokens": res["gen_tokens"], "closed_think": res["closed_think"], "cutoff": res["cutoff"],
            "final_ans": res["final_ans"],
        })
        print(f"  [C3 {q['id']:22s}] pass={str(ok):5s} ttft={res['ttft_ms']:6.1f}ms gen={res['gen_tokens']:4d} ans={res['final_ans'][:80]!r}", flush=True)
    return summarize("C3_resident_patch_124k_law6", ores["open_ms"], pres["patch_ms"], time.monotonic() - t0, rows, {
        "repo_tokens": ores["repo_tokens"], "gate1_hash_bit_exact": h_before == h_after,
        "hash_before_lora": h_before, "hash_after_lora": h_after,
    })


def run_modular(client: KVLinkDaemonClient, init_files: List[Dict[str, str]], mut_files: List[Dict[str, str]], queries: List[Dict[str, Any]]) -> Dict[str, Any]:
    print("\n=== ARM C1: C1_modular_kvb_124k_syncfix ===", flush=True)
    log_p = LOG_DIR / "stage6_C1_modular_124k_traces.jsonl"
    if log_p.exists():
        log_p.unlink()
    t0 = time.monotonic()
    primer = SYSTEM_BASE + "\n" + NEUTRAL_WARM_FLOOR_PAD + "\n" + build_repo_map(mut_files)
    p_res = client.set_primer(primer, keep_b0=True)
    w_before = p_res["writer_hash"]
    w_after = w_before

    tl0 = time.monotonic()
    for f in init_files:
        client.compile_brick(f["id"], f["text"])
    load_ms = (time.monotonic() - tl0) * 1000.0 + p_res["primer_ms"]

    mut_map = {f["id"]: f["text"] for f in mut_files}
    tm0 = time.monotonic()
    for mid in ("hq/export_orithra_fold.py", "kvlink/systems.py"):
        client.compile_brick(mid, mut_map[mid])
    mut_ms = (time.monotonic() - tm0) * 1000.0

    bids = [f["id"] for f in mut_files]
    binder = (
        "\n[KVLINK BACK JOIN-TABLE BINDER]\n"
        f"MOUNTED_FILES: {', '.join(bids)}\n"
        "RECENTLY_UPDATED: hq/export_orithra_fold.py, kvlink/systems.py\n"
        + TAIL_ANCHOR
    )
    rows = []
    for i, q in enumerate(queries):
        res = client.link_and_step(
            brick_ids=bids, binder_text=binder, prompt_text=fmt_turn(q["prompt"]),
            include_b0=True, use_seq_cp_pool=True, lora_path=q["lora"],
            max_new=HARD_MIN_MAX_NEW, temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0,
            seed=600 + i, capture_raw_output=True,
        )
        if q["lora"]:
            w_after = res["writer_hash"]
        ok, leaks = grade(q, res["final_ans"])
        with log_p.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"arm": "C1", "q": q["id"], "ok": ok, "leaks": leaks, "res": res}) + "\n")
        rows.append({
            "id": q["id"], "passed": ok, "leaks": leaks, "query_pf_ms": res["e2e_prefill_ms"],
            "asm_ms": res["asm_ms"], "seq_cp_hit": res["seq_cp_hit"], "ttft_ms": res["ttft_ms"],
            "gen_tokens": res["gen_tokens"], "closed_think": res["closed_think"], "cutoff": res["cutoff"],
            "final_ans": res["final_ans"],
        })
        print(f"  [C1 {q['id']:22s}] pass={str(ok):5s} hit={res['seq_cp_hit']} asm={res['asm_ms']:5.1f}ms ttft={res['ttft_ms']:6.1f}ms gen={res['gen_tokens']:4d} ans={res['final_ans'][:70]!r}", flush=True)
    return summarize("C1_modular_kvb_124k_syncfix", load_ms, mut_ms, time.monotonic() - t0, rows, {
        "repo_tokens": rows[0]["query_pf_ms"] and res["linked_tokens"],
        "gate1_hash_bit_exact": w_before == w_after,
        "hash_before_lora": w_before, "hash_after_lora": w_after,
    })


def run_native(client: KVLinkDaemonClient, mut_files: List[Dict[str, str]], queries: List[Dict[str, Any]]) -> Dict[str, Any]:
    print("\n=== ARM C0: C0_native_124k ===", flush=True)
    log_p = LOG_DIR / "stage6_C0_native_124k_traces.jsonl"
    if log_p.exists():
        log_p.unlink()
    full_repo = SYSTEM_BASE + build_repo_map(mut_files) + "".join(f["text"] for f in mut_files) + TAIL_ANCHOR
    t0 = time.monotonic()
    rows = []
    prompt_toks = 0
    for i, q in enumerate(queries):
        res = client.native_step(
            full_text=full_repo + fmt_turn(q["prompt"]),
            lora_path=q["lora"],
            max_new=HARD_MIN_MAX_NEW, temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0,
            seed=600 + i, capture_raw_output=True,
        )
        prompt_toks = res["prompt_tokens"]
        ok, leaks = grade(q, res["final_ans"])
        with log_p.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"arm": "C0", "q": q["id"], "ok": ok, "leaks": leaks, "res": res}) + "\n")
        rows.append({
            "id": q["id"], "passed": ok, "leaks": leaks, "query_pf_ms": res["prefill_ms"],
            "gen_tokens": res["gen_tokens"], "closed_think": res["closed_think"], "cutoff": res["cutoff"],
            "final_ans": res["final_ans"],
        })
        print(f"  [C0 {q['id']:22s}] pass={str(ok):5s} pf={res['prefill_ms']:7.1f}ms gen={res['gen_tokens']:4d} ans={res['final_ans'][:75]!r}", flush=True)
    return summarize("C0_native_124k", 0.0, 0.0, time.monotonic() - t0, rows, {"repo_tokens": prompt_toks})


def main() -> None:
    init_files, mut_files = load_corpus()
    queries = build_queries()
    client = KVLinkDaemonClient(n_ctx=196608, writer_ctx=49152, n_batch=2048, gpu_id=1)
    try:
        client.preload_lora(LORA_SKEPTIC)
        c3 = run_resident(client, init_files, mut_files, queries)
        c1 = run_modular(client, init_files, mut_files, queries)
        c0 = run_native(client, mut_files, queries)
    finally:
        client.close()

    report = {
        "benchmark": "stage6_124k_crown_showdown",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hard_min_max_new": HARD_MIN_MAX_NEW,
        "n_ctx": 196608,
        "arms": [c0, c1, c3],
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n================ STAGE 6 124K CROWN SHOWDOWN ================", flush=True)
    for a in report["arms"]:
        print(
            f"{a['arm']:28s} | pass={a['passed']:4s} leaks={a['stale_leaks']} | "
            f"open={a['initial_load_ms']:7.1f}ms mut={a['mutation_ms']:6.1f}ms q_pf={a['total_query_pf_ms']:8.1f}ms "
            f"wall={a['total_wall_s']:5.1f}s | MeanGen={a['mean_gen']:6.1f} MaxGen={a['max_gen']:5d} Cut={a['cutoffs']}",
            flush=True,
        )
    print(f"Saved: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build a real contrastive DPO dataset (`kvlink_glue_dpo_v1.jsonl`) from KVLink's 440+ raw <think> traces!

Mines genuine paired (chosen = concise, accurate KVLink trace | rejected = doubt-spinning,
looping, or wrong trace on the EXACT SAME question/task) across:
  1. RepoQA 40Q (`stage9_external_repoqa_traces.jsonl`, `stage13a_h3_kpool4_ab_traces.jsonl`, `stage14_repoqa40_modular_v04_traces.jsonl`)
  2. LongBench v2 Code 12Q (`stage11_lbv2_12q_traces.jsonl`)
  3. SWE-bench Verified 12 (`stage10_swebench12_resident_traces.jsonl`, `stage13b_swebench12_resident_richbinder_traces.jsonl`, `stage15b_swebench12_v041_opentab_traces.jsonl`)

Writes heavy JSONL training data to `/mnt/weights/ai/kvlink/datasets/kvlink_glue_dpo_v1.jsonl`
(keeping `/mnt/work` code/docs-only!) and a lightweight manifest receipt to `experiments/results/kvlink_glue_dpo_v1_manifest.json`.
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = Path("/mnt/weights/ai/kvlink/logs")
OUT_DATA = Path("/mnt/weights/ai/kvlink/datasets/kvlink_glue_dpo_v1.jsonl")
OUT_MANIFEST = ROOT / "experiments/results/kvlink_glue_dpo_v1_manifest.json"

PACK_REPOQA = Path("/mnt/weights/ai/datasets/kv_code_bench/prepared/repoqa_4repos_40q.json")
PACK_SWEBENCH = Path("/mnt/weights/ai/datasets/kv_code_bench/prepared/swebench_verified_exec.json")
PACK_LBV2 = Path("/mnt/weights/ai/datasets/kv_code_bench/prepared/longbench_v2_code_12q.json")


def clip_raw(raw: str, max_chars: int = 10000) -> str:
    raw = (raw or "").strip()
    if len(raw) <= max_chars:
        return raw
    # Keep head of <think> + tail including </think> and final answer cleanly
    head = raw[: max_chars // 2]
    tail = raw[-(max_chars // 2) :]
    return head + "\n...[truncated middle thinking]...\n" + tail


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except Exception:
            pass
    return out


def main() -> None:
    # Load prompt lookup maps (compact prompt summary + question — keeps DPO sequences <= 4k tokens!)
    repoqa_q: Dict[str, Dict[str, Any]] = {}
    for t in json.loads(PACK_REPOQA.read_text(encoding="utf-8")):
        for q in t["questions"]:
            repoqa_q[q["qid"]] = {
                "repo": t["task_id"],
                "prompt": q["prompt"],
                "binder": t.get("binder", "")[:1500],
            }

    swe_q: Dict[str, Dict[str, Any]] = {}
    for t in json.loads(PACK_SWEBENCH.read_text(encoding="utf-8")):
        swe_q[t["task_id"]] = {
            "repo": t["repo"],
            "prompt": t["questions"][0]["prompt"][:2500],
            "binder": t.get("rich_binder", t.get("binder", ""))[:1800],
        }

    lbv2_q: Dict[str, Dict[str, Any]] = {}
    for t in json.loads(PACK_LBV2.read_text(encoding="utf-8")):
        lbv2_q[t["task_id"]] = {
            "repo": t["task_id"],
            "prompt": t["questions"][0]["prompt"][:2500],
            "binder": t.get("binder", "")[:1500],
        }

    pairs: List[Dict[str, Any]] = []

    # 1. RepoQA paired episodes (across Stage 9 E1/E2, 13A, 14)
    by_qid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for fn in (
        "stage9_E1_modular_syncfix_repoqa40q_traces.jsonl",
        "stage9_E2_resident_repoqa40q_traces.jsonl",
        "stage13a_h3_kpool4_ab_traces.jsonl",
        "stage14_repoqa40_modular_v04_traces.jsonl",
    ):
        for row in load_jsonl(LOG_DIR / fn):
            qid = row.get("qid")
            res = row.get("res", row)
            raw = res.get("raw_text", "")
            gr = row.get("grade", row)
            if not qid or not raw or "</think>" not in raw:
                continue
            by_qid[qid].append({
                "source": fn,
                "arm": row.get("arm", fn),
                "strict_ok": bool(gr.get("strict_ok", gr.get("strict", False))),
                "func_ok": bool(gr.get("func_ok", gr.get("correct", False))),
                "gen_tokens": int(res.get("gen_tokens", 0)),
                "raw": raw,
            })

    for qid, eps in sorted(by_qid.items()):
        if qid not in repoqa_q:
            continue
        good = sorted([e for e in eps if e["strict_ok"] and e["gen_tokens"] <= 2000], key=lambda x: x["gen_tokens"])
        bad = sorted(
            [e for e in eps if (not e["strict_ok"]) or (e["gen_tokens"] >= max(1500, int(1.8 * (good[0]["gen_tokens"] if good else 1000))))],
            key=lambda x: (int(x["strict_ok"]), -x["gen_tokens"]),
        )
        if good and bad:
            ch, rj = good[0], bad[0]
            if ch["raw"] != rj["raw"]:
                meta = repoqa_q[qid]
                prompt_txt = (
                    "You are operating on the KVLink Split-Plane Workspace Engine. "
                    "Trust the mounted repository & Live Linkage Join-Table below, verify concisely, and avoid repetitive doubt-spinning.\n"
                    f"{meta['binder']}\n\nUSER QUESTION:\n{meta['prompt']}"
                )
                pairs.append({
                    "id": f"repoqa::{qid}",
                    "suite": "repoqa",
                    "chosen_gen": ch["gen_tokens"],
                    "rejected_gen": rj["gen_tokens"],
                    "rejected_wrong": not rj["strict_ok"],
                    "prompt": prompt_txt,
                    "chosen": "<think>\n" + clip_raw(ch["raw"], 7000),
                    "rejected": "<think>\n" + clip_raw(rj["raw"], 7000),
                })

    # 2. SWE-bench Verified paired episodes (across Stage 10, 13B, 15B)
    swe_by_tid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    swe_graded_10 = {t["task_id"]: t["passed_strict"] for t in json.loads((ROOT / "experiments/results/stage10_swebench12_resident_pytest_graded.json").read_text())["tasks"]}
    swe_graded_13b = {t["task_id"]: t["passed_strict"] for t in json.loads((ROOT / "experiments/results/stage13b_swebench12_resident_richbinder_pytest_graded.json").read_text())["tasks"]}
    swe_graded_15b = {t["task_id"]: t["passed"] for t in json.loads((ROOT / "experiments/results/stage15b_swebench12_v041_opentab_graded.json").read_text())["tasks"]}

    for fn, gmap in [
        ("stage10_swebench12_resident_traces.jsonl", swe_graded_10),
        ("stage13b_swebench12_resident_richbinder_traces.jsonl", swe_graded_13b),
        ("stage15b_swebench12_v041_opentab_traces.jsonl", swe_graded_15b),
    ]:
        for row in load_jsonl(LOG_DIR / fn):
            tid = row.get("task_id")
            res = row.get("res", {})
            raw = res.get("raw_text", "")
            if not tid or not raw or "</think>" not in raw:
                continue
            swe_by_tid[tid].append({
                "source": fn,
                "passed": bool(gmap.get(tid, False)),
                "gen_tokens": int(res.get("gen_tokens", 0)),
                "raw": raw,
            })

    for tid, eps in sorted(swe_by_tid.items()):
        if tid not in swe_q:
            continue
        good = sorted([e for e in eps if e["passed"]], key=lambda x: x["gen_tokens"])
        bad = sorted(
            [e for e in eps if (not e["passed"]) or (good and e["gen_tokens"] >= int(1.5 * good[0]["gen_tokens"]) and e["gen_tokens"] >= 8000)],
            key=lambda x: (int(x["passed"]), -x["gen_tokens"]),
        )
        if good and bad:
            ch, rj = good[0], bad[0]
            if ch["raw"] != rj["raw"]:
                meta = swe_q[tid]
                prompt_txt = (
                    "You are operating on KVLink L1 Checkpointed Resident Memory. "
                    "Use the Live Linkage Join-Table below to localize the bug concisely and emit exact verbatim SEARCH/REPLACE blocks.\n"
                    f"{meta['binder']}\n\nISSUE:\n{meta['prompt']}"
                )
                pairs.append({
                    "id": f"swebench::{tid}",
                    "suite": "swebench",
                    "chosen_gen": ch["gen_tokens"],
                    "rejected_gen": rj["gen_tokens"],
                    "rejected_wrong": not rj["passed"],
                    "prompt": prompt_txt,
                    "chosen": "<think>\n" + clip_raw(ch["raw"], 9000),
                    "rejected": "<think>\n" + clip_raw(rj["raw"], 9000),
                })

    # 3. LongBench v2 Code paired episodes (Stage 11: L2_resident vs L0_native where one was shorter/correct)
    lb_by_tid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in load_jsonl(LOG_DIR / "stage11_lbv2_12q_traces.jsonl"):
        tid = row.get("task_id")
        res = row.get("res", {})
        raw = res.get("raw_text", "")
        if not tid or not raw or "</think>" not in raw:
            continue
        lb_by_tid[tid].append({
            "arm": row.get("arm"),
            "ok": bool(row.get("ok")),
            "gen_tokens": int(res.get("gen_tokens", 0)),
            "raw": raw,
        })
    for tid, eps in sorted(lb_by_tid.items()):
        if tid not in lbv2_q:
            continue
        good = sorted([e for e in eps if e["ok"]], key=lambda x: x["gen_tokens"])
        bad = sorted([e for e in eps if (not e["ok"]) or (good and e["gen_tokens"] >= int(1.4 * good[0]["gen_tokens"]))], key=lambda x: (int(x["ok"]), -x["gen_tokens"]))
        if good and bad and good[0]["raw"] != bad[0]["raw"]:
            ch, rj = good[0], bad[0]
            meta = lbv2_q[tid]
            prompt_txt = (
                "You are operating on KVLink L1 Checkpointed Resident Memory. "
                "Verify claims concisely against the mounted code and end with `FINAL_CHOICE: <A|B|C|D>`.\n"
                f"{meta['binder']}\n\nQUESTION:\n{meta['prompt']}"
            )
            pairs.append({
                "id": f"lbv2::{tid}",
                "suite": "lbv2",
                "chosen_gen": ch["gen_tokens"],
                "rejected_gen": rj["gen_tokens"],
                "rejected_wrong": not rj["ok"],
                "prompt": prompt_txt,
                "chosen": "<think>\n" + clip_raw(ch["raw"], 8000),
                "rejected": "<think>\n" + clip_raw(rj["raw"], 8000),
            })

    OUT_DATA.parent.mkdir(parents=True, exist_ok=True)
    with OUT_DATA.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    # Zero-leakage OOD split (excludes SWE-bench completely so SWE-bench 12/12 eval is 100% held-out!)
    ood_path = OUT_DATA.with_name("kvlink_glue_dpo_v1_no_swebench.jsonl")
    ood_pairs = [p for p in pairs if p["suite"] != "swebench"]
    with ood_path.open("w", encoding="utf-8") as f:
        for p in ood_pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    by_suite = defaultdict(int)
    for p in pairs:
        by_suite[p["suite"]] += 1
    manifest = {
        "dataset_path": str(OUT_DATA),
        "ood_no_swebench_path": str(ood_path),
        "ood_no_swebench_pairs": len(ood_pairs),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "total_pairs": len(pairs),
        "by_suite": dict(by_suite),
        "mean_chosen_gen": round(sum(p["chosen_gen"] for p in pairs) / max(1, len(pairs)), 1),
        "mean_rejected_gen": round(sum(p["rejected_gen"] for p in pairs) / max(1, len(pairs)), 1),
        "pairs_meta": [
            {"id": p["id"], "suite": p["suite"], "chosen_gen": p["chosen_gen"], "rejected_gen": p["rejected_gen"], "rejected_wrong": p["rejected_wrong"]}
            for p in pairs
        ],
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"KVLINK_GLUE_DPO_BUILT: total={len(pairs)} (ood_no_swebench={len(ood_pairs)}) by_suite={dict(by_suite)} "
        f"mean_chosen_gen={manifest['mean_chosen_gen']} vs mean_rejected_gen={manifest['mean_rejected_gen']}"
    )


if __name__ == "__main__":
    main()

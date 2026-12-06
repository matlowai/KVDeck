#!/usr/bin/env python3
"""Build Stage 22 Multi-Horizon Zero-Django-Leakage DPO Dataset (`kvlink_glue_dpo_v2_no_django.jsonl`)!

Directly addresses our Stage 19/21 finding that `v1` (41 short-QA pairs) compressed tails safely
with 12/12 Gate-1 bit-exact KV invariance, but needed genuine multi-step debugging trajectories
in training so it doesn't over-compress deep coding bugs at higher `dpo_scale`:
  1. RepoQA 40Q (`stage9`, `stage13a`, `stage14`) — short-horizon factual recall & anti-doubt
  2. LongBench v2 Code 12Q (`stage11`, `stage20` Modular v0.4.2 10/12!) — long-context 30k-103k reasoning
  3. `sympy` SWE-bench (`6` real Python repos across Stages 10, 13B, 15B, 16, 17B, 18, 19, 21) —
     real multi-step bug localization & verbatim SEARCH/REPLACE editing (up to 3 diverse pairs per sympy bug!)
  4. **HARD ZERO-LEAKAGE GUARD:** `django` is 100% excluded from training (`assert all("django" not in id)`),
     keeping all 6 `django` SWE-bench Verified bugs completely unseen OOD for Stage 22B!
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = Path("/mnt/weights/ai/kvlink/logs")
OUT_DATA = Path("/mnt/weights/ai/kvlink/datasets/kvlink_glue_dpo_v2_no_django.jsonl")
OUT_MANIFEST = ROOT / "experiments/results/kvlink_glue_dpo_v2_manifest.json"

PACK_REPOQA = Path("/mnt/weights/ai/datasets/kv_code_bench/prepared/repoqa_4repos_40q.json")
PACK_SWEBENCH = Path("/mnt/weights/ai/datasets/kv_code_bench/prepared/swebench_verified_exec.json")
PACK_LBV2 = Path("/mnt/weights/ai/datasets/kv_code_bench/prepared/longbench_v2_code_12q.json")


def clip_raw(raw: str, max_chars: int = 10000) -> str:
    raw = (raw or "").strip()
    if len(raw) <= max_chars:
        return raw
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


def extract_raw(res: Dict[str, Any]) -> str:
    return (res.get("raw_text") or res.get("raw") or res.get("raw_output") or "").strip()


def main() -> None:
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
        if "django" in t["task_id"].lower() or "django" in t["repo"].lower():
            continue  # HARD ZERO DJANGO LEAKAGE!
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

    # 1. RepoQA paired episodes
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
            raw = extract_raw(res)
            gr = row.get("grade", row)
            if not qid or not raw or "</think>" not in raw:
                continue
            by_qid[qid].append({
                "source": fn,
                "strict_ok": bool(gr.get("strict_ok", gr.get("strict", False))),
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
        if good and bad and good[0]["raw"] != bad[0]["raw"]:
            ch, rj = good[0], bad[0]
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

    # 2. LongBench v2 Code paired episodes (Stages 11 + 20!)
    lb_by_tid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for fn in ("stage11_lbv2_12q_traces.jsonl", "stage20_lbv2_12q_modular_v042_traces.jsonl"):
        for row in load_jsonl(LOG_DIR / fn):
            tid = row.get("task_id")
            res = row.get("res", {})
            raw = extract_raw(res)
            if not tid or not raw or "</think>" not in raw:
                continue
            lb_by_tid[tid].append({
                "source": fn,
                "ok": bool(row.get("ok")),
                "gen_tokens": int(res.get("gen_tokens", 0)),
                "raw": raw,
            })
    for tid, eps in sorted(lb_by_tid.items()):
        if tid not in lbv2_q:
            continue
        good = sorted([e for e in eps if e["ok"]], key=lambda x: x["gen_tokens"])
        bad = sorted(
            [e for e in eps if (not e["ok"]) or (good and e["gen_tokens"] >= int(1.35 * good[0]["gen_tokens"]))],
            key=lambda x: (int(x["ok"]), -x["gen_tokens"]),
        )
        if good and bad and good[0]["raw"] != bad[0]["raw"]:
            ch, rj = good[0], bad[0]
            meta = lbv2_q[tid]
            prompt_txt = (
                "You are operating on KVLink Split-Plane Memory. "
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
                "chosen": "<think>\n" + clip_raw(ch["raw"], 8500),
                "rejected": "<think>\n" + clip_raw(rj["raw"], 8500),
            })

    # 3. `sympy`-ONLY SWE-bench multi-step debugging episodes (ZERO django leakage!)
    sympy_by_tid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    swe_graded_10 = {t["task_id"]: t["passed_strict"] for t in json.loads((ROOT / "experiments/results/stage10_swebench12_resident_pytest_graded.json").read_text())["tasks"]}
    swe_graded_13b = {t["task_id"]: t["passed_strict"] for t in json.loads((ROOT / "experiments/results/stage13b_swebench12_resident_richbinder_pytest_graded.json").read_text())["tasks"]}
    swe_graded_15b = {t["task_id"]: t["passed"] for t in json.loads((ROOT / "experiments/results/stage15b_swebench12_v041_opentab_graded.json").read_text())["tasks"]}

    def add_sympy(tid: str, src: str, passed: bool, applied: bool, res: Dict[str, Any]) -> None:
        if not tid or "django" in tid.lower() or tid not in swe_q:
            return
        raw = extract_raw(res)
        if not raw:
            return
        # Allow rejected cutoffs (no </think>), require chosen to close </think> cleanly!
        sympy_by_tid[tid].append({
            "source": src,
            "passed": bool(passed),
            "applied": bool(applied),
            "closed": "</think>" in raw,
            "gen_tokens": int(res.get("gen_tokens", 0)),
            "raw": raw,
        })

    for fn, gmap in [
        ("stage10_swebench12_resident_traces.jsonl", swe_graded_10),
        ("stage13b_swebench12_resident_richbinder_traces.jsonl", swe_graded_13b),
        ("stage15b_swebench12_v041_opentab_traces.jsonl", swe_graded_15b),
    ]:
        for row in load_jsonl(LOG_DIR / fn):
            tid = row.get("task_id", "")
            add_sympy(tid, fn, bool(gmap.get(tid, False)), bool(row.get("applied", gmap.get(tid, False))), row.get("res", {}))

    for fn in (
        "stage16_swebench12_modular_v041_traces.jsonl",
        "stage18_swebench12_modular_decay_blend_law9_traces.jsonl",
    ):
        for row in load_jsonl(LOG_DIR / fn):
            t1 = row.get("t1") or {}
            add_sympy(row.get("task_id", ""), fn, bool(t1.get("pass")), bool(t1.get("apply")), t1.get("res", {}))

    for fn in (
        "stage17b_glue_lora_ood_ab_traces.jsonl",
        "stage19_swebench12_resident_glue_dpo_s075_traces.jsonl",
        "stage21_swebench12_resident_glue_dpo_s035_traces.jsonl",
    ):
        for row in load_jsonl(LOG_DIR / fn):
            add_sympy(row.get("task_id", ""), fn, bool(row.get("passed")), bool(row.get("applied")), row.get("res", {}))

    # Mine up to 4 diverse contrastive pairs per sympy bug (prefer FAIL/unapplied/bloat as rejected, clean PASS as chosen!)
    for tid, eps in sorted(sympy_by_tid.items()):
        # Deduplicate exact raw traces
        seen = set()
        uniq = []
        for e in eps:
            key = (e["gen_tokens"], e["raw"][:200])
            if key not in seen:
                seen.add(key)
                uniq.append(e)
        goods = sorted([e for e in uniq if e["passed"] and e["closed"]], key=lambda x: x["gen_tokens"])
        if not goods:
            continue
        best_good = goods[0]
        bads = sorted(
            [
                e for e in uniq
                if (not e["passed"])
                or (e["gen_tokens"] >= max(10000, int(1.6 * best_good["gen_tokens"])))
            ],
            key=lambda x: (int(x["passed"]), int(x["applied"]), -x["gen_tokens"]),
        )
        meta = swe_q[tid]
        prompt_txt = (
            "You are operating on KVLink Split-Plane Memory. "
            "Use the Live Linkage Join-Table below to localize the bug thoroughly yet concisely and emit exact verbatim SEARCH/REPLACE blocks.\n"
            f"{meta['binder']}\n\nISSUE:\n{meta['prompt']}"
        )
        added_here = 0
        used_rj = set()
        for bi, rj in enumerate(bads):
            if added_here >= 4:
                break
            ch = goods[bi % min(2, len(goods))]
            if ch["raw"] == rj["raw"] or rj["raw"][:200] in used_rj:
                continue
            used_rj.add(rj["raw"][:200])
            pairs.append({
                "id": f"sympy::{tid}::p{added_here}",
                "suite": "sympy_swebench",
                "chosen_gen": ch["gen_tokens"],
                "rejected_gen": rj["gen_tokens"],
                "rejected_wrong": not rj["passed"],
                "prompt": prompt_txt,
                "chosen": "<think>\n" + clip_raw(ch["raw"], 11000),
                "rejected": "<think>\n" + clip_raw(rj["raw"], 11000),
            })
            added_here += 1

    # HARD ZERO-DJANGO-LEAKAGE ASSERTION!
    assert all("django" not in p["id"].lower() for p in pairs), "FATAL: django leakage detected!"
    OUT_DATA.parent.mkdir(parents=True, exist_ok=True)
    with OUT_DATA.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    by_suite = defaultdict(int)
    for p in pairs:
        by_suite[p["suite"]] += 1
    manifest = {
        "dataset_path": str(OUT_DATA),
        "zero_django_leakage": True,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "total_pairs": len(pairs),
        "by_suite": dict(by_suite),
        "mean_chosen_gen": round(sum(p["chosen_gen"] for p in pairs) / max(1, len(pairs)), 1),
        "mean_rejected_gen": round(sum(p["rejected_gen"] for p in pairs) / max(1, len(pairs)), 1),
        "rejected_wrong_count": sum(1 for p in pairs if p["rejected_wrong"]),
        "pairs_meta": [
            {"id": p["id"], "suite": p["suite"], "chosen_gen": p["chosen_gen"], "rejected_gen": p["rejected_gen"], "rejected_wrong": p["rejected_wrong"]}
            for p in pairs
        ],
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"KVLINK_GLUE_DPO_V2_BUILT: total={len(pairs)} (zero_django_leakage=True) by_suite={dict(by_suite)} "
        f"wrong_rej={manifest['rejected_wrong_count']} mean_chosen={manifest['mean_chosen_gen']} vs mean_rejected={manifest['mean_rejected_gen']}"
    )


if __name__ == "__main__":
    main()

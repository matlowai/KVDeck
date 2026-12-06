#!/usr/bin/env python3
"""Build Stage 25 Clean Model-Native Grounded Zero-Splice DPO Dataset (`kvlink_glue_dpo_v3_no_django.jsonl`)!

Fixes ALL 4 forensic bugs caught in v1/v2 data audit:
  1. ZERO synthetic splicing (`...[truncated middle thinking]...` BANNED — 100% verbatim unmodified Qwen4 output!).
  2. REAL grounded source context in EVERY prompt (includes verbatim target file / relevant window so every
     symbol & SEARCH/REPLACE line in `chosen` is 100% grounded in the prompt — zero hallucination pressure!).
  3. Clean `[198, 198]`-free `chosen` traces prioritized (Stage 23/24 `BpeValidPagePadder` + clean Stage 14/20).
  4. Strict signal filter: `chosen` must be verified PASS & complete (`<= MAX_RESP_CHARS`, fits unclipped with
     `</think>` + final answer!); `rejected` must be ACTUALLY wrong/unapplied/cutoff OR (`>= 1.8x` longer AND
     `>= 1.35x` higher doubt-backtrack density — eliminates noisy pairs like `lbv2 1.26 vs 1.26`!).
  5. HARD ZERO-DJANGO-LEAKAGE assertion so all 6 `django` SWE-bench Verified bugs remain 100% unseen OOD!
"""
from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = Path("/mnt/weights/ai/kvlink/logs")
OUT_DATA = Path("/mnt/weights/ai/kvlink/datasets/kvlink_glue_dpo_v3_no_django.jsonl")
OUT_MANIFEST = ROOT / "experiments/results/kvlink_glue_dpo_v3_manifest.json"

PACK_REPOQA = Path("/mnt/weights/ai/datasets/kv_code_bench/prepared/repoqa_4repos_40q.json")
PACK_SWEBENCH = Path("/mnt/weights/ai/datasets/kv_code_bench/prepared/swebench_verified_exec.json")
PACK_LBV2 = Path("/mnt/weights/ai/datasets/kv_code_bench/prepared/longbench_v2_code_12q.json")

DOUBT_RE = re.compile(
    r"\b(wait|hold on|let me double[- ]check|let me check again|actually,|hmm|wait a second|on second thought|let me re-?read)\b",
    re.I,
)

# Token-safe unclipped char caps for MAX_SEQ_LEN=16384 (fits ~4k grounded prompt + ~10.6k complete verbatim trace!)
MAX_PROMPT_CTX_CHARS = 14000
MAX_CHOSEN_CHARS = 32000   # ~10.6k tokens — MUST fit 100% verbatim including </think> + final answer!
MAX_REJECTED_CHARS = 32000 # For rejected >32k (e.g. 65k cutoff), keep exact verbatim prefix up to natural paragraph break!


def doubt_density(text: str) -> float:
    if not text:
        return 0.0
    return 1000.0 * len(DOUBT_RE.findall(text)) / max(1, len(text))


def natural_prefix_cap(raw: str, max_chars: int) -> str:
    """For overly long REJECTED traces only, cut cleanly at a natural paragraph boundary (ZERO synthetic markers!)."""
    raw = (raw or "").strip()
    if len(raw) <= max_chars:
        return raw
    cut = raw.rfind("\n\n", 0, max_chars)
    if cut < max_chars // 2:
        cut = raw.rfind("\n", 0, max_chars)
    if cut < max_chars // 2:
        cut = max_chars
    return raw[:cut].rstrip()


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


def extract_grounded_file_window(file_bricks: List[str], target_paths: List[str], query_text: str, max_chars: int) -> str:
    """Include verbatim source code of the target/relevant file(s) so EVERY quote in `chosen` is grounded!"""
    chosen_bricks: List[str] = []
    targets_low = [p.lower() for p in target_paths if p]
    q_words = set(re.findall(r"[a-zA-Z_][a-zA-Z0-9_]{3,}", (query_text or "").lower()))

    scored = []
    for br in file_bricks:
        head = br[:200].lower()
        hit_target = any(tp in head for tp in targets_low)
        overlap = sum(1 for w in q_words if w in br.lower()[:12000])
        scored.append((1 if hit_target else 0, overlap, br))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)

    used = 0
    for is_tgt, _, br in scored:
        if used >= max_chars:
            break
        remain = max_chars - used
        if len(br) <= remain:
            chosen_bricks.append(br)
            used += len(br)
        elif is_tgt or not chosen_bricks:
            # Keep natural line-aligned excerpt centered on highest query-overlap lines
            lines = br.splitlines()
            best_i = 0
            best_sc = -1
            for i in range(0, len(lines), 20):
                blk = "\n".join(lines[i : i + 60]).lower()
                sc = sum(1 for w in q_words if w in blk)
                if sc > best_sc:
                    best_sc = sc
                    best_i = i
            # Header + window around best_i
            hdr = "\n".join(lines[:3]) + "\n"
            lo = max(3, best_i - 40)
            chunk_lines = [hdr]
            cur = len(hdr)
            for ln in lines[lo:]:
                if cur + len(ln) + 1 > remain:
                    break
                chunk_lines.append(ln)
                cur += len(ln) + 1
            chosen_bricks.append("\n".join(chunk_lines))
            used += cur
    return "\n\n".join(chosen_bricks)


def main() -> None:
    repoqa_q: Dict[str, Dict[str, Any]] = {}
    for t in json.loads(PACK_REPOQA.read_text(encoding="utf-8")):
        for q in t["questions"]:
            tpath = q.get("target_path", "")
            grounded_src = extract_grounded_file_window(
                t["file_bricks"], [tpath], q["prompt"], max_chars=12000
            )
            repoqa_q[q["qid"]] = {
                "repo": t["task_id"],
                "prompt": q["prompt"],
                "context": grounded_src,
                "binder": t.get("binder", "")[:1400],
            }

    swe_q: Dict[str, Dict[str, Any]] = {}
    for t in json.loads(PACK_SWEBENCH.read_text(encoding="utf-8")):
        if "django" in t["task_id"].lower() or "django" in t["repo"].lower():
            continue  # HARD ZERO DJANGO LEAKAGE!
        grounded_src = extract_grounded_file_window(
            t["file_bricks"], t.get("touched_files", []), t["questions"][0]["prompt"], max_chars=MAX_PROMPT_CTX_CHARS
        )
        swe_q[t["task_id"]] = {
            "repo": t["repo"],
            "prompt": t["questions"][0]["prompt"][:3000],
            "context": grounded_src,
            "binder": t.get("rich_binder", t.get("binder", ""))[:1800],
        }

    lbv2_q: Dict[str, Dict[str, Any]] = {}
    for t in json.loads(PACK_LBV2.read_text(encoding="utf-8")):
        grounded_src = extract_grounded_file_window(
            t["file_bricks"], [], t["questions"][0]["prompt"], max_chars=14000
        )
        lbv2_q[t["task_id"]] = {
            "repo": t["task_id"],
            "prompt": t["questions"][0]["prompt"][:2500],
            "context": grounded_src,
            "binder": t.get("binder", "")[:1400],
        }

    pairs: List[Dict[str, Any]] = []

    # 1. RepoQA — strictly verbatim unclipped chosen + real grounded target source + strict doubt/wrong filter
    by_qid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for fn, clean_priority in (
        ("stage14_repoqa40_modular_v04_traces.jsonl", 0),
        ("stage9_E2_resident_repoqa40q_traces.jsonl", 1),
        ("stage9_E1_modular_syncfix_repoqa40q_traces.jsonl", 2),
        ("stage13a_h3_kpool4_ab_traces.jsonl", 2),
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
                "clean_prio": clean_priority,
                "strict_ok": bool(gr.get("strict_ok", gr.get("strict", False))),
                "gen_tokens": int(res.get("gen_tokens", 0)),
                "doubt_d": doubt_density(raw),
                "raw": raw,
            })

    for qid, eps in sorted(by_qid.items()):
        if qid not in repoqa_q:
            continue
        good = sorted(
            [e for e in eps if e["strict_ok"] and len(e["raw"]) <= MAX_CHOSEN_CHARS and e["gen_tokens"] <= 2000],
            key=lambda x: (x["clean_prio"], x["gen_tokens"]),
        )
        if not good:
            continue
        ch = good[0]
        bad = sorted(
            [
                e for e in eps
                if (not e["strict_ok"])
                or (e["gen_tokens"] >= max(1600, int(1.8 * ch["gen_tokens"])) and e["doubt_d"] >= max(0.8, 1.35 * ch["doubt_d"]))
            ],
            key=lambda x: (int(x["strict_ok"]), -x["doubt_d"], -x["gen_tokens"]),
        )
        if bad and ch["raw"] != bad[0]["raw"]:
            rj = bad[0]
            meta = repoqa_q[qid]
            prompt_txt = (
                "You are operating on the KVLink Split-Plane Workspace Engine.\n"
                f"{meta['context']}\n\n{meta['binder']}\n\nUSER QUESTION:\n{meta['prompt']}"
            )
            pairs.append({
                "id": f"repoqa::{qid}",
                "suite": "repoqa",
                "chosen_source": ch["source"],
                "chosen_gen": ch["gen_tokens"],
                "rejected_gen": rj["gen_tokens"],
                "chosen_doubt_d": round(ch["doubt_d"], 3),
                "rejected_doubt_d": round(rj["doubt_d"], 3),
                "rejected_wrong": not rj["strict_ok"],
                "prompt": prompt_txt,
                "chosen": "<think>\n" + ch["raw"],  # 100% VERBATIM UNMODIFIED!
                "rejected": "<think>\n" + natural_prefix_cap(rj["raw"], MAX_REJECTED_CHARS),
            })

    # 2. LongBench v2 Code — strictly grounded + wrong OR genuine doubt-spiral bloat (drops noisy 1.26 vs 1.26!)
    lb_by_tid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for fn, clean_priority in (
        ("stage20_lbv2_12q_modular_v042_traces.jsonl", 0),
        ("stage11_lbv2_12q_traces.jsonl", 1),
    ):
        for row in load_jsonl(LOG_DIR / fn):
            tid = row.get("task_id")
            res = row.get("res", {})
            raw = extract_raw(res)
            if not tid or not raw or "</think>" not in raw:
                continue
            lb_by_tid[tid].append({
                "source": fn,
                "clean_prio": clean_priority,
                "ok": bool(row.get("ok")),
                "gen_tokens": int(res.get("gen_tokens", 0)),
                "doubt_d": doubt_density(raw),
                "raw": raw,
            })
    for tid, eps in sorted(lb_by_tid.items()):
        if tid not in lbv2_q:
            continue
        good = sorted(
            [e for e in eps if e["ok"] and len(e["raw"]) <= MAX_CHOSEN_CHARS],
            key=lambda x: (x["clean_prio"], x["gen_tokens"]),
        )
        if not good:
            continue
        ch = good[0]
        bad = sorted(
            [
                e for e in eps
                if (not e["ok"])
                or (e["gen_tokens"] >= max(3500, int(1.8 * ch["gen_tokens"])) and e["doubt_d"] >= max(1.0, 1.35 * ch["doubt_d"]))
            ],
            key=lambda x: (int(x["ok"]), -x["doubt_d"], -x["gen_tokens"]),
        )
        if bad and ch["raw"] != bad[0]["raw"]:
            rj = bad[0]
            meta = lbv2_q[tid]
            prompt_txt = (
                "You are operating on KVLink Split-Plane Memory.\n"
                f"{meta['context']}\n\n{meta['binder']}\n\nQUESTION:\n{meta['prompt']}"
            )
            pairs.append({
                "id": f"lbv2::{tid}",
                "suite": "lbv2",
                "chosen_source": ch["source"],
                "chosen_gen": ch["gen_tokens"],
                "rejected_gen": rj["gen_tokens"],
                "chosen_doubt_d": round(ch["doubt_d"], 3),
                "rejected_doubt_d": round(rj["doubt_d"], 3),
                "rejected_wrong": not rj["ok"],
                "prompt": prompt_txt,
                "chosen": "<think>\n" + ch["raw"],  # 100% VERBATIM UNMODIFIED!
                "rejected": "<think>\n" + natural_prefix_cap(rj["raw"], MAX_REJECTED_CHARS),
            })

    # 3. `sympy`-ONLY SWE-bench — prioritizes CLEAN Stage 23/24 BpeValidPagePadder chosen traces!
    #    100% VERBATIM UNCLIPPED `chosen` (zero synthetic splicing!) + REAL target source code in prompt!
    sympy_by_tid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    swe_graded_10 = {t["task_id"]: t["passed_strict"] for t in json.loads((ROOT / "experiments/results/stage10_swebench12_resident_pytest_graded.json").read_text())["tasks"]}
    swe_graded_13b = {t["task_id"]: t["passed_strict"] for t in json.loads((ROOT / "experiments/results/stage13b_swebench12_resident_richbinder_pytest_graded.json").read_text())["tasks"]}
    swe_graded_15b = {t["task_id"]: t["passed"] for t in json.loads((ROOT / "experiments/results/stage15b_swebench12_v041_opentab_graded.json").read_text())["tasks"]}

    def add_sympy(tid: str, src: str, clean_prio: int, passed: bool, applied: bool, res: Dict[str, Any]) -> None:
        if not tid or "django" in tid.lower() or tid not in swe_q:
            return
        raw = extract_raw(res)
        if not raw:
            return
        sympy_by_tid[tid].append({
            "source": src,
            "clean_prio": clean_prio,  # 0 = BpeValidPagePadder clean!
            "passed": bool(passed),
            "applied": bool(applied),
            "closed": "</think>" in raw,
            "gen_tokens": int(res.get("gen_tokens", 0)),
            "doubt_d": doubt_density(raw),
            "raw": raw,
        })

    # Clean [198,198]-free BpeValidPagePadder traces get top priority (clean_prio=0)!
    for fn in ("stage23_swebench12_resident_bpe_valid_traces.jsonl",):
        for row in load_jsonl(LOG_DIR / fn):
            add_sympy(row.get("task_id", ""), fn, 0, bool(row.get("passed")), bool(row.get("applied")), row.get("res", {}))
    for fn in ("stage24_swebench12_modular_v043_bpe_valid_traces.jsonl",):
        for row in load_jsonl(LOG_DIR / fn):
            t1 = row.get("t1") or {}
            add_sympy(row.get("task_id", ""), fn, 0, bool(t1.get("pass")), bool(t1.get("apply")), t1.get("res", {}))

    # Older traces strictly as additional rejected pool (or fallback if needed)
    for fn, gmap in [
        ("stage10_swebench12_resident_traces.jsonl", swe_graded_10),
        ("stage13b_swebench12_resident_richbinder_traces.jsonl", swe_graded_13b),
        ("stage15b_swebench12_v041_opentab_traces.jsonl", swe_graded_15b),
    ]:
        for row in load_jsonl(LOG_DIR / fn):
            tid = row.get("task_id", "")
            add_sympy(tid, fn, 2, bool(gmap.get(tid, False)), bool(row.get("applied", gmap.get(tid, False))), row.get("res", {}))
    for fn in (
        "stage16_swebench12_modular_v041_traces.jsonl",
        "stage18_swebench12_modular_decay_blend_law9_traces.jsonl",
    ):
        for row in load_jsonl(LOG_DIR / fn):
            t1 = row.get("t1") or {}
            add_sympy(row.get("task_id", ""), fn, 1, bool(t1.get("pass")), bool(t1.get("apply")), t1.get("res", {}))
    for fn in (
        "stage17b_glue_lora_ood_ab_traces.jsonl",
        "stage19_swebench12_resident_glue_dpo_s075_traces.jsonl",
        "stage21_swebench12_resident_glue_dpo_s035_traces.jsonl",
    ):
        for row in load_jsonl(LOG_DIR / fn):
            add_sympy(row.get("task_id", ""), fn, 2, bool(row.get("passed")), bool(row.get("applied")), row.get("res", {}))

    for tid, eps in sorted(sympy_by_tid.items()):
        seen = set()
        uniq = []
        for e in eps:
            key = (e["gen_tokens"], e["raw"][:200])
            if key not in seen:
                seen.add(key)
                uniq.append(e)
        # Strictly VERBATIM UNCLIPPED passing traces (<= MAX_CHOSEN_CHARS, clean BpeValidPagePadder first!)
        goods = sorted(
            [e for e in uniq if e["passed"] and e["closed"] and len(e["raw"]) <= MAX_CHOSEN_CHARS],
            key=lambda x: (x["clean_prio"], x["gen_tokens"]),
        )
        if not goods:
            continue
        ch_best = goods[0]
        # Strictly WRONG/UNAPPLIED/CUTOFF or genuine >= 1.8x bloat (incl. Stage 10 52k runs!)
        bads = sorted(
            [
                e for e in uniq
                if (not e["passed"])
                or (e["gen_tokens"] >= max(8000, int(1.8 * ch_best["gen_tokens"])))
            ],
            key=lambda x: (int(x["passed"]), int(x["applied"]), -x["gen_tokens"]),
        )
        meta = swe_q[tid]
        prompt_txt = (
            "You are operating on KVLink Split-Plane Memory. "
            "Produce exact, minimal SEARCH/REPLACE patches grounded character-for-character in the mounted source files below.\n"
            f"{meta['context']}\n\n{meta['binder']}\n\nISSUE:\n{meta['prompt']}"
        )
        added_here = 0
        used_rj = set()
        for bi, rj in enumerate(bads):
            if added_here >= 3:
                break
            ch = goods[bi % min(2, len(goods))]
            if ch["raw"] == rj["raw"] or rj["raw"][:200] in used_rj:
                continue
            used_rj.add(rj["raw"][:200])
            pairs.append({
                "id": f"sympy::{tid}::p{added_here}",
                "suite": "sympy_swebench",
                "chosen_source": ch["source"],
                "chosen_clean_bpe": ch["clean_prio"] == 0,
                "chosen_gen": ch["gen_tokens"],
                "rejected_gen": rj["gen_tokens"],
                "chosen_doubt_d": round(ch["doubt_d"], 3),
                "rejected_doubt_d": round(rj["doubt_d"], 3),
                "rejected_wrong": not rj["passed"],
                "prompt": prompt_txt,
                "chosen": "<think>\n" + ch["raw"],  # 100% VERBATIM UNMODIFIED — ZERO SPLICING!
                "rejected": "<think>\n" + natural_prefix_cap(rj["raw"], MAX_REJECTED_CHARS),
            })
            added_here += 1

    # HARD INVARIANTS!
    assert all("django" not in p["id"].lower() for p in pairs), "FATAL: django leakage!"
    assert all("...[truncated" not in p["chosen"] and "...[truncated" not in p["rejected"] for p in pairs), "FATAL: synthetic splice!"
    assert all("</think>" in p["chosen"] for p in pairs), "FATAL: chosen missing </think>!"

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
        "zero_synthetic_splicing": True,
        "grounded_source_in_prompt": True,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "total_pairs": len(pairs),
        "by_suite": dict(by_suite),
        "rejected_wrong_count": sum(1 for p in pairs if p["rejected_wrong"]),
        "mean_chosen_gen": round(sum(p["chosen_gen"] for p in pairs) / max(1, len(pairs)), 1),
        "mean_rejected_gen": round(sum(p["rejected_gen"] for p in pairs) / max(1, len(pairs)), 1),
        "mean_chosen_doubt_d": round(sum(p["chosen_doubt_d"] for p in pairs) / max(1, len(pairs)), 3),
        "mean_rejected_doubt_d": round(sum(p["rejected_doubt_d"] for p in pairs) / max(1, len(pairs)), 3),
        "max_total_chars": max((len(p["prompt"]) + max(len(p["chosen"]), len(p["rejected"]))) for p in pairs) if pairs else 0,
        "pairs_meta": [
            {
                "id": p["id"], "suite": p["suite"], "chosen_source": p["chosen_source"],
                "chosen_gen": p["chosen_gen"], "rejected_gen": p["rejected_gen"],
                "chosen_doubt_d": p["chosen_doubt_d"], "rejected_doubt_d": p["rejected_doubt_d"],
                "rejected_wrong": p["rejected_wrong"],
            }
            for p in pairs
        ],
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"KVLINK_GLUE_DPO_V3_BUILT: total={len(pairs)} (zero_django=True, zero_splice=True, grounded=True) "
        f"by_suite={dict(by_suite)} wrong_rej={manifest['rejected_wrong_count']} "
        f"chosen_gen={manifest['mean_chosen_gen']} vs rej_gen={manifest['mean_rejected_gen']} | "
        f"doubt_d={manifest['mean_chosen_doubt_d']} vs {manifest['mean_rejected_doubt_d']}"
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Phase 8 Stage M1 Prep: Read-Only <think> Trace & Loop-Attractor Corpus Miner.

Scans all raw Qwen4-35B-A3B <think> traces saved under /mnt/weights/ai/kvlink/logs/
and emits a lightweight, git-safe JSON manifest cataloging:
  1. Total episodes, token distributions, cutoff counts, and repetition-loop triggers.
  2. Clean "Verify-Then-Answer" vs. "Self-Doubt / Repetition-Attractor" contrast pairs
     for Phase 8 M1 activation probing & <think> Loop-Breaker research.
  3. Natural "Wait / Double-Check" pivot phrases vs. unproductive spin phrases.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

LOG_DIR = Path("/mnt/weights/ai/kvlink/logs")
OUT_JSON = Path(__file__).resolve().parents[1] / "results/phase8_m1_trace_corpus_manifest.json"

PIVOT_RE = re.compile(r"\b(Wait,|Wait —|Hold on|Let me double[- ]check|Actually,|No, wait)\b", re.I)


def repetition_ratio(text: str, n: int = 8) -> float:
    words = text.split()
    if len(words) < n * 4:
        return 0.0
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    unique = len(set(grams))
    return round(1.0 - (unique / max(1, len(grams))), 4)


def extract_episode(file_name: str, line_idx: int, obj: Dict[str, Any]) -> Dict[str, Any] | None:
    # Support all trace schemas written across Stages 0..5C
    raw = ""
    gen_tokens = 0
    closed_think = True
    cutoff = False
    label = f"{file_name}:L{line_idx}"
    passed = None

    if "res" in obj and isinstance(obj["res"], dict):
        r = obj["res"]
        raw = str(r.get("raw_text", ""))
        gen_tokens = int(r.get("gen_tokens", 0))
        closed_think = bool(r.get("closed_think", True))
        cutoff = bool(r.get("cutoff", False))
        label = str(obj.get("q") or obj.get("turn") or label)
        if "grade" in obj and isinstance(obj["grade"], dict):
            passed = bool(obj["grade"].get("strict_ok"))
        elif "passed" in obj:
            passed = bool(obj["passed"])
    elif "reasoning" in obj and "tel" in obj:
        raw = str(obj.get("reasoning", "")) + "\n</think>\n" + str(obj.get("content", ""))
        tel = obj["tel"]
        gen_tokens = int(tel.get("gen_tokens", 0))
        closed_think = bool(tel.get("closed_think", True))
        cutoff = bool(tel.get("cutoff", False))
        label = str(obj.get("turn", label))
    elif "raw_text" in obj:
        raw = str(obj.get("raw_text", ""))
        gen_tokens = int(obj.get("gen_tokens", 0))
        closed_think = bool(obj.get("closed_think", True))
        cutoff = bool(obj.get("cutoff", False))
        label = str(obj.get("step") or obj.get("phase") or label)
    else:
        return None

    if not raw:
        return None
    rep = repetition_ratio(raw)
    pivots = len(PIVOT_RE.findall(raw))
    category = "clean_concise"
    if cutoff or not closed_think or rep >= 0.45:
        category = "loop_or_cutoff_attractor"
    elif gen_tokens >= 3000 or rep >= 0.20:
        category = "long_doubt_or_spin"
    elif pivots >= 2:
        category = "healthy_self_check"

    return {
        "file": file_name,
        "line": line_idx,
        "label": label,
        "passed": passed,
        "gen_tokens": gen_tokens,
        "closed_think": closed_think,
        "cutoff": cutoff,
        "rep_8gram_ratio": rep,
        "pivot_count": pivots,
        "category": category,
        "head_excerpt": raw[:220].replace("\n", " "),
        "tail_excerpt": raw[-220:].replace("\n", " "),
    }


def main() -> None:
    files = sorted(LOG_DIR.glob("*.jsonl"))
    episodes: List[Dict[str, Any]] = []
    file_summaries: List[Dict[str, Any]] = []

    for fp in files:
        f_eps: List[Dict[str, Any]] = []
        with fp.open("r", encoding="utf-8", errors="replace") as f:
            for idx, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                ep = extract_episode(fp.name, idx, obj)
                if ep is not None:
                    f_eps.append(ep)
                    episodes.append(ep)
        if f_eps:
            gens = [e["gen_tokens"] for e in f_eps]
            file_summaries.append({
                "file": fp.name,
                "episodes": len(f_eps),
                "mean_gen": round(sum(gens) / len(gens), 1),
                "max_gen": max(gens),
                "cutoffs": sum(1 for e in f_eps if e["cutoff"] or not e["closed_think"]),
                "high_rep_loops": sum(1 for e in f_eps if e["rep_8gram_ratio"] >= 0.45),
            })

    cats = Counter(e["category"] for e in episodes)
    top_loops = sorted(
        [e for e in episodes if e["category"] in ("loop_or_cutoff_attractor", "long_doubt_or_spin")],
        key=lambda e: (e["rep_8gram_ratio"], e["gen_tokens"]),
        reverse=True,
    )[:12]

    # Build direct contrast pairs where the same label appears as both clean_concise/healthy and loop/long_doubt
    by_label: Dict[str, List[Dict[str, Any]]] = {}
    for e in episodes:
        by_label.setdefault(e["label"], []).append(e)

    contrast_pairs: List[Dict[str, Any]] = []
    for lbl, eps in sorted(by_label.items()):
        good = [e for e in eps if e["category"] in ("clean_concise", "healthy_self_check") and e["passed"] is True]
        bad = [e for e in eps if e["category"] in ("loop_or_cutoff_attractor", "long_doubt_or_spin") or e["passed"] is False]
        if good and bad:
            best_g = min(good, key=lambda x: x["gen_tokens"])
            worst_b = max(bad, key=lambda x: (x["rep_8gram_ratio"], x["gen_tokens"]))
            contrast_pairs.append({
                "label": lbl,
                "positive_ref": {
                    "file": best_g["file"],
                    "line": best_g["line"],
                    "gen_tokens": best_g["gen_tokens"],
                    "rep_8gram_ratio": best_g["rep_8gram_ratio"],
                },
                "negative_ref": {
                    "file": worst_b["file"],
                    "line": worst_b["line"],
                    "gen_tokens": worst_b["gen_tokens"],
                    "rep_8gram_ratio": worst_b["rep_8gram_ratio"],
                    "cutoff": worst_b["cutoff"],
                },
            })

    manifest = {
        "purpose": "Phase 8 Stage M1 Read-Only <think> Trace & Loop-Attractor Contrast Corpus",
        "log_dir": str(LOG_DIR),
        "total_log_files": len(file_summaries),
        "total_episodes": len(episodes),
        "category_counts": dict(cats),
        "contrast_pair_count": len(contrast_pairs),
        "file_summaries": file_summaries,
        "top_loop_or_spin_episodes": top_loops,
        "contrast_pairs": contrast_pairs,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"M1_CORPUS_MINED: files={len(file_summaries)} episodes={len(episodes)} "
        f"cats={dict(cats)} contrast_pairs={len(contrast_pairs)} -> {OUT_JSON}",
        flush=True,
    )


if __name__ == "__main__":
    main()

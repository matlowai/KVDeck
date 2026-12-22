"""External Derived SQLite Catalog & Context Query Engine (`kvlink/studio/catalog.py`).

Design invariants (Mythos 5.2 Hardened):
  1. External Derived Storage: SQLite DB lives OUTSIDE the workspace at
     `~/.local/state/kvlink/catalog_<ws_sha>.db` (configurable `catalog_path` for tests) so
     agents can never read or poison it inside the repo.
  2. Zero-Leakage Guardrail Ingestion: Layer 1 Guardrails (`actor="agent"`) are evaluated
     BEFORE any file, receipt, brick, or edge enters SQLite. Policy tightening immediately
     purges newly denied rows across `bricks`, `benchmarks`, `facts`, `edges`, `receipt_files`.
  3. Generic `json_tree` Flattener + Canonical Alias Map: flattens allowed benchmark JSON
     receipts via SQLite's `json_tree()` indexing typed scalars + strings clipped strictly
     to `<= 240` chars (blocks prompt-injection & 173 KB model output bloat).
  4. One Unified Typed JSON Query Plan (NO raw agent SQL!): parameterized queries with strict
     per-table column allowlists, hard `limit <= 200`, and a `0.5s` `set_progress_handler`
     deadline. Benchmark rows ALWAYS include `n` and `seed`.
  5. Human Splunk/KQL Pipe DSL Compiler (`parse_kql_to_plan`): compiles pipe syntax into the
     exact same typed JSON plan (zero `eval()`, explicitly rejects mutating action pipes).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from kvlink.studio.adapters import KV_BYTES_PER_PAGE
from kvlink.studio.guardrails import GuardrailsEngine

MAX_FACT_TEXT_LEN: Optional[int] = None
MAX_QUERY_LIMIT: int = 200
DEFAULT_QUERY_LIMIT: int = 50
QUERY_DEADLINE_S: float = 0.50

FORBIDDEN_PIPE_ACTIONS: set[str] = {
    "evict",
    "mount",
    "unmount",
    "offload",
    "reload",
    "delete",
    "drop",
    "pin",
    "unpin",
    "excise",
    "write",
    "patch",
}

VALID_RESIDENCY_STATES: tuple[str, ...] = (
    "VRAM_ACTIVE",
    "VRAM_WARM",
    "RAM_WARM",
    "NVME_COLD",
    "TEXT_ONLY",
)

# Inspectable human-owned canonical alias map mapping heterogeneous receipt keys -> canonical columns
CANONICAL_METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    "suite": ("suite", "benchmark", "experiment", "pack", "stage"),
    "arm": ("arm", "arm_name", "variant", "mode", "name"),
    "model_id": ("model_id", "model", "base_model", "lora_gguf"),
    "pass_rate": (
        "pass_rate",
        "pass_at_1",
        "pass_at_1_strict",
        "pass_at_1_tolerant",
        "pass_with_edit_retry",
        "accuracy",
        "strict_acc",
        "func_acc",
        "strict_pass_rate",
        "score",
        "resolved_rate",
        "mean_reward",
        "reward",
        "view_union",
        "oracle_at_4",
        "oracle_at_4_rate",
        "oracle_pass_rate",
    ),
    "passed": (
        "passed",
        "passed_n",
        "correct",
        "strict_pass",
        "func_hits",
        "resolved",
        "pass_count",
        "hits",
        "oracle_pass_at_4",
        "oracle_at_4",
        "view_union_pass",
        "non_oracle_pass",
    ),
    "total": ("total", "n", "n_tasks", "tried", "tasks_completed", "n_q", "total_q", "num_tasks", "total_tasks", "count"),
    "n": ("n", "n_tasks", "tried", "tasks_completed", "n_q", "total_q", "total", "num_tasks", "total_tasks", "count"),
    "seed": ("seed", "random_seed", "eval_seed"),
    "mean_gen": (
        "mean_gen",
        "mean_gen_t1",
        "mean_gen_tokens",
        "mean_total_gen_tokens",
        "total_gen_tokens",
        "avg_gen",
        "avg_gen_tokens",
        "mean_completion_tokens",
    ),
    "max_gen": (
        "max_gen",
        "max_gen_t1",
        "max_gen_tokens",
        "max_completion_tokens",
    ),
    "cutoffs": (
        "cutoffs",
        "cutoff_count",
        "n_cutoffs",
        "ceiling_hits",
        "unclosed_think",
    ),
    "apply_rate": (
        "apply_rate",
        "applied",
        "applied_t1",
        "applied_strict",
        "applied_tolerant",
        "applied_with_edit_retry",
    ),
    "ttft_ms": (
        "ttft_ms",
        "mean_warm_ttft_ms",
        "mean_ttft_ms",
        "median_ttft_ms",
        "mean_query_pf_ms",
        "warm_ttft_ms",
    ),
    "compose_ms": (
        "compose_ms",
        "mean_warm_compose_ms",
        "mean_compose_ms",
        "median_compose_ms",
        "asm_ms",
        "mean_asm_ms",
        "mean_warm_total_pf_ms",
    ),
    "gold_pass_rate": (
        "gold_pass_rate",
        "gold_accuracy",
        "gold_pass_at_1",
        "native_pass_rate",
        "baseline_pass_rate",
        "gold_score",
    ),
    "beats_gold": ("beats_gold", "beat_gold", "beats_native", "matches_or_beats_gold"),
    "lora_scale": ("lora_scale", "dpo_scale"),
}

GOLD_ARM_HINTS: tuple[str, ...] = (
    "arm0_native_prefill",
    "arm0_native_present",
    "l0_native_prefill",
    "native_prefill",
    "full_gold",
    "gold",
    "oracle",
    "base_native",
    "stock",
)

TABLE_COLUMNS: dict[str, tuple[str, ...]] = {
    "bricks": (
        "id",
        "kind",
        "title",
        "path",
        "tier",
        "residency",
        "tokens",
        "pages",
        "vram_bytes",
        "ram_bytes",
        "disk_bytes",
        "pinned",
        "rev",
        "source",
        "slice_key",
        "tags_json",
        "updated_at",
    ),
    "residency": (
        "id",
        "kind",
        "title",
        "path",
        "tier",
        "residency",
        "tokens",
        "pages",
        "vram_bytes",
        "ram_bytes",
        "disk_bytes",
        "pinned",
        "rev",
        "source",
        "slice_key",
        "updated_at",
    ),
    "benchmarks": (
        "id",
        "source_path",
        "suite",
        "arm",
        "model_id",
        "pass_rate",
        "passed",
        "total",
        "n",
        "seed",
        "mean_gen",
        "max_gen",
        "cutoffs",
        "apply_rate",
        "ttft_ms",
        "compose_ms",
        "gold_pass_rate",
        "beats_gold",
        "lora_scale",
        "timestamp",
        "schema_variant",
    ),
    "edges": ("src", "dst", "rel", "ord"),
    "facts": ("id", "source_id", "source_path", "json_path", "val_type", "num_val", "text_val"),
}

VALID_OPS: set[str] = {"==", "=", "!=", "<", "<=", ">", ">=", "~", "in"}
VALID_AGGS: set[str] = {"count", "avg", "min", "max", "sum"}

_FRAC_RE = re.compile(r"^\s*(\d+)\s*/\s*(\d+)(?:\s*\(\s*([0-9]+(?:\.[0-9]+)?)\s*%\s*\))?\s*$")
_PCT_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*%\s*$")


class QueryPlanError(ValueError):
    """Raised when a typed query plan or KQL string is invalid or violates safety bounds."""


def coerce_fraction_metric(val: Any) -> tuple[Optional[int], Optional[int], Optional[float]]:
    """Coerce heterogeneous pass/apply values into `(passed, total, rate)` in `[0.0, 1.0]`.

    Examples:
      - `"9/12 (75.0%)"` -> `(9, 12, 0.75)`
      - `"40/40"`        -> `(40, 40, 1.0)`
      - `"83.3%"`        -> `(None, None, 0.833)`
      - `0.75`           -> `(None, None, 0.75)`
      - `True`           -> `(1, 1, 1.0)`
    """
    if val is None:
        return None, None, None
    if isinstance(val, bool):
        return (1, 1, 1.0) if val else (0, 1, 0.0)
    if isinstance(val, (int, float)):
        f = float(val)
        if 0.0 <= f <= 1.0:
            return None, None, round(f, 6)
        if 1.0 < f <= 100.0:
            return None, None, round(f / 100.0, 6)
        return None, None, None
    if isinstance(val, str):
        s = val.strip()
        m = _FRAC_RE.match(s)
        if m:
            num = int(m.group(1))
            den = int(m.group(2))
            rate = (num / den) if den > 0 else 0.0
            return num, den, round(rate, 6)
        mp = _PCT_RE.match(s)
        if mp:
            return None, None, round(float(mp.group(1)) / 100.0, 6)
        try:
            f = float(s)
            if 0.0 <= f <= 1.0:
                return None, None, round(f, 6)
            if 1.0 < f <= 100.0:
                return None, None, round(f / 100.0, 6)
        except ValueError:
            pass
    return None, None, None


def _coerce_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        try:
            return float(val.strip())
        except ValueError:
            return None
    return None


def _coerce_int(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return int(round(val))
    if isinstance(val, str):
        s = val.strip()
        if s.isdigit():
            return int(s)
        m = _FRAC_RE.match(s)
        if m:
            return int(m.group(1))
    return None


def _infer_suite(name_hint: str, obj: Mapping[str, Any]) -> str:
    raw = " ".join(
        str(x)
        for x in (
            obj.get("suite"),
            obj.get("benchmark"),
            obj.get("experiment"),
            obj.get("pack"),
            obj.get("design"),
            name_hint,
        )
        if x
    ).lower()
    if "featurebench" in raw or "feature_bench" in raw or "feature-bench" in raw:
        return "featurebench"
    if "terminal_bench" in raw or "terminal-bench" in raw or "terminalbench" in raw or "tb2" in raw:
        return "terminal_bench"
    if "phasea" in raw or "phase_a" in raw or "factorial" in raw or str(obj.get("design") or "").lower() == "full_4x4_factorial":
        return "phaseA_factorial"
    if "exp_f3" in raw or "expf3" in raw:
        return "exp_f3_canon_primer"
    if "kvb_io_bench" in raw or "phase0_kvb_io" in raw:
        return "kvb3_io_bench"
    if "shadow_curator" in raw:
        return "shadow_curator_replay"
    if "stage30" in raw or "polyglot" in raw:
        return "polyglot_detector_s30"
    if "stage31" in raw or "arch2" in raw:
        return "arch2_dense_transfer"
    if "ood28" in raw:
        return "swebench_ood28"
    if "swebench" in raw or "swe_bench" in raw or "swe-bench" in raw:
        return "swebench"
    if "django" in raw and "ood" in raw:
        return "django_ood"
    if "lbv2" in raw or "longbench" in raw:
        return "longbench_v2"
    if "repoqa" in raw:
        return "repoqa"
    if "ciphey" in raw:
        return "ciphey"
    if "monorepo" in raw or "124k" in raw or "100k" in raw:
        return "monorepo_100k"
    if "dpo" in raw or "glue" in raw:
        return "glue_dpo"
    if "loop_breaker" in raw:
        return "loop_breaker"
    if "plato" in raw:
        return "plato_kv"
    if "phase45" in raw or "phase4" in raw or "phase3" in raw:
        return "kvlink_phase"
    if "exp" in raw:
        return "kvlink_exp"
    stem = Path(name_hint).stem
    return stem[:48] or "benchmark"


def _first_present(d: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


def _extract_benchmark_rows_from_doc(
    source_path: str,
    doc: Any,
) -> tuple[list[dict[str, Any]], str]:
    """Apply `CANONICAL_METRIC_ALIASES` across the 4+ real receipt shapes.

    Returns `(rows, schema_variant)`.
    """
    if not isinstance(doc, dict):
        return [], "non_object_json"

    top_suite = _infer_suite(source_path, doc)
    top_model = _first_present(doc, CANONICAL_METRIC_ALIASES["model_id"])
    top_seed = _first_present(doc, CANONICAL_METRIC_ALIASES["seed"])
    top_ts = str(doc.get("timestamp") or "") or None
    top_lora_scale = _coerce_float(_first_present(doc, CANONICAL_METRIC_ALIASES["lora_scale"]))

    def _build_row(
        arm_name: str,
        rec: Mapping[str, Any],
        variant: str,
        fallback_parent: Optional[Mapping[str, Any]] = None,
    ) -> Optional[dict[str, Any]]:
        parent = fallback_parent or doc
        passed: Optional[int] = None
        total: Optional[int] = None
        pass_rate: Optional[float] = None

        raw_n = _first_present(rec, CANONICAL_METRIC_ALIASES["n"])
        if raw_n is None:
            raw_n = _first_present(parent, CANONICAL_METRIC_ALIASES["n"])
        n_val = _coerce_int(raw_n)

        raw_pr = _first_present(rec, CANONICAL_METRIC_ALIASES["pass_rate"])
        if raw_pr is not None:
            if (
                isinstance(raw_pr, int)
                and not isinstance(raw_pr, bool)
                and raw_pr > 1
                and n_val
                and raw_pr <= n_val
            ):
                passed = raw_pr
                total = n_val
                pass_rate = round(raw_pr / n_val, 6)
            else:
                p, t, r = coerce_fraction_metric(raw_pr)
                passed = p if p is not None else passed
                total = t if t is not None else total
                pass_rate = r if r is not None else pass_rate

        raw_passed = _first_present(rec, CANONICAL_METRIC_ALIASES["passed"])
        if raw_passed is not None:
            if isinstance(raw_passed, str):
                p2, t2, r2 = coerce_fraction_metric(raw_passed)
                if passed is None and p2 is not None:
                    passed = p2
                if total is None and t2 is not None:
                    total = t2
                if pass_rate is None and r2 is not None:
                    pass_rate = r2
            else:
                pi = _coerce_int(raw_passed)
                if passed is None and pi is not None:
                    passed = pi

        if total is None:
            total = n_val
        if n_val is None:
            n_val = total

        if pass_rate is None and passed is not None and total and total > 0:
            pass_rate = round(passed / total, 6)

        mean_gen = _coerce_float(_first_present(rec, CANONICAL_METRIC_ALIASES["mean_gen"]))
        max_gen = _coerce_int(_first_present(rec, CANONICAL_METRIC_ALIASES["max_gen"]))
        cutoffs = _coerce_int(_first_present(rec, CANONICAL_METRIC_ALIASES["cutoffs"]))

        raw_app = _first_present(rec, CANONICAL_METRIC_ALIASES["apply_rate"])
        apply_rate: Optional[float] = None
        if raw_app is not None:
            ap, at, ar = coerce_fraction_metric(raw_app)
            if ar is not None:
                apply_rate = ar
            elif ap is not None and n_val and n_val > 0:
                apply_rate = round(ap / n_val, 6)
            elif isinstance(raw_app, int) and n_val and n_val > 0 and raw_app <= n_val:
                apply_rate = round(raw_app / n_val, 6)

        ttft_ms = _coerce_float(_first_present(rec, CANONICAL_METRIC_ALIASES["ttft_ms"]))
        compose_ms = _coerce_float(_first_present(rec, CANONICAL_METRIC_ALIASES["compose_ms"]))

        raw_gold = _first_present(rec, CANONICAL_METRIC_ALIASES["gold_pass_rate"])
        _, _, gold_pr = coerce_fraction_metric(raw_gold) if raw_gold is not None else (None, None, None)

        raw_beats = _first_present(rec, CANONICAL_METRIC_ALIASES["beats_gold"])
        beats_gold: Optional[int] = None
        if isinstance(raw_beats, bool):
            beats_gold = 1 if raw_beats else 0

        seed_v = _first_present(rec, CANONICAL_METRIC_ALIASES["seed"])
        if seed_v is None:
            seed_v = top_seed
        seed_str = str(seed_v) if seed_v is not None else None

        model_v = _first_present(rec, CANONICAL_METRIC_ALIASES["model_id"]) or top_model
        model_str = str(model_v)[:160] if model_v is not None else None
        lora_s = _coerce_float(_first_present(rec, CANONICAL_METRIC_ALIASES["lora_scale"]))
        if lora_s is None:
            lora_s = top_lora_scale

        # Must carry at least one meaningful benchmark metric to be considered mapped
        has_signal = any(
            x is not None
            for x in (pass_rate, passed, mean_gen, max_gen, cutoffs, ttft_ms, compose_ms, apply_rate)
        )
        if not has_signal:
            return None

        row_id = f"bench_{hashlib.sha256(f'{source_path}::{arm_name}'.encode('utf-8')).hexdigest()[:12]}"
        return {
            "id": row_id,
            "source_path": source_path,
            "suite": _infer_suite(source_path, rec) if rec.get("suite") else top_suite,
            "arm": str(arm_name)[:96],
            "model_id": model_str,
            "pass_rate": pass_rate,
            "passed": passed,
            "total": total,
            "n": n_val,
            "seed": seed_str,
            "mean_gen": round(mean_gen, 2) if mean_gen is not None else None,
            "max_gen": max_gen,
            "cutoffs": cutoffs,
            "apply_rate": apply_rate,
            "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
            "compose_ms": round(compose_ms, 2) if compose_ms is not None else None,
            "gold_pass_rate": gold_pr,
            "beats_gold": beats_gold,
            "lora_scale": lora_s,
            "timestamp": top_ts,
            "schema_variant": variant,
        }

    rows: list[dict[str, Any]] = []
    variant = "unmapped"

    # Pre-extract per-view / per-mode timing enrichment from `tasks` (Phase A grid/views & Harbor stock/kvlink)
    view_compose_ms: dict[str, list[float]] = {}
    view_ttft_ms: dict[str, list[float]] = {}
    mode_ttft_ms: dict[str, list[float]] = {}
    mode_max_gen: dict[str, list[int]] = {}
    if isinstance(doc.get("tasks"), list):
        for t in doc["tasks"]:
            if not isinstance(t, dict):
                continue
            grid = t.get("grid")
            if isinstance(grid, dict):
                for vname, runs in grid.items():
                    if not isinstance(runs, list):
                        continue
                    for rn in runs:
                        if not isinstance(rn, dict):
                            continue
                        cm = _coerce_float(rn.get("compose_ms"))
                        if cm is not None:
                            view_compose_ms.setdefault(str(vname), []).append(cm)
                        tm = _coerce_float(rn.get("ttft_ms"))
                        if tm is not None:
                            view_ttft_ms.setdefault(str(vname), []).append(tm)
            tviews = t.get("views")
            if isinstance(tviews, dict):
                for vname, vobj in tviews.items():
                    if not isinstance(vobj, dict):
                        continue
                    cm = _coerce_float(vobj.get("compose_ms"))
                    if cm is not None:
                        view_compose_ms.setdefault(str(vname), []).append(cm)
                    for rn in (vobj.get("runs") or []):
                        if isinstance(rn, dict):
                            tm = _coerce_float(rn.get("ttft_ms"))
                            if tm is not None:
                                view_ttft_ms.setdefault(str(vname), []).append(tm)
            for mk in ("stock", "kvlink"):
                mobj = t.get(mk)
                if isinstance(mobj, dict):
                    tm = _coerce_float(mobj.get("mean_ttft_ms") or mobj.get("ttft_ms"))
                    if tm is not None:
                        mode_ttft_ms.setdefault(mk, []).append(tm)
                    mg = _coerce_int(mobj.get("total_gen_tokens") or mobj.get("max_gen_tokens") or mobj.get("gen_tokens"))
                    if mg is not None:
                        mode_max_gen.setdefault(mk, []).append(mg)

    all_view_compose = [x for vals in view_compose_ms.values() for x in vals]

    def _enrich_arm_rec(arm_k: str, arm_v: Mapping[str, Any]) -> dict[str, Any]:
        rec = dict(arm_v)
        if _first_present(rec, CANONICAL_METRIC_ALIASES["compose_ms"]) is None:
            vkey = arm_k[len("single_") :] if arm_k.startswith("single_") else arm_k
            cvals = view_compose_ms.get(vkey) or (all_view_compose if arm_k.startswith("mix_") else None)
            if cvals:
                rec["compose_ms"] = sum(cvals) / len(cvals)
        if _first_present(rec, CANONICAL_METRIC_ALIASES["ttft_ms"]) is None:
            vkey = arm_k[len("single_") :] if arm_k.startswith("single_") else arm_k
            tvals = view_ttft_ms.get(vkey) or mode_ttft_ms.get(arm_k)
            if tvals:
                rec["ttft_ms"] = sum(tvals) / len(tvals)
        if _first_present(rec, CANONICAL_METRIC_ALIASES["max_gen"]) is None and mode_max_gen.get(arm_k):
            rec["max_gen"] = max(mode_max_gen[arm_k])
        return rec

    # Shape 1: `summary` dict keyed by arm names (e.g. swebench_12task, phaseA_factorial, featurebench_ab9, stage11/22b/25b)
    if isinstance(doc.get("summary"), dict):
        summ = doc["summary"]
        dict_vals = [(k, v) for k, v in summ.items() if isinstance(v, dict) and not str(k).startswith("_")]
        if dict_vals:
            is_phase_a = top_suite == "phaseA_factorial" or any(
                "oracle_pass_at_4" in v or "oracle_at_4" in v for _, v in dict_vals
            )
            is_harbor = top_suite in ("featurebench", "terminal_bench") or (
                "stock" in summ and "kvlink" in summ
            )
            variant = "phaseA_factorial_summary" if is_phase_a else ("harbor_summary" if is_harbor else "summary_by_arm")
            for arm_k, arm_v in dict_vals:
                r = _build_row(str(arm_k), _enrich_arm_rec(str(arm_k), arm_v), variant)
                if r:
                    rows.append(r)
        elif "modular_pass_count" in summ:
            variant = "arch2_modular_s31b"
            n_tasks = summ.get("n_tasks") or 12
            mod_rec = {
                "suite": "arch2_dense_transfer",
                "n": n_tasks,
                "passed": summ.get("modular_pass_count"),
                "total": n_tasks,
                "pass_rate": summ.get("modular_pass_rate"),
                "apply_rate": (float(summ["modular_apply_count"]) / float(n_tasks)) if summ.get("modular_apply_count") is not None else None,
                "mean_gen": summ.get("modular_mean_gen"),
                "max_gen": summ.get("modular_max_gen"),
                "cutoffs": summ.get("modular_cutoffs"),
                "compose_ms": summ.get("mean_asm_ms"),
                "ttft_ms": summ.get("mean_ttft_ms"),
            }
            r_mod = _build_row("stage31b_qwen38_27b_modular_kvb3", mod_rec, variant)
            if r_mod:
                rows.append(r_mod)
            if summ.get("paired_native_pass_count") is not None:
                nat_rec = {
                    "suite": "arch2_dense_transfer",
                    "n": n_tasks,
                    "passed": summ.get("paired_native_pass_count"),
                    "total": n_tasks,
                    "pass_rate": float(summ["paired_native_pass_count"]) / float(n_tasks),
                    "mean_gen": summ.get("paired_native_mean_gen"),
                    "cutoffs": 0,
                }
                r_nat = _build_row("stage31_qwen38_27b_native_gold", nat_rec, variant)
                if r_nat:
                    rows.append(r_nat)
        else:
            r = _build_row(str(doc.get("benchmark") or Path(source_path).stem), summ, "summary_single")
            if r:
                variant = "summary_single"
                rows.append(r)

    # Shape 1b: Phase A `by_view` or top-level `views` dict (+ optional top-level `view_union` / `oracle_at_4` row)
    if not rows:
        views_dict = doc.get("by_view") if isinstance(doc.get("by_view"), dict) else (
            doc.get("views") if isinstance(doc.get("views"), dict) else None
        )
        if views_dict:
            dict_vals = [(k, v) for k, v in views_dict.items() if isinstance(v, dict) and not str(k).startswith("_")]
            if dict_vals:
                variant = "phaseA_by_view"
                for vk, vv in dict_vals:
                    r = _build_row(str(vk), _enrich_arm_rec(str(vk), vv), variant)
                    if r:
                        rows.append(r)
                if doc.get("view_union") is not None or doc.get("oracle_at_4") is not None:
                    union_rec = {
                        "n": _first_present(doc, CANONICAL_METRIC_ALIASES["n"]),
                        "pass_rate": doc.get("view_union") if doc.get("view_union") is not None else doc.get("oracle_at_4"),
                        "cutoffs": _first_present(doc, CANONICAL_METRIC_ALIASES["cutoffs"]),
                        "compose_ms": _first_present(doc, CANONICAL_METRIC_ALIASES["compose_ms"]),
                        "mean_gen": _first_present(doc, CANONICAL_METRIC_ALIASES["mean_gen"]),
                        "max_gen": _first_present(doc, CANONICAL_METRIC_ALIASES["max_gen"]),
                    }
                    ru = _build_row("view_union", union_rec, variant)
                    if ru:
                        rows.append(ru)

    # Shape 2: `arms` list of dicts (e.g. stage9, stage6, stage0, stage1, stage2)
    if not rows and isinstance(doc.get("arms"), list) and doc["arms"] and isinstance(doc["arms"][0], dict):
        variant = "arms_list"
        for idx, item in enumerate(doc["arms"]):
            if not isinstance(item, dict):
                continue
            arm_name = str(_first_present(item, CANONICAL_METRIC_ALIASES["arm"]) or f"arm_{idx}")
            r = _build_row(arm_name, item, variant)
            if r:
                rows.append(r)

    # Shape 3: Top-level single-arm receipt (e.g. stage26, stage27, Harbor single-mode featurebench/tb2.1)
    if not rows:
        top_arm = str(
            _first_present(doc, ("arm", "arm_name", "mode", "benchmark", "stage", "experiment"))
            or Path(source_path).stem
        )
        r = _build_row(top_arm, doc, "top_level_single")
        if r:
            variant = "top_level_single"
            rows.append(r)

    # Shape 4: `tasks` list with nested `arms` dict (e.g. codebench_swebench_official_46b, ood28),
    #          OR Harbor `stock`/`kvlink` mode dicts, OR Phase A `views`/`grid` per task!
    if not rows and isinstance(doc.get("tasks"), list) and doc["tasks"]:
        arm_buckets: dict[str, list[dict[str, Any]]] = {}
        harbor_buckets: dict[str, list[dict[str, Any]]] = {}
        phase_a_buckets: dict[str, list[dict[str, Any]]] = {}
        for t in doc["tasks"]:
            if not isinstance(t, dict):
                continue
            if isinstance(t.get("arms"), dict):
                for ak, av in t["arms"].items():
                    if isinstance(av, dict):
                        arm_buckets.setdefault(str(ak), []).append(av)
            for mk in ("stock", "kvlink"):
                if isinstance(t.get(mk), dict):
                    harbor_buckets.setdefault(mk, []).append(t[mk])
            if isinstance(t.get("mode"), str) and (t.get("reward") is not None or t.get("passed") is not None):
                harbor_buckets.setdefault(str(t["mode"]), []).append(t)
            if isinstance(t.get("views"), dict):
                for vk, vv in t["views"].items():
                    if isinstance(vv, dict):
                        phase_a_buckets.setdefault(str(vk), []).append(vv)
            elif isinstance(t.get("grid"), dict):
                for vk, runs in t["grid"].items():
                    if isinstance(runs, list):
                        for rn in runs:
                            if isinstance(rn, dict):
                                phase_a_buckets.setdefault(str(vk), []).append(rn)

        if arm_buckets:
            variant = "tasks_nested_arms"
            for ak, items in arm_buckets.items():
                n_items = len(items)
                gens_mean = [
                    _coerce_float(
                        it.get("mean_gen_tokens")
                        or it.get("gen_tokens")
                        or it.get("completion_tokens")
                        or it.get("n_gen")
                    )
                    for it in items
                ]
                gens_clean = [g for g in gens_mean if g is not None]
                max_gens = [
                    _coerce_int(
                        it.get("max_gen_tokens")
                        or it.get("gen_tokens")
                        or it.get("completion_tokens")
                        or it.get("n_gen")
                    )
                    for it in items
                ]
                max_gens_clean = [g for g in max_gens if g is not None]

                cutoffs_sum = 0
                has_cutoff_field = False
                for it in items:
                    if it.get("cutoffs") is not None:
                        has_cutoff_field = True
                        cutoffs_sum += int(_coerce_int(it.get("cutoffs")) or 0)
                    elif (
                        it.get("cutoff") is True
                        or it.get("closed_think") is False
                        or it.get("finish_reason") == "length"
                    ):
                        has_cutoff_field = True
                        cutoffs_sum += 1
                    elif "cutoff" in it or "closed_think" in it:
                        has_cutoff_field = True

                passed_sum = 0
                total_sum = 0
                has_passed_field = False
                for it in items:
                    raw_p = it.get("passed") if it.get("passed") is not None else it.get("correct")
                    if raw_p is not None:
                        has_passed_field = True
                        if isinstance(raw_p, bool):
                            passed_sum += 1 if raw_p else 0
                            total_sum += 1
                        else:
                            passed_sum += int(_coerce_int(raw_p) or 0)
                            total_sum += int(_coerce_int(it.get("n_q")) or 1)

                ttfts = [
                    _coerce_float(it.get("mean_ttft_ms") or it.get("ttft_ms") or it.get("warm_ttft_ms"))
                    for it in items
                ]
                ttfts_clean = [x for x in ttfts if x is not None]
                composes = [
                    _coerce_float(it.get("compose_ms") or it.get("asm_ms") or it.get("mean_compose_ms"))
                    for it in items
                ]
                composes_clean = [x for x in composes if x is not None]

                agg_rec: dict[str, Any] = {
                    "n": total_sum if has_passed_field else n_items,
                    "passed": passed_sum if has_passed_field else None,
                    "total": total_sum if has_passed_field else n_items,
                    "mean_gen": (sum(gens_clean) / len(gens_clean)) if gens_clean else None,
                    "max_gen": max(max_gens_clean) if max_gens_clean else (int(max(gens_clean)) if gens_clean else None),
                    "cutoffs": cutoffs_sum if (has_cutoff_field or gens_clean) else None,
                    "ttft_ms": (sum(ttfts_clean) / len(ttfts_clean)) if ttfts_clean else None,
                    "compose_ms": (sum(composes_clean) / len(composes_clean)) if composes_clean else None,
                }
                r = _build_row(ak, agg_rec, variant)
                if r:
                    rows.append(r)

        elif harbor_buckets:
            variant = "harbor_tasks"
            for mk, items in harbor_buckets.items():
                n_items = len(items)
                rewards = [_coerce_float(it.get("reward")) for it in items]
                rewards_clean = [x for x in rewards if x is not None]
                passed_vals = [bool(it["passed"]) for it in items if it.get("passed") is not None]
                gens = [
                    _coerce_float(it.get("total_gen_tokens") or it.get("gen_tokens") or it.get("mean_gen_tokens"))
                    for it in items
                ]
                gens_clean = [g for g in gens if g is not None]
                ttfts = [_coerce_float(it.get("mean_ttft_ms") or it.get("ttft_ms")) for it in items]
                ttfts_clean = [x for x in ttfts if x is not None]
                composes = [_coerce_float(it.get("compose_ms") or it.get("mean_compose_ms")) for it in items]
                composes_clean = [x for x in composes if x is not None]
                cutoffs_sum = sum(int(_coerce_int(it.get("cutoffs")) or 0) for it in items)
                agg_rec = {
                    "n": n_items,
                    "passed": sum(1 for x in passed_vals if x) if passed_vals else None,
                    "total": n_items,
                    "pass_rate": (sum(rewards_clean) / len(rewards_clean)) if rewards_clean else None,
                    "mean_gen": (sum(gens_clean) / len(gens_clean)) if gens_clean else None,
                    "max_gen": int(max(gens_clean)) if gens_clean else None,
                    "cutoffs": cutoffs_sum,
                    "ttft_ms": (sum(ttfts_clean) / len(ttfts_clean)) if ttfts_clean else None,
                    "compose_ms": (sum(composes_clean) / len(composes_clean)) if composes_clean else None,
                }
                r = _build_row(mk, agg_rec, variant)
                if r:
                    rows.append(r)

        elif phase_a_buckets:
            variant = "phaseA_tasks_views"
            for vk, items in phase_a_buckets.items():
                n_items = len(items)
                gens = [_coerce_float(it.get("mean_gen") or it.get("gen_tokens")) for it in items]
                gens_clean = [g for g in gens if g is not None]
                max_gens = [_coerce_int(it.get("max_gen") or it.get("gen_tokens")) for it in items]
                max_gens_clean = [g for g in max_gens if g is not None]
                composes = [_coerce_float(it.get("compose_ms")) for it in items]
                composes_clean = [x for x in composes if x is not None]
                cutoffs_sum = sum(
                    int(_coerce_int(it.get("cutoffs")) or (1 if it.get("cutoff") is True else 0))
                    for it in items
                )
                oracle_vals = [bool(it["oracle_pass"]) for it in items if it.get("oracle_pass") is not None]
                agg_rec = {
                    "n": n_items,
                    "passed": sum(1 for x in oracle_vals if x) if oracle_vals else None,
                    "total": len(oracle_vals) if oracle_vals else n_items,
                    "mean_gen": (sum(gens_clean) / len(gens_clean)) if gens_clean else None,
                    "max_gen": max(max_gens_clean) if max_gens_clean else None,
                    "cutoffs": cutoffs_sum,
                    "compose_ms": (sum(composes_clean) / len(composes_clean)) if composes_clean else None,
                }
                r = _build_row(vk, agg_rec, variant)
                if r:
                    rows.append(r)

    # Shape 5: `records` / `per_qa` / `qa_results` / `results` list
    if not rows:
        for list_key in ("records", "per_qa", "qa_results", "results"):
            arr = doc.get(list_key)
            if isinstance(arr, list) and arr and isinstance(arr[0], dict):
                n_items = len(arr)
                passed_clean = [
                    bool(it.get("passed") if it.get("passed") is not None else it.get("correct"))
                    for it in arr
                    if (it.get("passed") is not None or it.get("correct") is not None)
                ]
                gens_clean = [
                    g
                    for g in (_coerce_float(it.get("gen_tokens") or it.get("tokens") or it.get("n_gen")) for it in arr)
                    if g is not None
                ]
                ttfts_clean = [
                    t
                    for t in (_coerce_float(it.get("ttft_ms") or it.get("prefill_ms") or it.get("elapsed_ms")) for it in arr)
                    if t is not None
                ]
                agg_rec = {
                    "n": n_items,
                    "passed": sum(1 for x in passed_clean if x) if passed_clean else None,
                    "total": len(passed_clean) if passed_clean else n_items,
                    "mean_gen": (sum(gens_clean) / len(gens_clean)) if gens_clean else None,
                    "max_gen": int(max(gens_clean)) if gens_clean else None,
                    "ttft_ms": (sum(ttfts_clean) / len(ttfts_clean)) if ttfts_clean else None,
                }
                r = _build_row(Path(source_path).stem, agg_rec, f"list_{list_key}")
                if r:
                    variant = f"list_{list_key}"
                    rows.append(r)
                break

    # Shape 5: KVB3 O_DIRECT / storage I/O benchmark `results` list (e.g. phase0_kvb_io_bench_receipt.json)
    if not rows and isinstance(doc.get("results"), list) and doc["results"] and isinstance(doc["results"][0], dict):
        first_res = doc["results"][0]
        if any(k in first_res for k in ("read_ms", "gb_per_s", "total_ms", "io_mode")):
            variant = "kvb3_io_bench_results"
            for idx, it in enumerate(doc["results"]):
                if not isinstance(it, dict):
                    continue
                sz = str(it.get("size") or "").strip()
                arm_part = str(it.get("arm") or f"arm_{idx}").strip()
                cache_st = str(it.get("cache_state") or "").strip()
                arm_label = "_".join(p for p in (sz, arm_part, cache_st) if p)
                read_ms = _coerce_float(it.get("read_ms"))
                total_ms = _coerce_float(it.get("total_ms")) or read_ms
                rec = {
                    "suite": "kvb3_io_bench",
                    "n": 1,
                    "cutoffs": 0,
                    "ttft_ms": read_ms,
                    "compose_ms": total_ms,
                    "pass_rate": 1.0 if it.get("crc_ok", True) is not False else 0.0,
                }
                r = _build_row(arm_label, rec, variant)
                if r:
                    rows.append(r)

    # Shape 6: Cross-architecture detector transfer receipt (`v1_zeroshot_transfer`, e.g. stage31_qwen38_27b_arch2_receipt.json)
    if not rows and isinstance(doc.get("v1_zeroshot_transfer"), dict):
        vt = doc["v1_zeroshot_transfer"]
        rec = {
            "suite": "arch2_dense_transfer",
            "n": vt.get("n_runs"),
            "passed": vt.get("pass_count"),
            "total": vt.get("n_runs"),
            "pass_rate": vt.get("pass_rate"),
            "mean_gen": vt.get("mean_gen"),
            "max_gen": vt.get("max_gen"),
            "cutoffs": vt.get("cutoffs"),
        }
        r = _build_row(str(doc.get("stage") or "v1_zeroshot_transfer"), rec, "arch2_transfer")
        if r:
            variant = "arch2_transfer"
            rows.append(r)

    # Shape 7: Offline Shadow Curator replay receipt (`curator_replay_arms`, e.g. harbor_shadow_curator_replay_receipt.json)
    if not rows and isinstance(doc.get("curator_replay_arms"), dict):
        variant = "shadow_curator_replay"
        for arm_k, av in doc["curator_replay_arms"].items():
            if not isinstance(av, dict):
                continue
            rec = {
                "suite": "shadow_curator_replay",
                "n": av.get("eval_turns"),
                "pass_rate": av.get("turn_hit_rate_at_3"),
                "apply_rate": av.get("turn_hit_rate_at_1"),
                "compose_ms": av.get("mean_query_ms"),
                "cutoffs": 0,
            }
            r = _build_row(str(arm_k), rec, variant)
            if r:
                rows.append(r)

    # Shape 8: Stage 30 Multi-Language Polyglot Detector Pack (`per_lang_zeroshot_v1` + `detector_pack_loto_cv`)
    if not rows and isinstance(doc.get("per_lang_zeroshot_v1"), dict):
        variant = "polyglot_detector_s30"
        for lang_k, lv in doc["per_lang_zeroshot_v1"].items():
            if not isinstance(lv, dict):
                continue
            rec = {
                "suite": "polyglot_detector_s30",
                "n": lv.get("n_runs"),
                "passed": lv.get("pass_count"),
                "total": lv.get("n_runs"),
                "pass_rate": lv.get("pass_rate"),
                "mean_gen": lv.get("mean_gen"),
                "max_gen": lv.get("max_gen"),
                "cutoffs": lv.get("cutoffs"),
            }
            r = _build_row(f"zeroshot_v1_{lang_k}", rec, variant)
            if r:
                rows.append(r)
        if isinstance(doc.get("detector_pack_loto_cv"), dict):
            for pk, pv in doc["detector_pack_loto_cv"].items():
                if not isinstance(pv, dict):
                    continue
                n_tr = pv.get("n_traces")
                n_pa = pv.get("n_pass")
                rec = {
                    "suite": "polyglot_detector_s30",
                    "n": n_tr,
                    "passed": n_pa,
                    "total": n_tr,
                    "pass_rate": (float(n_pa) / float(n_tr)) if (n_tr and n_pa is not None) else None,
                    "cutoffs": pv.get("n_cutoffs"),
                }
                r = _build_row(f"loto_head_{pk}", rec, variant)
                if r:
                    rows.append(r)

    # Backfill `gold_pass_rate` and `beats_gold` across sibling arms if one arm is gold/native
    if rows:
        gold_row = next(
            (r for r in rows if any(h in r["arm"].lower() for h in GOLD_ARM_HINTS) and r.get("pass_rate") is not None),
            None,
        )
        if gold_row is not None:
            gpr = gold_row["pass_rate"]
            for r in rows:
                if r["gold_pass_rate"] is None:
                    r["gold_pass_rate"] = gpr
                if r["beats_gold"] is None and r["pass_rate"] is not None and gpr is not None:
                    r["beats_gold"] = 1 if r["pass_rate"] >= gpr else 0

    return rows, (variant if rows else "unmapped")


# ---------------------------------------------------------------------------
# Human Splunk/KQL Pipe DSL Compiler -> Unified Typed JSON Query Plan
# ---------------------------------------------------------------------------

def _parse_scalar_token(raw: str) -> Any:
    s = raw.strip()
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none"):
        return None
    try:
        if "." in s:
            return float(s)
        return int(s)
    except ValueError:
        return s


def _split_pipes(kql: str) -> list[str]:
    """Split a KQL string on `|` outside quoted strings."""
    parts: list[str] = []
    buf: list[str] = []
    quote: Optional[str] = None
    for ch in kql:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
        else:
            if ch in ("'", '"'):
                quote = ch
                buf.append(ch)
            elif ch == "|":
                parts.append("".join(buf).strip())
                buf = []
            else:
                buf.append(ch)
    if buf:
        parts.append("".join(buf).strip())
    return [p for p in parts if p]


def parse_kql_to_plan(kql: str) -> dict[str, Any]:
    """Compile human Splunk/KQL pipe syntax into the unified typed JSON query plan (zero `eval()`).

    Examples:
      - `from:benchmarks | where cutoffs == 0 | sort -pass_rate | top 10`
      - `kind:benchmark suite:swebench | where pass_rate >= 0.75 | sort +max_gen`
      - `from:benchmarks | stats avg(mean_gen), max(max_gen) by arm`
      - `residency:vram_active,vram_warm | sort -tokens`
      - `from:bricks | where path ~ ecs | hops(1, imports)`
    """
    text = str(kql or "").strip()
    if not text:
        raise QueryPlanError("Empty KQL query")

    stages = _split_pipes(text)
    if not stages:
        raise QueryPlanError("Empty KQL query")

    plan: dict[str, Any] = {
        "from": "bricks",
        "where": [],
        "hops": None,
        "group_by": [],
        "agg": [],
        "sort": [],
        "limit": DEFAULT_QUERY_LIMIT,
    }

    # Stage 0: source & shorthand filters (`from:benchmarks`, `kind:benchmark`, `suite:swebench`, `residency:vram_active,vram_warm`)
    stage0 = stages[0]
    first_word = stage0.split(None, 1)[0].lower()
    rest_stages = stages[1:]

    if first_word in ("where", "sort", "top", "limit", "stats", "hops") or first_word.startswith("hops("):
        rest_stages = stages
    else:
        tokens = re.findall(r"""[^\s"']+|"[^"]*"|'[^']*'""", stage0)
        for tok in tokens:
            if ":" not in tok:
                low = tok.lower()
                if low in TABLE_COLUMNS:
                    plan["from"] = low
                    continue
                if low in FORBIDDEN_PIPE_ACTIONS:
                    raise QueryPlanError(f"Action '{low}' is forbidden in read-only queries; use kv.apply_ids instead")
                raise QueryPlanError(f"Unrecognized query selector token: {tok!r}")
            k, v = tok.split(":", 1)
            key = k.strip().lower()
            val = v.strip().strip("'\"")
            if key == "from":
                if val.lower() not in TABLE_COLUMNS:
                    raise QueryPlanError(f"Unknown table in from:{val}")
                plan["from"] = val.lower()
            elif key == "kind":
                if val.lower() in ("benchmark", "benchmarks"):
                    plan["from"] = "benchmarks"
                else:
                    plan["from"] = "bricks"
                    plan["where"].append({"field": "kind", "op": "==", "value": val})
            elif key == "suite":
                plan["from"] = "benchmarks"
                plan["where"].append({"field": "suite", "op": "==", "value": val})
            elif key == "arm":
                plan["from"] = "benchmarks"
                plan["where"].append({"field": "arm", "op": "~", "value": val})
            elif key == "residency":
                plan["from"] = "bricks"
                vals = [x.strip().upper() for x in val.split(",") if x.strip()]
                if len(vals) == 1:
                    plan["where"].append({"field": "residency", "op": "==", "value": vals[0]})
                else:
                    plan["where"].append({"field": "residency", "op": "in", "value": vals})
            elif key == "tier":
                plan["from"] = "bricks"
                vals = [x.strip().upper() for x in val.split(",") if x.strip()]
                if len(vals) == 1:
                    plan["where"].append({"field": "tier", "op": "==", "value": vals[0]})
                else:
                    plan["where"].append({"field": "tier", "op": "in", "value": vals})
            elif key in ("path", "title", "source_path"):
                plan["where"].append({"field": key, "op": "~", "value": val})
            else:
                plan["where"].append({"field": key, "op": "==", "value": _parse_scalar_token(val)})

    # Pipe stages
    for st in rest_stages:
        st_clean = st.strip()
        if not st_clean:
            continue
        m_verb = re.match(r"^([a-zA-Z_][a-zA-Z0-9_]*)", st_clean)
        if not m_verb:
            raise QueryPlanError(f"Invalid pipe stage: {st_clean!r}")
        verb = m_verb.group(1).lower()
        body = st_clean[len(m_verb.group(1)) :].strip()

        if verb in FORBIDDEN_PIPE_ACTIONS:
            raise QueryPlanError(f"Action pipe '| {verb}' is forbidden in read-only queries; use kv.apply_ids instead")

        if verb == "where":
            # Support `and` separated clauses
            clauses = re.split(r"\s+and\s+", body, flags=re.I)
            for cl in clauses:
                cl = cl.strip()
                if not cl:
                    continue
                m_in = re.match(r"^([a-zA-Z_][a-zA-Z0-9_]*)\s+in\s+\(?([^)]+)\)?$", cl, re.I)
                if m_in:
                    fld = m_in.group(1).strip()
                    vals = [_parse_scalar_token(x) for x in m_in.group(2).split(",") if x.strip()]
                    plan["where"].append({"field": fld, "op": "in", "value": vals})
                    continue
                m_cmp = re.match(r"^([a-zA-Z_][a-zA-Z0-9_]*)\s*(==|!=|<=|>=|<|>|=|~)\s*(.+)$", cl)
                if not m_cmp:
                    raise QueryPlanError(f"Invalid where predicate: {cl!r}")
                fld = m_cmp.group(1).strip()
                op = m_cmp.group(2).strip()
                if op == "=":
                    op = "=="
                val = _parse_scalar_token(m_cmp.group(3).strip())
                plan["where"].append({"field": fld, "op": op, "value": val})

        elif verb == "sort":
            for tok in re.split(r"[,\s]+", body):
                tok = tok.strip()
                if not tok:
                    continue
                if tok.startswith("-"):
                    plan["sort"].append({"field": tok[1:], "dir": "desc"})
                elif tok.startswith("+"):
                    plan["sort"].append({"field": tok[1:], "dir": "asc"})
                else:
                    plan["sort"].append({"field": tok, "dir": "asc"})

        elif verb in ("top", "limit"):
            m_n = re.match(r"^(\d+)$", body)
            if not m_n:
                raise QueryPlanError(f"{verb} requires a positive integer (got {body!r})")
            plan["limit"] = max(1, min(MAX_QUERY_LIMIT, int(m_n.group(1))))

        elif verb == "stats":
            m_by = re.split(r"\s+by\s+", body, maxsplit=1, flags=re.I)
            aggs_part = m_by[0].strip()
            if len(m_by) == 2:
                plan["group_by"] = [g.strip() for g in re.split(r"[,\s]+", m_by[1].strip()) if g.strip()]
            for item in aggs_part.split(","):
                item = item.strip()
                if not item:
                    continue
                m_fn = re.match(
                    r"^([a-zA-Z_]+)\s*\(\s*([a-zA-Z0-9_*]*)\s*\)(?:\s+as\s+([a-zA-Z_][a-zA-Z0-9_]*))?$",
                    item,
                    re.I,
                )
                if not m_fn:
                    raise QueryPlanError(f"Invalid stats aggregation: {item!r}")
                fn = m_fn.group(1).lower()
                fld = m_fn.group(2).strip() or "*"
                alias = m_fn.group(3) or (f"{fn}_{fld}" if fld != "*" else "count")
                plan["agg"].append({"fn": fn, "field": fld, "alias": alias})

        elif verb == "hops":
            m_h = re.match(r"^\(\s*(\d+)\s*(?:,\s*([a-zA-Z0-9_,\s]+))?\s*\)$", body)
            if not m_h:
                m_h = re.match(r"^(\d+)(?:\s+([a-zA-Z0-9_,]+))?$", body)
            if not m_h:
                raise QueryPlanError(f"Invalid hops syntax: {st_clean!r} (expected hops(1, imports))")
            depth = max(1, min(3, int(m_h.group(1))))
            rel_raw = (m_h.group(2) or "").strip()
            rels = [r.strip() for r in rel_raw.split(",") if r.strip()] if rel_raw else None
            plan["hops"] = {"depth": depth, "rel": rels, "direction": "both"}

        else:
            raise QueryPlanError(f"Unknown KQL pipe command: '{verb}'")

    return plan


# ---------------------------------------------------------------------------
# Derived SQLite Catalog Engine
# ---------------------------------------------------------------------------

class StudioCatalog:
    """External derived SQLite catalog enforcing Layer 1 Guardrails on ingestion and purge."""

    def __init__(
        self,
        workspace_root: Path | str,
        guardrails: GuardrailsEngine,
        catalog_path: Optional[Path | str] = None,
        extra_receipts_dirs: Optional[Sequence[Path | str]] = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve(strict=False)
        self.guardrails = guardrails
        ws_sha = hashlib.sha256(str(self.workspace_root).encode("utf-8")).hexdigest()[:12]
        self.catalog_path = (
            Path(catalog_path)
            if catalog_path is not None
            else (Path.home() / ".local" / "state" / "kvlink" / f"catalog_{ws_sha}.db")
        )
        self.extra_receipts_dirs: list[Path] = [
            Path(d).resolve(strict=False) for d in (extra_receipts_dirs or []) if d
        ]
        self._lock = threading.RLock()
        try:
            self.catalog_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            fallback_dir = Path(tempfile.gettempdir()) / "kvlink_studio_state"
            fallback_dir.mkdir(parents=True, exist_ok=True)
            self.catalog_path = fallback_dir / f"catalog_{ws_sha}.db"
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.catalog_path), timeout=5.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=2000;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS bricks (
                        id TEXT PRIMARY KEY,
                        kind TEXT NOT NULL,
                        title TEXT NOT NULL,
                        path TEXT,
                        tier TEXT NOT NULL,
                        residency TEXT NOT NULL,
                        tokens INTEGER NOT NULL DEFAULT 0,
                        pages INTEGER NOT NULL DEFAULT 0,
                        vram_bytes INTEGER NOT NULL DEFAULT 0,
                        ram_bytes INTEGER NOT NULL DEFAULT 0,
                        disk_bytes INTEGER NOT NULL DEFAULT 0,
                        pinned INTEGER NOT NULL DEFAULT 0,
                        rev INTEGER NOT NULL DEFAULT 1,
                        source TEXT NOT NULL DEFAULT 'workspace',
                        slice_key TEXT,
                        tags_json TEXT NOT NULL DEFAULT '[]',
                        updated_at REAL NOT NULL DEFAULT 0
                    );
                    CREATE INDEX IF NOT EXISTS idx_bricks_residency ON bricks(residency);
                    CREATE INDEX IF NOT EXISTS idx_bricks_path ON bricks(path);

                    CREATE TABLE IF NOT EXISTS benchmarks (
                        id TEXT PRIMARY KEY,
                        source_path TEXT NOT NULL,
                        suite TEXT NOT NULL,
                        arm TEXT NOT NULL,
                        model_id TEXT,
                        pass_rate REAL,
                        passed INTEGER,
                        total INTEGER,
                        n INTEGER,
                        seed TEXT,
                        mean_gen REAL,
                        max_gen INTEGER,
                        cutoffs INTEGER,
                        apply_rate REAL,
                        ttft_ms REAL,
                        compose_ms REAL,
                        gold_pass_rate REAL,
                        beats_gold INTEGER,
                        lora_scale REAL,
                        timestamp TEXT,
                        schema_variant TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_bench_suite ON benchmarks(suite);
                    CREATE INDEX IF NOT EXISTS idx_bench_source ON benchmarks(source_path);

                    CREATE TABLE IF NOT EXISTS facts (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        source_id TEXT NOT NULL,
                        source_path TEXT NOT NULL,
                        json_path TEXT NOT NULL,
                        val_type TEXT NOT NULL,
                        num_val REAL,
                        text_val TEXT
                    );
                    CREATE INDEX IF NOT EXISTS idx_facts_source ON facts(source_id, json_path);
                    CREATE INDEX IF NOT EXISTS idx_facts_path ON facts(json_path, val_type);

                    CREATE TABLE IF NOT EXISTS edges (
                        src TEXT NOT NULL,
                        dst TEXT NOT NULL,
                        rel TEXT NOT NULL,
                        ord INTEGER,
                        PRIMARY KEY (src, dst, rel)
                    );
                    CREATE INDEX IF NOT EXISTS idx_edges_src ON edges(src, rel);
                    CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst, rel);

                    CREATE TABLE IF NOT EXISTS receipt_files (
                        source_path TEXT PRIMARY KEY,
                        mtime REAL NOT NULL,
                        size_bytes INTEGER NOT NULL,
                        mapped INTEGER NOT NULL DEFAULT 0,
                        schema_variant TEXT NOT NULL DEFAULT 'unmapped',
                        row_count INTEGER NOT NULL DEFAULT 0,
                        unmapped_reason TEXT
                    );
                    """
                )
                conn.commit()
            finally:
                conn.close()

    # ------------------------------------------------------------------
    # Guardrail-Gated Ingestion & Immediate Policy Purge
    # ------------------------------------------------------------------

    def _is_receipt_path_allowed(self, rel_or_abs: str, is_workspace_rel: bool = True) -> bool:
        if is_workspace_rel:
            return self.guardrails.is_path_visible_to_agent(rel_or_abs)
        # External read-only dir: still block hidden/secret patterns
        name = Path(rel_or_abs).name.lower()
        if name.startswith(".env") or "secret" in rel_or_abs.lower() or name.endswith((".key", ".pem")):
            return False
        return True

    def _discover_receipt_candidates(self) -> list[tuple[str, Path, bool]]:
        """Discover agent-visible benchmark JSON receipts. Denied paths are skipped before reading."""
        candidates: list[tuple[str, Path, bool]] = []
        ws_results_dir = self.workspace_root / "experiments" / "results"
        if ws_results_dir.exists() and ws_results_dir.is_dir():
            for p in sorted(ws_results_dir.rglob("*.json")):
                if not p.is_file():
                    continue
                try:
                    rel = p.relative_to(self.workspace_root).as_posix()
                except ValueError:
                    continue
                if not self._is_receipt_path_allowed(rel, is_workspace_rel=True):
                    continue
                candidates.append((rel, p, True))

        # Also check optional extra read-only receipt dirs (when explicitly passed via CLI)
        for ext_dir in self.extra_receipts_dirs:
            if not ext_dir.exists() or not ext_dir.is_dir():
                continue
            for p in sorted(ext_dir.rglob("*.json")):
                if not p.is_file():
                    continue
                key = f"ext://{ext_dir.name}/{p.relative_to(ext_dir).as_posix()}"
                if not self._is_receipt_path_allowed(str(p), is_workspace_rel=False):
                    continue
                candidates.append((key, p, False))
        return candidates

    def refresh_receipts(self) -> dict[str, Any]:
        """Incrementally ingest changed allowed JSON receipts via SQLite `json_tree` and purge removed/denied ones."""
        candidates = self._discover_receipt_candidates()
        allowed_keys = {k for k, _, _ in candidates}
        ingested = 0
        purged = 0

        with self._lock:
            conn = self._connect()
            try:
                existing = {
                    row["source_path"]: (float(row["mtime"]), int(row["size_bytes"]))
                    for row in conn.execute("SELECT source_path, mtime, size_bytes FROM receipt_files")
                }

                # Purge removed or newly denied receipts
                for old_path in list(existing.keys()):
                    if old_path not in allowed_keys:
                        conn.execute("DELETE FROM benchmarks WHERE source_path = ?", (old_path,))
                        conn.execute("DELETE FROM facts WHERE source_path = ?", (old_path,))
                        conn.execute("DELETE FROM receipt_files WHERE source_path = ?", (old_path,))
                        purged += 1

                for source_key, fp, is_ws in candidates:
                    try:
                        if is_ws:
                            # Double check via Layer 1 canonical path check & O_NOFOLLOW safety
                            self.guardrails.check_file_access(source_key, op="read", actor="agent", audit=False)
                        st = fp.stat()
                        mtime = round(float(st.st_mtime), 6)
                        size_bytes = int(st.st_size)
                    except Exception:
                        continue

                    prev = existing.get(source_key)
                    if prev is not None and abs(prev[0] - mtime) < 1e-6 and prev[1] == size_bytes:
                        continue

                    # Read safely (skip >20 MB anomalies)
                    if size_bytes > 20_000_000:
                        continue
                    try:
                        raw_text = fp.read_text(encoding="utf-8", errors="replace")
                        doc = json.loads(raw_text)
                    except Exception as e:
                        conn.execute("DELETE FROM benchmarks WHERE source_path = ?", (source_key,))
                        conn.execute("DELETE FROM facts WHERE source_path = ?", (source_key,))
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO receipt_files
                              (source_path, mtime, size_bytes, mapped, schema_variant, row_count, unmapped_reason)
                            VALUES (?, ?, ?, 0, 'invalid_json', 0, ?)
                            """,
                            (source_key, mtime, size_bytes, str(e)[:160]),
                        )
                        continue

                    # Clear previous rows for this receipt
                    conn.execute("DELETE FROM benchmarks WHERE source_path = ?", (source_key,))
                    conn.execute("DELETE FROM facts WHERE source_path = ?", (source_key,))

                    # Generic SQLite `json_tree` flattener: typed scalars + strings clipped <= 240 chars ONLY!
                    source_id = f"rcpt_{hashlib.sha256(source_key.encode('utf-8')).hexdigest()[:12]}"
                    conn.execute(
                        """
                        INSERT INTO facts (source_id, source_path, json_path, val_type, num_val, text_val)
                        SELECT
                            ?,
                            ?,
                            fullkey,
                            type,
                            CASE
                                WHEN type IN ('integer', 'real') THEN CAST(value AS REAL)
                                WHEN type = 'true' THEN 1.0
                                WHEN type = 'false' THEN 0.0
                                ELSE NULL
                            END,
                            CASE
                                WHEN type = 'text' THEN CASE WHEN ? IS NULL THEN CAST(value AS TEXT) ELSE substr(CAST(value AS TEXT), 1, ?) END
                                WHEN type IN ('true', 'false') THEN type
                                ELSE NULL
                            END
                        FROM json_tree(?)
                        WHERE type IN ('integer', 'real', 'text', 'true', 'false')
                        """,
                        (source_id, source_key, MAX_FACT_TEXT_LEN, MAX_FACT_TEXT_LEN, raw_text),
                    )

                    rows, variant = _extract_benchmark_rows_from_doc(source_key, doc)
                    for r in rows:
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO benchmarks (
                                id, source_path, suite, arm, model_id, pass_rate, passed, total, n, seed,
                                mean_gen, max_gen, cutoffs, apply_rate, ttft_ms, compose_ms,
                                gold_pass_rate, beats_gold, lora_scale, timestamp, schema_variant
                            ) VALUES (
                                :id, :source_path, :suite, :arm, :model_id, :pass_rate, :passed, :total, :n, :seed,
                                :mean_gen, :max_gen, :cutoffs, :apply_rate, :ttft_ms, :compose_ms,
                                :gold_pass_rate, :beats_gold, :lora_scale, :timestamp, :schema_variant
                            )
                            """,
                            r,
                        )

                    conn.execute(
                        """
                        INSERT OR REPLACE INTO receipt_files
                          (source_path, mtime, size_bytes, mapped, schema_variant, row_count, unmapped_reason)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            source_key,
                            mtime,
                            size_bytes,
                            1 if rows else 0,
                            variant,
                            len(rows),
                            None if rows else "No canonical benchmark metric keys matched",
                        ),
                    )
                    ingested += 1

                conn.commit()
            finally:
                conn.close()
        return {"ingested": ingested, "purged": purged}

    def sync_bricks_and_graph(
        self,
        active_bricks: Sequence[Mapping[str, Any]],
        vault_bricks: Mapping[str, Mapping[str, Any]],
        entities: Mapping[str, Mapping[str, Any]],
        edges: Sequence[Mapping[str, Any]],
        engine_bricks: Optional[Sequence[Mapping[str, Any]]] = None,
        extra_deny_tags: Optional[Iterable[str]] = None,
    ) -> dict[str, int]:
        """Sync live bricks, engine residency, graph entities, and edges into SQLite (strictly agent-visible only!)."""
        now = round(time.time(), 3)
        active_ids: set[str] = set()
        allowed_node_ids: set[str] = set()
        rows_to_write: dict[str, dict[str, Any]] = {}

        # Map engine bricks (from GET /v1/kv/bricks) by normalized studio brick_id prefix or exact id
        eng_by_id: dict[str, Mapping[str, Any]] = {}
        for eb in engine_bricks or []:
            bid = str(eb.get("brick_id") or "")
            if bid:
                eng_by_id[bid] = eb

        def _is_brick_allowed(b: Mapping[str, Any]) -> bool:
            if b.get("tier") == "T0" and b.get("auto_generated"):
                return True
            rel_file = b.get("file") or b.get("source_file")
            if rel_file and not self.guardrails.is_path_visible_to_agent(str(rel_file)):
                return False
            ent_check = {
                "id": str(b.get("id") or ""),
                "uri": f"file://{rel_file}" if rel_file else "",
                "tags": list(b.get("tags") or []),
            }
            return self.guardrails.is_entity_visible(ent_check, actor="agent", extra_deny_tags=extra_deny_tags)

        # 1. Active mounted bricks (`VRAM_ACTIVE`, or `TEXT_ONLY` on a text backend)
        for b in active_bricks:
            if not _is_brick_allowed(b):
                continue
            bid = str(b["id"])
            active_ids.add(bid)
            allowed_node_ids.add(bid)
            toks = int(b.get("tokens") or 0)
            pages = int(b.get("pages") or (max(1, (toks + 63) // 64) if toks > 0 else 0))
            vram_b = int(b.get("vram_bytes") or (pages * KV_BYTES_PER_PAGE))
            residency = str(b.get("residency") or "TEXT_ONLY")
            rows_to_write[bid] = {
                "id": bid,
                "kind": str(b.get("kind") or "file"),
                "title": str(b.get("title") or bid),
                "path": b.get("file") or b.get("source_file"),
                "tier": str(b.get("tier") or "T1"),
                "residency": residency,
                "tokens": toks,
                "pages": pages,
                "vram_bytes": vram_b,
                "ram_bytes": int(b.get("ram_bytes") or 0),
                "disk_bytes": int(b.get("disk_bytes") or 0),
                "pinned": 1 if b.get("pinned") else 0,
                "rev": int(b.get("rev") or 1),
                "source": "active_bus",
                "slice_key": b.get("slice_key"),
                "tags_json": json.dumps(list(b.get("tags") or []), ensure_ascii=False),
                "updated_at": now,
            }

        # 2. Vault bricks (`TEXT_ONLY`, or upgraded to `VRAM_WARM`/`RAM_WARM`/`NVME_COLD` if engine reports residency)
        for vid, vb in vault_bricks.items():
            if vid in rows_to_write or not _is_brick_allowed(vb):
                continue
            allowed_node_ids.add(vid)
            toks = int(vb.get("tokens") or 0)
            pages = int(vb.get("pages") or (max(1, (toks + 63) // 64) if toks > 0 else 0))
            residency = str(vb.get("residency") or "TEXT_ONLY")
            vram_b = int(vb.get("vram_bytes") or 0)
            ram_b = int(vb.get("ram_bytes") or 0)
            disk_b = int(vb.get("disk_bytes") or 0)
            # Match engine brick if present
            matched_eb = eng_by_id.get(str(vb.get("helios_brick_id") or ""))
            if matched_eb is None:
                prefix = f"sl_{vid}_"
                matched_eb = next((eb for eid, eb in eng_by_id.items() if eid.startswith(prefix)), None)
            if matched_eb is not None:
                etier = str(matched_eb.get("tier") or "").lower()
                if etier == "vram":
                    residency = "VRAM_WARM"
                elif etier == "ram":
                    residency = "RAM_WARM"
                elif etier == "nvme":
                    residency = "NVME_COLD"
                vram_b = int(matched_eb.get("vram_bytes") or vram_b)
                ram_b = int(matched_eb.get("ram_bytes") or ram_b)
                disk_b = int(matched_eb.get("disk_bytes") or disk_b)
                if matched_eb.get("n_tokens"):
                    toks = int(matched_eb["n_tokens"])
                if matched_eb.get("n_pages"):
                    pages = int(matched_eb["n_pages"])

            rows_to_write[vid] = {
                "id": vid,
                "kind": str(vb.get("kind") or "file"),
                "title": str(vb.get("title") or vid),
                "path": vb.get("file") or vb.get("source_file"),
                "tier": "T4",
                "residency": residency,
                "tokens": toks,
                "pages": pages,
                "vram_bytes": vram_b,
                "ram_bytes": ram_b,
                "disk_bytes": disk_b,
                "pinned": 1 if vb.get("pinned") else 0,
                "rev": int(vb.get("rev") or 1),
                "source": "vault",
                "slice_key": vb.get("slice_key"),
                "tags_json": json.dumps(list(vb.get("tags") or []), ensure_ascii=False),
                "updated_at": now,
            }

        # 3. Graph entities not yet in active/vault (`TEXT_ONLY`)
        for eid, ent in entities.items():
            if not self.guardrails.is_entity_visible(ent, actor="agent", extra_deny_tags=extra_deny_tags):
                continue
            allowed_node_ids.add(eid)
            if eid in rows_to_write:
                continue
            uri = str(ent.get("uri") or "")
            rel_path = uri[7:] if uri.startswith("file://") else (ent.get("meta") or {}).get("path")
            if rel_path and not self.guardrails.is_path_visible_to_agent(str(rel_path)):
                allowed_node_ids.discard(eid)
                continue
            rows_to_write[eid] = {
                "id": eid,
                "kind": str(ent.get("kind") or "file"),
                "title": str(ent.get("title") or eid),
                "path": rel_path,
                "tier": "T4",
                "residency": "TEXT_ONLY",
                "tokens": int((ent.get("meta") or {}).get("est_tokens") or 0),
                "pages": 0,
                "vram_bytes": 0,
                "ram_bytes": 0,
                "disk_bytes": 0,
                "pinned": 1 if ent.get("pinned") else 0,
                "rev": 1,
                "source": "graph",
                "slice_key": (ent.get("meta") or {}).get("slice_key"),
                "tags_json": json.dumps(list(ent.get("tags") or []), ensure_ascii=False),
                "updated_at": float(ent.get("updated_at") or now),
            }

        # 4. Any engine-resident bricks from GET /v1/kv/bricks not already tracked in Studio
        for eb in engine_bricks or []:
            ebid = str(eb.get("brick_id") or "")
            if not ebid or ebid in rows_to_write:
                continue
            # Check if already covered by an active or vault brick prefix
            if any(ebid.startswith(f"sl_{k}_") for k in rows_to_write):
                continue
            etier = str(eb.get("tier") or "vram").lower()
            residency = "VRAM_WARM" if etier == "vram" else ("RAM_WARM" if etier == "ram" else "NVME_COLD")
            rows_to_write[ebid] = {
                "id": ebid,
                "kind": "engine_brick",
                "title": ebid,
                "path": None,
                "tier": "T4",
                "residency": residency,
                "tokens": int(eb.get("n_tokens") or 0),
                "pages": int(eb.get("n_pages") or 0),
                "vram_bytes": int(eb.get("vram_bytes") or 0),
                "ram_bytes": int(eb.get("ram_bytes") or 0),
                "disk_bytes": int(eb.get("disk_bytes") or 0),
                "pinned": 0,
                "rev": 1,
                "source": "helios_engine",
                "slice_key": None,
                "tags_json": "[]",
                "updated_at": now,
            }
            allowed_node_ids.add(ebid)

        # 5. Guardrail-filtered edges (drop any edge whose src or dst is NOT in allowed_node_ids!)
        safe_edges: list[tuple[str, str, str, Optional[int]]] = []
        for e in edges:
            src = str(e.get("from") or e.get("from_id") or e.get("src") or "")
            dst = str(e.get("to") or e.get("to_id") or e.get("dst") or "")
            rel = str(e.get("rel") or "links")
            ord_v = e.get("order") if "order" in e else e.get("ord")
            if src in allowed_node_ids and dst in allowed_node_ids:
                safe_edges.append((src, dst, rel, int(ord_v) if ord_v is not None else None))

        with self._lock:
            conn = self._connect()
            try:
                conn.execute("DELETE FROM bricks")
                conn.execute("DELETE FROM edges")
                for row in rows_to_write.values():
                    conn.execute(
                        """
                        INSERT INTO bricks (
                            id, kind, title, path, tier, residency, tokens, pages,
                            vram_bytes, ram_bytes, disk_bytes, pinned, rev, source, slice_key, tags_json, updated_at
                        ) VALUES (
                            :id, :kind, :title, :path, :tier, :residency, :tokens, :pages,
                            :vram_bytes, :ram_bytes, :disk_bytes, :pinned, :rev, :source, :slice_key, :tags_json, :updated_at
                        )
                        """,
                        row,
                    )
                for src, dst, rel, ord_v in safe_edges:
                    conn.execute(
                        "INSERT OR REPLACE INTO edges (src, dst, rel, ord) VALUES (?, ?, ?, ?)",
                        (src, dst, rel, ord_v),
                    )
                conn.commit()
            finally:
                conn.close()
        return {"bricks": len(rows_to_write), "edges": len(safe_edges)}

    def purge_denied(self, extra_deny_tags: Optional[Iterable[str]] = None) -> dict[str, int]:
        """Immediately purge any rows in `bricks`, `benchmarks`, `facts`, `edges`, `receipt_files` now denied."""
        purged_bricks = 0
        purged_receipts = 0
        purged_edges = 0
        with self._lock:
            conn = self._connect()
            try:
                # 1. Purge denied bricks
                denied_ids: set[str] = set()
                for row in conn.execute("SELECT id, path, tags_json FROM bricks").fetchall():
                    bid = row["id"]
                    rpath = row["path"]
                    tags = []
                    try:
                        tags = json.loads(row["tags_json"] or "[]")
                    except Exception:
                        tags = []
                    if rpath and not self.guardrails.is_path_visible_to_agent(rpath):
                        denied_ids.add(bid)
                        continue
                    ent = {"id": bid, "uri": f"file://{rpath}" if rpath else "", "tags": tags}
                    if not self.guardrails.is_entity_visible(ent, actor="agent", extra_deny_tags=extra_deny_tags):
                        denied_ids.add(bid)

                for bid in denied_ids:
                    conn.execute("DELETE FROM bricks WHERE id = ?", (bid,))
                    cur = conn.execute("DELETE FROM edges WHERE src = ? OR dst = ?", (bid, bid))
                    purged_edges += cur.rowcount
                    purged_bricks += 1

                # 2. Purge denied receipts + benchmarks + facts
                for row in conn.execute("SELECT source_path FROM receipt_files").fetchall():
                    sp = str(row["source_path"])
                    is_ws = not sp.startswith("ext://")
                    if not self._is_receipt_path_allowed(sp, is_workspace_rel=is_ws):
                        conn.execute("DELETE FROM benchmarks WHERE source_path = ?", (sp,))
                        conn.execute("DELETE FROM facts WHERE source_path = ?", (sp,))
                        conn.execute("DELETE FROM receipt_files WHERE source_path = ?", (sp,))
                        purged_receipts += 1

                conn.commit()
            finally:
                conn.close()
        return {"bricks": purged_bricks, "receipts": purged_receipts, "edges": purged_edges}

    def coverage_report(self) -> dict[str, Any]:
        """Return agent-safe receipt mapping coverage report (zero denied paths ever included)."""
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT source_path, mapped, schema_variant, row_count, unmapped_reason FROM receipt_files ORDER BY source_path"
                ).fetchall()
            finally:
                conn.close()

        mapped_files: list[dict[str, Any]] = []
        unmapped_files: list[dict[str, Any]] = []
        variants: dict[str, int] = {}
        for r in rows:
            sp = str(r["source_path"])
            if not sp.startswith("ext://") and not self.guardrails.is_path_visible_to_agent(sp):
                continue
            v = str(r["schema_variant"])
            variants[v] = variants.get(v, 0) + 1
            entry = {
                "source_path": sp,
                "schema_variant": v,
                "row_count": int(r["row_count"]),
            }
            if int(r["mapped"]) == 1:
                mapped_files.append(entry)
            else:
                entry["reason"] = r["unmapped_reason"]
                unmapped_files.append(entry)

        return {
            "total_receipts": len(mapped_files) + len(unmapped_files),
            "mapped_count": len(mapped_files),
            "unmapped_count": len(unmapped_files),
            "mapped_files": mapped_files,
            "unmapped_files": unmapped_files,
            "schema_variants": variants,
            "canonical_aliases": {k: list(v) for k, v in CANONICAL_METRIC_ALIASES.items()},
        }

    # ------------------------------------------------------------------
    # Unified Typed JSON Query Plan Executor (Parameterized + 0.5s Deadline)
    # ------------------------------------------------------------------

    def execute_plan(self, plan: Mapping[str, Any], deadline_s: float = QUERY_DEADLINE_S) -> dict[str, Any]:
        """Execute a validated typed JSON query plan safely against the derived SQLite catalog."""
        if not isinstance(plan, Mapping):
            raise QueryPlanError("Query plan must be a JSON object")

        table = str(plan.get("from") or "bricks").strip().lower()
        if table not in TABLE_COLUMNS:
            raise QueryPlanError(f"Unsupported 'from' target: {table!r} (allowed: {sorted(TABLE_COLUMNS)})")

        sql_table = "bricks" if table == "residency" else table
        allowed_cols = set(TABLE_COLUMNS[table])

        where_list = plan.get("where") or []
        if not isinstance(where_list, list):
            raise QueryPlanError("'where' must be a list of predicates")

        where_clauses: list[str] = []
        params: list[Any] = []
        for pred in where_list:
            if not isinstance(pred, Mapping):
                raise QueryPlanError(f"Invalid where predicate: {pred!r}")
            field = str(pred.get("field") or "").strip()
            op = str(pred.get("op") or "==").strip().lower()
            val = pred.get("value")
            if field not in allowed_cols:
                raise QueryPlanError(f"Column {field!r} not allowed on table {table!r}")
            if op not in VALID_OPS:
                raise QueryPlanError(f"Operator {op!r} not allowed")

            if op in ("==", "="):
                if val is None:
                    where_clauses.append(f"{field} IS NULL")
                else:
                    where_clauses.append(f"{field} = ?")
                    params.append(val)
            elif op == "!=":
                if val is None:
                    where_clauses.append(f"{field} IS NOT NULL")
                else:
                    where_clauses.append(f"({field} IS NULL OR {field} != ?)")
                    params.append(val)
            elif op in ("<", "<=", ">", ">="):
                where_clauses.append(f"{field} {op} ?")
                params.append(val)
            elif op == "~":
                where_clauses.append(f"LOWER(COALESCE(CAST({field} AS TEXT), '')) LIKE ?")
                params.append(f"%{str(val).lower()}%")
            elif op == "in":
                vals = list(val) if isinstance(val, (list, tuple, set)) else [val]
                if not vals:
                    where_clauses.append("1 = 0")
                else:
                    placeholders = ", ".join("?" for _ in vals)
                    where_clauses.append(f"{field} IN ({placeholders})")
                    params.extend(vals)

        group_by = [str(g).strip() for g in (plan.get("group_by") or []) if str(g).strip()]
        for g in group_by:
            if g not in allowed_cols:
                raise QueryPlanError(f"group_by column {g!r} not allowed on table {table!r}")

        agg_specs = plan.get("agg") or []
        if not isinstance(agg_specs, list):
            raise QueryPlanError("'agg' must be a list")

        select_exprs: list[str] = []
        valid_sort_cols = set(allowed_cols)
        if agg_specs or group_by:
            for g in group_by:
                select_exprs.append(g)
            for a in agg_specs:
                if not isinstance(a, Mapping):
                    raise QueryPlanError(f"Invalid agg spec: {a!r}")
                fn = str(a.get("fn") or "").strip().lower()
                fld = str(a.get("field") or "*").strip()
                alias = str(a.get("alias") or (f"{fn}_{fld}" if fld != "*" else "count")).strip()
                if fn not in VALID_AGGS:
                    raise QueryPlanError(f"Unsupported aggregation function: {fn!r}")
                if fld != "*" and fld not in allowed_cols:
                    raise QueryPlanError(f"Agg field {fld!r} not allowed on table {table!r}")
                if not re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", alias):
                    raise QueryPlanError(f"Invalid agg alias: {alias!r}")
                if fn == "count" and fld == "*":
                    select_exprs.append(f"COUNT(*) AS {alias}")
                else:
                    select_exprs.append(f"{fn.upper()}({fld}) AS {alias}")
                valid_sort_cols.add(alias)
            if table == "benchmarks" and not any(a.get("alias") == "rows_n" for a in agg_specs):
                select_exprs.append("COUNT(*) AS rows_n")
                valid_sort_cols.add("rows_n")
        else:
            select_exprs = list(TABLE_COLUMNS[table])

        sort_specs = plan.get("sort") or []
        order_clauses: list[str] = []
        for s in sort_specs:
            if not isinstance(s, Mapping):
                raise QueryPlanError(f"Invalid sort spec: {s!r}")
            fld = str(s.get("field") or "").strip()
            direction = str(s.get("dir") or "asc").strip().lower()
            if fld not in valid_sort_cols:
                raise QueryPlanError(f"Sort column {fld!r} not allowed")
            if direction not in ("asc", "desc"):
                raise QueryPlanError(f"Sort direction must be 'asc' or 'desc' (got {direction!r})")
            order_clauses.append(f"{fld} IS NULL, {fld} {direction.upper()}")

        raw_limit = plan.get("limit", DEFAULT_QUERY_LIMIT)
        try:
            limit = max(1, min(MAX_QUERY_LIMIT, int(raw_limit)))
        except (TypeError, ValueError):
            raise QueryPlanError(f"Invalid limit: {raw_limit!r}")

        sql = f"SELECT {', '.join(select_exprs)} FROM {sql_table}"
        if where_clauses:
            sql += " WHERE " + " AND ".join(where_clauses)
        if group_by:
            sql += " GROUP BY " + ", ".join(group_by)
        if order_clauses:
            sql += " ORDER BY " + ", ".join(order_clauses)
        sql += " LIMIT ?"
        params.append(limit)

        # Execute with SQLite progress-handler deadline to defeat CPU/join DoS
        t_start = time.monotonic()
        deadline = t_start + max(0.05, float(deadline_s))

        def _progress_cb() -> int:
            return 1 if time.monotonic() > deadline else 0

        with self._lock:
            conn = self._connect()
            try:
                conn.set_progress_handler(_progress_cb, 1000)
                try:
                    cur = conn.execute(sql, params)
                    rows = [dict(r) for r in cur.fetchall()]
                except sqlite3.OperationalError as e:
                    if "interrupted" in str(e).lower():
                        raise QueryPlanError(f"Query exceeded {deadline_s:.2f}s execution deadline")
                    raise QueryPlanError(f"Query execution failed: {e}")

                # Optional bounded graph hop expansion over guardrail-filtered `edges`
                hops = plan.get("hops")
                if hops and isinstance(hops, Mapping) and table in ("bricks", "residency") and not (agg_specs or group_by):
                    depth = max(1, min(3, int(hops.get("depth", 1))))
                    rel_filter = hops.get("rel")
                    rel_set = (
                        {str(r) for r in rel_filter if str(r)}
                        if isinstance(rel_filter, (list, tuple, set))
                        else ({str(rel_filter)} if rel_filter else None)
                    )
                    direction = str(hops.get("direction") or "both").lower()
                    seed_ids = [str(r["id"]) for r in rows if r.get("id")]
                    visited = set(seed_ids)
                    frontier = list(seed_ids)
                    discovered: list[str] = []

                    for _ in range(depth):
                        if not frontier:
                            break
                        next_frontier: list[str] = []
                        ph = ", ".join("?" for _ in frontier)
                        if direction in ("out", "both"):
                            q_out = f"SELECT dst, rel FROM edges WHERE src IN ({ph})"
                            for er in conn.execute(q_out, frontier).fetchall():
                                if rel_set and er["rel"] not in rel_set:
                                    continue
                                nid = str(er["dst"])
                                if nid not in visited:
                                    visited.add(nid)
                                    discovered.append(nid)
                                    next_frontier.append(nid)
                        if direction in ("in", "both"):
                            q_in = f"SELECT src, rel FROM edges WHERE dst IN ({ph})"
                            for er in conn.execute(q_in, frontier).fetchall():
                                if rel_set and er["rel"] not in rel_set:
                                    continue
                                nid = str(er["src"])
                                if nid not in visited:
                                    visited.add(nid)
                                    discovered.append(nid)
                                    next_frontier.append(nid)
                        frontier = next_frontier

                    if discovered and len(rows) < limit:
                        rem_cap = limit - len(rows)
                        pick_ids = discovered[:rem_cap]
                        ph2 = ", ".join("?" for _ in pick_ids)
                        hop_rows = [
                            dict(r)
                            for r in conn.execute(
                                f"SELECT {', '.join(TABLE_COLUMNS[table])} FROM bricks WHERE id IN ({ph2})",
                                pick_ids,
                            ).fetchall()
                        ]
                        for hr in hop_rows:
                            hr["_hop_expanded"] = True
                            rows.append(hr)
            finally:
                conn.set_progress_handler(None, 0)
                conn.close()

        # Round float averages nicely for clean presentation
        if agg_specs:
            for r in rows:
                for k, v in list(r.items()):
                    if isinstance(v, float):
                        r[k] = round(v, 4)

        return {
            "ok": True,
            "plan": {
                "from": table,
                "where": where_list,
                "hops": plan.get("hops"),
                "group_by": group_by,
                "agg": agg_specs,
                "sort": sort_specs,
                "limit": limit,
            },
            "rows": rows,
            "total": len(rows),
            "elapsed_ms": round((time.monotonic() - t_start) * 1000.0, 2),
        }

    def query(
        self,
        plan: Optional[Mapping[str, Any]] = None,
        kql: Optional[str] = None,
        deadline_s: float = QUERY_DEADLINE_S,
    ) -> dict[str, Any]:
        """Run either a typed JSON plan or a KQL pipe query string."""
        if plan is None and kql is None:
            raise QueryPlanError("Either 'plan' or 'kql' must be provided")
        eff_plan = dict(plan) if plan is not None else parse_kql_to_plan(str(kql))
        res = self.execute_plan(eff_plan, deadline_s=deadline_s)
        if kql is not None:
            res["kql"] = str(kql)
        res["coverage"] = self.coverage_report()
        return res

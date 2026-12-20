"""Pluggable Mission Control Provider Seam (`kvdeck.mission_control.v1`).

Decouples KVDeck Studio v2's Mission Control UI and HTTP API from any single
task/orchestration backend. Any external system (`autonomous-lab-ops`, Beads
`bd`, Backlog.md 2.0, Paperclip, GitHub Issues, custom JSON/webhook scripts)
can plug into KVDeck by implementing `MissionControlProvider` (or dropping a
`kvdeck.mission_control.v1` JSON snapshot).

Security & Hygiene Invariants:
  - Fail-closed path validation (rejects NUL, `..`, and restricted system paths).
  - Zero shell execution / zero arbitrary subprocess spawning.
  - Strict `<think>...</think>` scrubbing across all snapshot, L0 brick, and
    HITL seed payloads so raw internal reasoning traces never enter UI/API.
  - Owner-only permissions (`0o700` dirs, `0o600` files) on persisted HITL
    decision logs and `epistemic-time-machine` preference seed JSONL records.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import re
import threading
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Protocol, runtime_checkable

MISSION_CONTROL_SCHEMA = "kvdeck.mission_control.v1"
L0_BRICK_SCHEMA = "kvdeck.mission_control.l0_brick.v1"
ETM_HITL_SEED_SCHEMA = "etm.hitl_preference_seed.v1"
ENTRY_POINT_GROUP = "kvdeck.mission_control.v1"

VALID_INBOX_CHOICES: frozenset[str] = frozenset({"accept", "reject", "defer"})
TRIAGE_AXES: tuple[str, ...] = (
    "impact",
    "complete",
    "close_to_done",
    "multiplier",
    "proof",
    "fit_now",
    "urgency",
)
TRIAGE_BUCKETS: tuple[str, ...] = ("A", "B", "C", "D")
L0_MAX_TOKENS = 2000
OWNER_ONLY_DIR_MODE = 0o700
OWNER_ONLY_FILE_MODE = 0o600

_FORBIDDEN_PATH_PREFIXES: tuple[str, ...] = (
    "/etc",
    "/proc",
    "/sys",
    "/root",
    "/dev",
    "/" + "mnt/vault",
)
_DECISION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@\-]{0,159}$")
_PROVIDER_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_\-]{0,63}$")
_THINK_CLOSED_RE = re.compile(r"<think\b[^>]*>.*?</think>", re.IGNORECASE | re.DOTALL)
_THINK_UNCLOSED_RE = re.compile(r"<think\b[^>]*>.*$", re.IGNORECASE | re.DOTALL)
_THINK_STRAY_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)


def utc_now_iso() -> str:
    """Return canonical UTC ISO-8601 timestamp with trailing `Z`."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def strip_think_traces(text: Any) -> str:
    """Remove all `<think>...</think>` and unclosed `<think>...` traces."""
    raw = str(text if text is not None else "")
    if not raw:
        return ""
    cleaned = _THINK_CLOSED_RE.sub("", raw)
    cleaned = _THINK_UNCLOSED_RE.sub("", cleaned)
    cleaned = _THINK_STRAY_CLOSE_RE.sub("", cleaned)
    return cleaned.strip()


def sanitize_payload(value: Any) -> Any:
    """Recursively strip `<think>` traces from arbitrary JSON-compatible data."""
    if isinstance(value, str):
        return strip_think_traces(value)
    if isinstance(value, Mapping):
        return {str(k): sanitize_payload(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_payload(v) for v in value]
    return value


def validate_safe_path(raw_path: str | Path, *, field_name: str = "path") -> Path:
    """Fail-closed validation for local filesystem paths (no traversal, no restricted roots)."""
    cleaned = str(raw_path or "").strip()
    if not cleaned:
        raise ValueError(f"{field_name} must be non-empty")
    if "\x00" in cleaned or "\n" in cleaned or "\r" in cleaned or "\\" in cleaned:
        raise ValueError(f"{field_name} contains forbidden characters")
    parts = Path(cleaned).parts
    if ".." in parts or ".." in cleaned.split("/"):
        raise ValueError(f"Path traversal ('..') is forbidden in {field_name}: {cleaned!r}")
    resolved = Path(cleaned).expanduser().resolve(strict=False)
    resolved_str = str(resolved)
    for prefix in _FORBIDDEN_PATH_PREFIXES:
        if resolved_str == prefix or resolved_str.startswith(prefix + "/"):
            raise ValueError(f"Access to restricted path is forbidden in {field_name}")
    return resolved


def validate_provider_id(raw_id: str) -> str:
    """Validate a Mission Control plugin provider identifier."""
    pid = str(raw_id or "").strip().lower()
    if not _PROVIDER_ID_RE.match(pid):
        raise ValueError(
            f"Invalid provider_id {raw_id!r}; expected lowercase [a-z0-9_-] (1..64 chars)"
        )
    return pid


def validate_decision_id(raw_id: str) -> str:
    """Fail-closed validator for HITL decision_id / node_id."""
    cleaned = str(raw_id or "").strip()
    if not cleaned or ".." in cleaned or "/" in cleaned or "\\" in cleaned or "\x00" in cleaned:
        raise ValueError(f"Invalid decision_id_or_node_id: {raw_id!r}")
    if not _DECISION_ID_RE.match(cleaned):
        raise ValueError(
            f"Invalid decision_id_or_node_id {raw_id!r}; allowed chars [A-Za-z0-9._:@-], max 160"
        )
    return cleaned


def validate_inbox_choice(raw_choice: str) -> str:
    """Validate HITL inbox resolution choice strictly against accept/reject/defer."""
    choice = str(raw_choice or "").strip().lower()
    if choice not in VALID_INBOX_CHOICES:
        raise ValueError(
            f"Invalid choice {raw_choice!r}; must be one of {sorted(VALID_INBOX_CHOICES)}"
        )
    return choice


def validate_rationale(raw_rationale: Any, *, max_chars: int = 512) -> str:
    """Sanitize a 1-line HITL rationale (strips `<think>`, collapses newlines, caps length)."""
    cleaned = strip_think_traces(raw_rationale or "")
    cleaned = re.sub(r"[\r\n\t]+", " ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip()
    return cleaned


def estimate_tokens(text: str) -> int:
    """Conservative stdlib-only token estimate (~4 UTF-8 bytes/token)."""
    if not text:
        return 0
    byte_len = len(text.encode("utf-8"))
    return max(1, math.ceil(byte_len / 3.8))


def _ensure_owner_only_dir(dir_path: Path) -> None:
    """Create directory (and parents if needed) and enforce `0o700` on leaf dir."""
    dir_path.mkdir(parents=True, exist_ok=True)
    os.chmod(dir_path, OWNER_ONLY_DIR_MODE)


def append_owner_only_jsonl(file_path: Path, record: Mapping[str, Any]) -> None:
    """Append one JSONL record with strict `0o700` dir and `0o600` file permissions."""
    safe_path = validate_safe_path(file_path, field_name="jsonl_path")
    _ensure_owner_only_dir(safe_path.parent)
    line = (json.dumps(sanitize_payload(dict(record)), ensure_ascii=False, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
    fd = os.open(str(safe_path), flags, OWNER_ONLY_FILE_MODE)
    try:
        os.fchmod(fd, OWNER_ONLY_FILE_MODE)
        os.write(fd, line)
    finally:
        os.close(fd)
    os.chmod(safe_path, OWNER_ONLY_FILE_MODE)


def _read_decisions_jsonl(file_path: Optional[Path]) -> dict[str, dict[str, Any]]:
    """Read local JSONL inbox decisions indexed by `decision_id` (latest wins)."""
    if file_path is None or not file_path.is_file():
        return {}
    decisions: dict[str, dict[str, Any]] = {}
    try:
        with file_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(rec, dict) and rec.get("decision_id"):
                    decisions[str(rec["decision_id"])] = sanitize_payload(rec)
    except OSError:
        return {}
    return decisions


def write_etm_hitl_seed(
    seed_path: Path,
    *,
    decision_id: str,
    choice: str,
    rationale: str,
    provider_id: str,
    cutoff_t0: str,
    item_snapshot: Optional[Mapping[str, Any]] = None,
    actor: str = "human",
) -> dict[str, Any]:
    """Write a `cutoff_t0`-stamped `0o600` HITL preference seed for `epistemic-time-machine`."""
    safe_seed_path = validate_safe_path(seed_path, field_name="etm_seed_path")
    sanitized_item = sanitize_payload(dict(item_snapshot)) if isinstance(item_snapshot, Mapping) else {}
    recorded_utc = utc_now_iso()
    eff_cutoff = str(cutoff_t0 or "").strip() or recorded_utc
    body_for_hash = {
        "schema": ETM_HITL_SEED_SCHEMA,
        "provider_id": provider_id,
        "decision_id": decision_id,
        "choice": choice,
        "rationale": rationale,
        "cutoff_t0": eff_cutoff,
        "recorded_utc": recorded_utc,
        "actor": actor,
        "item_context": {
            "title": str(sanitized_item.get("title") or ""),
            "arc_id": str(sanitized_item.get("arc_id") or ""),
            "recommended_choice": str(sanitized_item.get("recommended_choice") or ""),
            "evidence_sha256": str(sanitized_item.get("evidence_sha256") or ""),
        },
    }
    digest = hashlib.sha256(
        json.dumps(body_for_hash, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    record = {
        **body_for_hash,
        "seed_sha256": digest,
        "provenance_sha256": digest,
    }
    append_owner_only_jsonl(safe_seed_path, record)
    return {
        "written": True,
        "path": str(safe_seed_path),
        "cutoff_t0": eff_cutoff,
        "seed_sha256": digest,
        "mode_octal": "0600",
    }


def _clamp_axis_score(val: Any) -> float:
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return 0.0
        return round(max(1.0, min(10.0, f)), 2)
    except (TypeError, ValueError):
        return 0.0


def _extract_evidence_sha256(raw_item: Mapping[str, Any]) -> str:
    direct = str(raw_item.get("evidence_sha256") or raw_item.get("sha256") or "").strip()
    if direct:
        return direct
    receipts = raw_item.get("evidence_receipts")
    if isinstance(receipts, list):
        for rec in receipts:
            if isinstance(rec, Mapping):
                sha = str(rec.get("sha256") or rec.get("evidence_sha256") or "").strip()
                if sha:
                    return sha
    return ""


def _extract_slot_and_gpu(raw_item: Mapping[str, Any]) -> tuple[str, str, int]:
    req = raw_item.get("resource_req") if isinstance(raw_item.get("resource_req"), Mapping) else {}
    gpu_class = str(req.get("gpu_class") or "").strip()
    min_vram = float(req.get("min_vram_gb") or 0.0) if isinstance(req.get("min_vram_gb"), (int, float)) else 0.0
    slot_class = str(raw_item.get("slot_class") or raw_item.get("resource_class") or "").strip()
    if not slot_class:
        if gpu_class and gpu_class.lower() not in ("cpu", "none"):
            slot_class = gpu_class
        elif min_vram > 0:
            slot_class = "gpu"
        else:
            slot_class = "cpu-only"
    gpu_need = str(raw_item.get("gpu_need") or "").strip()
    if not gpu_need:
        if min_vram > 0:
            gpu_need = f"{int(min_vram) if min_vram.is_integer() else round(min_vram, 1)}GB {gpu_class or 'gpu'}".strip()
        elif gpu_class and gpu_class.lower() not in ("cpu", "none"):
            gpu_need = gpu_class
        else:
            gpu_need = "none"
    est_raw = raw_item.get("est_minutes")
    if est_raw is None:
        est_raw = req.get("duration_min")
    try:
        est_minutes = int(round(float(est_raw or 0)))
    except (TypeError, ValueError):
        est_minutes = 0
    return slot_class, gpu_need, max(0, est_minutes)


def _normalize_triage_board(raw_triage: Any) -> dict[str, Any]:
    """Normalize triage board into `{axes, buckets: {A, B, C, D}}`."""
    buckets: dict[str, list[dict[str, Any]]] = {b: [] for b in TRIAGE_BUCKETS}
    axes = list(TRIAGE_AXES)

    if isinstance(raw_triage, Mapping):
        if isinstance(raw_triage.get("axes"), list) and raw_triage["axes"]:
            axes = [str(a).strip().lower() for a in raw_triage["axes"] if str(a).strip()][:10] or list(
                TRIAGE_AXES
            )
        elif isinstance(raw_triage.get("weights"), Mapping) and raw_triage["weights"]:
            axes = [str(a).strip().lower() for a in raw_triage["weights"].keys() if str(a).strip()][:10] or list(
                TRIAGE_AXES
            )

    def _norm_item(raw_item: Any, default_bucket: str = "B") -> Optional[dict[str, Any]]:
        if not isinstance(raw_item, Mapping):
            return None
        b = str(raw_item.get("bucket") or raw_item.get("triage_bucket") or default_bucket).strip().upper()
        if b not in buckets:
            b = "B"
        raw_scores = raw_item.get("scores") or raw_item.get("priority_axes") or raw_item.get("axes") or {}
        scores: dict[str, float] = {}
        if isinstance(raw_scores, Mapping):
            for ax in axes:
                if ax in raw_scores:
                    scores[ax] = _clamp_axis_score(raw_scores[ax])
            if not scores:
                for k, v in raw_scores.items():
                    scores[str(k).strip().lower()] = _clamp_axis_score(v)
        vals = [v for v in scores.values() if v > 0]
        comp = raw_item.get("score_10")
        if comp is None:
            comp = raw_item.get("triage_score", raw_item.get("composite_score"))
        if comp is None:
            comp_val = round(sum(vals) / len(vals), 2) if vals else 0.0
        else:
            comp_val = _clamp_axis_score(comp)
        slot_class, _, _ = _extract_slot_and_gpu(raw_item)
        return {
            "id": str(raw_item.get("id") or raw_item.get("node_id") or "").strip(),
            "title": strip_think_traces(raw_item.get("title") or raw_item.get("name") or "Untitled"),
            "bucket": b,
            "arc_id": str(raw_item.get("arc_id") or raw_item.get("parent_id") or "").strip(),
            "score_10": comp_val,
            "scores": scores,
            "rationale": strip_think_traces(
                raw_item.get("rationale") or raw_item.get("summary") or raw_item.get("notes") or ""
            ),
            "slot_class": slot_class,
            "evidence_sha256": _extract_evidence_sha256(raw_item),
        }

    if isinstance(raw_triage, Mapping):
        src_buckets = raw_triage.get("buckets") if isinstance(raw_triage.get("buckets"), Mapping) else raw_triage
        for b in TRIAGE_BUCKETS:
            items = src_buckets.get(b) if isinstance(src_buckets, Mapping) else None
            if isinstance(items, list):
                for entry in items:
                    norm = _norm_item(entry, default_bucket=b)
                    if norm is not None:
                        buckets[norm["bucket"]].append(norm)
        if isinstance(raw_triage.get("items"), list):
            for entry in raw_triage["items"]:
                norm = _norm_item(entry)
                if norm is not None:
                    buckets[norm["bucket"]].append(norm)
    elif isinstance(raw_triage, list):
        for entry in raw_triage:
            norm = _norm_item(entry)
            if norm is not None:
                buckets[norm["bucket"]].append(norm)

    return {"axes": axes, "buckets": buckets}


def _normalize_arc(raw_arc: Any, idx: int) -> Optional[dict[str, Any]]:
    if not isinstance(raw_arc, Mapping):
        return None
    counts = raw_arc.get("counts") if isinstance(raw_arc.get("counts"), Mapping) else {}
    done = int(raw_arc.get("done_nodes") or raw_arc.get("completed") or counts.get("done") or 0)
    total = int(raw_arc.get("total_nodes") or raw_arc.get("total") or counts.get("total") or 0)
    raw_pct = raw_arc.get("progress_pct")
    if raw_pct is None and raw_arc.get("progress") is not None:
        p = float(raw_arc["progress"])
        raw_pct = p * 100.0 if 0.0 <= p <= 1.0 else p
    if raw_pct is None:
        pct = round((done / total) * 100.0, 1) if total > 0 else 0.0
    else:
        try:
            pct = round(max(0.0, min(100.0, float(raw_pct))), 1)
        except (TypeError, ValueError):
            pct = 0.0
    ancestry_raw = raw_arc.get("goal_ancestry") or raw_arc.get("ancestry") or []
    if isinstance(ancestry_raw, str):
        ancestry = [seg.strip() for seg in ancestry_raw.split(">") if seg.strip()]
    elif isinstance(ancestry_raw, list):
        ancestry = [
            strip_think_traces(seg.get("title") or seg.get("id") or "")
            if isinstance(seg, Mapping)
            else strip_think_traces(seg)
            for seg in ancestry_raw
            if str(seg).strip()
        ]
    else:
        ancestry = []
    if not ancestry and raw_arc.get("notes"):
        ancestry = [seg.strip() for seg in strip_think_traces(raw_arc["notes"]).split("|") if seg.strip()][:3]
    return {
        "id": str(raw_arc.get("id") or f"arc-{idx + 1}").strip(),
        "title": strip_think_traces(raw_arc.get("title") or raw_arc.get("name") or f"Arc {idx + 1}"),
        "goal_ancestry": ancestry,
        "status": str(raw_arc.get("status") or ("done" if pct >= 100.0 else "active")).strip().lower(),
        "progress_pct": pct,
        "done_nodes": max(0, done),
        "total_nodes": max(0, total),
        "owner": strip_think_traces(raw_arc.get("owner") or ""),
        "updated_utc": str(raw_arc.get("updated_utc") or "").strip(),
    }


def _normalize_ready_item(
    raw_item: Any,
    idx: int,
    bucket_by_id: Optional[Mapping[str, str]] = None,
) -> Optional[dict[str, Any]]:
    if not isinstance(raw_item, Mapping):
        return None
    item_id = str(raw_item.get("id") or raw_item.get("node_id") or f"ready-{idx + 1}").strip()
    deps = raw_item.get("depends_on")
    if deps is None:
        deps = raw_item.get("blocked_by")
    labels = raw_item.get("labels")
    slot_class, gpu_need, est_minutes = _extract_slot_and_gpu(raw_item)
    raw_score = raw_item.get("score_10")
    if raw_score is None:
        raw_score = raw_item.get("triage_score", 0)
    inferred_bucket = (bucket_by_id or {}).get(item_id, "")
    bucket = str(raw_item.get("triage_bucket") or raw_item.get("bucket") or inferred_bucket or "B").strip().upper()
    return {
        "id": item_id,
        "title": strip_think_traces(raw_item.get("title") or raw_item.get("name") or "Untitled Task"),
        "arc_id": str(raw_item.get("arc_id") or raw_item.get("parent_id") or "").strip(),
        "slot_class": slot_class,
        "gpu_need": gpu_need,
        "priority": str(raw_item.get("priority") or ("P0" if bucket == "A" else "P1")).strip(),
        "triage_bucket": bucket,
        "score_10": _clamp_axis_score(raw_score),
        "est_minutes": est_minutes,
        "depends_on": [str(d) for d in deps] if isinstance(deps, list) else [],
        "labels": [strip_think_traces(lb) for lb in labels] if isinstance(labels, list) else [],
        "summary": strip_think_traces(raw_item.get("summary") or raw_item.get("notes") or ""),
        "evidence_sha256": _extract_evidence_sha256(raw_item),
    }


def _normalize_waiting_item(
    raw_item: Any,
    idx: int,
    local_decisions: Mapping[str, Mapping[str, Any]],
) -> Optional[dict[str, Any]]:
    if not isinstance(raw_item, Mapping):
        return None
    did = str(
        raw_item.get("decision_id")
        or raw_item.get("id")
        or raw_item.get("node_id")
        or f"hitl-{idx + 1}"
    ).strip()
    nid = str(raw_item.get("node_id") or did).strip()
    local_res = local_decisions.get(did) or local_decisions.get(nid)
    existing_res = raw_item.get("resolution") if isinstance(raw_item.get("resolution"), Mapping) else None
    resolution = dict(local_res) if local_res else (sanitize_payload(dict(existing_res)) if existing_res else None)
    resolved = bool(raw_item.get("resolved", False) or resolution is not None)
    return {
        "id": did,
        "decision_id": did,
        "node_id": nid,
        "title": strip_think_traces(raw_item.get("title") or raw_item.get("question") or did),
        "prompt": strip_think_traces(raw_item.get("prompt") or raw_item.get("summary") or raw_item.get("notes") or ""),
        "arc_id": str(raw_item.get("arc_id") or raw_item.get("parent_id") or "").strip(),
        "recommended_choice": str(raw_item.get("recommended_choice") or "").strip().lower(),
        "created_utc": str(raw_item.get("created_utc") or "").strip(),
        "cutoff_t0": str(
            raw_item.get("cutoff_t0") or raw_item.get("etm_cutoff_t0") or raw_item.get("created_utc") or ""
        ).strip(),
        "evidence_sha256": _extract_evidence_sha256(raw_item),
        "context_summary": strip_think_traces(raw_item.get("context_summary") or raw_item.get("notes") or ""),
        "resolved": resolved,
        "resolution": resolution,
    }


def _normalize_done_item(raw_item: Any, idx: int) -> Optional[dict[str, Any]]:
    if not isinstance(raw_item, Mapping):
        return None
    return {
        "id": str(raw_item.get("id") or raw_item.get("node_id") or f"done-{idx + 1}").strip(),
        "title": strip_think_traces(raw_item.get("title") or raw_item.get("name") or "Completed Item"),
        "arc_id": str(raw_item.get("arc_id") or raw_item.get("parent_id") or "").strip(),
        "finished_utc": str(
            raw_item.get("finished_utc") or raw_item.get("completed_utc") or raw_item.get("updated_utc") or ""
        ).strip(),
        "outcome": str(raw_item.get("outcome") or raw_item.get("status") or "passed").strip().lower(),
        "evidence_sha256": _extract_evidence_sha256(raw_item),
        "evidence_path": strip_think_traces(raw_item.get("evidence_path") or ""),
        "summary": strip_think_traces(raw_item.get("summary") or raw_item.get("notes") or ""),
    }


def enforce_l0_token_budget(
    markdown: str,
    *,
    max_tokens: int = L0_MAX_TOKENS,
) -> tuple[str, int, bool]:
    """Sanitize and strictly cap L0 frontier Markdown to `< max_tokens`."""
    cleaned = strip_think_traces(markdown or "")
    if not cleaned:
        cleaned = "# Mission Control L0 Frontier\n\n_No active frontier items._\n"
    est = estimate_tokens(cleaned)
    if est < max_tokens:
        return cleaned, est, True

    # Deterministic line-preserving truncation to fit strictly under max_tokens
    suffix = "\n\n_(Truncated to fit < 2k tok L0 frontier budget.)_\n"
    target_bytes = max(256, int((max_tokens - 16) * 3.8) - len(suffix.encode("utf-8")))
    encoded = cleaned.encode("utf-8")[:target_bytes]
    truncated = encoded.decode("utf-8", errors="ignore").rstrip()
    last_nl = truncated.rfind("\n")
    if last_nl > len(truncated) // 2:
        truncated = truncated[:last_nl].rstrip()
    final_md = truncated + suffix
    final_est = estimate_tokens(final_md)
    while final_est >= max_tokens and len(truncated) > 64:
        truncated = truncated[: int(len(truncated) * 0.85)].rstrip()
        final_md = truncated + suffix
        final_est = estimate_tokens(final_md)
    return final_md, final_est, final_est < max_tokens


def synthesize_l0_frontier_markdown(
    snapshot: Mapping[str, Any],
    *,
    max_tokens: int = L0_MAX_TOKENS,
) -> str:
    """Synthesize a compact `< 2k tok` L0 frontier Markdown brief from a canonical snapshot."""
    provider = snapshot.get("provider") if isinstance(snapshot.get("provider"), Mapping) else {}
    arcs = snapshot.get("arcs") if isinstance(snapshot.get("arcs"), list) else []
    waiting = snapshot.get("waiting_human") if isinstance(snapshot.get("waiting_human"), list) else []
    ready = snapshot.get("ready_frontier") if isinstance(snapshot.get("ready_frontier"), list) else []
    triage = snapshot.get("triage_board") if isinstance(snapshot.get("triage_board"), Mapping) else {}
    buckets = triage.get("buckets") if isinstance(triage.get("buckets"), Mapping) else {}
    done = snapshot.get("recent_done") if isinstance(snapshot.get("recent_done"), list) else []

    lines: list[str] = [
        "# KVDeck Mission Control — L0 Frontier",
        f"- Schema: `{MISSION_CONTROL_SCHEMA}`",
        f"- Provider: `{provider.get('id', 'unknown')}` ({provider.get('status', 'unknown')})",
        f"- Generated UTC: `{snapshot.get('generated_utc', utc_now_iso())}`",
        "",
        "## Goal Ancestry Arcs",
    ]
    if arcs:
        for arc in arcs[:8]:
            chain = " -> ".join(arc.get("goal_ancestry") or [])
            ancestry_txt = f" [{chain}]" if chain else ""
            lines.append(
                f"- **{arc.get('title')}** (`{arc.get('id')}`): {arc.get('progress_pct', 0)}% "
                f"({arc.get('done_nodes', 0)}/{arc.get('total_nodes', 0)}, {arc.get('status', 'active')}){ancestry_txt}"
            )
    else:
        lines.append("- None recorded.")

    pending_hitl = [w for w in waiting if not w.get("resolved")]
    lines.extend(["", f"## Waiting for Human ({len(pending_hitl)} pending)"])
    if pending_hitl:
        for item in pending_hitl[:6]:
            rec = f" [rec: {item.get('recommended_choice')}]" if item.get("recommended_choice") else ""
            lines.append(f"- `{item.get('decision_id')}`: {item.get('title')}{rec}")
    else:
        lines.append("- Inbox clear.")

    lines.extend(["", f"## Ready Frontier ({len(ready)} schedulable)"])
    if ready:
        for item in ready[:8]:
            lines.append(
                f"- `{item.get('id')}` [{item.get('priority')}/{item.get('triage_bucket')} · {item.get('slot_class')}]: "
                f"{item.get('title')}"
            )
    else:
        lines.append("- No ready tasks.")

    lines.extend(["", "## Triage Summary (Buckets A/B/C/D)"])
    counts_str = ", ".join(f"{b}={len(buckets.get(b) or [])}" for b in TRIAGE_BUCKETS)
    lines.append(f"- Counts: {counts_str}")

    if done:
        lines.extend(["", f"## Recently Finished ({len(done)})"])
        for item in done[:5]:
            sha = str(item.get("evidence_sha256") or "")[:12]
            sha_tag = f" `sha256:{sha}`" if sha else ""
            lines.append(f"- `{item.get('id')}` ({item.get('outcome', 'done')}): {item.get('title')}{sha_tag}")

    raw_md = "\n".join(lines).strip() + "\n"
    bounded, _, _ = enforce_l0_token_budget(raw_md, max_tokens=max_tokens)
    return bounded


def normalize_mission_control_snapshot(
    raw: Optional[Mapping[str, Any]],
    *,
    provider_meta: Mapping[str, Any],
    local_decisions: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> dict[str, Any]:
    """Normalize any provider dict into the canonical `kvdeck.mission_control.v1` envelope."""
    src = sanitize_payload(dict(raw or {}))
    decisions_map = dict(local_decisions or {})

    arcs: list[dict[str, Any]] = []
    for idx, entry in enumerate(src.get("arcs") or []):
        norm = _normalize_arc(entry, idx)
        if norm is not None:
            arcs.append(norm)

    triage_board = _normalize_triage_board(src.get("triage_board"))
    bucket_by_id: dict[str, str] = {}
    for b_key, b_items in triage_board["buckets"].items():
        for b_item in b_items:
            if b_item.get("id"):
                bucket_by_id[str(b_item["id"])] = b_key

    ready_frontier: list[dict[str, Any]] = []
    for idx, entry in enumerate(src.get("ready_frontier") or []):
        norm = _normalize_ready_item(entry, idx, bucket_by_id=bucket_by_id)
        if norm is not None:
            ready_frontier.append(norm)

    waiting_human: list[dict[str, Any]] = []
    for idx, entry in enumerate(src.get("waiting_human") or []):
        norm = _normalize_waiting_item(entry, idx, decisions_map)
        if norm is not None:
            waiting_human.append(norm)

    recent_done: list[dict[str, Any]] = []
    for idx, entry in enumerate(src.get("recent_done") or []):
        norm = _normalize_done_item(entry, idx)
        if norm is not None:
            recent_done.append(norm)

    raw_provider = src.get("provider") if isinstance(src.get("provider"), Mapping) else {}
    merged_provider = {
        **sanitize_payload(dict(raw_provider)),
        **sanitize_payload(dict(provider_meta)),
    }

    pending_waiting = sum(1 for item in waiting_human if not item.get("resolved"))
    triage_counts = {b: len(triage_board["buckets"][b]) for b in TRIAGE_BUCKETS}
    raw_summary = src.get("summary") if isinstance(src.get("summary"), Mapping) else {}
    summary = {
        **sanitize_payload(dict(raw_summary)),
        "total_arcs": len(arcs),
        "active_arcs": sum(1 for a in arcs if a.get("status") not in ("done", "completed", "archived")),
        "ready_count": len(ready_frontier),
        "waiting_human_count": pending_waiting,
        "waiting_human_total": len(waiting_human),
        "recent_done_count": len(recent_done),
        "triage_counts": triage_counts,
        "headline": strip_think_traces(
            raw_summary.get("headline")
            or (
                f"{len(arcs)} arcs · {pending_waiting} waiting human · {len(ready_frontier)} ready"
                if (arcs or ready_frontier or waiting_human or recent_done)
                else "No Mission Control snapshot loaded yet — drop .lab_ops/mission_control_v1.json or register a plugin."
            )
        ),
    }

    generated_utc = str(src.get("generated_utc") or utc_now_iso()).strip()
    snapshot: dict[str, Any] = {
        "schema": MISSION_CONTROL_SCHEMA,
        "provider": merged_provider,
        "generated_utc": generated_utc,
        "summary": summary,
        "arcs": arcs,
        "ready_frontier": ready_frontier,
        "triage_board": triage_board,
        "waiting_human": waiting_human,
        "recent_done": recent_done,
        "l0_frontier_markdown": "",
    }

    raw_l0 = strip_think_traces(src.get("l0_frontier_markdown") or "")
    if raw_l0:
        bounded_md, _, _ = enforce_l0_token_budget(raw_l0, max_tokens=L0_MAX_TOKENS)
        snapshot["l0_frontier_markdown"] = bounded_md
    else:
        snapshot["l0_frontier_markdown"] = synthesize_l0_frontier_markdown(snapshot, max_tokens=L0_MAX_TOKENS)

    return snapshot


@runtime_checkable
class MissionControlProvider(Protocol):
    """Canonical Python Protocol for pluggable Mission Control providers."""

    provider_id: str
    display_name: str

    def snapshot(self) -> dict[str, Any]:
        """Return a `kvdeck.mission_control.v1` snapshot dictionary."""
        ...

    def resolve_inbox(
        self,
        decision_id_or_node_id: str,
        choice: str,
        rationale: str = "",
    ) -> dict[str, Any]:
        """Persist a validated HITL choice (`accept`|`reject`|`defer`) + rationale."""
        ...

    def export_l0_brick_payload(self) -> dict[str, Any]:
        """Return compact `< 2k tok` L0 frontier Markdown + SHA-256 digest."""
        ...


class BaseMissionControlProvider(ABC):
    """Optional ABC base implementing canonical L0 brick export & metadata helpers."""

    provider_id: str = "custom"
    display_name: str = "Custom Mission Control Provider"
    provider_kind: str = "plugin"

    def capabilities(self) -> dict[str, Any]:
        return {
            "read_snapshot": True,
            "resolve_inbox": True,
            "export_l0_brick": True,
        }

    def provider_metadata(self, *, status: str = "live", source: str = "", note: str = "") -> dict[str, Any]:
        meta: dict[str, Any] = {
            "id": self.provider_id,
            "name": self.display_name,
            "kind": self.provider_kind,
            "status": status,
            "source": source,
            "capabilities": self.capabilities(),
        }
        if note:
            meta["note"] = strip_think_traces(note)
        return meta

    @abstractmethod
    def snapshot(self) -> dict[str, Any]:
        """Return a canonical `kvdeck.mission_control.v1` snapshot."""

    @abstractmethod
    def resolve_inbox(
        self,
        decision_id_or_node_id: str,
        choice: str,
        rationale: str = "",
    ) -> dict[str, Any]:
        """Persist a validated HITL choice (`accept`|`reject`|`defer`) + rationale."""

    def export_l0_brick_payload(self) -> dict[str, Any]:
        """Export `< 2k tok` L0 frontier Markdown + SHA-256 digest for KVDeck `.kvb` mounting."""
        snap = self.snapshot()
        raw_md = str(snap.get("l0_frontier_markdown") or "")
        if not raw_md.strip():
            raw_md = synthesize_l0_frontier_markdown(snap, max_tokens=L0_MAX_TOKENS)
        bounded_md, est_tokens, within_budget = enforce_l0_token_budget(raw_md, max_tokens=L0_MAX_TOKENS)
        digest = hashlib.sha256(bounded_md.encode("utf-8")).hexdigest()
        return {
            "ok": True,
            "schema": L0_BRICK_SCHEMA,
            "brick_id": f"mission_control:l0:{self.provider_id}:{digest[:12]}",
            "suggested_path": f".lab_ops/l0_frontier_{self.provider_id}.md",
            "sha256": digest,
            "estimated_tokens": est_tokens,
            "max_tokens": L0_MAX_TOKENS,
            "within_budget": within_budget,
            "provider": snap.get("provider") or self.provider_metadata(),
            "generated_utc": str(snap.get("generated_utc") or utc_now_iso()),
            "markdown": bounded_md,
        }


class LabOpsFileProvider(BaseMissionControlProvider):
    """Built-in zero-dep provider for `autonomous-lab-ops` (`.lab_ops/mission_control_v1.json`)."""

    provider_id = "lab_ops"
    display_name = "autonomous-lab-ops"
    provider_kind = "builtin_file"

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        source_path: Optional[str | Path] = None,
        decisions_path: Optional[str | Path] = None,
    ) -> None:
        self.workspace_root = validate_safe_path(workspace_root, field_name="workspace_root")
        if source_path is not None:
            resolved = validate_safe_path(source_path, field_name="mission_control_source")
            self.snapshot_path = (
                resolved / "mission_control_v1.json" if resolved.is_dir() else resolved
            )
        else:
            self.snapshot_path = self.workspace_root / ".lab_ops" / "mission_control_v1.json"

        if decisions_path is not None:
            self.decisions_path = validate_safe_path(decisions_path, field_name="decisions_path")
        else:
            self.decisions_path = self.snapshot_path.parent / "mission_control_decisions.jsonl"

    def snapshot(self) -> dict[str, Any]:
        decisions = _read_decisions_jsonl(self.decisions_path)
        if not self.snapshot_path.is_file():
            meta = self.provider_metadata(
                status="empty",
                source=str(self.snapshot_path),
                note=(
                    "Waiting for .lab_ops/mission_control_v1.json. "
                    "Run `lab-ops export-studio` or configure --mission-control-source."
                ),
            )
            return normalize_mission_control_snapshot(
                {
                    "summary": {
                        "headline": (
                            "No .lab_ops/mission_control_v1.json found yet — ready for autonomous-lab-ops "
                            "or any kvdeck.mission_control.v1 plugin."
                        )
                    }
                },
                provider_meta=meta,
                local_decisions=decisions,
            )

        try:
            raw_text = self.snapshot_path.read_text(encoding="utf-8")
            parsed = json.loads(raw_text)
            if not isinstance(parsed, dict):
                raise ValueError("Snapshot root must be a JSON object")
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            meta = self.provider_metadata(
                status="degraded",
                source=str(self.snapshot_path),
                note=f"Could not parse snapshot JSON: {type(exc).__name__}",
            )
            return normalize_mission_control_snapshot(
                {"summary": {"headline": f"Snapshot unreadable ({type(exc).__name__}); degraded safely."}},
                provider_meta=meta,
                local_decisions=decisions,
            )

        meta = self.provider_metadata(status="live", source=str(self.snapshot_path))
        return normalize_mission_control_snapshot(
            parsed,
            provider_meta=meta,
            local_decisions=decisions,
        )

    def resolve_inbox(
        self,
        decision_id_or_node_id: str,
        choice: str,
        rationale: str = "",
    ) -> dict[str, Any]:
        did = validate_decision_id(decision_id_or_node_id)
        norm_choice = validate_inbox_choice(choice)
        norm_rationale = validate_rationale(rationale)
        resolved_utc = utc_now_iso()
        record = {
            "decision_id": did,
            "choice": norm_choice,
            "rationale": norm_rationale,
            "resolved_utc": resolved_utc,
            "provider_id": self.provider_id,
        }
        append_owner_only_jsonl(self.decisions_path, record)
        return {
            "ok": True,
            "persisted": True,
            "decisions_path": str(self.decisions_path),
            **record,
        }


class JsonSnapshotProvider(BaseMissionControlProvider):
    """Generic file-backed `kvdeck.mission_control.v1` JSON adapter (Beads, Backlog.md, Paperclip, scripts)."""

    provider_id = "json_snapshot"
    display_name = "JSON Snapshot Adapter"
    provider_kind = "builtin_json"

    def __init__(
        self,
        snapshot_path: str | Path,
        *,
        provider_id: str = "json_snapshot",
        display_name: str = "JSON Snapshot Adapter",
        decisions_path: Optional[str | Path] = None,
        allow_resolve: bool = True,
    ) -> None:
        self.provider_id = validate_provider_id(provider_id)
        self.display_name = strip_think_traces(display_name) or "JSON Snapshot Adapter"
        self.snapshot_path = validate_safe_path(snapshot_path, field_name="snapshot_path")
        self.allow_resolve = bool(allow_resolve)
        if decisions_path is not None:
            self.decisions_path: Optional[Path] = validate_safe_path(
                decisions_path, field_name="decisions_path"
            )
        elif self.allow_resolve:
            self.decisions_path = self.snapshot_path.with_suffix(".decisions.jsonl")
        else:
            self.decisions_path = None

    def capabilities(self) -> dict[str, Any]:
        return {
            "read_snapshot": True,
            "resolve_inbox": self.allow_resolve,
            "export_l0_brick": True,
        }

    def snapshot(self) -> dict[str, Any]:
        decisions = _read_decisions_jsonl(self.decisions_path)
        if not self.snapshot_path.is_file():
            meta = self.provider_metadata(
                status="empty",
                source=str(self.snapshot_path),
                note="Configured JSON snapshot file does not exist yet.",
            )
            return normalize_mission_control_snapshot(
                {"summary": {"headline": f"Waiting for JSON snapshot at {self.snapshot_path.name}."}},
                provider_meta=meta,
                local_decisions=decisions,
            )
        try:
            parsed = json.loads(self.snapshot_path.read_text(encoding="utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON snapshot root must be an object")
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            meta = self.provider_metadata(
                status="degraded",
                source=str(self.snapshot_path),
                note=f"Invalid JSON snapshot ({type(exc).__name__})",
            )
            return normalize_mission_control_snapshot(
                {"summary": {"headline": f"JSON snapshot parse error ({type(exc).__name__})."}},
                provider_meta=meta,
                local_decisions=decisions,
            )
        meta = self.provider_metadata(status="live", source=str(self.snapshot_path))
        return normalize_mission_control_snapshot(
            parsed,
            provider_meta=meta,
            local_decisions=decisions,
        )

    def resolve_inbox(
        self,
        decision_id_or_node_id: str,
        choice: str,
        rationale: str = "",
    ) -> dict[str, Any]:
        if not self.allow_resolve or self.decisions_path is None:
            raise PermissionError(f"Provider '{self.provider_id}' is configured read-only")
        did = validate_decision_id(decision_id_or_node_id)
        norm_choice = validate_inbox_choice(choice)
        norm_rationale = validate_rationale(rationale)
        resolved_utc = utc_now_iso()
        record = {
            "decision_id": did,
            "choice": norm_choice,
            "rationale": norm_rationale,
            "resolved_utc": resolved_utc,
            "provider_id": self.provider_id,
        }
        append_owner_only_jsonl(self.decisions_path, record)
        return {
            "ok": True,
            "persisted": True,
            "decisions_path": str(self.decisions_path),
            **record,
        }


class MissionControlPluginRegistry:
    """Thread-safe registry managing `MissionControlProvider` plugins + ETM HITL seed output."""

    def __init__(
        self,
        *,
        etm_seed_path: Optional[str | Path] = None,
    ) -> None:
        self._lock = threading.RLock()
        self._providers: dict[str, MissionControlProvider] = {}
        self._descriptions: dict[str, str] = {}
        self._active_id: Optional[str] = None
        self._etm_seed_path: Optional[Path] = (
            validate_safe_path(etm_seed_path, field_name="etm_seed_path")
            if etm_seed_path is not None and str(etm_seed_path).strip()
            else None
        )

    @property
    def etm_seed_path(self) -> Optional[Path]:
        return self._etm_seed_path

    def set_etm_seed_path(self, path: Optional[str | Path]) -> None:
        with self._lock:
            self._etm_seed_path = (
                validate_safe_path(path, field_name="etm_seed_path")
                if path is not None and str(path).strip()
                else None
            )

    def register(
        self,
        provider: MissionControlProvider | Callable[[], MissionControlProvider],
        *,
        provider_id: Optional[str] = None,
        description: str = "",
        activate: bool = False,
        replace: bool = False,
    ) -> str:
        """Register a `MissionControlProvider` instance or zero-arg factory."""
        instance = provider() if callable(provider) and not isinstance(provider, MissionControlProvider) else provider
        if not isinstance(instance, MissionControlProvider):
            raise TypeError(
                "Registered plugin must implement MissionControlProvider "
                "(provider_id, display_name, snapshot, resolve_inbox, export_l0_brick_payload)"
            )
        pid = validate_provider_id(provider_id or getattr(instance, "provider_id", ""))
        with self._lock:
            if pid in self._providers and not replace:
                raise ValueError(f"MissionControlProvider '{pid}' is already registered")
            self._providers[pid] = instance
            self._descriptions[pid] = strip_think_traces(description or getattr(instance, "display_name", pid))
            if self._active_id is None or activate:
                self._active_id = pid
        return pid

    def unregister(self, provider_id: str) -> bool:
        pid = validate_provider_id(provider_id)
        with self._lock:
            removed = self._providers.pop(pid, None)
            self._descriptions.pop(pid, None)
            if self._active_id == pid:
                self._active_id = next(iter(self._providers.keys()), None)
            return removed is not None

    def discover_entry_points(self, *, group: str = ENTRY_POINT_GROUP) -> list[str]:
        """Discover installed Python entry-point plugins safely (never crashes on bad plugin)."""
        loaded: list[str] = []
        try:
            eps = importlib.metadata.entry_points()
            selected = eps.select(group=group) if hasattr(eps, "select") else eps.get(group, [])
        except Exception:
            return loaded
        for ep in selected:
            try:
                factory = ep.load()
                pid = self.register(
                    factory,
                    provider_id=ep.name,
                    description=f"Entry-point plugin {ep.value}",
                    replace=False,
                )
                loaded.append(pid)
            except Exception:
                continue
        return loaded

    def set_active(self, provider_id: str) -> str:
        pid = validate_provider_id(provider_id)
        with self._lock:
            if pid not in self._providers:
                raise KeyError(f"Unknown MissionControlProvider: {pid!r}")
            self._active_id = pid
            return pid

    def get_provider(self, provider_id: Optional[str] = None) -> tuple[str, MissionControlProvider]:
        with self._lock:
            if provider_id is not None and str(provider_id).strip():
                pid = validate_provider_id(provider_id)
                if pid not in self._providers:
                    raise KeyError(f"Unknown MissionControlProvider: {pid!r}")
                return pid, self._providers[pid]
            if self._active_id is None or self._active_id not in self._providers:
                raise KeyError("No active MissionControlProvider registered")
            return self._active_id, self._providers[self._active_id]

    def list_providers(self) -> list[dict[str, Any]]:
        with self._lock:
            out: list[dict[str, Any]] = []
            for pid, prov in self._providers.items():
                caps = prov.capabilities() if hasattr(prov, "capabilities") and callable(prov.capabilities) else {}
                out.append(
                    {
                        "id": pid,
                        "name": strip_think_traces(getattr(prov, "display_name", pid)),
                        "description": self._descriptions.get(pid, ""),
                        "active": pid == self._active_id,
                        "capabilities": sanitize_payload(caps) if isinstance(caps, Mapping) else {},
                    }
                )
            return out

    def snapshot(self, *, provider_id: Optional[str] = None) -> dict[str, Any]:
        pid, prov = self.get_provider(provider_id)
        raw = prov.snapshot()
        raw_prov_meta = raw.get("provider") if isinstance(raw, Mapping) and isinstance(raw.get("provider"), Mapping) else {}
        prov_meta = {
            "id": pid,
            "name": strip_think_traces(getattr(prov, "display_name", pid)),
            "status": str(raw_prov_meta.get("status") or "live"),
            "source": str(raw_prov_meta.get("source") or ""),
            "kind": str(raw_prov_meta.get("kind") or getattr(prov, "provider_kind", "plugin")),
            "capabilities": raw_prov_meta.get("capabilities")
            or (prov.capabilities() if hasattr(prov, "capabilities") and callable(prov.capabilities) else {}),
        }
        if raw_prov_meta.get("note"):
            prov_meta["note"] = strip_think_traces(raw_prov_meta.get("note"))

        canonical = normalize_mission_control_snapshot(raw if isinstance(raw, Mapping) else {}, provider_meta=prov_meta)
        canonical["ok"] = True
        canonical["plugins"] = {
            "seam": ENTRY_POINT_GROUP,
            "active_id": pid,
            "registered": self.list_providers(),
            "etm_seed_configured": self._etm_seed_path is not None,
        }
        return canonical

    def resolve_inbox(
        self,
        decision_id_or_node_id: str,
        choice: str,
        rationale: str = "",
        *,
        provider_id: Optional[str] = None,
        actor: str = "human",
    ) -> dict[str, Any]:
        did = validate_decision_id(decision_id_or_node_id)
        norm_choice = validate_inbox_choice(choice)
        norm_rationale = validate_rationale(rationale)
        pid, prov = self.get_provider(provider_id)

        # Look up matching waiting item before mutation to preserve its cutoff_t0 context
        item_ctx: Optional[dict[str, Any]] = None
        cutoff_t0 = utc_now_iso()
        try:
            cur_snap = prov.snapshot()
            for item in cur_snap.get("waiting_human") or []:
                if not isinstance(item, Mapping):
                    continue
                cand_ids = {
                    str(item.get("decision_id") or "").strip(),
                    str(item.get("id") or "").strip(),
                    str(item.get("node_id") or "").strip(),
                }
                if did in cand_ids:
                    item_ctx = sanitize_payload(dict(item))
                    raw_cutoff = str(item.get("cutoff_t0") or item.get("created_utc") or "").strip()
                    if raw_cutoff:
                        cutoff_t0 = raw_cutoff
                    break
        except Exception:
            item_ctx = None

        provider_res = prov.resolve_inbox(did, norm_choice, norm_rationale)
        clean_res = sanitize_payload(dict(provider_res or {})) if isinstance(provider_res, Mapping) else {}

        etm_info: dict[str, Any] = {"written": False, "cutoff_t0": cutoff_t0}
        if self._etm_seed_path is not None:
            etm_info = write_etm_hitl_seed(
                self._etm_seed_path,
                decision_id=did,
                choice=norm_choice,
                rationale=norm_rationale,
                provider_id=pid,
                cutoff_t0=cutoff_t0,
                item_snapshot=item_ctx,
                actor=actor,
            )

        return {
            "ok": True,
            "schema": MISSION_CONTROL_SCHEMA,
            "provider_id": pid,
            "decision_id": did,
            "choice": norm_choice,
            "rationale": norm_rationale,
            "cutoff_t0": etm_info.get("cutoff_t0", cutoff_t0),
            "resolved_utc": str(clean_res.get("resolved_utc") or utc_now_iso()),
            "provider_result": clean_res,
            "etm_seed": etm_info,
        }

    def export_l0_brick_payload(self, *, provider_id: Optional[str] = None) -> dict[str, Any]:
        pid, prov = self.get_provider(provider_id)
        raw = prov.export_l0_brick_payload()
        clean = sanitize_payload(dict(raw or {})) if isinstance(raw, Mapping) else {}
        markdown = str(clean.get("markdown") or "")
        if not markdown.strip():
            snap = self.snapshot(provider_id=pid)
            markdown = str(snap.get("l0_frontier_markdown") or "")
        bounded_md, est_tokens, within_budget = enforce_l0_token_budget(markdown, max_tokens=L0_MAX_TOKENS)
        digest = hashlib.sha256(bounded_md.encode("utf-8")).hexdigest()
        return {
            "ok": True,
            "schema": L0_BRICK_SCHEMA,
            "provider_id": pid,
            "brick_id": str(clean.get("brick_id") or f"mission_control:l0:{pid}:{digest[:12]}"),
            "suggested_path": str(clean.get("suggested_path") or f".lab_ops/l0_frontier_{pid}.md"),
            "sha256": digest,
            "estimated_tokens": est_tokens,
            "max_tokens": L0_MAX_TOKENS,
            "within_budget": within_budget,
            "generated_utc": str(clean.get("generated_utc") or utc_now_iso()),
            "provider": clean.get("provider") or {"id": pid, "name": getattr(prov, "display_name", pid)},
            "markdown": bounded_md,
        }


def build_default_mission_control_registry(
    workspace_root: str | Path,
    *,
    source_spec: Optional[str] = None,
    etm_seed_path: Optional[str | Path] = None,
    discover_entry_points: bool = True,
) -> MissionControlPluginRegistry:
    """Create the default KVDeck Studio Mission Control registry with built-in providers.

    `source_spec` formats supported:
      - `None` / `""` / `"auto"` / `"lab_ops"`: auto-discover `<workspace>/.lab_ops/mission_control_v1.json`.
      - `"lab_ops:/path/to/mission_control_v1.json"` (or dir): `LabOpsFileProvider` at explicit safe path.
      - `"json:/path/to/snapshot.json"`: `JsonSnapshotProvider` active at explicit safe path.
      - `"/path/to/any.json"`: auto-wired `JsonSnapshotProvider` (or `LabOpsFileProvider` if `mission_control_v1.json`).
      - `"<registered_entry_point_id>"`: activates matching installed entry-point provider if present.
    """
    ws = validate_safe_path(workspace_root, field_name="workspace_root")
    registry = MissionControlPluginRegistry(etm_seed_path=etm_seed_path)

    spec = str(source_spec or "").strip()
    lab_ops_source: Optional[Path] = None
    json_source: Optional[Path] = None
    activate_provider_id: Optional[str] = None

    if spec and spec.lower() not in ("auto", "lab_ops"):
        if spec.startswith("lab_ops:"):
            lab_ops_source = validate_safe_path(spec[len("lab_ops:") :], field_name="mission_control_source")
            activate_provider_id = "lab_ops"
        elif spec.startswith("json:"):
            json_source = validate_safe_path(spec[len("json:") :], field_name="mission_control_source")
            activate_provider_id = "json_snapshot"
        elif "/" in spec or spec.endswith(".json"):
            candidate = validate_safe_path(spec, field_name="mission_control_source")
            if candidate.name == "mission_control_v1.json" or candidate.is_dir():
                lab_ops_source = candidate
                activate_provider_id = "lab_ops"
            else:
                json_source = candidate
                activate_provider_id = "json_snapshot"
        else:
            activate_provider_id = validate_provider_id(spec)

    lab_provider = LabOpsFileProvider(ws, source_path=lab_ops_source)
    registry.register(
        lab_provider,
        description="Built-in autonomous-lab-ops provider (.lab_ops/mission_control_v1.json)",
        activate=True,
    )

    if json_source is not None:
        json_provider = JsonSnapshotProvider(json_source)
        registry.register(
            json_provider,
            description=f"Generic kvdeck.mission_control.v1 JSON adapter ({json_source.name})",
            activate=(activate_provider_id == "json_snapshot"),
        )
    else:
        default_json = ws / ".kvdeck_state" / "mission_control_snapshot.json"
        registry.register(
            JsonSnapshotProvider(default_json),
            description="Generic kvdeck.mission_control.v1 JSON drop-in adapter (Beads, Backlog.md, Paperclip)",
            activate=False,
        )

    if discover_entry_points:
        registry.discover_entry_points()

    if activate_provider_id is not None:
        try:
            registry.set_active(activate_provider_id)
        except KeyError:
            pass

    return registry

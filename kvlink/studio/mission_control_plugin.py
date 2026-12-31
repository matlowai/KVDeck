"""Pluggable Mission Control Provider Seam (`kvdeck.mission_control.v1`).

Decouples KVDeck Studio v2's Mission Control UI and HTTP API from any single
task/orchestration backend. Any external system (a list of agents, Beads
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
from contextlib import contextmanager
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

from kvlink import host_memory
from kvlink.studio.cockpit_contract import (
    APPROVED_RENDER_TEMPLATES,
    COCKPIT_MANIFEST_VERSION,
    VALID_BRIDGE_DISPOSITIONS,
    VALID_MEDIA_VERDICTS,
    resolve_scoped_ordinal,
    sanitize_spoken_summary,
    validate_cockpit_tool_args,
)
from kvlink.studio.cockpit_media import compute_fd_sha256_and_size, validate_media_filepath
from kvlink.studio.cockpit_observations import (
    annotate_renders, clip_fields, focus_view, merge_quality, resident_view,
)
from kvlink.studio.cockpit_ops import (
    CockpitOperationError,
    IdempotencyLedger,
    build_collections_meta,
    build_queue_lanes,
    check_lane,
    lanes_of,
    make_event_id,
    normalize_artifacts_list,
    stable_digest,
    strip_local_paths_from_text,
)
from kvlink.studio.cockpit_telemetry import (
    build_task_lineage,
    load_sidecar_telemetry,
    read_allowlisted_retro_records,
)

MISSION_CONTROL_SCHEMA = "kvdeck.mission_control.v1"
MISSION_CONTROL_SCHEMA_VERSION = "1.1.0"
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
    event_id: str = "",
) -> dict[str, Any]:
    """Write a `cutoff_t0`-stamped `0o600` HITL preference seed for `epistemic-time-machine`."""
    safe_seed_path = validate_safe_path(seed_path, field_name="etm_seed_path")
    sanitized_item = sanitize_payload(dict(item_snapshot)) if isinstance(item_snapshot, Mapping) else {}
    recorded_utc = utc_now_iso()
    eff_cutoff = str(cutoff_t0 or "").strip() or recorded_utc
    body_for_hash = {
        "schema": ETM_HITL_SEED_SCHEMA,
        "event_id": str(event_id or make_event_id()),
        "event_kind": "hitl_decision",
        "provider_id": provider_id,
        "decision_id": decision_id,
        "choice": choice,
        "rationale": rationale,
        "cutoff_t0": eff_cutoff,
        "recorded_utc": recorded_utc,
        "actor": actor,
        "training_label_excluded": bool(choice == "defer"),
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
        "event_id": body_for_hash["event_id"],
        "path": str(safe_seed_path),
        "cutoff_t0": eff_cutoff,
        "seed_sha256": digest,
        "training_label_excluded": body_for_hash["training_label_excluded"],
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
    server_allowlist: Optional[dict[str, dict[str, Any]]] = None,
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
    tier = str(raw_item.get("tier") or raw_item.get("priority") or ("P0_CRITICAL" if bucket == "A" else "P1_HIGH")).strip()
    prio_score = (
        int(raw_item["priority_score"])
        if isinstance(raw_item.get("priority_score"), (int, float)) and not isinstance(raw_item.get("priority_score"), bool)
        else int(round(_clamp_axis_score(raw_score) * 100))
    )
    artifacts = normalize_artifacts_list(raw_item.get("artifacts"), item_id=item_id, server_allowlist=server_allowlist)
    skip_reasons = [dict(s) for s in (raw_item.get("skip_reasons") or []) if isinstance(s, Mapping)] if isinstance(raw_item.get("skip_reasons"), list) else []
    item_status = str(raw_item.get("status") or "").strip().lower()
    if not item_status:
        item_status = "running" if str(raw_item.get("title") or "").startswith("[RUNNING]") else "queued"
    return {
        "id": item_id,
        "slot_ref": str(raw_item.get("slot_ref") or f"#{idx + 1}").strip(),
        "title": strip_local_paths_from_text(strip_think_traces(raw_item.get("title") or raw_item.get("name") or "Untitled Task")),
        "arc_id": str(raw_item.get("arc_id") or raw_item.get("parent_id") or "").strip(),
        "parent_id": str(raw_item.get("parent_id") or "").strip(),
        "lane": str(raw_item.get("lane") or slot_class).strip(),
        "slot_class": slot_class,
        "gpu_need": gpu_need,
        "priority": str(raw_item.get("priority") or ("P0" if bucket == "A" else "P1")).strip(),
        "tier": tier,
        "priority_score": prio_score,
        "status": item_status,
        **clip_fields(raw_item),
        "triage_bucket": bucket,
        "score_10": _clamp_axis_score(raw_score),
        "est_minutes": est_minutes,
        "depends_on": [str(d) for d in deps] if isinstance(deps, list) else [],
        "labels": [strip_think_traces(lb) for lb in labels] if isinstance(labels, list) else [],
        "summary": strip_local_paths_from_text(strip_think_traces(raw_item.get("summary") or raw_item.get("notes") or "")),
        "routing_hint": strip_local_paths_from_text(strip_think_traces(raw_item.get("routing_hint") or "")),
        "provenance": str(raw_item.get("provenance") or "unknown").strip(),
        "ram_gb": float(raw_item.get("ram_gb") or 0.0) if isinstance(raw_item.get("ram_gb"), (int, float)) else 0.0,
        "vram_gb": float(raw_item.get("vram_gb") or 0.0) if isinstance(raw_item.get("vram_gb"), (int, float)) else 0.0,
        "skip_reasons": skip_reasons,
        "artifacts": artifacts,
        "evidence_sha256": _extract_evidence_sha256(raw_item),
    }


def _normalize_waiting_item(
    raw_item: Any,
    idx: int,
    local_decisions: Mapping[str, Mapping[str, Any]],
    server_allowlist: Optional[dict[str, dict[str, Any]]] = None,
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
    res_choice = str((resolution or {}).get("choice") or "").strip().lower()
    # Deferral stays discoverable (NOT permanently erased as resolved!)
    deferred = bool(raw_item.get("deferred", False) or res_choice == "defer")
    resolved = bool((raw_item.get("resolved", False) and not deferred) or (resolution is not None and res_choice in ("accept", "reject")))
    artifacts = normalize_artifacts_list(raw_item.get("artifacts"), item_id=did, server_allowlist=server_allowlist)
    raw_rec = str(raw_item.get("recommended_choice") or "").strip().lower()
    if raw_rec == "approve":
        raw_rec = "accept"
    allowed_raw = raw_item.get("allowed_choices")
    allowed_choices = (
        [str(c).strip().lower() for c in allowed_raw if str(c).strip()]
        if isinstance(allowed_raw, list) and allowed_raw
        else ["accept", "reject", "defer"]
    )
    ev_sha = _extract_evidence_sha256(raw_item)
    if not ev_sha and artifacts:
        art_shas = [a["sha256"] for a in artifacts if a.get("sha256")]
        if art_shas:
            ev_sha = stable_digest({"decision_id": did, "artifacts": art_shas}, length=64)
    dec_ver = str(
        raw_item.get("decision_version")
        or raw_item.get("item_version")
        or stable_digest({"decision_id": did, "cutoff_t0": raw_item.get("cutoff_t0"), "ev": ev_sha, "artifacts": [a.get("version") for a in artifacts]}, prefix="dv_")
    ).strip()
    tier = str(raw_item.get("tier") or "P0_CRITICAL").strip()
    prio_score = (
        int(raw_item["priority_score"])
        if isinstance(raw_item.get("priority_score"), (int, float)) and not isinstance(raw_item.get("priority_score"), bool)
        else 900
    )
    return {
        "id": did,
        "decision_id": did,
        "node_id": nid,
        "slot_ref": str(raw_item.get("slot_ref") or f"#{idx + 1}").strip(),
        "decision_version": dec_ver,
        "item_version": dec_ver,
        "title": strip_local_paths_from_text(strip_think_traces(raw_item.get("title") or raw_item.get("question") or did)),
        "prompt": strip_local_paths_from_text(strip_think_traces(raw_item.get("prompt") or raw_item.get("summary") or raw_item.get("notes") or "")),
        "arc_id": str(raw_item.get("arc_id") or raw_item.get("parent_id") or "").strip(),
        "parent_id": str(raw_item.get("parent_id") or "").strip(),
        "tier": tier,
        "priority_score": prio_score,
        "routing_hint": strip_local_paths_from_text(strip_think_traces(raw_item.get("routing_hint") or "")),
        "action_scope": str(raw_item.get("action_scope") or raw_item.get("stage") or "human_gate").strip(),
        "allowed_choices": allowed_choices,
        "recommended_choice": raw_rec,
        "created_utc": str(raw_item.get("created_utc") or "").strip(),
        "cutoff_t0": str(
            raw_item.get("cutoff_t0") or raw_item.get("etm_cutoff_t0") or raw_item.get("created_utc") or ""
        ).strip(),
        "evidence_sha256": ev_sha,
        "context_summary": strip_local_paths_from_text(strip_think_traces(raw_item.get("context_summary") or raw_item.get("notes") or "")),
        "artifacts": artifacts,
        "status": "resolved" if resolved else ("deferred" if deferred else "pending"),
        "deferred": deferred,
        "deferred_until": (resolution or {}).get("deferred_until") or raw_item.get("deferred_until"),
        "resolved": resolved,
        "resolution": resolution,
    }


def _normalize_done_item(
    raw_item: Any,
    idx: int,
    server_allowlist: Optional[dict[str, dict[str, Any]]] = None,
) -> Optional[dict[str, Any]]:
    if not isinstance(raw_item, Mapping):
        return None
    item_id = str(raw_item.get("id") or raw_item.get("node_id") or f"done-{idx + 1}").strip()
    raw_ev_path = str(raw_item.get("evidence_path") or "").strip()
    safe_ev_name = Path(raw_ev_path).name if raw_ev_path else ""
    artifacts = normalize_artifacts_list(raw_item.get("artifacts"), item_id=item_id, server_allowlist=server_allowlist)
    raw_outcome = str(raw_item.get("outcome") or "").strip().lower()
    if not raw_outcome:
        raw_status = str(raw_item.get("status") or "").strip().lower()
        raw_outcome = "failed" if raw_status == "failed" else "unknown"
    return {
        "id": item_id,
        "title": strip_local_paths_from_text(strip_think_traces(raw_item.get("title") or raw_item.get("name") or "Completed Item")),
        "arc_id": str(raw_item.get("arc_id") or raw_item.get("parent_id") or "").strip(),
        "parent_id": str(raw_item.get("parent_id") or "").strip(),
        "finished_utc": str(
            raw_item.get("finished_utc") or raw_item.get("completed_utc") or raw_item.get("updated_utc") or ""
        ).strip(),
        "outcome": raw_outcome,
        "evidence_sha256": _extract_evidence_sha256(raw_item),
        "evidence_path": safe_ev_name,
        "artifacts": artifacts,
        "summary": strip_local_paths_from_text(strip_think_traces(raw_item.get("summary") or raw_item.get("notes") or "")),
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
        f"- Generated UTC: `{snapshot.get('generated_utc') or 'unknown'}`",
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
    server_allowlist: Optional[dict[str, dict[str, Any]]] = None,
    telemetry: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Normalize any provider dict into the flat backward-compatible `kvdeck.mission_control.v1` envelope."""
    src = sanitize_payload(dict(raw or {}))
    decisions_map = dict(local_decisions or {})
    allowlist = server_allowlist if server_allowlist is not None else {}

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
        norm = _normalize_ready_item(entry, idx, bucket_by_id=bucket_by_id, server_allowlist=allowlist)
        if norm is not None:
            ready_frontier.append(norm)

    waiting_human: list[dict[str, Any]] = []
    for idx, entry in enumerate(src.get("waiting_human") or []):
        norm = _normalize_waiting_item(entry, idx, decisions_map, server_allowlist=allowlist)
        if norm is not None:
            waiting_human.append(norm)

    recent_done: list[dict[str, Any]] = []
    for idx, entry in enumerate(src.get("recent_done") or []):
        norm = _normalize_done_item(entry, idx, server_allowlist=allowlist)
        if norm is not None:
            recent_done.append(norm)

    raw_provider = src.get("provider") if isinstance(src.get("provider"), Mapping) else {}
    merged_provider = {
        **{k: v for k, v in sanitize_payload(dict(raw_provider)).items() if k not in ("queue_path", "history_path")},
        **sanitize_payload(dict(provider_meta)),
    }
    if merged_provider.get("source"):
        merged_provider["source"] = Path(str(merged_provider["source"])).name or str(merged_provider["source"])

    paused_lanes = src.get("paused_lanes") if isinstance(src.get("paused_lanes"), Mapping) else {}
    queue_lanes, lane_counts = build_queue_lanes(ready_frontier, src.get("queue_lanes"), paused_lanes)

    pending_waiting = sum(1 for item in waiting_human if not item.get("resolved"))
    deferred_waiting = sum(1 for item in waiting_human if item.get("deferred") and not item.get("resolved"))
    triage_counts = {b: len(triage_board["buckets"][b]) for b in TRIAGE_BUCKETS}
    raw_summary = src.get("summary") if isinstance(src.get("summary"), Mapping) else {}
    summary = {
        **sanitize_payload(dict(raw_summary)),
        "total_arcs": len(arcs),
        "active_arcs": sum(1 for a in arcs if a.get("status") not in ("done", "completed", "archived")),
        "ready_count": lane_counts["queued"],
        "queued_count": lane_counts["queued"],
        "eligible_count": lane_counts["eligible"],
        "blocked_count": lane_counts["blocked"],
        "running_count": lane_counts["running"],
        "in_progress_count": lane_counts["running"],
        "waiting_human_count": pending_waiting,
        "deferred_human_count": deferred_waiting,
        "waiting_human_total": len(waiting_human),
        "recent_done_count": len(recent_done),
        "triage_counts": triage_counts,
        "headline": strip_local_paths_from_text(
            strip_think_traces(
                raw_summary.get("headline")
                or (
                    f"{len(arcs)} arcs · {pending_waiting} waiting human · {lane_counts['queued']} queued · {lane_counts['running']} running"
                    if (arcs or ready_frontier or waiting_human or recent_done)
                    else "No Mission Control snapshot loaded yet — drop .lab_ops/mission_control_v1.json or register a plugin."
                )
            )
        ),
    }

    # Honest timestamps: NEVER synthesize utc_now() when observation time is absent!
    raw_gen = str(src.get("generated_utc") or "").strip() or None
    observed_utc = str(src.get("observed_utc") or raw_gen or "").strip() or None
    generation = int(src.get("generation") or 0) if isinstance(src.get("generation"), (int, float)) else 0

    provider_id = str(merged_provider.get("id") or "unknown")
    artifacts_flat: list[dict[str, Any]] = []
    for coll in (waiting_human, ready_frontier, recent_done):
        for it in coll:
            artifacts_flat.extend(it.get("artifacts") or [])

    collections = build_collections_meta(provider_id, waiting_human, ready_frontier, artifacts_flat)
    revision = stable_digest(
        {
            "provider_id": provider_id,
            "generation": generation,
            "waiting_human": [
                (w.get("decision_id"), w.get("decision_version"), w.get("resolved"), w.get("deferred"), w.get("evidence_sha256"))
                for w in waiting_human
            ],
            "queue_lanes": [
                (ln.get("lane"), ln.get("paused"), [(t.get("id"), t.get("status"), t.get("tier"), t.get("priority_score")) for t in ln.get("tasks") or []])
                for ln in queue_lanes
            ],
        },
        prefix="rev_",
    )

    telem = dict(telemetry or {})
    annotate_renders(ready_frontier, generation, telem)
    for lane in queue_lanes:
        annotate_renders(lane["tasks"], generation, telem)
    fleet_health = telem.get("fleet_health") or src.get("fleet_health") or {
        "observed_utc": None,
        "stale": True,
        "status": "unknown",
        "host_ram": {"available_gib": None, "total_gib": None, "floor_gib": host_memory.ram_floor_gib(), "state": "unknown"},
        "watchdogs": {
            "ctx": {"armed": None, "observed_utc": None, "status": "unknown"},
            "eager_llm": {"status": "unknown", "observed_utc": None},
            "hitl_bus": {"status": "unknown", "observed_utc": None},
        },
        "gpus": [],
    }
    bridge_feed = list(telem.get("bridge_feed") if telem.get("bridge_feed") is not None else (src.get("bridge_feed") or []))
    local_llms = list(telem.get("local_llms") if telem.get("local_llms") is not None else (src.get("local_llms") or []))
    retro_recent = list(telem.get("retro_recent") if telem.get("retro_recent") is not None else (src.get("retro_recent") or []))
    obs_by_src = {
        "snapshot": {"observed_utc": observed_utc, "status": str(merged_provider.get("status") or "unknown")},
        **(dict(src.get("observed_by_source") or {}) if isinstance(src.get("observed_by_source"), Mapping) else {}),
        **(dict(telem.get("observed_by_source") or {}) if isinstance(telem.get("observed_by_source"), Mapping) else {}),
    }
    omissions = list(src.get("omissions") or [])
    for om in telem.get("omissions") or []:
        if om not in omissions:
            omissions.append(om)
    if observed_utc is None and not any(isinstance(o, Mapping) and o.get("source") == "snapshot" for o in omissions):
        omissions.append({"source": "snapshot", "reason": "observed_utc_missing"})

    capabilities = {
        **(dict(merged_provider.get("capabilities") or {}) if isinstance(merged_provider.get("capabilities"), Mapping) else {}),
        "cockpit_manifest_version": COCKPIT_MANIFEST_VERSION,
        "media_session": True,
        "rate_media": True,
        "queue_action": True,
        "bridge_action": True,
        "retro_trace": True,
        "versioned_optimistic_writes": True,
    }

    snapshot: dict[str, Any] = {
        "schema": MISSION_CONTROL_SCHEMA,
        "schema_version": MISSION_CONTROL_SCHEMA_VERSION,
        "provider": merged_provider,
        "generation": generation,
        "revision": revision,
        "generated_utc": raw_gen,
        "observed_utc": observed_utc,
        "observed_by_source": obs_by_src,
        "omissions": omissions,
        "capabilities": capabilities,
        "collections": collections,
        "summary": summary,
        "arcs": arcs,
        "ready_frontier": ready_frontier,
        "queue_lanes": queue_lanes,
        "triage_board": triage_board,
        "waiting_human": waiting_human,
        "recent_done": recent_done,
        "fleet_health": fleet_health,
        "focus": focus_view(src.get("focus")),
        "residents": resident_view(src.get("residents")),
        "quality_receipts": merge_quality(src, telem, recent_done),
        "bridge_feed": bridge_feed,
        "local_llms": local_llms,
        "benchmark_receipts": list(telem.get("benchmark_receipts") or src.get("benchmark_receipts") or []),
        "retro_recent": retro_recent,
        "l0_frontier_markdown": "",
    }

    snapshot["lanes"] = lanes_of(snapshot, [*(src.get("lanes") or ()), *(telem.get("lanes") or ()), *paused_lanes])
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
    """Built-in provider for a work list that agents keep in the project (`.lab_ops/mission_control_v1.json`)."""

    provider_id = "lab_ops"
    display_name = "Work list in .lab_ops"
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
        self._last_media_allowlist: dict[str, dict[str, Any]] = {}

    @property
    def sidecar_dir(self) -> Path:
        return self.snapshot_path.parent

    def get_media_allowlist(self) -> dict[str, dict[str, Any]]:
        if not self._last_media_allowlist and self.snapshot_path.is_file():
            self.snapshot()
        return dict(self._last_media_allowlist)

    def snapshot(self) -> dict[str, Any]:
        decisions = _read_decisions_jsonl(self.decisions_path)
        allowlist: dict[str, dict[str, Any]] = {}
        telem = load_sidecar_telemetry(self.snapshot_path.parent)
        if not self.snapshot_path.is_file():
            self._last_media_allowlist = {}
            meta = self.provider_metadata(
                status="empty",
                source=self.snapshot_path.name,
                note=(
                    "There is no .lab_ops/mission_control_v1.json in this project. "
                    "Another file can be named with --mission-control-source."
                ),
            )
            return normalize_mission_control_snapshot(
                {
                    "summary": {
                        "headline": (
                            "Nothing is connected: this project has no .lab_ops/mission_control_v1.json "
                            "and no other source of the form kvdeck.mission_control.v1."
                        )
                    }
                },
                provider_meta=meta,
                local_decisions=decisions,
                server_allowlist=allowlist,
                telemetry=telem,
            )

        try:
            raw_text = self.snapshot_path.read_text(encoding="utf-8")
            parsed = json.loads(raw_text)
            if not isinstance(parsed, dict):
                raise ValueError("Snapshot root must be a JSON object")
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            self._last_media_allowlist = {}
            meta = self.provider_metadata(
                status="degraded",
                source=self.snapshot_path.name,
                note=f"Could not parse snapshot JSON: {type(exc).__name__}",
            )
            return normalize_mission_control_snapshot(
                {"summary": {"headline": f"Snapshot unreadable ({type(exc).__name__}); degraded safely."}},
                provider_meta=meta,
                local_decisions=decisions,
                server_allowlist=allowlist,
                telemetry=telem,
            )

        meta = self.provider_metadata(status="live", source=self.snapshot_path.name)
        snap = normalize_mission_control_snapshot(
            parsed,
            provider_meta=meta,
            local_decisions=decisions,
            server_allowlist=allowlist,
            telemetry=telem,
        )
        self._last_media_allowlist = allowlist
        return snap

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
        self._last_media_allowlist: dict[str, dict[str, Any]] = {}

    def get_media_allowlist(self) -> dict[str, dict[str, Any]]:
        if not self._last_media_allowlist and self.snapshot_path.is_file():
            self.snapshot()
        return dict(self._last_media_allowlist)

    def capabilities(self) -> dict[str, Any]:
        return {
            "read_snapshot": True,
            "resolve_inbox": self.allow_resolve,
            "export_l0_brick": True,
        }

    def snapshot(self) -> dict[str, Any]:
        decisions = _read_decisions_jsonl(self.decisions_path)
        allowlist: dict[str, dict[str, Any]] = {}
        if not self.snapshot_path.is_file():
            self._last_media_allowlist = {}
            meta = self.provider_metadata(
                status="empty",
                source=self.snapshot_path.name,
                note="Configured JSON snapshot file does not exist yet.",
            )
            return normalize_mission_control_snapshot(
                {"summary": {"headline": f"Waiting for JSON snapshot at {self.snapshot_path.name}."}},
                provider_meta=meta,
                local_decisions=decisions,
                server_allowlist=allowlist,
            )
        try:
            parsed = json.loads(self.snapshot_path.read_text(encoding="utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON snapshot root must be an object")
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            self._last_media_allowlist = {}
            meta = self.provider_metadata(
                status="degraded",
                source=self.snapshot_path.name,
                note=f"Invalid JSON snapshot ({type(exc).__name__})",
            )
            return normalize_mission_control_snapshot(
                {"summary": {"headline": f"JSON snapshot parse error ({type(exc).__name__})."}},
                provider_meta=meta,
                local_decisions=decisions,
                server_allowlist=allowlist,
            )
        meta = self.provider_metadata(status="live", source=self.snapshot_path.name)
        snap = normalize_mission_control_snapshot(
            parsed,
            provider_meta=meta,
            local_decisions=decisions,
            server_allowlist=allowlist,
        )
        self._last_media_allowlist = allowlist
        return snap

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


@contextmanager
def _queue_writer(provider):
    """Serialize with the producer's existing queue lock on Unix."""
    directory = getattr(provider, "sidecar_dir", None)
    if not directory or os.name != "posix":
        yield
        return
    import fcntl
    locks = Path(directory) / "locks"
    locks.mkdir(mode=0o700, exist_ok=True)
    with (locks / "work_queue.json.lock").open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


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
        self._idempotency = IdempotencyLedger()
        self._media_allowlists: dict[str, dict[str, dict[str, Any]]] = {}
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

    def has_a_list(self) -> bool:
        """Whether there is a work list here: one of the two files that KVDeck looks for, or a provider that somebody has added."""
        with self._lock:
            there = list(self._providers.values())
        return any(os.path.isfile(p.snapshot_path) if isinstance(p, (LabOpsFileProvider, JsonSnapshotProvider)) else True for p in there)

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

    def _sidecar_dir_for_provider(self, prov: MissionControlProvider) -> Optional[Path]:
        if hasattr(prov, "sidecar_dir") and isinstance(getattr(prov, "sidecar_dir"), Path):
            return getattr(prov, "sidecar_dir")
        if hasattr(prov, "snapshot_path") and isinstance(getattr(prov, "snapshot_path"), Path):
            return getattr(prov, "snapshot_path").parent
        if self._etm_seed_path is not None:
            return self._etm_seed_path.parent
        return None

    def _hitl_decisions_path(self, prov: MissionControlProvider) -> Optional[Path]:
        if self._etm_seed_path is not None:
            return self._etm_seed_path.parent / "hitl_decisions.jsonl"
        base = self._sidecar_dir_for_provider(prov)
        return (base / "hitl_decisions.jsonl") if base is not None else None

    def get_media_allowlist(self, *, provider_id: Optional[str] = None) -> dict[str, dict[str, Any]]:
        pid, prov = self.get_provider(provider_id)
        self.snapshot(provider_id=pid)
        with self._lock:
            merged = dict(self._media_allowlists.get(pid) or {})
        if hasattr(prov, "get_media_allowlist") and callable(prov.get_media_allowlist):
            for k, v in (prov.get_media_allowlist() or {}).items():
                merged.setdefault(k, dict(v))
        return merged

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

        allowlist: dict[str, dict[str, Any]] = {}
        if hasattr(prov, "get_media_allowlist") and callable(prov.get_media_allowlist):
            allowlist.update(prov.get_media_allowlist() or {})

        canonical = normalize_mission_control_snapshot(
            raw if isinstance(raw, Mapping) else {},
            provider_meta=prov_meta,
            server_allowlist=allowlist,
        )
        with self._lock:
            self._media_allowlists[pid] = allowlist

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
        if_revision: Optional[str] = None,
        item_version: Optional[str] = None,
        evidence_sha256: Optional[str] = None,
        idempotency_key: Optional[str] = None,
        list_id: Optional[str] = None,
        list_revision: Optional[str] = None,
        deferred_until: Optional[str] = None,
    ) -> dict[str, Any]:
        raw_ref = str(decision_id_or_node_id or "").strip()
        norm_choice = validate_inbox_choice(choice)
        norm_rationale = validate_rationale(rationale)
        pid, prov = self.get_provider(provider_id)

        with self._lock:
            op_fp = stable_digest(
                {
                    "op": "resolve_inbox",
                    "provider_id": pid,
                    "ref": raw_ref,
                    "choice": norm_choice,
                    "rationale": norm_rationale,
                    "if_revision": str(if_revision or ""),
                    "item_version": str(item_version or ""),
                    "evidence_sha256": str(evidence_sha256 or ""),
                },
                length=64,
            )
            if idempotency_key:
                replay = self._idempotency.lookup(idempotency_key, op_fp)
                if replay is not None:
                    return replay

            cur_snap = self.snapshot(provider_id=pid)
            cur_rev = str(cur_snap.get("revision") or "")
            if if_revision and str(if_revision).strip() != cur_rev:
                raise CockpitOperationError(
                    "REVISION_CHANGED",
                    f"Snapshot revision changed ({if_revision} != {cur_rev}); refresh before resolving.",
                    status_code=409,
                    recovery_hint="Reload the inbox and confirm the updated target.",
                    revision=cur_rev,
                )

            waiting_items = list(cur_snap.get("waiting_human") or [])
            coll = (cur_snap.get("collections") or {}).get("waiting_human") or {}
            if raw_ref.startswith("#"):
                resolved_ref = resolve_scoped_ordinal(
                    raw_ref,
                    waiting_items,
                    collection="waiting_human",
                    provider_id=pid,
                    list_id=str(coll.get("list_id") or f"{pid}:waiting_human"),
                    list_revision=str(coll.get("list_revision") or cur_rev),
                    expected_list_id=list_id,
                    expected_list_revision=list_revision,
                    expected_provider_id=pid,
                    id_keys=("decision_id", "id", "node_id"),
                )
                if not resolved_ref.get("ok"):
                    raise CockpitOperationError(
                        str(resolved_ref.get("error_code") or "REVISION_CHANGED"),
                        str(resolved_ref.get("error") or "Failed to resolve ordinal."),
                        status_code=int(resolved_ref.get("status_code") or 409),
                        recovery_hint=str(resolved_ref.get("recovery_hint") or ""),
                        candidates=resolved_ref.get("candidates") or [],
                        revision=cur_rev,
                    )
                item_ctx = dict(resolved_ref["item"])
                did = validate_decision_id(str(item_ctx.get("decision_id") or item_ctx.get("id") or ""))
            else:
                did = validate_decision_id(raw_ref)
                item_ctx = None
                for item in waiting_items:
                    cand_ids = {
                        str(item.get("decision_id") or "").strip(),
                        str(item.get("id") or "").strip(),
                        str(item.get("node_id") or "").strip(),
                    }
                    if did in cand_ids:
                        item_ctx = sanitize_payload(dict(item))
                        break
                if item_ctx is None:
                    cands = [
                        {
                            "slot_ref": str(w.get("slot_ref") or f"#{i + 1}"),
                            "id": str(w.get("decision_id") or w.get("id") or ""),
                            "title": sanitize_spoken_summary(w.get("title") or "", max_words=20),
                            "collection": "waiting_human",
                            "provider_id": pid,
                            "list_id": str(coll.get("list_id") or f"{pid}:waiting_human"),
                            "list_revision": str(coll.get("list_revision") or cur_rev),
                        }
                        for i, w in enumerate(waiting_items[:3])
                    ]
                    raise CockpitOperationError(
                        "ITEM_NOT_FOUND",
                        f"No pending waiting_human item matching '{did}' under provider '{pid}'.",
                        status_code=404,
                        recovery_hint="Refresh the inbox and select an active pending item.",
                        candidates=cands,
                        revision=cur_rev,
                    )

            if norm_choice not in item_ctx.get("allowed_choices", VALID_INBOX_CHOICES):
                raise CockpitOperationError("CHOICE_UNAVAILABLE", "Choice not allowed for this item.", status_code=409)
            if item_ctx.get("resolved") is True and not item_ctx.get("deferred"):
                raise CockpitOperationError(
                    "ALREADY_RESOLVED",
                    f"Decision '{did}' is already resolved.",
                    status_code=409,
                    recovery_hint="Refresh the inbox; no further action is pending for this item.",
                    revision=cur_rev,
                )

            if item_version and str(item_ctx.get("decision_version") or "") and str(item_version).strip() != str(item_ctx.get("decision_version")):
                raise CockpitOperationError(
                    "REVISION_CHANGED",
                    f"Decision '{did}' version changed ({item_version} != {item_ctx.get('decision_version')}).",
                    status_code=409,
                    recovery_hint="Reload the decision card before submitting.",
                    revision=cur_rev,
                )

            if evidence_sha256 and str(item_ctx.get("evidence_sha256") or "") and str(evidence_sha256).strip() != str(item_ctx.get("evidence_sha256")):
                raise CockpitOperationError(
                    "STALE_EVIDENCE",
                    f"Evidence digest mismatch for '{did}'.",
                    status_code=409,
                    recovery_hint="Re-inspect the updated evidence before deciding.",
                    revision=cur_rev,
                )

            cutoff_t0 = str(item_ctx.get("cutoff_t0") or item_ctx.get("created_utc") or utc_now_iso()).strip()
            event_id = make_event_id()
            resolved_utc = utc_now_iso()

            # Commit durable ETM/wakeup event atomically first, then project into provider
            etm_info: dict[str, Any] = {"written": False, "cutoff_t0": cutoff_t0, "event_id": event_id}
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
                    event_id=event_id,
                )

            provider_res = prov.resolve_inbox(did, norm_choice, norm_rationale)
            clean_res = sanitize_payload(dict(provider_res or {})) if isinstance(provider_res, Mapping) else {}
            if deferred_until and norm_choice == "defer":
                clean_res["deferred_until"] = str(deferred_until)

            next_snap = self.snapshot(provider_id=pid)
            receipt = {
                "ok": True,
                "schema": MISSION_CONTROL_SCHEMA,
                "event_id": event_id,
                "provider_id": pid,
                "decision_id": did,
                "choice": norm_choice,
                "rationale": norm_rationale,
                "deferred": norm_choice == "defer",
                "deferred_until": str(deferred_until) if (deferred_until and norm_choice == "defer") else None,
                "cutoff_t0": etm_info.get("cutoff_t0", cutoff_t0),
                "resolved_utc": str(clean_res.get("resolved_utc") or resolved_utc),
                "next_revision": str(next_snap.get("revision") or ""),
                "delivery_state": "decision_recorded",
                "wakeup_state": "delivery_pending" if etm_info.get("written") else "not_configured",
                "worker_acknowledged": False,
                "action_completed": False,
                "verified": False,
                "spoken_summary": sanitize_spoken_summary(
                    f"Recorded {norm_choice} for {item_ctx.get('title') or did}. Awaiting worker acknowledgement."
                ),
                "provider_result": clean_res,
                "etm_seed": etm_info,
            }
            if idempotency_key:
                self._idempotency.record(idempotency_key, op_fp, receipt)
            return receipt

    def rate_media(
        self,
        *,
        artifact_id: str,
        evidence_sha256: str,
        verdict: str,
        tags: Optional[list[str]] = None,
        note: str = "",
        comparison_id: Optional[str] = None,
        companion_sha256: Optional[str] = None,
        idempotency_key: Optional[str] = None,
        provider_id: Optional[str] = None,
        actor: str = "human",
    ) -> dict[str, Any]:
        """Record a content-addressed media rating; NEVER authorizes a merge/inbox gate."""
        aid = str(artifact_id or "").strip()
        ev_sha = str(evidence_sha256 or "").strip().lower()
        v = str(verdict or "").strip().lower()
        if not aid:
            raise CockpitOperationError("INVALID_ARTIFACT_ID", "artifact_id is required.", status_code=400)
        if v not in VALID_MEDIA_VERDICTS:
            raise CockpitOperationError("INVALID_VERDICT", f"verdict must be one of {VALID_MEDIA_VERDICTS}.", status_code=400)
        if len(ev_sha) != 64 or not all(c in "0123456789abcdef" for c in ev_sha):
            raise CockpitOperationError("INVALID_SHA256", "evidence_sha256 must be a 64-char hex digest.", status_code=400)

        pid, prov = self.get_provider(provider_id)
        norm_tags = [sanitize_spoken_summary(t, max_words=6) for t in (tags or [])[:12] if str(t).strip()]
        norm_note = validate_rationale(note)

        with self._lock:
            op_fp = stable_digest(
                {"op": "rate_media", "provider_id": pid, "artifact_id": aid, "sha": ev_sha, "verdict": v, "tags": norm_tags, "note": norm_note},
                length=64,
            )
            if idempotency_key:
                replay = self._idempotency.lookup(idempotency_key, op_fp)
                if replay is not None:
                    return replay

            allowlist = self.get_media_allowlist(provider_id=pid)
            entry = allowlist.get(aid)
            if entry is None:
                raise CockpitOperationError(
                    "ARTIFACT_NOT_ALLOWLISTED",
                    f"Artifact '{aid}' is not in the approved media allowlist.",
                    status_code=404,
                    recovery_hint="Refresh the snapshot before rating media.",
                )
            raw_path = str(entry.get("raw_path") or entry.get("local_path") or "").strip()
            ok_p, _, reason = validate_media_filepath(raw_path)
            if not ok_p:
                raise CockpitOperationError("FORBIDDEN_MEDIA_PATH", f"Cannot verify media file: {reason}.", status_code=403)
            try:
                fd = os.open(raw_path, os.O_RDONLY | os.O_NOFOLLOW)
                try:
                    live_sha, _ = compute_fd_sha256_and_size(fd)
                finally:
                    os.close(fd)
            except OSError:
                raise CockpitOperationError("MEDIA_UNAVAILABLE", "Media file unavailable for digest verification.", status_code=404)

            if live_sha != ev_sha:
                raise CockpitOperationError(
                    "STALE_EVIDENCE",
                    f"Media '{aid}' changed on disk ({ev_sha[:12]} != {live_sha[:12]}).",
                    status_code=409,
                    recovery_hint="Refresh snapshot and re-inspect the new media version before rating.",
                )

            event_id = make_event_id()
            recorded_utc = utc_now_iso()
            rec = {
                "schema": "kvdeck.cockpit.media_rating.v1",
                "event_id": event_id,
                "event_kind": "media_rating",
                "authorizes_gate": False,
                "provider_id": pid,
                "artifact_id": aid,
                "evidence_sha256": live_sha,
                "verdict": v,
                "tags": norm_tags,
                "note": norm_note,
                "comparison_id": str(comparison_id or "") or None,
                "companion_sha256": str(companion_sha256 or "") or None,
                "actor": actor,
                "recorded_utc": recorded_utc,
            }
            decisions_file = self._hitl_decisions_path(prov)
            if decisions_file is not None:
                append_owner_only_jsonl(decisions_file, rec)

            receipt = {
                "ok": True,
                "event_id": event_id,
                "provider_id": pid,
                "artifact_id": aid,
                "evidence_sha256": live_sha,
                "verdict": v,
                "tags": norm_tags,
                "note": norm_note,
                "authorizes_gate": False,
                "recorded_utc": recorded_utc,
                "delivery_state": "decision_recorded",
                "wakeup_state": "delivery_pending" if decisions_file is not None else "not_configured",
                "spoken_summary": sanitize_spoken_summary(
                    f"Recorded media rating {v} for {entry.get('display_name') or aid}. Pending gate decisions remain separate."
                ),
            }
            if idempotency_key:
                self._idempotency.record(idempotency_key, op_fp, receipt)
            return receipt

    def queue_action(
        self,
        payload: Mapping[str, Any],
        *,
        provider_id: Optional[str] = None,
        actor: str = "human",
    ) -> dict[str, Any]:
        """Validated discriminated queue action with optimistic revision, idempotency, and standing guards."""
        clean_args = {k: v for k, v in payload.items() if k not in ("actor",)}
        valid, err = validate_cockpit_tool_args("cockpit.reprioritize_item", clean_args)
        if not valid:
            raise CockpitOperationError("INVALID_QUEUE_ACTION", str(err or "Invalid queue action."), status_code=400)

        pid, prov = self.get_provider(provider_id or clean_args.get("provider_id"))
        action = str(clean_args["action"])
        idempotency_key = clean_args.get("idempotency_key")
        if_revision = clean_args.get("if_revision")

        with self._lock, _queue_writer(prov):
            op_fp = stable_digest({"op": "queue_action", "provider_id": pid, "args": clean_args}, length=64)
            if idempotency_key:
                replay = self._idempotency.lookup(str(idempotency_key), op_fp)
                if replay is not None:
                    return replay

            cur_snap = self.snapshot(provider_id=pid)
            cur_rev = str(cur_snap.get("revision") or "")
            if if_revision and str(if_revision).strip() != cur_rev:
                raise CockpitOperationError(
                    "REVISION_CHANGED",
                    f"Queue revision changed ({if_revision} != {cur_rev}).",
                    status_code=409,
                    recovery_hint="Refresh the queue before mutating.",
                    revision=cur_rev,
                )

            if action not in ("bump", "cancel_queued"):
                clean_args["lane"] = check_lane(str(clean_args["lane"]), cur_snap.get("lanes") or ())
            if action == "add_render":
                prov_str = str(clean_args.get("provenance") or "").strip().lower()
                if any(bad in prov_str for bad in ("synthetic", "fake", "injected")):
                    raise CockpitOperationError("REAL_HISTORY_VIOLATION", "Synthetic provenance is forbidden.", status_code=400)
                tpl = str(clean_args.get("template") or "")
                if tpl not in APPROVED_RENDER_TEMPLATES:
                    raise CockpitOperationError("UNAPPROVED_TEMPLATE", f"Template '{tpl}' is not allowlisted.", status_code=400)

            event_id = make_event_id()
            recorded_utc = utc_now_iso()
            base_dir = self._sidecar_dir_for_provider(prov)
            wq_path = (base_dir / "work_queue.json") if base_dir is not None else None
            applied_local = False

            if wq_path is not None and wq_path.is_file():
                wq_data = json.loads(wq_path.read_text(encoding="utf-8"))
                # A work-queue producer can change the store before publishing its projection.
                if if_revision and cur_snap.get("generation") and wq_data.get("generation") != cur_snap["generation"]:
                    raise CockpitOperationError("REVISION_CHANGED", "Wait for a fresh queue snapshot.", status_code=409)
                items = wq_data.setdefault("items", [])
                paused_lanes = wq_data.setdefault("paused_lanes", {})
                if action == "pause_new_dispatch":
                    paused_lanes[str(clean_args["lane"])] = {"paused": True, "paused_utc": recorded_utc, "note": validate_rationale(clean_args.get("notes") or "")}
                elif action == "resume_dispatch":
                    paused_lanes[str(clean_args["lane"])] = {"paused": False, "resumed_utc": recorded_utc, "note": validate_rationale(clean_args.get("notes") or "")}
                elif action in ("bump", "cancel_queued"):
                    target_id = str(clean_args.get("item_id") or clean_args.get("ref") or "").strip()
                    found = next((it for it in items if str(it.get("id")) == target_id), None)
                    if found is None:
                        raise CockpitOperationError("ITEM_NOT_FOUND", f"Queue item '{target_id}' not found.", status_code=404, revision=cur_rev)
                    if action == "bump" and found.get("status") != "queued":
                        raise CockpitOperationError("NOT_QUEUED", "Only queued items can be bumped.", status_code=409)
                    if action == "cancel_queued":
                        if found.get("status") != "queued":
                            raise CockpitOperationError("CANNOT_CANCEL_NON_QUEUED", f"Cannot cancel item in status '{found.get('status')}'; only queued items may be cancelled.", status_code=409, revision=cur_rev)
                        found["status"] = "cancelled"
                    else:
                        if clean_args.get("tier"):
                            found["tier"] = str(clean_args["tier"])
                        if clean_args.get("score") is not None:
                            found["priority_score"] = int(clean_args["score"])
                    found["updated_utc"] = recorded_utc
                elif action == "add_render":
                    new_id = f"render_{event_id[-8:]}"
                    items.append({
                        "id": new_id,
                        "lane": str(clean_args["lane"]),
                        "tier": str(clean_args.get("tier") or "P0_CRITICAL"),
                        "priority_score": int(clean_args.get("score") if clean_args.get("score") is not None else 950),
                        "status": "queued",
                        "provenance": str(clean_args["provenance"]),
                        "runtime": "standard",
                        "template": str(clean_args["template"]),
                        "ram_gb": float(clean_args.get("ram_gb") or 4.0),
                        "vram_gb": float(clean_args.get("vram_gb") or 16.0),
                        "title": validate_rationale(clean_args["title"], max_chars=200),
                        "notes": validate_rationale(clean_args.get("notes") or ""),
                        "depends_on": list(clean_args.get("depends_on") or []),
                        "artifacts": [],
                        "created_utc": recorded_utc,
                        "updated_utc": recorded_utc,
                    })
                wq_data["generation"] = int(wq_data.get("generation") or 0) + 1
                wq_data["updated_utc"] = recorded_utc
                tmp = wq_path.with_name(f".work_queue.{event_id}.tmp")
                with tmp.open("x", encoding="utf-8") as stream:
                    os.chmod(tmp, OWNER_ONLY_FILE_MODE)
                    json.dump(wq_data, stream, indent=2)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(tmp, wq_path)
                applied_local = True

            decisions_file = self._hitl_decisions_path(prov)
            if decisions_file is not None:
                append_owner_only_jsonl(
                    decisions_file,
                    {
                        "schema": "kvdeck.cockpit.queue_action.v1",
                        "event_id": event_id,
                        "event_kind": "queue_action",
                        "provider_id": pid,
                        "action": action,
                        "args": clean_args,
                        "applied_local": applied_local,
                        "actor": actor,
                        "recorded_utc": recorded_utc,
                    },
                )

            receipt = {
                "ok": True,
                "event_id": event_id,
                "provider_id": pid,
                "action": action,
                "applied_local": applied_local,
                "recorded_utc": recorded_utc,
                "delivery_state": "decision_recorded",
                "wakeup_state": "delivery_pending" if decisions_file is not None else "not_configured",
                "spoken_summary": sanitize_spoken_summary(f"Queue action {action} recorded."),
            }
            if idempotency_key:
                self._idempotency.record(str(idempotency_key), op_fp, receipt)
            return receipt

    def bridge_action(
        self,
        payload: Mapping[str, Any],
        *,
        provider_id: Optional[str] = None,
        actor: str = "human",
    ) -> dict[str, Any]:
        """Record mailbox disposition ack (msg_id+seq+content_digest) or peer follow_up/steer/interrupt."""
        clean_args = {k: v for k, v in payload.items() if k not in ("actor",)}
        valid, err = validate_cockpit_tool_args("cockpit.agent_bridge", clean_args)
        if not valid:
            raise CockpitOperationError("INVALID_BRIDGE_ACTION", str(err or "Invalid bridge action."), status_code=400)
        action = str(clean_args["action"])
        if action == "status":
            raise CockpitOperationError("USE_GET_FOR_STATUS", "Use snapshot/read path for bridge status.", status_code=400)

        pid, prov = self.get_provider(provider_id or clean_args.get("provider_id"))
        idempotency_key = clean_args.get("idempotency_key")

        with self._lock:
            op_fp = stable_digest({"op": "bridge_action", "provider_id": pid, "args": clean_args}, length=64)
            if idempotency_key:
                replay = self._idempotency.lookup(str(idempotency_key), op_fp)
                if replay is not None:
                    return replay

            event_id = make_event_id()
            recorded_utc = utc_now_iso()
            base_dir = self._sidecar_dir_for_provider(prov)

            if action == "ack":
                disp = str(clean_args["disposition"])
                if disp not in VALID_BRIDGE_DISPOSITIONS:
                    raise CockpitOperationError("INVALID_DISPOSITION", f"Invalid disposition {disp!r}.", status_code=400)
                key = f"{clean_args['msg_id']}:{int(clean_args['seq'])}:{clean_args['content_digest']}"
                if base_dir is not None:
                    _ensure_owner_only_dir(base_dir)
                    disp_path = base_dir / "bridge_dispositions.json"
                    existing: dict[str, Any] = {}
                    if disp_path.is_file():
                        try:
                            existing = json.loads(disp_path.read_text(encoding="utf-8"))
                        except (OSError, json.JSONDecodeError):
                            existing = {}
                    existing[key] = {
                        "event_id": event_id,
                        "msg_id": clean_args["msg_id"],
                        "seq": int(clean_args["seq"]),
                        "content_digest": clean_args["content_digest"],
                        "disposition": disp,
                        "note": validate_rationale(clean_args.get("note") or ""),
                        "actor": actor,
                        "recorded_utc": recorded_utc,
                    }
                    tmp = disp_path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(existing, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                    os.chmod(tmp, OWNER_ONLY_FILE_MODE)
                    os.replace(tmp, disp_path)

            decisions_file = self._hitl_decisions_path(prov)
            if decisions_file is not None:
                append_owner_only_jsonl(
                    decisions_file,
                    {
                        "schema": "kvdeck.cockpit.bridge_action.v1",
                        "event_id": event_id,
                        "event_kind": f"bridge_{action}",
                        "provider_id": pid,
                        "action": action,
                        "args": clean_args,
                        "actor": actor,
                        "recorded_utc": recorded_utc,
                    },
                )

            receipt = {
                "ok": True,
                "event_id": event_id,
                "provider_id": pid,
                "action": action,
                "recorded_utc": recorded_utc,
                "delivery_state": "decision_recorded",
                "wakeup_state": "delivery_pending" if decisions_file is not None else "not_configured",
                "spoken_summary": sanitize_spoken_summary(f"Bridge {action} recorded."),
            }
            if idempotency_key:
                self._idempotency.record(str(idempotency_key), op_fp, receipt)
            return receipt

    def get_retro(
        self,
        *,
        task_id: Optional[str] = None,
        last: int = 25,
        cursor: Optional[str] = None,
        provider_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Return bounded allowlisted retro history pages and optional task parent/dependency lineage."""
        pid, prov = self.get_provider(provider_id)
        base_dir = self._sidecar_dir_for_provider(prov)
        hist_path = (base_dir / "work_queue_history.jsonl") if base_dir is not None else None
        records, next_cursor, total = (
            read_allowlisted_retro_records(hist_path, last=last, cursor=cursor)
            if hist_path is not None and hist_path.is_file()
            else ([], None, 0)
        )
        lineage: Optional[dict[str, Any]] = None
        if task_id and str(task_id).strip():
            tid = str(task_id).strip()
            graph_items: list[dict[str, Any]] = []
            wq_path = (base_dir / "work_queue.json") if base_dir is not None else None
            if wq_path is not None and wq_path.is_file():
                try:
                    wq_data = json.loads(wq_path.read_text(encoding="utf-8"))
                    if isinstance(wq_data.get("items"), list):
                        graph_items = [dict(it) for it in wq_data["items"] if isinstance(it, Mapping)]
                except (OSError, json.JSONDecodeError):
                    graph_items = []
            if not graph_items:
                snap = self.snapshot(provider_id=pid)
                graph_items = list(snap.get("ready_frontier") or []) + list(snap.get("waiting_human") or []) + list(snap.get("recent_done") or [])
            lineage = build_task_lineage(graph_items, tid)

        return {
            "ok": True,
            "provider_id": pid,
            "total_records": total,
            "next_cursor": next_cursor,
            "retro_recent": records,
            "lineage": lineage,
            "observed_utc": records[-1]["ts_utc"] if records else None,
            "spoken_summary": sanitize_spoken_summary(
                f"Loaded {len(records)} retro events."
                + (f" Lineage for {task_id} has {len((lineage or {}).get('ancestors_to_task') or [])} nodes." if lineage else "")
            ),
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
        description="A work list that agents keep in the project (.lab_ops/mission_control_v1.json)",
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

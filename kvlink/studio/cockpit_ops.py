"""Cockpit Phase B Helpers: Typed Artifacts, Queue Lanes, Collections & Idempotency."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from kvlink.studio.cockpit_contract import sanitize_spoken_summary
from kvlink.studio.cockpit_media import compute_fd_sha256_and_size, guess_allowlisted_mime, validate_media_filepath

_ABS_PATH_RE = re.compile(r"(?:file://)?(?:/[A-Za-z0-9._:@\-]+){2,}")
_ARTIFACT_ROLE_BY_EXT: dict[str, str] = {
    ".mp4": "video", ".webm": "video", ".mov": "video",
    ".wav": "audio", ".mp3": "audio", ".ogg": "audio", ".flac": "audio",
    ".png": "contact_sheet", ".jpg": "image", ".jpeg": "image", ".webp": "image",
    ".md": "report", ".json": "telemetry", ".vtt": "caption", ".txt": "transcript",
}


class CockpitOperationError(Exception):
    """Structured error carrying HTTP status code, machine error_code, and recovery hints."""

    def __init__(
        self,
        error_code: str,
        message: str,
        *,
        status_code: int = 400,
        recovery_hint: str = "",
        candidates: Optional[Sequence[Mapping[str, Any]]] = None,
        revision: str = "",
    ) -> None:
        super().__init__(message)
        self.error_code = str(error_code)
        self.status_code = int(status_code)
        self.recovery_hint = str(recovery_hint)
        self.candidates = [dict(c) for c in (candidates or [])[:3]]
        self.revision = str(revision)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def utc_future_iso(seconds: int) -> str:
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def stable_digest(payload: Any, *, prefix: str = "", length: int = 16) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str).encode("utf-8")
    hx = hashlib.sha256(raw).hexdigest()
    return f"{prefix}{hx[:length]}" if length > 0 else f"{prefix}{hx}"


def strip_local_paths_from_text(text: Any) -> str:
    """Replace raw local filesystem paths in wire prose with safe basenames only."""
    raw = str(text if text is not None else "")
    if not raw:
        return ""
    raw = re.sub(r"\s*\|\s*Artifacts:\s*.*$", "", raw, flags=re.IGNORECASE)

    def _repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok.startswith("file://"):
            tok = tok[len("file://") :]
        return Path(tok).name or "[local-file]"

    return _ABS_PATH_RE.sub(_repl, raw).strip()


def _safe_artifact_id(item_id: str, idx: int, name: str, sha: str) -> str:
    base = re.sub(r"[^A-Za-z0-9._\-]+", "_", f"{item_id}_{idx}_{Path(name).stem}").strip("_")
    suffix = sha[:8] if len(sha) >= 8 else f"a{idx}"
    return f"art_{base[:72]}_{suffix}" if base else f"art_{idx}_{suffix}"


def _probe_local_artifact(raw_path: str) -> tuple[str, int, Optional[str], str]:
    ok, real_p, _ = validate_media_filepath(raw_path)
    if not ok or real_p is None:
        return "", 0, None, "unverified"
    mime = guess_allowlisted_mime(real_p)
    try:
        fd = os.open(raw_path, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            sha, sz = compute_fd_sha256_and_size(fd)
            return sha, sz, mime, "ready"
        finally:
            os.close(fd)
    except OSError:
        return "", 0, mime, "missing"


def normalize_artifacts_list(
    raw_artifacts: Any,
    *,
    item_id: str,
    server_allowlist: Optional[dict[str, dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """Normalize raw paths or typed artifact dicts; keep local paths strictly server-side."""
    if not isinstance(raw_artifacts, list):
        return []
    out: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw_artifacts):
        if isinstance(entry, str):
            raw_path = entry.strip()
            if not raw_path:
                continue
            disp = Path(raw_path).name or f"artifact_{idx + 1}"
            sha, sz, mime, status = _probe_local_artifact(raw_path)
            ext = Path(disp).suffix.lower()
            aid = _safe_artifact_id(item_id, idx, disp, sha)
            art: dict[str, Any] = {
                "artifact_id": aid,
                "version": sha[:16] if sha else f"v0_{idx + 1}",
                "sha256": sha,
                "media_type": mime or "application/octet-stream",
                "size_bytes": sz,
                "role": _ARTIFACT_ROLE_BY_EXT.get(ext, "artifact"),
                "display_name": disp,
                "observed_utc": None,
                "status": status,
                "metrics": [],
                "alt_text": disp,
            }
            if server_allowlist is not None:
                server_allowlist[aid] = {**art, "local_path": raw_path, "raw_path": raw_path}
            out.append(art)
            continue

        if not isinstance(entry, Mapping):
            continue
        raw_path = str(entry.get("local_path") or entry.get("path") or "").strip()
        disp = sanitize_spoken_summary(
            entry.get("display_name") or (Path(raw_path).name if raw_path else "") or entry.get("artifact_id") or f"artifact_{idx + 1}",
            max_words=24,
        )
        sha = str(entry.get("sha256") or "").strip()
        sz = int(entry.get("size_bytes") or 0) if isinstance(entry.get("size_bytes"), (int, float)) else 0
        mime = str(entry.get("media_type") or "").strip()
        status = str(entry.get("status") or "").strip()
        if raw_path and (len(sha) != 64 or not mime or not status):
            p_sha, p_sz, p_mime, p_status = _probe_local_artifact(raw_path)
            sha = sha if len(sha) == 64 else p_sha
            sz = sz if sz > 0 else p_sz
            mime = mime or (p_mime or "")
            status = status or p_status
        ext = Path(disp).suffix.lower()
        aid = str(entry.get("artifact_id") or "").strip() or _safe_artifact_id(item_id, idx, disp, sha)
        metrics_raw = entry.get("metrics")
        art = {
            "artifact_id": aid,
            "version": str(entry.get("version") or (sha[:16] if sha else f"v0_{idx + 1}")).strip(),
            "sha256": sha,
            "media_type": mime or "application/octet-stream",
            "size_bytes": max(0, sz),
            "role": str(entry.get("role") or _ARTIFACT_ROLE_BY_EXT.get(ext, "artifact")).strip(),
            "display_name": disp,
            "observed_utc": str(entry.get("observed_utc")).strip() if entry.get("observed_utc") else None,
            "status": status or ("ready" if sha else "unverified"),
            "metrics": [dict(m) for m in metrics_raw if isinstance(m, Mapping)] if isinstance(metrics_raw, list) else [],
            "alt_text": sanitize_spoken_summary(entry.get("alt_text") or disp, max_words=40),
        }
        for opt_k in ("companions", "caption_ref", "transcript_ref", "comparison_id", "comparison_role"):
            if entry.get(opt_k) is not None:
                art[opt_k] = entry[opt_k]
        if server_allowlist is not None and raw_path:
            server_allowlist[aid] = {**art, "local_path": raw_path, "raw_path": raw_path}
        out.append(art)
    return out


PERSON = "person"  # the lane of what waits for somebody. A queue may call it after one: `human_…`


def lanes_of(snapshot: Mapping[str, Any], more: Sequence[Any] = ()) -> list[str]:
    """The lanes that the queue on this computer has, and the graphics cards that are reported. Empty: nobody has named any."""
    rows = [*(snapshot.get("queue_lanes") or ()), *(snapshot.get("ready_frontier") or ())]
    cards = (snapshot.get("fleet_health") or {}).get("gpus") or ()
    names = [*more, *(r.get("lane") for r in rows if isinstance(r, Mapping)), *(g.get("id") for g in cards if isinstance(g, Mapping))]
    return sorted({str(n).strip() for n in names if n and str(n).strip()})


def check_lane(lane: str, known: Sequence[str]) -> str:
    """The lane as the queue calls it. Where the queue names none, any name will do."""
    if lane == PERSON and lane not in known:
        lane = next((k for k in known if k.startswith("human_")), lane)
    if known and lane not in known:
        raise CockpitOperationError("UNKNOWN_LANE", f"There is no lane {lane!r} here. The lanes are: {', '.join(known)}.", status_code=400)
    return lane


def is_card_lane(lane: str) -> bool:
    return lane not in ("cpu", PERSON) and not lane.startswith("human_")


def build_queue_lanes(
    ready_frontier: Sequence[Mapping[str, Any]],
    raw_lanes: Any = None,
    paused_lanes: Optional[Mapping[str, Any]] = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build structured `queue_lanes[]` splitting queued, eligible, blocked, and running."""
    paused_map = dict(paused_lanes or {})
    if isinstance(raw_lanes, list) and raw_lanes:
        lanes_out: list[dict[str, Any]] = []
        counts = {"queued": 0, "eligible": 0, "blocked": 0, "running": 0}
        for ln in raw_lanes:
            if not isinstance(ln, Mapping):
                continue
            lid = str(ln.get("lane") or ln.get("id") or "default").strip()
            tasks = [dict(t) for t in (ln.get("tasks") or []) if isinstance(t, Mapping)]
            running_ids = [str(x) for x in (ln.get("running_ids") or []) if str(x)]
            paused = bool(ln.get("paused", False) or (isinstance(paused_map.get(lid), Mapping) and paused_map[lid].get("paused")))
            q_cnt = int(ln.get("queued_count", sum(1 for t in tasks if t.get("status") == "queued")))
            e_cnt = int(ln.get("eligible_count", sum(1 for t in tasks if t.get("eligibility") == "eligible")))
            b_cnt = int(ln.get("blocked_count", sum(1 for t in tasks if t.get("eligibility") == "blocked")))
            r_cnt = int(ln.get("running_count", len(running_ids)))
            counts["queued"] += q_cnt
            counts["eligible"] += e_cnt
            counts["blocked"] += b_cnt
            counts["running"] += r_cnt
            lanes_out.append({
                "lane": lid, "paused": paused, "running_ids": running_ids,
                "queued_count": q_cnt, "eligible_count": e_cnt, "blocked_count": b_cnt, "running_count": r_cnt,
                "tasks": tasks,
            })
        return lanes_out, counts

    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in ready_frontier:
        lid = str(item.get("lane") or item.get("slot_class") or "cpu").strip()
        grouped.setdefault(lid, []).append(dict(item))

    lanes_out = []
    counts = {"queued": 0, "eligible": 0, "blocked": 0, "running": 0}
    for lid in sorted(grouped.keys()):
        paused = bool(isinstance(paused_map.get(lid), Mapping) and paused_map[lid].get("paused"))
        running_ids: list[str] = []
        tasks: list[dict[str, Any]] = []
        q_cnt = e_cnt = b_cnt = r_cnt = 0
        for idx, it in enumerate(grouped[lid]):
            st = str(it.get("status") or "").strip().lower()
            if not st:
                st = "running" if str(it.get("title") or "").startswith("[RUNNING]") else "queued"
            skips = list(it.get("skip_reasons") or [])
            if paused and st == "queued" and not any(isinstance(s, Mapping) and s.get("code") == "lane_paused" for s in skips):
                skips.append({"code": "lane_paused", "source": "work_queue"})
            if st == "running":
                r_cnt += 1
                running_ids.append(str(it.get("id") or ""))
                elig = "running"
            elif skips:
                q_cnt += 1
                b_cnt += 1
                elig = "blocked"
            else:
                q_cnt += 1
                e_cnt += 1
                elig = "eligible"
            tasks.append({
                "id": str(it.get("id") or ""),
                "slot_ref": str(it.get("slot_ref") or f"#{idx + 1}"),
                "title": str(it.get("title") or ""),
                "status": st,
                "tier": str(it.get("tier") or it.get("priority") or "P2_NORMAL"),
                "priority_score": int(it.get("priority_score") or round(float(it.get("score_10") or 0) * 100)),
                "depends_on": list(it.get("depends_on") or []),
                "skip_reasons": skips,
                "eligibility": elig,
                "provenance": str(it.get("provenance") or "unknown"),
                "parent_id": str(it.get("parent_id") or ""),
            })
        counts["queued"] += q_cnt
        counts["eligible"] += e_cnt
        counts["blocked"] += b_cnt
        counts["running"] += r_cnt
        lanes_out.append({
            "lane": lid, "paused": paused, "running_ids": running_ids,
            "queued_count": q_cnt, "eligible_count": e_cnt, "blocked_count": b_cnt, "running_count": r_cnt,
            "tasks": tasks,
        })
    return lanes_out, counts


def build_collections_meta(
    provider_id: str,
    waiting_human: Sequence[Mapping[str, Any]],
    ready_frontier: Sequence[Mapping[str, Any]],
    artifacts_flat: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Produce scoped list handles & revisions for ordinal bindings (`#1..#N`)."""
    exp = utc_future_iso(600)
    return {
        "waiting_human": {
            "collection": "waiting_human",
            "provider_id": provider_id,
            "list_id": f"{provider_id}:waiting_human",
            "list_revision": stable_digest([(w.get("decision_id"), w.get("decision_version"), w.get("resolved"), w.get("deferred")) for w in waiting_human], prefix="lrev_"),
            "filter": "default",
            "sort": "tier_score_id",
            "count": len(waiting_human),
            "expires_utc": exp,
        },
        "queue": {
            "collection": "queue",
            "provider_id": provider_id,
            "list_id": f"{provider_id}:queue",
            "list_revision": stable_digest([(q.get("id"), q.get("tier"), q.get("priority_score"), q.get("status")) for q in ready_frontier], prefix="lrev_"),
            "filter": "active",
            "sort": "tier_score_id",
            "count": len(ready_frontier),
            "expires_utc": exp,
        },
        "media": {
            "collection": "media",
            "provider_id": provider_id,
            "list_id": f"{provider_id}:media",
            "list_revision": stable_digest([(a.get("artifact_id"), a.get("version"), a.get("sha256")) for a in artifacts_flat], prefix="lrev_"),
            "filter": "allowlisted",
            "sort": "card_order",
            "count": len(artifacts_flat),
            "expires_utc": exp,
        },
    }


class IdempotencyLedger:
    """Thread-safe idempotency receipt store (same key+op -> replay; same key+diff op -> 409)."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._records: dict[str, dict[str, Any]] = {}

    def lookup(self, key: str, op_fingerprint: str) -> Optional[dict[str, Any]]:
        cleaned = str(key or "").strip()
        if not cleaned:
            return None
        with self._lock:
            existing = self._records.get(cleaned)
            if existing is None:
                return None
            if existing["op_fingerprint"] != op_fingerprint:
                raise CockpitOperationError(
                    "IDEMPOTENCY_CONFLICT",
                    f"idempotency_key {cleaned!r} was already used for a different operation.",
                    status_code=409,
                    recovery_hint="Generate a fresh idempotency_key for a new operation.",
                )
            receipt = dict(existing["receipt"])
            receipt["idempotent_replay"] = True
            return receipt

    def record(self, key: str, op_fingerprint: str, receipt: Mapping[str, Any]) -> None:
        cleaned = str(key or "").strip()
        if not cleaned:
            return
        with self._lock:
            self._records[cleaned] = {"op_fingerprint": op_fingerprint, "receipt": dict(receipt), "recorded_utc": utc_now_iso()}


def make_event_id() -> str:
    return f"evt_{uuid.uuid4().hex[:16]}"

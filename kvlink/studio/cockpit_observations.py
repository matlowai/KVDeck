"""Allowlisted, read-only projections for the Studio cockpit.

A scheduler declaration, an observed device sample and a completed experiment
are separate records. Do not manufacture a reading from another source.
"""
from __future__ import annotations

import math
import re
from typing import Any, Mapping

from .cockpit_contract import sanitize_spoken_summary
from .cockpit_ops import strip_local_paths_from_text

_LABEL = re.compile(r"\b(?:HIDDEN_WIN_RESCUED|TRUE_KILL|PROMOTE)\b")
_NEGATIVE = re.compile(r"\b(?:not|never|no|don't|cannot|without|avoid|pending|if|may|might|should|would|could|do not)\s+(?:a\s+)?$", re.I)
_KV = re.compile(r"(?<![a-z0-9])(?:kv|kvb3|kvbridge|pro-?kv|kvdeck_(?:os|core)|e8p)(?![a-z0-9])", re.I)


def _text(value: Any, words: int = 64) -> str:
    if not isinstance(value, str):
        return ""
    return sanitize_spoken_summary(strip_local_paths_from_text(value), max_words=words)


def _positive(value: Any) -> bool:
    return type(value) is int and value > 0


def focus_view(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        return {}
    out = {}
    if raw.get("mode") in ("ship_focus", "space_heater"):
        out["mode"] = raw["mode"]
    if type(raw.get("p0_ram_shield")) is bool:
        out["p0_ram_shield"] = raw["p0_ram_shield"]
    if isinstance(raw.get("arcs"), list):
        out["arcs"] = [_text(s, 8) for s in raw["arcs"] if isinstance(s, str) and s.strip()]
    for key in ("note", "updated_utc"):
        if value := _text(raw.get(key)):
            out[key] = value
    return out


def resident_view(raw: Any) -> dict[str, Any]:
    result = {}
    if not isinstance(raw, Mapping):
        return result
    for key, item in raw.items():
        if not isinstance(item, Mapping) or not isinstance(key, str) or not key.strip():
            continue
        row = {k: _text(item[k], 16) for k in ("lane", "service_name", "state", "updated_utc")
               if isinstance(item.get(k), str)}
        if _positive(item.get("port")) and item["port"] <= 65535:
            row["port"] = item["port"]
        for name in ("ram_gb", "vram_gb"):
            v = item.get(name)
            if type(v) in (float, int) and v >= 0 and math.isfinite(v):
                row[name] = v
        if type(item.get("evictable")) is bool:
            row["evictable"] = item["evictable"]
        result[_text(key, 4)] = row
    return result


def clip_fields(item: Mapping[str, Any]) -> dict[str, Any]:
    """Never infer a one-clip pass from an absent gate or an upstream job ID."""
    if item.get("provenance") != "live_render":
        return {}
    fields = {}
    for name in ("clip_budget", "requested_clip_budget", "effective_clip_budget"):
        if _positive(item.get(name)):
            fields[name] = item[name]
    for name in ("sniff_clamped", "sniff_first_required", "operator_multi_clip_approved"):
        if type(item.get(name)) is bool:
            fields[name] = item[name]
    if item.get("sniff_passed_id"):
        fields["sniff_passed_id"] = _text(item["sniff_passed_id"], 1)
    if any(isinstance(reason, Mapping) and reason.get("code") == "sniff_first_required"
           for reason in item.get("skip_reasons") or []):
        fields["sniff_first_required"] = True
    return fields


def queue_observations(queue: Mapping[str, Any]) -> dict[str, Any]:
    """Extract only the public render metadata and dated, completed receipt excerpts."""
    items = [i for i in queue.get("items") or [] if isinstance(i, Mapping) and i.get("id")]
    renders = {i["id"]: clip_fields(i) for i in items
               if i.get("provenance") == "live_render" and i.get("status") in ("queued", "running")}
    completed = [i for i in items if i.get("status") == "done"]
    return {
        "queue_generation": queue.get("generation"),
        "render_limits": renders,
        "quality_receipts": quality_receipts(completed),
    }


def annotate_renders(rows, generation, telemetry):
    """Join only an exact producer generation. Prefer the projection on conflicts."""
    aligned = _positive(generation) and telemetry.get("queue_generation") == generation
    limits = telemetry.get("render_limits", {}) if aligned else {}
    for row in rows:
        if row.get("provenance") == "live_render":
            row.update({**limits.get(row.get("id"), {}), **clip_fields(row)})


def quality_receipts(items) -> list[dict[str, Any]]:
    """Identify individual mentions, never turn one arm's verdict into a task verdict."""
    results = {}
    for item in items:
        if not isinstance(item, Mapping) or not item.get("id"):
            continue
        if item.get("provenance") in ("synthetic", "fake", "injected"):
            continue
        if item.get("status") and item["status"] not in ("completed", "done"):
            continue
        task_id = _text(item["id"], 1)
        title = _text(item.get("title"), 38)
        arc = _text(item.get("arc_id") or item.get("arc"), 1)
        stage = _text(item.get("stage"), 1)
        # The product name by itself also occurs in unrelated H3 and policy work.
        # Prefer explicit task classification, even when a title mentions a KV file.
        if arc.startswith("arc") and not arc.startswith("arc1_") and "kv_quality" not in stage:
            continue
        if not _KV.search(" ".join([task_id, title, stage, arc])):
            continue
        summary = _text(item.get("summary") or item.get("result_summary"), 256)
        if not summary:
            continue
        for match in _LABEL.finditer(summary):
            label = match[0]
            if _NEGATIVE.search(summary[:match.start()]) or summary[match.end():].lstrip().startswith("?"):
                continue
            key = (task_id, label)
            if key in results:
                continue
            left = max(0, match.start()-75)
            right = min(len(summary), match.end()+90)
            excerpt = ("…" if left else "") + summary[left:right] + ("…" if right < len(summary) else "")
            results[key] = {
                "id": task_id, "title": title, "label": label, "excerpt": excerpt,
                "stage": stage, "arc_id": arc,
                "observed_utc": _text(item.get("finished_utc") or item.get("completed_utc") or item.get("observed_utc")) or None,
            }
    return sorted(results.values(), key=lambda x: x["observed_utc"] or "", reverse=True)[:24]


def merge_quality(snapshot, telemetry, done):
    """Re-validate the public excerpts as they pass through the second normalizer."""
    excerpts = []
    for source in (telemetry, snapshot):
        for row in source.get("quality_receipts") or []:
            if isinstance(row, Mapping) and isinstance(row.get("label"), str) and _LABEL.fullmatch(row["label"]):
                if isinstance(row.get("excerpt"), str) and row["label"] in row["excerpt"]:
                    excerpts.append({"id": row.get("id"), "title": row.get("title"),
                                     "summary": row.get("excerpt"), "observed_utc": row.get("observed_utc"),
                                     "arc_id": row.get("arc_id"), "stage": row.get("stage")})
    return quality_receipts([*done, *excerpts, *(snapshot.get("benchmark_receipts") or [])])

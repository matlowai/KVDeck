"""Cockpit Telemetry & Retro Lineage Helpers (Honest Observations, Zero Fabricated Timestamps)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from kvlink import host_memory
from kvlink.studio.cockpit_contract import sanitize_spoken_summary
from kvlink.studio.cockpit_observations import queue_observations
from kvlink.studio.cockpit_ops import stable_digest, strip_local_paths_from_text


def read_allowlisted_retro_records(
    history_path: Path,
    *,
    last: int = 25,
    cursor: Optional[str] = None,
) -> tuple[list[dict[str, Any]], Optional[str], int]:
    """Read bounded, allowlisted retro records with stable reverse-index pagination cursor."""
    if not history_path.is_file():
        return [], None, 0
    rows: list[dict[str, Any]] = []
    try:
        for idx, raw in enumerate(history_path.read_text(encoding="utf-8").splitlines(), start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, Mapping):
                continue
            ev_id = str(
                rec.get("event_id")
                or stable_digest(
                    {"line": idx, "ts": rec.get("ts_utc"), "task_id": rec.get("task_id"), "event": rec.get("event")},
                    prefix="revt_",
                )
            )
            rows.append({
                "event_id": ev_id,
                "ts_utc": rec.get("ts_utc"),
                "event": str(rec.get("event") or "unknown"),
                "task_id": str(rec.get("task_id") or ""),
                "lane": str(rec.get("lane") or ""),
                "tier": str(rec.get("tier") or ""),
                "status": str(rec.get("status") or ""),
                "provenance": str(rec.get("provenance") or "unknown"),
                "agent_id": str(rec.get("agent_id") or ""),
                "arc": str(rec.get("arc") or ""),
                "stage": str(rec.get("stage") or ""),
                "parent_id": str(rec.get("parent_id") or ""),
                "depends_on": [str(d) for d in (rec.get("depends_on") or []) if str(d)],
                "title": sanitize_spoken_summary(strip_local_paths_from_text(rec.get("title") or ""), max_words=30),
                "decision_note": sanitize_spoken_summary(strip_local_paths_from_text(rec.get("decision_note") or ""), max_words=40),
                "result_summary": sanitize_spoken_summary(strip_local_paths_from_text(rec.get("result_summary") or ""), max_words=40),
                "elapsed_s": rec.get("elapsed_s"),
                "artifact_names": [Path(str(a)).name for a in (rec.get("artifacts") or []) if str(a)],
            })
    except OSError:
        return [], None, 0

    total = len(rows)
    limit = max(1, min(100, int(last)))
    end_idx = total
    if cursor:
        try:
            end_idx = max(0, min(total, int(cursor)))
        except ValueError:
            end_idx = total
    start_idx = max(0, end_idx - limit)
    return rows[start_idx:end_idx], (str(start_idx) if start_idx > 0 else None), total


def build_task_lineage(items: Sequence[Mapping[str, Any]], task_id: str) -> dict[str, Any]:
    """Walk `parent_id` separately from `depends_on`, reporting unknown/missing_parent/cycle flags."""
    by_id = {
        str(it.get("id") or it.get("task_id") or ""): dict(it)
        for it in items
        if str(it.get("id") or it.get("task_id") or "")
    }
    target = by_id.get(task_id)
    if target is None:
        return {
            "task_id": task_id,
            "unknown_task": True,
            "missing_parent": False,
            "cycle_detected": False,
            "truncated": False,
            "ancestors_to_task": [],
            "children": [],
            "depends_on": [],
        }

    ancestors: list[dict[str, Any]] = []
    seen: set[str] = set()
    cur: Optional[dict[str, Any]] = target
    missing_parent = cycle_detected = truncated = False
    while cur is not None:
        cid = str(cur.get("id") or cur.get("task_id") or "")
        if cid in seen:
            cycle_detected = True
            break
        if len(ancestors) >= 32:
            truncated = True
            break
        seen.add(cid)
        ancestors.append({
            "id": cid,
            "title": sanitize_spoken_summary(cur.get("title") or cid, max_words=24),
            "status": str(cur.get("status") or "unknown"),
            "parent_id": str(cur.get("parent_id") or ""),
            "depends_on": [str(d) for d in (cur.get("depends_on") or []) if str(d)],
        })
        pid = str(cur.get("parent_id") or "").strip()
        if not pid:
            break
        if pid not in by_id:
            missing_parent = True
            break
        cur = by_id[pid]
    ancestors.reverse()
    children = [
        {
            "id": str(it.get("id") or ""),
            "title": sanitize_spoken_summary(it.get("title") or "", max_words=24),
            "status": str(it.get("status") or "unknown"),
        }
        for it in by_id.values()
        if str(it.get("parent_id") or "").strip() == task_id
    ]
    return {
        "task_id": task_id,
        "unknown_task": False,
        "missing_parent": missing_parent,
        "cycle_detected": cycle_detected,
        "truncated": truncated,
        "ancestors_to_task": ancestors,
        "children": children,
        "depends_on": [str(d) for d in (target.get("depends_on") or []) if str(d)],
    }


def benchmark_receipts(data: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Only explicit counts from completed producer receipts, never endpoint estimates."""
    out = []
    for item in data.get("items") or []:
        if not isinstance(item, Mapping) or item.get("status") != "done":
            continue
        summary = sanitize_spoken_summary(strip_local_paths_from_text(item.get("result_summary")), max_words=180)
        if not summary or not re.search(r"\bC8\b|KVB3|E8P|PRO-KV|MeanGen|MaxGen", summary, re.I):
            continue

        def count(label: str):
            # Multiple study arms or relative deltas cannot stand in for a single run.
            if len(re.findall(rf"\b{label}\b", summary, re.I)) != 1:
                return None
            match = re.search(rf"\b{label}\s*[:=]\s*(\d+(?:\.\d+)?)(?![.\d,]|\s*%)", summary, re.I)
            return float(match[1]) if match else None

        cutoffs = count("cutoffs")
        if cutoffs is None:
            matches = re.findall(r"(?<![.\d])([0-9]+)\s+cutoffs\b", summary, re.I)
            if len(matches) == 1 and len(re.findall(r"\bcutoffs\b", summary, re.I)) == 1:
                cutoffs = int(matches[0])
        out.append({
            "id": str(item.get("id") or ""),
            "title": sanitize_spoken_summary(strip_local_paths_from_text(item.get("title")), max_words=25),
            "lane": item.get("lane"), "provenance": item.get("provenance"),
            "arc_id": item.get("arc"), "stage": item.get("stage"),
            "observed_utc": item.get("completed_utc"), "summary": summary,
            "mean_gen": count("MeanGen"), "max_gen": count("MaxGen"), "cutoffs": cutoffs,
            "rates": [float(x) for x in re.findall(r"(?<![.,\d])(\d+(?:\.\d+)?)\s*tok/s\b", summary, re.I)[:10]],
        })
    return sorted(out, key=lambda r: r["observed_utc"] or "", reverse=True)[:12]


def load_sidecar_telemetry(base_dir: Optional[Path]) -> dict[str, Any]:
    """Read optional sibling `.lab_ops` telemetry files honestly (never synthesize timestamps)."""
    omissions: list[dict[str, str]] = []
    observed_by_source: dict[str, dict[str, Any]] = {}
    floor_gib = host_memory.ram_floor_gib()
    fleet_health: dict[str, Any] = {
        "observed_utc": None,
        "stale": True,
        "status": "unknown",
        "host_ram": {"available_gib": None, "total_gib": None, "floor_gib": floor_gib, "state": "unknown"},
        "watchdogs": {
            "ctx": {"armed": None, "observed_utc": None, "status": "unknown"},
            "eager_llm": {"status": "unknown", "observed_utc": None},
            "hitl_bus": {"status": "unknown", "observed_utc": None},
        },
        "gpus": [],
    }
    bridge_feed: list[dict[str, Any]] = []
    local_llms: list[dict[str, Any]] = []
    retro_recent: list[dict[str, Any]] = []

    if base_dir is None or not base_dir.is_dir():
        omissions.append({"source": "sidecar_telemetry", "reason": "base_dir_unavailable"})
        return {
            "fleet_health": fleet_health,
            "bridge_feed": bridge_feed,
            "local_llms": local_llms,
            "retro_recent": retro_recent,
            "observed_by_source": observed_by_source,
            "omissions": omissions,
        }

    receipts = []
    observed_queue = {}
    lanes: list[str] = []
    queue_file = base_dir / "work_queue.json"
    if queue_file.is_file():
        try:
            queue = json.loads(queue_file.read_text(encoding="utf-8"))
            if isinstance(queue, Mapping):
                receipts = benchmark_receipts(queue)
                observed_queue = queue_observations(queue)
                # Also of what is done: a lane that has nothing to do just now is still one.
                lanes = [*(str(i["lane"]) for i in queue.get("items") or () if isinstance(i, Mapping) and i.get("lane")), *(queue.get("paused_lanes") or ())]
        except (OSError, ValueError, TypeError):
            omissions.append({"source": "benchmark_receipts", "reason": "read_error"})

    hb_path = base_dir / "heartbeat.json"
    if hb_path.is_file():
        try:
            hb_raw = json.loads(hb_path.read_text(encoding="utf-8"))
            hb_meta = hb_raw.get("_meta") if isinstance(hb_raw.get("_meta"), Mapping) else {}
            hb_data = hb_raw.get("data") if isinstance(hb_raw.get("data"), Mapping) else hb_raw
            hb_obs = str(hb_data.get("timestamp") or hb_meta.get("written_at") or "").strip() or None
            observed_by_source["fleet_health"] = {"observed_utc": hb_obs, "status": "live" if hb_obs else "unknown"}
            gpus_out = [
                {
                    "id": str(g.get("id") or ""),
                    "name": str(g.get("name") or ""),
                    "util_pct": g.get("util_pct"),
                    "power_w": g.get("power_w"),
                    "vram_used_mib": g.get("mem_used_mib"),
                    "vram_total_mib": g.get("mem_total_mib"),
                    "temp_c": g.get("temp_c"),
                    "observed_utc": hb_obs,
                    "axes": {
                        "execution": "idle" if g.get("idle") is True else ("active" if g.get("idle") is False else "unknown"),
                        "verification": "unknown",
                        "integration": "unknown",
                        "connectivity": "ok" if hb_obs else "unknown",
                    },
                }
                for g in (hb_data.get("gpus") or [])
                if isinstance(g, Mapping)
            ]
            hm = hb_data.get("host_memory") if isinstance(hb_data.get("host_memory"), Mapping) else {}
            avail = hm.get("available_gib") if hm.get("available_gib") is not None else hm.get("mem_available_gib", hm.get("mem_available_gb"))
            total = hm.get("total_gib") if hm.get("total_gib") is not None else hm.get("mem_total_gib", hm.get("mem_total_gb"))
            ram_state = "unknown"
            if isinstance(avail, (int, float)):
                ram_state = "critical" if avail < floor_gib else ("tight" if avail < host_memory.ram_yellow_gib(floor_gib) else "ok")
            fleet_health.update({
                "observed_utc": hb_obs,
                "stale": hb_obs is None,
                "status": "observed" if hb_obs else "unknown",
                "host_ram": {"available_gib": avail, "total_gib": total, "floor_gib": floor_gib, "state": ram_state},
                "gpus": gpus_out,
            })
            for ep in hb_data.get("http_endpoints") or []:
                if isinstance(ep, Mapping):
                    local_llms.append({
                        "name": str(ep.get("name") or ""),
                        "status": ("healthy" if ep["ok"] else "down") if type(ep.get("ok")) is bool else "unknown",
                        "gpu_id": ep.get("gpu_id"),
                        **{k: ep[k] for k in ("mean_gen", "max_gen", "cutoffs", "c8_tps", "overlap", "job_id")
                           if k in ep},
                        "observed_utc": hb_obs,
                        "latency_ms": ep.get("latency_ms"),
                    })
        except (OSError, ValueError, json.JSONDecodeError):
            omissions.append({"source": "fleet_health", "reason": "heartbeat_parse_error"})
    else:
        omissions.append({"source": "fleet_health", "reason": "heartbeat_missing"})

    ctx_path = base_dir / "ctx_watchdog_state.json"
    if ctx_path.is_file():
        try:
            ctx_raw = json.loads(ctx_path.read_text(encoding="utf-8"))
            fleet_health["watchdogs"]["ctx"] = {
                "armed": bool(ctx_raw.get("armed")) if "armed" in ctx_raw else None,
                "last_fired_tokens": ctx_raw.get("last_fired_tokens"),
                "rearm_count": ctx_raw.get("rearm_count"),
                "observed_utc": ctx_raw.get("observed_utc"),
                "status": ("armed" if ctx_raw["armed"] else "disarmed") if "armed" in ctx_raw else "unknown",
            }
        except (OSError, ValueError, json.JSONDecodeError):
            omissions.append({"source": "ctx_watchdog", "reason": "parse_error"})

    disp_path = base_dir / "bridge_dispositions.json"
    dispositions: dict[str, dict[str, Any]] = {}
    if disp_path.is_file():
        try:
            loaded = json.loads(disp_path.read_text(encoding="utf-8"))
            if isinstance(loaded, Mapping):
                dispositions = {str(k): dict(v) for k, v in loaded.items() if isinstance(v, Mapping)}
        except (OSError, ValueError, json.JSONDecodeError):
            pass

    hist_candidates = [base_dir / "AGENT_HISTORY.jsonl", base_dir.parent / "design_studio_astra63" / "AGENT_HISTORY.jsonl"]
    bridge_hist = next((p for p in hist_candidates if p.is_file()), None)
    if bridge_hist is not None:
        try:
            raw_lines = [ln.strip() for ln in bridge_hist.read_text(encoding="utf-8").splitlines() if ln.strip()]
            for ln in raw_lines[-12:]:
                try:
                    ev = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if not isinstance(ev, Mapping):
                    continue
                mid, seq, sha = str(ev.get("id") or ""), int(ev.get("seq") or 0), str(ev.get("sha256") or "")
                disp = dispositions.get(f"{mid}:{seq}:{sha}")
                bridge_feed.append({
                    "msg_id": mid,
                    "seq": seq,
                    "content_digest": sha,
                    "kind": str(ev.get("kind") or "message"),
                    "reply_to": ev.get("reply_to"),
                    "observed_utc": ev.get("observed_utc"),
                    "summary": sanitize_spoken_summary(strip_local_paths_from_text(ev.get("markdown") or ""), max_words=45),
                    "disposition": disp.get("disposition") if disp else None,
                    "ack_note": disp.get("note") if disp else None,
                })
            observed_by_source["bridge"] = {
                "observed_utc": bridge_feed[-1]["observed_utc"] if bridge_feed else None,
                "status": "live" if bridge_feed else "empty",
            }
        except OSError:
            omissions.append({"source": "bridge", "reason": "read_error"})
    else:
        omissions.append({"source": "bridge", "reason": "bridge_history_missing"})

    wq_hist = base_dir / "work_queue_history.jsonl"
    if wq_hist.is_file():
        retro_recent = read_allowlisted_retro_records(wq_hist, last=25)[0]
        observed_by_source["retro"] = {
            "observed_utc": retro_recent[-1]["ts_utc"] if retro_recent else None,
            "status": "live" if retro_recent else "empty",
        }
    else:
        omissions.append({"source": "retro", "reason": "history_missing"})

    return {
        **observed_queue,
        "lanes": lanes,
        "benchmark_receipts": receipts,
        "fleet_health": fleet_health,
        "bridge_feed": bridge_feed,
        "local_llms": local_llms,
        "retro_recent": retro_recent,
        "observed_by_source": observed_by_source,
        "omissions": omissions,
    }

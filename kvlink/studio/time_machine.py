"""Persistent Time-Machine DB, Content-Addressed TurnFrames & OTel/DAW Timeline Store.

Pure Python stdlib (SQLite WAL + optional git-plumbing tree OIDs — zero `git worktree`,
zero external dependencies, zero workspace pollution).

Unifies KVLink Studio's live mutable state (`StudioKernel.active_bricks`, `WorkingMemoryBoard`,
active Lens/Project) with immutable per-turn `TurnFrame` forensics and an OTel-style multi-track
DAW/NLE timeline (`user`, `kv_bus`, `think`, `tools`, `scouts`, `subagents`, `output`), while
mirroring commits into a Pi-compatible append-only JSONL `SessionTree` (`kvlink.os_core.session_tree`).
"""
from __future__ import annotations

import contextlib
import copy
import difflib
import hashlib
import json
import os
import re
import sqlite3
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Iterator, Mapping, NamedTuple, Optional, Sequence

from kvlink import git_safe
from kvlink.paths import owner_only, without_dot_slash

try:
    from kvlink.os_core.session_tree import SessionTree as _OsCoreSessionTree
except Exception:  # pragma: no cover - defensive fallback
    _OsCoreSessionTree = None


SCHEMA_VERSION = 2
MAX_ARCHIVED_BLOB_CHARS = 8_000_000  # a longer text is not kept here; a part of it would look like a file that lost its end
FIRST_WORDS = 160  # letters of the first question beside a deleted conversation: about two lines in Settings, enough to know it by


def _sha256_short(text: str, length: int = 16) -> str:
    return hashlib.sha256(str(text or "").encode("utf-8", errors="replace")).hexdigest()[:length]


def _json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _json_loads(raw: Optional[str], default: Any) -> Any:
    if not raw:
        return copy.deepcopy(default)
    try:
        val = json.loads(raw)
        return val if val is not None else copy.deepcopy(default)
    except Exception:
        return copy.deepcopy(default)


def said_in(db: sqlite3.Connection) -> list[tuple[str, str, str]]:
    """(conversation, question, answer) of all that is kept in such a file, also of deleted conversations that Undo can bring back. An answer that was
    looked at again has both its versions."""
    rows = db.execute("SELECT thread_id, user_text, assistant_text, CASE WHEN instr(receipt_json, '\"second_look\"') THEN receipt_json END FROM turn_frames").fetchall()
    both = lambda raw: ((_json_loads(raw, {}).get("second_look") or {}).get("texts") or ()) if raw else ()  # noqa: E731
    return [(str(tid), str(asked or ""), str(text)) for tid, asked, answer, raw in rows for text in dict.fromkeys((answer, *both(raw))) if text]


def capture_workspace_tree_oid(workspace_root: Path, rel_paths: Sequence[str] = ()) -> Optional[str]:
    """Capture a lightweight git tree OID via plumbing (temp GIT_INDEX_FILE, zero `.git/worktrees`).

    Never mutates the user's real `.git/index` or working tree. Returns `None` cleanly if the
    workspace is not a git repository or git is unavailable.
    """
    git_dir = workspace_root / ".git"
    if not git_dir.exists():
        return None
    try:
        with tempfile.TemporaryDirectory(prefix="kvlink_tm_idx_") as td:
            env = {"GIT_INDEX_FILE": str(Path(td) / "index"), "OMP_NUM_THREADS": "1"}
            # Seed temporary index from HEAD if present, then stage tracked/specified paths cleanly.
            if git_safe.run(workspace_root, "rev-parse", "--verify", "HEAD", env=env, timeout=3).returncode == 0:
                git_safe.run(workspace_root, "read-tree", "HEAD", env=env, timeout=3)
            # Hash any explicitly mounted/modified files into the temporary index without touching real index.
            valid_paths = []
            for rp in rel_paths:
                clean = without_dot_slash(str(rp or "").strip())
                if not clean or ".." in Path(clean).parts:
                    continue
                fp = workspace_root / clean
                if fp.is_file():
                    valid_paths.append(clean)
            for at in range(0, len(valid_paths), 200):  # a command line has a longest length
                git_safe.run(workspace_root, "add", "--", *valid_paths[at : at + 200], env=env, timeout=4)
            wt = git_safe.run(workspace_root, "write-tree", env=env, timeout=3)
            if wt.returncode == 0:
                oid = wt.stdout.decode().strip()
                if len(oid) >= 7:
                    return oid
    except Exception:
        return None
    return None


def read_file_at_tree_oid(workspace_root: Path, tree_oid: str, rel_path: str) -> Optional[str]:
    """Read historical file text from `.git/objects` at `tree_oid` without touching disk."""
    if not re.fullmatch(r"[0-9a-f]{7,64}", str(tree_oid or "")) or not rel_path:
        return None
    if not (workspace_root / ".git").exists():
        return None
    clean = without_dot_slash(str(rel_path).strip())
    try:
        res = git_safe.run(workspace_root, "show", f"{tree_oid}:{clean}", timeout=3)
        if res.returncode == 0:
            return res.stdout.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    except Exception:
        return None
    return None


def diff_w0_snapshots(before: Optional[Mapping[str, Any]], after: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute structured `+added / -removed / ~updated` diff between two `W0` board snapshots."""
    b_items = {
        str(it.get("id") or ""): dict(it)
        for it in ((before or {}).get("pinned_items") or [])
        if isinstance(it, Mapping) and it.get("id")
    }
    a_items = {
        str(it.get("id") or ""): dict(it)
        for it in ((after or {}).get("pinned_items") or [])
        if isinstance(it, Mapping) and it.get("id")
    }
    added = [a_items[k] for k in a_items if k not in b_items]
    removed = [b_items[k] for k in b_items if k not in a_items]
    updated = []
    for k in a_items:
        if k in b_items and a_items[k].get("text") != b_items[k].get("text"):
            updated.append({"id": k, "section": a_items[k].get("section"), "before": b_items[k].get("text"), "after": a_items[k].get("text")})
    return {
        "before_rev": int((before or {}).get("revision") or 0),
        "after_rev": int((after or {}).get("revision") or 0),
        "added": added,
        "removed": removed,
        "updated": updated,
        "changed": bool(added or removed or updated),
    }


def synthesize_turn_spans(
    *,
    frame_id: str,
    thread_id: str,
    turn_index: int,
    kind: str,
    user_text: str,
    assistant_text: str,
    thinking_text: str,
    world_inputs: Mapping[str, Any],
    receipt: Mapping[str, Any],
    tool_events: Sequence[Mapping[str, Any]] = (),
    base_ms: float = 0.0,
    agent_id: str = "main",
    round_timings: Sequence[Mapping[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Build OTel-compatible multi-agent & phase-transition spans (`KV -> Think -> Tool -> Think -> Output`).

    Prefers real measured per-round timings (`round_timings`) when supplied; skips duplicating
    tool calls that already logged their own live standalone transient span (`recorded_span_id`).
    """
    spans: list[dict[str, Any]] = []
    cursor = float(max(0.0, base_ms))
    compose_ms = float(receipt.get("compose_ms") or 0.0)
    ttft_ms = float(receipt.get("ttft_ms") or 0.0)
    wall_ms = max(float(receipt.get("wall_s") or 0.0) * 1000.0, compose_ms + ttft_ms + 120.0)
    think_tok = int(receipt.get("think_tokens") or (len(thinking_text) // 4 if thinking_text else 0))
    comp_tok = int(receipt.get("completion_tokens") or max(1, len(assistant_text) // 4))
    p_loop = receipt.get("p_loop")
    h_top20 = receipt.get("h_top20")
    cutoff = bool(receipt.get("cutoff") or receipt.get("cutoffs"))
    eff_agent = str(agent_id or "main")

    bricks = list(world_inputs.get("bricks") or [])
    brick_files = sorted({str(b.get("file")) for b in bricks if b.get("file")})
    rt_by_round: dict[int, Mapping[str, Any]] = {
        int(rt.get("round") or (i + 1)): rt
        for i, rt in enumerate(round_timings or ())
        if isinstance(rt, Mapping)
    }

    def _sid(suffix: str) -> str:
        return f"sp_{frame_id}_{suffix}"

    # Global Band 1: USER interaction marker
    user_span_id = _sid("user")
    spans.append({
        "span_id": user_span_id,
        "thread_id": thread_id,
        "frame_id": frame_id,
        "parent_span_id": None,
        "track": "user",
        "kind": "user_prompt" if kind != "scout" else "scout_trigger",
        "label": f"T{turn_index + 1}: {(user_text or '').strip()[:52] or '(empty)'}",
        "start_ms": round(cursor, 2),
        "end_ms": round(cursor + max(25.0, min(140.0, wall_ms * 0.05)), 2),
        "status": "ok",
        "tokens": max(1, len(user_text) // 4),
        "agent_id": "global",
        "lane_kind": "global",
        "signal_level": "info",
        "target_agent_id": eff_agent,
        "caused_by_span_id": None,
        "touched_files": brick_files[:12],
        "attributes": {
            "turn_index": turn_index,
            "preview": (user_text or "")[:240],
            "context_mode": world_inputs.get("context_mode") or receipt.get("context_mode") or "kv_os",
        },
    })

    # Shared KV Pool + Agent Phase 1: KV BUS mount / recompose clip
    r1_rt = rt_by_round.get(1)
    kv_dur = max(12.0, float((r1_rt or {}).get("compose_ms") or compose_ms or 18.0))
    kv_span_id = _sid("kv_mount")
    spans.append({
        "span_id": kv_span_id,
        "thread_id": thread_id,
        "frame_id": frame_id,
        "parent_span_id": user_span_id,
        "track": "kv_bus",
        "kind": "kv_mount",
        "label": f"KV rev {world_inputs.get('bus_revision', 0)} · {len(bricks)}b",
        "start_ms": round(cursor, 2),
        "end_ms": round(cursor + kv_dur, 2),
        "status": "ok",
        "tokens": sum(int(b.get("tokens") or 0) for b in bricks),
        "agent_id": eff_agent,
        "lane_kind": "agent",
        "signal_level": "info",
        "target_agent_id": eff_agent,
        "caused_by_span_id": user_span_id,
        "touched_files": brick_files[:16],
        "attributes": {
            "bus_revision": world_inputs.get("bus_revision", 0),
            "n_bricks": len(bricks),
            "compose_ms": round(compose_ms, 2),
            "lens_id": world_inputs.get("lens_id"),
            "tiers": [b.get("tier") for b in bricks],
        },
    })

    # Interleave multi-round phase transitions (`Think R1 -> Tool -> Think R2 -> Tool -> ... -> Output`)!
    t_events = [tev for tev in (tool_events or receipt.get("tool_events") or receipt.get("tool_calls") or []) if isinstance(tev, Mapping)]
    think_status = "error" if cutoff else ("warn" if (p_loop is not None and float(p_loop) >= 0.45) else "ok")
    think_sig = "error" if cutoff else ("warn" if think_status == "warn" else "info")
    cur_t = cursor + kv_dur
    prev_span = kv_span_id

    if t_events or len(rt_by_round) > 1:
        by_round: dict[int, list[tuple[int, Mapping[str, Any]]]] = {}
        for idx, tev in enumerate(t_events):
            rd = int(tev.get("round") or 1)
            by_round.setdefault(rd, []).append((idx, tev))
        round_keys = sorted(set(by_round.keys()) | set(rt_by_round.keys()))
        n_think_segs = max(1, len(round_keys) + (0 if rt_by_round else 1))
        est_tool_total = sum(max(18.0, float(tev.get("duration_ms") or tev.get("elapsed_ms") or 35.0)) for tev in t_events)
        rem_budget = max(80.0, wall_ms - kv_dur - est_tool_total)
        fallback_think_ms = max(25.0, (rem_budget * 0.72) / n_think_segs)
        fallback_tok = max(1, think_tok // n_think_segs) if think_tok > 0 else 0

        for seg_i, rd in enumerate(round_keys):
            rt = rt_by_round.get(rd)
            r_tok = int(rt.get("think_tokens")) if (rt and rt.get("think_tokens") is not None) else fallback_tok
            r_ploop = rt.get("p_loop") if (rt and rt.get("p_loop") is not None) else p_loop
            r_h20 = rt.get("h_top20") if (rt and rt.get("h_top20") is not None) else h_top20
            r_cut = bool(rt.get("cutoff")) if (rt and rt.get("cutoff") is not None) else (cutoff and seg_i == len(round_keys) - 1)
            r_status = "error" if r_cut else ("warn" if (r_ploop is not None and float(r_ploop) >= 0.45) else "ok")
            r_sig = "error" if r_cut else ("warn" if r_status == "warn" else "info")

            if rt and rt.get("think_start_ms") is not None and rt.get("think_end_ms") is not None:
                th_start = max(cur_t, cursor + float(rt["think_start_ms"]))
                th_end = max(th_start + 20.0, cursor + float(rt["think_end_ms"]))
                timed_real = True
            else:
                th_start = cur_t
                th_end = cur_t + fallback_think_ms
                timed_real = False

            if r_tok > 0 or thinking_text or timed_real:
                th_id = _sid(f"think_r{rd}")
                spans.append({
                    "span_id": th_id,
                    "thread_id": thread_id,
                    "frame_id": frame_id,
                    "parent_span_id": user_span_id,
                    "track": "think",
                    "kind": "thinking",
                    "label": f"<think> R{rd} · {r_tok}t" + (f" · p_loop {float(r_ploop):.2f}" if r_ploop is not None else ""),
                    "start_ms": round(th_start, 2),
                    "end_ms": round(th_end, 2),
                    "status": r_status,
                    "tokens": r_tok,
                    "agent_id": eff_agent,
                    "lane_kind": "agent",
                    "signal_level": r_sig,
                    "target_agent_id": None,
                    "caused_by_span_id": prev_span,
                    "touched_files": brick_files[:12],
                    "attributes": {
                        "round": rd,
                        "p_loop": r_ploop,
                        "p_loop_series": (rt.get("p_loop_series") if rt else None) or receipt.get("p_loop_series"),
                        "h_top20": r_h20,
                        "cutoff": r_cut,
                        "measured_timing": timed_real,
                        "has_trace": bool(thinking_text),
                    },
                })
                cur_t = th_end
                prev_span = th_id

            for idx, tev in by_round.get(rd, ()):
                tname = str(tev.get("tool") or tev.get("name") or f"tool_{idx}")
                # Prevent duplicate transient clips when run_blindspot_scout / run_transient_subagent already logged a live standalone span
                if tev.get("recorded_span_id"):
                    prev_span = str(tev["recorded_span_id"])
                    if tev.get("rel_end_ms") is not None:
                        cur_t = max(cur_t, cursor + float(tev["rel_end_ms"]))
                    continue
                dur = max(18.0, min(float(tev.get("duration_ms") or tev.get("elapsed_ms") or 35.0), max(wall_ms, 5000.0)))
                tc_start = (cursor + float(tev["rel_start_ms"])) if tev.get("rel_start_ms") is not None else cur_t
                tc_start = max(cur_t, tc_start)
                tc_end = (cursor + float(tev["rel_end_ms"])) if tev.get("rel_end_ms") is not None else (tc_start + dur)
                tc_end = max(tc_start + 18.0, tc_end)

                ok_flag = tev.get("ok")
                status = "denied" if tev.get("approval_required") or tev.get("denied") else ("error" if ok_flag is False else "ok")
                is_transient = ("scout" in tname) or ("subagent" in tname)
                track = "scouts" if "scout" in tname else ("subagents" if "subagent" in tname else "tools")
                t_files = sorted({
                    str(p)
                    for p in ([tev.get("path")] + list(tev.get("mutated_paths") or []))
                    if p
                })
                tool_sid = _sid(f"tool_{idx}")
                spans.append({
                    "span_id": tool_sid,
                    "thread_id": thread_id,
                    "frame_id": frame_id,
                    "parent_span_id": prev_span,
                    "track": track,
                    "kind": "tool_call",
                    "label": f"{tname}" + (f" · {Path(str(tev.get('path'))).name}" if tev.get("path") else ""),
                    "start_ms": round(tc_start, 2),
                    "end_ms": round(tc_end, 2),
                    "status": status,
                    "tokens": int(tev.get("est_tokens") or tev.get("tokens") or 0),
                    "agent_id": f"{track}_{idx}" if is_transient else eff_agent,
                    "lane_kind": "transient" if is_transient else "agent",
                    "signal_level": "error" if status in ("error", "denied") else ("hit" if is_transient and ok_flag is not False else "info"),
                    "target_agent_id": eff_agent if is_transient else None,
                    "caused_by_span_id": prev_span,
                    "touched_files": t_files,
                    "attributes": {
                        "tool": tname,
                        "round": rd,
                        "summary": str(tev.get("summary") or tev.get("error") or "")[:240],
                        "classification": tev.get("classification"),
                        "mutated_paths": list(tev.get("mutated_paths") or []),
                        "args": tev.get("args") or tev.get("arguments") or {},
                        "output_preview": str(tev.get("raw_text") or tev.get("output") or "")[:1200],
                    },
                })
                cur_t = tc_end
                prev_span = tool_sid

        # Final synthesis <think> segment only when round_timings weren't already exhaustive
        if not rt_by_round and (fallback_tok > 0 or thinking_text):
            th_fin = _sid("think_final")
            spans.append({
                "span_id": th_fin,
                "thread_id": thread_id,
                "frame_id": frame_id,
                "parent_span_id": user_span_id,
                "track": "think",
                "kind": "thinking",
                "label": f"<think> synth · {fallback_tok}t",
                "start_ms": round(cur_t, 2),
                "end_ms": round(cur_t + fallback_think_ms, 2),
                "status": think_status,
                "tokens": fallback_tok,
                "agent_id": eff_agent,
                "lane_kind": "agent",
                "signal_level": think_sig,
                "target_agent_id": None,
                "caused_by_span_id": prev_span,
                "touched_files": brick_files[:12],
                "attributes": {"p_loop": p_loop, "h_top20": h_top20, "cutoff": cutoff, "has_trace": bool(thinking_text)},
            })
            cur_t += fallback_think_ms
            prev_span = th_fin
    else:
        # Single-round chat: KV -> Think -> Output (use real round_timings[1] if present)
        r1 = rt_by_round.get(1)
        if r1 and r1.get("think_start_ms") is not None and r1.get("think_end_ms") is not None:
            th_start = max(cur_t, cursor + float(r1["think_start_ms"]))
            th_end = max(th_start + 20.0, cursor + float(r1["think_end_ms"]))
        else:
            think_dur = max(40.0, (wall_ms - kv_dur) * (0.58 if think_tok > 0 or thinking_text else 0.15))
            th_start = cur_t
            th_end = cur_t + think_dur
        if think_tok > 0 or thinking_text:
            th_id = _sid("think")
            spans.append({
                "span_id": th_id,
                "thread_id": thread_id,
                "frame_id": frame_id,
                "parent_span_id": user_span_id,
                "track": "think",
                "kind": "thinking",
                "label": f"<think> {think_tok}t" + (f" · p_loop {float(p_loop):.2f}" if p_loop is not None else ""),
                "start_ms": round(th_start, 2),
                "end_ms": round(th_end, 2),
                "status": think_status,
                "tokens": think_tok,
                "agent_id": eff_agent,
                "lane_kind": "agent",
                "signal_level": think_sig,
                "target_agent_id": None,
                "caused_by_span_id": prev_span,
                "touched_files": brick_files[:12],
                "attributes": {
                    "p_loop": p_loop,
                    "p_loop_series": (r1.get("p_loop_series") if r1 else None) or receipt.get("p_loop_series"),
                    "h_top20": h_top20,
                    "cutoff": cutoff,
                    "dpo_scale": (world_inputs.get("runtime_params") or {}).get("dpo_scale"),
                    "loop_profile": (world_inputs.get("runtime_params") or {}).get("loop_detector_profile"),
                    "has_trace": bool(thinking_text),
                },
            })
            cur_t = th_end
            prev_span = th_id

    # Final OUTPUT phase + W0 commit pin (use exact measured reply_start_ms / reply_end_ms when available!)
    last_rt = rt_by_round.get(max(rt_by_round.keys())) if rt_by_round else None
    if last_rt and last_rt.get("reply_start_ms") is not None and last_rt.get("reply_end_ms") is not None:
        out_start = max(cur_t, cursor + float(last_rt["reply_start_ms"]))
        out_end = max(out_start + 15.0, cursor + float(last_rt["reply_end_ms"]))
        reply_measured = True
    else:
        out_start = cur_t
        out_end = max(out_start + 35.0, cursor + wall_ms)
        reply_measured = False
    w0_diff = world_inputs.get("w0_diff") or {}
    spans.append({
        "span_id": _sid("output"),
        "thread_id": thread_id,
        "frame_id": frame_id,
        "parent_span_id": user_span_id,
        "track": "output",
        "kind": "assistant_response",
        "label": f"Reply · {comp_tok}t" + (f" · W0 r{w0_diff.get('after_rev')}" if w0_diff.get("changed") else ""),
        "start_ms": round(out_start, 2),
        "end_ms": round(out_end, 2),
        "status": "error" if cutoff else "ok",
        "tokens": comp_tok,
        "agent_id": eff_agent,
        "lane_kind": "agent",
        "signal_level": "error" if cutoff else ("hit" if w0_diff.get("changed") else "info"),
        "target_agent_id": None,
        "caused_by_span_id": prev_span,
        "touched_files": brick_files[:12],
        "attributes": {
            "completion_tokens": comp_tok,
            "decode_tps": receipt.get("decode_tps"),
            "ttft_ms": receipt.get("ttft_ms"),
            "wall_s": receipt.get("wall_s"),
            "measured_timing": reply_measured,
            "w0_changed": bool(w0_diff.get("changed")),
            "preview": (assistant_text or "")[:240],
        },
    })
    return spans


def build_timeline_payload(
    thread_id: str,
    spans: Sequence[Mapping[str, Any]],
    *,
    frames: Sequence[Mapping[str, Any]] = (),
    counters: Optional[Mapping[str, Any]] = None,
    source: str = "live",
) -> dict[str, Any]:
    """Pure aggregator turning raw spans into Track Groups + Packed Transient Pool + Waterfall payload."""
    norm_spans: list[dict[str, Any]] = []
    for raw in spans:
        s = dict(raw)
        s_ms = float(s.get("start_ms") or 0.0)
        e_ms = max(s_ms, float(s.get("end_ms") or s_ms))
        s["start_ms"] = round(s_ms, 2)
        s["end_ms"] = round(e_ms, 2)
        s["duration_ms"] = round(max(0.0, e_ms - s_ms), 2)
        s.setdefault("agent_id", "main")
        s.setdefault("lane_kind", "transient" if s.get("track") in ("scouts", "subagents") else ("global" if s.get("track") == "user" else "agent"))
        s.setdefault("signal_level", "info")
        s.setdefault("touched_files", [])
        s.setdefault("attributes", {})
        norm_spans.append(s)
    norm_spans.sort(key=lambda x: (x["start_ms"], x["end_ms"]))
    total_ms = max((s["end_ms"] for s in norm_spans), default=0.0)

    # Aggregate persistent agent summaries
    agents_map: dict[str, dict[str, Any]] = {}
    for s in norm_spans:
        if s["lane_kind"] != "agent":
            continue
        aid = str(s["agent_id"])
        rec = agents_map.setdefault(aid, {
            "agent_id": aid,
            "span_count": 0,
            "total_tokens": 0,
            "first_ms": s["start_ms"],
            "last_ms": s["end_ms"],
            "peak_p_loop": 0.0,
            "has_warn": False,
            "has_error": False,
            "touched_files": set(),
        })
        rec["span_count"] += 1
        rec["total_tokens"] += int(s.get("tokens") or 0)
        rec["first_ms"] = min(rec["first_ms"], s["start_ms"])
        rec["last_ms"] = max(rec["last_ms"], s["end_ms"])
        pl = (s.get("attributes") or {}).get("p_loop")
        if isinstance(pl, (int, float)):
            rec["peak_p_loop"] = max(rec["peak_p_loop"], float(pl))
        if s.get("status") == "warn" or s.get("signal_level") == "warn":
            rec["has_warn"] = True
        if s.get("status") in ("error", "denied") or s.get("signal_level") == "error":
            rec["has_error"] = True
        for fp in s.get("touched_files") or []:
            rec["touched_files"].add(str(fp))
    agents = [
        {**v, "touched_files": sorted(v["touched_files"]), "peak_p_loop": round(v["peak_p_loop"], 3)}
        for v in sorted(agents_map.values(), key=lambda x: (0 if x["agent_id"] == "main" else 1, x["first_ms"], x["agent_id"]))
    ]

    # Sweep-line peak concurrency for Transient Pool
    transients = [s for s in norm_spans if s["lane_kind"] == "transient"]
    events: list[tuple[float, int]] = []
    for s in transients:
        events.append((s["start_ms"], 1))
        events.append((s["end_ms"], -1))
    events.sort(key=lambda x: (x[0], x[1]))
    cur_c = 0
    peak_c = 0
    for _, delta in events:
        cur_c += delta
        if cur_c > peak_c:
            peak_c = cur_c
    transient_stats = {
        "total_count": len(transients),
        "hit_count": sum(1 for s in transients if s["signal_level"] in ("hit", "warn", "error")),
        "none_count": sum(1 for s in transients if s["signal_level"] == "none"),
        "peak_concurrent": peak_c,
    }

    # Global cross-lane curtains
    curtains = [
        {
            "span_id": s["span_id"],
            "kind": s["kind"],
            "label": s["label"],
            "start_ms": s["start_ms"],
            "duration_ms": s["duration_ms"],
            "status": s["status"],
            "touched_files": s["touched_files"],
            "attributes": s["attributes"],
        }
        for s in norm_spans
        if s["kind"] in ("hotswap", "rewind", "fork", "amend", "abort")
    ]

    # Explicit causal edges
    by_id = {s["span_id"]: s for s in norm_spans}
    causal_edges: list[dict[str, Any]] = []
    for s in norm_spans:
        if s["lane_kind"] == "transient" and s.get("target_agent_id") and s["signal_level"] in ("hit", "warn", "error"):
            causal_edges.append({
                "from_span_id": s["span_id"],
                "to_span_id": s.get("caused_by_span_id"),
                "from_agent_id": s["agent_id"],
                "to_agent_id": s["target_agent_id"],
                "kind": "scout_signal",
                "at_ms": s["end_ms"],
                "label": s["label"],
            })
        elif s.get("caused_by_span_id") and s["caused_by_span_id"] in by_id:
            src = by_id[s["caused_by_span_id"]]
            if src["agent_id"] != s["agent_id"] and src["lane_kind"] != "global":
                causal_edges.append({
                    "from_span_id": src["span_id"],
                    "to_span_id": s["span_id"],
                    "from_agent_id": src["agent_id"],
                    "to_agent_id": s["agent_id"],
                    "kind": "cross_agent",
                    "at_ms": s["start_ms"],
                    "label": s["label"],
                })

    has_synth = source == "synthetic_preview" or any(bool((s.get("attributes") or {}).get("synthetic_preview")) for s in norm_spans)
    return {
        "thread_id": thread_id,
        "source": source,
        "total_ms": round(total_ms, 2),
        "tracks": ["user", "kv_bus", "think", "tools", "scouts", "subagents", "output"],
        "spans": norm_spans,
        "frames": list(frames),
        "agents": agents,
        "transient_stats": transient_stats,
        "curtains": curtains,
        "causal_edges": causal_edges,
        "counters": dict(counters) if isinstance(counters, Mapping) else None,
        "has_synthetic_preview": has_synth,
    }


def ingest_kvfr_v1_jsonl(jsonl_text: str, *, thread_id: str = "kvfr_v1_import") -> dict[str, Any]:
    """Parse a real `KVFR-v1` flight-recorder JSONL stream (`PiKVOSv3Orchestrator`) into Timeline v2 format."""
    lines = [ln.strip() for ln in str(jsonl_text or "").splitlines() if ln.strip()]
    parsed: list[dict[str, Any]] = []
    for lno, ln in enumerate(lines, 1):
        ev = json.loads(ln)
        if not isinstance(ev, dict) or ev.get("schema") != "kvfr-v1":
            raise ValueError(f"Line {lno}: expected schema='kvfr-v1', got {ev.get('schema') if isinstance(ev, dict) else type(ev).__name__!r}")
        parsed.append(ev)

    if not parsed:
        return build_timeline_payload(thread_id, [], source="kvfr_v1")

    t0_unix = min(float(ev.get("ts_unix") or 0.0) for ev in parsed)
    spans: list[dict[str, Any]] = []
    counter_series: list[dict[str, Any]] = []
    last_epoch = 0
    last_free_pages = None

    for idx, ev in enumerate(parsed):
        ev_name = str(ev.get("event") or f"event_{idx}")
        ts_u = float(ev.get("ts_unix") or (t0_unix + idx * 0.25))
        rel_ms = max(0.0, (ts_u - t0_unix) * 1000.0)
        if idx > 0 and rel_ms == 0.0:
            rel_ms = idx * 180.0
        dur_ms = max(35.0, float(ev.get("duration_ms") or ev.get("elapsed_ms") or ev.get("compose_ms") or 120.0))
        epoch = int(ev.get("epoch") or last_epoch)
        last_epoch = max(last_epoch, epoch)
        free_pages = ev.get("free_pages")
        if free_pages is not None:
            last_free_pages = int(free_pages)
        counter_series.append({
            "t_ms": round(rel_ms, 2),
            "epoch": epoch,
            "free_pages": free_pages,
            "ram_warm_mib": ev.get("ram_warm_mib"),
            "aux_tok_pct": ev.get("aux_tok_pct"),
            "recalled_ok": ev.get("recalled_ok"),
        })

        ev_low = ev_name.lower()
        agent = str(ev.get("agent_id") or ev.get("lane_id") or ("global" if any(k in ev_low for k in ("epoch", "hotswap", "sigkv", "veto", "gc", "compact")) else "main"))
        if any(k in ev_low for k in ("hotswap", "sigkv", "broadcast", "rewind", "veto")):
            track, kind, lkind = "kv_bus", "hotswap", "global"
            sig = "error" if "veto" in ev_low else "hit"
            st = "error" if "veto" in ev_low else "warn"
        elif any(k in ev_low for k in ("scout", "probe")):
            track, kind, lkind = "scouts", "blindspot_scout", "transient"
            sig = "hit" if ev.get("hit", True) else "none"
            st = "ok"
        elif any(k in ev_low for k in ("evict", "offload", "reload", "mount", "kv", "epoch", "gc", "compact")):
            track, kind, lkind = "kv_bus", ev_name, ("global" if agent == "global" else "agent")
            sig = "warn" if ev.get("recalled_ok") is False else "info"
            st = "warn" if ev.get("recalled_ok") is False else "ok"
        elif "tool" in ev_low:
            track, kind, lkind = "tools", ev_name, "agent"
            sig = "error" if ev.get("ok") is False else "info"
            st = "error" if ev.get("ok") is False else "ok"
        elif "think" in ev_low:
            track, kind, lkind = "think", ev_name, "agent"
            sig = "warn" if ev.get("excised") else "info"
            st = "warn" if ev.get("excised") else "ok"
        else:
            track, kind, lkind = "output", ev_name, "agent"
            sig = "error" if ev.get("recalled_ok") is False else "info"
            st = "error" if ev.get("recalled_ok") is False else "ok"

        regime = ev.get("regime") or ev.get("policy")
        lbl = f"[ep {epoch}] {ev_name}" + (f" · {regime}" if regime else "") + (f" · free={free_pages}p" if free_pages is not None else "")
        spans.append({
            "span_id": f"kvfr_{idx:04d}",
            "thread_id": thread_id,
            "frame_id": None,
            "parent_span_id": None,
            "track": track,
            "kind": kind,
            "label": lbl[:140],
            "start_ms": round(rel_ms, 2),
            "end_ms": round(rel_ms + dur_ms, 2),
            "status": st,
            "tokens": int(ev.get("tokens") or ev.get("prompt_tokens") or 0),
            "agent_id": agent,
            "lane_kind": lkind,
            "signal_level": sig,
            "target_agent_id": ev.get("target_agent_id"),
            "caused_by_span_id": None,
            "touched_files": [str(p) for p in (ev.get("touched_files") or ([ev.get("file")] if ev.get("file") else [])) if p],
            "attributes": {k: v for k, v in ev.items() if k not in ("schema",)},
            "created_at": ts_u,
        })

    counters = {
        "ring1_epoch": last_epoch,
        "vram_free_pages": last_free_pages,
        "event_count": len(parsed),
        "series": counter_series[-64:],
    }
    return build_timeline_payload(thread_id, spans, counters=counters, source="kvfr_v1")


class News(NamedTuple):
    """What others have written into the store since the last look. Conversations by their id."""

    gone: list[str]
    new: dict[str, dict[str, Any]]
    fields: dict[str, dict[str, Any]]  # as in memory, only those that have changed
    without: dict[str, set[str]]  # ids of answers that were taken out
    more: dict[str, list[dict[str, Any]]]
    changed: dict[str, dict[str, Any]]  # id of an answer -> how it is now
    order: dict[str, dict[str, tuple[int, float]]]  # of the conversations in `more`: id of an answer -> its place


# The columns of a conversation, and the names that memory has for them.
_COLUMNS = {
    "title": ("title",), "project_id": ("project_id", "lens_id"), "parent_id": ("parent_id",), "fork_turn_index": ("fork_turn_index",), "pinned": ("pinned",),
    "archived": ("archived",), "mounted_brick_ids_json": ("mounted_brick_ids",), "hot_brick_id": ("hot_brick_id",), "last_open_file": ("last_open_file",),
    "context_mode": ("mode", "context_mode"), "horizon_rank": ("horizon_rank",), "horizon_immutable": ("horizon_immutable",), "strip_summaries": ("strip_summaries",),
    "base_checkpoint_id": ("base_checkpoint_id",), "w0_snapshot_json": ("w0_snapshot",), "harness_overrides_json": ("harness_overrides",), "created_at": ("created_at",),
}
_OF_THE_DECK = ("mounted_brick_ids_json", "hot_brick_id", "w0_snapshot_json")  # whoever has the conversation open makes these anew each time


def _of_row(r: Mapping[str, Any]) -> dict[str, Any]:
    """A conversation as memory has it, without its answers."""
    return {
        "id": str(r["id"]),
        "title": str(r["title"]),
        "project_id": r["project_id"],
        "lens_id": r["project_id"],
        "parent_id": r["parent_id"],
        "fork_turn_index": r["fork_turn_index"],
        "pinned": bool(r["pinned"]),
        "archived": bool(r["archived"]),
        "mounted_brick_ids": _json_loads(r["mounted_brick_ids_json"], []),
        "hot_brick_id": r["hot_brick_id"],
        "last_open_file": r["last_open_file"],
        "mode": r["context_mode"],
        "context_mode": r["context_mode"],
        "horizon_rank": r["horizon_rank"],
        "horizon_immutable": bool(r["horizon_immutable"]),
        "strip_summaries": bool(r["strip_summaries"]),
        "base_checkpoint_id": r["base_checkpoint_id"],
        "w0_snapshot": _json_loads(r["w0_snapshot_json"], {}),
        "harness_overrides": _json_loads(r["harness_overrides_json"], {}),
        "turns": [],
        "created_at": float(r["created_at"]),
        "updated_at": float(r["updated_at"]),
    }


def _to_row(thr: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "title": str(thr.get("title") or "Untitled Chat")[:120],
        "project_id": thr.get("project_id") or thr.get("lens_id"),
        "parent_id": thr.get("parent_id"),
        "fork_turn_index": thr.get("fork_turn_index"),
        "pinned": 1 if thr.get("pinned") else 0,
        "archived": 1 if thr.get("archived") else 0,
        "mounted_brick_ids_json": _json_dumps(list(thr.get("mounted_brick_ids") or [])),
        "hot_brick_id": thr.get("hot_brick_id"),
        "last_open_file": thr.get("last_open_file"),
        "context_mode": thr.get("mode") or thr.get("context_mode"),
        "horizon_rank": thr.get("horizon_rank"),
        "horizon_immutable": 1 if thr.get("horizon_immutable") else 0,
        "strip_summaries": 1 if thr.get("strip_summaries") else 0,
        "base_checkpoint_id": thr.get("base_checkpoint_id"),
        "w0_snapshot_json": _json_dumps(thr.get("w0_snapshot") or {}),
        "harness_overrides_json": _json_dumps(thr.get("harness_overrides") or {}),
    }


def _of_frame(fr: Mapping[str, Any]) -> dict[str, Any]:
    """An answer as memory has it."""
    wi = _json_loads(fr["world_inputs_json"], {})
    rc = _json_loads(fr["receipt_json"], {})
    trace = _json_loads(fr["exec_trace_json"], {})
    return {
        "id": str(fr["frame_id"]),
        "user": str(fr["user_text"] or ""),
        "assistant": str(fr["assistant_text"] or ""),
        "timestamp": float(fr["timestamp"]),
        "ts": float(fr["timestamp"]),
        "paged_out": bool(fr["paged_out"]),
        "has_thinking": bool(fr["thinking_text"]),
        "turn_index": int(fr["turn_index"]),
        "kind": str(fr["kind"] or "chat"),
        "frame_summary": {
            "n_bricks": len(wi.get("bricks") or []),
            "brick_tokens": sum(int(b.get("tokens") or 0) for b in (wi.get("bricks") or [])),
            "w0_rev": int((wi.get("w0_after") or {}).get("revision") or 0),
            "w0_changed": bool((wi.get("w0_diff") or {}).get("changed")),
            "git_tree_oid": wi.get("git_tree_oid"),
            "n_tools": int(trace.get("n_tools") or len(trace.get("tool_events") or rc.get("tool_events") or rc.get("tool_calls") or [])),
        },
        "receipt": rc,
    }


def _notes_in(w0_snapshot_json: str) -> dict[str, Any]:
    """The notes themselves, without what is counted and written anew each time."""
    return {name: notes for name, notes in (_json_loads(w0_snapshot_json, {}).get("sections") or {}).items() if notes}


def _both_lists(base: str, own: str, theirs: str) -> str:
    """A list that two programs have changed since `base`: what each has added and taken out."""
    was, mine, now = (_json_loads(x, []) for x in (base, own, theirs))
    return _json_dumps([x for x in now if x in mine or x not in was] + [x for x in mine if x not in was and x not in now])


class StudioTimeMachineDB:
    """Thread-safe SQLite WAL store for persistent Projects/Threads, TurnFrames, Blobs & OTel Timeline.

    Several KVDecks can have the same project open, and each has its conversations in memory. What stands here is what counts. So it is kept
    what this program has last seen here (`_stood`, `_there`): a conversation or an answer that it has seen and that is gone was taken out by
    another one, and one that it has never seen was added. A field of a conversation is written only if this program has changed it.
    """

    def __init__(
        self,
        db_path: Path,
        *,
        workspace_root: Path,
        session_jsonl_path: Optional[Path] = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.workspace_root = Path(workspace_root)
        self.session_jsonl_path = Path(session_jsonl_path) if session_jsonl_path is not None else None
        self._lock = threading.RLock()
        self._active_turn_clock: dict[str, tuple[float, float]] = {}  # thread_id -> (turn_base_ms, perf_counter_start)
        self._seen_version: Optional[int] = None  # SQLite's number for what others have written
        self._stood: dict[str, dict[str, Any]] = {}  # conversation -> its fields as this program has last read or written them here
        self._own: dict[str, dict[str, Any]] = {}  # the same as this program had them itself. Other than `_stood` only while others have changed them too
        self._left: dict[str, float] = {}  # conversations that were deleted, here or by others -> when they were made: a later one can have the same id
        self._there: dict[str, set[str]] = {}  # conversation -> the ids of its answers that this program has seen here
        self._me, self._heard = uuid.uuid4().hex, 0  # up to which number `answers_changed` was read
        db_str = str(db_path)
        if db_str != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            owner_only(self.db_path)  # it holds the texts of files
        self._conn = sqlite3.connect(db_str, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self._session_tree = None
        if _OsCoreSessionTree is not None and self.session_jsonl_path is not None:
            try:
                self.session_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
                owner_only(self.session_jsonl_path)  # questions and answers
                self._session_tree = _OsCoreSessionTree(self.session_jsonl_path)
            except Exception:
                self._session_tree = None

    def begin_active_turn_ms(self, thread_id: str) -> float:
        """Anchor an in-flight turn's start offset so mid-turn scouts/amends/hotswaps align chronologically."""
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(end_ms), 0.0) AS max_end FROM timeline_spans WHERE thread_id = ?",
                (str(thread_id),),
            ).fetchone()
            base_ms = float(row["max_end"] or 0.0)
            if base_ms > 0.0:
                base_ms += 120.0
            self._active_turn_clock[str(thread_id)] = (round(base_ms, 2), time.perf_counter())
            return round(base_ms, 2)

    def end_active_turn_ms(self, thread_id: str) -> None:
        with self._lock:
            self._active_turn_clock.pop(str(thread_id), None)

    def current_rel_ms(self, thread_id: str) -> float:
        """Return wall-clock-accurate timeline offset inside an active turn, or append cleanly after max(end_ms)."""
        with self._lock:
            clk = self._active_turn_clock.get(str(thread_id))
            if clk is not None:
                t_base, t_perf = clk
                return round(t_base + max(0.0, (time.perf_counter() - t_perf) * 1000.0), 2)
            row = self._conn.execute(
                "SELECT COALESCE(MAX(end_ms), 0.0) AS max_end FROM timeline_spans WHERE thread_id = ?",
                (str(thread_id),),
            ).fetchone()
            base_ms = float(row["max_end"] or 0.0)
            return round(base_ms + (60.0 if base_ms > 0.0 else 0.0), 2)

    def next_offset_ms(self, thread_id: str, gap_ms: float = 120.0) -> float:
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(end_ms), 0.0) AS max_end FROM timeline_spans WHERE thread_id = ?",
                (str(thread_id),),
            ).fetchone()
            base_ms = float(row["max_end"] or 0.0)
            return round(base_ms + (gap_ms if base_ms > 0.0 else 0.0), 2)

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA busy_timeout=3000;")
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT
                );
                CREATE TABLE IF NOT EXISTS threads (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    project_id TEXT,
                    parent_id TEXT,
                    fork_turn_index INTEGER,
                    pinned INTEGER NOT NULL DEFAULT 0,
                    archived INTEGER NOT NULL DEFAULT 0,
                    mounted_brick_ids_json TEXT NOT NULL DEFAULT '[]',
                    hot_brick_id TEXT,
                    last_open_file TEXT,
                    context_mode TEXT,
                    horizon_rank INTEGER,
                    horizon_immutable INTEGER NOT NULL DEFAULT 0,
                    strip_summaries INTEGER NOT NULL DEFAULT 0,
                    base_checkpoint_id TEXT,
                    w0_snapshot_json TEXT NOT NULL DEFAULT '{}',
                    harness_overrides_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS turn_frames (
                    frame_id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    parent_frame_id TEXT,
                    turn_index INTEGER NOT NULL,
                    kind TEXT NOT NULL DEFAULT 'chat',
                    timestamp REAL NOT NULL,
                    user_text TEXT NOT NULL DEFAULT '',
                    assistant_text TEXT NOT NULL DEFAULT '',
                    thinking_text TEXT NOT NULL DEFAULT '',
                    paged_out INTEGER NOT NULL DEFAULT 0,
                    world_inputs_json TEXT NOT NULL DEFAULT '{}',
                    exec_trace_json TEXT NOT NULL DEFAULT '{}',
                    receipt_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_turn_frames_thread ON turn_frames(thread_id, turn_index);
                CREATE TABLE IF NOT EXISTS timeline_spans (
                    span_id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    frame_id TEXT,
                    parent_span_id TEXT,
                    track TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    label TEXT NOT NULL,
                    start_ms REAL NOT NULL,
                    end_ms REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'ok',
                    tokens INTEGER NOT NULL DEFAULT 0,
                    agent_id TEXT NOT NULL DEFAULT 'main',
                    lane_kind TEXT NOT NULL DEFAULT 'agent',
                    signal_level TEXT NOT NULL DEFAULT 'info',
                    target_agent_id TEXT,
                    caused_by_span_id TEXT,
                    touched_files_json TEXT NOT NULL DEFAULT '[]',
                    attributes_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_timeline_spans_thread ON timeline_spans(thread_id, start_ms);
                CREATE TABLE IF NOT EXISTS answers_changed (
                    frame_id TEXT PRIMARY KEY,
                    n INTEGER NOT NULL,
                    by TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS content_blobs (
                    blob_sha TEXT PRIMARY KEY,
                    path_hint TEXT,
                    content TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                """
            )
            # Safe additive migration for existing v1 SQLite DBs
            existing_cols = {
                str(r["name"])
                for r in cur.execute("PRAGMA table_info(timeline_spans)").fetchall()
            }
            for col_name, col_def in (
                ("agent_id", "TEXT NOT NULL DEFAULT 'main'"),
                ("lane_kind", "TEXT NOT NULL DEFAULT 'agent'"),
                ("signal_level", "TEXT NOT NULL DEFAULT 'info'"),
                ("target_agent_id", "TEXT"),
                ("caused_by_span_id", "TEXT"),
                ("touched_files_json", "TEXT NOT NULL DEFAULT '[]'"),
            ):
                if col_name not in existing_cols:
                    cur.execute(f"ALTER TABLE timeline_spans ADD COLUMN {col_name} {col_def};")
            cur.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )
            self._conn.commit()

    # ------------------------------------------------------------------
    # Meta & Content-Addressed Blob Archive (fallback when non-git)
    # ------------------------------------------------------------------

    def get_meta(self, key: str, default: Optional[str] = None) -> Optional[str]:
        with self._lock:
            row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (str(key),)).fetchone()
            return str(row["value"]) if row and row["value"] is not None else default

    def set_meta(self, key: str, value: Optional[str]) -> None:
        with self._lock:
            if value is None:
                self._conn.execute("DELETE FROM meta WHERE key = ?", (str(key),))
            else:
                self._conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)", (str(key), str(value)))
            self._conn.commit()

    def answers_with(self) -> dict[str, str]:
        """Conversation -> the model that the person has chosen for it (`StudioKernel.answer_with`)."""
        with self._lock:
            return {str(key).partition(":")[2]: str(value) for key, value in self._conn.execute("SELECT key, value FROM meta WHERE key >= 'answer_with:' AND key < 'answer_with;'") if value}

    def to_the_disk(self) -> None:
        """What was written until now survives a power cut too. The ordinary way leaves the last seconds to the system, because it is faster."""
        with self._lock:
            self._conn.execute("PRAGMA synchronous=FULL")
            try:
                self.set_meta("asked_last", str(round(time.time(), 3)))
            finally:
                self._conn.execute("PRAGMA synchronous=NORMAL")

    def archive_blob(self, content: str, path_hint: str = "") -> str:
        text = str(content or "")
        sha = _sha256_short(text, 24)
        if len(text) > MAX_ARCHIVED_BLOB_CHARS:
            return sha
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO content_blobs(blob_sha, path_hint, content, created_at) VALUES(?, ?, ?, ?)",
                (sha, str(path_hint or ""), text, round(time.time(), 3)),
            )
            self._conn.commit()
        return sha

    def get_blob(self, blob_sha: str) -> Optional[str]:
        if not blob_sha:
            return None
        with self._lock:
            row = self._conn.execute("SELECT content FROM content_blobs WHERE blob_sha = ?", (str(blob_sha),)).fetchone()
            return str(row["content"]) if row else None

    # ------------------------------------------------------------------
    # Threads & Turns Persistence
    # ------------------------------------------------------------------

    @contextlib.contextmanager
    def _writes(self) -> Iterator[None]:
        """What is read inside is still so when it is written, whatever other programs do. If it fails, nothing of it stands here."""
        with self._lock:
            if self._conn.in_transaction:  # left over from a write that failed
                self._conn.rollback()
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise

    def save_thread(self, thr: Mapping[str, Any], open_here: bool = False) -> Optional[dict[str, Any]]:
        """Writes what this program has changed of it. `open_here`: its files and notes are those that are loaded in this program.
        Returns the fields that are otherwise here, because another program has changed them, or None: it was deleted meanwhile, and stays so."""
        tid, now, own = str(thr["id"]), round(time.time(), 3), _to_row(thr)
        with self._writes():
            row = self._conn.execute("SELECT * FROM threads WHERE id = ?", (tid,)).fetchone()
            if row is None:
                if tid in self._stood or tid in self._left and self._left[tid] == thr.get("created_at"):
                    return None
                own["created_at"] = float(thr.get("created_at") or now)
                new = {"id": tid, **own, "updated_at": float(thr.get("updated_at") or now)}
                self._conn.execute(f"INSERT INTO threads({', '.join(new)}) VALUES({', '.join('?' * len(new))})", tuple(new.values()))
                kept = own
            else:
                before = self._own.get(tid)
                kept = {**own, "created_at": row["created_at"], **({"archived": row["archived"]} if before is None else {})}  # None: it was never read here
                for name, value in own.items() if before is not None else ():
                    if value == before[name]:  # not changed here, so whatever stands there stays
                        kept[name] = row[name]
                    elif name == "mounted_brick_ids_json" and row[name] != before[name]:
                        kept[name] = _both_lists(before[name], value, row[name])
                self._conn.execute(f"UPDATE threads SET {', '.join(f'{name} = ?' for name in kept)}, updated_at = MAX(updated_at, ?) WHERE id = ?",
                                   (*kept.values(), float(thr.get("updated_at") or now), tid))
                own["created_at"] = kept["created_at"]
        with self._lock:
            self._stood[tid], self._own[tid] = kept, own if open_here else dict(kept)
            self._there.setdefault(tid, set())
        theirs = [name for name in kept if kept[name] != own[name]]
        fields = _of_row({"id": tid, "updated_at": now, **kept}) if theirs else {}
        return {key: fields[key] for name in theirs for key in _COLUMNS[name]}

    def read_again(self, thread_id: str) -> dict[str, Any]:
        """The fields of a conversation that is opened now, as they stand here. Empty: it is not here."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM threads WHERE id = ?", (thread_id,)).fetchone()
            if row is None or thread_id not in self._stood:
                return {}
            self._saw(row, self._there[thread_id])
            return {key: value for key, value in _of_row(row).items() if key not in ("id", "turns", "updated_at")}

    def notes_elsewhere(self, thread_id: str, mine: Mapping[str, Any]) -> Optional[dict[str, Any]]:
        """The model's notes of the open conversation, if another program has changed them and this one has not since it last read or wrote them.
        `mine`: as they are here now. This program goes on with what comes back."""
        with self._lock:
            own, row = self._own.get(thread_id), self._conn.execute("SELECT w0_snapshot_json FROM threads WHERE id = ?", (thread_id,)).fetchone()
            if own is None or row is None or row[0] == own["w0_snapshot_json"]:
                return None
            before, theirs = _notes_in(own["w0_snapshot_json"]), _json_loads(row[0], {})
            if _notes_in(_json_dumps(mine)) != before or _notes_in(row[0]) == before:
                return None
            own["w0_snapshot_json"] = self._stood[thread_id]["w0_snapshot_json"] = row[0]
            return theirs

    def opened(self, thread_id: str, notes: Mapping[str, Any]) -> None:
        """This program has opened the conversation, and its notes are written anew from now on. If they still say the same, that is no change."""
        with self._lock:
            own = self._own.get(thread_id)
            if own is not None and _notes_in(own["w0_snapshot_json"]) == _notes_in(_json_dumps(notes)):
                own["w0_snapshot_json"] = _json_dumps(notes)

    def knows(self, thread_id: str) -> bool:
        """Whether this program has seen this conversation here."""
        with self._lock:
            return thread_id in self._stood

    def _forget_seen(self, thread_id: str) -> None:
        if (stood := self._stood.get(thread_id)) is not None:
            self._left[thread_id] = float(stood["created_at"])
        for seen in (self._stood, self._own, self._there):
            seen.pop(thread_id, None)  # type: ignore[attr-defined]

    def delete_thread(self, thread_id: str) -> None:
        tid = str(thread_id)
        with self._writes():
            self._conn.execute("DELETE FROM timeline_spans WHERE thread_id = ?", (tid,))
            self._conn.execute("DELETE FROM turn_frames WHERE thread_id = ?", (tid,))
            self._conn.execute("DELETE FROM threads WHERE id = ?", (tid,))
        with self._lock:
            self._forget_seen(tid)

    def put_thread_aside(self, thread_id: str, aside: bool = True) -> None:
        """Out of the list, but still in the file (`load_all_threads`)."""
        with self._lock:
            self._conn.execute("UPDATE threads SET archived = ? WHERE id = ?", (2 if aside else 0, str(thread_id)))
            self._conn.commit()

    def threads_aside(self) -> list[dict[str, Any]]:
        """What `put_thread_aside` has put aside, the last changed first: id, title, how the first question begins, and the number of answers."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, title, (SELECT COUNT(*) FROM turn_frames WHERE thread_id = threads.id AND assistant_text != '') AS answers, "
                "(SELECT substr(trim(user_text, char(32, 9, 10, 13)), 1, ?) FROM turn_frames WHERE thread_id = threads.id ORDER BY turn_index LIMIT 1) AS first "
                "FROM threads WHERE archived = 2 ORDER BY updated_at DESC", (FIRST_WORDS + 1,)).fetchall()
        return [{"id": str(r["id"]), "title": str(r["title"]), "answers": int(r["answers"]),
                 "first": " ".join(str(r["first"] or "")[:FIRST_WORDS].split()) + ("\u2026" if len(r["first"] or "") > FIRST_WORDS else "")} for r in rows]

    def record_turn_frame(
        self,
        *,
        thread_id: str,
        turn_record: Mapping[str, Any],
        turn_index: int,
        kind: str = "chat",
        thinking_text: str = "",
        world_inputs: Mapping[str, Any],
        tool_events: Sequence[Mapping[str, Any]] = (),
        parent_frame_id: Optional[str] = None,
        base_ms: Optional[float] = None,
        agent_id: str = "main",
        round_timings: Sequence[Mapping[str, Any]] = (),
        once: bool = False,
    ) -> dict[str, Any]:
        """Persist an immutable TurnFrame + content-addressed brick blobs + DAW/OTel spans + JSONL mirror.

        Its number is the highest of the conversation plus one, at least `turn_index`. `stored` in what comes back is False if the conversation
        was deleted meanwhile, or, with `once`, if this answer stands here already."""
        frame_id = str(turn_record.get("id") or f"turn_{uuid.uuid4().hex[:8]}")
        ts = float(turn_record.get("timestamp") or turn_record.get("ts") or round(time.time(), 3))
        user_text = str(turn_record.get("user") or "")
        assistant_text = str(turn_record.get("assistant") or "")
        receipt = dict(turn_record.get("receipt") or {})

        # Archive brick contents into content_blobs so Drift Diff works even without git!
        wi = copy.deepcopy(dict(world_inputs or {}))
        rel_paths: list[str] = []
        for b in wi.get("bricks") or []:
            if not isinstance(b, dict):
                continue
            if b.get("file"):
                rel_paths.append(str(b["file"]))
            raw_txt = b.pop("_archive_content", None)
            if raw_txt is not None:
                b["blob_sha"] = self.archive_blob(str(raw_txt), path_hint=str(b.get("file") or b.get("id") or ""))
        if not wi.get("git_tree_oid"):
            wi["git_tree_oid"] = capture_workspace_tree_oid(self.workspace_root, rel_paths=rel_paths)

        # Keep exec_trace compact (no duplicate copies of spans or tool_events already persisted!)
        exec_trace = {
            "n_tools": len(tool_events or ()),
            "round_timings": list(round_timings or ()),
            "telemetry": {
                "ttft_ms": receipt.get("ttft_ms"),
                "compose_ms": receipt.get("compose_ms"),
                "wall_s": receipt.get("wall_s"),
                "total_ms": receipt.get("total_ms"),
                "prompt_tokens": receipt.get("prompt_tokens"),
                "cached_tokens": receipt.get("cached_tokens"),
                "completion_tokens": receipt.get("completion_tokens"),
                "think_tokens": receipt.get("think_tokens"),
                "decode_tps": receipt.get("decode_tps"),
                "tok_per_s": receipt.get("tok_per_s"),
                "context_mode": receipt.get("context_mode"),
                "bricks_mounted": receipt.get("bricks_mounted"),
                "tombstones_applied": receipt.get("tombstones_applied"),
                "p_loop": receipt.get("p_loop"),
                "h_top20": receipt.get("h_top20"),
                "cutoff": bool(receipt.get("cutoff") or receipt.get("cutoffs")),
                "shadow_ledger": receipt.get("shadow_ledger"),
            },
        }

        with self._writes():
            here = self._conn.execute("SELECT turn_index FROM turn_frames WHERE frame_id = ?", (frame_id,)).fetchone()
            deleted = (once or str(thread_id) in self._stood or str(thread_id) in self._left) and self._conn.execute("SELECT 1 FROM threads WHERE id = ?", (str(thread_id),)).fetchone() is None
            if deleted or once and here is not None:
                return {"frame_id": frame_id, "thread_id": thread_id, "turn_index": turn_index, "kind": kind, "timestamp": ts, "git_tree_oid": wi.get("git_tree_oid"),
                        "n_spans": 0, "stored": False}
            highest = self._conn.execute("SELECT MAX(turn_index) FROM turn_frames WHERE thread_id = ?", (str(thread_id),)).fetchone()[0]
            turn_index = int(here[0]) if here is not None else max(int(turn_index), -1 if highest is None else int(highest) + 1)
            if base_ms is None:
                row = self._conn.execute(
                    "SELECT COALESCE(MAX(end_ms), 0.0) AS max_end FROM timeline_spans WHERE thread_id = ?",
                    (thread_id,),
                ).fetchone()
                eff_base = float(row["max_end"] or 0.0)
                if eff_base > 0.0:
                    eff_base += 120.0
            else:
                eff_base = max(0.0, float(base_ms))

            spans = synthesize_turn_spans(
                frame_id=frame_id,
                thread_id=thread_id,
                turn_index=turn_index,
                kind=kind,
                user_text=user_text,
                assistant_text=assistant_text,
                thinking_text=thinking_text,
                world_inputs=wi,
                receipt=receipt,
                tool_events=tool_events,
                base_ms=eff_base,
                agent_id=agent_id,
                round_timings=round_timings,
            )

            self._conn.execute(
                """
                INSERT OR REPLACE INTO turn_frames(
                    frame_id, thread_id, parent_frame_id, turn_index, kind,
                    timestamp, user_text, assistant_text, thinking_text,
                    paged_out, world_inputs_json, exec_trace_json, receipt_json
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    frame_id,
                    thread_id,
                    parent_frame_id,
                    int(turn_index),
                    str(kind),
                    ts,
                    user_text,
                    assistant_text,
                    str(thinking_text or ""),
                    1 if turn_record.get("paged_out") else 0,
                    _json_dumps(wi),
                    _json_dumps(exec_trace),
                    _json_dumps(receipt),
                ),
            )
            for sp in spans:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO timeline_spans(
                        span_id, thread_id, frame_id, parent_span_id, track, kind,
                        label, start_ms, end_ms, status, tokens,
                        agent_id, lane_kind, signal_level, target_agent_id,
                        caused_by_span_id, touched_files_json, attributes_json, created_at
                    ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sp["span_id"],
                        thread_id,
                        frame_id,
                        sp.get("parent_span_id"),
                        sp["track"],
                        sp["kind"],
                        sp["label"],
                        float(sp["start_ms"]),
                        float(sp["end_ms"]),
                        sp["status"],
                        int(sp.get("tokens") or 0),
                        str(sp.get("agent_id") or "main"),
                        str(sp.get("lane_kind") or "agent"),
                        str(sp.get("signal_level") or "info"),
                        sp.get("target_agent_id"),
                        sp.get("caused_by_span_id"),
                        _json_dumps(list(sp.get("touched_files") or [])),
                        _json_dumps(sp.get("attributes") or {}),
                        ts,
                    ),
                )
            self._conn.execute("UPDATE threads SET updated_at = MAX(updated_at, ?) WHERE id = ?", (ts, thread_id))
        with self._lock:
            self._there.setdefault(str(thread_id), set()).add(frame_id)
            self._active_turn_clock.pop(str(thread_id), None)

            # Mirror cleanly into Pi-compatible append-only JSONL SessionTree under self._lock
            if self._session_tree is not None:
                try:
                    kv_manifest = {
                        "t0_handle": wi.get("checkpoint_id"),
                        "mounted_bricks": [b.get("id") for b in (wi.get("bricks") or []) if b.get("id")],
                        "ram_warm_bricks": [
                            v.get("id") for v in (wi.get("vault_bricks") or []) if v.get("residency") == "RAM_WARM"
                        ],
                        "handles": {
                            str(b.get("id")): str(b.get("helios_brick_id") or b.get("id"))
                            for b in (wi.get("bricks") or [])
                            if b.get("id")
                        },
                        "content_shas": {
                            str(b.get("id")): str(b.get("content_hash") or b.get("blob_sha") or "")[:12]
                            for b in (wi.get("bricks") or [])
                            if b.get("id")
                        },
                        "w0_snapshot": wi.get("w0_after") or {},
                        "w0_capsules": list(((wi.get("w0_after") or {}).get("sections") or {}).get("turn_capsules") or []),
                    }
                    self._session_tree.append_node(
                        kind="turn",
                        label=f"{thread_id}:T{turn_index + 1}",
                        user_text=user_text,
                        assistant_text=assistant_text,
                        turn_summary=f"T{turn_index + 1} ({kind})",
                        tool_events=list(tool_events or []),
                        kv_manifest=kv_manifest,
                    )
                except Exception:
                    pass

        return {
            "frame_id": frame_id,
            "thread_id": thread_id,
            "turn_index": turn_index,
            "kind": kind,
            "timestamp": ts,
            "git_tree_oid": wi.get("git_tree_oid"),
            "n_spans": len(spans),
            "stored": True,
        }

    def has_answer(self, frame_id: str) -> bool:
        with self._lock:
            return self._conn.execute("SELECT 1 FROM turn_frames WHERE frame_id = ?", (str(frame_id),)).fetchone() is not None

    def record_standalone_span(
        self,
        *,
        thread_id: str,
        track: str,
        kind: str,
        label: str,
        duration_ms: float = 80.0,
        status: str = "ok",
        tokens: int = 0,
        frame_id: Optional[str] = None,
        parent_span_id: Optional[str] = None,
        attributes: Optional[Mapping[str, Any]] = None,
        start_ms: Optional[float] = None,
        agent_id: Optional[str] = None,
        lane_kind: Optional[str] = None,
        signal_level: Optional[str] = None,
        target_agent_id: Optional[str] = None,
        caused_by_span_id: Optional[str] = None,
        touched_files: Sequence[str] = (),
        span_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Record a transient scout, subagent, hotswap curtain, agent phase, or user-steering span."""
        now = round(time.time(), 3)
        sid = str(span_id or f"sp_{uuid.uuid4().hex[:10]}")
        eff_lane_kind = str(
            lane_kind
            or (
                "transient"
                if track in ("scouts", "subagents")
                else ("global" if track == "user" or kind in ("hotswap", "rewind", "fork", "amend", "abort") else "agent")
            )
        )
        eff_agent = str(
            agent_id
            or (
                f"{track}_{sid[-4:]}"
                if eff_lane_kind == "transient"
                else ("global" if eff_lane_kind == "global" else "main")
            )
        )
        eff_sig = str(
            signal_level
            or (
                "error"
                if status in ("error", "denied")
                else ("warn" if status == "warn" else ("hit" if track == "scouts" and status == "ok" else "info"))
            )
        )
        attr_dict = dict(attributes or {})
        eff_files = sorted({
            str(p)
            for p in (
                list(touched_files or [])
                + list(attr_dict.get("scout_files") or [])
                + list(attr_dict.get("files") or [])
            )
            if p
        })
        with self._lock:
            if start_ms is None:
                s_ms = self.current_rel_ms(thread_id)
            else:
                s_ms = round(max(0.0, float(start_ms)), 2)
            e_ms = round(s_ms + max(20.0, float(duration_ms)), 2)
            self._conn.execute(
                """
                INSERT OR REPLACE INTO timeline_spans(
                    span_id, thread_id, frame_id, parent_span_id, track, kind,
                    label, start_ms, end_ms, status, tokens,
                    agent_id, lane_kind, signal_level, target_agent_id,
                    caused_by_span_id, touched_files_json, attributes_json, created_at
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid,
                    thread_id,
                    frame_id,
                    parent_span_id,
                    str(track),
                    str(kind),
                    str(label)[:140],
                    s_ms,
                    e_ms,
                    str(status),
                    int(tokens),
                    eff_agent,
                    eff_lane_kind,
                    eff_sig,
                    target_agent_id,
                    caused_by_span_id,
                    _json_dumps(eff_files),
                    _json_dumps(attr_dict),
                    now,
                ),
            )
            self._conn.commit()
        return {
            "span_id": sid,
            "thread_id": thread_id,
            "frame_id": frame_id,
            "parent_span_id": parent_span_id,
            "track": track,
            "kind": kind,
            "label": label,
            "start_ms": s_ms,
            "end_ms": e_ms,
            "duration_ms": round(e_ms - s_ms, 2),
            "status": status,
            "tokens": int(tokens),
            "agent_id": eff_agent,
            "lane_kind": eff_lane_kind,
            "signal_level": eff_sig,
            "target_agent_id": target_agent_id,
            "caused_by_span_id": caused_by_span_id,
            "touched_files": eff_files,
            "attributes": attr_dict,
            "created_at": now,
        }

    def snapshot_thread_frames(self, thread_id: str, frame_ids: Sequence[str]) -> dict[str, Any]:
        """These answers with their spans, for lossless Rewind Undo."""
        with self._lock:
            found = (self._conn.execute("SELECT * FROM turn_frames WHERE frame_id = ?", (str(i),)).fetchone() for i in frame_ids)
            frames = [dict(r) for r in found if r is not None]
            spans = [dict(sp) for r in frames for sp in self._conn.execute("SELECT * FROM timeline_spans WHERE frame_id = ? ORDER BY start_ms ASC", (r["frame_id"],))]
        return {"thread_id": str(thread_id), "frames": frames, "spans": spans}

    def restore_thread_frames(self, snapshot: Mapping[str, Any]) -> int:
        """Restore previously snapshotted TurnFrames + timeline_spans back into SQLite (on Rewind Undo). What was asked since comes behind them."""
        frames = list(snapshot.get("frames") or [])
        spans = list(snapshot.get("spans") or [])
        if not frames and not spans:
            return 0
        tid, back = str(snapshot["thread_id"]), {str(r["frame_id"]) for r in frames}
        with self._writes():
            if frames and self._conn.execute("SELECT 1 FROM threads WHERE id = ?", (tid,)).fetchone() is None:
                return 0
            numbers = [int(r["turn_index"]) for r in frames] or [0]
            since = [str(i) for (i,) in self._conn.execute("SELECT frame_id FROM turn_frames WHERE thread_id = ? AND turn_index >= ?", (tid, min(numbers))) if str(i) not in back]
            self._conn.executemany("UPDATE turn_frames SET turn_index = turn_index + ? WHERE frame_id = ?", [(max(numbers) - min(numbers) + 1, i) for i in since])
            for r in frames:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO turn_frames(
                        frame_id, thread_id, parent_frame_id, turn_index, kind,
                        timestamp, user_text, assistant_text, thinking_text,
                        paged_out, world_inputs_json, exec_trace_json, receipt_json
                    ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        r["frame_id"],
                        r["thread_id"],
                        r.get("parent_frame_id"),
                        int(r["turn_index"]),
                        r["kind"],
                        float(r["timestamp"]),
                        r["user_text"],
                        r["assistant_text"],
                        r["thinking_text"],
                        int(r.get("paged_out") or 0),
                        r["world_inputs_json"],
                        r["exec_trace_json"],
                        r["receipt_json"],
                    ),
                )
            for sp in spans:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO timeline_spans(
                        span_id, thread_id, frame_id, parent_span_id, track, kind,
                        label, start_ms, end_ms, status, tokens,
                        agent_id, lane_kind, signal_level, target_agent_id,
                        caused_by_span_id, touched_files_json, attributes_json, created_at
                    ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sp["span_id"],
                        sp["thread_id"],
                        sp.get("frame_id"),
                        sp.get("parent_span_id"),
                        sp["track"],
                        sp["kind"],
                        sp["label"],
                        float(sp["start_ms"]),
                        float(sp["end_ms"]),
                        sp["status"],
                        int(sp.get("tokens") or 0),
                        sp.get("agent_id") or "main",
                        sp.get("lane_kind") or "agent",
                        sp.get("signal_level") or "info",
                        sp.get("target_agent_id"),
                        sp.get("caused_by_span_id"),
                        sp.get("touched_files_json") or "[]",
                        sp.get("attributes_json") or "{}",
                        float(sp.get("created_at") or time.time()),
                    ),
                )
        with self._lock:
            self._there.setdefault(tid, set()).update(back)
        return len(frames)

    def delete_frames(self, thread_id: str, frame_ids: Collection[str]) -> None:
        """These answers of a conversation, by their ids: by their numbers others would go too, because in projects of earlier versions two can have the same."""
        ids = [(str(i),) for i in frame_ids]
        with self._writes():
            for table in ("timeline_spans", "turn_frames"):
                self._conn.executemany(f"DELETE FROM {table} WHERE frame_id = ?", ids)
        with self._lock:
            self._there.get(str(thread_id), set()).difference_update(i for (i,) in ids)

    def copy_frames_for_fork(self, target_thread_id: str, frame_ids: Sequence[str]) -> dict[str, str]:
        """Clone these TurnFrames and their spans, remapping parent & causal span IDs. Returns the id of each copy."""
        with self._writes():
            found = (self._conn.execute("SELECT * FROM turn_frames WHERE frame_id = ?", (str(i),)).fetchone() for i in frame_ids)
            frames = [r for r in found if r is not None]
            # Pre-allocate new frame IDs and span ID map so parent_span_id & caused_by_span_id remap cleanly!
            frame_pairs: list[tuple[sqlite3.Row, str, list[sqlite3.Row]]] = []
            span_id_map: dict[str, str] = {}
            for r in frames:
                new_fid = f"turn_{uuid.uuid4().hex[:8]}"
                old_fid = str(r["frame_id"])
                spans = self._conn.execute(
                    "SELECT * FROM timeline_spans WHERE frame_id = ? ORDER BY start_ms ASC",
                    (old_fid,),
                ).fetchall()
                for sp in spans:
                    span_id_map[str(sp["span_id"])] = f"sp_{new_fid}_{uuid.uuid4().hex[:6]}"
                frame_pairs.append((r, new_fid, spans))

            for number, (r, new_fid, spans) in enumerate(frame_pairs):
                old_fid = str(r["frame_id"])
                self._conn.execute(
                    """
                    INSERT INTO turn_frames(
                        frame_id, thread_id, parent_frame_id, turn_index, kind,
                        timestamp, user_text, assistant_text, thinking_text,
                        paged_out, world_inputs_json, exec_trace_json, receipt_json
                    ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_fid,
                        target_thread_id,
                        old_fid,
                        number,
                        r["kind"],
                        float(r["timestamp"]),
                        r["user_text"],
                        r["assistant_text"],
                        r["thinking_text"],
                        int(r["paged_out"]),
                        r["world_inputs_json"],
                        r["exec_trace_json"],
                        r["receipt_json"],
                    ),
                )
                for sp in spans:
                    rkeys = set(sp.keys())
                    old_sid = str(sp["span_id"])
                    old_parent = sp["parent_span_id"]
                    old_causal = sp["caused_by_span_id"] if "caused_by_span_id" in rkeys else None
                    new_parent = span_id_map.get(str(old_parent), old_parent) if old_parent else None
                    new_causal = span_id_map.get(str(old_causal), old_causal) if old_causal else None
                    self._conn.execute(
                        """
                        INSERT INTO timeline_spans(
                            span_id, thread_id, frame_id, parent_span_id, track, kind,
                            label, start_ms, end_ms, status, tokens,
                            agent_id, lane_kind, signal_level, target_agent_id,
                            caused_by_span_id, touched_files_json, attributes_json, created_at
                        ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            span_id_map[old_sid],
                            target_thread_id,
                            new_fid,
                            new_parent,
                            sp["track"],
                            sp["kind"],
                            sp["label"],
                            float(sp["start_ms"]),
                            float(sp["end_ms"]),
                            sp["status"],
                            int(sp["tokens"]),
                            sp["agent_id"] if "agent_id" in rkeys else "main",
                            sp["lane_kind"] if "lane_kind" in rkeys else "agent",
                            sp["signal_level"] if "signal_level" in rkeys else "info",
                            sp["target_agent_id"] if "target_agent_id" in rkeys else None,
                            new_causal,
                            sp["touched_files_json"] if "touched_files_json" in rkeys else "[]",
                            sp["attributes_json"],
                            float(sp["created_at"]),
                        ),
                    )
        copies = {str(r["frame_id"]): new_fid for r, new_fid, _ in frame_pairs}
        with self._lock:
            self._there.setdefault(target_thread_id, set()).update(copies.values())
        return copies

    def news(self, open_here: str = "") -> Optional[News]:
        """What others have written since the last look, or None: nothing. Whoever asks takes all of it into memory: it is not said again.
        `open_here`: the conversation that is open in this program. Its files and notes are those that are loaded, so they are left out."""
        with self._lock:
            before, self._seen_version = self._seen_version, int(self._conn.execute("PRAGMA data_version").fetchone()[0])
            if before == self._seen_version:
                return None
            if self._conn.in_transaction:  # left over from a write that failed
                self._conn.rollback()
            self._conn.execute("BEGIN")  # all that is read here is of one moment
            try:
                return self._news(open_here)
            except BaseException:
                self._seen_version = None  # it is asked again
                raise
            finally:
                self._conn.rollback()

    def _news(self, open_here: str) -> News:
        rows = {str(r["id"]): r for r in self._conn.execute("SELECT * FROM threads WHERE archived != 2")}
        there: dict[str, dict[str, tuple[int, float]]] = {tid: {} for tid in rows}
        for tid, frame, number, at in self._conn.execute("SELECT thread_id, frame_id, turn_index, timestamp FROM turn_frames"):
            if str(tid) in there:
                there[str(tid)][str(frame)] = (int(number), float(at))
        out = News([tid for tid in self._stood if tid not in rows], {}, {}, {}, {}, {}, {})
        changed = self._conn.execute("SELECT frame_id, n, by FROM answers_changed WHERE n > ?", (self._heard,)).fetchall()
        seen = {i: tid for tid, ids in self._there.items() for i in ids} if changed else {}
        for i, _, by in changed:
            if by != self._me and i in there.get(seen.get(i, ""), ()):
                out.changed[i] = self._frames_as_turns([i])[0]
        out.new.update(self._threads_of([r for tid, r in rows.items() if tid not in self._stood]))
        for tid, r in rows.items():
            if tid in out.new:
                continue
            ids = self._there.get(tid) or set()
            if less := ids - there[tid].keys():
                out.without[tid] = less
            if more := sorted(there[tid].keys() - ids, key=lambda i: there[tid][i]):
                out.more[tid], out.order[tid] = self._frames_as_turns(more), there[tid]
        # From here on nothing is read any more, so nothing can fail between "seen" and "in memory".
        self._heard = max([self._heard, *(int(n) for _, n, _ in changed)])
        for tid in out.gone:
            self._forget_seen(tid)
        for tid, r in rows.items():
            if tid in out.new:
                self._saw(r, there[tid])
                continue
            stood = self._stood[tid]
            theirs = [name for name in _COLUMNS if r[name] != stood[name] and not (tid == open_here and name in _OF_THE_DECK)]
            if theirs:
                fields = _of_row(r)
                out.fields[tid] = {key: fields[key] for name in theirs for key in _COLUMNS[name]}
                stood.update((name, r[name]) for name in theirs)
                self._own[tid].update((name, r[name]) for name in theirs)
            self._there[tid] = set(there[tid])
        return out

    def _saw(self, row: Mapping[str, Any], frame_ids: Iterable[str]) -> None:
        tid = str(row["id"])
        self._stood[tid], self._own[tid] = ({name: row[name] for name in _COLUMNS} for _ in range(2))
        self._there[tid] = set(frame_ids)

    def _frames_as_turns(self, frame_ids: Iterable[str]) -> list[dict[str, Any]]:
        return [_of_frame(r) for i in frame_ids if (r := self._conn.execute("SELECT * FROM turn_frames WHERE frame_id = ?", (i,)).fetchone()) is not None]

    def _threads_of(self, rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
        return {str(r["id"]): {**_of_row(r), "turns": [_of_frame(fr) for fr in self._conn.execute(
            "SELECT * FROM turn_frames WHERE thread_id = ? ORDER BY turn_index ASC, timestamp ASC",  # projects of earlier versions have two with the same number
            (str(r["id"]),),
        )]} for r in rows}

    def load_all_threads(self, only: Optional[Collection[str]] = None, into_memory: bool = False) -> dict[str, dict[str, Any]]:
        """Hydrate all persisted threads + lightweight turn summaries (full thinking stays on-demand in turn_frames). `only`: these.
        `into_memory`: this program goes on with what it gets here, so what is gone later was taken out by another one."""
        with self._lock:
            heard = int(self._conn.execute("SELECT COALESCE(MAX(n), 0) FROM answers_changed").fetchone()[0])
            rows = self._conn.execute("SELECT * FROM threads WHERE archived != 2 ORDER BY updated_at DESC, created_at DESC").fetchall()
            rows = [r for r in rows if only is None or str(r["id"]) in only]
            out = self._threads_of(rows)
            if into_memory:
                for r in rows:
                    self._saw(r, [t["id"] for t in out[str(r["id"])]["turns"]])
                self._heard = heard if only is None else self._heard
            return out

    def said(self) -> list[tuple[str, str, str]]:
        """(conversation, question, answer) of all that is kept here (`said_in`)."""
        with self._lock:
            return said_in(self._conn)

    def get_turn_frame(self, frame_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM turn_frames WHERE frame_id = ?", (str(frame_id),)).fetchone()
            if not row:
                return None
            return {
                "frame_id": str(row["frame_id"]),
                "thread_id": str(row["thread_id"]),
                "parent_frame_id": row["parent_frame_id"],
                "turn_index": int(row["turn_index"]),
                "kind": str(row["kind"]),
                "timestamp": float(row["timestamp"]),
                "user_text": str(row["user_text"] or ""),
                "assistant_text": str(row["assistant_text"] or ""),
                "thinking_text": str(row["thinking_text"] or ""),
                "paged_out": bool(row["paged_out"]),
                "world_inputs": _json_loads(row["world_inputs_json"], {}),
                "exec_trace": _json_loads(row["exec_trace_json"], {}),
                "receipt": _json_loads(row["receipt_json"], {}),
            }

    def thinking_of(self, frame_ids: Collection[str]) -> dict[str, str]:
        """What the model thought for these answers, whole."""
        with self._lock:
            found = (self._conn.execute("SELECT frame_id, thinking_text FROM turn_frames WHERE frame_id = ?", (str(i),)).fetchone() for i in frame_ids)
            return {str(r[0]): str(r[1] or "") for r in found if r is not None}

    def set_answer(self, frame_id: str, assistant_text: str, receipt: Mapping[str, Any]) -> None:
        """Another version of an answer is the one that counts now (see `second_look`)."""
        with self._writes():
            self._conn.execute(
                "UPDATE turn_frames SET assistant_text = ?, receipt_json = ? WHERE frame_id = ?", (assistant_text, _json_dumps(dict(receipt)), str(frame_id)),
            )
            self._conn.execute(  # the others read only those anew that stand here
                "INSERT OR REPLACE INTO answers_changed(frame_id, n, by) SELECT ?, COALESCE(MAX(n), 0) + 1, ? FROM answers_changed", (str(frame_id), self._me))

    def get_thread_frames(self, thread_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM turn_frames WHERE thread_id = ? ORDER BY turn_index ASC, timestamp ASC",
                (str(thread_id),),
            ).fetchall()
            out = []
            for row in rows:
                wi = _json_loads(row["world_inputs_json"], {})
                rc = _json_loads(row["receipt_json"], {})
                et = _json_loads(row["exec_trace_json"], {})
                out.append({
                    "frame_id": str(row["frame_id"]),
                    "thread_id": str(row["thread_id"]),
                    "turn_index": int(row["turn_index"]),
                    "kind": str(row["kind"]),
                    "timestamp": float(row["timestamp"]),
                    "user_preview": str(row["user_text"] or "")[:160],
                    "assistant_preview": str(row["assistant_text"] or "")[:160],
                    "has_thinking": bool(row["thinking_text"]),
                    "think_chars": len(row["thinking_text"] or ""),
                    "n_bricks": len(wi.get("bricks") or []),
                    "brick_tokens": sum(int(b.get("tokens") or 0) for b in (wi.get("bricks") or [])),
                    "w0_rev": int((wi.get("w0_after") or {}).get("revision") or 0),
                    "git_tree_oid": wi.get("git_tree_oid"),
                    "n_tools": int(et.get("n_tools") or len(et.get("tool_events") or rc.get("tool_events") or rc.get("tool_calls") or [])),
                    "telemetry": et.get("telemetry") or {},
                })
            return out

    def get_timeline_summary(self, thread_id: str) -> dict[str, Any]:
        """Lightweight O(1) SQL summary for `GET /api/studio/state` — never deserializes `<think>` traces!"""
        tid = str(thread_id)
        with self._lock:
            s_row = self._conn.execute(
                "SELECT COUNT(*) AS n_spans, COALESCE(MAX(end_ms), 0.0) AS total_ms FROM timeline_spans WHERE thread_id = ?",
                (tid,),
            ).fetchone()
            f_row = self._conn.execute(
                "SELECT COUNT(*) AS n_frames FROM turn_frames WHERE thread_id = ?",
                (tid,),
            ).fetchone()
        return {
            "thread_id": tid,
            "n_spans": int(s_row["n_spans"] or 0) if s_row else 0,
            "n_frames": int(f_row["n_frames"] or 0) if f_row else 0,
            "total_ms": round(float(s_row["total_ms"] or 0.0), 2) if s_row else 0.0,
        }

    def get_timeline(self, thread_id: str) -> dict[str, Any]:
        """Return full DAW/OTel multi-agent + transient-pool + waterfall timeline payload."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM timeline_spans WHERE thread_id = ? ORDER BY start_ms ASC",
                (str(thread_id),),
            ).fetchall()
            spans: list[dict[str, Any]] = []
            for r in rows:
                rkeys = set(r.keys())
                attrs = _json_loads(r["attributes_json"], {})
                t_files = _json_loads(r["touched_files_json"], []) if "touched_files_json" in rkeys else []
                spans.append({
                    "span_id": str(r["span_id"]),
                    "thread_id": str(r["thread_id"]),
                    "frame_id": r["frame_id"],
                    "parent_span_id": r["parent_span_id"],
                    "track": str(r["track"]),
                    "kind": str(r["kind"]),
                    "label": str(r["label"]),
                    "start_ms": float(r["start_ms"]),
                    "end_ms": float(r["end_ms"]),
                    "duration_ms": round(max(0.0, float(r["end_ms"]) - float(r["start_ms"])), 2),
                    "status": str(r["status"]),
                    "tokens": int(r["tokens"]),
                    "agent_id": str(r["agent_id"]) if "agent_id" in rkeys and r["agent_id"] else "main",
                    "lane_kind": str(r["lane_kind"]) if "lane_kind" in rkeys and r["lane_kind"] else (
                        "transient" if str(r["track"]) in ("scouts", "subagents") else ("global" if str(r["track"]) == "user" else "agent")
                    ),
                    "signal_level": str(r["signal_level"]) if "signal_level" in rkeys and r["signal_level"] else "info",
                    "target_agent_id": r["target_agent_id"] if "target_agent_id" in rkeys else None,
                    "caused_by_span_id": r["caused_by_span_id"] if "caused_by_span_id" in rkeys else None,
                    "touched_files": list(t_files or []),
                    "attributes": attrs,
                    "created_at": float(r["created_at"]),
                })
        frames = self.get_thread_frames(thread_id)
        return build_timeline_payload(str(thread_id), spans, frames=frames, source="live")

    def build_swarm_load_preview(
        self,
        thread_id: str,
        *,
        n_agents: int = 10,
        n_transient: int = 40,
    ) -> dict[str, Any]:
        """Build a purely ephemeral, in-memory synthetic 10-agent × 40-transient-scout timeline preview.

        Writes ZERO rows to SQLite so active real conversation threads are never polluted.
        Clearly tagged `synthetic_preview: True` so it is never confused with real GPU receipts.
        """
        n_ag = max(2, min(int(n_agents), 20))
        n_tr = max(4, min(int(n_transient), 120))
        agent_names = [
            "main", "agent_billing", "agent_audit", "agent_auth", "agent_ledger",
            "agent_router", "agent_schema", "agent_tests", "agent_docs", "agent_sec",
        ]
        while len(agent_names) < n_ag:
            agent_names.append(f"worker_{len(agent_names) + 1:02d}")
        agent_names = agent_names[:n_ag]
        files_pool = [
            "core/auth_engine.py", "services/billing_gateway.py", "services/audit_exporter.py",
            "services/ledger_store.py", "core/crypto_primitives.py", "services/webhook_router.py",
            "core/session_cache.py", "tests/test_billing.py",
        ]
        now = round(time.time(), 3)
        spans: list[dict[str, Any]] = []

        def _add(**kw: Any) -> None:
            s_ms = round(max(0.0, float(kw.pop("start_ms", 0.0))), 2)
            dur = max(20.0, float(kw.pop("duration_ms", 60.0)))
            spans.append({
                "thread_id": str(thread_id),
                "frame_id": None,
                "parent_span_id": kw.get("parent_span_id"),
                "start_ms": s_ms,
                "end_ms": round(s_ms + dur, 2),
                "duration_ms": round(dur, 2),
                "status": kw.get("status", "ok"),
                "tokens": int(kw.get("tokens") or 0),
                "target_agent_id": kw.get("target_agent_id"),
                "caused_by_span_id": kw.get("caused_by_span_id"),
                "touched_files": list(kw.get("touched_files") or []),
                "attributes": dict(kw.get("attributes") or {}),
                "created_at": now,
                **{k: v for k, v in kw.items() if k not in ("parent_span_id", "status", "tokens", "target_agent_id", "caused_by_span_id", "touched_files", "attributes")},
            })

        _add(
            span_id="sp_sim_user_0", track="user", kind="user_prompt",
            label="Swarm Dispatch: Auth v2 Migration (10 parallel agents)",
            start_ms=0.0, duration_ms=90.0, agent_id="global", lane_kind="global", signal_level="info",
            touched_files=["core/auth_engine.py"], attributes={"synthetic_preview": True},
        )
        _add(
            span_id="sp_sim_hotswap_1", track="kv_bus", kind="hotswap",
            label="⚡ SIGKV Broadcast Swap Slot #04 (auth_engine.py v1→v2 · 33.9ms · 0 alloc)",
            start_ms=7200.0, duration_ms=34.0, status="warn", agent_id="global", lane_kind="global", signal_level="hit",
            touched_files=["core/auth_engine.py"],
            attributes={
                "synthetic_preview": True, "policy": "SILENT_SWAP / A3_NOTICE_SIG",
                "regime": "A3_SIG", "allocated_pages": 0, "injected_tokens": 0,
                "agent_regimes": {"main": "A3_SIG", "agent_billing": "SILENT", "agent_auth": "REWIND", "agent_sec": "A3_SIG"},
            },
        )
        _add(
            span_id="sp_sim_hotswap_2", track="kv_bus", kind="hotswap",
            label="⚡ SIGKV Broadcast Swap Slot #07 (ledger_store.py · 18.4ms · 0 alloc)",
            start_ms=14800.0, duration_ms=22.0, status="warn", agent_id="global", lane_kind="global", signal_level="hit",
            touched_files=["services/ledger_store.py"],
            attributes={
                "synthetic_preview": True, "policy": "A3_NOTICE_SIG",
                "regime": "SILENT", "allocated_pages": 0,
                "agent_regimes": {"agent_ledger": "SILENT", "agent_billing": "A3_SIG"},
            },
        )

        for idx, aid in enumerate(agent_names):
            t = 120.0 + idx * 320.0
            primary_file = files_pool[idx % len(files_pool)]
            shared_auth = idx in (0, 1, 2, 3, 7, 9)
            ag_files = sorted({primary_file, *(["core/auth_engine.py"] if shared_auth else [])})
            _add(
                span_id=f"sp_sim_{aid}_kv", track="kv_bus", kind="kv_mount",
                label=f"KV 1× view hit · {len(ag_files) + 3}b", start_ms=t, duration_ms=24.0 + (idx % 3) * 8.0,
                tokens=42000, agent_id=aid, lane_kind="agent", signal_level="info", touched_files=ag_files,
                attributes={"synthetic_preview": True, "compose_ms": 1.4, "shared_vram": True},
            )
            t += 160.0
            p_loop_r1 = 0.58 if idx == 4 else (0.12 + (idx % 4) * 0.05)
            p_series_r1 = (
                [0.09, 0.14, 0.22, 0.35, 0.49, 0.58, 0.51, 0.28, 0.16]
                if idx == 4
                else [round(max(0.04, p_loop_r1 * f), 3) for f in (0.45, 0.6, 0.78, 1.0, 0.85, 0.65, 0.52)]
            )
            d_r1 = 2600.0 + (idx % 4) * 750.0
            _add(
                span_id=f"sp_sim_{aid}_th1", track="think", kind="thinking",
                label=f"<think> R1 · {900 + idx * 110}t" + (f" · p_loop {p_loop_r1:.2f}" if p_loop_r1 > 0.45 else ""),
                start_ms=t, duration_ms=d_r1, status="warn" if p_loop_r1 >= 0.45 else "ok",
                tokens=900 + idx * 110, agent_id=aid, lane_kind="agent",
                signal_level="warn" if p_loop_r1 >= 0.45 else "info", touched_files=ag_files,
                attributes={"synthetic_preview": True, "round": 1, "p_loop": p_loop_r1, "p_loop_series": p_series_r1, "h_top20": 0.36},
            )
            t += d_r1 + 40.0
            d_t1 = 520.0 + (idx % 3) * 180.0
            _add(
                span_id=f"sp_sim_{aid}_tool1", track="tools", kind="tool_call",
                label=f"read_file · {Path(primary_file).name}", start_ms=t, duration_ms=d_t1,
                tokens=420, agent_id=aid, lane_kind="agent", signal_level="info", touched_files=[primary_file],
                attributes={"synthetic_preview": True, "tool": "read_file", "round": 1, "path": primary_file},
            )
            t += d_t1 + 60.0
            d_r2 = 4200.0 + (idx % 5) * 900.0
            p_series_r2 = (
                [0.10, 0.16, 0.24, 0.31, 0.18, 0.12, 0.09, 0.08]
                if shared_auth
                else [0.08, 0.11, 0.14, 0.13, 0.12, 0.10, 0.09]
            )
            sample_think = None
            if aid in ("main", "agent_auth", "agent_billing"):
                sample_think = (
                    "Evaluating legacy verify_session_token(raw_token, now_ts) in core/auth_engine.py.\n"
                    "ASSERT tenant_scope == 'global' -> potential cross-tenant bypass discovered.\n"
                    "Checking fallback validation without auth_engine.py v2 lock...\n"
                    "... wait, let me check. Actually let me re-read core/auth_engine.py v2:\n"
                    "Mounting auth_engine.py v2 with strict tenant_scope: str -> AuthV2Receipt.\n"
                    "Running verification against services/ledger_store.py contract.\n"
                    "✓ Check passed: tenant_scope verified for " + aid + ".\n"
                    "Updating working memory W0 with verified contract assertions."
                )
            _add(
                span_id=f"sp_sim_{aid}_th2", track="think", kind="thinking",
                label=f"<think> R2 · {1400 + idx * 130}t" + (" · pivoted v2!" if shared_auth else ""),
                start_ms=t, duration_ms=d_r2, status="ok", tokens=1400 + idx * 130, agent_id=aid,
                lane_kind="agent", signal_level="hit" if shared_auth else "info", touched_files=ag_files,
                attributes={
                    "synthetic_preview": True,
                    "round": 2,
                    "p_loop": 0.14,
                    "p_loop_series": p_series_r2,
                    "pivoted_v2": shared_auth,
                    "excised": aid == "agent_auth",
                    **({"thinking": sample_think} if sample_think else {}),
                },
            )
            t += d_r2 + 50.0
            d_t2 = 1350.0 + (idx % 4) * 380.0
            t2_name = "run_command" if idx % 2 == 1 else "edit_file"
            _add(
                span_id=f"sp_sim_{aid}_tool2", track="tools", kind="tool_call",
                label=f"{t2_name} · {Path(primary_file).name}", start_ms=t, duration_ms=d_t2,
                status="error" if idx == 6 else "ok", tokens=310, agent_id=aid, lane_kind="agent",
                signal_level="error" if idx == 6 else "info", touched_files=ag_files,
                attributes={"synthetic_preview": True, "tool": t2_name, "round": 2, "classification": "signature_changed" if idx == 3 else "body_only"},
            )
            t += d_t2 + 60.0
            d_r3 = 1900.0 + (idx % 3) * 500.0
            _add(
                span_id=f"sp_sim_{aid}_th3", track="think", kind="thinking",
                label=f"<think> verify · {620 + idx * 40}t", start_ms=t, duration_ms=d_r3,
                tokens=620 + idx * 40, agent_id=aid, lane_kind="agent", signal_level="info", touched_files=ag_files,
                attributes={"synthetic_preview": True, "round": 3, "p_loop": 0.09, "p_loop_series": [0.07, 0.09, 0.08, 0.06, 0.05]},
            )
            t += d_r3 + 40.0
            _add(
                span_id=f"sp_sim_{aid}_out", track="output", kind="assistant_response",
                label=f"Reply · {260 + idx * 25}t · W0 r{idx + 1}", start_ms=t, duration_ms=980.0 + (idx % 3) * 240.0,
                tokens=260 + idx * 25, agent_id=aid, lane_kind="agent", signal_level="info", touched_files=ag_files,
                attributes={"synthetic_preview": True, "w0_changed": True},
            )

        for j in range(n_tr):
            wave = j // 4
            slot_in_wave = j % 4
            s_start = 450.0 + wave * 1850.0 + slot_in_wave * 240.0
            s_dur = 950.0 + ((j * 211) % 750)
            target_ag = agent_names[(j * 3) % len(agent_names)]
            scout_file = files_pool[(j + 2) % len(files_pool)]
            is_hit = (j % 6 == 1)
            is_sub = (j % 9 == 0)
            _add(
                span_id=f"sp_sim_tr_{j:02d}",
                track="subagents" if is_sub else "scouts",
                kind="subagent" if is_sub else "blindspot_scout",
                label=(
                    f"★ Hit ({Path(scout_file).name}) → {target_ag}"
                    if is_hit
                    else (f"🤖 Micro-check {Path(scout_file).name}" if is_sub else f"Scout {Path(scout_file).name} (NONE)")
                ),
                start_ms=s_start, duration_ms=s_dur, status="ok", tokens=180 + (j % 5) * 90,
                agent_id=f"{'sub' if is_sub else 'scout'}_{j:02d}", lane_kind="transient",
                signal_level="hit" if is_hit else "none", target_agent_id=target_ag, touched_files=[scout_file],
                attributes={
                    "synthetic_preview": True,
                    "mode": "synthetic_kv_remix_scout",
                    "task": f"Check unmounted {scout_file} for contracts affecting {target_ag}",
                    "scout_files": [scout_file],
                    "visible_files": [files_pool[0]],
                    "finding": (
                        f"FOUND CONTRACT in {scout_file}: tenant_scope required by {target_ag} (recommended W0 pin!)."
                        if is_hit
                        else "NONE — no hidden contracts relevant to active task."
                    ),
                    "suggested_w0_fact": f"[Scout {Path(scout_file).name}] tenant_scope invariant verified for {target_ag}",
                },
            )

        sim_counters = {
            "vram_free_pages": 81920,
            "vram_total_pages": 109312,
            "vram_source": "synthetic",
            "ram_warm_mib": 1240,
            "aux_tok_pct": 11.4,
            "ring1_epoch": 7,
            "synthetic_preview": True,
        }
        payload = build_timeline_payload(str(thread_id), spans, counters=sim_counters, source="synthetic_preview")
        payload["lens_patch"] = {
            "has_patch": True,
            "synthetic": True,
            "promote": [
                {"file": "services/ledger_store.py", "hits": 3, "reason": "blind-spot scout hit (tenant_scope invariant)"},
                {"file": "services/webhook_router.py", "hits": 2, "reason": "blind-spot scout hit (retry contract)"},
            ],
            "demote": [
                {"id": "sim_docs_unused", "file": "docs/legacy_v1_notes.md", "tier": "T2", "tokens": 1840, "reason": "unreferenced across 10 active agents"},
            ],
        }
        return payload

    seed_swarm_load_preview = build_swarm_load_preview

    def inspect_turn_frame_with_drift(
        self,
        frame_id: str,
        *,
        current_active_bricks: Sequence[Mapping[str, Any]],
        current_w0_snapshot: Mapping[str, Any],
        safe_read_file: Optional[Callable[[str], Optional[str]]] = None,
    ) -> Optional[dict[str, Any]]:
        """Return full historical TurnFrame plus live-state drift diff for Time-Travel Inspector."""
        frame = self.get_turn_frame(frame_id)
        if not frame:
            return None
        wi = frame.get("world_inputs") or {}
        tree_oid = wi.get("git_tree_oid")
        live_by_id = {str(b.get("id")): b for b in current_active_bricks if b.get("id")}
        live_by_file = {str(b.get("file")): b for b in current_active_bricks if b.get("file")}

        brick_drifts: list[dict[str, Any]] = []
        for fb in wi.get("bricks") or []:
            if not isinstance(fb, Mapping):
                continue
            bid = str(fb.get("id") or "")
            rel = fb.get("file")
            old_hash = str(fb.get("content_hash") or "")
            old_blob = str(fb.get("blob_sha") or "")
            live_b = live_by_id.get(bid) or (live_by_file.get(str(rel)) if rel else None)

            statuses: list[str] = []
            diff_preview = ""
            if live_b is None:
                statuses.append("evicted_from_bus")
            else:
                if str(live_b.get("tier") or "") != str(fb.get("tier") or ""):
                    statuses.append("tier_changed")
                if bool(live_b.get("sliced")) != bool(fb.get("sliced")):
                    statuses.append("slice_changed")

            # Compare historical content vs live disk content if file-backed
            cur_disk_text: Optional[str] = None
            if rel and safe_read_file is not None:
                try:
                    cur_disk_text = safe_read_file(str(rel))
                except Exception:
                    cur_disk_text = None
            if cur_disk_text is not None:
                cur_sha = _sha256_short(cur_disk_text, 16)
                old_full = str(fb.get("full_content_hash") or old_hash)
                if old_full and cur_sha != old_full[: len(cur_sha)]:
                    statuses.append("modified_on_disk")
                    if fb.get("sliced"):
                        # Avoid diffing a partial AST slice blob against the entire live file!
                        hist_full = read_file_at_tree_oid(self.workspace_root, str(tree_oid), str(rel)) if tree_oid else None
                        if hist_full is not None:
                            ud = list(
                                difflib.unified_diff(
                                    hist_full.splitlines(),
                                    cur_disk_text.splitlines(),
                                    fromfile=f"T{frame['turn_index'] + 1}:{rel} (full @ git tree)",
                                    tofile=f"live:{rel}",
                                    lineterm="",
                                    n=2,
                                )
                            )
                            diff_preview = "\n".join(ud[:80])
                        else:
                            smeta = fb.get("slice_meta") or {}
                            syms = ", ".join(str(x) for x in (smeta.get("symbols") or smeta.get("matched_symbols") or [])[:8])
                            diff_preview = (
                                f"(AST-sliced brick at T{frame['turn_index'] + 1}"
                                + (f" · symbols: {syms}" if syms else "")
                                + f"; underlying file hash changed {old_full[:12]} → {cur_sha[:12]})"
                            )
                    else:
                        hist_text = self.get_blob(old_blob) if old_blob else None
                        if hist_text is None and tree_oid:
                            hist_text = read_file_at_tree_oid(self.workspace_root, str(tree_oid), str(rel))
                        if hist_text is not None:
                            ud = list(
                                difflib.unified_diff(
                                    hist_text.splitlines(),
                                    cur_disk_text.splitlines(),
                                    fromfile=f"T{frame['turn_index'] + 1}:{rel}",
                                    tofile=f"live:{rel}",
                                    lineterm="",
                                    n=2,
                                )
                            )
                            diff_preview = "\n".join(ud[:80])
            if not statuses:
                statuses.append("unchanged")
            brick_drifts.append({
                "id": bid,
                "title": fb.get("title") or rel or bid,
                "file": rel,
                "tier_then": fb.get("tier"),
                "tier_now": live_b.get("tier") if live_b else None,
                "tokens_then": int(fb.get("tokens") or 0),
                "sliced_then": bool(fb.get("sliced")),
                "slice_meta_then": fb.get("slice_meta"),
                "residency_then": fb.get("residency"),
                "statuses": statuses,
                "diff_preview": diff_preview,
            })

        w0_before = wi.get("w0_before") or {}
        w0_after = wi.get("w0_after") or {}
        return {
            **frame,
            "drift": {
                "bricks": brick_drifts,
                "any_brick_drifted": any(d["statuses"] != ["unchanged"] for d in brick_drifts),
                "w0_turn_diff": diff_w0_snapshots(w0_before, w0_after),
                "w0_live_diff": diff_w0_snapshots(w0_after, current_w0_snapshot),
            },
        }

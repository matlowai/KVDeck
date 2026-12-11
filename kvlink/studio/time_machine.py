"""Persistent Time-Machine DB, Content-Addressed TurnFrames & OTel/DAW Timeline Store.

Pure Python stdlib (SQLite WAL + optional git-plumbing tree OIDs — zero `git worktree`,
zero external dependencies, zero workspace pollution).

Unifies KVLink Studio's live mutable state (`StudioKernel.active_bricks`, `WorkingMemoryBoard`,
active Lens/Project) with immutable per-turn `TurnFrame` forensics and an OTel-style multi-track
DAW/NLE timeline (`user`, `kv_bus`, `think`, `tools`, `scouts`, `subagents`, `output`), while
mirroring commits into a Pi-compatible append-only JSONL `SessionTree` (`kvlink.os_core.session_tree`).
"""
from __future__ import annotations

import copy
import difflib
import hashlib
import json
import os
import sqlite3
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

try:
    from kvlink.os_core.session_tree import SessionTree as _OsCoreSessionTree
except Exception:  # pragma: no cover - defensive fallback
    _OsCoreSessionTree = None


SCHEMA_VERSION = 1
MAX_ARCHIVED_BLOB_CHARS = 250_000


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
            idx_path = Path(td) / "index"
            env = {
                **os.environ,
                "GIT_INDEX_FILE": str(idx_path),
                "OMP_NUM_THREADS": "1",
            }
            # Seed temporary index from HEAD if present, then stage tracked/specified paths cleanly.
            head_chk = subprocess.run(
                ["git", "rev-parse", "--verify", "HEAD"],
                cwd=str(workspace_root),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=3,
            )
            if head_chk.returncode == 0:
                subprocess.run(
                    ["git", "read-tree", "HEAD"],
                    cwd=str(workspace_root),
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=3,
                )
            # Hash any explicitly mounted/modified files into the temporary index without touching real index.
            valid_paths = []
            for rp in rel_paths:
                clean = str(rp or "").strip().lstrip("./")
                if not clean or ".." in Path(clean).parts:
                    continue
                fp = workspace_root / clean
                if fp.is_file():
                    valid_paths.append(clean)
            if valid_paths:
                subprocess.run(
                    ["git", "add", "--", *valid_paths[:200]],
                    cwd=str(workspace_root),
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=4,
                )
            wt = subprocess.run(
                ["git", "write-tree"],
                cwd=str(workspace_root),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=3,
            )
            if wt.returncode == 0:
                oid = wt.stdout.strip()
                if len(oid) >= 7:
                    return oid
    except Exception:
        return None
    return None


def read_file_at_tree_oid(workspace_root: Path, tree_oid: str, rel_path: str) -> Optional[str]:
    """Read historical file text from `.git/objects` at `tree_oid` without touching disk."""
    if not tree_oid or not rel_path:
        return None
    if not (workspace_root / ".git").exists():
        return None
    clean = str(rel_path).strip().lstrip("./")
    try:
        res = subprocess.run(
            ["git", "show", f"{tree_oid}:{clean}"],
            cwd=str(workspace_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=3,
        )
        if res.returncode == 0:
            return res.stdout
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
) -> list[dict[str, Any]]:
    """Build OTel-compatible DAW multi-track spans for a committed turn."""
    spans: list[dict[str, Any]] = []
    cursor = float(max(0.0, base_ms))
    compose_ms = float(receipt.get("compose_ms") or 0.0)
    ttft_ms = float(receipt.get("ttft_ms") or 0.0)
    wall_ms = max(float(receipt.get("wall_s") or 0.0) * 1000.0, compose_ms + ttft_ms + 80.0)
    think_tok = int(receipt.get("think_tokens") or (len(thinking_text) // 4 if thinking_text else 0))
    comp_tok = int(receipt.get("completion_tokens") or max(1, len(assistant_text) // 4))
    p_loop = receipt.get("p_loop")
    h_top20 = receipt.get("h_top20")
    cutoff = bool(receipt.get("cutoff") or receipt.get("cutoffs"))

    def _sid(suffix: str) -> str:
        return f"sp_{frame_id}_{suffix}"

    # Track 1: USER interaction marker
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
        "attributes": {
            "turn_index": turn_index,
            "preview": (user_text or "")[:240],
            "context_mode": world_inputs.get("context_mode") or receipt.get("context_mode") or "kv_os",
        },
    })

    # Track 2: KV BUS mount / recompose clip
    bricks = list(world_inputs.get("bricks") or [])
    kv_dur = max(12.0, compose_ms if compose_ms > 0 else 18.0)
    spans.append({
        "span_id": _sid("kv_mount"),
        "thread_id": thread_id,
        "frame_id": frame_id,
        "parent_span_id": user_span_id,
        "track": "kv_bus",
        "kind": "kv_mount",
        "label": f"KV Bus rev {world_inputs.get('bus_revision', 0)} · {len(bricks)}b",
        "start_ms": round(cursor, 2),
        "end_ms": round(cursor + kv_dur, 2),
        "status": "ok",
        "tokens": sum(int(b.get("tokens") or 0) for b in bricks),
        "attributes": {
            "bus_revision": world_inputs.get("bus_revision", 0),
            "n_bricks": len(bricks),
            "compose_ms": round(compose_ms, 2),
            "lens_id": world_inputs.get("lens_id"),
            "tiers": [b.get("tier") for b in bricks],
        },
    })
    t_after_kv = cursor + kv_dur

    # Track 3: THINK reasoning clip (color-coded by p_loop / cutoff in DAW UI)
    think_dur = max(40.0, (wall_ms - kv_dur) * (0.48 if think_tok > 0 or thinking_text else 0.15))
    think_status = "error" if cutoff else ("warn" if (p_loop is not None and float(p_loop) >= 0.45) else "ok")
    if think_tok > 0 or thinking_text:
        spans.append({
            "span_id": _sid("think"),
            "thread_id": thread_id,
            "frame_id": frame_id,
            "parent_span_id": user_span_id,
            "track": "think",
            "kind": "thinking",
            "label": f"<think> {think_tok}t" + (f" · p_loop {float(p_loop):.2f}" if p_loop is not None else ""),
            "start_ms": round(t_after_kv, 2),
            "end_ms": round(t_after_kv + think_dur, 2),
            "status": think_status,
            "tokens": think_tok,
            "attributes": {
                "p_loop": p_loop,
                "h_top20": h_top20,
                "cutoff": cutoff,
                "dpo_scale": (world_inputs.get("runtime_params") or {}).get("dpo_scale"),
                "loop_profile": (world_inputs.get("runtime_params") or {}).get("loop_detector_profile"),
                "has_trace": bool(thinking_text),
            },
        })

    # Track 4: TOOLS waterfall spans (file ops, bash, MCP, discovery, scouts, subagents)
    tool_cursor = t_after_kv + max(15.0, think_dur * 0.25)
    t_events = list(tool_events or receipt.get("tool_events") or receipt.get("tool_calls") or [])
    per_tool_budget = max(25.0, (wall_ms * 0.45) / max(1, len(t_events)))
    for idx, tev in enumerate(t_events):
        if not isinstance(tev, Mapping):
            continue
        tname = str(tev.get("tool") or tev.get("name") or f"tool_{idx}")
        dur = float(tev.get("duration_ms") or tev.get("elapsed_ms") or per_tool_budget)
        dur = max(15.0, min(dur, wall_ms))
        ok_flag = tev.get("ok")
        status = "denied" if tev.get("approval_required") or tev.get("denied") else ("error" if ok_flag is False else "ok")
        track = "scouts" if "scout" in tname else ("subagents" if "subagent" in tname else "tools")
        spans.append({
            "span_id": _sid(f"tool_{idx}"),
            "thread_id": thread_id,
            "frame_id": frame_id,
            "parent_span_id": user_span_id,
            "track": track,
            "kind": "tool_call",
            "label": f"{tname}" + (f" · {tev.get('path')}" if tev.get("path") else ""),
            "start_ms": round(tool_cursor, 2),
            "end_ms": round(tool_cursor + dur, 2),
            "status": status,
            "tokens": int(tev.get("est_tokens") or tev.get("tokens") or 0),
            "attributes": {
                "tool": tname,
                "round": tev.get("round"),
                "summary": str(tev.get("summary") or tev.get("error") or "")[:240],
                "classification": tev.get("classification"),
                "mutated_paths": list(tev.get("mutated_paths") or []),
                "args": tev.get("args") or tev.get("arguments") or {},
                "output_preview": str(tev.get("raw_text") or tev.get("output") or "")[:1200],
            },
        })
        tool_cursor += dur * 0.85

    # Track 6: OUTPUT final response + W0 commit pin
    out_start = max(t_after_kv + think_dur * 0.65, cursor + wall_ms * 0.65)
    out_end = max(out_start + 35.0, cursor + wall_ms)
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
        "attributes": {
            "completion_tokens": comp_tok,
            "decode_tps": receipt.get("decode_tps"),
            "ttft_ms": receipt.get("ttft_ms"),
            "wall_s": receipt.get("wall_s"),
            "w0_changed": bool(w0_diff.get("changed")),
            "preview": (assistant_text or "")[:240],
        },
    })
    return spans


class StudioTimeMachineDB:
    """Thread-safe SQLite WAL store for persistent Projects/Threads, TurnFrames, Blobs & OTel Timeline."""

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
        db_str = str(db_path)
        if db_str != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_str, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self._session_tree = None
        if _OsCoreSessionTree is not None and self.session_jsonl_path is not None:
            try:
                self._session_tree = _OsCoreSessionTree(self.session_jsonl_path)
            except Exception:
                self._session_tree = None

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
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
                    attributes_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_timeline_spans_thread ON timeline_spans(thread_id, start_ms);
                CREATE TABLE IF NOT EXISTS content_blobs (
                    blob_sha TEXT PRIMARY KEY,
                    path_hint TEXT,
                    content TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                """
            )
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

    def archive_blob(self, content: str, path_hint: str = "") -> str:
        text = str(content or "")
        sha = _sha256_short(text, 24)
        stored = text[:MAX_ARCHIVED_BLOB_CHARS]
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO content_blobs(blob_sha, path_hint, content, created_at) VALUES(?, ?, ?, ?)",
                (sha, str(path_hint or ""), stored, round(time.time(), 3)),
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

    def save_thread(self, thr: Mapping[str, Any]) -> None:
        now = round(time.time(), 3)
        tid = str(thr["id"])
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO threads(
                    id, title, project_id, parent_id, fork_turn_index,
                    pinned, archived, mounted_brick_ids_json, hot_brick_id,
                    last_open_file, context_mode, horizon_rank, horizon_immutable,
                    strip_summaries, base_checkpoint_id, w0_snapshot_json,
                    harness_overrides_json, created_at, updated_at
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tid,
                    str(thr.get("title") or "Untitled Chat")[:120],
                    thr.get("project_id") or thr.get("lens_id"),
                    thr.get("parent_id"),
                    thr.get("fork_turn_index"),
                    1 if thr.get("pinned") else 0,
                    1 if thr.get("archived") else 0,
                    _json_dumps(list(thr.get("mounted_brick_ids") or [])),
                    thr.get("hot_brick_id"),
                    thr.get("last_open_file"),
                    thr.get("mode") or thr.get("context_mode"),
                    thr.get("horizon_rank"),
                    1 if thr.get("horizon_immutable") else 0,
                    1 if thr.get("strip_summaries") else 0,
                    thr.get("base_checkpoint_id"),
                    _json_dumps(thr.get("w0_snapshot") or {}),
                    _json_dumps(thr.get("harness_overrides") or {}),
                    float(thr.get("created_at") or now),
                    float(thr.get("updated_at") or now),
                ),
            )
            self._conn.commit()

    def delete_thread(self, thread_id: str) -> None:
        tid = str(thread_id)
        with self._lock:
            self._conn.execute("DELETE FROM timeline_spans WHERE thread_id = ?", (tid,))
            self._conn.execute("DELETE FROM turn_frames WHERE thread_id = ?", (tid,))
            self._conn.execute("DELETE FROM threads WHERE id = ?", (tid,))
            self._conn.commit()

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
    ) -> dict[str, Any]:
        """Persist an immutable TurnFrame + content-addressed brick blobs + DAW/OTel spans + JSONL mirror."""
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

        # Compute base timeline offset from latest existing span in this thread
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(end_ms), 0.0) AS max_end FROM timeline_spans WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
            base_ms = float(row["max_end"] or 0.0)
            if base_ms > 0:
                base_ms += 120.0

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
            base_ms=base_ms,
        )
        exec_trace = {
            "tool_events": copy.deepcopy(list(tool_events or [])),
            "spans": spans,
            "telemetry": {
                "ttft_ms": receipt.get("ttft_ms"),
                "compose_ms": receipt.get("compose_ms"),
                "wall_s": receipt.get("wall_s"),
                "prompt_tokens": receipt.get("prompt_tokens"),
                "completion_tokens": receipt.get("completion_tokens"),
                "think_tokens": receipt.get("think_tokens"),
                "decode_tps": receipt.get("decode_tps"),
                "p_loop": receipt.get("p_loop"),
                "h_top20": receipt.get("h_top20"),
                "cutoff": bool(receipt.get("cutoff") or receipt.get("cutoffs")),
                "shadow_ledger": receipt.get("shadow_ledger"),
            },
        }

        with self._lock:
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
                        label, start_ms, end_ms, status, tokens, attributes_json, created_at
                    ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                        _json_dumps(sp.get("attributes") or {}),
                        ts,
                    ),
                )
            self._conn.execute("UPDATE threads SET updated_at = ? WHERE id = ?", (ts, thread_id))
            self._conn.commit()

        # Mirror cleanly into Pi-compatible append-only JSONL SessionTree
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
        }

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
    ) -> dict[str, Any]:
        """Record a transient scout, subagent, hotswap, rewind, or user-steering span onto the DAW timeline."""
        now = round(time.time(), 3)
        span_id = f"sp_{uuid.uuid4().hex[:10]}"
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(end_ms), 0.0) AS max_end FROM timeline_spans WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
            base_ms = float(row["max_end"] or 0.0)
            start_ms = round(base_ms + (60.0 if base_ms > 0 else 0.0), 2)
            end_ms = round(start_ms + max(25.0, float(duration_ms)), 2)
            self._conn.execute(
                """
                INSERT INTO timeline_spans(
                    span_id, thread_id, frame_id, parent_span_id, track, kind,
                    label, start_ms, end_ms, status, tokens, attributes_json, created_at
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    span_id,
                    thread_id,
                    frame_id,
                    parent_span_id,
                    str(track),
                    str(kind),
                    str(label)[:140],
                    start_ms,
                    end_ms,
                    str(status),
                    int(tokens),
                    _json_dumps(dict(attributes or {})),
                    now,
                ),
            )
            self._conn.commit()
        return {
            "span_id": span_id,
            "thread_id": thread_id,
            "frame_id": frame_id,
            "parent_span_id": parent_span_id,
            "track": track,
            "kind": kind,
            "label": label,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "status": status,
            "tokens": int(tokens),
            "attributes": dict(attributes or {}),
            "created_at": now,
        }

    def truncate_thread_frames(self, thread_id: str, keep_count: int) -> None:
        """Trim turn frames after `keep_count` (used by Rewind; original data remains undoable in kernel undo stack)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT frame_id FROM turn_frames WHERE thread_id = ? AND turn_index >= ?",
                (thread_id, int(keep_count)),
            ).fetchall()
            drop_ids = [str(r["frame_id"]) for r in rows]
            if drop_ids:
                q = ",".join("?" for _ in drop_ids)
                self._conn.execute(f"DELETE FROM timeline_spans WHERE frame_id IN ({q})", drop_ids)
                self._conn.execute(f"DELETE FROM turn_frames WHERE frame_id IN ({q})", drop_ids)
            self._conn.commit()

    def copy_frames_for_fork(self, source_thread_id: str, target_thread_id: str, max_turn_index_exclusive: int) -> None:
        """Clone TurnFrames and spans up to `max_turn_index_exclusive` into a newly forked child thread."""
        with self._lock:
            frames = self._conn.execute(
                "SELECT * FROM turn_frames WHERE thread_id = ? AND turn_index < ? ORDER BY turn_index ASC",
                (source_thread_id, int(max_turn_index_exclusive)),
            ).fetchall()
            for r in frames:
                new_fid = f"turn_{uuid.uuid4().hex[:8]}"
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
                        int(r["turn_index"]),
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
                spans = self._conn.execute(
                    "SELECT * FROM timeline_spans WHERE frame_id = ? ORDER BY start_ms ASC",
                    (old_fid,),
                ).fetchall()
                for sp in spans:
                    self._conn.execute(
                        """
                        INSERT INTO timeline_spans(
                            span_id, thread_id, frame_id, parent_span_id, track, kind,
                            label, start_ms, end_ms, status, tokens, attributes_json, created_at
                        ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            f"sp_{new_fid}_{uuid.uuid4().hex[:6]}",
                            target_thread_id,
                            new_fid,
                            sp["parent_span_id"],
                            sp["track"],
                            sp["kind"],
                            sp["label"],
                            float(sp["start_ms"]),
                            float(sp["end_ms"]),
                            sp["status"],
                            int(sp["tokens"]),
                            sp["attributes_json"],
                            float(sp["created_at"]),
                        ),
                    )
            self._conn.commit()

    def load_all_threads(self) -> dict[str, dict[str, Any]]:
        """Hydrate all persisted threads + lightweight turn summaries (full thinking stays on-demand in turn_frames)."""
        out: dict[str, dict[str, Any]] = {}
        with self._lock:
            t_rows = self._conn.execute("SELECT * FROM threads ORDER BY updated_at DESC, created_at DESC").fetchall()
            for r in t_rows:
                tid = str(r["id"])
                f_rows = self._conn.execute(
                    "SELECT * FROM turn_frames WHERE thread_id = ? ORDER BY turn_index ASC",
                    (tid,),
                ).fetchall()
                turns: list[dict[str, Any]] = []
                for fr in f_rows:
                    wi = _json_loads(fr["world_inputs_json"], {})
                    rc = _json_loads(fr["receipt_json"], {})
                    turns.append({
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
                            "n_tools": len((_json_loads(fr["exec_trace_json"], {}).get("tool_events")) or rc.get("tool_calls") or []),
                        },
                        "receipt": rc,
                    })
                out[tid] = {
                    "id": tid,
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
                    "turns": turns,
                    "created_at": float(r["created_at"]),
                    "updated_at": float(r["updated_at"]),
                }
        return out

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

    def get_thread_frames(self, thread_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM turn_frames WHERE thread_id = ? ORDER BY turn_index ASC",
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
                    "n_tools": len(et.get("tool_events") or rc.get("tool_calls") or []),
                    "telemetry": et.get("telemetry") or {},
                })
            return out

    def get_timeline(self, thread_id: str) -> dict[str, Any]:
        """Return full DAW/OTel multi-track timeline payload for a thread."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM timeline_spans WHERE thread_id = ? ORDER BY start_ms ASC",
                (str(thread_id),),
            ).fetchall()
            spans = [
                {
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
                    "attributes": _json_loads(r["attributes_json"], {}),
                    "created_at": float(r["created_at"]),
                }
                for r in rows
            ]
        total_ms = max((s["end_ms"] for s in spans), default=0.0)
        frames = self.get_thread_frames(thread_id)
        tracks = ["user", "kv_bus", "think", "tools", "scouts", "subagents", "output"]
        return {
            "thread_id": thread_id,
            "total_ms": round(total_ms, 2),
            "tracks": tracks,
            "spans": spans,
            "frames": frames,
        }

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

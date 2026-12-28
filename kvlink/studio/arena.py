"""Dual-Lane Live KV-GraphRAG OS Arena & Deterministic Flight Recorder (`Wave U4`).

Runs two real lanes concurrently against the live inference backend (`--max-concurrency 4`,
hard `max_tokens >= 65536` ceiling, zero mockups):
  - Left (`sprawl`): Standard Append-Only Chat (`messages[]` grows monotonically with prior
    turns + pasted file text, `checkpoint_id=None`, `tail_only=False`).
  - Right (`kvos`): KV-GraphRAG OS (`W0` self-editing working memory + live `T0` OS memory
    table + `mem.search` + `kv.apply_ids` RAM Warm offload/reload + `kv.update_memory`,
    `auto_page_turns=True`, `0` dead turn sprawl).

Every live turn automatically records timestamped canonical Flight Recorder events (`t_ms`)
into `$KVLINK_ARENA_TRACES_DIR/<run_id>.json` (defaulting to `<state_dir>/arena_traces`)
so both LIVE streaming and deterministic REPLAY/SCRUB share a single event-sourced state model.
"""
from __future__ import annotations

import ast
import copy
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import threading
import time
from typing import Any, Iterator, Mapping, Optional, Sequence
import uuid

from kvlink.join_table import estimate_tokens
from kvlink.shown_name import shown_name
from kvlink.studio.adapters import enforce_thinking_max_tokens
from kvlink.studio.cloud_models import BrokeOff
from kvlink.studio.guardrails import CallerView
from kvlink.studio.portable_api import (
    build_comparison_isolation_receipt,
    build_immutable_workspace_manifest,
)
from kvlink.studio.working_memory import parse_kv_commit_block
from kvlink.typed_text import as_typed

DEFAULT_ARENA_TRACES_DIR = Path(
    os.environ.get("KVLINK_ARENA_TRACES_DIR")
    or str(Path.home() / ".local" / "state" / "kvlink" / "arena_traces")
)

MICRO_COMPACT_HANDOFF_CONTRACT = (
    "\n\n[KV-GraphRAG OS Micro-Compact Handoff Protocol]\n"
    "Your verbose reasoning and raw answer will be archived to the Durable Audit DB and paged out of VRAM after this turn. "
    "At the very end of your response (after your final answer), emit a compact ~120-200 token memory capsule inside "
    "<kv_commit>{\"turn_summary\": \"...\", \"keep_facts\": [\"...\"], \"ruled_out\": [\"...\"], \"open_questions\": [\"...\"], "
    "\"brick_ops\": {\"offload_ram\": [], \"mount\": [], \"evict\": []}}</kv_commit> "
    "(or call `kv.commit_turn`) representing the exact state to carry forward in W0 in place of this full turn."
)

_RUN_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,120}$")

ARENA_PRESET_SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "sympy_3turn_hotswap",
        "title": "SymPy 3-Turn Module Hot-Swap vs Turn Sprawl",
        "subtitle": "polys/ (24539) → physics/units/ (24213) → matrices/expressions/ (17630) · live pytest",
        "turns": [
            {
                "turn": 1,
                "label": "Turn 1 · sympy/polys/ (sympy-24539)",
                "prompt": "Fix the bug in PolyElement.as_expr(*symbols) in sympy/polys/rings.py where valid user-supplied symbols are discarded. Update W0 working memory with verified facts and provide a minimal unified diff.",
                "mount_files": ["sympy/polys/__init__.py", "sympy/polys/densearith.py", "sympy/polys/rings.py", "sympy/polys/constructor.py"],
                "offload_after": True,
            },
            {
                "turn": 2,
                "label": "Turn 2 · sympy/physics/units/ (sympy-24213)",
                "prompt": "Fix collect_factor_and_dimension() in sympy/physics/units/unitsystem.py so equivalent dimensions in addition are recognized. Offload polys/ to RAM Warm first, update W0, and provide a minimal unified diff.",
                "mount_files": ["sympy/physics/units/unitsystem.py", "sympy/physics/units/dimensions.py"],
                "offload_after": True,
            },
            {
                "turn": 3,
                "label": "Turn 3 · sympy/matrices/expressions/ (sympy-17630 Climax)",
                "prompt": "Fix BlockMatrix._blockmul so multiplying BlockMatrix([[a, z], [z, z]]) twice does not crash with AttributeError: 'Zero' object has no attribute 'cols'. Keep only the 4 surgical matrix bricks active, update W0, and output a minimal unified diff.",
                "mount_files": [
                    "sympy/matrices/expressions/matexpr.py",
                    "sympy/matrices/expressions/blockmatrix.py",
                    "sympy/matrices/expressions/funcmatrix.py",
                    "sympy/matrices/expressions/inverse.py",
                ],
                "offload_after": False,
            },
        ],
    },
    {
        "id": "django_16901_cutoff",
        "title": "Django 16901 · 64k Cutoff vs Modular Pass",
        "subtitle": "Q(a) ^ Q(b) ^ Q(c) fallback SQL XOR parity bug in django/db/models/sql/where.py",
        "turns": [
            {
                "turn": 1,
                "label": "Turn 1 · django/db/models/sql/where.py (django-16901)",
                "prompt": "Diagnose and fix the SQL XOR fallback parity bug for Q(a) ^ Q(b) ^ Q(c) in django/db/models/sql/where.py. Update W0 with verified facts and produce a minimal unified diff.",
                "mount_files": ["django/db/models/sql/__init__.py", "django/db/models/constraints.py", "django/db/models/sql/where.py", "django/db/models/lookups.py"],
                "offload_after": False,
            },
        ],
    },
    {
        "id": "kvlink_hq_multiturn",
        "title": "KVDeck Workspace · Live Indexing + Multi-Turn Hot-Swap",
        "subtitle": "Interactive Q&A + W0 Working Memory + RAM Warm offload/reload on this repo",
        "turns": [
            {
                "turn": 1,
                "label": "Turn 1 · KVB3 Header & CRC32C Audit",
                "prompt": "Inspect kvlink/kvb_format.py and kvlink/studio/primers.py. Record the KVB3 v3.0 section layout and canonical primer guarantees in W0 working memory, then summarize how fail-closed identity verification works.",
                "mount_files": ["kvlink/kvb_format.py", "kvlink/studio/primers.py"],
                "offload_after": True,
            },
            {
                "turn": 2,
                "label": "Turn 2 · Hybrid GraphRAG & RAM Headroom Audit",
                "prompt": "Now inspect kvlink/studio/mem_search.py and kvlink/studio/working_memory.py. Offload the earlier bricks to RAM Warm (0 Attn), update W0 with how 5-arg FTS5 bm25 + 1-hop PPR enforces two-view guardrail isolation, and summarize concisely.",
                "mount_files": ["kvlink/studio/mem_search.py", "kvlink/studio/working_memory.py"],
                "offload_after": False,
            },
        ],
    },
]

_MARKER_SELECTOR_MAP: dict[str, str] = {
    "indexed": '[data-director="tab-indexing"]',
    "graph": '[data-director="tab-graph"]',
    "mem_search": '[data-director="tab-graph"]',
    "reload": '[data-director="rack-vram"]',
    "offload": '[data-director="rack-ram-warm"]',
    "memory_edit": '[data-director="memory-w0-card"]',
    "sprawl": '[data-director="lane-sprawl"]',
    "pytest": '[data-director="tab-grader"]',
    "grade": '[data-director="tab-grader"]',
}


def extract_trace_markers(events: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Deterministically extract clickable keyframe markers from canonical Flight Recorder events."""
    markers: list[dict[str, Any]] = []
    seen_index = False
    seen_graph = False
    for idx, ev in enumerate(events):
        etype = str(ev.get("type") or "")
        t_ms = float(ev.get("t_ms") or 0.0)
        turn_idx = int(ev.get("turn_index") or 0)
        lane = str(ev.get("lane") or "")

        if etype == "file_indexed" and not seen_index:
            seen_index = True
            markers.append({
                "id": f"m_{idx}_indexed",
                "t_ms": round(t_ms, 1),
                "kind": "indexed",
                "label": "🗂 Files Indexed",
                "turn_index": turn_idx,
                "target_selector": _MARKER_SELECTOR_MAP["indexed"],
            })
        elif etype == "graph_built" and not seen_graph:
            seen_graph = True
            n_nodes = len(ev.get("nodes") or [])
            markers.append({
                "id": f"m_{idx}_graph",
                "t_ms": round(t_ms, 1),
                "kind": "graph",
                "label": f"🕸 AST Graph ({n_nodes} nodes)",
                "turn_index": turn_idx,
                "target_selector": _MARKER_SELECTOR_MAP["graph"],
            })
        elif etype == "tool_call" and str(ev.get("name") or "") == "mem.search":
            q = str((ev.get("arguments") or {}).get("query") or "")[:28]
            markers.append({
                "id": f"m_{idx}_memsearch",
                "t_ms": round(t_ms, 1),
                "kind": "mem_search",
                "label": f"🔍 mem.search({q})" if q else "🔍 mem.search",
                "turn_index": turn_idx,
                "target_selector": _MARKER_SELECTOR_MAP["mem_search"],
            })
        elif etype == "kv_reload":
            markers.append({
                "id": f"m_{idx}_reload",
                "t_ms": round(t_ms, 1),
                "kind": "reload",
                "label": f"⚡ Reload {ev.get('elapsed_ms', 0)}ms",
                "turn_index": turn_idx,
                "target_selector": _MARKER_SELECTOR_MAP["reload"],
            })
        elif etype == "kv_offload":
            markers.append({
                "id": f"m_{idx}_offload",
                "t_ms": round(t_ms, 1),
                "kind": "offload",
                "label": f"↓ →RAM ({len(ev.get('ids') or [])}b)",
                "turn_index": turn_idx,
                "target_selector": _MARKER_SELECTOR_MAP["offload"],
            })
        elif etype == "memory_diff":
            rev = ev.get("revision", "")
            markers.append({
                "id": f"m_{idx}_w0",
                "t_ms": round(t_ms, 1),
                "kind": "memory_edit",
                "label": f"🧠 W0 Edit (rev {rev})",
                "turn_index": turn_idx,
                "target_selector": _MARKER_SELECTOR_MAP["memory_edit"],
            })
        elif etype == "done" and lane == "sprawl":
            ptok = int(ev.get("prompt_tokens") or 0)
            markers.append({
                "id": f"m_{idx}_sprawl",
                "t_ms": round(t_ms, 1),
                "kind": "sprawl",
                "label": f"💥 Sprawl T{turn_idx} ({ptok:,}t)",
                "turn_index": turn_idx,
                "target_selector": _MARKER_SELECTOR_MAP["sprawl"],
            })
        elif etype == "race_finish":
            rk = int(ev.get("rank") or 1)
            ws = float(ev.get("total_wall_s") or 0.0)
            markers.append({
                "id": f"m_{idx}_race_{lane}",
                "t_ms": round(t_ms, 1),
                "kind": "sprawl" if lane == "sprawl" else "memory_edit",
                "label": f"🏁 {lane.upper()} #{rk} ({ws:.1f}s)",
                "turn_index": turn_idx,
                "target_selector": _MARKER_SELECTOR_MAP["sprawl"] if lane == "sprawl" else '[data-director="lane-kvos"]',
            })
        elif etype == "grade_result":
            k_ok = bool((ev.get("kvos") or {}).get("passed"))
            markers.append({
                "id": f"m_{idx}_grade",
                "t_ms": round(t_ms, 1),
                "kind": "pytest",
                "label": "✅ pytest PASS" if k_ok else "🧪 pytest Graded",
                "turn_index": turn_idx,
                "target_selector": _MARKER_SELECTOR_MAP["pytest"],
            })
    return markers


class ArenaEngine:
    """Manages Dual-Lane Live Streaming Arena runs and real Flight Recorder traces."""

    def __init__(
        self,
        kernel: Any,
        *,
        traces_dir: Optional[Path | str] = None,
    ) -> None:
        self.kernel = kernel
        self._lock = threading.RLock()
        self.traces_dir = self._resolve_traces_dir(traces_dir)
        self.run_id: str = self._new_run_id()
        self.scenario_id: str = "custom"
        self.started_at: float = round(time.time(), 3)
        self._t0_perf: float = time.perf_counter()
        self.turn_counter: int = 0
        self.sprawl_messages: list[dict[str, str]] = []
        self.sprawl_pasted_files: set[str] = set()
        self.sprawl_since = (0, 0)  # see kernel.texts_so_far; the pasted files are sent again with every turn
        self.kvos_paged_turns: int = 0
        self.evicted_tokens_cumulative: int = 0
        self.last_sprawl_answer: str = ""
        self.last_kvos_answer: str = ""
        self.events: list[dict[str, Any]] = []
        self.index_captured: bool = False

    def _resolve_traces_dir(self, explicit: Optional[Path | str]) -> Path:
        if explicit is not None:
            p = Path(explicit).resolve(strict=False)
            p.mkdir(parents=True, exist_ok=True)
            return p
        env_dir = os.environ.get("KVLINK_ARENA_TRACES_DIR")
        if env_dir:
            p = Path(env_dir).resolve(strict=False)
            try:
                p.mkdir(parents=True, exist_ok=True)
                return p
            except OSError:
                pass
        fallback = self.kernel.state_dir / "arena_traces"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback

    @staticmethod
    def _new_run_id() -> str:
        return f"arena_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"

    def _now_t_ms(self) -> float:
        return round((time.perf_counter() - self._t0_perf) * 1000.0, 2)

    def _record_event(self, ev_type: str, payload: Mapping[str, Any], *, lane: Optional[str] = None) -> dict[str, Any]:
        with self._lock:
            rec: dict[str, Any] = {
                "type": ev_type,
                "t_ms": self._now_t_ms(),
                "turn_index": self.turn_counter,
            }
            if lane:
                rec["lane"] = lane
            for k, v in payload.items():
                if k not in ("type", "t_ms"):
                    rec[k] = v
            self.events.append(rec)
            return rec

    def _candidate_trace_dirs(self) -> list[Path]:
        dirs = [self.traces_dir]
        if DEFAULT_ARENA_TRACES_DIR not in dirs and DEFAULT_ARENA_TRACES_DIR.is_dir():
            dirs.append(DEFAULT_ARENA_TRACES_DIR)
        fallback = self.kernel.state_dir / "arena_traces"
        if fallback not in dirs and fallback.is_dir():
            dirs.append(fallback)
        return dirs

    def _trace_payload(self) -> dict[str, Any]:
        health = self.kernel.adapter.health()
        with self._lock:
            evs = copy.deepcopy(self.events)
            total_ms = max((float(e.get("t_ms") or 0.0) for e in evs), default=0.0)
            return {
                "schema_version": "kvlink_arena_trace_v1",
                "run_id": self.run_id,
                "scenario": self.scenario_id,
                "workspace": str(self.kernel.workspace_root),
                "workspace_name": self.kernel.workspace_root.name,
                "model_id": health.get("model_id") or "unknown",
                "adapter": health.get("adapter") or self.kernel.adapter.name,
                "helios_commit": health.get("commit") or health.get("version") or "live",
                "started_at": self.started_at,
                "total_ms": round(total_ms, 2),
                "turn_count": self.turn_counter,
                "max_tokens_floor": 65536,
                "markers": extract_trace_markers(evs),
                "events": evs,
            }

    def save_trace(self) -> Path:
        payload = self._trace_payload()
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.traces_dir / f"{self.run_id}.json"
        tmp = out_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, out_path)
        return out_path

    def list_traces(self, limit: int = 40) -> list[dict[str, Any]]:
        seen: set[str] = set()
        out: list[dict[str, Any]] = []
        files: list[Path] = []
        for d in self._candidate_trace_dirs():
            try:
                files.extend(d.glob("*.json"))
            except OSError:
                continue
        files.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0.0, reverse=True)
        for fp in files:
            rid = fp.stem
            if rid in seen or not _RUN_ID_RE.match(rid):
                continue
            seen.add(rid)
            try:
                raw = json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(raw, dict) or not isinstance(raw.get("events"), list):
                continue
            evs = raw["events"]
            markers = raw.get("markers") if isinstance(raw.get("markers"), list) else extract_trace_markers(evs)
            total_ms = float(raw.get("total_ms") or max((float(e.get("t_ms") or 0.0) for e in evs), default=0.0))
            inferred_turns = int(
                raw.get("turn_count")
                or len((raw.get("summary") or {}).get("turns") or [])
                or sum(1 for e in evs if e.get("type") in ("turn_start", "user_turn"))
            )
            out.append({
                "run_id": str(raw.get("run_id") or rid),
                "scenario": str(raw.get("scenario") or "sympy_3turn"),
                "workspace_name": str(raw.get("workspace_name") or ""),
                "model_id": str(raw.get("model_id") or ""),
                "helios_commit": str(raw.get("helios_commit") or ""),
                "started_at": raw.get("started_at"),
                "total_ms": round(total_ms, 2),
                "turn_count": inferred_turns,
                "event_count": len(evs),
                "marker_count": len(markers),
                "max_tokens_floor": int(raw.get("max_tokens_floor") or 65536),
            })
            if len(out) >= limit:
                break
        return out

    def load_trace(self, run_id: str) -> dict[str, Any]:
        rid = str(run_id or "").strip()
        if rid.endswith(".json"):
            rid = rid[:-5]
        if not rid or not _RUN_ID_RE.match(rid):
            raise ValueError(f"Invalid trace run_id: {run_id!r}")
        for d in self._candidate_trace_dirs():
            cand = (d / f"{rid}.json").resolve(strict=False)
            if cand.is_file() and cand.is_relative_to(d.resolve(strict=False)):
                data = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("events"), list):
                    if not data.get("markers"):
                        data["markers"] = extract_trace_markers(data["events"])
                    if "total_ms" not in data:
                        data["total_ms"] = round(
                            max((float(e.get("t_ms") or 0.0) for e in data["events"]), default=0.0),
                            2,
                        )
                    return data
        raise FileNotFoundError(f"Arena trace not found: {rid}")

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "ok": True,
                "run_id": self.run_id,
                "scenario": self.scenario_id,
                "turn_count": self.turn_counter,
                "autonomous_kv_os": bool(self.kernel.autonomous_kv_os),
                "auto_page_turns": bool(self.kernel.auto_page_turns),
                "evicted_tokens_cumulative": self.evicted_tokens_cumulative,
                "kvos_paged_turns": self.kvos_paged_turns,
                "working_memory": self.kernel.working_memory.snapshot(),
                "scenarios": ARENA_PRESET_SCENARIOS,
                "traces": self.list_traces(limit=25),
                "event_count": len(self.events),
            }

    def reset(
        self,
        *,
        scenario: Optional[str] = None,
        autonomous_kv_os: Optional[bool] = None,
    ) -> dict[str, Any]:
        with self._lock:
            self.run_id = self._new_run_id()
            self.scenario_id = str(scenario or "custom").strip() or "custom"
            self.started_at = round(time.time(), 3)
            self._t0_perf = time.perf_counter()
            self.turn_counter = 0
            self.sprawl_messages = []
            self.sprawl_pasted_files = set()
            self.sprawl_since = self.kernel.texts_so_far()
            self.kvos_paged_turns = 0
            self.evicted_tokens_cumulative = 0
            self.last_sprawl_answer = ""
            self.last_kvos_answer = ""
            self.events = []
            self.index_captured = False
        self.kernel.working_memory.reset()
        with self.kernel._lock:
            self.kernel.active_bricks = [b for b in self.kernel.active_bricks if b.get("id") != "w0_working_memory"]
            if autonomous_kv_os is not None:
                self.kernel.autonomous_kv_os = bool(autonomous_kv_os)
        self.kernel.emit("state_sync", {"reason": "arena_reset", "run_id": self.run_id})
        return self.get_state()

    def capture_index_snapshot(self, *, max_files: Optional[int] = None, paths: Optional[Sequence[str]] = None) -> list[dict[str, Any]]:
        """Capture real file indexing & AST dependency graph build events (Turn 0 Flight Recorder)."""
        t_start = time.perf_counter()
        emitted: list[dict[str, Any]] = []
        if paths:
            rel_list = [str(p).strip().lstrip("/") for p in paths if str(p).strip()]
        else:
            rel_list = [f["path"] for f in self.kernel.list_files(actor="human", limit=max_files)]

        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []
        py_mod_map: dict[str, str] = {}
        raw_imports: list[tuple[str, str]] = []

        iter_files = rel_list[:max_files] if (max_files is not None and max_files > 0) else rel_list
        for rel in iter_files:
            mode, _, resolved, rel_posix = self.kernel.guardrails.evaluate_path_mode(rel)
            if resolved is None or mode == "deny" or not resolved.is_file():
                continue
            t_f = time.perf_counter()
            try:
                txt = resolved.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            classes: list[str] = []
            funcs: list[str] = []
            imps: list[str] = []
            if rel_posix.endswith(".py"):
                mod = rel_posix[:-3].replace("/", ".")
                py_mod_map[mod] = rel_posix
                py_mod_map[resolved.stem] = rel_posix
                try:
                    tree = ast.parse(txt)
                    for node in ast.walk(tree):
                        if isinstance(node, ast.ClassDef):
                            classes.append(node.name)
                        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            funcs.append(node.name)
                        elif isinstance(node, ast.Import):
                            for al in node.names:
                                imps.append(al.name)
                        elif isinstance(node, ast.ImportFrom) and node.module:
                            imps.append(node.module)
                except SyntaxError:
                    pass
                for imp in imps:
                    raw_imports.append((rel_posix, imp))
            parse_ms = round((time.perf_counter() - t_f) * 1000.0, 2)
            toks = estimate_tokens(txt)
            brick = self.kernel._find_brick_by_path(rel_posix)
            residency = (
                str(brick.get("residency") or "TEXT_ONLY")
                if brick is not None
                else ("RAM_WARM" if any(v.get("file") == rel_posix and v.get("residency") == "RAM_WARM" for v in self.kernel.vault_bricks.values()) else "INDEXED")
            )
            nodes.append({
                "id": f"file:{rel_posix}",
                "path": rel_posix,
                "label": resolved.name,
                "tokens": toks,
                "residency": residency,
                "classes": classes[:8],
                "functions": funcs[:12],
            })
            emitted.append(
                self._record_event("file_indexed", {
                    "path": rel_posix,
                    "chars": len(txt),
                    "tokens": toks,
                    "classes": classes[:8],
                    "functions": funcs[:12],
                    "imports": sorted(set(imps))[:12],
                    "parse_ms": parse_ms,
                    "residency": residency,
                })
            )

        seen_edges: set[tuple[str, str]] = set()
        for src, imp in raw_imports:
            dst = py_mod_map.get(imp) or py_mod_map.get(imp.split(".")[-1])
            if dst and dst != src and (src, dst) not in seen_edges:
                seen_edges.add((src, dst))
                edges.append({"src": f"file:{src}", "dst": f"file:{dst}", "rel": "imports"})

        emitted.append(
            self._record_event("graph_built", {
                "nodes": nodes,
                "edges": edges,
                "file_count": len(nodes),
                "edge_count": len(edges),
                "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
            })
        )
        with self._lock:
            self.index_captured = True
        try:
            self.save_trace()
        except Exception:
            pass
        return emitted

    def _build_rack_snapshot(self, *, compose_ms: float = 0.0, mounted_delta: Optional[list[dict[str, Any]]] = None, offloaded_delta: Optional[list[dict[str, Any]]] = None, evicted_delta: Optional[list[dict[str, Any]]] = None) -> dict[str, Any]:
        with self.kernel._lock:
            active_list = [
                {
                    "id": b["id"],
                    "title": b.get("title") or b["id"],
                    "file": b.get("file"),
                    "tier": b.get("tier", "T1"),
                    "tokens": int(b.get("tokens") or 0),
                    "residency": b.get("residency") or "TEXT_ONLY",
                    "source": b.get("last_mount_source") or "vram_hit",
                    "reload_ms": b.get("last_reload_ms"),
                }
                for b in self.kernel.active_bricks
            ]
            ram_warm_list = [
                {
                    "id": b["id"],
                    "title": b.get("title") or b["id"],
                    "file": b.get("file"),
                    "tier": "RAM_WARM",
                    "tokens": int(b.get("tokens") or 0),
                    "residency": b.get("residency") or "RAM_WARM",
                }
                for b in self.kernel.vault_bricks.values()
                if b.get("residency") in ("RAM_WARM", "NVME_COLD")
            ]
        active_tokens = sum(int(b["tokens"]) for b in active_list)
        return {
            "mounted": mounted_delta or [],
            "kept": active_list,
            "ram_warm": ram_warm_list,
            "offloaded": offloaded_delta or [],
            "evicted": evicted_delta or [],
            "paged_turns": self.kvos_paged_turns,
            "active_tokens": active_tokens,
            "evicted_tokens_cumulative": self.evicted_tokens_cumulative,
            "compose_ms": round(float(compose_ms), 2),
        }

    def stream_turn(
        self,
        message: str,
        *,
        mount_files: Optional[Sequence[str]] = None,
        offload_ids: Optional[Sequence[str]] = None,
        reload_ids: Optional[Sequence[str]] = None,
        evict_ids: Optional[Sequence[str]] = None,
        autonomous_kv_os: Optional[bool] = None,
        max_tokens: int = 262144,
        view: Optional[CallerView] = None,
        session_id: Optional[str] = None,
        execution_mode: str = "sequential",
        counterbalance: bool = False,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Run both lanes (Left: Classic Flat Chat, Right: KVDeck KV-as-RAM) with isolated sessions & honest execution order."""
        _until_the_end = self.kernel.local_work.begin("a comparison is running")
        eff_max_tokens = enforce_thinking_max_tokens(max_tokens)
        eff_exec = "parallel" if str(execution_mode or "sequential").strip().lower() == "parallel" else "sequential"
        msg = as_typed(message)
        if not msg:
            yield ("error", {"error": "Arena message is required"})
            yield ("done", {"ok": False})
            return

        if autonomous_kv_os is not None:
            self.kernel.autonomous_kv_os = bool(autonomous_kv_os)

        if not self.index_captured:
            for ev in self.capture_index_snapshot(paths=mount_files or None):
                yield (ev["type"], ev)

        with self._lock:
            self.turn_counter += 1
            turn_idx = self.turn_counter

        user_ev = self._record_event("user_turn", {"turn_index": turn_idx, "message": msg})
        yield ("user_turn", user_ev)

        # Apply any explicit manual rack actions BEFORE spawning the concurrent lanes
        mounted_delta: list[dict[str, Any]] = []
        offloaded_delta: list[dict[str, Any]] = []
        evicted_delta: list[dict[str, Any]] = []

        if offload_ids:
            try:
                ores = self.kernel.apply_ids(action="offload", ids=list(offload_ids), target="ram", immutable=True, actor="human")
                off_ms = float((ores.get("offload") or {}).get("elapsed_ms") or 0.0)
                gone_ids = [i for i in offload_ids if i not in (ores.get("stayed") or ())]
                for oid in gone_ids:
                    vb = self.kernel.vault_bricks.get(oid)
                    toks = int((vb or {}).get("tokens") or 0)
                    self.evicted_tokens_cumulative += toks
                    offloaded_delta.append({"id": oid, "tokens": toks, "offload_ms": round(off_ms, 2)})
                ev = self._record_event("kv_offload", {"ids": gone_ids, "target": "ram", "elapsed_ms": round(off_ms, 2)}, lane="kvos")
                yield ("kv_offload", ev)
            except Exception:
                pass

        if evict_ids:
            for eid in evict_ids:
                try:
                    ab = next((b for b in self.kernel.active_bricks if b["id"] == eid), None)
                    toks = int((ab or {}).get("tokens") or 0)
                    self.kernel.evict_brick(eid, actor="human", exact_only=True)
                    self.evicted_tokens_cumulative += toks
                    evicted_delta.append({"id": eid, "tokens": toks})
                except Exception:
                    continue

        if reload_ids:
            for rid in reload_ids:
                try:
                    rres = self.kernel.mount_entity(rid, tier="T1", actor="human")
                    rel_ms = float((rres.get("brick") or {}).get("last_reload_ms") or 0.0)
                    mounted_delta.append({"id": rid, "source": "ram_reload", "ms": round(rel_ms, 2)})
                    ev = self._record_event("kv_reload", {"brick_id": rid, "elapsed_ms": round(rel_ms, 2), "source": "ram_reload"}, lane="kvos")
                    yield ("kv_reload", ev)
                except Exception:
                    continue

        since = self.kernel.texts_so_far()
        pasted_file_blocks: list[str] = []
        for rel in mount_files or ():
            try:
                finfo = self.kernel.read_file(str(rel), actor="human")
                if rel not in self.sprawl_pasted_files and self.kernel.model_may_see(finfo["path"], content=finfo["content"]):
                    self.sprawl_pasted_files.add(str(rel))
                    text = self.kernel.text_for_model(finfo["path"], actor="human")[0]
                    pasted_file_blocks.append(f"### FILE: {shown_name(finfo['path'])}\n{text}\n")
                mres = self.kernel.mount_file(str(rel), tier="T1", actor="human")
                mounted_delta.append({
                    "id": mres["brick"]["id"],
                    "path": finfo["path"],
                    "tokens": int(mres["brick"].get("tokens") or 0),
                    "source": "cold_extract",
                    "ms": 0.0,
                })
            except Exception:
                continue

        rack_ev = self._record_event(
            "rack_diff",
            self._build_rack_snapshot(
                mounted_delta=mounted_delta,
                offloaded_delta=offloaded_delta,
                evicted_delta=evicted_delta,
            ),
            lane="kvos",
        )
        yield ("rack_diff", rack_ev)

        health = self.kernel.adapter.health()
        if not health.get("live"):
            err_ev = self._record_event("error", {"error": f"Backend ({self.kernel.adapter.name}) offline: {health.get('error', 'unreachable')}"})
            yield ("error", err_ev)
            yield ("done", {"ok": False})
            return

        model_id = str(health.get("model_id") or "qwen4")

        # Build Left (Standard Append-Only Chat) monolithic messages[]
        sprawl_user_text = ("\n".join(pasted_file_blocks) + "\n" + msg) if pasted_file_blocks else msg
        with self._lock:
            if not self.sprawl_messages:
                self.sprawl_since = since
                self.sprawl_messages.append({
                    "role": "system",
                    "content": "You are a helpful software engineering assistant. Answer accurately based on the files and conversation history provided.",
                })
            self.sprawl_messages.append({"role": "user", "content": sprawl_user_text})
            sprawl_msgs_snap = copy.deepcopy(self.sprawl_messages)

        out_q: queue.Queue[Optional[tuple[str, dict[str, Any]]]] = queue.Queue()
        sprawl_acc: list[str] = []
        kvos_acc: list[str] = []
        turn_tag = f"{session_id or 'arena'}_{turn_idx}_{uuid.uuid4().hex[:6]}"
        sprawl_sid = f"{turn_tag}_sprawl"
        kvos_sid = f"{turn_tag}_kvos"
        parent_scope = self.kernel.get_session(session_id, create=True) if session_id is not None else None
        sprawl_scope = self.kernel.create_session(sprawl_sid, context_mode="legacy", auto_page_turns=False)
        kvos_scope = self.kernel.create_session(kvos_sid, context_mode="kv_os", auto_page_turns=True, thread_id="thr_arena_kvos")

        # Codex Astra P1.16: pin independent immutable workspace manifests & cache namespaces BEFORE execution!
        base_manifest = build_immutable_workspace_manifest(
            self.kernel,
            view=view,
            files=mount_files or (),
        )
        sprawl_manifest = copy.deepcopy(base_manifest)
        kvos_manifest = copy.deepcopy(base_manifest)
        lane_order = (
            ["kvos", "sprawl"]
            if (eff_exec == "sequential" and counterbalance and (turn_idx % 2 == 0))
            else ["sprawl", "kvos"]
        )
        isolation_receipt = build_comparison_isolation_receipt(
            comparison_id=f"{self.run_id}_t{turn_idx}",
            execution_mode=eff_exec,
            lane_order=lane_order,
            sprawl_session_id=sprawl_sid,
            kvos_session_id=kvos_sid,
            sprawl_manifest=sprawl_manifest,
            kvos_manifest=kvos_manifest,
            adapter_supports_cache_isolation=True,
        )
        lane_execution_timestamps: dict[str, dict[str, float]] = {}

        def _lane_cancelled(lane_scope: Any) -> bool:
            return bool(
                lane_scope.is_cancelled
                or (parent_scope is not None and parent_scope.is_cancelled)
            )

        def _run_sprawl() -> None:
            t_s0 = time.perf_counter()
            try:
                est_ptok = sum(estimate_tokens(m.get("content", "")) for m in sprawl_msgs_snap)
                sent_ttft = False
                captured_ttft_ms = None
                for ev in self.kernel.send_to_model(
                    self.kernel.adapter, self.kernel.model_view(), self.sprawl_pasted_files, since=self.sprawl_since,
                    model_id=model_id,
                    messages=sprawl_msgs_snap,
                    checkpoint_id=None,
                    tail_only=False,
                    max_tokens=eff_max_tokens,
                ):
                    if _lane_cancelled(sprawl_scope):
                        out_q.put(("cancelled", self._record_event("cancelled", {"session_id": sprawl_sid}, lane="sprawl")))
                        out_q.put(("done", self._record_event("done", {"ok": False, "cancelled": True, "session_id": sprawl_sid}, lane="sprawl")))
                        return
                    et = ev.get("type")
                    if et == "ttft":
                        if ev.get("ttft_ms") is not None:
                            captured_ttft_ms = ev.get("ttft_ms")
                        if not sent_ttft:
                            sent_ttft = True
                            out_q.put(("ttft", self._record_event("ttft", {"ttft_ms": captured_ttft_ms, "prompt_tokens": est_ptok}, lane="sprawl")))
                    elif et == "think":
                        if not sent_ttft:
                            sent_ttft = True
                            if ev.get("ttft_ms") is not None:
                                captured_ttft_ms = ev.get("ttft_ms")
                            out_q.put(("ttft", self._record_event("ttft", {"ttft_ms": captured_ttft_ms, "prompt_tokens": est_ptok}, lane="sprawl")))
                        out_q.put(("think", self._record_event("think", {"delta": ev.get("delta", "")}, lane="sprawl")))
                    elif et == "content":
                        if not sent_ttft:
                            sent_ttft = True
                            if ev.get("ttft_ms") is not None:
                                captured_ttft_ms = ev.get("ttft_ms")
                            out_q.put(("ttft", self._record_event("ttft", {"ttft_ms": captured_ttft_ms, "prompt_tokens": est_ptok}, lane="sprawl")))
                        delta = str(ev.get("delta") or "")
                        sprawl_acc.append(delta)
                        out_q.put(("content", self._record_event("content", {"delta": delta}, lane="sprawl")))
                    elif et == "entropy":
                        out_q.put(("entropy", self._record_event("entropy", {"h20": ev.get("h20"), "h_top20": ev.get("h_top20", ev.get("h20"))}, lane="sprawl")))
                    elif et == "loop_telemetry":
                        out_q.put(("loop_telemetry", self._record_event("loop_telemetry", {k: v for k, v in ev.items() if k != "type"}, lane="sprawl")))
                    elif et == "done":
                        ans = "".join(sprawl_acc)
                        with self._lock:
                            self.sprawl_messages.append({"role": "assistant", "content": ans})
                            self.last_sprawl_answer = ans
                        done_ttft = ev.get("ttft_ms") if ev.get("ttft_ms") is not None else captured_ttft_ms
                        done_rec = self._record_event("done", {
                            "ok": True,
                            "ttft_ms": done_ttft,
                            "wall_s": ev.get("wall_s"),
                            "prompt_tokens": int(ev.get("prompt_tokens") or est_ptok),
                            "cached_tokens": ev.get("cached_tokens"),
                            "completion_tokens": int(ev.get("completion_tokens") or 0),
                            "decode_tps": float(ev.get("decode_tps") or 0.0),
                            "cutoff": bool(ev.get("cutoff", False)),
                            "max_tokens": eff_max_tokens,
                            "p_loop": ev.get("p_loop"),
                            "h_top20": ev.get("h_top20"),
                            "wait_governor_applied": int(ev.get("wait_governor_applied") or 0),
                            "wait_governor_spared_high_conf": int(ev.get("wait_governor_spared_high_conf") or 0),
                            "phase1_nov8_hits": int(ev.get("phase1_nov8_hits") or 0),
                            "phase1_nov8_window": int(ev.get("phase1_nov8_window") or 12),
                            "kvlink_loop": ev.get("kvlink_loop"),
                        }, lane="sprawl")
                        out_q.put(("done", done_rec))
            except BrokeOff as exc:
                delta = f"\n\n{exc}" if sprawl_acc else str(exc)
                sprawl_acc.append(delta)
                with self._lock:
                    self.last_sprawl_answer = "".join(sprawl_acc)
                    self.sprawl_messages.append({"role": "assistant", "content": self.last_sprawl_answer})
                out_q.put(("content", self._record_event("content", {"delta": delta}, lane="sprawl")))
                out_q.put(("done", self._record_event("done", {"ok": False, "broke_off": str(exc)}, lane="sprawl")))
            except Exception as exc:
                out_q.put(("error", self._record_event("error", {"error": str(exc)}, lane="sprawl")))
            finally:
                lane_execution_timestamps["sprawl"] = {"start_s": t_s0, "end_s": time.perf_counter()}
                out_q.put(None)

        def _run_kvos() -> None:
            t_k0 = time.perf_counter()
            try:
                for ev_name, payload in self.kernel.stream_chat(
                    message=msg,
                    thread_id="thr_arena_kvos",
                    enable_tools=True,
                    max_tokens=eff_max_tokens,
                    view=view,
                    context_mode="kv_os",
                    session_id=kvos_sid,
                    auto_page_turns=True,
                ):
                    if _lane_cancelled(kvos_scope):
                        kvos_scope.cancel("parent_cancelled")
                    if ev_name == "mount":
                        r_ev = self._record_event(
                            "rack_diff",
                            self._build_rack_snapshot(compose_ms=float(payload.get("compose_ms") or 0.0)),
                            lane="kvos",
                        )
                        out_q.put(("rack_diff", r_ev))
                    elif ev_name in ("tool_call", "tool_result"):
                        rec = self._record_event(ev_name, payload, lane="kvos")
                        out_q.put((ev_name, rec))
                        if ev_name == "tool_result" and payload.get("tool_name") in ("kv.update_memory", "kv.commit_turn") and isinstance(payload.get("result"), dict):
                            m_ev = self._record_event("memory_diff", payload["result"], lane="kvos")
                            out_q.put(("memory_diff", m_ev))
                    elif ev_name == "think":
                        out_q.put(("think", self._record_event("think", {"delta": payload.get("delta", "")}, lane="kvos")))
                    elif ev_name == "content":
                        delta = str(payload.get("delta") or "")
                        kvos_acc.append(delta)
                        out_q.put(("content", self._record_event("content", {"delta": delta}, lane="kvos")))
                    elif ev_name == "entropy":
                        out_q.put(("entropy", self._record_event("entropy", payload, lane="kvos")))
                    elif ev_name == "loop_telemetry":
                        out_q.put(("loop_telemetry", self._record_event("loop_telemetry", payload, lane="kvos")))
                    elif ev_name == "cancelled":
                        out_q.put(("cancelled", self._record_event("cancelled", payload, lane="kvos")))
                    elif ev_name == "done":
                        raw_kvos_ans = "".join(kvos_acc)
                        clean_ans, kv_commit_obj = parse_kv_commit_block(raw_kvos_ans)
                        turn_obj = payload.get("turn") if isinstance(payload.get("turn"), dict) else {}
                        receipt_obj = turn_obj.get("receipt") if isinstance(turn_obj.get("receipt"), dict) else {}
                        stats = payload.get("stats") if isinstance(payload.get("stats"), dict) else (receipt_obj or payload)
                        raw_turn_toks = int(stats.get("prompt_tokens") or 0) + int(stats.get("completion_tokens") or 0)
                        with self._lock:
                            self.last_kvos_answer = clean_ans
                            if turn_idx > 1:
                                self.kvos_paged_turns += 1
                        if kv_commit_obj and not receipt_obj.get("broke_off"):
                            commit_res = self.kernel.commit_turn(
                                turn_index=turn_idx,
                                turn_summary=str(kv_commit_obj.get("turn_summary") or ""),
                                keep_facts=kv_commit_obj.get("keep_facts") or (),
                                ruled_out=kv_commit_obj.get("ruled_out") or (),
                                open_questions=kv_commit_obj.get("open_questions") or (),
                                call_graph_links=kv_commit_obj.get("call_graph_links") or (),
                                brick_ops=kv_commit_obj.get("brick_ops") if isinstance(kv_commit_obj.get("brick_ops"), Mapping) else None,
                                raw_turn_tokens=raw_turn_toks,
                                authored_by="model",
                                actor="agent",
                            )
                            m_ev = self._record_event("memory_diff", commit_res, lane="kvos")
                            out_q.put(("memory_diff", m_ev))
                        d_ev = self._record_event("done", {
                            "ok": bool(payload.get("ok", True)),
                            "cancelled": bool(payload.get("cancelled", False)),
                            "ttft_ms": stats.get("ttft_ms"),
                            "wall_s": stats.get("wall_s"),
                            "prompt_tokens": int(stats.get("prompt_tokens") or 0),
                            "cached_tokens": stats.get("cached_tokens"),
                            "completion_tokens": int(stats.get("completion_tokens") or 0),
                            "decode_tps": float(stats.get("decode_tps") or 0.0),
                            "cutoff": bool(stats.get("cutoff", False)),
                            "max_tokens": eff_max_tokens,
                            "paged_out": bool(turn_obj.get("paged_out", True)),
                            "p_loop": stats.get("p_loop"),
                            "h_top20": stats.get("h_top20"),
                            "wait_governor_applied": int(stats.get("wait_governor_applied") or 0),
                            "wait_governor_spared_high_conf": int(stats.get("wait_governor_spared_high_conf") or 0),
                            "phase1_nov8_hits": int(stats.get("phase1_nov8_hits") or 0),
                            "phase1_nov8_window": int(stats.get("phase1_nov8_window") or 12),
                            "kvlink_loop": stats.get("kvlink_loop"),
                        }, lane="kvos")
                        out_q.put(("done", d_ev))
                    elif ev_name == "error":
                        out_q.put(("error", self._record_event("error", payload, lane="kvos")))
            except Exception as exc:
                out_q.put(("error", self._record_event("error", {"error": str(exc)}, lane="kvos")))
            finally:
                lane_execution_timestamps["kvos"] = {"start_s": t_k0, "end_s": time.perf_counter()}
                out_q.put(None)

        try:
            if eff_exec == "sequential":
                # Single-GPU fairness: execute one lane completely before starting the second!
                runners = {"sprawl": _run_sprawl, "kvos": _run_kvos}
                for lane_name in lane_order:
                    t_lane = threading.Thread(target=runners[lane_name], daemon=True)
                    t_lane.start()
                    while True:
                        item = out_q.get()
                        if item is None:
                            break
                        yield item
                    t_lane.join(timeout=2.0)
            else:
                t_left = threading.Thread(target=_run_sprawl, daemon=True)
                t_right = threading.Thread(target=_run_kvos, daemon=True)
                t_left.start()
                t_right.start()
                try:
                    finished = 0
                    while finished < 2:
                        item = out_q.get()
                        if item is None:
                            finished += 1
                            continue
                        yield item
                finally:
                    t_left.join(timeout=2.0)
                    t_right.join(timeout=2.0)
        finally:
            self.kernel.close_session(sprawl_sid)
            self.kernel.close_session(kvos_sid)

        # Verify actual non-overlap when sequential
        if eff_exec == "sequential" and "sprawl" in lane_execution_timestamps and "kvos" in lane_execution_timestamps:
            first_l, second_l = lane_order[0], lane_order[1]
            non_overlapping = (
                lane_execution_timestamps[first_l]["end_s"]
                <= lane_execution_timestamps[second_l]["start_s"] + 1e-3
            )
            isolation_receipt["verified_non_overlapping"] = bool(non_overlapping)
        else:
            isolation_receipt["verified_non_overlapping"] = False

        try:
            trace_path = self.save_trace()
        except Exception:
            trace_path = None

        yield ("arena_turn_complete", {
            "ok": True,
            "run_id": self.run_id,
            "turn_index": turn_idx,
            "execution_mode": eff_exec,
            "execution_order": isolation_receipt["execution_order"],
            "lane_order": list(lane_order),
            "single_gpu_fairness": isolation_receipt["single_gpu_fairness"],
            "isolation": isolation_receipt,
            "trace_saved": trace_path is not None,
            "markers": extract_trace_markers(self.events),
        })

    def run_matched_comparison(
        self,
        message: str,
        *,
        mount_files: Optional[Sequence[str]] = None,
        max_tokens: int = 262144,
        view: Optional[CallerView] = None,
        session_id: Optional[str] = None,
        execution_mode: str = "sequential",
        counterbalance: bool = False,
    ) -> dict[str, Any]:
        """Execute a complete matched comparison (Classic Flat Chat vs KVDeck KV-as-RAM) and return structured receipts."""
        lane_done: dict[str, dict[str, Any]] = {}
        lane_text: dict[str, list[str]] = {"sprawl": [], "kvos": []}
        complete_meta: dict[str, Any] = {}
        errors: list[dict[str, Any]] = []
        for ev_name, payload in self.stream_turn(
            message,
            mount_files=mount_files,
            max_tokens=max_tokens,
            view=view,
            session_id=session_id,
            execution_mode=execution_mode,
            counterbalance=counterbalance,
        ):
            lane = str(payload.get("lane") or "")
            if ev_name == "content" and lane in lane_text:
                lane_text[lane].append(str(payload.get("delta") or ""))
            elif ev_name == "done" and lane in ("sprawl", "kvos"):
                lane_done[lane] = dict(payload)
            elif ev_name == "error":
                errors.append(dict(payload))
            elif ev_name == "arena_turn_complete":
                complete_meta = dict(payload)

        return {
            "ok": len(errors) == 0 and bool(complete_meta.get("ok", False)),
            "schema": "kvdeck.compare.result.v1",
            "run_id": complete_meta.get("run_id", self.run_id),
            "turn_index": complete_meta.get("turn_index", self.turn_counter),
            "execution_mode": complete_meta.get("execution_mode", execution_mode),
            "execution_order": complete_meta.get("execution_order", "sequential_no_contention"),
            "lane_order": complete_meta.get("lane_order", ["sprawl", "kvos"]),
            "single_gpu_fairness": bool(complete_meta.get("single_gpu_fairness", True)),
            "isolation": complete_meta.get("isolation"),
            "lanes": {
                "legacy_flat": {
                    "answer": "".join(lane_text["sprawl"]),
                    "receipt": lane_done.get("sprawl") or {},
                },
                "kv_os": {
                    "answer": "".join(lane_text["kvos"]),
                    "receipt": lane_done.get("kvos") or {},
                },
            },
            "errors": errors,
        }

    def stream_race(
        self,
        *,
        turns: Optional[Sequence[Mapping[str, Any]]] = None,
        scenario: Optional[str] = None,
        autonomous_kv_os: Optional[bool] = None,
        max_tokens: int = 262144,
        reset_before: bool = True,
        view: Optional[CallerView] = None,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """TRUE FULL-SPEED UNSYNCHRONIZED RACE (`Wave U4.1`, Dylan #177 feedback).

        Runs `sprawl` (Left) and `kvos` (Right) as TWO completely independent concurrent
        pipelines across all turns `1..N` with ZERO inter-turn synchronization barriers,
        emitting `race_finish` (`rank: 1 | 2`, `total_wall_s`) the instant each lane crosses
        its finish line on the real wall-clock.
        """
        _until_the_end = self.kernel.local_work.begin("a comparison is running")
        eff_max_tokens = enforce_thinking_max_tokens(max_tokens)
        eff_turns: list[dict[str, Any]] = []
        if turns:
            for idx, item in enumerate(turns, start=1):
                if isinstance(item, Mapping):
                    p = str(item.get("prompt") or item.get("message") or "").strip()
                    if p:
                        eff_turns.append({
                            "turn_index": int(item.get("turn") or item.get("turn_index") or idx),
                            "prompt": p,
                            "short_title": str(item.get("label") or item.get("short_title") or f"Turn {idx}"),
                            "task_id": str(item.get("task_id") or ""),
                            "subsystem": str(item.get("subsystem") or ""),
                            "mount_files": list(item.get("mount_files") or []),
                        })
        elif scenario:
            sc = next((s for s in ARENA_PRESET_SCENARIOS if s["id"] == scenario), None)
            if sc:
                for idx, item in enumerate(sc.get("turns") or [], start=1):
                    eff_turns.append({
                        "turn_index": idx,
                        "prompt": str(item.get("prompt") or ""),
                        "short_title": str(item.get("label") or f"Turn {idx}"),
                        "task_id": str(item.get("task_id") or ""),
                        "subsystem": str(item.get("subsystem") or ""),
                        "mount_files": list(item.get("mount_files") or []),
                    })
        if not eff_turns:
            raise ValueError("stream_race requires at least one turn (or a valid preset scenario)")

        if reset_before:
            self.reset(scenario=scenario or "race", autonomous_kv_os=autonomous_kv_os)
        elif autonomous_kv_os is not None:
            with self.kernel._lock:
                self.kernel.autonomous_kv_os = bool(autonomous_kv_os)

        if not self.index_captured:
            for ev in self.capture_index_snapshot():
                yield (str(ev["type"]), ev)

        health = self.kernel.adapter.health()
        if not health.get("live"):
            err_ev = self._record_event("error", {"error": f"Backend ({self.kernel.adapter.name}) offline: {health.get('error', 'unreachable')}"})
            yield ("error", err_ev)
            yield ("done", {"ok": False})
            return

        model_id = str(health.get("model_id") or "qwen4")
        t_race_start = time.perf_counter()
        out_q: queue.Queue[Optional[tuple[str, dict[str, Any]]]] = queue.Queue()
        finish_lock = threading.Lock()
        finish_order: list[dict[str, Any]] = []

        def _record_lane_finish(lane_name: str) -> None:
            wall_s = round(time.perf_counter() - t_race_start, 2)
            with finish_lock:
                rank = len(finish_order) + 1
                rec = self._record_event("race_finish", {
                    "rank": rank,
                    "finish_t_ms": self._now_t_ms(),
                    "total_wall_s": wall_s,
                    "turns_completed": len(eff_turns),
                }, lane=lane_name)
                finish_order.append({
                    "lane": lane_name,
                    "rank": rank,
                    "finish_t_ms": rec["t_ms"],
                    "total_wall_s": wall_s,
                })
            out_q.put(("race_finish", rec))

        def _run_sprawl_pipeline() -> None:
            try:
                since = self.kernel.texts_so_far()
                sprawl_msgs: list[dict[str, Any]] = [{
                    "role": "system",
                    "content": "You are a helpful software engineering assistant. Answer accurately based on the files and conversation history provided.",
                }]
                pasted_files: set[str] = set()
                for tspec in eff_turns:
                    tidx = int(tspec["turn_index"])
                    ts_ev = self._record_event("turn_start", {
                        "turn_index": tidx,
                        "task_id": tspec["task_id"],
                        "subsystem": tspec["subsystem"],
                        "short_title": tspec["short_title"],
                        "message": tspec["prompt"],
                    }, lane="sprawl")
                    out_q.put(("turn_start", ts_ev))

                    blocks: list[str] = []
                    for rel in tspec.get("mount_files") or []:
                        if rel in pasted_files:
                            continue
                        try:
                            txt, rel_posix = self.kernel.read_for_model(rel)
                            pasted_files.add(rel_posix)
                            blocks.append(f"### FILE: {shown_name(rel_posix)}\n{txt}\n")
                        except Exception:
                            pass
                    user_text = ("\n".join(blocks) + "\n" + tspec["prompt"]) if blocks else tspec["prompt"]
                    sprawl_msgs.append({"role": "user", "content": user_text})
                    est_ptok = sum(estimate_tokens(m.get("content", "")) for m in sprawl_msgs)

                    sent_ttft = False
                    captured_ttft_ms = None
                    ans_acc: list[str] = []
                    for ev in self.kernel.send_to_model(
                        self.kernel.adapter, self.kernel.model_view(), pasted_files, since=since,
                        model_id=model_id,
                        messages=copy.deepcopy(sprawl_msgs),
                        checkpoint_id=None,
                        tail_only=False,
                        max_tokens=eff_max_tokens,
                    ):
                        et = ev.get("type")
                        if et == "ttft":
                            if ev.get("ttft_ms") is not None:
                                captured_ttft_ms = ev.get("ttft_ms")
                            if not sent_ttft:
                                sent_ttft = True
                                out_q.put(("ttft", self._record_event("ttft", {"turn_index": tidx, "ttft_ms": captured_ttft_ms, "prompt_tokens": est_ptok}, lane="sprawl")))
                        elif et == "think":
                            if not sent_ttft:
                                sent_ttft = True
                                if ev.get("ttft_ms") is not None:
                                    captured_ttft_ms = ev.get("ttft_ms")
                                out_q.put(("ttft", self._record_event("ttft", {"turn_index": tidx, "ttft_ms": captured_ttft_ms, "prompt_tokens": est_ptok}, lane="sprawl")))
                            out_q.put(("think", self._record_event("think", {"turn_index": tidx, "delta": ev.get("delta", "")}, lane="sprawl")))
                        elif et == "content":
                            if not sent_ttft:
                                sent_ttft = True
                                if ev.get("ttft_ms") is not None:
                                    captured_ttft_ms = ev.get("ttft_ms")
                                out_q.put(("ttft", self._record_event("ttft", {"turn_index": tidx, "ttft_ms": captured_ttft_ms, "prompt_tokens": est_ptok}, lane="sprawl")))
                            delta = str(ev.get("delta") or "")
                            ans_acc.append(delta)
                            out_q.put(("content", self._record_event("content", {"turn_index": tidx, "delta": delta}, lane="sprawl")))
                        elif et == "entropy":
                            out_q.put(("entropy", self._record_event("entropy", {"turn_index": tidx, "h20": ev.get("h20"), "h_top20": ev.get("h_top20", ev.get("h20"))}, lane="sprawl")))
                        elif et == "loop_telemetry":
                            out_q.put(("loop_telemetry", self._record_event("loop_telemetry", {**{k: v for k, v in ev.items() if k != "type"}, "turn_index": tidx}, lane="sprawl")))
                        elif et == "done":
                            ans = "".join(ans_acc)
                            sprawl_msgs.append({"role": "assistant", "content": ans})
                            with self._lock:
                                self.sprawl_messages = copy.deepcopy(sprawl_msgs)
                                self.sprawl_pasted_files = set(pasted_files)
                                self.last_sprawl_answer = ans
                            done_ttft = ev.get("ttft_ms") if ev.get("ttft_ms") is not None else captured_ttft_ms
                            out_q.put(("done", self._record_event("done", {
                                "ok": True,
                                "turn_index": tidx,
                                "ttft_ms": done_ttft,
                                "wall_s": ev.get("wall_s"),
                                "prompt_tokens": int(ev.get("prompt_tokens") or est_ptok),
                                "completion_tokens": int(ev.get("completion_tokens") or 0),
                                "decode_tps": float(ev.get("decode_tps") or 0.0),
                                "cutoff": bool(ev.get("cutoff", False)),
                                "max_tokens": eff_max_tokens,
                                "p_loop": ev.get("p_loop"),
                                "h_top20": ev.get("h_top20"),
                                "wait_governor_applied": int(ev.get("wait_governor_applied") or 0),
                                "wait_governor_spared_high_conf": int(ev.get("wait_governor_spared_high_conf") or 0),
                                "phase1_nov8_hits": int(ev.get("phase1_nov8_hits") or 0),
                                "phase1_nov8_window": int(ev.get("phase1_nov8_window") or 12),
                                "kvlink_loop": ev.get("kvlink_loop"),
                            }, lane="sprawl")))
                _record_lane_finish("sprawl")
            except BrokeOff as exc:  # the later turns would go on from half an answer
                delta = f"\n\n{exc}" if ans_acc else str(exc)
                out_q.put(("content", self._record_event("content", {"turn_index": tidx, "delta": delta}, lane="sprawl")))
                out_q.put(("done", self._record_event("done", {"ok": False, "turn_index": tidx, "broke_off": str(exc)}, lane="sprawl")))
            except Exception as exc:
                out_q.put(("error", self._record_event("error", {"error": str(exc)}, lane="sprawl")))
            finally:
                out_q.put(None)

        race_kvos_sid = f"arena_race_kvos_{uuid.uuid4().hex[:8]}"
        self.kernel.create_session(race_kvos_sid, context_mode="kv_os", auto_page_turns=True, thread_id="thr_arena_kvos")

        def _run_kvos_pipeline() -> None:
            try:
                for tspec in eff_turns:
                    tidx = int(tspec["turn_index"])
                    with self._lock:
                        self.turn_counter = max(self.turn_counter, tidx)
                    ts_ev = self._record_event("turn_start", {
                        "turn_index": tidx,
                        "task_id": tspec["task_id"],
                        "subsystem": tspec["subsystem"],
                        "short_title": tspec["short_title"],
                        "message": tspec["prompt"],
                    }, lane="kvos")
                    out_q.put(("turn_start", ts_ev))

                    for rel in tspec.get("mount_files") or []:
                        try:
                            self.kernel.mount_file(rel, tier="T1", actor="human", view=view)
                        except Exception:
                            pass

                    out_q.put(("rack_diff", self._record_event("rack_diff", {**self._build_rack_snapshot(), "turn_index": tidx}, lane="kvos")))

                    ans_acc: list[str] = []
                    prompt_with_contract = tspec["prompt"] + MICRO_COMPACT_HANDOFF_CONTRACT
                    for ev_name, payload in self.kernel.stream_chat(
                        message=prompt_with_contract,
                        thread_id="thr_arena_kvos",
                        enable_tools=True,
                        max_tokens=eff_max_tokens,
                        view=view,
                        context_mode="kv_os",
                        session_id=race_kvos_sid,
                        auto_page_turns=True,
                    ):
                        if ev_name == "mount":
                            r_ev = self._record_event(
                                "rack_diff",
                                {**self._build_rack_snapshot(compose_ms=float(payload.get("compose_ms") or 0.0)), "turn_index": tidx},
                                lane="kvos",
                            )
                            out_q.put(("rack_diff", r_ev))
                        elif ev_name in ("tool_call", "tool_result"):
                            rec = self._record_event(ev_name, {**payload, "turn_index": tidx}, lane="kvos")
                            out_q.put((ev_name, rec))
                            if ev_name == "tool_result" and payload.get("tool_name") in ("kv.update_memory", "kv.commit_turn") and isinstance(payload.get("result"), dict):
                                out_q.put(("memory_diff", self._record_event("memory_diff", {**payload["result"], "turn_index": tidx}, lane="kvos")))
                        elif ev_name == "think":
                            out_q.put(("think", self._record_event("think", {"turn_index": tidx, "delta": payload.get("delta", "")}, lane="kvos")))
                        elif ev_name == "content":
                            delta = str(payload.get("delta") or "")
                            ans_acc.append(delta)
                            out_q.put(("content", self._record_event("content", {"turn_index": tidx, "delta": delta}, lane="kvos")))
                        elif ev_name == "entropy":
                            out_q.put(("entropy", self._record_event("entropy", {**payload, "turn_index": tidx}, lane="kvos")))
                        elif ev_name == "loop_telemetry":
                            out_q.put(("loop_telemetry", self._record_event("loop_telemetry", {**payload, "turn_index": tidx}, lane="kvos")))
                        elif ev_name == "done":
                            raw_ans = "".join(ans_acc)
                            clean_ans, kv_commit_obj = parse_kv_commit_block(raw_ans)
                            turn_obj = payload.get("turn") if isinstance(payload.get("turn"), dict) else {}
                            receipt_obj = turn_obj.get("receipt") if isinstance(turn_obj.get("receipt"), dict) else {}
                            stats = payload.get("stats") if isinstance(payload.get("stats"), dict) else (receipt_obj or payload)
                            raw_turn_toks = int(stats.get("prompt_tokens") or 0) + int(stats.get("completion_tokens") or 0)
                            with self._lock:
                                self.last_kvos_answer = clean_ans
                                if tidx > 1:
                                    self.kvos_paged_turns += 1
                            if kv_commit_obj and not receipt_obj.get("broke_off"):
                                commit_res = self.kernel.commit_turn(
                                    turn_index=tidx,
                                    turn_summary=str(kv_commit_obj.get("turn_summary") or ""),
                                    keep_facts=kv_commit_obj.get("keep_facts") or (),
                                    ruled_out=kv_commit_obj.get("ruled_out") or (),
                                    open_questions=kv_commit_obj.get("open_questions") or (),
                                    call_graph_links=kv_commit_obj.get("call_graph_links") or (),
                                    brick_ops=kv_commit_obj.get("brick_ops") if isinstance(kv_commit_obj.get("brick_ops"), Mapping) else None,
                                    raw_turn_tokens=raw_turn_toks,
                                    authored_by="model",
                                    source=tspec.get("subsystem") or "",
                                    actor="agent",
                                )
                                out_q.put(("memory_diff", self._record_event("memory_diff", {**commit_res, "turn_index": tidx}, lane="kvos")))
                            out_q.put(("done", self._record_event("done", {
                                "ok": bool(payload.get("ok", True)),
                                "turn_index": tidx,
                                "ttft_ms": stats.get("ttft_ms"),
                                "wall_s": stats.get("wall_s"),
                                "prompt_tokens": int(stats.get("prompt_tokens") or 0),
                                "cached_tokens": stats.get("cached_tokens"),
                                "completion_tokens": int(stats.get("completion_tokens") or 0),
                                "decode_tps": float(stats.get("decode_tps") or 0.0),
                                "cutoff": bool(stats.get("cutoff", False)),
                                "max_tokens": eff_max_tokens,
                                "paged_out": bool(turn_obj.get("paged_out", True)),
                                "p_loop": stats.get("p_loop"),
                                "h_top20": stats.get("h_top20"),
                                "wait_governor_applied": int(stats.get("wait_governor_applied") or 0),
                                "wait_governor_spared_high_conf": int(stats.get("wait_governor_spared_high_conf") or 0),
                                "phase1_nov8_hits": int(stats.get("phase1_nov8_hits") or 0),
                                "phase1_nov8_window": int(stats.get("phase1_nov8_window") or 12),
                                "kvlink_loop": stats.get("kvlink_loop"),
                            }, lane="kvos")))
                        elif ev_name == "error":
                            out_q.put(("error", self._record_event("error", {**payload, "turn_index": tidx}, lane="kvos")))
                _record_lane_finish("kvos")
            except Exception as exc:
                out_q.put(("error", self._record_event("error", {"error": str(exc)}, lane="kvos")))
            finally:
                self.kernel.close_session(race_kvos_sid)
                out_q.put(None)

        t_left = threading.Thread(target=_run_sprawl_pipeline, daemon=True)
        t_right = threading.Thread(target=_run_kvos_pipeline, daemon=True)
        t_left.start()
        t_right.start()

        finished = 0
        while finished < 2:
            item = out_q.get()
            if item is None:
                finished += 1
                continue
            yield item

        try:
            trace_path = self.save_trace()
        except Exception:
            trace_path = None

        yield ("arena_race_complete", {
            "ok": True,
            "run_id": self.run_id,
            "race_finish_order": finish_order,
            "trace_saved": trace_path is not None,
            "markers": extract_trace_markers(self.events),
        })

    def grade(
        self,
        *,
        cmd: Optional[Sequence[str]] = None,
        cwd: Optional[str] = None,
        timeout_s: float = 45.0,
    ) -> dict[str, Any]:
        """Run a real deterministic grader command (e.g. pytest) and append `grade_result` to the trace."""
        eff_cmd = [str(c) for c in (cmd or ["python3", "-m", "pytest", "-q"])]
        eff_cwd = Path(cwd).resolve(strict=False) if cwd else self.kernel.workspace_root
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                eff_cmd,
                cwd=str(eff_cwd),
                capture_output=True,
                text=True,
                timeout=max(1.0, min(120.0, float(timeout_s))),
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            out_tail = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-4000:]
            passed = proc.returncode == 0
            rec = self._record_event("grade_result", {
                "cmd": eff_cmd,
                "returncode": proc.returncode,
                "elapsed_ms": elapsed_ms,
                "kvos": {"passed": passed, "stdout_tail": out_tail},
                "sprawl": {"passed": False, "stdout_tail": "Monolithic lane not applied to workspace"},
            })
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            rec = self._record_event("grade_result", {
                "cmd": eff_cmd,
                "returncode": -1,
                "elapsed_ms": elapsed_ms,
                "kvos": {"passed": False, "stdout_tail": str(exc)},
                "sprawl": {"passed": False, "stdout_tail": str(exc)},
            })
        try:
            self.save_trace()
        except Exception:
            pass
        return {"ok": True, "grade": rec, "run_id": self.run_id}

"""KVDeck Studio Kernel — Orchestrates Guardrails, Knowledge Graph, Lenses, KV Bus, WebMCP & Undo.

Includes Mythos 5.2 production hardening:
  - Immutable `bus_revision` pinned per active streaming generation (Ctrl+S edits never race in-flight decode).
  - Optimistic concurrency `expected_revision` check on `write_file` and `excise_brick_range` (`409 Conflict`).
  - Single-use approvals cryptographically bound to `(call_id, args_sha256)`.
  - Strict `webmcp_namespace` enforcement & host-decided skin trust (external skins forced to sandboxed `iframe`).
  - `DomainIndexer`-aware T0 Anchor builder preserving Markdown `#` headings & frontmatter.
  - Zero-existence-oracle agent reads (`FileNotFoundError` for both missing and denied files).
"""
from __future__ import annotations

from collections import deque
import concurrent.futures
import contextlib
import copy
from dataclasses import dataclass, field, replace as _dc_replace
import functools
import hashlib
import hmac
import inspect
import io
import itertools
import json
import os
import sys
import queue
import re
import secrets
import shutil
import subprocess
import stat
import tempfile
import threading
import time
import urllib.error
import uuid
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Iterator, Mapping, Optional, Sequence

from kvlink import git_safe, host_memory, kept_start, written_calls
from kvlink.paths import owner_only, without_dot_slash
from kvlink.join_table import (
    parse_file_ast,
    build_rich_join_table,
    estimate_tokens,
)
from kvlink.studio import brick_fronts as bf
from kvlink.studio import cloud_chat, servers
from kvlink.studio import conversation
from kvlink.studio import cuts, git_source
from kvlink.folder_walk import BUILT, PICTURE_LIMIT, walk_names
from kvlink.studio import found_files as by_search
from kvlink.studio import fetched, last_step, whole_or_part
from kvlink.studio.cut_note import cut_at_line
from kvlink.refused_call import MOST_REFUSALS
from kvlink.shown_name import name_behind, names_meant, shown_name, with_shown_names
from kvlink.switches import how
from kvlink.text_files import LARGEST_LOOKED_THROUGH, TEXT_ENDINGS, is_known_kind, is_listed
from kvlink.typed_text import as_typed, load_named_files
from kvlink.studio.adapters import (
    small_model_line,
    DEFAULT_DPO_SCALE,
    DEFAULT_LOOP_BREAKER_MODE,
    DEFAULT_LOOP_DETECTOR_PROFILE,
    KV_BYTES_PER_PAGE,
    DEFAULT_THINKING_MAX_TOKENS,
    MIN_THINKING_MAX_TOKENS,
    VALID_LOOP_BREAKER_MODES,
    VALID_LOOP_DETECTOR_PROFILES,
    VALID_SIGKV_EXCISE_MODES,
    HeliosAdapter,
    ServerBusyError,
    _ReaderPlan,
    _sanitize_brick_body_text,
    without_process_search,
    KVBackendAdapter,
    OpenAIFallbackAdapter,
    enforce_thinking_max_tokens,
    extract_cached_tokens,
    infer_backend_capability,
    came_without_state,
    select_compose_mode_for_k,
    validate_dpo_scale,
    validate_loop_breaker_mode,
    validate_loop_detector_profile,
    validate_sigkv_excise_mode,
    was_no_place,
)
from kvlink.studio.agent_gateway import (
    AgentTelemetryLog,
    ContextLifecycleManager,
    WorkspaceCoWTracker,
)
from kvlink.studio.arena import ArenaEngine
from kvlink.studio.auto_router import (
    AutoRouterV2,
    register_kvb2_offload_brick as _register_kvb2_offload_brick,
)
from kvlink.studio.brick_mount_guard import (
    REASON_BACKEND_REJECTED,
    REASON_INTEGRITY_MISMATCH,
    TABLE191_POLICY_ID,
    FailClosedBrickMountGuard,
    compute_keyed_2r_mac,
    is_zero_filled_qsa_payload,
)
from kvlink.studio.cloud_models import BrokeOff
from kvlink.studio.config_registry import RuntimeConfigStore, build_flare_cli_args, workspace_config_path
from kvlink.studio.catalog import QueryPlanError, StudioCatalog, parse_kql_to_plan
from kvlink.model_settings import CODING, OWN_KEYS, sampling_for
from kvlink.studio.adapters import takes_own_sampling
from kvlink.studio import agent_runs, full_card, idle_work, line_ends, mailbox, old_answers, renames, second_reader, second_try, stopping, undo_marks
from kvlink.studio.kept import Kept
from kvlink.studio.on_card import OnCard
from kvlink.studio.on_save import NotNow, OnSave
from kvlink.studio.agent_runs import AgentRuns, Run
from kvlink.studio.terminals import Terminals
from kvlink.studio.graph import ContextLens, MarkdownProseIndexer, StudioGraph, slugify_id
from kvlink.studio.file_tags import HeadReader, plain_tag, settled, tags_of, without_effect
from kvlink.studio.guardrails import (
    AccessDeniedByGuardrail,
    CallerView,
    GuardrailsEngine,
    is_secret_file,
    canonical_args_sha256,
)
from kvlink.studio.deck_again import DeckAgain
from kvlink.studio.record import Record
from kvlink.studio.forget_left import ForgetLeft
from kvlink.studio.forget_words import about, clean_audit, strings, without
from kvlink.studio.undo_kept import UndoKept, not_kept
from kvlink.studio.undo_shelf import NotKept, NotRestored, Shelf
from kvlink.studio.docs_kb import CompanionKBIndex
from kvlink.studio.hardware import (
    build_hf_install_proposal,
    probe_hardware as _probe_hardware_system,
    validate_backend_url,
)
from kvlink.studio.hippocampal_index import HippocampalIndex, RouterConfidenceConfig, SIGRegProjector
from kvlink.studio.reflection_engine import (
    ContextCheckpointMonitor,
    EnvelopeDriftMonitor,
    ReflectionConfig,
    SessionReflectionEngine,
    SessionSummary,
    list_reflection_modes as _list_reflection_modes,
)
from kvlink.studio.llama_adapter import LlamaCppAdapter
from kvlink.studio.mcp_bridge import StudioMCPBridge
from kvlink.studio.memory_core import (
    CoreIntegrityError,
    MemoryCore,
    SOUL_PRESETS,
    create_core as _create_memory_core,
    diff_cores as _diff_memory_cores,
    fork_core as _fork_memory_core,
    list_soul_presets as _list_soul_presets,
    load_checkpoint as _load_memory_core_checkpoint,
    resolve_soul_preset as _resolve_soul_preset,
    restore_hebbian_edges as _restore_hebbian_edges,
    save_checkpoint as _save_memory_core_checkpoint,
    snapshot_hebbian_edges as _snapshot_hebbian_edges,
    snapshot_world_mounts as _snapshot_world_mounts,
)
from kvlink.studio.mcp_client import StudioMCPClientManager
from kvlink.studio.mem_search import StudioMemSearchIndex
from kvlink.studio.perf import (
    PerfMonitor,
    load_committed_waterfall_baselines,
    load_exp_f3_gate_summary,
)
from kvlink.studio.portable_api import (
    UnifiedEventJournal,
    compose_soul_only_swap,
    compute_effective_config,
    compute_studio_capabilities,
    export_canonical_kvcore_layers,
    normalize_event_kind,
)
from kvlink.studio.primers import (
    CANONICAL_DOMAIN_PRIMERS,
    get_canonical_primer,
    list_canonical_primers,
    recommend_canonical_primer_for_files,
)
from kvlink.voe_controller import UnifiedVoEController
from kvlink.studio.hidden_marks import born
from kvlink.studio.hidden_output import HiddenMeanwhile
from kvlink.studio.time_machine import StudioTimeMachineDB, diff_w0_snapshots
from kvlink.studio.tool_registry import StudioToolRegistry
from kvlink.studio.working_memory import WorkingMemoryBoard
from kvlink.studio.agent_policy import (
    CONTEXT_COMPACT_HIGH_WATER,
    DEFAULT_CODING_MAX_TOKENS,
    DEFAULT_TURN_TIMEOUT_S,
    KVOS_CONTEXT_WINDOW,
    CodingAgentRunner,
    DEFAULT_CONTEXT_MODE,
    VALID_CONTEXT_MODES,
    aggregate_cached_tokens,
    normalize_model_round_receipt,
    validate_context_mode,
)

MAX_APPLY_IDS: int = 12
MAX_SUBDOC_READ_BYTES: Optional[int] = None
MAX_SUBDOC_OUTPUT_CHARS: Optional[int] = None
VALID_COMMENT_CATEGORIES: tuple[str, ...] = ("continuity", "voice", "pacing", "spoiler", "author")

SKIP_DIRS: set[str] = {".git", "__pycache__", "node_modules", ".venv", ".kvstudio", "dist", "build"}

STUDIO_SYS_PROMPT = (
    "You are an engineering and workspace AI running inside KVDeck Studio on a live virtual-memory KV bus. "
    "Your active working memory is composed dynamically from modular KVB2-FP8 bricks mounted in GPU VRAM "
    "(T0 Anchor, T1 Reference, T3 Ephemeral tool outputs, and T2 Hot Dock mounted last). "
    "Ground every answer strictly in the exact files and bricks currently mounted in your context — never fabricate missing code or files."
)

def _describe_tool_args(schema: Any) -> str:
    """`door?: a|b, ref` — argument names (`?` = optional), with the allowed values where the schema limits them."""
    out = []
    required = set((schema or {}).get("required") or ())
    for name, spec in ((schema or {}).get("properties") or {}).items():
        values = spec.get("enum") if isinstance(spec, Mapping) else None
        label = name if name in required else f"{name}?"
        out.append(f"{label}: {'|'.join(str(v) for v in values)}" if values else label)
    return ", ".join(out)


# What `dispatch_tool_call` runs itself, without a skin, extension or MCP server.
_CORE_CHAT_TOOLS = frozenset((
    "catalog.query", "mem.search", "kv.update_memory", "kv.commit_turn", "kv.apply_ids", "kv.mount_subdoc",
    "book.add_margin_comment", "list_workspace_files", "read_workspace_file", "kv_mount_file",
    "kv_evict_brick", "kv_switch_lens", "kv_excise_range", fetched.PUT_AWAY,
))
# Tools of the coding agent that only read. After one of its runs the stored files still stand behind its list of tools, and a model in
# the chat asks for these however often it is told that they are not there. So the chat runs them, and sees with them what it sees anyway.
_AGENTS_READERS = frozenset(("read_file", "list_files", "grep_code"))
# Their arguments that are always text, also when what stands in them looks like a number or like JSON.
_CORE_TEXT_ARGUMENTS = frozenset(("path", "prefix", "query", "scope", "text", "tier", "brick_id", "slice_key", "turn_summary", "action", "target", "pattern", "subdir"))
# The only non-UI tools an incognito turn may run: none of them keeps anything.
_INCOGNITO_TOOLS = frozenset((
    "catalog.query", "mem.search", "list_workspace_files", "read_workspace_file",
    "tools.search", "skills.list", "docs_kb.search", *_AGENTS_READERS,
))


_MARK = cuts.MARKS


def _files_changed_by(tool_calls: Sequence[Mapping[str, Any]]) -> list[str]:
    results = [r for c in tool_calls if isinstance(r := (c["result"] or {}).get("result"), Mapping)]
    return [str(p) for r in results for p in r.get("mutated_paths") or ()]


def _same_version(expected: str, text: Optional[str]) -> bool:
    """Whether a caller means this text (None: no file). An editor or a model may have it with plain line ends."""
    if text is None:
        return not expected
    return expected in (_content_hash(text), _content_hash(line_ends.plain(text)))


def _content_hash(text: str) -> str:
    """Short deterministic SHA-256 content revision hash (16 hex chars)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


LOOKALIKES_AS_TEXT = False  # stopgap from before bricks were compiled behind each other; it hides joining faults
LOOKALIKE_SHARE = 0.5  # of the shorter brick's five-word runs


def _coerce_int_rank(val: Any) -> Optional[int]:
    """Coerce an explicit integer rank (ignoring bools); return None if unpositioned."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    s = str(val).strip()
    if not s:
        return None
    try:
        return int(s)
    except ValueError:
        return None


class RevisionConflictError(RuntimeError):
    """Raised when a file write, multi-file commit, or excision targets a stale revision or content_hash."""

    def __init__(
        self,
        target: str,
        expected: Any,
        actual: Any,
        *,
        expected_hash: Optional[str] = None,
        current_hash: Optional[str] = None,
        conflicts: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        self.target = target
        self.path = target
        self.expected = expected
        self.actual = actual
        self.expected_hash = expected_hash
        self.current_hash = current_hash
        self.conflicts = list(conflicts or [])
        super().__init__(f"RevisionConflict on {shown_name(target)}: expected {expected}, actual {actual}")


def _format_brick_body(brick: dict[str, Any]) -> str:
    txt = str(brick.get("content") or "")
    name = brick.get("file") or brick.get("title") or brick.get("id")
    if brick.get("tier") == "T0":
        return txt if txt.endswith("\n") else (txt + "\n")
    stripped = txt.lstrip()
    if stripped.startswith(("### FILE:", "### BRICK:", "### EPISODE", "### TOOL:", "### MOUNTED")):
        return txt if txt.endswith("\n") else (txt + "\n")
    return f"### FILE: {shown_name(name)}\n{txt}\n"


@functools.lru_cache(maxsize=64)
def _word_runs(text: str) -> frozenset[int]:
    words = text.split()
    return frozenset(hash(tuple(words[i : i + 5])) for i in range(max(1, len(words) - 4)))


def lookalike_ids(bricks: Sequence[Mapping[str, Any]]) -> set[str]:
    """Bricks that share a good part of their wording with another one, such as two versions of a sheet.

    Joined as stored KV, the model mostly sees only the last of them and may give one file's facts under the
    other's name. Sent as text they stay apart, so these are read again with each question.
    """
    grams = {str(b["id"]): _word_runs(str(b.get("content") or "")) for b in bricks}
    out: set[str] = set()
    for (a, ga), (b, gb) in itertools.combinations(grams.items(), 2):
        if len(ga & gb) >= LOOKALIKE_SHARE * min(len(ga), len(gb)):
            out |= {a, b}
    return out


def _compute_line_page_spans(content: str, page_start: int, total_pages: int) -> list[dict[str, Any]]:
    total_chars = max(1, len(content))
    pages = max(1, total_pages)
    spans: list[dict[str, Any]] = []
    lines = content.splitlines(keepends=True) or [""]
    line_offsets: list[int] = []
    acc = 0
    for ln in lines:
        line_offsets.append(acc)
        acc += len(ln)

    def char_to_line(ch: int) -> int:
        lo, hi = 0, len(line_offsets) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if line_offsets[mid] <= ch:
                lo = mid + 1
            else:
                hi = mid - 1
        return max(1, hi + 1)

    for p_idx in range(pages):
        c0 = int((p_idx / pages) * total_chars)
        c1 = int(((p_idx + 1) / pages) * total_chars)
        preview = content[c0 : min(c1, c0 + 140)].replace("\n", " ↵ ").strip()
        spans.append({
            "page_index": page_start + p_idx,
            "local_page": p_idx,
            "char_start": c0,
            "char_end": c1,
            "text_hash": _content_hash(content[c0:c1]),
            "line_start": char_to_line(c0),
            "line_end": char_to_line(max(c0, c1 - 1)),
            "preview": preview,
            "authoritative": False,
            "mapping_kind": "proportional_char_estimate",
        })
    return spans


def _resolve_default_studio_ui_dir() -> Path:
    """Resolve KVDeck Studio static UI & skins for both editable checkouts and wheel installs."""
    here = Path(__file__).resolve()
    repo_dir = here.parents[2] / "studio"
    if (repo_dir / "index.html").is_file():
        return repo_dir
    pkg_dir = here.parents[1] / "_studio_assets"
    if (pkg_dir / "index.html").is_file():
        return pkg_dir
    try:
        import importlib.resources as _ilr
        pkg_res = _ilr.files("kvlink").joinpath("_studio_assets")
        pkg_path = Path(str(pkg_res))
        if (pkg_path / "index.html").is_file():
            return pkg_path
    except Exception:
        pass
    return repo_dir


@dataclass
class SessionScope:
    """P0.7 isolated per-session ownership for event bus, context policy, thread binding, and cancellation."""

    session_id: str
    context_mode: Optional[str] = None
    auto_page_turns: Optional[bool] = None
    active_thread_id: Optional[str] = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    subscribers: list[queue.Queue[tuple[str, dict[str, Any]]]] = field(default_factory=list)
    created_at: float = field(default_factory=lambda: round(time.time(), 3))
    metadata: dict[str, Any] = field(default_factory=dict)

    def cancel(self, reason: str = "cancelled") -> None:
        self.metadata["cancel_reason"] = str(reason or "cancelled")
        self.metadata["cancelled_at"] = round(time.time(), 3)
        self.cancel_event.set()

    def reset_cancel(self) -> None:
        self.metadata.pop("cancel_reason", None)
        self.metadata.pop("cancelled_at", None)
        self.cancel_event.clear()

    @property
    def is_cancelled(self) -> bool:
        return self.cancel_event.is_set()

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "context_mode": self.context_mode,
            "auto_page_turns": self.auto_page_turns,
            "active_thread_id": self.active_thread_id,
            "cancelled": self.is_cancelled,
            "subscriber_count": len(self.subscribers),
            "created_at": self.created_at,
            "metadata": dict(self.metadata),
        }


MOST_ATTEMPTS = 3  # so often a question is put together when files are hidden, forgotten or cut meanwhile
CUT_NOTICE = "Models do not get this text from now on. It is still in the file."
CUT_MORE = (
    "Commands that a coding run starts, other programs in the folder or in a copy of it, and KVDeck's terminal program and MCP server can "
    "still read it there. Earlier answers, and what tools gave a running conversation, keep it. When the place is edited, the changed lines "
    "stay hidden too. A cut hides the passage and its changed lines, not the same thing said elsewhere. Cuts belong to the project folder: if you rename the folder, make them again. If a model must never see this text, take it out of the file."
)


class CutAndChanged(KeyError):
    """A brick with a cut is not put back, because its file has changed. The person loads the file again."""

    def __str__(self) -> str:
        return str(self.args[0])


def _not_read(names: Sequence[str], why: str = "Not read, because there is no such file or it cannot be read") -> str:
    """For the model that asked: files that a helper did not get."""
    return f"\n\n[{why}: {', '.join(map(shown_name, names))}]" if names else ""


def _some(names: Sequence[str]) -> str:
    return ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "") + ":"




NOTHING_TO_SEE = -(2**62)  # no file has a place before this horizon
CONVERSATION_GONE = "This conversation does not exist any more. Nothing was sent."
DELETED_MEANWHILE = "This conversation was deleted while the model was answering. The answer is not kept."


def _stamp(st: os.stat_result) -> tuple[int, int, int, int]:
    """What tells one state of a file from the next without reading it."""
    return st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino


def _files_of(brick: Mapping[str, Any]) -> list[str]:
    """The files whose text is in a brick, or in a piece of a front. `from_files`: those that a tool read for it."""
    named = (brick.get("file") or brick.get("source_file"), *(brick.get("members") or ()), *(brick.get("from_files") or ()))
    return [str(f) for f in named if f]


# Our tools whose answer holds text of files of the project. Another tool (MCP, extension) can use `path` for anything,
# for example a file of another computer, so nothing is noted for it.
READING_TOOLS = frozenset((
    "read_file", "read_workspace_file", "edit_file", "grep_code", "mem.search", "mem_search", "kv.mount_subdoc", "kv.scout_blindspots", "spawn_subagent",
    "kv_mount_file", "kv_excise_range",
))


# Arguments of tools that name files. Names of files that are written with escapes are put back there first of all.
PATH_ARGUMENTS = frozenset({
    "path", "file", "from_path", "to_path", "source_path", "target_path", "paths", "scout_paths", "prefix", "subdir", "node_id_or_path", "ids",
    "brick_id", "brick_ids", "seed_entities",
})


def files_read_by(tool: str, args: Mapping[str, Any], result: Any) -> set[str]:
    """The files whose text is in the answer of a tool, as far as Studio knows. What a command printed is not known."""
    if tool not in READING_TOOLS or not isinstance(result, Mapping) or result.get("ok") is False:
        return set()
    found = [args.get("path"), result.get("path")]
    for key in ("files", "scout_files"):
        found += result[key] if isinstance(result.get(key), (list, tuple, set)) else []
    found += [h.get("path") for h in result.get("hits") or () if isinstance(h, Mapping)]
    return {without_dot_slash(f.strip()) for f in found if isinstance(f, str) and f.strip()}


class _Stored:
    """What one join has stored, over all its passes: it can begin again when the server has no room or the deck has changed, and
    the last pass finds the pieces of the earlier ones there already. Without this their seconds are told nowhere."""

    def __init__(self) -> None:
        self.ms: dict[str, float] = {}  # piece on the server -> milliseconds
        self.again: list[str] = []  # why it began again, each time

    def told(self, res: dict[str, Any]) -> dict[str, Any]:
        if res.get("fast_path_hit"):  # the join of last time: this one has stored nothing
            return {**res, "compiled_count": 0, "brick_meta": [{**m, "cached": True, "extract_ms": 0.0} for m in res.get("brick_meta") or []]}
        if not self.ms and not self.again:
            return res
        meta = [
            {**m, "cached": False, "extract_ms": round(self.ms[m["helios_brick_id"]], 2)} if m.get("cached") and m.get("helios_brick_id") in self.ms else m
            for m in res.get("brick_meta") or []
        ]
        return {
            **res, "brick_meta": meta, "extract_total_ms": round(sum(self.ms.values()), 2),
            "compiled_count": len(self.ms), "began_again": list(self.again),
        }


class ForgottenMeanwhile(RuntimeError):
    """Something was forgotten or cut while bricks were compiled. They may hold it, so none of them is used."""

    def __init__(self, compiled: list[str]) -> None:
        super().__init__("A file was forgotten or cut while bricks were compiled")
        self.compiled = compiled


# What an event may say in words to a listener that is not the person. All other words are shown only if they are the
# name or id of a file that models may see. A new kind of event is so without names until somebody adds its words here.
EVENT_WORDS = frozenset({
    "reason", "schema", "event_id", "kind", "session_id", "turn_id", "thread_id", "category", "provenance", "mode", "context_mode",
    "loop_breaker_mode", "tier", "action", "content_hash", "skinId", "skin_id", "status", "phase", "call_id", "owner_id", "run_id",
    "span_id", "live_span_id", "frame_id", "agent_id", "lane_kind", "track", "core_id", "old_soul_id", "new_soul_id",
    "old_core_sha256", "new_core_sha256", "from_residency", "checkpoint_id",
})
STEP_LABEL = re.compile(r"(<think>|Reply) R\d+ \(streaming…\)|🔭 Scouting \d+ unmounted file\(s\)…")  # written by Studio, without any name


class StudioKernel:
    """Headless KVDeck Studio OS Kernel."""

    def __init__(
        self,
        workspace_root: Path | str,
        adapter: Optional[KVBackendAdapter] = None,
        guardrails: Optional[GuardrailsEngine] = None,
        graph: Optional[StudioGraph] = None,
        studio_ui_dir: Optional[Path | str] = None,
        auto_persist: bool = True,
        state_dir: Optional[Path | str] = None,
        catalog_path: Optional[Path | str] = None,
        vault_path: Optional[Path | str] = None,
        extra_receipts_dirs: Optional[Sequence[Path | str]] = None,
        arena_traces_dir: Optional[Path | str] = None,
        memory_core: Optional[MemoryCore] = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve(strict=False)
        self.guardrails = guardrails or GuardrailsEngine(self.workspace_root)
        self.graph = graph or StudioGraph(self.workspace_root, auto_persist=auto_persist)
        self.graph.keep_out(self.guardrails.hidden_by_name, cuts.state_folder(self.guardrails.audit_path) / "hidden" / "graph.key")
        self.adapter: KVBackendAdapter = adapter or HeliosAdapter()
        self.studio_ui_dir = Path(studio_ui_dir) if studio_ui_dir else _resolve_default_studio_ui_dir()
        self.auto_persist = auto_persist

        ws_sha = cuts.project_name(self.workspace_root)
        default_home_state = Path.home() / ".local" / "state" / "kvlink"
        if state_dir is not None:
            resolved_state_dir = Path(state_dir).resolve(strict=False)
        else:
            resolved_state_dir = cuts.state_folder(self.guardrails.audit_path)
        try:
            state_dir_is_new = not resolved_state_dir.exists()
            resolved_state_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            # Fallback outside workspace (e.g. read-only $HOME inside a container/sandbox)
            resolved_state_dir = Path(tempfile.gettempdir()) / "kvlink_studio_state"
            state_dir_is_new = not resolved_state_dir.exists()
            resolved_state_dir.mkdir(parents=True, exist_ok=True)

        self.state_dir = resolved_state_dir
        # The texts of files are kept here. A folder that was there before is left as it is: other programs may use it.
        self.state_dir_notice = ""
        mode = stat.S_IMODE(self.state_dir.stat().st_mode)
        kept = not self.auto_persist or owner_only(self.state_dir / f"timemachine_{ws_sha}.db")
        if state_dir_is_new or self.state_dir == default_home_state.resolve(strict=False) and mode & 0o077:  # nobody else keeps anything in there
            kept = owner_only(self.state_dir, 0o700) and kept
            mode = 0o700
        if not kept:
            self.state_dir_notice = (
                f"The disk of {self.state_dir} does not keep who may read a file. Studio keeps texts of your files there, "
                "and other users of this computer may be able to read them. Another folder can be set with KVLINK_STATE_DIR."
            )
        elif not state_dir_is_new and os.name == "posix" and mode & 0o077:
            self.state_dir_notice = (
                f"Other users of this computer may look into {self.state_dir} (mode {mode:o}), where Studio keeps texts of your files. "
                f"If no other user needs it: chmod 700 '{self.state_dir}'"
            )
        if self.state_dir_notice:
            print(f"[kvlink-studio] {self.state_dir_notice}", flush=True)
        self._heads = HeadReader()
        self.vault_path = (
            Path(vault_path)
            if vault_path is not None
            else (self.state_dir / f"vault_{ws_sha}.json")
        )
        self.runtime_params_path = self.state_dir / f"runtime_{ws_sha}.json"
        self.config_store = RuntimeConfigStore(workspace_config_path(self.workspace_root, self.state_dir))
        self.own_sampling = self.config_store.own_sampling  # the person's temperature, top_p and top_k, per model
        self.snapshots_path = self.state_dir / f"snapshots_{ws_sha}.json"
        self.pinned_libraries_path = self.state_dir / f"pinned_libraries_{ws_sha}.json"
        self.comments_dir = self.state_dir / "comments"
        self._comments_lock = threading.RLock()
        self._check_lock = threading.Lock()
        self._docs_kb: Optional[CompanionKBIndex] = None
        self._mcp_bridge: Optional[StudioMCPBridge] = None
        self.pilots: Any = None  # `pilots.Pilots`, set by the server: agents that use this Studio, and what they have loaded
        from kvlink.studio.pipeline_topology import (
            ArenaEloLedger,
            _format_active_backbone_label,
            _infer_backbone_family,
            _protocol_for_family,
            infer_hidden_size_for_model,
        )

        self.arena_elo = ArenaEloLedger(self.workspace_root)
        self._custom_backbones: list[dict[str, Any]] = []
        self._servers_here: list[dict[str, Any]] = []  # found on this computer, when somebody has looked
        self._backbone_audio_url_overrides: dict[str, str] = {}
        self.adapter_manifest_dirs: list[Path] = []
        self._active_backbone_id: Optional[str] = None
        boot_model = str(getattr(self.adapter, "default_model", "") or "Qwen4-35B-A3B")
        boot_url = str(getattr(self.adapter, "base_url", "") or "").strip().rstrip("/")
        boot_adapter_name = str(getattr(self.adapter, "name", "openai") or "openai")
        boot_dim = infer_hidden_size_for_model(boot_model)
        boot_fam = _infer_backbone_family(boot_model, "", boot_dim)
        self._active_backbone_hidden_size: Optional[int] = boot_dim
        self._boot_backbone: dict[str, Any] = {
            "id": "boot_active",
            "label": _format_active_backbone_label(boot_model, boot_url, boot_adapter_name, hidden_size=boot_dim),
            "adapter": boot_adapter_name,
            "backend_url": boot_url,
            "model_id": boot_model,
            "context_window": int(getattr(self.adapter, "n_ctx", 0) or 262_144),
            "hidden_size": boot_dim,
            "target_backbone_family": boot_fam,
            "kv_native_supported": bool(
                callable(getattr(self.adapter, "capability", None))
                and getattr(self.adapter.capability(), "native_kv_bricks", False)
            ),
            "direct_audio_protocol": _protocol_for_family(boot_fam, boot_dim),
            "direct_audio_url": boot_url,
            "builtin": False,
        }
        eff_catalog_path = (
            Path(catalog_path)
            if catalog_path is not None
            else (self.state_dir / f"catalog_{ws_sha}.db")
        )

        self._lock = threading.RLock()
        self.active_lens_id: str = "code_default"
        self.active_skin_id: str = "code_ide"
        self.active_bricks: list[dict[str, Any]] = []
        self.vault_bricks: dict[str, dict[str, Any]] = {}
        self.pinned_libraries: list[dict[str, Any]] = []
        self.brick_mount_guard = FailClosedBrickMountGuard()
        self.headroom_staged: dict[str, dict[str, Any]] = {}
        self.working_memory = WorkingMemoryBoard()
        self.working_memory.files_in_front = self._in_front_of_the_model
        self.working_memory.may_rest_on = self._notes_may_rest_on
        self._notes_left_out: frozenset[str] = frozenset()
        self._rests_on_now: dict[str, set[str]] = {}  # conversation -> the files that its last answer, or the one being made, rests on
        self.autonomous_kv_os: bool = False
        self.auto_page_turns: bool = False
        self.snapshots: list[dict[str, Any]] = []
        self.brick_page_map: dict[str, dict[str, Any]] = {}
        self._active_helios_ids: dict[str, str] = {}
        self._active_brick_keys: dict[str, tuple[str, ...]] = {}
        self._in_catalog: set[str] = set()  # bricks that the catalogue names since it was renewed last
        self._in_memory: set[str] = set()  # handles this Studio has moved to the computer's memory
        self._room_lock = threading.RLock()  # one at a time decides what leaves a full card
        self._used: dict[str, int] = {}  # brick -> a number that grows: loaded, edited, named in a question, read by the agent
        self._needed_now: dict[Any, set[str]] = {}  # question being asked -> bricks that must not leave meanwhile
        self._too_much: dict[Any, set[str]] = {}  # question being asked -> bricks that it needs and that do not fit; they do not come back for it
        self._room_moves = 0  # grows when files leave a full card or come back
        self._stay: set[str] = set()  # brought back by the person with Undo: they do not leave by themselves again
        self.room_told: list[dict[str, Any]] = []  # the lines about a full card, for every chat and agent that is running
        self._default_brick_system_prompt: Optional[str] = None
        self._coding_files_lru: list[str] = []
        self._defer_kv_sync_depth: int = 0
        self._coding_symbol_anchor = False
        self._immutable_t0_by_view: dict[tuple[Any, ...], str] = {}
        self._fronts = bf.FrontStore(self.state_dir / f"fronts_{ws_sha}.json" if auto_persist else None)
        self._cuts_of_a_copy = False  # this folder is a copy for a comparison; its cuts are those of the folder it was copied from
        self._cuts_made = False  # the file of saved sets remembers it, so that a list of cuts that is gone is noticed
        self._cuts = cuts.list_of(self.workspace_root, self.state_dir if auto_persist else None, lambda: self._cuts_made)
        self._files_were: dict[str, tuple[tuple[int, int], int]] = {}  # file -> its number when all files were listed last, and when that was
        self._not_found: set[str] = set()  # names in the rules that fit no file, looked for once under another name
        self._cuts_seen: tuple[int, set[str]] = (self._cuts.version, set(self._cuts.ids()))
        self._cuts_held: dict[str, tuple[int, int, int]] = {}  # brick -> version of the list and text (hash, length) that fit
        self.cut_followed: dict[str, tuple[dict[str, Any], ...]] = {}  # files that were edited where something is cut out
        self.cut_waiting: dict[str, dict[str, Any]] = {}  # files that are not loaded because a cut does not fit, and why
        self._handle_keys: dict[str, tuple[str, ...]] = {}  # what each stored handle was compiled from
        self._joined_bodies: dict[str, str] = {}
        self._forgotten_titles: dict[str, str] = {}
        self._hidden_by_agent: dict[str, str] = {}  # file -> the text with a hiding tag that an agent wrote
        self._told_not_forgotten: set[str] = set()  # the person knows that something is left, and hears when it is gone
        self._told_left_out: dict[str, str] = {}  # conversation -> the last line about old answers that no model gets
        self._not_forgotten: dict[str, str] = {}  # brick versions that the model server still holds after a Forget -> title
        self.step_ms: deque[float] = deque(maxlen=50)  # how long the last steps took that ended with a tool call
        self._parked: dict[str, str] = {}  # bricks that left the deck and are still on the model server: id -> handle (kept.py)
        self._spares: dict[str, tuple[str, str, str]] = {}  # handles of second versions: handle -> (id, front, body)
        self._front_timer: Optional[threading.Timer] = None
        self._front_lock = threading.RLock()  # one repair at a time
        self._second_reading = threading.Lock()  # one second reader at a time
        self._front_waiting: list[str] = []  # joined bricks without a front that fits what is joined now
        self._repairing_old_lines = False
        self._old_lines_failed = (-1, 0)  # state of the deck, and how often in a row a compile failed there
        self._no_use: tuple[int, set[str]] = (-1, set())  # state of the deck, and bricks that a new compile did not help there
        self._compile_again: Optional[str] = None  # the brick that gets a new front in the next sync
        self.idle_work = idle_work.IdleWork()  # what was stored again while nobody asked, and whether there was room for it
        self._repairs: dict[str, list[float]] = {}  # brick id -> when it was compiled again, by the running clock
        self._asked_in_a_row = 0  # questions since the last repair, while files wait for one
        self._closed = False
        self.deck: Optional[DeckAgain] = None  # what comes back after a restart
        self._doing = threading.local()  # of this thread: whether an agent works in it (`steps_of_an_agent`), and `quietly`
        self._pending_patch_ids: set[str] = set()
        self._brick_rev_ledger: dict[str, tuple[int, Optional[str]]] = {}  # brick id -> (highest rev, its text hash)
        self._last_mounted_brick_ids: list[str] = []
        self._last_sync_fast_key: Optional[tuple[Any, ...]] = None
        self._last_sync_fast_res: Optional[dict[str, Any]] = None
        self._pending_edit_context: Optional[dict[str, Any]] = None
        self._last_kvlink_sample: Optional[dict[str, Any]] = None
        self.t3_tombstones: list[str] = []
        self._size_of_project: dict[str, tuple[str, int]] = {}  # conversation -> (what may be seen, how many files that is)
        self._found_for: dict[str, dict[str, Any]] = {}  # conversation -> what the search found for its first question (`found_files`)
        self._chat_ctx = threading.local()
        self._looked = threading.local()  # see `_looking`
        self.bus_revision: int = 1
        self._file_revisions: dict[str, int] = {}
        self._numbers: dict[str, tuple[int, int]] = {}  # of files that the person opened or KVDeck wrote (device, inode)
        self._pinned_generations: dict[str, dict[str, Any]] = {}
        self.runtime_params: dict[str, Any] = {
            "dpo_scale": DEFAULT_DPO_SCALE,
            "loop_detector_profile": DEFAULT_LOOP_DETECTOR_PROFILE,
            "loop_breaker_mode": DEFAULT_LOOP_BREAKER_MODE,
            "context_mode": DEFAULT_CONTEXT_MODE,
        }
        self._active_coding_runners: dict[str, CodingAgentRunner] = {}
        self._coding_ab: Optional[Any] = None
        self.last_swarm_run: Optional[dict[str, Any]] = None
        self.last_bus_mutation: Optional[dict[str, Any]] = None
        # P0.3: Honest stale-bleed evaluation telemetry (None/unmeasured until actually evaluated)
        self._stale_bleed_eval: Optional[dict[str, Any]] = None
        self._looked_at: dict[str, Any] = {}  # loaded file -> its time, size and number at the last look, and the bricks of then
        self._away: dict[str, list[tuple[dict[str, Any], list[str]]]] = {}  # file that is not on disk now -> its bricks, each with what stood behind it
        self._read_ahead: dict[str, str] = {}  # file that was read when it was saved -> what came of it; told with the next question
        self._syncs = 0  # so many joins are under way
        self._asking: set[str] = set()  # questions between reading the files and the end of their answer
        self._asked_model: tuple[Any, str] = (None, "")  # the server and the model of the last question
        self.on_save = OnSave(self)
        self._told_of_cut: dict[str, str] = {}  # file with a cut -> the text on disk that the person was told about
        # P0.7: Per-session isolated event bus, context policy, and cancellation ownership
        self._sessions_lock = threading.RLock()
        self._default_session_id: str = "default"
        self._sessions: dict[str, SessionScope] = {
            "default": SessionScope(session_id="default"),
        }

        # Wave 1: Bounded 64-sample Reasoning Oscilloscope telemetry ring buffer & totals
        self._reasoning_telemetry: deque[dict[str, Any]] = deque(maxlen=64)
        self._reasoning_totals: dict[str, Any] = {
            "samples_recorded": 0,
            "wait_governor_applied": 0,
            "wait_governor_spared_high_conf": 0,
            "triggers": 0,
            "peak_p_loop": None,
            "last_h_top20": None,
            "nov8_window": 12,
        }

        # Wave 1: Shared-VRAM page reuse & recompute avoidance stats
        self._shared_vram_stats: dict[str, Any] = {
            "mount_count": 0,
            "last_shared_pages_reused": 0,
            "last_allocated_pages": 0,
            "last_view_cache_hit": False,
            "cumulative_shared_pages_reused": 0,
            "cumulative_allocated_pages": 0,
            "view_cache_hits": 0,
            "tokens_recompute_avoided": 0,
        }

        # Wave 2: Live SIGKV multi-agent operator console state
        self._sigkv_lock = threading.RLock()
        self._sigkv_confirm_token: str = f"sigkv_{secrets.token_hex(16)}"
        self._sigkv_hotswap_history: deque[dict[str, Any]] = deque(maxlen=40)
        self._sigkv_swapped_brick_ids: set[str] = set()
        self._sigkv_last_active: list[dict[str, Any]] = []

        # Live SSE event subscribers (initialized before PerfMonitor so callbacks can emit)
        self._sse_lock = threading.Lock()
        self._sse_subscribers: list[queue.Queue[tuple[str, dict[str, Any]]]] = []
        self.event_journal = UnifiedEventJournal(capacity=2048)

        # Short-TTL cache for engine /metrics and arena polling inside PerfMonitor & Timeline
        self._metrics_cache_lock = threading.Lock()
        self._metrics_cache_ts: float = 0.0
        self._metrics_cache: dict[str, Any] = {}
        self._arena_cache_ts: float = 0.0
        self._arena_cache: dict[str, Any] = {}
        self._live_timeline_spans: dict[str, dict[str, Any]] = {}

        # Bounded thread-safe performance telemetry recorder
        self.perf = PerfMonitor(
            on_sample=self._on_perf_sample,
            metrics_getter=self._get_engine_metrics,
        )

        self.last_mount_info: dict[str, Any] = {
            "bus_revision": self.bus_revision,
            "checkpoint_id": None,
            "compose_ms": 0.0,
            "total_tokens": 0,
            "total_pages": 0,
            "shared_pages_reused": 0,
            "allocated_pages": 0,
            "view_cache_hit": False,
            "inline_count": 0,
            "synced_at": None,
        }

        default_tid = "thr_main"
        self.threads: dict[str, dict[str, Any]] = {
            default_tid: {
                "id": default_tid,
                "title": "Main Workbench",
                "parent_id": None,
                "fork_turn_index": None,
                "base_checkpoint_id": None,
                "horizon_rank": None,
                "horizon_immutable": False,
                "strip_summaries": False,
                "turns": [],
                "created_at": round(time.time(), 3),
            }
        }
        self.active_thread_id: str = default_tid

        # WebMCP tool registry & dispatch coordination
        self.webmcp_tools: dict[str, dict[str, Any]] = {}
        self._pending_webmcp: dict[str, dict[str, Any]] = {}
        self.register_builtin_cockpit_tools()

        # Single-use approvals bound to (call_id, args_sha256)
        self.pending_approvals: dict[str, dict[str, Any]] = {}
        self.answers = stopping.Answers()

        # Undoable StudioEvent log
        self.undo_stack: list[dict[str, Any]] = []
        self.agent_runs = AgentRuns(self)
        self.terminals = Terminals(self)
        self._file_marks: dict[str, tuple[tuple[int, ...], str]] = {}  # of files in the undo list (`undo_marks.mark_now`)

        # External derived SQLite catalog
        self.catalog = StudioCatalog(
            workspace_root=self.workspace_root,
            guardrails=self.guardrails,
            catalog_path=eff_catalog_path,
            extra_receipts_dirs=extra_receipts_dirs,
        )

        # External SQLite Hybrid GraphRAG search index (`Exact + 5-arg FTS5 + 1-hop PPR`)
        self.mem_search_path = self.state_dir / f"mem_search_{ws_sha}.db"
        self.mem_search = StudioMemSearchIndex(
            self.mem_search_path,
            guardrail_allow=self._mem_search_base_allow,
        )
        self._indexed_by: Any = None  # the rules and cuts that the last sync of the index went by
        self._open_folders: tuple[str, dict[str, bool]] = ("", {})  # these rules -> folder: whether they let anybody in

        # L1 Hippocampal Pre-Mount Index & Sensor #2 Confidence-Gated Brick Router
        _cfg_vals = self.config_store.values()
        self.hippocampal_index = HippocampalIndex(
            confidence_config=RouterConfidenceConfig.from_config_values(_cfg_vals),
        )

        # Seam 1 (Auto-Router v2) + Seam 2 (AST-CoW Watcher, 75% Context Lifecycle, Seam 3 Telemetry)
        self.auto_router = AutoRouterV2(
            enabled=bool(_cfg_vals.get("auto_router_enabled", True)),
            compose_mode_k_threshold=int(_cfg_vals.get("compose_mode_k_threshold", 8)),
            sigreg_margin_threshold=float(_cfg_vals.get("router_sigreg_margin_threshold", 0.047)),
        )
        self.auto_router.compose_setting = lambda: self.compose_setting()  # late: a copy of a folder follows the folder
        self.cow_tracker = WorkspaceCoWTracker(
            self.hippocampal_index,
            skip_cosmetic=bool(_cfg_vals.get("ast_cow_skip_cosmetic", True)),
        )
        self.context_lifecycle = ContextLifecycleManager(
            fill_threshold=float(_cfg_vals.get("context_reset_fill_threshold", 0.75)),
            default_max_tokens=int(_cfg_vals.get("default_max_tokens", DEFAULT_THINKING_MAX_TOKENS)),
        )
        self.agent_telemetry_path = (
            (self.state_dir / f"agent_telemetry_{ws_sha}.jsonl") if self.auto_persist else None
        )
        self.agent_telemetry = AgentTelemetryLog(path=self.agent_telemetry_path)

        # Composable, Versioned, Forkable Memory Core (.kvcore/) binding (optional, backward-compatible)
        self.active_memory_core: Optional[MemoryCore] = None
        self.voe_controller = UnifiedVoEController()
        if memory_core is not None:
            self.attach_memory_core(memory_core, apply_overrides=True)

        # Self-Improving 16-Mode Reflection Engine, 75% Wrap & Reflect Monitor & Sensor #6 Drift Monitor
        _refl_cfg = ReflectionConfig.from_config_values(_cfg_vals)
        self.reflection_engine = SessionReflectionEngine(
            config=_refl_cfg,
            hippocampal_index=self.hippocampal_index,
            config_store=self.config_store,
            lessons_path=self.workspace_root / ".kvbrain" / "lessons.md",
        )
        self.checkpoint_monitor = ContextCheckpointMonitor(
            wrap_reflect_threshold_pct=_refl_cfg.wrap_reflect_threshold_pct,
            urgent_threshold_pct=_refl_cfg.urgent_wrap_threshold_pct,
            default_mode_pack=_refl_cfg.default_mode_pack,
        )
        self.drift_monitor = EnvelopeDriftMonitor(
            rehearsal_rate_threshold=_refl_cfg.drift_alert_rehearsal_rate,
            parse_failure_rate_threshold=_refl_cfg.drift_alert_parse_failure_rate,
            think_visible_ratio_threshold=_refl_cfg.drift_alert_think_ratio,
        )

        # Dual-Lane Live KV-GraphRAG OS Arena & Flight Recorder (Wave U4)
        self.arena = ArenaEngine(self, traces_dir=arena_traces_dir)

        # Load persisted external Vault, runtime params & snapshots (outside workspace!)
        self._load_persisted_vault()
        self._load_runtime_params()
        self._load_persisted_snapshots()
        self._load_persisted_pinned_libraries()

        # Persistent Time-Machine SQLite DB + Pi JSONL mirror, External MCP Client & Unified Tool Registry
        self.time_machine_path = (self.state_dir / f"timemachine_{ws_sha}.db") if self.auto_persist else Path(":memory:")
        self.session_tree_jsonl_path = (self.state_dir / f"session_tree_{ws_sha}.jsonl") if self.auto_persist else None
        self.time_machine = StudioTimeMachineDB(
            self.time_machine_path,
            workspace_root=self.workspace_root,
            session_jsonl_path=self.session_tree_jsonl_path,
        )
        self.mcp_servers_path = self.state_dir / f"mcp_servers_{ws_sha}.json"
        self.mcp_client = StudioMCPClientManager(
            config_path=self.mcp_servers_path,
            workspace_root=self.workspace_root,
            guardrails=self.guardrails,
            auto_persist=self.auto_persist,
        )
        self.tool_registry = StudioToolRegistry(self, mcp_client=self.mcp_client)
        self._hydrate_persisted_threads()
        self.deck = DeckAgain(self)
        self.undo_kept = UndoKept(self, self.state_dir / f"undo_{ws_sha}.db" if self.auto_persist else None)
        # "secrets": the rules close every folder of that name to models, also if somebody opens the home folder as a project
        self.shelf = Shelf(self, self.state_dir / "secrets" / f"kept_by_undo_{ws_sha}.db" if self.auto_persist else None)
        self.shelf.tidy()
        self.undo_stack = self.undo_kept.load()
        self.undo_kept.keep(look=True)  # a rule may have come meanwhile
        self.on_card = OnCard(self)
        self.kept = Kept(self)
        self._fronts.tidy(keep={*self.vault_bricks, *self.deck.ids(), bf.MAP_ID, "t0_repo_anchor"})
        self.record = Record(self)
        self.forget_left = ForgetLeft(self)

    # ------------------------------------------------------------------
    # External Persisted Vault & Runtime Params (Outside Workspace)
    # ------------------------------------------------------------------

    def _load_persisted_vault(self) -> None:
        if not self.vault_path.exists():
            return
        try:
            raw = json.loads(self.vault_path.read_text(encoding="utf-8"))
            items = raw.get("bricks") if isinstance(raw, dict) else {}
            if not isinstance(items, dict):
                return
            loaded: dict[str, dict[str, Any]] = {}
            for vid, vb in items.items():
                if not isinstance(vb, dict):
                    continue
                rel_file = vb.get("file") or vb.get("source_file")
                if rel_file and not self.guardrails.is_path_visible_to_agent(str(rel_file)):
                    continue
                ent_check = {
                    "id": str(vb.get("id") or vid),
                    "uri": f"file://{rel_file}" if rel_file else "",
                    "tags": list(vb.get("tags") or []),
                }
                if not self.guardrails.is_entity_visible(ent_check, actor="agent"):
                    continue
                vb.setdefault("residency", "TEXT_ONLY")
                vb.setdefault("tier", "T4")
                loaded[str(vid)] = vb
            with self._lock:
                self.vault_bricks = loaded
        except Exception:
            pass

    def _save_persisted_vault(self) -> bool:
        """False: the file on disk is still the one from before."""
        if not self.auto_persist or getattr(self._doing, "quiet", False):
            return True
        self._hold_vault()
        with self._lock:
            payload = {
                "version": 2,
                "workspace": str(self.workspace_root),
                "updated_at": round(time.time(), 3),
                "bricks": copy.deepcopy(self.vault_bricks),
            }
        try:
            self.vault_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.vault_path.with_suffix(".json.tmp")
            owner_only(tmp)
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(tmp, self.vault_path)
            return True
        except OSError:
            return False

    def _load_runtime_params(self) -> None:
        if not self.runtime_params_path.exists():
            return
        try:
            raw = json.loads(self.runtime_params_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                if raw.get("dpo_scale") is not None:
                    val = validate_dpo_scale(float(raw["dpo_scale"]))
                    self.runtime_params["dpo_scale"] = val
                    if hasattr(self.adapter, "set_dpo_scale"):
                        self.adapter.set_dpo_scale(val)
                if raw.get("loop_detector_profile") is not None:
                    prof = validate_loop_detector_profile(str(raw["loop_detector_profile"]))
                    self.runtime_params["loop_detector_profile"] = prof
                if raw.get("loop_breaker_mode") is not None:
                    lbm = validate_loop_breaker_mode(str(raw["loop_breaker_mode"]))
                    self.runtime_params["loop_breaker_mode"] = lbm
                    if hasattr(self.adapter, "set_loop_breaker_mode"):
                        self.adapter.set_loop_breaker_mode(lbm)
                if raw.get("context_mode") is not None:
                    self.runtime_params["context_mode"] = validate_context_mode(str(raw["context_mode"]))
        except Exception:
            pass

    def _save_runtime_params(self) -> None:
        if not self.auto_persist:
            return
        try:
            self.runtime_params_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.runtime_params_path.with_suffix(".json.tmp")
            owner_only(tmp)
            tmp.write_text(json.dumps(self.runtime_params, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, self.runtime_params_path)
        except OSError:
            pass

    def _load_persisted_snapshots(self) -> None:
        if not self.snapshots_path.exists():
            return
        try:
            raw = json.loads(self.snapshots_path.read_text(encoding="utf-8"))
            items = raw.get("snapshots") if isinstance(raw, dict) else raw
            if not isinstance(items, list):
                return
            loaded: list[dict[str, Any]] = []
            for snap in items:
                if not isinstance(snap, dict) or not snap.get("id"):
                    continue
                loaded.append(copy.deepcopy(snap))
            with self._lock:
                self.snapshots = loaded
                self._cuts_made = bool(isinstance(raw, dict) and raw.get("cuts_made"))
                self._cuts.look(again=True)
        except Exception:
            pass

    def _save_persisted_snapshots(self) -> None:
        if not self.auto_persist:
            return
        with self._lock:
            payload = {
                "version": 1,
                "workspace": str(self.workspace_root),
                "updated_at": round(time.time(), 3),
                "snapshots": copy.deepcopy(self.snapshots),
                **({"cuts_made": True} if self._cuts_made else {}),
            }
        try:
            self.snapshots_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.snapshots_path.with_suffix(".json.tmp")
            owner_only(tmp)
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(tmp, self.snapshots_path)
        except OSError:
            pass

    def _load_persisted_pinned_libraries(self) -> None:
        if not self.pinned_libraries_path.exists():
            return
        try:
            raw = json.loads(self.pinned_libraries_path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(raw, dict):
            return
        libs = raw.get("libraries")
        if not isinstance(libs, list):
            return
        cleaned: list[dict[str, Any]] = []
        for item in libs:
            if not isinstance(item, dict) or not item.get("id") or not item.get("name"):
                continue
            cleaned.append(dict(item))
        with self._lock:
            self.pinned_libraries = cleaned

    def _save_persisted_pinned_libraries(self) -> None:
        if not self.auto_persist:
            return
        with self._lock:
            payload = {
                "version": 1,
                "workspace": str(self.workspace_root),
                "updated_at": round(time.time(), 3),
                "libraries": copy.deepcopy(self.pinned_libraries),
            }
        try:
            self.pinned_libraries_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.pinned_libraries_path.with_suffix(".json.tmp")
            owner_only(tmp)
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(tmp, self.pinned_libraries_path)
        except OSError:
            pass

    def _expand_and_hash_library_paths(
        self,
        raw_paths: Sequence[str],
        *,
        kv_type: str = "q8_0",
        max_files: Optional[int] = None,
    ) -> dict[str, Any]:
        """Resolve & hash static workspace files/folders for a read-only KVB3 library pack."""
        if not raw_paths:
            raise ValueError("At least one workspace file or directory path is required")
        seen: set[str] = set()
        resolved_files: list[tuple[str, Path]] = []
        taken_along = self._kinds_of_a_folder()

        for raw in raw_paths:
            s = str(raw or "").strip().strip("/")
            if not s:
                continue
            p_cand = (self.workspace_root / s).resolve(strict=False)
            if not p_cand.is_relative_to(self.workspace_root):
                raise ValueError(f"Path outside workspace rejected: {raw!r}")
            if not p_cand.exists():
                raise ValueError(f"Path not found in workspace: {raw!r}")
            if p_cand.is_file():
                rel = p_cand.relative_to(self.workspace_root).as_posix()
                if rel not in seen:
                    seen.add(rel)
                    resolved_files.append((rel, p_cand))
            elif p_cand.is_dir():
                inside = p_cand.relative_to(self.workspace_root).parts
                # a folder that was asked for by its own name is taken as it is
                skip = not set(inside) & set(BUILT)
                source = git_source.source_in_built(str(self.workspace_root))
                for child in sorted(p_cand.rglob("*")):
                    if not child.is_file():
                        continue
                    rel_parts = child.relative_to(self.workspace_root).parts
                    if any(part in (".git", "node_modules", "__pycache__", ".venv", "venv") for part in rel_parts) or skip and source.leaves_out("/".join(rel_parts)):
                        continue
                    if not taken_along(child):
                        continue
                    rel = child.relative_to(self.workspace_root).as_posix()
                    if rel not in seen:
                        seen.add(rel)
                        resolved_files.append((rel, child))
                        if max_files is not None and len(resolved_files) >= max_files:
                            break
            if max_files is not None and len(resolved_files) >= max_files:
                break

        if not resolved_files:
            raise ValueError("No indexable text/code files found in selected paths")

        resolved_files.sort(key=lambda x: x[0])
        h = hashlib.sha256()
        total_bytes = 0
        total_chars = 0
        for rel, fpath in resolved_files:
            data = fpath.read_bytes()
            total_bytes += len(data)
            try:
                total_chars += len(data.decode("utf-8", errors="ignore"))
            except Exception:
                total_chars += len(data)
            h.update(rel.encode("utf-8"))
            h.update(b"\0")
            h.update(str(len(data)).encode("ascii"))
            h.update(b"\0")
            h.update(hashlib.sha256(data).digest())
            h.update(b"\n")

        eff_kv = "f16" if str(kv_type or "").strip().lower() == "f16" else "q8_0"
        est_tokens = max(1, total_chars // 4)
        bytes_per_tok = 25.82 * 1024.0 if eff_kv == "f16" else 13.6 * 1024.0
        est_kvb3_bytes = int(round(est_tokens * bytes_per_tok))
        est_kvb3_mib = round(est_kvb3_bytes / (1024.0 * 1024.0), 2)
        tbw_pct = round((est_kvb3_bytes / (20.0 * 1e9)) * 100.0, 3)

        return {
            "files": [rel for rel, _ in resolved_files],
            "file_count": len(resolved_files),
            "source_bytes": total_bytes,
            "est_tokens": est_tokens,
            "kv_type": eff_kv,
            "est_kvb3_bytes": est_kvb3_bytes,
            "est_kvb3_mib": est_kvb3_mib,
            "tbw_pct_of_24h_cap": tbw_pct,
            "source_sha256": h.hexdigest()[:16],
        }

    def list_canonical_primers(self) -> list[dict[str, Any]]:
        """Return the leakage-scrubbed Canonical Domain Primer registry (`v1.1` golden-hash locked)."""
        return list_canonical_primers()

    def get_v7_bus_layout(self) -> dict[str, Any]:
        """Compute the V7 Shared-Prefix Bus Order preview:
        `[B0_canon | ordered immutable libs | T0_repo_map | workspace | hot | binder]`.
        """
        with self._lock:
            bricks = list(self.active_bricks)
        ro_libs: list[dict[str, Any]] = []
        t0_map: list[dict[str, Any]] = []
        workspace: list[dict[str, Any]] = []
        hot: list[dict[str, Any]] = []
        primer_ids: list[str] = []

        for b in bricks:
            tier = str(b.get("tier") or "T1")
            if b.get("pinned_library_id") or b.get("prefix_zone") == "immutable_library":
                ro_libs.append({"id": b["id"], "title": b.get("title", b["id"]), "primer_id": b.get("primer_id")})
                if b.get("primer_id") and b["primer_id"] not in primer_ids:
                    primer_ids.append(str(b["primer_id"]))
            elif tier == "T0":
                t0_map.append({"id": b["id"], "title": b.get("title", b["id"])})
            elif tier == "T2":
                hot.append({"id": b["id"], "title": b.get("title", b["id"])})
            else:
                workspace.append({"id": b["id"], "title": b.get("title", b["id"]), "tier": tier})

        return {
            "spec": "V7_SHARED_PREFIX",
            "canonical_primers": primer_ids,
            "shared_prefix_immutable": ro_libs,
            "mutable_repo_map": t0_map,
            "mutable_workspace": workspace,
            "mutable_hot": hot,
            "prefix_shareable": bool(ro_libs),
        }

    def list_pinned_libraries(self, view: Optional[CallerView] = None) -> dict[str, Any]:
        """List manually pinned read-only KVB3 library packs with live source-drift detection."""
        is_agent = view is not None and view.principal != "human"
        with self._lock:
            raw_libs = copy.deepcopy(self.pinned_libraries)

        out_libs: list[dict[str, Any]] = []
        total_mib = 0.0
        for lib in raw_libs:
            files = [str(f) for f in lib.get("files") or []]
            if is_agent and any(not self.guardrails.is_path_visible_to_agent(f) for f in files):
                continue
            # Live drift check against current disk bytes
            drift_status = "sealed_readonly"
            try:
                cur = self._expand_and_hash_library_paths(files, kv_type=str(lib.get("kv_type") or "q8_0"))
                if cur["source_sha256"] != lib.get("source_sha256"):
                    drift_status = "stale_source_changed"
            except Exception:
                drift_status = "missing_source"

            # Backwards-compatible canonical primer enrichment for pre-Wave-U1 manifests
            primer_id = lib.get("primer_id")
            if primer_id:
                try:
                    primer = get_canonical_primer(str(primer_id))
                except ValueError:
                    primer = recommend_canonical_primer_for_files(files)
            else:
                primer = recommend_canonical_primer_for_files(files)

            item = {
                **lib,
                "primer_id": primer.primer_id,
                "primer_label": primer.label,
                "primer_hash_hex": lib.get("primer_hash_hex") or primer.primer_hash_hex,
                "primer_text_sha256": lib.get("primer_text_sha256") or primer.text_sha256,
                "state_kind": lib.get("state_kind") or "STRIPPED",
                "snapshot_slots_required": int(lib.get("snapshot_slots_required", 0)),
                "kvb3_verified": bool(lib.get("kvb3_verified", False)),
                "drift_status": drift_status,
                "ongoing_read_wear_bytes": 0,
            }
            if is_agent and item.get("kvb3_path"):
                item["kvb3_path"] = Path(str(item["kvb3_path"])).name
            out_libs.append(item)
            total_mib += float(item.get("est_kvb3_mib") or 0.0)

        return {
            "ok": True,
            "policy": {
                "auto_active_spill": "OFF",
                "manual_readonly_libraries": "ENABLED",
                "ongoing_read_wear_bytes": 0,
                "tbw_24h_cap_gb": 20.0,
            },
            "storage_topology": {
                "mutable_spill_dir": "OFF (Optane-ready)",
                "readonly_library_dirs": "Gen5 NVMe RAID0 (0 B/read)",
                "index_dir": "External SQLite + L0",
            },
            "primers": list_canonical_primers(),
            "bus_layout": self.get_v7_bus_layout(),
            "exp_f3_gate": load_exp_f3_gate_summary(
                self.workspace_root,
                extra_receipts_dirs=None if is_agent else self.catalog.extra_receipts_dirs,
            ),
            "libraries": out_libs,
            "total_pinned_packs": len(out_libs),
            "total_est_kvb3_mib": round(total_mib, 2),
        }

    def pin_readonly_library(
        self,
        *,
        name: str,
        paths: Sequence[str],
        note: str = "",
        kv_type: str = "q8_0",
        primer_id: Optional[str] = None,
        kvb3_path: Optional[str] = None,
        keyed_2r_key: Optional[str] = None,
        keyed_2r_mac: Optional[str] = None,
        confirm_one_time_write: bool = False,
    ) -> dict[str, Any]:
        """Manually pin a static read-only KVB3 library pack (write-once, 0 B/read SSD wear)."""
        clean_name = str(name or "").strip()[:80]
        if not clean_name:
            raise ValueError("Library pack name is required")
        if not confirm_one_time_write:
            raise ValueError("Explicit confirm_one_time_write=True is required to pin a read-only library pack")

        stats = self._expand_and_hash_library_paths(paths, kv_type=kv_type)
        raw_pid = str(primer_id or "").strip()
        if raw_pid and raw_pid.lower() != "auto":
            primer = get_canonical_primer(raw_pid)
        else:
            primer = recommend_canonical_primer_for_files(stats["files"])

        pack_id = f"lib_{uuid.uuid4().hex[:8]}"

        # Optional fail-closed KVB3 v3.0 artifact verification when a compiled .kvb3 path is supplied
        verified_kvb3_path: Optional[str] = None
        kvb3_verified = False
        kvb3_idx_k_contiguous: Optional[bool] = None
        kvb3_n_tokens: Optional[int] = None
        kvb3_payload_hash_hex: Optional[str] = None
        kvb3_identity: Optional[dict[str, Any]] = None
        kvb3_model_id: Optional[str] = None
        resolved_keyed_2r_mac: Optional[str] = str(keyed_2r_mac or "").strip().lower() or None
        index_state = "manifest_pinned"
        clean_kvb3 = str(kvb3_path or "").strip()
        if clean_kvb3:
            kp = Path(clean_kvb3)
            if not kp.is_absolute():
                kp = (self.workspace_root / kp).resolve(strict=False)
            else:
                kp = kp.resolve(strict=False)
            if not kp.is_file():
                raise ValueError(f"KVB3 artifact not found: {clean_kvb3!r}")
            from kvlink.kvb_format import (
                KvbSectionKind,
                find_contiguous_idx_k_range,
                read_kvb3,
            )
            try:
                brick = read_kvb3(kp, verify_sections=True)
            except Exception as exc:
                raise ValueError(f"Fail-closed KVB3 verification failed: {exc}") from exc
            _qsa_kinds = (int(KvbSectionKind.ATTN_K), int(KvbSectionKind.ATTN_V), int(KvbSectionKind.ATTN_KV_GROUP))
            for sec in brick.sections:
                if int(sec.kind) in _qsa_kinds and is_zero_filled_qsa_payload(sec.payload):
                    raise ValueError(
                        f"Table 191 fail-closed reject: KVB3 artifact contains zero-filled QSA section "
                        f"(kind={sec.kind}, layer={sec.layer})"
                    )
            # KV computed after one primer is wrong after another, so the file's stamp has to match the pack's primer.
            stamp = brick.superblock.primer_hash
            if stamp != primer.primer_hash:
                stamped = next((p for p in CANONICAL_DOMAIN_PRIMERS.values() if p.primer_hash == stamp), None)
                if stamped is None or (raw_pid and raw_pid.lower() != "auto"):
                    raise ValueError(
                        f"KVB3 file was built with primer {stamped.primer_id if stamped else stamp.hex()}, "
                        f"but this library uses {primer.primer_id} ({primer.primer_hash_hex})"
                    )
                primer = stamped
            kvb3_identity = {
                "model_arch_id": brick.superblock.model_arch_id.hex(),
                "params_hash": brick.superblock.params_hash.hex(),
                "encoding_id": int(brick.superblock.encoding_id),
            }
            kvb3_model_id = self._live_native_model_id()
            idx_range = find_contiguous_idx_k_range(brick)
            verified_kvb3_path = str(kp)
            kvb3_verified = True
            kvb3_idx_k_contiguous = idx_range is not None
            kvb3_n_tokens = int(brick.superblock.n_tokens)
            kvb3_payload_hash_hex = brick.superblock.payload_hash.hex()
            if keyed_2r_key is not None and str(keyed_2r_key):
                resolved_keyed_2r_mac = compute_keyed_2r_mac(
                    kvb3_payload_hash_hex,
                    str(keyed_2r_key),
                    brick_id=f"kvb3:{pack_id}",
                )
            index_state = "kvb3_verified_on_disk"

        pack: dict[str, Any] = {
            "id": pack_id,
            "name": clean_name,
            "note": str(note or "").strip()[:240],
            "input_paths": [str(p).strip() for p in paths if str(p).strip()],
            "files": stats["files"],
            "file_count": stats["file_count"],
            "source_bytes": stats["source_bytes"],
            "est_tokens": stats["est_tokens"],
            "format": "kvb3",
            "kv_type": stats["kv_type"],
            "primer_id": primer.primer_id,
            "primer_label": primer.label,
            "primer_hash_hex": primer.primer_hash_hex,
            "primer_text_sha256": primer.text_sha256,
            "state_kind": "STRIPPED",
            "snapshot_slots_required": 0,
            "kvb3_path": verified_kvb3_path,
            "kvb3_verified": kvb3_verified,
            "kvb3_idx_k_contiguous": kvb3_idx_k_contiguous,
            "kvb3_n_tokens": kvb3_n_tokens,
            "kvb3_payload_hash_hex": kvb3_payload_hash_hex,
            "kvb3_identity": kvb3_identity,
            "kvb3_model_id": kvb3_model_id,
            "keyed_2r_mac": resolved_keyed_2r_mac,
            "est_kvb3_bytes": stats["est_kvb3_bytes"],
            "est_kvb3_mib": stats["est_kvb3_mib"],
            "est_provenance": "derived",
            "tbw_pct_of_24h_cap": stats["tbw_pct_of_24h_cap"],
            "source_sha256": stats["source_sha256"],
            "readonly": True,
            "immutable": True,
            "index_state": index_state,
            "read_hits": 0,
            "ongoing_read_wear_bytes": 0,
            "created_at": round(time.time(), 3),
        }
        with self._lock:
            prev_libs = copy.deepcopy(self.pinned_libraries)
            self.pinned_libraries.append(pack)
        self._save_persisted_pinned_libraries()
        undo_ev = self._push_undo(
            "pinned_library_add",
            f"Pinned read-only KVB3 library '{clean_name}' ({stats['file_count']} files · {primer.primer_id})",
            {"pinned_libraries": prev_libs},
        )
        self.emit("state_sync", {"reason": "pinned_library_add", "pack_id": pack["id"]})
        return {"ok": True, "library": pack, "undo_event_id": undo_ev["id"]}

    def delete_pinned_library(self, pack_id: str) -> dict[str, Any]:
        """Remove a manually pinned read-only KVB3 library pack from the manifest."""
        pid = str(pack_id or "").strip()
        with self._lock:
            idx = next((i for i, p in enumerate(self.pinned_libraries) if p.get("id") == pid), None)
            if idx is None:
                raise KeyError(f"Pinned library pack not found: {pid}")
            prev_libs = copy.deepcopy(self.pinned_libraries)
            removed = self.pinned_libraries.pop(idx)
        self._save_persisted_pinned_libraries()
        undo_ev = self._push_undo(
            "pinned_library_delete",
            f"Unpinned library '{removed.get('name', pid)}'",
            {"pinned_libraries": prev_libs},
        )
        self.emit("state_sync", {"reason": "pinned_library_delete", "pack_id": pid})
        return {"ok": True, "deleted_id": pid, "undo_event_id": undo_ev["id"]}

    def _unmount_invalid_brick_fail_closed(
        self,
        *,
        brick_id: str,
        reason_code: str,
        error: str,
        pack_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Table 191 Fail-Closed Invalid-Brick Unmount: seq_len=0, purge active mounts & staged KV/GDN handles."""
        def _evict_backend(bid: str) -> None:
            if hasattr(self.adapter, "evict_brick"):
                try:
                    self.adapter.evict_brick(bid)
                except Exception:
                    pass

        receipt = self.brick_mount_guard.force_unmount(
            brick_id,
            reason_code=reason_code,
            error=error,
            evict_fn=_evict_backend,
        )
        removed_ids: list[str] = []
        with self._lock:
            kept: list[dict[str, Any]] = []
            for b in self.active_bricks:
                if b.get("id") == brick_id or (pack_id is not None and b.get("pinned_library_id") == pack_id):
                    removed_ids.append(str(b.get("id") or ""))
                    self._active_helios_ids.pop(str(b.get("id") or ""), None)
                    self._active_brick_keys.pop(str(b.get("id") or ""), None)
                    self.brick_page_map.pop(str(b.get("id") or ""), None)
                else:
                    kept.append(b)
            self.active_bricks = kept
            self._active_helios_ids.pop(brick_id, None)
            self._active_brick_keys.pop(brick_id, None)
            self.brick_page_map.pop(brick_id, None)
            if pack_id is not None:
                for p in self.pinned_libraries:
                    if p.get("id") == pack_id:
                        p["kvb3_verified"] = False
                        p["index_state"] = "unmounted_invalid_brick"
                        p["last_mount_mode"] = "fail_closed_unmounted"
                        p["last_seq_len"] = 0
                        break
            self.bus_revision += 1
        self._save_persisted_pinned_libraries()
        self.emit(
            "state_sync",
            {
                "reason": TABLE191_POLICY_ID,
                "brick_id": brick_id,
                "pack_id": pack_id,
                "unmounted": True,
                "seq_len": 0,
                "reason_code": reason_code,
            },
        )
        return {
            **receipt.to_dict(),
            "mounted_files": [],
            "mounted_count": 0,
            "removed_brick_ids": removed_ids,
            "mount_mode": "fail_closed_unmounted",
            "bus_layout": self.get_v7_bus_layout(),
        }

    def verify_and_mount_kvb_brick(
        self,
        brick_id: str,
        *,
        kvb_path: str | Path | None = None,
        qsa_payload: Any = None,
        seq_len: Optional[int] = None,
        expected_identity: Optional[Any] = None,
        require_identity: bool = False,
        keyed_2r_expected_mac: Optional[str] = None,
        keyed_2r_key: bytes | str | None = None,
        require_keyed_2r: bool = False,
        staged_kv_handle: Any = None,
        staged_gdn_handle: Any = None,
        decode_fn: Optional[Any] = None,
    ) -> dict[str, Any]:
        """Verify and mount a `.kvb`/`.kvb3` brick under Table 191 fail-closed unmount semantics."""
        def _evict_backend(bid: str) -> None:
            if hasattr(self.adapter, "evict_brick"):
                try:
                    self.adapter.evict_brick(bid)
                except Exception:
                    pass

        res = self.brick_mount_guard.verify_and_mount(
            brick_id,
            kvb_path=kvb_path,
            qsa_payload=qsa_payload,
            seq_len=seq_len,
            expected_identity=expected_identity,
            require_identity=require_identity,
            keyed_2r_expected_mac=keyed_2r_expected_mac,
            keyed_2r_key=keyed_2r_key,
            require_keyed_2r=require_keyed_2r,
            staged_kv_handle=staged_kv_handle,
            staged_gdn_handle=staged_gdn_handle,
            decode_fn=decode_fn,
            evict_fn=_evict_backend,
        )
        if not res.ok:
            return self._unmount_invalid_brick_fail_closed(
                brick_id=brick_id,
                reason_code=res.reason_code or REASON_BACKEND_REJECTED,
                error=res.error or f"Brick {brick_id!r} failed Table 191 verification",
            )
        return res.to_dict()

    def _live_native_model_id(self) -> Optional[str]:
        """Name of the running model when the backend holds KV; None when that is unknown or does not matter."""
        if not self._adapter_holds_kv():
            return None
        health = self.adapter.health()
        return str(health.get("model_id") or "") or None if health.get("live") else None

    def mount_pinned_library(self, pack_id: str, *, keyed_2r_key: Optional[str] = None) -> dict[str, Any]:
        """Mount a pinned read-only library pack onto the active KV bus (Table 191 fail-closed on invalid `.kvb3`)."""
        pid = str(pack_id or "").strip()
        with self._lock:
            pack = next((p for p in self.pinned_libraries if p.get("id") == pid), None)
            if pack is None:
                raise KeyError(f"Pinned library pack not found: {pid}")
            files = list(pack.get("files") or [])
            pack_primer_id = str(pack.get("primer_id") or recommend_canonical_primer_for_files(files).primer_id)
            pack_primer_hash = str(pack.get("primer_hash_hex") or "")
            pack_kvb3_path = pack.get("kvb3_path")
            pack_kvb3_verified = bool(pack.get("kvb3_verified", False))
            pack_keyed_2r_mac = pack.get("keyed_2r_mac")
            pack_identity = dict(pack.get("kvb3_identity") or {})
            pack_payload_hash = str(pack.get("kvb3_payload_hash_hex") or "")
            pack_model_id = str(pack.get("kvb3_model_id") or "")
            prev_active = copy.deepcopy(self.active_bricks)
            prev_vault = copy.deepcopy(self.vault_bricks)
            prev_lens = self.active_lens_id

        # Table 191 Fail-Closed Guard: whenever a .kvb3 artifact is attached, ALWAYS re-verify
        # on-disk schema, CRC32C/BLAKE2b integrity, non-zero QSA, and Keyed-2R key before mount!
        kvb3_brick_id = f"kvb3:{pid}"
        if pack_kvb3_path:
            self.brick_mount_guard.stage_handles(
                kvb3_brick_id,
                kv_handle={"pack_id": pid, "path": str(pack_kvb3_path)},
                gdn_handle={"pack_id": pid, "recurrent_layers": 30},
            )
            from kvlink.kvb_format import KvbIdentity

            # Check against what was pinned. Packs pinned before identities were recorded still get primer and payload.
            verify_res = self.brick_mount_guard.verify_and_mount(
                kvb3_brick_id,
                kvb_path=str(pack_kvb3_path),
                expected_identity=KvbIdentity(
                    model_arch_id=bytes.fromhex(pack_identity["model_arch_id"]) if pack_identity else None,
                    params_hash=bytes.fromhex(pack_identity["params_hash"]) if pack_identity else None,
                    encoding_id=int(pack_identity["encoding_id"]) if pack_identity else None,
                    primer_hash=bytes.fromhex(pack_primer_hash) if pack_primer_hash else None,
                ),
                keyed_2r_expected_mac=str(pack_keyed_2r_mac) if pack_keyed_2r_mac else None,
                keyed_2r_key=keyed_2r_key,
                require_keyed_2r=bool(pack_keyed_2r_mac),
            )
            if not verify_res.ok:
                return self._unmount_invalid_brick_fail_closed(
                    brick_id=kvb3_brick_id,
                    pack_id=pid,
                    reason_code=verify_res.reason_code or REASON_BACKEND_REJECTED,
                    error=verify_res.error or "KVB3 artifact failed Table 191 verification",
                )
            live_model = self._live_native_model_id() if pack_model_id else None
            mismatch = ""
            if pack_payload_hash and verify_res.payload_sha256 != pack_payload_hash:
                mismatch = "KVB3 file no longer holds the content that was pinned"
            elif live_model and live_model != pack_model_id:
                mismatch = f"KVB3 library was pinned for model {pack_model_id!r}, but {live_model!r} is running; pin it again"
            if mismatch:
                return self._unmount_invalid_brick_fail_closed(
                    brick_id=kvb3_brick_id, pack_id=pid, reason_code=REASON_INTEGRITY_MISMATCH, error=mismatch
                )
            pack_kvb3_verified = True  # just checked, so an earlier refusal does not stick

        # Try Helios P0-3 direct Stripped KVB3 registration when a verified .kvb3 artifact is attached
        kvb3_reg: Optional[dict[str, Any]] = None
        mount_mode = "source_t1_fallback"
        if pack_kvb3_path and pack_kvb3_verified and hasattr(self.adapter, "register_kvb3"):
            try:
                kvb3_reg = self.adapter.register_kvb3(
                    kvb3_brick_id,
                    str(pack_kvb3_path),
                    primer_hash_hex=pack_primer_hash,
                    state_stripped=True,
                )
                if kvb3_reg.get("ok"):
                    mount_mode = "kvb3_odirect_stripped"
                elif kvb3_reg.get("supported", True) and int(kvb3_reg.get("status") or 0) not in (404, 405, 501):
                    # Backend rejected a corrupt/tampered/wrong-key brick -> FAIL CLOSED & UNMOUNT!
                    return self._unmount_invalid_brick_fail_closed(
                        brick_id=kvb3_brick_id,
                        pack_id=pid,
                        reason_code=REASON_BACKEND_REJECTED,
                        error=str(kvb3_reg.get("error") or f"Backend rejected KVB3 brick {kvb3_brick_id!r}"),
                    )
            except Exception as exc:
                return self._unmount_invalid_brick_fail_closed(
                    brick_id=kvb3_brick_id,
                    pack_id=pid,
                    reason_code=REASON_BACKEND_REJECTED,
                    error=f"KVB3 registration raised fail-closed error: {exc}",
                )

        mounted: list[str] = []
        for rel in files:
            try:
                self.mount_file(rel, tier="T1", actor="human")
                mounted.append(rel)
            except Exception:
                continue

        # Tag mounted bricks with V7 Shared-Prefix immutable library metadata
        mounted_set = set(mounted)
        with self._lock:
            for b in self.active_bricks:
                if b.get("file") in mounted_set:
                    b["readonly"] = True
                    b["pinned_library_id"] = pid
                    b["primer_id"] = pack_primer_id
                    b["state_kind"] = "STRIPPED"
                    b["prefix_zone"] = "immutable_library"
                    b["mount_mode"] = mount_mode
            for p in self.pinned_libraries:
                if p.get("id") == pid:
                    p["read_hits"] = int(p.get("read_hits") or 0) + 1
                    p["last_mounted_at"] = round(time.time(), 3)
                    p["last_mount_mode"] = mount_mode
                    if mount_mode == "kvb3_odirect_stripped":
                        p["index_state"] = "kvb3_registered"
                        reg_res = (
                            (kvb3_reg or {}).get("result")
                            if isinstance((kvb3_reg or {}).get("result"), dict)
                            else ((kvb3_reg or {}).get("raw") if isinstance((kvb3_reg or {}).get("raw"), dict) else (kvb3_reg or {}))
                        )
                        p["last_kvb3_telemetry"] = {
                            "read_ms": reg_res.get("read_ms"),
                            "ram_bytes": reg_res.get("ram_bytes"),
                            "idx_k_contiguous": reg_res.get("idx_k_contiguous", p.get("kvb3_idx_k_contiguous")),
                            "idx_k_layers": reg_res.get("idx_k_layers"),
                            "snapshot_slots": reg_res.get("snapshot_slots", 0),
                            "elapsed_ms": (kvb3_reg or {}).get("elapsed_ms"),
                        }
                    updated_pack = copy.deepcopy(p)
                    break
            else:
                updated_pack = {}
        if mount_mode == "kvb3_odirect_stripped":
            telem = updated_pack.get("last_kvb3_telemetry") or {}
            try:
                est_toks = int(updated_pack.get("kvb3_tokens") or updated_pack.get("est_tokens") or 0)
                with self._lock:
                    ordered_now = self._order_bricks_by_laws(list(self.active_bricks))
                lib_prefix_toks = 0
                lib_total_toks = sum(int(b.get("tokens") or 0) for b in ordered_now)
                for b in ordered_now:
                    if b.get("pinned_library_id") == pid:
                        break
                    lib_prefix_toks += int(b.get("tokens") or 0)
                lib_edit_pos = (
                    round((lib_prefix_toks / float(lib_total_toks)) * 100.0, 2)
                    if lib_total_toks > 0
                    else 0.0
                )
                self.perf.record_kvlink(
                    rev=self.bus_revision,
                    n_bricks=max(1, len(mounted)),
                    total_tokens=est_toks,
                    total_pages=max(1, (est_toks + 63) // 64) if est_toks else 0,
                    compose_ms=float(telem.get("elapsed_ms") or telem.get("read_ms") or 0.0),
                    bytes_moved=int(telem["ram_bytes"]) if telem.get("ram_bytes") is not None else None,
                    read_ms=float(telem["read_ms"]) if telem.get("read_ms") is not None else None,
                    io_mode="pread-odirect",
                    brick_format="kvb3",
                    crc_verified=True,
                    identity_verified=True,
                    edit_position_pct=lib_edit_pos,
                    edit_tokens=est_toks,
                    backend_mode=getattr(self.adapter, "name", None),
                    provenance="measured",
                )
            except Exception:
                pass
        self._save_persisted_pinned_libraries()
        undo_ev = self._push_undo(
            "kv_mount",
            f"Mounted read-only library '{updated_pack.get('name', pid)}' ({len(mounted)} files · {mount_mode})",
            {
                "active_bricks": prev_active,
                "vault_bricks": prev_vault,
                "active_lens_id": prev_lens,
            },
        )
        self.emit("state_sync", {"reason": "pinned_library_mount", "pack_id": pid, "mounted": len(mounted), "mount_mode": mount_mode})
        return {
            "ok": True,
            "library": updated_pack,
            "mounted_files": mounted,
            "mounted_count": len(mounted),
            "mount_mode": mount_mode,
            "kvb3_registration": kvb3_reg,
            "bus_layout": self.get_v7_bus_layout(),
            "ongoing_read_wear_bytes": 0,
            "undo_event_id": undo_ev["id"],
        }

    # ------------------------------------------------------------------
    # Hybrid GraphRAG Search (`mem.search`) & RAM Headroom Staging (0 Attention Cost)
    # ------------------------------------------------------------------

    MAX_HEADROOM_STAGED: int = 24
    SEARCH_INCOMPLETE = "Not every file could be searched; grep_code reads the files themselves."

    @staticmethod
    def _read_host_mem_available_gib() -> Optional[float]:
        """Read live host MemAvailable in GiB from `/proc/meminfo` (None if unavailable)."""
        try:
            for ln in Path(host_memory.MEMINFO_PATH).read_text(encoding="utf-8", errors="ignore").splitlines():
                if ln.startswith("MemAvailable:"):
                    parts = ln.split()
                    if len(parts) >= 2:
                        kb = float(parts[1])
                        return round(kb / (1024.0 * 1024.0), 2)
        except OSError:
            return None
        return None

    def _mem_search_base_allow(self, rel_path: str, tags: Sequence[str]) -> bool:
        """Hard Layer-1 guardrail floor for SQLite ingestion (denied paths NEVER enter DB)."""
        mode, _, resolved, _ = self.guardrails.evaluate_path_mode(rel_path)
        if resolved is None or mode == "deny":
            return False
        return True

    def _kinds_of_a_folder(self) -> Callable[[Path], bool]:
        """Which files are taken along when a whole folder is loaded."""
        if not self.guardrails.switches.on("list_all_text"):
            return lambda p: p.suffix.lower() in TEXT_ENDINGS
        secrets_too = not self.guardrails.hides_secrets()
        return lambda p: is_listed(str(p), True, secrets_too)

    def _files_on_disk(self) -> dict[str, tuple[int, ...]]:
        """The text files of the project as they are at this moment, in the order of `list_files`: name -> what is another one when
        the file is another one, or nothing for a link, which can lead elsewhere while all of that stays.

        The folders are read anew each time. That is not what took long (10,000 files: 0.07 s), asking the rules about every file
        was. A list that is kept would have to hear of each change, and a write through another name of the file, or into memory,
        or a disk that is mounted into the project say nothing.
        """
        all_kinds, secrets_too, ignored = self.guardrails.switches.on("list_all_text"), not self.guardrails.hides_secrets(), self.left_out_for_models()
        rules = self.guardrails.rules_now()
        known, asked = self._open_folders[1] if self._open_folders[0] == rules else {}, {}
        files: dict[str, tuple[int, ...]] = {}
        todo, source = [("", str(self.workspace_root))], git_source.source_in_built(str(self.workspace_root))
        while todo:
            above, folder = todo.pop()
            try:
                with os.scandir(folder) as found:
                    entries = sorted(found, key=lambda e: e.name)
            except OSError:
                continue  # it has gone, or nobody may look into it
            inner = []
            for e in entries:
                name = above + e.name
                try:
                    if e.is_dir(follow_symlinks=False):
                        if source.leaves_out(name) or name in ignored:
                            continue
                        if e.name not in SKIP_DIRS or name in source.folders:
                            asked[name] = known[name] if name in known else self._mem_search_base_allow(name, ())
                            if asked[name]:
                                inner.append((name + "/", e.path))
                    elif is_listed(e.path, all_kinds, secrets_too) and not source.leaves_out(name) and name not in ignored:
                        st = os.stat(e.path)
                        name.encode()
                        if st.st_size > LARGEST_LOOKED_THROUGH and not is_known_kind(e.name):
                            continue
                        if stat.S_ISREG(st.st_mode):
                            files[name] = () if e.is_symlink() else (st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino)
                except (OSError, UnicodeEncodeError):  # the second: its name is no text, so nobody could ask for it
                    continue
            todo += reversed(inner)
        self._open_folders = rules, asked
        return files

    def _sync_mem_search_index(self) -> dict[str, int]:
        """Incrementally sync visible workspace files, pinned RO libraries, and StudioGraph edges."""
        with self.guardrails.one_look():
            by = self.guardrails.rules_now(), self._cuts.look(), self._cuts.damage, self.guardrails.switches.on("list_all_text")
            files = self._files_on_disk()
        rel_paths = list(files)

        with self._lock:
            pinned_files: set[str] = set()
            for p in self.pinned_libraries:
                for rel in p.get("files") or []:
                    pinned_files.add(str(rel))
            mounted_map: dict[str, str] = {}
            for b in self.active_bricks:
                rel = b.get("file") or b.get("source_file")
                if rel:
                    mounted_map[str(rel)] = "VRAM_ACTIVE" if b.get("residency") == "VRAM_ACTIVE" else "MOUNTED_T1"
            staged_paths = set(self.headroom_staged.keys())

        for rel in sorted(pinned_files):
            if rel not in files:
                mode, _, resolved, _ = self.guardrails.evaluate_path_mode(rel)
                if resolved is not None and mode != "deny" and resolved.is_file():
                    rel_paths.append(rel)

        residency_by_file: dict[str, str] = {}
        for rel in rel_paths:
            if rel in mounted_map:
                residency_by_file[rel] = mounted_map[rel]
            elif rel in staged_paths:
                residency_by_file[rel] = "RAM_HEADROOM"
            elif rel in pinned_files:
                residency_by_file[rel] = "GEN5_READONLY"
            else:
                residency_by_file[rel] = "TEXT_ONLY"

        # Map StudioGraph file-backed entities & typed edges into `file:<rel>` IDs for 1-hop PPR
        snap = self.graph.snapshot()
        ent_to_file_eid: dict[str, str] = {}
        for eid, ent in (snap.get("entities") or {}).items():
            uri = str(ent.get("uri") or "")
            rel: Optional[str] = None
            if uri.startswith("file://"):
                rel = uri[len("file://") :].lstrip("/")
            elif ent.get("file"):
                rel = str(ent["file"]).lstrip("/")
            if rel:
                ent_to_file_eid[eid] = f"file:{rel}"

        extra_edges: list[tuple[str, str, str, Optional[float]]] = []
        for edge in snap.get("edges") or []:
            s_file = ent_to_file_eid.get(str(edge.get("from") or ""))
            d_file = ent_to_file_eid.get(str(edge.get("to") or ""))
            if s_file and d_file and s_file != d_file:
                extra_edges.append((s_file, d_file, str(edge.get("rel") or "links"), None))

        by = (*by, pinned_files)
        done = self.mem_search.sync_from_workspace(
            self.workspace_root,
            rel_paths,
            pinned_library_files=pinned_files,
            residency_by_file=residency_by_file,
            extra_edges=extra_edges,
            read=self._text_for_search,
            cut_state=self._cut_state,
            unchanged=files if by == self._indexed_by else {},
        )
        self._indexed_by = by
        return done

    def _cut_state(self, rel: str) -> int:
        if self._cuts.empty():  # looked up on disk each time; then no path has to be worked out
            return 0
        return self._cuts.version + 1 if self.has_cut(rel) else 0

    def _text_for_search(self, rel: str, path: Path) -> Optional[str]:
        """What a search may find in a file. None: a cut in it is in doubt, so nothing."""
        text = cuts.on_disk(path)
        try:
            return self.as_model_reads(rel, text)
        except cuts.CutUnclear:
            if self._cuts.damage:  # then no file fits, and the page says that; not one question for every file
                self.cut_waiting.pop(self._cut_path(rel), None)
            return None

    def mem_search_query(
        self,
        query: str,
        *,
        scope: str = "all",
        hops: int = 1,
        top_k: int = 10,
        skip: int = 0,
        seed_entities: Optional[Sequence[str]] = None,
        view: Optional[CallerView] = None,
    ) -> dict[str, Any]:
        """Run Mythos-hardened Hybrid GraphRAG search (`Exact + 5-arg FTS5 + Hub-Normalized 1-hop PPR`) under `CallerView`."""
        def now() -> tuple[CallerView, Any]:
            return self.resolve_view(view, actor="agent"), (*self.texts_so_far(), self.guardrails.rules_now())

        for again in (2, 1, 0):
            eff_view, since = now()
            res = self._mem_search_once(query, eff_view, scope=scope, hops=hops, top_k=top_k, skip=skip, seed_entities=seed_entities)
            # A file can be hidden or cut while the search runs. Its place and the numbers come from it too, so search again.
            if now() != (eff_view, since) or not all(self.is_path_visible_in_view(str(h["path"]), eff_view) for h in res["hits"]):
                continue
            changed = {str(h["path"]): self.mem_search.has_changed(self.workspace_root, str(h["path"])) for h in res["hits"]}
            if again and any(changed.values()):
                continue  # but what is written all the time, as a log is, counts as it was read for this question
            res["hits"] = [h for h in res["hits"] if changed[str(h["path"])] is not None]
            # Nobody can read a file that is shut, so nothing is said about it.
            unread = any(
                os.access(os.path.join(str(self.workspace_root), rel), os.R_OK) and self.is_path_visible_in_view(rel, eff_view)
                for rel in list(self.mem_search.unread)
            )
            return {**res, "note": self.SEARCH_INCOMPLETE} if unread else res
        return {**res, "hits": [], "total_candidates": 0, "note": self.SEARCH_INCOMPLETE}

    def _mem_search_once(
        self, query: str, eff_view: CallerView, *, scope: str, hops: int, top_k: int, skip: int = 0, seed_entities: Optional[Sequence[str]],
    ) -> dict[str, Any]:
        q = str(query or "").strip()
        sync_stats = self._sync_mem_search_index()

        # Per-request view visibility predicate (enforces Layer 1 guardrails + tags + Knowledge Horizon)
        vis_cache: dict[str, bool] = {}

        def _view_allow(rel_path: str, tags: Sequence[str]) -> bool:
            key = f"{rel_path}|{','.join(tags)}"
            if key in vis_cache:
                return vis_cache[key]
            ok = self.is_path_visible_in_view(rel_path, eff_view)
            if ok and eff_view.principal == "agent" and tags:
                ok = not {plain_tag(t) for t in tags} & self._denied_tags(eff_view.extra_deny_tags)
            vis_cache[key] = ok
            return ok

        mapped_seeds: list[str] = []
        for raw_seed in seed_entities or ():
            s = str(raw_seed or "").strip()
            if not s:
                continue
            rel_s: Optional[str] = None
            if s.startswith("file:"):
                rel_s = s[len("file:") :].lstrip("/")
            else:
                ent = self.graph.get_entity(s)
                if ent:
                    uri = str(ent.get("uri") or "")
                    if uri.startswith("file://"):
                        rel_s = uri[len("file://") :].lstrip("/")
                    elif ent.get("file"):
                        rel_s = str(ent["file"]).lstrip("/")
                else:
                    rel_s = s.lstrip("/")
            if rel_s and _view_allow(rel_s, ()):
                mapped_seeds.append(f"file:{rel_s}")

        with self.guardrails.one_look():  # `mem_search_query` asks about the hits once more
            res = self.mem_search.search(
                q,
                scope=scope,
                hops=hops,
                top_k=top_k,
                skip=skip,
                seed_entities=mapped_seeds,
                view_allow=_view_allow,
                view_asks_all=True,
            )

        with self._lock:
            staged_set = set(self.headroom_staged.keys())
            staged_count = len(self.headroom_staged)

        for h in res.get("hits") or []:
            rel = str(h.get("path") or "")
            brick = self._find_brick_by_path(rel)
            h["already_mounted"] = brick is not None
            h["mounted_tier"] = brick.get("tier") if brick else None
            h["already_staged"] = rel in staged_set
            est_tok = int(h.get("est_tokens") or 0)
            # Honest Q8_0 KVB3 RAM footprint estimate (~22 KiB/token for 35B-A3B KV pages)
            h["est_kv_ram_mib"] = round(max(0.05, est_tok * 0.022), 2)

        mem_gib = self._read_host_mem_available_gib()
        res["principal"] = eff_view.principal
        res["horizon_rank"] = eff_view.horizon_rank
        res["sync"] = sync_stats
        res["mem_available_gib"] = mem_gib
        res["headroom_floor_gib"] = host_memory.ram_floor_gib()
        res["staged_count"] = staged_count
        return res

    def list_headroom_staged(self, view: Optional[CallerView] = None) -> dict[str, Any]:
        """List speculative RAM Headroom staged candidates (0 active GPU attention tokens)."""
        eff_view = self.resolve_view(view, actor="agent")
        with self._lock:
            raw_items = [copy.deepcopy(v) for v in self.headroom_staged.values()]
        items: list[dict[str, Any]] = []
        for item in raw_items:
            rel = str(item.get("path") or "")
            if not self.is_path_visible_in_view(rel, eff_view):
                continue
            item["already_mounted"] = self._find_brick_by_path(rel) is not None
            items.append(item)
        mem_gib = self._read_host_mem_available_gib()
        floor_gib = host_memory.ram_floor_gib()
        return {
            "ok": True,
            "items": items,
            "count": len(items),
            "max_items": self.MAX_HEADROOM_STAGED,
            "total_est_tokens": sum(int(i.get("est_tokens") or 0) for i in items),
            "total_est_kv_ram_mib": round(sum(float(i.get("est_kv_ram_mib") or 0.0) for i in items), 2),
            "attention_tokens_cost": 0,
            "mem_available_gib": mem_gib,
            "headroom_floor_gib": floor_gib,
            "headroom_ok": mem_gib is None or mem_gib >= floor_gib,
        }

    def stage_to_headroom(
        self,
        rel_path: str,
        *,
        reason: str = "",
        score: Optional[float] = None,
        symbols: Optional[Sequence[str]] = None,
        scope: str = "workspace",
        actor: str = "human",
    ) -> dict[str, Any]:
        """Stage a search hit into calm RAM Headroom (0 active GPU attention tokens, never mutates active_bricks)."""
        if actor != "human":
            raise AccessDeniedByGuardrail("Human principal required to stage RAM headroom candidates")
        resolved, rel_posix, _ = self.guardrails.check_file_access(rel_path, op="read", actor="human")
        if not resolved.exists() or not resolved.is_file():
            raise FileNotFoundError(f"File not found: {rel_posix}")

        mem_gib = self._read_host_mem_available_gib()
        floor_gib = host_memory.ram_floor_gib()
        if mem_gib is not None and mem_gib < floor_gib:
            raise RuntimeError(
                f"Host MemAvailable ({mem_gib:.2f} GiB) is below {floor_gib:.1f} GiB safety floor; "
                "refusing RAM headroom staging."
            )

        sz = int(resolved.stat().st_size)
        est_tokens = max(64, int(sz / 3.8)) if sz else 0
        est_kv_ram_mib = round(max(0.05, est_tokens * 0.022), 2)
        clean_syms = [str(s).strip() for s in (symbols or ()) if str(s).strip()][:4]

        item = {
            "path": rel_posix,
            "name": resolved.name,
            "scope": scope if scope in ("workspace", "libraries") else "workspace",
            "reason": str(reason or "Staged from Hybrid GraphRAG search").strip()[:160],
            "score": round(float(score), 5) if score is not None else None,
            "matched_symbols": clean_syms,
            "size_bytes": sz,
            "est_tokens": est_tokens,
            "est_kv_ram_mib": est_kv_ram_mib,
            "attention_tokens_cost": 0,
            "staged_at": round(time.time(), 3),
        }

        with self._lock:
            self.headroom_staged.pop(rel_posix, None)
            self.headroom_staged[rel_posix] = item
            while len(self.headroom_staged) > self.MAX_HEADROOM_STAGED:
                oldest_key = next(iter(self.headroom_staged))
                self.headroom_staged.pop(oldest_key, None)

        self.emit("state_sync", {"reason": "headroom_staged", "path": rel_posix})
        return {
            "ok": True,
            "staged": item,
            "attention_tokens_cost": 0,
            "active_bricks_changed": False,
            "headroom": self.list_headroom_staged(view=CallerView(principal="human", view_id="human")),
        }

    def promote_headroom_staged(self, rel_path: str, *, tier: str = "T1") -> dict[str, Any]:
        """Promote a RAM Headroom candidate onto the active KV bus (`T1`) with a single unified Undo."""
        resolved, rel_posix, _ = self.guardrails.check_file_access(rel_path, op="read", actor="human")
        if not resolved.exists() or not resolved.is_file():
            raise FileNotFoundError(f"File not found: {rel_posix}")

        with self._lock:
            prev_active = copy.deepcopy(self.active_bricks)
            prev_vault = copy.deepcopy(self.vault_bricks)
            prev_lens = self.active_lens_id
            prev_staged = copy.deepcopy(self.headroom_staged)
            staged_item = self.headroom_staged.pop(rel_posix, None)
            prev_undo_len = len(self.undo_stack)

        mount_res = self.mount_file(rel_posix, tier=tier, actor="human")

        # Replace mount_file's inner kv_mount undo entry with a unified headroom_promote undo
        with self._lock:
            if len(self.undo_stack) > prev_undo_len and self.undo_stack[-1].get("kind") == "kv_mount":
                self.undo_stack.pop()
        undo_ev = self._push_undo(
            "headroom_promote",
            f"Promoted '{rel_posix}' from RAM Headroom → {tier} bus",
            {
                "active_bricks": prev_active,
                "vault_bricks": prev_vault,
                "active_lens_id": prev_lens,
                "headroom_staged": prev_staged,
            },
        )
        self.emit("state_sync", {"reason": "headroom_promoted", "path": rel_posix, "tier": tier})
        return {
            "ok": True,
            "promoted_path": rel_posix,
            "was_staged": staged_item is not None,
            "mount": mount_res,
            "undo_event_id": undo_ev["id"],
            "headroom": self.list_headroom_staged(view=CallerView(principal="human", view_id="human")),
        }

    def dismiss_headroom_staged(self, rel_path: str) -> dict[str, Any]:
        """Dismiss a candidate from the RAM Headroom queue (0 GPU impact)."""
        rel_posix = str(rel_path or "").strip().lstrip("/")
        with self._lock:
            if rel_posix not in self.headroom_staged:
                raise KeyError(f"Path not staged in RAM headroom: {rel_posix}")
            self.headroom_staged.pop(rel_posix, None)
        self.emit("state_sync", {"reason": "headroom_dismissed", "path": rel_posix})
        return {
            "ok": True,
            "dismissed": rel_posix,
            "headroom": self.list_headroom_staged(view=CallerView(principal="human", view_id="human")),
        }

    @staticmethod
    def _ext_to_loop_profile(path_or_name: str) -> Optional[str]:
        ext = Path(str(path_or_name or "")).suffix.lower()
        if ext == ".py":
            return "python"
        if ext in (".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx"):
            return "js-ts"
        if ext == ".rs":
            return "rust"
        return None

    def resolve_loop_detector_profile(
        self,
        bricks: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> dict[str, str]:
        """Resolve 5.25 KiB per-language over-thinking detector profile (`auto` inspects mounted brick extensions)."""
        with self._lock:
            configured = str(self.runtime_params.get("loop_detector_profile", DEFAULT_LOOP_DETECTOR_PROFILE))
            source_bricks = list(bricks) if bricks is not None else list(self.active_bricks)
        if configured != "auto":
            return {"configured": configured, "active": configured}

        counts: dict[str, int] = {"python": 0, "js-ts": 0, "rust": 0}
        hot_prof: Optional[str] = None
        last_prof: Optional[str] = None
        for b in source_bricks:
            if b.get("tier") == "T0" and b.get("auto_generated"):
                continue
            cand = str(b.get("file") or b.get("source_file") or b.get("title") or "")
            p = self._ext_to_loop_profile(cand)
            if p is None:
                continue
            counts[p] = counts.get(p, 0) + 1
            last_prof = p
            if b.get("tier") == "T2":
                hot_prof = p

        best_count = max(counts.values())
        if best_count <= 0:
            active = "python"
        else:
            leaders = [k for k, v in counts.items() if v == best_count]
            if len(leaders) == 1:
                active = leaders[0]
            elif hot_prof in leaders:
                active = hot_prof
            elif last_prof in leaders:
                active = last_prof
            else:
                active = leaders[0]
        return {"configured": "auto", "active": active}

    def get_runtime_params(self) -> dict[str, Any]:
        caps = self.adapter.capabilities()
        loop_prof = self.resolve_loop_detector_profile()
        lbm = str(self.runtime_params.get("loop_breaker_mode", DEFAULT_LOOP_BREAKER_MODE))
        ctx_mode = str(self.runtime_params.get("context_mode", DEFAULT_CONTEXT_MODE))
        return {
            "dpo_scale": self.runtime_params.get("dpo_scale", DEFAULT_DPO_SCALE),
            "supports_live_dpo_scale": bool(caps.get("supports_live_dpo_scale", False)),
            "dpo_scale_mode": caps.get("dpo_scale_mode", "baked_core"),
            "dpo_scale_note": caps.get("dpo_scale_note", "baked core · v4 pending"),
            "loop_detector_profile": loop_prof,
            "valid_loop_detector_profiles": list(VALID_LOOP_DETECTOR_PROFILES),
            "loop_breaker_mode": lbm,
            "valid_loop_breaker_modes": list(VALID_LOOP_BREAKER_MODES),
            "context_mode": ctx_mode,
            "valid_context_modes": list(VALID_CONTEXT_MODES),
        }

    @property
    def coding_ab(self) -> Any:
        if self._coding_ab is None:
            from kvlink.studio.coding_ab import CodingABCoordinator
            self._coding_ab = CodingABCoordinator(self)
        return self._coding_ab

    # ------------------------------------------------------------------
    # P0.7 Per-Session Isolation (Event Bus, Context Policy & Cancellation)
    # ------------------------------------------------------------------

    def get_session(
        self,
        session_id: Optional[str] = None,
        *,
        create: bool = True,
    ) -> Optional[SessionScope]:
        """Return the isolated `SessionScope` for `session_id` (falling back to `"default"`)."""
        sid = str(session_id or self._default_session_id).strip() or self._default_session_id
        with self._sessions_lock:
            scope = self._sessions.get(sid)
            if scope is None and create:
                scope = SessionScope(session_id=sid)
                self._sessions[sid] = scope
            return scope

    def create_session(
        self,
        session_id: Optional[str] = None,
        *,
        context_mode: Optional[str] = None,
        auto_page_turns: Optional[bool] = None,
        thread_id: Optional[str] = None,
    ) -> SessionScope:
        """Create or configure an isolated `SessionScope` with its own policy, bus, and cancel token."""
        sid = str(session_id or f"sess_{uuid.uuid4().hex[:8]}").strip()
        eff_mode = validate_context_mode(context_mode) if context_mode is not None else None
        with self._sessions_lock:
            scope = self._sessions.get(sid)
            if scope is None:
                scope = SessionScope(
                    session_id=sid,
                    context_mode=eff_mode,
                    auto_page_turns=auto_page_turns,
                    active_thread_id=thread_id,
                )
                self._sessions[sid] = scope
            else:
                if eff_mode is not None:
                    scope.context_mode = eff_mode
                if auto_page_turns is not None:
                    scope.auto_page_turns = bool(auto_page_turns)
                if thread_id is not None:
                    scope.active_thread_id = thread_id
            return scope

    def close_session(self, session_id: str) -> bool:
        """Cancel and remove a non-default `SessionScope` cleanly."""
        sid = str(session_id or "").strip()
        if not sid or sid == self._default_session_id:
            return False
        with self._sessions_lock:
            scope = self._sessions.pop(sid, None)
        if scope is None:
            return False
        scope.cancel("session_closed")
        return True

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._sessions_lock:
            return [s.to_dict() for s in self._sessions.values()]

    def cancel_session(
        self,
        session_id: Optional[str] = None,
        *,
        reason: str = "user_cancel",
    ) -> dict[str, Any]:
        """Cancel ONLY the specified session (never affecting sibling sessions or global default)."""
        scope = self.get_session(session_id, create=True)
        assert scope is not None
        scope.cancel(reason)
        aborted_runner = False
        if scope.active_thread_id:
            with self._lock:
                runner = self._active_coding_runners.get(scope.active_thread_id)
            if runner is not None:
                runner.abort()
                aborted_runner = True
        self.emit(
            "session_cancelled",
            {
                "session_id": scope.session_id,
                "reason": str(reason or "user_cancel"),
                "aborted_runner": aborted_runner,
            },
            session_id=scope.session_id,
        )
        return {
            "ok": True,
            "session_id": scope.session_id,
            "cancelled": True,
            "reason": str(reason or "user_cancel"),
            "aborted_runner": aborted_runner,
        }

    def reset_session_cancel(self, session_id: Optional[str] = None) -> None:
        scope = self.get_session(session_id, create=False)
        if scope is not None:
            scope.reset_cancel()

    def is_session_cancelled(self, session_id: Optional[str] = None) -> bool:
        scope = self.get_session(session_id, create=False)
        return bool(scope is not None and scope.is_cancelled)

    def get_session_context_mode(
        self,
        session_id: Optional[str] = None,
        *,
        thread_id: Optional[str] = None,
    ) -> str:
        """Resolve effective context mode for a session/thread without leaking across sibling sessions."""
        if session_id is not None:
            scope = self.get_session(session_id, create=False)
            if scope is not None and scope.context_mode is not None:
                return validate_context_mode(scope.context_mode)
        if thread_id:
            with self._lock:
                thr = self.threads.get(thread_id)
                if thr and thr.get("mode"):
                    return validate_context_mode(str(thr["mode"]))
        return validate_context_mode(self.runtime_params.get("context_mode", DEFAULT_CONTEXT_MODE))

    def set_context_mode(
        self,
        mode: str,
        *,
        thread_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Switch Studio memory policy (`kv_os` | `legacy` / `legacy_linear`); immutable per thread once turns exist.

        When `session_id` is provided, policy ownership is strictly scoped to that `SessionScope`
        so simultaneous sessions or Side-by-Side lanes cannot overwrite one another's active context mode.
        """
        val = validate_context_mode(mode)
        opened_sibling = False
        if session_id is not None:
            scope = self.get_session(session_id, create=True)
            assert scope is not None
            scope.context_mode = val
            tid = thread_id or scope.active_thread_id
            if tid:
                with self._lock:
                    thr = self.threads.get(tid)
                    if thr is not None:
                        cur_tmode = thr.get("mode")
                        if not thr.get("turns"):
                            thr["mode"] = val
                        elif cur_tmode != val:
                            opened_sibling = True
                if opened_sibling:
                    lbl = "KV-OS Agentic" if val == "kv_os" else "Legacy Turn-Based"
                    new_thr = self.create_thread(title=f"{lbl} Session", select=False, **self._limits_of(tid))
                    with self._lock:
                        self.threads[new_thr["id"]]["mode"] = val
                    tid = new_thr["id"]
                scope.active_thread_id = tid
            self.emit(
                "state_sync",
                {
                    "reason": "context_mode_updated",
                    "context_mode": val,
                    "thread_id": tid,
                    "session_id": scope.session_id,
                },
                session_id=scope.session_id,
            )
            rp = dict(self.get_runtime_params())
            rp["context_mode"] = val
            return {
                "ok": True,
                "context_mode": val,
                "session_id": scope.session_id,
                "thread_id": tid,
                "opened_sibling_thread": opened_sibling,
                "runtime_params": rp,
            }

        tid = thread_id or self.active_thread_id
        with self._lock:
            self.runtime_params["context_mode"] = val
            thr = self.threads.get(tid) if tid else None
            if thr is not None:
                cur_tmode = thr.get("mode")
                if not thr.get("turns"):
                    thr["mode"] = val
                elif cur_tmode != val:
                    opened_sibling = True
        default_scope = self.get_session(self._default_session_id, create=True)
        if default_scope is not None:
            default_scope.context_mode = val
        if opened_sibling:
            lbl = "KV-OS Agentic" if val == "kv_os" else "Legacy Turn-Based"
            new_thr = self.create_thread(title=f"{lbl} Session", select=True, **self._limits_of(tid))
            with self._lock:
                self.threads[new_thr["id"]]["mode"] = val
            tid = new_thr["id"]
        if default_scope is not None:
            default_scope.active_thread_id = tid
        self._save_runtime_params()
        self.emit("state_sync", {"reason": "context_mode_updated", "context_mode": val, "thread_id": tid})
        return {
            "ok": True,
            "context_mode": val,
            "session_id": self._default_session_id,
            "thread_id": tid,
            "opened_sibling_thread": opened_sibling,
            "runtime_params": self.get_runtime_params(),
        }

    def write_to_coding_agent(self, thread_id: Optional[str], text: str, when: str = mailbox.NEXT_STEP) -> dict[str, Any]:
        """The person writes to the agent that is working. Too late: nothing is kept here, the words go back in the answer."""
        tid = thread_id or self.active_thread_id
        with self._lock:
            runner = self._active_coding_runners.get(tid) if tid else None
        put = runner.mailbox.put(text, when) if runner is not None and not runner._aborted else None
        if put is None:
            return {"ok": False, "code": "NO_ACTIVE_RUNNER", "error": f"No active coding agent turn running on thread {tid!r}", "state": mailbox.TOO_LATE, "text": text}
        return {"ok": True, "thread_id": tid, "mode": runner.mode, "message": put.shown(), "queue_depth": runner.mailbox.waiting(when)}

    def amend_coding_agent(self, thread_id: Optional[str], new_request: str, note: str = "", when: str = mailbox.NEXT_STEP) -> dict[str, Any]:
        """A message for the next step of a running coding agent."""
        text = as_typed(new_request)
        if not text:
            return {"ok": False, "code": "EMPTY_AMENDMENT", "error": "new_request must be non-empty"}
        if when not in mailbox.KINDS:
            return {"ok": False, "code": "UNKNOWN_KIND", "error": f"when must be one of {', '.join(mailbox.KINDS)}"}
        out = self.write_to_coding_agent(thread_id, "\n".join(filter(None, [text, as_typed(note)])), when)
        if not out["ok"]:
            return out
        self.time_machine.record_standalone_span(
            thread_id=out["thread_id"],
            track="user",
            kind="amend",
            label=f"Amend: {text[:60]}",
            duration_ms=40.0,
            attributes={"new_request": text, "note": note, "mode": out["mode"]},
        )
        self.emit("agent_amendment_queued", {"thread_id": out["thread_id"], "mode": out["mode"], "new_request": text, "message": out["message"]})
        return {**out, "queued": True}

    def queue_followup_coding_agent(self, thread_id: Optional[str], message: str) -> dict[str, Any]:
        """A message that waits until a running coding agent is done, and is its next task."""
        text = as_typed(message)
        if not text:
            return {"ok": False, "error": "message must be non-empty"}
        out = self.write_to_coding_agent(thread_id, text, mailbox.WHEN_DONE)
        if not out["ok"]:
            return out
        self.time_machine.record_standalone_span(
            thread_id=out["thread_id"],
            track="user",
            kind="follow_up",
            label=f"Follow-up: {text[:60]}",
            duration_ms=35.0,
            attributes={"message": text, "queue_depth": out["queue_depth"]},
        )
        self.emit("agent_followup_queued", {"thread_id": out["thread_id"], "message": text, "queue_depth": out["queue_depth"], "id": out["message"]["id"]})
        return out

    def abort_coding_agent(self, thread_id: Optional[str] = None) -> dict[str, Any]:
        """Request clean cancellation of an active coding agent loop."""
        tid = thread_id or self.active_thread_id
        with self._lock:
            runner = self._active_coding_runners.get(tid) if tid else None
        if runner is None:
            return {"ok": False, "code": "NO_ACTIVE_RUNNER", "error": f"No active coding agent turn running on thread {tid!r}"}
        runner.abort()
        if (run := runner.toolbox.run) is not None and run.yes:
            self.agent_runs.ask_again(run.id)
        self.time_machine.record_standalone_span(
            thread_id=tid,
            track="user",
            kind="abort",
            label="User aborted coding agent",
            duration_ms=25.0,
            status="warn",
        )
        self.emit("agent_abort_requested", {"thread_id": tid})
        return {"ok": True, "thread_id": tid, "aborted": True}

    def run_coding_agent_turn(
        self,
        message: str,
        *,
        thread_id: Optional[str] = None,
        session_id: Optional[str] = None,
        context_mode: Optional[str] = None,
        max_rounds: Optional[int] = None,
        timeout_s: float = DEFAULT_TURN_TIMEOUT_S,
        max_tokens: int = DEFAULT_CODING_MAX_TOKENS,
        n_ctx: int = KVOS_CONTEXT_WINDOW,
        compact_high_water: int = CONTEXT_COMPACT_HIGH_WATER,
        compact_scope: str = "prompt",
        auto_approve_writes: bool = False,
        auto_approve_commands: bool = False,
        interactive_approvals: bool = False,
        gate: Optional[Callable[[str, Mapping[str, Any]], bool]] = None,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Stream an interactive multi-round Coding Agent turn in `kv_os` or `legacy` memory mode. `gate`: who decides instead of the person."""
        self._locks_go_along()
        eff_mode = (
            validate_context_mode(context_mode)
            if context_mode is not None
            else self.get_session_context_mode(session_id, thread_id=thread_id)
        )
        scope = self.get_session(session_id, create=True) if session_id is not None else None
        tid = thread_id or (scope.active_thread_id if scope and scope.active_thread_id else self.active_thread_id)
        w0_before = self.working_memory.snapshot()
        with self._lock:
            thr = self.threads.get(tid) if tid else None
            if self._is_gone(tid):
                raise RuntimeError(CONVERSATION_GONE)
            if thr is None:
                thr_created = self.create_thread(
                    title=f"{'KV-OS' if eff_mode == 'kv_os' else 'Legacy'} Coding Session",
                    select=(session_id is None),
                )
                tid = thr_created["id"]
                thr = self.threads[tid]
                thr["mode"] = eff_mode
            elif not thr.get("turns"):
                thr["mode"] = eff_mode
            elif thr.get("mode") and thr.get("mode") != eff_mode:
                # Honor immutable per-thread mode by opening a clean sibling thread
                thr_created = self.create_thread(
                    title=f"{'KV-OS' if eff_mode == 'kv_os' else 'Legacy'} Coding Session",
                    select=(session_id is None),
                    **self._limits_of(tid),
                )
                tid = thr_created["id"]
                thr = self.threads[tid]
                thr["mode"] = eff_mode
            prior_turns = copy.deepcopy(thr.get("turns") or [])
        if scope is not None:
            scope.active_thread_id = tid

        runner = CodingAgentRunner(
            self,
            thread_id=str(tid or ""),
            mode=eff_mode,
            max_rounds=max_rounds,
            timeout_s=timeout_s,
            n_ctx=n_ctx,
            compact_high_water=compact_high_water,
            compact_scope=compact_scope,
            max_tokens=max_tokens,
            auto_approve_writes=auto_approve_writes,
            auto_approve_commands=auto_approve_commands,
            interactive_approvals=interactive_approvals,
            dpo_scale=self.runtime_params.get("dpo_scale"),
            loop_detector_profile=self.runtime_params.get("loop_detector_profile"),
            loop_breaker_mode=self.runtime_params.get("loop_breaker_mode"),
            second_try=self.config_store.get("second_try") == "on",
        )
        prior_turns, runner.behind, _ = old_answers.without_hidden(self, prior_turns, self.model_view(tid))
        self._rests_on_now[tid] = runner.behind
        runner.toolbox.run = self.agent_runs.begin(str(tid or ""))
        runner.toolbox.run.gate = gate
        if gate is None and interactive_approvals and self.config_store.get("agent_commands") == "auto":
            self.agent_runs.begin_with_yes(runner.toolbox.run)
        if gate is not None and self.pilots is not None:  # a helper of an agent from outside
            runner.toolbox.keys, runner.toolbox.may_show = self.pilots.keys, ()
        with self._lock:
            self._active_coding_runners[tid] = runner

        turn_base_ms = self.time_machine.begin_active_turn_ms(tid)
        noted = self.record.begins("agent", str(tid), message)
        final_receipt: dict[str, Any] = {}
        deferred_done_payload: Optional[dict[str, Any]] = None
        broken: Optional[Exception] = None
        try:
            found = self._search_for(message, str(tid), self.model_view(tid), self.adapter.health()) if eff_mode == "kv_os" else None
            noted.sent(self.active_bricks if eff_mode == "kv_os" else ())
            if found:
                yield ("files_found", {**found, "thread_id": tid, **({"session_id": session_id} if session_id is not None else {})})
            for ev_name, payload in runner.run(message, prior_turns=stopping.as_told(prior_turns)):
                if scope is not None and scope.is_cancelled:
                    runner.abort()
                if ev_name == "done":
                    final_receipt = dict(payload)
                    final_receipt["thread_id"] = tid
                    if session_id is not None:
                        final_receipt["session_id"] = session_id
                    deferred_done_payload = {**payload, "thread_id": tid}
                    if session_id is not None:
                        deferred_done_payload["session_id"] = session_id
                    continue
                out_pl = {**payload, "thread_id": tid}
                if session_id is not None:
                    out_pl["session_id"] = session_id
                if ev_name == "agent_message":  # also for a page that does not read this answer
                    self.emit(ev_name, out_pl)
                yield (ev_name, out_pl)
        except Exception as exc:
            if self._is_gone(tid):
                raise
            broken = exc  # below the turn is kept like any other, and then whoever asked hears of the error
            final_receipt = {**runner.broken_receipt(exc), "thread_id": tid}
        finally:
            self.agent_runs.end(runner.toolbox.run)
            if late := runner.mailbox.close():  # the page that asked was closed
                name, told = mailbox.event(late, mailbox.TOO_LATE, 0)
                self.emit(name, {**told, "thread_id": tid})
            self.time_machine.end_active_turn_ms(tid)
            with self._lock:
                self._needed_now.pop(runner.policy, None)
                self._too_much.pop(runner.policy, None)
                if self._active_coding_runners.get(tid) is runner:
                    self._active_coding_runners.pop(tid, None)
                    self._arm_front_refresh()
            self.on_save.ring()

        if final_receipt:
            thinking_txt = str(final_receipt.get("thinking_text") or "")
            world_inputs = self._capture_world_inputs_snapshot(w0_before=w0_before, context_mode=eff_mode)
            turn_id = f"turn_{uuid.uuid4().hex[:8]}"
            with self._lock:
                turn_index = len(self.threads.get(tid, {}).get("turns") or [])
                parent_fid = self.threads[tid]["turns"][-1]["id"] if (tid in self.threads and self.threads[tid]["turns"]) else None
            round_receipts = list(final_receipt.get("round_receipts") or final_receipt.get("round_timings") or [])
            mounted_brick_ids = list(
                final_receipt.get("bricks_mounted")
                if final_receipt.get("bricks_mounted") is not None
                else [b["id"] for b in (world_inputs.get("bricks") or []) if b.get("id")]
            )
            cached_toks = final_receipt.get("cached_tokens")
            if cached_toks is None and round_receipts:
                cached_toks = aggregate_cached_tokens(round_receipts)
            turn_rec = {
                "id": turn_id,
                "user": str(message or ""),
                "assistant": str(final_receipt.get("final_text") or ""),
                "timestamp": round(time.time(), 3),
                "paged_out": False,
                "has_thinking": bool(thinking_txt),
                "turn_index": turn_index,
                "kind": "coding_agent",
                "frame_summary": {
                    "n_bricks": len(world_inputs.get("bricks") or []),
                    "brick_tokens": sum(int(b.get("tokens") or 0) for b in (world_inputs.get("bricks") or [])),
                    "w0_rev": int((world_inputs.get("w0_after") or {}).get("revision") or 0),
                    "w0_changed": bool((world_inputs.get("w0_diff") or {}).get("changed")),
                    "n_tools": len(final_receipt.get("tool_events") or []),
                },
                "receipt": {
                    "context_mode": eff_mode,
                    "coding_agent": True,
                    "session_id": session_id or self._default_session_id,
                    "aborted": bool(final_receipt.get("aborted")),
                    **({"stopped": stopping.mark([p for e in final_receipt.get("tool_events") or [] for p in e.get("mutated_paths") or []], final_receipt.get("not_read"))} if final_receipt.get("aborted") else {}),
                    **({"broke_off": final_receipt["broke_off"]} if broken else {}),
                    "timed_out": bool(final_receipt.get("timed_out")),
                    "timeout_s": final_receipt.get("timeout_s"),
                    "max_rounds_reached": bool(final_receipt.get("max_rounds_reached")),
                    "bus_revision": world_inputs.get("bus_revision", self.bus_revision),
                    "mounted_bricks": mounted_brick_ids,
                    "bricks_mounted": mounted_brick_ids,
                    "tombstones_applied": int(final_receipt.get("tombstones_applied") or 0),
                    "rounds": final_receipt.get("rounds", 1),
                    "round_receipts": round_receipts,
                    "round_timings": round_receipts,
                    "prompt_tokens": int(final_receipt.get("prompt_tokens") or final_receipt.get("cumulative_prompt_tokens") or 0),
                    "cached_tokens": cached_toks,
                    "mean_gen": final_receipt.get("mean_gen", 0),
                    "max_gen": final_receipt.get("max_gen", 0),
                    "completion_tokens": final_receipt.get("completion_tokens", final_receipt.get("total_gen", 0)),
                    "think_tokens": final_receipt.get("think_tokens", 0),
                    "cutoffs": final_receipt.get("cutoffs", 0),
                    "cutoff": bool(final_receipt.get("cutoffs", 0)),
                    "max_tokens": final_receipt.get("max_tokens_floor", max_tokens),
                    "p_loop": final_receipt.get("p_loop"),
                    "h_top20": final_receipt.get("h_top20"),
                    "dpo_scale": final_receipt.get("dpo_scale"),
                    "loop_detector_profile": final_receipt.get("loop_detector_profile"),
                    "loop_breaker_mode": final_receipt.get("loop_breaker_mode"),
                    "wall_s": final_receipt.get("wall_s", 0.0),
                    "total_ms": final_receipt.get("total_ms", round(float(final_receipt.get("wall_s") or 0.0) * 1000.0, 2)),
                    "ttft_ms": final_receipt.get("ttft_ms", final_receipt.get("total_ttft_ms", 0.0)),
                    "tok_per_s": final_receipt.get("tok_per_s", final_receipt.get("decode_tps", 0.0)),
                    "decode_tps": final_receipt.get("decode_tps", final_receipt.get("tok_per_s", 0.0)),
                    "cumulative_prompt_tokens": final_receipt.get("cumulative_prompt_tokens", 0),
                    "uncached_prompt_tokens": final_receipt.get("uncached_prompt_tokens", 0),
                    "stale_edits": final_receipt.get("stale_edits", 0),
                    "compactions": final_receipt.get("compactions", 0),
                    "offloads": final_receipt.get("offloads", 0),
                    "shadow_ledger": final_receipt.get("shadow_ledger"),
                    "tool_events": final_receipt.get("tool_events", []),
                    "behind": sorted(runner.behind),
                    **({"messages": final_receipt["messages"]} if final_receipt.get("messages") else {}),
                    **({"second_try": final_receipt["second_try"]} if final_receipt.get("second_try") else {}),
                },
            }
            self._know_again(runner.behind)
            with self._lock:
                if tid in self.threads:
                    self.threads[tid]["turns"].append(turn_rec)
                    self.threads[tid]["updated_at"] = turn_rec["timestamp"]
            self._persist_thread_context(tid)
            tm_res = self.time_machine.record_turn_frame(
                thread_id=tid,
                turn_record=turn_rec,
                turn_index=turn_index,
                kind="coding_agent",
                thinking_text=thinking_txt,
                world_inputs=world_inputs,
                tool_events=final_receipt.get("tool_events") or [],
                parent_frame_id=parent_fid,
                base_ms=turn_base_ms,
                round_timings=round_receipts,
            )
            turn_rec["frame_summary"]["git_tree_oid"] = tm_res.get("git_tree_oid")
            self.record.ends(noted, turn_rec, room=int(final_receipt.get("n_ctx") or 0), run=final_receipt)
            # Advance Ephemeral T3 TTL at coding turn end and evict expired hydrated tool/skill bricks cleanly
            if eff_mode == "kv_os":
                try:
                    expired_t3 = self.graph.advance_turn_ttl()
                    if expired_t3:
                        with self._lock:
                            for eid in expired_t3:
                                old_b = next((b for b in self.active_bricks if b["id"] == eid), None)
                                if old_b:
                                    self.active_bricks = [b for b in self.active_bricks if b["id"] != eid]
                                    old_b["tier"] = "T4"
                                    old_b["residency"] = "TEXT_ONLY"
                                    self.vault_bricks[eid] = old_b
                            self.bus_revision += 1
                        for eid in expired_t3:
                            try:
                                self.adapter.evict_brick(eid)
                            except Exception:
                                pass
                except Exception:
                    pass
            self.emit("timeline_span_end", {"thread_id": tid, "frame_id": turn_id, "reason": "coding_agent_turn_done"}, session_id=session_id)
            self.emit("state_sync", {"reason": "coding_agent_turn_done", "thread_id": tid, "context_mode": eff_mode}, session_id=session_id)
            if broken is not None:
                raise broken
            if deferred_done_payload is not None:
                deferred_done_payload["turn_id"] = turn_id
                deferred_done_payload.update({k: v for k, v in turn_rec["receipt"].items() if k == "stopped"})
                deferred_done_payload["cached_tokens"] = cached_toks
                yield ("done", deferred_done_payload)
        elif deferred_done_payload is not None:
            yield ("done", deferred_done_payload)

    def set_loop_breaker_mode(self, mode: str) -> dict[str, Any]:
        """Update live Helios loop-breaker operating mode (`off` | `monitor` | `nudge`)."""
        val = validate_loop_breaker_mode(str(mode))
        with self._lock:
            self.runtime_params["loop_breaker_mode"] = val
        if hasattr(self.adapter, "set_loop_breaker_mode"):
            try:
                self.adapter.set_loop_breaker_mode(val)
            except Exception:
                pass
        self._save_runtime_params()
        self.emit("state_sync", {"reason": "loop_breaker_mode_updated", "loop_breaker_mode": val})
        return {
            "ok": True,
            "mode": val,
            "loop_breaker_mode": val,
            "valid_modes": list(VALID_LOOP_BREAKER_MODES),
            "runtime_params": self.get_runtime_params(),
            "reasoningTelemetry": self.get_reasoning_telemetry(),
            "bus_revision": self.bus_revision,
        }

    def record_reasoning_telemetry(
        self,
        *,
        p_loop: Optional[float] = None,
        peak_p_loop: Optional[float] = None,
        h_top20: Optional[float] = None,
        nov8_hits: Optional[int] = None,
        nov8_window: Optional[int] = None,
        loop_hits: Optional[int] = None,
        wait_governor_applied: int = 0,
        wait_governor_spared_high_conf: int = 0,
        triggered: bool = False,
        nudge_close_think: bool = False,
        mode: Optional[str] = None,
        profile: Optional[str] = None,
        reasoning_tokens: int = 0,
        source: str = "kvlink_loop",
        emit_sse: bool = True,
    ) -> dict[str, Any]:
        """Append one reasoning/governor telemetry sample into the bounded 64-sample ring buffer."""
        now_ts = round(time.time(), 3)
        with self._lock:
            eff_mode = str(mode or self.runtime_params.get("loop_breaker_mode", DEFAULT_LOOP_BREAKER_MODE))
            eff_win = int(nov8_window) if (nov8_window is not None and int(nov8_window) > 0) else int(self._reasoning_totals.get("nov8_window") or 12)
            eff_h20 = round(float(h_top20), 4) if h_top20 is not None else self._reasoning_totals.get("last_h_top20")
            if h_top20 is not None:
                self._reasoning_totals["last_h_top20"] = eff_h20
            eff_p = round(float(p_loop), 4) if p_loop is not None else None
            eff_peak = round(float(peak_p_loop), 4) if peak_p_loop is not None else eff_p
            if eff_peak is not None:
                prev_pk = self._reasoning_totals.get("peak_p_loop")
                self._reasoning_totals["peak_p_loop"] = eff_peak if prev_pk is None else max(float(prev_pk), eff_peak)
            hits_val = int(nov8_hits if nov8_hits is not None else (loop_hits if loop_hits is not None else 0))
            wfg_app = max(0, int(wait_governor_applied or 0))
            wfg_spr = max(0, int(wait_governor_spared_high_conf or 0))
            self._reasoning_totals["samples_recorded"] = int(self._reasoning_totals.get("samples_recorded") or 0) + 1
            self._reasoning_totals["nov8_window"] = eff_win
            # Track session totals (for cumulative engine counters, keep max; for per-step booleans/increments, add if new)
            prev_sample = self._reasoning_telemetry[-1] if self._reasoning_telemetry else None
            if wfg_app > 0:
                prev_app = int(prev_sample.get("wait_governor_applied") or 0) if prev_sample else 0
                delta_app = (wfg_app - prev_app) if (prev_sample and wfg_app >= prev_app and prev_app > 0) else wfg_app
                self._reasoning_totals["wait_governor_applied"] = int(self._reasoning_totals.get("wait_governor_applied") or 0) + max(0, delta_app)
            if wfg_spr > 0:
                prev_spr = int(prev_sample.get("wait_governor_spared_high_conf") or 0) if prev_sample else 0
                delta_spr = (wfg_spr - prev_spr) if (prev_sample and wfg_spr >= prev_spr and prev_spr > 0) else wfg_spr
                self._reasoning_totals["wait_governor_spared_high_conf"] = int(self._reasoning_totals.get("wait_governor_spared_high_conf") or 0) + max(0, delta_spr)
            if triggered or nudge_close_think:
                self._reasoning_totals["triggers"] = int(self._reasoning_totals.get("triggers") or 0) + 1

            sample: dict[str, Any] = {
                "ts": now_ts,
                "p_loop": eff_p,
                "peak_p_loop": eff_peak,
                "h_top20": eff_h20,
                "nov8_hits": hits_val,
                "phase1_nov8_hits": hits_val,
                "phase1_nov8_window": eff_win,
                "loop_hits": int(loop_hits if loop_hits is not None else hits_val),
                "wait_governor_applied": wfg_app,
                "wait_governor_spared_high_conf": wfg_spr,
                "triggered": bool(triggered or nudge_close_think),
                "nudge_close_think": bool(nudge_close_think),
                "mode": eff_mode,
                "profile": str(profile or self.resolve_loop_detector_profile()["active"]),
                "reasoning_tokens": max(0, int(reasoning_tokens or 0)),
                "source": str(source or "kvlink_loop"),
            }
            self._reasoning_telemetry.append(sample)
        if emit_sse:
            self.emit("loop_telemetry", copy.deepcopy(sample))
        return sample

    def get_reasoning_telemetry(self) -> dict[str, Any]:
        """Return bounded Reasoning Oscilloscope ring buffer + summary totals for `/api/studio/state`."""
        with self._lock:
            samples = [copy.deepcopy(s) for s in self._reasoning_telemetry]
            totals = copy.deepcopy(self._reasoning_totals)
            lbm = str(self.runtime_params.get("loop_breaker_mode", DEFAULT_LOOP_BREAKER_MODE))
        latest = samples[-1] if samples else None
        return {
            "mode": lbm,
            "valid_modes": list(VALID_LOOP_BREAKER_MODES),
            "profile": self.resolve_loop_detector_profile(),
            "window_size": 64,
            "nov8_window": int(totals.get("nov8_window") or 12),
            "threshold_p_loop": 0.65,
            "samples": samples,
            "latest": latest,
            "totals": {
                "samples_recorded": int(totals.get("samples_recorded") or 0),
                "wait_governor_applied": int(totals.get("wait_governor_applied") or 0),
                "wait_governor_spared_high_conf": int(totals.get("wait_governor_spared_high_conf") or 0),
                "triggers": int(totals.get("triggers") or 0),
                "peak_p_loop": totals.get("peak_p_loop"),
                "last_h_top20": totals.get("last_h_top20"),
            },
        }

    def get_shared_vram_stats(self) -> dict[str, Any]:
        """Return per-mount and cumulative Shared-VRAM page reuse & recompute-avoided counters."""
        with self._lock:
            st = copy.deepcopy(self._shared_vram_stats)
        reused = int(st.get("cumulative_shared_pages_reused") or 0)
        alloc = int(st.get("cumulative_allocated_pages") or 0)
        denom = reused + alloc
        st["reuse_ratio_pct"] = round((reused / denom) * 100.0, 1) if denom > 0 else 0.0
        return st

    def _build_bus_slot_ribbon(
        self,
        bricks_pub: list[dict[str, Any]],
        vault_pub: list[dict[str, Any]],
        last_mount_pub: dict[str, Any],
        bus_mut_pub: Optional[dict[str, Any]],
        shared_vram_pub: dict[str, Any],
        bus_rev: int,
    ) -> dict[str, Any]:
        """Build proportional mid-bus slot ribbon descriptor for `#context-ribbon`."""
        front_ids = set((bus_mut_pub or {}).get("front_ids") or [])
        back_ids = set((bus_mut_pub or {}).get("back_ids") or [])
        mut_bid = (bus_mut_pub or {}).get("brick_id")
        mut_is_evict = "evict" in str((bus_mut_pub or {}).get("action") or "")

        slots: list[dict[str, Any]] = []
        tok_cursor = 0
        for idx, b in enumerate(bricks_pub):
            toks = max(0, int(b.get("tokens") or 0))
            pages = max(1, int(b.get("pages") or ((toks + 63) // 64 if toks > 0 else 1)))
            bid = str(b.get("id") or "")
            if bus_mut_pub and not mut_is_evict and mut_bid == bid:
                status = "patched"
            elif bus_mut_pub and bid in front_ids:
                status = "front_untouched"
            elif bus_mut_pub and bid in back_ids:
                status = "back_untouched"
            else:
                status = "cached"
            slots.append({
                "slot_num": idx + 1,
                "id": bid,
                "title": str(b.get("title") or bid),
                "file": b.get("file"),
                "tier": str(b.get("tier") or "T1"),
                "tokens": toks,
                "pages": pages,
                "token_start": tok_cursor,
                "token_end": tok_cursor + toks,
                "residency": str(b.get("residency") or "TEXT_ONLY"),
                "status": status,
            })
            tok_cursor += toks

        ram_warm_slots = [
            {
                "id": str(v.get("id") or ""),
                "title": str(v.get("title") or v.get("id") or ""),
                "file": v.get("file"),
                "tier": "RAM_WARM",
                "tokens": max(0, int(v.get("tokens") or 0)),
                "residency": str(v.get("residency") or "RAM_WARM"),
                "status": "paged_ram",
            }
            for v in vault_pub
            if v.get("residency") in ("RAM_WARM", "NVME_COLD")
        ]

        total_tokens = int(last_mount_pub.get("total_tokens") or 0) or tok_cursor
        total_pages = int(last_mount_pub.get("total_pages") or 0) or sum(s["pages"] for s in slots)
        return {
            "bus_revision": bus_rev,
            "total_tokens": total_tokens,
            "total_pages": total_pages,
            "compose_ms": float(last_mount_pub.get("compose_ms") or 0.0),
            "shared_pages_reused": int(last_mount_pub.get("shared_pages_reused") or 0),
            "allocated_pages": int(last_mount_pub.get("allocated_pages") or 0),
            "view_cache_hit": bool(last_mount_pub.get("view_cache_hit", False)),
            "tokens_recompute_avoided": int(shared_vram_pub.get("tokens_recompute_avoided") or 0),
            "last_mutation": bus_mut_pub,
            "slots": slots,
            "ram_warm_slots": ram_warm_slots,
        }

    def set_runtime_params(
        self,
        dpo_scale: Optional[float] = None,
        loop_detector_profile: Optional[str] = None,
        loop_breaker_mode: Optional[str] = None,
        context_mode: Optional[str] = None,
    ) -> dict[str, Any]:
        """Update live runtime parameters (`dpo_scale`, `loop_detector_profile`, `loop_breaker_mode`). Zero KV brick invalidation."""
        changed = False
        ev_meta: dict[str, Any] = {"reason": "runtime_params_updated"}
        if dpo_scale is not None:
            val = validate_dpo_scale(float(dpo_scale))
            if hasattr(self.adapter, "set_dpo_scale"):
                resp = self.adapter.set_dpo_scale(val)
                if isinstance(resp, dict) and resp.get("ok") is False:
                    return {
                        "ok": False,
                        "conflict": bool(resp.get("conflict", resp.get("status") == 409)),
                        "status": int(resp.get("status") or 409),
                        "error": str(resp.get("error") or "adapter rejected dpo_scale update"),
                        "runtime_params": self.get_runtime_params(),
                        "bus_revision": self.bus_revision,
                    }
            with self._lock:
                self.runtime_params["dpo_scale"] = val
            ev_meta["dpo_scale"] = val
            changed = True
        if loop_detector_profile is not None:
            prof = validate_loop_detector_profile(str(loop_detector_profile))
            with self._lock:
                self.runtime_params["loop_detector_profile"] = prof
            resolved = self.resolve_loop_detector_profile()
            if hasattr(self.adapter, "set_loop_detector_profile"):
                self.adapter.set_loop_detector_profile(resolved["active"])
            ev_meta["loop_detector_profile"] = resolved
            changed = True
        if loop_breaker_mode is not None:
            lbm = validate_loop_breaker_mode(str(loop_breaker_mode))
            with self._lock:
                self.runtime_params["loop_breaker_mode"] = lbm
            if hasattr(self.adapter, "set_loop_breaker_mode"):
                self.adapter.set_loop_breaker_mode(lbm)
            ev_meta["loop_breaker_mode"] = lbm
            changed = True
        if context_mode is not None:
            cm_res = self.set_context_mode(str(context_mode))
            ev_meta["context_mode"] = cm_res["context_mode"]
            changed = True
        if changed:
            self._save_runtime_params()
            self.emit("state_sync", ev_meta)
        return {"ok": True, "runtime_params": self.get_runtime_params(), "bus_revision": self.bus_revision}

    def compose_setting(self) -> str:
        """How this workspace wants loaded files joined (`auto` or one of `COMPOSE_MODES`)."""
        return self.config_store.compose_setting()

    def _join_apart(self, handles: Sequence[str]) -> str:
        """The mode for bricks of a scout, helper or swarm lane, which have always gone out as `naive_last`."""
        return select_compose_mode_for_k(len(handles), setting=self.compose_setting(), fixed="naive_last")

    def sampling_view(self, answerer: Any = None) -> dict[str, Any]:
        """For the settings page: what a request to the model carries now, and whose number each value is."""
        adapter = answerer or self.adapter
        if answerer is not None:
            model = str(answerer.answers_as["model"])
        else:
            said = adapter.health() or {}
            model = str(said.get("model_id") or "")
            if model in ("", "unknown"):
                model = str(getattr(adapter, "default_model", "") or "")
        maker = sampling_for(model) if model else {}
        own = self.config_store.own_sampling(model)
        in_use = {**maker, **own}
        why = adapter.sampling_taken(model, {k: in_use[k] for k in OWN_KEYS if k in in_use})[1] if hasattr(adapter, "sampling_taken") else {}
        rows = [
            {
                "key": key, "value": in_use.get(key), "maker": maker.get(key),
                "source": "yours" if key in own else "maker" if key in maker else "server",
                "left_out": why.get(key, ""),
            }
            for key in OWN_KEYS
        ]
        notes = []
        for_tools = sampling_for(model, CODING) if model else {}
        if "temperature" not in own and for_tools.get("temperature") != maker.get("temperature"):
            notes.append(f"For work with tools the maker says temperature {for_tools['temperature']}, and that is what is sent then.")
        if own.get("temperature") == 0 and model in getattr(adapter, "raised_zero", ()):
            notes.append("0 was sent, but the server said that it answered with a higher temperature.")
        return {
            "model": model, "rows": rows, "notes": notes, "never_sent": self.config_store.sampling_never_sent(),
            "other_models": {m: self.config_store.own_sampling(m) for m in self.config_store.own_sampling_models() if m != model},
        }

    def get_studio_config(self, answerer: Any = None) -> dict[str, Any]:
        """Return centralized UI-renderable runtime config schema, values, and presets.

        `answerer`: show temperature, top_p and top_k for this connected model instead of the one behind Studio."""
        snap = self.config_store.snapshot()
        vals = snap["values"]
        vals["default_max_tokens"] = int(getattr(self, "default_max_tokens", vals["default_max_tokens"]))
        rp = self.get_runtime_params()
        for k in ("dpo_scale", "loop_detector_profile", "loop_breaker_mode", "context_mode"):
            if k in rp:
                vals[k] = rp[k]
        snap["kvcore"] = self.get_memory_core_status()
        snap["sampling"] = self.sampling_view(answerer)
        return {"ok": True, **snap, "bus_revision": self.bus_revision}

    def get_capabilities(
        self,
        *,
        view: Optional[CallerView] = None,
        chimera: Any = None,
        sidecar_orchestrator: Any = None,
    ) -> dict[str, Any]:
        """Return honest Codex Astra v1 operational capability discovery payload."""
        return compute_studio_capabilities(
            self,
            view=view,
            chimera=chimera,
            sidecar_orchestrator=sidecar_orchestrator,
        )

    def get_effective_config(
        self,
        *,
        session_id: Optional[str] = None,
        request_overrides: Optional[Mapping[str, Any]] = None,
        prompt_tokens_est: int = 0,
    ) -> dict[str, Any]:
        """Return request-level vs effective/acknowledged config values (Codex Astra P1.13)."""
        return compute_effective_config(
            self,
            session_id=session_id,
            request_overrides=request_overrides,
            prompt_tokens_est=prompt_tokens_est,
        )

    def swap_workspace_soul(
        self,
        soul_spec: str | Mapping[str, Any],
        *,
        session_id: Optional[str] = None,
        save_checkpoint: bool = False,
        tag: Optional[str] = None,
    ) -> dict[str, Any]:
        """Soul-only swap using OS `compose_cores()` semantics (mutates `01_soul`, preserves `02_episodic`, zero generation)."""
        core = self.active_memory_core
        if core is None:
            core = self.sync_active_memory_core()
        composed, receipt = compose_soul_only_swap(core, soul_spec)
        with self._lock:
            self.active_memory_core = composed
            self.active_core_id = composed.core_id
            self.bus_revision += 1
            ws_rev = self.bus_revision
        ckpt_path: Optional[str] = None
        if save_checkpoint:
            save_res = self.save_memory_core(tag=tag or f"soul_{composed.soul.soul_id}")
            ckpt_path = save_res.get("bundle_dir")
        canonical = export_canonical_kvcore_layers(
            composed,
            core_status=self.get_memory_core_status(),
        )
        result = {
            **receipt,
            "workspace_revision": ws_rev,
            "checkpoint_path": ckpt_path,
            "canonical_layers": canonical["canonical_layers"],
            "status": self.get_memory_core_status(),
        }
        self.emit(
            "soul.swapped",
            {
                "core_id": composed.core_id,
                "old_soul_id": receipt["old_soul_id"],
                "new_soul_id": receipt["new_soul_id"],
                "old_core_sha256": receipt["old_core_sha256"],
                "new_core_sha256": receipt["new_core_sha256"],
                "history_preserved": receipt["history_preserved"],
                "episodic_preserved": receipt["episodic_preserved"],
                "world_preserved": receipt["world_preserved"],
                "reflexes_preserved": receipt["reflexes_preserved"],
                "workspace_revision": ws_rev,
            },
            session_id=session_id,
        )
        self.emit(
            "state_sync",
            {
                "reason": "workspace_soul_swapped",
                "old_soul_id": receipt["old_soul_id"],
                "new_soul_id": receipt["new_soul_id"],
                "core_sha256": receipt["new_core_sha256"],
                "workspace_revision": ws_rev,
            },
            session_id=session_id,
        )
        return result

    def turn_switch(self, key: str, value: Optional[bool], where: str = "project", anew: bool = False) -> dict[str, Any]:
        """The person turns one of `kvlink.switches`. None takes their choice back. Callers make sure that it is the person."""
        switches = self.guardrails.switches
        if anew:  # a damaged file is given up
            switches.begin_anew()
        else:
            switches.set(key, value, where)
        self.guardrails.record_audit("switch", "human", "anew" if anew else key, "allow", f"{value} for {where}")
        self.agent_runs._keep(look=True)  # as when a rule has changed
        self.emit("state_sync", {"reason": "switches", "bus_revision": self.bus_revision})
        return {"ok": True, "switches": switches.all(), "damage": switches.damage}

    def update_studio_config(self, patch: Mapping[str, Any]) -> dict[str, Any]:
        """Validate, persist, and live-apply centralized runtime configuration.

        `temperature`, `top_p` and `top_k` belong to one model: `sampling_model`, else the one that answers now. None
        takes a value back."""
        patch = dict(patch)
        sampling = {k: patch.pop(k) for k in OWN_KEYS if k in patch}
        model = str(patch.pop("sampling_model", "") or "")
        if sampling:
            self.config_store.set_own_sampling(model or self.sampling_view()["model"], sampling)
        res = self.config_store.update(patch)
        res["updated"] = sorted([*res["updated"], *sampling])
        vals = res["values"]
        updated_keys = set(res["updated"])
        if "default_max_tokens" in updated_keys:
            self.default_max_tokens = int(vals["default_max_tokens"])
        rp_kwargs = {
            k: vals[k]
            for k in ("dpo_scale", "loop_detector_profile", "loop_breaker_mode", "context_mode")
            if k in updated_keys
        }
        if rp_kwargs:
            rp_res = self.set_runtime_params(**rp_kwargs)
            if isinstance(rp_res, dict) and rp_res.get("ok") is False:
                return rp_res
        if "kvcore_active_preset" in updated_keys:
            self.switch_memory_core_preset(
                str(vals["kvcore_active_preset"]),
                apply_overrides=False,
                _persist_config=False,
            )
        self.hippocampal_index.set_confidence_config(RouterConfidenceConfig.from_config_values(vals))
        self._sync_reflection_monitors(vals)
        self._sync_gateway_config(vals)
        self._follow_saves()
        if "keep_taken_out" in updated_keys:
            self.kept.look()
        self.record.follow()
        self.emit("state_sync", {"reason": "studio_config_updated", "updated": res["updated"]})
        return {"ok": True, **self.get_studio_config(), "updated": res["updated"], "applied_live": res["applied_live"], "requires_restart": res["requires_restart"]}

    def apply_studio_config_preset(self, preset_id: str) -> dict[str, Any]:
        """Apply a named runtime configuration preset (e.g. `flare_c8_fast`)."""
        preset_res = self.config_store.apply_preset(preset_id)
        vals = preset_res["values"]
        self.default_max_tokens = int(vals["default_max_tokens"])
        rp_kwargs = {
            k: vals[k]
            for k in ("dpo_scale", "loop_detector_profile", "loop_breaker_mode", "context_mode")
            if k in preset_res["updated"]
        }
        if rp_kwargs:
            self.set_runtime_params(**rp_kwargs)
        self.hippocampal_index.set_confidence_config(RouterConfidenceConfig.from_config_values(vals))
        self._sync_reflection_monitors(vals)
        self._sync_gateway_config(vals)
        self.emit("state_sync", {"reason": "studio_config_preset_applied", "preset": preset_id})
        return {"ok": True, "preset": preset_id, **self.get_studio_config(), "updated": preset_res["updated"], "applied_live": preset_res["applied_live"], "requires_restart": preset_res["requires_restart"]}

    def _sync_reflection_monitors(self, vals: Mapping[str, Any]) -> None:
        """Live-sync reflection engine, 75% wrap-reflect monitor, and Sensor #6 drift monitor."""
        refl_cfg = ReflectionConfig.from_config_values(vals)
        self.reflection_engine.set_config(refl_cfg)
        self.checkpoint_monitor.set_config(refl_cfg)
        self.drift_monitor.set_config(refl_cfg)

    def _sync_gateway_config(self, vals: Mapping[str, Any]) -> None:
        """Live-sync Seam 1 Auto-Router v2 and Seam 2 Agentic Memory Gateway settings."""
        self.auto_router.update_settings(
            enabled=bool(vals.get("auto_router_enabled", True)),
            compose_mode_k_threshold=int(vals.get("compose_mode_k_threshold", 8)),
            sigreg_margin_threshold=float(vals.get("router_sigreg_margin_threshold", 0.047)),
        )
        self.cow_tracker.set_skip_cosmetic(bool(vals.get("ast_cow_skip_cosmetic", True)))
        self.context_lifecycle.set_fill_threshold(float(vals.get("context_reset_fill_threshold", 0.75)))
        if "default_max_tokens" in vals:
            self.context_lifecycle.default_max_tokens = int(vals["default_max_tokens"])

    def load_sigreg_projector(self, checkpoint_path: Optional[str] = None) -> dict[str, Any]:
        """Lazily load and attach a native Qwen4 SIGReg `.npz` projector to `HippocampalIndex`."""
        ckpt = str(checkpoint_path or self.config_store.get("sigreg_checkpoint_path") or "").strip()
        if not ckpt:
            raise ValueError("sigreg_checkpoint_path is empty")
        p = Path(ckpt)
        if not p.is_file():
            raise FileNotFoundError(f"SIGReg checkpoint not found: {ckpt}")
        proj = SIGRegProjector.from_checkpoint(p)
        self.hippocampal_index.attach_sigreg_projector(proj)
        return {"ok": True, "checkpoint_path": str(p), "metadata": proj.metadata()}

    def register_kvb2_offload_bytes(
        self,
        raw_kvb2: bytes | bytearray | memoryview,
        *,
        brick_id: Optional[str] = None,
        body_text: str = "",
        file_paths: Sequence[str] = (),
        domain: Optional[str] = None,
        real_tokens: Optional[int] = None,
    ) -> dict[str, Any]:
        """Decode Flare `KVB2OFFL` Block-4 NoPE `IDX_K` bytes and register centroid in `HippocampalIndex`."""
        return _register_kvb2_offload_brick(
            self.hippocampal_index,
            raw_kvb2,
            brick_id=brick_id,
            body_text=body_text,
            file_paths=file_paths,
            domain=domain,
            real_tokens=real_tokens,
        )

    def auto_route_document(
        self,
        text_or_path: str,
        *,
        query: Optional[str] = None,
        est_tokens: Optional[int] = None,
        query_embedding: Optional[Any] = None,
        query_nope_k: Optional[Any] = None,
        requested_compose_mode: Optional[str] = None,
        max_k: int = 1,
        shelf_prefix: Optional[str] = None,
        allow_cluster: bool = False,
        actor: str = "human",
    ) -> dict[str, Any]:
        """Seam 1 + Seam 2 unified blind ingest classification + Dual-Channel query routing."""
        raw_input = str(text_or_path or "")
        source_kind = "text"
        resolved_text = raw_input
        # If short single-line input matches an existing workspace file path, read it (respecting guardrails for agents)
        if raw_input and "\n" not in raw_input and len(raw_input) <= 512:
            cand_path = Path(raw_input)
            if not cand_path.is_absolute():
                cand_path = (self.workspace_root / raw_input).resolve()
            else:
                cand_path = cand_path.resolve()
            try:
                cand_path.relative_to(self.workspace_root)
                in_ws = True
            except ValueError:
                in_ws = False
            if in_ws and cand_path.is_file():
                rel = str(cand_path.relative_to(self.workspace_root)).replace("\\", "/")
                if actor == "agent":
                    ent = {"id": f"file:{rel}", "uri": f"file://{rel}", "tags": []}
                    if not self.guardrails.is_entity_visible(ent, actor="agent") or not self.model_may_see(rel):
                        raise FileNotFoundError(f"File not found: {raw_input}")
                resolved_text = self.as_model_reads(rel, cuts.on_disk(cand_path))
                source_kind = "path"

        if query_nope_k is not None and getattr(self.hippocampal_index, "_sigreg_projector", None) is None:
            try:
                self.load_sigreg_projector()
            except Exception:
                pass

        res = self.auto_router.route_document_and_query(
            resolved_text,
            query=query,
            est_tokens=est_tokens,
            hippocampal_index=self.hippocampal_index,
            query_embedding=query_embedding,
            query_nope_k=query_nope_k,
            requested_compose_mode=requested_compose_mode,
            max_k=max_k,
            shelf_prefix=shelf_prefix,
            allow_cluster=allow_cluster,
        )
        dual = res.dual_decision
        prefill_saved = max(0.0, 100.0 - float(res.vram_pct)) if res.ingest_plan.strategy == "l3_dual_channel" else (
            48.2 if res.ingest_plan.strategy == "k8_superscout_hive" else 0.0
        )
        self.agent_telemetry.record(
            event_type="auto_route",
            branch_chosen=res.final_branch,
            channel_used=res.channel_used,
            idf_margin=dual.idf_margin if dual is not None else None,
            sigreg_margin=dual.sigreg_margin if dual is not None else None,
            compose_mode=res.compose_mode,
            prefill_saved_pct=prefill_saved,
            outcome_ok=True,
            latency_ms=res.ingest_plan.classify_latency_ms + (dual.latency_ms if dual is not None else 0.0),
        )
        if self.active_memory_core is not None:
            self.active_memory_core.reflexes.record_route(res.final_branch, res.channel_used)
        return {
            "ok": True,
            "source_kind": source_kind,
            "auto_router_enabled": self.auto_router.enabled,
            **res.to_dict(),
        }

    def check_cow_file_edit(
        self,
        file_path: str = "",
        new_source: str = "",
        *,
        brick_id: Optional[str] = None,
        old_source: Optional[str] = None,
        lang: Optional[str] = None,
        skip_cosmetic: Optional[bool] = None,
        reason: str = "workspace_file_edit",
    ) -> dict[str, Any]:
        """Evaluate a workspace file/brick edit through AST-CoW and log operational telemetry."""
        ev = self.cow_tracker.process_file_edit(
            file_path,
            new_source,
            brick_id=brick_id,
            old_source=old_source,
            lang=lang,
            skip_cosmetic=skip_cosmetic,
            reason=reason,
        )
        self.agent_telemetry.record(
            event_type="cow_edit",
            branch_chosen=ev.action,
            ast_cow_skipped=(ev.action == "skip_cosmetic"),
            prefill_saved_pct=ev.preserved_bricks_pct,
            outcome_ok=True,
            latency_ms=ev.ast_ms,
        )
        if self.active_memory_core is not None:
            self.active_memory_core.reflexes.record_cow(ev.action)
        return {
            "ok": True,
            "event": ev.to_dict(),
            "tracker_summary": self.cow_tracker.summary(),
        }

    def check_context_lifecycle_reset(
        self,
        current_tokens: int,
        window_tokens: int,
        *,
        l3_ledger: str = "",
        episode_label: str = "active_session",
        fill_threshold: Optional[float] = None,
        max_tokens: Optional[int] = None,
        apply_stc_shy: bool = False,
        shy_target_mean_salience: float = 1.0,
        shy_decay_rate: float = 0.90,
        shy_protected_ids: Sequence[str] = (),
        stc_wraps_elapsed: int = 1,
    ) -> dict[str, Any]:
        """Evaluate 75%-fill context watchdog and build Chronological Ledger + Δ_goodies payloads.

        When `apply_stc_shy=True` and a reset triggers, applies SHY homeostatic sleep downscaling
        on `self.hippocampal_index`, sweeps decayed provisional tags on `self.active_memory_core`,
        and syncs the downscaled Hebbian graph back into `self.active_memory_core.reflexes`.
        """
        dec = self.context_lifecycle.check_context_fill(
            current_tokens,
            window_tokens,
            l3_ledger=l3_ledger,
            episode_label=episode_label,
            fill_threshold=fill_threshold,
            max_tokens=max_tokens,
            apply_stc_shy=apply_stc_shy,
            hippocampal_index=self.hippocampal_index if apply_stc_shy else None,
            memory_core=self.active_memory_core if apply_stc_shy else None,
            shy_target_mean_salience=shy_target_mean_salience,
            shy_decay_rate=shy_decay_rate,
            shy_protected_ids=shy_protected_ids,
            stc_wraps_elapsed=stc_wraps_elapsed,
        )
        if apply_stc_shy and dec.should_reset and self.active_memory_core is not None:
            self.active_memory_core.reflexes.hebbian_edges = _snapshot_hebbian_edges(self.hippocampal_index)
        self.agent_telemetry.record(
            event_type="lifecycle_reset_check",
            branch_chosen=dec.severity,
            reset_triggered=dec.should_reset,
            outcome_ok=True,
        )
        return {"ok": True, **dec.to_dict()}

    def harvest_subagent_delta(
        self,
        parent_l3: str,
        subagent_transcript: str,
        *,
        subagent_role: str = "worker",
        max_tokens: Optional[int] = None,
    ) -> dict[str, Any]:
        """Build a 256k-compliant Subagent-Close Delta Harvester prompt & request payload."""
        plan = self.context_lifecycle.build_subagent_harvest_prompt(
            parent_l3,
            subagent_transcript,
            subagent_role=subagent_role,
            max_tokens=max_tokens,
        )
        self.agent_telemetry.record(
            event_type="subagent_harvest",
            branch_chosen="subagent_delta_harvest",
            outcome_ok=True,
        )
        return {"ok": True, **plan.to_dict()}

    def get_agent_telemetry_summary(self, *, include_recent: bool = False, limit: int = 20) -> dict[str, Any]:
        """Return Seam 3 zero-trace operational telemetry summary + AST-CoW tracker stats."""
        out: dict[str, Any] = {
            "ok": True,
            "telemetry": self.agent_telemetry.summary(),
            "cow_tracker": self.cow_tracker.summary(),
            "auto_router": {
                "enabled": self.auto_router.enabled,
                "compose_mode_k_threshold": self.auto_router.compose_mode_k_threshold,
                "sigreg_checkpoint_path": self.config_store.get("sigreg_checkpoint_path"),
                "sigreg_projector_loaded": getattr(self.hippocampal_index, "_sigreg_projector", None) is not None,
            },
            "lifecycle": {
                "fill_threshold": self.context_lifecycle.fill_threshold,
                "default_max_tokens": self.context_lifecycle.default_max_tokens,
            },
        }
        if include_recent:
            out["recent_events"] = self.agent_telemetry.recent(limit=limit)
        if self.active_memory_core is not None:
            out["active_memory_core"] = {
                "core_id": self.active_memory_core.core_id,
                "soul_id": self.active_memory_core.soul.soul_id,
                "core_sha256": self.active_memory_core.compute_core_sha256(),
                "step_t": self.active_memory_core.reflexes.step_t,
                "event_count": len(self.active_memory_core.history.events),
            }
        return out

    # -----------------------------------------------------------------------
    # Composable Memory Core (`.kvcore/`) Lifecycle Methods
    # -----------------------------------------------------------------------

    def attach_memory_core(
        self,
        core: MemoryCore,
        *,
        apply_overrides: bool = True,
    ) -> dict[str, Any]:
        """Bind a `MemoryCore` to this kernel and optionally apply its Soul router overrides."""
        if not isinstance(core, MemoryCore):
            raise TypeError("core must be a MemoryCore instance")
        prev_core_id = self.active_memory_core.core_id if self.active_memory_core is not None else None
        self.active_memory_core = core
        if prev_core_id != core.core_id:
            self._stale_bleed_eval = None
        applied_overrides: dict[str, Any] = {}
        if apply_overrides:
            ov = core.soul.growth_policy.router_overrides or {}
            if "compose_mode_k_threshold" in ov:
                kt = int(ov["compose_mode_k_threshold"])
                self.auto_router.update_settings(compose_mode_k_threshold=kt)
                applied_overrides["compose_mode_k_threshold"] = kt
            if "router_sigreg_margin_threshold" in ov:
                sm = float(ov["router_sigreg_margin_threshold"])
                self.auto_router.update_settings(sigreg_margin_threshold=sm)
                self.hippocampal_index.set_confidence_config(
                    _dc_replace(self.hippocampal_index.confidence_config, sigreg_margin_threshold=sm)
                )
                applied_overrides["router_sigreg_margin_threshold"] = sm
            if "context_reset_fill_threshold" in ov:
                ft = float(ov["context_reset_fill_threshold"])
                self.context_lifecycle.set_fill_threshold(ft)
                applied_overrides["context_reset_fill_threshold"] = ft
            if "ast_cow_skip_cosmetic" in ov:
                sc = bool(ov["ast_cow_skip_cosmetic"])
                self.cow_tracker.set_skip_cosmetic(sc)
                applied_overrides["ast_cow_skip_cosmetic"] = sc
            eff_max = enforce_thinking_max_tokens(
                ov.get("default_max_tokens", core.soul.growth_policy.default_max_tokens)
            )
            self.context_lifecycle.default_max_tokens = eff_max
            applied_overrides["default_max_tokens"] = eff_max

        restored_edges = 0
        if core.reflexes.hebbian_edges:
            restored_edges = _restore_hebbian_edges(self.hippocampal_index, core.reflexes.hebbian_edges)

        return {
            "ok": True,
            "core_id": core.core_id,
            "soul_id": core.soul.soul_id,
            "core_sha256": core.compute_core_sha256(),
            "parent_sha256": core.parent_sha256,
            "applied_overrides": applied_overrides,
            "restored_hebbian_edges": restored_edges,
        }

    def sync_active_memory_core(
        self,
        *,
        core_id: Optional[str] = None,
        soul_preset: Optional[str] = None,
    ) -> MemoryCore:
        """Synchronize live kernel world mounts & reflexes into `self.active_memory_core`."""
        if self.active_memory_core is None:
            cid = str(core_id or "studio_default").strip() or "studio_default"
            preset = str(soul_preset or "strict_systems_engineer").strip() or "strict_systems_engineer"
            self.active_memory_core = _create_memory_core(
                cid,
                soul_preset=preset,
                workspace_root=self.workspace_root,
                sigreg_checkpoint_path=self.config_store.get("sigreg_checkpoint_path"),
            )
        else:
            if core_id is not None and str(core_id).strip():
                self.active_memory_core.core_id = str(core_id).strip()
            if soul_preset is not None and str(soul_preset).strip():
                self.active_memory_core.soul = _resolve_soul_preset(str(soul_preset).strip())

        core = self.active_memory_core
        live_world = _snapshot_world_mounts(
            self.hippocampal_index,
            workspace_root=core.world.workspace_root or self.workspace_root,
            sigreg_checkpoint_path=core.world.sigreg_checkpoint_path or self.config_store.get("sigreg_checkpoint_path"),
            l3_concept_map_path=core.world.l3_concept_map_path,
            read_only_shared=core.world.read_only_shared,
        )
        # Preserve any externally recorded world brick IDs / AST hashes alongside live index state
        core.world.workspace_root = live_world.workspace_root
        core.world.brick_ids = sorted(set(core.world.brick_ids) | set(live_world.brick_ids))
        core.world.ast_hashes.update(live_world.ast_hashes)
        if live_world.sigreg_checkpoint_path:
            core.world.sigreg_checkpoint_path = live_world.sigreg_checkpoint_path

        live_edges = _snapshot_hebbian_edges(self.hippocampal_index)
        if live_edges:
            core.reflexes.hebbian_edges.update(live_edges)

        cow_sum = self.cow_tracker.summary()
        if int(cow_sum.get("total_edits", 0)) > int(core.reflexes.cow_stats.get("total_edits", 0)):
            core.reflexes.cow_stats = {
                "total_edits": int(cow_sum["total_edits"]),
                "cosmetic_skipped": int(cow_sum["cosmetic_skipped"]),
                "semantic_refreshed": int(cow_sum["semantic_refreshed"]),
                "skip_rate": round(float(cow_sum["skip_rate"]), 4),
            }
        return core

    def _discover_starter_core_bundles(self) -> list[dict[str, Any]]:
        """Discover & SHA-256 verify starter `.kvcore/` bundles shipped with KVDeck."""
        starter_specs = (
            ("strict_systems_engineer_starter", "strict_systems_engineer", "Strict Systems Engineer (Starter .kvcore/)"),
            ("exploratory_architect_starter", "exploratory_architect", "Exploratory Architect (Starter .kvcore/)"),
        )
        search_roots = [
            Path(__file__).resolve().parents[2] / "docs" / "course" / "cores",
            self.workspace_root / "docs" / "course" / "cores",
        ]
        found: list[dict[str, Any]] = []
        for starter_id, soul_id, label in starter_specs:
            bundle_path: Optional[Path] = None
            for root in search_roots:
                cand = root / f"{starter_id}.kvcore"
                if cand.is_dir() and (cand / "manifest.json").is_file():
                    bundle_path = cand
                    break
            entry: dict[str, Any] = {
                "preset_id": starter_id,
                "soul_id": soul_id,
                "label": label,
                "bundle_available": bundle_path is not None,
                "bundle_dir": str(bundle_path) if bundle_path is not None else None,
                "sha256_verified": False,
                "core_sha256": None,
                "event_count": 0,
            }
            if bundle_path is not None:
                try:
                    loaded = _load_memory_core_checkpoint(bundle_path)
                    entry["sha256_verified"] = True
                    entry["core_sha256"] = loaded.compute_core_sha256()
                    entry["event_count"] = len(loaded.history.events)
                    entry["description"] = loaded.soul.description
                except Exception:
                    entry["sha256_verified"] = False
            else:
                soul = SOUL_PRESETS.get(soul_id)
                if soul is not None:
                    entry["description"] = soul.description
            found.append(entry)
        return found

    def record_stale_bleed_evaluation(
        self,
        *,
        stale_bleed_pct: Optional[float] = None,
        bleed_cases: Optional[int] = None,
        total_cases: Optional[int] = None,
        source: str = "canary_eval",
    ) -> dict[str, Any]:
        """P0.3: Record a genuine measured stale-bleed evaluation result."""
        if stale_bleed_pct is not None:
            pct = float(stale_bleed_pct)
            if not (0.0 <= pct <= 100.0):
                raise ValueError(f"stale_bleed_pct must be between 0.0 and 100.0 (got {stale_bleed_pct!r})")
            ev = {
                "stale_bleed_pct": round(pct, 4),
                "bleed_cases": int(bleed_cases) if bleed_cases is not None else None,
                "total_cases": int(total_cases) if total_cases is not None else None,
                "source": str(source or "canary_eval"),
                "evaluated_at": round(time.time(), 3),
            }
        elif bleed_cases is not None and total_cases is not None:
            tot = int(total_cases)
            bld = int(bleed_cases)
            if tot <= 0 or bld < 0 or bld > tot:
                raise ValueError(f"Invalid bleed/total counts: bleed_cases={bld}, total_cases={tot}")
            ev = {
                "stale_bleed_pct": round((100.0 * bld) / tot, 4),
                "bleed_cases": bld,
                "total_cases": tot,
                "source": str(source or "canary_eval"),
                "evaluated_at": round(time.time(), 3),
            }
        else:
            raise ValueError("Provide either stale_bleed_pct or (bleed_cases, total_cases)")
        with self._lock:
            self._stale_bleed_eval = ev
        return dict(ev)

    def clear_stale_bleed_evaluation(self) -> None:
        """Reset measured stale-bleed telemetry back to unmeasured (`None`)."""
        with self._lock:
            self._stale_bleed_eval = None

    def get_memory_core_status(self) -> dict[str, Any]:
        """Return live `.kvcore/` SHA-256 verification, B10 cascading tombstone count, and VoE alpha=0 status."""
        active_preset = str(self.config_store.get("kvcore_active_preset") or "strict_systems_engineer_starter")
        core = self.active_memory_core
        sha_verified = False
        core_sha256: Optional[str] = None
        core_id: Optional[str] = None
        soul_id: Optional[str] = None
        core_tombstones = 0

        if core is not None:
            core_id = core.core_id
            soul_id = core.soul.soul_id
            core_sha256 = core.compute_core_sha256()
            sha_verified = True
            core_tombstones = sum(1 for ev in core.history.events if getattr(ev, "tainted", False))
        else:
            starters = {s["preset_id"]: s for s in self._discover_starter_core_bundles()}
            if active_preset in starters:
                st = starters[active_preset]
                core_id = active_preset
                soul_id = st["soul_id"]
                core_sha256 = st.get("core_sha256")
                sha_verified = bool(st.get("sha256_verified"))
            elif active_preset in SOUL_PRESETS:
                soul = SOUL_PRESETS[active_preset]
                core_id = active_preset
                soul_id = soul.soul_id
                core_sha256 = soul.sha256()
                sha_verified = True

        tombstone_count = core_tombstones + len(self.t3_tombstones)
        voe_ch = self.voe_controller.channel_summary("lcars_cognitive_friction")
        last_dec = voe_ch.get("last_decision")
        if last_dec is not None:
            voe_alpha = float(last_dec.get("alpha", 0.0))
            voe_state = str(last_dec.get("state", "CALM_ZERO"))
            voe_action = str(last_dec.get("recommended_action", "noop_zero_perturbation"))
        else:
            voe_alpha = 0.0
            voe_state = "CALM_ZERO"
            voe_action = "noop_zero_perturbation"
        tau_dz = float(voe_ch.get("config", {}).get("tau_deadzone", 0.15))
        with self._lock:
            sb_eval = dict(self._stale_bleed_eval) if self._stale_bleed_eval is not None else None
        stale_bleed_pct = float(sb_eval["stale_bleed_pct"]) if sb_eval is not None else None
        stale_bleed_status = "measured" if sb_eval is not None else "unmeasured"

        return {
            "active_preset": active_preset,
            "core_id": core_id,
            "soul_id": soul_id,
            "core_sha256": core_sha256,
            "sha256_verified": sha_verified,
            "b10_tombstone_count": tombstone_count,
            "stale_bleed_pct": stale_bleed_pct,
            "stale_bleed_status": stale_bleed_status,
            "stale_bleed_measured": sb_eval is not None,
            "stale_bleed_eval": sb_eval,
            "cascading_tombstones_enabled": True,
            "voe_alpha": voe_alpha,
            "voe_state": voe_state,
            "voe_action": voe_action,
            "voe_tau_deadzone": tau_dz,
            "voe_deadzone_active": (voe_alpha == 0.0 and voe_state == "CALM_ZERO"),
        }

    def switch_memory_core_preset(
        self,
        preset_id: str,
        *,
        apply_overrides: bool = True,
        _persist_config: bool = True,
    ) -> dict[str, Any]:
        """Switch active `.kvcore/` to a verified starter bundle or built-in SoulBasis preset."""
        pid = str(preset_id or "").strip()
        if not pid:
            raise ValueError("preset_id is required")
        starters = {s["preset_id"]: s for s in self._discover_starter_core_bundles()}
        bundle_dir: Optional[str] = None
        if pid in starters:
            st = starters[pid]
            if st["bundle_available"] and st["bundle_dir"]:
                core = _load_memory_core_checkpoint(st["bundle_dir"])
                bundle_dir = st["bundle_dir"]
            else:
                core = _create_memory_core(
                    pid,
                    soul_preset=st["soul_id"],
                    workspace_root=self.workspace_root,
                    sigreg_checkpoint_path=self.config_store.get("sigreg_checkpoint_path"),
                )
        elif pid in SOUL_PRESETS:
            core = _create_memory_core(
                pid,
                soul_preset=pid,
                workspace_root=self.workspace_root,
                sigreg_checkpoint_path=self.config_store.get("sigreg_checkpoint_path"),
            )
        else:
            valid = sorted(set(starters.keys()) | set(SOUL_PRESETS.keys()))
            raise ValueError(f"Unknown memory core preset {pid!r}; valid presets: {valid}")

        attach_info = self.attach_memory_core(core, apply_overrides=apply_overrides)
        if _persist_config:
            self.config_store.update({"kvcore_active_preset": pid})
            self.emit("state_sync", {"reason": "memory_core_switched", "preset_id": pid})
        status = self.get_memory_core_status()
        return {
            **attach_info,
            "preset_id": pid,
            "bundle_dir": bundle_dir,
            "manifest": core.build_manifest(),
            "status": status,
        }

    def list_memory_core_presets(self) -> dict[str, Any]:
        """Return all built-in SoulBasis presets, starter `.kvcore/` bundles, and live B10/VoE telemetry."""
        presets = _list_soul_presets()
        starters = self._discover_starter_core_bundles()
        status = self.get_memory_core_status()
        return {
            "ok": True,
            "presets": presets,
            "preset_ids": list(SOUL_PRESETS.keys()),
            "count": len(presets),
            "active_core": (
                self.active_memory_core.build_manifest()
                if self.active_memory_core is not None
                else None
            ),
            "starter_bundles": starters,
            "active_preset": status["active_preset"],
            "active_core_status": status,
            "b10_tombstones": {
                "count": status["b10_tombstone_count"],
                "stale_bleed_pct": status["stale_bleed_pct"],
                "stale_bleed_status": status["stale_bleed_status"],
                "stale_bleed_measured": status["stale_bleed_measured"],
                "cascading_enabled": status["cascading_tombstones_enabled"],
            },
            "voe_deadzone": {
                "alpha": status["voe_alpha"],
                "state": status["voe_state"],
                "action": status["voe_action"],
                "tau_deadzone": status["voe_tau_deadzone"],
                "calm": status["voe_deadzone_active"],
            },
        }

    def save_memory_core(
        self,
        core_id: Optional[str] = None,
        *,
        tag: Optional[str] = None,
        soul_preset: Optional[str] = None,
        save_dir: Optional[str | Path] = None,
    ) -> dict[str, Any]:
        """Sync live kernel state into the active `MemoryCore` and atomically save a `.kvcore/` checkpoint."""
        core = self.sync_active_memory_core(core_id=core_id, soul_preset=soul_preset)
        dest_root = Path(save_dir).resolve(strict=False) if save_dir else (self.state_dir / "cores")
        bundle_path = _save_memory_core_checkpoint(core, dest_root, tag=tag)
        manifest = core.build_manifest(tag=tag)
        return {
            "ok": True,
            "bundle_dir": str(bundle_path),
            "core_id": core.core_id,
            "soul_id": core.soul.soul_id,
            "tag": manifest.get("tag"),
            "core_sha256": manifest["core_sha256"],
            "parent_sha256": manifest.get("parent_sha256"),
            "manifest": manifest,
        }

    def load_memory_core(
        self,
        bundle_dir: str | Path,
        *,
        apply_overrides: bool = True,
    ) -> dict[str, Any]:
        """Load & SHA-256 verify a `.kvcore/` bundle and bind it onto this kernel."""
        core = _load_memory_core_checkpoint(bundle_dir)
        attach_info = self.attach_memory_core(core, apply_overrides=apply_overrides)
        return {
            **attach_info,
            "bundle_dir": str(Path(bundle_dir).resolve(strict=False)),
            "manifest": core.build_manifest(),
            "event_count": len(core.history.events),
            "invariant_count": len(core.history.extract_invariant_set()),
        }

    def fork_memory_core(
        self,
        src_bundle_dir: Optional[str | Path] = None,
        *,
        new_core_id: str,
        soul_preset_override: Optional[str] = None,
        save_dir: Optional[str | Path] = None,
        tag: Optional[str] = None,
        attach: bool = False,
    ) -> dict[str, Any]:
        """Fork a saved (or active) `.kvcore/` checkpoint with optional Soul override and atomic save."""
        if not str(new_core_id or "").strip():
            raise ValueError("new_core_id must be a non-empty string")
        if src_bundle_dir is not None and str(src_bundle_dir).strip():
            src_path = Path(src_bundle_dir).resolve(strict=False)
            src_core = _load_memory_core_checkpoint(src_path)
            default_save_dir = src_path.parent
        else:
            src_core = self.sync_active_memory_core()
            default_save_dir = self.state_dir / "cores"

        forked = _fork_memory_core(
            src_core,
            str(new_core_id).strip(),
            soul_override=soul_preset_override if (soul_preset_override and str(soul_preset_override).strip()) else None,
        )
        dest_root = Path(save_dir).resolve(strict=False) if save_dir else default_save_dir
        bundle_path = _save_memory_core_checkpoint(forked, dest_root, tag=tag)
        if attach:
            self.attach_memory_core(forked, apply_overrides=True)
        manifest = forked.build_manifest(tag=tag)
        return {
            "ok": True,
            "bundle_dir": str(bundle_path),
            "core_id": forked.core_id,
            "soul_id": forked.soul.soul_id,
            "core_sha256": manifest["core_sha256"],
            "parent_sha256": manifest["parent_sha256"],
            "lineage": manifest["lineage"],
            "attached": bool(attach),
            "manifest": manifest,
        }

    def diff_memory_cores(
        self,
        bundle_dir_a: str | Path,
        bundle_dir_b: str | Path,
    ) -> dict[str, Any]:
        """Load & SHA-256 verify two `.kvcore/` bundles and return their quantitative `CoreDiff`."""
        core_a = _load_memory_core_checkpoint(bundle_dir_a)
        core_b = _load_memory_core_checkpoint(bundle_dir_b)
        diff = _diff_memory_cores(core_a, core_b)
        return {
            "ok": True,
            "bundle_dir_a": str(Path(bundle_dir_a).resolve(strict=False)),
            "bundle_dir_b": str(Path(bundle_dir_b).resolve(strict=False)),
            **diff.to_dict(),
        }

    def list_reflection_modes(self) -> dict[str, Any]:
        """Return all 16 canonical research-challenge modes and current reflection config."""
        return {
            "ok": True,
            "modes": _list_reflection_modes(),
            "count": 16,
            "config": self.reflection_engine.config.to_dict(),
        }

    def plan_micro_challenge(
        self,
        *,
        retry_count: int = 0,
        retry_threshold: Optional[int] = None,
        surprising_pass: bool = False,
        risky_edit: bool = False,
        confidence_flip: bool = False,
        subject: str = "",
        evidence: str = "",
        failure_summary: str = "",
        touched_files: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Trigger 1 — Plan a live clean-KV 2-mode micro-challenge (zero bloat on normal turns)."""
        plan = self.reflection_engine.plan_micro_challenge(
            retry_count=retry_count,
            retry_threshold=retry_threshold,
            surprising_pass=surprising_pass,
            risky_edit=risky_edit,
            confidence_flip=confidence_flip,
            subject=subject,
            evidence=evidence,
            failure_summary=failure_summary,
            touched_files=touched_files,
        )
        return {"ok": True, **plan.to_dict()}

    def build_decision_challenge_batch(
        self,
        decision: str,
        *,
        evidence: str = "",
        context_summary: str = "",
        mode_pack: Optional[str] = None,
        custom_modes: Optional[Sequence[str]] = None,
        wave_size: int = 8,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        """Trigger 3 — Build clean-KV C8 fan-out batch (`4-core` or `16-full` in 2 C8 waves)."""
        batch = self.reflection_engine.build_decision_challenge_batch(
            decision,
            evidence=evidence,
            context_summary=context_summary,
            mode_pack=mode_pack,
            custom_modes=custom_modes,
            wave_size=wave_size,
            metadata=metadata,
        )
        return {"ok": True, **batch.to_dict()}

    def run_session_reflection(
        self,
        summary: SessionSummary | Mapping[str, Any],
        *,
        persist_lessons: bool = False,
        apply_index_updates: bool = True,
        existing_lessons_md: Optional[str] = None,
    ) -> dict[str, Any]:
        """Trigger 2 — Run idle-GPU / end-of-session 16-mode SWR consolidation."""
        res = self.reflection_engine.run_session_reflection(
            summary,
            hippocampal_index=self.hippocampal_index,
            config_store=self.config_store,
            existing_lessons_md=existing_lessons_md,
            persist_lessons=persist_lessons,
            apply_index_updates=apply_index_updates,
        )
        return {"ok": True, **res.to_dict()}

    def evaluate_context_checkpoint(
        self,
        active_tokens: Optional[int] = None,
        n_ctx: Optional[int] = None,
        *,
        thread_id: Optional[str] = None,
        mode_pack: Optional[str] = None,
    ) -> dict[str, Any]:
        """Evaluate the 75% Context 'Wrap & Reflect' soft-trigger monitor."""
        with self._lock:
            eff_thread_id = str(thread_id or self.active_thread_id or "thr_main")
            mounted_ids = [str(b.get("id")) for b in self.active_bricks if b.get("id")]
            eff_active = (
                int(active_tokens)
                if active_tokens is not None
                else int(self.last_mount_info.get("total_tokens") or 0)
            )
        eff_n_ctx = int(n_ctx) if n_ctx is not None else int(KVOS_CONTEXT_WINDOW)
        status = self.checkpoint_monitor.evaluate(
            eff_active,
            eff_n_ctx,
            mounted_brick_ids=mounted_ids,
            thread_id=eff_thread_id,
            mode_pack=mode_pack,
        )
        return {"ok": True, **status.to_dict()}

    def get_envelope_drift_summary(self, *, include_samples: bool = True, limit: int = 20) -> dict[str, Any]:
        """Return Sensor #6 Envelope & Rehearsal Drift rolling metrics and structured alerts."""
        return {"ok": True, **self.drift_monitor.snapshot(include_samples=include_samples, limit=limit)}

    def record_envelope_sample(
        self,
        *,
        raw_text: Optional[str] = None,
        run_id: Optional[str] = None,
        think_close_count: int = 1,
        patch_parse_attempted: bool = False,
        patch_parse_failed: bool = False,
        bare_path_fallback: bool = False,
        think_tokens: Optional[int] = None,
        visible_tokens: Optional[int] = None,
        ceiling_cutoff: Optional[bool] = None,
        expect_patch_envelope: bool = False,
    ) -> dict[str, Any]:
        """Record a per-run Sensor #6 sample (from raw model output or explicit telemetry fields)."""
        if raw_text is not None:
            sample = self.drift_monitor.record_response(
                raw_text,
                run_id=run_id,
                expect_patch_envelope=expect_patch_envelope,
                think_tokens=think_tokens,
                visible_tokens=visible_tokens,
                ceiling_cutoff=ceiling_cutoff,
            )
        else:
            sample = self.drift_monitor.record_sample(
                run_id=run_id,
                think_close_count=think_close_count,
                patch_parse_attempted=patch_parse_attempted,
                patch_parse_failed=patch_parse_failed,
                bare_path_fallback=bare_path_fallback,
                think_tokens=int(think_tokens or 0),
                visible_tokens=int(visible_tokens or 0),
                ceiling_cutoff=bool(ceiling_cutoff),
            )
        return {
            "ok": True,
            "sample": sample.to_dict(),
            "drift": self.drift_monitor.snapshot(include_samples=False),
        }

    def route_bricks_with_confidence(
        self,
        query: str,
        *,
        max_k: Optional[int] = None,
        shelf_prefix: Optional[str] = None,
        allow_cluster: bool = True,
        query_embedding: Optional[Any] = None,
        query_nope_k: Optional[Any] = None,
    ) -> dict[str, Any]:
        """Route a query through the L1 Hippocampal Index & Sensor #2 (+ optional L1.5 SIGReg fallback)."""
        decision = self.hippocampal_index.route_with_confidence(
            query,
            max_k=max_k,
            shelf_prefix=shelf_prefix,
            allow_cluster=allow_cluster,
            query_embedding=query_embedding,
            query_nope_k=query_nope_k,
        )
        return {"ok": True, **decision.to_dict()}

    def route_bricks_dual_channel(
        self,
        query: str,
        *,
        query_embedding: Optional[Any] = None,
        query_nope_k: Optional[Any] = None,
        max_k: Optional[int] = None,
        shelf_prefix: Optional[str] = None,
        allow_cluster: bool = True,
    ) -> dict[str, Any]:
        """Route a query via the Dual-Channel (`L1 Symbol-IDF + L1.5 SIGReg`) confidence gate."""
        decision = self.hippocampal_index.route_dual_channel(
            query,
            query_embedding=query_embedding,
            query_nope_k=query_nope_k,
            max_k=max_k,
            shelf_prefix=shelf_prefix,
            allow_cluster=allow_cluster,
        )
        return {"ok": True, **decision.to_dict()}

    def mark_file_stale(self, file_path: str, *, reason: str = "file_modified") -> dict[str, Any]:
        """Selectively methylate bricks touching `file_path` & flag linked L3 Evidence claims."""
        res = self.hippocampal_index.mark_stale(file_path, reason=reason)
        return {"ok": True, **res.to_dict()}

    def brick_health_lint(self, *, limit: int = 50) -> dict[str, Any]:
        """Return Sensor #5 Brick Structural Health Lint summary & recent log from the active adapter."""
        summary_fn = getattr(self.adapter, "brick_health_lint_summary", None)
        log_fn = getattr(self.adapter, "brick_health_lint_log", None)
        if callable(summary_fn) and callable(log_fn):
            summary = summary_fn()
            entries = log_fn(limit=limit)
            has_obs = bool(entries) or int((summary or {}).get("total_extracted") or 0) > 0
            return {
                "ok": True,
                "supported": True,
                "measured": has_obs,
                "summary": summary,
                "entries": entries,
            }
        return {
            "ok": True,
            "supported": False,
            "measured": False,
            "reason": "Active adapter does not expose brick health lint telemetry",
            "summary": {"total_extracted": 0, "entries_tracked": 0},
            "entries": [],
        }

    def update_guardrails_policy(
        self,
        new_policy: dict[str, Any],
        headers: Mapping[str, str],
        actor: str = "human",
    ) -> dict[str, Any]:
        """Update Layer 1 Guardrails and immediately purge newly denied rows from SQLite catalog & Vault."""
        updated = self.guardrails.update_policy(new_policy, headers=headers, actor=actor)
        self.undo_kept.keep(look=True)
        self.record.look()
        notice = ""
        if copy_path := self.guardrails.kept_copy:
            notice = f"The rules file was damaged. It is kept as {copy_path}. Look there for locks and rules that are missing now."
            self.emit("notice", {"text": notice, "level": "warning"})
        lens = self.graph.get_lens(self.active_lens_id)
        extra_deny = lens.extra_deny_tags if lens else []
        evicted_ids: list[str] = []
        with self._lock:
            kept_active: list[dict[str, Any]] = []
            for b in self.active_bricks:
                if b.get("tier") == "T0" and b.get("auto_generated"):
                    kept_active.append(b)
                    continue
                if b.get("kind") == "crate":
                    kept_active.append(b)
                    continue
                rel_file = b.get("file") or b.get("source_file")
                ent = self.graph.get_entity(b["id"]) or {
                    "id": b["id"],
                    "uri": f"file://{rel_file}" if rel_file else "",
                    "tags": list(b.get("tags") or []),
                }
                if self.guardrails.is_entity_visible(ent, actor="agent", extra_deny_tags=extra_deny):
                    kept_active.append(b)
                else:
                    evicted_ids.append(b["id"])
            if evicted_ids:
                self.active_bricks = kept_active
                self.bus_revision += 1

            for vid in list(self.vault_bricks.keys()):
                vb = self.vault_bricks[vid]
                rel_file = vb.get("file") or vb.get("source_file")
                ent = {
                    "id": vid,
                    "uri": f"file://{rel_file}" if rel_file else "",
                    "tags": list(vb.get("tags") or []),
                }
                if not self.guardrails.is_entity_visible(ent, actor="agent", extra_deny_tags=extra_deny):
                    self.vault_bricks.pop(vid, None)
        for eid in evicted_ids:
            try:
                self.adapter.evict_brick(eid)
            except Exception:
                pass
        self._save_persisted_vault()
        if self.graph.auto_persist:
            with self.graph.saving_can_wait():
                self.graph.save_graph()  # what it said of a file that is hidden now leaves it
        purged = self.catalog.purge_denied(extra_deny_tags=extra_deny)
        mem_purged = self.mem_search.purge_denied()
        with self._lock:
            for sp in list(self.headroom_staged.keys()):
                if not self._mem_search_base_allow(sp, ()):
                    self.headroom_staged.pop(sp, None)
        self.emit("state_sync", {"reason": "guardrails_updated", "purged": purged, "mem_search_purged": mem_purged})
        return {
            "ok": True,
            "policy": updated,
            **({"notice": notice} if notice else {}),
            "summary": self.guardrails.get_summary(),
            "purged": purged,
            "mem_search_purged": mem_purged,
        }

    # ------------------------------------------------------------------
    # SSE Event Bus
    # ------------------------------------------------------------------

    def subscribe_events(
        self,
        *,
        session_id: Optional[str] = None,
    ) -> queue.Queue[tuple[str, dict[str, Any]]]:
        q: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue(maxsize=256)
        if session_id is not None:
            scope = self.get_session(session_id, create=True)
            assert scope is not None
            with self._sse_lock:
                scope.subscribers.append(q)
            return q
        with self._sse_lock:
            self._sse_subscribers.append(q)
        return q

    def unsubscribe_events(
        self,
        q: queue.Queue[tuple[str, dict[str, Any]]],
        *,
        session_id: Optional[str] = None,
    ) -> None:
        if session_id is not None:
            scope = self.get_session(session_id, create=False)
            if scope is not None:
                with self._sse_lock:
                    if q in scope.subscribers:
                        scope.subscribers.remove(q)
            return
        with self._sse_lock:
            if q in self._sse_subscribers:
                self._sse_subscribers.remove(q)
        with self._sessions_lock:
            scopes = list(self._sessions.values())
        with self._sse_lock:
            for sc in scopes:
                if q in sc.subscribers:
                    sc.subscribers.remove(q)

    def emit(
        self,
        event_type: str,
        data: dict[str, Any],
        *,
        session_id: Optional[str] = None,
        turn_id: Optional[str] = None,
    ) -> dict[str, Any]:
        if getattr(self._doing, "quiet", False):
            return {}
        self._note_deck()
        now_ts = round(time.time(), 3)
        payload = {"ts": now_ts, **data}
        eff_sid = str(session_id).strip() if session_id is not None and str(session_id).strip() else None
        if eff_sid is not None:
            payload.setdefault("session_id", eff_sid)
        eff_tid = turn_id or (str(data.get("turn_id")) if data.get("turn_id") is not None else None)
        envelope = self.event_journal.append(
            event_type,
            payload,
            session_id=eff_sid,
            turn_id=eff_tid,
            workspace_revision=int(getattr(self, "bus_revision", 0)),
            ts=now_ts,
        )
        # Stamp unified envelope metadata onto emitted SSE payload while preserving all legacy fields
        payload["schema"] = envelope["schema"]
        payload["event_id"] = envelope["event_id"]
        payload["cursor"] = envelope["cursor"]
        payload["seq"] = envelope["seq"]
        payload["kind"] = envelope["kind"]
        payload["workspace_revision"] = envelope["workspace_revision"]
        if event_type == "timeline_span_start":
            sid = str(data.get("span_id") or "").strip()
            if sid:
                with self._lock:
                    if len(self._live_timeline_spans) >= 64:
                        oldest = min(
                            self._live_timeline_spans.items(),
                            key=lambda kv: float(kv[1].get("started_at_ts") or 0.0),
                        )[0]
                        self._live_timeline_spans.pop(oldest, None)
                    self._live_timeline_spans[sid] = {
                        "span_id": sid,
                        "thread_id": str(data.get("thread_id") or self.active_thread_id),
                        "agent_id": str(data.get("agent_id") or "main"),
                        "lane_kind": str(data.get("lane_kind") or "agent"),
                        "track": str(data.get("track") or "think"),
                        "label": str(data.get("label") or "streaming…"),
                        "start_ms": float(data.get("start_ms") if data.get("start_ms") is not None else (data.get("rel_start_ms") or 0.0)),
                        "started_at_ts": now_ts,
                    }
        elif event_type == "timeline_span_end":
            with self._lock:
                for key_name in ("span_id", "live_span_id"):
                    sid = str(data.get(key_name) or "").strip()
                    if sid:
                        self._live_timeline_spans.pop(sid, None)
                fid = str(data.get("frame_id") or "").strip()
                if fid:
                    for k in [k for k in self._live_timeline_spans if fid in k]:
                        self._live_timeline_spans.pop(k, None)
        if eff_sid is not None:
            scope = self.get_session(eff_sid, create=False)
            if scope is not None:
                with self._sse_lock:
                    dead_s: list[queue.Queue[tuple[str, dict[str, Any]]]] = []
                    for q in scope.subscribers:
                        try:
                            q.put_nowait((event_type, payload))
                        except queue.Full:
                            dead_s.append(q)
                    for q in dead_s:
                        if q in scope.subscribers:
                            scope.subscribers.remove(q)
            return envelope
        with self._sse_lock:
            dead: list[queue.Queue[tuple[str, dict[str, Any]]]] = []
            for q in self._sse_subscribers:
                try:
                    q.put_nowait((event_type, payload))
                except queue.Full:
                    dead.append(q)
            for q in dead:
                if q in self._sse_subscribers:
                    self._sse_subscribers.remove(q)
        return envelope

    # ------------------------------------------------------------------
    # Performance Telemetry Helpers
    # ------------------------------------------------------------------

    def _get_engine_metrics(self) -> dict[str, Any]:
        if not hasattr(self.adapter, "metrics"):
            return {}
        now = time.monotonic()
        with self._metrics_cache_lock:
            if (now - self._metrics_cache_ts) < 1.5 and self._metrics_cache:
                return dict(self._metrics_cache)
        try:
            gm = self.adapter.metrics()  # type: ignore[attr-defined]
            if not isinstance(gm, dict):
                gm = {}
        except Exception:
            gm = {}
        with self._metrics_cache_lock:
            self._metrics_cache = gm
            self._metrics_cache_ts = now
        return dict(gm)

    def _on_perf_sample(
        self,
        category: str,
        sample: Optional[dict[str, Any]],
        summary: dict[str, Any],
    ) -> None:
        self.emit(
            "perf_sample",
            {
                "category": category,
                "sample": sample,
                "summary": summary,
                "cleared": category == "cleared",
            },
        )

    def _build_kvb3_contract(self, perf_summary: Mapping[str, Any]) -> dict[str, Any]:
        """Build an honest KVB3 / Storage-Tier contract status block (zero fake checkmarks)."""
        vmap: dict[str, Any] = {}
        try:
            raw_vm = self.adapter.vram_map()
            if isinstance(raw_vm, dict):
                vmap = raw_vm
        except Exception:
            vmap = {}

        nvme = (
            vmap.get("nvme")
            if isinstance(vmap.get("nvme"), dict)
            else (vmap.get("nvme_tier") if isinstance(vmap.get("nvme_tier"), dict) else {})
        )
        caps = vmap.get("offload_capabilities") if isinstance(vmap.get("offload_capabilities"), dict) else {}
        last_kv = perf_summary.get("last_kvlink") if isinstance(perf_summary, Mapping) else None
        live_fmt = last_kv.get("brick_format") if isinstance(last_kv, Mapping) else None
        live_io = last_kv.get("io_mode") if isinstance(last_kv, Mapping) else None
        live_crc = last_kv.get("crc_verified") if isinstance(last_kv, Mapping) else None
        live_ident = last_kv.get("identity_verified") if isinstance(last_kv, Mapping) else None

        kvb3_live = str(live_fmt or "").lower() == "kvb3"
        nvme_enabled = bool(caps.get("nvme_cold_supported", False))
        ram_offload_ready = bool(caps.get("supports_kv_offload", False))

        return {
            "active_format": live_fmt or ("kvb3" if kvb3_live else None),
            "active_io_mode": live_io,
            "kvb3_live": kvb3_live,
            "status": "kvb3_active" if kvb3_live else "awaiting_phase1_daemon",
            "ssd_spill_enabled": nvme_enabled,
            "ram_offload_ready": ram_offload_ready,
            "tbw_24h_gb": nvme.get("tbw_24h_gb"),
            "tbw_24h_cap_gb": nvme.get("tbw_24h_cap_gb"),
            "tbw_provenance": nvme.get("tbw_provenance", "unavailable"),
            "crc_verified": live_crc,
            "identity_verified": live_ident,
            "identity_fields": ["model_arch_id", "primer_hash", "params_hash", "crc32c"],
            "known_io_modes": [
                "vram-cow",
                "pcie-pinned",
                "io_uring",
                "pread",
                "pread-odirect",
                "buffered",
                "cufile-p2p",
                "cufile-nvfs",
                "cufile-compat",
            ],
        }

    def get_perf_snapshot(self, view: Optional[CallerView] = None) -> dict[str, Any]:
        # Force a fresh engine metrics read on explicit GET /api/studio/perf
        gm: dict[str, Any] = {}
        if hasattr(self.adapter, "metrics"):
            try:
                raw = self.adapter.metrics()  # type: ignore[attr-defined]
                if isinstance(raw, dict):
                    gm = raw
                    with self._metrics_cache_lock:
                        self._metrics_cache = dict(gm)
                        self._metrics_cache_ts = time.monotonic()
            except Exception:
                gm = {}

        is_agent = view is not None and view.principal != "human"
        baselines = load_committed_waterfall_baselines(
            self.workspace_root,
            extra_receipts_dirs=None if is_agent else self.catalog.extra_receipts_dirs,
        )

        # Guardrail check for agent callers: never leak denied receipt paths or file labels
        def _is_denied_ref(raw_val: str) -> bool:
            cand = raw_val[5:] if raw_val.startswith("file:") else raw_val
            if not cand:
                return False
            return not self.guardrails.is_path_visible_to_agent(cand)

        if is_agent:
            filtered_baselines: list[dict[str, Any]] = []
            for b in baselines:
                rpath = str(b.get("receipt_path") or "")
                if rpath and _is_denied_ref(rpath):
                    continue
                filtered_baselines.append(b)
            baselines = filtered_baselines

        if gm:
            with self._lock:
                pinned_cnt = len(self.brick_page_map) if self.brick_page_map else sum(
                    1 for b in self.active_bricks if b.get("tier") != "T4"
                )
            self.perf.record_vram_conservation_from_metrics(gm, pinned_bricks=pinned_cnt)

        prelim_summary = self.perf.summary(engine_metrics=gm)
        kvb3_contract = self._build_kvb3_contract(prelim_summary)
        snap = self.perf.snapshot(
            engine_metrics=gm,
            baselines=baselines,
            kvb3_contract=kvb3_contract,
        )
        snap["virtual_address_zones"] = self.build_virtual_address_zones(view=view)

        if is_agent:
            def _redact_item(item: dict[str, Any]) -> dict[str, Any]:
                out = dict(item)
                for key in ("label", "brick_id", "receipt_ref"):
                    val = out.get(key)
                    if isinstance(val, str) and val and _is_denied_ref(val):
                        out[key] = "[redacted]"
                if "[redacted]" in out.values() and "brick_id" in out:
                    out["brick_id"] = "[redacted]"  # the id is made from the file's name
                return out

            snap["series"] = {
                cat: [_redact_item(it) for it in items]
                for cat, items in snap.get("series", {}).items()
            }
            snap["recent"] = [_redact_item(it) for it in snap.get("recent", [])]
            if isinstance(snap.get("summary"), dict):
                li = snap["summary"].get("last_indexing")
                if isinstance(li, dict) and isinstance(li.get("label"), str) and _is_denied_ref(li["label"]):
                    snap["summary"] = dict(snap["summary"])
                    snap["summary"]["last_indexing"] = {**li, "label": "[redacted]"}
        return snap

    def clear_perf(self) -> dict[str, Any]:
        return self.perf.clear()

    # ------------------------------------------------------------------
    # Undo Log (`StudioEvent`)
    # ------------------------------------------------------------------

    @contextlib.contextmanager
    def steps_of_an_agent(self, run: Optional[Run] = None, by: str = "", who: str = "", aside: bool = True) -> Iterator[None]:
        """While an agent works in this thread: the files that it loads or takes out are no steps of the person (see `undo_event`), unless
        that is what it was told to do (`aside` False). `by`: its name, for the list of steps; `who`: which one it is."""
        doing = self._doing
        before = getattr(doing, "agent", False), getattr(doing, "run", ""), getattr(doing, "by", ""), getattr(doing, "who", "")
        doing.agent, doing.run, doing.by, doing.who = aside, run.id if run is not None else "", by, who
        try:
            yield
        finally:
            doing.agent, doing.run, doing.by, doing.who = before

    @contextlib.contextmanager
    def quietly(self) -> Iterator[None]:
        """For loading many files in this thread as one step: no undo entries, no events, one graph, nothing joined.
        Whoever calls it does at the end what is needed once."""
        self._doing.quiet = True
        try:
            with self.defer_kv_sync(), self.graph.many_files():
                yield
        finally:
            self._doing.quiet = False

    def _push_undo(self, kind: str, label: str, revert_data: dict[str, Any]) -> dict[str, Any]:
        if by := getattr(self._doing, "by", ""):
            label = f"{label} ({by})"
        ev = {
            "id": f"ev_{uuid.uuid4().hex[:10]}",
            "kind": kind,
            "label": label,
            "ts": round(time.time(), 3),
            "revert": revert_data,
            "reverted": False,
        }
        if kind in ("kv_mount", "kv_evict") and getattr(self._doing, "agent", False):
            ev["aside"] = True
        if run := getattr(self._doing, "run", ""):
            ev["run"] = run
        if who := getattr(self._doing, "who", ""):
            ev["who"] = who
        if getattr(self._doing, "quiet", False):
            return ev
        with self._lock:
            if run and revert_data.get("wrote"):
                self.agent_runs.first_step(run)
            self.undo_stack = undo_marks.last_steps([*self.undo_stack, ev])
            self.undo_kept.keep()
        self.emit("undo_event", {"event": {k: v for k, v in ev.items() if k != "revert"}})
        return ev

    def _put_files(
        self, files: Mapping[str, Optional[bytes]], expected: Optional[Mapping[str, Optional[bytes]]] = None,
        marks: Optional[Mapping[str, str]] = None, keep: Optional[Callable[..., None]] = None,
    ) -> dict[str, Optional[bytes]]:
        """Write all of these files or none (None: the file goes). Returns what stood there.

        `keep`: Undo writes. It gets what stands there and what comes, before any file is touched (`Shelf.keep`), and then nothing is
        lost that another program writes in this very moment.

        `expected`: what must stand there now, or `marks` of it (`second_try._mark`). If one differs, somebody else changed it:
        `RevisionConflictError`, and nothing is written.
        """
        with self._lock:
            with self.guardrails.one_look():
                found = {rel: self.guardrails.check_file_access(rel, op="write", actor="human") for rel in files}
            places = {rel: f[0] for rel, f in found.items()}
            was = {rel: second_try._bytes_of(p) for rel, p in places.items()}
            other = [
                rel for rel in files
                if found[rel][1] != rel  # a link stands there now
                or expected is not None and was[rel] != expected.get(rel) or marks is not None and second_try._mark(was[rel]) != marks.get(rel)
            ]
            if other:
                raise RevisionConflictError(other[0], "the text from before", "another text", conflicts=[{"path": rel} for rel in other])
            if keep is not None:
                keep(was, files)
            done: list[str] = []
            ready: dict[str, Path] = {}
            try:
                for rel, data in files.items() if keep is not None else ():  # all that needs room on the disk comes before the first change
                    if data is not None and data != was[rel]:
                        with contextlib.suppress(FileExistsError, NotADirectoryError):  # a file has to go first where its folder will be
                            ready[rel] = self._beside(places[rel])
                            places[rel].parent.mkdir(parents=True, exist_ok=True)
                            self._write_beside(ready[rel], data, places[rel])
                for rel, data in sorted(files.items(), key=lambda f: f[1] is not None):  # what goes makes room for a folder of its name
                    if data != was[rel]:
                        self._put_file(places[rel], data, was[rel], rel, keep is not None, ready.get(rel))
                        done.append(rel)
                if keep is not None:  # the undo list lets go of these texts next
                    undo_marks.on_the_disk(places[rel] for rel in done if files[rel] is not None)
            except (OSError, RevisionConflictError) as e:
                gone = []
                for rel in reversed(done):
                    try:
                        self._put_file(places[rel], was[rel], files[rel], rel, keep is not None)
                    except (OSError, RevisionConflictError):
                        gone.append(rel)
                if gone and keep is not None:
                    raise NotRestored(gone, getattr(e, "strerror", None) or "another program changed a file") from e
                raise
            finally:
                for tmp in ready.values():
                    with contextlib.suppress(OSError):
                        tmp.unlink(missing_ok=True)
            for rel in done:
                self._file_revisions[rel] = self._file_revisions.get(rel, 1) + 1
        return was

    def _note_number(self, rel: str, place: Path) -> None:
        """Which file this is: its number stays when another program renames it."""
        with contextlib.suppress(OSError):
            st = os.stat(place)
            self._numbers[rel] = st.st_dev, st.st_ino

    @staticmethod
    def _beside(place: Path) -> Path:
        return place.with_name(f"{place.name}.kvstudio.{os.getpid()}.{secrets.token_hex(6)}.tmp")

    @staticmethod
    def _write_beside(tmp: Path, data: bytes, place: Path) -> None:
        """For the owner only until it gets the rights of the file that it replaces. A new file has the usual ones."""
        if place.is_file():
            tmp.touch(0o600, exist_ok=False)
        tmp.write_bytes(data)

    def _put_file(self, place: Path, data: Optional[bytes], was: Optional[bytes], rel: str, undo: bool = False, ready: Optional[Path] = None) -> None:
        """Write this file (None: it goes) if `was` still stands there. Everything slow comes first. What another program writes
        between the last look and the exchange is lost, but that is a fraction of a millisecond. Not in `undo`: there it is looked
        at once more when it is out of the way, and comes back if it is another text. `ready`: a file beside it that has the text already."""
        tmp = ready or self._beside(place)
        try:
            if data is not None:
                if ready is None or not ready.exists():
                    place.parent.mkdir(parents=True, exist_ok=True)
                    self._write_beside(tmp, data, place)
                if was is not None:
                    with contextlib.suppress(OSError):
                        shutil.copymode(place, tmp)  # a script stays one that can be run
            if (now := second_try._bytes_of(place)) != was:
                before, after = (None if d is None else _content_hash(line_ends.text_of(d)) for d in (was, now))
                raise RevisionConflictError(
                    rel, before, after, expected_hash=before, current_hash=after,
                    conflicts=[{"path": rel, "expected_hash": before, "current_hash": after}],
                )
            if undo and not place.is_dir():
                if not undo_marks.change_places(tmp if data is not None else None, place, was, data):
                    raise RevisionConflictError(rel, "the text from before", "another text", conflicts=[{"path": rel}])
                if data is not None:
                    self._note_number(rel, place)
            elif data is None:
                place.unlink(missing_ok=True)
            else:
                if place.is_dir():  # with empty folders in it at most, else this fails and nothing is lost
                    for folder, _, _ in os.walk(place, topdown=False):
                        os.rmdir(folder)
                os.replace(tmp, place)
                self._note_number(rel, place)
        finally:
            tmp.unlink(missing_ok=True)

    def _show_files(self, files: Mapping[str, Optional[bytes]]) -> None:
        """The graph and the loaded bricks after `_put_files`."""
        evict_ids: list[str] = []
        with self.graph.many_files():  # the graph is written once, not once for each file
            for rel, data in files.items():
                if data is not None:
                    text = line_ends.text_of(data)
                    ent = self.index_file(rel, text)
                    brick = self._refresh_mounted_file_brick(rel, text, promote_hot=False, entity_id=ent["id"])
                    if brick:
                        evict_ids.append(brick["id"])
        with self._lock:
            for bid in evict_ids:
                self._pending_patch_ids.add(bid)
            self.bus_revision += 1
        for bid in evict_ids:
            try:
                self.adapter.evict_brick(bid)
            except Exception:
                pass
        self._try_sync_kv_nonfatal()

    def exchange_files(self, files: Mapping[str, Optional[bytes]], expected: Mapping[str, Optional[bytes]], label: str = "") -> None:
        """Another version of several files, all or none (see `_put_files`). With a label it is one entry in the undo list."""
        rights = self.agent_runs._rights(expected)
        self.shelf.add(label or "A second try of the coding agent", {rel: (data, rights.get(rel) or 0o644) for rel, data in expected.items() if data is not None and data != files.get(rel)})
        was = self._put_files(files, expected)
        if label:
            self._push_undo("multi_file_commit", label, {
                "files": [{"path": rel, "previous_bytes": data} for rel, data in was.items()], "wrote": {rel: second_try._mark(data) for rel, data in files.items()},
            })
        try:
            self._show_files(files)
        except Exception:
            pass  # the files are right; the next question looks at them again (`read_changed_files`)

    @staticmethod
    def _files_before(event: Mapping[str, Any]) -> dict[str, Optional[bytes]]:
        """The files that a step wrote, as they were before it."""
        rev = event["revert"]
        if not rev:  # its texts are gone (`lost`)
            return {}
        if event["kind"] == "file_write":
            return {str(rev["path"]): rev["previous_bytes"]}
        if event["kind"] == "file_split":
            return {str(rev["part1_path"]): rev["part1_previous_bytes"], str(rev["part2_path"]): None}
        return {str(f["path"]): f.get("previous_bytes") for f in rev.get("files") or ()}

    def _next_undo(self, event_id: Optional[str]) -> tuple[Optional[dict[str, Any]], list[dict[str, Any]], list[str]]:
        """The step to take back, or the steps that are left out and were not named yet, with their files.

        A step is left out while its file holds something else than it wrote (`wrote`), and with it every older one on the same files:
        it would write over the same text. And with it every older one that would take away what may be the only copy of a text that
        does not come back now (`undo_marks.only_copies`).
        """
        left_out: list[dict[str, Any]] = []
        files: list[str] = []
        blocked: set[str] = set()
        old: dict[str, tuple[Optional[bytes], str]] = {}  # of the steps that are left out: what stood there, and the mark of what they wrote
        for e in reversed(self.undo_stack):
            if e["reverted"]:
                continue
            if e.get("lost"):
                if event_id in (None, "", e["id"]):
                    return e, [] if event_id else left_out, files
                blocked.update(e.get("left") or ())
                continue
            rev, before = e["revert"], self._files_before(e)
            own, wrote = list(before), rev.get("wrote") or {}
            going = {rel for rel, data in before.items() if data is None}
            later = [rel for rel, mark in wrote.items() if undo_marks.mark_now(self, rel, going) != mark]
            command = rev.get("command") or ()
            later += undo_marks.only_copies(old, {rel: mark for rel, mark in wrote.items() if rel not in later}, command, going & set(command))
            if later or blocked & set(own):
                its = list(dict.fromkeys([*later, *(f for f in own if f in blocked), *own]))
                blocked.update(its)
                old.update({rel: (data, wrote.get(rel, "")) for rel, data in before.items()})
                if e["id"] == event_id:
                    return None, [e], its
                if not e.get("told"):
                    left_out.append(e)
                    files = list(dict.fromkeys([*files, *its]))
            elif event_id in (None, "", e["id"]):
                return e, [] if event_id else left_out, files
        return None, [] if event_id else left_out, files

    def _newest_steps(self) -> dict[str, dict[str, Any]]:
        """The step that wrote each file last, of those that Undo can take back."""
        newest: dict[str, dict[str, Any]] = {}
        for e in reversed(self.undo_stack):
            if not e["reverted"]:
                for rel in e["revert"].get("wrote") or {}:
                    newest.setdefault(rel, e)
        return newest

    def steps_that_stand(self) -> dict[str, dict[str, Any]]:
        """Before a command of an agent: the newest step of each file that still holds what this step wrote. Not one that the person has kept
        meanwhile: what comes after that waits for them anew."""
        with self._lock:
            return {
                rel: e for rel, e in self._newest_steps().items() if undo_marks.mark_now(self, rel) == e["revert"]["wrote"][rel] and rel not in (e.get("run_kept") or ())
            }

    def saved_since(self, last: Sequence[dict[str, Any]]) -> set[str]:
        """Files that the person saved in Studio since `last` was the newest step (a list with that step, or an empty one)."""
        out: set[str] = set()
        with self._lock:
            for e in reversed(self.undo_stack):
                if last and e is last[0]:
                    break
                out.update(e["revert"].get("wrote") or {})
        return out

    def command_belongs_to(self, steps: Mapping[str, dict[str, Any]]) -> None:
        """After the command: what it made of these files (a formatter, say) goes with their steps, and one Undo takes both back.
        A file that had a foreign change before is not among them, and one that was saved in Studio meanwhile has a newer step."""
        with self._lock:
            newest = self._newest_steps()
            for rel, e in steps.items():
                if newest.get(rel) is e:
                    now = undo_marks.mark_now(self, rel)
                    e["revert"]["wrote"][rel] = undo_marks.STAYS if " " in now else now  # a link or a folder now
        self.undo_kept.keep()

    def _undo_left_out(self, steps: Sequence[dict[str, Any]], files: Sequence[str], one: bool) -> dict[str, Any]:
        """What the person is told. `one`: they asked for this step and not for the last one, so there is no step before it."""
        for e in steps:
            e["told"] = True
        now = undo_marks.mark_now(self, files[0])
        what = "changed" if now else "deleted or renamed"
        it = "it as it is" if len(files) == 1 else f"it and {len(files) - 1} more as they are"
        then = "" if one else " Press Undo again for the step before." if self._next_undo(None)[0] else " There is no other step to undo."
        why = f"was {what} after this step"
        if any((e["revert"].get("wrote") or {}).get(files[0]) in (now or None, undo_marks.STAYS) for e in steps):
            why = "may be the only copy of a text that is gone"
        return {"ok": False, "code": "CHANGED_SINCE", "error": f"{shown_name(files[0])} {why}, so Undo leaves {it}.{then}"}

    def last_step_in(self, rel_path: str) -> Optional[dict[str, Any]]:
        """What Undo in an editor would take back: the last step that changed the text of this file. None: there is none, or the
        file itself was made then."""
        rel = self.guardrails.check_file_access(rel_path, op="read", actor="human")[1]
        with self._lock:
            for e in reversed(self.undo_stack):
                files = {} if e["reverted"] else self._files_before(e)
                if rel in files:
                    rev = e["revert"]
                    return None if files[rel] is None else {
                        "event_id": e["id"], "label": e["label"], "ts": e["ts"], "files": [f for f in files if f != rel],
                        "agent": bool(rev.get("in_a_run") or rev.get("agent")),
                    }
        return None

    def undo_event(self, event_id: Optional[str] = None, actor: str = "human") -> dict[str, Any]:
        """Take one step back. What an agent loaded or took out on its way goes along, so one press is one step that a person knows."""
        while True:
            with self._lock:
                step, left_out, _ = self._next_undo(event_id)
            along = not event_id and not left_out and step is not None and bool(step.get("aside"))
            res = self._undo_event(event_id, actor)
            self.undo_kept.keep()
            if not (along and res["ok"]):
                return res
            with self._lock:
                if not any(not e["reverted"] for e in self.undo_stack):
                    return res

    def _undo_event(self, event_id: Optional[str], actor: str) -> dict[str, Any]:
        with self._lock:
            target, left_out, files = self._next_undo(event_id)
            if left_out:
                return self._undo_left_out(left_out, files, bool(event_id))
            if not target:
                return {"ok": False, "error": "No undoable event found"}
            if target.get("lost"):
                target["reverted"] = True  # said once
                return not_kept(target, self._next_undo(None)[0] is not None)
            rev = target["revert"]
            kind = target["kind"]
            if kind == "kv_excise":
                if actor != "human":
                    return dict(self._ONLY_THE_PERSON)
                if rev.get("cut_ids"):
                    if self._cuts.look() is not None and self._cuts.damage:
                        return {"ok": False, "error": f"The cut cannot be taken back now: {self._cuts.damage}", "code": "NOT_POSSIBLE"}
                    if not set(rev["cut_ids"]) & set(self._cuts.ids()):
                        return {"ok": False, "error": "This cut is not on the list any more, or it went along with its file to another place. "
                                "Take it back in the list of cuts.", "code": "NO_SUCH_CUT"}
                    self._cuts.drop(rev["cut_ids"])

        missed: list[str] = []
        if "rows" in rev:
            now, missed = self.undo_kept.deck_of(rev)
            target = {**target, "revert": {**{a: b for a, b in rev.items() if a not in ("rows", "vault_ids")}, **now}}
        before = self._files_before(target)
        unknown: dict[str, Optional[bytes]] = {}  # what a step takes away that does not know what it wrote
        if before and not rev.get("wrote"):
            unknown = {rel: now for rel, data in before.items() if (now := second_try._on_disk(self, rel)) != data}
        marks = rev.get("wrote") or {rel: second_try._mark(unknown.get(rel, data)) for rel, data in before.items()}
        back = self._way_back(target, before) if getattr(self._doing, "by", "") else None  # an agent does it, so the person can undo that too
        try:
            self._undo_step(target, before, marks)
        except RevisionConflictError as e:  # in this very moment
            return self._undo_left_out([target], [e.path], bool(event_id))
        except NotKept as e:
            return {"ok": False, "code": "NO_ROOM", "error": f"{agent_runs._some(e.files)} could not be kept first, because {e.why}. So Undo changed nothing."}
        except NotRestored as e:
            return {"ok": False, "code": "NOT_POSSIBLE", "error": str(e)}
        except OSError as e:
            return {"ok": False, "code": "NOT_POSSIBLE", "error": f"A file could not be written ({e.strerror}). Nothing was taken back."}
        except NotImplementedError:
            return {"ok": False, "error": f"Undo not supported for event kind '{kind}'"}
        with self.graph.many_files():
            for rel in [rel for rel, data in before.items() if data is None and kind != "file_split"]:
                with contextlib.suppress(OSError, AccessDeniedByGuardrail):
                    self._index_file(rel, "")  # a file that is gone links to nothing

        with self._lock:
            self.agent_runs.step_taken_back(target)
            next(e for e in self.undo_stack if e["id"] == target["id"])["reverted"] = True
            for e in self.undo_stack:
                if e["id"] == rev.get("undid"):  # the Undo of an agent is taken back: the step stands again
                    e["reverted"] = False
            if back is not None:
                self._push_undo(back[0], f"Undo of: {target['label']}", {**back[1], "undid": target["id"]})
            elif unknown:
                self._push_undo("multi_file_commit", f"What stood in {second_try._names(unknown)} before Undo", {
                    "files": [{"path": rel, "previous_bytes": now} for rel, now in unknown.items()],
                    "wrote": {rel: second_try._mark(before[rel]) for rel in unknown},
                })
        self.record.undone(target, before)
        self.emit("state_sync", {"reason": f"undo:{kind}", "event_id": target["id"]})
        more = ". The next Undo brings back what stood there" if unknown else f". Not loaded: {', '.join(map(shown_name, missed))}" if missed else ""
        if target.get("left"):
            more += f". Not taken back: {agent_runs._some(target['left'])}"
        return {"ok": True, "undone_id": target["id"], "label": target["label"] + more}

    def _way_back(self, target: Mapping[str, Any], before: Mapping[str, Optional[bytes]]) -> Optional[tuple[str, dict[str, Any]]]:
        """The step by which what stands before an Undo comes back. None: this kind only brings something back itself, or has no such step."""
        if target["kind"] in ("file_write", "multi_file_commit"):
            now = {rel: second_try._on_disk(self, rel) for rel in before}
            return "multi_file_commit", {"files": [{"path": rel, "previous_bytes": data} for rel, data in now.items()],
                                         "wrote": {rel: second_try._mark(data) for rel, data in before.items()}, "rights": self.agent_runs._rights(before)}
        if target["kind"] in ("kv_mount", "kv_evict", "kv_reorder", "headroom_promote"):
            return "kv_mount", self._bricks_snapshot()
        return None

    def _undo_step(self, target: Mapping[str, Any], before: Mapping[str, Optional[bytes]], marks: Mapping[str, str]) -> None:
        """Take this step back. `before`: its files as they were, `marks`: what must stand there now (see `_put_files`)."""
        rev, kind = target["revert"], target["kind"]

        def keep(was: Mapping[str, Optional[bytes]], put: Mapping[str, Optional[bytes]]) -> None:
            self.agent_runs.stays_hidden(put, rev.get("moved") or {})
            self.shelf.keep(target["id"], f"Undo of “{target['label']}”", was, put, rev.get("moved") or {}, rev.get("rights") or {})

        if kind == "file_write":
            self._put_files(before, marks=marks, keep=keep)
            self.agent_runs._set_rights(rev.get("rights") or {})
            for rel, data in before.items():
                if data is not None:
                    text = line_ends.text_of(data)
                    self.index_file(rel, text)
                    self._refresh_mounted_file_brick(rel, text, promote_hot=True)
            with self._lock:
                self.bus_revision += 1
            self._try_sync_kv_nonfatal()
        elif kind in ("kv_mount", "kv_evict", "kv_excise", "kv_reorder", "lens_switch", "snapshot_restore", "headroom_promote"):
            with self._lock:
                prev_ids = {b["id"] for b in self.active_bricks}
                self.active_bricks = copy.deepcopy(rev["active_bricks"])
                self.vault_bricks = copy.deepcopy(rev["vault_bricks"])
                if "active_lens_id" in rev:
                    self.active_lens_id = rev["active_lens_id"]
                if "headroom_staged" in rev:
                    self.headroom_staged = copy.deepcopy(rev["headroom_staged"])
                restored_ids = {b["id"] for b in self.active_bricks}
                orphan_ids = sorted(prev_ids - restored_ids)
                if bf.MAP_ID in orphan_ids:
                    self._park_map()
                    orphan_ids.remove(bf.MAP_ID)
                    self._active_helios_ids.pop(bf.MAP_ID, None)
                for oid in orphan_ids:
                    self._active_helios_ids.pop(oid, None)
                    self.brick_page_map.pop(oid, None)
                self._ensure_t0_anchor_if_needed()
                self._update_active_lens_membership()
                self.bus_revision += 1
            for oid in orphan_ids:
                try:
                    self.adapter.evict_brick(oid)
                except Exception:
                    pass
            self._save_persisted_vault()
            self._try_sync_kv_nonfatal()
            try:
                self.refresh_catalog(include_engine_bricks=False)
            except Exception:
                pass
        elif kind == "kv_room":
            self._stay.update(rev["ids"])
            self._load_again(rev["ids"])
        elif kind == "graph_reorder":
            self.graph.restore_contains_edges(
                rev["parent_id"],
                rev.get("previous_edges") or [],
                rel=str(rev.get("rel") or "contains"),
            )
        elif kind in ("pinned_library_add", "pinned_library_delete"):
            with self._lock:
                self.pinned_libraries = copy.deepcopy(rev.get("pinned_libraries") or [])
            self._save_persisted_pinned_libraries()
        elif kind == "multi_file_commit":
            self._put_files(before, marks=marks, keep=keep)
            self.agent_runs._set_rights(rev.get("rights") or {})
            self._show_files(before)
        elif kind == "file_split":
            p1_rel = str(rev["part1_path"])
            p1_prev = line_ends.text_of(rev["part1_previous_bytes"])
            p2_rel = str(rev["part2_path"])
            p2_eid = str(rev.get("part2_entity_id") or "")
            res1, rel1, _ = self.guardrails.check_file_access(p1_rel, op="write", actor="human")
            res2, rel2, _ = self.guardrails.check_file_access(p2_rel, op="write", actor="human")

            # Every cut of the two halves goes along, also one that was made after the split.
            name1, name2 = self._cut_path(rel1), self._cut_path(rel2)
            cuts_before: dict[str, list[dict[str, Any]]] = {}
            if self._cuts.touches(name1) or self._cuts.touches(name2):
                now1, now2 = (cuts.on_disk(p) if p.is_file() else "" for p in (res1, res2))
                at, begin, to = rev["pieces"]
                cuts_before = self._cuts.rehome({name1: p1_prev, name2: ""}, [
                    (name1, now1, {name1: (0, at, 0) if _content_hash(now1) == rev["part1_hash"] else (0, 0, 0)}, {}),
                    (name2, now2, {name1: (to, to + len(p1_prev) - begin, begin) if _content_hash(now2) == rev["part2_hash"] else (0, 0, 0)}, {}),
                ])

            # Part 1 gets its exact bytes, part 2 goes
            try:
                self._put_files(before, marks=marks, keep=keep)
            except (OSError, RevisionConflictError):
                if cuts_before:
                    self._cuts.put_rows(cuts_before)
                raise

            # Remove Part 2 from graph & KV bricks
            if p2_eid:
                self.graph.remove_entity(p2_eid)
            evict_ids: list[str] = []
            with self._lock:
                kept_active: list[dict[str, Any]] = []
                for b in self.active_bricks:
                    if b.get("file") == rel2 or (p2_eid and b.get("id") == p2_eid):
                        evict_ids.append(b["id"])
                        self._active_helios_ids.pop(b["id"], None)
                        self.brick_page_map.pop(b["id"], None)
                        continue
                    kept_active.append(b)
                self.active_bricks = kept_active
                for vid in list(self.vault_bricks.keys()):
                    vb = self.vault_bricks[vid]
                    if vb.get("file") == rel2 or (p2_eid and vid == p2_eid):
                        self.vault_bricks.pop(vid, None)
                self._file_revisions.pop(rel2, None)

            # Re-index Part 1 and refresh mounted brick if active
            ent1 = self.index_file(rel1, p1_prev)
            brick1 = self._refresh_mounted_file_brick(rel1, p1_prev, promote_hot=False, entity_id=ent1["id"])
            if brick1:
                evict_ids.append(brick1["id"])

            # Restore exact prior contains(order) edges for every parent
            for p_item in rev.get("previous_parent_edges") or []:
                self.graph.restore_contains_edges(
                    str(p_item["parent_id"]),
                    p_item.get("previous_edges") or [],
                    rel=str(p_item.get("rel") or "contains"),
                )

            with self._lock:
                for bid in evict_ids:
                    self._pending_patch_ids.add(bid)
                self._update_active_lens_membership()
                self.bus_revision += 1
            for bid in evict_ids:
                try:
                    self.adapter.evict_brick(bid)
                except Exception:
                    pass
            self._save_persisted_vault()
            self._try_sync_kv_nonfatal()
        elif kind == "comment_update":
            sidecar_path = Path(str(rev["sidecar_path"]))
            prev_payload, cid = rev["previous_payload"], rev["comment_id"]
            with self._comments_lock:  # only this note goes back: others may have come later
                was, items = prev_payload["comments"], self._read_sidecar_comments_unlocked(sidecar_path)
                at = next(i for i, c in enumerate(was) if str(c.get("id")) == cid)
                here = next((c for c in items if str(c.get("id")) == cid), None)
                if here is None:
                    items.insert(at, was[at])
                else:
                    here["resolved"] = was[at].get("resolved", False)
                self._write_sidecar_comments_unlocked(sidecar_path, str(prev_payload.get("path") or was[at].get("path") or ""), items)
        elif kind == "swarm_promote":
            with self._lock:
                self.active_bricks = copy.deepcopy(rev["active_bricks"])
                self.vault_bricks = copy.deepcopy(rev["vault_bricks"])
                if "active_lens_id" in rev:
                    self.active_lens_id = rev["active_lens_id"]
                if rev.get("forked_thread_id"):
                    self.threads.pop(rev["forked_thread_id"], None)
                elif rev.get("thread_id") and rev.get("turn_id"):
                    thr = self.threads.get(rev["thread_id"])
                    if thr is not None:
                        thr["turns"] = [t for t in thr["turns"] if t.get("id") != rev["turn_id"]]
                if "previous_thread_id" in rev and rev["previous_thread_id"] in self.threads:
                    self.active_thread_id = rev["previous_thread_id"]
                if self.last_swarm_run and self.last_swarm_run.get("run_id") == rev.get("run_id"):
                    self.last_swarm_run["promoted_lane_id"] = rev.get("previous_promoted_lane_id")
                self._update_active_lens_membership()
                self.bus_revision += 1
            self._save_persisted_vault()
            self._try_sync_kv_nonfatal()
        elif kind == "thread_rewind":
            tid = str(rev.get("thread_id") or "")
            with self._lock:
                if tid in self.threads and isinstance(rev.get("previous_turns"), list):
                    self.threads[tid]["turns"] = copy.deepcopy(rev["previous_turns"])
                    self.threads[tid]["updated_at"] = round(time.time(), 3)
                if isinstance(rev.get("active_bricks"), list):
                    self.active_bricks = copy.deepcopy(rev["active_bricks"])
                if isinstance(rev.get("vault_bricks"), dict):
                    self.vault_bricks = copy.deepcopy(rev["vault_bricks"])
                if rev.get("active_lens_id"):
                    self.active_lens_id = rev["active_lens_id"]
                self._update_active_lens_membership()
                self.bus_revision += 1
            if isinstance(rev.get("w0_snapshot"), dict):
                self.working_memory.restore_snapshot(rev["w0_snapshot"])
            if isinstance(rev.get("time_machine_backup"), dict):
                self.time_machine.restore_thread_frames(rev["time_machine_backup"])
            self._persist_thread_context(tid)
            self._persist_thread_context(tid)
            self._try_sync_kv_nonfatal()
        elif kind == "thread_delete":
            self._bring_back_thread(rev)
        elif kind == "thread_rename":
            if rev["thread_id"] in self.threads:
                self.rename_thread(rev["thread_id"], rev["title"])
        elif kind == "thread_open":
            if rev["thread_id"] in self.threads:
                self.select_as_one_step(rev["thread_id"])
        elif kind == "kv_pin":
            self.pin_brick(rev["brick_id"], pinned=rev["pinned"])
        else:
            raise NotImplementedError(kind)

    # ------------------------------------------------------------------
    # Single Filter Choke Point (`CallerView`, Ordered-Prefix Horizon, Fail-Closed)
    # ------------------------------------------------------------------

    def resolve_view(
        self,
        view: Optional[CallerView] = None,
        actor: str = "agent",
        horizon_rank: Optional[int] = None,
        strip_summaries: Optional[bool] = None,
    ) -> CallerView:
        """Normalize a `CallerView`, enforcing Layer 1 Guardrails policy horizon (tighten-only)."""
        if view is None:
            princ = "human" if actor == "human" else "agent"
            base = CallerView(
                principal=princ,
                view_id=princ,
                horizon_rank=int(horizon_rank) if horizon_rank is not None else None,
                extra_deny_tags=(),
                strip_summaries=bool(strip_summaries) if strip_summaries is not None else False,
            )
        else:
            princ = "human" if view.principal == "human" else "agent"
            eff_h = view.horizon_rank
            if horizon_rank is not None:
                h_req = int(horizon_rank)
                eff_h = min(eff_h, h_req) if eff_h is not None else h_req
            base = CallerView(
                principal=princ,
                view_id=view.view_id or princ,
                horizon_rank=eff_h,
                extra_deny_tags=tuple(view.extra_deny_tags),
                strip_summaries=bool(strip_summaries) if strip_summaries is not None else bool(view.strip_summaries),
            )

        # Tighten-only policy horizon for agent callers (Guardrails-only authority!)
        eff_horizon = base.horizon_rank
        pol_h = self.guardrails.get_policy_horizon_rank()
        if base.principal == "agent" and pol_h is not None:
            eff_horizon = min(eff_horizon, pol_h) if eff_horizon is not None else pol_h

        merged_tags = tuple(dict.fromkeys([
            *(str(t) for t in base.extra_deny_tags if str(t)),
            *(t for t in self._lens_deny_tags() if t),
        ]))
        return CallerView(
            principal=base.principal,
            view_id=base.view_id,
            horizon_rank=eff_horizon,
            extra_deny_tags=merged_tags,
            strip_summaries=base.strip_summaries,
        )

    def _lens_deny_tags(self) -> list[str]:
        """What the active lens hides, as it is now. Asked for every file, so without a copy of the whole lens."""
        with self.graph._lock:
            lens = self.graph.lenses.get(self.active_lens_id)
            return [str(t) for t in lens.extra_deny_tags] if lens else []

    # ------------------------------------------------------------------
    # File text for a model. Everything that puts a file of the workspace in front of a model asks here, so that a rule
    # about what a model may read has one place. tests/test_text_for_model.py lists every other place that reads files.
    # ------------------------------------------------------------------

    def text_for_model(self, rel_path: str, *, actor: str = "agent", max_bytes: Optional[int] = None) -> tuple[str, str, str, bool]:
        """Text, path, mode and whether it was clipped, as `guardrails.safe_read_text`, after `as_model_reads`."""
        path = self._cut_path(rel_path)
        if max_bytes is None or not self._cuts.touches(path):
            text, rel_posix, mode, clipped = self.guardrails.safe_read_text(rel_path, actor=actor, max_bytes=max_bytes)
            return self.as_model_reads(rel_posix, text), rel_posix, mode, clipped
        # A cut counts in the whole file. So read all of it, cut, and clip last.
        text, rel_posix, mode, _ = self.guardrails.safe_read_text(rel_path, actor=actor, max_bytes=None)
        raw = self.as_model_reads(rel_posix, text).encode("utf-8", errors="replace")
        return raw[:max_bytes].decode("utf-8", errors="replace"), rel_posix, mode, len(raw) > max_bytes

    def as_model_reads(self, rel_posix: str, text: str) -> str:
        """The text of this file as a model may read it: without what the person cut out. `text` is the whole file.

        Raises CutUnclear when a cut in it does not fit any more. Then the file is not loaded and the person is asked.
        """
        return self._after_cuts(self._cut_path(rel_posix), text).text

    def index_file(self, rel_posix: str, content: str) -> dict[str, Any]:
        """The file in the graph, with its headings, names and imports as far as a model may read them."""
        with contextlib.suppress(OSError):
            self._follow_renamed({rel_posix: os.stat(self.workspace_root / rel_posix)}, {rel_posix: content} if content else {}, alone=True)
        return self._index_file(rel_posix, content)

    def _know_again(self, files: Iterable[str]) -> None:
        """An answer or the result of a tool rests on these. The graph finds them again when another program gives them other names,
        so that they count as hidden when the person hides them under those."""
        new = [rel for rel in files if not self.graph.has_file(rel)]
        with self.graph.many_files() if new else contextlib.nullcontext():
            for rel in new:
                with contextlib.suppress(OSError, AccessDeniedByGuardrail):
                    self._index_file(rel, self.guardrails.safe_read_text(rel, actor="human", max_bytes=None)[0])

    def _index_file(self, rel_posix: str, content: str) -> dict[str, Any]:
        name = self._cut_path(rel_posix)
        if not self._cuts.touches(name):
            return self.graph.ensure_file_entity(rel_posix, content=content)
        whole = self._whole_text(name)
        try:
            shown = self._after_cuts(name, whole).text
        except cuts.CutUnclear:
            shown = ""
        return self.graph.ensure_file_entity(rel_posix, content=whole, shown=shown)

    # What agents may change in a file with a cut: passages away from it. They see the file with a gap. Writing that back
    # would delete the person's text on disk.
    CUT_WAITS = cuts.WAITS
    CUT_NEAR = cuts.NEAR
    CUT_WHOLE = cuts.WHOLE.format("edit_file")

    def cut_ids(self) -> list[str]:
        return list(self._cuts.ids())

    def has_cut(self, rel_posix: str) -> bool:
        return self._cuts.touches(self._cut_path(rel_posix))

    def place_after_cuts(self, rel_posix: str, start: int, end: int) -> tuple[int, int]:
        """Where a stretch of the whole file lies in what a model may read of it. Both the same: all of it is cut out."""
        after = self._look_once(self._cut_path(rel_posix), {})[1]
        if any(a <= start and end <= b for a, b in after.gaps):
            return 0, 0
        first = len(after.of_file(0, start)) if start else 0
        return first, max(first, len(after.of_file(0, end)))

    def _no_agent_writes_over_a_cut(self, rel_posix: str, resolved: Path, principal: str) -> None:
        if principal == "agent" and resolved.exists() and self.has_cut(rel_posix):
            raise AccessDeniedByGuardrail(rel_posix, self.CUT_WHOLE, actor=principal, mode="ro")

    def edit_beside_cuts(self, rel_posix: str, old_text: str, new_text: str) -> dict[str, Any]:
        """Replace a passage of a file with a cut for an agent, who sees the file with a gap (`cuts.edit_beside`). Nothing is
        written here. `updated` is the whole new file, and `expected_hash` that of the old one."""
        name = self._cut_path(rel_posix)
        whole = self._whole_text(name)
        try:
            after = self._after_cuts(name, whole)
        except cuts.CutUnclear:
            return {"error": self.CUT_WAITS}
        done = cuts.edit_beside(after, whole, old_text, new_text, lambda text: self._cuts.apply(name, text))
        return {**done, "expected_hash": _content_hash(whole)} if "updated" in done else done

    def texts_so_far(self) -> tuple[int, int]:
        """Take this before the first file is read for a request. It changes when a file is forgotten or something is cut."""
        return self._fronts.forgotten, self._cuts.look()

    # ------------------------------------------------------------------
    # Cuts: text that the person took out of a file (the list and the rule are in cuts.py)
    # ------------------------------------------------------------------

    def _cut_path(self, rel_path: str) -> str:
        """The one name under which cuts of a file are kept, whatever way it is written."""
        try:
            path = self.guardrails.canonicalize_path(str(rel_path))[1]
        except AccessDeniedByGuardrail:
            path = str(rel_path)
        return cuts.one_name(path)

    def _after_cuts(self, name: str, text: str) -> cuts.AfterCuts:
        try:
            after = self._cuts.apply(name, text)
        except cuts.CutUnclear as e:
            self.cut_waiting[name] = {"reason": e.reason, "found": e.found, "seen_hash": _content_hash(text)}
            raise
        self.cut_waiting.pop(name, None)
        if after.followed:
            self.cut_followed[name] = after.followed
        else:
            self.cut_followed.pop(name, None)
        return after

    def cuts_for_the_page(self) -> dict[str, Any]:
        """For the person: cuts that followed an edit, one line and one button each, and files that wait for an answer."""
        with self._lock:
            loaded = {n for b in self.active_bricks for n in self._cut_names(b)}
            followed = []
            for name, some in self.cut_followed.items():
                some = tuple(f for f in some if f["lines"] and f["id"] in self._cuts.ids())
                if name in loaded and some:
                    n, extra = sum(f["changed"] for f in some), sum(f["extra"] for f in some)
                    text = f"The cut in {name} still holds. {n} changed line{' is' if n == 1 else 's are'} in it."
                    if extra > cuts.MANY_LINES:
                        text += f" It hides {extra} lines more than you cut, because so much was changed there."
                    followed.append({"file": name, "ids": [f["id"] for f in some], "text": text})
            told, kept = {f["file"] for f in followed}, []
            for name in sorted((loaded & self._cuts.paths()) - told - set(self.cut_waiting)):
                ids = [c["id"] for c in self._cuts.of(name)]
                n = "1 passage is" if len(ids) == 1 else f"{len(ids)} passages are"
                kept.append({"file": name, "ids": ids, "text": f"{n} cut out of {name}."})
            return {"followed": followed, "kept": kept, "waiting": [
                self.cut_question(n) for n in sorted(self.cut_waiting) if n.startswith("note:") or (self.workspace_root / n).exists()]}

    def _cut_names(self, brick: Mapping[str, Any]) -> list[str]:
        """The files a brick is made of, or the note it is. Empty: nothing in it can be cut for good."""
        if self._is_auto_anchor(brick) or brick.get("tier") == "W0" or brick.get("ttl_turns") is not None or brick.get("kind") == "tool_output":
            return []
        if brick.get("kind") == "crate":
            return [self._cut_path(m) for m in brick.get("members") or []]
        file = brick.get("file") or brick.get("source_file")
        if file:
            return [self._cut_path(str(file))]
        ent = self.graph.get_entity(str(brick.get("entity_id") or brick.get("id")))
        return [f"note:{ent['id']}"] if ent and ent.get("content") and ent.get("ttl_turns") is None and ent.get("kind") != "tool_output" else []

    def _whole_text(self, name: str) -> str:
        """The file on disk, or the note in the graph, without any cut applied. For the person and for cutting only."""
        if name.startswith("note:"):
            return str((self.graph.get_entity(name[len("note:") :]) or {}).get("content") or "")
        return self.guardrails.safe_read_text(name, actor="human", max_bytes=None)[0]

    def _look_once(self, name: str, seen: dict[str, tuple[str, cuts.AfterCuts]]) -> tuple[str, cuts.AfterCuts]:
        """The whole file and what is left of it. `seen` keeps both, so that places are counted in one and the same text:
        between two looks another window can cut something, or a program can write the file."""
        if name not in seen:
            whole = self._whole_text(name)
            seen[name] = whole, self._after_cuts(name, whole)
        return seen[name]

    def _made_anew(self, brick: Mapping[str, Any], seen_files: Optional[dict[str, tuple[str, cuts.AfterCuts]]] = None) -> dict[str, Any]:
        """The text of a brick made from the files on disk, after cuts. Never from the text it has.

        Raises CutUnclear when a cut does not fit, or when it cannot be said which part of the file the brick was.
        """
        names, files = self._cut_names(brick), {} if seen_files is None else seen_files
        if brick.get("kind") == "crate":
            parts, gaps = {}, []
            for member, name in zip(brick.get("members") or [], names):
                after = self._look_once(name, files)[1]
                parts[member] = after.text
                gaps += after.gaps
            body = "\n".join(f"### FILE: {shown_name(m)}\n{t.rstrip()}\n" for m, t in parts.items()) + "\n"
            return {"content": body, "member_contents": parts, "member_hashes": {m: _content_hash(t) for m, t in parts.items()}, "gaps": gaps}
        name, (whole, after) = names[0], self._look_once(names[0], files)
        if brick.get("kind") != "subdoc" and not brick.get("sliced"):
            return {"content": after.text, "gaps": list(after.gaps)}
        meta = brick if brick.get("file_range") or brick.get("asked") else (self.graph.get_entity(str(brick.get("id"))) or {}).get("meta") or brick
        seen = _content_hash(whole)
        as_loaded = bool(meta.get("file_range")) and meta.get("file_hash") == seen
        if brick.get("sliced"):
            if not as_loaded:
                raise cuts.CutUnclear(name, "this part of the file was put together by other means, and the file has changed since; load it again")
            a, b = meta["file_range"]
            return {"content": after.of_file(a, b), "gaps": [g for g in after.gaps if g[0] < b and g[1] > a]}
        rel, asked, label = str(brick.get("file")), self._asked_part(meta), str(meta.get("slice_label") or brick.get("slice_label"))
        if as_loaded:
            a, b = meta["file_range"]
            body = after.of_file(a, b)
        else:  # the file has changed since: take what was asked for out of what may be read now
            try:
                body, label, _, chars = self._slice_of(rel, after.text, **asked, by_place=bool(after.gaps))
            except (KeyError, ValueError) as e:
                raise cuts.CutUnclear(name, "a part of this file that was loaded is not there any more; load it again") from e
            a, b = after.in_file(*chars) if chars else (0, 0)
        named: dict[str, Any] = {}
        if after.gaps and asked["slice_key"] is not None:
            # The word that was asked for may be what was cut out. So the part gets a name that only says its place.
            if a == b:
                raise cuts.CutPartRefused(rel, "something was cut out of this file, so single parts of its JSON cannot be loaded")
            c0 = len(after.of_file(0, a)) if a else 0
            c1 = c0 + len(body)
            label = f"chars:{c0}..{c1}"
            part_id = slugify_id("subdoc", f"{rel}_{label}")
            named = {"id": part_id, "entity_id": part_id, "slice_key": label, "asked": {"slice_key": None, "start_char": c0, "end_char": c1}}
        return {
            "content": f"### BRICK: {shown_name(rel)} [{shown_name(label)}]\n{body}\n", "gaps": [g for g in after.gaps if g[0] < b and g[1] > a],
            "slice_label": label, "title": f"{Path(rel).name} [{label}]",
            **({"file_range": [a, b], "file_hash": seen} if a < b else {}), **named,
        }

    def _put_anew(self, brick: dict[str, Any], new: dict[str, Any]) -> None:
        """Give a brick the text that `_made_anew` made. A part can get another number with it."""
        more = {k: v for k, v in new.items() if k not in ("content", "gaps")}
        self._new_text(
            brick, new["content"], excised_ranges=[{"start": x, "end": y, "chars": y - x} for x, y in new["gaps"]], cut_here_only=False,
            **({"rev": int(brick.get("rev") or 1)} if new["content"] == brick.get("content") else {}), **more,
        )
        if brick.get("entity_id") and brick.get("kind") == "subdoc" and self.graph.get_entity(str(brick["entity_id"])) is None:
            rel = str(brick.get("file"))
            meta = {k: brick[k] for k in ("slice_key", "slice_label", "asked", "file_range", "file_hash") if k in brick}
            self.graph.upsert_entity({
                "id": brick["entity_id"], "kind": "subdoc", "title": brick["title"], "uri": f"file://{rel}", "pinned": False,
                "tags": list(brick.get("tags") or ["subdoc"]), "meta": {"path": rel, "source_file": rel, **meta}, "content": new["content"],
            })

    def _vault_anew(self, brick_id: str) -> bool:
        """Make a taken-out brick anew from the files on disk. If that cannot be done it leaves. Whether it is still there."""
        b = self.vault_bricks.pop(brick_id)
        self._parked.pop(brick_id, None)
        try:
            self._put_anew(b, self._made_anew(b))
        except Exception:
            return False
        b["residency"] = "TEXT_ONLY"
        b.pop("helios_brick_id", None)
        self.vault_bricks[str(b["id"])] = b
        return True

    def _hold_cuts(self) -> list[str]:
        """Hold every loaded brick to the list of cuts, whatever brought it here. Returns the files that had to leave.

        A brick of a file with a cut is made anew from the file on disk unless its text is the one that was made last.
        """
        left: list[str] = []
        self._hold_notes()
        with self._lock:
            version, known = self._cuts.look(), self._cuts_seen
            if version != known[0]:
                now = self._cuts.ids()
                self._cuts_seen = version, set(now)
                if new := {path for i, path in now.items() if i not in known[1]}:  # another Studio on this folder has cut
                    self._clear_after_cut(new)
            paths, damaged = self._cuts.paths(), self._cuts.damage is not None
            for b in list(self.active_bricks) if paths or damaged or any(b.get("excised_ranges") for b in self.active_bricks) else ():
                bid, text = str(b.get("id")), str(b.get("content") or "")
                if self._cuts_held.get(bid) == (version, hash(text), len(text)):
                    continue
                names = self._cut_names(b)
                if not names or not (damaged or paths & set(names) or b.get("excised_ranges")):
                    self._cuts_held[bid] = (version, hash(text), len(text))
                    continue
                try:
                    new = self._made_anew(b)
                    if b.get("cut_here_only") and not new["gaps"]:  # it is on no list; the brick stays as long as nothing else changed
                        if not self._same_but_for_cuts(text, new["content"]):
                            raise cuts.CutUnclear(names[0], "something was cut out of what was loaded, and the file has changed since; load it again")
                        self._cuts_held[bid] = (version, hash(text), len(text))
                        continue
                except Exception as e:  # also a file that is gone or cannot be read: its old text does not stay either
                    name = getattr(e, "path", None) or names[0]
                    self.cut_waiting.setdefault(name, {
                        "reason": getattr(e, "reason", None) or f"its cuts could not be checked ({type(e).__name__})", "found": [], "seen_hash": None,
                    })
                    self.active_bricks = [x for x in self.active_bricks if x is not b]
                    for held in (self._active_helios_ids, self.brick_page_map, self._cuts_held, self._active_brick_keys):
                        held.pop(bid, None)
                    self.vault_bricks.pop(bid, None)
                    self.bus_revision += 1
                    left.append(name)
                    continue
                self._put_anew(b, new)
                if b["id"] != bid:  # it has another number now; the old one leaves with the next sync
                    for held in (self.brick_page_map, self._cuts_held, self._active_brick_keys):
                        held.pop(bid, None)
                    self._pending_patch_ids.discard(bid)
                    bid = str(b["id"])
                    self.active_bricks = [x for x in self.active_bricks if x is b or x["id"] != bid]
                if b["content"] != text:
                    self._pending_patch_ids.add(bid)
                    self.bus_revision += 1
                self._cuts_held[bid] = (version, hash(b["content"]), len(b["content"]))
            self._hold_vault()
        for name in left:
            self.emit("cut_unclear", {"file": name, "reason": self.cut_waiting[name]["reason"]})
        return left

    def _hold_vault(self) -> None:
        """Hold the taken-out bricks to the list of cuts. An undo can bring back one with the text from before the cut."""
        with self._lock:
            version, paths = self._cuts.look(), self._cuts.paths()
            for i, b in list(self.vault_bricks.items()) if paths else ():
                text = str(b.get("content") or "")
                if self._cuts_held.get(f"out:{i}") == (version, hash(text), len(text)):
                    continue
                if paths & set(self._cut_names(b)) and not b.get("cut_and_changed"):
                    if not self._vault_anew(i):
                        continue
                    i, text = str(b["id"]), str(b["content"])
                self._cuts_held[f"out:{i}"] = (version, hash(text), len(text))

    def _held_copies(self, bricks: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Copies of bricks that are not on the bus, held to the list of cuts. One that waits is left out."""
        out = []
        for b in copy.deepcopy(list(bricks)):
            if any(self._cuts.touches(n) for n in self._cut_names(b)):
                try:
                    b["content"] = self._made_anew(b)["content"]
                except Exception:
                    continue
            out.append(b)
        return out

    def _clear_after_cut(self, names: set[str], gone_names: Iterable[str] = ()) -> None:
        """What Studio keeps of these files elsewhere goes: fronts, second versions, taken-out bricks, parts in the graph.

        `gone_names` are names of functions and classes that were cut out. A map that shows one of them is made again.
        """
        with self._lock:
            mine = [b for b in (*self.active_bricks, *self.vault_bricks.values()) if names & set(self._cut_names(b))]
            ids = {str(b["id"]) for b in mine}
            files = {str(f) for b in mine for f in (b.get("file"), b.get("source_file"), *(b.get("members") or [])) if f}
            files |= {str(p["file"]) for recs in (self._fronts.recs, *self._fronts.threads.values()) for rec in recs.values()
                      for p in rec["files"] if p.get("file") and self._cut_path(str(p["file"])) in names}
            hit = set(self._fronts.forget("", sorted(names | files)))
            for i in ids:
                hit |= set(self._fronts.forget(i))
            old_map = next((str(b.get("content") or "") for b in self.active_bricks if b.get("id") == bf.MAP_ID), "")
            if set(gone_names) & set(re.findall(r"\w+", "\n".join([old_map, *self._immutable_t0_by_view.values()]))):
                self._immutable_t0_by_view.clear()
                self.active_bricks = [b for b in self.active_bricks if b.get("id") != bf.MAP_ID]
                hit |= set(self._fronts.forget(bf.MAP_ID)) | {bf.MAP_ID}
            for i in (ids | hit):
                self._parked.pop(i, None)
                self._cuts_held.pop(i, None)
            for i in ids & set(self.vault_bricks):
                self._vault_anew(i)
            with self.graph._lock:
                for ent in list(self.graph.entities.values()):
                    if ent.kind != "subdoc" or self._cut_path(ent.uri[len("file://") :]) not in names:
                        continue
                    ent.content = ""
                    if self._asked_part(ent.meta)["slice_key"] is not None:  # its name has the word that was asked for
                        self.graph.entities.pop(ent.id, None)
                        self.graph.edges = [e for e in self.graph.edges if ent.id not in (e.from_id, e.to_id)]
                if self.graph.auto_persist:
                    self.graph.save_graph()
            for name in names:
                if not name.startswith("note:"):
                    self.mem_search.forget_text(name)
                    try:
                        self.index_file(name, "")
                    except (AccessDeniedByGuardrail, FileNotFoundError):
                        pass
            self._last_sync_fast_key = None
            self._last_sync_fast_res = None  # holds the beginning of every page
            self.bus_revision += 1
        for name in names:
            self.record.cut(name)
        there = {i for i in ids | hit if self._drop_on_server(i)}
        if isinstance(self.adapter, HeliosAdapter):  # those in use now leave with the next sync; `_left_after_cut` looks again
            with self.adapter._cache_lock:
                there = {h for h, key in self.adapter._id_to_key.items() if key[0] in ids | hit}
        with self._lock:
            for n in names:
                self._forgotten_titles[f"cut:{n}"] = f"The old text of {n}"
                self._not_forgotten.update(dict.fromkeys(there, f"cut:{n}"))

    def _left_after_cut(self, name: str) -> str:
        self._finish_forgetting()
        with self._lock:
            if f"cut:{name}" not in self._not_forgotten.values():
                return ""
            self._told_not_forgotten.add(f"cut:{name}")
        self.forget_left.write()
        return " The model server still holds the text from before the cut, because a request uses it or the server does not answer. Studio tries again with every question."

    def cut_question(self, name: str) -> dict[str, Any]:
        """What the person is asked about a file that waits. Every cut in `found` is answered on its own, by its number."""
        w, damage = self.cut_waiting.get(name) or {}, self._cuts.damage
        whole = "The model will be able to read what you had cut out."
        choices = {
            "cut_here": "Mark the place in the file as it is now. The new cut replaces this one.",
            "load_anyway": f"Load this text of the file without this cut. {whole}",
            "not_needed": "This cut is no longer needed and leaves the list. The model will be able to read its text.",
        }
        return {
            "file": name, "reason": w.get("reason"), "found": w.get("found") or [], "seen_hash": w.get("seen_hash"), "damage": damage,
            "choices": {"load_anyway": f"Load this text of the file whole. {whole}"} if damage else choices if w.get("found") else {},
        }

    def list_cuts(self) -> dict[str, Any]:
        """All cuts without their text, the files that wait for the person, and what is wrong with the list, if anything."""
        return {
            "ok": True, "cuts": [c for p in sorted(self._cuts.paths()) for c in self._cuts.of(p)],
            "waiting": [self.cut_question(n) for n in sorted(self.cut_waiting)], "damage": self._cuts.damage, "notice": CUT_NOTICE, "more": CUT_MORE,
            **({"start_afresh": "All earlier cuts end. The model will be able to read their text."} if self._cuts.damage else {}),
        }

    _ONLY_THE_PERSON = {"ok": False, "error": "Only the person can decide about cuts", "code": "HUMAN_PRINCIPAL_REQUIRED"}

    def _loaded_with(self, names: Iterable[str]) -> list[dict[str, Any]]:
        wanted = set(names)
        return [b for b in self.active_bricks if wanted & set(self._cut_names(b))]

    def put_cut_back(self, cut_ids: Sequence[str], actor: str = "human") -> dict[str, Any]:
        """Take cuts back. What is loaded is read again now, everything else when it is loaded the next time."""
        if actor != "human":
            return dict(self._ONLY_THE_PERSON)
        known = self._cuts.ids()
        wanted = [str(i) for i in cut_ids if str(i) in known]
        if not wanted:
            return {"ok": False, "error": "There is no such cut", "code": "NO_SUCH_CUT"}
        files = self._cuts.drop(wanted)
        now = sorted({n for b in self._loaded_with(files) for n in self._cut_names(b)} & set(files))
        with self._lock:
            for name in files:
                self.cut_waiting.pop(name, None)
            for b in self._loaded_with(files):
                b["excised_ranges"] = b.get("excised_ranges") or [{"start": 0, "end": 0, "chars": 0}]  # so that it is made anew
                self._cuts_held.pop(str(b["id"]), None)
            for i in [i for i, b in self.vault_bricks.items() if set(files) & set(self._cut_names(b))]:
                self._vault_anew(i)
        self._try_sync_kv_nonfatal()
        return {"ok": True, "taken_back": len(wanted), "read_again_now": now, "read_again_when_loaded": sorted(set(files) - set(now))}

    def decide_cut(
        self, path: str, seen_hash: str, choice: str, start: Optional[int] = None, end: Optional[int] = None, actor: str = "human",
        *, cut: str = "",
    ) -> dict[str, Any]:
        """The person's answer about one cut that does not fit any more. It counts for the text of the file that was shown.

        `cut` is the number of that cut. The file loads when no other one waits; until then the answer has the next question.
        """
        if actor != "human":
            return dict(self._ONLY_THE_PERSON)
        name = path if path.startswith("note:") else self._cut_path(path)
        text = self._whole_text(name)
        if _content_hash(text) != seen_hash:
            return {"ok": False, "error": "The file has changed since it was shown", "code": "FILE_CHANGED", "seen_hash": _content_hash(text)}
        if choice == "cut_here" and self._cuts_of_a_copy:
            return dict(self._IN_A_COPY)
        if choice not in ("load_anyway", "cut_here", "not_needed") or (self._cuts.look() is not None and self._cuts.damage and choice != "load_anyway"):
            return {"ok": False, "error": self._cuts.damage or "Unknown choice", "code": "NOT_POSSIBLE"}
        if not self._cuts.damage:
            if self._cuts.ids().get(cut) != name:
                return {"ok": False, "error": "Say which cut this answer is for. There is none with this number in this file", "code": "NO_SUCH_CUT"}
            if (self.cut_waiting.get(name) or {}).get("seen_hash") != seen_hash:
                self._still_waits(name, text)
            if cut not in {f["id"] for f in (self.cut_waiting.get(name) or {}).get("found") or []}:
                return {"ok": False, "error": "This cut is not in doubt", "code": "NOT_POSSIBLE"}
        if choice == "load_anyway":
            self._cuts.let_in(name, text, cut)
        elif choice == "not_needed":
            self._cuts.drop([cut])
        else:
            a, b = int(start if start is not None else -1), int(end if end is not None else -1)
            if not 0 <= a < b <= len(text) or not text[a:b].strip():
                return {"ok": False, "error": "Mark the text that is to be cut", "code": "NOTHING_MARKED"}
            try:
                self._cuts.add(name, text, a, b, by=actor, instead_of=cut)
            except cuts.CutRefused as e:
                return {"ok": False, "error": str(e), "code": "CANNOT_BE_CUT"}
            self._own_cut(name, text)
        if self._still_waits(name, text):
            return {"ok": True, "choice": choice, "loaded": False, "brick": None, "question": self.cut_question(name)}
        res = self.mount_entity(name[len("note:") :]) if name.startswith("note:") else self.mount_file(name)
        return {"ok": True, "choice": choice, "loaded": True, "brick": res["brick"]}

    def _still_waits(self, name: str, text: str) -> bool:
        try:
            self._after_cuts(name, text)
            return False
        except cuts.CutUnclear:
            return True

    def take_over_cuts(self, other: "StudioKernel") -> None:
        """This folder is a copy of the other Studio's folder. What was cut out of a file there stays out here."""
        self._cuts_of_a_copy = True
        self._cuts.adopt(other._cuts)
        self._cuts_made = self._cuts_made or bool(self._cuts.ids()) or self._cuts.damage is not None

    def start_cuts_afresh(self, confirm: bool = False, actor: str = "human") -> dict[str, Any]:
        """Way out of a damaged list: all earlier cuts end."""
        if actor != "human":
            return dict(self._ONLY_THE_PERSON)
        if confirm is not True:
            return {"ok": False, "error": "All earlier cuts end, and the model will be able to read their text", "code": "CONFIRM"}
        self._cuts_made = False
        aside = self._cuts.start_afresh()
        self._save_persisted_snapshots()
        self.cut_waiting.clear()
        return {"ok": True, "put_aside": aside}

    @staticmethod
    def _frontmatter_lines(prefix: str, copied: Mapping[str, Any]) -> list[tuple[int, int]]:
        """Which stretches of the head of a file hold the entries that were copied into another file, in other words perhaps."""
        spans, at, on = [], 0, False
        for line in prefix.splitlines(keepends=True):
            if key := re.match(r"[\"']?([\w-]+)[\"']?\s*:", line):
                on = key[1] in copied
            if on:
                spans.append((at, at + len(line)))
            at += len(line)
        return spans

    def _own_cut(self, name: str, whole: str) -> None:
        """A cut was just noted here: remember that there are cuts, and clear what was made from the file before."""
        if not self._cuts_made:
            self._cuts_made = True
            self._save_persisted_snapshots()
        self._cuts_seen = self._cuts.version, set(self._cuts.ids())
        before = set(self._anchor_symbols(name, whole).splitlines()[1:])
        try:
            after = set(self._anchor_symbols(name, self._cuts.apply(name, whole).text).splitlines()[1:])
        except cuts.CutUnclear:
            after = set()
        self._clear_after_cut({name}, before - after)

    def _read_frontmatter_head(self, rel_posix: str, content: Optional[str] = None) -> dict[str, Any]:
        ext = Path(rel_posix).suffix.lower()
        if ext not in MarkdownProseIndexer.MD_EXTS:
            return {}
        raw_head = content
        if raw_head is None:
            try:
                resolved = (self.workspace_root / rel_posix).resolve(strict=False)
                if resolved.is_relative_to(self.workspace_root) and resolved.is_file():
                    with resolved.open("rb") as fh:
                        raw_head = fh.read(4096).decode("utf-8", errors="replace")
            except OSError:
                raw_head = ""
        if raw_head and raw_head.startswith("---"):
            fm, _ = MarkdownProseIndexer.parse_frontmatter(raw_head)
            return fm
        return {}

    def resolve_item_rank(
        self,
        rel_posix: Optional[str] = None,
        entity: Optional[Mapping[str, Any]] = None,
        content: Optional[str] = None,
    ) -> Optional[int]:
        """Resolve an item's explicit integer rank for ordered-prefix horizon gating.

        Precedence (domain-agnostic):
          1. Human-only Layer 1 `guardrails.rank_overrides` (keyed by rel_posix or entity_id).
          2. Ordered `contains(order)` edge position in `self.graph`.
          3. Explicit integer rank metadata (`rank_keys` from Guardrails, e.g. `order_rank`, `revealed_at_rank`, `rank`, `sequence`, ...).
        Returns `None` for unpositioned items -> FAIL-CLOSED when `view.horizon_rank` is set.
        """
        norm_rel: Optional[str] = None
        if rel_posix:
            s = str(rel_posix).strip()
            if s.startswith("file://"):
                s = s[len("file://") :]
            norm_rel = s.replace("\\", "/").lstrip("/")
        elif entity:
            uri = str(entity.get("uri") or "")
            if uri.startswith("file://"):
                norm_rel = uri[len("file://") :].replace("\\", "/").lstrip("/")
            elif entity.get("file"):
                norm_rel = str(entity["file"]).replace("\\", "/").lstrip("/")
            elif isinstance(entity.get("meta"), Mapping) and entity["meta"].get("path"):
                norm_rel = str(entity["meta"]["path"]).replace("\\", "/").lstrip("/")

        ent_id = str(entity.get("id") or "").strip() if entity else ""

        # 1. Human-only Layer 1 rank_overrides (cannot be bypassed by file frontmatter edits!)
        if norm_rel:
            ov = self.guardrails.get_rank_override(norm_rel)
            if ov is not None:
                return ov
        if ent_id:
            ov = self.guardrails.get_rank_override(ent_id)
            if ov is not None:
                return ov

        # Locate matching graph entity if not provided
        graph_ent: Optional[Mapping[str, Any]] = entity
        if norm_rel:
            uri = f"file://{norm_rel}"
            with self.graph._lock:
                found_ent = None
                if ent_id and ent_id in self.graph.entities:
                    found_ent = self.graph.entities[ent_id]
                else:
                    found_ent = next(iter(self.graph.entities.at(uri)), None)
                if found_ent is not None:
                    ent_id = found_ent.id
                    if graph_ent is None:
                        graph_ent = found_ent.to_dict()
                    for name in (ent_id, *found_ent.also):
                        ov_ent = self.guardrails.get_rank_override(name)
                        if ov_ent is not None:
                            return ov_ent

        # 2. Ordered `contains(order)` position in graph
        if ent_id:
            with self.graph._lock:
                incoming_orders = [
                    int(e.order)
                    for e in self.graph.edges
                    if e.to_id == ent_id and e.rel == "contains" and e.order is not None
                ]
            if incoming_orders:
                return min(incoming_orders)

        # 3. Explicit integer rank metadata (entity.meta or parsed frontmatter)
        rank_keys = self.guardrails.get_rank_keys()
        if graph_ent and isinstance(graph_ent.get("meta"), Mapping):
            meta = graph_ent["meta"]
            for rk in rank_keys:
                if rk in meta:
                    rval = _coerce_int_rank(meta[rk])
                    if rval is not None:
                        return rval

        if norm_rel:
            fm = self._read_frontmatter_head(norm_rel, content=content)
            for rk in rank_keys:
                if rk in fm:
                    rval = _coerce_int_rank(fm[rk])
                    if rval is not None:
                        return rval

        return None

    def _denied_tags(self, more: Optional[Sequence[str]]) -> frozenset[str]:
        also = tuple(map(str, more or ()))
        return self.guardrails._once(("denied tags", also), lambda: frozenset(map(plain_tag, (*self.guardrails.denied_tags(), *self._lens_deny_tags(), *also))) - {""})

    def _is_file_tag_denied_for_agent(
        self,
        rel_posix: str,
        content: Optional[str] = None,
        extra_deny_tags: Optional[Sequence[str]] = None,
    ) -> tuple[bool, str]:
        """Check whether a file carries denied tags in graph entities or YAML frontmatter."""
        denied_tags = self._denied_tags(extra_deny_tags)
        uri = f"file://{rel_posix}"
        with self.graph._lock:
            for ent in self.graph.entities.at(uri):
                if any(self.guardrails.is_locked_by_name(p) for p in ent.also) and not self.guardrails.is_shown(rel_posix):
                    return True, "The file was locked under the name that it had before"
                hit = sorted({plain_tag(t) for t in (ent.tags or [])} & denied_tags)
                if hit:
                    return True, f"Entity carries denied tag(s): {', '.join(hit)}"
        tags = tags_of(content, rel_posix) if content is not None else self._heads.tags(os.path.join(str(self.workspace_root), rel_posix))
        hit = sorted(tags & denied_tags)
        return bool(hit), f"The head of the file carries denied tag(s): {', '.join(hit)}" if hit else ""

    def is_path_visible_in_view(
        self,
        rel_path: str,
        view: CallerView,
        content: Optional[str] = None,
        any_chapter: bool = False,
    ) -> bool:
        """Single choke point for path visibility under `CallerView` (fail-closed horizon).

        `any_chapter`: ask the rules, locks and tags, but not the horizon.
        """
        return self._mode_in_view(rel_path, view, content, any_chapter) is not None

    def _mode_in_view(self, rel_path: str, view: CallerView, content: Optional[str] = None, any_chapter: bool = False) -> Optional[str]:
        """What the rules allow with a path that this view may see, None if it may not see it."""
        with self.guardrails.one_look():
            return self._mode_now(rel_path, view, content, any_chapter)

    @contextlib.contextmanager
    def _looking(self, looked: Optional[dict[Any, Any]]) -> Iterator[None]:
        """In this block a file is looked at on disk once. What was found is kept in `looked` and serves this block and later
        ones with the same dict; a text that is handed in is judged each time. For putting a question together: a compile
        empties `looked`, and `hidden_since` right before sending stays outside. Never hold across a `yield`.
        """
        before, self._looked.files = getattr(self._looked, "files", None), looked
        try:
            yield
        finally:
            self._looked.files = before

    def _mode_now(self, rel_path: str, view: CallerView, content: Optional[str], any_chapter: bool) -> Optional[str]:
        eff_view = self.guardrails._once(("view", view), lambda: self.resolve_view(view))
        looked, key = getattr(self._looked, "files", None), (eff_view, rel_path, any_chapter)
        found = looked.get(key) if looked is not None else None
        if found is None:
            found = self._look_at_file(rel_path, eff_view, any_chapter, is_file=content is not None or looked is not None)
            if looked is not None:
                looked[key] = found
        mode, rel_posix, is_file, file_passes = found
        if content is None:
            return mode if file_passes else None
        # Text that is mounted can be older than the file: a file that was locked since then is hidden now.
        # So both have to pass, the text that was handed in and the file as it is.
        if not self._text_passes(rel_posix, eff_view, content, any_chapter) or is_file and not file_passes:
            return None
        return mode

    def _look_at_file(self, rel_path: str, view: CallerView, any_chapter: bool, is_file: bool = True) -> tuple[Optional[str], str, bool, bool]:
        """What the disk says about a path: what the rules allow (None: hidden whatever its text is), its name, whether it
        is a file (`is_file`: only if that is asked), and whether the file as it is passes."""
        mode, _, resolved, rel_posix = self.guardrails.evaluate_path_mode(rel_path)
        if resolved is None or mode == "deny":
            return None, rel_posix, False, False
        if view.principal == "agent":
            if self.guardrails.is_immutable_path(rel_posix) or self.guardrails.is_locked_path(rel_posix):
                return None, rel_posix, False, False
        return mode, rel_posix, is_file and resolved.is_file(), self._text_passes(rel_posix, view, None, any_chapter)

    def _text_passes(self, rel_posix: str, view: CallerView, text: Optional[str], any_chapter: bool) -> bool:
        """Tags and horizon, of this text or of the file as it is (None)."""
        if view.principal == "agent":
            tag_denied, _ = self._is_file_tag_denied_for_agent(rel_posix, content=text, extra_deny_tags=view.extra_deny_tags)
            if tag_denied:
                return False
        if view.horizon_rank is not None and not any_chapter:
            rank = self.resolve_item_rank(rel_posix=rel_posix, content=text)
            if rank is None or rank > view.horizon_rank:
                return False
        return True

    # ------------------------------------------------------------------
    # What a model may see. Whoever pressed the button: these are the rules of the conversation that the model works for.
    # ------------------------------------------------------------------

    def model_view(self, thread_id: Optional[str] = None, view: Optional[CallerView] = None) -> CallerView:
        """The view of a model that works for this conversation (the one that is open if none is named). `view` can only narrow it.

        Raises if the conversation was deleted: what it could not see is not known any more.
        """
        tid = str(thread_id or self.active_thread_id or "")
        if tid not in self.threads:
            raise RuntimeError(CONVERSATION_GONE)
        return self._effective_chat_view(tid, view=view)

    def _is_gone(self, thread_id: Optional[str]) -> bool:
        """Conversations get their name from Studio. One with such a name that is not there was deleted."""
        return bool(re.fullmatch(r"thr_[0-9a-f]{8}", str(thread_id or ""))) and str(thread_id) not in self.threads

    def model_may_see(self, rel_path: str, view: Optional[CallerView] = None, content: Optional[str] = None) -> bool:
        """May a model with this view (see `model_view`) see this path? Rules, locks, tags, lens and horizon are asked.

        Everything that hands a model a file, or its name, or lets it write one, asks here.
        """
        eff_view = view if view is not None and view.principal == "agent" else self.model_view(view=view)
        return self.is_path_visible_in_view(rel_path, eff_view, content=content)

    def hidden_by_the_person(self, rel_path: str, view: CallerView) -> bool:
        """Whether a rule, lock or tag of the person hides this file, or the horizon does. Our own list of usual names does not count."""
        if self.guardrails.hidden_by_own_rule(rel_path) or self._is_file_tag_denied_for_agent(rel_path, extra_deny_tags=view.extra_deny_tags)[0]:
            return True
        rank = self.resolve_item_rank(rel_posix=rel_path) if view.horizon_rank is not None else None
        return view.horizon_rank is not None and (rank is None or rank > view.horizon_rank)

    def read_for_model(self, rel_path: str, view: Optional[CallerView] = None, max_bytes: Optional[int] = None) -> tuple[str, str]:
        """Text and name of a file for a model, without what the person cut out. A hidden file is not found.

        Raises CutUnclear as `as_model_reads` does.
        """
        text, rel_posix, _, _ = self.text_for_model(rel_path, actor="agent", max_bytes=max_bytes)
        if not self.model_may_see(rel_posix, view, content=text):
            raise FileNotFoundError("File not found")
        return text, rel_posix

    def in_the_project(self, names: Collection[str]) -> set[str]:
        """These files under the names that the rules use. A path that leads out of the project is left out."""
        found = (self.guardrails.evaluate_path_mode(n) for n in names)
        return {rel for _, _, resolved, rel in found if resolved is not None}

    def loaded_files(self, view: CallerView, but: Collection[str] = ()) -> set[str]:
        """The names of the loaded files that this view may see. `but`: names that the caller has already."""
        with self.guardrails.one_look():
            return {f for f in {f for b in list(self.active_bricks) for f in _files_of(b)} if f not in but and self.is_path_visible_in_view(f, view)}

    def hidden_since(
        self, view: CallerView, files: Collection[str], joined: Collection[str] = (), moved: Collection[str] = (),
    ) -> list[str]:
        """Which of these files may not be seen any more. `joined`: bricks that are used, with the files in their fronts.

        `moved`: files that the model has read and then itself deleted, moved or given another chapter. Nobody hid those.
        """
        names = {str(f) for f in files} | self.files_joined(view, joined)
        with self.guardrails.one_look():
            return sorted(f for f in names if not self.is_path_visible_in_view(f, view, any_chapter=f in moved) and not self._agent_hid(f))

    def files_joined(self, view: CallerView, joined: Collection[str]) -> set[str]:
        """The files in these bricks and in their fronts."""
        with self._lock:
            names = {f for b in self.active_bricks if b["id"] in joined for f in _files_of(b)}
            if view.horizon_rank is None and not view.strip_summaries:  # else the fronts were made for this view, from the loaded files
                names.update(f for p in self._fronts.pieces(joined) for f in _files_of(p))
        return names

    def written_by_agent(self, rel_posix: str, content: str) -> None:
        """An agent has written this text. If a tag in it hides the file, nobody took anything away from the agent."""
        if tags_of(content, rel_posix) & {plain_tag(t) for t in self.guardrails.denied_tags()}:
            self._hidden_by_agent[rel_posix] = _content_hash(content)
        else:
            self._hidden_by_agent.pop(rel_posix, None)

    def _agent_hid(self, rel_posix: str) -> bool:
        """The only thing that hides this file is a tag in a text that an agent wrote, and the file is still that text."""
        if rel_posix not in self._hidden_by_agent or self.guardrails.is_locked_path(rel_posix) or self.guardrails.evaluate_path_mode(rel_posix)[0] == "deny":
            return False
        try:
            return _content_hash(self.guardrails.safe_read_text(rel_posix, actor="human", max_bytes=None)[0]) == self._hidden_by_agent[rel_posix]
        except (OSError, AccessDeniedByGuardrail):
            return False

    def send_to_model(
        self, adapter: Any, view: CallerView, files: Collection[str], joined: Collection[str] = (),
        moved: Collection[str] = (), *, since: tuple[int, int], **kwargs: Any,
    ) -> Iterator[dict[str, Any]]:
        """`adapter.stream_completion`, the one place where a request with the text of files leaves for a model.

        Nothing leaves if a file in it was hidden while the request was put together, or if any file was forgotten or cut
        `since` it was begun (see `texts_so_far`).
        """
        only = getattr(self._chat_ctx, "only_files", None)  # a service was allowed to have these
        if only is not None and (more := {str(f) for f in files} - only):
            raise RuntimeError(f"Nothing was sent: {', '.join(map(shown_name, sorted(more)))} would have gone along, and the question did not say so. Ask again.")
        if self.texts_so_far() != since:
            raise RuntimeError("Nothing was sent: files were forgotten or cut while this request was put together. Ask again.")
        if hidden := self.hidden_since(view, files, joined, moved):
            raise HiddenMeanwhile(hidden)
        if takes_own_sampling(adapter):
            kwargs.setdefault("own_sampling", self.own_sampling)
        yield from adapter.stream_completion(**kwargs)

    def _opened(self, stream: Iterator[dict[str, Any]], *, last: bool, tries: int) -> Optional[Iterator[dict[str, Any]]]:
        """The stream once its first event is here. None: there was no room, or a brick has just left the card; ask again."""
        try:
            first = next(stream, None)
        except ServerBusyError:
            self.make_room(refused=tries)  # raises when nothing can leave
            if last:
                raise
            return None
        except urllib.error.HTTPError as e:
            raw = e.read()
            if last or e.code != 409 and not (e.code == 400 and b"unknown brick_id" in raw):  # another Studio there has just taken it off
                raise urllib.error.HTTPError(e.url, e.code, e.reason, e.headers, io.BytesIO(raw)) from None
            return None

        def go_on() -> Iterator[dict[str, Any]]:
            if first is not None:
                yield first
                yield from stream

        return go_on()

    def is_entity_visible_in_view(
        self,
        entity: Mapping[str, Any],
        view: CallerView,
        content: Optional[str] = None,
    ) -> bool:
        """Single choke point for graph/brick entity visibility under `CallerView` (fail-closed horizon)."""
        with self.guardrails.one_look():
            return self._entity_visible_now(entity, self.resolve_view(view), content)

    def _entity_visible_now(self, entity: Mapping[str, Any], eff_view: CallerView, content: Optional[str]) -> bool:
        rel_posix: Optional[str] = None
        uri = str(entity.get("uri") or "")
        if uri.startswith("file://"):
            rel_posix = uri[len("file://") :].lstrip("/")
        elif entity.get("file"):
            rel_posix = str(entity["file"]).lstrip("/")
        elif entity.get("source_file"):
            rel_posix = str(entity["source_file"]).lstrip("/")

        # The path is asked about below. If it is the one of the address, only the tags are left to ask here.
        if not self.guardrails.is_entity_visible(
            {**entity, "uri": ""} if rel_posix and uri == f"file://{rel_posix}" else entity,
            actor=eff_view.principal,
            extra_deny_tags=eff_view.extra_deny_tags,
        ):
            return False
        if not self._may_rest_on((entity.get("meta") or {}).get("from_files") or (), eff_view):  # a turn that was put away, with its answer
            return False

        if rel_posix:
            if not self.is_path_visible_in_view(rel_posix, eff_view, content=content or entity.get("content")):
                return False
            # Also check entity-level rank override if any
            if eff_view.horizon_rank is not None:
                rank = self.resolve_item_rank(rel_posix=rel_posix, entity=entity, content=content or entity.get("content"))
                if rank is None or rank > eff_view.horizon_rank:
                    return False
        elif eff_view.horizon_rank is not None:
            rank = self.resolve_item_rank(rel_posix=None, entity=entity, content=content or entity.get("content"))
            if rank is None or rank > eff_view.horizon_rank:
                return False
        return True

    @staticmethod
    def _is_auto_anchor(b: Mapping[str, Any]) -> bool:
        """The T0 map the kernel builds itself. It is rebuilt from the mounted files, so evicting it means nothing."""
        return b.get("id") == "t0_repo_anchor" or bool(b.get("tier") == "T0" and b.get("auto_generated"))

    def _may_rest_on(self, files: Collection[str], view: CallerView) -> bool:
        """Whether this view may see all these files, also under the names that they got later."""
        return all(self.is_path_visible_in_view(f, view) for f in (set(files).union(*self.graph.names_now(files).values()) if files else ()))

    def _brick_visible(self, b: Mapping[str, Any], eff_view: CallerView) -> bool:
        """Whether this view may see a brick that is not the map of names."""
        if b.get("kind") == "crate":
            members = list(b.get("members") or [])
            return bool(members) and all(self.is_path_visible_in_view(m, eff_view) for m in members)
        if eff_view.principal == "agent" and self._is_other_threads_brick(b):
            return False
        if not self._may_rest_on(b.get("from_files") or (), eff_view):
            return False  # the answer of a tool that read a file which is hidden now
        rel_file = b.get("file") or b.get("source_file")
        ent = self.graph.to_look_at(str(b["id"])) or {
            "id": str(b["id"]),
            "uri": f"file://{rel_file}" if rel_file else "",
            "tags": list(b.get("tags") or []),
            "meta": dict(b.get("meta") or {}),
        }
        return self.is_entity_visible_in_view(ent, eff_view, content=b.get("content"))

    def filter_bricks_for_view(
        self,
        bricks: Sequence[Mapping[str, Any]],
        view: CallerView,
        include_auto_t0: bool = False,
    ) -> list[dict[str, Any]]:
        """Filter bricks strictly through `CallerView`; an agent sees only its own conversation's tool results.

        NEVER exempts `T0` anchor from view-scoping: if `include_auto_t0=True`, rebuilds
        a fresh `T0` Brick-0 anchor strictly from the visible bricks in `view` (honoring
        `view.strip_summaries`).
        """
        eff_view = self.resolve_view(view)
        with self.guardrails.one_look():
            visible_non_auto = [
                bf.copy_of(b) for b in bricks
                if not (b.get("tier") == "T0" and self._is_auto_anchor(b)) and self._brick_visible(b, eff_view)
            ]

        ordered = self._order_bricks_by_laws(visible_non_auto)
        if not include_auto_t0:
            return ordered

        has_manual_t0 = any(b.get("tier") == "T0" and not b.get("auto_generated") for b in ordered)
        file_bricks = [b for b in ordered if b.get("tier") != "T0" and b.get("content")]
        if eff_view.principal == "human" and eff_view.horizon_rank is None and not eff_view.strip_summaries:
            # A person is shown the map that is mounted, not a second one built for their view.
            live_t0 = next((b for b in bricks if self._is_auto_anchor(b)), None)
            if live_t0 is not None and not has_manual_t0:
                return [copy.deepcopy(dict(live_t0))] + ordered
        if not has_manual_t0:
            anchor_text = self._slot0_text(file_bricks, eff_view)
            if anchor_text:
                # Same text as the mounted anchor: report that brick, with its synced token and page counts.
                live_t0 = next((b for b in bricks if self._is_auto_anchor(b) and b.get("content") == anchor_text), None)
                if live_t0 is not None and eff_view.horizon_rank is None and not eff_view.strip_summaries:
                    return [copy.deepcopy(dict(live_t0))] + ordered
                t0_id = (
                    "t0_repo_anchor"
                    if (eff_view.horizon_rank is None and not eff_view.strip_summaries)
                    else f"t0_view_{re.sub(r'[^a-zA-Z0-9_]+', '_', eff_view.view_id)[:18]}_{_content_hash(anchor_text)[:8]}"
                )
                t0_brick = {
                    "id": t0_id,
                    "entity_id": t0_id,
                    "title": f"{self.workspace_root.name} Map (T0 Anchor)",
                    "file": None,
                    "tier": "T0",
                    "kind": "anchor",
                    "rev": 1,
                    "pinned": True,
                    "auto_generated": True,
                    "tokens": estimate_tokens(anchor_text),
                    "content": anchor_text,
                    "content_hash": _content_hash(anchor_text),
                }
                return [t0_brick] + ordered
        return ordered

    # ------------------------------------------------------------------
    # Guardrail-Filtered Filesystem Operations (Zero Existence Oracle)
    # ------------------------------------------------------------------

    def _git_ignored_paths(self) -> frozenset[str]:
        return git_safe.ignored_paths(self.workspace_root)

    def left_out_for_models(self, named: str = "") -> frozenset[str]:
        """What lists and searches of models in the folder `named` leave out because Git ignores it: nothing, unless the person has switched `hide_git_ignored` on."""
        return git_safe.ignored_for(named, self._git_ignored_paths()) if self.guardrails.switches.on("hide_git_ignored") else frozenset()

    def said_of_left_out(self, ignored: Collection[str], named: str = "", view: Optional[CallerView] = None) -> str:
        """For a model that gets a list or the hits of a search: what Git ignores and is therefore not in it, and which switch shows it. Names that it may
        not see are not counted. `ignored`: from `left_out_for_models`."""
        inside = f"{named.strip('/ ')}/".lstrip("/")
        names = sorted(n for n in ignored if n.startswith(inside) and not SKIP_DIRS.intersection(n.split("/")) and self.model_may_see(n, view))
        if not names:
            return ""
        what = "1 file or folder" if len(names) == 1 else f"{len(names):,} files and folders"
        some = ", ".join(map(shown_name, names[:3])) + (", ..." if len(names) > 3 else "")
        return f"[Left out because Git ignores them: {what} ({some}). Name one to look there. All of them are shown with {how('hide_git_ignored')}.]"

    def list_files(
        self,
        prefix: str = "",
        actor: str = "agent",
        limit: Optional[int] = None,
        view: Optional[CallerView] = None,
        max_file_bytes: Optional[int] = None,
        include_hashes: bool = True,
        include_ignored: Optional[bool] = None,
        rest: Optional[list[str]] = None,
    ) -> list[dict[str, Any]]:
        """The text files. `rest` gets, for the person, the names of what else lies there: pictures and other files that are no text, what Git
        ignores, and with a "/" behind them the folders that are not looked into. `include_ignored`: also what Git ignores. Not said: for a model the
        switch `hide_git_ignored` decides, for everybody else there is everything."""
        eff_view = self.resolve_view(view, actor=actor)
        if eff_view.principal != "human":
            rest = None
        if eff_view.principal == "agent":
            ignored = self.left_out_for_models(prefix) if include_ignored is not False else self._git_ignored_paths()
        else:
            ignored = self._git_ignored_paths() if include_ignored is False else frozenset()
        all_kinds, secrets_too = self.guardrails.switches.on("list_all_text"), not self.guardrails.hides_secrets()
        pref = prefix.strip().lstrip("/").lower()
        results: list[dict[str, Any]] = []
        there: dict[str, os.stat_result] = {}
        hash_cache: dict[str, tuple[tuple[int, ...], str]] = getattr(self, "_file_hash_cache", None)
        if hash_cache is None:
            hash_cache = {}
            self._file_hash_cache = hash_cache
        source = git_source.source_in_built(str(self.workspace_root))
        for root, dirs, files in os.walk(self.workspace_root):
            kept_dirs: list[str] = []
            for d in sorted(dirs):
                dp = Path(root) / d
                if d in SKIP_DIRS and d not in BUILT:
                    if rest is not None and d not in (".git", ".kvstudio") and (rel_d := self.guardrails.name_in_project(str(dp))):
                        rest.append(f"{rel_d}/")
                    continue
                rel_d = self.guardrails.name_in_project(str(dp))
                if rel_d is None or rel_d in ignored or source.leaves_out(rel_d) or d in SKIP_DIRS and rel_d not in source.folders:
                    if rest is not None and rel_d:
                        rest.append(f"{rel_d}/")
                    continue
                mode, _, resolved, _ = self.guardrails.evaluate_path_mode(rel_d)
                if resolved is None or mode == "deny":
                    continue
                kept_dirs.append(d)
            dirs[:] = kept_dirs

            for fn in sorted(files):
                p = Path(root) / fn
                if not is_listed(str(p), all_kinds, secrets_too):
                    if rest is not None and (rel := self.guardrails.name_in_project(str(p))):
                        rest.append(rel)
                    continue  # asked first: the rules below take far longer
                rel = self.guardrails.name_in_project(str(p))
                if rest is not None and rel and (rel in ignored or source.leaves_out(rel)):
                    rest.append(rel)
                if rel is None or rel in ignored or source.leaves_out(rel) or (pref and pref not in rel.lower() and pref not in shown_name(rel).lower()):
                    continue
                mode = self._mode_in_view(rel, eff_view)
                if mode is None:
                    continue
                try:
                    looked = time.time_ns()
                    st_res = p.stat()
                    sz = st_res.st_size
                    stamp = (st_res.st_mtime_ns, st_res.st_ctime_ns, sz, st_res.st_ino)
                except OSError:
                    continue
                if stat.S_ISFIFO(st_res.st_mode):
                    continue  # opening a pipe waits for ever
                there[rel] = st_res
                if max_file_bytes is not None and max_file_bytes > 0 and sz > max_file_bytes:
                    continue
                brick = self._find_brick_by_path(rel)
                chash: Optional[str] = None
                if (include_hashes or brick is not None) and (sz <= LARGEST_LOOKED_THROUGH or is_known_kind(fn)):
                    cached = hash_cache.get(rel)
                    if cached is not None and cached[0] == stamp and brick is None:
                        chash = cached[1]
                    else:
                        try:
                            raw_text = p.read_text(encoding="utf-8", errors="replace")
                            chash = _content_hash(raw_text)
                            if settled(max(stamp[:2]), looked):
                                hash_cache[rel] = (stamp, chash)
                        except OSError:
                            continue
                        if brick and not self.is_path_visible_in_view(rel, eff_view, content=raw_text):
                            continue
                if chash is not None and eff_view.principal == "agent" and self.has_cut(rel):  # a hash of the whole file would tell whether a guess is right
                    try:
                        chash = _content_hash(self.as_model_reads(rel, cuts.on_disk(p)))
                    except (cuts.CutUnclear, OSError):
                        chash = None
                results.append({
                    "path": rel,
                    "name": fn,
                    "ext": p.suffix.lower(),
                    "size_bytes": sz,
                    "est_tokens": max(64, int(sz / 3.8)) if sz else 0,
                    "mode": mode,
                    "content_hash": chash,
                    "kv_tier": brick["tier"] if brick else None,
                    "brick_id": brick["id"] if brick else None,
                })
                if limit is not None and limit > 0 and len(results) >= limit:
                    return results
        if eff_view.principal == "human" and not (pref or max_file_bytes or ignored):
            self._locks_go_along(there)
        if eff_view.principal == "human":
            self.guardrails.sign_hidden(results, there, all_files=not (pref or max_file_bytes or ignored))
            if ignored and self.guardrails.misses_a_file():  # perhaps Git ignores it under the name that it has now
                self.list_files(actor="human", include_hashes=False)
        if eff_view.principal == "human" and self._follow_renamed(there):
            for row in results:
                if brick := self._find_brick_by_path(row["path"]):
                    row.update(kv_tier=brick["tier"], brick_id=brick["id"])
        return results

    def _locks_go_along(self, there: Optional[Mapping[str, os.stat_result]] = None) -> None:
        """The person hides a file by hand, in the rules file, and renames it before KVDeck was asked anything again. The rules know only
        names. The last list of all files knows what they were: it is the same file if it has the same number and was made before
        that list. `there`: all files as they are. Without it, before a model gets anything: they are listed if a name fits no file.
        A server for other programs (MCP) has no page that asks for the list, so there their numbers are noted at the first call."""
        names = [n for n in self.guardrails.names_without_file() if n not in self._not_found]
        if there is None:
            if names and self._files_were:
                self.list_files(actor="human", include_hashes=False)
                self._not_found.update(names)
            elif not self._files_were:
                root, now = str(self.workspace_root), {}
                for name in walk_names(root, SKIP_DIRS, PICTURE_LIMIT)[0]:
                    with contextlib.suppress(OSError):
                        st = os.lstat(os.path.join(root, name))
                        now[name] = st.st_dev, st.st_ino
                at = time.time_ns()
                with self._lock:
                    self._files_were = self._files_were or {name: (number, at) for name, number in now.items()}
            return
        with self._lock:
            lost = {
                number: (path, at) for path, (number, at) in self._files_were.items()
                if any(f"{path}/".startswith(f"{n}/") for n in names) and not os.path.lexists(self.workspace_root / path)
            }
            found = {}
            for path, st in there.items() if lost else ():
                old, at = lost.get((st.st_dev, st.st_ino), ("", 0))
                if old and 0 < born(str(self.workspace_root / path), st) <= at and not self.guardrails.hides_from_models(path):
                    found[path] = old
            self.guardrails.follow_all(found, self._files_were)
            at = time.time_ns()
            self._files_were = {path: ((st.st_dev, st.st_ino), at) for path, st in there.items()}

    def check_project(self) -> dict[str, Any]:
        """What the checks in `.kvstudio/class.json` find now, without what the person has answered. For the person only."""
        rules = self.graph.project_class.now()
        out = {"checks": [c.name for c in rules.checks], "damage": rules.damage, "findings": []}
        if not rules.checks:
            return out
        with self._check_lock:
            code = any(c.about == "imports" for c in rules.checks)
            there = {}
            for row in self.list_files(actor="human", include_hashes=False):
                if row["path"].lower().endswith((*MarkdownProseIndexer.MD_EXTS, *((".py",) if code else ()))):
                    with contextlib.suppress(OSError):
                        there[row["path"]] = os.stat(self.workspace_root / row["path"])
            with self.graph.many_files():
                for path in self.graph.not_read(there):
                    try:
                        text = self.guardrails.safe_read_text(path, actor="human", max_bytes=None)[0]
                    except (OSError, AccessDeniedByGuardrail):
                        continue
                    self._index_file(path, text)
            answered = {(c.get("check") or {}).get("mark") for c in self.list_comments(actor="human")}
            out["findings"] = [f for f in self.graph.findings() if f["path"] in there and f["mark"] not in answered]
        return out

    ANSWERS = ("real", "wanted", "false alarm")

    def answer_finding(self, mark: str, answer: str, text: str = "") -> dict[str, Any]:
        """The person's answer becomes a note at the file: open if the fault is real, else resolved. While the same words stand
        there the finding does not come back. Taking the note out brings it back."""
        if answer not in self.ANSWERS:
            raise ValueError(f"An answer is one of {', '.join(self.ANSWERS)}")
        f = next((f for f in self.check_project()["findings"] if f["mark"] == mark), None)
        if f is None:
            raise KeyError("This finding is not there any more")
        said = f"{f['check']}: {f['note']}" + (f". {text.strip()}" if text.strip() else "")
        return self.add_comment(
            f["path"], said, quote=f["quote"], category="continuity", actor="human", check={"name": f["check"], "mark": mark, "answer": answer},
        )

    def _follow_renamed(
        self, there: Mapping[str, os.stat_result], texts: Mapping[str, str] = {}, alone: bool = False, taken: Collection[str] = (),
    ) -> dict[str, str]:
        """Files that Studio knows and that another program gave one of these paths: whatever Studio keeps for them goes along.
        Nothing is asked. Returns {old path: new path}. `alone`: these are not all files, so another one may fit as well."""
        def look(path: str) -> Optional[str]:
            try:
                return self.guardrails.safe_read_text(path, actor="human", max_bytes=None)[0]
            except (OSError, AccessDeniedByGuardrail):
                return None

        if alone:
            if self.graph.renamed_to(there, look, texts):
                self.list_files(actor="human", include_hashes=False)  # decides among all files
            return {}
        moved = []
        with self._lock:
            for old, new in self.graph.renamed_to(there, look, texts, taken).items():
                had_cuts = self._cut_path(old) in self._cuts.paths()
                taken_out = [b for b in self.vault_bricks.values() if b.get("file") == old]
                if old not in self._away:
                    self._take_over(old, None)
                eid = self.graph.move_file(old, new)
                if eid is None:
                    continue
                moved.append({"id": eid, "from": old, "to": new})
                self._move_comments(old, new)
                self._file_revisions[new] = self._file_revisions.pop(old, 1) + 1
                if not had_cuts or self._cuts.touches(self._cut_path(new)):  # else what was cut out would be loaded again
                    self._move_bricks(old, new, taken_out)
        if moved:
            self.record.renamed(moved)
            self.agent_runs._keep(look=True)  # a rule can hide the file under its new name
            self.emit("state_sync", {"reason": "files_renamed", "paths": [m["to"] for m in moved], "renamed": moved, "bus_revision": self.bus_revision})
        return {m["from"]: m["to"] for m in moved}

    def _move_bricks(self, old: str, new: str, taken_out: Sequence[dict[str, Any]]) -> None:
        """The bricks of a renamed file keep their numbers and places. They are made again, since a brick names its file."""
        def rename(b: dict[str, Any]) -> None:
            for key in ("file", "source_file"):
                if b.get(key) == old:
                    b[key] = new
            if str(b.get("title") or "").startswith(Path(old).name):
                b["title"] = Path(new).name + b["title"][len(Path(old).name) :]
            if old in (b.get("members") or []):
                b["members"] = [new if m == old else m for m in b["members"]]
                for key in ("member_contents", "member_hashes"):
                    b[key] = {new if m == old else m: v for m, v in (b.get(key) or {}).items()}
            for key in ("helios_brick_id", "last_mount_source", "pages", "page_start", "page_end"):
                b.pop(key, None)
            b["residency"] = "TEXT_ONLY"

        for b in taken_out:
            rename(b)
            self.vault_bricks.setdefault(str(b["id"]), b)
        if old in self._away:
            self._away[new] = self._away.pop(old)
            for b, _ in self._away[new]:
                rename(b)
            if self._bring_back(new):
                self.emit("notice", {"text": f"{old} is {new} now, and stays on the deck", "quiet": True})
        if taken_out:
            self._save_persisted_vault()

    def read_file(
        self,
        rel_path: str,
        actor: str = "human",
        view: Optional[CallerView] = None,
        own: bool = False,
    ) -> dict[str, Any]:
        """Read a workspace file via `O_NOFOLLOW`. For agent views, denied/above-horizon/missing all raise FileNotFoundError.

        `own`: the person has opened it to look at it. Then our list of files with passwords, which is there for models, does not count."""
        eff_view = self.resolve_view(view, actor=actor)
        own = own and eff_view.principal == "human" and eff_view.horizon_rank is None
        try:
            text, rel_posix, mode, truncated = self.guardrails.safe_read_text(
                rel_path, actor=eff_view.principal, max_bytes=None, own=own
            )
        except AccessDeniedByGuardrail:
            if eff_view.principal == "agent":
                # Zero existence oracle: uniform NotFound for denied and missing files
                raise FileNotFoundError("File not found")
            raise
        if not self.is_path_visible_in_view(rel_posix, eff_view, content=text) and not (own and is_secret_file(rel_posix)):
            if eff_view.principal == "agent":
                self.guardrails.record_audit("file_read", eff_view.principal, rel_posix, "deny", "Hidden in caller view")
                raise FileNotFoundError("File not found")
            raise AccessDeniedByGuardrail(rel_posix, "Hidden in caller view", actor=eff_view.principal, mode="deny")
        if eff_view.principal == "agent":  # the person sees the whole file, to mark places in it
            text = self.as_model_reads(rel_posix, text)
        chash = _content_hash(text)
        hidden_lines = self._hidden_lines(rel_posix, text) if eff_view.principal == "human" else []
        if truncated:
            text = text + "\n# ... [truncated at 120,000 bytes]\n"
        brick = self._find_brick_by_path(rel_posix)
        page_info = self.brick_page_map.get(brick["id"]) if brick else None
        with self._lock:
            rev = self._file_revisions.setdefault(rel_posix, 1)
        if eff_view.principal == "human":
            self._note_number(rel_posix, self.workspace_root / rel_posix)
        return {
            "path": rel_posix,
            "name": Path(rel_posix).name,
            "ext": Path(rel_posix).suffix.lower(),
            "content": text,
            "content_hash": chash,
            "chars": len(text),
            "est_tokens": estimate_tokens(text),
            "truncated": truncated,
            "mode": mode,
            "revision": rev,
            "kv_tier": brick["tier"] if brick else None,
            "brick_id": brick["id"] if brick else None,
            "page_info": page_info,
            **({"hidden_lines": hidden_lines} if hidden_lines else {}),
            **({"hidden": why} if eff_view.principal == "human" and (why := self.guardrails.why_hidden(rel_posix)) else {}),
        }

    def names_in(self, folder: str) -> list[str]:
        """For the person: what lies in one folder that `list_files` does not look into, such as node_modules. Folders have a "/" at the end."""
        resolved, rel, _ = self.guardrails.check_file_access(folder, op="read", actor="human")
        out = []
        with os.scandir(resolved) as entries:
            for e in entries:
                name = f"{rel}/{e.name}"
                if e.name in (".git", ".kvstudio") or self.guardrails.evaluate_path_mode(name)[0] == "deny":
                    continue
                out.append(f"{name}/" if e.is_dir(follow_symlinks=False) else name)
        return sorted(out)

    def _hidden_lines(self, rel_posix: str, text: str) -> list[list[int]]:
        """First and last line of each passage of this file that the person cut out, to show it in an editor. `text` is the whole file."""
        name = self._cut_path(rel_posix)
        if not self._cuts.touches(name):
            return []
        try:
            gaps = self._after_cuts(name, text).gaps
        except cuts.CutUnclear:  # then nothing of the file is loaded, and the person is asked
            return []

        firsts = [line_ends.plain(text[:a]).count("\n") + 1 for a, _ in gaps]
        return [[first, first + line_ends.plain(text[a:b]).rstrip("\n").count("\n")] for first, (a, b) in zip(firsts, gaps)]

    def _moved_to(self, rel_posix: str, text_hash: str, typed: str) -> dict[str, str]:
        """For the person: where a file is that is gone from this path, if that is sure, and the hash of its text if that is new.

        Sure is the rename that the graph found, or the only file with this text, or the file with the same number. A deleted file's
        number goes to the next new one, so that one must have the text as well, or half of what the person has in the editor."""
        rows = {r["path"]: r for r in self.list_files(actor="human")}  # finds renames too

        def text_of(path: str) -> str:
            return self.guardrails.safe_read_text(path, actor="human", max_bytes=None)[0]

        with contextlib.suppress(OSError, AccessDeniedByGuardrail):
            now = self.graph.path_now(rel_posix)
            if now not in rows:
                number = self._numbers.get(rel_posix)
                fits = [p for p in rows if number and (st := os.stat(self.workspace_root / p)) and (st.st_dev, st.st_ino) == number]
                if len(fits) == 1 and not _same_version(text_hash, text := text_of(fits[0])):
                    runs = _word_runs(typed)
                    fits = fits if len(runs & _word_runs(text)) >= LOOKALIKE_SHARE * len(runs) else []
                if len(fits) != 1:
                    fits = [p for p, r in rows.items() if r["content_hash"] == text_hash and r["size_bytes"] >= renames.SHORTEST]
                if len(fits) != 1:
                    return {}
                now = fits[0]
            return {"moved_to": now, **({} if _same_version(text_hash, text := text_of(now)) else {"moved_hash": _content_hash(text)})}
        return {}

    def write_file(
        self,
        rel_path: str,
        content: str,
        actor: str = "human",
        approval_granted: bool = False,
        auto_mount_hot: bool = True,
        expected_revision: Optional[int] = None,
        expected_hash: Optional[str] = None,
        preserve_slot: Optional[bool] = None,
        defer_brick_refresh: bool = False,
        beside_cuts: bool = False,
        before_write: Optional[Callable[[str, Optional[bytes], bytes], None]] = None,
        own: bool = False,
    ) -> dict[str, Any]:
        """`beside_cuts`: `content` comes from `edit_beside_cuts`, so an agent may write it to a file with a cut.

        `before_write` hears the path, what stands there and what will, just before it is written. `own`: as for `read_file`.
        """
        resolved, rel_posix, mode = self.guardrails.check_file_access(
            rel_path,
            op="write",
            actor=actor,
            approval_granted=approval_granted,
            own=own,
        )
        if actor == "agent" and resolved.exists() and not self.model_may_see(rel_posix):
            raise AccessDeniedByGuardrail(rel_posix, "This path is hidden from agents", actor=actor, mode="deny")
        if not beside_cuts:
            self._no_agent_writes_over_a_cut(rel_posix, resolved, actor)
        moved = self._moved_to(rel_posix, expected_hash, content) if expected_hash and actor == "human" and not resolved.exists() else {}
        with self._lock:
            prev_bytes = resolved.read_bytes() if resolved.exists() else None
            prev_content = line_ends.text_of(prev_bytes) if prev_bytes is not None else None
            current_hash = _content_hash(prev_content) if prev_content is not None else None
            cur_rev = self._file_revisions.get(rel_posix, 1)
            if expected_revision is not None and int(expected_revision) != cur_rev:
                raise RevisionConflictError(
                    rel_posix,
                    int(expected_revision),
                    cur_rev,
                    current_hash=current_hash,
                )
            new_bytes = line_ends.as_before(prev_bytes, content)
            if expected_hash is not None and new_bytes != prev_bytes and not _same_version(str(expected_hash), prev_content):
                raise RevisionConflictError(
                    rel_posix,
                    str(expected_hash),
                    current_hash,
                    expected_hash=str(expected_hash),
                    current_hash=current_hash,
                    conflicts=[{
                        "path": rel_posix, "expected_hash": str(expected_hash), "current_hash": current_hash,
                        **moved,
                    }],
                )
            content = line_ends.text_of(new_bytes)
            if before_write is not None:
                before_write(rel_posix, prev_bytes, new_bytes)
            self._put_file(resolved, new_bytes, prev_bytes, rel_posix)
            new_rev = cur_rev + 1
            self._file_revisions[rel_posix] = new_rev
            if not defer_brick_refresh:
                self.bus_revision += 1

        self._push_undo(
            "file_write",
            f"Saved {rel_posix}",
            {
                "path": rel_posix, "previous_bytes": prev_bytes, "wrote": {rel_posix: second_try._mark(new_bytes)},
                "in_a_run": before_write is not None, "agent": actor == "agent",
            },
        )

        new_hash = _content_hash(content)
        if actor == "agent":
            self.written_by_agent(rel_posix, content)
        ent = self.index_file(rel_posix, content)
        if defer_brick_refresh or own and self.guardrails.hides_secrets() and is_secret_file(rel_posix):  # no model gets it, so it needs no brick
            brick = None
            sync_res = {}
        else:
            brick = self._refresh_mounted_file_brick(
                rel_posix,
                content,
                promote_hot=auto_mount_hot,
                entity_id=ent["id"],
                preserve_slot=preserve_slot,
            )
            # Evict old brick revision from GPU if currently active (safe even if an in-flight decode holds a pinned checkpoint!)
            if brick:
                with self._lock:
                    self._pending_patch_ids.add(brick["id"])
                    self._active_helios_ids.pop(brick["id"], None)
                    self._active_brick_keys.pop(brick["id"], None)
                try:
                    self.adapter.evict_brick(brick["id"])
                except Exception:
                    pass
            sync_res = self._try_sync_kv_nonfatal()
        mid_bus_receipt: Optional[dict[str, Any]] = None
        if brick:
            ordered_meta = list(sync_res.get("brick_meta") or []) if isinstance(sync_res, dict) else []
            if not ordered_meta:
                with self._lock:
                    ordered_meta = self._order_bricks_by_laws(list(self.active_bricks))
            slot_idx = next((i for i, m in enumerate(ordered_meta) if m.get("id") == brick["id"]), -1)
            if slot_idx >= 0:
                front_items = ordered_meta[:slot_idx]
                back_items = ordered_meta[slot_idx + 1 :]
                target_item = ordered_meta[slot_idx]
                front_tokens = sum(int(m.get("tokens") or 0) for m in front_items)
                back_tokens = sum(int(m.get("tokens") or 0) for m in back_items)
                target_tokens = int(target_item.get("tokens") or brick.get("tokens") or 0)
                patch_ms = max(float(sync_res.get("extract_total_ms") or 0.0), float(sync_res.get("compile_wall_ms") or 0.0))
                compose_ms = round(float(sync_res.get("compose_ms") or 0.0), 2)
                mid_bus_receipt = {
                    "action": "mid_bus_patch" if len(back_items) > 0 else "patch",
                    "mutation_action": "swap",
                    "brick_id": brick["id"],
                    "title": str(brick.get("title") or Path(rel_posix).name),
                    "file": rel_posix,
                    "rev": int(brick.get("rev", new_rev)),
                    "slot_index": slot_idx,
                    "slot_num": slot_idx + 1,
                    "total_bricks": len(ordered_meta),
                    "front_ids": [m.get("id") for m in front_items],
                    "back_ids": [m.get("id") for m in back_items],
                    "front_count": len(front_items),
                    "front_tokens": front_tokens,
                    "front_untouched_tokens": front_tokens,
                    "back_count": len(back_items),
                    "back_tokens": back_tokens,
                    "back_untouched_tokens": back_tokens,
                    "target_tokens": target_tokens,
                    "patched_tokens": target_tokens,
                    "untouched_count": len(front_items) + len(back_items),
                    "untouched_tokens": front_tokens + back_tokens,
                    "recompiled_count": int(sync_res.get("compiled_count", 1)),
                    "patch_extract_ms": patch_ms,
                    "compose_ms": compose_ms,
                    "shared_pages_reused": int(sync_res.get("shared_pages_reused") or 0) if isinstance(sync_res, dict) else 0,
                    "allocated_pages": int(sync_res.get("allocated_pages") or 0) if isinstance(sync_res, dict) else 0,
                    "view_cache_hit": bool(sync_res.get("view_cache_hit", False)) if isinstance(sync_res, dict) else False,
                    "is_mid_bus": len(front_items) > 0 and len(back_items) > 0,
                    "bus_revision": self.bus_revision,
                    "ts": round(time.time(), 3),
                }
                with self._lock:
                    self.last_bus_mutation = copy.deepcopy(mid_bus_receipt)
        self.emit("file_saved", {
            "path": rel_posix,
            "revision": new_rev,
            "content_hash": new_hash,
            "bus_revision": self.bus_revision,
            "brick_id": brick["id"] if brick else None,
            "sync": sync_res,
            "mid_bus_receipt": mid_bus_receipt,
        })
        return self._numbers_only({
            "ok": True,
            "path": rel_posix,
            "mode": mode,
            "revision": new_rev,
            "content_hash": new_hash,
            "bus_revision": self.bus_revision,
            "chars": len(content),
            "est_tokens": estimate_tokens(content),
            "brick": brick,
            "sync": sync_res,
            "mid_bus_receipt": mid_bus_receipt,
        }, actor)

    def commit_files(
        self,
        edits: Sequence[Mapping[str, Any]],
        actor: str = "human",
        view: Optional[CallerView] = None,
        auto_mount_hot: bool = False,
    ) -> dict[str, Any]:
        """Atomic all-or-nothing multi-file commit with SHA-256 `expected_hash` checks and ONE undo entry.

        Phase 1 validates guardrails write permission and on-disk `content_hash == expected_hash`
        for EVERY edit before writing ANY file. On any conflict, writes ZERO files and raises
        `RevisionConflictError` with `conflicts`.
        Phase 2 skips no-op edits (preserving untouched bricks' hashes), writes modified files
        atomically, refreshes only modified bricks, and records ONE `multi_file_commit` undo event.
        """
        if not isinstance(edits, Sequence) or isinstance(edits, (str, bytes)) or not edits:
            raise ValueError("commit_files requires a non-empty list of edits")
        eff_view = self.resolve_view(view, actor=actor)

        prepared: list[dict[str, Any]] = []
        conflicts: list[dict[str, Any]] = []
        seen_paths: set[str] = set()

        with self._lock:
            # Phase 1: Validate ALL before writing ANY
            for item in edits:
                if not isinstance(item, Mapping):
                    raise ValueError("Each edit must be a JSON object with 'path' and 'content'")
                raw_path = str(item.get("path") or "").strip()
                if not raw_path:
                    raise ValueError("Each edit requires a non-empty 'path'")
                new_content = str(item.get("content") if item.get("content") is not None else "")
                exp_hash = item.get("expected_hash")

                resolved, rel_posix, mode = self.guardrails.check_file_access(
                    raw_path, op="write", actor=eff_view.principal
                )
                if eff_view.principal == "agent" or eff_view.horizon_rank is not None:
                    if not self.is_path_visible_in_view(rel_posix, eff_view):
                        raise AccessDeniedByGuardrail(rel_posix, "Path hidden in caller view", actor=eff_view.principal, mode="deny")
                self._no_agent_writes_over_a_cut(rel_posix, resolved, eff_view.principal)
                if rel_posix in seen_paths:
                    raise ValueError(f"Duplicate path in commit_files batch: {rel_posix}")
                seen_paths.add(rel_posix)

                prev_bytes = resolved.read_bytes() if resolved.exists() else None
                prev_content = line_ends.text_of(prev_bytes) if prev_bytes is not None else None
                cur_hash = _content_hash(prev_content) if prev_content is not None else None
                new_bytes = line_ends.as_before(prev_bytes, new_content)
                new_content = line_ends.text_of(new_bytes)
                if exp_hash is not None and not _same_version(str(exp_hash), prev_content):
                    conflicts.append({
                        "path": rel_posix,
                        "expected_hash": str(exp_hash),
                        "current_hash": cur_hash,
                    })
                prepared.append({
                    "rel_posix": rel_posix,
                    "mode": mode,
                    "prev_bytes": prev_bytes,
                    "new_bytes": new_bytes,
                    "cur_hash": cur_hash,
                    "new_content": new_content,
                    "new_hash": _content_hash(new_content),
                })

            if conflicts:
                first = conflicts[0]
                raise RevisionConflictError(
                    first["path"],
                    first["expected_hash"],
                    first["current_hash"],
                    expected_hash=first["expected_hash"],
                    current_hash=first["current_hash"],
                    conflicts=conflicts,
                )

            # Phase 2: Atomic Apply (skip no-op edits so untouched bricks keep identical hashes!)
            committed: list[dict[str, Any]] = []
            skipped_noop: list[str] = []
            undo_files: list[dict[str, Any]] = []
            evict_ids: list[str] = []
            changed = [e for e in prepared if e["prev_bytes"] != e["new_bytes"]]
            self._put_files({e["rel_posix"]: e["new_bytes"] for e in changed}, {e["rel_posix"]: e["prev_bytes"] for e in changed})

            for entry in prepared:
                rel_posix = entry["rel_posix"]
                if entry["prev_bytes"] == entry["new_bytes"]:
                    skipped_noop.append(rel_posix)
                    continue
                new_content = entry["new_content"]
                new_hash = entry["new_hash"]
                new_rev = self._file_revisions[rel_posix]

                ent = self.index_file(rel_posix, new_content)
                brick = self._refresh_mounted_file_brick(
                    rel_posix, new_content, promote_hot=auto_mount_hot, entity_id=ent["id"]
                )
                if brick:
                    self._pending_patch_ids.add(brick["id"])
                    evict_ids.append(brick["id"])

                undo_files.append({
                    "path": rel_posix,
                    "previous_bytes": entry["prev_bytes"],
                })
                committed.append({
                    "path": rel_posix,
                    "mode": entry["mode"],
                    "revision": new_rev,
                    "content_hash": new_hash,
                    "chars": len(new_content),
                    "brick_id": brick["id"] if brick else None,
                })

            undo_ev = None
            if undo_files:
                self.bus_revision += 1
                undo_ev = self._push_undo(
                    "multi_file_commit",
                    f"Committed {len(undo_files)} file(s)",
                    {"files": undo_files, "wrote": {e["rel_posix"]: second_try._mark(e["new_bytes"]) for e in changed}},
                )

        for bid in evict_ids:
            try:
                self.adapter.evict_brick(bid)
            except Exception:
                pass
        sync_res = self._try_sync_kv_nonfatal() if committed else {"ok": True, "skipped": True}
        if committed:
            self.emit("file_saved", {
                "paths": [c["path"] for c in committed],
                "multi_commit": True,
                "bus_revision": self.bus_revision,
                "sync": sync_res,
            })
        return {
            "ok": True,
            "committed": committed,
            "skipped_noop": skipped_noop,
            "undo_event_id": undo_ev["id"] if undo_ev else None,
            "bus_revision": self.bus_revision,
            "sync": sync_res,
        }

    @staticmethod
    def _split_raw_frontmatter(text: str) -> tuple[dict[str, Any], str, str, int]:
        """Return `(fm_dict, fm_prefix_raw, body_raw, body_start_offset)` preserving exact source bytes."""
        if not text.startswith("---"):
            return {}, "", text, 0
        raw_lines = text.splitlines(keepends=True)
        if not raw_lines or raw_lines[0].strip() != "---":
            return {}, "", text, 0
        end_idx: Optional[int] = None
        for i in range(1, len(raw_lines)):
            if raw_lines[i].strip() in ("---", "..."):
                end_idx = i
                break
        if end_idx is None:
            return {}, "", text, 0
        fm, _ = MarkdownProseIndexer.parse_frontmatter(text)
        fm_prefix = "".join(raw_lines[: end_idx + 1])
        body_start = len(fm_prefix)
        return fm, fm_prefix, text[body_start:], body_start

    @staticmethod
    def _format_yaml_frontmatter(meta: Mapping[str, Any]) -> str:
        """Serialize a flat dict of YAML frontmatter values compatible with MarkdownProseIndexer."""
        if not meta:
            return ""
        key_order = (
            "chapter",
            "order_rank",
            "story_time",
            "act",
            "pov",
            "status",
            "location",
            "characters",
            "depends_on",
            "tags",
            "synopsis",
        )
        ordered_keys = [k for k in key_order if k in meta] + [k for k in meta if k not in key_order]
        lines = ["---"]
        for k in ordered_keys:
            val = meta[k]
            if val is None or val == "" or (isinstance(val, list) and not val):
                continue
            if isinstance(val, list):
                items = [str(x).strip() for x in val if str(x).strip()]
                if items:
                    lines.append(f"{k}: [{', '.join(items)}]")
            elif isinstance(val, bool):
                lines.append(f"{k}: {'true' if val else 'false'}")
            elif isinstance(val, int):
                lines.append(f"{k}: {val}")
            else:
                s = str(val).replace("\r", " ").replace("\n", " ").strip()
                if any(ch in s for ch in (":", "#", "[", "]", "{", "}")):
                    lines.append(f"{k}: {json.dumps(s, ensure_ascii=False)}")
                else:
                    lines.append(f"{k}: {s}")
        if len(lines) == 1:
            return ""
        lines.append("---")
        return "\n".join(lines) + "\n\n"

    def split_file(
        self,
        rel_path: str,
        split_offset: int,
        new_path: Optional[str] = None,
        new_title: Optional[str] = None,
        expected_hash: Optional[str] = None,
        actor: str = "human",
        view: Optional[CallerView] = None,
    ) -> dict[str, Any]:
        """Atomically split a file at `split_offset` with asymmetric YAML frontmatter inheritance & ONE undo entry."""
        eff_view = self.resolve_view(view, actor=actor)
        resolved1, rel_posix1, _ = self.guardrails.check_file_access(
            rel_path, op="write", actor=eff_view.principal
        )
        if eff_view.principal == "agent" or eff_view.horizon_rank is not None:
            if not self.is_path_visible_in_view(rel_posix1, eff_view):
                raise AccessDeniedByGuardrail(
                    rel_posix1, "Path hidden in caller view", actor=eff_view.principal, mode="deny"
                )
        if not resolved1.exists() or not resolved1.is_file():
            raise FileNotFoundError(rel_posix1)
        self._no_agent_writes_over_a_cut(rel_posix1, resolved1, eff_view.principal)

        # Resolve target Part 2 path (auto-deriving `_part2`, `_part3`, ... if omitted)
        cand_new = str(new_path or "").strip()
        if not cand_new:
            p1 = Path(rel_posix1)
            parent = "" if p1.parent.as_posix() in ("", ".") else p1.parent.as_posix()
            stem = p1.stem
            ext = p1.suffix
            n = 2
            while True:
                fname = f"{stem}_part{n}{ext}"
                cand_rel = f"{parent}/{fname}" if parent else fname
                if not (self.workspace_root / cand_rel).exists():
                    cand_new = cand_rel
                    break
                n += 1

        resolved2, rel_posix2, _ = self.guardrails.check_file_access(
            cand_new, op="write", actor=eff_view.principal
        )
        if rel_posix2 == rel_posix1:
            raise ValueError("Target split path cannot equal source path")
        if resolved2.exists():
            raise ValueError(f"Target split path already exists: {rel_posix2}")

        with self._lock:
            orig_bytes = resolved1.read_bytes()
            cur_hash = _content_hash(line_ends.text_of(orig_bytes))
            orig_text = line_ends.plain(line_ends.text_of(orig_bytes))  # `split_offset` counts a line end as one character
            if expected_hash is not None and not _same_version(str(expected_hash), line_ends.text_of(orig_bytes)):
                raise RevisionConflictError(
                    rel_posix1,
                    str(expected_hash),
                    cur_hash,
                    expected_hash=str(expected_hash),
                    current_hash=cur_hash,
                    conflicts=[{"path": rel_posix1, "expected_hash": str(expected_hash), "current_hash": cur_hash}],
                )

            fm, fm_prefix, body, body_start = self._split_raw_frontmatter(orig_text)
            if len(body) < 2:
                raise ValueError("File body is too short to split")

            raw_off = int(split_offset)
            # Clamp strictly inside body [1, len(body) - 1] after frontmatter
            if raw_off <= body_start:
                body_split = 1
            else:
                body_split = min(max(1, raw_off - body_start), len(body) - 1)

            part1_body = body[:body_split]
            part2_body = body[body_split:]

            part1_text = fm_prefix + part1_body
            if part1_text and not part1_text.endswith("\n"):
                part1_text += "\n"

            part2_body_clean = part2_body.lstrip("\r\n") or part2_body
            clean_title = str(new_title or "").strip()
            if clean_title:
                heading_re = re.compile(rf"^#{{1,6}}\s+{re.escape(clean_title)}\s*(\r?\n|$)")
                if not heading_re.match(part2_body_clean):
                    part2_body_clean = f"# {clean_title}\n\n{part2_body_clean}"

            # Asymmetric inheritance: Part 1 keeps full frontmatter (including synopsis);
            # Part 2 clones ONLY taxonomy keys, drops synopsis, and increments order_rank!
            if fm_prefix and fm:
                fm2: dict[str, Any] = {}
                for key in ("pov", "characters", "location", "story_time", "status", "tags", "depends_on"):
                    if key in fm and fm[key] not in (None, "", []):
                        fm2[key] = copy.deepcopy(fm[key])
                base_rank = _coerce_int_rank(fm.get("order_rank"))
                if base_rank is None:
                    base_rank = _coerce_int_rank(fm.get("chapter"))
                if base_rank is not None:
                    fm2["order_rank"] = base_rank + 1
                part2_text = self._format_yaml_frontmatter(fm2) + part2_body_clean
            else:
                part2_text = part2_body_clean

            if part2_text and not part2_text.endswith("\n"):
                part2_text += "\n"

            at, begin = body_start + body_split, len(orig_text) - len(part2_body.lstrip("\r\n") or part2_body)
            to = part2_text.rfind(orig_text[begin:])
            part1_bytes, part2_bytes = line_ends.as_before(orig_bytes, part1_text), line_ends.as_before(orig_bytes, part2_text, mark=False)
            part1_text, part2_text = line_ends.text_of(part1_bytes), line_ends.text_of(part2_bytes)

            # The cuts go along first, in one step. If the files cannot be written after that, they come back.
            as_is = line_ends.text_of(orig_bytes)
            copied = [
                (line_ends.place_of(as_is, a), line_ends.place_of(as_is, b)) for a, b in self._frontmatter_lines(fm_prefix, fm2)
            ] if fm_prefix and fm else []
            at, begin, to = line_ends.place_of(as_is, at), line_ends.place_of(as_is, begin), line_ends.place_of(part2_text, to)
            name1, name2 = self._cut_path(rel_posix1), self._cut_path(rel_posix2)
            cuts_before: dict[str, list[dict[str, Any]]] = {}
            if self._cuts.touches(name1):
                cuts_before = self._cuts.rehome({name1: part1_text, name2: part2_text}, [
                    (name1, as_is, {name1: (0, at, 0), name2: (begin, len(as_is), to)}, {name2: copied}),
                ])

            # Atomically write Part 1 and Part 2
            try:
                self._put_files({rel_posix2: part2_bytes, rel_posix1: part1_bytes}, {rel_posix2: None, rel_posix1: orig_bytes})
            except (OSError, RevisionConflictError):
                if cuts_before:
                    self._cuts.put_rows(cuts_before)
                raise

            ent1 = self.index_file(rel_posix1, part1_text)
            ent2 = self.index_file(rel_posix2, part2_text)

            # Splice Part 2 immediately after Part 1 in every `contains(order)` parent containing Part 1
            saved_parent_edges: list[dict[str, Any]] = []
            with self.graph._lock:
                parent_ids = sorted({
                    e.from_id
                    for e in self.graph.edges
                    if e.rel == "contains" and e.to_id == ent1["id"]
                })
            for pid in parent_ids:
                with self.graph._lock:
                    prev_edges = [
                        e.to_dict() for e in self.graph.edges if e.from_id == pid and e.rel == "contains"
                    ]
                cur_order = self.graph.get_ordered_children(pid, rel="contains")
                filtered_order = [cid for cid in cur_order if cid != ent2["id"]]
                if ent1["id"] in filtered_order:
                    ins_idx = filtered_order.index(ent1["id"]) + 1
                    filtered_order.insert(ins_idx, ent2["id"])
                    saved_parent_edges.append({
                        "parent_id": pid,
                        "rel": "contains",
                        "previous_edges": prev_edges,
                    })
                    self.graph.reorder_contains(pid, filtered_order, rel="contains")

            new_rev1 = self._file_revisions.get(rel_posix1, 1)
            new_rev2 = 1
            self._file_revisions[rel_posix2] = new_rev2

            brick1 = self._refresh_mounted_file_brick(
                rel_posix1, part1_text, promote_hot=False, entity_id=ent1["id"]
            )
            evict_id = brick1["id"] if brick1 else None
            if evict_id:
                self._pending_patch_ids.add(evict_id)
            self.bus_revision += 1

            undo_ev = self._push_undo(
                "file_split",
                f"Split {rel_posix1} -> {rel_posix2}",
                {
                    "part1_path": rel_posix1,
                    "part1_previous_bytes": orig_bytes,
                    "part1_hash": _content_hash(part1_text),
                    "part2_hash": _content_hash(part2_text),
                    "pieces": (at, begin, to),  # so much of the file is part 1; from here on it is part 2, and where in it
                    "part2_path": rel_posix2,
                    "part2_entity_id": ent2["id"],
                    "previous_parent_edges": saved_parent_edges,
                    "wrote": {rel_posix1: second_try._mark(part1_bytes), rel_posix2: second_try._mark(part2_bytes)},
                },
            )

        if evict_id:
            try:
                self.adapter.evict_brick(evict_id)
            except Exception:
                pass
        sync_res = self._try_sync_kv_nonfatal()
        h1 = _content_hash(part1_text)
        h2 = _content_hash(part2_text)
        self.emit("file_saved", {
            "paths": [rel_posix1, rel_posix2],
            "split": True,
            "bus_revision": self.bus_revision,
            "sync": sync_res,
        })
        return {
            "ok": True,
            "part1": {
                "path": rel_posix1,
                "entity_id": ent1["id"],
                "content_hash": h1,
                "revision": new_rev1,
                "chars": len(part1_text),
            },
            "part2": {
                "path": rel_posix2,
                "entity_id": ent2["id"],
                "content_hash": h2,
                "revision": new_rev2,
                "chars": len(part2_text),
            },
            "undo_event_id": undo_ev["id"],
            "bus_revision": self.bus_revision,
            "sync": sync_res,
        }

    # ------------------------------------------------------------------
    # Brick & KV Bus Management
    # ------------------------------------------------------------------

    def _find_brick_by_path(self, rel_posix: str) -> Optional[dict[str, Any]]:
        with self._lock:
            for b in self.active_bricks:
                if b.get("file") == rel_posix:
                    return b
        return None

    def in_the_way(self) -> bool:
        """Whether a question, an answer, an agent or a join is under way. Then nothing is read or compiled ahead."""
        with self._lock:
            return bool(
                self._closed or self._syncs or self._asking or self._pinned_generations or self._active_coding_runners or self._defer_kv_sync_depth
            )

    def read_saved_files(self, names: Collection[str]) -> list[str]:
        """These loaded files have been saved: take over their text now. Returns those that were looked at.

        A file that is gone or hidden is left to the question, and the person hears of it all only then.
        """
        shown = [n for n in names if self.model_may_see(n)]
        done = [n for n in names if n not in shown]
        self.read_changed_files(shown, done)
        return done

    def compile_ahead(self) -> None:
        """Compile what the next question would have to, one file after the other. Nothing is joined and no file has to leave.

        The finished bricks wait on the server. Raises NotNow when a question comes or a text is not the newest any more, or
        when the server is busy or has little room.
        """
        adapter = self.adapter
        if not isinstance(adapter, HeliosAdapter) or not self._adapter_holds_kv():
            return
        with self._lock:
            revision, forgotten, tid = self.bus_revision, self._fronts.forgotten, self.active_thread_id
            model = self._asked_model[1] if self._asked_model[0] is adapter else ""
        texts: dict[str, Any] = {}  # brick -> hash of the text that is compiled

        def before(brick_id: str) -> None:
            with self._lock:
                brick = next((b for b in self.active_bricks if b["id"] == brick_id), None)
                if self.in_the_way() or self.bus_revision != revision or brick is None:
                    raise NotNow
                seen = {n: self._looked_at.get(n) for n in _files_of(brick)}
                texts[brick_id] = brick.get("content_hash")
            for name, look in seen.items():
                try:
                    if look and look[0] != _stamp((self.workspace_root / name).stat()):
                        raise NotNow
                except OSError:
                    raise NotNow from None
            said = adapter.metrics()
            room = full_card.Room(said)
            if not room.known or said.get("flare_pending_requests") or int(said.get("flare_active_requests") or 0) > OnSave.MOST_BESIDE:
                raise NotNow
            answer = room.for_answer(getattr(self, "default_max_tokens", DEFAULT_THINKING_MAX_TOKENS))
            want = room.for_bricks(self._files_on_card()) + answer  # as `make_room` counts for a question
            if want > room.free and want > self.kept.give(want, room).free:
                raise NotNow

        with self._chat_scope(tid):
            view = self._effective_chat_view(tid)
            if view.horizon_rank is not None or view.strip_summaries:
                return  # such a conversation joins its own bricks and keeps none
            plan = adapter.begin_plan()
            plan.before, plan.made = before, {}
            try:
                self._sync_kv(None, model, view, True, None, plan)
            finally:
                with self._lock:
                    keep = self._fronts.forgotten == forgotten and not self._closed
                    here = {b["id"]: b for b in self.active_bricks if keep and b.get("content_hash") == texts.get(b["id"])}
                    for i, handle in plan.made.items():
                        if (b := here.get(i)) is None:
                            self.on_save.nobody_needs_it()
                            continue
                        old = self.on_save.compiled(i, handle, _files_of(b))
                        adapter.hold(self, [handle], {old} - set(self._active_helios_ids.values()) - plan.handles)
                        b.update(helios_brick_id=handle, residency="VRAM_ACTIVE")
                adapter.finish_plan(plan, self, None)
                self.on_card.note()

    def read_changed_files(self, saved: Optional[Collection[str]] = None, done: Optional[list[str]] = None) -> list[str]:
        """A question is about the files as they are on disk now. Returns the lines that tell what was read again.

        Another editor, Git or a command may have changed a loaded file. As long as time, size and number of a file are
        those of the last look, nothing is read. A new text is taken over as if it had been saved in Studio.
        `saved`: no question, only these files have just been saved (see `read_saved_files`).
        """
        ahead = saved is not None
        if not ahead and self.forget_left.left:
            self.forget_left.again()
        with self._lock:
            left = any(
                not (self.workspace_root / f).exists() for b in self.active_bricks
                if b.get("ttl_turns") is None and b.get("kind") in ("file", "subdoc", "crate") for f in _files_of(b)
            )
        if left and not ahead:
            self.list_files(actor="human", include_hashes=False)  # perhaps it has another name
        with self._lock:
            loaded: dict[str, list[tuple[Any, Any]]] = {}
            for b in (*self.active_bricks, *self.vault_bricks.values()):
                if b.get("ttl_turns") is None and not b.get("cut_and_changed"):
                    names = b.get("members") or [] if b.get("kind") == "crate" else [b["file"]] if b.get("file") and self._is_text_of(b, str(b["file"])) else []
                    for name in names:
                        loaded.setdefault(str(name), []).append((b["id"], b.get("content_hash") or _content_hash(str(b.get("content") or ""))))
            for name in [n for n in self._looked_at if n not in loaded]:
                del self._looked_at[name]
        again, gone, cut = [], [], []
        with self._lock:
            for name in {f for b in self.active_bricks for f in _files_of(b)} & set(self._away):
                del self._away[name]  # the person has loaded it again by hand
        back = [name for name in list(self._away) if self._bring_back(name)] if not ahead else []
        for name, bricks in loaded.items():
            if ahead and name not in saved:
                continue
            if done is not None:
                done.append(name)
            path = self.workspace_root / name
            try:
                looked = time.time_ns()
                st = path.stat()
                now = _stamp(st)
                if self._looked_at.get(name) == (now, bricks):
                    continue
                text: Optional[str] = self.guardrails.safe_read_text(name, actor="human", max_bytes=None)[0]
            except (FileNotFoundError, NotADirectoryError):
                text = None
            except (OSError, AccessDeniedByGuardrail):
                continue  # cannot be read just now: as before
            if ahead and text is None:
                continue
            with self._lock:
                if ahead and self.in_the_way():  # it must not get another text now
                    done.remove(name)
                    break
                what = self._take_over(name, text)
                if what:
                    self._touch([str(b["id"]) for b in self.active_bricks if name in _files_of(b)])
                    {"again": again, "gone": gone, "cut": cut}[what].append(name)
                if text is None or not settled(max(now[0], now[1]), looked):
                    self._looked_at.pop(name, None)
                else:
                    ids = {i for i, _ in bricks}
                    self._looked_at[name] = now, [(i, h) for i, h in bricks] if not what else [
                        (b["id"], b.get("content_hash")) for b in (*self.active_bricks, *self.vault_bricks.values()) if b["id"] in ids
                    ]
        if ahead:
            self._read_ahead.update({**dict.fromkeys(again, "again"), **dict.fromkeys(cut, "cut")})
        else:
            early, self._read_ahead = self._read_ahead, {}
            for name, what in early.items():
                if name in loaded and name not in (*again, *gone, *cut):
                    (again if what == "again" else cut).append(name)
        lines = [f"{_some(names)} {words}" for names, words in (
            (again, "changed on disk, read again"), (gone, "not on disk now. It comes back by itself when it is there again"), (back, "on disk again, back on the deck"),
            (cut, "changed on disk, and the place of a cut cannot be found any more. The model does not get it until you decide"),
        ) if names and not ahead]
        if again or gone or back:
            self._save_persisted_vault()
            self.emit("state_sync", {"reason": "files_changed_on_disk", "bus_revision": self.bus_revision})
        for line in lines:
            self.emit("notice", {"text": line, "quiet": True})
        return lines

    def _put_away(self, name: str) -> bool:
        """The file is not on disk, perhaps only because another Git branch is open. Remember its bricks and their places."""
        order = [str(b["id"]) for b in self.active_bricks]
        mine = [
            (copy.deepcopy(b), order[i + 1 :]) for i, b in enumerate(self.active_bricks)
            if name in (b.get("members") or []) or b.get("file") == name and self._is_text_of(b, name)
        ]
        if mine:
            self._away[name] = mine
        return bool(mine)

    def _bring_back(self, name: str) -> bool:
        """The file is there again: its bricks take their old places, with the text that it has now."""
        try:
            text = self.guardrails.safe_read_text(name, actor="human", max_bytes=None)[0]
            shown = self.as_model_reads(name, text)
        except (OSError, AccessDeniedByGuardrail, cuts.CutUnclear):  # of an unclear cut the page asks
            return False
        with self._lock:
            for old, behind in self._away.pop(name, []):
                here = next((b for b in self.active_bricks if b["id"] == old["id"]), None)
                if old.get("kind") == "crate":
                    order = list(old["members"])
                    members = list(here["members"]) if here else []
                    after = next((members.index(m) for m in order[order.index(name) + 1 :] if m in members), len(members))
                    members.insert(after, name)
                    texts = {**((here or {}).get("member_contents") or {}), name: shown}
                    body = "\n".join(f"### FILE: {shown_name(m)}\n{texts[m].rstrip()}\n" for m in members) + "\n"
                    crate = here or old
                    self._new_text(
                        crate, body, members=members, member_contents=texts, member_hashes={m: _content_hash(t) for m, t in texts.items()},
                        title=f"crate:{old.get('crate_dir') or 'pkg'} ({len(members)} files)",
                    )
                    old = crate
                if here is None:
                    for key in ("helios_brick_id", "last_mount_source", "pages", "page_start", "page_end"):
                        old.pop(key, None)
                    old["residency"] = "TEXT_ONLY"
                    place = next((i for i, b in enumerate(self.active_bricks) if b["id"] in behind), len(self.active_bricks))
                    self.active_bricks.insert(place, old)
                    self.vault_bricks.pop(str(old["id"]), None)
            self._take_over(name, text)
            self.index_file(name, text)
            self.bus_revision += 1
            self._update_active_lens_membership()
        return True

    def away_files(self) -> list[dict[str, Any]]:
        """For the person: loaded files that are not on disk now, and where they stood."""
        with self._lock:
            return [{"file": name, "place": 1 + max(0, len(self.active_bricks) - sum(b["id"] in behind for b in self.active_bricks for behind in [bricks[0][1]]))}
                    for name, bricks in self._away.items()]

    def _take_over(self, name: str, text: Optional[str]) -> str:
        """Give the text that a file has on disk now (None: it is gone) to all bricks made of it. Says what came of it."""
        if text is None and not self._put_away(name):
            return ""  # only among the bricks that were taken out; the model does not get those
        if text is not None and self._cuts.touches(key := self._cut_path(name)):
            mine = [b for b in (*self.active_bricks, *self.vault_bricks.values()) if key in self._cut_names(b)]
            before = {str(b["id"]): b.get("content") for b in mine}
            for i in before:
                self._cuts_held.pop(i, None)
                self._cuts_held.pop(f"out:{i}", None)
            if key in self._hold_cuts():
                return "cut"
            now = {str(b["id"]): b.get("content") for b in (*self.active_bricks, *self.vault_bricks.values()) if str(b["id"]) in before}
            if now == before:
                return ""
            self._file_revisions[name] = self._file_revisions.get(name, 1) + 1
            self.bus_revision += 1
            self.index_file(name, text)
            return "again"
        on_disk = text
        text = None if text is None else self.as_model_reads(name, text)
        parts, whole = [], False
        for b in (*self.active_bricks, *self.vault_bricks.values()):
            if b.get("kind") == "crate" and name in (b.get("members") or []):
                old = (b.get("member_contents") or {}).get(name)
            elif b.get("file") == name and self._is_text_of(b, name) and b.get("kind") != "subdoc":
                old = b.get("content")
                if b.get("sliced"):
                    old = text if on_disk is not None and b.get("full_content_hash") == _content_hash(on_disk) else None
            else:
                parts += [b] if b.get("file") == name and b.get("kind") == "subdoc" else []
                continue
            if b.get("excised_ranges") and text is not None and old != text:
                # Reading it again would bring back what was cut out.
                if self._same_but_for_cuts(str(old or ""), text) or self._told_of_cut.get(name) == _content_hash(text):
                    return ""
                self._told_of_cut[name] = _content_hash(text)
                return "cut"
            whole = whole or old != text or text is None
        if not whole and any(b.get("excised_ranges") for b in parts) and text is not None:
            return ""
        before = {str(b["id"]): b.get("content") for b in parts}
        if whole:
            ids = {str(b["id"]) for b in self.active_bricks}
            changed = self._replace_checkpoint_source(name, text)
            if not changed:  # only among the bricks that were taken out
                self._renew_file_bricks(name, text)
            left = ids - {str(b["id"]) for b in self.active_bricks}
        else:
            left = set(self._renew_file_bricks(name, text)) if parts else set()
            if not left and all(b.get("content") == before[str(b["id"])] for b in parts):
                return ""
        for bid in left:
            self._active_helios_ids.pop(bid, None)
            self._active_brick_keys.pop(bid, None)
        self._file_revisions[name] = self._file_revisions.get(name, 1) + 1  # an editor that still shows the old text cannot save over it
        self.bus_revision += 1
        if on_disk is not None:
            self.index_file(name, on_disk)
        return "gone" if text is None else "again"

    def _replace_checkpoint_source(
        self, rel: str, text: Optional[str], *, restore_limit: int = 0, group_id: Optional[str] = None,
    ) -> bool:
        """Publish a file revision in place. None deletes, an empty string remains mounted."""
        with self._lock:
            old = next((
                b for b in sorted(self.active_bricks, key=lambda b: b.get("kind") == "subdoc")  # a part only if the file is not here
                if (group_id is None and self._is_text_of(b, rel))
                or (b.get("kind") == "crate" and rel in b["members"]
                    and (group_id is None or b["id"] == group_id))
            ), None)
            if old is None:
                return False

            # A published size spike need not permanently move a file behind
            # unrelated crates. Rejoin only if the original siblings still fit.
            origin = old.get("packed_origin")
            if origin and restore_limit and text is not None and not old.get("pinned"):
                group_id, order = origin
                siblings = [m for m in order if m != rel]
                group = next((b for b in self.active_bricks if b["id"] == group_id
                              and b.get("kind") == "crate" and b["members"] == siblings), None)
                if group and len(group["content"]) + len(f"### FILE: {shown_name(rel)}\n{text.rstrip()}\n\n") <= restore_limit:
                    self.active_bricks.remove(old)
                    self._pending_patch_ids.discard(old["id"])
                    self.vault_bricks.pop(old["id"], None)
                    old = dict(group, members=order)
                    self.active_bricks[self.active_bricks.index(group)] = old

            updated = dict(old)
            body = text
            if old.get("kind") == "crate":
                members = list(old["members"])
                bodies = dict(old["member_contents"])
                if text is None:
                    members.remove(rel)
                    bodies.pop(rel)
                else:
                    bodies[rel] = text
                if members:
                    body = "\n".join(f"### FILE: {shown_name(m)}\n{bodies[m].rstrip()}\n" for m in members) + "\n"
                    updated.update(
                        members=members, member_contents=bodies,
                        member_hashes={m: _content_hash(bodies[m]) for m in members},
                        title=f"crate:{old.get('crate_dir', 'pkg')} ({len(members)} files)",
                    )
            elif text is not None:
                updated.update(full_content_hash=_content_hash(text), sliced=False)
                self._now_the_whole_file(updated, rel)

            if body is None:
                self.active_bricks.remove(old)
            else:
                for key in ("last_mount_source", "helios_brick_id", "slice_meta", "pages",
                            "page_start", "page_end", "pages_provenance", "tokens_provenance"):
                    updated.pop(key, None)
                updated.update(
                    content=body, content_hash=_content_hash(body), rev=self._brick_rev_for(old["id"], body, old),
                    tokens=max(64, estimate_tokens(body)), residency="TEXT_ONLY", excised_ranges=[],
                )
                self.active_bricks[self.active_bricks.index(old)] = updated
            self.vault_bricks.pop(old["id"], None)
            self._pending_patch_ids.discard(old["id"])
            if group_id is None:
                self._renew_file_bricks(rel, text, but=str(updated["id"]))
            self.bus_revision += 1
            self._update_active_lens_membership()
            return True

    def _is_text_of(self, brick: Mapping[str, Any], rel_posix: str) -> bool:
        """Whether this brick is the file or a part of it. A note can name a file too, and has a text of its own."""
        if brick.get("file") != rel_posix:
            return False
        ent = self.graph.entities.get(str(brick.get("entity_id") or brick["id"]))
        return ent.uri == f"file://{rel_posix}" if ent else brick.get("kind") in ("file", "subdoc")

    def _brick_for_whole_file(self, rel_posix: str) -> Optional[dict[str, Any]]:
        """The loaded brick that takes the text of the whole file: the file itself, or else a part, which it replaces."""
        mine = [b for b in self.active_bricks if self._is_text_of(b, rel_posix)]
        return next((b for b in mine if b.get("kind") != "subdoc"), mine[0] if mine else None)

    def _refresh_mounted_file_brick(
        self,
        rel_posix: str,
        content: str,
        promote_hot: bool = True,
        entity_id: Optional[str] = None,
        preserve_slot: Optional[bool] = None,
    ) -> Optional[dict[str, Any]]:
        """The file has a new text: give it to its brick, and renew whatever else is kept of the file."""
        with self._lock:
            brick = self._refresh_whole_file_brick(rel_posix, content, promote_hot, entity_id, preserve_slot)
            self._renew_file_bricks(rel_posix, content, but=str(brick["id"]) if brick else "")
            return brick

    def _refresh_whole_file_brick(
        self,
        rel_posix: str,
        content: str,
        promote_hot: bool = True,
        entity_id: Optional[str] = None,
        preserve_slot: Optional[bool] = None,
    ) -> Optional[dict[str, Any]]:
        with self._lock:
            if self._cuts.touches(self._cut_path(rel_posix)):  # never the whole text, not even for a moment
                try:
                    content = self.as_model_reads(rel_posix, content)
                except cuts.CutUnclear:
                    content = ""  # the brick leaves at the next look
            # Rust &mut exclusive split-out: if `rel_posix` is currently packed inside an immutable
            # `&T` crate brick, split it out cleanly so VRAM never holds stale duplicate copies!
            crates_to_drop: list[str] = []
            for cb in self.active_bricks:
                if cb.get("kind") != "crate":
                    continue
                members = list(cb.get("members") or [])
                if rel_posix not in members:
                    continue
                new_members = [m for m in members if m != rel_posix]
                m_contents = dict(cb.get("member_contents") or {})
                m_contents.pop(rel_posix, None)
                m_hashes = dict(cb.get("member_hashes") or {})
                m_hashes.pop(rel_posix, None)
                if not new_members:
                    crates_to_drop.append(cb["id"])
                else:
                    rebuilt_body = "\n\n".join(
                        f"### FILE: {shown_name(m)}\n{m_contents.get(m, '')}" for m in new_members
                    ).rstrip() + "\n"
                    self._new_text(
                        cb, rebuilt_body, rev=int(cb.get("rev", 1)) + 1, members=new_members, member_contents=m_contents, member_hashes=m_hashes,
                    )
                    dir_lbl = str(cb.get("crate_dir") or "pkg")
                    cb["title"] = f"crate:{dir_lbl} ({len(new_members)} files)"
                    self._pending_patch_ids.add(cb["id"])
                    self._active_helios_ids.pop(cb["id"], None)
                    self._active_brick_keys.pop(cb["id"], None)
            if crates_to_drop:
                drop_set = set(crates_to_drop)
                self.active_bricks = [b for b in self.active_bricks if b["id"] not in drop_set]
                for did in crates_to_drop:
                    self._active_helios_ids.pop(did, None)
                    self._active_brick_keys.pop(did, None)

            existing = self._brick_for_whole_file(rel_posix)
            if existing:
                self._now_the_whole_file(existing, rel_posix)
                old_id = existing["id"]
                ordered_before = self._order_bricks_by_laws(list(self.active_bricks))
                ord_idx = next((i for i, b in enumerate(ordered_before) if b["id"] == old_id), -1)
                has_back_bricks = ord_idx >= 0 and ord_idx < (len(ordered_before) - 1)
                keep_in_place = (
                    preserve_slot is True
                    or (preserve_slot is None and existing.get("tier") == "T1" and has_back_bricks)
                )
                self._new_text(existing, content, excised_ranges=[])
                self.vault_bricks.pop(old_id, None)
                if promote_hot and not keep_in_place:
                    for other in self.active_bricks:
                        if other["id"] != old_id and other.get("tier") == "T2":
                            other["tier"] = "T1"
                    existing["tier"] = "T2"
                    self.active_bricks = [b for b in self.active_bricks if b["id"] != old_id] + [existing]
                self._update_active_lens_membership()
                return copy.deepcopy(existing)

            if not promote_hot:
                return None

            for other in self.active_bricks:
                if other.get("tier") == "T2":
                    other["tier"] = "T1"
            eid = entity_id or self.graph.ensure_file_entity(rel_posix, content=content)["id"]
            new_b = {
                "id": eid,
                "entity_id": eid,
                "title": Path(rel_posix).name,
                "file": rel_posix,
                "tier": "T2",
                "kind": "file",
                "rev": self._brick_rev_for(eid, content, self.vault_bricks.get(eid)),
                "pinned": False,
                "tokens": max(64, estimate_tokens(content)),
                "content": content,
                "content_hash": _content_hash(content),
                "excised_ranges": [],
            }
            self.vault_bricks.pop(eid, None)
            self.active_bricks.append(new_b)
            self._update_active_lens_membership()
            return copy.deepcopy(new_b)

    def _update_active_lens_membership(self) -> None:
        lens = self.graph.get_lens(self.active_lens_id)
        if not lens:
            return
        lens.anchor_ids = [b["id"] for b in self.active_bricks if b.get("tier") == "T0" and not b.get("auto_generated")]
        lens.mounted_ids = [b["id"] for b in self.active_bricks if b.get("tier") == "T1"]
        lens.hot_id = next((b["id"] for b in self.active_bricks if b.get("tier") == "T2"), None)
        self.graph.save_lens(lens)

    def _names_map(self, pairs: Sequence[tuple[str, str]]) -> str:
        """The map in slot 0: file, class and function names, never file text.

        It outlives evictions and also lists files nobody mounted, so any text copied here would let the model
        answer from a brick that was taken out.
        """
        blocks = [self._anchor_symbols(name, source).splitlines() for name, source in pairs]
        lines = [
            f"### WORKSPACE NAMES ({shown_name(self.workspace_root.name)}, {len(blocks)} files)",
            "Names only. A name here does not mean the file is mounted: "
            "the live memory table near the end of the prompt says what is mounted now.",
            "",
        ]
        for path, *names in blocks:
            lines.append(f"## {path}")
            if names:
                lines.append("  " + ", ".join(names))
        if (size := estimate_tokens("\n".join(lines))) < 512:
            # Engine Law #1: slot 0 needs at least 512 tokens. Repeat the names, there is nothing else safe to add.
            again = itertools.cycle([f"  {path}: {', '.join(names)}" if names else f"  {path}" for path, *names in blocks])
            lines += ["", "### THE SAME NAMES AGAIN"]
            while size < 520:
                lines.append(next(again))
                size = estimate_tokens("\n".join(lines))
        return "\n".join([*lines, "### END WORKSPACE NAMES", ""])

    def enable_coding_symbol_anchor(self) -> None:
        """Freeze identifiers, never live source excerpts, for this coding workspace."""
        with self._lock:
            if not self._coding_symbol_anchor:
                self._coding_symbol_anchor = True
                self._last_sync_fast_key = None
                self._immutable_t0_by_view.clear()
                self._ensure_t0_anchor_if_needed()

    def _map_from(self) -> int:
        """From how many files on slot 0 is a map of names, for the coding agent also of one file (or one group of files)."""
        return 1 if self._coding_symbol_anchor and self._adapter_holds_kv() else 2

    def _slot0_text(self, bricks: Sequence[Mapping[str, Any]], eff_view: CallerView) -> str:
        """What stands in slot 0 before these bricks, or "" when nothing has to.

        The map of names is of use from two files on. But slot 0 also opens the message to the model and holds the system
        text. A brick compiled behind another text has neither, so no brick is joined without slot 0, not even the only one.
        """
        files = [b for b in bricks if b.get("kind") != "tool_output"]
        names = self._get_or_build_immutable_t0_text(files, eff_view) if len(files) >= self._map_from() else ""
        if names or not bricks or not self._adapter_holds_kv():
            return names
        return self._stable_calibration_primer(eff_view)  # what a brick without a map is compiled behind anyway

    @staticmethod
    def _anchor_symbols(path: str, source: str) -> str:
        # Both the indexer and its 512-token padding can copy arbitrary source lines.
        # Project to identifiers first, also for sibling files and non-Python sources.
        classes, funcs, _ = parse_file_ast(source, file_id=path)
        names = [entry[0].partition("(")[0].strip() for entry in (*classes, *funcs)]
        return "\n".join([shown_name(path)] + [name for name in names if name.isidentifier()][:24])

    def _t0_view_key(self, eff_view: CallerView) -> tuple[Any, ...]:
        return (
            eff_view.principal,
            eff_view.horizon_rank,
            bool(eff_view.strip_summaries),
            tuple(sorted(eff_view.extra_deny_tags)),
        )

    def _collect_static_anchor_pairs(
        self,
        file_bricks: Sequence[Mapping[str, Any]],
        eff_view: CallerView,
        max_files: int = 16,
        max_file_bytes: int = 131072,
    ) -> list[tuple[str, str]]:
        """Collect static workspace symbol pairs for the immutable Engine Law #10 T0 anchor.

        Starts with mounted non-W0 bricks, and for default (non-narrowed) views supplements with
        sibling source files in the same workspace directories (strictly honoring guardrails and
        `is_path_visible_in_view`) so the frozen T0 anchor covers the repo's core symbol subspace
        right from mount #2 without ever mutating on subsequent mounts, edits, or evictions.
        """
        pairs: list[tuple[str, str]] = []
        seen_paths: set[str] = set()
        candidate_dirs: list[Path] = []
        seen_dirs: set[Path] = set()

        for b in file_bricks:
            if b.get("tier") == "W0":
                continue
            if self._coding_symbol_anchor and b.get("kind") == "crate":
                for member in b.get("members", []):
                    src = (b.get("member_contents") or {}).get(member, "")
                    if member not in seen_paths and self.is_path_visible_in_view(member, eff_view, content=src):
                        pairs.append((member, src))
                        seen_paths.add(member)
                continue
            rel = str(b.get("file") or b.get("title") or b.get("id") or "")
            content = str(b.get("content") or "")
            if not rel or not content or rel in seen_paths:
                continue
            seen_paths.add(rel)
            pairs.append((rel, content))
            if b.get("file"):
                try:
                    fp = (self.workspace_root / str(b["file"])).resolve()
                    for cand_d in (fp.parent, fp.parent.parent):
                        if cand_d == self.workspace_root or self.workspace_root in cand_d.parents:
                            if cand_d not in seen_dirs:
                                seen_dirs.add(cand_d)
                                candidate_dirs.append(cand_d)
                except OSError:
                    pass

        is_default_view = (
            eff_view.horizon_rank is None
            and not eff_view.strip_summaries
            and not eff_view.extra_deny_tags
        )
        if not is_default_view or len(pairs) >= max_files:
            return pairs[:max_files]

        taken_along = self._kinds_of_a_folder()
        for d in candidate_dirs:
            if len(pairs) >= max_files:
                break
            try:
                entries = sorted(d.iterdir(), key=lambda p: p.name)
            except OSError:
                continue
            for p in entries:
                if len(pairs) >= max_files:
                    break
                if not p.is_file() or not taken_along(p):
                    continue
                try:
                    rel = p.relative_to(self.workspace_root).as_posix()
                except ValueError:
                    continue
                if rel in seen_paths:
                    continue
                mode, _, resolved, _ = self.guardrails.evaluate_path_mode(rel)
                if resolved is None or mode == "deny":
                    continue
                try:
                    sz = p.stat().st_size
                except OSError:
                    continue
                if sz <= 0 or sz > max_file_bytes:
                    continue
                try:
                    raw_text = cuts.on_disk(p)
                except OSError:
                    continue
                if not self.is_path_visible_in_view(rel, eff_view, content=raw_text):
                    continue
                seen_paths.add(rel)
                try:
                    pairs.append((rel, self.as_model_reads(rel, raw_text)))
                except cuts.CutUnclear:  # it waits for the person and is not in the map; all other files go on
                    if self._cuts.damage:  # then no file fits, and the page says that; not one question for every file
                        self.cut_waiting.pop(self._cut_path(rel), None)
        return pairs[:max_files]

    def _get_or_build_immutable_t0_text(
        self,
        file_bricks: Sequence[Mapping[str, Any]],
        eff_view: CallerView,
    ) -> str:
        """Engine Law #10: Return the frozen per-view static T0 repo anchor (>=512t, NO live OS table).

        Built once when `_map_from()` files are mounted for `eff_view` and frozen across all subsequent
        mounts, mid-bus edits, and evictions so Slot 0 == extraction `primer_text` with ZERO
        cascading re-extraction and ZERO subspace drift.
        """
        vkey = self._t0_view_key(eff_view)
        with self._lock:
            cached = self._immutable_t0_by_view.get(vkey)
            if cached and self._map_visible(cached, eff_view):
                return cached
            self._immutable_t0_by_view.pop(vkey, None)
            if eff_view.horizon_rank is None and not eff_view.strip_summaries:
                # Bricks that come back were compiled behind a map: use that one again, so none has to be compiled again.
                for b in file_bricks:
                    slot0 = (self._fronts.recs.get(str(b.get("id"))) or {}).get("slot0") or {}
                    old_map = self._fronts.text(slot0["sha"]) if slot0.get("id") == bf.MAP_ID else None
                    if old_map and self._map_visible(old_map, eff_view):
                        return self._immutable_t0_by_view.setdefault(vkey, old_map)

        pairs = self._collect_static_anchor_pairs(file_bricks, eff_view)
        if len(pairs) < self._map_from():
            return ""
        anchor_text = self._names_map(pairs)
        with self._lock:
            return self._immutable_t0_by_view.setdefault(vkey, anchor_text)

    def _ensure_t0_anchor_if_needed(self, view: Optional[CallerView] = None) -> None:
        eff_view = self.resolve_view(view, actor="agent")
        holds_kv = self._adapter_holds_kv()
        with self._lock:
            non_anchor_bricks = [
                b for b in self.active_bricks
                if b.get("tier") != "T0" and b.get("id") != "t0_repo_anchor"
            ]
            # Build Brick-0 strictly from bricks visible in eff_view (NEVER unfiltered active_bricks!)
            visible_non_anchor = self.filter_bricks_for_view(non_anchor_bricks, eff_view, include_auto_t0=False)
            existing_t0 = next((b for b in self.active_bricks if b.get("tier") == "T0" or b.get("id") == "t0_repo_anchor"), None)

            # When 0 non-anchor user bricks remain on the active bus, unmount t0_repo_anchor
            # (mark as VRAM_WARM, never VRAM_ACTIVE) and reset frozen per-view T0 cache for the next session.
            if len(non_anchor_bricks) == 0:
                self._immutable_t0_by_view.clear()
                if existing_t0:
                    if existing_t0.get("id") == "t0_repo_anchor" or existing_t0.get("auto_generated"):
                        existing_t0["residency"] = "VRAM_WARM" if holds_kv and existing_t0.get("helios_brick_id") else "TEXT_ONLY"
                        self.active_bricks = [b for b in self.active_bricks if b["id"] != existing_t0["id"]]
                        self.brick_page_map.pop(existing_t0["id"], None)
                    else:
                        existing_t0["residency"] = "VRAM_WARM" if holds_kv else "TEXT_ONLY"
                        self.brick_page_map.pop(existing_t0["id"], None)
                return

            if existing_t0 and not existing_t0.get("auto_generated"):
                return
            anchor_text = self._slot0_text([b for b in visible_non_anchor if b.get("content")], eff_view)
            if not anchor_text:
                if existing_t0:
                    existing_t0["residency"] = "VRAM_WARM" if holds_kv and existing_t0.get("helios_brick_id") else "TEXT_ONLY"
                    self.active_bricks = [b for b in self.active_bricks if b["id"] != existing_t0["id"]]
                    self.brick_page_map.pop(existing_t0["id"], None)
                return
            new_hash = _content_hash(anchor_text)
            if existing_t0 and existing_t0.get("content_hash") == new_hash:
                rest = [b for b in self.active_bricks if b["id"] != existing_t0["id"]]
                self.active_bricks = [existing_t0] + rest
                return
            t0_brick = {
                "id": "t0_repo_anchor",
                "entity_id": "t0_repo_anchor",
                "title": f"{self.workspace_root.name} Map (T0 Anchor)",
                "file": None,
                "tier": "T0",
                "kind": "anchor",
                "rev": (existing_t0["rev"] + 1) if existing_t0 else 1,
                "pinned": True,
                "auto_generated": True,
                "tokens": estimate_tokens(anchor_text),
                "content": anchor_text,
                "content_hash": new_hash,
            }
            rest = [b for b in self.active_bricks if b.get("tier") != "T0" and b.get("id") != "t0_repo_anchor"]
            self.active_bricks = [t0_brick] + rest

    def _stable_calibration_primer(self, view: Optional[CallerView] = None) -> str:
        """Engine Law #10 + Law #1: Slot-0 Primer & Repo-Anchor Subspace Coherence (>=512t).

        Wave U6.4 fix (proven 12/12 PASS across Acts 1-3 on live Helios :8010):
        Extracting file bricks with `canon:code_py:v1` and then mounting a DIFFERENT `t0_repo_anchor`
        in Slot 0 broke QSA IDX_K selector subspace coherence on mid-bus edits and evictions.
        When an immutable `t0_repo_anchor` is present for the current view, return its exact
        newline-normalized body so EVERY non-T0 brick extracts with `primer_text == Slot 0`
        (zero cascading re-extraction across mounts, edits, and evictions). Falls back to
        `canon:code_py:v1` / `canon:docs_md:v1` (>=512t) when no T0 anchor exists (single-file
        or cross-repo library bricks).
        """
        eff_view = self.resolve_view(view, actor="agent")
        with self._lock:
            is_default_view = (
                eff_view.horizon_rank is None
                and not eff_view.strip_summaries
                and not eff_view.extra_deny_tags
            )
            if is_default_view:
                t0_b = next(
                    (b for b in self.active_bricks if b.get("tier") == "T0" or b.get("id") == "t0_repo_anchor"),
                    None,
                )
                if t0_b and str(t0_b.get("content") or "").strip() and self._slot0_visible(t0_b, eff_view):
                    return _format_brick_body(t0_b)
            visible = self.filter_bricks_for_view(self.active_bricks, eff_view, include_auto_t0=False)
        files = [b for b in visible if b.get("content") and b.get("tier") != "T0" and not bf.is_private(b)]
        # The first file already goes behind the map that arrives with the second, so it is not compiled twice.
        names = self._get_or_build_immutable_t0_text(files, eff_view) if files else ""
        if names:
            return names if names.endswith("\n") else names + "\n"
        pid = "canon:docs_md:v1" if str(self.active_skin_id or "").startswith("chronicler") else "canon:code_py:v1"
        return get_canonical_primer(pid).text

    # ------------------------------------------------------------------
    # Fronts: what a brick is compiled behind (recipes and storage in brick_fronts.py)
    # ------------------------------------------------------------------

    def _whole_pages(self, text: str, system_prompt: Optional[str] = None) -> str:
        """Text for a brick: harmless to the chat format and, if the server can count tokens, filling whole pages.

        Every brick and every front must get its texts from here, or the same file has different tokens in the two.
        """
        text = _sanitize_brick_body_text(text)
        fit = getattr(self.adapter, "whole_pages", None)
        return fit(text, system_prompt) if fit else text

    def _slot0_fitter(self, system_prompt: str) -> Optional[Callable[[str], str]]:
        """Ends slot 0 on a whole page behind this system prompt; None when the server cannot count tokens."""
        self._whole_pages("hello\n")  # finds out whether it can
        if not getattr(self.adapter, "fits_pages", None):
            return None
        return lambda text: self._whole_pages(text, system_prompt)

    def _map_visible(self, text: str, view: CallerView) -> bool:
        names = bf.names_in_map(text)
        real = {name_behind(n) for n in names}  # the rules look at the file, not at how its name is written
        real |= {n for n in names if "\\" in n and os.path.lexists(self.workspace_root / n)}
        with self.guardrails.one_look():
            return bool(names) and all(self.is_path_visible_in_view(name, view) for name in real)

    def _slot0_visible(self, brick: Mapping[str, Any], view: CallerView) -> bool:
        """May this caller see what stands first: a file that the person put "always first", or the map of names?"""
        if self._is_auto_anchor(brick) or not brick.get("file"):
            return self._map_visible(str(brick.get("content") or ""), view)
        return bool(self.filter_bricks_for_view([brick], view, include_auto_t0=False))

    def _piece_visible(self, piece: Mapping[str, Any], text: str, view: CallerView) -> bool:
        """May this caller see the text of this piece today? Anything that cannot be checked counts as hidden."""
        try:
            if piece["id"] == bf.PRIMER_ID:
                return any(text == _sanitize_brick_body_text(p.text) for p in CANONICAL_DOMAIN_PRIMERS.values())
            if piece["id"] == bf.MAP_ID:
                return self._map_visible(text, view)
            if piece.get("kind") == "crate":
                members = list(piece.get("members") or [])
                return bool(members) and all(self.is_path_visible_in_view(str(m), view) for m in members)
            if not all(self.is_path_visible_in_view(str(m), view) for m in piece.get("members") or ()):
                return False
            rel = piece.get("file")
            ent = self.graph.to_look_at(str(piece["id"])) or {
                "id": str(piece["id"]), "uri": f"file://{rel}" if rel else "", "tags": list(piece.get("tags") or [])
            }
            if rel and ent["uri"] != f"file://{rel}" and not self.is_path_visible_in_view(str(rel), view, content=text):
                return False
            return self.is_entity_visible_in_view(ent, view, content=text)
        except Exception:
            return False

    def _plan_fronts(
        self,
        bricks: Sequence[Mapping[str, Any]],
        slot0_text: str,
        t0_brick: Optional[Mapping[str, Any]],
        view: CallerView,
        *,
        remember: bool,
        joined_before: Sequence[str] = (),
        system_prompt: str = STUDIO_SYS_PROMPT,
        again: Optional[str] = None,
        waiting: Optional[list[str]] = None,
        late_text: bool = False,
    ) -> tuple[dict[str, tuple[str | bf.LateText, dict[str, Any]]], dict[str, str]]:
        """Front text and record for every brick that is joined for this caller, plus the texts of the pieces.

        `bricks` are the caller's visible bricks in bus order, without slot 0. The rule itself is `FrontStore.plan`.
        """
        texts: dict[str, str] = {}
        slot0_text = _sanitize_brick_body_text(slot0_text)
        own_slot0 = t0_brick is not None and not self._is_auto_anchor(t0_brick)
        if own_slot0:
            slot0 = bf.piece_of(t0_brick, slot0_text, texts)  # type: ignore[arg-type]
        else:
            known = any(slot0_text == _sanitize_brick_body_text(p.text) for p in CANONICAL_DOMAIN_PRIMERS.values())
            slot0 = bf.piece_of({"id": bf.PRIMER_ID if known else bf.MAP_ID, "kind": "anchor"}, slot0_text, texts)
        if not self._piece_visible(slot0, slot0_text, view):
            primer = _sanitize_brick_body_text(get_canonical_primer().text)
            slot0 = bf.piece_of({"id": bf.PRIMER_ID, "kind": "anchor"}, primer, texts)
        first = (slot0["id"], slot0["sha"])  # looked at just now
        top = self._slot0_fitter(system_prompt)
        plan = self._fronts.plan(
            bricks, {str(b["id"]): self._whole_pages(_format_brick_body(b)) for b in bricks}, slot0, texts,
            may_see=lambda p, text: (p["id"], p["sha"]) == first or self._piece_visible(p, text, view), top=top, remember=remember, own_slot0=own_slot0,
            joined_before=joined_before, again=again, waiting=waiting, spare={v[:2] for v in self._spares.values()},
            late_text=late_text,
        )
        return plan, texts

    def _joined_still_visible(self, view: CallerView, joined: Sequence[str]) -> bool:
        """The shortcut for an unchanged bus skips the plan, so it asks again whether this caller may see all of it."""
        now = {str(b["id"]) for b in self.filter_bricks_for_view(self.active_bricks, view, include_auto_t0=True)}
        if not now.issuperset(joined):
            return False
        first = next((str(b.get("content") or "") for b in list(self.active_bricks) if self._is_auto_anchor(b)), "")
        if first.startswith("### WORKSPACE NAMES") and not self._map_visible(first, view):
            return False  # asked by itself: short files go along as text, and then no brick has the map in its front
        with self.guardrails.one_look():
            return all(
                (text := self._fronts.text(p["sha"])) is not None and self._piece_visible(p, text, view)
                for p in self._fronts.pieces(joined, slot0=True)
            )

    def _arm_front_refresh(self, delay: Optional[float] = None) -> None:
        """Compile bricks again that wait for a new front, or whose front is old, once nothing else happens.

        This is a timer because idle means that nothing happens: there is no event to wait for.
        """
        with self._lock:
            if self._front_timer is not None:
                self._front_timer.cancel()
                self._front_timer = None
            if self._closed:
                return
            if delay is None:
                rests = [self._rest_left(i) for i in self._front_waiting]
                if rests:
                    delay = max(bf.REPAIR_SECONDS, min(rests))
                elif self._behind_old_lines():
                    delay = bf.REPAIR_SECONDS if self._repairing_old_lines else bf.OLD_LINES_SECONDS
                elif self._stale_fronts():
                    delay = bf.REPAIR_SECONDS if self._repairing_old_lines else bf.IDLE_SECONDS
                else:
                    return
            self._front_timer = threading.Timer(delay, self._refresh_when_idle)
            self._front_timer.daemon = True
            self._front_timer.start()

    def _refresh_when_idle(self) -> None:
        with self._lock:
            self._front_timer = None
            busy = bool(self._asking or self._pinned_generations or self._active_coding_runners or self._defer_kv_sync_depth)
        if busy:
            self._arm_front_refresh(bf.IDLE_SECONDS)
        elif self._room_when_idle():  # else the next change or answer looks whether there is room by then
            self._doing.idle = True
            try:
                done = self.repair_next_front() or self.repair_old_lines() or self.refresh_stale_fronts()
            finally:
                self._doing.idle = False
            if not done and not self.idle_work.full:
                self._try_old_lines_later()

    def _room_when_idle(self) -> bool:
        """Whether the card has room for the largest file that may be its turn, and for loaded files that are not stored yet: a sync
        stores those too. A file that is stored and then refused with the rest is lost, and the next idle time would do it all again."""
        with self._lock:
            turn = {*self._front_waiting, *self._behind_old_lines(), *self._stale_fronts()}
            files = [b for b in self.active_bricks if _files_of(b)]
            unstored = [b for b in files if not self._active_helios_ids.get(b["id"])]
            next_one = max((b for b in files if b["id"] in turn), key=lambda b: int(b.get("tokens") or 0), default=None)
        if next_one is None:
            self.idle_work.full = False
            return True  # nothing is stored
        try:
            said = self.adapter.metrics() if isinstance(self.adapter, HeliosAdapter) else {}
        except Exception:
            said = {}
        anew = [{**b, "residency": "TEXT_ONLY"} for b in (next_one, *unstored)]
        return self.idle_work.may_begin(full_card.Room(said), anew, self.bus_revision)

    def _try_old_lines_later(self) -> None:
        """Nothing was compiled, but a brick still stands behind a deleted line: it rests, or the compile failed. Then once
        more later. After three failures in a row the next change or answer starts it again."""
        with self._lock:
            behind = self._behind_old_lines()
            if self._front_timer is not None or not behind:
                return
            rests = [self._rest_left(i) for i in behind]
            if min(rests) <= 0:  # it was its turn, so it failed
                rev, n = self._old_lines_failed
                self._old_lines_failed = (self.bus_revision, n + 1 if rev == self.bus_revision else 1)
                if self._old_lines_failed[1] >= 3:
                    return
            self._arm_front_refresh(max(bf.IDLE_SECONDS, min(rests)))

    def repair_old_lines(self) -> Optional[str]:
        """Compile the first brick again that stands behind a line that has been deleted since. One at a time, so that a
        question that comes now waits for one file at most. The sync arms the timer for the next one. Returns the id."""
        with self._lock:
            behind = self._behind_old_lines()
        return self._repair_when_idle(behind, lambda: self._fronts.behind_old_lines(self._joined_bodies))

    def _repair_when_idle(self, behind: Sequence[str], still: Callable[[], list[str]]) -> Optional[str]:
        with self._lock:
            tid = self.active_thread_id
        self._repairing_old_lines = True
        try:
            if not behind:
                return None
            with self._chat_scope(tid):
                done, _ = self._repair_front(behind)
            if done:
                self._old_lines_failed = (-1, 0)
                self._fronts.tidy()
                self.emit("state_sync", {"reason": "kv_front_refresh", "brick_ids": [done], "bus_revision": self.bus_revision})
                with self._lock:
                    if done in still():  # it was no use: not again until something changes
                        self._no_use = (self.bus_revision, {done, *(self._no_use[1] if self._no_use[0] == self.bus_revision else ())})
                        self._arm_front_refresh()
            return done
        finally:
            self._repairing_old_lines = False

    def _behind_old_lines(self) -> list[str]:
        """Joined bricks behind a deleted line, without those for which a new compile was no use."""
        if self._closed:
            return []
        no_use = self._no_use[1] if self._no_use[0] == self.bus_revision else ()
        return [i for i in self._fronts.behind_old_lines(self._joined_bodies) if i not in no_use]

    def refresh_stale_fronts(self) -> list[str]:
        """Compile the first brick again whose front changed too often, behind what is mounted now. The old one stays in use until
        the new one is there. One at a time, as above. Returns its id."""
        with self._lock:
            stale = self._stale_fronts()
        done = self._repair_when_idle(stale, lambda: self._fronts.stale(self._joined_bodies))
        return [done] if done else []

    def _stale_fronts(self) -> list[str]:
        """Joined bricks whose front changed too often, without those for which a new compile was no use."""
        if self._closed:
            return []
        no_use = self._no_use[1] if self._no_use[0] == self.bus_revision else ()
        return [i for i in self._fronts.stale(self._joined_bodies) if i not in no_use]

    def _rest_left(self, brick_id: str) -> float:
        """Seconds until this brick may be compiled again."""
        with self._lock:
            return bf.rest_left(self._repairs, brick_id)

    def repair_next_front(self) -> Optional[str]:
        """Compile the first brick again that lacks wording of a file that left. The sync at the end arms the timer for
        the next one. Returns the brick's id."""
        with self._lock:
            tid, waiting = self.active_thread_id, list(self._front_waiting)
        with self._chat_scope(tid):  # so that the tool results of the open conversation stay joined
            done, _ = self._repair_front(waiting)
        if done:
            self.emit("state_sync", {"reason": "kv_front_refresh", "brick_ids": [done], "bus_revision": self.bus_revision})
        return done

    def _repair_front(self, waiting: Sequence[str], **sync_args: Any) -> tuple[Optional[str], Optional[dict[str, Any]]]:
        """One sync with a new front for the first of these bricks. The old brick stays in use when that fails."""
        if not waiting or not self._front_lock.acquire(timeout=bf.WAIT_SECONDS):
            return None, None
        try:
            with self._lock:
                late = getattr(self._doing, "idle", False) and self._asking  # a question came since this quiet moment was looked at
                bid = None if self._closed or late else next((i for i in waiting if self._rest_left(i) <= 0), None)
                if bid is None:
                    return None, None
                if bid in self._front_waiting:  # else another question had it done while this one waited for the lock
                    self._repairs[bid].append(time.monotonic())
                self._asked_in_a_row = 0
                self._compile_again = bid
            self._doing.repair = True
            res = self._sync_kv_once(**sync_args)
            if getattr(self._doing, "idle", False):
                self.idle_work.stored(time.strftime("%H:%M"))
            return bid, res
        except ServerBusyError:
            if getattr(self._doing, "idle", False):
                self.idle_work.no_room(self.bus_revision)
            return None, None  # nothing leaves the card for a better place
        except Exception:
            return None, None  # the next change or question tries again
        finally:
            self._doing.repair = False
            self._compile_again = None
            self._front_lock.release()

    def _settle_fronts(self, **sync_args: Any) -> dict[str, Any]:
        """Join for a question, without the files that wait to be compiled again: they go as text, and are compiled when nobody waits.

        They are compiled first, for at most WAIT_SECONDS, when question follows question without a pause (QUESTIONS_IN_A_ROW),
        and for a mounted checkpoint, which cannot leave a brick out.
        """
        end = time.monotonic() + bf.WAIT_SECONDS
        res = self._sync_kv_once(**sync_args)
        as_text = getattr(self.adapter, "supports_brick_ids", False)
        with self._lock:
            if all(self._rest_left(i) > 0 for i in res.get("waiting_ids") or ()):
                self._asked_in_a_row = 0
            first = not as_text or self._asked_in_a_row > bf.QUESTIONS_IN_A_ROW
        while first and res.get("waiting_ids") and time.monotonic() < end:
            _, again = self._repair_front(res["waiting_ids"], **sync_args)
            if again is None:
                break
            res = again
        out = set(res.get("waiting_ids") or ())
        if not out or not as_text:
            return res
        meta = [m for m in res["brick_meta"] if m["id"] not in out]
        return {
            **res, "brick_meta": meta, "helios_brick_ids": [m["helios_brick_id"] for m in meta], "as_text_ids": sorted(out),
            "total_tokens": sum(int(m["tokens"]) for m in meta), "total_pages": sum(int(m["pages"]) for m in meta),
        }

    def forget_brick(self, brick_id: str) -> dict[str, Any]:
        """Take a brick out for good: also compile every brick again that was compiled behind it.

        Taking out leaves the file's text in the fronts of bricks added after it. This drops those fronts, the saved ones
        of conversations too, and the ways back (taken-out list, undo). Past chats and the recorded turns are not changed.

        `ok` is True only if all of that is done. Else `left` says what is not; `_finish_forgetting` tries again for the
        model server with every sync, `forget_left` for the disk with every question, and the same call can be made again.
        """
        with self._lock:
            brick = next((b for b in self.active_bricks if b["id"] == brick_id), None) or self.vault_bricks.get(brick_id)
            again_only = brick is None and (brick_id in set(self._not_forgotten.values()) or brick_id in self.forget_left.left)
        if again_only:
            self._finish_forgetting()
            title = (self.forget_left.left.get(brick_id) or {}).get("title")
            self.forget_left.again()
            with self._lock:
                self._forgotten_titles.setdefault(brick_id, title or brick_id)
            return self._forget_result(brick_id, [], {}, [*(self.forget_left.left.get(brick_id) or {"what": {}})["what"].values()])
        with self._lock:
            if brick is None or self._is_auto_anchor(brick):
                return {"ok": False, "error": "That brick is not here"}
            title, rel = str(brick.get("title") or brick_id), brick.get("file") or brick.get("source_file")
            self._away.pop(str(rel), None)
            refs = {brick_id, *([rel] if rel else [])}
        before = set(self.adapter._id_to_key) if isinstance(self.adapter, HeliosAdapter) else set()  # what is made later is clean
        names = undo_marks.names_of([str(f) for f in (rel, *(brick.get("members") or ())) if f], self._renames())
        now = [d for f in names if (d := second_try._on_disk(self, f))]
        old = [d for e in self.undo_stack if e["revert"] for f, d in self._files_before(e).items() if f in names and d]
        old += [d for r in self.shelf.all() if (r["path"] in names or r["came"] in names) and (d := self.shelf.text(r["sha"]))]
        with self.defer_kv_sync():
            self.evict_brick(brick_id, exact_only=True)
        with self._lock:
            self.vault_bricks.pop(brick_id, None)
            for ev in self.undo_stack:
                for key in ("active_bricks", "vault_bricks"):
                    kept = (ev.get("revert") or {}).get(key)
                    if isinstance(kept, list):
                        ev["revert"][key] = [b for b in kept if b.get("id") != brick_id]
                    elif isinstance(kept, dict):
                        kept.pop(brick_id, None)
            steps, not_clean = self.undo_kept.forget(names)
            hit = self._fronts.forget(brick_id, [rel] if rel else [])
            for i in (brick_id, *hit):
                self._parked.pop(i, None)
            parked = [i for i in hit if i in self.vault_bricks]
            for i in parked:
                self.vault_bricks[i]["residency"] = "TEXT_ONLY"
                for key in ("helios_brick_id", "last_mount_source", "state_kind"):
                    self.vault_bricks[i].pop(key, None)
            changed_threads = []
            for thr in self.threads.values():
                ids = list(thr.get("mounted_brick_ids") or [])
                if refs & set(ids) or thr.get("hot_brick_id") in refs:
                    thr["mounted_brick_ids"] = [i for i in ids if i not in refs]
                    thr["hot_brick_id"] = None if thr.get("hot_brick_id") in refs else thr.get("hot_brick_id")
                    changed_threads.append(copy.deepcopy(thr))
            for tid in self.threads:
                ids, gone = self._thread_files(tid)
                if refs & set(gone):
                    self._keep_thread_files(tid, ids, [r for r in gone if r not in refs])
            self._last_sync_fast_key = None
            self._last_sync_fast_res = None  # holds the beginning of every page
            self.bus_revision += 1
        left = {**not_clean, **second_try.forget_texts(self, names)}
        if not clean_audit(self.guardrails.audit_path, str(self.workspace_root), names, [*now, *old]):
            left["audit"] = f"commands in the record of what was allowed ({self.guardrails.audit_path})"
        asked = [a for a in self.pending_approvals.values() if a["status"] != "pending"]
        about_it = about(names, [*now, *old], [s for a in asked for s in strings(a.get("arguments"))])
        for a in asked:
            a["arguments"] = without(a.get("arguments"), about_it)
        self.event_journal.forget(names, [*now, *old])
        if also := sorted({f for d in now if len(d.strip()) >= 20 for f in self.shelf.with_text(d.strip())}):
            self.emit("notice", {"text": f"Undo also keeps {_some(also)}, with the whole text of {shown_name(title)} in it. If that has to go too, delete it in the list “Kept by Undo”."})
        if steps:
            self.emit("notice", {"text": f"Undo cannot take back {steps} {'step' if steps == 1 else 'steps'} on {shown_name(title)} any more: the text is forgotten.", "brick_id": brick_id})
        try:
            for thr in changed_threads:
                self.time_machine.save_thread(thr)
        except Exception as e:  # goes on with the rest: the more is gone the better
            left["threads"] = f"the saved conversations ({e})"
        answers = {i: self._drop_on_server(i) for i in (brick_id, *parked)}
        refused = {i for i, why in answers.items() if why}
        if not self._save_persisted_vault():
            left["vault"] = f"the list of taken-out files ({self.vault_path})"
        if not self.record.forget_files(_files_of(brick)):
            left["record"] = f"the record of needed files ({self.record.key_path})"
        sync_res = self._try_sync_kv_nonfatal()
        with self._lock:
            here = {b["id"] for b in self.active_bricks} | set(self.vault_bricks)
            in_use = {h for i, h in (*self._active_helios_ids.items(), *self._parked.items()) if i not in hit} | set(self._spares)
        if isinstance(self.adapter, HeliosAdapter):
            for i in here:  # versions that swarm lanes made: nobody holds them, and the file may stand in their fronts
                answers[i] = self._drop_on_server(i)
            with self.adapter._cache_lock:  # what is still there, whatever the answers were
                there = {h: key[0] for h, key in self.adapter._id_to_key.items() if h in before}
            refused = {h for h, i in there.items() if i == brick_id or i in here and h not in in_use}
        if not self._fronts.tidy():
            left["fronts"] = "saved beginnings of other bricks in the state folder"
        again = [str(m["title"]) for m in sync_res.get("brick_meta") or [] if m["id"] in hit and not m.get("cached")]
        self.emit("state_sync", {"reason": "kv_forget", "brick_id": brick_id, "bus_revision": self.bus_revision})
        with self._lock:
            self._forgotten_titles[brick_id] = title
            self._not_forgotten.update(dict.fromkeys(refused, brick_id))
        self.forget_left.note(brick_id, title, names, refs - {brick_id} | set(_files_of(brick)), [str(t["id"]) for t in changed_threads],
                              {place: words for place, words in left.items() if place not in ("aside", "other", "damaged")})
        busy = bool(refused) and not left and set(answers.values()) <= {"", "in use"}
        return self._forget_result(brick_id, again, sync_res, [*left.values()], busy=busy)

    def _renames(self) -> list[tuple[str, str]]:
        """(old name, new name) of files: renames that Studio followed, and moves by commands in the undo list."""
        return [*self.graph.renames(), *(pair for e in self.undo_stack for pair in (e["revert"].get("moved") or {}).items())]

    def _drop_on_server(self, handle: str, exact: bool = False) -> str:
        """Why the model server still holds this ("in use": a request needs it), or nothing. A text server holds nothing."""
        if not self._adapter_holds_kv():
            return ""
        try:
            res = self.adapter.evict_brick(handle, exact=True) if exact else self.adapter.evict_brick(handle)
        except Exception as e:
            return str(e) or type(e).__name__
        if not res.get("ok", True):
            return str(res.get("error") or f"the server answered {res.get('status')}")
        return "in use" if res.get("deferred") else ""

    def _finish_forgetting(self) -> None:
        """Try again what the model server still held after a Forget, and say so when it is gone."""
        with self._lock:
            waiting = dict(self._not_forgotten)
        for handle in waiting:
            why = self._drop_on_server(handle, exact=isinstance(self.adapter, HeliosAdapter))
            if not why:
                with self._lock:
                    self._not_forgotten.pop(handle, None)
            elif why != "in use":
                with self._lock:
                    self._told_not_forgotten.add(waiting[handle])
                break  # the server does not answer: do not wait for it once per version
        with self._lock:
            done = (set(waiting.values()) - set(self._not_forgotten.values())) & self._told_not_forgotten
            self._told_not_forgotten -= done
        self.forget_left.write()
        for brick_id in done:
            self.emit("notice", {"text": f"{self._forgotten_titles.get(brick_id, brick_id)} is forgotten on the model server too.", "brick_id": brick_id})

    def _forget_result(self, brick_id: str, again: list[str], sync_res: dict[str, Any], left: list[str], busy: bool = False) -> dict[str, Any]:
        with self._lock:
            title = self._forgotten_titles.get(brick_id, brick_id)
            if busy:  # an answer that is being written needs it; it goes with the next question
                pass
            elif versions := sum(b == brick_id for b in self._not_forgotten.values()):
                self._told_not_forgotten.add(brick_id)
                self.forget_left.write()
                left = [*left, f"{versions} version(s) on the model server, which are tried again with every question"]
        res = {
            "ok": not left, "forgotten": title, "read_again": again, "sync": sync_res, "left": left,
            "stays": "Recorded turns keep the text of files that were loaded when a question was asked.",
            **({"soon": "The model server lets go of the text when the answer that is being written has ended."} if busy else {}),
        }
        if left:
            res["error"] = f"{title} is out of the deck but not fully forgotten. Its text may still be in: {'; '.join(left)}."
            if brick_id in self.forget_left.left:
                res["error"] += " What could not be written is tried again with every question."
            self.emit("notice", {"text": res["error"], "brick_id": brick_id, "level": "warning"})
        return res

    def about_the_project(self, view: CallerView, tid: str, shown: Collection[str], search: str = "mem.search", read: str = "read_workspace_file") -> tuple[list[str], set[str]]:
        """(lines for the model, the files they name): that there is a project, how much of it the model sees, and what the search for the first question found."""
        key = repr((view, self.guardrails.get_policy()))
        seen, files = self._size_of_project.get(tid) or ("", 0)
        if seen != key:  # counted once for a conversation: with thousands of files it takes a second
            with self.guardrails.one_look():
                files = sum(self.is_path_visible_in_view(rel, view) for rel in self._files_on_disk())
            self._size_of_project[tid] = (key, files)
        lines = [by_search.the_project(self.workspace_root.name, files, len(shown), search, read)] if files else []
        first = dict(self._found_for.get(tid) or {})
        for part in ("next", "not_read"):
            first[part] = [f for f in first.get(part) or () if f not in shown and self.is_path_visible_in_view(f, view)]
        if left := by_search.for_the_model(first, shown, read):
            lines.append(left)
        return lines, {*first["next"], *first["not_read"]}

    def _search_for(self, question: str, tid: str, view: CallerView, health: Mapping[str, Any]) -> Optional[dict[str, Any]]:
        """The first question of a conversation loads the files that the search finds, if the person has switched that on (`found_files`)."""
        how = str(self.config_store.get(by_search.SETTING))
        if how == "off" or not self._adapter_holds_kv() or self.threads[tid].get("turns"):
            return None
        self._found_for[tid] = by_search.load_for(self, question, view, health, how)
        return self._found_for[tid]

    def _build_live_os_memory_table(self, eff_view: CallerView, active: Sequence[Mapping[str, Any]]) -> str:
        """Compact live OS residency table prepended to T0 so the agent knows VRAM, RAM Warm & Graph state.

        `active`: the loaded bricks that this view may see, without the map of names."""
        with self._lock:
            vault = self.filter_bricks_for_view(list(self.vault_bricks.values()), eff_view, include_auto_t0=False)
        ram_warm = [b for b in vault if b.get("residency") in ("RAM_WARM", "NVME_COLD")]
        lines = ["### LIVE KV-GRAPHRAG OS MEMORY TABLE"]
        def _items(bricks: Sequence[Mapping[str, Any]]) -> str:
            return "; ".join(
                f"{b['id']} ({shown_name(b.get('file') or b.get('title'))}{', only ' + str(b.get('slice_label')) if b.get('kind') == 'subdoc' else ''}, "
                f"{int(b.get('tokens') or 0)}t, {b.get('tier', 'T1')})"
                for b in bricks
            )

        lines.append("VRAM_ACTIVE: " + (_items([b for b in active if b.get("residency") == "VRAM_ACTIVE"]) or "(none)"))
        as_text = [b for b in active if b.get("residency") != "VRAM_ACTIVE"]
        if as_text:
            lines.append("TEXT_ONLY (mounted, sent as prompt text): " + _items(as_text))
        gone = [
            str(b.get("title") if b.get("kind") == "subdoc" else b.get("file") or b.get("title") or b["id"])
            for b in vault if b.get("kind") != "tool_output" and not b.get("aside") and not b.get("fetched")
        ]
        if ready := [str(b["file"]) for b in vault if b.get("fetched") and b.get("file") and not b.get("aside")]:
            lines.append(fetched.ready_line(ready))
        if gone:
            lines.append(
                "TAKEN_OUT (not in your context, their text cannot be read now; earlier replies about them may be out of date): "
                + "; ".join(map(shown_name, gone[-24:])) + (f"; and {len(gone) - 24} more, taken out earlier" if len(gone) > 24 else "")
            )
        if aside := self.files_aside(eff_view):
            lines.append(full_card.put_aside_line(aside))
        lines += self.about_the_project(eff_view, str(getattr(self._chat_ctx, "thread_id", None)), {f for b in active for f in _files_of(b)})[0]
        if ram_warm:
            rw_items = [
                f"{b['id']} ({shown_name(b.get('file') or b.get('title'))}, {int(b.get('tokens') or 0)}t, {b.get('residency')})"
                for b in ram_warm
            ]
            lines.append("RAM_WARM (0 attn tok, ~ms reload): " + "; ".join(rw_items))
        else:
            lines.append("RAM_WARM (0 attn tok): (empty)")
        lines.append(
            f"W0_WORKING_MEMORY: rev {self.working_memory.revision} ({self.working_memory.snapshot()['tokens']}t) · "
            "Tools: mem.search | catalog.query | kv.update_memory(ops) | kv.commit_turn(turn_summary, keep_facts, ruled_out, open_questions, brick_ops)"
        )
        return "\n".join(lines) + "\n\n"

    def _in_front_of_the_model(self) -> set[str]:
        """The files that a note rests on which a model of the open conversation writes now."""
        return self._rests_on_now.get(self.active_thread_id, set()) | {f for b in list(self.active_bricks) for f in _files_of(b)}

    def _notes_may_rest_on(self, files: Collection[str]) -> bool:
        return self.active_thread_id in self.threads and self._may_rest_on(files, self.model_view())

    def _hold_notes(self) -> None:
        """A note that rests on a file which was hidden since is not for a model any more, or is again."""
        if self.working_memory.left_out() != self._notes_left_out and any(b.get("id") == "w0_working_memory" for b in self.active_bricks):
            self._sync_w0_brick()

    def _sync_w0_brick(self, drop_empty: bool = False) -> None:
        """The piece with the working memory gets the text that the board has now. `drop_empty`: an empty board has no piece, because
        another conversation is open now and the notes of the last one are not for it."""
        self._notes_left_out = self.working_memory.left_out()
        snap = self.working_memory.snapshot()
        md, toks = str(snap["markdown"] or ""), int(snap["tokens"] or 0)
        if drop_empty and self.working_memory.is_empty():
            with self._lock:
                if any(b.get("id") == "w0_working_memory" for b in self.active_bricks):
                    self.active_bricks = [b for b in self.active_bricks if b.get("id") != "w0_working_memory"]
                    self._pending_patch_ids.discard("w0_working_memory")
                    self.bus_revision += 1
            return
        with self._lock:
            prev_hid = self._active_helios_ids.get("w0_working_memory")
            existing = next((b for b in self.active_bricks if b.get("id") == "w0_working_memory"), None)
            w0_brick = {
                "id": "w0_working_memory",
                "entity_id": "w0_working_memory",
                "title": "Working Memory (W0)",
                "file": None,
                "tier": "W0",
                "kind": "working_memory",
                "rev": snap["revision"],
                "pinned": True,
                "residency": "VRAM_ACTIVE" if prev_hid and self._adapter_holds_kv() else "TEXT_ONLY",
                "tokens": max(64, toks),
                "content": md,
                "content_hash": _content_hash(md),
                "tags": ["working_memory", "w0"],
                "from_files": self.working_memory.files_behind(without=self._notes_left_out),
            }
            if existing is not None:
                self.active_bricks = [w0_brick if b.get("id") == "w0_working_memory" else b for b in self.active_bricks]
            else:
                self.active_bricks.append(w0_brick)
            self._ensure_t0_anchor_if_needed()
            self.active_bricks = self._order_bricks_by_laws(self.active_bricks)
            self._pending_patch_ids.add("w0_working_memory")
            self.bus_revision += 1

        if prev_hid and hasattr(self.adapter, "invalidate_cache_ids"):
            try:
                self.adapter.invalidate_cache_ids([prev_hid])  # type: ignore[attr-defined]
            except Exception:
                pass

    def update_working_memory(
        self,
        ops: Sequence[Mapping[str, Any]],
        *,
        actor: str = "agent",
    ) -> dict[str, Any]:
        """Atomically edit the `W0` self-editing working-memory KV brick and invalidate ONLY `w0_working_memory`."""
        t0 = time.perf_counter()
        diff = self.working_memory.apply_ops(ops, () if actor == "human" else None)
        if actor != "human":
            diff["snapshot"] = self.working_memory.for_model(diff["snapshot"])
        self._sync_w0_brick()

        diff["extract_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        diff["brick_id"] = "w0_working_memory"
        self.emit("memory_diff", diff)
        self.emit("state_sync", {"reason": "working_memory_updated", "revision": diff["revision"]})
        return diff

    def commit_turn(
        self,
        *,
        turn_index: int = 1,
        turn_summary: str = "",
        keep_facts: Sequence[Any] = (),
        ruled_out: Sequence[Any] = (),
        open_questions: Sequence[Any] = (),
        call_graph_links: Sequence[Any] = (),
        brick_ops: Optional[Mapping[str, Any]] = None,
        raw_turn_tokens: int = 0,
        authored_by: str = "model",
        source: str = "",
        actor: str = "agent",
    ) -> dict[str, Any]:
        """Atomic Model-Authored Turn Micro-Compact handoff (`kv.commit_turn` / `<kv_commit>`)."""
        t0 = time.perf_counter()
        diff = self.working_memory.commit_turn_capsule(
            turn_index=turn_index,
            turn_summary=turn_summary,
            keep_facts=keep_facts,
            ruled_out=ruled_out,
            open_questions=open_questions,
            call_graph_links=call_graph_links,
            raw_turn_tokens=raw_turn_tokens,
            authored_by=authored_by,
            source=source,
        )
        if actor != "human":
            diff["snapshot"] = self.working_memory.for_model(diff["snapshot"])
        self._sync_w0_brick()

        applied_brick_ops: dict[str, Any] = {}
        if isinstance(brick_ops, Mapping) and (self.autonomous_kv_os or actor == "human"):
            off_ids = [str(x).strip() for x in (brick_ops.get("offload_ram") or []) if str(x).strip()]
            if off_ids:
                try:
                    applied_brick_ops["offload_ram"] = self.apply_ids(
                        action="offload", ids=off_ids, target="ram", actor=actor
                    )
                except Exception as exc:
                    applied_brick_ops["offload_ram"] = {"ok": False, "error": str(exc)}
            mt_ids = [str(x).strip() for x in (brick_ops.get("mount") or []) if str(x).strip()]
            if mt_ids:
                try:
                    applied_brick_ops["mount"] = self.apply_ids(
                        action="mount", ids=mt_ids, tier="T1", actor=actor
                    )
                except Exception as exc:
                    applied_brick_ops["mount"] = {"ok": False, "error": str(exc)}
            ev_ids = [str(x).strip() for x in (brick_ops.get("evict") or []) if str(x).strip()]
            if ev_ids:
                try:
                    applied_brick_ops["evict"] = self.apply_ids(
                        action="evict", ids=ev_ids, actor=actor
                    )
                except Exception as exc:
                    applied_brick_ops["evict"] = {"ok": False, "error": str(exc)}

        diff["extract_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        diff["brick_id"] = "w0_working_memory"
        if applied_brick_ops:
            diff["brick_ops_applied"] = applied_brick_ops
        self.emit("memory_diff", diff)
        self.emit("state_sync", {"reason": "turn_committed", "revision": diff["revision"], "turn_index": turn_index})
        return diff

    def _adapter_holds_kv(self) -> bool:
        """True only when the backend stores KV pages. A text backend replays mounted files as prompt text."""
        declared = getattr(self.adapter, "supports_kv_bricks", None)
        if declared is not None:
            return bool(declared)
        return infer_backend_capability(self.adapter).native_kv_bricks

    def _brick_rev_for(self, brick_id: str, content: str, prior: Optional[Mapping[str, Any]] = None) -> int:
        """Revision for `content` in `brick_id`: kept when the text is unchanged, otherwise a number never used before.

        The ledger outlives eviction and undo, so an old revision can never match newer text. Call under `_lock`.
        """
        chash = _content_hash(content)
        rev, seen = self._brick_rev_ledger.get(brick_id, (0, None))
        if prior is not None:
            prior_rev, prior_hash = int(prior.get("rev") or 1), _content_hash(str(prior.get("content") or ""))
            if prior_rev >= rev:
                rev, seen = prior_rev, prior_hash
            if prior_hash == chash:
                self._brick_rev_ledger[brick_id] = (rev, seen)
                return prior_rev
        if seen != chash:
            rev += 1
        self._brick_rev_ledger[brick_id] = (rev, chash)
        return rev

    def _order_bricks_by_laws(self, bricks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Enforce T0 first, W0 Working Memory right after T0, T1 & T3 middle, T2 Hot Dock LAST (Engine Law #8)."""
        t0 = [b for b in bricks if b.get("tier") == "T0"]
        w0 = [b for b in bricks if b.get("tier") == "W0"]
        t1 = [b for b in bricks if b.get("tier") == "T1"]
        t3 = [b for b in bricks if b.get("tier") == "T3"]
        t2 = [b for b in bricks if b.get("tier") == "T2"]
        other = [b for b in bricks if b.get("tier") not in ("T0", "W0", "T1", "T2", "T3")]
        return t0 + w0 + t1 + other + t3 + t2

    def mount_file(
        self,
        rel_path: str,
        tier: str = "T1",
        actor: str = "human",
        insert_index: Optional[int] = None,
        view: Optional[CallerView] = None,
        content_override: Optional[str] = None,
        slice_meta: Optional[Mapping[str, Any]] = None,
        by: str = "",
    ) -> dict[str, Any]:
        """`by`: who loads it, if not the person (see `fetched.py`): such a file leaves a full card first."""
        eff_view = self.resolve_view(view, actor=actor)
        try:
            resolved, rel_posix, _ = self.guardrails.check_file_access(rel_path, op="mount", actor=eff_view.principal)
        except AccessDeniedByGuardrail:
            if eff_view.principal == "agent":
                raise FileNotFoundError("File not found")
            raise
        if not resolved.exists() and (now := self.graph.path_now(rel_posix)):  # a conversation remembers its files by path
            try:
                resolved, rel_posix, _ = self.guardrails.check_file_access(now, op="mount", actor=eff_view.principal)
            except AccessDeniedByGuardrail:
                raise FileNotFoundError("File not found" if eff_view.principal == "agent" else f"File not found: {rel_posix}") from None
        if not resolved.exists() or not resolved.is_file():
            raise FileNotFoundError("File not found" if eff_view.principal == "agent" else f"File not found: {rel_posix}")
        try:
            text, rel_posix, _, _ = self.text_for_model(rel_posix, actor=eff_view.principal)
        except AccessDeniedByGuardrail:
            if eff_view.principal == "agent":
                raise FileNotFoundError("File not found")
            raise
        if not self.is_path_visible_in_view(rel_posix, eff_view, content=text):
            self.guardrails.record_audit("file_mount", eff_view.principal, rel_posix, "deny", "Hidden in caller view")
            if eff_view.principal == "agent":
                raise FileNotFoundError("File not found")
            raise AccessDeniedByGuardrail(rel_posix, "Hidden in caller view", actor=eff_view.principal, mode="deny")
        ent = self.index_file(rel_posix, text)
        try:
            self.guardrails.check_entity_access(ent, op="mount", actor=eff_view.principal, extra_deny_tags=eff_view.extra_deny_tags)
        except AccessDeniedByGuardrail:
            if eff_view.principal == "agent":
                raise FileNotFoundError("File not found")
            raise

        is_sliced = content_override is not None and bool(str(content_override).strip())
        brick_text = str(content_override) if is_sliced else text
        slice_info = copy.deepcopy(dict(slice_meta)) if (is_sliced and isinstance(slice_meta, Mapping)) else None
        name = self._cut_path(rel_posix)
        cut_out: list[dict[str, Any]] = []
        if self._cuts.touches(name):
            after = self._after_cuts(name, self._whole_text(name))
            if is_sliced and brick_text not in text:
                raise cuts.CutUnclear(rel_posix, "this part of the file was put together by other means, and something was cut out of the file")
            cut_out = [] if is_sliced else after.spans()

        with self._lock:
            self._push_undo(
                "kv_mount",
                f"Mounted {rel_posix} ({tier})",
                {"active_bricks": [bf.copy_of(b) for b in self.active_bricks], "vault_bricks": bf.copy_of(self.vault_bricks)},
            )
            if tier == "T2":
                for b in self.active_bricks:
                    if b.get("tier") == "T2":
                        b["tier"] = "T1"
            if not is_sliced and self._cuts.touches(name):  # the text may have been read before a cut that was made since
                after = self._after_cuts(name, self._whole_text(name))
                brick_text, cut_out = after.text, after.spans()
            existing = next((b for b in self.active_bricks if b["id"] == ent["id"]), None) or self._brick_for_whole_file(rel_posix)
            if existing and existing.get("kind") == "subdoc" and self._cuts.touches(name):
                existing = None  # a part of a file with a cut stays a brick of its own
            prior = existing or self.vault_bricks.get(ent["id"])
            new_rev = self._brick_rev_for(existing["id"] if existing else ent["id"], brick_text, prior)
            # A cut that is not on the list, for example one made while the list was damaged, comes back here. Say so.
            restored_chars = 0
            if prior and not cut_out and _content_hash(str(prior.get("content") or "")) != _content_hash(brick_text):
                restored_chars = sum(int(r.get("chars") or 0) for r in prior.get("excised_ranges") or [])
            if existing:
                self._now_the_whole_file(existing, rel_posix)
                self._new_text(
                    existing, brick_text, rev=new_rev, excised_ranges=cut_out, tier=tier, full_content_hash=_content_hash(text),
                    residency="TEXT_ONLY", sliced=is_sliced, cut_here_only=False,
                )
                if slice_info is not None:
                    existing["slice_meta"] = slice_info
                else:
                    existing.pop("slice_meta", None)
                brick = existing
                if eff_view.principal == "human" and not by:
                    brick.pop("fetched", None)  # the person wants it too, so it stays like all their files
            else:
                own = prior is not None and prior.get("aside") and not prior.get("fetched")  # the person's, it only had to leave a full card
                brick = {
                    "id": ent["id"],
                    "entity_id": ent["id"],
                    "title": resolved.name,
                    "file": rel_posix,
                    "tier": tier,
                    "kind": "file",
                    "residency": "TEXT_ONLY",
                    "rev": new_rev,
                    "pinned": False,
                    "tokens": max(64, estimate_tokens(brick_text)),
                    "content": brick_text,
                    "content_hash": _content_hash(brick_text),
                    "full_content_hash": _content_hash(text),
                    "sliced": is_sliced,
                    "tags": list(ent.get("tags") or []),
                    "excised_ranges": cut_out,
                }
                if by and not own:
                    brick["fetched"], brick["why"] = by, whole_or_part.because(self, int(brick["tokens"]), True)
                if slice_info is not None:
                    brick["slice_meta"] = slice_info
                if insert_index is not None and tier == "T1":
                    idx = max(0, min(len(self.active_bricks), int(insert_index)))
                    self.active_bricks.insert(idx, brick)
                else:
                    self.active_bricks.append(brick)
                self.vault_bricks.pop(brick["id"], None)
            self._touch([brick["id"]])
            brick.pop("file_range", None)
            if is_sliced and text.count(brick_text) == 1:
                after = self._cuts.apply(name, self._whole_text(name))
                at = after.text.find(brick_text)
                if at >= 0:
                    brick.update(file_range=list(after.in_file(at, at + len(brick_text))), file_hash=_content_hash(self._whole_text(name)))
            self._renew_file_bricks(rel_posix, text, but=str(brick["id"]))  # the file may have changed outside Studio
            self.active_bricks = self._order_bricks_by_laws(self.active_bricks)
            self.bus_revision += 1
            self._update_active_lens_membership()

        if self.pilots is not None and eff_view.principal == "human" and not (self.deck and self.deck._still):  # not when a deck is put back
            self.pilots.person_loads(str(brick["id"]))
        self._save_persisted_vault()
        sync_res = self._try_sync_kv_nonfatal()
        mount_receipt: Optional[dict[str, Any]] = None
        ordered_meta = list(sync_res.get("brick_meta") or []) if isinstance(sync_res, dict) else []
        if not ordered_meta:
            with self._lock:
                ordered_meta = self._order_bricks_by_laws(list(self.active_bricks))
        slot_idx = next((i for i, m in enumerate(ordered_meta) if m.get("id") == brick["id"]), -1)
        if slot_idx >= 0:
            front_items = ordered_meta[:slot_idx]
            back_items = ordered_meta[slot_idx + 1 :]
            target_item = ordered_meta[slot_idx]
            front_tokens = sum(int(m.get("tokens") or 0) for m in front_items)
            back_tokens = sum(int(m.get("tokens") or 0) for m in back_items)
            target_tokens = int(target_item.get("tokens") or brick.get("tokens") or 0)
            mount_receipt = {
                "action": "mount",
                "mutation_action": "mount",
                "brick_id": brick["id"],
                "title": str(brick.get("title") or Path(rel_posix).name),
                "file": rel_posix,
                "rev": int(brick.get("rev", 1)),
                "slot_index": slot_idx,
                "slot_num": slot_idx + 1,
                "total_bricks": len(ordered_meta),
                "front_ids": [m.get("id") for m in front_items],
                "back_ids": [m.get("id") for m in back_items],
                "front_count": len(front_items),
                "front_tokens": front_tokens,
                "front_untouched_tokens": front_tokens,
                "back_count": len(back_items),
                "back_tokens": back_tokens,
                "back_untouched_tokens": back_tokens,
                "target_tokens": target_tokens,
                "patched_tokens": target_tokens,
                "untouched_count": len(front_items) + len(back_items),
                "untouched_tokens": front_tokens + back_tokens,
                "recompiled_count": int(sync_res.get("compiled_count", 1)),
                "patch_extract_ms": max(float(sync_res.get("extract_total_ms") or 0.0), float(sync_res.get("compile_wall_ms") or 0.0)),
                "compose_ms": round(float(sync_res.get("compose_ms") or 0.0), 2) if isinstance(sync_res, dict) else 0.0,
                "shared_pages_reused": int(sync_res.get("shared_pages_reused") or 0) if isinstance(sync_res, dict) else 0,
                "allocated_pages": int(sync_res.get("allocated_pages") or 0) if isinstance(sync_res, dict) else 0,
                "view_cache_hit": bool(sync_res.get("view_cache_hit", False)) if isinstance(sync_res, dict) else False,
                "is_mid_bus": len(front_items) > 0 and len(back_items) > 0,
                "bus_revision": self.bus_revision,
                "ts": round(time.time(), 3),
            }
            with self._lock:
                self.last_bus_mutation = copy.deepcopy(mount_receipt)
        self.emit("state_sync", {"reason": "kv_mount", "brick_id": brick["id"], "bus_revision": self.bus_revision})
        notice = ""
        if eff_view.principal == "human" and (tag := without_effect(text, self.guardrails.denied_tags(), rel_posix)):
            notice = (
                f"Near its beginning {rel_posix} says \"{tag}\", but not as a tag that Studio knows, so models can read the file. "
                f"To hide it, put three lines at the very top: --- / tags: [{tag}] / ---"
            )
            self.emit("notice", {"text": notice, "file": rel_posix})
        elif eff_view.principal == "human" and not self.model_may_see(rel_posix, content=text):
            notice = f"{rel_posix} is on the deck, but a rule, lock or tag hides it, so the model does not get it."
            self.emit("notice", {"text": notice, "file": rel_posix, "quiet": True})
        return self._numbers_only({
            "ok": True,
            **({"notice": notice} if notice else {}),
            "brick": brick,
            "sync": sync_res,
            "mid_bus_receipt": mount_receipt,
            "restored_excised_chars": restored_chars,
            "cuts_kept": {"count": len(cut_out), "chars": sum(r["chars"] for r in cut_out)},
        }, eff_view.principal)

    @staticmethod
    def _extract_json_slice(doc: Any, slice_key: str) -> tuple[Any, str]:
        """Locate a specific task/arm/key inside a large JSON benchmark receipt without truncating the file."""
        key = str(slice_key or "").strip()
        if not key:
            raise ValueError("slice_key is required for JSON sub-document extraction")
        if isinstance(doc, dict):
            # 1. Direct top-level key
            if key in doc:
                return doc[key], key
            # 2. Nested list of tasks/details/records/per_qa/repos/arms matching task_id/id/repo/arm/name
            for list_key in ("tasks", "details", "records", "per_qa", "qa_results", "repos", "arms", "results"):
                arr = doc.get(list_key)
                if isinstance(arr, list):
                    # Exact match first
                    for item in arr:
                        if isinstance(item, dict):
                            for id_field in ("task_id", "id", "arm", "repo", "name", "instance_id"):
                                val = item.get(id_field)
                                if val is not None and str(val) == key:
                                    return item, f"{list_key}[{id_field}={val}]"
                    # Substring match second (e.g. "django-17087" matching "django__django-17087")
                    low_k = key.lower()
                    for item in arr:
                        if isinstance(item, dict):
                            for id_field in ("task_id", "id", "arm", "repo", "name", "instance_id"):
                                val = item.get(id_field)
                                if val is not None and low_k in str(val).lower():
                                    return item, f"{list_key}[{id_field}={val}]"
            # 3. Nested dict (`summary`, `arms`)
            for dict_key in ("summary", "arms"):
                sub = doc.get(dict_key)
                if isinstance(sub, dict):
                    if key in sub:
                        return sub[key], f"{dict_key}.{key}"
                    low_k = key.lower()
                    for sk, sv in sub.items():
                        if low_k in str(sk).lower():
                            return sv, f"{dict_key}.{sk}"
        elif isinstance(doc, list):
            if key.isdigit() and 0 <= int(key) < len(doc):
                return doc[int(key)], f"[{key}]"
            low_k = key.lower()
            for idx, item in enumerate(doc):
                if isinstance(item, dict):
                    for id_field in ("task_id", "id", "arm", "repo", "name", "instance_id"):
                        val = item.get(id_field)
                        if val is not None and (str(val) == key or low_k in str(val).lower()):
                            return item, f"[{idx}:{val}]"
        raise KeyError(f"Slice '{key}' not found in JSON document")

    def _slice_of(
        self, rel_posix: str, raw_text: str, slice_key: Optional[str], start_char: Optional[int], end_char: Optional[int],
        by_place: bool = False,
    ) -> tuple[str, str, bool, Optional[tuple[int, int]]]:
        """A part of a file: its text, its label, whether it was clipped, and from where to where it goes, if that can be said.

        `by_place`: something was cut out of this file. Then the label says the place and never the word that was asked for.
        """
        c0 = c1 = None
        if slice_key is not None and str(slice_key).strip():
            skey = str(slice_key).strip()
            if Path(rel_posix).suffix.lower() == ".json":
                if by_place:
                    raise cuts.CutPartRefused(rel_posix, "something was cut out of this file, so single parts of its JSON cannot be loaded")
                doc = json.loads(raw_text)
                extracted, resolved_label = self._extract_json_slice(doc, skey)
                slice_body = json.dumps(extracted, indent=2, ensure_ascii=False)
                slice_label = resolved_label
            else:
                # Line/section match for non-JSON files
                idx = raw_text.lower().find(skey.lower())
                if idx < 0:
                    raise KeyError(f"Slice '{skey}' not found in {rel_posix}")
                c0 = max(0, idx - 400)
                c1 = min(len(raw_text), idx + 16_000)
                slice_body = raw_text[c0:c1]
                slice_label = f"chars:{c0}..{c1}" if by_place else f"{skey}@{c0}..{c1}"
        elif start_char is not None or end_char is not None:
            c0 = max(0, int(start_char or 0))
            c1 = min(len(raw_text), int(end_char) if end_char is not None else min(len(raw_text), c0 + 32_000))
            if c1 <= c0:
                raise ValueError(f"Invalid subdoc char range: {c0}..{c1}")
            slice_body = raw_text[c0:c1]
            slice_label = f"chars:{c0}..{c1}"
        else:
            raise ValueError("mount_subdoc requires either slice_key or start_char/end_char")

        clipped = False
        if MAX_SUBDOC_OUTPUT_CHARS is not None and len(slice_body) > MAX_SUBDOC_OUTPUT_CHARS:
            c1 = c0 + MAX_SUBDOC_OUTPUT_CHARS if c0 is not None else None
            slice_body = slice_body[:MAX_SUBDOC_OUTPUT_CHARS] + f"\n... [subdoc slice clipped at {MAX_SUBDOC_OUTPUT_CHARS:,} chars]\n"
            clipped = True
        return slice_body, slice_label, clipped, None if c0 is None or c1 is None else (c0, c1)

    @staticmethod
    def _asked_part(part: Mapping[str, Any]) -> dict[str, Any]:
        """What was asked for when this part was loaded. Parts saved by an older version only have their label."""
        if isinstance(part.get("asked"), Mapping):
            return {k: part["asked"].get(k) for k in ("slice_key", "start_char", "end_char")}
        chars = re.fullmatch(r"chars:(\d+)\.\.(\d+)", str(part.get("slice_label") or ""))
        if chars:
            return {"slice_key": None, "start_char": int(chars[1]), "end_char": int(chars[2])}
        return {"slice_key": part.get("slice_key"), "start_char": None, "end_char": None}

    def _renew_file_bricks(self, rel_posix: str, text: Optional[str], but: str = "") -> list[str]:
        """The file has a new text (None: it is gone). Whatever else Studio keeps of it gets the new text or leaves.

        That is every loaded part, the file or a part among the taken-out bricks, and the parts in the graph. `but` is the
        brick that has the new text already. A part is cut out of the new text by what was asked for; one that is not
        there any more leaves. A brick with a cut is never written over: it stays when nothing but the cut tells it from
        the new text, else it leaves, and putting it back says why. Returns the ids of the bricks that left the deck.
        What the server holds of them goes at the next sync.
        """
        name = self._cut_path(rel_posix)
        listed = text is not None and self._cuts.touches(name)
        new_parts: dict[str, Optional[dict[str, Any]]] = {}

        def part(sub_id: str, asked: Mapping[str, Any]) -> Optional[dict[str, Any]]:
            if sub_id not in new_parts:
                try:
                    body, label, _, chars = self._slice_of(rel_posix, text or "", **asked)
                    new_parts[sub_id] = {
                        "content": f"### BRICK: {shown_name(rel_posix)} [{shown_name(label)}]\n{body}\n", "slice_label": label, "title": f"{Path(rel_posix).name} [{label}]",
                        **({"file_range": list(chars), "file_hash": _content_hash(text or "")} if chars else {}),
                    }
                except (KeyError, ValueError):
                    new_parts[sub_id] = None
            return new_parts[sub_id]

        def renew(b: dict[str, Any]) -> bool:
            if listed:  # always from the file on disk, by the list of cuts
                try:
                    new = self._made_anew(b)
                except Exception:
                    return False
                if b.get("cut_here_only") and not new["gaps"]:
                    return self._same_but_for_cuts(str(b.get("content") or ""), new["content"])
                self._put_anew(b, new)
                return True
            new = {"content": text} if text is not None and not b.get("sliced") else None
            if b.get("kind") == "subdoc":
                ent = self.graph.entities.get(str(b["id"]))  # one that was put back by its number does not know its place itself
                new = part(str(b["id"]), self._asked_part({**(ent.meta if ent else {}), **b}))
            if new is None:
                return False
            if b.get("excised_ranges"):
                return self._same_but_for_cuts(str(b.get("content") or ""), new["content"])
            self._put_anew(b, {**new, "gaps": []})
            return True

        with self._lock:
            gone = []
            for b in [b for b in self.active_bricks if b["id"] != but and self._is_text_of(b, rel_posix)]:
                if b.get("kind") != "subdoc" and text is not None:
                    continue
                before = b.get("content")
                if not renew(b):
                    gone.append(str(b["id"]))
                    if b.get("excised_ranges") and text is not None:
                        self.vault_bricks[str(b["id"])] = self._cut_and_changed(b)
                elif b["content"] != before:
                    self._pending_patch_ids.add(b["id"])
            self.active_bricks = [b for b in self.active_bricks if b["id"] not in gone]
            for i, b in list(self.vault_bricks.items()):
                if b.get("cut_and_changed") or not self._is_text_of(b, rel_posix):
                    continue
                before = b.get("content")
                if not renew(b):
                    self._parked.pop(i, None)
                    if b.get("excised_ranges") and text is not None:
                        self.vault_bricks[i] = self._cut_and_changed(b)
                    else:
                        self.vault_bricks.pop(i)
                elif b["content"] != before:  # what the server and its memory hold is the old text
                    b["residency"] = "TEXT_ONLY"
                    b.pop("helios_brick_id", None)
                    self._parked.pop(i, None)
            changed = False
            with self.graph._lock:
                for ent in list(self.graph.entities.values()):
                    if ent.kind != "subdoc" or ent.uri != f"file://{rel_posix}":
                        continue
                    new = None if listed else part(ent.id, self._asked_part(ent.meta))
                    if listed and self._asked_part(ent.meta)["slice_key"] is None:
                        ent.content = ""  # made from the file when it is asked for
                    elif new is None:
                        self.graph.entities.pop(ent.id, None)
                        self.graph.edges = [e for e in self.graph.edges if ent.id not in (e.from_id, e.to_id)]
                    else:
                        ent.content, ent.title = new["content"], new["title"]
                        ent.meta.update({k: new[k] for k in ("slice_label", "file_range", "file_hash") if k in new})
                        self.graph.entities.touch(ent.id)
                    changed = True
                if changed and self.graph.auto_persist:
                    self.graph.save_graph()
        return gone

    @staticmethod
    def _same_but_for_cuts(with_cuts: str, text: str) -> bool:
        """Whether a text with cuts is this text, apart from what was cut out. Each mark says how long that was."""
        at = 0
        pieces = _MARK.split(with_cuts)
        for n, piece in enumerate(pieces):
            if n % 2:
                at += int(piece)
            elif text[at : at + len(piece)] != piece:
                return False
            else:
                at += len(piece)
        return at == len(text)

    @staticmethod
    def _cut_and_changed(brick: Mapping[str, Any]) -> dict[str, Any]:
        """What stays of a brick whose file changed after something was cut out of it: its name, and no text at all."""
        kept = {k: brick[k] for k in ("id", "entity_id", "title", "file", "source_file", "kind", "rev", "pinned", "tags") if k in brick}
        return {**kept, "tier": "T4", "residency": "TEXT_ONLY", "content": "", "tokens": 0, "cut_and_changed": True}

    def _now_the_whole_file(self, brick: dict[str, Any], rel_posix: str) -> None:
        """A part that took over the text of the whole file is that file from now on, with the number of the file."""
        if brick.get("kind") == "subdoc":
            number = str(self.graph.ensure_file_entity(rel_posix)["id"])
            for held in (self.brick_page_map, self._cuts_held, self._active_brick_keys):
                held.pop(brick["id"], None)
            self._pending_patch_ids.discard(brick["id"])
            self.vault_bricks.pop(number, None)
            brick.update(id=number, entity_id=number, kind="file", title=Path(rel_posix).name)
            for key in ("slice_key", "slice_label", "source_chars", "asked"):
                brick.pop(key, None)

    def load_together(self, files: Sequence[str | tuple[str, int, int]], view: CallerView, label: str, by: str = "") -> list[str | tuple[str, int, int]]:
        """Load these files, or a part of one (name, first character, last), as one step that one Undo takes back, also when an error ends it half
        way. A file that is gone, hidden or unreadable by now is left out; what comes back is loaded. Nothing is compiled yet."""
        with self._lock:
            before = {"active_bricks": [bf.copy_of(b) for b in self.active_bricks], "vault_bricks": bf.copy_of(self.vault_bricks)}
        had = [b["id"] for b in before["active_bricks"]]
        done: list[str | tuple[str, int, int]] = []
        quiet, self._doing.quiet = getattr(self._doing, "quiet", False), True
        try:
            with self.defer_kv_sync(), self.graph.many_files():
                for what in files:
                    with contextlib.suppress(OSError, ValueError, AccessDeniedByGuardrail, cuts.CutUnclear):
                        if isinstance(what, str):
                            self.mount_file(what, actor=view.principal, view=view, by=by)
                        else:
                            self.mount_subdoc(what[0], start_char=what[1], end_char=what[2], actor=view.principal, view=view, by=by)
                        done.append(what)
        finally:
            self._doing.quiet = quiet
            if [b["id"] for b in self.active_bricks] != had:
                self._push_undo("kv_mount", label, before)
                self._note_deck()
                self.emit("state_sync", {"reason": "files_loaded", "bus_revision": self.bus_revision})
        return done

    def mount_subdoc(
        self,
        rel_path: str,
        slice_key: Optional[str] = None,
        start_char: Optional[int] = None,
        end_char: Optional[int] = None,
        tier: str = "T1",
        actor: str = "human",
        view: Optional[CallerView] = None,
        by: str = "",
    ) -> dict[str, Any]:
        """Mount a targeted slice (`slice_key` in JSON or char range) from a large file (>80 KB) as `kind='subdoc'`."""
        resolved, rel_posix, _ = self.guardrails.check_file_access(rel_path, op="mount", actor=actor)
        if not resolved.exists() or not resolved.is_file():
            raise FileNotFoundError(f"File not found: {rel_posix}")
        raw_text, rel_posix, _, _ = self.text_for_model(rel_posix, actor=actor, max_bytes=MAX_SUBDOC_READ_BYTES)
        if actor == "agent" and not self.model_may_see(rel_posix, view, content=raw_text):
            raise FileNotFoundError("File not found")
        source_size = len(raw_text)
        name = self._cut_path(rel_posix)
        whole, after = self._look_once(name, {})
        by_place = bool(after.gaps)
        asked = {"slice_key": slice_key if str(slice_key or "").strip() else None, "start_char": start_char, "end_char": end_char}
        slice_body, slice_label, clipped, chars = self._slice_of(rel_posix, raw_text, slice_key, start_char, end_char, by_place)
        if by_place and chars:
            slice_key, asked = None, {"slice_key": None, "start_char": chars[0], "end_char": chars[1]}

        place: dict[str, Any] = {}  # which stretch of the file this is, so that a later cut in the file can be applied to it
        if chars and raw_text == after.text:  # else something was cut or written since; then the part is found by what was asked for
            place = {"file_range": list(after.in_file(*chars)), "file_hash": _content_hash(whole)}
        sub_id = slugify_id("subdoc", f"{rel_posix}_{slice_label}")
        content = f"### BRICK: {shown_name(rel_posix)} [{shown_name(slice_label)}]\n{slice_body}\n"

        # Check entity-level guardrails inheriting source file's URI & tags
        parent_ent = self.graph.ensure_file_entity(rel_posix)
        lens = self.graph.get_lens(self.active_lens_id)
        extra_deny = lens.extra_deny_tags if lens else []
        sub_ent_payload = {
            "id": sub_id,
            "kind": "subdoc",
            "title": f"{resolved.name} [{slice_label}]",
            "uri": f"file://{rel_posix}",
            "tags": list(dict.fromkeys(["subdoc", *(parent_ent.get("tags") or [])])),
            "pinned": False,
            "meta": {
                "path": rel_posix,
                "source_file": rel_posix,
                "slice_key": slice_key or slice_label,
                "slice_label": slice_label,
                "asked": asked,
                "source_chars": source_size,
                "clipped": clipped,
                **place,
            },
            "content": content,
        }
        self.guardrails.check_entity_access(sub_ent_payload, op="mount", actor=actor, extra_deny_tags=extra_deny)
        ent = self.graph.upsert_entity(sub_ent_payload)
        self.graph.add_edge(parent_ent["id"], sub_id, "contains", made_by="rule")

        with self._lock:
            self._push_undo(
                "kv_mount",
                f"Mounted subdoc {rel_posix} [{slice_label}] ({tier})",
                {"active_bricks": copy.deepcopy(self.active_bricks), "vault_bricks": copy.deepcopy(self.vault_bricks)},
            )
            if tier == "T2":
                for b in self.active_bricks:
                    if b.get("tier") == "T2":
                        b["tier"] = "T1"
            brick = {
                "id": sub_id,
                "entity_id": ent["id"],
                "title": f"{resolved.name} [{slice_label}]",
                "file": rel_posix,
                "source_file": rel_posix,
                "slice_key": slice_key or slice_label,
                "slice_label": slice_label,
                "asked": asked,
                "source_chars": source_size,
                "tier": tier,
                "kind": "subdoc",
                "residency": "TEXT_ONLY",
                "rev": self._brick_rev_for(
                    sub_id, content, next((b for b in self.active_bricks if b["id"] == sub_id), self.vault_bricks.get(sub_id))
                ),
                "pinned": False,
                "tokens": max(64, estimate_tokens(content)),
                "content": content,
                "tags": list(ent.get("tags") or []),
                "excised_ranges": [],
                **place,
            }
            if by and not any(b["id"] == sub_id and not b.get("fetched") for b in self.active_bricks):  # else the person has it here already
                brick["fetched"], brick["why"] = by, whole_or_part.because(self, source_size // 4, False)
            self.active_bricks = [b for b in self.active_bricks if b["id"] != sub_id] + [brick]
            self.vault_bricks.pop(sub_id, None)
            self.active_bricks = self._order_bricks_by_laws(self.active_bricks)
            self.bus_revision += 1
            self._update_active_lens_membership()

        self._save_persisted_vault()
        sync_res = self._try_sync_kv_nonfatal()
        self.emit("state_sync", {"reason": "kv_mount_subdoc", "brick_id": sub_id, "bus_revision": self.bus_revision})
        more = {}
        if chars and end_char is None and chars[1] < source_size:  # nobody asked for this end
            more["more"] = f"The file goes on: this part ends at character {chars[1]} of {source_size}. The next part begins with start_char={chars[1]}."
        return {"ok": True, **more, "brick": brick, "slice_label": slice_label, "source_chars": source_size, "sync": sync_res}

    def mount_entity(
        self,
        entity_id: str,
        tier: Optional[str] = None,
        actor: str = "human",
        view: Optional[CallerView] = None,
        undo: bool = True,
    ) -> dict[str, Any]:
        eff_view = self.resolve_view(view, actor=actor)
        with self._lock:
            if self.vault_bricks.get(entity_id, {}).get("cut_and_changed"):
                raise CutAndChanged("The file has changed since you cut something out of it. Load it again")
            if entity_id in self.vault_bricks:
                recalled = copy.deepcopy(self.vault_bricks[entity_id])
                eff_tier = tier or (recalled.get("tier") if recalled.get("tier") != "T4" else "T1")
                recalled["tier"] = eff_tier
                ent_obj = self.graph.get_entity(entity_id) or recalled
                if not self.is_entity_visible_in_view(ent_obj, eff_view, content=recalled.get("content")):
                    if eff_view.principal == "agent":
                        raise FileNotFoundError("File not found")
                    raise AccessDeniedByGuardrail(entity_id, "Hidden in caller view", actor=eff_view.principal, mode="deny")
                if any(self._cuts.touches(n) for n in self._cut_names(recalled)) and not recalled.get("cut_here_only"):
                    self._put_anew(recalled, self._made_anew(recalled))
                if undo:
                    self._push_undo("kv_mount", f"Put back {recalled.get('title', entity_id)}", self._bricks_snapshot())
                self.vault_bricks.pop(entity_id, None)
                recalled.pop("aside", None)
                self._touch([entity_id])
                prev_residency = str(recalled.get("residency") or "TEXT_ONLY")
                recall_hid = recalled.get("helios_brick_id")
                reload_info: Optional[dict[str, Any]] = None
                if prev_residency in ("RAM_WARM", "NVME_COLD") and recall_hid and hasattr(self.adapter, "reload_bricks"):
                    t_rel = time.perf_counter()
                    try:
                        reload_info = self.adapter.reload_bricks([str(recall_hid)])
                    except Exception as exc:
                        reload_info = {"ok": False, "error": str(exc)}
                    rel_ms = (time.perf_counter() - t_rel) * 1000.0
                    if reload_info and reload_info.get("ok"):
                        raw_rel = reload_info.get("result") if isinstance(reload_info.get("result"), dict) else {}
                        raw_bytes = int(raw_rel.get("bytes_read") or raw_rel.get("vram_bytes") or 0)
                        est_pages = max(1, (int(recalled.get("tokens") or 64) + 63) // 64)
                        n_bytes = raw_bytes if raw_bytes > 0 else est_pages * KV_BYTES_PER_PAGE
                        self.perf.record_dma(
                            action="reload",
                            n_bricks=1,
                            n_bytes=n_bytes,
                            elapsed_ms=rel_ms,
                            label=str(recalled.get("title") or entity_id),
                            provenance="measured" if raw_bytes > 0 else "derived",
                        )
                        recalled["residency"] = "VRAM_ACTIVE"
                        recalled["last_mount_source"] = "ram_reload" if prev_residency == "RAM_WARM" else "nvme_reload"
                        recalled["last_reload_ms"] = round(rel_ms, 2)
                        self._active_helios_ids[entity_id] = str(recall_hid)
                        self.emit("kv_reload", {
                            "brick_id": entity_id,
                            "helios_brick_id": str(recall_hid),
                            "from_residency": prev_residency,
                            "elapsed_ms": round(rel_ms, 2),
                            "restored_vram_bytes": n_bytes,
                            "source": recalled["last_mount_source"],
                        })
                    else:  # gone or refused: compiled with the next sync, not left out
                        recalled["residency"] = "TEXT_ONLY"
                        for key in ("helios_brick_id", "last_mount_source", "state_kind"):
                            recalled.pop(key, None)
                if eff_tier == "T2":
                    for b in self.active_bricks:
                        if b.get("tier") == "T2":
                            b["tier"] = "T1"
                self.active_bricks.append(recalled)
                self.active_bricks = self._order_bricks_by_laws(self.active_bricks)
                self.bus_revision += 1
                self._save_persisted_vault()
                sync_res = self._try_sync_kv_nonfatal()
                self.emit("state_sync", {"reason": "vault_recall", "brick_id": entity_id})
                return {"ok": True, "brick": recalled, "reload": reload_info, "sync": sync_res}

        ent = self.graph.get_entity(entity_id)
        if not ent:
            if eff_view.principal == "agent":
                raise FileNotFoundError("File not found")
            raise KeyError(f"Unknown entity: {entity_id}")
        if not self.is_entity_visible_in_view(ent, eff_view):
            if eff_view.principal == "agent":
                raise FileNotFoundError("File not found")
            raise AccessDeniedByGuardrail(entity_id, "Hidden in caller view", actor=eff_view.principal, mode="deny")
        lens = self.graph.get_lens(self.active_lens_id)
        lens_tier = lens.tier_for(entity_id) if lens else "T1"
        eff_tier = tier or (lens_tier if lens_tier != "T4" else "T1")
        uri = str(ent.get("uri") or "")
        if uri.startswith("file://") and ent.get("kind") != "subdoc":
            return self.mount_file(uri[len("file://") :], tier=eff_tier, actor=eff_view.principal, view=eff_view)
        content = str(ent.get("content") or "")
        for n in self._cut_names({"id": ent["id"], "kind": ent.get("kind"), "source_file": (ent.get("meta") or {}).get("source_file"), "ttl_turns": ent.get("ttl_turns")}):
            if self._cuts.touches(n):
                part = {"id": ent["id"], "kind": ent.get("kind"), "file": (ent.get("meta") or {}).get("source_file"), "slice_label": (ent.get("meta") or {}).get("slice_label"), "asked": (ent.get("meta") or {}).get("asked")}
                content = self._made_anew(part)["content"]
        if not content and ent.get("kind") == "subdoc":
            raise KeyError("This part was loaded before something was cut out of its file; load the part again")
        with self._lock:
            self._push_undo(
                "kv_mount",
                f"Mounted {ent['title']}",
                {"active_bricks": copy.deepcopy(self.active_bricks), "vault_bricks": copy.deepcopy(self.vault_bricks)},
            )
            brick = {
                "id": ent["id"],
                "entity_id": ent["id"],
                "title": ent["title"],
                "file": (ent.get("meta") or {}).get("source_file"),
                "tier": eff_tier,
                "kind": ent.get("kind", "note"),
                "residency": "TEXT_ONLY",
                "rev": self._brick_rev_for(ent["id"], content, next((b for b in self.active_bricks if b["id"] == ent["id"]), None)),
                "pinned": bool(ent.get("pinned", False)),
                "tokens": max(64, estimate_tokens(content)),
                "content": content,
                "tags": list(ent.get("tags") or []),
                "ttl_turns": ent.get("ttl_turns"),
                "age_turns": ent.get("age_turns", 0),
                "tool_name": ent.get("tool_name"),
                **{k: v for k in ("from_files", "thread_id") if (v := (ent.get("meta") or {}).get(k))},  # the result of a tool, back with its conversation
            }
            self.active_bricks = [b for b in self.active_bricks if b["id"] != brick["id"]] + [brick]
            self.active_bricks = self._order_bricks_by_laws(self.active_bricks)
            self.bus_revision += 1
        self._save_persisted_vault()
        sync_res = self._try_sync_kv_nonfatal()
        self.emit("state_sync", {"reason": "kv_mount", "brick_id": brick["id"]})
        return self._numbers_only({"ok": True, "brick": brick, "sync": sync_res}, eff_view.principal)

    @staticmethod
    def _numbers_only(res: dict[str, Any], principal: str) -> dict[str, Any]:
        """What a model is told of loading and taking out: about its own file all, about the rest numbers.

        The full receipts list the ids of all loaded bricks, and ids are made from names, those of hidden files too.
        """
        if principal == "human":
            return res
        out = dict(res)
        for key in ("sync", "mid_bus_receipt", "gpu_evict"):
            if isinstance(out.get(key), Mapping):
                out[key] = {
                    k: v for k, v in out[key].items()
                    if v is None or isinstance(v, (bool, int, float)) or key == "mid_bus_receipt" and k in ("action", "mutation_action", "brick_id", "title", "file")
                }
        return out

    def event_for_agents(self, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        """The same event for a listener that is not the person: names and ids only of files that models may see."""
        words = EVENT_WORDS | ({"name"} if kind == "webmcp_dispatch" else set())  # there it is the tool
        view = CallerView(principal="agent", view_id="agent")

        def seen(value: str) -> bool:
            value = value.removeprefix("file:")
            if (ent := self.graph.get_entity(value)) is not None:
                return self.is_entity_visible_in_view(ent, view)
            try:
                return (self.workspace_root / value).is_file() and self.is_path_visible_in_view(value, view)
            except (OSError, ValueError):  # words, not a name
                return False

        out: dict[str, Any] = {}
        for k, v in payload.items():
            if v is None or isinstance(v, (bool, int, float)) or k in words:
                out[k] = v
            elif isinstance(v, str):
                out[k] = v if k == "label" and STEP_LABEL.fullmatch(v) or seen(v) else "[redacted]"
            elif isinstance(v, (list, tuple)):
                out[k] = [x for x in v if isinstance(x, str) and seen(x)]
            elif isinstance(v, Mapping):
                out[k] = {a: b for a, b in v.items() if b is None or isinstance(b, (bool, int, float))}
        return out

    def evict_brick(
        self,
        brick_id_or_name: str,
        actor: str = "human",
        to_vault: bool = True,
        exact_only: bool = False,
    ) -> dict[str, Any]:
        needle = brick_id_or_name.strip().lower()

        def _may_evict(b: Mapping[str, Any]) -> bool:
            # Agents never evict T0. A person may take back a file they put there.
            return b.get("tier") != "T0" or (actor == "human" and not self._is_auto_anchor(b))

        with self._lock:
            # Prefer exact match on id, file, or title first
            target = next(
                (
                    b for b in self.active_bricks
                    if _may_evict(b)
                    and (
                        b["id"].lower() == needle
                        or str(b.get("file") or "").lower() == needle
                        or str(b.get("title") or "").lower() == needle
                    )
                ),
                None,
            )
            if target is None and not exact_only:
                target = next(
                    (
                        b for b in self.active_bricks
                        if _may_evict(b)
                        and (
                            (needle and needle in b["id"].lower())
                            or (needle and needle in str(b.get("title") or "").lower())
                        )
                    ),
                    None,
                )
            away = next((f for f in self._away if f.lower() == needle), None)
            if not target and away and actor == "human":  # not on disk now, and it shall not come back
                del self._away[away]
                if thr := self.threads.get(self.active_thread_id):
                    thr["mounted_brick_ids"] = [r for r in thr.get("mounted_brick_ids") or [] if r != away]
                    ids, gone = self._thread_files(self.active_thread_id)
                    self._keep_thread_files(self.active_thread_id, ids, [r for r in gone if r != away])
                self.bus_revision += 1
                return {"ok": True, "evicted": away, "bus_revision": self.bus_revision}
            if not target:
                return {"ok": False, "error": f"Evictable brick not found: {brick_id_or_name}"}
            if target.get("pinned") and actor == "agent":
                self.guardrails.record_audit("kv_evict", actor, target["id"], "deny", "Pinned brick cannot be evicted by agent")
                raise AccessDeniedByGuardrail(target["id"], "Pinned brick requires human approval to evict", actor=actor, mode="confirm")

            ordered_before = self._order_bricks_by_laws(list(self.active_bricks))
            ev_slot_idx = next((i for i, b in enumerate(ordered_before) if b["id"] == target["id"]), -1)
            ev_front_items = ordered_before[:ev_slot_idx] if ev_slot_idx >= 0 else []
            ev_back_items = ordered_before[ev_slot_idx + 1 :] if ev_slot_idx >= 0 else []
            ev_total_before = len(ordered_before)

            self._push_undo(
                "kv_evict",
                f"Evicted {target.get('title', target['id'])}",
                {"active_bricks": copy.deepcopy(self.active_bricks), "vault_bricks": copy.deepcopy(self.vault_bricks)},
            )
            self._stay.discard(target["id"])
            self.active_bricks = [b for b in self.active_bricks if b["id"] != target["id"]]
            self._active_helios_ids.pop(target["id"], None)
            self._active_brick_keys.pop(target["id"], None)
            self.brick_page_map.pop(target["id"], None)
            if to_vault:
                vcopy = copy.deepcopy(target)
                vcopy["tier"] = "T4"
                vcopy["residency"] = "TEXT_ONLY"
                vcopy["recall_mode"] = "re_prefill"
                self.vault_bricks[target["id"]] = vcopy
            self._ensure_t0_anchor_if_needed()
            self.bus_revision += 1
            self._update_active_lens_membership()

        ev_front_tokens = sum(int(b.get("tokens") or 0) for b in ev_front_items)
        ev_back_tokens = sum(int(b.get("tokens") or 0) for b in ev_back_items)
        ev_target_tokens = int(target.get("tokens") or 0)
        ev_total_tokens_before = ev_front_tokens + ev_target_tokens + ev_back_tokens
        with self._lock:
            self._pending_edit_context = {
                "edit_position_pct": (
                    round((ev_front_tokens / float(ev_total_tokens_before)) * 100.0, 2)
                    if ev_total_tokens_before > 0
                    else 0.0
                ),
                "edit_tokens": ev_target_tokens,
            }
        self._save_persisted_vault()
        gpu_evict = self._park(target) if to_vault else self.adapter.evict_brick(target["id"])
        sync_res = self._try_sync_kv_nonfatal()
        ev_receipt: dict[str, Any] = {
            "action": "mid_bus_evict" if len(ev_back_items) > 0 else "evict",
            "mutation_action": "evict",
            "brick_id": target["id"],
            "title": str(target.get("title") or target["id"]),
            "file": target.get("file"),
            "slot_index": ev_slot_idx,
            "slot_num": ev_slot_idx + 1 if ev_slot_idx >= 0 else 0,
            "total_bricks": ev_total_before,
            "front_ids": [b.get("id") for b in ev_front_items],
            "back_ids": [b.get("id") for b in ev_back_items],
            "front_count": len(ev_front_items),
            "front_tokens": ev_front_tokens,
            "front_untouched_tokens": ev_front_tokens,
            "back_count": len(ev_back_items),
            "back_tokens": ev_back_tokens,
            "back_untouched_tokens": ev_back_tokens,
            "target_tokens": int(target.get("tokens") or 0),
            "patched_tokens": 0,
            "untouched_count": len(ev_front_items) + len(ev_back_items),
            "untouched_tokens": ev_front_tokens + ev_back_tokens,
            "recompiled_count": int(sync_res.get("compiled_count", 0)),
            "patch_extract_ms": float(sync_res.get("compile_wall_ms") or 0.0),
            "compose_ms": round(float(sync_res.get("compose_ms") or 0.0), 2) if isinstance(sync_res, dict) else 0.0,
            "shared_pages_reused": int(sync_res.get("shared_pages_reused") or 0) if isinstance(sync_res, dict) else 0,
            "allocated_pages": int(sync_res.get("allocated_pages") or 0) if isinstance(sync_res, dict) else 0,
            "view_cache_hit": bool(sync_res.get("view_cache_hit", False)) if isinstance(sync_res, dict) else False,
            "is_mid_bus": len(ev_front_items) > 0 and len(ev_back_items) > 0,
            "bus_revision": self.bus_revision,
            "ts": round(time.time(), 3),
        }
        with self._lock:
            self.last_bus_mutation = copy.deepcopy(ev_receipt)
            ev_tid = self.active_thread_id
        if ev_tid and getattr(self, "time_machine", None) is not None:
            try:
                ev_sp = self.time_machine.record_standalone_span(
                    thread_id=ev_tid,
                    track="kv_bus",
                    kind="kv_evict",
                    label=f"Evict {target.get('title') or target['id']} ({'Vault' if to_vault else 'Drop'})",
                    duration_ms=max(20.0, float(ev_receipt.get("compose_ms") or 20.0)),
                    status="ok",
                    tokens=int(target.get("tokens") or 0),
                    agent_id="global",
                    lane_kind="global",
                    signal_level="info",
                    touched_files=[str(target["file"])] if target.get("file") else [],
                    attributes={"brick_id": target["id"], "to_vault": bool(to_vault), "bus_revision": self.bus_revision},
                )
                self.emit("timeline_span_end", {"thread_id": ev_tid, "span": ev_sp})
            except Exception:
                pass
        self.emit("kv_evict", {"brick_id": target["id"], "gpu_evict": gpu_evict, "bus_revision": self.bus_revision, "mid_bus_receipt": ev_receipt})
        return self._numbers_only({"ok": True, "evicted_id": target["id"], "gpu_evict": gpu_evict, "sync": sync_res, "mid_bus_receipt": ev_receipt}, actor)

    @staticmethod
    def _marks(content: str) -> list[tuple[int, int, int]]:
        """Where something was cut out of a brick: the place of each mark, and how many characters of the file it stands for."""
        return [(m.start(), m.end(), int(m[1])) for m in _MARK.finditer(content)]

    def cut_needs_text(self, brick_id: str, start: int, end: int, actor: str = "human", revision: Any = None) -> Optional[dict[str, Any]]:
        """The answer to a cut that does not say what it means: its places may be those from before another cut or edit.

        It shows what stands at the place now, so that nobody sends the same places again without having looked.
        """
        with self._lock:
            gap = next((b for b in self.active_bricks if b["id"] == brick_id and (revision is None or self._marks(str(b.get("content") or "")))), None)
            if gap is None:
                return None
            content = str(gap.get("content") or "")
            now = {"actual": gap.get("rev"), "text_there_now": content[max(0, start - 60) : max(0, min(end, start + 400)) + 60]}
            if not self.is_entity_visible_in_view(self.graph.get_entity(brick_id) or gap, self.resolve_view(None, actor=actor), content=content):
                now = {}
        return {
            "ok": False, "code": "SAY_WHAT_IS_MEANT", **now,
            "error": "Nothing was cut: places in this brick may have moved since you looked. Read the brick again first. "
                     "Then send the places in it together with the text that is meant (text), or the path of the file instead of the brick.",
        }

    def _new_text(self, brick: dict[str, Any], text: str, **more: Any) -> None:
        """Give a loaded brick another text. Everything is worked out first and set in one step, so that whoever reads the
        brick meanwhile never has the new revision with the old text."""
        self._touch([str(brick["id"])])
        rev = more.pop("rev", None) or self._brick_rev_for(str(brick["id"]), text, brick)
        new = {"rev": rev, "content": text, "content_hash": _content_hash(text), "tokens": max(64, estimate_tokens(text)), **more}
        brick.update(new)

    def _cut_out(self, target: dict[str, Any], s: int, e: int) -> int:
        """Take content[s:e] out of a loaded brick. A mark that is touched goes along whole. Returns how much of the file is gone."""
        content = str(target.get("content") or "")
        touched = [(x, y, n) for x, y, n in self._marks(content) if x < e and y > s]
        s, e = min([s, *(x for x, _, _ in touched)]), max([e, *(y for _, y, _ in touched)])
        gone = e - s + sum(n - (y - x) for x, y, n in touched)
        cut = content[:s] + f"\n[... EXCISED {gone} chars from KV ...]\n" + content[e:]
        self._new_text(target, cut, excised_ranges=[*(target.get("excised_ranges") or []), {"start": s, "end": e, "chars": gone}])
        self._pending_patch_ids.add(target["id"])
        self.bus_revision += 1
        # "The model should not see this" holds for bricks compiled behind the uncut text too.
        self._fronts.forget(target["id"], [target["file"]] if target.get("file") else [])
        return gone

    def cut_from_editor(self, path: str, start: int, end: int, text: str, unit: str = "characters", actor: str = "human") -> dict[str, Any]:
        """Cut a passage that was marked in an editor. It is cut in the file, which does not have to be loaded.

        An editor shows the file: without the gaps that a brick has after a cut, and with its own way of counting. So the
        places count in the file, `text` is what was marked, and nothing is cut unless that very text stands there.
        """
        if self._cuts_of_a_copy:
            return dict(self._IN_A_COPY)
        rel_posix = self.guardrails.check_file_access(path, op="read", actor=actor)[1]
        name = self._cut_path(rel_posix)
        with self._lock:
            whole = self.guardrails.safe_read_text(rel_posix, actor=actor, max_bytes=None)[0]
            if not self.is_path_visible_in_view(rel_posix, self.resolve_view(None, actor=actor), content=whole):
                raise FileNotFoundError(rel_posix)
            a, b = line_ends.from_editor(whole, start, unit), line_ends.from_editor(whole, end, unit)
            if a is None or b is None or a >= b or line_ends.plain(whole[a:b]) != line_ends.plain(text):
                return {"ok": False, "code": "TEXT_CHANGED", "error": "Nothing was cut: the file on disk has another text at this place. "
                        "Save the file, or open it again, and mark the passage once more."}
            if not text.strip():
                return {"ok": False, "code": "NOTHING_MARKED", "error": "Nothing was cut: there are only blanks in the marked passage."}
            undo = self._bricks_snapshot()
            try:
                doubt = [f["id"] for f in (self.cut_waiting.get(name) or {}).get("found") or []]
                noted = self._cuts.add(name, whole, a, b, by=actor, instead_of=doubt[0] if len(doubt) == 1 else None)
            except cuts.CutRefused as why:
                return {"ok": False, "error": f"Nothing was cut. {why}", "code": "CANNOT_BE_CUT"}
            except (OSError, RuntimeError) as why:
                return {"ok": False, "error": f"Nothing was cut, because the list of cuts cannot be used: {why}", "code": "NOT_POSSIBLE"}
            self._push_undo("kv_excise", f"Excised chars {a}..{b} from {rel_posix}", {**undo, "cut_ids": [noted["id"]] if noted["new"] else []})
            loaded = [str(x["id"]) for x in self._loaded_with([name])]
            late = self._after_noting(name, whole)
            also = self._also_in(whole[a:b])
            running = bool(self._pinned_generations)
        if len(doubt) == 1 and actor == "human":  # it was out because of the cut that this one replaces
            loaded = [str(self.mount_file(rel_posix)["brick"]["id"])]
        sync_res = self._try_sync_kv_nonfatal()
        late += self._left_after_cut(name)
        self.emit("state_sync", {"reason": "kv_excise", "file": name, "bus_revision": self.bus_revision})
        return {
            "ok": True, "file": name, "brick_ids": loaded, "removed_chars": b - a, "stays_out": True, "cut_ids": [noted["id"]],
            "copies_cut": noted["copies_cut"], "copies_left": noted["copies_left"], "still_in": also, "question_running": running,
            "notice": (f"The same text still stands elsewhere in: {', '.join(also)}. " if also else "") + self._copies_in_words(noted) + CUT_NOTICE + late,
            "more": CUT_MORE,
            "sync": sync_res,
        }

    def _after_noting(self, name: str, whole: str, brick_id: str = "") -> str:
        """The cut is on the list. Clear what was made before it. That the graph cannot be written is told, and stops nothing."""
        with self.graph.saving_can_wait() as failed:
            self._own_cut(name, whole)
            self._cuts_held.pop(brick_id, None)
            self._hold_cuts()
        return f" The cut holds, but the file of the graph could not be written ({failed[0]}). Until it can, names of old parts stay in it." if failed else ""

    def excise_brick_range(
        self,
        brick_id: str,
        start_char: int,
        end_char: int,
        actor: str = "human",
        expected_revision: Optional[int] = None,
        seen_hash: Optional[str] = None,
    ) -> dict[str, Any]:
        """Surgically excise a character/page range with optimistic revision check. `seen_hash`: of the text that is meant."""
        if self._cuts_of_a_copy:
            return dict(self._IN_A_COPY)
        with self._lock:
            target = next((b for b in self.active_bricks if b["id"] == brick_id), None)
            if not target:
                return {"ok": False, "error": f"Brick not mounted: {brick_id}"}
            cur_rev = int(target.get("rev", 1))
            if expected_revision is not None and int(expected_revision) != cur_rev:
                raise RevisionConflictError(brick_id, int(expected_revision), cur_rev)
            content = str(target.get("content") or "")
            s = max(0, min(len(content), int(start_char)))
            e = max(s, min(len(content), int(end_char)))
            if s == e:
                return {"ok": False, "error": "Empty excision range"}
            if seen_hash is not None and seen_hash != _content_hash(content[s:e]):
                return {"ok": False, "code": "TEXT_CHANGED", "error": "Nothing was cut: another text stands at this place by now. Look at the brick again."}

            if self._is_auto_anchor(target) or target.get("tier") == "W0":
                return {"ok": False, "error": "Studio writes this brick itself. Change the working memory, or the file, instead.", "code": "NOT_A_FILE"}
            marked = content[s:e]
            undo: dict[str, Any] = {**self._bricks_snapshot(), "cut_ids": []}
            names, noted, whole, late = self._cut_names(target), None, "", ""
            if names and not marked.strip():
                return {"ok": False, "error": "There are only blanks in that passage", "code": "NOTHING_MARKED"}
            if names:
                try:
                    name, whole, a, b = self._place_in_file(target, s, e)
                except cuts.CutUnclear as why:
                    return {"ok": False, "error": why.reason, "code": "FILE_CHANGED"}
                except cuts.CutRefused as why:
                    return {"ok": False, "error": str(why), "code": "CANNOT_BE_CUT"}
                if not self._marks(marked) and marked != whole[a:b] and "EXCISED" not in marked:
                    return {"ok": False, "error": "Nothing was cut: this place could not be found in the file. Look at the brick again", "code": "FILE_CHANGED"}
                try:
                    noted = self._cuts.add(name, whole, a, b, by=actor)
                    undo["cut_ids"] = [noted["id"]]
                    if not noted["new"]:
                        undo["cut_ids"] = []  # it was on the list already, and taking this one back must not take that one along
                except cuts.CutRefused as why:
                    return {"ok": False, "error": str(why), "code": "CANNOT_BE_CUT"}
                except (OSError, RuntimeError):
                    pass  # the list is damaged or cannot be written; the answer says so
            self._push_undo("kv_excise", f"Excised chars {s}..{e} from {target.get('title', brick_id)}", undo)
            if noted:
                late = self._after_noting(name, whole, brick_id)
                target = next((b for b in self.active_bricks if b["id"] == brick_id), target)
            else:
                self._cut_out(target, s, e)
                target["cut_here_only"] = bool(names)  # when the person loads the file again the text is back
            also = self._also_in(marked)
            running = bool(self._pinned_generations)

        gpu_evict = self.adapter.evict_brick(brick_id)
        sync_res = self._try_sync_kv_nonfatal()
        late += self._left_after_cut(name) if noted else ""
        self.emit("state_sync", {"reason": "kv_excise", "brick_id": brick_id, "bus_revision": self.bus_revision})
        return {
            "ok": True,
            "brick_id": brick_id,
            "revision": target["rev"],
            "removed_chars": e - s,
            "stays_out": noted is not None,
            "cut_ids": [noted["id"]] if noted else [],
            "copies_cut": noted["copies_cut"] if noted else 0,
            "copies_left": noted["copies_left"] if noted else None,
            "notice": self._copies_in_words(noted) + CUT_NOTICE + late if noted else (
                "Cut from this brick only. " + (
                    "The list of cuts cannot be used, so the text comes back when the file is read again."
                    if names else "Nothing is remembered: a later brick with the same number is a new text."
                )
            ),
            **({"more": CUT_MORE} if noted else {}),
            "same_text_also_in": also,
            "question_running": running,
            "gpu_evict": gpu_evict,
            "sync": sync_res,
        }

    @staticmethod
    def _copies_in_words(noted: Mapping[str, Any]) -> str:
        cut, left = noted["copies_cut"], noted["copies_left"]
        times = lambda n: "1 more time" if n == 1 else f"{n} more times"  # noqa: E731
        return (f"The same text stands in this file {times(cut)}, and is cut there too. " if cut else "") + (
            f"The same characters stand in this file {times(left)}. These copies stay, because the passage is so short. " if left else "")

    _IN_A_COPY = {
        "ok": False, "error": "This folder is a copy for a comparison. Cut the text in the folder it was copied from; it stays out here too then.",
        "code": "COPY_OF_A_FOLDER",
    }

    def _also_in(self, marked: str) -> list[str]:
        """Loaded bricks that have the same text, for example another file."""
        marked = marked.strip()
        return sorted({
            str(b.get("file") or b.get("title")) for b in self.active_bricks if len(marked) >= cuts.SHORT and marked in str(b.get("content") or "")
        })

    def _place_in_file(self, brick: Mapping[str, Any], start: int, end: int) -> tuple[str, str, int, int]:
        """Which stretch of which file this stretch of a brick is: name, whole text of the file, start and end.

        Raises CutUnclear when the brick is not what the file on disk gives now, or when it cannot be said.
        """
        names, changed = self._cut_names(brick), "the file has changed since it was loaded; load it again and look"
        files: dict[str, tuple[str, cuts.AfterCuts]] = {}
        new = self._made_anew(brick, files)
        if brick.get("content") != new["content"]:
            raise cuts.CutUnclear(names[0], changed)
        if brick.get("kind") == "crate":
            at = 0
            for member, name in zip(brick["members"], names):
                body = str(brick["member_contents"][member])
                begin = at + len(f"### FILE: {shown_name(member)}\n")
                stop = begin + len(body.rstrip())
                if begin <= start and end <= stop:
                    whole, after = files[name]
                    return (name, whole, *after.in_file(start - begin, end - begin))
                at = stop + 2
            raise cuts.CutUnclear(names[0], "mark text of one file only")
        name, (whole, after) = names[0], files[names[0]]
        if brick.get("kind") != "subdoc" and not brick.get("sliced"):
            return (name, whole, *after.in_file(start, end))
        if not (new.get("file_range") or brick.get("sliced")):
            raise cuts.CutRefused("This part is put together from the data of the file, so Studio cannot say where the passage stands in it. "
                                  "Please load the file itself and cut there")
        a, b = new.get("file_range") or brick["file_range"]
        head = 0 if brick.get("sliced") else str(brick["content"]).index("\n") + 1
        ahead = len(after.of_file(0, a)) if a else 0
        x, y = max(start - head, 0), min(end - head, len(after.of_file(a, b)))
        if x >= y:
            raise cuts.CutUnclear(name, "mark text of the file, not its heading")
        return (name, whole, *after.in_file(ahead + x, ahead + y))

    def _bricks_snapshot(self) -> dict[str, Any]:
        return {"active_bricks": copy.deepcopy(self.active_bricks), "vault_bricks": copy.deepcopy(self.vault_bricks)}

    def reorder_bricks(self, brick_ids: Sequence[str]) -> dict[str, Any]:
        """Join the mounted bricks in a new order. Nothing is read again; bricks not named keep their place.

        A brick marked "always first" (T0) or "always last" (T2) stays there, so the order returned is the one in use.
        """
        wanted = list(dict.fromkeys(str(b) for b in brick_ids))
        with self._lock:
            by_id = {b["id"]: b for b in self.active_bricks}
            unknown = [bid for bid in wanted if bid not in by_id]
            if unknown or not wanted:
                raise ValueError(f"Not mounted: {', '.join(unknown)}" if unknown else "brick_ids is empty")
            before = [b["id"] for b in self.active_bricks]
            undo = self._bricks_snapshot()
            queue = iter(wanted)
            self.active_bricks = self._order_bricks_by_laws(
                [by_id[next(queue)] if b["id"] in wanted else b for b in self.active_bricks]
            )
            order = [b["id"] for b in self.active_bricks]
            changed = order != before
            if changed:
                self._push_undo("kv_reorder", "Rearranged the bricks", undo)
                self.bus_revision += 1
                self._update_active_lens_membership()
        sync_res: dict[str, Any] = {}
        if changed:
            sync_res = self._try_sync_kv_nonfatal()
            tokens = {b["id"]: int(b.get("tokens") or 0) for b in self.active_bricks}
            moved = [bid for bid, was in zip(order, before) if bid != was]
            with self._lock:
                self.last_bus_mutation = {
                    "action": "reorder", "mutation_action": "reorder", "brick_id": moved[0], "title": "Rearranged the bricks",
                    "slot_index": order.index(moved[0]), "slot_num": order.index(moved[0]) + 1, "total_bricks": len(order),
                    "front_ids": [], "back_ids": [], "front_count": 0, "back_count": 0, "front_tokens": 0, "back_tokens": 0,
                    "front_untouched_tokens": 0, "back_untouched_tokens": 0, "target_tokens": 0, "patched_tokens": 0,
                    "untouched_count": len(order), "untouched_tokens": sum(tokens.values()),
                    "recompiled_count": sum(1 for m in sync_res.get("brick_meta") or [] if not m.get("cached")),
                    "patch_extract_ms": float(sync_res.get("compile_wall_ms") or 0.0),
                    "compose_ms": float(sync_res.get("compose_ms") or 0.0),
                    "shared_pages_reused": int(sync_res.get("shared_pages_reused") or 0),
                    "allocated_pages": int(sync_res.get("allocated_pages") or 0),
                    "view_cache_hit": bool(sync_res.get("view_cache_hit", False)),
                    "is_mid_bus": False, "bus_revision": self.bus_revision, "ts": round(time.time(), 3),
                }
            self.emit("state_sync", {"reason": "kv_reorder", "order": order, "bus_revision": self.bus_revision})
        return {"ok": True, "changed": changed, "order": order, "sync": sync_res}

    def swap_brick(self, old_id: str, *, path: str = "", entity_id: str = "") -> dict[str, Any]:
        """Put another file (or a taken-out brick) in the place of a mounted one, as one step and one undo."""
        with self._lock:
            old = next((b for b in self.active_bricks if b["id"] == old_id and not self._is_auto_anchor(b)), None)
            if old is None:
                raise ValueError(f"Not mounted: {old_id}")
            if entity_id == old_id or (path and any(b.get("file") == path for b in self.active_bricks)):
                raise ValueError("That file is already mounted")
            tier, undo, undo_events = str(old.get("tier") or "T1"), self._bricks_snapshot(), list(self.undo_stack)
            place = [b["id"] for b in self.active_bricks if not self._is_auto_anchor(b)].index(old_id)
        try:
            with self.defer_kv_sync():
                self.evict_brick(old_id, exact_only=True)
                res = self.mount_file(path, tier=tier) if path else self.mount_entity(entity_id, tier=tier)
        except Exception:
            with self._lock:
                self.active_bricks, self.vault_bricks = undo["active_bricks"], undo["vault_bricks"]
                self.undo_stack = undo_events
                self.bus_revision += 1
            self._save_persisted_vault()
            self._try_sync_kv_nonfatal()
            raise
        new_id = res["brick"]["id"]
        own = self._fronts.recs.get(new_id)
        if own is None or own["body"] != bf.sha(self._whole_pages(_format_brick_body(res["brick"]))):
            self._fronts.inherit(new_id, old_id)
        with self._lock:
            new = next(b for b in self.active_bricks if b["id"] == new_id)
            rest = [b for b in self.active_bricks if b is not new]
            place += sum(1 for b in rest if self._is_auto_anchor(b))
            self.active_bricks = self._order_bricks_by_laws(rest[:place] + [new] + rest[place:])
            self.undo_stack = undo_events
            self._push_undo("kv_mount", f"Swapped {old.get('title', old_id)} for {new.get('title', new_id)}", undo)
            self.bus_revision += 1
            self._update_active_lens_membership()
        sync_res = self._try_sync_kv_nonfatal()
        self.emit("state_sync", {"reason": "kv_swap", "brick_id": new_id, "replaced": old_id, "bus_revision": self.bus_revision})
        return {"ok": True, "brick": new, "replaced_id": old_id, "sync": sync_res}

    def pin_brick(self, brick_id: str, pinned: bool = True) -> dict[str, Any]:
        with self._lock:
            target = next((b for b in self.active_bricks if b["id"] == brick_id), None)
            if not target:
                return {"ok": False, "error": f"Brick not found: {brick_id}"}
            target["pinned"] = bool(pinned)
            if pinned:
                target.pop("fetched", None)
            if pinned and target.get("tier") == "T3":
                target["tier"] = "T1"
                target["ttl_turns"] = None
            self.active_bricks = self._order_bricks_by_laws(self.active_bricks)
            self.bus_revision += 1
        self.graph.set_entity_pinned(brick_id, pinned=pinned)
        self.emit("state_sync", {"reason": "kv_pin", "brick_id": brick_id, "pinned": pinned})
        return {"ok": True, "brick_id": brick_id, "pinned": pinned}

    def _park(self, brick: Mapping[str, Any]) -> dict[str, Any]:
        """Leave a taken-out brick on the model server, joined to nothing, until somebody needs the room (see kept.py)."""
        handle = str(brick.get("helios_brick_id") or "")
        if not handle or not self._adapter_holds_kv() or not self.kept.on():
            return self.adapter.evict_brick(brick["id"])
        with self._lock:
            self._parked.pop(brick["id"], None)
            self._parked[brick["id"]] = handle
            self.kept.left(handle)
            mine = [i for i in self._parked if i != bf.MAP_ID and not (self.vault_bricks.get(i) or {}).get("fetched")]  # the others stay until room is needed
            over = [self._parked.pop(i) for i in mine[: -bf.KEEP_TAKEN_OUT]] if self.kept.few() else []
        for h in over:
            self.adapter.evict_brick(h)
        return {"ok": True, "status": 200, "evicted": 0, "kept": True}

    def _park_map(self) -> None:
        """Slot 0 leaves with the last file and comes back with the next one, so keep it as well."""
        with self._lock:
            handle = self._active_helios_ids.get(bf.MAP_ID)
            if handle and self._adapter_holds_kv():
                self._parked[bf.MAP_ID] = handle

    def _parked_handles(self, plan: Optional[_ReaderPlan]) -> list[str]:
        """Handles to hold on to, without those that were put back, forgotten or lost by the server."""
        with self._lock:
            good = self.kept.may_stay(self._parked.values())
            self._parked = {
                i: h for i, h in self._parked.items()
                if i not in self._active_helios_ids and good.get(h, i in self.vault_bricks or i == bf.MAP_ID)
                and (h not in self.kept.made or i in self.vault_bricks or self.kept.remembered(i, self.kept.made[h].front))
                and (plan is None or plan.resident is None or h in plan.resident)
            }
            return list(self._parked.values())

    def _note_lost(self, there: Optional[Collection[str]]) -> list[str]:
        """Bricks the server has meanwhile deleted from the computer's memory: plain text again, compiled when needed."""
        with self._lock:
            lost = [
                b for b in self.vault_bricks.values()
                if there is not None and b.get("residency") == "RAM_WARM" and str(b.get("helios_brick_id")) not in there
            ]
            for b in lost:
                b["residency"] = "TEXT_ONLY"
                for key in ("helios_brick_id", "last_mount_source", "state_kind", "ram_bytes"):
                    b.pop(key, None)
        return [str(b["id"]) for b in lost]

    def _drop_old_copies(self) -> None:
        """Let go of copies in the computer's memory whose file has changed or left."""
        with self._lock:
            self._in_memory -= set(self._active_helios_ids.values())  # back on the card
            old = self._in_memory - {str(v.get("helios_brick_id")) for v in self.vault_bricks.values()}
            self._in_memory -= old
        for h in old:
            self.adapter.evict_brick(h, exact=True)

    def _keep_spare(self, brick_id: str, handle: Optional[str]) -> None:
        """Note the handle a brick had until now, before another front takes its place."""
        made, rec = self.kept.made.get(str(handle)), self._fronts.recs.get(brick_id)
        if handle and (made or rec) and self.kept.on() and isinstance(self.adapter, HeliosAdapter):  # other backends hold one version of a brick
            self._spares[handle] = (brick_id, made.front, made.body) if made else (brick_id, str(rec["front"]), str(rec["body"]))
            self.kept.left(handle)

    def _spare_handles(self, plan: _ReaderPlan) -> list[str]:
        """Handles of second versions to hold on to: only with the text that the file has now, and only while their front is
        remembered. A forgotten, hidden, cut or edited text is let go here."""
        with self._lock:
            use = {*self._active_helios_ids.values(), *self._parked.values()}
            good = self.kept.may_stay(self._spares)
            self._spares = {
                h: v for h, v in self._spares.items()
                if h not in use and self.kept.remembered(*v[:2]) and self.kept.second(self._active_helios_ids.get(v[0]) or self._parked.get(v[0]), v[1]) and (plan.resident is None or h in plan.resident or h in plan.handles)
                and good.get(h, v[0] in self.vault_bricks or v[0] in self._joined_bodies) and self._joined_bodies.get(v[0], v[2]) == v[2]
            }
            if self.kept.few():
                self._spares = dict(list(self._spares.items())[-bf.KEEP_SPARES :])
            return list(self._spares)

    def sync_kv(
        self,
        override_bricks: Optional[list[dict[str, Any]]] = None,
        model_id: str = "",
        view: Optional[CallerView] = None,
        skip_mount: bool = False,
        system_prompt: Optional[str] = None,
        for_question: bool = False,
    ) -> dict[str, Any]:
        """Extract & mount all view-allowed bricks onto Layer 0 adapter and compute exact 64-tok page spans.

        `for_question`: a request follows at once, so bricks that lack wording of a file that left are left out of the
        result and the caller sends them as text (see `_settle_fronts`). A coding run always asks this way.
        """
        if self._not_forgotten:
            self._finish_forgetting()
        before, told = getattr(self._doing, "stored", None), _Stored()
        self._doing.stored = told
        try:
            if override_bricks is None and (for_question or self._active_coding_runners):
                with without_process_search():
                    res = self._settle_fronts(model_id=model_id, view=view, skip_mount=skip_mount, system_prompt=system_prompt)
                self._asked_model = (self.adapter, model_id)
                self.on_save.asked({str(m["helios_brick_id"]) for m in res["brick_meta"]})
            else:
                res = self._sync_kv_once(override_bricks, model_id, view, skip_mount, system_prompt)
        finally:
            self._doing.stored = before
        return told.told(res)

    def _sync_kv_once(
        self,
        override_bricks: Optional[list[dict[str, Any]]] = None,
        model_id: str = "",
        view: Optional[CallerView] = None,
        skip_mount: bool = False,
        system_prompt: Optional[str] = None,
        tries: int = 4,  # so often it starts again because a file was forgotten or put aside while it ran
        refused: int = 0,  # so often the server had no room
    ) -> dict[str, Any]:
        self._hold_cuts()
        adapter, moved = self.adapter, self._room_moves
        narrowed = view is not None and (view.horizon_rank is not None or view.strip_summaries)
        plan = adapter.begin_plan() if isinstance(adapter, HeliosAdapter) and not narrowed else None
        published = None
        if plan is not None:
            plan.making = self.kept.before_compile
        self._note_lost(plan.resident if plan else None)
        with self._lock:
            self._syncs += 1
        try:
            result = self._sync_kv(override_bricks, model_id, view, skip_mount, system_prompt, plan)
            if plan is not None:
                with self._lock:
                    if self.bus_revision != result["bus_revision"] or self.adapter is not adapter:
                        self._last_sync_fast_key = None
                        raise RuntimeError("Studio bus changed before Helios publication")
                    self.kept.follow(result["brick_meta"], plan.resident)
                    published = [m["helios_brick_id"] for m in result["brick_meta"]] + [
                        *self._parked_handles(plan), *self._spare_handles(plan)
                    ]
            return result
        except ForgottenMeanwhile as e:
            for bid in e.compiled:
                try:
                    adapter.evict_brick(bid)
                except Exception:
                    pass
            if tries <= 1 or (override_bricks is not None and narrowed):
                raise
            tries -= 1
            override_bricks = None  # they are on the bus by now, without what was forgotten
            why = "a file was forgotten"
        except ServerBusyError:
            why = "the server had no room"
            if getattr(self._doing, "repair", False):  # the old brick is still good: for a better place no file leaves the card
                raise
            if narrowed or not isinstance(adapter, HeliosAdapter):  # only what is kept beside the deck can go
                if not (kept := self.kept.handles()):
                    raise
                self.kept.drop(kept)
            else:
                refused += 1
        except RuntimeError as e:
            if was_no_place(e) and isinstance(adapter, HeliosAdapter) and self.kept.make_a_place():
                refused, override_bricks = 0, override_bricks if narrowed else None
                why = "the server had no place for a state"
            elif narrowed or tries <= 1 or "Studio bus changed" not in str(e) or (override_bricks is not None and self._room_moves == moved):
                raise
            else:
                tries -= 1  # a loaded file changed meanwhile (a command of the agent, another window), or another question made room
                override_bricks, refused = None, 0
                why = "the deck changed"
        finally:
            with self._lock:
                self._syncs -= 1
            if plan is not None:
                plan.adapter.finish_plan(plan, self, published)
                if published is not None:
                    self._drop_old_copies()
                    self.kept.tidy()
                    if override_bricks is None:
                        self.on_card.joined()
                    self.kept.wake()
            self._follow_saves()
        if stored := getattr(self._doing, "stored", None):
            stored.again.append(why)
        if refused:
            override_bricks = None  # they are on the bus by now, and some of them leave it
            self.make_room(refused=refused)
        return self._sync_kv_once(override_bricks, model_id, view, skip_mount, system_prompt, tries, refused)

    def _follow_saves(self) -> None:
        """Tell the watcher which files are loaded now, and that something has ended."""
        with self._lock:
            on = not self._closed and self.config_store.get("compile_on_save") == "on" and isinstance(self.adapter, HeliosAdapter)
            files = {
                str(f) for b in self.active_bricks if b.get("ttl_turns") is None and not b.get("cut_and_changed") for f in _files_of(b)
            } if on else ()
        self.on_save.follow(files)
        self.on_save.ring()

    # ------------------------------------------------------------------
    # A full card
    # ------------------------------------------------------------------

    def _touch(self, ids: Iterable[str]) -> None:
        with self._lock:
            self._used.update(zip(ids, itertools.count(max(self._used.values(), default=0) + 1)))

    def files_aside(self, view: CallerView) -> list[str]:
        """Files that had to leave a full card, as far as this view may see them."""
        with self._lock:
            names = dict.fromkeys(f for b in self.vault_bricks.values() if b.get("aside") for f in _files_of(b))
            here = {f for b in self.active_bricks for f in _files_of(b)} if names else set()
        return [f for f in names if f not in here and self.is_path_visible_in_view(f, view)]

    def _files_on_card(self) -> list[dict[str, Any]]:
        """Loaded files that are bricks or will be with the next question. Small ones go along as text and need no room."""
        with self._lock:
            files = [b for b in self.active_bricks if _files_of(b) and b.get("tier") not in ("T0", "W0")]
        return [b for b in files if not b.get("lookalike") and (b.get("residency") == "VRAM_ACTIVE" or len(_format_brick_body(b)) >= 900)]

    @contextlib.contextmanager
    def room_for_question(
        self, key: Any, files: Collection[str], view: CallerView, said: Optional[Mapping[str, Any]] = None, answer: int = 0,
    ) -> Iterator[None]:
        """Before a question goes out: files that it needs come back, and the rest makes room for them.

        `said`: the server's numbers, if the caller has just read them. Else they are read only while something is aside or
        kept without being loaded.
        While something is aside, no other question moves files until the bricks of this one are joined.
        """
        self._room_lock.acquire()
        held = True
        try:
            with self._lock:
                aside = [i for i, b in self.vault_bricks.items() if b.get("aside")]
                back = [i for i in aside if set(_files_of(self.vault_bricks[i])) & set(files)]
                back = [i for i in back if i not in self._too_much.get(key, ())]
                needed = {b["id"] for b in self.active_bricks if set(_files_of(b)) & set(files)} | set(back)
                self._asked_in_a_row += key not in self._needed_now  # not for every round
                self._needed_now[key] = needed
            self._touch(sorted(needed))
            if said is not None or aside or self.kept.handles():
                self.call_back(back, view)
                self.make_room(said, answer)
            if not any(b.get("aside") for b in list(self.vault_bricks.values())):
                self._room_lock.release()
                held = False
            yield
        finally:
            if held:
                self._room_lock.release()

    def call_back(self, ids: Collection[str], view: CallerView) -> None:
        """Put files back into the deck. The next sync brings the same bricks back, or compiles those that are lost."""
        self._room_moves += bool(ids)
        with self.defer_kv_sync():
            for i in ids:
                with self._lock:
                    if not self.vault_bricks.get(i, {}).get("aside"):
                        continue  # back already, or taken out by the person meanwhile
                    before = self.vault_bricks[i]["residency"]
                    self.vault_bricks[i]["residency"] = "TEXT_ONLY"  # `extract_brick` fetches it, when there is room
                try:
                    self.mount_entity(i, view=view, actor=view.principal, undo=False)
                except (KeyError, FileNotFoundError, AccessDeniedByGuardrail):  # hidden, or cut and changed meanwhile
                    with self._lock:
                        if i in self.vault_bricks:
                            self.vault_bricks[i]["residency"] = before

    def _load_again(self, ids: Collection[str]) -> None:
        self.call_back(ids, self.resolve_view(None, actor="human"))
        self.make_room()
        self._try_sync_kv_nonfatal()

    def bring_back(self, files: Collection[str]) -> dict[str, Any]:
        """The person wants files back that had to leave a full card. They stay, and others leave if there is no room for all."""
        wanted = {str(f) for f in files}
        with self._lock:
            ids = [i for i, b in self.vault_bricks.items() if b.get("aside") and wanted & set(_files_of(b))]
            if ids:
                self._stay = set(ids)  # only the last ones: if all had to stay, the next question would find no room
        if ids:
            self._load_again(ids)
        here = wanted & self.loaded_files(self.resolve_view(None, actor="human"))
        return {"ok": True, "back": sorted(here), "text": full_card.back_text(len(here), len(wanted))}

    def room_for_one_more(self, tokens: int) -> bool:
        """Would a file of this size fit beside all that is loaded, so that the next question moves nothing out of the way?"""
        adapter = self.adapter
        with self._lock:
            loaded = sum(int(b.get("tokens") or 0) for b in self.active_bricks)
        most = self._most_to_send(adapter, adapter.health())
        if most and loaded + tokens > most:
            return False
        if not isinstance(adapter, HeliosAdapter) or not self._adapter_holds_kv():
            return True
        with self._room_lock:
            for again in (True, False):
                room = full_card.Room(adapter.metrics())
                want = room.for_bricks([*self._files_on_card(), {"tokens": tokens}]) + room.for_answer(self.default_max_tokens) if room.known else 0
                if not room.known or want <= room.free:
                    return True
                if not again or not self.kept.handles():
                    break
                self.kept.give(want, room)
        return False

    def make_room(self, said: Optional[Mapping[str, Any]] = None, answer: int = 0, refused: int = 0) -> None:
        """Take files off a full card until the question fits. Tells it in one line with a way back.

        First what nobody has loaded and is only kept on the card, as much of it as is needed. Then the longest unused files.
        `refused`: so often the server has just said no; then something has to leave, whatever the numbers say.
        """
        adapter = self.adapter
        if not isinstance(adapter, HeliosAdapter) or not self._adapter_holds_kv():
            return
        with self._room_lock:
            room = full_card.Room(adapter.metrics() if said is None else said)
            if not room.known and not refused:
                return
            answer = answer or getattr(self, "default_max_tokens", DEFAULT_THINKING_MAX_TOKENS)
            loaded = self._files_on_card()
            must = room.for_bricks(loaded) if room.known else 0
            want = must + room.for_answer(answer) if room.known else 0
            if want <= room.free and not refused:
                return
            if some := len(self.kept.handles()):  # every refusal costs seconds: half of them, and all the next time
                room = self.kept.give(want, room, at_least=-(-some // 2) if refused == 1 and room.known else some if refused else 0)
                if want <= room.free or not room.known:
                    return
            before, room = room, self.kept.neighbours.take(adapter, want, room, at_least=int(refused > 0))
            if room is not before and (want <= room.free or not room.known):
                return
            loaded = self._files_on_card()
            with self._lock:
                newest = max((b["id"] for b in loaded), key=lambda i: self._used.get(i, 0), default=None)
                stay = {newest, *self._stay}.union(*self._needed_now.values())
                if (mine := getattr(self._chat_ctx, "may_leave", None)) is not None:  # a pilot moves nobody else's files
                    stay |= {b["id"] for b in loaded if not mine(str(b["id"]))}
                may_go = [b for b in loaded if not (b.get("pinned") or b.get("tier") == "T2" or b["id"] in stay)]
                may_go.sort(key=lambda b: (not b.get("fetched"), self._used.get(b["id"], 0)))  # first what no person has loaded
                lines = {b["id"]: bf.front_ids(rec) for b in loaded if (rec := self._fronts.recs.get(b["id"]))}
                own = next(iter(self._needed_now)) if len(self._needed_now) == 1 else None
                too_much = bool(refused) and not may_go and own is not None and mine is None
                if too_much:  # only the files of the one question that is asked are left: it goes on with those that fit
                    needed = self._needed_now[own]
                    may_go = [b for b in loaded if b["id"] in needed and not (b.get("pinned") or b.get("tier") == "T2" or b["id"] in {newest, *self._stay})]
                    may_go.sort(key=lambda b: self._used.get(b["id"], 0))
            gain = room.freed_by(may_go, lines) if room.known else 0
            goal = want if gain >= want - room.free else must  # the answer's room only if it can be had
            leave: list[dict[str, Any]] = []
            freed = 0
            for b in may_go:
                if freed >= goal - room.free and len(leave) >= 2 ** (refused - 1) * bool(refused):
                    break
                leave.append(b)
                freed = room.freed_by(leave, lines) if room.known else 0
            if refused and not leave:
                need = room.for_bricks(loaded) if room.known else 0
                raise full_card.CardFullError(full_card.full_text(
                    room, need, len(loaded), sum(bool(b.get("pinned")) for b in loaded),
                    sum(b["id"] in self._stay for b in loaded), KV_BYTES_PER_PAGE,
                ))
            if leave and too_much:
                ids = {str(b["id"]) for b in leave}
                with self._lock:
                    self._needed_now[own] -= ids
                    self._too_much.setdefault(own, set()).update(ids)
            if leave:
                self._put_aside(adapter, leave, full_card.too_much_text(len(leave)) if too_much else "")

    def free_for(self, want: int) -> None:
        """Let go of what nobody has loaded, here and in other KVDecks on this computer, as far as so many pages need it."""
        if isinstance(self.adapter, HeliosAdapter):
            room = self.kept.give(want, full_card.Room(self.adapter.metrics()))
            self.kept.neighbours.take(self.adapter, want, room)
            self._metrics_cache_ts = 0.0

    def _put_aside(self, adapter: HeliosAdapter, bricks: Sequence[Mapping[str, Any]], text: str = "") -> None:
        """Out of the deck: into the computer's memory if its reserve allows it, else as text that is compiled when needed."""
        self._room_moves += 1
        ids = [str(b["id"]) for b in bricks]
        there: dict[str, dict[str, Any]] = {}
        on_card = [h for i in ids if (h := self._active_helios_ids.get(i))]
        parts = [on_card[at : at + MAX_APPLY_IDS] for at in range(0, len(on_card), MAX_APPLY_IDS)]
        while parts:
            part = parts.pop(0)
            res = adapter.park_bricks(part, strip=False)
            there = res["there"] or there
            if not res["ok"]:  # no room for all of these: perhaps for some
                parts = [[h] for h in part] if len(part) > 1 else []
        whole = {h for h in on_card if (r := there.get(h)) and r.get("tier") == "ram" and not r.get("state_stripped")}
        gone = [h for h in on_card if h not in whole]
        with self._lock:
            moved = [b for b in self.active_bricks if b["id"] in ids]
            self.active_bricks = [b for b in self.active_bricks if b["id"] not in ids]
            for b in moved:
                h = self._active_helios_ids.pop(b["id"], None)
                self._active_brick_keys.pop(b["id"], None)
                self.brick_page_map.pop(b["id"], None)
                out = {**b, "tier": "T4", "aside": True, "residency": "RAM_WARM" if h in whole else "TEXT_ONLY"}
                for key in ("helios_brick_id", "last_mount_source", "state_kind"):
                    out.pop(key, None)
                if h in whole:
                    out.update(helios_brick_id=h, state_kind="WHOLE", ram_bytes=int(there[h].get("ram_bytes") or 0))
                    self._in_memory.add(h)
                self.vault_bricks[b["id"]] = out
            self._note_lost(there or None)
            self.bus_revision += 1
            self._update_active_lens_membership()
        if gone:
            adapter.let_go(self, gone)
        self.tell_aside(ids, text)

    def tell_aside(self, ids: Sequence[str], text: str = "") -> None:
        """These bricks have just left a full card: remember why, and say so in one line with a way back. No names: agents listen too."""
        with self._lock:
            here = [b for i in ids if (b := self.vault_bricks.get(i))]
            for b in here:
                b["aside"] = True
            in_memory = sum(b.get("residency") == "RAM_WARM" for b in here)
        self._save_persisted_vault()
        text = text or full_card.moved_text(in_memory, len(here) - in_memory)
        ev = self._push_undo("kv_room", text, {"ids": list(ids)})
        line = {"text": text, "undo_event_id": ev["id"]}
        self.room_told.append(line)
        self.emit("card_full", line)
        self.emit("state_sync", {"reason": "card_full", "bus_revision": self.bus_revision})

    def _sync_kv(
        self,
        override_bricks: Optional[list[dict[str, Any]]],
        model_id: str,
        view: Optional[CallerView],
        skip_mount: bool,
        system_prompt: Optional[str],
        plan: Optional[_ReaderPlan],
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        forgotten = self._fronts.forgotten  # before anything is read
        holds_kv = self._adapter_holds_kv()
        mounted_residency = "VRAM_ACTIVE" if holds_kv else "TEXT_ONLY"
        is_narrowed_view = view is not None and (view.horizon_rank is not None or view.strip_summaries)
        eff_view = self.resolve_view(view, actor="agent")

        if override_bricks is not None and not is_narrowed_view:
            with self._lock:
                self.active_bricks = copy.deepcopy(override_bricks)
                self.bus_revision += 1
                self._hold_cuts()

        ahead = plan is not None and plan.before is not None  # compile only, and leave everything else to the question

        # A local plan can skip extraction only after checking registry liveness.
        fast_key_prefix: Optional[tuple[Any, ...]] = None
        if override_bricks is None and not is_narrowed_view and skip_mount:
            eff_sp_for_key = (
                str(system_prompt)
                if (system_prompt is not None and str(system_prompt).strip())
                else (self._default_brick_system_prompt or STUDIO_SYS_PROMPT)
            )
            with self._lock:
                pre_sig = tuple(
                    (
                        b["id"],
                        b.get("tier"),
                        b.get("rev"),
                        b.get("residency"),
                        b.get("content_hash") or _content_hash(str(b.get("content") or "")),
                        self._active_helios_ids.get(b["id"]),
                        b.get("last_mount_source"),
                        (self._fronts.recs.get(b["id"]) or {}).get("front"),
                    )
                    for b in self.active_bricks
                )
                pre_rev = self.bus_revision
                fast_key_prefix = (
                    id(self.adapter),
                    plan.adapter.registry_revision if plan else None,
                    model_id or getattr(self.adapter, "_last_model_id", ""),
                    _content_hash(eff_sp_for_key),
                    eff_view.principal,
                    eff_view.horizon_rank,
                    eff_view.strip_summaries,
                    tuple(sorted(eff_view.extra_deny_tags)),
                    bool(self._active_coding_runners),  # look-alike bricks are kept apart only outside a coding run
                    tuple(b["id"] for b in self.active_bricks if self._is_other_threads_brick(b)),  # each conversation sees its own tool results
                    self.compose_setting(),
                )
                pre_fast_key = (pre_rev, *fast_key_prefix, pre_sig)
                if (
                    not self._pending_patch_ids
                    and pre_fast_key == self._last_sync_fast_key
                    and self._last_sync_fast_res is not None
                    and self._compile_again is None
                    and self._joined_still_visible(eff_view, [m["id"] for m in self._last_sync_fast_res.get("brick_meta") or []])
                ):
                    cached = dict(self._last_sync_fast_res)
                    cached["compose_ms"] = 0.0
                    cached["extract_total_ms"] = 0.0
                    cached["wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                    cached["fast_path_hit"] = True
                    return cached

        if not is_narrowed_view:
            self._ensure_t0_anchor_if_needed(view=eff_view)

        with self._lock:
            self._hold_cuts()  # again: another thread may have loaded a text that it had read before a cut
            source_bricks = self._held_copies(override_bricks) if (override_bricks is not None and is_narrowed_view) else list(self.active_bricks)
            ordered = self._order_bricks_by_laws(source_bricks)
            snap_rev = self.bus_revision

        # Defense-in-depth Layer 1 + CallerView choke point before ANY token touches GPU VRAM
        safe_bricks = self.filter_bricks_for_view(ordered, eff_view, include_auto_t0=True)
        safe_ids = {b["id"] for b in safe_bricks}
        for b in ordered:
            if b.get("tier") == "T0" and (b.get("auto_generated") or b.get("id") == "t0_repo_anchor"):
                continue
            if b["id"] not in safe_ids and not self._tool_brick_owner(b):
                self.guardrails.record_audit("kv_sync_drop", "kernel", b["id"], "deny", "Stripped denied/out-of-view brick before GPU mount")

        # The coding agent rereads files with its own tools and shortens inline text, so it keeps its bricks.
        apart = LOOKALIKES_AS_TEXT and holds_kv and not self._active_coding_runners
        twins = lookalike_ids([b for b in safe_bricks if b.get("tier") != "T0"]) if apart else set()
        gpu_bricks: list[dict[str, Any]] = []
        inline_bricks: list[dict[str, Any]] = []
        for b in safe_bricks:
            if str(b.get("residency") or "") in ("RAM_WARM", "NVME_COLD"):
                continue
            body = _format_brick_body(b)
            if b.get("tier") == "T0" or b.get("force_gpu") or (len(body) >= 900 and b["id"] not in twins):
                gpu_bricks.append(b)
            else:
                inline_bricks.append(b)

        # Slot 0 made for one file only: if the server refuses it, the file still gets its brick.
        only_one = any(self._is_auto_anchor(b) for b in gpu_bricks) and sum(
            b.get("tier") != "T0" and b.get("kind") != "tool_output" and bool(b.get("content")) for b in safe_bricks
        ) < 2
        # The only text is joined as a brick even when it is short; the coding agent sends short texts along itself.
        if inline_bricks and (not gpu_bricks or only_one and len(gpu_bricks) == 1 and not self._coding_symbol_anchor):
            gpu_bricks.append(inline_bricks.pop())

        if ahead and not gpu_bricks:
            return {}
        if not gpu_bricks:
            with self._lock:
                orphan_ids = list(self._active_helios_ids.keys())
                self._park_map()
                self._active_helios_ids.clear()
                self._active_brick_keys.clear()
                self._front_waiting, self._joined_bodies = [], {}
                self.brick_page_map = {}
                for b in self.active_bricks:
                    if holds_kv and (b.get("tier") == "T0" or b.get("id") == "t0_repo_anchor"):
                        b["residency"] = "VRAM_WARM"
                    else:
                        b["residency"] = "TEXT_ONLY"
                self.last_mount_info = {
                    "bus_revision": snap_rev,
                    "checkpoint_id": None,
                    "compose_ms": 0.0,
                    "extract_total_ms": 0.0,
                    "total_tokens": 0,
                    "total_pages": 0,
                    "inline_count": 0,
                    "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "synced_at": round(time.time(), 3),
                }
            if hasattr(self.adapter, "reset_last_alloc"):
                try:
                    self.adapter.reset_last_alloc()  # type: ignore[attr-defined]
                except Exception:
                    pass
            for oid in orphan_ids:
                if oid == "t0_repo_anchor":
                    # Leave warm anchor in Helios as VRAM_WARM or evict cleanly; never keep it VRAM_ACTIVE
                    continue
                try:
                    self.adapter.evict_brick(oid)
                except Exception:
                    pass
            try:
                self.refresh_catalog(include_engine_bricks=False)
            except Exception:
                pass
            empty_res = {**self.last_mount_info, "brick_meta": [], "vram_map": self.adapter.vram_map()}
            if fast_key_prefix is not None:
                with self._lock:
                    post_sig_empty = tuple(
                        (
                            b["id"],
                            b.get("tier"),
                            b.get("rev"),
                            b.get("residency"),
                            b.get("content_hash") or _content_hash(str(b.get("content") or "")),
                            self._active_helios_ids.get(b["id"]),
                            b.get("last_mount_source"),
                            (self._fronts.recs.get(b["id"]) or {}).get("front"),
                        )
                        for b in self.active_bricks
                    )
                    self._last_sync_fast_key = (self.bus_revision, *fast_key_prefix, post_sig_empty)
                    self._last_sync_fast_res = dict(empty_res)
            return empty_res

        # Engine Law #10: Slot-0 Primer & Repo-Anchor Subspace Coherence.
        # When Slot 0 is a T0 anchor, every non-T0 brick extracts with `primer_text == Slot 0` verbatim.
        t0_gpu_brick = next((b for b in gpu_bricks if b.get("tier") == "T0"), None)
        if t0_gpu_brick and str(t0_gpu_brick.get("content") or "").strip():
            stable_primer = _format_brick_body(t0_gpu_brick)
        else:
            stable_primer = self._stable_calibration_primer(view=eff_view)

        with self._lock:
            prev_mounted_ids = list(self._last_mounted_brick_ids)
            pending_edit_ctx = self._pending_edit_context
            if not ahead:
                self._pending_edit_context = None
            if system_prompt is not None and str(system_prompt).strip():
                self._default_brick_system_prompt = str(system_prompt)
            eff_sys_prompt = self._default_brick_system_prompt or STUDIO_SYS_PROMPT

        user_bricks = [b for b in gpu_bricks if b.get("tier") != "T0"]
        no_slot0 = False
        fronts: dict[str, tuple[str | bf.LateText, dict[str, Any]]] = {}
        front_texts: dict[str, str] = {}
        waiting: list[str] = []
        if holds_kv:
            fronts, front_texts = self._plan_fronts(
                user_bricks, stable_primer, t0_gpu_brick, eff_view,
                remember=not is_narrowed_view, joined_before=prev_mounted_ids, system_prompt=eff_sys_prompt,
                again=self._compile_again, waiting=waiting,
                late_text=getattr(self.adapter.extract_brick, "__func__", None) is HeliosAdapter.extract_brick,  # which can do with the hash
            )

        def _do_extract_and_mount(retry: bool = True) -> tuple[dict[str, Any], list[dict[str, Any]], float]:
            nonlocal no_slot0
            no_slot0 = False
            helios_ids: list[str] = []
            extract_total_ms = 0.0
            meta_list: list[dict[str, Any]] = []
            mutated_indices: list[int] = []
            uncached_indices: list[int] = []
            page_cursor = 0
            for slot_idx, b in enumerate(gpu_bricks):
                body = self._whole_pages(_format_brick_body(b), eff_sys_prompt if b.get("tier") == "T0" else None)
                with self._lock:
                    is_patch_pending = b["id"] in self._pending_patch_ids
                    if is_patch_pending and not ahead:
                        self._pending_patch_ids.discard(b["id"])
                eff_primer = None if b.get("tier") == "T0" else fronts[str(b["id"])][0] if fronts else stable_primer
                cur_key = (
                    _content_hash(body),
                    "root" if not eff_primer else _content_hash(eff_primer) if isinstance(eff_primer, str) else eff_primer.sha[:16],
                    _content_hash(eff_sys_prompt),
                )
                reloaded_hid = str(b.get("helios_brick_id") or "")
                is_fast_reloaded = (
                    str(b.get("last_mount_source") or "") in ("ram_reload", "nvme_reload")
                    and bool(reloaded_hid)
                    and self._handle_keys.get(reloaded_hid) == cur_key  # the same text behind the same front
                    and reloaded_hid not in getattr(self.adapter, "_away", ())  # and with its state
                    and (plan is None or plan.resident is None or reloaded_hid in plan.resident)
                    and not is_patch_pending
                )
                content_changed = False
                if is_fast_reloaded:
                    ex_wall_ms = 0.0
                    new_hid = reloaded_hid
                    toks_est = max(64, int(b.get("tokens") or estimate_tokens(body)))
                    info = {
                        "helios_brick_id": new_hid,
                        "tokens": toks_est,
                        "pages": max(1, int(b.get("pages") or max(1, toks_est // 16))),
                        "cached": True,
                        "extract_ms": 0.0,
                        "tokens_provenance": "reloaded",
                        "pages_provenance": "reloaded",
                    }
                    ex_kind = "reload"
                else:
                    with self._lock:
                        prev_hid = self._active_helios_ids.get(b["id"])
                        prev_key = self._active_brick_keys.get(b["id"])
                    content_changed = bool(prev_hid) and prev_key != cur_key
                    # Helios retires exact revisions only after all readers let go.
                    if content_changed and not is_patch_pending and not isinstance(self.adapter, HeliosAdapter):
                        try:
                            self.adapter.evict_brick(b["id"])
                        except Exception:
                            pass
                        with self._lock:
                            self._active_helios_ids.pop(b["id"], None)
                            self._active_brick_keys.pop(b["id"], None)
                    t_ex = time.perf_counter()
                    extract = plan.extract if plan else self.adapter.extract_brick
                    stopping.check()
                    try:
                        info = extract(
                            brick_id=b["id"],
                            body_text=body,
                            system_prompt=eff_sys_prompt,
                            primer_text=eff_primer,
                            model_id=model_id,
                        )
                    except RuntimeError as e:
                        if not (only_one and b is t0_gpu_brick) or isinstance(e, ServerBusyError):
                            raise
                        no_slot0 = True
                        continue
                    ex_wall_ms = (time.perf_counter() - t_ex) * 1000.0
                    new_hid = info["helios_brick_id"]
                    if not info.get("cached") and (looked := getattr(self._looked, "files", None)):
                        looked.clear()  # a compile takes long: every file is looked at again
                    # Only a changed text is an edit; the same text behind another front is a plain compile.
                    text_changed = bool(prev_hid) and prev_key is not None and prev_key[0] != cur_key[0]
                    ex_kind = "patch" if (is_patch_pending or text_changed) else "extract"
                    if isinstance(self.adapter, HeliosAdapter) and b.pop("last_mount_source", None):
                        b.pop("state_kind", None)  # whole again
                if ahead:
                    continue
                with self._lock:
                    self._active_brick_keys[b["id"]] = cur_key
                    self._handle_keys[new_hid] = cur_key
                    if str(b["id"]) in fronts:
                        self.kept.note(new_hid, b, fronts[str(b["id"])][1])

                if is_patch_pending or content_changed:
                    mutated_indices.append(slot_idx)
                if not info.get("cached", False) and not is_fast_reloaded:
                    uncached_indices.append(slot_idx)

                self.perf.record_indexing(
                    kind=ex_kind,
                    brick_id=b["id"],
                    label=str(b.get("title") or b.get("file") or b["id"]),
                    n_tokens=int(info["tokens"]),
                    n_pages=int(info["pages"]),
                    elapsed_ms=ex_wall_ms,
                    cached=bool(info.get("cached", False)),
                    provenance=str(info.get("tokens_provenance") or "measured"),
                )
                helios_ids.append(new_hid)
                if not info.get("cached"):
                    extract_total_ms += float(info.get("extract_ms", 0.0))
                    if stored := getattr(self._doing, "stored", None):
                        stored.ms[new_hid] = stored.ms.get(new_hid, 0.0) + float(info.get("extract_ms", 0.0))
                p_start = page_cursor
                p_end = page_cursor + int(info["pages"])
                page_cursor = p_end
                meta_list.append({
                    "id": b["id"],
                    "title": b.get("title", b["id"]),
                    "file": b.get("file"),
                    "tier": b.get("tier", "T1"),
                    "residency": mounted_residency,
                    "helios_brick_id": new_hid,
                    "tokens": int(info["tokens"]),
                    "pages": int(info["pages"]),
                    "tokens_provenance": info.get("tokens_provenance", "derived"),
                    "pages_provenance": info.get("pages_provenance", "derived"),
                    "page_start": p_start,
                    "page_end": p_end,
                    "cached": bool(info.get("cached", False)),
                    "extract_ms": round(float(info.get("extract_ms", 0.0)), 2),
                    "wall_ms": round(ex_wall_ms, 2),
                    "page_spans_authoritative": False,
                    "page_spans_kind": "proportional_char_estimate",
                    "page_spans": _compute_line_page_spans(str(b.get("content") or ""), p_start, int(info["pages"])),
                })
            try:
                t_mb = time.perf_counter()
                has_stripped = any(came_without_state(b) for b in gpu_bricks)
                # Unstripped primer-conditioned <=2 bricks ([b0, f1]) stay naive_last (#376 Bug #2);
                # 3..7 bricks (or RAM/NVMe-reloaded STRIPPED bricks) use decay_blend;
                # K >= compose_mode_k_threshold (default 8) switches automatically to jepa_gdn_ortho_sym_norm,
                # all while the workspace has not chosen a mode.
                eff_compose_mode = select_compose_mode_for_k(
                    len(helios_ids),
                    k_threshold=int(self.config_store.get("compose_mode_k_threshold")),
                    setting=self.compose_setting(),
                    stripped=has_stripped,
                )
                if skip_mount:
                    tot_toks = sum(int(m["tokens"]) for m in meta_list)
                    tot_pages = sum(int(m["pages"]) for m in meta_list)
                    mount_res = {
                        "checkpoint_id": None,
                        "compose_ms": 0.0,
                        "compose_mode": eff_compose_mode,
                        "total_tokens": tot_toks,
                        "total_pages": tot_pages,
                    }
                else:
                    mount_res = self.adapter.mount_bus(helios_ids, compose_mode=eff_compose_mode, gamma=0.65)
                    mount_res["compose_mode"] = eff_compose_mode
                    mb_wall_ms = (time.perf_counter() - t_mb) * 1000.0
                    raw_compose_ms = float(mount_res.get("compose_ms") or 0.0)
                    eff_compose_ms = raw_compose_ms if raw_compose_ms > 0.0 else mb_wall_ms

                    # Compute exact edit position % (0% = start of mounted context, 100% = end/append)
                    meta_tot_toks = sum(int(m["tokens"]) for m in meta_list)
                    denom_toks = max(meta_tot_toks, int(mount_res.get("total_tokens") or 0))
                    edit_pos_pct: float = 0.0
                    edit_toks: int = denom_toks
                    if mutated_indices:
                        first_idx = mutated_indices[0]
                        prefix_toks = sum(int(meta_list[i]["tokens"]) for i in range(first_idx))
                        edit_pos_pct = round((prefix_toks / float(denom_toks)) * 100.0, 2) if denom_toks > 0 else 0.0
                        edit_toks = sum(int(meta_list[i]["tokens"]) for i in mutated_indices)
                    elif isinstance(pending_edit_ctx, dict):
                        edit_pos_pct = float(pending_edit_ctx.get("edit_position_pct") or 0.0)
                        edit_toks = int(pending_edit_ctx.get("edit_tokens") or 0)
                    elif uncached_indices:
                        if len(uncached_indices) == len(meta_list):
                            edit_pos_pct = 0.0
                            edit_toks = denom_toks
                        else:
                            first_idx = uncached_indices[0]
                            prefix_toks = sum(int(meta_list[i]["tokens"]) for i in range(first_idx))
                            edit_pos_pct = round((prefix_toks / float(denom_toks)) * 100.0, 2) if denom_toks > 0 else 0.0
                            edit_toks = sum(int(meta_list[i]["tokens"]) for i in uncached_indices)
                    else:
                        cur_ids = [m["id"] for m in meta_list]
                        if not prev_mounted_ids:
                            edit_pos_pct = 0.0
                            edit_toks = denom_toks
                        else:
                            div_idx = 0
                            max_cmp = min(len(prev_mounted_ids), len(cur_ids))
                            while div_idx < max_cmp and prev_mounted_ids[div_idx] == cur_ids[div_idx]:
                                div_idx += 1
                            if div_idx < len(cur_ids):
                                prefix_toks = sum(int(meta_list[i]["tokens"]) for i in range(div_idx))
                                edit_pos_pct = round((prefix_toks / float(denom_toks)) * 100.0, 2) if denom_toks > 0 else 0.0
                                edit_toks = sum(int(meta_list[i]["tokens"]) for i in range(div_idx, len(meta_list)))
                            else:
                                edit_pos_pct = 100.0
                                edit_toks = 0

                    kv_samp = self.perf.record_kvlink(
                        rev=snap_rev,
                        n_bricks=len(helios_ids),
                        total_tokens=int(mount_res["total_tokens"]),
                        total_pages=int(mount_res["total_pages"]),
                        compose_ms=eff_compose_ms,
                        bytes_moved=mount_res.get("bytes_moved"),
                        read_ms=mount_res.get("read_ms"),
                        verify_ms=mount_res.get("verify_ms"),
                        upload_ms=mount_res.get("upload_ms"),
                        rope_shift_ms=mount_res.get("rope_shift_ms"),
                        deltanet_ms=mount_res.get("deltanet_ms"),
                        query_tail_ms=mount_res.get("query_tail_ms"),
                        ttft_ms=mount_res.get("ttft_ms"),
                        io_mode=mount_res.get("io_mode"),
                        brick_format=mount_res.get("brick_format"),
                        crc_verified=mount_res.get("crc_verified"),
                        identity_verified=mount_res.get("identity_verified"),
                        edit_position_pct=edit_pos_pct,
                        edit_tokens=edit_toks,
                        backend_mode=getattr(self.adapter, "name", None),
                        provenance="measured" if raw_compose_ms > 0.0 else "derived",
                    )
                    with self._lock:
                        self._last_kvlink_sample = kv_samp
            except RuntimeError as e:
                if retry and "unknown brick_id" in str(e).lower() and hasattr(self.adapter, "invalidate_cache_ids"):
                    self.adapter.invalidate_cache_ids(helios_ids)  # type: ignore[attr-defined]
                    return _do_extract_and_mount(retry=False)
                raise
            return mount_res, meta_list, extract_total_ms

        mount_res, brick_meta, extract_total_ms = _do_extract_and_mount()
        if ahead:
            return {}
        page_map = {m["id"]: m for m in brick_meta}

        # Evict any orphan bricks that were previously tracked on the GPU bus but are no longer active
        new_active_ids = {m["id"] for m in brick_meta}
        with self._lock:
            if self._fronts.forgotten != forgotten and not plan:
                raise ForgottenMeanwhile([m["id"] for m in brick_meta if not m.get("cached")])
            if plan and (self.bus_revision != snap_rev or self.adapter is not plan.adapter):
                raise RuntimeError("Studio bus changed while extracting the Helios plan")
            if not is_narrowed_view:
                self._last_mounted_brick_ids = [m["id"] for m in brick_meta]
            orphan_ids = [] if is_narrowed_view else [bid for bid in self._active_helios_ids if bid not in new_active_ids]
            if bf.MAP_ID in orphan_ids:
                self._park_map()
            for oid in orphan_ids:
                self._active_helios_ids.pop(oid, None)
                self._active_brick_keys.pop(oid, None)
            if not is_narrowed_view:
                self._front_waiting = list(waiting)
                for m in brick_meta:
                    before = self._active_helios_ids.get(m["id"]) or self._parked.get(m["id"])  # parked: just put back
                    if before != m["helios_brick_id"]:
                        self._keep_spare(m["id"], before)
                    self._active_helios_ids[m["id"]] = m["helios_brick_id"]

                # Update residency on active_bricks without erasing human-mounted bricks outside policy view
                anew = {b["id"] for b in gpu_bricks if "last_mount_source" not in b}
                for b in self.active_bricks:
                    if b["id"] in anew and b.pop("last_mount_source", None):
                        b.pop("state_kind", None)
                    b["lookalike"] = b["id"] in twins
                    if b["id"] in page_map:
                        pm = page_map[b["id"]]
                        b["tokens"] = pm["tokens"]
                        b["pages"] = pm["pages"]
                        b["tokens_provenance"] = pm["tokens_provenance"]
                        b["pages_provenance"] = pm["pages_provenance"]
                        b["page_start"] = pm["page_start"]
                        b["page_end"] = pm["page_end"]
                        b["helios_brick_id"] = pm["helios_brick_id"]
                        b["residency"] = mounted_residency
                    else:
                        b["residency"] = "TEXT_ONLY"
                self.brick_page_map = page_map
                live = {*self._active_helios_ids.values(), *(v.get("helios_brick_id") for v in self.vault_bricks.values())}
                self._handle_keys = {h: key for h, key in self._handle_keys.items() if h in live}
                self._joined_bodies = {
                    str(b["id"]): fronts[str(b["id"])][1]["body"] for b in user_bricks if fronts and not bf.is_private(b)
                }
                if fronts:
                    taken_out = {  # and what is in the deck, but goes along as plain text
                        # as in `_whole_pages`, or a file that names one of the chat's own signs looks as if a line of it were gone
                        str(b["id"]): _sanitize_brick_body_text(_format_brick_body(b)) for b in (*self.vault_bricks.values(), *self.active_bricks)
                        if b.get("id") and b.get("content") and not bf.is_private(b)
                    }
                    others = {i: bf.sha(t) for i, t in taken_out.items() if i not in self._joined_bodies}
                    front_texts = {**front_texts, **{others[i]: taken_out[i] for i in others}}
                    for i in self._fronts.publish({i: rec for i, (_, rec) in fronts.items()}, front_texts, self._joined_bodies, others):
                        self._parked.pop(i, None)  # compiled behind a line that is deleted now
                        if i in self.vault_bricks:
                            self.vault_bricks[i]["residency"] = "TEXT_ONLY"
                            for key in ("helios_brick_id", "last_mount_source", "state_kind"):
                                self.vault_bricks[i].pop(key, None)
            shared_pages_reused = int(mount_res.get("shared_pages_reused") or 0)
            allocated_pages = int(mount_res.get("allocated_pages") or 0)
            view_cache_hit = bool(mount_res.get("view_cache_hit", False))
            cached_brick_tokens = sum(int(m["tokens"]) for m in brick_meta if m.get("cached"))
            reused_page_tokens = shared_pages_reused * 64
            # A text backend's "cached" only means the text was seen before; the model still reads all of it.
            avoided_this_mount = max(cached_brick_tokens, reused_page_tokens) if holds_kv else 0

            mount_summary = {
                "bus_revision": snap_rev,
                "checkpoint_id": mount_res["checkpoint_id"],
                "helios_brick_ids": [m["helios_brick_id"] for m in brick_meta],
                "compose_mode": mount_res["compose_mode"],
                "compose_ms": round(float(mount_res["compose_ms"]), 2),
                "extract_total_ms": round(extract_total_ms, 2),
                "compiled_count": sum(1 for m in brick_meta if not m["cached"]),
                "compile_wall_ms": round(sum(m["wall_ms"] for m in brick_meta if not m["cached"]), 2),
                "total_tokens": int(mount_res["total_tokens"]),
                "total_pages": int(mount_res["total_pages"]),
                "shared_pages_reused": shared_pages_reused,
                "allocated_pages": allocated_pages,
                "view_cache_hit": view_cache_hit,
                "tokens_recompute_avoided": avoided_this_mount,
                "inline_count": len(inline_bricks),
                "waiting_ids": waiting,
                "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "synced_at": round(time.time(), 3),
            }
            if not is_narrowed_view:
                self.last_mount_info = mount_summary
                if not skip_mount:
                    self._shared_vram_stats["mount_count"] = int(self._shared_vram_stats.get("mount_count") or 0) + 1
                    self._shared_vram_stats["last_shared_pages_reused"] = shared_pages_reused
                    self._shared_vram_stats["last_allocated_pages"] = allocated_pages
                    self._shared_vram_stats["last_view_cache_hit"] = view_cache_hit
                    self._shared_vram_stats["cumulative_shared_pages_reused"] = (
                        int(self._shared_vram_stats.get("cumulative_shared_pages_reused") or 0) + shared_pages_reused
                    )
                    self._shared_vram_stats["cumulative_allocated_pages"] = (
                        int(self._shared_vram_stats.get("cumulative_allocated_pages") or 0) + allocated_pages
                    )
                    if view_cache_hit:
                        self._shared_vram_stats["view_cache_hits"] = int(self._shared_vram_stats.get("view_cache_hits") or 0) + 1
                    self._shared_vram_stats["tokens_recompute_avoided"] = (
                        int(self._shared_vram_stats.get("tokens_recompute_avoided") or 0) + avoided_this_mount
                    )

        for oid in orphan_ids:
            if oid in self._parked:
                continue
            try:
                self.adapter.evict_brick(oid)
            except Exception:
                pass

        if not is_narrowed_view:
            if fronts:
                self._arm_front_refresh()
            # Whoever asks the catalogue renews it first. Here only what has left the deck, or is hidden now, has to leave it too.
            try:
                if (left := self._in_catalog - safe_ids) and left - {
                    b["id"] for b in self.filter_bricks_for_view([b for i, b in list(self.vault_bricks.items()) if i in left], eff_view)
                }:
                    self.refresh_catalog(include_engine_bricks=False)
            except Exception:
                pass

        vmap = self.get_vram_map_snapshot(view=view, include_zones=True)
        res = {
            **mount_summary,
            "brick_meta": brick_meta,
            "vram_map": vmap,
            "virtual_address_zones": vmap.get("virtual_address_zones", []),
        }
        if not is_narrowed_view:
            self.emit("kv_mount", {
                "bus_revision": snap_rev,
                "checkpoint_id": res["checkpoint_id"],
                "compose_ms": res["compose_ms"],
                "total_tokens": res["total_tokens"],
                "total_pages": res["total_pages"],
                "shared_pages_reused": res.get("shared_pages_reused", 0),
                "allocated_pages": res.get("allocated_pages", 0),
                "view_cache_hit": bool(res.get("view_cache_hit", False)),
                "brick_count": len(brick_meta),
            })
        if fast_key_prefix is not None:
            with self._lock:
                if self.bus_revision != snap_rev or self._fronts.forgotten != forgotten:
                    return res  # something has changed since the bricks were read: not kept for the next question
                post_sig = tuple(
                    (
                        b["id"],
                        b.get("tier"),
                        b.get("rev"),
                        b.get("residency"),
                        b.get("content_hash") or _content_hash(str(b.get("content") or "")),
                        self._active_helios_ids.get(b["id"]),
                        b.get("last_mount_source"),
                        (self._fronts.recs.get(b["id"]) or {}).get("front"),
                    )
                    for b in self.active_bricks
                )
                self._last_sync_fast_key = None if no_slot0 else (self.bus_revision, *fast_key_prefix, post_sig)  # it is asked again
                self._last_sync_fast_res = dict(res)
        return res

    @contextlib.contextmanager
    def defer_kv_sync(self) -> Iterator[None]:
        """Defer automatic `_try_sync_kv_nonfatal()` calls during batched coding-agent tool execution.

        Prevents redundant full-bus re-extraction on every `write_file`/`mount_file` inside a tool round;
        `KVOSPolicy.compose()` then syncs once per round, re-extracting ONLY mutated bricks.
        """
        with self._lock:
            self._defer_kv_sync_depth += 1
        try:
            yield
        finally:
            with self._lock:
                self._defer_kv_sync_depth = max(0, self._defer_kv_sync_depth - 1)

    def _note_deck(self) -> None:
        if self.deck is not None and self.deck.noted != (self.bus_revision, self.active_thread_id):
            self.deck.note()

    def _try_sync_kv_nonfatal(self) -> dict[str, Any]:
        if self.deck is not None:
            self.deck.note()  # every change of the deck ends here; some raise the number before they load
        with self._lock:
            self._hold_cuts()
            if self._defer_kv_sync_depth > 0:
                return {"ok": True, "deferred": True}
        try:
            return self.sync_kv()
        except Exception as e:
            return {"ok": False, "offline": True, "busy": isinstance(e, ServerBusyError), "error": str(e)}

    # ------------------------------------------------------------------
    # Context Lenses Activation (Decoupled from Skins)
    # ------------------------------------------------------------------

    def activate_lens(self, lens_id: str, actor: str = "human") -> dict[str, Any]:
        allowed, reason = self.guardrails.check_lens_switch(lens_id, self.active_lens_id, actor=actor)
        if not allowed:
            raise AccessDeniedByGuardrail(lens_id, reason, actor=actor, mode="deny")

        lens = self.graph.get_lens(lens_id)
        if not lens:
            raise KeyError(f"Unknown lens: {lens_id}")

        with self._lock:
            self._push_undo(
                "lens_switch",
                f"Switched lens to {lens.name}",
                {
                    "active_bricks": copy.deepcopy(self.active_bricks),
                    "vault_bricks": copy.deepcopy(self.vault_bricks),
                    "active_lens_id": self.active_lens_id,
                },
            )
            self.active_lens_id = lens.id
            self.bus_revision += 1

        def _tok_est(ent: dict[str, Any]) -> int:
            if ent.get("content"):
                return estimate_tokens(ent["content"])
            uri = str(ent.get("uri") or "")
            if uri.startswith("file://"):
                try:
                    p, _, _ = self.guardrails.check_file_access(uri[7:], op="read", actor=actor, audit=False)
                    return max(64, int(p.stat().st_size / 3.8))
                except Exception:
                    return 512
            return 256

        def _is_ok(ent: dict[str, Any]) -> bool:
            return self.guardrails.is_entity_visible(ent, actor=actor, extra_deny_tags=lens.extra_deny_tags)

        left_out: list[dict[str, Any]] = []
        neighbor_ids = self.graph.compute_auto_mount_neighbors(lens, _tok_est, is_allowed=_is_ok, left_out=left_out)

        new_bricks: list[dict[str, Any]] = []
        seen: set[str] = set()

        def _load_brick(eid: str, tier: str) -> None:
            if eid in seen:
                return
            ent = self.graph.get_entity(eid)
            if not ent or not _is_ok(ent):
                return
            content = ent.get("content")
            rel_file = None
            uri = str(ent.get("uri") or "")
            if uri.startswith("file://"):
                rel_file = uri[7:]
                try:
                    content, rel_posix, _, _ = self.text_for_model(rel_file, actor=actor)
                    rel_file = rel_posix
                except Exception:
                    return
            if content is None:
                return
            seen.add(eid)
            new_bricks.append({
                "id": eid,
                "entity_id": eid,
                "title": ent.get("title", eid),
                "file": rel_file,
                "tier": tier,
                "kind": ent.get("kind", "file"),
                "rev": 1,
                "pinned": bool(ent.get("pinned", False)),
                "tokens": max(64, estimate_tokens(content)),
                "content": content,
                "tags": list(ent.get("tags") or []),
            })

        for aid in lens.anchor_ids:
            _load_brick(aid, "T0")
        for mid in lens.mounted_ids:
            _load_brick(mid, "T1")
        for nid in neighbor_ids:
            _load_brick(nid, "T1")
        if lens.hot_id:
            _load_brick(lens.hot_id, "T2")

        with self._lock:
            prev_ids = {b["id"] for b in self.active_bricks}
            new_ids = {b["id"] for b in new_bricks}
            orphan_ids = sorted(prev_ids - new_ids)
            for b in new_bricks:
                b.setdefault("residency", "TEXT_ONLY")
            self.active_bricks = self._order_bricks_by_laws(new_bricks)
            for oid in orphan_ids:
                self._active_helios_ids.pop(oid, None)

        # Cleanly evict orphan bricks left behind from previous lens!
        for oid in orphan_ids:
            try:
                self.adapter.evict_brick(oid)
            except Exception:
                pass

        sync_res = self._try_sync_kv_nonfatal()
        self.emit("state_sync", {"reason": "lens_switch", "lens_id": lens.id, "auto_neighbors": neighbor_ids, "neighbors_left_out": left_out, "evicted_orphans": orphan_ids})
        return {
            "ok": True,
            "lens": lens.to_dict(),
            "auto_mounted_neighbors": neighbor_ids,
            "neighbors_left_out": left_out,
            "evicted_orphans": orphan_ids,
            "sync": sync_res,
        }

    # ------------------------------------------------------------------
    # Named Context Snapshots & Structural KV Diff
    # ------------------------------------------------------------------

    def _is_snapshot_item_visible(
        self,
        item: Mapping[str, Any],
        actor: str = "human",
        extra_deny: Sequence[str] = (),
        view: Optional[CallerView] = None,
    ) -> bool:
        """Check Layer 1 Guardrail + CallerView visibility for a snapshot/diff brick item."""
        bid = str(item.get("id") or "")
        if not bid or bid == "t0_repo_anchor" or item.get("auto_generated"):
            return False
        base_view = view if view is not None else CallerView(
            principal=("human" if actor == "human" else "agent"),
            view_id=("human" if actor == "human" else "agent"),
            extra_deny_tags=tuple(str(t) for t in extra_deny if str(t)),
        )
        eff_view = self.resolve_view(base_view)
        if extra_deny:
            merged_tags = tuple(dict.fromkeys([*eff_view.extra_deny_tags, *(str(t) for t in extra_deny if str(t))]))
            eff_view = CallerView(
                principal=eff_view.principal,
                view_id=eff_view.view_id,
                horizon_rank=eff_view.horizon_rank,
                extra_deny_tags=merged_tags,
                strip_summaries=eff_view.strip_summaries,
            )
        rel_file = item.get("file") or item.get("source_file")
        ent = self.graph.get_entity(bid)
        if not rel_file and ent:
            uri = str(ent.get("uri") or "")
            if uri.startswith("file://"):
                rel_file = uri[len("file://") :]
        ent_check = ent or {
            "id": bid,
            "uri": f"file://{rel_file}" if rel_file else "",
            "tags": list(item.get("tags") or []),
            "meta": dict(item.get("meta") or {}),
        }
        return self.is_entity_visible_in_view(ent_check, eff_view, content=item.get("content"))

    def _snapshot_brick_descriptors(self, snap: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Extract normalized per-brick descriptors from a snapshot record (with backward compatibility)."""
        raw_bricks = snap.get("bricks")
        if isinstance(raw_bricks, list) and raw_bricks:
            out: list[dict[str, Any]] = []
            for item in raw_bricks:
                if not isinstance(item, Mapping) or not item.get("id"):
                    continue
                out.append({
                    "id": str(item["id"]),
                    "title": str(item.get("title") or item.get("file") or item["id"]),
                    "file": item.get("file") or item.get("source_file"),
                    "tier": str(item.get("tier") or ("T2" if item["id"] == snap.get("hot_id") else "T1")),
                    "kind": str(item.get("kind") or "file"),
                    "tokens": int(item.get("tokens") or 0),
                    "tags": list(item.get("tags") or []),
                    "pinned": bool(item.get("pinned", False)),
                })
            return out

        brick_ids = [str(x) for x in (snap.get("brick_ids") or []) if str(x)]
        titles_raw = snap.get("brick_titles")
        hot_id = snap.get("hot_id")
        out = []
        for idx, bid in enumerate(brick_ids):
            if isinstance(titles_raw, Mapping):
                title = str(titles_raw.get(bid) or bid)
            elif isinstance(titles_raw, list) and idx < len(titles_raw):
                title = str(titles_raw[idx] or bid)
            else:
                title = bid
            ent = self.graph.get_entity(bid)
            rel_file = None
            tags: list[str] = []
            if ent:
                uri = str(ent.get("uri") or "")
                if uri.startswith("file://"):
                    rel_file = uri[len("file://") :]
                tags = list(ent.get("tags") or [])
            out.append({
                "id": bid,
                "title": title,
                "file": rel_file,
                "tier": "T2" if bid == hot_id else "T1",
                "kind": str(ent.get("kind") if ent else "file"),
                "tokens": 0,
                "tags": tags,
                "pinned": bool(ent.get("pinned", False)) if ent else False,
            })
        return out

    def _sanitize_snapshot(
        self,
        snap: Mapping[str, Any],
        actor: str = "human",
        view: Optional[CallerView] = None,
    ) -> dict[str, Any]:
        """Return a snapshot copy filtered by Layer 1 Guardrails & CallerView."""
        eff_view = self.resolve_view(view, actor=actor)
        descs = self._snapshot_brick_descriptors(snap)
        visible = [
            d for d in descs
            if self._is_snapshot_item_visible(d, actor=eff_view.principal, view=eff_view)
        ]
        vis_ids = [d["id"] for d in visible]
        vis_titles = [d["title"] for d in visible]
        hot_id = snap.get("hot_id")
        if hot_id not in vis_ids:
            hot_id = next((d["id"] for d in visible if d.get("tier") == "T2"), None)
        if len(visible) == len(descs) and snap.get("total_tokens") is not None:
            total_tokens = int(snap.get("total_tokens") or 0)
        else:
            total_tokens = sum(int(d.get("tokens") or 0) for d in visible)
        return {
            "id": str(snap["id"]),
            "name": str(snap.get("name") or snap["id"]),
            "note": str(snap.get("note") or ""),
            "created_at": snap.get("created_at"),
            "lens_id": snap.get("lens_id"),
            "active_thread_id": snap.get("active_thread_id"),
            "brick_ids": vis_ids,
            "brick_titles": vis_titles,
            "hot_id": hot_id,
            "total_tokens": total_tokens,
            "bus_revision": int(snap.get("bus_revision") or 1),
        }

    def list_snapshots(self, actor: str = "human", view: Optional[CallerView] = None) -> list[dict[str, Any]]:
        with self._lock:
            raw = copy.deepcopy(self.snapshots)
        return [self._sanitize_snapshot(s, actor=actor, view=view) for s in raw]

    def save_snapshot(self, name: str = "", note: str = "") -> dict[str, Any]:
        """Capture the current active KV bus into an externally persisted named Context Snapshot."""
        lens = self.graph.get_lens(self.active_lens_id)
        extra_deny = lens.extra_deny_tags if lens else []
        with self._lock:
            ordered = self._order_bricks_by_laws(list(self.active_bricks))
            captured: list[dict[str, Any]] = []
            for b in ordered:
                if b.get("id") == "t0_repo_anchor" or (b.get("tier") == "T0" and b.get("auto_generated")):
                    continue
                if not self._is_snapshot_item_visible(b, actor="human", extra_deny=extra_deny):
                    continue
                captured.append(b)
            clean_name = str(name or "").strip() or f"Snapshot #{len(self.snapshots) + 1}"
            clean_note = str(note or "").strip()
            snap_id = f"snap_{uuid.uuid4().hex[:8]}"
            descs = [
                {
                    "id": str(b["id"]),
                    "title": str(b.get("title") or b.get("file") or b["id"]),
                    "file": b.get("file") or b.get("source_file"),
                    "tier": str(b.get("tier") or "T1"),
                    "kind": str(b.get("kind") or "file"),
                    "tokens": int(b.get("tokens") or 0),
                    "tags": list(b.get("tags") or []),
                    "pinned": bool(b.get("pinned", False)),
                }
                for b in captured
            ]
            snap: dict[str, Any] = {
                "id": snap_id,
                "name": clean_name[:120],
                "note": clean_note[:500],
                "created_at": round(time.time(), 3),
                "lens_id": self.active_lens_id,
                "active_thread_id": self.active_thread_id,
                "brick_ids": [d["id"] for d in descs],
                "brick_titles": [d["title"] for d in descs],
                "bricks": descs,
                "hot_id": next((d["id"] for d in descs if d.get("tier") == "T2"), None),
                "total_tokens": sum(int(d["tokens"]) for d in descs),
                "bus_revision": self.bus_revision,
            }
            self.snapshots.append(snap)
        self._save_persisted_snapshots()
        pub = self._sanitize_snapshot(snap, actor="human")
        self.emit("state_sync", {"reason": "snapshot_saved", "snapshot_id": snap_id, "name": snap["name"]})
        return {"ok": True, "snapshot": pub}

    def restore_snapshot(self, snapshot_id: str, actor: str = "human") -> dict[str, Any]:
        """Restore a named Context Snapshot's exact mounted bricks & hot_id, skipping guardrail-denied files, with Undo."""
        sid = str(snapshot_id or "").strip()
        with self._lock:
            snap = next((copy.deepcopy(s) for s in self.snapshots if s.get("id") == sid), None)
            if not snap:
                raise KeyError(f"Unknown snapshot: {sid}")
            prev_active = copy.deepcopy(self.active_bricks)
            prev_vault = copy.deepcopy(self.vault_bricks)
            prev_lens_id = self.active_lens_id
            pool: dict[str, dict[str, Any]] = {}
            for b in self.active_bricks:
                if b.get("id") != "t0_repo_anchor" and not b.get("auto_generated"):
                    pool[b["id"]] = copy.deepcopy(b)
            for vid, vb in self.vault_bricks.items():
                pool.setdefault(vid, copy.deepcopy(vb))

        lens = self.graph.get_lens(self.active_lens_id)
        extra_deny = lens.extra_deny_tags if lens else []
        descs = self._snapshot_brick_descriptors(snap)
        target_hot_id = snap.get("hot_id")

        restored_bricks: list[dict[str, Any]] = []
        seen: set[str] = set()
        skipped_denied: list[str] = []
        skipped_missing: list[str] = []
        skipped_cut: list[str] = []  # a cut in them does not fit any more; the person is asked
        files = [d for d in descs if d.get("file") and d.get("kind") == "file"]
        now = dict(zip((d["id"] for d in files), self._files_now([(d["id"], str(d["file"])) for d in files])))
        missing: list[str] = []  # files of the set that are not there; the set keeps them

        for d in descs:
            bid = d["id"]
            if bid in seen:
                continue
            rel_file = d.get("file")
            ent = self.graph.get_entity(bid)
            if not rel_file and ent:
                uri = str(ent.get("uri") or "")
                if uri.startswith("file://"):
                    rel_file = uri[len("file://") :]

            # Layer 1 Guardrail enforcement on restore (always skip newly denied files/tags!)
            if not self._is_snapshot_item_visible(d, actor=actor, extra_deny=extra_deny):
                skipped_denied.append(str(rel_file or bid))
                self.guardrails.record_audit(
                    "snapshot_restore_skip",
                    actor,
                    str(rel_file or bid),
                    "deny",
                    f"Skipped denied brick while restoring snapshot '{snap.get('name', sid)}'",
                )
                continue

            tier = "T2" if (target_hot_id and bid == target_hot_id) else str(d.get("tier") or "T1")
            if tier == "T2" and target_hot_id and bid != target_hot_id:
                tier = "T1"
            if tier == "T4":
                tier = "T1"

            if bid in now:
                if not now[bid]:
                    skipped_missing.append(str(rel_file))
                    missing.append(str(rel_file))
                    continue
                rel_file = now[bid]

            hydrated: Optional[dict[str, Any]] = None
            if rel_file and d.get("kind") != "subdoc":
                try:
                    text, rel_posix, _, _ = self.text_for_model(str(rel_file), actor=actor)
                except AccessDeniedByGuardrail:
                    skipped_denied.append(str(rel_file))
                    continue
                except FileNotFoundError:
                    skipped_missing.append(str(rel_file))
                    continue
                except cuts.CutUnclear:
                    skipped_cut.append(str(rel_file))
                    continue
                if actor == "agent":
                    tag_denied, _ = self._is_file_tag_denied_for_agent(rel_posix, content=text)
                    if tag_denied:
                        skipped_denied.append(rel_posix)
                        continue
                ent_live = self.index_file(rel_posix, text)
                try:
                    self.guardrails.check_entity_access(ent_live, op="mount", actor=actor, extra_deny_tags=extra_deny)
                except AccessDeniedByGuardrail:
                    skipped_denied.append(rel_posix)
                    continue
                existing = pool.get(bid) or pool.get(ent_live["id"])
                hydrated = {
                    "id": bid if bid == ent_live["id"] else ent_live["id"],
                    "entity_id": ent_live["id"],
                    "title": Path(rel_posix).name,
                    "file": rel_posix,
                    "tier": tier,
                    "kind": "file",
                    "residency": "TEXT_ONLY",
                    "rev": int(existing.get("rev", 1)) if existing else 1,
                    "pinned": bool(d.get("pinned", existing.get("pinned", False) if existing else False)),
                    "tokens": max(64, estimate_tokens(text)),
                    "content": text,
                    "tags": list(ent_live.get("tags") or []),
                    "excised_ranges": [],
                }
            else:
                src = pool.get(bid)
                if src is not None:
                    hydrated = copy.deepcopy(src)
                    hydrated["tier"] = tier
                    hydrated.setdefault("residency", "TEXT_ONLY")
                elif ent is not None and ent.get("content") is not None:
                    try:
                        self.guardrails.check_entity_access(ent, op="mount", actor=actor, extra_deny_tags=extra_deny)
                    except AccessDeniedByGuardrail:
                        skipped_denied.append(bid)
                        continue
                    content = str(ent.get("content") or "")
                    hydrated = {
                        "id": ent["id"],
                        "entity_id": ent["id"],
                        "title": ent.get("title", bid),
                        "file": (ent.get("meta") or {}).get("source_file"),
                        "tier": tier,
                        "kind": ent.get("kind", "note"),
                        "residency": "TEXT_ONLY",
                        "rev": 1,
                        "pinned": bool(ent.get("pinned", False)),
                        "tokens": max(64, estimate_tokens(content)),
                        "content": content,
                        "tags": list(ent.get("tags") or []),
                    }
                else:
                    skipped_missing.append(bid)
                    continue

            if hydrated is not None:
                seen.add(hydrated["id"])
                seen.add(bid)
                restored_bricks.append(hydrated)

        with self._lock:
            new_ids = {b["id"] for b in restored_bricks}
            orphan_ids: list[str] = []
            for old_b in self.active_bricks:
                if old_b.get("id") == "t0_repo_anchor" or (old_b.get("tier") == "T0" and old_b.get("auto_generated")):
                    continue
                if old_b["id"] not in new_ids:
                    vcopy = copy.deepcopy(old_b)
                    vcopy["tier"] = "T4"
                    vcopy["residency"] = "TEXT_ONLY"
                    self.vault_bricks[old_b["id"]] = vcopy
                    self._active_helios_ids.pop(old_b["id"], None)
                    self.brick_page_map.pop(old_b["id"], None)
                    orphan_ids.append(old_b["id"])
            for nid in new_ids:
                self.vault_bricks.pop(nid, None)

            self.active_bricks = self._order_bricks_by_laws(restored_bricks)
            self._ensure_t0_anchor_if_needed()
            self._update_active_lens_membership()
            self.bus_revision += 1
            undo_ev = self._push_undo(
                "snapshot_restore",
                f"Restored snapshot {snap.get('name', sid)}",
                {
                    "snapshot_id": sid,
                    "active_bricks": prev_active,
                    "vault_bricks": prev_vault,
                    "active_lens_id": prev_lens_id,
                },
            )
            restored_pub_ids = [
                b["id"]
                for b in self.active_bricks
                if not (b.get("id") == "t0_repo_anchor" or (b.get("tier") == "T0" and b.get("auto_generated")))
            ]

        for oid in orphan_ids:
            try:
                self.adapter.evict_brick(oid)
            except Exception:
                pass

        self._save_persisted_vault()
        sync_res = self._try_sync_kv_nonfatal()
        try:
            self.refresh_catalog(include_engine_bricks=False)
        except Exception:
            pass

        self.emit("state_sync", {
            "reason": "snapshot_restore",
            "snapshot_id": sid,
            "bus_revision": self.bus_revision,
            "skipped_denied": skipped_denied,
        })
        return {
            "ok": True,
            "snapshot": self._sanitize_snapshot(snap, actor=actor),
            "restored_ids": restored_pub_ids,
            "skipped_denied": skipped_denied,
            "skipped_missing": skipped_missing,
            "missing": missing,
            "skipped_cut": skipped_cut,
            "evicted_orphans": orphan_ids,
            "undo_event_id": undo_ev["id"],
            "bus_revision": self.bus_revision,
            "sync": sync_res,
        }

    def delete_snapshot(self, snapshot_id: str) -> dict[str, Any]:
        """Delete a persisted Context Snapshot by ID."""
        sid = str(snapshot_id or "").strip()
        with self._lock:
            before = len(self.snapshots)
            self.snapshots = [s for s in self.snapshots if s.get("id") != sid]
            if len(self.snapshots) == before:
                raise KeyError(f"Unknown snapshot: {sid}")
        self._save_persisted_snapshots()
        self.emit("state_sync", {"reason": "snapshot_deleted", "snapshot_id": sid})
        return {"ok": True, "deleted_id": sid}

    def _resolve_diff_ref(
        self,
        ref: str,
        actor: str = "human",
        view: Optional[CallerView] = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Resolve `"current"`, `"lens:<id>"`, or `"<snapshot_id>"` into `(label, visible_bricks_list)`."""
        key = str(ref or "current").strip() or "current"
        eff_view = self.resolve_view(view, actor=actor)
        base_extra_deny = list(eff_view.extra_deny_tags)

        if key == "current":
            with self._lock:
                ordered = self._order_bricks_by_laws(copy.deepcopy(self.active_bricks))
            items: list[dict[str, Any]] = []
            for b in ordered:
                if not self._is_snapshot_item_visible(b, actor=eff_view.principal, extra_deny=base_extra_deny, view=eff_view):
                    continue
                items.append({
                    "id": str(b["id"]),
                    "title": str(b.get("title") or b.get("file") or b["id"]),
                    "file": b.get("file") or b.get("source_file"),
                    "tier": str(b.get("tier") or "T1"),
                    "tokens": int(b.get("tokens") or 0),
                })
            return "Current Bus", items

        if key.startswith("lens:"):
            lid = key[len("lens:") :].strip()
            lens = self.graph.get_lens(lid)
            if not lens:
                raise KeyError(f"Unknown lens: {lid}")
            extra_deny = list(dict.fromkeys([*base_extra_deny, *(lens.extra_deny_tags or [])]))
            with self._lock:
                live_by_id = {b["id"]: copy.deepcopy(b) for b in self.active_bricks}
                vault_by_id = copy.deepcopy(self.vault_bricks)
            ordered_specs: list[tuple[str, str]] = []
            seen: set[str] = set()
            for aid in lens.anchor_ids:
                if aid not in seen:
                    seen.add(aid)
                    ordered_specs.append((aid, "T0"))
            for mid in lens.mounted_ids:
                if mid not in seen and mid != lens.hot_id:
                    seen.add(mid)
                    ordered_specs.append((mid, "T1"))
            if lens.hot_id and lens.hot_id not in seen:
                seen.add(lens.hot_id)
                ordered_specs.append((lens.hot_id, "T2"))

            items = []
            for eid, tier in ordered_specs:
                live = live_by_id.get(eid) or vault_by_id.get(eid)
                ent = self.graph.get_entity(eid)
                rel_file = (live.get("file") or live.get("source_file")) if live else None
                if not rel_file and ent:
                    uri = str(ent.get("uri") or "")
                    if uri.startswith("file://"):
                        rel_file = uri[len("file://") :]
                candidate = {
                    "id": eid,
                    "title": str((live.get("title") if live else None) or (ent.get("title") if ent else None) or rel_file or eid),
                    "file": rel_file,
                    "tier": tier,
                    "tags": list((live.get("tags") if live else None) or (ent.get("tags") if ent else None) or []),
                }
                if not self._is_snapshot_item_visible(candidate, actor=eff_view.principal, extra_deny=extra_deny, view=eff_view):
                    continue
                tok = int(live.get("tokens") or 0) if live else 0
                if tok <= 0 and ent and ent.get("content"):
                    tok = max(64, estimate_tokens(str(ent["content"])))
                elif tok <= 0 and rel_file:
                    try:
                        p, _, _ = self.guardrails.check_file_access(str(rel_file), op="read", actor=eff_view.principal, audit=False)
                        tok = max(64, int(p.stat().st_size / 3.8))
                    except Exception:
                        tok = 0
                items.append({
                    "id": eid,
                    "title": candidate["title"],
                    "file": rel_file,
                    "tier": tier,
                    "tokens": tok,
                })
            return f"Lens: {lens.name}", items

        snap_id = key[len("snap:") :] if key.startswith("snap:") else key
        with self._lock:
            snap = next((copy.deepcopy(s) for s in self.snapshots if s.get("id") == snap_id), None)
        if not snap:
            raise KeyError(f"Unknown snapshot or reference: {ref}")
        descs = self._snapshot_brick_descriptors(snap)
        items = []
        for d in descs:
            if not self._is_snapshot_item_visible(d, actor=eff_view.principal, extra_deny=base_extra_deny, view=eff_view):
                continue
            items.append({
                "id": d["id"],
                "title": d["title"],
                "file": d.get("file"),
                "tier": d.get("tier") or "T1",
                "tokens": int(d.get("tokens") or 0),
            })
        return f"Snapshot: {snap.get('name', snap_id)}", items

    def diff_snapshots(
        self,
        a: str,
        b: str = "current",
        actor: str = "human",
        view: Optional[CallerView] = None,
    ) -> dict[str, Any]:
        """Compare two snapshots, lenses (`lens:<id>`), or `"current"`, strictly filtered by Layer 1 Guardrails & CallerView."""
        a_label, a_items = self._resolve_diff_ref(a, actor=actor, view=view)
        b_label, b_items = self._resolve_diff_ref(b, actor=actor, view=view)

        a_map = {x["id"]: x for x in a_items}
        b_map = {x["id"]: x for x in b_items}
        a_full_idx = {x["id"]: i for i, x in enumerate(a_items)}
        b_full_idx = {x["id"]: i for i, x in enumerate(b_items)}

        added = [x for x in b_items if x["id"] not in a_map]
        removed = [x for x in a_items if x["id"] not in b_map]

        common_a = [x["id"] for x in a_items if x["id"] in b_map]
        common_b = [x["id"] for x in b_items if x["id"] in a_map]
        pos_a = {bid: i for i, bid in enumerate(common_a)}
        pos_b = {bid: i for i, bid in enumerate(common_b)}

        unchanged: list[dict[str, Any]] = []
        reordered: list[dict[str, Any]] = []
        for bid in common_b:
            ia = a_map[bid]
            ib = b_map[bid]
            if pos_a[bid] != pos_b[bid]:
                reordered.append({
                    "id": bid,
                    "title": ib["title"],
                    "file": ib.get("file"),
                    "from_index": a_full_idx[bid],
                    "to_index": b_full_idx[bid],
                    "from_tier": ia.get("tier"),
                    "to_tier": ib.get("tier"),
                    "tokens": ib["tokens"],
                })
            else:
                unchanged.append({
                    "id": bid,
                    "title": ib["title"],
                    "file": ib.get("file"),
                    "tier": ib.get("tier"),
                    "tokens": ib["tokens"],
                })

        a_tokens = sum(int(x.get("tokens") or 0) for x in a_items)
        b_tokens = sum(int(x.get("tokens") or 0) for x in b_items)
        return {
            "ok": True,
            "a": str(a),
            "b": str(b),
            "a_label": a_label,
            "b_label": b_label,
            "a_tokens": a_tokens,
            "b_tokens": b_tokens,
            "added": added,
            "removed": removed,
            "unchanged": unchanged,
            "reordered": reordered,
            "token_delta": b_tokens - a_tokens,
        }

    # ------------------------------------------------------------------
    # Guardrail-Filtered Graph, Derived SQLite Catalog & Bulk Actions
    # ------------------------------------------------------------------

    def _filter_lens_dict_for_view(
        self,
        lens_dict: Mapping[str, Any],
        visible_entity_ids: set[str],
        eff_view: CallerView,
    ) -> dict[str, Any]:
        d = copy.deepcopy(dict(lens_dict))
        if eff_view.principal == "agent" or eff_view.horizon_rank is not None:
            d["anchor_ids"] = [eid for eid in (d.get("anchor_ids") or []) if eid in visible_entity_ids]
            d["mounted_ids"] = [eid for eid in (d.get("mounted_ids") or []) if eid in visible_entity_ids]
            if d.get("hot_id") and d["hot_id"] not in visible_entity_ids:
                d["hot_id"] = None
            if isinstance(d.get("tier_overrides"), dict):
                d["tier_overrides"] = {
                    k: v for k, v in d["tier_overrides"].items() if k in visible_entity_ids
                }
        return d

    def list_lenses_for_view(self, view: Optional[CallerView] = None, actor: str = "agent") -> list[dict[str, Any]]:
        eff_view = self.resolve_view(view, actor=actor)
        vis_graph = self.get_visible_graph(view=eff_view)
        return vis_graph["lenses"]

    def get_visible_graph(
        self,
        actor: str = "agent",
        view: Optional[CallerView] = None,
    ) -> dict[str, Any]:
        """Return graph snapshot with entities, edges, and lenses strictly filtered by `CallerView`.

        For `agent` or capped views, visible `contains(order)` edges are renumbered contiguously
        (`1..K`) per parent so order gaps never leak hidden siblings' slots.
        """
        eff_view = self.resolve_view(view, actor=actor)
        g_snap = self.graph.snapshot()
        with self.guardrails.one_look():
            visible_entities = {eid: ent for eid, ent in g_snap["entities"].items() if self.is_entity_visible_in_view(ent, eff_view)}
        if eff_view.principal == "agent":  # a note stands here with its text: without what the person cut out of it
            for ent in visible_entities.values():
                for name in self._cut_names({**ent, "file": None}) if ent.get("content") else ():
                    if self._cuts.touches(name):
                        try:
                            ent["content"] = self.as_model_reads(name, str(ent["content"]))
                        except cuts.CutUnclear:
                            ent["content"] = ""
        for ent in visible_entities.values():  # `seen` is for Studio only, and a path from before may lie in a hidden folder
            ent.pop("seen", None)
            if eff_view.principal == "agent":
                ent.pop("also", None)
        visible_ids = set(visible_entities.keys())
        visible_edges = [
            e
            for e in g_snap["edges"]
            if e.get("from") in visible_ids and e.get("to") in visible_ids
        ]

        # Contiguous `contains(order)` renumbering for agent / capped callers (zero slot-gap oracle!)
        if eff_view.principal == "agent" or eff_view.horizon_rank is not None:
            by_parent: dict[str, list[dict[str, Any]]] = {}
            for edge in visible_edges:
                if edge.get("rel") == "contains" and edge.get("order") is not None:
                    by_parent.setdefault(str(edge["from"]), []).append(edge)
            for group in by_parent.values():
                group.sort(key=lambda ed: (int(ed["order"]), str(ed["to"])))
                for new_ord, edge in enumerate(group, start=1):
                    edge["order"] = new_ord

        filtered_lenses = [
            self._filter_lens_dict_for_view(ld, visible_ids, eff_view)
            for ld in g_snap["lenses"]
        ]
        return {
            "version": g_snap.get("version", 1),
            "entities": visible_entities,
            "edges": visible_edges,
            "lenses": filtered_lenses,
        }

    def reorder_graph_contains(
        self,
        parent_id: str,
        ordered_child_ids: Sequence[str],
        rel: str = "contains",
        actor: str = "human",
        view: Optional[CallerView] = None,
    ) -> dict[str, Any]:
        """Reorder `contains(order)` edges under `parent_id`, persist to `.kvstudio/graph.json`, and record undo.

        For agent or capped `CallerView`, performs slot-preserving reorder over visible children ONLY,
        pinning hidden/denied children at their exact original slots and never leaking hidden IDs.
        """
        eff_view = self.resolve_view(view, actor=actor)
        is_capped = eff_view.principal == "agent" or eff_view.horizon_rank is not None

        if is_capped:
            vis_graph = self.get_visible_graph(view=eff_view)
            visible_ids = set(vis_graph["entities"].keys())
            if self.graph.get_entity(parent_id) is not None and parent_id not in visible_ids:
                raise FileNotFoundError("File not found")
            for cid in ordered_child_ids:
                scid = str(cid or "").strip()
                if scid and self.graph.get_entity(scid) is not None and scid not in visible_ids:
                    raise FileNotFoundError("File not found")
            res = self.graph.reorder_contains(
                parent_id, ordered_child_ids, rel=rel, visible_ids=visible_ids
            )
        else:
            res = self.graph.reorder_contains(parent_id, ordered_child_ids, rel=rel)

        ev = self._push_undo(
            "graph_reorder",
            f"Reordered {rel} under {parent_id}",
            {
                "parent_id": res["parent_id"],
                "rel": res["rel"],
                "previous_edges": res["previous_edges"],
            },
        )
        with self._lock:
            active_id_set = {b.get("id") for b in self.active_bricks}
            ordered_present = [cid for cid in res["ordered_child_ids"] if cid in active_id_set]
            if ordered_present:
                ordered_bus = self._order_bricks_by_laws(list(self.active_bricks))
                first_idx = next((i for i, b in enumerate(ordered_bus) if b.get("id") == ordered_present[0]), 0)
                front_items = ordered_bus[:first_idx]
                back_items = ordered_bus[first_idx + 1 :]
                front_toks = sum(int(b.get("tokens") or 0) for b in front_items)
                back_toks = sum(int(b.get("tokens") or 0) for b in back_items)
                self.last_bus_mutation = {
                    "action": "reorder",
                    "mutation_action": "reorder",
                    "brick_id": ordered_present[0],
                    "title": f"Reordered {len(ordered_present)} brick(s)",
                    "slot_index": first_idx,
                    "slot_num": first_idx + 1,
                    "total_bricks": len(ordered_bus),
                    "front_ids": [b.get("id") for b in front_items],
                    "back_ids": [b.get("id") for b in back_items],
                    "front_count": len(front_items),
                    "front_tokens": front_toks,
                    "front_untouched_tokens": front_toks,
                    "back_count": len(back_items),
                    "back_tokens": back_toks,
                    "back_untouched_tokens": back_toks,
                    "target_tokens": 0,
                    "patched_tokens": 0,
                    "untouched_count": len(ordered_bus),
                    "untouched_tokens": sum(int(b.get("tokens") or 0) for b in ordered_bus),
                    "recompiled_count": 0,
                    "patch_extract_ms": 0.0,
                    "compose_ms": float(self.last_mount_info.get("compose_ms") or 0.0),
                    "shared_pages_reused": int(self.last_mount_info.get("shared_pages_reused") or 0),
                    "allocated_pages": int(self.last_mount_info.get("allocated_pages") or 0),
                    "view_cache_hit": bool(self.last_mount_info.get("view_cache_hit", False)),
                    "is_mid_bus": len(front_items) > 0 and len(back_items) > 0,
                    "bus_revision": self.bus_revision,
                    "ts": round(time.time(), 3),
                }

        self.emit("state_sync", {
            "reason": "graph_reorder",
            "parent_id": res["parent_id"],
            "ordered_child_ids": res["ordered_child_ids"],
        })
        return {
            "ok": True,
            "parent_id": res["parent_id"],
            "rel": res["rel"],
            "previous_order": res["previous_order"],
            "ordered_child_ids": res["ordered_child_ids"],
            "edges": res["edges"],
            "undo_event_id": ev["id"],
        }

    def refresh_catalog(self, include_engine_bricks: bool = True) -> dict[str, Any]:
        """Refresh derived SQLite catalog (receipts + bricks + engine residency + guardrail-filtered edges)."""
        lens = self.graph.get_lens(self.active_lens_id)
        extra_deny = lens.extra_deny_tags if lens else []
        rcpt_stats = self.catalog.refresh_receipts()

        engine_bricks: list[dict[str, Any]] = []
        if include_engine_bricks and hasattr(self.adapter, "list_engine_bricks"):
            try:
                probe = self.adapter.list_engine_bricks()
                if probe.get("supported"):
                    if isinstance(probe.get("data"), dict):
                        engine_bricks = list(probe["data"].get("bricks") or [])
                    elif isinstance(probe.get("bricks"), list):
                        engine_bricks = list(probe.get("bricks") or [])
            except Exception:
                engine_bricks = []

        agent_view = self.resolve_view(CallerView(principal="agent"))
        vis_graph = self.get_visible_graph(view=agent_view)
        with self._lock:
            active_copy = self.filter_bricks_for_view(self.active_bricks, agent_view, include_auto_t0=False)
            vault_copy = {
                b["id"]: b
                for b in self.filter_bricks_for_view(list(self.vault_bricks.values()), agent_view, include_auto_t0=False)
            }

        sync_stats = self.catalog.sync_bricks_and_graph(
            active_bricks=active_copy,
            vault_bricks=vault_copy,
            entities=vis_graph["entities"],
            edges=vis_graph["edges"],
            engine_bricks=engine_bricks,
            extra_deny_tags=extra_deny,
        )
        purged = self.catalog.purge_denied(extra_deny_tags=extra_deny)
        self._in_catalog = {str(b["id"]) for b in active_copy} | set(vault_copy)
        return {"receipts": rcpt_stats, "sync": sync_stats, "purged": purged}

    def query_catalog(
        self,
        plan: Optional[Mapping[str, Any]] = None,
        kql: Optional[str] = None,
        refresh: bool = True,
        view: Optional[CallerView] = None,
    ) -> dict[str, Any]:
        """Execute a read-only typed JSON query plan or KQL pipe string against the derived catalog, filtered by `CallerView`."""
        eff_view = self.resolve_view(view, actor="agent")
        self.refresh_catalog(include_engine_bricks=refresh)  # also without `refresh`: what is hidden now has to leave
        res = self.catalog.query(plan=plan, kql=kql)
        if not isinstance(res, dict):
            return res

        # Enforce CallerView (including horizon_rank & extra_deny_tags) over returned rows and coverage
        tbl = str((res.get("plan") or {}).get("from") or "")
        rows = list(res.get("rows") or [])
        has_agg = bool((res.get("plan") or {}).get("aggregate"))
        if not has_agg:
            filtered_rows: list[dict[str, Any]] = []
            if tbl in ("bricks", "residency"):
                for r in rows:
                    bid = str(r.get("id") or "")
                    rpath = r.get("path")
                    ent = self.graph.get_entity(bid) or {
                        "id": bid,
                        "uri": f"file://{rpath}" if rpath else "",
                        "tags": list(r.get("tags") or []) if isinstance(r.get("tags"), list) else [],
                    }
                    if self.is_entity_visible_in_view(ent, eff_view):
                        filtered_rows.append(r)
            elif tbl == "edges":
                vis_ids = set(self.get_visible_graph(view=eff_view)["entities"].keys())
                for r in rows:
                    if str(r.get("src") or "") in vis_ids and str(r.get("dst") or "") in vis_ids:
                        filtered_rows.append(copy.deepcopy(r))
                if eff_view.principal == "agent" or eff_view.horizon_rank is not None:
                    by_src: dict[str, list[dict[str, Any]]] = {}
                    for r in filtered_rows:
                        if r.get("rel") == "contains" and r.get("order") is not None:
                            by_src.setdefault(str(r["src"]), []).append(r)
                    for grp in by_src.values():
                        grp.sort(key=lambda ed: (int(ed["order"]), str(ed["dst"])))
                        for idx, r in enumerate(grp, start=1):
                            r["order"] = idx
            elif tbl in ("benchmarks", "facts"):
                for r in rows:
                    sp = str(r.get("source_path") or "")
                    if sp and not sp.startswith("ext://"):
                        if not self.is_path_visible_in_view(sp, eff_view):
                            continue
                    filtered_rows.append(r)
            else:
                filtered_rows = rows
            res["rows"] = filtered_rows
            res["total"] = len(filtered_rows)

        cov = res.get("coverage")
        if isinstance(cov, dict) and (eff_view.horizon_rank is not None or eff_view.principal == "agent"):
            for key in ("mapped_files", "unmapped_files"):
                if isinstance(cov.get(key), list):
                    cov[key] = [
                        f for f in cov[key]
                        if str(f.get("source_path") or "").startswith("ext://")
                        or self.is_path_visible_in_view(str(f.get("source_path") or ""), eff_view)
                    ]
            if isinstance(cov.get("mapped_files"), list):
                cov["mapped_count"] = len(cov["mapped_files"])
            if isinstance(cov.get("unmapped_files"), list):
                cov["unmapped_count"] = len(cov["unmapped_files"])
        return res

    # ------------------------------------------------------------------
    # Per-Scene Label-Inheriting Comment Sidecars (Zero Write-Down)
    # ------------------------------------------------------------------

    def _comment_sidecar_path(self, rel_posix: str) -> Path:
        norm = rel_posix.replace("\\", "/").lstrip("/")
        safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", norm).strip("_")[:60] or "item"
        digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:8]
        return self.comments_dir / f"{safe}_{digest}.json"

    def _read_sidecar_comments_unlocked(self, fp: Path) -> list[dict[str, Any]]:
        if not fp.exists():
            return []
        try:
            raw = json.loads(fp.read_text(encoding="utf-8"))
            items = raw.get("comments") if isinstance(raw, dict) else raw
            return [dict(c) for c in items if isinstance(c, Mapping)] if isinstance(items, list) else []
        except Exception:
            return []

    def _write_sidecar_comments_unlocked(self, fp: Path, rel_posix: str, comments: list[dict[str, Any]]) -> None:
        fp.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "path": rel_posix,
            "updated_at": round(time.time(), 3),
            "comments": comments,
        }
        tmp = fp.with_name(f".{fp.name}.{uuid.uuid4().hex[:6]}.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, fp)

    def _move_comments(self, old: str, new: str) -> None:
        a, b = self._comment_sidecar_path(old), self._comment_sidecar_path(new)

        def rename(items: Sequence[Any]) -> list[dict[str, Any]]:
            return [{**c, "path": new} for c in items if isinstance(c, Mapping)]

        with self._comments_lock:
            mine = self._read_sidecar_comments_unlocked(a)
            if mine:
                self._write_sidecar_comments_unlocked(b, new, self._read_sidecar_comments_unlocked(b) + rename(mine))
                a.unlink(missing_ok=True)
        with self._lock:
            for data in (ev["revert"] for ev in self.undo_stack if ev["kind"] == "comment_update"):
                if data.get("sidecar_path") == str(a):
                    data["sidecar_path"] = str(b)
                    if was := data.get("previous_payload"):
                        data["previous_payload"] = {**was, "path": new, "comments": rename(was.get("comments") or [])}

    def list_comments(
        self,
        path: Optional[str] = None,
        view: Optional[CallerView] = None,
        actor: str = "agent",
        include_resolved: bool = True,
    ) -> list[dict[str, Any]]:
        """List margin comments filtered strictly through `CallerView` (Zero Write-Down Rule)."""
        eff_view = self.resolve_view(view, actor=actor)
        target_rel: Optional[str] = None
        if path is not None and str(path).strip():
            try:
                _, rel_posix, _ = self.guardrails.canonicalize_path(str(path))
            except AccessDeniedByGuardrail:
                return []
            if not self.is_path_visible_in_view(rel_posix, eff_view):
                return []
            target_rel = rel_posix

        raw_comments: list[dict[str, Any]] = []
        with self._comments_lock:
            if target_rel is not None:
                fp = self._comment_sidecar_path(target_rel)
                raw_comments.extend(self._read_sidecar_comments_unlocked(fp))
            elif self.comments_dir.exists():
                for fp in sorted(self.comments_dir.glob("*.json")):
                    raw_comments.extend(self._read_sidecar_comments_unlocked(fp))

        visible: list[dict[str, Any]] = []
        for c in raw_comments:
            c_path = str(c.get("path") or "").strip()
            if not c_path or not self.is_path_visible_in_view(c_path, eff_view):
                continue
            if not include_resolved and bool(c.get("resolved", False)):
                continue
            # Zero Write-Down Rule: capped views ONLY see comments with non-None clearance_rank <= view.horizon_rank
            if eff_view.horizon_rank is not None:
                c_rank = _coerce_int_rank(c.get("clearance_rank"))
                if c_rank is None or c_rank > eff_view.horizon_rank:
                    continue
            c = copy.deepcopy(c)
            if eff_view.principal == "agent" and isinstance(c.get("check"), dict):
                c["check"].pop("mark", None)  # made of the places of other files too
            visible.append(c)
        if eff_view.principal == "human":
            self._find_passages(visible)
        visible.sort(key=lambda x: (float(x.get("created_at") or 0.0), str(x.get("id") or "")))
        return visible

    def _find_passages(self, notes: Sequence[dict[str, Any]]) -> None:
        """Set each note to where its quoted text stands now, or mark it `passage_gone`. The notes files stay as they are."""
        texts: dict[str, Optional[str]] = {}
        for c in notes:
            words, path = str(c.get("quote") or "").split(), str(c["path"])
            if not words:
                continue
            if path not in texts:
                try:
                    text = self.guardrails.safe_read_text(path, actor="human", max_bytes=None)[0]
                    texts[path] = text.replace("\r\n", "\n").replace("\r", "\n")
                except (OSError, AccessDeniedByGuardrail):
                    texts[path] = None
            if (text := texts[path]) is None:
                continue
            # A page takes the quotation with every run of blanks and line ends as one blank.
            found = [text.count("\n", 0, m.start()) + 1 for m in re.finditer(r"\s+".join(map(re.escape, words)), text)]
            old = c.get("start_line")
            if not found:
                c["passage_gone"] = True
            elif old is not None:
                lines = text.split("\n")
                if any(n >= old and not "".join(lines[old - 1 : n - 1]).strip() for n in found):
                    continue  # where it was, or the marking began with empty lines
                new = min(found, key=lambda n: abs(n - old))
                c["start_line"] = new
                if c.get("end_line") is not None:
                    c["end_line"] += new - old

    def add_comment(
        self,
        path: str,
        text: str,
        *,
        start_line: Optional[int] = None,
        end_line: Optional[int] = None,
        quote: str = "",
        category: str = "author",
        author: Optional[str] = None,
        view: Optional[CallerView] = None,
        actor: str = "agent",
        check: Optional[Mapping[str, str]] = None,
    ) -> dict[str, Any]:
        """Add a margin comment to a scene sidecar; `clearance_rank` strictly inherits `CallerView.horizon_rank`."""
        eff_view = self.resolve_view(view, actor=actor)
        clean_text = str(text or "").strip()
        if not clean_text:
            raise ValueError("Comment text must be non-empty")
        cat = str(category or "author").strip().lower()
        if cat not in VALID_COMMENT_CATEGORIES:
            raise ValueError(f"Invalid comment category '{cat}' (expected one of {list(VALID_COMMENT_CATEGORIES)})")

        try:
            resolved, rel_posix, _ = self.guardrails.check_file_access(path, op="read", actor=eff_view.principal)
        except AccessDeniedByGuardrail:
            if eff_view.principal == "agent":
                raise FileNotFoundError("File not found")
            raise
        if not resolved.exists() or not resolved.is_file():
            raise FileNotFoundError("File not found" if eff_view.principal == "agent" else f"File not found: {rel_posix}")
        if not self.is_path_visible_in_view(rel_posix, eff_view):
            if eff_view.principal == "agent":
                raise FileNotFoundError("File not found")
            raise AccessDeniedByGuardrail(rel_posix, "Path hidden in caller view", actor=eff_view.principal, mode="deny")

        ent_id = ""
        uri = f"file://{rel_posix}"
        with self.graph._lock:
            for ge in self.graph.entities.values():
                if ge.uri == uri:
                    ent_id = ge.id
                    break
        if not ent_id:
            ent_id = slugify_id("ent", rel_posix)

        # Clearance rank strictly inherits from caller's CallerView (never forged lower!)
        comment = {
            "id": f"cmt_{uuid.uuid4().hex[:10]}",
            "path": rel_posix,
            "entity_id": ent_id,
            "start_line": int(start_line) if start_line is not None else None,
            "end_line": int(end_line) if end_line is not None else None,
            "quote": str(quote or ""),
            "category": cat,
            "text": clean_text,
            "author": str(author or eff_view.view_id or eff_view.principal)[:80],
            "clearance_rank": eff_view.horizon_rank,
            "view_id": eff_view.view_id,
            "resolved": check is not None and check["answer"] != "real",
            "created_at": round(time.time(), 3),
        }
        if check is not None:
            comment["check"] = dict(check)

        fp = self._comment_sidecar_path(rel_posix)
        with self._comments_lock:
            existing = self._read_sidecar_comments_unlocked(fp)
            existing.append(comment)
            self._write_sidecar_comments_unlocked(fp, rel_posix, existing)

        self.emit("state_sync", {"reason": "comment_added", "path": rel_posix, "comment_id": comment["id"]})
        return copy.deepcopy(comment)

    def resolve_comment(
        self,
        comment_id: str,
        resolved: bool = True,
        delete: bool = False,
        path: Optional[str] = None,
    ) -> dict[str, Any]:
        """Resolve, unresolve, or delete a sidecar comment (human-only, undoable)."""
        cid = str(comment_id or "").strip()
        if not cid:
            raise ValueError("comment_id is required")

        candidates: list[Path] = []
        with self._comments_lock:
            if path and str(path).strip():
                _, rel_posix, _ = self.guardrails.canonicalize_path(str(path))
                candidates = [self._comment_sidecar_path(rel_posix)]
            elif self.comments_dir.exists():
                candidates = sorted(self.comments_dir.glob("*.json"))

            for fp in candidates:
                if not fp.exists():
                    continue
                try:
                    raw = json.loads(fp.read_text(encoding="utf-8"))
                except Exception:
                    continue
                items = list(raw.get("comments") or []) if isinstance(raw, dict) else []
                idx = next((i for i, c in enumerate(items) if str(c.get("id")) == cid), None)
                if idx is None:
                    continue
                prev_payload = copy.deepcopy(raw)
                rel_posix = str(raw.get("path") or items[idx].get("path") or "")
                target_cmt = copy.deepcopy(items[idx])
                if delete:
                    items.pop(idx)
                    label = f"Deleted comment {cid}"
                else:
                    items[idx]["resolved"] = bool(resolved)
                    target_cmt = copy.deepcopy(items[idx])
                    label = f"{'Resolved' if resolved else 'Reopened'} comment {cid}"
                self._write_sidecar_comments_unlocked(fp, rel_posix, items)
                ev = self._push_undo(
                    "comment_update",
                    label,
                    {"sidecar_path": str(fp), "previous_payload": prev_payload, "comment_id": cid},
                )
                self.emit("state_sync", {"reason": "comment_updated", "comment_id": cid, "deleted": bool(delete)})
                return {
                    "ok": True,
                    "comment": target_cmt,
                    "deleted": bool(delete),
                    "undo_event_id": ev["id"],
                }
        raise KeyError(f"Unknown comment_id: {cid}")

    def _resolve_helios_ids_for_studio_ids(self, ids: Sequence[str]) -> list[str]:
        out: list[str] = []
        with self._lock:
            active_by_id = {b["id"]: b for b in self.active_bricks}
            vault_by_id = dict(self.vault_bricks)
        for bid in ids:
            b = active_by_id.get(bid) or vault_by_id.get(bid)
            if b and b.get("helios_brick_id"):
                out.append(str(b["helios_brick_id"]))
            elif bid in self._active_helios_ids:
                out.append(self._active_helios_ids[bid])
            else:
                out.append(str(bid))
        return out

    def apply_ids(
        self,
        action: str,
        ids: Sequence[str],
        tier: str = "T1",
        slice_key: Optional[str] = None,
        target: Optional[str] = None,
        immutable: bool = True,
        actor: str = "human",
    ) -> dict[str, Any]:
        """Separate mutating bulk action tool operating ONLY on an explicit resolved ID list (capped at MAX_APPLY_IDS)."""
        act = str(action or "").strip().lower()
        clean_ids = [str(x).strip() for x in (ids or []) if str(x).strip()]
        if not clean_ids:
            raise ValueError("apply_ids requires a non-empty list of resolved IDs")
        if len(clean_ids) > MAX_APPLY_IDS:
            raise ValueError(f"apply_ids exceeds hard cap of {MAX_APPLY_IDS} IDs per call (got {len(clean_ids)})")
        if act not in ("mount", "evict", "pin", "unpin", "offload", "reload", "mount_subdoc"):
            raise ValueError(f"Unsupported kv.apply_ids action: {action!r}")

        results: list[dict[str, Any]] = []

        def _estimate_bricks_bytes(ids_list: Sequence[str]) -> int:
            total_b = 0
            with self._lock:
                by_id = {b["id"]: b for b in self.active_bricks}
                by_id.update(self.vault_bricks)
            for bid in ids_list:
                b = by_id.get(bid)
                if not b:
                    continue
                if int(b.get("vram_bytes") or 0) > 0:
                    total_b += int(b["vram_bytes"])
                elif int(b.get("ram_bytes") or 0) > 0:
                    total_b += int(b["ram_bytes"])
                elif int(b.get("disk_bytes") or 0) > 0:
                    total_b += int(b["disk_bytes"])
                else:
                    pages = int(b.get("pages") or max(1, (int(b.get("tokens") or 64) + 63) // 64))
                    total_b += pages * KV_BYTES_PER_PAGE
            return total_b

        if act == "offload":
            tgt = str(target or "ram").strip().lower()
            if tgt not in ("ram", "nvme"):
                raise ValueError(f"offload target must be 'ram' or 'nvme' (got {target!r})")
            if tgt == "nvme" and not immutable:
                raise ValueError("NVMe offload strictly enforces immutable=True (TBW guardrail)")
            est_bytes = _estimate_bricks_bytes(clean_ids)
            h_ids = self._resolve_helios_ids_for_studio_ids(clean_ids)
            t_dma = time.perf_counter()
            there: Optional[dict[str, dict[str, Any]]] = None
            if tgt == "ram" and isinstance(self.adapter, HeliosAdapter):
                res = self.adapter.park_bricks(h_ids, immutable=bool(immutable))
                there, eff_strip = res.pop("there"), not res["whole"]
            else:
                eff_strip = bool(tgt == "ram")
                res = self.adapter.offload_bricks(
                    h_ids,
                    target=tgt,
                    immutable=(True if tgt == "nvme" else bool(immutable)),
                    strip_state=eff_strip,
                )
            dma_ms = (time.perf_counter() - t_dma) * 1000.0
            if res.get("ok"):
                raw_res = res.get("result") if isinstance(res.get("result"), dict) else res
                raw_bytes = int(
                    raw_res.get("bytes_written")
                    or raw_res.get("bytes_transferred")
                    or raw_res.get("bytes")
                    or raw_res.get("bytes_freed")
                    or raw_res.get("ram_bytes")
                    or raw_res.get("disk_bytes")
                    or 0
                )
                n_bytes = raw_bytes if raw_bytes > 0 else est_bytes
                dma_label = ", ".join(clean_ids[:2]) + (f" +{len(clean_ids) - 2}" if len(clean_ids) > 2 else "")
                self.perf.record_dma(
                    action="offload_nvme" if tgt == "nvme" else "offload_ram",
                    n_bricks=len(clean_ids),
                    n_bytes=n_bytes,
                    elapsed_ms=dma_ms,
                    label=dma_label,
                    io_mode=raw_res.get("io_mode"),
                    brick_format=raw_res.get("brick_format") or raw_res.get("format"),
                    crc_verified=raw_res.get("crc_verified") if raw_res.get("crc_verified") is not None else raw_res.get("crc_ok"),
                    identity_verified=raw_res.get("identity_verified") if raw_res.get("identity_verified") is not None else raw_res.get("identity_ok"),
                    provenance="measured" if raw_bytes > 0 else "derived",
                )
                new_res = "RAM_WARM" if tgt == "ram" else "NVME_COLD"
                with self._lock:
                    for bid in clean_ids:
                        saved_hid = self._active_helios_ids.pop(bid, None)
                        self._active_brick_keys.pop(bid, None)
                        self.brick_page_map.pop(bid, None)
                        ab = next((b for b in self.active_bricks if b["id"] == bid), None)
                        if ab and ab.get("tier") != "T0":
                            self.active_bricks = [b for b in self.active_bricks if b["id"] != bid]
                            vcopy = copy.deepcopy(ab)
                            vcopy["tier"] = "T4"
                            vcopy["residency"] = new_res
                            if saved_hid:
                                vcopy["helios_brick_id"] = saved_hid
                            if eff_strip:
                                vcopy["state_kind"] = "STRIPPED"
                            self.vault_bricks[bid] = vcopy
                        elif bid in self.vault_bricks:
                            self.vault_bricks[bid]["residency"] = new_res
                            if saved_hid:
                                self.vault_bricks[bid]["helios_brick_id"] = saved_hid
                            if eff_strip:
                                self.vault_bricks[bid]["state_kind"] = "STRIPPED"
                        row = (there or {}).get(str((self.vault_bricks.get(bid) or {}).get("helios_brick_id")))
                        if row:
                            self._in_memory.add(row["brick_id"])
                            self.vault_bricks[bid]["state_kind"] = "STRIPPED" if row.get("state_stripped") else "WHOLE"
                            self.vault_bricks[bid]["ram_bytes"] = int(row.get("ram_bytes") or 0)
                    lost = self._note_lost(there)
                    self._ensure_t0_anchor_if_needed()
                    if not [b for b in self.active_bricks if b.get("tier") != "T0" and b.get("id") != "t0_repo_anchor"]:
                        self._active_helios_ids.clear()
                        self.brick_page_map.clear()
                        self.last_mount_info = {
                            **self.last_mount_info,
                            "bus_revision": self.bus_revision + 1,
                            "checkpoint_id": None,
                            "total_tokens": 0,
                            "total_pages": 0,
                        }
                        if hasattr(self.adapter, "reset_last_alloc"):
                            try:
                                self.adapter.reset_last_alloc()  # type: ignore[attr-defined]
                            except Exception:
                                pass
                    self.bus_revision += 1
                self._save_persisted_vault()
                try:
                    self.refresh_catalog(include_engine_bricks=False)
                except Exception:
                    pass
                if getattr(self, "time_machine", None) is not None and self.active_thread_id:
                    try:
                        off_sp = self.time_machine.record_standalone_span(
                            thread_id=self.active_thread_id,
                            track="kv_bus",
                            kind=f"kv_offload_{tgt}",
                            label=f"DMA Offload → {new_res}: {dma_label}",
                            duration_ms=max(20.0, round(dma_ms, 2)),
                            status="ok",
                            agent_id="global",
                            lane_kind="global",
                            signal_level="info",
                            attributes={"ids": clean_ids, "target": tgt, "residency": new_res, "bytes": n_bytes, "elapsed_ms": round(dma_ms, 2)},
                        )
                        self.emit("timeline_span_end", {"thread_id": self.active_thread_id, "span": off_sp})
                    except Exception:
                        pass
                self.emit("kv_offload", {
                    "ids": clean_ids,
                    "target": tgt,
                    "residency": new_res,
                    "strip_state": eff_strip,
                    "lost": lost,
                    "elapsed_ms": round(dma_ms, 2),
                    "bytes": n_bytes,
                })
                self.emit("state_sync", {"reason": f"kv_offload_{tgt}", "ids": clean_ids})
            return {"ok": bool(res.get("ok")), "action": act, "target": tgt, "ids": clean_ids, "offload": res}

        if act == "reload":
            est_bytes = _estimate_bricks_bytes(clean_ids)
            h_ids = self._resolve_helios_ids_for_studio_ids(clean_ids)
            t_dma = time.perf_counter()
            res = self.adapter.reload_bricks(h_ids)
            dma_ms = (time.perf_counter() - t_dma) * 1000.0
            if res.get("ok"):
                raw_res = res.get("result") if isinstance(res.get("result"), dict) else res
                raw_bytes = int(
                    raw_res.get("bytes_read")
                    or raw_res.get("bytes_transferred")
                    or raw_res.get("bytes")
                    or raw_res.get("vram_bytes")
                    or 0
                )
                n_bytes = raw_bytes if raw_bytes > 0 else est_bytes
                dma_label = ", ".join(clean_ids[:2]) + (f" +{len(clean_ids) - 2}" if len(clean_ids) > 2 else "")
                self.perf.record_dma(
                    action="reload",
                    n_bricks=len(clean_ids),
                    n_bytes=n_bytes,
                    elapsed_ms=dma_ms,
                    label=dma_label,
                    io_mode=raw_res.get("io_mode"),
                    brick_format=raw_res.get("brick_format") or raw_res.get("format"),
                    crc_verified=raw_res.get("crc_verified") if raw_res.get("crc_verified") is not None else raw_res.get("crc_ok"),
                    identity_verified=raw_res.get("identity_verified") if raw_res.get("identity_verified") is not None else raw_res.get("identity_ok"),
                    provenance="measured" if raw_bytes > 0 else "derived",
                )
                with self._lock:
                    for bid in clean_ids:
                        if bid in self.vault_bricks:
                            self.vault_bricks[bid]["residency"] = "VRAM_WARM"
                self._save_persisted_vault()
                try:
                    self.refresh_catalog(include_engine_bricks=False)
                except Exception:
                    pass
                if getattr(self, "time_machine", None) is not None and self.active_thread_id:
                    try:
                        rel_sp = self.time_machine.record_standalone_span(
                            thread_id=self.active_thread_id,
                            track="kv_bus",
                            kind="kv_reload",
                            label=f"DMA Reload → VRAM_WARM: {dma_label}",
                            duration_ms=max(20.0, round(dma_ms, 2)),
                            status="ok",
                            agent_id="global",
                            lane_kind="global",
                            signal_level="info",
                            attributes={"ids": clean_ids, "bytes": n_bytes, "elapsed_ms": round(dma_ms, 2)},
                        )
                        self.emit("timeline_span_end", {"thread_id": self.active_thread_id, "span": rel_sp})
                    except Exception:
                        pass
                self.emit("state_sync", {"reason": "kv_reload", "ids": clean_ids})
            return {"ok": bool(res.get("ok")), "action": act, "ids": clean_ids, "reload": res}

        for item_id in clean_ids:
            try:
                if act == "mount":
                    # Support entity/vault ID, benchmark row ID (resolve source_path), or workspace relative path
                    if item_id in self.vault_bricks or self.graph.get_entity(item_id):
                        r = self.mount_entity(item_id, tier=tier, actor=actor)
                        results.append({"id": item_id, "ok": True, "brick_id": r["brick"]["id"], "tier": r["brick"]["tier"]})
                    else:
                        # Check if item_id is a benchmark row id -> resolve source_path
                        resolved_path = item_id
                        if item_id.startswith("bench_"):
                            self.catalog.refresh_receipts()
                            q = self.catalog.execute_plan(
                                {"from": "benchmarks", "where": [{"field": "id", "op": "==", "value": item_id}], "limit": 1}
                            )
                            if q["rows"] and q["rows"][0].get("source_path"):
                                resolved_path = str(q["rows"][0]["source_path"])
                        if slice_key:
                            r = self.mount_subdoc(resolved_path, slice_key=slice_key, tier=tier, actor=actor)
                        else:
                            r = self.mount_file(resolved_path, tier=tier, actor=actor)
                        results.append({"id": item_id, "ok": True, "brick_id": r["brick"]["id"], "tier": r["brick"]["tier"]})
                elif act == "mount_subdoc":
                    resolved_path = item_id
                    if item_id.startswith("bench_"):
                        self.catalog.refresh_receipts()
                        q = self.catalog.execute_plan(
                            {"from": "benchmarks", "where": [{"field": "id", "op": "==", "value": item_id}], "limit": 1}
                        )
                        if q["rows"] and q["rows"][0].get("source_path"):
                            resolved_path = str(q["rows"][0]["source_path"])
                    r = self.mount_subdoc(resolved_path, slice_key=slice_key, tier=tier, actor=actor)
                    results.append({"id": item_id, "ok": True, "brick_id": r["brick"]["id"], "slice_label": r["slice_label"]})
                elif act == "evict":
                    r = self.evict_brick(item_id, actor=actor, exact_only=True)
                    results.append({"id": item_id, "ok": bool(r.get("ok")), "error": r.get("error")})
                elif act in ("pin", "unpin"):
                    r = self.pin_brick(item_id, pinned=(act == "pin"))
                    results.append({"id": item_id, "ok": bool(r.get("ok")), "error": r.get("error")})
            except Exception as e:
                results.append({"id": item_id, "ok": False, "error": str(e)})

        all_ok = all(r.get("ok") for r in results)
        return {"ok": all_ok, "action": act, "count": len(results), "results": results}

    # ------------------------------------------------------------------
    # Skin Discovery (Host-Decided Trust) & WebMCP Namespace Enforcement
    # ------------------------------------------------------------------

    def discover_skins(self) -> list[dict[str, Any]]:
        """Discover built-in skins (`module` or explicit `iframe`) and external workspace skins (ALWAYS forced `iframe`)."""
        out: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        def _normalize_tabs(data: dict[str, Any]) -> None:
            slots = data.get("slots")
            if not isinstance(slots, dict):
                slots = {}
                data["slots"] = slots
            wb_tabs = slots.get("workbench_tabs")
            top_tabs = data.get("tabs")
            if isinstance(wb_tabs, list) and wb_tabs and not isinstance(top_tabs, list):
                data["tabs"] = wb_tabs
            elif isinstance(top_tabs, list) and top_tabs and not (isinstance(wb_tabs, list) and wb_tabs):
                slots["workbench_tabs"] = top_tabs

        # 1. Built-in installed skins (`studio/skins/`) — host honors explicit `iframe` runtime/entry or trusted `module`
        builtin_dir = self.studio_ui_dir / "skins"
        if builtin_dir.exists():
            for d in sorted(builtin_dir.iterdir()):
                if not d.is_dir() or d.name.startswith("_"):
                    continue
                mf = d / "manifest.json"
                if not mf.exists():
                    continue
                try:
                    data = json.loads(mf.read_text(encoding="utf-8"))
                    sid = str(data.get("id") or d.name)
                    data["id"] = sid
                    data["base_url"] = f"/skins/{d.name}"
                    data["source"] = "builtin"
                    is_iframe = (
                        data.get("runtime") == "iframe"
                        or data.get("isolation") == "iframe"
                        or bool(data.get("iframe_entry"))
                    )
                    mode = "iframe" if is_iframe else "module"
                    data["trust_mode"] = mode
                    data["isolation"] = mode
                    data["runtime"] = mode
                    _normalize_tabs(data)
                    out.append(data)
                    seen_ids.add(sid)
                except Exception:
                    pass

        # 2. External workspace skins (`<workspace>/.kvstudio/skins/`) — HOST ALWAYS FORCES `iframe`
        ext_dir = self.workspace_root / ".kvstudio" / "skins"
        if ext_dir.exists():
            for d in sorted(ext_dir.iterdir()):
                if not d.is_dir() or d.name.startswith("_"):
                    continue
                mf = d / "manifest.json"
                if not mf.exists():
                    continue
                try:
                    data = json.loads(mf.read_text(encoding="utf-8"))
                    sid = str(data.get("id") or d.name)
                    if sid in seen_ids:
                        continue
                    data["id"] = sid
                    data["base_url"] = f"/ext_skins/{d.name}"
                    data["source"] = "workspace_external"
                    # Host decides trust: external/workspace skins NEVER run in host DOM as `module`
                    data["trust_mode"] = "iframe"
                    data["isolation"] = "iframe"
                    data["runtime"] = "iframe"
                    _normalize_tabs(data)
                    out.append(data)
                    seen_ids.add(sid)
                except Exception:
                    pass
        return out

    def _skin_meta(self, skin_id: str) -> tuple[list[str], str, str]:
        if skin_id == "studio_core":
            return ["cockpit", "ui"], "module", "builtin"
        for sk in self.discover_skins():
            if sk.get("id") == skin_id:
                ns = sk.get("webmcp_namespaces") or sk.get("webmcp_namespace")
                ns_list: list[str] = []
                if isinstance(ns, list):
                    ns_list = [str(x) for x in ns if str(x).strip()]
                elif isinstance(ns, str) and ns.strip():
                    ns_list = [ns.strip()]
                return ns_list, str(sk.get("trust_mode") or "iframe"), str(sk.get("source") or "external")
        return [], "iframe", "external"

    def register_builtin_cockpit_tools(self) -> dict[str, Any]:
        """Register the protected built-in 11-verb `cockpit.*` manifest under `studio_core`."""
        from kvlink.studio.cockpit_contract import COCKPIT_MANIFEST_VERSION, COCKPIT_TOOLS

        tools = [
            {
                "name": t["name"],
                "description": t["description"],
                "inputSchema": dict(t["inputSchema"]),
                "risk": t["risk"],
                "manifest_version": COCKPIT_MANIFEST_VERSION,
            }
            for t in COCKPIT_TOOLS
        ]
        return self.register_webmcp_tools(
            "studio_core",
            tools,
            declared_namespaces=["cockpit"],
            strict=False,
        )

    def _allowed_namespaces_for_skin(self, skin_id: str) -> list[str]:
        return self._skin_meta(skin_id)[0]

    def register_webmcp_tools(
        self,
        skin_id: str,
        tools: list[dict[str, Any]],
        declared_namespaces: Optional[Sequence[str]] = None,
        strict: bool = False,
    ) -> dict[str, Any]:
        """Register WebMCP tools strictly within the skin's declared `webmcp_namespace` and trust mode.

        Validates ALL candidate tools BEFORE replacing existing registrations, and protects
        the built-in `cockpit.*` namespace from external or non-core skins.
        """
        from kvlink.studio.cockpit_contract import COCKPIT_MANIFEST_VERSION, COCKPIT_NAMESPACE

        skin_ns, trust_mode, source = self._skin_meta(skin_id)
        allowed_ns = list(declared_namespaces) if declared_namespaces is not None else skin_ns
        accepted: list[dict[str, Any]] = []
        blocked: list[dict[str, str]] = []

        for t in tools:
            name = str(t.get("name") or "").strip()
            if not name:
                continue
            if name.startswith(f"{COCKPIT_NAMESPACE}.") and (
                skin_id != "studio_core" or trust_mode != "module" or source != "builtin"
            ):
                reason = "Built-in 'cockpit.*' namespace is reserved for studio_core and cannot be registered by skins"
                blocked.append({"name": name, "reason": reason})
                self.guardrails.record_audit("webmcp_register", skin_id, name, "deny", reason)
                continue
            ns_ok, ns_reason = self.guardrails.check_webmcp_namespace(
                name, allowed_ns, trust_mode=trust_mode, source=source
            )
            if not ns_ok:
                blocked.append({"name": name, "reason": ns_reason})
                self.guardrails.record_audit("webmcp_register", skin_id, name, "deny", ns_reason)
                continue
            tier = self.guardrails.get_webmcp_tier(name)
            if tier == "deny":
                blocked.append({"name": name, "reason": "Tool denied by guardrails policy"})
                self.guardrails.record_audit("webmcp_register", skin_id, name, "deny", "Tool denied by guardrails")
                continue
            desc = {
                "name": name,
                "description": str(t.get("description") or ""),
                "inputSchema": dict(t.get("inputSchema") or {"type": "object", "properties": {}}),
                "risk": str(t.get("risk") or "ui"),
                "policy_tier": tier,
                "skin_id": skin_id,
                "owner": skin_id,
                "manifest_version": str(t.get("manifest_version") or COCKPIT_MANIFEST_VERSION),
            }
            accepted.append(desc)

        if strict and blocked:
            first = blocked[0]
            raise AccessDeniedByGuardrail(first["name"], first["reason"], actor=skin_id, mode="deny")

        # Only mutate registry AFTER validation passes (and never let an all-blocked batch wipe valid tools!)
        if accepted or not blocked:
            with self._lock:
                self.webmcp_tools = {k: v for k, v in self.webmcp_tools.items() if v.get("skin_id") != skin_id}
                for desc in accepted:
                    self.webmcp_tools[desc["name"]] = desc

        self.emit("webmcp_tools_updated", {"skin_id": skin_id, "count": len(accepted)})
        return {"ok": True, "owner": skin_id, "registered": accepted, "blocked": blocked}

    def submit_webmcp_result(
        self,
        call_id: str,
        result: Any,
        ok: bool = True,
        error: Optional[str] = None,
        owner_id: Optional[str] = None,
    ) -> dict[str, Any]:
        with self._lock:
            slot = self._pending_webmcp.get(call_id)
            if not slot:
                return {"ok": False, "code": "UNKNOWN_WEBMCP_CALL", "error": f"Unknown or expired WebMCP call_id: {call_id}"}
            expected_owner = slot.get("owner_id")
            if expected_owner and owner_id != expected_owner:
                return {
                    "ok": False,
                    "code": "RESULT_OWNER_MISMATCH",
                    "error": f"WebMCP result owner mismatch for call_id={call_id}",
                }
            if slot.get("resolved"):
                return {
                    "ok": False,
                    "code": "RESULT_ALREADY_RESOLVED",
                    "error": f"WebMCP call_id={call_id} already resolved",
                }
            slot["resolved"] = True
            slot["resolved_by"] = owner_id
            slot["result"] = result
            slot["ok"] = bool(ok)
            slot["error"] = error
            slot["event"].set()
        return {"ok": True, "call_id": call_id}

    def resolve_approval(
        self,
        approval_id: str,
        approved: bool,
        headers: dict[str, str],
        call_id: Optional[str] = None,
        args_sha256: Optional[str] = None,
        for_run: bool = False,
    ) -> dict[str, Any]:
        """Single-use human approval cryptographically bound to `(call_id, args_sha256)`. `for_run`: and a yes to the other commands
        of the same run (`agent_runs`)."""
        ok_tok, reason = self.guardrails.verify_human_request(headers)
        if not ok_tok:
            self.guardrails.record_audit("approval_resolve", "unknown", approval_id, "deny", reason)
            raise AccessDeniedByGuardrail(approval_id, reason, actor="unknown", mode="deny")
        return self._resolve_approval(approval_id, approved, call_id, args_sha256, for_run)

    def answer_as_the_person(self, approval_id: str, approved: bool, by: str) -> dict[str, Any]:
        """The answer of an agent that acts as the person. `pilots.Pilots` has asked whether it may."""
        with self._lock:
            req = dict(self.pending_approvals.get(approval_id) or {})
        return self._resolve_approval(approval_id, approved, req.get("call_id"), req.get("args_sha256"), by=by)

    def _resolve_approval(
        self, approval_id: str, approved: bool, call_id: Optional[str], args_sha256: Optional[str], for_run: bool = False, by: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            req = self.pending_approvals.get(approval_id)
            if not req:
                self.guardrails.record_audit("approval_resolve", "human", approval_id, "deny", "Unknown approval_id")
                return {"ok": False, "error": f"Unknown approval_id: {approval_id}"}
            if req.get("consumed") or req.get("status") != "pending":
                self.guardrails.record_audit("approval_resolve", "human", approval_id, "deny", "Replay of consumed approval rejected")
                return {"ok": False, "error": "Approval already consumed (replay rejected)"}
            if not call_id or call_id != req["call_id"]:
                self.guardrails.record_audit("approval_resolve", "human", approval_id, "deny", "Forged or mismatched call_id")
                return {"ok": False, "error": "call_id mismatch (forged approval rejected)"}
            if not args_sha256 or args_sha256 != req["args_sha256"]:
                self.guardrails.record_audit("approval_resolve", "human", approval_id, "deny", "args_sha256 mismatch")
                return {"ok": False, "error": "args_sha256 mismatch (tampered arguments rejected)"}

            req["consumed"] = True
            req["status"] = "approved" if approved else "rejected"
            if approved and for_run and req.get("run_id"):
                self.agent_runs.say_yes(req["run_id"])
            req["resolved_at"] = round(time.time(), 3)
            ev = req.get("_event")
            if ev:
                ev.set()

        self.guardrails.record_audit(
            "approval_resolve",
            "human",
            req["tool_name"],
            "allow" if approved else "deny",
            f"{by or 'Human'} {'approved' if approved else 'rejected'} {req['tool_name']}",
            {**({"by": by} if by else {}), "approval_id": approval_id, "call_id": req["call_id"], "args_sha256": req["args_sha256"]},
        )
        self.emit("approval_resolved", {
            "approval_id": approval_id,
            "call_id": req["call_id"],
            "status": req["status"],
            "tool_name": req["tool_name"],
        })
        if answered := req.get("_answered"):
            answered(bool(approved), bool(for_run), by)
        return {"ok": True, "approval_id": approval_id, "call_id": req["call_id"], "status": req["status"]}

    def ask_the_person(self, tool_name: str, arguments: Mapping[str, Any], shown: Mapping[str, Any], answered: Callable[[bool, bool, str], None]) -> str:
        """Put a question on the page and do not wait. `shown`: the words. `answered` hears yes or no, whether it holds for all that follow, and
        who has answered in the person's place, if somebody did."""
        args = dict(arguments)
        record = {
            "id": f"apr_{uuid.uuid4().hex[:10]}", "call_id": f"call_{uuid.uuid4().hex[:8]}", "args_sha256": canonical_args_sha256(args), "tool_name": tool_name,
            "arguments": args, "status": "pending", "consumed": False, "created_at": round(time.time(), 3), "asks": dict(shown), "_answered": answered,
        }
        with self._lock:
            self.pending_approvals[record["id"]] = record
        self.emit("approval_required", {k: record[k] for k in ("call_id", "args_sha256", "tool_name")} | {"approval_id": record["id"], "title": shown.get("title")})
        return record["id"]

    def take_question_back(self, approval_id: str) -> None:
        """Nobody waits for the answer any more, or somebody else has given it."""
        with self._lock:
            req = self.pending_approvals.get(approval_id)
            if req is None or req["status"] != "pending":
                return
            req["status"] = "taken back"
        self.emit("state_sync", {"reason": "question_taken_back", "approval_id": approval_id})

    def _check_tool_arguments_under_view(
        self,
        tool_name: str,
        arguments: Mapping[str, Any],
        eff_view: CallerView,
    ) -> Optional[str]:
        """Inspect ALL path-like and entity-id tool arguments under `CallerView`.

        Returns None if allowed, or an error message (`"File not found"`) if any target is hidden/denied.
        """
        if eff_view.principal != "agent" and eff_view.horizon_rank is None:
            return None

        path_keys = ("path", "file", "from_path", "to_path", "source_path", "target_path")
        entity_keys = ("entity_id", "parent_id", "brick_id", "target_id", "node_id")
        list_keys = ("ordered_child_ids", "brick_ids", "ids", "paths", "scout_paths", "entity_ids")

        def _check_path_val(raw_p: Any) -> bool:
            sp = str(raw_p or "").strip()
            if not sp:
                return True
            if not self.is_path_visible_in_view(sp, eff_view):
                return False
            # For file-reading / file-opening tools, also hide missing files uniformly
            if tool_name in ("book.open_scene", "book.highlight_passage", "ui.open_file", "ui.highlight_lines", "book.add_margin_comment"):
                try:
                    resolved, _, _ = self.guardrails.canonicalize_path(sp)
                    if not resolved.exists() or not resolved.is_file():
                        return False
                except AccessDeniedByGuardrail:
                    return False
            return True

        def _check_entity_or_path(raw_val: Any) -> bool:
            sv = str(raw_val or "").strip()
            if not sv:
                return True
            # Check known graph entity first
            ent = self.graph.get_entity(sv)
            if ent is not None:
                return self.is_entity_visible_in_view(ent, eff_view)
            # Check mounted / vaulted bricks
            with self._lock:
                b = next((x for x in self.active_bricks if x.get("id") == sv or x.get("file") == sv), None)
                if b is None:
                    b = self.vault_bricks.get(sv)
            if b is not None:
                rel_file = b.get("file") or b.get("source_file")
                ent_b = {
                    "id": str(b["id"]),
                    "uri": f"file://{rel_file}" if rel_file else "",
                    "tags": list(b.get("tags") or []),
                    "meta": dict(b.get("meta") or {}),
                }
                return self.is_entity_visible_in_view(ent_b, eff_view, content=b.get("content"))
            # Check if it looks like a workspace path (contains / or . or matches a file/denied path)
            if "/" in sv or "." in sv or sv.startswith("file://"):
                return self.is_path_visible_in_view(sv, eff_view)
            return True

        for pk in path_keys:
            if pk in arguments and arguments[pk] is not None:
                if not _check_path_val(arguments[pk]):
                    return "File not found"

        for ek in entity_keys:
            if ek in arguments and arguments[ek] is not None:
                if not _check_entity_or_path(arguments[ek]):
                    return "File not found"

        if "node_id_or_path" in arguments and arguments["node_id_or_path"] is not None:
            if not _check_entity_or_path(arguments["node_id_or_path"]):
                return "File not found"

        for lk in list_keys:
            raw_list = arguments.get(lk)
            if isinstance(raw_list, (list, tuple)):
                for item in raw_list:
                    if lk == "paths":
                        if not _check_path_val(item):
                            return "File not found"
                    else:
                        if not _check_entity_or_path(item):
                            return "File not found"

        return None

    def dispatch_tool_call(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        actor: str = "agent",
        wait_for_approval: bool = True,
        approval_timeout_s: float = DEFAULT_TURN_TIMEOUT_S,
        webmcp_timeout_s: float = 12.0,
        view: Optional[CallerView] = None,
        owner_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Route a Core KV/Catalog or WebMCP tool call through Layer 1 Guardrails (`auto` / `confirm` / `deny`) and `CallerView`."""
        eff_view = self.resolve_view(view, actor=actor)
        if eff_view.principal != "human":
            self._locks_go_along()
        if eff_view.principal == "agent":
            arguments = names_meant(arguments, self.workspace_root, PATH_ARGUMENTS)
        tier = self.guardrails.get_webmcp_tier(tool_name)
        call_id = f"call_{uuid.uuid4().hex[:10]}"
        args_hash = canonical_args_sha256(arguments)

        if tool_name.startswith("cockpit."):
            from kvlink.studio.cockpit_contract import (
                build_cockpit_error,
                resolve_cockpit_action_risk,
                validate_cockpit_tool_args,
            )

            valid_args, arg_val_err = validate_cockpit_tool_args(tool_name, arguments)
            if not valid_args:
                return {
                    **build_cockpit_error(
                        "INVALID_COCKPIT_ARGS",
                        str(arg_val_err or f"Invalid arguments for {tool_name}"),
                        recovery_hint="Check required fields, types, and action-specific parameters in the cockpit manifest.",
                    ),
                    "status": "invalid_args",
                    "status_code": 400,
                    "tier": tier,
                    "call_id": call_id,
                    "tool_name": tool_name,
                }
            risk_info = resolve_cockpit_action_risk(tool_name, arguments)
            if tool_name == "cockpit.agent_bridge" and tier != "deny":
                tier = "auto" if risk_info["risk"] == "read_ui" else "confirm"
            elif risk_info["risk"] == "mutate" and tier == "auto":
                tier = "confirm"

        # NVMe offload ALWAYS enforces the stricter `kv.offload_nvme` floor (confirm/deny)
        if tool_name == "kv.apply_ids" and str(arguments.get("action") or "").lower() == "offload" and str(arguments.get("target") or "").lower() == "nvme":
            nvme_tier = self.guardrails.get_webmcp_tier("kv.offload_nvme")
            if nvme_tier == "deny":
                tier = "deny"
            elif nvme_tier == "confirm" and tier == "auto":
                tier = "confirm"
        elif (
            self.autonomous_kv_os
            and tool_name == "kv.apply_ids"
            and tier == "confirm"
            and str(arguments.get("action") or "").lower() in ("mount", "evict", "reload", "offload")
            and str(arguments.get("target") or "ram").lower() != "nvme"
        ):
            tier = "auto"

        if tier == "deny":
            self.guardrails.record_audit("tool_dispatch", eff_view.principal, tool_name, "deny", "Blocked by WebMCP deny policy", {"call_id": call_id})
            self.emit("audit_alert", {"tool_name": tool_name, "decision": "deny", "reason": "BlockedByGuardrail"})
            return {
                "ok": False,
                "status": "denied",
                "tier": "deny",
                "call_id": call_id,
                "tool_name": tool_name,
                "error": f"BlockedByGuardrail: tool '{tool_name}' is denied by Layer 1 policy",
            }

        # Inspect ALL path-like & entity-id arguments under CallerView BEFORE approval/dispatch!
        arg_err = self._check_tool_arguments_under_view(tool_name, arguments, eff_view)
        if arg_err is not None:
            return {
                "ok": False,
                "status": "not_found",
                "status_code": 404,
                "tier": tier,
                "call_id": call_id,
                "tool_name": tool_name,
                "error": arg_err,
            }

        if (tool_name.startswith("cockpit.") and risk_info["risk"] == "mutate"
                and getattr(self, "cockpit_actions", None) is not None):
            # Voice/tool-originated changes never borrow a browser human token.
            # Return a bound proposal and let the human approval route commit it once.
            from kvlink.studio.cockpit_ops import CockpitOperationError
            try:
                preview = self.cockpit_actions.prepare(tool_name, arguments, call_id=call_id)
            except CockpitOperationError as exc:
                return build_cockpit_error(exc.error_code, str(exc), candidates=exc.candidates)
            except (OSError, KeyError, ValueError):
                return build_cockpit_error("INVALID_TARGET", "Refresh the current provider.")
            return {**preview, "ok": False, "error_code": "NEEDS_CONFIRMATION", "status": "pending_approval"}

        if tier == "confirm" and eff_view.principal == "agent":
            approval_id = f"apr_{uuid.uuid4().hex[:10]}"
            ev = threading.Event()
            record = {
                "id": approval_id,
                "call_id": call_id,
                "args_sha256": args_hash,
                "tool_name": tool_name,
                "arguments": arguments,
                "status": "pending",
                "consumed": False,
                "created_at": round(time.time(), 3),
                "_event": ev,
            }
            with self._lock:
                self.pending_approvals[approval_id] = record
            self.emit("approval_required", {
                "approval_id": approval_id,
                "call_id": call_id,
                "args_sha256": args_hash,
                "tool_name": tool_name,
                "arguments": arguments,
            })
            if not wait_for_approval:
                return {
                    "ok": False,
                    "status": "pending_approval",
                    "tier": "confirm",
                    "approval_id": approval_id,
                    "call_id": call_id,
                    "args_sha256": args_hash,
                    "tool_name": tool_name,
                }
            stopping.wait(ev, approval_timeout_s)
            with self._lock:
                if stopping.stopped():
                    record["status"] = "stopped"
                if record["status"] == "pending":  # the model goes on without it, so a later click must not look as if it had done something
                    record["status"] = "timed_out"
                final_status = record["status"]
            if final_status == "timed_out":
                self.emit("state_sync", {"reason": "approval_timed_out", "approval_id": approval_id})
            if final_status != "approved":
                return {
                    "ok": False,
                    "status": final_status,
                    "tier": "confirm",
                    "approval_id": approval_id,
                    "call_id": call_id,
                    "tool_name": tool_name,
                    "error": f"Nobody answered the question whether {tool_name} may run. It was not run. That is not a no."
                    if final_status == "timed_out" else f"Tool '{tool_name}' was not approved (status={final_status})",
                }

        # Kernel core tools execute directly in Python (NEVER round-trip through WebMCP skin JS!)
        if tool_name in (
            "catalog.query",
            "mem.search",
            "kv.update_memory",
            "kv.commit_turn",
            "kv.apply_ids",
            "kv.mount_subdoc",
            "book.add_margin_comment",
            "list_workspace_files",
            "read_workspace_file",
            "kv_mount_file",
            "kv_evict_brick",
            "kv_switch_lens",
            "kv_excise_range",
            fetched.PUT_AWAY,
        ):
            return self._execute_core_tool(tool_name, arguments, actor=eff_view.principal, view=eff_view, call_id=call_id, tier=tier)

        # Unified Tool Registry: progressive discovery, skills, Pi extensions, external MCP client, scouts & subagents!
        if getattr(self, "tool_registry", None) is not None and (
            tool_name.startswith(("tools.", "skills.", "docs_kb.", "ext.", "mcp."))
            or tool_name in ("kv.scout_blindspots", "spawn_subagent")
        ):
            u_res = self.tool_registry.dispatch_unified_tool(tool_name, arguments, actor=eff_view.principal, view=eff_view)
            if u_res is not None:
                return {
                    "ok": bool(u_res.get("ok")),
                    "status": "completed" if u_res.get("ok") else "error",
                    "tier": tier,
                    "call_id": call_id,
                    "tool_name": tool_name,
                    "result": u_res,
                    "error": u_res.get("error"),
                }

        if tool_name in self.webmcp_tools:
            ev = threading.Event()
            with self._lock:
                self._pending_webmcp[call_id] = {
                    "call_id": call_id,
                    "tool_name": tool_name,
                    "arguments": arguments,
                    "owner_id": owner_id,
                    "resolved": False,
                    "resolved_by": None,
                    "event": ev,
                    "ok": False,
                    "result": None,
                    "error": None,
                }
            self.emit("webmcp_dispatch", {
                "call_id": call_id,
                "name": tool_name,
                "arguments": arguments,
                "owner_id": owner_id,
            })
            got = stopping.wait(ev, webmcp_timeout_s)
            with self._lock:
                slot = self._pending_webmcp.pop(call_id, None) or {}
            if not got:
                return {
                    "ok": False,
                    "status": "timeout",
                    "code": "UI_ACK_TIMEOUT",
                    "error_code": "UI_ACK_TIMEOUT",
                    "tier": tier,
                    "tool_name": tool_name,
                    "call_id": call_id,
                    "error": "No live browser acknowledged WebMCP dispatch within timeout",
                    "recovery_hint": "Verify Studio v2 is open and connected, then inspect status before retrying.",
                }
            return {
                "ok": bool(slot.get("ok")),
                "status": "completed" if slot.get("ok") else "error",
                "tier": tier,
                "tool_name": tool_name,
                "call_id": call_id,
                "result": slot.get("result"),
                "error": slot.get("error"),
            }

        return {"ok": False, "status": "unknown_tool", "tool_name": tool_name, "error": f"Unknown tool: {tool_name}"}

    def _execute_core_tool(
        self,
        tool_name: str,
        args: dict[str, Any],
        actor: str = "agent",
        view: Optional[CallerView] = None,
        call_id: Optional[str] = None,
        tier: str = "auto",
    ) -> dict[str, Any]:
        eff_view = self.resolve_view(view, actor=actor)
        try:
            if tool_name == "catalog.query":
                plan = args.get("plan")
                kql = args.get("kql")
                if plan is None and kql is None and "from" in args:
                    plan = args
                res = self.query_catalog(plan=plan, kql=kql, refresh=True, view=eff_view)
                return {
                    "ok": True,
                    "status": "completed",
                    "tool_name": tool_name,
                    "result": res,
                }
            if tool_name == "mem.search":
                res = self.mem_search_query(
                    query=str(args.get("query") or args.get("q") or ""),
                    scope=str(args.get("scope") or "all"),
                    hops=int(args.get("hops") if args.get("hops") is not None else 1),
                    top_k=int(args.get("top_k") if args.get("top_k") is not None else 10),
                    skip=int(args.get("skip") or 0),
                    seed_entities=args.get("seed_entities"),
                    view=eff_view,
                )
                return {
                    "ok": True,
                    "status": "completed",
                    "tier": tier,
                    "call_id": call_id,
                    "tool_name": tool_name,
                    "result": res,
                }
            if tool_name == "book.add_margin_comment":
                cmt = self.add_comment(
                    path=str(args.get("path") or ""),
                    text=str(args.get("text") or ""),
                    start_line=args.get("start_line"),
                    end_line=args.get("end_line"),
                    quote=str(args.get("quote") or ""),
                    category=str(args.get("category") or "continuity"),
                    author=args.get("author") or eff_view.view_id,
                    view=eff_view,
                )
                return {
                    "ok": True,
                    "status": "completed",
                    "tier": tier,
                    "call_id": call_id,
                    "tool_name": tool_name,
                    "result": cmt,
                }
            if tool_name == "kv.update_memory":
                ops = args.get("ops") if isinstance(args.get("ops"), list) else ([args] if args.get("op") or args.get("text") else [])
                res = self.update_working_memory(ops, actor=eff_view.principal)
                return {
                    "ok": bool(res.get("ok")),
                    "status": "completed",
                    "tier": tier,
                    "call_id": call_id,
                    "tool_name": tool_name,
                    "result": res,
                }
            if tool_name == "kv.commit_turn":
                res = self.commit_turn(
                    turn_index=int(args.get("turn_index") or 1),
                    turn_summary=str(args.get("turn_summary") or ""),
                    keep_facts=args.get("keep_facts") or (),
                    ruled_out=args.get("ruled_out") or (),
                    open_questions=args.get("open_questions") or (),
                    call_graph_links=args.get("call_graph_links") or (),
                    brick_ops=args.get("brick_ops") if isinstance(args.get("brick_ops"), Mapping) else None,
                    raw_turn_tokens=int(args.get("raw_turn_tokens") or 0),
                    authored_by=str(args.get("authored_by") or "model"),
                    source=str(args.get("source") or ""),
                    actor=eff_view.principal,
                )
                return {
                    "ok": bool(res.get("ok")),
                    "status": "completed",
                    "tier": tier,
                    "call_id": call_id,
                    "tool_name": tool_name,
                    "result": res,
                }
            if tool_name == "kv.apply_ids":
                res = self.apply_ids(
                    action=str(args.get("action") or ""),
                    ids=list(args.get("ids") or []),
                    tier=str(args.get("tier") or "T1"),
                    slice_key=args.get("slice_key"),
                    target=args.get("target"),
                    immutable=bool(args.get("immutable", True)),
                    actor=eff_view.principal,
                )
                return {
                    "ok": bool(res.get("ok")),
                    "status": "completed",
                    "tool_name": tool_name,
                    "result": res,
                }
            if tool_name == "kv.mount_subdoc":
                res = self.mount_subdoc(
                    rel_path=str(args.get("path") or ""),
                    slice_key=args.get("slice_key"),
                    start_char=args.get("start_char"),
                    end_char=args.get("end_char"),
                    tier=str(args.get("tier") or "T1"),
                    actor=eff_view.principal,
                    view=eff_view,
                )
                return {
                    "ok": True,
                    "status": "completed",
                    "tool_name": tool_name,
                    "result": {
                        "brick_id": res["brick"]["id"],
                        "slice_label": res["slice_label"],
                        "tokens": res["brick"]["tokens"],
                        **({"more": res["more"]} if res.get("more") else {}),
                    },
                }
            if tool_name == "list_workspace_files":
                lim_raw = args.get("limit")
                lim = int(lim_raw) if lim_raw is not None else None
                prefix = str(args.get("prefix") or "")
                files = self.list_files(prefix=prefix, actor=eff_view.principal, limit=lim, view=eff_view)
                note = self.said_of_left_out(self.left_out_for_models(prefix), prefix, eff_view) if eff_view.principal == "agent" else ""
                return {
                    "ok": True,
                    "status": "completed",
                    "tool_name": tool_name,
                    "result": {"count": len(files), "files": [f["path"] for f in files], **({"left_out": note} if note else {})},
                }
            if tool_name == "read_workspace_file":
                try:
                    data = self.read_file(str(args.get("path") or ""), actor=eff_view.principal, view=eff_view)
                except cuts.CutUnclear:
                    return {"ok": False, "status": "completed", "tool_name": tool_name, "error": self.CUT_WAITS}
                content = str(data["content"] or "")
                start_line = args.get("start_line")
                end_line = args.get("end_line")
                if start_line is not None or end_line is not None:
                    lines = content.splitlines()
                    s0 = max(1, int(start_line or 1)) - 1
                    e0 = int(end_line) if end_line is not None else len(lines)
                    content = "\n".join(lines[s0:e0])
                max_chars = args.get("max_chars")
                if max_chars is not None and int(max_chars) > 0:
                    content = content[: int(max_chars)]
                return {
                    "ok": True,
                    "status": "completed",
                    "tool_name": tool_name,
                    "result": {
                        "path": data["path"],
                        "chars": len(content),
                        "content_hash": data["content_hash"],
                        "content": content,
                    },
                }
            if tool_name == "kv_mount_file":
                if eff_view.principal == "agent" and str(args.get("tier") or "T1") == "T1" and args.get("insert_index") is None and (
                        kept := fetched.load(self, str(args.get("path") or ""), eff_view)):
                    return {"ok": True, "status": "completed", "tool_name": tool_name, "result": {"mounted": kept["path"], "tier": "T1", **kept}}
                res = self.mount_file(
                    str(args.get("path") or ""),
                    tier=str(args.get("tier") or "T1"),
                    actor=eff_view.principal,
                    insert_index=args.get("insert_index"),
                    view=eff_view,
                )
                return {
                    "ok": True,
                    "status": "completed",
                    "tool_name": tool_name,
                    "result": {"mounted": res["brick"]["file"], "tier": res["brick"]["tier"], "tokens": res["brick"]["tokens"]},
                }
            if tool_name == fetched.PUT_AWAY:
                names = args.get("paths") if args.get("paths") is not None else args.get("path")
                res = fetched.put_away(self, names if isinstance(names, list) else [names], eff_view)
                return {"ok": bool(res["put_away"]) or not res["not_done"], "status": "completed", "tool_name": tool_name, "result": res, "error": "; ".join(res["not_done"]) or None}
            if tool_name == "kv_evict_brick":
                res = self.evict_brick(str(args.get("brick_id") or ""), actor=eff_view.principal, exact_only=True)
                return {"ok": res.get("ok", False), "status": "completed", "tool_name": tool_name, "result": res}
            if tool_name == "kv_switch_lens":
                res = self.activate_lens(str(args.get("lens_id") or ""), actor=eff_view.principal)
                return {"ok": True, "status": "completed", "tool_name": tool_name, "result": {"lens_id": res["lens"]["id"]}}
            if tool_name == "kv_excise_range":
                meant = args.get("text")
                res = meant is None and self.cut_needs_text(
                    str(args.get("brick_id") or ""), int(args.get("start_char", 0)), int(args.get("end_char", 0)), eff_view.principal,
                    args.get("expected_revision"),
                ) or self.excise_brick_range(
                    str(args.get("brick_id") or ""),
                    int(args.get("start_char", 0)),
                    int(args.get("end_char", 0)),
                    actor=eff_view.principal,
                    expected_revision=int(args["expected_revision"]) if args.get("expected_revision") is not None else None,
                    seen_hash=_content_hash(str(meant)) if meant is not None else None,
                )
                return {"ok": res.get("ok", False), "status": "completed", "tool_name": tool_name, "result": res}
        except (AccessDeniedByGuardrail, FileNotFoundError) as e:
            if eff_view.principal == "agent":
                return {
                    "ok": False,
                    "status": "not_found",
                    "status_code": 404,
                    "tool_name": tool_name,
                    "error": "File not found",
                }
            return {
                "ok": False,
                "status": "not_found" if isinstance(e, FileNotFoundError) else "denied",
                "tool_name": tool_name,
                "error": str(e),
            }
        except (QueryPlanError, ValueError, KeyError) as e:
            return {"ok": False, "status": "invalid_request", "tool_name": tool_name, "error": str(e)}
        except Exception as e:
            return {"ok": False, "status": "error", "tool_name": tool_name, "error": str(e)}
        return {"ok": False, "status": "error", "tool_name": tool_name, "error": "Unhandled core tool"}

    # ------------------------------------------------------------------
    # Threads, Persistent Time-Machine, Projects/Pinned, Rewind/Fork & Transient Scouts
    # ------------------------------------------------------------------

    def _hydrate_persisted_threads(self) -> None:
        """Load persisted conversations & active thread from SQLite TimeMachine DB (preserving clean boot)."""
        loaded = self.time_machine.load_all_threads()
        if loaded:
            with self._lock:
                self.threads = loaded
                saved_active = self.time_machine.get_meta("active_thread_id")
                if saved_active and saved_active in self.threads:
                    self.active_thread_id = saved_active
                else:
                    self.active_thread_id = next(iter(self.threads.keys()))
                act_thr = self.threads.get(self.active_thread_id) or {}
                if act_thr.get("project_id") and self.graph.get_lens(act_thr["project_id"]):
                    self.active_lens_id = str(act_thr["project_id"])
                if isinstance(act_thr.get("w0_snapshot"), dict) and act_thr["w0_snapshot"]:
                    self.working_memory.restore_snapshot(act_thr["w0_snapshot"])
                for tid, thr in self.threads.items():
                    if choice := self.time_machine.get_meta(f"answer_with:{tid}"):
                        thr["answer_with"] = choice
        else:
            with self._lock:
                main_thr = self.threads.get(self.active_thread_id)
                if main_thr is not None:
                    main_thr.setdefault("project_id", self.active_lens_id)
                    main_thr.setdefault("lens_id", self.active_lens_id)
                    main_thr.setdefault("pinned", False)
                    main_thr.setdefault("mounted_brick_ids", [])
                    main_thr.setdefault("hot_brick_id", None)
                    main_thr.setdefault("updated_at", main_thr.get("created_at", round(time.time(), 3)))
                    self.time_machine.save_thread(main_thr)
                    self.time_machine.set_meta("active_thread_id", self.active_thread_id)

    def _capture_world_inputs_snapshot(
        self,
        *,
        w0_before: Optional[Mapping[str, Any]] = None,
        context_mode: Optional[str] = None,
    ) -> dict[str, Any]:
        """Freeze immutable per-turn world inputs (bricks + hashes + W0 + runtime params + tools SHA)."""
        w0_after = self.working_memory.snapshot()
        w0_b = dict(w0_before) if isinstance(w0_before, Mapping) else w0_after
        with self._lock:
            bricks_snap: list[dict[str, Any]] = []
            for b in self._order_bricks_by_laws(list(self.active_bricks)):
                if b.get("id") == "t0_repo_anchor" or (b.get("tier") == "T0" and b.get("auto_generated")):
                    continue
                txt = str(b.get("content") or "")
                bricks_snap.append({
                    "id": str(b["id"]),
                    "tier": str(b.get("tier") or "T1"),
                    "title": str(b.get("title") or b.get("file") or b["id"]),
                    "file": b.get("file") or b.get("source_file"),
                    "kind": str(b.get("kind") or "file"),
                    "tokens": int(b.get("tokens") or 0),
                    "content_hash": str(b.get("content_hash") or _content_hash(txt)),
                    "full_content_hash": str(b.get("full_content_hash") or b.get("content_hash") or _content_hash(txt)),
                    "sliced": bool(b.get("sliced")),
                    "slice_meta": copy.deepcopy(b.get("slice_meta")),
                    "residency": str(b.get("residency") or "TEXT_ONLY"),
                    "helios_brick_id": self._active_helios_ids.get(b["id"]),
                    "rev": int(b.get("rev") or 1),
                    "pinned": bool(b.get("pinned")),
                    "_archive_content": txt,
                })
            vault_snap = [
                {
                    "id": str(v.get("id") or vid),
                    "title": str(v.get("title") or vid),
                    "file": v.get("file") or v.get("source_file"),
                    "tokens": int(v.get("tokens") or 0),
                    "residency": str(v.get("residency") or "TEXT_ONLY"),
                }
                for vid, v in self.vault_bricks.items()
            ]
            bus_rev = self.bus_revision
            lens_id = self.active_lens_id
            ckpt_id = self.last_mount_info.get("checkpoint_id")
        reg = getattr(self, "tool_registry", None)
        tools_sha = reg.manifest_sha() if reg is not None else ""
        active_tools = [e["name"] for e in reg.all_tool_entries()][:64] if reg is not None else []
        return {
            "lens_id": lens_id,
            "project_id": lens_id,
            "bus_revision": bus_rev,
            "checkpoint_id": ckpt_id,
            "context_mode": context_mode or self.runtime_params.get("context_mode", DEFAULT_CONTEXT_MODE),
            "bricks": bricks_snap,
            "vault_bricks": vault_snap,
            "w0_before": w0_b,
            "w0_after": w0_after,
            "w0_diff": diff_w0_snapshots(w0_b, w0_after),
            "tools_manifest_sha": tools_sha,
            "active_tools": active_tools,
            "runtime_params": self.get_runtime_params(),
        }

    @staticmethod
    def _thread_brick_ref(b: Mapping[str, Any]) -> str:
        """What a conversation remembers about a brick: the file, or the exact part when only a part was mounted."""
        return str(b["id"] if b.get("kind") == "subdoc" else b.get("file") or b["id"])

    def _files_now(self, files: Sequence[tuple[str, str]], look: bool = True) -> list[str]:
        """Where files of a saved set or a conversation are now: "" for one that is not there. `files`: (id, path it had).
        The id is asked first. `look`: if one is missing, all files are listed anew and it is asked again."""
        def ask(eid: str, path: str) -> str:
            ent = self.graph.get_entity(eid) if eid else None
            if ent and ent.get("kind") == "file" and str(ent.get("uri")).startswith("file://"):
                path = str(ent["uri"])[len("file://") :]
            elif not (self.workspace_root / path).is_file():
                path = self.graph.path_now(path) or path
            return path if (self.workspace_root / path).is_file() else ""

        now = [ask(*f) for f in files]
        if look and not all(now):
            self.list_files(actor="human", include_hashes=False)  # follows files that were renamed outside
            now = [ask(*f) for f in files]
        if look:
            self._follow_replaced([eid for eid, _ in files])
            now = [ask(*f) for f in files]
        return now

    def _follow_replaced(self, ids: Sequence[str]) -> None:
        """A file was renamed outside and a new one stands under its old name: the old one is found by its number."""
        other: dict[str, tuple[int, ...]] = {}  # path that holds another entry than the file had -> the entry it had
        for eid in ids:
            ent = self.graph.get_entity(eid) if eid else None
            if ent and ent.get("kind") == "file" and ent.get("seen"):
                path = str(ent["uri"])[len("file://") :]
                with contextlib.suppress(OSError):
                    st = os.stat(self.workspace_root / path)
                    if [st.st_dev, st.st_ino] != ent["seen"]["entry"]:
                        other[path] = tuple(ent["seen"]["entry"])
        if not other:
            return
        there: dict[str, os.stat_result] = {}
        for row in self.list_files(actor="human", include_hashes=False):
            with contextlib.suppress(OSError):
                there[row["path"]] = os.stat(self.workspace_root / row["path"])
        numbers = {(st.st_dev, st.st_ino) for st in there.values()}
        taken = {p for p, entry in other.items() if entry in numbers}  # else an editor wrote the file anew
        if taken:
            self._follow_renamed({p: st for p, st in there.items() if p not in taken}, taken=taken)

    def _thread_kept(self, tid: str) -> dict[str, Any]:
        return json.loads(self.time_machine.get_meta(f"thread_files:{tid}") or "{}")

    def _thread_files(self, tid: str) -> tuple[dict[str, str], list[str]]:
        """Of a conversation: {path: id of the file}, and its files that were not there when it was last looked."""
        kept = self._thread_kept(tid)
        return dict(kept.get("ids") or {}), list(kept.get("gone") or [])

    def _keep_thread_files(self, tid: str, ids: Mapping[str, str], gone: Sequence[str], told: Optional[Sequence[str]] = None) -> None:
        """`told`: the missing files that the person has heard of; None leaves that as it is."""
        told = [r for r in (self._thread_kept(tid).get("told") or [] if told is None else told) if r in gone]
        keep = {"ids": ids, "gone": list(gone), **({"told": told} if told else {})} if ids or gone else None
        self.time_machine.set_meta(f"thread_files:{tid}", json.dumps(keep) if keep else None)

    def _file_ids(self, refs: Iterable[str], known: Mapping[str, str]) -> dict[str, str]:
        """`known`, and the id of every other ref that is the path of a file, or was one."""
        ids, unknown = dict(known), set(refs) - set(known)
        if unknown:
            with self.graph._lock:
                for e in self.graph.entities.values():
                    if e.kind == "file" and e.uri.startswith("file://"):
                        now = e.uri[len("file://") :]
                        for p in unknown.intersection((now, *e.also)):
                            if p == now or p not in ids:
                                ids[p] = e.id
        return ids

    def _persist_thread_context(self, thread_id: Optional[str]) -> None:
        tid = str(thread_id or "")
        if not tid:
            return
        with self._lock:
            thr = self.threads.get(tid)
            if not thr:
                return
            if tid == self.active_thread_id:
                mounted_ids = [
                    self._thread_brick_ref(b)
                    for b in self.active_bricks
                    if b.get("tier") not in ("T0", "W0") and b.get("id") != "t0_repo_anchor" and not b.get("auto_generated")
                    and not self._is_other_threads_brick(b, tid)
                ]
                hot_b = next((b for b in self.active_bricks if b.get("tier") == "T2"), None)
                # A file that is not there stays with the conversation; it is not in the list that a model may read.
                before = [str(r) for r in thr.get("mounted_brick_ids") or []]
                ids, gone = self._thread_files(tid)
                ids.update({str(b["file"]): str(b["id"]) for b in self.active_bricks if b.get("file") and b.get("kind") != "subdoc"})
                before = [r for r in before if r not in mounted_ids]  # most of the time none
                ids = self._file_ids(before, ids)
                gone += [r for r in before if r in ids and not self._files_now([(ids[r], r)], look=False)[0]]
                loaded = {str(b["id"]) for b in self.active_bricks}
                gone = [r for r in dict.fromkeys(gone) if r not in mounted_ids and ids.get(r) not in loaded]
                told = [r for r in self._thread_kept(tid).get("told") or [] if r in gone]
                back = self._files_now([(ids.get(r, ""), r) for r in told], look=False)  # one that is back is news when it goes again
                told = [r for r, there in zip(told, back) if not there]
                self._keep_thread_files(tid, {r: ids[r] for r in (*mounted_ids, *gone) if r in ids}, gone, told)
                thr["mounted_brick_ids"] = mounted_ids
                self._fronts.save_thread(tid, [b["id"] for b in self.active_bricks if not bf.is_private(b)])
                thr["hot_brick_id"] = self._thread_brick_ref(hot_b) if hot_b else None
                if not thr.get("project_id") and self.active_lens_id:
                    thr["project_id"] = self.active_lens_id
                    thr["lens_id"] = self.active_lens_id
                thr["w0_snapshot"] = self.working_memory.snapshot()
            thr["updated_at"] = round(time.time(), 3)
            snap = copy.deepcopy(thr)
        self.time_machine.save_thread(snap)
        self.deck.note()

    def _restore_bricks_for_context(
        self,
        *,
        project_id: Optional[str],
        mounted_targets: Sequence[str],
        hot_target: Optional[str],
        w0_snapshot: Optional[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Switch Project/Lens, mount the conversation's exact bricks, and restore W0."""
        t0 = time.perf_counter()
        if project_id and self.graph.get_lens(str(project_id)) and str(project_id) != self.active_lens_id:
            try:
                self.activate_lens(str(project_id), actor="human")
            except Exception:
                pass

        mounted_count = 0
        tid = self.active_thread_id
        refs = [r for r in dict.fromkeys(str(t or "").strip() for t in mounted_targets) if r]
        ids = self._file_ids(refs, self._thread_files(tid)[0])
        files = [r for r in refs if r in ids]
        now = dict(zip(files, self._files_now([(ids[r], r) for r in files])))
        self._keep_thread_files(tid, ids, [r for r in files if not now[r]])
        if refs:
            # Replace non-T0/non-W0 active bricks with this conversation's exact targets cleanly
            with self._lock:
                by = {str(b["id"]): b["fetched"] for b in (*self.vault_bricks.values(), *self.active_bricks) if b.get("fetched")}
                self.active_bricks = [
                    b for b in self.active_bricks
                    if b.get("tier") in ("T0", "W0") or b.get("id") == "t0_repo_anchor"
                ]
            with self.defer_kv_sync():  # one join at the end instead of one per brick
                for clean in refs:
                    if now.get(clean) == "":
                        continue
                    tier = "T2" if (hot_target and clean == str(hot_target)) else "T1"
                    try:
                        self.mount_file(now.get(clean, clean), tier=tier, actor="human", by=by.get(str(ids.get(clean, "")), ""))
                        mounted_count += 1
                    except Exception:
                        try:
                            self.mount_entity(clean, tier=tier)
                            mounted_count += 1
                        except Exception:
                            pass
        else:
            with self._lock:
                mounted_count = len([b for b in self.active_bricks if b.get("tier") not in ("T0", "W0")])

        if isinstance(w0_snapshot, Mapping) and w0_snapshot:
            self.working_memory.restore_snapshot(w0_snapshot)
        else:
            self.working_memory.reset()
        self._sync_w0_brick(drop_empty=True)

        sync_res = self._try_sync_kv_nonfatal()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        compose_ms = float(sync_res.get("compose_ms") or elapsed_ms) if isinstance(sync_res, dict) else elapsed_ms
        total_tokens = int(sync_res.get("total_tokens") or sum(int(b.get("tokens") or 0) for b in self.active_bricks)) if isinstance(sync_res, dict) else sum(int(b.get("tokens") or 0) for b in self.active_bricks)
        return {
            "mounted_count": mounted_count,
            "compose_ms": round(compose_ms, 2),
            "total_tokens": total_tokens,
        }

    def mount_ephemeral_t3(self, *, brick_id: str, title: str, content: str, ttl_turns: int = 3) -> dict[str, Any]:
        """Mount an on-demand ephemeral T3 brick (hydrated tool schemas, skills, or scout briefs)."""
        bid = str(brick_id or f"t3_{uuid.uuid4().hex[:8]}")
        txt = str(content or "")
        with self._lock:
            self.active_bricks = [b for b in self.active_bricks if b["id"] != bid]
            brick = {
                "id": bid,
                "entity_id": bid,
                "title": str(title or bid)[:80],
                "file": None,
                "tier": "T3",
                "kind": "tool_output",
                "residency": "TEXT_ONLY",
                "rev": 1,
                "pinned": False,
                "ttl_turns": max(1, int(ttl_turns)),
                "tokens": max(64, estimate_tokens(txt)),
                "content": txt,
                "content_hash": _content_hash(txt),
                "tags": ["ephemeral", "progressive_discovery"],
                "thread_id": getattr(self._chat_ctx, "thread_id", None),
            }
            self.active_bricks.append(brick)
            self.active_bricks = self._order_bricks_by_laws(self.active_bricks)
            self.bus_revision += 1
        self._try_sync_kv_nonfatal()
        self.emit("state_sync", {"reason": "t3_ephemeral_mounted", "brick_id": bid})
        return {"ok": True, "brick": {k: v for k, v in brick.items() if k != "content"}}

    def request_tool_approval_blocking(
        self,
        tool_name: str,
        arguments: Mapping[str, Any],
        *,
        timeout_s: float = DEFAULT_TURN_TIMEOUT_S,
    ) -> bool:
        """Route a Coding Agent or External MCP tool call cleanly through `#approval-chrome`."""
        if (run := self.agent_runs.current()) is not None and run.gate is not None:
            return run.gate(tool_name, arguments)  # a helper asks the agent that started it
        call_id = f"call_{uuid.uuid4().hex[:8]}"
        args_dict = dict(arguments or {})
        args_hash = canonical_args_sha256(args_dict)
        approval_id = f"apr_{uuid.uuid4().hex[:10]}"
        ev = threading.Event()
        record = {
            "id": approval_id,
            "call_id": call_id,
            "args_sha256": args_hash,
            "tool_name": str(tool_name),
            "arguments": args_dict,
            "status": "pending",
            "consumed": False,
            "created_at": round(time.time(), 3),
            "_event": ev,
        }
        if (run := self.agent_runs.current()) is not None and tool_name == agent_runs.COMMAND:
            if self.agent_runs.is_open(run):
                record["why"] = self.agent_runs.asks_anyway(str(args_dict.get("command") or ""))
                record["auto"] = run.auto  # nobody has said yes for this run; the setting did
            else:
                record["run_id"] = run.id  # this question can be answered with "Yes for this run"
        with self._lock:
            self.pending_approvals[approval_id] = record
        self.emit("approval_required", {
            "approval_id": approval_id,
            "call_id": call_id,
            "args_sha256": args_hash,
            "tool_name": str(tool_name),
            "arguments": args_dict,
        })
        self.emit("state_sync", {"reason": "approval_required", "approval_id": approval_id})
        stopping.wait(ev, max(1.0, float(timeout_s)))
        with self._lock:
            if stopping.stopped():
                record["status"] = "stopped"
            unanswered = record["status"] == "pending"
            if unanswered:  # the caller goes on without it, so a later click must not look as if it had done something
                record["status"] = "timed_out"
        if unanswered:
            self.emit("state_sync", {"reason": "approval_timed_out", "approval_id": approval_id})
        return record["status"] == "approved"

    def was_answered(self, tool_name: str, arguments: Mapping[str, Any]) -> bool:
        """Whether a person said yes or no the last time this call was asked about."""
        with self._lock:
            asked = [a for a in self.pending_approvals.values() if a.get("tool_name") == tool_name and a.get("arguments") == dict(arguments)]
        return not asked or asked[-1].get("status") != "timed_out"

    def _limits_of(self, thread_id: Optional[str]) -> dict[str, Any]:
        """What a conversation may not see, for one that is opened in its place."""
        thr = self.threads.get(str(thread_id or "")) or {}
        return {"horizon_rank": thr.get("horizon_rank"), "strip_summaries": bool(thr.get("strip_summaries"))}

    def create_thread(
        self,
        title: Optional[str] = None,
        horizon_rank: Optional[int] = None,
        strip_summaries: Optional[bool] = None,
        select: bool = True,
        project_id: Optional[str] = None,
        pinned: bool = False,
    ) -> dict[str, Any]:
        """Create a new persistent conversation thread bound to an optional Project (`lens_id`)."""
        hr: Optional[int] = None
        if horizon_rank is not None:
            hr = _coerce_int_rank(horizon_rank)
            if hr is None:
                raise ValueError(f"horizon_rank must be an integer (got {horizon_rank!r})")
        eff_strip = bool(strip_summaries) if strip_summaries is not None else (hr is not None)
        new_id = f"thr_{uuid.uuid4().hex[:8]}"
        clean_title = str(title or "").strip() or (f"Capped Session (<= {hr})" if hr is not None else "New Chat")
        eff_proj = str(project_id).strip() if project_id is not None else None
        if eff_proj == "":
            eff_proj = None
        now = round(time.time(), 3)
        # Persist outgoing active thread context before switching
        if select and self.active_thread_id in self.threads:
            self._persist_thread_context(self.active_thread_id)
        if eff_proj and self.graph.get_lens(eff_proj) and select:
            try:
                self.activate_lens(eff_proj, actor="human")
            except Exception:
                pass
        with self._lock:
            mounted_ids = [
                self._thread_brick_ref(b)
                for b in self.active_bricks
                if b.get("tier") not in ("T0", "W0") and b.get("id") != "t0_repo_anchor" and not b.get("auto_generated")
            ]
            hot_b = next((b for b in self.active_bricks if b.get("tier") == "T2"), None)
            thr = {
                "id": new_id,
                "title": clean_title[:120],
                "project_id": eff_proj,
                "lens_id": eff_proj,
                "parent_id": None,
                "fork_turn_index": None,
                "pinned": bool(pinned),
                "archived": False,
                "mounted_brick_ids": mounted_ids,
                "hot_brick_id": str(hot_b.get("file") or hot_b["id"]) if hot_b else None,
                "last_open_file": None,
                "base_checkpoint_id": self.last_mount_info.get("checkpoint_id"),
                "horizon_rank": hr,
                "horizon_immutable": hr is not None,
                "strip_summaries": eff_strip,
                "w0_snapshot": {},
                "harness_overrides": {},
                "turns": [],
                "created_at": now,
                "updated_at": now,
            }
            self.threads[new_id] = thr
            self._fronts.save_thread(new_id, [b["id"] for b in self.active_bricks if not bf.is_private(b)])
            if select:
                self.active_thread_id = new_id
                self.working_memory.reset()
                self._sync_w0_brick(drop_empty=True)
        self.time_machine.save_thread(thr)
        if select:
            self.time_machine.set_meta("active_thread_id", new_id)
        self.emit("state_sync", {"reason": "thread_created", "thread_id": new_id, "project_id": eff_proj})
        return copy.deepcopy(thr)

    def _apply_thread_harness_overrides(self, overrides: Optional[Mapping[str, Any]]) -> None:
        """Apply per-thread harness overrides (dpo_scale, loop_detector_profile) cleanly without clobbering baseline."""
        if not hasattr(self, "_baseline_harness_params"):
            with self._lock:
                self._baseline_harness_params = {
                    "dpo_scale": self.runtime_params.get("dpo_scale", DEFAULT_DPO_SCALE),
                    "loop_detector_profile": self.runtime_params.get("loop_detector_profile", "auto"),
                }
        ov = dict(overrides or {})
        target_dpo = ov.get("dpo_scale") if ov.get("dpo_scale") is not None else self._baseline_harness_params["dpo_scale"]
        target_prof = ov.get("loop_detector_profile") or self._baseline_harness_params["loop_detector_profile"]
        dpo_arg = float(target_dpo) if (target_dpo is not None and float(self.runtime_params.get("dpo_scale", DEFAULT_DPO_SCALE)) != float(target_dpo)) else None
        prof_arg = str(target_prof) if (target_prof and str(self.runtime_params.get("loop_detector_profile", "auto")) != str(target_prof)) else None
        if dpo_arg is not None or prof_arg is not None:
            try:
                self.set_runtime_params(dpo_scale=dpo_arg, loop_detector_profile=prof_arg)
            except Exception:
                pass

    def select_thread(self, thread_id: str, *, restore_context: bool = True) -> dict[str, Any]:
        """Select a conversation and automatically restore its Project/Lens, KV bricks, W0 board, and per-thread harness params."""
        tid = str(thread_id or "").strip()
        with self._lock:
            if tid not in self.threads:
                raise KeyError(f"Unknown thread: {tid}")
            prev_tid = self.active_thread_id
        if prev_tid and prev_tid != tid and prev_tid in self.threads:
            self._persist_thread_context(prev_tid)
        with self.deck.on_the_way():
            with self._lock:
                self.active_thread_id = tid
                thr = copy.deepcopy(self.threads[tid])
            self.time_machine.set_meta("active_thread_id", tid)
            ctx_res = {"mounted_count": 0, "compose_ms": 0.0, "total_tokens": 0}
            if restore_context:
                self._fronts.open_thread(tid)
                ctx_res = self._restore_bricks_for_context(
                    project_id=thr.get("project_id") or thr.get("lens_id"),
                    mounted_targets=[*(thr.get("mounted_brick_ids") or []), *self._thread_files(tid)[1]],
                    hot_target=thr.get("hot_brick_id"),
                    w0_snapshot=thr.get("w0_snapshot"),
                )
                self._apply_thread_harness_overrides(thr.get("harness_overrides"))
        self.emit("state_sync", {"reason": "thread_select", "thread_id": tid, **ctx_res})
        missing: list[str] = []  # for the person, so not in the event; each is named once
        if restore_context:
            ids, gone = self._thread_files(tid)
            missing = [r for r in gone if r not in (self._thread_kept(tid).get("told") or [])]
            self._keep_thread_files(tid, ids, gone, told=gone)
        return {"ok": True, "thread": thr, **ctx_res, "missing": missing}

    def select_as_one_step(self, thread_id: str) -> None:
        """`select_thread`, but the files that come and go with the conversation are no steps of their own."""
        mark = f"select {uuid.uuid4().hex}"
        with self.steps_of_an_agent(who=mark):
            self.select_thread(thread_id)
        with self._lock:
            self.undo_stack = [e for e in self.undo_stack if e.get("who") != mark]
            self.undo_kept.keep()

    def pin_thread(self, thread_id: str, pinned: bool = True) -> dict[str, Any]:
        tid = str(thread_id or "").strip()
        with self._lock:
            thr = self.threads.get(tid)
            if not thr:
                raise KeyError(f"Unknown thread: {tid}")
            thr["pinned"] = bool(pinned)
            thr["updated_at"] = round(time.time(), 3)
            updated = copy.deepcopy(thr)
        self.time_machine.save_thread(updated)
        self.emit("state_sync", {"reason": "thread_pinned", "thread_id": tid, "pinned": bool(pinned)})
        return {"ok": True, "thread": updated}

    def move_thread_to_project(self, thread_id: str, project_id: Optional[str]) -> dict[str, Any]:
        tid = str(thread_id or "").strip()
        pid = str(project_id).strip() if project_id else None
        if pid and not self.graph.get_lens(pid):
            raise KeyError(f"Unknown project/lens: {pid}")
        with self._lock:
            thr = self.threads.get(tid)
            if not thr:
                raise KeyError(f"Unknown thread: {tid}")
            thr["project_id"] = pid
            thr["lens_id"] = pid
            thr["updated_at"] = round(time.time(), 3)
            updated = copy.deepcopy(thr)
        self.time_machine.save_thread(updated)
        self.emit("state_sync", {"reason": "thread_moved", "thread_id": tid, "project_id": pid})
        return {"ok": True, "thread": updated}

    def answer_with(self, thread_id: str, choice: str) -> dict[str, Any]:
        """Which model answers in this conversation from now on: `provider:model` of a service, or empty for the local one."""
        with self._lock:
            if thread_id not in self.threads:
                raise KeyError(f"Unknown thread: {thread_id}")
            self.threads[thread_id].pop("answer_with", None)
            if choice:
                self.threads[thread_id]["answer_with"] = choice
        self.time_machine.set_meta(f"answer_with:{thread_id}", choice or None)
        self.emit("state_sync", {"reason": "answer_with", "thread_id": thread_id})
        return {"ok": True, "thread_id": thread_id, "answer_with": choice}

    def delete_thread(self, thread_id: str, aside: bool = False) -> dict[str, Any]:
        """`aside`: an agent does it. Then the conversation only leaves the list, and Undo brings it back."""
        tid = str(thread_id or "").strip()
        with self._lock:
            if tid not in self.threads:
                raise KeyError(f"Unknown thread: {tid}")
            gone = self.threads.pop(tid)
            self._fronts.forget_thread(tid)
            if not self.threads:
                fallback = self.create_thread(title="Main Workbench", select=True, project_id=self.active_lens_id)
                next_tid = fallback["id"]
            elif self.active_thread_id == tid:
                next_tid = next(iter(self.threads.keys()))
                self.active_thread_id = next_tid
            else:
                next_tid = self.active_thread_id
        self.record.forget_conversation(tid)
        if aside:
            self.time_machine.put_thread_aside(tid)
            self.time_machine.set_meta(f"put_aside:{tid}", json.dumps({"by": getattr(self._doing, "by", ""), "at": round(time.time())}))
            self._push_undo("thread_delete", f"Deleted the conversation \u201c{gone.get('title') or ''}\u201d", {"thread_id": tid, "thread": gone})
        else:
            self.time_machine.delete_thread(tid)
            self.time_machine.set_meta(f"answer_with:{tid}", None)
        self.time_machine.set_meta("active_thread_id", next_tid)
        self.emit("state_sync", {"reason": "thread_deleted", "deleted_id": tid, "active_thread_id": next_tid})
        return {"ok": True, "deleted_id": tid, "active_thread_id": next_tid}

    def conversations_aside(self) -> list[dict[str, Any]]:
        """Conversations that agents have deleted and the person has not: who did it, and when. They stay here also when Undo knows of them no more."""
        return [{**row, **json.loads(self.time_machine.get_meta(f"put_aside:{row['id']}") or "{}")} for row in self.time_machine.threads_aside()]

    def end_aside(self, thread_id: str, back: bool) -> None:
        """The person brings back a conversation that an agent has deleted, or deletes it for good. KeyError: it is not among them any more."""
        with self._lock:
            if thread_id not in {row["id"] for row in self.time_machine.threads_aside()}:
                raise KeyError(thread_id)
            step = next((e for e in reversed(self.undo_stack) if e["kind"] == "thread_delete" and not e["reverted"] and (e["revert"] or {}).get("thread_id") == thread_id), None)
            if back and step is None:
                self._bring_back_thread({"thread_id": thread_id})
            elif not back:
                self.undo_stack = [e for e in self.undo_stack if e is not step]  # it holds the answers too
                self.undo_kept.keep()
                self.time_machine.delete_thread(thread_id)
                for name in ("answer_with", "put_aside"):
                    self.time_machine.set_meta(f"{name}:{thread_id}", None)
        if back and step is not None:
            self.undo_event(step["id"])
        else:
            self.emit("state_sync", {"reason": "thread_back" if back else "thread_deleted", "thread_id": thread_id})

    def _bring_back_thread(self, step: Mapping[str, Any]) -> None:
        tid = str(step["thread_id"])
        self.time_machine.put_thread_aside(tid, False)
        self.time_machine.set_meta(f"put_aside:{tid}", None)
        there = step.get("thread") or self.time_machine.load_all_threads().get(tid)  # from the disk after a restart
        if there is None:
            raise NotImplementedError("thread_delete")
        if choice := self.time_machine.get_meta(f"answer_with:{tid}"):
            there["answer_with"] = choice
        with self._lock:
            self.threads[tid] = there

    def rewind_thread(
        self,
        thread_id: Optional[str],
        turn_index: int,
        *,
        restore_context: bool = True,
    ) -> dict[str, Any]:
        """Rewind a conversation back to `turn_index` (keeping turns[:turn_index]), restoring KV & W0 cleanly (lossless Undo!)."""
        tid = str(thread_id or self.active_thread_id)
        idx = max(0, int(turn_index))
        with self._lock:
            thr = self.threads.get(tid)
            if not thr:
                raise KeyError(f"Unknown thread: {tid}")
            prev_turns = copy.deepcopy(thr.get("turns") or [])
            if idx > len(prev_turns):
                idx = len(prev_turns)
            rewound_turn = prev_turns[idx] if idx < len(prev_turns) else None
            # When rewinding to Turn K>0, restore the world state as of the end of Turn K-1 (keeping turns[:K]).
            # When rewinding to Turn 0, restore the world state before Turn 0 ran!
            if idx > 0:
                target_frame_id = prev_turns[idx - 1]["id"]
                use_w0_before = False
            elif prev_turns:
                target_frame_id = prev_turns[0]["id"]
                use_w0_before = True
            else:
                target_frame_id = None
                use_w0_before = False
            prev_active_snap = copy.deepcopy(self.active_bricks)
            prev_vault_snap = copy.deepcopy(self.vault_bricks)
            prev_lens_snap = self.active_lens_id
            prev_w0_snap = self.working_memory.snapshot()
            thr_title = str(thr["title"])

        # CRITICAL: Read historical target TurnFrame & snapshot truncated SQLite rows BEFORE deleting them!
        target_frame = self.time_machine.get_turn_frame(target_frame_id) if target_frame_id else None
        tm_backup = self.time_machine.snapshot_thread_frames(tid, idx)

        with self._lock:
            thr = self.threads[tid]
            thr["turns"] = prev_turns[:idx]
            thr["updated_at"] = round(time.time(), 3)
            updated = copy.deepcopy(thr)

        self.time_machine.truncate_thread_frames(tid, idx)
        ctx_res = {"mounted_count": 0, "compose_ms": 0.0, "total_tokens": 0}
        if restore_context and target_frame:
            wi = target_frame.get("world_inputs") or {}
            b_targets = [str(b.get("file") or b["id"]) for b in (wi.get("bricks") or []) if b.get("file") or b.get("id")]
            hot_b = next((str(b.get("file") or b["id"]) for b in (wi.get("bricks") or []) if b.get("tier") == "T2"), None)
            ctx_res = self._restore_bricks_for_context(
                project_id=wi.get("project_id") or wi.get("lens_id"),
                mounted_targets=b_targets,
                hot_target=hot_b,
                w0_snapshot=wi.get("w0_before") if use_w0_before else wi.get("w0_after"),
            )
        # Push the atomic `thread_rewind` undo entry AFTER restoring bricks so internal mount_file calls never bury it!
        with self._lock:
            self._push_undo(
                "thread_rewind",
                f"Rewound '{thr_title}' to Turn {idx}",
                {
                    "thread_id": tid,
                    "previous_turns": prev_turns,
                    "active_bricks": prev_active_snap,
                    "vault_bricks": prev_vault_snap,
                    "active_lens_id": prev_lens_snap,
                    "w0_snapshot": prev_w0_snap,
                    "time_machine_backup": tm_backup,
                },
            )
        self._persist_thread_context(tid)
        self.time_machine.record_standalone_span(
            thread_id=tid,
            track="user",
            kind="rewind",
            label=f"↶ Rewound to Turn {idx}",
            duration_ms=35.0,
            status="warn",
            attributes={"turn_index": idx, "removed_turns": len(prev_turns) - idx, "restored_from_frame": bool(target_frame)},
        )
        self.emit("state_sync", {"reason": "thread_rewound", "thread_id": tid, "turn_index": idx})
        return {
            "ok": True,
            "thread": updated,
            "turn_index": idx,
            "restored_prompt": str(rewound_turn.get("user") or "") if rewound_turn else "",
            "restored_from_frame": bool(target_frame),
            **ctx_res,
        }

    def update_thread_horizon(
        self,
        thread_id: str,
        new_horizon_rank: Optional[int],
    ) -> dict[str, Any]:
        """Reject any attempt to raise, lower, or clear a thread's immutable `horizon_rank`."""
        with self._lock:
            thr = self.threads.get(str(thread_id or ""))
            if not thr:
                raise KeyError(f"Unknown thread: {thread_id}")
            if thr.get("horizon_rank") is not None or thr.get("horizon_immutable"):
                raise ValueError(
                    f"Thread '{thread_id}' horizon_rank ({thr.get('horizon_rank')}) is immutable once created"
                )
            if new_horizon_rank is None:
                return copy.deepcopy(thr)
            hr = _coerce_int_rank(new_horizon_rank)
            if hr is None:
                raise ValueError(f"horizon_rank must be an integer (got {new_horizon_rank!r})")
            # If the thread already has turns, refuse mutating its horizon mid-session as well
            if thr.get("turns"):
                raise ValueError("Cannot mutate horizon_rank on an active thread with existing turns")
            thr["horizon_rank"] = hr
            thr["horizon_immutable"] = True
            thr["strip_summaries"] = True
            updated = copy.deepcopy(thr)
        self.time_machine.save_thread(updated)
        self.emit("state_sync", {"reason": "thread_horizon_locked", "thread_id": updated["id"]})
        return updated

    def fork_thread(
        self,
        thread_id: Optional[str] = None,
        title: Optional[str] = None,
        *,
        turn_index: Optional[int] = None,
        turn_count: Optional[int] = None,
        harness_overrides: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        """Fork a shared-VRAM branch retaining `turn_count` (alias `turn_index`) completed turns (restoring Turn K bricks & W0!) with per-thread Harness Replay overrides."""
        if turn_count is not None and turn_index is not None and int(turn_count) != int(turn_index):
            raise ValueError(f"Conflicting turn_count ({turn_count}) and turn_index ({turn_index})")
        req_turn_count = turn_count if turn_count is not None else turn_index
        if req_turn_count is not None and int(req_turn_count) < 0:
            raise ValueError(f"turn_count must be >= 0, got {req_turn_count}")
        parent_id = thread_id or self.active_thread_id
        if parent_id in self.threads:
            self._persist_thread_context(parent_id)
        with self._lock:
            parent = self.threads.get(parent_id)
            if not parent:
                raise KeyError(f"Unknown thread: {parent_id}")
            parent_turns = list(parent.get("turns") or [])
            eff_idx = len(parent_turns) if req_turn_count is None else max(0, min(len(parent_turns), int(req_turn_count)))
            parent_title = str(parent["title"])
            parent_snap = copy.deepcopy(parent)

        # Hydrate child's starting KV bricks & W0 from the HISTORICAL TurnFrame at `eff_idx` (NOT live Turn N!)
        # Keeping `turns[:eff_idx]`: when eff_idx > 0, hydrate from the end of Turn `eff_idx - 1`; when eff_idx == 0, before Turn 0.
        hist_bricks = list(parent_snap.get("mounted_brick_ids") or [])
        hist_hot = parent_snap.get("hot_brick_id")
        hist_w0 = copy.deepcopy(parent_snap.get("w0_snapshot") or {})
        replay_prompt = str(parent_turns[eff_idx].get("user") or "") if eff_idx < len(parent_turns) else ""
        hist_frame: Optional[dict[str, Any]] = None
        use_w0_before = False
        if eff_idx > 0:
            hist_frame = self.time_machine.get_turn_frame(str(parent_turns[eff_idx - 1]["id"]))
            use_w0_before = False
        elif parent_turns:
            hist_frame = self.time_machine.get_turn_frame(str(parent_turns[0]["id"]))
            use_w0_before = True
        if hist_frame:
            wi = hist_frame.get("world_inputs") or {}
            fb_targets = [str(b.get("file") or b["id"]) for b in (wi.get("bricks") or []) if b.get("file") or b.get("id")]
            hist_bricks = fb_targets
            hist_hot = next((str(b.get("file") or b["id"]) for b in (wi.get("bricks") or []) if b.get("tier") == "T2"), None)
            w0_src = wi.get("w0_before") if use_w0_before else wi.get("w0_after")
            if isinstance(w0_src, dict):
                hist_w0 = copy.deepcopy(w0_src)

        # Record baseline runtime params before applying child's isolated per-thread overrides
        if not hasattr(self, "_baseline_harness_params"):
            with self._lock:
                self._baseline_harness_params = {
                    "dpo_scale": self.runtime_params.get("dpo_scale", DEFAULT_DPO_SCALE),
                    "loop_detector_profile": self.runtime_params.get("loop_detector_profile", "auto"),
                }

        new_id = f"thr_{uuid.uuid4().hex[:8]}"
        now = round(time.time(), 3)
        overrides = copy.deepcopy(dict(harness_overrides or {}))
        child = {
            "id": new_id,
            "title": title or (f"Fork of {parent_title} @T{eff_idx}" if req_turn_count is not None else f"Fork of {parent_title}"),
            "project_id": parent_snap.get("project_id") or parent_snap.get("lens_id"),
            "lens_id": parent_snap.get("project_id") or parent_snap.get("lens_id"),
            "parent_id": parent_id,
            "fork_turn_index": eff_idx,
            "pinned": False,
            "archived": False,
            "mounted_brick_ids": list(hist_bricks),
            "hot_brick_id": hist_hot,
            "last_open_file": parent_snap.get("last_open_file"),
            "base_checkpoint_id": self.last_mount_info.get("checkpoint_id"),
            "horizon_rank": parent_snap.get("horizon_rank"),
            "horizon_immutable": bool(parent_snap.get("horizon_immutable", parent_snap.get("horizon_rank") is not None)),
            "strip_summaries": bool(parent_snap.get("strip_summaries", False)),
            "w0_snapshot": copy.deepcopy(hist_w0),
            "harness_overrides": overrides,
            "turns": copy.deepcopy(parent_turns[:eff_idx]),
            "created_at": now,
            "updated_at": now,
        }
        with self._lock:
            self.threads[new_id] = child
            self.active_thread_id = new_id
        self._fronts.copy_thread(parent_id, new_id)
        self._fronts.open_thread(new_id)

        # Apply brick & W0 deltas on top of historical Turn K state!
        drop_set = {str(x) for x in (overrides.get("drop_bricks") or [])}
        if drop_set:
            child["mounted_brick_ids"] = [b for b in child["mounted_brick_ids"] if b not in drop_set]
        for extra in overrides.get("extra_bricks") or []:
            ex = str(extra or "").strip()
            if ex and ex not in child["mounted_brick_ids"]:
                child["mounted_brick_ids"].append(ex)

        # Always restore child's historical Turn K context (even if overrides is empty!)
        self._restore_bricks_for_context(
            project_id=child.get("project_id"),
            mounted_targets=child["mounted_brick_ids"],
            hot_target=child.get("hot_brick_id"),
            w0_snapshot=child.get("w0_snapshot"),
        )
        if overrides.get("w0_note"):
            self.working_memory.apply_ops([
                {"op": "add", "section": "verified_facts", "text": f"[Harness Override] {overrides['w0_note']}"}
            ], ())
            child["w0_snapshot"] = self.working_memory.snapshot()
        self._apply_thread_harness_overrides(overrides)

        self.time_machine.save_thread(child)
        if choice := parent_snap.get("answer_with"):
            self.answer_with(new_id, choice)
        self.time_machine.set_meta("active_thread_id", new_id)
        self.time_machine.copy_frames_for_fork(parent_id, new_id, eff_idx)
        self.time_machine.record_standalone_span(
            thread_id=new_id,
            track="user",
            kind="fork",
            label=f"⑂ Forked from {parent_title[:28]} @T{eff_idx}" + (" (Harness Override)" if overrides else ""),
            duration_ms=40.0,
            attributes={"parent_id": parent_id, "fork_turn_index": eff_idx, "harness_overrides": overrides, "hydrated_from_frame": bool(hist_frame)},
        )
        self.emit("state_sync", {"reason": "thread_fork", "thread_id": new_id})
        out = copy.deepcopy(child)
        out["replay_prompt"] = replay_prompt
        return out

    def rename_thread(self, thread_id: str, title: str) -> dict[str, Any]:
        clean_title = str(title or "").strip()
        if not clean_title:
            raise ValueError("Thread title must be non-empty")
        with self._lock:
            thr = self.threads.get(str(thread_id or ""))
            if not thr:
                raise KeyError(f"Unknown thread: {thread_id}")
            thr["title"] = clean_title[:120]
            thr["updated_at"] = round(time.time(), 3)
            updated = copy.deepcopy(thr)
        self.time_machine.save_thread(updated)
        self.emit("state_sync", {"reason": "thread_renamed", "thread_id": updated["id"], "title": updated["title"]})
        return {"ok": True, "thread": updated}

    def inspect_turn_frame(self, frame_id: str, *, actor: str = "human") -> Optional[dict[str, Any]]:
        """Inspect a historical TurnFrame with live disk/KV-bus/W0 drift diffs."""
        def _safe_reader(rel_path: str) -> Optional[str]:
            try:
                if actor == "agent":
                    return self.text_for_model(rel_path, actor=actor)[0]
                txt, _, _, _ = self.guardrails.safe_read_text(rel_path, actor=actor, max_bytes=None)
                return txt
            except Exception:
                return None

        with self._lock:
            cur_bricks = copy.deepcopy(self.active_bricks)
        return self.time_machine.inspect_turn_frame_with_drift(
            frame_id,
            current_active_bricks=cur_bricks,
            current_w0_snapshot=self.working_memory.snapshot(),
            safe_read_file=_safe_reader,
        )

    def _get_cached_arena_pages(self) -> tuple[Optional[int], Optional[int]]:
        """Fast cached lookup of live engine `(free_pages, total_pages)` via `/metrics` or `/v1/kv/bricks`."""
        gm = self._get_engine_metrics()
        raw_total = gm.get("flare_total_kv_pages")
        raw_free = gm.get("flare_free_kv_pages")
        if raw_total is not None and raw_free is not None and int(raw_total) > 0:
            return int(raw_free), int(raw_total)
        if not (getattr(self.adapter, "supports_kv_bricks", False) or hasattr(self.adapter, "list_engine_bricks")):
            return None, None
        now = time.monotonic()
        with self._metrics_cache_lock:
            if (now - self._arena_cache_ts) < 4.0 and self._arena_cache:
                c = self._arena_cache
                return c.get("free_pages"), c.get("total_pages")
        free_p: Optional[int] = None
        total_p: Optional[int] = None
        if hasattr(self.adapter, "list_engine_bricks"):
            try:
                probe = self.adapter.list_engine_bricks()  # type: ignore[attr-defined]
                arena = (probe.get("data") or {}).get("arena") if isinstance(probe, Mapping) and probe.get("supported") else None
                if isinstance(arena, Mapping) and arena.get("total_pages") is not None and arena.get("free_pages") is not None:
                    free_p = int(arena["free_pages"])
                    total_p = int(arena["total_pages"])
            except Exception:
                pass
        with self._metrics_cache_lock:
            self._arena_cache = {"free_pages": free_p, "total_pages": total_p}
            self._arena_cache_ts = now
        return free_p, total_p

    def get_timeline_counters(self) -> dict[str, Any]:
        """Lightweight O(N_bricks) live counter strip metrics (VRAM pages, RAM_WARM MiB, Aux Tok%, Ring 1 epoch)."""
        with self._lock:
            total_tok = sum(int(b.get("tokens") or 0) for b in self.active_bricks)
            aux_tok = sum(int(b.get("tokens") or 0) for b in self.active_bricks if b.get("tier") in ("T3", "W0"))
            used_pages = sum(int(pm.get("pages") or 0) for pm in self.brick_page_map.values() if isinstance(pm, Mapping))
            if used_pages == 0:
                used_pages = sum(max(1, (int(b.get("tokens") or 0) + 63) // 64) for b in self.active_bricks if int(b.get("tokens") or 0) > 0)
            ram_warm_bytes = sum(
                int(v.get("ram_bytes") or (max(1, (int(v.get("tokens") or 64) + 63) // 64) * KV_BYTES_PER_PAGE))
                for v in self.vault_bricks.values()
                if str(v.get("residency") or "") == "RAM_WARM"
            )
            bus_rev = int(self.bus_revision)
        live_free, live_total = self._get_cached_arena_pages()
        if live_total is not None and live_total > 0 and live_free is not None:
            budget_pages = int(live_total)
            free_pages = max(0, int(live_free))
            eff_used_pages = max(0, budget_pages - free_pages)
            vram_source = "measured"
        else:
            budget_pages = max(used_pages, int(self.last_mount_info.get("kv_capacity_pages") or 3072))
            free_pages = max(0, budget_pages - used_pages)
            eff_used_pages = used_pages
            vram_source = "estimate"
        aux_pct = round((aux_tok / float(total_tok)) * 100.0, 1) if total_tok > 0 else 0.0
        return {
            "vram_free_pages": free_pages,
            "vram_total_pages": budget_pages,
            "vram_used_pages": eff_used_pages,
            "vram_bus_pages": used_pages,
            "vram_source": vram_source,
            "ram_warm_mib": round(ram_warm_bytes / (1024.0 * 1024.0), 1),
            "aux_tok_pct": aux_pct,
            "bus_revision": bus_rev,
            "ring1_epoch": bus_rev,
        }

    def compute_lens_patch_recommendation(
        self,
        spans: Sequence[Mapping[str, Any]],
        *,
        actor: str = "human",
    ) -> dict[str, Any]:
        """Deterministic 1-Click Lens Patch recommendation from real scout hits & mounted brick usage."""
        with self._lock:
            mounted_by_file: dict[str, dict[str, Any]] = {}
            for b in self.active_bricks:
                fp = without_dot_slash(str(b.get("file") or "").strip())
                if fp:
                    mounted_by_file[fp] = {
                        "id": str(b.get("id") or ""),
                        "file": fp,
                        "tier": str(b.get("tier") or "T1"),
                        "pinned": bool(b.get("pinned")),
                        "tokens": int(b.get("tokens") or 0),
                    }
            vault_iter = self.vault_bricks.values() if isinstance(self.vault_bricks, Mapping) else self.vault_bricks
            vault_files: set[str] = {
                without_dot_slash(str(b.get("file") or "").strip())
                for b in vault_iter
                if isinstance(b, Mapping) and str(b.get("file") or "").strip()
            }
        # Promote unmounted files discovered by hit/warn scouts or cross-agent tool reads
        promote_counts: dict[str, dict[str, Any]] = {}
        referenced_files: set[str] = set()
        _non_promote_tool_prefixes = ("kv_offload", "kv_evict", "kv.apply_ids", "kv.offload")
        for sp in spans:
            if not isinstance(sp, Mapping):
                continue
            track = str(sp.get("track") or "")
            sig = str(sp.get("signal_level") or "")
            sp_label = str(sp.get("label") or sp.get("kind") or "").strip().lower()
            tfiles = [without_dot_slash(str(p).strip()) for p in (sp.get("touched_files") or []) if str(p).strip()]
            attrs = sp.get("attributes") if isinstance(sp.get("attributes"), Mapping) else {}
            if track in ("tools", "think", "output", "kv_bus"):
                for fp in tfiles:
                    if track != "kv_bus":
                        referenced_files.add(fp)
            if sp.get("lane_kind") == "transient" and sig in ("hit", "warn", "error"):
                cand_files = tfiles or [without_dot_slash(str(p).strip()) for p in (attrs.get("scout_files") or []) if str(p).strip()]
                for fp in cand_files:
                    if fp in mounted_by_file:
                        referenced_files.add(fp)
                        continue
                    # Only recommend promoting files that actually exist and pass guardrails in workspace
                    mode, _, resolved, _ = self.guardrails.evaluate_path_mode(fp)
                    if resolved is None or mode == "deny" or not resolved.is_file():
                        continue
                    rec = promote_counts.setdefault(fp, {"file": fp, "hits": 0, "reason": "blind-spot scout hit"})
                    rec["hits"] += 1
            elif track == "tools":
                # Never fight explicit kv_offload/kv_evict actions or files intentionally parked in RAM_WARM vault!
                if any(sp_label.startswith(pref) for pref in _non_promote_tool_prefixes):
                    continue
                for fp in tfiles:
                    if fp not in mounted_by_file and fp not in vault_files:
                        mode, _, resolved, _ = self.guardrails.evaluate_path_mode(fp)
                        if resolved is not None and mode != "deny" and resolved.is_file():
                            rec = promote_counts.setdefault(fp, {"file": fp, "hits": 0, "reason": "faulted in tool read/edit"})
                            rec["hits"] += 1

        promote = sorted(promote_counts.values(), key=lambda x: (-int(x["hits"]), x["file"]))[:4]

        # Suggest demoting unpinned non-T0 mounted bricks that were never referenced across >= 2 completed turns
        # (never suggest demoting freshly created/mutated workspace files!)
        completed_outputs = sum(1 for sp in spans if str(sp.get("track") or "") == "output")
        demote: list[dict[str, Any]] = []
        if completed_outputs >= 2 and referenced_files:
            with self._lock:
                recently_mutated = set(self._file_revisions.keys())
            for fp, info in sorted(mounted_by_file.items()):
                if info["tier"] == "T0" or info["pinned"] or fp in recently_mutated:
                    continue
                if fp not in referenced_files:
                    demote.append({
                        "id": info["id"],
                        "file": fp,
                        "tier": info["tier"],
                        "tokens": info["tokens"],
                        "reason": "unreferenced across active spans",
                    })
        demote = demote[:4]
        return {
            "has_patch": bool(promote or demote),
            "promote": promote,
            "demote": demote,
        }

    def get_thread_timeline(self, thread_id: Optional[str] = None) -> dict[str, Any]:
        tid = str(thread_id or self.active_thread_id)
        tl = self.time_machine.get_timeline(tid)
        tl["counters"] = self.get_timeline_counters()
        now_ts = time.time()
        with self._lock:
            stale_keys = [
                k for k, v in self._live_timeline_spans.items()
                if (now_ts - float(v.get("started_at_ts") or now_ts)) > 900.0
            ]
            for k in stale_keys:
                self._live_timeline_spans.pop(k, None)
            live_for_thread = [
                {
                    **dict(v),
                    "elapsed_ms": round(max(50.0, (now_ts - float(v.get("started_at_ts") or now_ts)) * 1000.0), 1),
                }
                for v in self._live_timeline_spans.values()
                if str(v.get("thread_id") or "") == tid
            ]
        tl["live_spans"] = live_for_thread
        tl["lens_patch"] = self.compute_lens_patch_recommendation(tl.get("spans") or [])
        return tl

    @staticmethod
    def _most_to_send(adapter: Any, health: Mapping[str, Any]) -> int:
        """Tokens of a request that leave room for the answer. 0 if the server does not say how much its model takes."""
        ask = getattr(adapter, "_resolve_max_model_len", None)
        window = int(health.get("max_model_len") or (ask() if callable(ask) else 0) or 0)
        return max(window - MIN_THINKING_MAX_TOKENS - 2_048, window // 4) if window else 0

    def _fit_for_helper(self, docs: Sequence[dict[str, Any]], health: Mapping[str, Any], least: int) -> None:
        """Cut the files for a helper so that they fit its model beside the answer. A short file leaves its room to the others.

        `least`: characters of each file if the server does not say how much its model takes.
        """
        most = self._most_to_send(self.adapter, health)
        room = int(3.5 * most) if most else least * len(docs)
        for left, d in zip(range(len(docs), 0, -1), sorted(docs, key=lambda d: len(d["content"]))):
            d["content"] = cut_at_line(d["content"], room // left, of="this file")
            room -= len(d["content"])

    def run_blindspot_scout(
        self,
        *,
        task: str = "",
        scout_paths: Sequence[str] = (),
        query: str = "",
        thread_id: Optional[str] = None,
        actor: str = "human",
        view: Optional[CallerView] = None,
    ) -> dict[str, Any]:
        """Transient KV-Remix Blind-Spot Scout over unmounted files — logs onto DAW/OTel `scouts` track.

        Answers: 'Is there anything in these unmounted files that my main agent (which only sees
        its currently mounted bricks) would want to know to avoid bugs or inform this task?'
        A model reads the files, so it gets what a model of this conversation may see, also when a person pressed the button.
        """
        t0 = time.perf_counter()
        # A name that never was a conversation is the caller's own. One that was deleted is refused.
        tid = str(thread_id if thread_id in self.threads or self._is_gone(thread_id) else self.active_thread_id)
        eff_view = self.model_view(tid, view)
        with self._lock:
            thr = self.threads.get(tid) or {}
            visible_files = sorted({
                str(b.get("file"))
                for b in self.active_bricks
                if b.get("file") and self.model_may_see(str(b["file"]), eff_view)
            })
            last_user = str((thr.get("turns") or [{}])[-1].get("user") or "") if thr.get("turns") else ""
        eff_task = str(task or "").strip() or last_user or "Analyze workspace contracts and edge cases."
        eff_query = str(query or "").strip() or eff_task

        # Select candidate unmounted files (explicit `scout_paths`, else mem.search + workspace keyword fallback excluding already-visible files!)
        candidates: list[str] = []
        for p in scout_paths or ():
            clean = without_dot_slash(str(p or "").strip())
            if clean and clean not in visible_files and clean not in candidates:
                candidates.append(clean)
        named, not_read = set(candidates), []
        if not candidates:
            try:
                sr = self.mem_search_query(eff_query, top_k=10, view=eff_view)
                for h in sr.get("hits") or []:
                    hp = without_dot_slash(str(h.get("path") or "").strip())
                    if hp and hp not in visible_files and hp not in candidates:
                        candidates.append(hp)
                    if len(candidates) >= 4:
                        break
            except Exception:
                pass
        if not candidates:
            # Deterministic workspace fallback when FTS/GraphRAG has no direct hit (e.g. fresh workspace or broad query)
            try:
                q_terms = {
                    tok.lower()
                    for tok in re.findall(r"[A-Za-z0-9_]{3,}", f"{eff_query} {eff_task}")
                    if tok.lower() not in {"the", "and", "for", "with", "that", "this", "from", "into", "what", "are", "any", "check", "hidden"}
                }
                scored_ws: list[tuple[int, int, str]] = []
                code_exts = {".py", ".rs", ".ts", ".tsx", ".js", ".mjs", ".go", ".c", ".cpp", ".h", ".java", ".sql"}
                for entry in self.list_files(actor="agent", limit=160, max_file_bytes=120_000, view=eff_view):
                    rel = without_dot_slash(str(entry.get("path") or "").strip())
                    if not rel or rel in visible_files or rel in candidates:
                        continue
                    rel_low = rel.lower()
                    score = sum(3 for term in q_terms if term in rel_low)
                    if Path(rel).suffix.lower() in code_exts:
                        score += 2
                    if not rel_low.startswith(("test", "tests/")):
                        score += 1
                    # Quick head scan for identifier overlap when query terms exist
                    if q_terms and score < 5:
                        try:
                            head_txt, _ = self.read_for_model(rel, eff_view, max_bytes=4096)
                            head_low = head_txt.lower()
                            score += sum(2 for term in q_terms if term in head_low)
                        except Exception:
                            pass
                    scored_ws.append((score, -int(entry.get("size") or 0), rel))
                scored_ws.sort(key=lambda x: (-x[0], x[1], x[2]))
                for _, _, rel in scored_ws[:4]:
                    candidates.append(rel)
            except Exception:
                pass

        # Read allowed scout files safely through Layer-1 guardrails
        since = self.texts_so_far()
        scout_docs: list[dict[str, Any]] = []
        for rel in candidates:
            try:
                txt, rel_posix = self.read_for_model(rel, eff_view)
                scout_docs.append({
                    "path": rel_posix,
                    "tokens": max(32, estimate_tokens(txt)),
                    "content": txt,
                })
            except Exception:
                if rel in named:
                    not_read.append(rel)
        not_read_note = _not_read(not_read)

        if not scout_docs:
            dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            span = self.time_machine.record_standalone_span(
                thread_id=tid,
                track="scouts",
                kind="blindspot_scout",
                label="Scout (0 unmounted candidates): NONE",
                duration_ms=dur_ms,
                status="ok",
                lane_kind="transient",
                signal_level="none",
                target_agent_id=None,
                attributes={"task": eff_task[:240], "visible_files": visible_files, "scout_files": [], "finding": "No unmounted candidate files found."},
            )
            self.emit("timeline_span_end", {"thread_id": tid, "span": span})
            return {"ok": True, "tool": "kv.scout_blindspots", "scout_files": [], "finding": "No unmounted candidate files found." + not_read_note, "not_read": not_read, "span": span, "raw_text": "No unmounted candidate files found." + not_read_note, "summary": "0 unmounted candidates", "mutated_paths": []}

        # Run transient inference if backend is live (respecting hard >= 65536 ceiling!), else deterministic AST/symbol digest
        health = self.adapter.health()
        self._fit_for_helper(scout_docs, health, 12_000)
        finding_text = ""
        think_text = ""
        mode_used = "structural_fallback"
        scout_tokens = sum(d["tokens"] for d in scout_docs)
        scout_start_ms = self.time_machine.current_rel_ms(tid)
        live_sc_id = f"live_sc_{uuid.uuid4().hex[:6]}"
        self.emit("timeline_span_start", {
            "thread_id": tid,
            "span_id": live_sc_id,
            "agent_id": f"scout_{live_sc_id[-4:]}",
            "lane_kind": "transient",
            "track": "scouts",
            "label": f"🔭 Scouting {len(scout_docs)} unmounted file(s)…",
            "start_ms": scout_start_ms,
        })
        if health.get("live"):
            model_id = str(health.get("model_id") or "default")
            # Attempt real KV-brick composition when Helios/native KV bricks are live; evict temp bricks cleanly in finally!
            scout_ckpt: Optional[str] = None
            extracted_ids: list[str] = []
            supports_kv = bool(getattr(self.adapter, "supports_kv_bricks", False)) and hasattr(self.adapter, "extract_brick") and hasattr(self.adapter, "mount_bus")
            try:
                if supports_kv:
                    try:
                        scout_primer = self._stable_calibration_primer(view=eff_view)
                        scout_bodies = [
                            self._whole_pages(f"### UNMOUNTED FILE: {shown_name(d['path'])}\n{d['content']}\n") for d in scout_docs
                        ]
                        for d, s_body, s_front in zip(scout_docs, scout_bodies, bf.fronts_for_texts(self._whole_pages(scout_primer, STUDIO_SYS_PROMPT), scout_bodies)):
                            sbid = f"scout_{_content_hash(d['path'] + d['content'])[:12]}"
                            ex = self.adapter.extract_brick(
                                brick_id=sbid,
                                body_text=s_body,
                                system_prompt=STUDIO_SYS_PROMPT,
                                primer_text=s_front,
                                model_id=model_id,
                            )
                            if isinstance(ex, Mapping) and ex.get("helios_brick_id"):
                                extracted_ids.append(str(ex["helios_brick_id"]))
                        if extracted_ids:
                            mb = self.adapter.mount_bus(extracted_ids, compose_mode=self._join_apart(extracted_ids), gamma=0.65)
                            if isinstance(mb, Mapping) and mb.get("checkpoint_id"):
                                scout_ckpt = str(mb["checkpoint_id"])
                    except Exception:
                        scout_ckpt = None
                mode_used = "live_kv_remix_scout" if scout_ckpt else "live_text_prefill_scout"
                file_bundle = "\n\n".join(f"### UNMOUNTED FILE: {shown_name(d['path'])}\n```\n{d['content']}\n```" for d in scout_docs)
                scout_sys = (
                    "You are a transient read-only Blind-Spot Scout in KVDeck Studio. "
                    "Inspect ONLY the provided unmounted files and report concise, high-signal contracts, "
                    "edge cases, or hidden callers that an agent WITHOUT these files needs to know. "
                    "If nothing is relevant, output NONE."
                )
                scout_user_body = (
                    (f"{scout_sys}\n\n" if scout_ckpt else "")
                    + f"Main agent task: {eff_task}\n"
                    + f"Files ALREADY visible to main agent: {', '.join(map(shown_name, visible_files)) or '(none)'}\n"
                    + f"Files ONLY visible to you (scout target): {', '.join(shown_name(d['path']) for d in scout_docs)}\n\n"
                    + ("" if scout_ckpt else f"{file_bundle}\n\n")
                    + "Return bullet points of exact invariants/signatures/callers the main agent should know, citing file paths."
                )
                scout_messages = [
                    {"role": "system", "content": scout_sys},
                    {"role": "user", "content": scout_user_body},
                ]
                c_parts: list[str] = []
                t_parts: list[str] = []
                try:
                    sc_kwargs: dict[str, Any] = {
                        "model_id": model_id,
                        "messages": scout_messages,
                        "max_tokens": enforce_thinking_max_tokens(MIN_THINKING_MAX_TOKENS),
                    }
                    if scout_ckpt:
                        sc_kwargs["checkpoint_id"] = scout_ckpt
                        sc_kwargs["tail_only"] = True
                    for ev in self.send_to_model(self.adapter, eff_view, [d["path"] for d in scout_docs], since=since, **sc_kwargs):
                        if ev.get("type") == "content":
                            c_parts.append(str(ev.get("delta") or ""))
                        elif ev.get("type") in ("think", "reasoning"):
                            t_parts.append(str(ev.get("delta") or ""))
                    finding_text = "".join(c_parts).strip()
                    think_text = "".join(t_parts).strip()
                except Exception as exc:
                    mode_used = f"fallback_after_error ({exc})"
            finally:
                for ebid in extracted_ids:
                    try:
                        self.adapter.evict_brick(ebid, exact=True)
                    except Exception:
                        try:
                            self.adapter.evict_brick(ebid)
                        except Exception:
                            pass

        scout_docs = [d for d in scout_docs if self.model_may_see(d["path"], eff_view)]
        if not finding_text:
            # Deterministic zero-GPU structural digest so scouts work even offline or in CPU tests
            bullets = []
            for d in scout_docs:
                defs = [ln.strip() for ln in d["content"].splitlines() if ln.strip().startswith(("def ", "class ", "async def ", "export ", "function "))][:6]
                bullets.append(f"- `{shown_name(d['path'])}` (~{d['tokens']}t): " + ("; ".join(defs) if defs else "non-code context file"))
            finding_text = (
                f"Offline structural blind-spot scan for task '{eff_task[:80]}' across {len(scout_docs)} unmounted file(s):\n"
                + "\n".join(bullets)
            )

        dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        scout_file_list = [d["path"] for d in scout_docs]
        ft_clean = finding_text.strip()
        ft_upper = ft_clean.upper()
        is_none_finding = (
            ft_upper == "NONE"
            or ft_upper.startswith("NONE ")
            or bool(re.search(r"(^|\n)\s*[-*#]*\s*\*{0,2}no relevant (contracts|invariants|findings|callers)", ft_clean[:320], re.IGNORECASE))
            or bool(re.search(r"(^|\n)\s*[-*#]*\s*\*{0,2}nothing relevant", ft_clean[:320], re.IGNORECASE))
        )
        span = self.time_machine.record_standalone_span(
            thread_id=tid,
            track="scouts",
            kind="blindspot_scout",
            label=(
                f"Scout ({len(scout_file_list)}): NONE"
                if is_none_finding
                else f"★ Scout ({len(scout_file_list)} unmounted): {', '.join(Path(p).name for p in scout_file_list[:2])}"
            ),
            start_ms=scout_start_ms,
            duration_ms=dur_ms,
            status="ok",
            tokens=scout_tokens,
            lane_kind="transient",
            signal_level="none" if is_none_finding else "hit",
            target_agent_id="main",
            touched_files=scout_file_list,
            attributes={
                "mode": mode_used,
                "task": eff_task[:300],
                "visible_files": visible_files,
                "scout_files": scout_file_list,
                "finding": finding_text[:8000],
                "thinking": think_text[:8000],
                "suggested_w0_fact": f"[Scout {','.join(Path(p).name for p in scout_file_list[:2])}] {finding_text[:280]}",
            },
        )
        self.emit("timeline_span_end", {"thread_id": tid, "live_span_id": live_sc_id, "span": span})
        self.emit("state_sync", {"reason": "blindspot_scout_done", "thread_id": tid, "span_id": span["span_id"]})
        return {
            "ok": True,
            "tool": "kv.scout_blindspots",
            "mode": mode_used,
            "visible_files": visible_files,
            "scout_files": scout_file_list,
            "duration_ms": dur_ms,
            "finding": finding_text,
            "thinking": think_text,
            "span": span,
            "not_read": not_read,
            "raw_text": finding_text + not_read_note,
            "summary": f"Scouted {len(scout_file_list)} unmounted file(s) in {dur_ms:.0f}ms",
            "mutated_paths": [],
        }

    def run_transient_subagent(
        self,
        *,
        role: str = "Codebase Scout",
        task: str = "",
        paths: Sequence[str] = (),
        read_only: bool = True,
        thread_id: Optional[str] = None,
        actor: str = "agent",
        view: Optional[CallerView] = None,
    ) -> dict[str, Any]:
        """Run a bounded transient subagent sharing 1x VRAM bricks and log it onto the DAW `subagents` track."""
        t0 = time.perf_counter()
        # A name that never was a conversation is the caller's own. One that was deleted is refused.
        tid = str(thread_id if thread_id in self.threads or self._is_gone(thread_id) else self.active_thread_id)
        eff_view = self.model_view(tid, view)
        clean_role = str(role or "Subagent")[:48]
        clean_task = str(task or "").strip()
        if not clean_task:
            return {"ok": False, "tool": "spawn_subagent", "error": "task is required", "mutated_paths": []}

        # Gather allowed context files (sharing existing mounted bricks + any explicit requested paths)
        since = self.texts_so_far()
        ctx_docs: list[dict[str, Any]] = []
        not_read: list[str] = []  # named by the caller
        not_given: list[str] = []  # loaded files
        seen: set[str] = set()
        for rel in list(paths or []):
            clean = without_dot_slash(str(rel or "").strip())
            if not clean or clean in seen:
                continue
            try:
                txt, rp = self.read_for_model(clean, eff_view)
                if rp in seen:
                    continue
                seen.add(rp)
                ctx_docs.append({"path": rp, "tokens": max(32, estimate_tokens(txt)), "content": txt})
            except Exception:
                not_read.append(clean)
        with self._lock:
            mine = self.filter_bricks_for_view(self.active_bricks, eff_view, include_auto_t0=False)
            for b in mine:
                fp = b.get("file")
                if fp and fp not in seen:
                    seen.add(fp)
                    if len(ctx_docs) >= 6:
                        not_given.append(str(fp))
                        continue
                    ctx_docs.append({"path": fp, "tokens": int(b.get("tokens") or 64), "content": str(b.get("content") or "")})

        health = self.adapter.health()
        self._fit_for_helper(ctx_docs, health, 10_000)
        output_text = ""
        think_text = ""
        mode_used = "offline_summary"
        sub_start_ms = self.time_machine.current_rel_ms(tid)
        live_sub_id = f"live_sub_{uuid.uuid4().hex[:6]}"
        self.emit("timeline_span_start", {
            "thread_id": tid,
            "span_id": live_sub_id,
            "agent_id": f"sub_{live_sub_id[-4:]}",
            "lane_kind": "transient",
            "track": "subagents",
            "label": f"🤖 {clean_role} (running…)",
            "start_ms": sub_start_ms,
        })
        if health.get("live"):
            model_id = str(health.get("model_id") or "default")
            sub_ckpt: Optional[str] = None
            ex_ids: list[str] = []
            supports_kv = bool(getattr(self.adapter, "supports_kv_bricks", False)) and hasattr(self.adapter, "extract_brick") and hasattr(self.adapter, "mount_bus")
            try:
                if supports_kv and ctx_docs:
                    try:
                        sub_primer = self._stable_calibration_primer(view=eff_view)
                        sub_bodies = [self._whole_pages(f"### FILE: {shown_name(d['path'])}\n{d['content']}\n") for d in ctx_docs]
                        for d, s_body, s_front in zip(ctx_docs, sub_bodies, bf.fronts_for_texts(self._whole_pages(sub_primer, STUDIO_SYS_PROMPT), sub_bodies)):
                            sbid = f"sub_{_content_hash(d['path'] + d['content'])[:12]}"
                            ex = self.adapter.extract_brick(
                                brick_id=sbid,
                                body_text=s_body,
                                system_prompt=STUDIO_SYS_PROMPT,
                                primer_text=s_front,
                                model_id=model_id,
                            )
                            if isinstance(ex, Mapping) and ex.get("helios_brick_id"):
                                ex_ids.append(str(ex["helios_brick_id"]))
                        if ex_ids:
                            mb = self.adapter.mount_bus(ex_ids, compose_mode=self._join_apart(ex_ids), gamma=0.65)
                            if isinstance(mb, Mapping) and mb.get("checkpoint_id"):
                                sub_ckpt = str(mb["checkpoint_id"])
                    except Exception:
                        sub_ckpt = None
                mode_used = "live_shared_vram_subagent" if sub_ckpt else "live_text_prefill_subagent"
                bundle = "\n\n".join(f"### FILE: {shown_name(d['path'])}\n```\n{d['content']}\n```" for d in ctx_docs)
                sub_sys = f"You are a focused transient subagent ({clean_role}, read_only={bool(read_only)}) in KVDeck Studio. Be concise and cite exact paths/lines."
                msgs = [
                    {"role": "system", "content": sub_sys},
                    {
                        "role": "user",
                        "content": (f"{sub_sys}\n\n" if sub_ckpt else "") + f"Subtask: {clean_task}" + ("" if sub_ckpt else f"\n\n{bundle}"),
                    },
                ]
                c_parts: list[str] = []
                t_parts: list[str] = []
                try:
                    sa_kwargs: dict[str, Any] = {
                        "model_id": model_id,
                        "messages": msgs,
                        "max_tokens": enforce_thinking_max_tokens(MIN_THINKING_MAX_TOKENS),
                    }
                    if sub_ckpt:
                        sa_kwargs["checkpoint_id"] = sub_ckpt
                        sa_kwargs["tail_only"] = True
                    for ev in self.send_to_model(self.adapter, eff_view, [d["path"] for d in ctx_docs], since=since, **sa_kwargs):
                        if ev.get("type") == "content":
                            c_parts.append(str(ev.get("delta") or ""))
                        elif ev.get("type") in ("think", "reasoning"):
                            t_parts.append(str(ev.get("delta") or ""))
                    output_text = "".join(c_parts).strip()
                    think_text = "".join(t_parts).strip()
                except Exception as exc:
                    mode_used = f"fallback ({exc})"
            finally:
                for ebid in ex_ids:
                    try:
                        self.adapter.evict_brick(ebid, exact=True)
                    except Exception:
                        try:
                            self.adapter.evict_brick(ebid)
                        except Exception:
                            pass

        ctx_docs = [d for d in ctx_docs if self.model_may_see(d["path"], eff_view)]
        if not output_text:
            output_text = f"[{clean_role}] Inspected {len(ctx_docs)} shared file(s) ({', '.join(shown_name(d['path']) for d in ctx_docs)}) for: {clean_task[:160]}"

        dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        toks = sum(d["tokens"] for d in ctx_docs)
        span = self.time_machine.record_standalone_span(
            thread_id=tid,
            track="subagents",
            kind="subagent",
            label=f"🤖 {clean_role}: {clean_task[:42]}",
            start_ms=sub_start_ms,
            duration_ms=dur_ms,
            status="ok",
            tokens=toks,
            lane_kind="transient",
            signal_level="hit",
            target_agent_id="main",
            touched_files=[d["path"] for d in ctx_docs],
            attributes={
                "role": clean_role,
                "task": clean_task[:400],
                "read_only": bool(read_only),
                "mode": mode_used,
                "files": [d["path"] for d in ctx_docs],
                "output": output_text[:8000],
                "thinking": think_text[:8000],
            },
        )
        self.emit("timeline_span_end", {"thread_id": tid, "live_span_id": live_sub_id, "span": span})
        self.emit("state_sync", {"reason": "subagent_done", "thread_id": tid, "span_id": span["span_id"]})
        not_given = [f for f in not_given if self.model_may_see(f, eff_view)]
        return {
            "ok": True,
            "tool": "spawn_subagent",
            "role": clean_role,
            "mode": mode_used,
            "files": [d["path"] for d in ctx_docs],
            "duration_ms": dur_ms,
            "output": output_text,
            "span": span,
            "not_read": not_read,
            "not_given": not_given,
            "raw_text": output_text + _not_read(not_read) + _not_read(not_given, "Loaded files that this helper was not given. Name them in `paths` if it needs them"),
            "summary": f"{clean_role} completed in {dur_ms:.0f}ms",
            "mutated_paths": [],
        }

    def page_out_turn(self, thread_id: str, turn_id: str, save_episode: bool = False) -> dict[str, Any]:
        with self._lock:
            thr = self.threads.get(thread_id)
            if not thr:
                return {"ok": False, "error": f"Unknown thread: {thread_id}"}
            turn = next((t for t in thr["turns"] if t["id"] == turn_id), None)
            if not turn:
                return {"ok": False, "error": f"Unknown turn: {turn_id}"}
            turn["paged_out"] = True
            ep_id = f"ep_{turn_id}"
            behind, _ = old_answers.rests_on(self, thr["turns"][:thr["turns"].index(turn) + 1])[-1]
            ep_text = f"### EPISODE: {turn_id}\nUser: {turn.get('user', '')}\n\nAssistant: {turn.get('assistant', '')}\n"
            vault_entry = {
                "id": ep_id,
                "entity_id": ep_id,
                "title": f"Episode: {(turn.get('user') or '')[:36]}",
                "file": None,
                "tier": "T4",
                "kind": "episode",
                "residency": "TEXT_ONLY",
                "rev": 1,
                "pinned": bool(save_episode),
                "tokens": max(64, estimate_tokens(ep_text)),
                "content": ep_text,
                "from_files": sorted(behind),
            }
            self.vault_bricks[ep_id] = vault_entry
        self._save_persisted_vault()
        if save_episode:
            self.graph.upsert_entity({
                "id": ep_id,
                "kind": "episode",
                "title": vault_entry["title"],
                "uri": f"episode://{ep_id}",
                "tags": ["episode"],
                "pinned": True,
                "content": ep_text,
                "meta": {"from_files": sorted(behind)},
            })
        self.emit("state_sync", {"reason": "turn_paged_out", "turn_id": turn_id, "episode_id": ep_id})
        return {"ok": True, "turn_id": turn_id, "episode_id": ep_id}

    @contextlib.contextmanager
    def _chat_scope(self, thread_id: str, incognito: Optional[bool] = None) -> Iterator[None]:
        """Mark this OS thread as working for one conversation. Never hold across a `yield`."""
        ctx = self._chat_ctx
        prev = (getattr(ctx, "thread_id", None), getattr(ctx, "incognito", False))
        ctx.thread_id = thread_id
        if incognito is not None:
            ctx.incognito = incognito
        try:
            yield
        finally:
            ctx.thread_id, ctx.incognito = prev

    def _tool_brick_owner(self, brick: Mapping[str, Any]) -> Optional[str]:
        """Conversation a stored tool result belongs to; None for everything else (or once pinned)."""
        if brick.get("kind") != "tool_output" and str(brick.get("tier")) not in ("T3", "T4"):
            return None
        ent = self.graph.get_entity(str(brick.get("id"))) or {}
        if brick.get("pinned") or ent.get("pinned"):
            return None
        return brick.get("thread_id") or (ent.get("meta") or {}).get("thread_id")

    def _is_other_threads_brick(self, brick: Mapping[str, Any], thread_id: Optional[str] = None) -> bool:
        owner = self._tool_brick_owner(brick)
        return bool(owner) and owner != (thread_id or getattr(self._chat_ctx, "thread_id", None))

    def _is_ui_tool(self, name: str) -> bool:
        return name in self.webmcp_tools or name.startswith(("cockpit.", "ui."))

    def _is_chat_tool(self, name: str) -> bool:
        """Can chat run this at all? Asked before any approval, so nobody approves a tool that does not exist."""
        if name in _CORE_CHAT_TOOLS or name in _AGENTS_READERS or name in self.webmcp_tools:
            return True
        if self.guardrails.get_webmcp_tier(name) == "deny":
            return True  # let dispatch refuse and audit it
        if name.startswith("cockpit."):
            from kvlink.studio.cockpit_contract import get_cockpit_manifest

            return name in {t["name"] for t in get_cockpit_manifest()["tools"]}
        reg = getattr(self, "tool_registry", None)
        return reg is not None and reg.can_dispatch(name)

    def _reader_for_calls(self, own_forms: str = "") -> written_calls.WrittenCalls:
        """Reads the calls that a model writes into one answer of this chat."""
        reg = getattr(self, "tool_registry", None)
        with self._lock:
            specs = [{"name": t["name"], "schema": t.get("inputSchema")} for t in self.webmcp_tools.values()]
        declared = written_calls.declared_types([*specs, *(reg.chat_tool_entries() if reg is not None else ())], "schema")

        def wants(tool: str, key: str) -> Optional[str]:
            return ("string" if key in _CORE_TEXT_ARGUMENTS else None) if tool in _CORE_CHAT_TOOLS | _AGENTS_READERS else declared(tool, key)

        return written_calls.WrittenCalls(self._is_chat_tool, wants, own_forms)

    def _read_with_agents_tool(self, name: str, args: Mapping[str, Any], view: CallerView) -> dict[str, Any]:
        """`read_file`, `list_files` or `grep_code` for the chat, with the chat's view."""
        from kvlink.studio.coding_tools import CodingToolbox

        if self.guardrails.get_webmcp_tier(name) == "deny":
            return {"ok": False, "status": "denied", "tool_name": name, "error": f"BlockedByGuardrail: tool '{name}' is denied by Layer 1 policy"}
        res = CodingToolbox(self, view=view).execute(name, dict(args))
        if not res.get("ok"):
            return {"ok": False, "status": "completed", "tool_name": name, "error": str(res.get("error"))}
        found = {"path": res["path"]} if name == "read_file" else {"files": res["files"]} if name == "grep_code" else {}
        text = cut_at_line(res["raw_text"], 120_000, of="that result", more="Ask for less, for example with start_line and end_line.")
        return {"ok": True, "status": "completed", "tool_name": name, "result": {**found, "text": text}}

    def _runs_in_incognito(self, name: str, args: Mapping[str, Any]) -> bool:
        if name in _INCOGNITO_TOOLS:
            return True
        if not self._is_ui_tool(name) or self.guardrails.get_webmcp_tier(name) != "auto":
            return False
        if name.startswith("cockpit."):
            from kvlink.studio.cockpit_contract import resolve_cockpit_action_risk

            return resolve_cockpit_action_risk(name, dict(args))["risk"] != "mutate"
        return True

    def _build_tools_prompt_block(self) -> str:
        incognito = bool(getattr(self._chat_ctx, "incognito", False))
        lines = [
            "\n### AVAILABLE STUDIO TOOLS (When useful, emit <tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call> as it stands here, not in backticks)",
            "Core KV, Catalog & Workspace tools:",
            "- `catalog.query(plan)` — read-only typed JSON query over `bricks`, `benchmarks`, `residency`, `edges`, `facts`",
            "- `mem.search(query, scope, hops, top_k, skip)` — read-only Hybrid GraphRAG search (`Exact + 5-arg FTS5 + 1-hop PPR`, guardrail & horizon safe)",
            "- `kv.update_memory(ops)` — edit the in-KV `W0` Working Memory board (`add`, `update`, `resolve`, `remove`, `compact` across `verified_facts`, `active_hypotheses`, `call_graph_links`, `ruled_out`)",
            "- `kv.commit_turn(turn_summary, keep_facts, ruled_out, open_questions, brick_ops)` — emit a ~120-200 tok Micro-Compact handoff capsule into `W0` before this turn is archived out of VRAM",
            "- `list_workspace_files(prefix)` — list allowed workspace files",
            fetched.HOW_TO_READ if self._adapter_holds_kv() and not incognito else "- `read_workspace_file(path, start_line?, end_line?)` — read a workspace file, or some lines of it",
            "- `kv_excise_range(brick_id, start_char, end_char, text)` — cut a passage out of a mounted brick; `text` is the passage itself, "
            "so that a place that has moved cuts nothing",
        ]
        # The stored files stand behind the agent's list then. A tool that is only named there, and not here, confuses the model.
        if self._adapter_holds_kv() and not incognito:
            lines.append(fetched.HOW_TO_PUT_AWAY)
        after_the_agent = "<tools>" in (self._default_brick_system_prompt or "")
        if after_the_agent:
            lines += [
                "- `read_file(path, start_line?, end_line?)` — read a workspace file, with line numbers",
                "- `list_files(subdir?, pattern?, limit?)` — list workspace files, by folder or glob pattern",
                "- `grep_code(pattern, subdir?, max_matches?)` — search the text of all workspace files with a regular expression",
            ]
        if incognito:
            lines = lines[:2] + [ln for ln in lines[2:] if ln[3:].split("(", 1)[0] in _INCOGNITO_TOOLS]
        with self._lock:
            wmcp = list(self.webmcp_tools.values())
        if incognito:
            wmcp = [t for t in wmcp if self._runs_in_incognito(str(t["name"]), {})]
        if wmcp:
            lines.append("Active Skin WebMCP UI-Piloting tools (leave out `?` arguments unless the request calls for them):")
            for t in wmcp:
                lines.append(f"- `{t['name']}({_describe_tool_args(t.get('inputSchema'))})` [{t.get('policy_tier', 'confirm')}] — {t.get('description', '')}")
        reg = getattr(self, "tool_registry", None)
        if reg is not None and not incognito:
            extra = reg.chat_tool_entries()
            if extra:
                lines.append("Connected extension and MCP tools:")
                for e in extra:
                    lines.append(f"- `{e['name']}({_describe_tool_args(e.get('schema'))})` — {e.get('summary', '')}")
        lines.append("Only the tools of this list exist here; call no others.")
        if after_the_agent:
            lines.append("The other functions named at the very beginning are the coding agent's and do not work here.")
        lines.append(
            "A request is also the permission to read what it needs: read files that are not mounted now, several calls in one reply, "
            "and do not ask first. A search finds whole words only, so a search without a hit does not show that something is not there."
        )
        lines.append("If no tool is needed, answer directly and concisely.\n")
        return "\n".join(lines)

    def _apply_inline_composer_commands(
        self,
        user_msg: str,
        view: Optional[CallerView] = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Parse safe explicit composer commands: `@path/to/file`, `/lens <id>`, `/unmount <exact_id_or_path>`, `/kql <query>`.

        Mythos 5.2 fix: hazardous `-brick` substring sniffing (where `-py` evicted the first brick
        containing `py`) is completely removed.

        Everything else reaches the model as it was typed, line breaks and indentation too: messages contain code. A loaded
        file's name stays in the sentence.
        """
        actions: list[dict[str, Any]] = []
        raw = as_typed(user_msg)
        eff_view = self.resolve_view(view, actor="human" if view is None else view.principal)

        # Check leading slash commands first so pipe queries containing `@` or flags are untouched
        m_kql = re.match(r"^/kql\s+(.+)$", raw, re.S)
        if m_kql:
            kql_str = m_kql.group(1).strip()
            try:
                qres = self.query_catalog(kql=kql_str, refresh=True, view=eff_view)
                actions.append({
                    "cmd": "kql",
                    "target": kql_str,
                    "ok": True,
                    "total": qres["total"],
                    "rows": qres["rows"][:25],
                    "plan": qres["plan"],
                })
            except Exception as e:
                actions.append({"cmd": "kql", "target": kql_str, "ok": False, "error": str(e)})
            return "", actions

        m_mem = re.match(r"^/mem\s+(.+)$", raw, re.S)
        if m_mem:
            mq = m_mem.group(1).strip()
            try:
                mres = self.mem_search_query(mq, scope="all", hops=1, top_k=10, view=eff_view)
                actions.append({
                    "cmd": "mem",
                    "target": mq,
                    "ok": True,
                    "elapsed_ms": mres.get("elapsed_ms"),
                    "total_candidates": mres.get("total_candidates"),
                    "hits": [
                        {
                            "path": h["path"],
                            "score": h["score"],
                            "line_start": h["line_start"],
                            "line_end": h["line_end"],
                            "matched_symbols": h.get("matched_symbols") or [],
                            "channels": list((h.get("rrf_breakdown") or {}).keys()),
                        }
                        for h in (mres.get("hits") or [])[:10]
                    ],
                })
            except Exception as e:
                actions.append({"cmd": "mem", "target": mq, "ok": False, "error": str(e)})
            return "", actions

        m_unmount = re.match(r"^/unmount\s+(\S+)(?:[ \t]*\r?\n|[ \t]+|\Z)(.*)\Z", raw, re.S)
        if m_unmount:
            target_id = m_unmount.group(1).strip()
            rest = as_typed(m_unmount.group(2))
            res = self.evict_brick(target_id, actor=eff_view.principal, exact_only=True)
            actions.append({
                "cmd": "unmount",
                "target": target_id,
                "ok": bool(res.get("ok")),
                "evicted_id": res.get("evicted_id"),
                "error": res.get("error"),
            })
            raw = rest

        m_lens = re.match(r"^/lens\s+([a-zA-Z0-9_.-]+)(?:[ \t]*\r?\n|[ \t]+|\Z)(.*)\Z", raw, re.S)
        if m_lens:
            lid = m_lens.group(1)
            rest = as_typed(m_lens.group(2))
            try:
                self.activate_lens(lid, actor=eff_view.principal)
                actions.append({"cmd": "lens", "target": lid, "ok": True})
            except Exception as e:
                actions.append({"cmd": "lens", "target": lid, "ok": False, "error": str(e)})
            raw = rest

        def mount(rel: str) -> Optional[Exception]:
            try:
                self.mount_file(rel, tier="T1", actor=eff_view.principal, view=eff_view)
                return None
            except Exception as e:
                return e

        cleaned, tried = load_named_files(raw, mount)
        for rel, error in tried:
            actions.append({"cmd": "mount", "target": rel, "ok": error is None, **({"error": str(error)} if error else {})})
        cleaned = as_typed(cleaned)
        return cleaned, actions

    def _effective_chat_view(self, thread_id: str, view: Optional[CallerView] = None) -> CallerView:
        """Compute the tightened `CallerView` for a chat turn (always agent-scoped & bounded by thread horizon)."""
        with self._lock:
            thr = self.threads.get(thread_id)
            ctx = self._chat_ctx
            if thr is None and getattr(ctx, "incognito", False) and getattr(ctx, "thread_id", None) == thread_id:
                thr = {}  # an incognito question with a name of its own, which is kept nowhere
            if thr is None:  # unknown: nothing to see, not everything
                thr = {"horizon_rank": NOTHING_TO_SEE, "strip_summaries": True}
            thr_h = _coerce_int_rank(thr.get("horizon_rank"))
            thr_strip = bool(thr.get("strip_summaries", False))

        base = view if view is not None else CallerView(principal="agent", view_id="agent")
        eff_h = base.horizon_rank
        if thr_h is not None:
            eff_h = min(eff_h, thr_h) if eff_h is not None else thr_h
        eff_strip = bool(base.strip_summaries or thr_strip)
        return self.resolve_view(
            CallerView(
                principal="agent",
                view_id=base.view_id or "agent",
                horizon_rank=eff_h,
                extra_deny_tags=base.extra_deny_tags,
                strip_summaries=eff_strip,
            )
        )

    def compose_chat_context(self, message: str, thread_id: Optional[str] = None, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """`_compose_chat_context` as seen by one conversation (its own tool results, nobody else's)."""
        tid = thread_id or self.active_thread_id
        if "gpu_ids" not in kwargs:  # else `stream_chat` has looked before it compiled
            self.read_changed_files()
        with self._chat_scope(tid):
            return self._compose_chat_context(message, tid, *args, **kwargs)

    def _compose_chat_context(
        self,
        message: str,
        thread_id: Optional[str] = None,
        enable_tools: bool = True,
        view: Optional[CallerView] = None,
        gpu_ids: Optional[set[str]] = None,
        tool_transcript: str = "",
        context_mode: Optional[str] = None,
        auto_page_turns: Optional[bool] = None,
        *,
        soul_preset: Optional[str] = None,
        system_prompt_override: Optional[str] = None,
        history: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> dict[str, Any]:
        """Compose view-filtered bricks, Brick-0 anchor, binder, inline micro-bricks, and prompt tail.

        Guarantees ZERO bytes of denied or above-horizon bricks (even if mounted hot as T2 by a human)
        ever enter Brick-0, binder, inline micro-bricks, or the composed messages.

        P0.1: When `context_mode="legacy"` (or `"legacy_linear"`), composes a genuine append-only
        linear conversation message array with zero `.kvb` brick wrapping or turn paging.
        """
        tid = thread_id or self.active_thread_id
        eff_view = self._effective_chat_view(tid, view=view)
        eff_mode = validate_context_mode(context_mode) if context_mode is not None else "kv_os"

        # Non-mutating ephemeral per-request system/soul overlay (for Arena Compare & strategy A/B)
        ephemeral_system_parts: list[str] = []
        if system_prompt_override and str(system_prompt_override).strip():
            ephemeral_system_parts.append(str(system_prompt_override).strip())
        if soul_preset and str(soul_preset).strip():
            sp_key = str(soul_preset).strip()
            soul_obj = SOUL_PRESETS.get(sp_key)
            if soul_obj is not None:
                principles_lines = "\n".join(f"- {p}" for p in (soul_obj.principles or ()))
                ephemeral_system_parts.append(
                    f"[Ephemeral 01_soul Overlay: {soul_obj.name} ({soul_obj.soul_id})]\n"
                    f"{soul_obj.description}\n{principles_lines}".strip()
                )
            else:
                ephemeral_system_parts.append(f"[Ephemeral 01_soul Overlay: {sp_key}]")
        ephemeral_system_text = "\n\n".join(ephemeral_system_parts).strip()

        if eff_mode == "legacy":
            with self._lock:
                thr = self.threads.get(tid) or {}
                linear_turns = stopping.as_told((thr.get("turns") or []) if history is None else history)
            linear_turns, behind, left_out = old_answers.without_hidden(self, linear_turns, eff_view)
            tools_section = self._build_tools_prompt_block() if enable_tools else ""
            messages: list[dict[str, Any]] = []
            sys_chunks = [c for c in (ephemeral_system_text, tools_section.strip()) if c]
            if sys_chunks:
                messages.append({"role": "system", "content": "\n\n".join(sys_chunks)})
            messages.extend(conversation.as_messages(linear_turns))
            cur_user = f"{message}{tool_transcript}"
            messages.append({"role": "user", "content": cur_user})
            return {
                "view": eff_view,
                "context_mode": "legacy",
                "bricks": [],
                "brick0_text": "",
                "binder": "",
                "inline_blocks": [],
                "user_tail": cur_user,
                "messages": messages,
                "behind": behind,
                "left_out_line": left_out,
            }

        eff_auto_page = self.auto_page_turns if auto_page_turns is None else bool(auto_page_turns)
        with self._lock:
            self._hold_cuts()
            raw_bricks = [bf.copy_of(b) for b in self.active_bricks]
            thr = self.threads.get(tid) or {}
            if eff_auto_page:
                active_turns = []
            else:
                active_turns = stopping.as_told([t for t in ((thr.get("turns") or []) if history is None else history) if not t.get("paged_out")])
            tombstones = list(self.t3_tombstones) if eff_view.horizon_rank is None else []
        active_turns, behind, left_out = old_answers.without_hidden(self, old_answers.as_told(self, active_turns, eff_view, tid), eff_view)
        foreign = [eid for eid, ent in self.graph.entities.items() if (ent.meta or {}).get("thread_id") not in (None, tid)]
        tombstones = [t for t in tombstones if not any(f"({eid})" in t for eid in foreign)]

        cur_bricks = self.filter_bricks_for_view(raw_bricks, eff_view, include_auto_t0=True)
        t0_brick = next((b for b in cur_bricks if b.get("tier") == "T0"), None)
        brick0_text = str(t0_brick.get("content") or "") if t0_brick else ""

        non_t0 = [b for b in cur_bricks if b.get("tier") != "T0"]
        file_pairs = [(b.get("file") or b["title"], str(b.get("content") or "")) for b in non_t0]
        binder = build_rich_join_table(file_pairs, min_files=2) if len(file_pairs) >= 2 else ""

        mounted_gpu_ids = gpu_ids if gpu_ids is not None else set()
        inline_blocks = [
            _format_brick_body(b).strip()
            for b in non_t0
            if b["id"] not in mounted_gpu_ids
        ]
        inline_section = ("\n### S2 INLINE MICRO-BRICKS\n" + "\n\n".join(inline_blocks) + "\n") if inline_blocks else ""
        tomb_section = ("\n### SUPERSEDED TOOL TOMBSTONES\n" + "\n".join(tombstones) + "\n") if tombstones else ""

        hist_section = f"\n### ACTIVE CONVERSATION TAIL (Non-Paged Turns)\n{conversation.in_words(active_turns)}\n" if active_turns else ""
        tools_section = self._build_tools_prompt_block() if enable_tools else ""

        os_table = self._build_live_os_memory_table(eff_view, [b for b in cur_bricks if not self._is_auto_anchor(b)])
        # Right before the question: a brick remembers the order it was compiled in, this says the order now.
        names = [
            str(b.get("title") if b.get("kind") == "subdoc" else b.get("file") or b.get("title") or b["id"])
            for b in non_t0 if b.get("tier") != "W0" and b.get("kind") != "tool_output"
        ]
        if t0_brick and not self._is_auto_anchor(t0_brick):
            names.insert(0, str(t0_brick.get("file") or t0_brick.get("title")))
        ends = {1: " (first)", len(names): " (last)"} if len(names) > 1 else {}
        order_section = (
            f"\n### MOUNTED NOW, IN THIS ORDER ({len(names)})\n"
            + "".join(f"{i}{ends.get(i, '')}: {shown_name(name)}\n" for i, name in enumerate(names, 1))
        ) if names else ""
        same = f"\n{os_table}{binder}{inline_section}{tomb_section}{tools_section}"  # for every question while the deck stays as it is
        before = f"{same}{hist_section}{order_section}\n"
        user_tail = f"{before}### USER REQUEST\n{message}{tool_transcript}"
        kept_at = [
            len(same) + 1,  # for the next question of any conversation: its first answer comes in right here
            kept_start.last_line(user_tail, len(same) + len(hist_section)) if hist_section else None,  # for the next one of this conversation
            len(before),  # for another first question
            kept_start.last_line(user_tail) if tool_transcript else None,  # for the next step of this answer
        ]
        messages = []
        if ephemeral_system_text and mounted_gpu_ids and self._adapter_holds_kv():
            # Behind bricks the server leaves a system message out, so the person's own instructions go with the question.
            first = f"\n### INSTRUCTIONS\n{ephemeral_system_text}\n"
            user_tail, kept_at = first + user_tail, [None if at is None else at + len(first) for at in kept_at]
        elif ephemeral_system_text:
            messages.append({"role": "system", "content": ephemeral_system_text})
        messages.append({"role": "user", "content": user_tail})
        return {
            "view": eff_view,
            "context_mode": "kv_os",
            "bricks": cur_bricks,
            "brick0_text": brick0_text,
            "binder": binder,
            "inline_blocks": inline_blocks,
            "user_tail": user_tail,
            "messages": messages,
            "kept_at": kept_start.usable(user_tail, kept_at),
            "behind": behind,
            "left_out_line": left_out,
        }

    def _read_directly(
        self, adapter: Any, view: CallerView, files: Collection[str], joined: Collection[str], since: tuple[int, int],
        bricks: Sequence[dict[str, Any]], system_prompt: str, first: Mapping[str, Any], line: second_reader.SecondReader,
    ) -> Iterator[dict[str, Any]]:
        """The question of `first` again, with the texts of its bricks in front of it in place of the bricks (see `second_reader`).

        The texts are the copies the first request was made from, so what was hidden or cut then is not in them. If anything
        was hidden, cut or forgotten since, `send_to_model` sends nothing.
        """
        if not self._second_reading.acquire(blocking=False):
            raise second_reader.NoPlace
        try:
            *before, last = first["messages"]
            system = "\n\n".join([system_prompt, *(str(m["content"]) for m in before)])
            text = "".join(_sanitize_brick_body_text(_format_brick_body(b)) for b in bricks) + str(last["content"])
            if not adapter.has_room_for(estimate_tokens(system + text) + second_reader.ANSWER_ROOM):
                raise second_reader.NoPlace
            messages = [{"role": "system", "content": system}, {**last, "content": text}]
            plain = {"messages": messages, "brick_ids": None, "compose_mode": None, "checkpoint_id": None, "tail_only": False}
            yield from self.send_to_model(adapter, view, files, joined, since=since, **{**first, **plain, "line": line})
        finally:
            self._second_reading.release()

    def stream_chat(
        self,
        message: str,
        thread_id: Optional[str] = None,
        enable_tools: bool = True,
        max_tokens: Optional[int] = None,
        view: Optional[CallerView] = None,
        max_rounds: Optional[int] = None,
        model: Optional[str] = None,
        *,
        context_mode: Optional[str] = None,
        session_id: Optional[str] = None,
        allow_native_bricks: bool = False,
        auto_page_turns: Optional[bool] = None,
        soul_preset: Optional[str] = None,
        system_prompt_override: Optional[str] = None,
        backend_url_override: Optional[str] = None,
        lane_id: Optional[str] = None,
        ephemeral: bool = False,
        incognito: bool = False,
        answerer: Any = None,
        history: Optional[Sequence[Mapping[str, Any]]] = None,
        as_it_is: bool = False,
        behind: Collection[str] = (),
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Streaming Studio chat with policy-based execution (`kv_os` | `legacy`), per-session isolation, and normalized receipts.

        `answerer`: the adapter of a cloud service that the person has chosen for this question (see `cloud_chat`).
        `history`: these turns in place of the conversation so far. `as_it_is`: `@file` and commands in the message are only text.
        `behind`: files that the message itself rests on, because an answer of a model stands in it.
        """
        is_ephemeral = bool(ephemeral or incognito)
        eff_max_tokens = enforce_thinking_max_tokens(
            max_tokens if max_tokens is not None else getattr(self, "default_max_tokens", DEFAULT_THINKING_MAX_TOKENS)
        )
        self.deck.wait()
        self.deck.asked()
        self._locks_go_along()
        scope = self.get_session(session_id, create=True) if session_id is not None else None
        tid = thread_id or (scope.active_thread_id if scope and scope.active_thread_id else self.active_thread_id)
        if context_mode is not None:
            eff_mode = validate_context_mode(context_mode)
        else:
            eff_mode = self.get_session_context_mode(session_id, thread_id=tid)
        use_native_kv = (eff_mode == "kv_os") or bool(allow_native_bricks)
        if is_ephemeral:
            eff_auto_page = False
        elif auto_page_turns is not None:
            eff_auto_page = bool(auto_page_turns)
        elif scope is not None and scope.auto_page_turns is not None:
            eff_auto_page = bool(scope.auto_page_turns)
        elif eff_mode == "legacy":
            eff_auto_page = False
        else:
            eff_auto_page = bool(self.auto_page_turns)

        if self._is_gone(tid):
            raise RuntimeError(CONVERSATION_GONE)
        if not is_ephemeral:
            with self._lock:
                if tid not in self.threads:
                    self.threads[tid] = {
                        "id": tid,
                        "title": "Session",
                        "parent_id": None,
                        "fork_turn_index": None,
                        "base_checkpoint_id": None,
                        "horizon_rank": None,
                        "horizon_immutable": False,
                        "strip_summaries": False,
                        "mode": eff_mode,
                        "turns": [],
                        "created_at": round(time.time(), 3),
                    }
                elif not self.threads[tid].get("turns") and not self.threads[tid].get("mode"):
                    self.threads[tid]["mode"] = eff_mode
            if session_id is None:
                self.active_thread_id = tid
            elif scope is not None:
                scope.active_thread_id = tid
        with self._chat_scope(tid, is_ephemeral):
            chat_view = self._effective_chat_view(tid, view=view)

        def _is_cancelled() -> bool:
            return stopping.stopped() or bool(scope is not None and scope.is_cancelled)

        if scope is not None and scope.is_cancelled:
            reason = str(scope.metadata.get("cancel_reason") or "cancelled") if scope else "cancelled"
            yield ("cancelled", {"session_id": scope.session_id if scope else None, "thread_id": tid, "context_mode": eff_mode, "reason": reason})
            yield ("done", {"ok": False, "cancelled": True, "session_id": scope.session_id if scope else None, "thread_id": tid, "context_mode": eff_mode})
            return

        cleaned_msg, inline_actions = (message, []) if as_it_is else self._apply_inline_composer_commands(message, view=view)
        if inline_actions:
            yield ("inline_commands", {"actions": inline_actions})
        if not cleaned_msg:
            yield ("done", {"ok": True, "inline_only": True, "actions": inline_actions, "context_mode": eff_mode})
            return

        active_adapter = self.adapter
        ephemeral_backend_url: Optional[str] = None
        if backend_url_override and str(backend_url_override).strip():
            from kvlink.studio.pipeline_topology import validate_lan_url

            clean_override = validate_lan_url(str(backend_url_override), field_name="backend_url_override")
            cur_base = str(getattr(self.adapter, "base_url", "") or "").strip().rstrip("/")
            if clean_override != cur_base:
                ephemeral_backend_url = clean_override
                active_adapter = OpenAIFallbackAdapter(
                    base_url=clean_override,
                    default_model=str(model or getattr(self.adapter, "default_model", "qwen4") or "qwen4"),
                )
                use_native_kv = False
        if answerer is not None:
            active_adapter, use_native_kv, model = answerer, False, answerer.answers_as["model"]
            enable_tools = enable_tools and getattr(answerer, "takes_tools", True)

        # A service is not asked beforehand whether it is there: its answer to the question itself says it.
        health = active_adapter.health() if answerer is None else {"live": True, "model_id": model}
        if not health.get("live") and not stopping.stopped():
            yield ("error", {"error": f"Backend ({active_adapter.name}) offline: {health.get('error', 'unreachable')}", "lane_id": lane_id})
            yield ("done", {"ok": False, "context_mode": eff_mode, "lane_id": lane_id})
            return

        req_model = str(model or "").strip()
        if req_model and req_model.lower() != "auto":
            model_id = req_model
        else:
            model_id = str(health.get("model_id") or getattr(active_adapter, "default_model", None) or "qwen4")
        found: Optional[dict[str, Any]] = None
        turn_id = f"turn_{uuid.uuid4().hex[:8]}"
        gen_id = f"gen_{uuid.uuid4().hex[:8]}"
        with self._lock:
            # From here on no file gets another text ahead of the question, and no piece is repaired: a repair joins the whole deck, so
            # it would store the files that the search is just loading, and the question the same files a second time beside it.
            self._asking.add(gen_id)
        try:
            if use_native_kv and answerer is None and not (is_ephemeral or as_it_is) and (found := self._search_for(cleaned_msg, tid, chat_view, health)):
                yield ("files_found", found)
                health = active_adapter.health()  # the room is another one now
            self.read_changed_files()
        except BaseException:
            self._asking.discard(gen_id)
            raise
        w0_before = self.working_memory.snapshot()
        think_acc: list[str] = []
        tool_transcript = ""
        read_files: set[str] = set()  # whose text is in the transcript
        found_files: set[str] = set()  # read or found by any tool
        rests_on = self._rests_on_now[tid] = set(behind)  # the files whose text the model had, and those behind the earlier answers that it had
        room_seen = len(self.room_told)
        without: dict[str, Any] = {}  # loaded files that had to leave a full card and are not in this answer
        here = {f for b in (*self.active_bricks, *self.vault_bricks.values()) for f in _files_of(b)}
        named = set(full_card.named_in(cleaned_msg, here))
        tool_calls_log: list[dict[str, Any]] = []
        shown_rounds: list[str] = []
        chat_round_timings: list[dict[str, Any]] = []
        t_chat_wall0 = time.perf_counter()
        noted = self.record.begins("chat", tid, cleaned_msg, chat_view)
        turn_base_ms = self.time_machine.begin_active_turn_ms(tid)
        most_rounds = max(1, int(max_rounds)) if enable_tools and max_rounds is not None else None if enable_tools else 1
        repeats, why_last, only_said, own_form = last_step.Repeats(), "", False, False
        unreadable = unreadable_in_a_row = 0  # answers with a tool call that nobody could read
        final_answer = ""
        last_stats: dict[str, Any] = {}
        second_note: dict[str, Any] = {}  # filled when the second reader is wanted
        last_round_mount_info: dict[str, Any] = {
            "bus_revision": self.bus_revision,
            "checkpoint_id": None,
            "compose_ms": 0.0,
            "extract_total_ms": 0.0,
            "total_tokens": 0,
            "total_pages": 0,
            "brick_meta": [],
            "vram_map": {},
        }
        cancelled = False
        broke: Optional[BrokeOff] = None
        broken: Optional[Exception] = None
        content_acc: list[str] = []
        stream_req_id = live_chat_sid = ""
        composed: dict[str, Any] = {}
        so_far = {} if history is None else {"history": history}
        ended_rounds: list[dict[str, Any]] = []

        try:
            adapter_supports_brick_ids = False
            try:
                adapter_supports_brick_ids = "brick_ids" in inspect.signature(active_adapter.stream_completion).parameters
            except Exception:
                adapter_supports_brick_ids = False
            for round_idx in itertools.count():
                if _is_cancelled():
                    cancelled = True
                    break
                if not is_ephemeral and tid not in self.threads:
                    raise RuntimeError(CONVERSATION_GONE)
                r_start_ms = round((time.perf_counter() - t_chat_wall0) * 1000.0, 2)
                live_chat_sid = f"live_chat_{turn_id}_r{round_idx + 1}"
                self.emit(
                    "timeline_span_start",
                    {
                        "thread_id": tid,
                        "span_id": live_chat_sid,
                        "agent_id": "main",
                        "lane_kind": "agent",
                        "track": "think",
                        "label": f"<think> R{round_idx + 1} (streaming…)",
                        "start_ms": round(turn_base_ms + r_start_ms, 2),
                    },
                    session_id=session_id,
                )
                for attempt in range(MOST_ATTEMPTS):
                    before = self.texts_so_far()
                    looked: dict[Any, Any] = {}  # each file is looked at once while this attempt is put together (`_looking`)
                    said = (health.get("gpu_metrics") or {}) if use_native_kv and round_idx == attempt == 0 else None
                    room = self.room_for_question(gen_id, named | found_files, chat_view, said, eff_max_tokens) if answerer is None else contextlib.nullcontext()
                    if not use_native_kv:
                        with room:
                            files = self.loaded_files(chat_view) | read_files
                    else:
                        # Filter active_bricks through CallerView BEFORE both sync_kv AND inline micro-bricks!
                        with room, self._chat_scope(tid, is_ephemeral):
                            files = self.loaded_files(chat_view) | read_files
                            with self._looking(looked):
                                mount_info = self.sync_kv(
                                    model_id=model_id,
                                    view=chat_view,
                                    skip_mount=adapter_supports_brick_ids,
                                    for_question=True,
                                )
                        with self._looking(looked):
                            files |= self.loaded_files(chat_view, but=files)  # some may have come back
                        pinned_bus_rev = int(mount_info.get("bus_revision", self.bus_revision))
                        pinned_ckpt = mount_info["checkpoint_id"]
                        with self._lock:
                            self._pinned_generations[gen_id] = {
                                "bus_revision": pinned_bus_rev,
                                "checkpoint_id": pinned_ckpt,
                                "started_at": round(time.time(), 3),
                            }
                    if not use_native_kv:
                        # P0.1: legacy_linear performs ZERO native .kvb brick extraction/mounting!
                        pinned_bus_rev = int(self.bus_revision)
                        pinned_ckpt = None
                        mount_info = {
                            "bus_revision": pinned_bus_rev,
                            "checkpoint_id": None,
                            "compose_ms": 0.0,
                            "extract_total_ms": 0.0,
                            "total_tokens": 0,
                            "total_pages": 0,
                            "brick_meta": [],
                            "vram_map": {},
                            "helios_brick_ids": [],
                        }
                    last_round_mount_info = mount_info
                    for line in self.room_told[room_seen:]:
                        yield ("card_full", line)
                    room_seen = len(self.room_told)
                    aside = self.files_aside(chat_view)
                    without = full_card.without(aside, self.loaded_files(chat_view), read_files) if aside else {}

                    yield ("mount", {
                        "round": round_idx,
                        "context_mode": eff_mode,
                        "native_kv_bypassed": not use_native_kv,
                        "bus_revision": pinned_bus_rev,
                        "checkpoint_id": pinned_ckpt,
                        "compose_ms": mount_info["compose_ms"],
                        "compose_mode": mount_info.get("compose_mode"),
                        "extract_total_ms": mount_info["extract_total_ms"],
                        "began_again": mount_info.get("began_again") or [],
                        "total_tokens": mount_info["total_tokens"],
                        "total_pages": mount_info["total_pages"],
                        "brick_meta": mount_info["brick_meta"],
                        "vram_map": mount_info["vram_map"],
                    })

                    gpu_ids = {m["id"] for m in mount_info.get("brick_meta") or []} if use_native_kv else set()
                    with self._chat_scope(tid, is_ephemeral), self._looking(looked):
                        composed = self.compose_chat_context(
                            cleaned_msg,
                            thread_id=tid,
                            enable_tools=enable_tools and not why_last,
                            view=chat_view,
                            gpu_ids=gpu_ids,
                            tool_transcript=f"{tool_transcript}\n\n{last_step.ask(why_last)}" if why_last else tool_transcript,
                            context_mode="kv_os" if use_native_kv else "legacy",
                            auto_page_turns=eff_auto_page,
                            soul_preset=soul_preset,
                            system_prompt_override=system_prompt_override,
                            **so_far,
                        ) if answerer is None else cloud_chat.compose(
                            self, cleaned_msg, answerer, thread_id=tid, view=chat_view, named=named, enable_tools=enable_tools,
                            tool_transcript=tool_transcript, soul_preset=soul_preset, system_prompt_override=system_prompt_override, **so_far,
                        )
                    noted.sent(composed["bricks"] if answerer is None else self.active_bricks, mount_info["brick_meta"], composed.get("files"))
                    if answerer is not None:
                        files = {*composed["files"], *read_files}
                    files |= {*composed["behind"], *behind}
                    if (line := composed["left_out_line"]) and self._told_left_out.get(tid) != line:
                        self._told_left_out[tid] = line
                        yield ("card_full", {"text": line})

                    cur_bricks = composed["bricks"]
                    messages = composed["messages"]

                    content_acc = []
                    call_filter = self._reader_for_calls(("once_more" if own_form else "ask") if enable_tools else "")  # also without tools: a model may call all the same, and nobody wants to read that
                    native_calls: list[dict[str, Any]] = []
                    think_from = len(think_acc)
                    stream_req_id = f"{turn_id}_r{round_idx}"
                    stream_label = cleaned_msg[:48] or turn_id
                    t_stream_start = time.perf_counter()
                    stream_tok_chunks = 0
                    stream_finished = False
                    if attempt == 0:
                        self.perf.start_stream(stream_req_id, label=stream_label, max_tokens=eff_max_tokens)
                    active_loop_prof = self.resolve_loop_detector_profile(cur_bricks)["active"]
                    active_loop_mode = str(self.runtime_params.get("loop_breaker_mode", DEFAULT_LOOP_BREAKER_MODE))
                    if hasattr(active_adapter, "set_loop_detector_profile"):
                        try:
                            active_adapter.set_loop_detector_profile(active_loop_prof)
                        except Exception:
                            pass
                    if hasattr(active_adapter, "set_loop_breaker_mode"):
                        try:
                            active_adapter.set_loop_breaker_mode(active_loop_mode)
                        except Exception:
                            pass
                    stream_kwargs: dict[str, Any] = {
                        "model_id": model_id,
                        "messages": messages,
                        "checkpoint_id": pinned_ckpt if use_native_kv else None,
                        "tail_only": bool(pinned_ckpt) if use_native_kv else False,
                        "max_tokens": eff_max_tokens,
                    }
                    try:
                        sig_params = inspect.signature(active_adapter.stream_completion).parameters
                        if "loop_detector_profile" in sig_params or any(
                            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
                        ):
                            stream_kwargs["loop_detector_profile"] = active_loop_prof
                        if "loop_breaker_mode" in sig_params or any(
                            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
                        ):
                            stream_kwargs["loop_breaker_mode"] = active_loop_mode
                        # Wave U6.3: use Helios atomic pinned ephemeral inline view (`kvlink_brick_ids`)
                        # ONLY when native KV is enabled (`use_native_kv=True`).
                        if use_native_kv and "brick_ids" in sig_params and mount_info.get("helios_brick_ids"):
                            stream_kwargs["brick_ids"] = list(mount_info["helios_brick_ids"])
                            stream_kwargs["compose_mode"] = str(mount_info.get("compose_mode") or "naive_last")
                            stream_kwargs["checkpoint_id"] = None
                            stream_kwargs["tail_only"] = True
                            if composed.get("kept_at") and "kept_at" in sig_params:
                                stream_kwargs["kept_at"] = composed["kept_at"]
                    except Exception:
                        pass
                    if self.texts_so_far() == before and not self.hidden_since(chat_view, files, gpu_ids):
                        # nothing was hidden, forgotten or cut while the question was put together, which can take minutes
                        stream = self.send_to_model(active_adapter, chat_view, files, gpu_ids, since=before, **stream_kwargs)
                        if stream_kwargs.get("brick_ids"):
                            stream = self._opened(stream, last=attempt + 1 >= MOST_ATTEMPTS, tries=attempt + 1)
                        if stream is not None:
                            break
                else:
                    self.perf.abort_stream(stream_req_id)
                    raise RuntimeError(
                        "Nothing was sent: files whose text is in this question were hidden from models, forgotten or cut meanwhile. Ask again."
                    )
                rests_on |= {*composed["behind"], *composed.get("files", ()), *read_files, *(f for b in cur_bricks for f in _files_of(b)), *self.files_joined(chat_view, gpu_ids)}
                round_stats: dict[str, Any] = {}
                if round_idx == 0 and lane_id is None and stream_kwargs.get("brick_ids") and self.config_store.get("second_reader") == "on":
                    joined = {b["id"]: b for b in cur_bricks if b["id"] in gpu_ids}
                    if hasattr(active_adapter, "has_room_for") and len(joined) == len(gpu_ids) and any(b.get("tier") != "T0" for b in joined.values()):
                        ask_directly = functools.partial(
                            self._read_directly, active_adapter, chat_view, files, gpu_ids, before,
                            [joined[m["id"]] for m in mount_info["brick_meta"]], self._default_brick_system_prompt or STUDIO_SYS_PROMPT, stream_kwargs,
                        )
                        stream = second_reader.race(stream, ask_directly, second_note)
                try:
                    last_h20_seen: Optional[float] = None
                    round_think_chunks = 0
                    round_first_content_ms: Optional[float] = None
                    live_out_sid: Optional[str] = None
                    round_p_loop_series: list[float] = []
                    for ev in stream:
                        if _is_cancelled():
                            cancelled = True
                            break
                        etype = ev.get("type")
                        if etype == "ttft":
                            yield ("ttft", {"ttft_ms": ev["ttft_ms"]})
                        elif etype == "entropy":
                            h_val = ev.get("h_top20") if ev.get("h_top20") is not None else ev.get("h20")
                            if h_val is not None:
                                last_h20_seen = float(h_val)
                                self.record_reasoning_telemetry(
                                    h_top20=last_h20_seen,
                                    mode=active_loop_mode,
                                    profile=active_loop_prof,
                                    source="entropy",
                                    emit_sse=False,
                                )
                            yield ("entropy", {"h20": ev["h20"], "h_top20": h_val})
                        elif etype == "loop_telemetry":
                            sample_h = ev.get("h_top20") if ev.get("h_top20") is not None else last_h20_seen
                            if sample_h is not None:
                                last_h20_seen = float(sample_h)
                            if isinstance(ev.get("p_loop"), (int, float)):
                                round_p_loop_series.append(round(float(ev["p_loop"]), 4))
                            recorded = self.record_reasoning_telemetry(
                                p_loop=ev.get("p_loop"),
                                peak_p_loop=ev.get("peak_p_loop"),
                                h_top20=sample_h,
                                nov8_hits=ev.get("phase1_nov8_hits", ev.get("consec_hits")),
                                nov8_window=ev.get("phase1_nov8_window", 12),
                                loop_hits=ev.get("loop_hits", ev.get("phase1_nov8_hits", ev.get("consec_hits"))),
                                wait_governor_applied=int(ev.get("wait_governor_applied") or 0),
                                wait_governor_spared_high_conf=int(ev.get("wait_governor_spared_high_conf") or 0),
                                triggered=bool(ev.get("triggered", False)),
                                nudge_close_think=bool(ev.get("nudge_close_think", False)),
                                mode=str(ev.get("mode") or active_loop_mode),
                                profile=str(ev.get("profile") or active_loop_prof),
                                reasoning_tokens=int(ev.get("reasoning_tokens") or 0),
                                source=str(ev.get("source") or "kvlink_loop"),
                                emit_sse=True,
                            )
                            out_loop = {k: v for k, v in ev.items() if k != "type"}
                            out_loop.update(recorded)
                            yield ("loop_telemetry", out_loop)
                        elif etype == "think":
                            stream_tok_chunks += 1
                            round_think_chunks += 1
                            if ev.get("delta"):
                                think_acc.append(str(ev["delta"]))
                            self.perf.update_stream(stream_req_id, tokens=stream_tok_chunks)
                            yield ("think", {"delta": ev["delta"], "tokens": ev["tokens"]})
                        elif etype == "second_reader":
                            think_acc, think_from = [ev["thinking"]], 0  # what is kept belongs to the answer that is shown
                        elif etype == "content":
                            stream_tok_chunks += 1
                            delta_txt = str(ev.get("delta") or "")
                            if delta_txt and round_first_content_ms is None:
                                round_first_content_ms = round((time.perf_counter() - t_chat_wall0) * 1000.0, 2)
                                live_out_sid = f"live_out_{turn_id}_r{round_idx + 1}"
                                self.emit("timeline_span_end", {"thread_id": tid, "span_id": live_chat_sid, "status": "ok"}, session_id=session_id)
                                self.emit(
                                    "timeline_span_start",
                                    {
                                        "thread_id": tid,
                                        "span_id": live_out_sid,
                                        "agent_id": "main",
                                        "lane_kind": "agent",
                                        "track": "output",
                                        "label": f"Reply R{round_idx + 1} (streaming…)",
                                        "start_ms": round(turn_base_ms + round_first_content_ms, 2),
                                    },
                                    session_id=session_id,
                                )
                            self.perf.update_stream(stream_req_id, tokens=stream_tok_chunks)
                            shown = call_filter.feed(delta_txt)
                            if shown:
                                if not content_acc and shown_rounds:
                                    yield ("content", {"delta": "\n\n"})
                                content_acc.append(shown)
                                yield ("content", {"delta": shown})
                        elif etype == "tool_calls" and enable_tools:
                            native_calls.extend(ev.get("tool_calls") or [])
                        elif etype == "done":
                            round_stats = dict(ev)
                            last_stats = round_stats
                            ended_rounds.append(round_stats)
                            stream_finished = True
                            ev_ttft_val = float(ev.get("ttft_ms") or 0.0)
                            if use_native_kv and ev_ttft_val > 0.0:
                                with self._lock:
                                    last_kv = self._last_kvlink_sample
                                if last_kv is not None and int(last_kv.get("rev") or -1) == pinned_bus_rev:
                                    self.perf.attach_kvlink_ttft(last_kv, ev_ttft_val)
                            self.perf.finish_stream(
                                stream_req_id,
                                turn_id=turn_id,
                                prompt_tokens=int(ev.get("prompt_tokens") or mount_info.get("total_tokens") or 0),
                                completion_tokens=int(ev.get("completion_tokens") or stream_tok_chunks),
                                ttft_ms=ev_ttft_val,
                                elapsed_ms=(time.perf_counter() - t_stream_start) * 1000.0,
                                decode_tps=float(ev.get("decode_tps") or 0.0),
                                max_tokens=eff_max_tokens,
                                label=stream_label,
                            )
                except BrokeOff as exc:
                    broke = exc
                    round_stats = {"finish_reason": "broke_off"}
                finally:
                    stream.close()  # ends the requests on the server too, also after "stop"
                    if not stream_finished:
                        self.perf.abort_stream(stream_req_id)
                if stopping.stopped() and not stream_finished:
                    cancelled, broke = True, None

                if cancelled:
                    self.emit("timeline_span_end", {"thread_id": tid, "span_id": live_chat_sid, "status": "cancelled"}, session_id=session_id)
                    if live_out_sid:
                        self.emit("timeline_span_end", {"thread_id": tid, "span_id": live_out_sid, "status": "cancelled"}, session_id=session_id)
                    break

                r_elapsed_ms = round((time.perf_counter() - t_stream_start) * 1000.0, 2)
                r_end_ms = round((time.perf_counter() - t_chat_wall0) * 1000.0, 2)
                r_think_end_ms = (
                    round_first_content_ms
                    if (round_first_content_ms is not None and round_think_chunks > 0)
                    else r_end_ms
                )
                round_mounted_ids = (
                    [b["id"] for b in cur_bricks if b.get("id")]
                    if use_native_kv
                    else []
                )
                round_tombstones = 0
                if use_native_kv:
                    round_tombstones = len(self.t3_tombstones)
                    if self.active_memory_core is not None:
                        round_tombstones += sum(
                            1 for ev in self.active_memory_core.history.events if getattr(ev, "tainted", False)
                        )
                est_msg_prompt_tokens = sum(estimate_tokens(str(m.get("content") or "")) for m in messages)
                norm_rr = normalize_model_round_receipt(
                    round_index=round_idx + 1,
                    stats=round_stats,
                    context_mode=eff_mode,
                    bricks_mounted=round_mounted_ids,
                    tombstones_applied=round_tombstones,
                    fallback_prompt_tokens=int(mount_info.get("total_tokens") or est_msg_prompt_tokens),
                    fallback_completion_tokens=stream_tok_chunks,
                    fallback_think_tokens=round_think_chunks,
                    fallback_total_ms=r_elapsed_ms,
                    compose_ms=float(mount_info.get("compose_ms") or 0.0),
                    extra={
                        "think_start_ms": r_start_ms,
                        "think_end_ms": r_think_end_ms,
                        "reply_start_ms": round_first_content_ms,
                        "reply_end_ms": r_end_ms,
                        "content_tokens": int(round_stats.get("completion_tokens") or stream_tok_chunks),
                        "p_loop": round_stats.get("p_loop"),
                        "p_loop_series": round_p_loop_series[-32:] if round_p_loop_series else None,
                        "h_top20": round_stats.get("h_top20"),
                    },
                )
                chat_round_timings.append(norm_rr)
                span_status = "error" if broke else "ok"
                self.emit("timeline_span_end", {"thread_id": tid, "span_id": live_chat_sid, "status": span_status}, session_id=session_id)
                if live_out_sid:
                    self.emit("timeline_span_end", {"thread_id": tid, "span_id": live_out_sid, "status": span_status}, session_id=session_id)

                if broke:  # what was written stays, with the reason; no tool call of half an answer runs
                    rest = call_filter.flush()
                    tail = f"{rest}\n\n{broke}" if content_acc or rest else str(broke)
                    if not content_acc and shown_rounds:
                        yield ("content", {"delta": "\n\n"})
                    content_acc.append(tail)
                    yield ("content", {"delta": tail})
                    calls, last_round, unread, ask_again = [], True, [], False
                else:
                    tail = call_filter.flush()
                    calls = call_filter.calls + [
                        {"name": str(c.get("name")), "arguments": dict(c.get("arguments") or {})} for c in native_calls if c.get("name")
                    ]
                    calls = list({json.dumps(c, sort_keys=True): c for c in calls}.values())
                    not_run = call_filter.not_kept + max(0, len(calls) - written_calls.MOST_CALLS)
                    calls = calls[:written_calls.MOST_CALLS]
                    last_round = bool(why_last) or most_rounds is not None and round_idx + 1 >= most_rounds
                    unread, empty = list(call_filter.errors), not "".join([*content_acc, tail]).strip()
                    if empty and not calls and not unread and written_calls.holds_a_call("".join(think_acc[think_from:])):
                        unread = [written_calls.IN_THINKING]
                    own, asked_before = {written_calls.OWN_FORM, written_calls.MADE_UP} & set(unread), own_form
                    own_form = bool(own) or own_form
                    if enable_tools and not calls and not unread and not only_said and written_calls.only_said("".join([*content_acc, tail])):
                        unread, only_said = [written_calls.ONLY_SAID], True  # asked for once in an answer: it may be meant as it stands
                    ask_again = bool(unread) and not calls and not last_round and not round_stats.get("cutoff") and not (own and asked_before)
                    if not enable_tools and (calls or unread):
                        tail += ("" if empty else "\n\n") + written_calls.TOOLS_OFF
                    elif last_round and (calls or unread or why_last and empty):
                        tail += f"\n\n(Stopped: {last_step.WHY[why_last or last_step.ROUNDS]}.{' The last tool call was not run.' if calls or unread else ''})"
                    elif unread and not calls and not ask_again:
                        tail += ("\n\n" if content_acc or tail else "") + written_calls.NOT_SHOWN
                    if unread:
                        unreadable += 1
                        yield ("tool_parse_error", {"round": round_idx + 1, "errors": unread, "will_retry": ask_again or bool(calls) and not last_round})
                    if tail:
                        content_acc.append(tail)
                        yield ("content", {"delta": tail})

                full_content = "".join(content_acc)
                if full_content.strip():
                    shown_rounds.append(full_content)
                content_acc = []
                final_answer = full_content if full_content.strip() else "\n\n".join(shown_rounds)

                if ask_again:
                    unreadable_in_a_row += 1
                    tool_transcript += f"\n\n[{written_calls.for_the_model(unread)}]\n"
                    if unreadable_in_a_row > MOST_REFUSALS:
                        why_last = last_step.UNREADABLE
                    elif most_rounds is not None and round_idx + 2 >= most_rounds:
                        why_last = last_step.ROUNDS
                    continue
                if calls and not last_round:
                    unreadable_in_a_row = 0
                    self.step_ms.append(float(norm_rr.get("total_ms") or 0.0))
                    for tc in calls:
                        tname = str(tc["name"])
                        targs = names_meant(tc.get("arguments"), self.workspace_root, PATH_ARGUMENTS)
                        stopping.check()
                        yield ("tool_call", {"name": tname, "arguments": targs})
                        stopping.check()
                        refusal = None
                        if not self._is_chat_tool(tname):
                            refusal = ("unknown_tool", f"Unknown tool: {tname}. This chat reads files, with read_workspace_file, list_workspace_files and grep_code, but changes none and runs no commands.")
                        elif is_ephemeral and not self._runs_in_incognito(tname, targs):
                            refusal = ("blocked_incognito", f"{tname} keeps state, so it does not run in an incognito turn.")
                        if refusal:
                            tres = {"ok": False, "status": refusal[0], "tool_name": tname, "error": refusal[1]}
                        else:
                            with self._chat_scope(tid, is_ephemeral):
                                tres = (
                                    self._read_with_agents_tool(tname, targs, chat_view) if tname in _AGENTS_READERS
                                    else self.dispatch_tool_call(tname, targs, actor="agent", view=chat_view)
                                )
                        if not tres.get("ok"):
                            stopping.check()  # its question to the person was open, or it was left behind
                        elif use_native_kv and not is_ephemeral and tname in fetched.READERS:
                            with self._chat_scope(tid, is_ephemeral):
                                tres = fetched.instead_of_text(self, tname, targs, tres, chat_view, found_files)
                        tool_calls_log.append({"name": tname, "arguments": targs, "result": tres})
                        read_now = self.in_the_project(files_read_by(tname, targs, tres.get("result"))) if tres.get("ok") else set()
                        found_files |= read_now
                        if not is_ephemeral:
                            self._know_again(read_now)
                        yield ("tool_result", tres)

                        ttl = self.guardrails.get_default_tool_ttl()
                        raw_payload = tres.get("result") if tres.get("ok") else {"error": tres.get("error")}
                        # Keep T3 brick concise for catalog.query (avoid dumping huge coverage objects)
                        if tname == "catalog.query" and isinstance(raw_payload, dict) and "rows" in raw_payload:
                            concise = {
                                "plan": raw_payload.get("plan"),
                                "total": raw_payload.get("total"),
                                "rows": list(raw_payload.get("rows") or []),
                                "mapped_receipts": (raw_payload.get("coverage") or {}).get("mapped_count"),
                            }
                            t_summary = json.dumps(with_shown_names(concise), ensure_ascii=False)
                        elif tname == "mem.search" and isinstance(raw_payload, dict) and "hits" in raw_payload:
                            concise = {
                                "query": raw_payload.get("query"),
                                "scope": raw_payload.get("scope"),
                                "hops": raw_payload.get("hops"),
                                "elapsed_ms": raw_payload.get("elapsed_ms"),
                                **by_search.how_many(raw_payload),
                                "hits": [
                                    {
                                        "path": h.get("path"),
                                        "score": h.get("score"),
                                        "lines": f"{h.get('line_start')}-{h.get('line_end')}",
                                        "symbols": h.get("matched_symbols") or [],
                                        "channels": list((h.get("rrf_breakdown") or {}).keys()),
                                        "snippet": h.get("snippet"),
                                    }
                                    for h in (raw_payload.get("hits") or [])
                                ],
                            }
                            if raw_payload.get("note"):
                                concise["note"] = raw_payload["note"]
                            t_summary = json.dumps(with_shown_names(concise), ensure_ascii=False)
                        else:
                            t_summary = json.dumps(with_shown_names(raw_payload), ensure_ascii=False)

                        if use_native_kv and self._adapter_holds_kv() and not is_ephemeral and not refusal and fetched.goes_as_text(tname, targs, tres):
                            tool_transcript += fetched.as_text(tname, targs, tres)
                            read_files |= read_now - self.loaded_files(chat_view)
                            continue
                        # Stored bricks only for a kept turn's own data; anything else lives in this request's prompt.
                        if not use_native_kv or is_ephemeral or refusal or self._is_ui_tool(tname):
                            tool_transcript += (
                                f"\n\n### TOOL RESULT: {tname}\nArgs: {json.dumps(targs)}\nResult: {t_summary}\n"
                            )
                            read_files |= read_now
                            continue

                        t3_ent, superseded = self.graph.register_tool_brick(
                            tool_name=tname,
                            title=f"{tname} output",
                            content=f"### TOOL: {tname}\nArgs: {json.dumps(targs)}\nResult: {t_summary}\n",
                            ttl_turns=ttl,
                            arguments={**targs, "__thread__": tid},
                            meta={"thread_id": tid, "from_files": sorted(read_now)},
                        )
                        with self._lock:
                            for sup in superseded:
                                sid = sup["id"]
                                self.t3_tombstones.append(sup["tombstone"])
                                old_b = next((b for b in self.active_bricks if b["id"] == sid), None)
                                if old_b:
                                    self.active_bricks = [b for b in self.active_bricks if b["id"] != sid]
                                    old_b["tier"] = "T4"
                                    old_b["residency"] = "TEXT_ONLY"
                                    self.vault_bricks[sid] = old_b
                            self.active_bricks.append({
                                "id": t3_ent["id"],
                                "entity_id": t3_ent["id"],
                                "title": t3_ent["title"],
                                "file": None,
                                "tier": "T3",
                                "kind": "tool_output",
                                "residency": "TEXT_ONLY",
                                "rev": 1,
                                "pinned": False,
                                "tokens": max(64, estimate_tokens(t3_ent["content"] or "")),
                                "content": t3_ent["content"],
                                "ttl_turns": t3_ent["ttl_turns"],
                                "age_turns": 0,
                                "tool_name": tname,
                                "thread_id": tid,
                                "from_files": sorted(read_now),
                            })
                            self.active_bricks = self._order_bricks_by_laws(self.active_bricks)
                            self.bus_revision += 1
                        if superseded:
                            self._save_persisted_vault()
                        for sup in superseded:
                            self.adapter.evict_brick(sup["id"])
                        # Mythos 5.2 deduplication fix: tool result lives ONCE in the mounted T3 brick;
                        # only append a compact pointer in `tool_transcript` (zero duplicate payload!).
                        tool_transcript += (
                            f"\n\n[Tool Executed: {tname} -> mounted as T3 brick `{t3_ent['id']}` (ttl={ttl}). "
                            "Use the mounted T3 brick content above to continue answering the user request cleanly.]\n"
                        )
                    if not_run:
                        tool_transcript += f"\n\n[{not_run} more tool calls of that reply were not run: one reply can have {written_calls.MOST_CALLS}. Make them again if you still need them.]\n"
                    if unread:
                        tool_transcript += f"\n\n[{written_calls.for_the_model(unread, ran=len(calls))}]\n"
                    new = tool_calls_log[-len(calls):]
                    if repeats.again((t["name"], t["arguments"], t["result"].get("result") or t["result"].get("error")) for t in new):
                        why_last = last_step.SAME
                    elif most_rounds is not None and round_idx + 2 >= most_rounds:
                        why_last = last_step.ROUNDS
                    elif most := self._most_to_send(active_adapter, health):
                        sends = est_msg_prompt_tokens + int(mount_info.get("total_tokens") or 0) + estimate_tokens(json.dumps([t["result"] for t in new], default=str)) + fetched.tokens_of(new)
                        if sends > most * 3 // 4:  # a quarter is for what this round and the next one bring
                            why_last = last_step.ROOM
                            if sends > most and not use_native_kv:
                                tool_transcript = f"\n\n[The first tool results are left out: there is no room for them.]\n{tool_transcript[4 * (sends - most):]}"
                    continue
                break
        except Exception as exc:
            if not stopping.stopped():
                if is_ephemeral or tid not in self.threads or not (tool_calls_log or shown_rounds or "".join(content_acc).strip()):
                    raise
                broken = exc  # below the turn is kept with what was said and done, and then whoever asked hears of the error
                end = f"(An error ended this answer: {(' '.join(str(exc).split()) or type(exc).__name__).rstrip('.')}. Ask again, or say \"go on\".)"
                final_answer = "\n\n".join(filter(str.strip, [*shown_rounds, "".join(content_acc), end]))
            cancelled = broken is None  # Stop has ended what was waited for
            self.perf.abort_stream(stream_req_id)
            self.emit("timeline_span_end", {"thread_id": tid, "span_id": live_chat_sid, "status": "cancelled"}, session_id=session_id)
        finally:
            self.time_machine.end_active_turn_ms(tid)
            with self._lock:
                self._pinned_generations.pop(gen_id, None)
                self._asking.discard(gen_id)
                self._needed_now.pop(gen_id, None)
                self._too_much.pop(gen_id, None)
            self.on_save.ring()
            if use_native_kv:
                self._arm_front_refresh()

        if cancelled and stopping.stopped():  # by the person: what was written so far is kept as a turn
            final_answer = "\n\n".join(filter(str.strip, [*shown_rounds, "".join(content_acc)]))
        elif cancelled:
            reason = str(scope.metadata.get("cancel_reason") or "cancelled") if scope else "cancelled"
            yield ("cancelled", {
                "session_id": scope.session_id if scope else None,
                "thread_id": tid,
                "turn_id": turn_id,
                "context_mode": eff_mode,
                "reason": reason,
            })
            yield ("done", {
                "ok": False,
                "cancelled": True,
                "session_id": scope.session_id if scope else None,
                "thread_id": tid,
                "turn_id": turn_id,
                "context_mode": eff_mode,
            })
            return

        # Advance Ephemeral T3 TTL at user turn end and evict expired bricks to T4 Vault (KV-OS mode only)
        expired_t3: list[str] = []
        if use_native_kv and not is_ephemeral:
            expired_t3 = self.graph.advance_turn_ttl()
            if expired_t3:
                with self._lock:
                    for eid in expired_t3:
                        old_b = next((b for b in self.active_bricks if b["id"] == eid), None)
                        if old_b:
                            self.active_bricks = [b for b in self.active_bricks if b["id"] != eid]
                            old_b["tier"] = "T4"
                            old_b["residency"] = "TEXT_ONLY"
                            self.vault_bricks[eid] = old_b
                    for b in self.active_bricks:
                        if b.get("tier") == "T3":
                            ent = self.graph.get_entity(b["id"])
                            if ent:
                                b["age_turns"] = ent.get("age_turns", b.get("age_turns", 0))
                    self.bus_revision += 1
                self._save_persisted_vault()
                for eid in expired_t3:
                    self.adapter.evict_brick(eid)
                self.emit("ttl_evicted", {"evicted_ids": expired_t3}, session_id=session_id)

        last_rr = chat_round_timings[-1] if chat_round_timings else {}
        agg_cached = aggregate_cached_tokens(chat_round_timings)
        if agg_cached is None:
            agg_cached = extract_cached_tokens(last_stats)
        turn_total_ms = round((time.perf_counter() - t_chat_wall0) * 1000.0, 2)
        if last_rr.get("total_ms") and len(chat_round_timings) == 1:
            turn_total_ms = max(turn_total_ms, float(last_rr["total_ms"]))
        eff_tok_per_s = float(
            last_rr.get("tok_per_s")
            if last_rr.get("tok_per_s") is not None
            else (last_stats.get("tok_per_s") or last_stats.get("decode_tps") or 0.0)
        )
        eff_bricks_mounted = (
            [b["id"] for b in self.active_bricks if not self._is_other_threads_brick(b, tid)]
            if use_native_kv
            else []
        )
        eff_tombstones_applied = int(last_rr.get("tombstones_applied") or 0)
        turn_cfg_overrides: dict[str, Any] = {}
        if max_tokens is not None:
            turn_cfg_overrides["max_tokens"] = int(max_tokens)
        if context_mode is not None:
            turn_cfg_overrides["context_mode"] = str(context_mode)
        config_receipt = self.get_effective_config(
            session_id=scope.session_id if scope is not None else None,
            request_overrides=turn_cfg_overrides,
            prompt_tokens_est=int(
                last_rr.get("prompt_tokens", last_stats.get("prompt_tokens", last_round_mount_info.get("total_tokens", 0))) or 0
            ),
        )
        receipt = {
            "turn_id": turn_id,
            "session_id": scope.session_id if scope is not None else self._default_session_id,
            "context_mode": eff_mode,
            "native_kv_bypassed": not use_native_kv,
            "bus_revision": last_round_mount_info.get("bus_revision", self.bus_revision),
            "ttft_ms": last_rr.get("ttft_ms", last_stats.get("ttft_ms", 0.0)),
            "compose_ms": last_round_mount_info.get("compose_ms", 0.0) if use_native_kv else 0.0,
            "compose_mode": last_round_mount_info.get("compose_mode") if use_native_kv else None,
            "total_ms": turn_total_ms,
            "prompt_tokens": last_rr.get("prompt_tokens", last_stats.get("prompt_tokens", last_round_mount_info.get("total_tokens", 0))),
            "cached_tokens": agg_cached,
            "completion_tokens": last_rr.get("completion_tokens", last_stats.get("completion_tokens", 0)),
            "think_tokens": last_rr.get("think_tokens", last_stats.get("think_tokens", 0)),
            "decode_tps": eff_tok_per_s,
            "tok_per_s": eff_tok_per_s,
            "wall_s": last_stats.get("wall_s", round(turn_total_ms / 1000.0, 3)),
            "cutoff": bool(last_stats.get("cutoff", False)),
            "closed_think": not bool(last_stats.get("cutoff", False)),
            "max_tokens": eff_max_tokens,
            "model_id": model_id,
            "lane_id": lane_id,
            "soul_preset_override": soul_preset,
            "backend_url_override": ephemeral_backend_url,
            "retcon_excised_count": eff_tombstones_applied,
            "dpo_scale": last_stats.get("dpo_scale", self.runtime_params.get("dpo_scale", DEFAULT_DPO_SCALE)),
            "dpo_scale_mode": last_stats.get("dpo_scale_mode", self.get_runtime_params().get("dpo_scale_mode")),
            "kvlink_loop": last_stats.get("kvlink_loop"),
            "p_loop": last_stats.get("p_loop"),
            "h_top20": last_stats.get("h_top20"),
            "nudge_close_think": last_stats.get("nudge_close_think"),
            "wait_governor_applied": int(last_stats.get("wait_governor_applied") or 0),
            "wait_governor_spared_high_conf": int(last_stats.get("wait_governor_spared_high_conf") or 0),
            "phase1_nov8_hits": int(last_stats.get("phase1_nov8_hits") or 0),
            "phase1_nov8_window": int(last_stats.get("phase1_nov8_window") or 12),
            "loop_breaker_mode": last_stats.get("loop_breaker_mode", self.runtime_params.get("loop_breaker_mode", DEFAULT_LOOP_BREAKER_MODE)),
            "mounted_bricks": eff_bricks_mounted,
            "bricks_mounted": eff_bricks_mounted,
            "tombstones_applied": eff_tombstones_applied,
            "round_receipts": list(chat_round_timings),
            "tool_calls": tool_calls_log,
            "behind": sorted(rests_on),
            "ttl_evicted": expired_t3,
            "config_receipt": config_receipt,
            "ephemeral": is_ephemeral,
            "persisted": not is_ephemeral,
            **({"files_found": {k: v for k, v in found.items() if k != "next"}} if found else {}),
            **({"second_reader": second_note} if second_note else {}),
            **({"answered_by": cloud_chat.receipt(answerer, ended_rounds, composed, read_files)} if answerer is not None else {}),
            **({"broke_off": str(broke or broken)} if broke or broken else {}),
            **({"last_step": why_last} if why_last else {}),
            **({"unreadable_calls": unreadable} if unreadable else {}),
            **({"stopped": stopping.mark(_files_changed_by(tool_calls_log))} if cancelled else {}),
            **({"without": without} if without else {}),
        }
        thinking_txt = "".join(think_acc)
        world_inputs = self._capture_world_inputs_snapshot(w0_before=w0_before, context_mode=eff_mode)
        with self._lock:
            turn_index = len(self.threads.get(tid, {}).get("turns") or [])
            parent_fid = self.threads[tid]["turns"][-1]["id"] if (tid in self.threads and self.threads[tid]["turns"]) else None
        turn_record = {
            "id": turn_id,
            "user": cleaned_msg,
            "assistant": final_answer,
            "paged_out": bool(eff_auto_page) and not is_ephemeral,
            "has_thinking": bool(thinking_txt),
            "turn_index": None if is_ephemeral else turn_index,
            "kind": "chat",
            "context_mode": eff_mode,
            "ephemeral": is_ephemeral,
            "persisted": not is_ephemeral,
            "frame_summary": {
                "n_bricks": len(world_inputs.get("bricks") or []) if use_native_kv else 0,
                "brick_tokens": sum(int(b.get("tokens") or 0) for b in (world_inputs.get("bricks") or [])) if use_native_kv else 0,
                "w0_rev": int((world_inputs.get("w0_after") or {}).get("revision") or 0),
                "w0_changed": bool((world_inputs.get("w0_diff") or {}).get("changed")),
                "n_tools": len(tool_calls_log),
            },
            "receipt": receipt,
            "ts": round(time.time(), 3),
        }
        if not is_ephemeral:
            with self._lock:
                if tid not in self.threads:
                    raise RuntimeError(DELETED_MEANWHILE)
                self.threads[tid]["turns"].append(turn_record)
                self.threads[tid]["updated_at"] = turn_record["ts"]
            self._persist_thread_context(tid)
            tm_res = self.time_machine.record_turn_frame(
                thread_id=tid,
                turn_record=turn_record,
                turn_index=turn_index,
                kind="chat",
                thinking_text=thinking_txt,
                world_inputs=world_inputs,
                tool_events=tool_calls_log,
                parent_frame_id=parent_fid,
                base_ms=turn_base_ms,
                round_timings=chat_round_timings,
            )
            turn_record["frame_summary"]["git_tree_oid"] = tm_res.get("git_tree_oid")
            self.record.ends(noted, turn_record, tools=tool_calls_log, room=int(health.get("max_model_len") or 0))
        self.emit("timeline_span_end", {"thread_id": tid, "frame_id": turn_id, "reason": "chat_turn_done", "ephemeral": is_ephemeral}, session_id=session_id)
        if cancelled:
            self.emit("state_sync", {"reason": "answer_stopped", "thread_id": tid}, session_id=session_id)
        if broken is not None:
            self.emit("state_sync", {"reason": "answer_broken", "thread_id": tid}, session_id=session_id)
            raise broken

        with without_process_search():  # after an answer too: eight of them end while the next ones are prepared
            vram_map = self.adapter.vram_map() if use_native_kv else {}
        yield ("done", {
            "ok": broke is None and not cancelled,
            "ephemeral": is_ephemeral,
            "persisted": not is_ephemeral,
            "turn": turn_record,
            "receipt": receipt,
            "vram_map": vram_map,
        })

    # ------------------------------------------------------------------
    # Multi-View Split Swarm Planner, Concurrent Fan-Out & Promotion
    # ------------------------------------------------------------------

    def _allowed_non_t0_active_bricks(
        self,
        actor: str = "agent",
        view: Optional[CallerView] = None,
    ) -> list[dict[str, Any]]:
        """Return currently mounted non-T0 bricks strictly filtered by `CallerView`."""
        eff_view = self.resolve_view(view, actor=actor)
        with self._lock:
            candidates = [
                copy.deepcopy(b)
                for b in self.active_bricks
                if b.get("tier") != "T0" and b.get("id") != "t0_repo_anchor"
            ]
        return self.filter_bricks_for_view(candidates, eff_view, include_auto_t0=False)

    def _is_brick_allowed_for_swarm(
        self,
        b: Mapping[str, Any],
        extra_deny: Sequence[str] = (),
        view: Optional[CallerView] = None,
    ) -> bool:
        if b.get("tier") == "T0" and (b.get("auto_generated") or b.get("id") == "t0_repo_anchor"):
            return False
        if self._is_other_threads_brick(b):
            return False
        base = view if view is not None else CallerView(principal="agent", view_id="swarm")
        if extra_deny:
            merged_tags = tuple(dict.fromkeys([*base.extra_deny_tags, *(str(t) for t in extra_deny if str(t))]))
            base = CallerView(
                principal=base.principal,
                view_id=base.view_id,
                horizon_rank=base.horizon_rank,
                extra_deny_tags=merged_tags,
                strip_summaries=base.strip_summaries,
            )
        eff_view = self.resolve_view(base)
        rel_file = b.get("file") or b.get("source_file")
        ent = self.graph.get_entity(str(b["id"])) or {
            "id": str(b["id"]),
            "uri": f"file://{rel_file}" if rel_file else "",
            "tags": list(b.get("tags") or []),
            "meta": dict(b.get("meta") or {}),
        }
        return self.is_entity_visible_in_view(ent, eff_view, content=b.get("content"))

    def _brick_meta_value(self, b: Mapping[str, Any], key: str) -> Any:
        ent = self.graph.get_entity(str(b.get("id") or ""))
        if ent and isinstance(ent.get("meta"), Mapping) and key in ent["meta"]:
            return ent["meta"][key]
        if isinstance(b.get("meta"), Mapping) and key in b["meta"]:
            return b["meta"][key]
        rel = b.get("file") or b.get("source_file")
        if rel:
            fm = self._read_frontmatter_head(str(rel), content=b.get("content"))
            if key in fm:
                return fm[key]
        return None

    def _sort_bricks_by_mode(self, bricks: Sequence[dict[str, Any]], sort_mode: str = "default") -> list[dict[str, Any]]:
        mode = str(sort_mode or "default").strip().lower()
        items = list(bricks)
        if mode == "story_time":
            def _st_key(b: Mapping[str, Any]) -> tuple[int, float, str, int, str]:
                raw_st = self._brick_meta_value(b, "story_time")
                rank = self.resolve_item_rank(
                    rel_posix=b.get("file") or b.get("source_file"),
                    entity=self.graph.get_entity(str(b.get("id") or "")),
                    content=b.get("content"),
                )
                r_fallback = rank if rank is not None else 999_999
                path_key = str(b.get("file") or b.get("title") or b.get("id") or "")
                if raw_st is not None and str(raw_st).strip():
                    s_val = str(raw_st).strip()
                    try:
                        return (0, float(s_val), "", r_fallback, path_key)
                    except ValueError:
                        return (1, 0.0, s_val.lower(), r_fallback, path_key)
                return (2, float(r_fallback), "", r_fallback, path_key)
            items.sort(key=_st_key)
            return items
        if mode == "telling":
            def _tell_key(b: Mapping[str, Any]) -> tuple[int, str]:
                rank = self.resolve_item_rank(
                    rel_posix=b.get("file") or b.get("source_file"),
                    entity=self.graph.get_entity(str(b.get("id") or "")),
                    content=b.get("content"),
                )
                return (rank if rank is not None else 999_999, str(b.get("file") or b.get("title") or b.get("id") or ""))
            items.sort(key=_tell_key)
            return items
        return items

    @staticmethod
    def _rank_bricks_by_signal(bricks: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        """Rank mounted bricks by signal strength: Hot T2 first, then pinned, then largest/most recent."""
        indexed = list(enumerate(bricks))
        indexed.sort(
            key=lambda pair: (
                0 if pair[1].get("tier") == "T2" else (1 if pair[1].get("pinned") else 2),
                -int(pair[1].get("tokens") or 0),
                -pair[0],
            )
        )
        return [b for _, b in indexed]

    def _make_swarm_lane_spec(
        self,
        lane_id: str,
        label: str,
        ordered_bricks: Sequence[dict[str, Any]],
        full_count: int,
        full_tokens: int,
        dpo_scale: float,
        *,
        view_horizon_rank: Optional[int] = None,
        strip_summaries: bool = False,
        sort_mode: str = "default",
        pov_filter: Optional[str] = None,
        lane_prompt_prefix: Optional[str] = None,
    ) -> dict[str, Any]:
        lane_tokens = sum(int(b.get("tokens") or 0) for b in ordered_bricks)
        trimmed_count = max(0, full_count - len(ordered_bricks))
        if full_tokens > 0 and lane_tokens < full_tokens:
            savings_pct = round(((full_tokens - lane_tokens) / float(full_tokens)) * 100.0, 1)
        else:
            savings_pct = 0.0
        est_compose_ms = round(0.25 + 0.08 * len(ordered_bricks), 2) if ordered_bricks else 0.0
        spec: dict[str, Any] = {
            "id": str(lane_id),
            "label": str(label),
            "brick_ids": [str(b["id"]) for b in ordered_bricks],
            "titles": [str(b.get("title") or b.get("file") or b["id"]) for b in ordered_bricks],
            "total_tokens": int(lane_tokens),
            "trimmed_count": int(trimmed_count),
            "token_savings_pct": float(savings_pct),
            "dpo_scale": validate_dpo_scale(dpo_scale),
            "est_compose_ms": est_compose_ms,
            "view_horizon_rank": int(view_horizon_rank) if view_horizon_rank is not None else None,
            "strip_summaries": bool(strip_summaries),
            "sort_mode": str(sort_mode or "default"),
            "pov_filter": str(pov_filter) if pov_filter else None,
        }
        if lane_prompt_prefix:
            spec["lane_prompt_prefix"] = str(lane_prompt_prefix)
        return spec

    def plan_swarm_views(
        self,
        preset: str = "full_plus_trim",
        custom_lanes: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> dict[str, Any]:
        """Build 2–4 clean parallel KV View lanes from currently mounted guardrail-allowed bricks."""
        preset_clean = str(preset or "full_plus_trim").strip().lower()
        valid_presets = ("full_plus_trim", "order_permutations", "dpo_ab", "editorial_critique", "custom")
        if preset_clean not in valid_presets:
            raise ValueError(f"Unsupported swarm preset: {preset!r} (expected one of {list(valid_presets)})")

        allowed = self._allowed_non_t0_active_bricks(actor="agent")
        full_count = len(allowed)
        full_tokens = sum(int(b.get("tokens") or 0) for b in allowed)
        ranked = self._rank_bricks_by_signal(allowed)
        default_dpo = float(self.runtime_params.get("dpo_scale", DEFAULT_DPO_SCALE))

        def _put_last(pool: Sequence[dict[str, Any]], target_id: str) -> list[dict[str, Any]]:
            others = [b for b in pool if b["id"] != target_id]
            target = next((b for b in pool if b["id"] == target_id), None)
            return others + ([target] if target is not None else [])

        lanes: list[dict[str, Any]] = []
        was_capped = False

        if preset_clean == "custom":
            raw_lanes = list(custom_lanes or [])
            if len(raw_lanes) > 4:
                raw_lanes = raw_lanes[:4]
                was_capped = True
            with self._lock:
                pool_by_id = {b["id"]: copy.deepcopy(b) for b in self.active_bricks}
                for vid, vb in self.vault_bricks.items():
                    pool_by_id.setdefault(vid, copy.deepcopy(vb))
            for idx, spec in enumerate(raw_lanes):
                if not isinstance(spec, Mapping):
                    continue
                lid = str(spec.get("id") or f"custom_{idx}")
                lbl = str(spec.get("label") or f"Custom View {idx + 1}")
                dpo = validate_dpo_scale(float(spec["dpo_scale"])) if spec.get("dpo_scale") is not None else default_dpo
                v_hr = _coerce_int_rank(spec.get("view_horizon_rank"))
                v_strip = bool(spec.get("strip_summaries", False))
                v_sort = str(spec.get("sort_mode") or "default").strip().lower()
                v_pov = str(spec.get("pov_filter") or "").strip() or None
                lane_view = self.resolve_view(
                    CallerView(principal="agent", view_id=lid, horizon_rank=v_hr, strip_summaries=v_strip)
                )
                seen_ids: set[str] = set()
                lane_bricks: list[dict[str, Any]] = []
                for bid in (spec.get("brick_ids") or []):
                    sbid = str(bid).strip()
                    if not sbid or sbid in seen_ids:
                        continue
                    b = pool_by_id.get(sbid)
                    if b is None or b.get("tier") == "T0" or b.get("id") == "t0_repo_anchor":
                        continue
                    if not self._is_brick_allowed_for_swarm(b, view=lane_view):
                        continue
                    if v_pov:
                        bpov = str(self._brick_meta_value(b, "pov") or "").strip().lower()
                        if bpov != v_pov.lower():
                            continue
                    seen_ids.add(sbid)
                    lane_bricks.append(b)
                if v_sort in ("story_time", "telling"):
                    lane_bricks = self._sort_bricks_by_mode(lane_bricks, sort_mode=v_sort)
                lanes.append(
                    self._make_swarm_lane_spec(
                        lid,
                        lbl,
                        lane_bricks,
                        full_count,
                        full_tokens,
                        dpo,
                        view_horizon_rank=lane_view.horizon_rank,
                        strip_summaries=lane_view.strip_summaries,
                        sort_mode=v_sort,
                        pov_filter=v_pov,
                        lane_prompt_prefix=spec.get("lane_prompt_prefix"),
                    )
                )

        elif full_count == 0:
            lanes = []

        elif preset_clean == "editorial_critique":
            # 3-lane critique over already-mounted bricks (zero redundant prefill!):
            # 1. Continuity Auditor (story_time order, omniscient within policy)
            # 2. POV Voice Coach (filtered to hot item's POV subset)
            # 3. Blind First Reader (capped at hot item's rank, fail-closed, strip_summaries=True)
            hot_brick = next((b for b in allowed if b.get("tier") == "T2"), ranked[0])
            hot_rank = self.resolve_item_rank(
                rel_posix=hot_brick.get("file") or hot_brick.get("source_file"),
                entity=self.graph.get_entity(str(hot_brick["id"])),
                content=hot_brick.get("content"),
            )
            if hot_rank is None:
                known_ranks = [
                    r for r in (
                        self.resolve_item_rank(
                            rel_posix=b.get("file") or b.get("source_file"),
                            entity=self.graph.get_entity(str(b["id"])),
                            content=b.get("content"),
                        )
                        for b in allowed
                    )
                    if r is not None
                ]
                hot_rank = max(known_ranks) if known_ranks else len(allowed)
            hot_pov_raw = self._brick_meta_value(hot_brick, "pov")
            hot_pov = str(hot_pov_raw).strip() if hot_pov_raw else None

            # Lane 1: Continuity Auditor (story_time chronological order)
            continuity_bricks = self._sort_bricks_by_mode(allowed, sort_mode="story_time")
            lanes.append(
                self._make_swarm_lane_spec(
                    "continuity_story_time",
                    "Continuity Auditor (Story-Time)",
                    continuity_bricks,
                    full_count,
                    full_tokens,
                    default_dpo,
                    view_horizon_rank=None,
                    strip_summaries=False,
                    sort_mode="story_time",
                    pov_filter=None,
                    lane_prompt_prefix=(
                        "You are the Continuity Auditor reviewing mounted documents in chronological story-time order. "
                        "Check factual, timeline, and world-state consistency."
                    ),
                )
            )

            # Lane 2: POV Voice Coach (subset matching active hot POV)
            if hot_pov:
                pov_subset = [
                    b for b in self._sort_bricks_by_mode(allowed, sort_mode="telling")
                    if str(self._brick_meta_value(b, "pov") or "").strip().lower() == hot_pov.lower()
                ]
            else:
                pov_subset = []
            if not pov_subset:
                pov_subset = _put_last(allowed, hot_brick["id"])
            lanes.append(
                self._make_swarm_lane_spec(
                    "pov_voice_coach",
                    f"POV Voice Coach ({hot_pov})" if hot_pov else "POV Voice Coach",
                    pov_subset,
                    full_count,
                    full_tokens,
                    default_dpo,
                    view_horizon_rank=None,
                    strip_summaries=False,
                    sort_mode="telling",
                    pov_filter=hot_pov,
                    lane_prompt_prefix=(
                        f"You are the POV Voice Coach focused exclusively on '{hot_pov or 'active'}' voice, interiority, and cadence."
                    ),
                )
            )

            # Lane 3: Blind First Reader (horizon_rank=hot_rank, fail-closed, strip_summaries=True)
            blind_view = self.resolve_view(
                CallerView(
                    principal="agent",
                    view_id="blind_first_reader",
                    horizon_rank=hot_rank,
                    strip_summaries=True,
                )
            )
            blind_bricks = self._sort_bricks_by_mode(
                self.filter_bricks_for_view(allowed, blind_view, include_auto_t0=False),
                sort_mode="telling",
            )
            lanes.append(
                self._make_swarm_lane_spec(
                    "blind_first_reader",
                    f"Blind First Reader (<= {blind_view.horizon_rank})",
                    blind_bricks,
                    full_count,
                    full_tokens,
                    default_dpo,
                    view_horizon_rank=blind_view.horizon_rank,
                    strip_summaries=True,
                    sort_mode="telling",
                    pov_filter=None,
                    lane_prompt_prefix=(
                        f"You are a blind first-time reader reading strictly up to position {blind_view.horizon_rank}. "
                        "You have ZERO knowledge of later material or author synopses. React honestly to pacing, tension, and predictions."
                    ),
                )
            )

        elif preset_clean == "full_plus_trim":
            # Phase A 4x4 Factorial Winner: v0_rank1_last, v1_rank2_last, v3_trim_top4
            v0 = _put_last(allowed, ranked[0]["id"])
            lanes.append(
                self._make_swarm_lane_spec(
                    "v0_rank1_last",
                    f"Full · Rank-1 Last ({ranked[0].get('title', ranked[0]['id'])})",
                    v0,
                    full_count,
                    full_tokens,
                    default_dpo,
                )
            )
            if full_count >= 2:
                v1 = _put_last(allowed, ranked[1]["id"])
                lanes.append(
                    self._make_swarm_lane_spec(
                        "v1_rank2_last",
                        f"Full · Rank-2 Last ({ranked[1].get('title', ranked[1]['id'])})",
                        v1,
                        full_count,
                        full_tokens,
                        default_dpo,
                    )
                )
            top4_pool = ranked[: min(4, full_count)]
            v3 = _put_last(top4_pool, top4_pool[0]["id"])
            lanes.append(
                self._make_swarm_lane_spec(
                    "v3_trim_top4",
                    "Trim · Top-4 Signal",
                    v3,
                    full_count,
                    full_tokens,
                    default_dpo,
                )
            )

        elif preset_clean == "order_permutations":
            # Up to 4 distinct cyclic rotations so each candidate file gets the hot tail slot
            n_lanes = min(4, full_count)
            base_order = _put_last(allowed, ranked[0]["id"])
            n = len(base_order)
            for k in range(n_lanes):
                # Rotate left by k so different elements land at index -1
                if k == 0:
                    perm = list(base_order)
                else:
                    rot = k % n
                    perm = base_order[rot:] + base_order[:rot]
                tail_title = perm[-1].get("title") or perm[-1]["id"]
                lanes.append(
                    self._make_swarm_lane_spec(
                        f"perm_{k}_tail",
                        f"Perm {k + 1} · {tail_title} Last",
                        perm,
                        full_count,
                        full_tokens,
                        default_dpo,
                    )
                )

        elif preset_clean == "dpo_ab":
            # Gate-1 bit-exact DPO scale A/B sharing identical base KV prefix
            v0 = _put_last(allowed, ranked[0]["id"])
            lanes.append(
                self._make_swarm_lane_spec(
                    "dpo_base_000",
                    "DPO 0.00 (Base)",
                    v0,
                    full_count,
                    full_tokens,
                    0.0,
                )
            )
            lanes.append(
                self._make_swarm_lane_spec(
                    "dpo_cal_035",
                    "DPO 0.35 (Calibrated)",
                    v0,
                    full_count,
                    full_tokens,
                    0.35,
                )
            )

        return {
            "ok": True,
            "preset": preset_clean,
            "mounted_count": full_count,
            "total_mounted_tokens": full_tokens,
            "capped": was_capped,
            "lanes": lanes,
        }

    plan_swarm = plan_swarm_views

    def run_swarm_fanout(
        self,
        prompt: str,
        lanes: Sequence[Mapping[str, Any]],
        max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
        preset: str = "custom",
        model: Optional[str] = None,
    ) -> dict[str, Any]:
        """Run up to 4 KV View lanes concurrently with per-lane `CallerView` isolation and hard 64k max_tokens floor."""
        since = self.texts_so_far()
        clean_prompt = as_typed(prompt)
        if not clean_prompt:
            raise ValueError("Swarm prompt must be non-empty")
        lane_list = list(lanes or [])
        if not lane_list:
            raise ValueError("Swarm fanout requires at least 1 lane")
        if len(lane_list) > 4:
            raise ValueError(f"Swarm fanout supports at most 4 parallel lanes (got {len(lane_list)})")

        eff_max_tokens = enforce_thinking_max_tokens(max_tokens)
        health = self.adapter.health()
        if not health.get("live"):
            raise RuntimeError(f"Backend ({self.adapter.name}) offline: {health.get('error', 'unreachable')}")
        req_model = str(model or "").strip()
        if req_model and req_model.lower() != "auto":
            model_id = req_model
        else:
            model_id = str(health.get("model_id") or getattr(self.adapter, "default_model", None) or "qwen4")

        with self._lock:
            pool_by_id = {b["id"]: copy.deepcopy(b) for b in self.active_bricks}
            for vid, vb in self.vault_bricks.items():
                pool_by_id.setdefault(vid, copy.deepcopy(vb))
            base_non_t0_ids = [
                b["id"]
                for b in self._order_bricks_by_laws(list(self.active_bricks))
                if b.get("tier") != "T0" and b.get("id") != "t0_repo_anchor"
            ]
            default_dpo = float(self.runtime_params.get("dpo_scale", DEFAULT_DPO_SCALE))
            snap_rev = self.bus_revision

        caps = self.adapter.capabilities()
        supports_kv_extract = bool(
            caps.get("native_kv_bricks", False)
            or (hasattr(self.adapter, "extract_brick") and hasattr(self.adapter, "mount_bus"))
        )
        stable_primer = self._stable_calibration_primer()
        run_id = f"swarm_{uuid.uuid4().hex[:10]}"
        t_all0 = time.perf_counter()

        def _rel_ms() -> float:
            return round(max(0.0, (time.perf_counter() - t_all0) * 1000.0), 2)

        gantt_init = self.perf.begin_swarm_gantt(
            run_id=run_id,
            preset=str(preset or "custom"),
            lanes=lane_list,
        )
        for ln_row in gantt_init["lanes"]:
            self.emit(
                "swarm_lane_tick",
                {
                    "run_id": run_id,
                    "preset": str(preset or "custom"),
                    "lane_id": ln_row["lane_id"],
                    "label": ln_row["label"],
                    "phase": "queued",
                    "t_start_ms": 0.0,
                    "t_patch_end_ms": None,
                    "t_mount_end_ms": None,
                    "t_ttft_ms": None,
                    "t_done_ms": None,
                    "t_now_ms": 0.0,
                    "duration_ms": 0.0,
                    "tokens_generated": 0,
                    "tokens_reused": 0,
                    "tokens_recomputed": 0,
                    "patch_ms": 0.0,
                    "link_ms": 0.0,
                    "ttft_ms": 0.0,
                    "decode_tps": 0.0,
                    "is_straggler": False,
                    "median_duration_ms": 0.0,
                    "lane_count": len(lane_list),
                    "straggler_count": 0,
                    "error": None,
                },
            )

        # Inspect optional kwargs supported by adapter.stream_completion
        accepts_dpo = False
        accepts_profile = False
        try:
            sig_params = inspect.signature(self.adapter.stream_completion).parameters
            has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
            accepts_dpo = has_varkw or ("dpo_scale" in sig_params)
            accepts_profile = has_varkw or ("loop_detector_profile" in sig_params)
        except Exception:
            pass

        def _execute_lane(idx: int, spec: Mapping[str, Any]) -> dict[str, Any]:
            t_lane0 = time.perf_counter()
            t_start_ms = _rel_ms()
            t_patch_end_ms: Optional[float] = None
            t_mount_end_ms: Optional[float] = None
            t_ttft_ms: Optional[float] = None
            t_done_ms: Optional[float] = None
            tokens_reused = 0
            tokens_recomputed = 0
            patch_ms = 0.0
            kv_sample: Optional[dict[str, Any]] = None
            tok_chunks = 0

            lid = str(spec.get("id") or f"lane_{idx}")
            lbl = str(spec.get("label") or lid)
            lane_dpo = (
                validate_dpo_scale(float(spec["dpo_scale"]))
                if spec.get("dpo_scale") is not None
                else default_dpo
            )
            v_hr = _coerce_int_rank(spec.get("view_horizon_rank"))
            v_strip = bool(spec.get("strip_summaries", False))
            v_sort = str(spec.get("sort_mode") or "default").strip().lower()
            v_pov = str(spec.get("pov_filter") or "").strip() or None
            lane_prefix = str(spec.get("lane_prompt_prefix") or "").strip()

            # Build per-lane CallerView (zero global active_lens_id clobbering!)
            lane_view = self.model_view(  # not more than the open conversation may see
                view=CallerView(
                    principal="agent",
                    view_id=lid,
                    horizon_rank=v_hr,
                    strip_summaries=v_strip,
                )
            )

            raw_bids = [str(x).strip() for x in (spec.get("brick_ids") or []) if str(x).strip()]
            lane_bricks: list[dict[str, Any]] = []
            seen_ids: set[str] = set()
            for bid in raw_bids:
                if bid in seen_ids:
                    continue
                b = pool_by_id.get(bid)
                if b is None or b.get("tier") == "T0" or b.get("id") == "t0_repo_anchor":
                    continue
                if not self._is_brick_allowed_for_swarm(b, view=lane_view):
                    continue
                if v_pov:
                    bpov = str(self._brick_meta_value(b, "pov") or "").strip().lower()
                    if bpov != v_pov.lower():
                        continue
                seen_ids.add(bid)
                lane_bricks.append(copy.deepcopy(b))

            if v_sort in ("story_time", "telling"):
                lane_bricks = self._sort_bricks_by_mode(lane_bricks, sort_mode=v_sort)

            active_loop_prof = self.resolve_loop_detector_profile(lane_bricks)["active"]
            ckpt_id: Optional[str] = None
            compose_ms = 0.0
            mount_tokens = 0
            mount_pages = 0
            lane_brick0_text = ""

            try:
                if supports_kv_extract and lane_bricks:
                    tick = self.perf.update_swarm_lane(
                        run_id,
                        lid,
                        phase="patch",
                        t_now_ms=_rel_ms(),
                        t_start_ms=t_start_ms,
                    )
                    self.emit("swarm_lane_tick", tick)

                    mount_list: list[dict[str, Any]] = []
                    is_narrowed_lane = lane_view.horizon_rank is not None or lane_view.strip_summaries
                    shared_global_t0 = next(
                        (
                            b for b in pool_by_id.values()
                            if (b.get("tier") == "T0" or b.get("id") == "t0_repo_anchor")
                            and str(b.get("content") or "").strip() and self._slot0_visible(b, lane_view)
                        ),
                        None,
                    )
                    if not is_narrowed_lane and shared_global_t0 is not None:
                        # Reuse the exact shared Slot-0 T0 anchor so all non-narrowed swarm lanes share
                        # one primer hash (`p_hash`) with `sync_kv()` & sibling lanes -> instant KV brick reuse!
                        lane_brick0_text = str(shared_global_t0.get("content") or "")
                        mount_list.append(copy.deepcopy(shared_global_t0))
                    elif len(lane_bricks) >= 2:
                        pairs = [(b.get("file") or b.get("title") or b["id"], str(b.get("content") or "")) for b in lane_bricks]
                        anchor_txt = self._names_map(pairs)
                        if anchor_txt:
                            lane_brick0_text = anchor_txt
                            t0_tag = f"h{lane_view.horizon_rank}_s{int(lane_view.strip_summaries)}"
                            # Content-addressed ID & canonical title (no `{lid}`!) so identical narrowed views reuse KV bricks!
                            mount_list.append({
                                "id": f"t0_swarm_{t0_tag}_{_content_hash(anchor_txt)[:8]}",
                                "title": f"Swarm Anchor ({t0_tag})",
                                "tier": "T0",
                                "content": anchor_txt,
                            })
                    mount_list.extend(lane_bricks)
                    # Engine Law #10 + Horizon Isolation: extract non-T0 lane bricks behind THIS lane's
                    # Slot-0 T0 anchor (shared global T0 on non-narrowed views; isolated T0 on horizon-capped lanes!)
                    if mount_list and mount_list[0].get("tier") == "T0":
                        lane_primer = _format_brick_body(mount_list[0])
                    else:
                        lane_primer = self._stable_calibration_primer(view=lane_view)
                    lane_t0 = mount_list[0] if mount_list and mount_list[0].get("tier") == "T0" else None
                    lane_fronts, _ = self._plan_fronts(
                        [b for b in mount_list if b.get("tier") != "T0"], lane_primer,
                        None if is_narrowed_lane else lane_t0,  # a narrowed lane's own map is checked name by name
                        lane_view, remember=not is_narrowed_lane,
                    )
                    helios_ids: list[str] = []
                    extracted_slots: list[tuple[str, int, bool, bool]] = []
                    for mb in mount_list:
                        body = self._whole_pages(_format_brick_body(mb), STUDIO_SYS_PROMPT if mb.get("tier") == "T0" else None)
                        t_ex = time.perf_counter()
                        info = self.adapter.extract_brick(
                            brick_id=mb["id"],
                            body_text=body,
                            system_prompt=STUDIO_SYS_PROMPT,
                            primer_text=None if mb.get("tier") == "T0" else lane_fronts[str(mb["id"])][0],
                            model_id=model_id,
                        )
                        ex_wall_ms = (time.perf_counter() - t_ex) * 1000.0
                        mb_toks = int(info["tokens"])
                        mb_cached = bool(info.get("cached", False))
                        if mb_cached:
                            tokens_reused += mb_toks
                        else:
                            tokens_recomputed += mb_toks
                            patch_ms += ex_wall_ms
                        extracted_slots.append((mb["id"], mb_toks, mb_cached, mb.get("tier") == "T0"))
                        self.perf.record_indexing(
                            kind="extract",
                            brick_id=mb["id"],
                            label=str(mb.get("title") or mb.get("file") or mb["id"]),
                            n_tokens=mb_toks,
                            n_pages=int(info["pages"]),
                            elapsed_ms=ex_wall_ms,
                            cached=mb_cached,
                            provenance=str(info.get("tokens_provenance") or "measured"),
                        )
                        helios_ids.append(info["helios_brick_id"])

                    t_patch_end_ms = _rel_ms()
                    tick = self.perf.update_swarm_lane(
                        run_id,
                        lid,
                        phase="link",
                        t_now_ms=t_patch_end_ms,
                        t_start_ms=t_start_ms,
                        t_patch_end_ms=t_patch_end_ms,
                        tokens_reused=tokens_reused,
                        tokens_recomputed=tokens_recomputed,
                        patch_ms=patch_ms,
                    )
                    self.emit("swarm_lane_tick", tick)

                    t_mb = time.perf_counter()
                    mres = self.adapter.mount_bus(helios_ids, compose_mode=self._join_apart(helios_ids), gamma=0.65)
                    mb_wall_ms = (time.perf_counter() - t_mb) * 1000.0
                    raw_compose = float(mres.get("compose_ms") or 0.0)
                    compose_ms = raw_compose if raw_compose > 0.0 else mb_wall_ms
                    ckpt_id = mres.get("checkpoint_id")
                    mount_tokens = int(mres.get("total_tokens") or 0)
                    mount_pages = int(mres.get("total_pages") or 0)
                    t_mount_end_ms = _rel_ms()

                    # Compute edit_position_pct for this swarm lane relative to the active bus order
                    non_t0_slots = [(bid, toks, cch) for bid, toks, cch, is_t0 in extracted_slots if not is_t0]
                    t0_prefix_toks = sum(toks for _, toks, _, is_t0 in extracted_slots if is_t0)
                    denom_toks = max(mount_tokens, sum(toks for _, toks, _, _ in extracted_slots))
                    div_pos = 0
                    max_cmp = min(len(base_non_t0_ids), len(non_t0_slots))
                    while div_pos < max_cmp and base_non_t0_ids[div_pos] == non_t0_slots[div_pos][0]:
                        div_pos += 1
                    if div_pos < len(non_t0_slots):
                        lane_prefix_toks = t0_prefix_toks + sum(non_t0_slots[i][1] for i in range(div_pos))
                        lane_edit_pos = round((lane_prefix_toks / float(denom_toks)) * 100.0, 2) if denom_toks > 0 else 0.0
                        lane_edit_toks = sum(non_t0_slots[i][1] for i in range(div_pos, len(non_t0_slots)))
                    elif len(non_t0_slots) < len(base_non_t0_ids):
                        lane_prefix_toks = t0_prefix_toks + sum(toks for _, toks, _ in non_t0_slots)
                        lane_edit_pos = round((lane_prefix_toks / float(denom_toks)) * 100.0, 2) if denom_toks > 0 else 100.0
                        lane_edit_toks = tokens_recomputed
                    else:
                        lane_edit_pos = 100.0
                        lane_edit_toks = tokens_recomputed

                    kv_sample = self.perf.record_kvlink(
                        rev=snap_rev,
                        n_bricks=len(helios_ids),
                        total_tokens=mount_tokens,
                        total_pages=mount_pages,
                        compose_ms=compose_ms,
                        bytes_moved=mres.get("bytes_moved"),
                        read_ms=mres.get("read_ms"),
                        verify_ms=mres.get("verify_ms"),
                        upload_ms=mres.get("upload_ms"),
                        rope_shift_ms=mres.get("rope_shift_ms"),
                        deltanet_ms=mres.get("deltanet_ms"),
                        query_tail_ms=mres.get("query_tail_ms"),
                        ttft_ms=mres.get("ttft_ms"),
                        io_mode=mres.get("io_mode"),
                        brick_format=mres.get("brick_format"),
                        crc_verified=mres.get("crc_verified"),
                        identity_verified=mres.get("identity_verified"),
                        edit_position_pct=lane_edit_pos,
                        edit_tokens=lane_edit_toks,
                        backend_mode=getattr(self.adapter, "name", None),
                        provenance="measured" if raw_compose > 0.0 else "derived",
                    )
                else:
                    t_patch_end_ms = t_start_ms
                    t_mount_end_ms = t_start_ms

                tick = self.perf.update_swarm_lane(
                    run_id,
                    lid,
                    phase="ttft",
                    t_now_ms=_rel_ms(),
                    t_start_ms=t_start_ms,
                    t_patch_end_ms=t_patch_end_ms,
                    t_mount_end_ms=t_mount_end_ms,
                    tokens_reused=tokens_reused,
                    tokens_recomputed=tokens_recomputed,
                    patch_ms=patch_ms,
                    link_ms=compose_ms,
                )
                self.emit("swarm_lane_tick", tick)

                file_pairs = [(b.get("file") or b.get("title") or b["id"], str(b.get("content") or "")) for b in lane_bricks]
                binder = build_rich_join_table(file_pairs, min_files=2) if len(file_pairs) >= 2 else ""
                framing = f"\n### VIEW FRAMING\n{lane_prefix}\n" if lane_prefix else ""
                user_msg = f"\n{binder}{framing}\n### USER REQUEST\n{clean_prompt}"
                messages = [{"role": "user", "content": user_msg}]

                stream_req_id = f"{run_id}_{lid}"
                stream_label = f"swarm:{lbl[:36]}"
                t_st = time.perf_counter()
                self.perf.start_stream(stream_req_id, label=stream_label, max_tokens=eff_max_tokens)
                think_parts: list[str] = []
                content_parts: list[str] = []
                last_h20: Optional[float] = None
                last_p_loop: Optional[float] = None
                last_nudge: bool = False
                done_ev: dict[str, Any] = {}
                finished = False
                last_decode_tick_t = 0.0

                call_kwargs: dict[str, Any] = {
                    "model_id": model_id,
                    "messages": messages,
                    "checkpoint_id": ckpt_id,
                    "tail_only": bool(ckpt_id),
                    "max_tokens": eff_max_tokens,
                }
                if accepts_dpo:
                    call_kwargs["dpo_scale"] = lane_dpo
                if accepts_profile:
                    call_kwargs["loop_detector_profile"] = active_loop_prof

                try:
                    for ev in self.send_to_model(self.adapter, lane_view, [f for b in lane_bricks for f in _files_of(b)], since=since, **call_kwargs):
                        et = ev.get("type")
                        if et == "ttft":
                            if t_ttft_ms is None:
                                t_ttft_ms = _rel_ms()
                                last_decode_tick_t = time.perf_counter()
                                tick = self.perf.update_swarm_lane(
                                    run_id,
                                    lid,
                                    phase="decode",
                                    t_now_ms=t_ttft_ms,
                                    t_start_ms=t_start_ms,
                                    t_patch_end_ms=t_patch_end_ms,
                                    t_mount_end_ms=t_mount_end_ms,
                                    t_ttft_ms=t_ttft_ms,
                                    tokens_generated=tok_chunks,
                                    tokens_reused=tokens_reused,
                                    tokens_recomputed=tokens_recomputed,
                                    patch_ms=patch_ms,
                                    link_ms=compose_ms,
                                    ttft_ms=float(ev.get("ttft_ms") or 0.0),
                                )
                                self.emit("swarm_lane_tick", tick)
                        elif et == "think":
                            tok_chunks += 1
                            think_parts.append(str(ev.get("delta") or ""))
                            self.perf.update_stream(stream_req_id, tokens=tok_chunks)
                            now_p = time.perf_counter()
                            if t_ttft_ms is None:
                                t_ttft_ms = _rel_ms()
                                last_decode_tick_t = now_p
                                tick = self.perf.update_swarm_lane(
                                    run_id,
                                    lid,
                                    phase="decode",
                                    t_now_ms=t_ttft_ms,
                                    t_ttft_ms=t_ttft_ms,
                                    tokens_generated=tok_chunks,
                                    tokens_reused=tokens_reused,
                                    tokens_recomputed=tokens_recomputed,
                                    link_ms=compose_ms,
                                )
                                self.emit("swarm_lane_tick", tick)
                            elif (now_p - last_decode_tick_t) >= 0.15:
                                last_decode_tick_t = now_p
                                tick = self.perf.update_swarm_lane(
                                    run_id,
                                    lid,
                                    phase="decode",
                                    t_now_ms=_rel_ms(),
                                    tokens_generated=tok_chunks,
                                )
                                self.emit("swarm_lane_tick", tick)
                        elif et == "content":
                            tok_chunks += 1
                            content_parts.append(str(ev.get("delta") or ""))
                            self.perf.update_stream(stream_req_id, tokens=tok_chunks)
                            now_p = time.perf_counter()
                            if t_ttft_ms is None:
                                t_ttft_ms = _rel_ms()
                                last_decode_tick_t = now_p
                                tick = self.perf.update_swarm_lane(
                                    run_id,
                                    lid,
                                    phase="decode",
                                    t_now_ms=t_ttft_ms,
                                    t_ttft_ms=t_ttft_ms,
                                    tokens_generated=tok_chunks,
                                    tokens_reused=tokens_reused,
                                    tokens_recomputed=tokens_recomputed,
                                    link_ms=compose_ms,
                                )
                                self.emit("swarm_lane_tick", tick)
                            elif (now_p - last_decode_tick_t) >= 0.15:
                                last_decode_tick_t = now_p
                                tick = self.perf.update_swarm_lane(
                                    run_id,
                                    lid,
                                    phase="decode",
                                    t_now_ms=_rel_ms(),
                                    tokens_generated=tok_chunks,
                                )
                                self.emit("swarm_lane_tick", tick)
                        elif et == "entropy":
                            last_h20 = float(ev["h20"]) if ev.get("h20") is not None else last_h20
                        elif et == "loop_telemetry":
                            if ev.get("p_loop") is not None:
                                last_p_loop = float(ev["p_loop"])
                            if ev.get("nudge_close_think") or ev.get("triggered"):
                                last_nudge = True
                        elif et == "done":
                            done_ev = ev
                            if ev.get("p_loop") is not None:
                                last_p_loop = float(ev["p_loop"])
                            if ev.get("nudge_close_think"):
                                last_nudge = True
                            finished = True
                            ev_ttft = float(ev.get("ttft_ms") or 0.0)
                            ev_comp = int(ev.get("completion_tokens") or tok_chunks)
                            ev_tps = float(ev.get("decode_tps") or 0.0)
                            if kv_sample is not None and ev_ttft > 0.0:
                                self.perf.attach_kvlink_ttft(kv_sample, ev_ttft)
                            self.perf.finish_stream(
                                stream_req_id,
                                turn_id=f"{run_id}_{lid}",
                                prompt_tokens=int(ev.get("prompt_tokens") or mount_tokens),
                                completion_tokens=ev_comp,
                                ttft_ms=ev_ttft,
                                elapsed_ms=(time.perf_counter() - t_st) * 1000.0,
                                decode_tps=ev_tps,
                                max_tokens=eff_max_tokens,
                                label=stream_label,
                            )
                            t_done_ms = _rel_ms()
                            if t_ttft_ms is None:
                                t_ttft_ms = (
                                    min(t_done_ms, round((t_mount_end_ms or t_start_ms) + ev_ttft, 2))
                                    if ev_ttft > 0.0
                                    else t_done_ms
                                )
                            tick = self.perf.update_swarm_lane(
                                run_id,
                                lid,
                                phase="done",
                                t_now_ms=t_done_ms,
                                t_start_ms=t_start_ms,
                                t_patch_end_ms=t_patch_end_ms,
                                t_mount_end_ms=t_mount_end_ms,
                                t_ttft_ms=t_ttft_ms,
                                t_done_ms=t_done_ms,
                                tokens_generated=ev_comp,
                                tokens_reused=tokens_reused,
                                tokens_recomputed=tokens_recomputed,
                                patch_ms=patch_ms,
                                link_ms=compose_ms,
                                ttft_ms=ev_ttft,
                                decode_tps=ev_tps,
                            )
                            self.emit("swarm_lane_tick", tick)
                finally:
                    if not finished:
                        self.perf.abort_stream(stream_req_id)

                if t_done_ms is None:
                    t_done_ms = _rel_ms()
                    if t_ttft_ms is None:
                        t_ttft_ms = t_done_ms
                    tick = self.perf.update_swarm_lane(
                        run_id,
                        lid,
                        phase="done",
                        t_now_ms=t_done_ms,
                        t_start_ms=t_start_ms,
                        t_patch_end_ms=t_patch_end_ms,
                        t_mount_end_ms=t_mount_end_ms,
                        t_ttft_ms=t_ttft_ms,
                        t_done_ms=t_done_ms,
                        tokens_generated=int(done_ev.get("completion_tokens") or tok_chunks),
                        tokens_reused=tokens_reused,
                        tokens_recomputed=tokens_recomputed,
                        patch_ms=patch_ms,
                        link_ms=compose_ms,
                    )
                    self.emit("swarm_lane_tick", tick)

                return {
                    "id": lid,
                    "label": lbl,
                    "ok": True,
                    "assistant": "".join(content_parts),
                    "thinking": "".join(think_parts),
                    "compose_ms": round(compose_ms, 2),
                    "ttft_ms": round(float(done_ev.get("ttft_ms") or 0.0), 2),
                    "decode_tps": round(float(done_ev.get("decode_tps") or 0.0), 1),
                    "completion_tokens": int(done_ev.get("completion_tokens") or tok_chunks),
                    "prompt_tokens": int(done_ev.get("prompt_tokens") or mount_tokens),
                    "max_tokens": int(done_ev.get("max_tokens") or eff_max_tokens),
                    "cutoff": bool(done_ev.get("cutoff", False)),
                    "h20": last_h20,
                    "p_loop": last_p_loop,
                    "nudge_close_think": last_nudge,
                    "dpo_scale": lane_dpo,
                    "loop_detector_profile": active_loop_prof,
                    "brick_ids": [b["id"] for b in lane_bricks],
                    "behind": sorted({f for b in lane_bricks for f in _files_of(b)}),
                    "titles": [str(b.get("title") or b.get("file") or b["id"]) for b in lane_bricks],
                    "view_horizon_rank": lane_view.horizon_rank,
                    "strip_summaries": lane_view.strip_summaries,
                    "sort_mode": v_sort,
                    "pov_filter": v_pov,
                    "brick0_text": lane_brick0_text,
                    "trimmed_count": int(spec.get("trimmed_count") or 0),
                    "token_savings_pct": float(spec.get("token_savings_pct") or 0.0),
                    "tokens_reused": tokens_reused,
                    "tokens_recomputed": tokens_recomputed,
                    "wall_ms": round((time.perf_counter() - t_lane0) * 1000.0, 2),
                }
            except Exception as e:
                t_err_ms = _rel_ms()
                tick = self.perf.update_swarm_lane(
                    run_id,
                    lid,
                    phase="error",
                    t_now_ms=t_err_ms,
                    t_start_ms=t_start_ms,
                    t_patch_end_ms=t_patch_end_ms,
                    t_mount_end_ms=t_mount_end_ms,
                    t_ttft_ms=t_ttft_ms,
                    t_done_ms=t_err_ms,
                    tokens_generated=tok_chunks,
                    tokens_reused=tokens_reused,
                    tokens_recomputed=tokens_recomputed,
                    patch_ms=patch_ms,
                    link_ms=compose_ms,
                    error=str(e),
                )
                self.emit("swarm_lane_tick", tick)
                return {
                    "id": lid,
                    "label": lbl,
                    "ok": False,
                    "assistant": "".join(content_parts) if isinstance(e, BrokeOff) else "",
                    "thinking": "",
                    "compose_ms": round(compose_ms, 2),
                    "ttft_ms": 0.0,
                    "decode_tps": 0.0,
                    "completion_tokens": 0,
                    "prompt_tokens": mount_tokens,
                    "max_tokens": eff_max_tokens,
                    "cutoff": False,
                    "h20": None,
                    "p_loop": None,
                    "nudge_close_think": False,
                    "dpo_scale": lane_dpo,
                    "loop_detector_profile": active_loop_prof,
                    "brick_ids": [b["id"] for b in lane_bricks],
                    "behind": sorted({f for b in lane_bricks for f in _files_of(b)}),
                    "titles": [str(b.get("title") or b.get("file") or b["id"]) for b in lane_bricks],
                    "view_horizon_rank": lane_view.horizon_rank,
                    "strip_summaries": lane_view.strip_summaries,
                    "sort_mode": v_sort,
                    "pov_filter": v_pov,
                    "trimmed_count": int(spec.get("trimmed_count") or 0),
                    "token_savings_pct": float(spec.get("token_savings_pct") or 0.0),
                    "tokens_reused": tokens_reused,
                    "tokens_recomputed": tokens_recomputed,
                    "wall_ms": round((time.perf_counter() - t_lane0) * 1000.0, 2),
                    "error": str(e),
                }

        results_by_idx: dict[int, dict[str, Any]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(lane_list))) as ex:
            futs = {ex.submit(_execute_lane, i, sp): i for i, sp in enumerate(lane_list)}
            for fut in concurrent.futures.as_completed(futs):
                idx = futs[fut]
                results_by_idx[idx] = fut.result()

        ordered_results = [results_by_idx[i] for i in range(len(lane_list))]
        total_wall_ms = round((time.perf_counter() - t_all0) * 1000.0, 2)
        gantt_snap = self.perf.finish_swarm_gantt(run_id, wall_ms=total_wall_ms)
        run_record: dict[str, Any] = {
            "ok": any(r.get("ok") for r in ordered_results),
            "run_id": run_id,
            "preset": str(preset or "custom"),
            "prompt": clean_prompt,
            "max_tokens": eff_max_tokens,
            "wall_ms": total_wall_ms,
            "created_at": round(time.time(), 3),
            "promoted_lane_id": None,
            "lanes": ordered_results,
            "gantt": gantt_snap,
        }
        with self._lock:
            self.last_swarm_run = run_record
            swarm_tid = self.active_thread_id
        # Record real multi-agent Swarm lanes onto the DAW / Waterfall timeline!
        if swarm_tid and getattr(self, "time_machine", None) is not None:
            try:
                sw_base = self.time_machine.next_offset_ms(swarm_tid, gap_ms=140.0)
                self.time_machine.record_standalone_span(
                    span_id=f"sp_{run_id}_user",
                    thread_id=swarm_tid,
                    track="user",
                    kind="user_prompt",
                    label=f"Swarm ({len(ordered_results)} lanes · {preset}): {clean_prompt[:46]}",
                    start_ms=sw_base,
                    duration_ms=45.0,
                    status="ok",
                    agent_id="global",
                    lane_kind="global",
                    signal_level="info",
                    attributes={"run_id": run_id, "preset": preset, "lane_count": len(ordered_results)},
                )
                gantt_by_id = {str(gl.get("lane_id") or ""): gl for gl in (gantt_snap.get("lanes") or []) if isinstance(gl, Mapping)}
                for r_idx, r_lane in enumerate(ordered_results):
                    lid = str(r_lane.get("id") or f"lane_{r_idx + 1}")
                    clean_aid = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(r_lane.get("label") or lid).strip().lower()).strip("_")[:28] or f"swarm_{lid}"
                    if clean_aid == "main":
                        clean_aid = f"swarm_{lid}"
                    gl = gantt_by_id.get(lid) or {}
                    ls_ms = sw_base + float(gl.get("t_start_ms") or 0.0)
                    lm_end = sw_base + float(gl.get("t_mount_end_ms") or max(ls_ms - sw_base + 18.0, float(r_lane.get("compose_ms") or 18.0)))
                    lt_ttft = sw_base + float(gl.get("t_ttft_ms") or (lm_end - sw_base + float(r_lane.get("ttft_ms") or 20.0)))
                    ld_end = sw_base + float(gl.get("t_done_ms") or max(lt_ttft - sw_base + 40.0, float(r_lane.get("wall_ms") or 80.0)))
                    l_files = [str(t) for t in (r_lane.get("titles") or []) if t][:12]
                    l_ok = bool(r_lane.get("ok"))
                    kv_sid = f"sp_{run_id}_{lid}_kv"
                    self.time_machine.record_standalone_span(
                        span_id=kv_sid,
                        thread_id=swarm_tid,
                        track="kv_bus",
                        kind="kv_mount",
                        label=f"KV 1× view · {len(r_lane.get('brick_ids') or [])}b · {float(r_lane.get('compose_ms') or 0.0):.1f}ms",
                        start_ms=ls_ms,
                        duration_ms=max(16.0, lm_end - ls_ms),
                        status="ok" if l_ok else "error",
                        tokens=int(r_lane.get("prompt_tokens") or 0),
                        agent_id=clean_aid,
                        lane_kind="agent",
                        signal_level="info",
                        caused_by_span_id=f"sp_{run_id}_user",
                        touched_files=l_files,
                        attributes={"run_id": run_id, "lane_id": lid, "compose_ms": r_lane.get("compose_ms"), "tokens_reused": r_lane.get("tokens_reused")},
                    )
                    th_txt = str(r_lane.get("thinking") or "")
                    th_end = max(lm_end + 25.0, lt_ttft + (ld_end - lt_ttft) * (0.65 if th_txt else 0.1))
                    prev_sid = kv_sid
                    if th_txt or r_lane.get("p_loop") is not None:
                        th_sid = f"sp_{run_id}_{lid}_think"
                        pl = r_lane.get("p_loop")
                        th_st = "error" if r_lane.get("cutoff") else ("warn" if (pl is not None and float(pl) >= 0.45) else "ok")
                        self.time_machine.record_standalone_span(
                            span_id=th_sid,
                            thread_id=swarm_tid,
                            track="think",
                            kind="thinking",
                            label=f"<think> {max(1, len(th_txt) // 4)}t" + (f" · p_loop {float(pl):.2f}" if pl is not None else ""),
                            start_ms=max(lm_end, ls_ms + 16.0),
                            duration_ms=max(24.0, th_end - max(lm_end, ls_ms + 16.0)),
                            status=th_st,
                            tokens=max(1, len(th_txt) // 4),
                            agent_id=clean_aid,
                            lane_kind="agent",
                            signal_level="error" if th_st == "error" else ("warn" if th_st == "warn" else "info"),
                            caused_by_span_id=kv_sid,
                            touched_files=l_files,
                            attributes={"run_id": run_id, "lane_id": lid, "p_loop": pl, "h_top20": r_lane.get("h20"), "dpo_scale": r_lane.get("dpo_scale"), "thinking_preview": th_txt[:2000]},
                        )
                        prev_sid = th_sid
                    out_start = th_end if prev_sid != kv_sid else max(lm_end, ls_ms + 16.0)
                    self.time_machine.record_standalone_span(
                        span_id=f"sp_{run_id}_{lid}_out",
                        thread_id=swarm_tid,
                        track="output",
                        kind="assistant_response",
                        label=f"{r_lane.get('label', lid)[:24]} · {int(r_lane.get('completion_tokens') or 0)}t" + (" (err)" if not l_ok else ""),
                        start_ms=out_start,
                        duration_ms=max(24.0, ld_end - out_start),
                        status="ok" if l_ok else "error",
                        tokens=int(r_lane.get("completion_tokens") or 0),
                        agent_id=clean_aid,
                        lane_kind="agent",
                        signal_level="error" if not l_ok else "info",
                        caused_by_span_id=prev_sid,
                        touched_files=l_files,
                        attributes={"run_id": run_id, "lane_id": lid, "decode_tps": r_lane.get("decode_tps"), "ttft_ms": r_lane.get("ttft_ms"), "error": r_lane.get("error"), "preview": str(r_lane.get("assistant") or "")[:400]},
                    )
                self.emit("timeline_span_end", {"thread_id": swarm_tid, "run_id": run_id, "reason": "swarm_fanout"})
            except Exception:
                pass
        self.emit("state_sync", {"reason": "swarm_fanout", "run_id": run_id, "lane_count": len(ordered_results)})
        return copy.deepcopy(run_record)

    def promote_swarm_lane(
        self,
        run_id: str,
        lane_id: str,
        fork_thread: bool = False,
    ) -> dict[str, Any]:
        """Promote a winning Split Swarm lane into the active (or forked) thread, reorder/trim active lens & push Undo."""
        with self._lock:
            run = self.last_swarm_run
            if not run or run.get("run_id") != run_id:
                raise KeyError(f"Unknown swarm run_id: {run_id}")
            lane = next((ln for ln in (run.get("lanes") or []) if ln.get("id") == lane_id), None)
            if not lane:
                raise KeyError(f"Unknown lane_id '{lane_id}' in swarm run '{run_id}'")
            if not lane.get("ok"):
                raise ValueError(f"Cannot promote failed lane '{lane_id}': {lane.get('error', 'unknown error')}")

            prev_active = copy.deepcopy(self.active_bricks)
            prev_vault = copy.deepcopy(self.vault_bricks)
            prev_lens_id = self.active_lens_id
            prev_thread_id = self.active_thread_id
            prev_promoted = run.get("promoted_lane_id")

            # Build brick lookup from active + vault
            pool: dict[str, dict[str, Any]] = {}
            for b in self.active_bricks:
                if b.get("tier") != "T0" and b.get("id") != "t0_repo_anchor":
                    pool[b["id"]] = copy.deepcopy(b)
            for vid, vb in self.vault_bricks.items():
                pool.setdefault(vid, copy.deepcopy(vb))

            manual_t0 = [b for b in self.active_bricks if b.get("tier") == "T0" and not b.get("auto_generated")]
            win_ids = [str(bid) for bid in (lane.get("brick_ids") or []) if str(bid) in pool]

            new_non_t0: list[dict[str, Any]] = []
            for idx, bid in enumerate(win_ids):
                bcopy = copy.deepcopy(pool[bid])
                bcopy["tier"] = "T2" if idx == len(win_ids) - 1 else "T1"
                bcopy.setdefault("residency", "TEXT_ONLY")
                new_non_t0.append(bcopy)
                self.vault_bricks.pop(bid, None)

            win_id_set = set(win_ids)
            evicted_ids: list[str] = []
            for old_b in self.active_bricks:
                if old_b.get("tier") == "T0" or old_b.get("id") == "t0_repo_anchor":
                    continue
                if old_b["id"] not in win_id_set:
                    vcopy = copy.deepcopy(old_b)
                    vcopy["tier"] = "T4"
                    vcopy["residency"] = "TEXT_ONLY"
                    self.vault_bricks[old_b["id"]] = vcopy
                    self._active_helios_ids.pop(old_b["id"], None)
                    self.brick_page_map.pop(old_b["id"], None)
                    evicted_ids.append(old_b["id"])

            self.active_bricks = manual_t0 + new_non_t0
            self._ensure_t0_anchor_if_needed()
            self._update_active_lens_membership()
            self.bus_revision += 1

        forked_tid: Optional[str] = None
        if fork_thread:
            child = self.fork_thread(title=f"Swarm · {lane['label']}")
            target_tid = child["id"]
            forked_tid = target_tid
        else:
            target_tid = self.active_thread_id

        turn_id = f"turn_{uuid.uuid4().hex[:8]}"
        receipt = {
            "turn_id": turn_id,
            "bus_revision": self.bus_revision,
            "swarm_run_id": run_id,
            "swarm_lane_id": lane_id,
            "swarm_lane_label": lane["label"],
            "ttft_ms": lane.get("ttft_ms", 0.0),
            "compose_ms": lane.get("compose_ms", 0.0),
            "prompt_tokens": lane.get("prompt_tokens", 0),
            "completion_tokens": lane.get("completion_tokens", 0),
            "decode_tps": lane.get("decode_tps", 0.0),
            "wall_s": round(float(lane.get("wall_ms") or 0.0) / 1000.0, 2),
            "cutoff": bool(lane.get("cutoff", False)),
            "max_tokens": int(lane.get("max_tokens") or MIN_THINKING_MAX_TOKENS),
            "dpo_scale": lane.get("dpo_scale", self.runtime_params.get("dpo_scale", DEFAULT_DPO_SCALE)),
            "p_loop": lane.get("p_loop"),
            "nudge_close_think": lane.get("nudge_close_think"),
            "mounted_bricks": [b["id"] for b in self.active_bricks],
            "behind": sorted({f for b in self.active_bricks for f in _files_of(b)} | set(lane.get("behind") or ())),  # a lane reads its bricks, not the conversation
            "trimmed_count": lane.get("trimmed_count", 0),
            "token_savings_pct": lane.get("token_savings_pct", 0.0),
        }
        turn_record = {
            "id": turn_id,
            "user": run["prompt"],
            "assistant": lane.get("assistant", ""),
            "paged_out": False,
            "receipt": receipt,
            "ts": round(time.time(), 3),
        }

        with self._lock:
            self.threads[target_tid]["turns"].append(turn_record)
            if self.last_swarm_run and self.last_swarm_run.get("run_id") == run_id:
                self.last_swarm_run["promoted_lane_id"] = lane_id
            ev = self._push_undo(
                "swarm_promote",
                f"Promoted Swarm lane {lane['label']}" + (" (forked thread)" if fork_thread else ""),
                {
                    "run_id": run_id,
                    "lane_id": lane_id,
                    "thread_id": target_tid,
                    "turn_id": turn_id,
                    "forked_thread_id": forked_tid,
                    "previous_thread_id": prev_thread_id,
                    "previous_promoted_lane_id": prev_promoted,
                    "active_bricks": prev_active,
                    "vault_bricks": prev_vault,
                    "active_lens_id": prev_lens_id,
                },
            )

        self._save_persisted_vault()
        for eid in evicted_ids:
            try:
                self.adapter.evict_brick(eid)
            except Exception:
                pass
        sync_res = self._try_sync_kv_nonfatal()
        # Persist promoted Swarm winner as a durable TurnFrame in Time-Machine DB!
        if getattr(self, "time_machine", None) is not None and target_tid in self.threads:
            try:
                world_inputs = self._capture_world_inputs_snapshot()
                with self._lock:
                    t_idx = max(0, len(self.threads[target_tid]["turns"]) - 1)
                    p_fid = self.threads[target_tid]["turns"][-2]["id"] if len(self.threads[target_tid]["turns"]) >= 2 else None
                self._persist_thread_context(target_tid)
                self.time_machine.record_turn_frame(
                    thread_id=target_tid,
                    turn_record=turn_record,
                    turn_index=t_idx,
                    kind="swarm_promote",
                    thinking_text=str(lane.get("thinking") or ""),
                    world_inputs=world_inputs,
                    parent_frame_id=p_fid,
                )
                self.emit("timeline_span_end", {"thread_id": target_tid, "frame_id": turn_id, "reason": "swarm_promote"})
            except Exception:
                pass
        self.emit("state_sync", {
            "reason": "swarm_promote",
            "run_id": run_id,
            "lane_id": lane_id,
            "thread_id": target_tid,
            "forked": bool(fork_thread),
        })
        return {
            "ok": True,
            "run_id": run_id,
            "lane_id": lane_id,
            "thread_id": target_tid,
            "forked": bool(fork_thread),
            "turn": turn_record,
            "undo_event_id": ev["id"],
            "active_brick_ids": [b["id"] for b in self.active_bricks],
            "evicted_ids": evicted_ids,
            "sync": sync_res,
        }

    @property
    def last_swarm_gantt(self) -> Optional[dict[str, Any]]:
        return self.perf.get_last_swarm_gantt()

    # ------------------------------------------------------------------
    # Wave 2: SIGKV Live Slot Monitor & Hot-Swap Console + 4-Zone Virtual KV Address Map
    # ------------------------------------------------------------------

    def get_sigkv_active(self, view: Optional[CallerView] = None) -> dict[str, Any]:
        """Query active Helios SIGKV decoding slots and return operator confirm token + history."""
        eff_view = self.resolve_view(view)
        is_agent = eff_view.principal != "human"
        fn = getattr(self.adapter, "list_active_slots", None)
        if callable(fn):
            try:
                raw = fn()
            except Exception as e:
                raw = {
                    "ok": False,
                    "supported": False,
                    "status": 503,
                    "active": [],
                    "reason": "Helios SIGKV query failed",
                    "error": str(e),
                }
        else:
            raw = {
                "ok": True,
                "supported": False,
                "status": 404,
                "active": [],
                "reason": "Active backend adapter does not support SIGKV slot inspection",
                "error": None,
            }

        active_list = list(raw.get("active") or []) if isinstance(raw, Mapping) else []
        with self._sigkv_lock:
            self._sigkv_last_active = copy.deepcopy(active_list)
            history_pub = [] if is_agent else [copy.deepcopy(h) for h in self._sigkv_hotswap_history]
            confirm_tok = None if is_agent else self._sigkv_confirm_token

        return {
            "ok": bool(raw.get("ok", True)) if isinstance(raw, Mapping) else False,
            "supported": bool(raw.get("supported", False)) if isinstance(raw, Mapping) else False,
            "status": int(raw.get("status", 200)) if isinstance(raw, Mapping) else 503,
            "active": active_list,
            "active_count": len(active_list),
            "confirm_token": confirm_tok,
            "hotswap_history": history_pub,
            "reason": raw.get("reason") if isinstance(raw, Mapping) else None,
            "error": raw.get("error") if isinstance(raw, Mapping) else None,
        }

    def sigkv_hotswap(self, payload: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
        """Validate confirm token, excise mode, and Sterile Cockpit guard, then proxy to Helios `POST /v1/kv/hotswap`."""
        if not isinstance(payload, Mapping):
            return 400, {"ok": False, "code": "INVALID_PAYLOAD", "error": "JSON object body required"}

        # 1. Server-issued per-session operator confirmation token check
        supplied_tok = str(payload.get("confirm_token") or "")
        with self._sigkv_lock:
            expected_tok = self._sigkv_confirm_token
        if not supplied_tok or not hmac.compare_digest(supplied_tok, expected_tok):
            return 403, {
                "ok": False,
                "code": "INVALID_CONFIRM_TOKEN",
                "error": "Missing or invalid SIGKV operator confirm_token (refresh GET /api/studio/sigkv/active)",
            }

        # 2. Validate excise_think_mode strictly against exact Helios enum
        raw_mode = payload.get("excise_think_mode")
        if raw_mode is None:
            mode = "none"
        else:
            try:
                mode = validate_sigkv_excise_mode(str(raw_mode))
            except ValueError as e:
                return 400, {
                    "ok": False,
                    "code": "INVALID_EXCISE_THINK_MODE",
                    "error": str(e),
                    "valid_modes": list(VALID_SIGKV_EXCISE_MODES),
                }

        # 3. Validate targets and optional integer page ranges
        all_flag = bool(payload.get("all", False))
        raw_ids = payload.get("agent_ids")
        if raw_ids is None:
            agent_ids: list[str] = []
        elif isinstance(raw_ids, (list, tuple)):
            agent_ids = [str(a).strip() for a in raw_ids if str(a).strip()]
        else:
            return 400, {"ok": False, "code": "INVALID_AGENT_IDS", "error": "'agent_ids' must be a list of strings"}

        if not all_flag and not agent_ids:
            return 400, {
                "ok": False,
                "code": "MISSING_TARGET_AGENTS",
                "error": "Provide at least one target in 'agent_ids' or set 'all': true",
            }

        def _parse_opt_nonneg_int(key: str) -> Optional[int]:
            val = payload.get(key)
            if val is None or val == "":
                return None
            if isinstance(val, bool):
                raise ValueError(f"'{key}' must be a non-negative integer")
            n = int(val)
            if n < 0:
                raise ValueError(f"'{key}' must be >= 0")
            return n

        try:
            page_start = _parse_opt_nonneg_int("page_start")
            page_end = _parse_opt_nonneg_int("page_end")
            excise_page_start = _parse_opt_nonneg_int("excise_page_start")
            excise_page_end = _parse_opt_nonneg_int("excise_page_end")
        except (TypeError, ValueError) as e:
            return 400, {"ok": False, "code": "INVALID_PAGE_BOUNDS", "error": str(e)}

        if page_start is not None and page_end is not None and page_end < page_start:
            return 400, {
                "ok": False,
                "code": "INVALID_PAGE_BOUNDS",
                "error": f"page_end ({page_end}) must be >= page_start ({page_start})",
            }
        if excise_page_start is not None and excise_page_end is not None and excise_page_end < excise_page_start:
            return 400, {
                "ok": False,
                "code": "INVALID_EXCISE_BOUNDS",
                "error": f"excise_page_end ({excise_page_end}) must be >= excise_page_start ({excise_page_start})",
            }
        if mode == "splice_pages":
            if excise_page_start is None or excise_page_end is None or excise_page_end <= excise_page_start:
                return 400, {
                    "ok": False,
                    "code": "INVALID_EXCISE_BOUNDS",
                    "error": "splice_pages requires excise_page_start < excise_page_end",
                }

        # 4. Sterile Cockpit guard: reject if any targeted slot has thinking_open != True unless overridden
        force_override = bool(payload.get("force_sterile_override", False))
        active_resp = self.get_sigkv_active(view=CallerView(principal="human", view_id="human"))
        if not active_resp.get("ok") and active_resp.get("supported", True) and not force_override:
            return 503, {
                "ok": False,
                "code": "STERILE_COCKPIT_UNVERIFIED",
                "error": (
                    "Unable to verify active slot thinking_open state; refusing SIGKV hot-swap "
                    "without force_sterile_override=true"
                ),
            }
        live_slots = list(active_resp.get("active") or [])
        own = getattr(self.adapter, "own_answers", None)
        if all_flag and callable(own) and active_resp.get("supported", True):  # all of this Studio: others may be answered there too
            mine = own()
            targeted_slots = [s for s in live_slots if s.get("agent_id") in mine]
            if not any(s.get("generated_tokens") for s in targeted_slots):  # while the server still reads, it would end the answer
                return 409, {
                    "ok": False,
                    "code": "NOT_THINKING_YET",
                    "error": "The model has not begun to think. Send it again in a moment." if mine else "No answer is running, so there is nothing to steer.",
                }
            targeted_slots = [s for s in targeted_slots if s.get("generated_tokens")]
            agent_ids, all_flag = [str(s["agent_id"]) for s in targeted_slots], False
        elif all_flag:
            targeted_slots = live_slots
        else:
            id_set = set(agent_ids)
            targeted_slots = [s for s in live_slots if str(s.get("agent_id") or "") in id_set]

        locked_slots = [s for s in targeted_slots if s.get("thinking_open") is not True]
        if locked_slots and not force_override:
            locked_ids = [str(s.get("agent_id") or "") for s in locked_slots]
            return 409, {
                "ok": False,
                "code": "STERILE_COCKPIT_LOCKED",
                "error": (
                    f"Sterile Cockpit lock prevented SIGKV hot-swap on {locked_ids} "
                    f"(thinking_open=false: visible answer stream active). "
                    "Pass force_sterile_override=true only if you explicitly intend to override."
                ),
                "locked_agents": locked_ids,
            }

        # 5. Proxy exact KvHotSwapRequest payload to adapter
        hotswap_fn = getattr(self.adapter, "hotswap_slot", None)
        if not callable(hotswap_fn):
            return 501, {
                "ok": False,
                "supported": False,
                "code": "SIGKV_UNSUPPORTED",
                "error": "Active backend adapter does not support POST /v1/kv/hotswap",
                "results": [],
                "total_ms": 0.0,
            }

        rep_brick_raw = payload.get("replacement_brick_id")
        replacement_brick_id = (
            str(rep_brick_raw).strip()
            if (rep_brick_raw is not None and str(rep_brick_raw).strip() != "")
            else None
        )
        inject_raw = payload.get("inject_text")
        inject_text = str(inject_raw) if (inject_raw is not None and str(inject_raw) != "") else None

        wire_req: dict[str, Any] = {
            "agent_ids": agent_ids,
            "all": all_flag,
            "page_start": page_start,
            "page_end": page_end,
            "replacement_brick_id": replacement_brick_id,
            "inject_text": inject_text,
            "excise_think_mode": mode,
            "excise_page_start": excise_page_start,
            "excise_page_end": excise_page_end,
        }

        try:
            res = hotswap_fn(wire_req)
        except ValueError as e:
            return 400, {"ok": False, "code": "INVALID_HOTSWAP_REQUEST", "error": str(e)}
        except Exception as e:
            return 503, {"ok": False, "supported": False, "code": "SIGKV_PROXY_ERROR", "error": str(e), "results": []}

        if not isinstance(res, Mapping):
            return 502, {"ok": False, "code": "SIGKV_BAD_RESPONSE", "error": "Invalid adapter response", "results": []}

        res_dict = dict(res)
        if not res_dict.get("supported", True) and int(res_dict.get("status") or 0) in (404, 405, 501):
            return 501, {**res_dict, "code": "SIGKV_UNSUPPORTED"}

        receipt: dict[str, Any] = {
            "id": f"hs_{uuid.uuid4().hex[:8]}",
            "ts": round(time.time(), 3),
            "agent_ids": agent_ids,
            "all": all_flag,
            "page_start": page_start,
            "page_end": page_end,
            "replacement_brick_id": replacement_brick_id,
            "inject_text": inject_text,
            "excise_think_mode": mode,
            "excise_page_start": excise_page_start,
            "excise_page_end": excise_page_end,
            "force_sterile_override": force_override,
            "ok": bool(res_dict.get("ok")),
            "results": list(res_dict.get("results") or []),
            "total_ms": res_dict.get("total_ms"),
            "error": res_dict.get("error"),
        }

        with self._sigkv_lock:
            self._sigkv_hotswap_history.append(receipt)
            if receipt["ok"] and replacement_brick_id:
                self._sigkv_swapped_brick_ids.add(replacement_brick_id)
            history_pub = [copy.deepcopy(h) for h in self._sigkv_hotswap_history]

        # Record real cross-lane SIGKV broadcast curtain onto the DAW / Waterfall timeline!
        hs_tid = self.active_thread_id
        if hs_tid and getattr(self, "time_machine", None) is not None:
            try:
                regime_tag = (
                    "REWIND" if mode == "rewind_to_prompt"
                    else ("SPLICE" if mode == "splice_pages"
                    else ("A3_SIG" if inject_text else "SILENT"))
                )
                if not receipt["ok"]:
                    regime_tag = "VETO"
                agent_regimes: dict[str, str] = {}
                for r_item in receipt["results"]:
                    if isinstance(r_item, Mapping) and r_item.get("agent_id"):
                        a_ok = r_item.get("ok", receipt["ok"])
                        agent_regimes[str(r_item["agent_id"])] = str(r_item.get("regime") or (regime_tag if a_ok else "VETO"))
                for aid_t in agent_ids:
                    agent_regimes.setdefault(aid_t, regime_tag)
                hs_dur = max(20.0, float(receipt.get("total_ms") or 24.0))
                hs_target_lbl = "ALL" if all_flag else (", ".join(agent_ids[:2]) + (f"+{len(agent_ids) - 2}" if len(agent_ids) > 2 else ""))
                hs_sp = self.time_machine.record_standalone_span(
                    span_id=f"sp_{receipt['id']}",
                    thread_id=hs_tid,
                    track="kv_bus",
                    kind="hotswap",
                    label=f"⚡ SIGKV {regime_tag} ({hs_target_lbl} · {float(receipt.get('total_ms') or 0.0):.1f}ms)",
                    duration_ms=hs_dur,
                    status="warn" if receipt["ok"] else "error",
                    agent_id="global",
                    lane_kind="global",
                    signal_level="hit" if receipt["ok"] else "error",
                    touched_files=[replacement_brick_id] if replacement_brick_id else [],
                    attributes={
                        "receipt_id": receipt["id"],
                        "regime": regime_tag,
                        "excise_think_mode": mode,
                        "agent_regimes": agent_regimes,
                        "all": all_flag,
                        "agent_ids": agent_ids,
                        "total_ms": receipt.get("total_ms"),
                        "ok": receipt["ok"],
                        "results": receipt["results"],
                    },
                )
                self.emit("timeline_span_end", {"thread_id": hs_tid, "span": hs_sp, "reason": "sigkv_hotswap"})
            except Exception:
                pass

        self.emit("sigkv_hotswap", receipt)
        status_code = 200 if res_dict.get("ok") else (
            int(res_dict["status"])
            if isinstance(res_dict.get("status"), int) and 400 <= int(res_dict["status"]) < 600
            else 502
        )
        return status_code, {
            **res_dict,
            "receipt": receipt,
            "hotswap_history": history_pub,
        }

    def build_virtual_address_zones(
        self,
        *,
        view: Optional[CallerView] = None,
        vram_map: Optional[Mapping[str, Any]] = None,
        active_slots: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> list[dict[str, Any]]:
        """Build the structured 4-Zone Virtual KV Address Map (`[Zone 0..Zone 3]`) with ΔL==0 slab fill %.

        Zones:
          - Zone 0: `T0` Anchor (`[0..t0_pages)`, immutable shared)
          - Zone 1: Shared Static / Brick Pool (`[page_start..page_end)` per mounted brick + ΔL==0 slab fill %)
          - Zone 2: Dynamic / Hot-Patched Slots (mutated, W0/T3, or SIGKV-swapped bricks + slab slack %)
          - Zone 3: Private Ephemeral Tail (`T2` Hot Dock + active `<think>` decode tail pages)
        """
        eff_view = self.resolve_view(view)
        page_tokens = int((vram_map or {}).get("kv_page_tokens") or 64)
        if page_tokens <= 0:
            page_tokens = 64

        with self._lock:
            filtered = self.filter_bricks_for_view(self.active_bricks, eff_view, include_auto_t0=True)
            ordered = self._order_bricks_by_laws(filtered)
            page_map = bf.copy_of(self.brick_page_map)
            last_mut = copy.deepcopy(self.last_bus_mutation) if self.last_bus_mutation else None
            pending_patches = set(self._pending_patch_ids)
        with self._sigkv_lock:
            swapped_ids = set(self._sigkv_swapped_brick_ids)
            slots_src = list(active_slots) if active_slots is not None else list(self._sigkv_last_active)

        last_patched_id = (
            str(last_mut.get("brick_id") or "")
            if (isinstance(last_mut, dict) and str(last_mut.get("action") or "") in ("patch", "mid_bus_patch"))
            else ""
        )

        zone_items: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: [], 3: []}
        cursor = 0

        for b in ordered:
            bid = str(b.get("id") or "")
            tier = str(b.get("tier") or "T1")
            pm = page_map.get(bid)
            if isinstance(pm, dict):
                tokens = max(0, int(pm.get("tokens") or 0))
                pages = max(0, int(pm.get("pages") or 0))
                p_start = int(pm.get("page_start", cursor))
                p_end = int(pm.get("page_end", p_start + pages))
                synced = True
            else:
                tokens = max(0, int(b.get("tokens") or 0))
                raw_pages = b.get("pages")
                if raw_pages is not None and int(raw_pages) > 0:
                    pages = int(raw_pages)
                else:
                    pages = ((tokens + page_tokens - 1) // page_tokens) if tokens > 0 else 0
                p_start = cursor
                p_end = cursor + pages
                synced = False
            cursor = max(cursor, p_end)

            slab_cap = pages * page_tokens
            fill_pct = round(min(100.0, (tokens / float(slab_cap)) * 100.0), 1) if slab_cap > 0 else 0.0
            slack_tokens = max(0, slab_cap - tokens)
            slack_pct = round(max(0.0, 100.0 - fill_pct), 1) if slab_cap > 0 else 0.0
            rev = int(b.get("rev") or 1)
            hid = str(b.get("helios_brick_id") or (pm.get("helios_brick_id") if isinstance(pm, dict) else "") or "")

            is_mutated = bool(
                tier in ("W0", "T3")
                or (tier != "T0" and tier != "T2" and rev > 1)
                or (tier != "T0" and tier != "T2" and bid and bid == last_patched_id)
                or bool(b.get("hot_patched"))
                or bid in pending_patches
                or (bid and bid in swapped_ids)
                or (hid and hid in swapped_ids)
            )

            if tier == "T0" or bid == "t0_repo_anchor":
                z_idx = 0
            elif tier == "T2":
                z_idx = 3
            elif is_mutated:
                z_idx = 2
            else:
                z_idx = 1

            zone_items[z_idx].append({
                "id": bid,
                "title": str(b.get("title") or b.get("file") or bid),
                "file": b.get("file"),
                "tier": tier,
                "page_start": p_start,
                "page_end": p_end,
                "pages": pages,
                "tokens": tokens,
                "slab_capacity_tokens": slab_cap,
                "fill_pct": fill_pct,
                "slack_tokens": slack_tokens,
                "slack_pct": slack_pct,
                "rev": rev,
                "synced": synced,
                "mutated": is_mutated,
                "kind": "brick",
            })

        # Append live private ephemeral decode tail (SIGKV private pages or in-flight arena pages) into Zone 3
        added_decode_tail = False
        if eff_view.principal == "human" and slots_src:
            for sl in slots_src:
                priv_p = max(0, int(sl.get("private_pages_count") or 0))
                gen_t = max(0, int(sl.get("generated_tokens") or 0))
                if priv_p <= 0 and gen_t <= 0:
                    continue
                if priv_p <= 0 and gen_t > 0:
                    priv_p = (gen_t + page_tokens - 1) // page_tokens
                slab_cap = priv_p * page_tokens
                fill_pct = round(min(100.0, (gen_t / float(slab_cap)) * 100.0), 1) if slab_cap > 0 else 0.0
                slack_tokens = max(0, slab_cap - gen_t)
                slack_pct = round(max(0.0, 100.0 - fill_pct), 1) if slab_cap > 0 else 0.0
                p_start = cursor
                p_end = cursor + priv_p
                cursor = p_end
                added_decode_tail = True
                aid = str(sl.get("agent_id") or f"slot_{sl.get('slot', 0)}")
                zone_items[3].append({
                    "id": f"decode_tail:{aid}",
                    "title": f"<think> tail · {aid}",
                    "file": None,
                    "tier": "T2",
                    "page_start": p_start,
                    "page_end": p_end,
                    "pages": priv_p,
                    "tokens": gen_t,
                    "slab_capacity_tokens": slab_cap,
                    "fill_pct": fill_pct,
                    "slack_tokens": slack_tokens,
                    "slack_pct": slack_pct,
                    "rev": int(sl.get("hotswap_count") or 0) + 1,
                    "synced": True,
                    "mutated": False,
                    "thinking_open": bool(sl.get("thinking_open", False)),
                    "agent_id": aid,
                    "kind": "decode_tail",
                })

        if not added_decode_tail and isinstance(vram_map, Mapping):
            inflight_p = vram_map.get("active_inflight_pages")
            if isinstance(inflight_p, int) and inflight_p > 0:
                slab_cap = inflight_p * page_tokens
                p_start = cursor
                p_end = cursor + inflight_p
                cursor = p_end
                zone_items[3].append({
                    "id": "decode_tail:inflight",
                    "title": "Active Decode Tail (In-Flight)",
                    "file": None,
                    "tier": "T2",
                    "page_start": p_start,
                    "page_end": p_end,
                    "pages": inflight_p,
                    "tokens": slab_cap,
                    "slab_capacity_tokens": slab_cap,
                    "fill_pct": 100.0,
                    "slack_tokens": 0,
                    "slack_pct": 0.0,
                    "rev": 1,
                    "synced": True,
                    "mutated": False,
                    "kind": "decode_tail",
                })

        zone_specs = (
            (0, "zone0_t0_anchor", "Zone 0 · T0 Anchor", "Z0 T0", "immutable_shared"),
            (1, "zone1_shared_pool", "Zone 1 · Shared Static Pool", "Z1 Static", "shared_static"),
            (2, "zone2_dynamic_patched", "Zone 2 · Dynamic / Hot-Patched", "Z2 Dynamic", "dynamic_patched"),
            (3, "zone3_private_tail", "Zone 3 · Private Ephemeral Tail", "Z3 Tail", "private_ephemeral"),
        )

        zones_out: list[dict[str, Any]] = []
        running_end = 0
        for z_num, zid, zname, zshort, zmut in zone_specs:
            items = zone_items[z_num]
            pages = sum(int(it["pages"]) for it in items)
            tokens = sum(int(it["tokens"]) for it in items)
            slab_cap = pages * page_tokens
            fill_pct = round(min(100.0, (tokens / float(slab_cap)) * 100.0), 1) if slab_cap > 0 else 0.0
            slack_tokens = max(0, slab_cap - tokens)
            slack_pct = round(max(0.0, 100.0 - fill_pct), 1) if slab_cap > 0 else 0.0
            if items:
                z_start = min(int(it["page_start"]) for it in items)
                z_end = max(int(it["page_end"]) for it in items)
                running_end = max(running_end, z_end)
            else:
                z_start = running_end
                z_end = running_end

            zones_out.append({
                "zone": z_num,
                "id": zid,
                "name": zname,
                "short_label": zshort,
                "mutability": zmut,
                "page_start": z_start,
                "page_end": z_end,
                "pages": pages,
                "tokens": tokens,
                "slab_capacity_tokens": slab_cap,
                "fill_pct": fill_pct,
                "slack_tokens": slack_tokens,
                "slack_pct": slack_pct,
                "page_tokens": page_tokens,
                "brick_count": len(items),
                "items": items,
            })

        return zones_out

    def get_vram_map_snapshot(
        self,
        *,
        view: Optional[CallerView] = None,
        include_zones: bool = True,
    ) -> dict[str, Any]:
        """Query `adapter.vram_map()`, append a conservation sample, and attach history + 4-zone address map."""
        raw_vm = self.adapter.vram_map()
        vmap = dict(raw_vm) if isinstance(raw_vm, Mapping) else {}
        if view is not None and view.principal != "human" and isinstance(vmap.get("session_alloc"), Mapping):
            # Ids are made from file names, and a file can be hidden since. The sizes stay.
            vmap["session_alloc"] = {k: v for k, v in vmap["session_alloc"].items() if k != "brick_ids"}
        with self._lock:
            pinned_cnt = len(self.brick_page_map) if self.brick_page_map else sum(
                1 for b in self.active_bricks if b.get("tier") != "T4"
            )
        self.perf.record_vram_conservation_from_vram_map(vmap, pinned_bricks=pinned_cnt)
        vmap["vram_conservation_history"] = self.perf.get_vram_conservation_history()
        vmap["vram_conservation_status"] = self.perf.get_vram_conservation_status()
        # Privacy hygiene: mask $HOME -> ~/ in NVMe paths before returning to Studio UI / telemetry API
        nvme_obj = vmap.get("nvme")
        if isinstance(nvme_obj, Mapping):
            nvme_clean = dict(nvme_obj)
            raw_path = nvme_clean.get("path")
            if isinstance(raw_path, str) and raw_path:
                home_dir = str(Path.home()).rstrip("/")
                if home_dir and (raw_path == home_dir or raw_path.startswith(home_dir + "/")):
                    nvme_clean["path"] = "~" + raw_path[len(home_dir):]
                elif raw_path.startswith(("/home/", "/Users/")):
                    parts = raw_path.split("/")
                    if len(parts) >= 3:
                        nvme_clean["path"] = "~" + ("/" + "/".join(parts[3:]) if len(parts) > 3 else "")
            vmap["nvme"] = nvme_clean
        if include_zones:
            vmap["virtual_address_zones"] = self.build_virtual_address_zones(view=view, vram_map=vmap)
        return vmap

    # ------------------------------------------------------------------
    # Hydrated State Snapshot
    # ------------------------------------------------------------------

    def notice_buttons(self) -> list[dict[str, str]]:
        """Lines with one button each: what it says, and the address that it calls. `close`: one that is called if the line is closed."""
        text = self.guardrails.looser_on_disk()
        rules = [{"text": text, "button": "Use the file as it is", "call": "/api/studio/guardrails/use_file"}] if text else []
        broken_off = second_try.notice(self)
        return [*rules, *([broken_off] if broken_off else self.agent_runs.notices()), *self.terminals.notices(), *self.guardrails.followed_notices()]

    def standing_notices(self) -> list[str]:
        """What the person has to know as long as it holds. Not for models: it can name hidden files."""
        with self._lock:
            waiting = sorted({self._forgotten_titles.get(i, i) for i in self._not_forgotten.values()} if self._told_not_forgotten else ())
        return [text for text in (
            self.guardrails.damage(), self.guardrails.odd_words(), self.guardrails.not_followed(),
            f"The model server still holds the text of {', '.join(waiting)}. Studio tries again with every question." if waiting else "",
            *self.forget_left.lines(), *self.deck.lines(),
        ) if text]

    def get_state(
        self,
        actor: str = "human",
        view: Optional[CallerView] = None,
    ) -> dict[str, Any]:
        eff_view = self.resolve_view(view, actor=actor)
        is_agent = eff_view.principal == "agent" or eff_view.horizon_rank is not None
        vis_graph = self.get_visible_graph(view=eff_view)
        vis_ids = set(vis_graph["entities"].keys())
        lens = self.graph.get_lens(self.active_lens_id)
        active_lens_pub = (
            self._filter_lens_dict_for_view(lens.to_dict(), vis_ids, eff_view) if lens else None
        )

        def _pub_brick(b: Mapping[str, Any], default_residency: str) -> dict[str, Any]:
            d = {k: v for k, v in b.items() if k != "content"}
            txt = str(b.get("content") or "")
            d["chars"] = len(txt)
            d.setdefault("content_hash", _content_hash(txt))
            d.setdefault("residency", default_residency)
            return d

        with self._lock:
            filtered_active = self.filter_bricks_for_view(self.active_bricks, eff_view, include_auto_t0=True)
            filtered_vault = self.filter_bricks_for_view(list(self.vault_bricks.values()), eff_view, include_auto_t0=False)
            bricks_pub = [
                {**_pub_brick(b, "TEXT_ONLY"), "evictable": not self._is_auto_anchor(b)}
                for b in filtered_active
            ]
            vault_pub = [
                _pub_brick(b, "TEXT_ONLY")
                for b in filtered_vault
            ]
            if not is_agent:
                here = [b["id"] for b in (*bricks_pub, *vault_pub)]
                for b in (*bricks_pub, *vault_pub):
                    b["traces_in"] = len(self._fronts.traces(b["id"], b.get("file"), here))
            approvals_pub = (
                []
                if is_agent
                else [
                    {k: v for k, v in a.items() if not k.startswith("_")}
                    for a in self.pending_approvals.values()
                    if a.get("status") == "pending" and (not a.get("cockpit") or a["expires_at"] > time.time())
                ]
            )
            undo_pub = [] if is_agent else [{k: v for k, v in e.items() if k != "revert"} for e in self.undo_stack[-20:]]
            webmcp_pub = list(self.webmcp_tools.values())

            raw_threads = copy.deepcopy(list(self.threads.values()))
            if is_agent:
                threads_pub = []
                for thr in raw_threads:
                    if eff_view.horizon_rank is not None:
                        th_h = _coerce_int_rank(thr.get("horizon_rank"))
                        if th_h is None or th_h > eff_view.horizon_rank:
                            continue
                    if thr.get("w0_snapshot"):
                        thr["w0_snapshot"] = self.working_memory.for_model(thr["w0_snapshot"])
                    thr["turns"] = [  # an answer that is left out leaves nothing of its making either
                        {k: v for k, v in t.items() if k in ("id", "user", "assistant", "ts")} if t.get("assistant") == old_answers.WITHHELD else t
                        for t in old_answers.without_hidden(self, thr.get("turns") or [], eff_view)[0]
                    ]
                    for turn in thr["turns"]:
                        rcpt = turn.get("receipt")
                        if isinstance(rcpt, dict) and isinstance(rcpt.get("mounted_bricks"), list):
                            rcpt["mounted_bricks"] = [bid for bid in rcpt["mounted_bricks"] if bid in vis_ids]
                        if isinstance(rcpt, dict):
                            rcpt.pop("second_look", None)
                            rcpt.pop("without", None)
                            rcpt.pop("behind", None)
                        if isinstance(rcpt, dict) and rcpt.get("answered_by"):
                            rcpt["answered_by"] = {k: v for k, v in rcpt["answered_by"].items() if k not in ("files", "left_out")}
                    threads_pub.append(thr)
                active_tid = (
                    self.active_thread_id
                    if any(t["id"] == self.active_thread_id for t in threads_pub)
                    else (threads_pub[0]["id"] if threads_pub else None)
                )
            else:
                threads_pub = raw_threads
                active_tid = self.active_thread_id

            bus_rev = self.bus_revision
            raw_last_mount = copy.deepcopy(self.last_mount_info)
            if is_agent:
                last_mount_pub = {
                    "bus_revision": bus_rev,
                    "checkpoint_id": None,
                    "compose_ms": 0.0,
                    "total_tokens": sum(int(b.get("tokens") or 0) for b in bricks_pub),
                    "total_pages": sum(int(b.get("pages") or 0) for b in bricks_pub),
                    "inline_count": sum(1 for b in bricks_pub if b.get("residency") == "TEXT_ONLY" and b.get("tier") != "T0"),
                    "synced_at": None,
                }
            else:
                last_mount_pub = raw_last_mount

            # The map made for this caller has the id of the mounted one, and that can name a file hidden since.
            mounted = {b["id"]: b.get("content") for b in self.active_bricks if b.get("tier") == "T0"}
            pub_brick_ids = {b["id"] for b in filtered_active if b.get("tier") != "T0" or b.get("content") == mounted.get(b["id"])}
            page_map_pub = {k: v for k, v in self.brick_page_map.items() if k in pub_brick_ids}
            tombstones_pub = [] if is_agent else list(self.t3_tombstones[-10:])
            swarm_pub = None if is_agent else (copy.deepcopy(self.last_swarm_run) if self.last_swarm_run else None)
            swarm_gantt_pub = None if is_agent else self.perf.get_last_swarm_gantt()
            bus_mut_pub = None if is_agent else (copy.deepcopy(self.last_bus_mutation) if self.last_bus_mutation else None)

        adapter_health = self.adapter.health()
        gm = adapter_health.get("gpu_metrics") if isinstance(adapter_health.get("gpu_metrics"), dict) else None
        shared_vram_pub = self.get_shared_vram_stats()
        slot_ribbon_pub = self._build_bus_slot_ribbon(
            bricks_pub=bricks_pub,
            vault_pub=vault_pub,
            last_mount_pub=last_mount_pub,
            bus_mut_pub=bus_mut_pub,
            shared_vram_pub=shared_vram_pub,
            bus_rev=bus_rev,
        )
        vram_map_pub = self.get_vram_map_snapshot(view=eff_view, include_zones=True)
        zones_pub = vram_map_pub.get("virtual_address_zones", [])
        state: dict[str, Any] = {
            "workspace": str(self.workspace_root),
            "workspace_name": self.workspace_root.name,
            "principal": eff_view.principal,
            "horizonRank": eff_view.horizon_rank,
            "busRevision": bus_rev,
            "adapter": adapter_health,
            "modelNote": small_model_line(adapter_health.get("max_model_len")),
            "runtimeParams": self.get_runtime_params(),
            "contextMode": self.runtime_params.get("context_mode", DEFAULT_CONTEXT_MODE),
            "activeCodingThreads": [] if is_agent else list(self._active_coding_runners.keys()),
            "reasoningTelemetry": self.get_reasoning_telemetry(),
            "sharedVramStats": shared_vram_pub,
            "busSlotRibbon": slot_ribbon_pub,
            "skinId": self.active_skin_id,
            "skins": self.discover_skins(),
            "activeLens": active_lens_pub,
            "lenses": vis_graph["lenses"],
            "snapshots": self.list_snapshots(actor=eff_view.principal, view=eff_view),
            "entities": vis_graph["entities"],
            "edges": vis_graph["edges"],
            "activeBricks": bricks_pub,
            "vaultBricks": vault_pub,
            "headroomStaged": self.list_headroom_staged(view=eff_view),
            "workingMemory": self.working_memory.for_model(self.working_memory.snapshot()) if is_agent else self.working_memory.snapshot(),
            "autonomousKvOs": self.autonomous_kv_os,
            "brickPageMap": page_map_pub,
            "virtualAddressZones": zones_pub,
            "lastMount": last_mount_pub,
            "vramMap": vram_map_pub,
            "vramConservationHistory": vram_map_pub.get("vram_conservation_history", []),
            "vramConservationStatus": vram_map_pub.get("vram_conservation_status"),
            "perfSummary": (
                self.get_perf_snapshot(view=eff_view).get("summary", {})
                if is_agent
                else self.perf.summary(engine_metrics=gm)
            ),
            "threads": threads_pub,
            "activeThreadId": active_tid,
            "cloudTold": bool(self.time_machine.get_meta("cloud_told")),
            "webmcpTools": webmcp_pub,
            "pendingApprovals": approvals_pub,
            "undoStack": undo_pub,
            "notices": [] if is_agent else self.standing_notices(),
            "yesForRun": [] if is_agent else self.agent_runs.yes_now(),
            "notice_buttons": [] if is_agent else self.notice_buttons(),
            "awayFiles": [] if is_agent else self.away_files(),
            "pilots": {} if is_agent or self.pilots is None else self.pilots.for_the_page(),
            "cuts": {} if is_agent else self.cuts_for_the_page(),
            "t3Tombstones": tombstones_pub,
            "lastSwarmRun": swarm_pub,
            "lastSwarmGantt": swarm_gantt_pub,
            "lastBusMutation": bus_mut_pub,
        }
        if not is_agent:
            state["guardrailsSummary"] = self.guardrails.get_summary()
            state["recentAudit"] = self.guardrails.recent_audit(limit=25)
            if getattr(self, "mcp_client", None) is not None:
                state["mcpServers"] = self.mcp_client.list_servers()
            if getattr(self, "tool_registry", None) is not None:
                state["progressiveDiscovery"] = self.tool_registry.build_compact_directory()
                state["skillsAndRules"] = self.tool_registry.list_skills_and_rules()
                state["extensions"] = self.tool_registry.list_extensions()
            if active_tid and getattr(self, "time_machine", None) is not None:
                state["activeTimelineSummary"] = self.time_machine.get_timeline_summary(active_tid)
                state["timelineCounters"] = self.get_timeline_counters()
        return state

    # ------------------------------------------------------------------
    # Wave 2: Hardware Probe, Live Adapter Hot-Swap & Verified Proposals
    # ------------------------------------------------------------------

    def probe_hardware(self, *, probe_ports: bool = True, timeout_s: float = 0.35) -> dict[str, Any]:
        """Return CPU-only hardware telemetry, loopback port discovery, and Apache-2.0 tier catalog."""
        res = _probe_hardware_system(probe_ports=probe_ports, timeout_s=timeout_s)
        res["current_adapter"] = {
            "name": getattr(self.adapter, "name", "unknown"),
            "base_url": getattr(self.adapter, "base_url", None),
            "default_model": getattr(self.adapter, "default_model", None),
            "min_thinking_max_tokens": MIN_THINKING_MAX_TOKENS,
            "configured_max_tokens": enforce_thinking_max_tokens(
                getattr(self, "default_max_tokens", DEFAULT_THINKING_MAX_TOKENS)
            ),
        }
        return res

    def build_install_proposal(
        self,
        *,
        tier_id: Optional[str] = None,
        repo_id: Optional[str] = None,
        filename: Optional[str] = None,
        expected_sha256: Optional[str] = None,
    ) -> dict[str, Any]:
        """Return a strictly human-press-only Hugging Face install proposal (`SNAP-R301`, never auto-downloads)."""
        return build_hf_install_proposal(
            tier_id=tier_id,
            repo_id=repo_id,
            filename=filename,
            expected_sha256=expected_sha256,
        )

    def reconfigure_adapter(
        self,
        *,
        adapter_type: str,
        base_url: str,
        default_model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        api_key: Optional[str] = None,
        actor: str = "human",
    ) -> dict[str, Any]:
        """Live hot-swap Studio's Layer-0 KVBackendAdapter without restarting Studio.

        Enforces Dylan's hard `>= 65,536` (`64k`) output token floor on thinking/reasoning
        models and resets stale engine brick-ID caches so the next sync cleanly binds
        to the newly selected backend.
        """
        if actor != "human":
            raise PermissionError("Adapter reconfiguration requires human principal")

        norm_type = str(adapter_type or "").strip().lower()
        clean_url = validate_backend_url(base_url)
        eff_max_tokens = enforce_thinking_max_tokens(max_tokens)
        clamped_from_floor = max_tokens is not None and int(max_tokens) < MIN_THINKING_MAX_TOKENS

        with self._lock:
            dpo_scale = float(self.runtime_params.get("dpo_scale", DEFAULT_DPO_SCALE))
            loop_prof = str(self.runtime_params.get("loop_detector_profile", DEFAULT_LOOP_DETECTOR_PROFILE))
            loop_mode = str(self.runtime_params.get("loop_breaker_mode", DEFAULT_LOOP_BREAKER_MODE))
            prev_adapter = getattr(self.adapter, "name", "unknown")
            prev_url = getattr(self.adapter, "base_url", "")

            if norm_type == "helios":
                new_adapter: KVBackendAdapter = HeliosAdapter(
                    base_url=clean_url,
                    dpo_scale=dpo_scale,
                    loop_breaker_mode=loop_mode,
                )
            elif norm_type in ("llama_cpp", "llama.cpp", "llamacpp"):
                new_adapter = LlamaCppAdapter(
                    base_url=clean_url,
                    default_model=str(default_model or "kvlink-ecs").strip() or "kvlink-ecs",
                    dpo_scale=dpo_scale,
                    loop_detector_profile=loop_prof,
                    loop_breaker_mode=loop_mode,
                )
            elif norm_type in ("openai", "openai_fallback", "ollama", "lmstudio"):
                new_adapter = OpenAIFallbackAdapter(
                    base_url=clean_url,
                    api_key=str(api_key or ""),
                    default_model=str(default_model or "qwen4-thinking").strip() or "qwen4-thinking",
                    dpo_scale=dpo_scale,
                    loop_breaker_mode=loop_mode,
                )
            else:
                raise ValueError(
                    f"Unsupported adapter_type {adapter_type!r} (expected 'helios', 'llama_cpp', or 'openai')"
                )

            if hasattr(new_adapter, "set_loop_detector_profile"):
                try:
                    new_adapter.set_loop_detector_profile(loop_prof)
                except Exception:
                    pass

            previous = self.adapter
            self.adapter = new_adapter
            self.default_max_tokens = eff_max_tokens
            self._active_helios_ids.clear()
            self._active_brick_keys.clear()
            # Stored KV belongs to the server that made it. The bricks stay; the new server reads their text.
            for b in (*self.active_bricks, *self.vault_bricks.values()):
                b["residency"] = "TEXT_ONLY"
                for key in ("helios_brick_id", "last_mount_source", "state_kind"):
                    b.pop(key, None)
            self.bus_revision += 1

        self.kept.clear()
        if isinstance(previous, HeliosAdapter):
            previous.release_reader(self)
        health = self.adapter.health()
        if health.get("live"):
            self._try_sync_kv_nonfatal()
        self.guardrails.record_audit(
            event="adapter.reconfigure",
            actor=actor,
            target=clean_url,
            decision="ALLOW",
            reason=f"{prev_adapter}({prev_url}) -> {self.adapter.name}({clean_url}) max_tokens={eff_max_tokens}",
        )
        self.emit(
            "state_sync",
            {
                "reason": "adapter_reconfigured",
                "adapter": self.adapter.name,
                "base_url": clean_url,
                "live": bool(health.get("live")),
                "max_tokens": eff_max_tokens,
            },
        )
        return {
            "ok": True,
            "adapter": self.adapter.name,
            "base_url": clean_url,
            "default_model": getattr(self.adapter, "default_model", default_model),
            "max_tokens": eff_max_tokens,
            "min_thinking_max_tokens": MIN_THINKING_MAX_TOKENS,
            "clamped_to_64k_floor": clamped_from_floor,
            "health": health,
        }

    def known_servers(self) -> tuple[list[dict[str, Any]], str]:
        """The servers of the person's settings file and those found on this computer; and what is wrong with that file. Nobody is asked."""
        said = servers.named()
        return [dict(s) for s in (*said["servers"], *self._servers_here)], said["trouble"]

    def look_for_servers(self) -> None:
        self._servers_here = servers.on_this_computer()

    def register_backbone_audio_url_overrides(
        self,
        *,
        igor_audio_url: Optional[str] = None,
        qwen4_audio_url: Optional[str] = None,
    ) -> dict[str, str]:
        """Register CLI endpoint overrides in the backbone catalog without hijacking the active Brain's protocol."""
        from kvlink.studio.pipeline_topology import validate_lan_url

        with self._lock:
            if igor_audio_url is not None and str(igor_audio_url).strip():
                clean_igor = validate_lan_url(str(igor_audio_url), field_name="igor_audio_url")
                self._backbone_audio_url_overrides["sglang_precomputed_embeddings"] = clean_igor
                self._backbone_audio_url_overrides["muse_glimmer"] = clean_igor
            if qwen4_audio_url is not None and str(qwen4_audio_url).strip():
                clean_qwen4 = validate_lan_url(str(qwen4_audio_url), field_name="qwen4_audio_url")
                self._backbone_audio_url_overrides["flare_audio_embeds"] = clean_qwen4
                self._backbone_audio_url_overrides["qwen4"] = clean_qwen4
            return dict(self._backbone_audio_url_overrides)

    def select_backend(
        self,
        payload: Mapping[str, Any],
        *,
        chimera: Any = None,
        chimera_mode: str = "auto",
        actor: str = "human",
    ) -> dict[str, Any]:
        """Hot-swap the active LLM backbone live + coordinate Ear auto-reload (loopback/LAN guarded, standing 256k/64k ceiling)."""
        from kvlink.studio.pipeline_topology import (
            _format_active_backbone_label,
            _infer_backbone_family,
            _protocol_for_family,
            build_available_platoear_adapters,
            infer_hidden_size_for_model,
            probe_backend_endpoint,
            select_best_platoear_adapter,
            validate_lan_url,
        )

        if actor != "human":
            raise PermissionError("Backend selection requires human principal")
        data = dict(payload or {})
        backbone_id = str(data.get("backbone_id") or data.get("id") or "").strip()

        all_known: list[dict[str, Any]] = []
        for item in self.known_servers()[0]:
            ov = self._backbone_audio_url_overrides.get(str(item.get("direct_audio_protocol") or ""))
            if ov:
                item["direct_audio_url"] = ov
            all_known.append(item)
        all_known.extend(dict(c) for c in self._custom_backbones)
        if self._boot_backbone:
            all_known.append(dict(self._boot_backbone))
        preset = next((p for p in all_known if p.get("id") == backbone_id), None) if backbone_id else None

        adapter_type = str(
            data.get("adapter")
            or data.get("adapter_type")
            or (preset.get("adapter") if preset else "")
            or "openai"
        ).strip().lower()
        raw_backend_url = str(
            data.get("backend_url")
            or data.get("base_url")
            or (preset.get("backend_url") if preset else "")
            or ""
        ).strip()
        clean_backend_url = validate_lan_url(raw_backend_url, field_name="backend_url")

        model_id = str(
            data.get("model_id")
            or data.get("default_model")
            or (preset.get("model_id") if preset else "")
            or next(iter(probe_backend_endpoint(clean_backend_url)["models"]), "")
        ).strip()
        if not model_id:
            raise ValueError(f"{clean_backend_url} does not say which model it has. Start it, or name the model.")
        hidden_size = infer_hidden_size_for_model(
            model_id,
            backbone_id,
            explicit=data.get("hidden_size") or (preset.get("hidden_size") if preset else None),
        )
        brain_family = _infer_backbone_family(model_id, backbone_id, hidden_size)
        direct_audio_protocol = str(
            data.get("direct_audio_protocol")
            or (preset.get("direct_audio_protocol") if preset else "")
            or _protocol_for_family(brain_family, hidden_size)
        ).strip()

        raw_igor_url = data.get("igor_audio_url")
        if raw_igor_url is None and direct_audio_protocol == "sglang_precomputed_embeddings":
            raw_igor_url = (
                (preset.get("direct_audio_url") if preset else None)
                or self._backbone_audio_url_overrides.get("sglang_precomputed_embeddings")
                or clean_backend_url
            )
        clean_igor_url = (
            validate_lan_url(str(raw_igor_url), allow_empty=True, field_name="igor_audio_url")
            if raw_igor_url is not None
            else None
        )

        raw_flare_url = data.get("qwen4_audio_url") if data.get("qwen4_audio_url") is not None else data.get("flare_audio_url")
        if raw_flare_url is None and direct_audio_protocol == "flare_audio_embeds":
            raw_flare_url = (
                (preset.get("direct_audio_url") if preset else None)
                or self._backbone_audio_url_overrides.get("flare_audio_embeds")
                or clean_backend_url
            )
        clean_flare_url = (
            validate_lan_url(str(raw_flare_url), allow_empty=True, field_name="flare_audio_url")
            if raw_flare_url is not None
            else None
        )
        active_direct_audio_url = (
            (clean_igor_url or clean_backend_url)
            if direct_audio_protocol == "sglang_precomputed_embeddings"
            else (clean_flare_url or clean_backend_url)
        )

        # Enforce standing 256k default / >= 64k floor (never silent cap)
        req_max = data.get("max_tokens")
        eff_max = enforce_thinking_max_tokens(
            int(req_max) if req_max is not None else DEFAULT_THINKING_MAX_TOKENS
        )

        reconf = self.reconfigure_adapter(
            adapter_type=adapter_type,
            base_url=clean_backend_url,
            default_model=model_id,
            max_tokens=eff_max,
            api_key=data.get("api_key"),
            actor=actor,
        )

        eff_id = backbone_id or f"custom_{hashlib.sha256(f'{adapter_type}:{clean_backend_url}:{model_id}'.encode()).hexdigest()[:8]}"
        eff_label = str(
            data.get("label")
            or (preset.get("label") if preset else "")
            or _format_active_backbone_label(model_id, clean_backend_url, adapter_type, hidden_size=hidden_size)
        )

        with self._lock:
            self._active_backbone_id = eff_id
            self._active_backbone_hidden_size = hidden_size
            if preset is None and not any(b.get("id") == eff_id for b in self._custom_backbones):
                self._custom_backbones.append(
                    {
                        "id": eff_id,
                        "label": eff_label,
                        "adapter": adapter_type,
                        "backend_url": clean_backend_url,
                        "model_id": model_id,
                        "context_window": int(data.get("context_window") or 262_144),
                        "hidden_size": hidden_size,
                        "target_backbone_family": brain_family,
                        "kv_native_supported": adapter_type in ("helios", "llama_cpp"),
                        "direct_audio_protocol": direct_audio_protocol,
                        "direct_audio_url": active_direct_audio_url,
                        "builtin": False,
                    }
                )

        auto_synced_ear: Optional[dict[str, Any]] = None
        if chimera is not None:
            try:
                chimera.sync_from_kernel(
                    self,
                    mode=chimera_mode,
                    igor_audio_url=clean_igor_url if direct_audio_protocol == "sglang_precomputed_embeddings" else "",
                    qwen4_audio_url=clean_flare_url if direct_audio_protocol == "flare_audio_embeds" else "",
                    direct_audio_protocol=direct_audio_protocol,
                )
            except Exception:
                pass

            auto_sync_ear = data.get("auto_sync_ear", True) is not False
            adapter_override = str(data.get("adapter_override") or "").strip() or None
            if auto_sync_ear:
                try:
                    avail_adapters = build_available_platoear_adapters(self, chimera)
                    chosen_ear = select_best_platoear_adapter(
                        avail_adapters,
                        target_hidden_size=hidden_size,
                        target_backbone_family=brain_family,
                        adapter_override=adapter_override,
                    )
                    if chosen_ear is not None and hasattr(chimera, "update_pipeline"):
                        ear_url_live = str(getattr(getattr(chimera, "endpoints", None), "ear_url", "") or "").strip()
                        should_reload = bool(ear_url_live) and (data.get("reload_ear_sidecar", True) is not False)
                        ear_res = chimera.update_pipeline(
                            {
                                "adapter_id": chosen_ear["adapter_id"],
                                "ear_version": chosen_ear["ear_version"],
                                "hidden_size": int(chosen_ear["target_hidden_size"]),
                                "checkpoint_path": chosen_ear.get("checkpoint_path"),
                                "enforce_unit_rms": bool(chosen_ear["enforce_unit_rms"]),
                                "reload_sidecar": should_reload,
                            }
                        )
                        sidecar_rcpt = ear_res.get("sidecar_reload") if isinstance(ear_res, Mapping) else None
                        auto_synced_ear = {
                            "adapter_id": chosen_ear["adapter_id"],
                            "ear_version": chosen_ear["ear_version"],
                            "target_hidden_size": int(chosen_ear["target_hidden_size"]),
                            "target_backbone_family": chosen_ear["target_backbone_family"],
                            "direct_audio_protocol": chosen_ear["direct_audio_protocol"],
                            "enforce_unit_rms": bool(chosen_ear["enforce_unit_rms"]),
                            "checkpoint": chosen_ear.get("checkpoint"),
                            "checkpoint_path": chosen_ear.get("checkpoint_path"),
                            "adapter_override_used": bool(adapter_override),
                            "reloaded": bool(isinstance(sidecar_rcpt, Mapping) and sidecar_rcpt.get("ok")),
                            "sidecar_reload": sidecar_rcpt,
                        }
                except Exception:
                    auto_synced_ear = None

        return {
            "ok": True,
            "backbone_id": eff_id,
            "label": eff_label,
            "adapter": reconf["adapter"],
            "backend_url": clean_backend_url,
            "model_id": model_id,
            "hidden_size": hidden_size,
            "target_backbone_family": brain_family,
            "direct_audio_protocol": direct_audio_protocol,
            "direct_audio_url": active_direct_audio_url,
            "max_tokens": reconf["max_tokens"],
            "reconfigure": reconf,
            "auto_synced_ear": auto_synced_ear,
        }

    def swap_ear(
        self,
        payload: Mapping[str, Any],
        *,
        chimera: Any,
        chimera_mode: str = "auto",
        actor: str = "human",
        default_auto_sync_brain: bool = True,
        default_reload_sidecar: bool = True,
    ) -> dict[str, Any]:
        """Swap Audio IN (PlatoEar) adapter with optional coordinated Brain sync & structured `mismatch_fix`."""
        from kvlink.studio.pipeline_topology import (
            build_pipeline_topology,
            find_matching_backbone_for_adapter,
        )

        if actor != "human":
            raise PermissionError("Pipeline ear swap requires human principal")
        data = dict(payload or {})
        auto_sync_brain = bool(data.get("auto_sync_brain", default_auto_sync_brain))

        is_ear_change = any(
            k in data and data.get(k) is not None
            for k in ("adapter_id", "ear_version", "ear_bridge_version", "checkpoint_path", "hidden_size")
        )
        if "reload_sidecar" not in data and default_reload_sidecar and is_ear_change:
            has_ear_ep = bool(
                str(data.get("ear_url") or getattr(getattr(chimera, "endpoints", None), "ear_url", "") or "").strip()
            )
            if has_ear_ep:
                data["reload_sidecar"] = True

        pipe_res = chimera.update_pipeline(data)

        auto_swapped_brain: Optional[dict[str, Any]] = None
        mismatch_fix: Optional[dict[str, Any]] = None

        if is_ear_change:
            topo_now = build_pipeline_topology(
                self,
                chimera,
                custom_backbones=getattr(self, "_custom_backbones", None),
                boot_backbone=getattr(self, "_boot_backbone", None),
                active_backbone_id=getattr(self, "_active_backbone_id", None),
            )
            ear_info = topo_now["audio_in"]
            brain_info = topo_now["brain"]["active"]
            ear_dim = int(ear_info.get("target_hidden_size") or ear_info.get("hidden_size") or 0)
            brain_dim = int(brain_info.get("hidden_size") or 0)
            if ear_dim > 0 and brain_dim > 0 and ear_dim != brain_dim:
                rec_bb = find_matching_backbone_for_adapter(
                    topo_now["brain"]["available_backbones"],
                    ear_info,
                )
                if auto_sync_brain and rec_bb is not None:
                    auto_swapped_brain = self.select_backend(
                        {
                            "backbone_id": rec_bb["id"],
                            "adapter": rec_bb.get("adapter"),
                            "backend_url": rec_bb.get("backend_url"),
                            "model_id": rec_bb.get("model_id"),
                            "auto_sync_ear": False,
                        },
                        chimera=chimera,
                        chimera_mode=chimera_mode,
                        actor=actor,
                    )
                else:
                    mismatch_fix = {
                        "available": rec_bb is not None,
                        "ear_adapter_id": ear_info.get("adapter_id"),
                        "ear_hidden_size": ear_dim,
                        "brain_hidden_size": brain_dim,
                        "recommended_backbone_id": rec_bb.get("id") if rec_bb else None,
                        "recommended_label": rec_bb.get("label") if rec_bb else None,
                        "recommended_hidden_size": rec_bb.get("hidden_size") if rec_bb else None,
                        "action_endpoint": "/api/studio/pipeline/swap_backbone",
                        "payload": {"backbone_id": rec_bb["id"], "auto_sync_ear": False} if rec_bb else None,
                    }

        return {
            **pipe_res,
            "auto_swapped_brain": auto_swapped_brain,
            "mismatch_fix": mismatch_fix,
        }

    # ------------------------------------------------------------------
    # Wave 3: Companion KB (`docs_kb`), `canon:docs_md:v1` Pin & MCP Bridge
    # ------------------------------------------------------------------

    @property
    def docs_kb(self) -> CompanionKBIndex:
        with self._lock:
            if self._docs_kb is None:
                self._docs_kb = CompanionKBIndex(db_path=self.state_dir / "docs_kb.db")
            return self._docs_kb

    @property
    def mcp_bridge(self) -> StudioMCPBridge:
        with self._lock:
            if self._mcp_bridge is None:
                self._mcp_bridge = StudioMCPBridge(self)
            return self._mcp_bridge

    def pin_companion_kb_brick(self, *, actor: str = "human") -> dict[str, Any]:
        """1-click read-only `canon:docs_md:v1` Companion KB brick pin (`0 B` SSD wear)."""
        if actor != "human":
            raise PermissionError("Pinning Companion KB brick requires human principal")
        spec = self.docs_kb.build_kvb3_pin_payload()
        with self._lock:
            existing = next((p for p in self.pinned_libraries if p.get("id") == spec["brick_id"]), None)
            entry = {
                "id": spec["brick_id"],
                "name": spec["title"],
                "kind": "companion_kb",
                "primer_id": spec["primer_id"],
                "read_only": True,
                "ssd_wear_bytes": 0,
                "content_sha256": spec["content_sha256"],
                "estimated_tokens": spec["estimated_tokens"],
                "source_doc": spec["source_doc"],
                "pinned_at": round(time.time(), 3),
            }
            if existing is None:
                self.pinned_libraries.append(entry)
            else:
                existing.update(entry)
        self._save_persisted_pinned_libraries()
        self.guardrails.record_audit(
            event="kb.pin_brick",
            actor=actor,
            target=spec["brick_id"],
            decision="ALLOW",
            reason=f"Pinned read-only Companion KB ({spec['primer_id']}, 0 B SSD wear)",
        )
        self.emit("state_sync", {"reason": "kb_brick_pinned", "brick_id": spec["brick_id"]})
        return {k: v for k, v in spec.items() if k != "text"}

    def evict_mounted_bricks(self) -> dict[str, Any]:
        """Evict all engine-mounted KV bricks owned by this StudioKernel cleanly (zero leaks on shutdown)."""
        handles: set[str] = set()
        with self._lock:
            handles.update(h for h in self._active_helios_ids.values() if h)
            handles.update(self._in_memory)
            self._active_helios_ids.clear()
            self._active_brick_keys.clear()
            self.brick_page_map.clear()
            self._last_mounted_brick_ids.clear()
        managed = getattr(self.adapter, "_managed", None)
        if isinstance(managed, set):
            handles.update(h for h in list(managed) if h)
        engine_handles = sorted(handles)
        if not engine_handles:
            return {"ok": True, "evicted": [], "count": 0}
        batch_evict = getattr(self.adapter, "_evict_handles", None)
        if callable(batch_evict):
            try:
                res = batch_evict(engine_handles)
                return {"ok": bool(res.get("ok", True)), "evicted": engine_handles, "count": len(engine_handles), **res}
            except Exception as exc:
                return {"ok": False, "evicted": [], "count": 0, "error": str(exc)}
        evicted: list[str] = []
        for hid in engine_handles:
            try:
                self.adapter.evict_brick(hid)
                evicted.append(hid)
            except Exception:
                pass
        return {"ok": True, "evicted": evicted, "count": len(evicted)}

    def close(self) -> None:
        """Evict mounted KV bricks (best-effort) and release Studio resources cleanly on shutdown."""
        self.terminals.close_all()
        self.deck.note()
        self.undo_kept.close()
        self.shelf.close()
        with self._lock:
            self._closed = True
            if self._front_timer is not None:
                self._front_timer.cancel()
            self._parked.clear()
            self._spares.clear()
        self.kept.close()
        self.on_save.close()
        self._fronts.close()
        try:
            clean = bool(self.evict_mounted_bricks().get("ok"))
        except Exception:
            clean = False
        self.kept.neighbours.close(clean)
        self.on_card.note()
        self.record.close()
        for attr in ("time_machine", "mem_search", "catalog"):
            obj = getattr(self, attr, None)
            closer = getattr(obj, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception:
                    pass

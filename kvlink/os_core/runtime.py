"""Headless Pi-inspired KV-Block-Native Agent OS v2 Runtime (`KVOSRuntime`).

Unites:
  - `BackendBridge` normalizing any Layer-0 `KVBackendAdapter` (`HeliosAdapter` | `LlamaCppAdapter` |
    `TransformersKVAdapter` | `OpenAIFallbackAdapter`) with hard 64k floor & generation telemetry
  - Immutable Slot-0 `T0` repo anchor (Engine Law #10: `primer == Slot 0`, 0 cascade)
  - Minimalist KV-native workspace tools (`read`, `write`, `edit`, `bash` with hash-diff auto-refresh)
  - True Copy-on-Write (CoW) append-only JSONL `SessionTree` (`/tree`, `/fork`, `/switch`,
    `/bookmark`, `/diff-branch`, `/gc`) preserving referenced historical engine handles in `RAM_WARM`
    and restoring `W0` `WorkingMemoryBoard` state verbatim at 0 prefill
  - `ASTSymbolIndex` & `ASTQuickLinker` (`/ast-mount`) enforcing Laws #1, #3, #5, #8, #9
  - Two-layer `KVCompactor` (`/compact`, `/compact-auto`) combining lossless VRAM LRU offload
    and `W0` `<kv_commit>` ingestion
  - `ConstitutionalWatcher` (`/watch`) compiling standing-order rule packs ONCE behind `T0`
    and auditing candidate mutations at 0 workspace re-prefill
  - Minimalist bounded `AgentLoop` with veto bounce-back self-correction
  - Hot-reloadable `/reload` veto-capable `ExtensionManager`
"""
from __future__ import annotations

import contextlib
import functools
import json
import math
import os
import queue
import re
import shlex
import sqlite3
import tempfile
import threading
import time
import urllib.error
from contextlib import closing
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Iterator, Mapping, NamedTuple, Optional, Sequence

from kvlink import kept_start
from kvlink.front_message import FRONT_MESSAGE
from kvlink.known_folder import born, claim
from kvlink.join_table import ensure_warm_manifold_floor, estimate_tokens
from kvlink.shown_name import shown_name
from kvlink.studio.adapters import (
    AUTO_COMPOSE_MODE,
    COMPOSE_MODES,
    DEFAULT_THINKING_MAX_TOKENS,
    HeliosAdapter,
    HOW_NAMES_ARE_READ,
    KVBackendAdapter,
    MIN_THINKING_MAX_TOKENS,
    OTHER_SERVICES,
    BackendCapability,
    BackendTier,
    OpenAIFallbackAdapter,
    ServerBusyError,
    _sanitize_brick_body_text,
    body_of,
    create_adapter_from_spec,
    make_delimited_brick_prefix,
    service_of,
    sha12,
    split_model_spec,
)
from kvlink.studio.agent_gateway import (
    CoWEvent,
    ContextLifecycleManager,
    ResetDecision,
    WorkspaceCoWTracker,
    incremental_patch_l3_section,
)
from kvlink.folder_walk import PICTURE_LIMIT, walk_names
from kvlink.studio import after_edit, asked_file, full_card
from kvlink.studio.brick_fronts import RECIPE, RECIPES
from kvlink.studio.cloud_models import (
    ADDRESS_VARIABLES,
    CLAUDE,
    GEMINI,
    NAMES,
    OFFICIAL_ADDRESSES,
    OPENAI,
    BrokeOff,
    is_official,
    shown_address,
    usual_address,
)
from kvlink.studio.config_registry import RuntimeConfigStore, workspace_config_path
from kvlink.studio.cuts import WAITS, state_folder
from kvlink.studio.servers import ADAPTERS, NOT_ASKED, RUNS, Known, about, find, place, remember
from kvlink.studio.guardrails import GuardrailsEngine, goes_by_name
from kvlink.studio.hippocampal_index import HippocampalIndex
from kvlink.studio.memory_core import (
    CoreIntegrityError,
    CausalEvent,
    MemoryCore,
    SoulBasis,
    compose_cores,
    create_core,
    list_soul_presets,
    load_checkpoint,
    resolve_soul_preset,
    save_checkpoint,
)
from kvlink.studio.hidden_output import HiddenMeanwhile
from kvlink.studio.kept import Neighbours, text_part
from kvlink.studio.line_ends import text_of
from kvlink.studio.renames import text_mark
from kvlink.studio.time_machine import StudioTimeMachineDB
from kvlink.switches import by_command
from kvlink.forgotten_notes import ForgottenNotes, of_capsule
from kvlink.talk_place import TalkPlace

from .agent_loop import AgentLoop
from .ast_mount import ASTQuickLinker, ASTSymbolIndex, files_in_order
from .backend_bridge import (
    DEFAULT_ORACLE_DOSSIER_BUDGET_TOKENS,
    BackendBridge,
    TwoPlanePrompt,
    TwoPlanePromptBuilder,
    consult_oracle as _consult_oracle_helper,
)
from .backend_discovery import backend_error_message, classify_url_network_scope, fitting, is_loopback_or_private_lan, model_at_home
from .card_room import CardRoom
from .compactor import KVCompactor
from .conversation import Conversation
from .discovery import (
    ContextFile,
    PromptTemplate,
    SkillEntry,
    discover_context_files,
    discover_prompt_templates,
    discover_skills,
    expand_prompt_template,
    load_skill_body,
    render_context_files_section,
    render_skill_index,
)
from .disk_look import TICK_NS, DiskLook
from .extensions import ExtensionManager, GateDecision
from .forget import elsewhere, forget, notes_shown, owed_here, settle
from .load_in_chat import ONLY_A_PERSON
from .mcp_experts import MCPToolExpertRegistry
from .quiet_repair import QuietRepair
from .saved_files import SavedFiles
from .session_tree import NotThere, SessionNode, SessionTree
from .told import lines_to_tell, may_be_told, without_forgotten
from .tools import _BASH_SCAN_SKIP_DIRS, CutWaits, FileNotLoaded, WorkspaceKVTools, WorkspaceSecurityError, text_sha as _sha12
from .watcher import ConstitutionalWatcher, WatchReport

NEW_NAME = "it has another name now, and is hidden from models under it."


def _merge_gates(first: GateDecision, second: GateDecision) -> GateDecision:
    allowed = first.allowed and second.allowed
    if not allowed:
        action = "veto"
    elif first.action == "warn" or second.action == "warn":
        action = "warn"
    else:
        action = "allow"
    return GateDecision(
        allowed=allowed,
        action=action,
        reasons=list(first.reasons) + list(second.reasons),
        findings=list(first.findings) + list(second.findings),
    )


def _brick_body(rel_path: str, content: str) -> str:
    return f"# FILE: {shown_name(rel_path)}\n{content}\n"


class _Compiled(NamedTuple):
    """How a brick was compiled. Kept by handle: after a switch an older brick of the same file is in use again."""

    front: tuple[tuple[str, str], ...]  # the files before it, as (name, text it had then)
    body: str
    content: str  # the file's text, without title and filler
    cuts: int  # `CutList.version` when it was made
    slot0: str  # the text before the files
    left: frozenset[str] = frozenset()  # files in the front that had been taken out before it was made

    def stands_behind(self, rel_path: str) -> bool:
        return any(lid == rel_path for lid, _ in self.front)


class _Slot0(NamedTuple):
    """What the text before the files says of files. It is kept as long as it can be, so somebody has to know when it says too much."""

    names: tuple[str, ...]  # files that it names
    texts: frozenset[str]  # files of which it has lines
    notes: tuple[Path, ...]  # AGENTS.md and its like, and the skills, of which it has the descriptions
    cuts: int  # `CutList.version` when it was made
    more: str = ""  # the line that says that it does not name all


TABLE = "### LIVE MEMORY TABLE: WHAT IS LOADED NOW"


def put_away_line(names: Collection[str]) -> list[str]:
    """For the model: files that it can have back at once. No line if there are none."""
    return [f"PUT AWAY (not in front of you; read one and it is there at once): {', '.join(map(shown_name, names))}"] if names else []


class KVOSRuntime:
    """Headless, adapter-agnostic KV-block agent operating system v2 runtime."""

    def __init__(
        self,
        workspace_root: str | Path,
        adapter: KVBackendAdapter,
        *,
        session_path: Optional[str | Path] = None,
        extension_dirs: Optional[Sequence[str | Path]] = None,
        system_prompt: str = FRONT_MESSAGE,
        compose_mode: Optional[str] = None,
        watch_mode: str = "off",
        rules_dir: Optional[str | Path] = None,
        vram_token_budget: Optional[int] = None,
        is_thinking_model: Optional[bool] = None,
        classifier_adapter: Optional[KVBackendAdapter] = None,
        max_loop_rounds: Optional[int] = None,
        tier: Optional[str | BackendTier] = None,
        oracle_adapter: Optional[Any] = None,
        oracle_fn: Optional[Any] = None,
        core_path: Optional[str | Path] = None,
        soul_preset: str | SoulBasis = "strict_systems_engineer",
        context_window_tokens: int = 131_072,
        reset_fill_threshold: float = 0.75,
        expose_kv_tools: bool = False,
        time_machine_db: Optional[StudioTimeMachineDB | str | Path] = None,
        enable_time_machine: bool = True,
        time_machine_thread_id: Optional[str] = None,
        enable_pytest_memo: bool = False,
        enable_incremental_l3_patch: bool = False,
        l3_patch_fn: Optional[Any] = None,
        no_session: bool = False,
        no_context_files: bool = False,
        skill_paths: Sequence[str | Path] = (),
        prompt_template_paths: Sequence[str | Path] = (),
        allowed_tools: Optional[Sequence[str]] = None,
        excluded_tools: Optional[Sequence[str]] = None,
        no_tools: bool = False,
        offline: bool = False,
        state_dir: Optional[str | Path] = None,
        mcp_registry: Optional[MCPToolExpertRegistry] = None,
        mcp_config_paths: Optional[Sequence[str | Path]] = None,
        sidecar_url: Optional[str] = None,
        expose_mcp_tools: Optional[bool] = None,
        new_conversation: bool = False,
        talk_place: Optional[TalkPlace] = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.adapter = adapter
        self.oracle_adapter = oracle_adapter or getattr(adapter, "oracle_adapter", None)
        self._places: dict[str, Any] = {}  # by service: see `_remember_places`
        self.oracle_fn = oracle_fn
        self.offline: bool = bool(offline)
        self.no_session: bool = bool(no_session)
        self.no_context_files: bool = bool(no_context_files)
        self._skill_paths: tuple[str | Path, ...] = tuple(skill_paths or ())
        self._prompt_template_paths: tuple[str | Path, ...] = tuple(prompt_template_paths or ())
        self.bridge = BackendBridge(
            adapter,
            is_thinking_model=is_thinking_model,
            tier=tier,
            oracle_adapter=self.oracle_adapter,
        )
        self.system_prompt = system_prompt
        self._explicit_compose_mode = compose_mode
        self._auto_compose_mode = self.bridge.select_compose_mode(adapter)  # while the workspace has chosen nothing
        self._last_compose_mode: Optional[str] = None  # sent with the last question
        self._workspace_config = RuntimeConfigStore(workspace_config_path(self.workspace_root))
        self.compose_setting = self.bridge.compose_setting = self._workspace_config.compose_setting
        self.bridge.own_sampling = self._workspace_config.own_sampling
        self.bridge.loop_breaker = lambda: self._workspace_config.on_disk("loop_breaker_mode")  # Studio can change it meanwhile

        custom_state_dir = Path(state_dir).resolve() if state_dir is not None else None
        eff_state_dir = custom_state_dir if custom_state_dir is not None else (self.workspace_root / ".kv_os")
        self._state_dir = eff_state_dir
        self.talk_place = talk_place or TalkPlace(self.workspace_root, given=custom_state_dir)
        eff_session_path = None if self.no_session else Path(session_path or self.talk_place.folder / "session.jsonl")
        self.session_tree = SessionTree(eff_session_path, place=self.talk_place)
        if core_path is not None:
            core_path = self.talk_place.find(Path(core_path).resolve())
        self.conversation = Conversation(self, anew=new_conversation)
        ext_dirs = list(extension_dirs) if extension_dirs is not None else [eff_state_dir / "extensions"]
        self.extensions = ExtensionManager(ext_dirs)
        self.extensions.reload()

        # Thread-safe live mid-turn steering, follow-up queue & cooperative abort primitives
        self._steer_queue: queue.Queue[str] = queue.Queue()
        self._follow_up_queue: queue.Queue[str] = queue.Queue()
        self._abort_event: threading.Event = threading.Event()

        # Upward AGENTS.md/CLAUDE.md, progressive-disclosure SKILL.md index, and Markdown prompt templates
        self.context_files: list[ContextFile] = []
        self.why_older: Optional[Callable[[], str]] = None  # why the window has this agent and not the newer one, if it could have both
        self.skills: list[SkillEntry] = []
        self.prompt_templates: dict[str, PromptTemplate] = {}
        self._hidden_skills: set[Path] = set()
        self.rules = GuardrailsEngine(self.workspace_root)  # what KVDeck Studio hides in this folder is hidden here too
        if not no_session:
            claim(self.workspace_root, state_folder(self.rules.audit_path), always=False)
        self.neighbours = Neighbours((custom_state_dir or state_folder(self.rules.audit_path)) / "on_server", "chat", self.workspace_root)  # as the studio's

        # Two-layer compactor (Layer-1 lossless LRU offload + Layer-2 W0 WorkingMemoryBoard)
        self.compactor = KVCompactor(vram_token_budget=vram_token_budget)

        # Unified AST-CoW tracker + HippocampalIndex (behavioral_digest 3-hash + canonical AST)
        self.hippocampal_index = HippocampalIndex()
        self.cow_tracker = WorkspaceCoWTracker(self.hippocampal_index, skip_cosmetic=True)

        # Composable `.kvcore/` 4-layer memory core + 75% ContextLifecycleManager
        self.core_root: Path = (
            Path(core_path).resolve()
            if core_path is not None
            else self.talk_place.kvcore
        )
        self.core_checkpoints_dir: Path = self.talk_place.folder / "cores"
        self._l3_concept_map: str = ""
        self._scars: list[dict[str, Any]] = []
        self._wrap_deltas: list[dict[str, Any]] = []
        self._core_checkpoints: list[dict[str, Any]] = []
        self.memory_core: MemoryCore = self._init_memory_core(core_path=core_path, soul_preset=soul_preset)
        self.context_window_tokens: int = max(4096, int(context_window_tokens))
        self.context_lifecycle = ContextLifecycleManager(
            fill_threshold=reset_fill_threshold,
            default_max_tokens=DEFAULT_THINKING_MAX_TOKENS,
        )

        # AST symbol index + Quick-Linker
        self.ast_index = ASTSymbolIndex(self.workspace_root, db_path=":memory:", visible=lambda rel: self.tools.may_refresh(rel), may_enter=lambda folder: self.tools.may_enter(folder),
                                       left_out=lambda: self.tools.git_ignored(),
                                       cut_text=lambda path: self.tools.cut_text(path), cut_state=lambda rel: self.tools.cut_state(rel))
        self.ast_linker = ASTQuickLinker(self.workspace_root, self.ast_index, runtime=self)

        # KV-Remix ConstitutionalWatcher
        eff_rules_dir = Path(rules_dir) if rules_dir is not None else (eff_state_dir / "rules")
        watch_adapter = classifier_adapter if classifier_adapter is not None else adapter
        watch_bridge = (
            BackendBridge(watch_adapter)
            if classifier_adapter is not None
            else self.bridge
        )
        self.watcher = ConstitutionalWatcher(
            watch_adapter,
            bridge=watch_bridge,
            mode=watch_mode,
            rules_dir=eff_rules_dir,
            extensions=self.extensions,
        )
        self.last_watch_report: Optional[WatchReport] = None

        # Live KV bus tracking (true CoW handle-level + logical tracking)
        self._t0_text: str = ""
        self._t0_handle: Optional[str] = None
        self._slot0s: dict[str, _Slot0] = {}  # each text that has stood before the files -> what it says of them
        self._old_slot0s: set[str] = set()  # those with something that was cut out or hidden since: nothing made behind them is used again
        self._handles: dict[str, str] = {}  # logical_id -> active engine brick handle
        self._names_of_before = False  # whether these are names at a server that is not asked any more
        self.servers = Known()  # what the local model servers have said
        self._models_shown: list[dict[str, Any]] = []  # the list that the person has seen last, for its numbers
        self._content_shas: dict[str, str] = {}  # logical_id -> sha12(content)
        self._file_sources: dict[str, str] = {}  # logical_id -> latest disk text (for AST-CoW & TEXT_API)
        self._file_revs: dict[str, int] = {}  # logical_id -> monotonic semantic revision
        self._pending_notices: list[str] = []  # Law #15 declarative AST-signature notices for next turn
        self._last_delivered_notices: list[str] = []
        self._dirty_diffs: list[str] = []
        self._last_two_plane_prompt: Optional[TwoPlanePrompt] = None
        self._handle_tokens: dict[str, int] = {}  # engine_handle -> token count
        self._handle_to_logical: dict[str, str] = {}  # engine_handle -> logical_id
        self._vram_handles: set[str] = set()  # engine handles currently in VRAM
        self._ram_handles: set[str] = set()  # engine handles currently in RAM_WARM
        self._stripped_handles: set[str] = set()  # engine handles parked without their recurrent state
        self._following = False
        self._compiled: dict[str, _Compiled] = {}  # engine_handle -> its text and what it was compiled behind
        self.renamed: dict[str, str] = {}  # file -> the name that another program gave it, as far as this conversation knows
        self.was: dict[str, dict[str, Any]] = {}  # how such a file was under its first name (`disk_look._seen`)
        self.emptied: dict[str, int] = {}  # name in `renamed` -> how often the new file there was gone at a question too
        self._hidden_in_fronts: set[str] = set()  # files that a brick was compiled behind and that are hidden now (`_look_at_slot0`)
        self.compactor.board.files_in_front, self.compactor.board.may_rest_on = self._in_front, self._may_rest_on
        self.program_speaks = False  # a summary that comes with a command is a program's then, not the person's
        self.forgotten_notes = self.compactor.board.forgotten = ForgottenNotes(lambda: self.talk_place)
        self._cut_answers: Any = None
        self.compactor.board.repeats_a_cut = lambda note: self.cut_answers.goes(note)
        self.read_at: dict[str, float] = {}  # what is loaded -> when it was read, see `forget.elsewhere`
        self.looked_for_forgotten = time.time()
        self.forgotten_known: Any = None  # the state of the list that the kept bookmarks were held to
        self.owed: dict[str, dict[str, str]] = {}  # model server -> pieces that are to be deleted there, and the forgotten file that is in them
        self.repairs = QuietRepair(self)
        self.asker = after_edit.Asker()  # of the question that is answered now, see `_due_as_text`
        self.room = CardRoom(self)
        self.disk = DiskLook(self)
        self.saved = SavedFiles(self)
        self.last_not_loaded: list[str] = []  # after a switch or a fork: one line for each file that could not be compiled
        self._mounted: list[str] = []  # ordered logical IDs active in VRAM (excluding t0)
        self._ram_warm: set[str] = set()  # logical IDs offloaded in Host CPU RAM
        self._pinned: set[str] = set()  # pinned logical IDs protected from LRU offload
        self._w0_capsules: list[dict[str, Any]] = []
        self._last_join_table: str = ""
        self._tm_turn_index: int = 0
        self.enable_incremental_l3_patch: bool = bool(enable_incremental_l3_patch)
        self._l3_patch_fn: Optional[Any] = l3_patch_fn
        self._tm_thread_id: str = str(time_machine_thread_id or f"kvdeck_{_sha12(str(self.workspace_root))}")
        self._owns_time_machine: bool = False
        self.time_machine: Optional[StudioTimeMachineDB] = None
        if enable_time_machine:
            if isinstance(time_machine_db, StudioTimeMachineDB):
                self.time_machine = time_machine_db
            else:
                tm_path = (
                    Path(time_machine_db)
                    if time_machine_db is not None
                    else self.talk_place.folder / "time_machine.sqlite"  # with the talks. In the project Git would take it along
                )
                if time_machine_db is None:
                    self.talk_place.note()
                with contextlib.suppress(OSError, sqlite3.Error):  # not to be written, as after root in a container: the chat goes without it
                    self.time_machine = StudioTimeMachineDB(tm_path, workspace_root=self.workspace_root)
                    self._owns_time_machine = True
            thread = {"id": self._tm_thread_id, "title": f"KVDeck CLI ({self.workspace_root.name})", "context_mode": self.tier.value}
            try:
                if self.time_machine is not None:
                    self.time_machine.save_thread(thread)
            except sqlite3.OperationalError:
                self.time_machine = None

        self.sidecar_url: Optional[str] = (
            str(sidecar_url).strip().rstrip("/") if sidecar_url and str(sidecar_url).strip() else None
        )
        self.last_check_report: Optional[dict[str, Any]] = None
        self.mcp_experts: MCPToolExpertRegistry = (
            mcp_registry
            if mcp_registry is not None
            else MCPToolExpertRegistry(
                self.workspace_root,
                state_dir=self._state_dir,
                config_paths=mcp_config_paths,
                sidecar_url=self.sidecar_url,
            )
        )

        self.tools = WorkspaceKVTools(
            self.workspace_root,
            on_mount_file=self.mount_file_text,
            on_patch_file=self.patch_file_text,
            on_before_write=self._gate_write,
            on_before_edit=self._gate_edit,
            on_before_bash=self._gate_bash,
            on_list_tracked_files=self._tracked_workspace_files,
            on_file_deleted=self._handle_deleted_file,
            enable_pytest_memo=enable_pytest_memo,
            mcp_registry=self.mcp_experts,
            on_before_mcp_call=lambda payload: self.extensions.emit_gate("on_before_tool", payload),
            rules=self.rules,
        )
        self.tools.asks_first = lambda: self._workspace_config.on_disk("agent_commands") == "ask"
        self.reload_discovery()
        self.agent_loop = AgentLoop(
            self,
            max_rounds=max_loop_rounds,
            expose_kv_tools=expose_kv_tools,
            expose_mcp_tools=expose_mcp_tools,
            allowed_tools=allowed_tools,
            excluded_tools=excluded_tools,
            no_tools=no_tools,
        )

    def _init_memory_core(
        self,
        *,
        core_path: Optional[str | Path],
        soul_preset: str | SoulBasis,
    ) -> MemoryCore:
        if core_path is not None:
            cp = Path(core_path).resolve()
            if (cp / "manifest.json").is_file():
                core = load_checkpoint(cp)
                self._load_sidecar_episodic(cp)
                return core
            if (cp / "01_soul" / "basis.json").is_file():
                basis_data = json.loads((cp / "01_soul" / "basis.json").read_text(encoding="utf-8"))
                soul = SoulBasis.from_dict(basis_data)
                core = create_core(
                    core_id=cp.name.replace(".kvcore", "") or self.workspace_root.name or "workspace",
                    soul_preset=soul,
                    workspace_root=self.workspace_root,
                )
                self._load_sidecar_episodic(cp)
                return core
        return create_core(
            core_id=self.workspace_root.name or "workspace",
            soul_preset=soul_preset,
            workspace_root=self.workspace_root,
        )

    def _load_sidecar_episodic(self, base_dir: Path) -> None:
        ep_dir = base_dir / "02_episodic"
        if not ep_dir.is_dir():
            return
        cmap = ep_dir / "l3_concept_map.md"
        if cmap.is_file():
            self._l3_concept_map = cmap.read_text(encoding="utf-8")
        scars_p = ep_dir / "scars.jsonl"
        if scars_p.is_file():
            self._scars = [
                json.loads(ln) for ln in scars_p.read_text(encoding="utf-8").splitlines() if ln.strip()
            ]
        deltas_p = ep_dir / "wrap_deltas.jsonl"
        if deltas_p.is_file():
            self._wrap_deltas = [
                json.loads(ln) for ln in deltas_p.read_text(encoding="utf-8").splitlines() if ln.strip()
            ]

    def capability(self) -> BackendCapability:
        return self.bridge.capability(self.adapter)

    @property
    def tier(self) -> BackendTier:
        return self.capability().tier

    def has_oracle(self) -> bool:
        return bool(
            self.oracle_adapter is not None
            or self.oracle_fn is not None
            or self.capability().supports_oracle_escalation
        )

    def has_mcp_experts(self) -> bool:
        return self.mcp_experts.tool_count > 0

    def _uses_adapter_brick_store(self) -> bool:
        return bool(self.capability().native_kv_bricks or isinstance(self.adapter, OpenAIFallbackAdapter))

    def evict_mounted_bricks(self) -> dict[str, Any]:
        """Evict all runtime-mounted native engine brick handles cleanly (zero leaks on shutdown)."""
        cap = self.capability()
        if self.tier != BackendTier.KV_NATIVE and not cap.native_kv_bricks:
            return {"ok": True, "evicted": [], "skipped": True, "reason": f"tier={self.tier.value}"}

        handles: set[str] = set()
        if self._t0_handle:
            handles.add(self._t0_handle)
        handles.update(self._vram_handles)
        handles.update(self._ram_handles)
        handles.update(self._handles.values())
        try:
            handles.update(self.watcher.compiled_rule_handles())
        except Exception:
            pass
        handles.update(getattr(self.adapter, "_left_there", ()))
        engine_handles = sorted(h for h in handles if h and not str(h).startswith("text_api:"))
        if not engine_handles:
            return {"ok": True, "evicted": [], "skipped": False}

        evicted: list[str] = []
        error_msg: Optional[str] = None
        batch_evict = getattr(self.adapter, "_evict_handles", None)
        if callable(batch_evict):
            try:
                res = batch_evict(engine_handles)
                evicted = list(engine_handles)
                if isinstance(res, dict) and res.get("ok") is False:
                    error_msg = str(res.get("error") or "the server did not answer")
            except Exception as exc:
                error_msg = str(exc)
        else:
            for hid in engine_handles:
                try:
                    self._evict_exact_handle_safe(hid)
                    evicted.append(hid)
                except Exception as exc:
                    error_msg = str(exc)

        self._t0_handle = None
        self._vram_handles.clear()
        self._ram_handles.clear()
        self._mounted.clear()
        self._ram_warm.clear()
        self._handles.clear()
        self._handle_to_logical.clear()
        self._handle_tokens.clear()
        self._compiled.clear()
        self._stripped_handles.clear()
        return {
            "ok": error_msg is None,
            "evicted": evicted,
            "count": len(evicted),
            "error": error_msg,
        }

    def close(self) -> None:
        """Evict mounted KV-native bricks (best-effort) and release internal resources cleanly."""
        self.repairs.close()
        self.saved.on_save.close()
        settle(self)
        late = self._tell_neighbours(leaving=True)
        try:
            clean = bool(self.evict_mounted_bricks().get("ok"))
        except Exception:
            clean = False
        if clean and late:  # see `StudioKernel.close`
            self.neighbours.leaving(self.adapter.base_url, late)
        self.neighbours.close(clean and not late and not owed_here(self))  # else the note stays, and the next KVDeck at this server clears up
        try:
            self.mcp_experts.close()
        except Exception:
            pass
        self.ast_index.close()
        if self.time_machine is not None and self._owns_time_machine:
            self.time_machine.close()

    def _tell_neighbours(self, leaving: bool = False) -> set[str]:
        """What is loaded here, for the other KVDecks of this person at this server. Returns what the server may still be storing."""
        adapter = self.adapter
        if not isinstance(adapter, HeliosAdapter):
            return set()
        if adapter.others_need is None:
            adapter.others_need = self._others_need
            adapter.when_it_stands = self.room.answer_stands
        if not self.no_session:  # such a chat leaves nothing on the disk
            used = {h for h in (self._t0_handle, *self._vram_handles, *self.watcher.compiled_rule_handles()) if h}
            owed = owed_here(self)
            if leaving:
                self.neighbours.leaving(adapter.base_url, used | owed.keys())
            else:
                self.neighbours.write(adapter.base_url, [[h, 0] for h in sorted(owed)], sorted(used), self._stored_behind(used, adapter.brick_ns))
        return set() if self.no_session else set(adapter._under_way)

    def on_server(self) -> set[str]:
        """All that this chat has there since it was started, loaded or not. What another KVDeck has left may have the same name.

        Not what the saved conversation names: that is what this very chat had when it was killed, and it can be stored again."""
        rules = self.watcher.compiled_rule_handles()
        mine = {self._t0_handle, *self._vram_handles, *self._ram_handles, *self._handles.values(), *self._handle_to_logical, *rules}
        return {h for h in mine if h}

    def _stored_behind(self, used: Collection[str], ns: str) -> list[str]:
        """What is not loaded, but parked at the server or read before a file that is: the beginnings of the names, as `Neighbours` says."""
        fronts = {f for h in (*used, *self._ram_handles) if (made := self._compiled.get(h)) for f in made.front}
        fronts -= {(lid, made.body) for lid in self._mounted if (made := self._compiled.get(self._handles.get(lid, "")))}
        behind = [make_delimited_brick_prefix(lid, ns=ns) + sha12(_sanitize_brick_body_text(text)) for lid, text in fronts]
        return [*behind, *map(text_part, self._ram_handles)]

    def _others_need(self, handles: Collection[str]) -> set[str]:
        """As `Kept.others_need`: what another KVDeck has loaded stays on the server, but nothing that was hidden, cut or changed here."""
        used = self.neighbours.loaded(self.adapter.base_url).intersection(handles)
        now: dict[str, Optional[str]] = {}

        def same(lid: str, body: str) -> bool:
            if lid not in now:
                try:
                    now[lid] = self.body_now(lid) if self.tools.may_refresh(lid.partition("::")[0]) else None
                except Exception:  # it is gone, or a cut does not fit
                    now[lid] = None
            return now[lid] == body

        def clean(h: str) -> bool:
            if h == self._t0_handle:
                return self._t0_text not in self._old_slot0s
            made, lid = self._compiled.get(h), self._handle_to_logical.get(h)
            return made is not None and lid is not None and made.slot0 not in self._old_slot0s and all(same(*f) for f in ((lid, made.body), *made.front))

        if used:
            self._look_at_slot0()
        return {h for h in used if clean(h)}

    def _record_tm_span(
        self,
        *,
        track: str,
        kind: str,
        label: str,
        duration_ms: float = 1.0,
        status: str = "ok",
        tokens: int = 0,
        attributes: Optional[Mapping[str, Any]] = None,
        touched_files: Sequence[str] = (),
        agent_id: str = "main",
    ) -> Optional[dict[str, Any]]:
        """Emit an allowlisted zero-trace KVFR-v1 telemetry span into `StudioTimeMachineDB` WAL."""
        if self.time_machine is None:
            return None
        safe_attrs: dict[str, Any] = {"schema": "kvfr-v1", "tier": self.tier.value}
        _ALLOWED_SPAN_KEYS = frozenset({
            "action", "classification", "skipped_cosmetic", "ast_ms", "preserved_bricks_pct",
            "old_soul_id", "new_soul_id", "history_preserved", "world_preserved", "core_sha256",
            "reason", "fill_ratio", "event_count", "max_tokens", "compose_mode", "rounds",
            "tool_count", "outcome_ok", "promoted", "tree_oid", "agent_id", "epoch",
            "patch_mode", "elapsed_ms",
            "old_model", "new_model", "old_tier", "new_tier", "old_adapter", "new_adapter",
            "session_preserved",
        })
        for k, v in (attributes or {}).items():
            if k in _ALLOWED_SPAN_KEYS:
                safe_attrs[k] = v
        try:
            return self.time_machine.record_standalone_span(
                thread_id=self._tm_thread_id,
                track=track,
                kind=kind,
                label=str(label)[:120],
                duration_ms=max(0.1, float(duration_ms)),
                status=status,
                tokens=max(0, int(tokens)),
                attributes=safe_attrs,
                touched_files=list(touched_files or ()),
                agent_id=agent_id,
            )
        except Exception:
            return None

    def _record_tm_turn_frame(
        self,
        *,
        node_id: str,
        kind: str = "kvdeck_turn",
        done_ev: Optional[Mapping[str, Any]] = None,
        rounds: int = 1,
        tool_count: int = 0,
        outcome_ok: bool = True,
    ) -> Optional[dict[str, Any]]:
        """Emit a compact zero-trace-leak KVFR-v1 `TurnFrame` into `StudioTimeMachineDB` WAL."""
        if self.time_machine is None:
            return None
        done = dict(done_ev or {})
        cow_s = self.cow_tracker.summary()
        receipt = {
            "schema": "kvfr-v1",
            "tier": self.tier.value,
            "compose_mode": self._last_compose_mode or self.compose_mode,
            "soul_id": self.memory_core.soul.soul_id,
            "core_sha256": self.memory_core.compute_core_sha256()[:16],
            "ttft_ms": done.get("ttft_ms"),
            "wall_s": done.get("wall_s"),
            "prompt_tokens": int(done.get("prompt_tokens") or 0),
            "completion_tokens": int(done.get("completion_tokens") or 0),
            "think_tokens": int(done.get("think_tokens") or 0),
            "cutoff": bool(done.get("cutoff") or done.get("finish_reason") == "length"),
            "rounds": int(rounds),
            "tool_count": int(tool_count),
            "ast_cow_skip_rate": cow_s["skip_rate"],
            "outcome_ok": bool(outcome_ok),
        }
        world_inputs = {
            "schema": "kvfr-v1",
            "tier": self.tier.value,
            "soul_id": self.memory_core.soul.soul_id,
            "core_sha256": self.memory_core.compute_core_sha256(),
            "mounted_bricks": list(self._mounted),
            "ram_warm_bricks": sorted(self._ram_warm),
            "bricks": [{"id": lid, "file": lid} for lid in self._mounted],
        }
        idx = self._tm_turn_index
        self._tm_turn_index += 1
        try:
            # Strictly zero raw prompts / zero raw assistant output / zero thinking traces!
            return self.time_machine.record_turn_frame(
                thread_id=self._tm_thread_id,
                turn_record={"id": f"tm_{node_id}_{idx}", "user": "", "assistant": "", "receipt": receipt},
                turn_index=idx,
                kind=kind,
                thinking_text="",
                world_inputs=world_inputs,
                tool_events=(),
            )
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Pre-Action Gates (ExtensionManager + ConstitutionalWatcher)
    # ------------------------------------------------------------------

    def _active_workspace_handles(self) -> list[str]:
        out: list[str] = []
        for lid in self._mounted:
            h = self._handles.get(lid)
            if h and h in self._vram_handles:
                out.append(h)
        return out

    def _active_workspace_tokens(self) -> int:
        return sum(self._handle_tokens.get(h, 0) for h in self._active_workspace_handles())

    def _evaluate_mutation_gate(
        self,
        action_kind: str,
        event_name: str,
        payload: dict[str, Any],
    ) -> GateDecision:
        ext_dec = self.extensions.emit_gate(event_name, payload)
        if self.watcher.mode == "off":
            return ext_dec
        self.ensure_t0_anchor()
        same_adapter = self.watcher.adapter is self.adapter
        report = self.watcher.audit_action(
            action_kind,
            payload,
            t0_handle=self._t0_handle if same_adapter else None,
            t0_text=self._t0_text,
            workspace_handles=self._active_workspace_handles() if same_adapter else [],
            workspace_tokens=self._active_workspace_tokens() if same_adapter else 0,
            t0_tokens=estimate_tokens(self._t0_text) if same_adapter else 0,
            system_prompt=self.system_prompt,
            compose_mode=self.compose_mode,
        )
        self.last_watch_report = report
        return _merge_gates(ext_dec, report.to_gate_decision())

    def _gate_write(self, rel_path: str, content: str) -> GateDecision:
        return self._evaluate_mutation_gate(
            "write",
            "on_before_write",
            {"path": rel_path, "content": content},
        )

    def _gate_edit(self, rel_path: str, old_text: str, new_text: str, after: str) -> GateDecision:
        return self._evaluate_mutation_gate(
            "edit",
            "on_before_edit",
            {"path": rel_path, "old_text": old_text, "new_text": new_text, "after": after},
        )

    def _gate_bash(self, command: str) -> GateDecision:
        return self._evaluate_mutation_gate(
            "bash",
            "on_before_bash",
            {"command": command},
        )

    def _tracked_workspace_files(self) -> list[str]:
        return sorted(set(self._mounted) | set(self._ram_warm) | set(self._handles.keys()))

    def _handle_deleted_file(self, rel_path: str) -> None:
        for lid in [lid for lid in self._handles if lid.partition("::")[0] == rel_path]:
            self.disk.put_out(lid)

    # ------------------------------------------------------------------
    # Live Mid-Turn Steering, Follow-Up Queue, Abort, Discovery & /model Hot-Swap
    # ------------------------------------------------------------------

    def steer(self, message: str) -> dict[str, Any]:
        """Thread-safely enqueue a mid-turn steering message for the active `AgentLoop`."""
        return self.agent_loop.steer(message)

    def follow_up(self, message: str) -> dict[str, Any]:
        """Thread-safely enqueue a follow-up turn message to run after the active turn finishes."""
        return self.agent_loop.follow_up(message)

    def abort(self) -> dict[str, Any]:
        """Thread-safely signal cooperative abort for the active turn and any running `bash` process group."""
        return self.agent_loop.abort()

    def reset_abort(self) -> dict[str, Any]:
        """Clear cooperative abort state before starting a new turn."""
        return self.agent_loop.reset_abort()

    def is_aborted(self) -> bool:
        return self._abort_event.is_set()

    def reload_discovery(self) -> dict[str, Any]:
        """Refresh upward `AGENTS.md`/`CLAUDE.md`, progressive-disclosure `SKILL.md` index, and prompt templates."""
        self._notes_cuts = self.tools.cuts.look()  # before anything is read
        self.context_files = (
            []
            if self.no_context_files
            else discover_context_files(self.workspace_root, hidden=self.rules.person_hides, cut_text=self.tools.cut_text)
        )
        self.skills = discover_skills(self.workspace_root, extra_paths=self._skill_paths, cut_text=self.tools.cut_text)
        self._hidden_skills = {s.path for s in self.skills if self.rules.person_hides(s.path)}  # /skill:NAME finds them
        self.prompt_templates = discover_prompt_templates(
            self.workspace_root,
            extra_paths=self._prompt_template_paths,
            cut_text=self.tools.cut_text,
        )
        return {
            "context_files": [cf.rel_display for cf in self.context_files],
            "skills": [s.name for s in self.skills],
            "prompt_templates": sorted(self.prompt_templates.keys()),
        }

    def new_session(self, session_path: Optional[str | Path] = None) -> dict[str, Any]:
        """Start a fresh `SessionTree` (preserving `.kvcore/` and adapter) for `/new-session` or RPC `new_session`."""
        if self.no_session and session_path is None:
            eff_path: Optional[Path] = None
        elif session_path is not None:
            eff_path = Path(session_path)
        else:
            sessions_dir = self.talk_place.folder / "sessions"
            ts = int(time.time() * 1000)
            eff_path = sessions_dir / f"session_{ts}.jsonl"
        self.session_tree = SessionTree(eff_path, place=self.talk_place)
        self.conversation = Conversation(self)
        self.tools.other_talk()
        self.reset_abort()
        return {
            "ok": True,
            "session_path": str(eff_path) if eff_path is not None else None,
            "head_id": self.session_tree.head_id,
        }

    def questions_go_to(self) -> dict[str, Any]:
        """The address at which questions are answered now, and whether that is on this computer. Empty: without a server."""
        at = str(getattr(body_of(self.adapter), "base_url", "") or "")
        return {"questions_go_to": shown_address(at), "on_this_computer": classify_url_network_scope(at)[0] == "loopback"} if at else {}

    def _where_in_words(self, now: str = "") -> str:
        where = self.questions_go_to()
        return f"\nQuestions{now} go to {where['questions_go_to']}{', on this computer' if where['on_this_computer'] else ''}." if where else ""

    def _files_in_words(self) -> str:
        """What becomes of the loaded files after a change of the model."""
        if not self._mounted:
            return ""
        if self.capability().native_kv_bricks:
            return " It reads the loaded files with your next question." if self._names_of_before else ""
        return " Files cannot be stored there: the model reads them itself when it needs them."

    def where_text_goes(self, *, only_by_variable: bool = False) -> str:
        """For the start: where questions and `/ask` go, if not to this computer or not to the service's official address."""
        lines = []
        for what, adapter in (("Questions go", body_of(self.adapter)), ("/ask goes", self.oracle_adapter)):
            service, at = service_of(adapter), str(getattr(adapter, "base_url", "") or "")
            variable = ADDRESS_VARIABLES.get(service, "")
            by_variable = bool(os.environ.get(variable)) and at == usual_address(service)
            if service == OPENAI:  # many servers at home speak its language too
                by_variable = getattr(adapter, "address_by_variable", False) and not is_official(service, at)
            own = service in (CLAUDE, GEMINI) and not is_official(service, at)
            if at and (by_variable if only_by_variable else own or by_variable or classify_url_network_scope(at)[0] != "loopback"):
                lines.append(f"{what} to {shown_address(at)}{f' ({variable})' if by_variable else ''}.")
        return " ".join(lines)

    def _other_service(self, typed: str) -> str:
        """After `/model claude-...` at a server at home: how to ask the service itself, and where text goes then."""
        here = body_of(self.adapter)
        now, at = service_of(here), str(getattr(here, "base_url", "") or "")
        if not is_loopback_or_private_lan(at) or now in (CLAUDE, GEMINI):
            return ""
        kinds = ((r"claude", CLAUDE), (r"gemini", GEMINI), (r"openai/|openai$|gpt-\d|chatgpt|o\d", OPENAI))
        meant = next((service for beginning, service in kinds if re.match(beginning, typed, re.I)), "")
        if not meant:
            return ""
        goes_to = self._places[meant].base_url if meant in self._places else usual_address(meant)
        name = typed if typed.lower().startswith("openai") else f"{meant}/{typed}"
        if goes_to == at:
            goes_to = OFFICIAL_ADDRESSES[meant]
            name += f" --base-url {goes_to}"
        return f" To ask {NAMES[meant]} at {shown_address(goes_to)} instead: /model {name}"

    def _remember_places(self) -> None:
        """For each service the last adapter of this talk, with its address and key."""
        here = body_of(self.adapter)
        if service := service_of(self.oracle_adapter):
            self._places.setdefault(service, self.oracle_adapter)
        if (service := service_of(here)) and not getattr(here, "address_found", False):
            self._places[service] = here

    def _takes_its_own_name(self, new: Any, spec: str) -> None:
        """A server at home is asked for the model by the name that it has for it. One that has others only is not asked at all:
        many answer all the same, and the person would take the answer for that of the model that they named."""
        at, meant = str(getattr(new, "base_url", "") or ""), spec.partition("/")[2].strip()
        if not at or not meant or not is_loopback_or_private_lan(at) or service_of(new) in (CLAUDE, GEMINI):
            return
        there = model_at_home(at, meant)
        if there.name:
            new.default_model = there.name
            if hasattr(new, "_last_model_id"):
                new._last_model_id = there.name
        elif there.names:
            now = self.bridge.resolve_model_id(self.adapter) or self.capability().adapter_name
            raise ValueError(
                f"The model server at {shown_address(at)} does not have {meant}. It has: {', '.join(there.names)}. "
                f"Nothing was changed, {now} goes on answering. /model alone lists the models that run on this computer; "
                f"for one at another address: /model {meant} --base-url ADDRESS"
            )

    def local_models(self, others: bool = False) -> tuple[list[dict[str, Any]], str]:
        """The local models that can be chosen, as they are now; and what is wrong with the person's settings file."""
        here = body_of(self.adapter)
        at = "" if service_of(here) in (CLAUDE, GEMINI) else str(getattr(here, "base_url", "") or "")
        self.servers.look(at if at and is_loopback_or_private_lan(at) else "", others=others)
        self._models_shown, trouble = self.servers.rows()
        return self._models_shown, trouble

    def _models_in_words(self, others: bool = False) -> str:
        rows, trouble = self.local_models(others)
        here = body_of(self.adapter)
        at, now = str(getattr(here, "base_url", "") or ""), self.bridge.resolve_model_id(self.adapter) or self.capability().adapter_name
        lines, answers = [], False
        for n, row in enumerate(rows, 1):
            its = bool(at) and place(at) == place(row["backend_url"]) and (row["model_id"] == now or bool(row["stores"]) or not row["model_id"])
            answers |= its
            who = f"{row['name']}, " if row["name"] else ""
            lines.append(f"{'>' if its else ' '} {n}  {row['model_id'] or 'model not known yet'}  ({who}{shown_address(row['backend_url'])}): {about(row)}")
        first = "Local models (> answers now):" if answers else f"{now} answers now.{self._where_in_words()}\nLocal models:"
        how = "/model 2, or a part of the name, chooses one. " if len(rows) > 1 else "It is the only one that was found. " if rows else "No model server was found on this computer. "
        if any(r["state"] == NOT_ASKED for r in rows):
            how += "/model look also asks the servers on other computers. "
        return "\n".join([first, *lines, how.rstrip(), *([trouble] if trouble else [])])

    def _one_of_the_list(self, typed: str) -> Optional[dict[str, Any]]:
        """The local model that a person means by a number or a part of its name. None: `switch_model` finds out what is meant."""
        here = body_of(self.adapter)
        at = str(getattr(here, "base_url", "") or "")
        if typed.isdigit():
            rows = self._models_shown or self.local_models()[0]
            if not (found := find(rows, typed)):
                raise ValueError(f"There is no number {typed} in the list. Nothing was changed. /model shows it.")
        else:
            if split_model_spec(typed)[0] or not typed or at and is_loopback_or_private_lan(at) and model_at_home(at, typed).name:
                return None  # a service is named, or the server in use has it
            found = find(self.local_models()[0], typed)
            found = [r for r in found if r["state"] == RUNS and not r.get("missing")] or found
            if len(found) > 1:
                many = ", ".join(f"{self._models_shown.index(r) + 1} ({r['model_id']}, {shown_address(r['backend_url'])})" for r in found)
                raise ValueError(f"{typed} fits several: {many}. Nothing was changed. Choose one by its number, as in /model {self._models_shown.index(found[0]) + 1}")
            if not found:
                return None
        there, row = self.servers.ask(found[0]["backend_url"]), dict(found[0])
        if row.get("can_load") and row["state"] != RUNS and not (there.names and fitting(there.names, row["model_id"])):
            raise ValueError(f"{row['model_id'].rsplit('/', 1)[-1]} is not loaded. {ONLY_A_PERSON} Nothing was changed.")
        if not there.answers:
            raise ValueError(f"No model server answers at {shown_address(row['backend_url'])}. Start it and choose it again. Nothing was changed.")
        row = self.servers.filled(row)
        if row.get("missing"):
            raise ValueError(f"The model server at {shown_address(row['backend_url'])} does not have {row['model_id']}. It has: {', '.join(there.names)}. Nothing was changed.")
        if not row["model_id"]:
            raise ValueError(f"The model server at {shown_address(row['backend_url'])} does not say which model it has. Nothing was changed.")
        return row

    def to_be_loaded(self, typed: str, unload: bool = False) -> Optional[dict[str, Any]]:
        """The one local model that is meant and that is off, if KVDeck can load it. `unload`: the one that is meant, whatever it does. None: something else is meant."""
        if split_model_spec(typed)[0]:
            return None
        shown = self._models_shown
        now = self.local_models()[0]
        meant = [r["id"] for r in find(shown or now, typed)]  # a number counts in the list that the person has seen
        found = [r for r in now if r["id"] in meant]
        if not unload and any(r["state"] == RUNS and not r.get("missing") for r in found):
            return None
        found = [r for r in found if unload or r.get("can_load")]
        return found[0] if len(found) == 1 else None

    def choose_model(self, typed: str, *, base_url: Optional[str] = None, api_key: Optional[str] = None) -> dict[str, Any]:
        """What a person types behind `/model`. A local model is found with its address and with whether files can be stored there."""
        row = None if base_url or api_key else self._one_of_the_list(typed.strip())
        if row:
            res = self.switch_model(f"{row['adapter']}/{row['model_id']}", base_url=row["backend_url"])
        else:
            res = self.switch_model(typed, base_url=base_url, api_key=api_key)
        here = body_of(self.adapter)
        at = str(getattr(here, "base_url", "") or "")
        if at and is_loopback_or_private_lan(at) and (kind := service_of(here)) in ADAPTERS:
            remember(self.workspace_root, at, kind, res["new_model"], state_folder(self.rules.audit_path))
        return res

    def _leave_server(self, new: Any) -> None:
        """Another server is asked from now on. What this chat has at the one before is taken off there, or it would hold room on the
        card for nobody. The files stay loaded: the new server reads them with the next question."""
        old = body_of(self.adapter)
        if not isinstance(old, HeliosAdapter) or getattr(body_of(new), "base_url", "") == old.base_url:
            return
        self._names_of_before = True  # the loaded files still have the names that the old server gave them
        try:
            self._tell_neighbours(leaving=True)
            if mine := sorted(h for h in self.on_server() | old._left_there if not h.startswith("text_api:")):
                old._evict_handles(mine)
        except Exception:  # it is away, and what it had with it
            pass

    def switch_model(
        self,
        model_spec: str,
        *,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        adapter: Optional[Any] = None,
        tier: Optional[str | BackendTier] = None,
    ) -> dict[str, Any]:
        """Hot-swap the active backend/model mid-session while preserving 100% of `SessionTree`, `.kvcore/`, and `02_episodic/`.

        A name alone stays with the service, address and key in use (`split_model_spec` has the rule). With a service's
        word the last address named for it in this talk stays, or else its usual one is taken. `base_url` leads to another
        address, and there a name alone is asked in the language of Claude or Gemini if that is in use, else in OpenAI's."""
        spec, before = str(model_spec or "").strip(), None
        if adapter is None:
            self._remember_places()
            here = body_of(self.adapter)
            in_use, at = service_of(here), str(getattr(here, "base_url", "") or "")
            service, name = split_model_spec(spec) if base_url else split_model_spec(spec, here)
            if base_url and name == spec:  # no service's word
                if at == base_url.rstrip("/") and in_use:
                    service, before = in_use, here
                elif not service:
                    service = in_use if in_use in (CLAUDE, GEMINI) else ""
                    if not service:  # a server at home may be able to store files, and nobody has to know the word for that
                        service = not api_key and is_loopback_or_private_lan(base_url) and model_at_home(base_url).stores or OPENAI
            elif not base_url:
                before = here if service == in_use and name == spec else self._places.get(service)
                if api_key and (service in OFFICIAL_ADDRESSES or name == spec):
                    goes_to = before.base_url if before is not None else usual_address(service)
                    if not (service in OFFICIAL_ADDRESSES and is_official(service, goes_to)):
                        raise ValueError(f"Nothing was changed: this key would go to {shown_address(goes_to)}. Name the address that it belongs to (base_url).")
            if before is not None:
                base_url = before.base_url
                api_key = api_key or getattr(before, "api_key", None)
                if not name and not (service in OFFICIAL_ADDRESSES and is_official(service, base_url)):
                    name = str(getattr(before, "default_model", "") or "")
            spec = f"{service}/{name}"
        old_adapter_name = self.capability().adapter_name
        old_model_id = self.bridge.resolve_model_id(self.adapter) or old_adapter_name
        old_tier = self.tier.value
        old_core_sha = self.memory_core.compute_core_sha256()
        old_layers = self.memory_core.layer_hashes()
        old_head_id = self.session_tree.head_id
        old_node_count = len(self.session_tree.nodes)
        old_l3_map = self._l3_concept_map
        old_scars_count = len(self._scars)

        new_adapter = (
            adapter
            if adapter is not None
            else create_adapter_from_spec(spec, base_url=base_url, api_key=api_key)
        )
        if isinstance(before, OpenAIFallbackAdapter):
            new_adapter.goes_on_at(before)
        if adapter is None:
            self._takes_its_own_name(new_adapter, spec)
        self._leave_server(new_adapter)
        self.adapter = new_adapter
        new_cap = self.bridge.set_adapter(new_adapter, tier=tier)
        self._auto_compose_mode = self.bridge.select_compose_mode(new_adapter)
        # Re-bind Slot-0 handle lazily against the new adapter without touching _t0_text, SessionTree, or .kvcore
        self._t0_handle = None

        new_model_id = self.bridge.resolve_model_id(new_adapter) or str(model_spec)
        new_core_sha = self.memory_core.compute_core_sha256()
        new_layers = self.memory_core.layer_hashes()
        history_preserved = (
            new_layers["history"] == old_layers["history"]
            and self._l3_concept_map == old_l3_map
            and len(self._scars) == old_scars_count
        )
        session_preserved = (
            self.session_tree.head_id == old_head_id
            and len(self.session_tree.nodes) == old_node_count
        )

        self._record_tm_span(
            track="user",
            kind="model_switch",
            label=f"model:{old_model_id}->{new_model_id}",
            attributes={
                "old_model": old_model_id,
                "new_model": new_model_id,
                "old_tier": old_tier,
                "new_tier": new_cap.tier.value,
                "old_adapter": old_adapter_name,
                "new_adapter": new_cap.adapter_name,
                "core_sha256": new_core_sha[:16],
                "history_preserved": history_preserved,
                "session_preserved": session_preserved,
            },
        )
        return {
            "ok": True,
            "spec": str(model_spec),
            "old_adapter": old_adapter_name,
            "new_adapter": new_cap.adapter_name,
            "old_model": old_model_id,
            "new_model": new_model_id,
            "preset_said": getattr(new_adapter, "preset_said", ""),
            "old_tier": old_tier,
            "new_tier": new_cap.tier.value,
            "compose_mode": self.compose_mode,
            "core_sha256": new_core_sha,
            "core_preserved": new_core_sha == old_core_sha,
            "history_preserved": history_preserved,
            "session_preserved": session_preserved,
            "head_id": self.session_tree.head_id,
            **self.questions_go_to(),
        }

    # ------------------------------------------------------------------
    # Engine Law #10: Immutable Slot-0 T0 Anchor + True CoW KV Lifecycle
    # ------------------------------------------------------------------

    def _skill_index(self) -> str:
        return render_skill_index([s for s in self.skills if s.path not in self._hidden_skills])

    def ensure_t0_anchor(
        self, force_text: Optional[str] = None, *, files: Collection[str] = (), cuts: Optional[int] = None, instead: Optional[_Slot0] = None,
    ) -> dict[str, Any]:
        """Build and freeze the Slot-0 workspace repo anchor. It stays until something in it is cut out or hidden (`_look_at_slot0`).
        `force_text` has lines of these `files`, read when the list of cuts had the version `cuts`. `instead`: what the text before this one said."""
        if self._t0_handle is not None and force_text is None:
            return {"helios_brick_id": self._t0_handle, "cached": True}
        says = None
        version = self.tools.cuts.look() if cuts is None else cuts
        if self._notes_cuts != version and not (self._t0_text and force_text is None):
            self.reload_discovery()  # AGENTS.md and its like were read before the last cut
        notes = (*(cf.path for cf in self.context_files), *(sk.path for sk in self.skills if sk.path not in self._hidden_skills))
        if force_text is not None:
            self._t0_text = force_text
            says = _Slot0(tuple(files), frozenset(files), notes, version)
        elif not self._t0_text:
            _skip_dirs = {".git", ".kv_os", ".kvstudio", ".kvcore", ".kvdeck", "node_modules", "__pycache__", ".venv", "venv"}
            files, more, ignored = [], "", self.tools.git_ignored()
            if instead is not None:  # what it named, without what is hidden now. A new name could be the new one of the file that was hidden
                files, more = [f for f in instead.names if self.tools.may_refresh(f)], instead.more
                if instead.texts:
                    more = "\n(These are only some of the files. Look for others with `bash`, for instance `ls` or `grep -rl`.)"
            for rel in () if instead is not None else files_in_order(self.workspace_root, lambda folder: folder.rsplit("/", 1)[-1] not in _skip_dirs and folder not in ignored and self.tools.may_enter(folder)):
                if rel.rsplit("/", 1)[-1] in _skip_dirs or rel in ignored or not self.tools.may_load(rel):
                    continue
                if len(files) >= 200:  # not how many: the anchor would change with every new file, and all bricks stand behind it
                    more = "\n(Only the first 200 files are listed here, there are more. Look for others with `bash`, for instance `ls` or `grep -rl`.)"
                    break
                files.append(rel)
            if instead is None and any(not _skip_dirs.intersection(i.split("/")) and self.tools.may_load(i) for i in ignored):  # not how many, for the same reason
                more += "\n(Files that Git ignores are not listed. They can be read by name.)"
            listing = "\n".join(f"- {shown_name(f)}" for f in files) or "- (empty workspace)"
            t0_sections = [
                f"# NAMES OF THE FILES IN THE PROJECT {shown_name(self.workspace_root.name)}\n"
                "Names only. The live memory table near the end says which of them are loaded now.\n"
                f"Files:\n{listing}{more}"
            ]
            ctx_section = render_context_files_section(self.context_files)
            if ctx_section:
                t0_sections.append(ctx_section)
            skill_section = self._skill_index()
            if skill_section:
                t0_sections.append(skill_section)
            says = _Slot0(tuple(files), frozenset(), notes, version, more)
            raw_t0 = "\n\n".join(t0_sections) + "\n"
            self._t0_text = ensure_warm_manifold_floor(
                raw_t0,
                [("names", raw_t0)],
                min_tokens=512,
                heading="### THE SAME NAMES AGAIN",
            )
        says = says or self._slot0s[self._t0_text]
        self._note_slot0(says)
        if not self._uses_adapter_brick_store():
            self._t0_handle = "text_api:t0"
            self._vram_handles.add(self._t0_handle)
            self._handle_tokens[self._t0_handle] = estimate_tokens(self._t0_text)
            return {"helios_brick_id": self._t0_handle, "tokens": self._handle_tokens[self._t0_handle], "tier": "text_api"}
        self._t0_text = self.bridge.whole_pages(self._t0_text, self.system_prompt)
        self._note_slot0(says)
        info = self.room.fit(lambda: self.adapter.extract_brick(
            "t0_anchor",
            self._t0_text,
            system_prompt=self.system_prompt,
            primer_text=None,
            model_id=self.bridge.resolve_model_id(self.adapter),
        ))
        self._t0_handle = str(info["helios_brick_id"])
        self._vram_handles.add(self._t0_handle)
        self._handle_tokens[self._t0_handle] = int(info.get("tokens") or estimate_tokens(self._t0_text))
        return info

    def _active_engine_ids(self) -> list[str]:
        self.ensure_t0_anchor()
        ids: list[str] = [self._t0_handle] if self._t0_handle else []
        for lid in self._mounted:
            h = self._handles.get(lid)
            if h:
                ids.append(h)
        return ids

    @property
    def compose_mode(self) -> str:
        """The mode without regard to which bricks are loaded."""
        if self._explicit_compose_mode or self.compose_setting() == AUTO_COMPOSE_MODE:
            return self._explicit_compose_mode or self._auto_compose_mode
        return self.bridge.select_compose_mode(self.adapter)

    def compose_mode_for(self, brick_ids: Sequence[str], **options: Any) -> str:
        """The mode the user has set, or else the one that fits these bricks."""
        return self._explicit_compose_mode or self.bridge.select_compose_mode(
            self.adapter,
            k_bricks=len(brick_ids),
            last_stripped=bool(brick_ids) and brick_ids[-1] in self._stripped_handles,
            **options,
        )

    # What stands before a file when it is compiled. The recipe is the studio's (kvlink/studio/brick_fronts.py), and so is the
    # place of a new file (`QuietRepair.front_of_new`). Two files compiled behind the same text claim the same place, and the model
    # can answer from the wrong one.

    def _others_mounted(self, rel_path: str) -> dict[str, _Compiled]:
        pairs = ((lid, self._compiled.get(self._handles.get(lid, ""))) for lid in self._mounted if lid != rel_path)
        return {lid: made for lid, made in pairs if made is not None}

    def _front_clashes(self, rel_path: str) -> bool:
        """Whether a mounted file has the same front as this one, or each of the two stands in the front of the other."""
        own = self._compiled.get(self._handles.get(rel_path, ""))
        return own is not None and any(
            made.front == own.front or (made.stands_behind(rel_path) and own.stands_behind(lid))
            for lid, made in self._others_mounted(rel_path).items()
        )

    def _front_for(self, rel_path: str, body: str) -> tuple[tuple[tuple[str, str], ...], frozenset[str]]:
        """The files, as (name, text), to compile this one behind, and which of them are not mounted any more.

        A file that is known keeps the order of the front it has, with the present text of the files in it and without
        those that were taken out since, so that no text is sent again that the user took away. A new file goes behind the
        text that the server read last (`READ_FRONTS`), and all mounted files stand in it. A file that others stand behind
        already, directly or through another file, goes behind the rest. So no other mounted file can have the same front.
        """
        others = self._others_mounted(rel_path)
        own = self._compiled.get(self._handles.get(rel_path, ""))
        if own is not None:
            left = frozenset(lid for lid, text in own.front if lid in own.left and lid not in others and self.repairs.may_stay(lid, text))
            front = tuple((lid, others[lid].body if lid in others else text) for lid, text in own.front if lid in others or lid in left)
            if not any(made.front == front or made.stands_behind(rel_path) and lid in dict(front) for lid, made in others.items()):
                return front, left
        behind = {rel_path}
        while more := {lid for lid, made in others.items() if lid not in behind and any(map(made.stands_behind, behind))}:
            behind |= more
        front = tuple((lid, made.body) for lid, made in others.items() if lid not in behind)
        if len(behind) == 1 and front and others[front[-1][0]].front != front[:-1]:  # else all of it was read just now, in this order
            return self.repairs.front_of_new(rel_path, body)
        return front, frozenset()

    def _compile_file(self, rel_path: str, content: str, *, replace: bool = False) -> dict[str, Any]:
        """Compile one file behind its front. `replace` lets the server drop all older versions of the file."""
        try:
            body = self.bridge.whole_pages(_brick_body(rel_path, content))  # asks the server too
            return self.room.fit(  # the front is asked for each time: files in it may have made room
                lambda: self._compile_behind(rel_path, body, content, *self._front_for(rel_path, body), replace=replace),
                lid=rel_path, tokens=estimate_tokens(body),
            )
        except RuntimeError as exc:
            alone = not self._front_for(rel_path, content)[0]
            had = self._compiled.get(self._handles.get(rel_path, ""))
            if rel_path in self._mounted:  # its brick is gone or has an old text
                self.yoink_brick(rel_path, keep_in_ram=False)
            if had is not None and had.content != content and rel_path in self._handles:
                self._drop_old_text(rel_path)
            raise FileNotLoaded(rel_path, exc, alone=alone) from exc

    def _drop_old_text(self, rel_path: str) -> None:
        """A parked file has another text by now. /reload-brick must not bring the old one back; a saved branch may still use it."""
        old = self._handles.pop(rel_path)
        self._content_shas.pop(rel_path, None)
        self._ram_warm.discard(rel_path)
        self.room.forget(rel_path)
        if not self.session_tree.is_handle_referenced(old):
            self._evict_exact_handle_safe(old)
            self._ram_handles.discard(old)
            self._handle_to_logical.pop(old, None)
            self._handle_tokens.pop(old, None)

    def _compile_behind(
        self, rel_path: str, body: str, content: str, front: tuple[tuple[str, str], ...], left: frozenset[str] = frozenset(), *, replace: bool = False,
    ) -> dict[str, Any]:
        """Compile this text behind slot 0 and these files, given as (name, text), and note how the brick was made."""
        info = (self.adapter.patch_brick if replace else self.adapter.extract_brick)(
            rel_path,
            body,
            system_prompt=self.system_prompt,
            primer_text=RECIPES[RECIPE](self._t0_text, [text for _, text in front], body),
            model_id=self.bridge.resolve_model_id(self.adapter),
        )
        handle = str(info["helios_brick_id"])
        if not info.get("cached"):
            self._stripped_handles.discard(handle)
        elif handle in self._ram_handles and not self._bring_back(handle):  # the very brick that was parked
            return self._compile_behind(rel_path, body, content, front, left, replace=replace)
        self._compiled = {h: made for h, made in self._compiled.items() if h in self._handle_to_logical}
        self._compiled[handle] = _Compiled(front, body, content, self.tools.cuts.look(), self._t0_text, left)
        return info

    def compile_again(self, rel_path: str, front: tuple[tuple[str, str], ...], *, cuts: int) -> None:
        """Compile a loaded file as it is behind another front. If that fails the brick it has stays in use.
        `cuts` is the version of the cut list for which its text and the front were checked."""
        old = self._handles[rel_path]
        made = self._compiled[old]
        info = self._compile_behind(rel_path, made.body, made.content, front)
        new = str(info["helios_brick_id"])
        self._compiled[new] = self._compiled[new]._replace(cuts=cuts)
        if new != old:
            self._let_go(rel_path, old)
        self._handles[rel_path] = new
        self._handle_to_logical[new] = rel_path
        self._handle_tokens[new] = int(info.get("tokens") or estimate_tokens(made.content))
        self._vram_handles.add(new)
        self._ram_handles.discard(new)
        self._last_join_table = ""
        self._sync_bus_view()

    def _let_go(self, rel_path: str, old_handle: str) -> None:
        """A loaded file has a newer brick: park the old one if a saved branch needs it, or else drop it."""
        if old_handle not in self._vram_handles:
            return
        if self.session_tree.is_handle_referenced(old_handle):
            is_tail = bool(self._mounted and self._mounted[-1] == rel_path)
            strip = self.bridge.should_strip_on_offload(self.adapter, is_tail=is_tail)
            self._park_handles([old_handle], strip=strip)
            self._vram_handles.discard(old_handle)
            self._ram_handles.add(old_handle)
        elif not self._has_any_referenced_handle_for(rel_path):
            self._evict_exact_handle_safe(old_handle)
            self._vram_handles.discard(old_handle)
            self._handle_tokens.pop(old_handle, None)
            self._handle_to_logical.pop(old_handle, None)

    def _park_handles(self, handles: list[str], *, strip: bool) -> dict[str, Any]:
        """Move bricks to host RAM and remember which of them lost their recurrent state."""
        res = self.adapter.offload_bricks(handles, target="ram", strip_state=strip)
        if strip and res.get("status") != 404:  # after any other error it may have been done all the same
            self._stripped_handles.update(handles)
        self._off_the_card(handles, res)
        return res

    def _off_the_card(self, handles: list[str], res: Mapping[str, Any]) -> None:
        """What the server says it could not move leaves the card all the same and is compiled when needed. Else it would lie there
        without anybody counting it. Only a newer server says it (`kvlink/studio/moves.py`)."""
        for h in handles:
            if (res.get("where") or {}).get(h) == "vram":
                self._evict_exact_handle_safe(h)
                self._stripped_handles.add(h)

    def _park_whole(self, handles: list[str], *, strip: bool) -> dict[str, Any]:
        """Move files out so that the same bricks come back, with their recurrent states. A server that cannot say how that
        went gets the old request, with `strip`. What another KVDeck uses stays where it is."""
        if isinstance(self.adapter, HeliosAdapter) and (used := self.neighbours.loaded(self.adapter.base_url).intersection(handles)):
            handles = [h for h in handles if h not in used]
            if not handles:
                return {"ok": True, "whole": True}
        park = getattr(self.adapter, "park_bricks", None)
        if not callable(park):
            return self._park_handles(handles, strip=strip)
        res = park(handles)
        if not res["whole"]:
            self._stripped_handles.update(handles)
        self._off_the_card(handles, res)
        if res.get("status") == 507 and not res.get("where"):  # no memory for them there: they leave the card all the same, and are compiled when needed
            for h in handles:
                self._evict_exact_handle_safe(h)
        return res

    def _bring_back(self, handle: str) -> bool:
        """A parked brick is on the card again as it was. False: it is lost or has no state, and has to be compiled."""
        if not hasattr(self.adapter, "park_bricks"):
            back = self.adapter.reload_bricks([handle]).get("ok", True)
        else:
            back = handle not in self._stripped_handles and self.adapter.bring_back(handle)
        if back:
            return True
        self._evict_exact_handle_safe(handle)  # or the adapter would take it for loaded
        self._ram_handles.discard(handle)
        return False

    def _sync_bus_view(self) -> dict[str, Any]:
        active_ids = self._active_engine_ids()
        if not self.capability().native_kv_bricks:
            return {
                "io_mode": "text_api_prefix_cache",
                "compose_mode": "none",
                "brick_ids": list(active_ids),
                "total_tokens": sum(self._handle_tokens.get(h, 0) for h in active_ids),
            }
        eff_compose = self.compose_mode_for(active_ids)
        if self.bridge.supports_inline_brick_ids(self.adapter):
            return {
                "io_mode": "inline-ephemeral",
                "compose_mode": eff_compose,
                "brick_ids": list(active_ids),
                "total_tokens": sum(self._handle_tokens.get(h, 0) for h in active_ids),
            }
        return self.adapter.mount_bus(active_ids, compose_mode=eff_compose)

    def kv_manifest(self) -> dict[str, Any]:
        """Snapshot the complete CoW live KV bus manifest (stored in SessionTree nodes)."""
        tracked_lids = set(self._mounted) | set(self._ram_warm)
        behind = self._in_front()
        named = sorted(f for f in self.tools.named & {*behind, *(lid.split("::", 1)[0] for lid in tracked_lids)} if not self.tools.may_load(f))
        seen = {f: self.disk._seen[f] for f in behind if f in self.disk._seen}
        return {
            **({"renamed": dict(self.renamed)} if self.renamed else {}),
            **({"seen": seen} if seen else {}),
            **({"was": was} if (was := {f: self.was[f] for f in self.renamed if f in self.was}) else {}),
            **({"emptied": dict(self.emptied)} if self.emptied else {}),
            **({"new_there": {f: self.emptied.get(f, 0) for f in new}} if (new := self.conversation.of_new_ones(behind)) else {}),
            **({"named_by_person": named} if named else {}),
            **({"given": sorted(self.tools.given)} if self.tools.given else {}),
            **({"by_yes": by_yes} if (by_yes := sorted(self.tools.by_yes.intersection(named))) else {}),
            **({"put_aside": aside} if (aside := self.room.aside()) else {}),
            "t0_handle": self._t0_handle,
            "mounted_bricks": list(self._mounted),
            "behind": behind,
            "ram_warm_bricks": sorted(self._ram_warm),
            "handles": {k: self._handles[k] for k in tracked_lids if k in self._handles},
            "content_shas": {k: self._content_shas[k] for k in tracked_lids if k in self._content_shas},
            "compose_mode": self.compose_mode,
            "w0_capsules": list(self._w0_capsules),
            "w0_snapshot": self.compactor.export_w0_snapshot(),
        }

    def _what_is_loaded(self) -> str:
        """`/bus` for the person. A program finds more in the `manifest` beside it."""
        aside = self.room.aside()
        lines = []
        for title, names in (("Loaded", self._mounted), ("Put aside, the card was full", aside), ("Put away", sorted(self._ram_warm.difference(aside)))):
            if names:
                lines.append(f"{title}:")
            for lid in names:
                tokens = self._handle_tokens.get(self._handles.get(lid, ""), 0)
                lines.append(f"  {shown_name(lid)}" + (f"  {tokens:,} tokens" if tokens else ""))
        return "\n".join(lines) or "No file is loaded. /mount FILE loads one."

    def _refuse_hidden(self, rel_path: str) -> None:
        """The last door: whatever way a file comes, one that Guardrails hides is not loaded unless the person has named it."""
        base = rel_path.split("::", 1)[0]
        if not self.tools.may_refresh(base):
            raise FileNotLoaded(base, WorkspaceSecurityError(self.tools.why_not(base)), alone=True)
        if why := self.tools.holds_server_key(base):
            raise FileNotLoaded(base, WorkspaceSecurityError(why.partition(": ")[2]), alone=True)

    def _without_cuts(self, rel_path: str, content: str) -> str:
        """The text to load. Of a file with a cut always what is on disk, whether `content` is the whole file or already cut.
        A slice (`file::name`) is made from a text that went through here or `ASTSymbolIndex.left_of`."""
        if "::" in rel_path or not self.tools.has_cut(rel_path):
            return content
        full = self.workspace_root / rel_path
        try:
            return self.tools.without_cuts(rel_path, full.read_bytes().decode("utf-8", errors="replace") if full.is_file() else content)
        except CutWaits as exc:
            if rel_path in self._mounted:  # its brick has an old text
                self.yoink_brick(rel_path, keep_in_ram=False)
            raise FileNotLoaded(rel_path, WorkspaceSecurityError(exc.reason), alone=True) from exc

    def _text_now(self, lid: str) -> str:
        """The text of a mounted file, or of a slice of it (`file::name`), as it would be loaded now. Raises CutWaits."""
        base, _, name = lid.partition("::")
        text = self.tools.text_of(base, self.workspace_root / base)
        if name:
            self.ast_index.sync()  # it knows on which lines the parts of this text are
        return str(self.ast_index.extract_surgical_slice(base, text, name).get("text") or text) if name else text

    def body_now(self, lid: str) -> str:
        """The text with which this file would be compiled now, with its title and filled pages."""
        return self.bridge.whole_pages(_brick_body(lid, self._text_now(lid)))

    def _note_slot0(self, says: _Slot0) -> None:
        if self._slot0s.get(self._t0_text) is not says:  # made now of what may be said, also if it is word for word an older one
            self._slot0s[self._t0_text] = says
            self._old_slot0s.discard(self._t0_text)

    def _look_at_slot0(self, names: bool = True) -> None:
        """Whether a text before the files has lines of a file with a newer cut, or names one that is hidden now (`names`: ask that too).
        With `names` also which files that others were compiled behind are hidden now."""
        version = self.tools.cuts.look()
        if names:
            files = {lid.partition("::")[0] for made in self._compiled.values() for lid, _ in made.front}
            self._hidden_in_fronts = {f for f in files if not self.tools.may_refresh(f) or self._hidden_by_now(f)}
        for text, says in self._slot0s.items():
            if text not in self._old_slot0s and (
                says.cuts != version and any(map(self.tools.has_cut, says.texts))
                or says.cuts != version and any(self.tools.cut_text(p) is not None for p in says.notes)
                or names and (any(map(self.rules.person_hides, says.notes)) or not all(map(self.tools.may_refresh, says.names)))
            ):
                self._old_slot0s.add(text)

    def _renew_slot0(self) -> None:
        """Another text before the files, made of what may be said now. What was compiled behind the old one follows in `follow_cuts`."""
        said = self._slot0s[self._t0_text]
        old, self._t0_handle, self._t0_text = self._t0_handle, None, ""
        self.reload_discovery()
        self.ensure_t0_anchor(instead=said)
        if old and old != self._t0_handle and not self.session_tree.is_handle_referenced(old):
            self._evict_exact_handle_safe(old)
            self._vram_handles.discard(old)

    def parked(self, but: Collection[str] = ()) -> list[str]:
        """Files in memory that a model may hear of: one that was hidden since is not named."""
        return sorted(lid for lid in self._ram_warm.difference(but) if self.tools.may_refresh(lid.partition("::")[0]))

    def _before_a_cut(self, handle: str) -> bool:
        """Whether a brick was made before the last cut, and something is cut out of its file or of one it stands behind.
        Or something that stood before all files is cut out or hidden since, or a file it stands behind is hidden: a brick
        carries traces of what it was compiled behind, the name above all."""
        made = self._compiled.get(handle)
        if made is not None and (
            made.slot0 in self._old_slot0s
            or self._hidden_in_fronts and any(lid.partition("::")[0] in self._hidden_in_fronts for lid, _ in made.front)
        ):
            return True
        return made is not None and not self.tools.cuts.empty() and made.cuts != self.tools.cuts.version and any(
            self.tools.has_cut(lid.partition("::")[0]) for lid in (self._handle_to_logical.get(handle, ""), *(lid for lid, _ in made.front))
        )

    def follow_cuts(self, only: str = "", but: str = "") -> None:
        """The person can cut something out in the studio while a chat runs. What was loaded before is loaded again without
        it, or taken out. Asked before each question, and for `only` one file when it is loaded; `but` is that brick itself."""
        if self._following:
            return
        if not only:
            self.disk.locks_go_along()
            self.tools.named -= {f for f in self.tools.named if self.tools.may_load(f)}  # shown by now: a lock that comes later counts
            self.tools.given -= {f for f in self.tools.given if self.tools.may_load(f)}
        self._look_at_slot0(names=not only)
        if renew := self._t0_text in self._old_slot0s:
            only = ""  # all files stand behind it
        hidden = [] if only else [lid for lid in self._mounted if not self.tools.may_refresh(lid.partition("::")[0]) or lid in self.disk._kept and self._hidden_by_now(lid)]
        if not (renew or hidden or self._hidden_in_fronts) and self.tools.cuts.empty():
            return
        self._following = True
        out = False
        try:
            for lid in hidden:  # the person hears of it, and the model hears no name
                self.yoink_brick(lid, keep_in_ram=False)
                base = lid.partition("::")[0]
                self.room.tell(f"{shown_name(base)} is not loaded: " + (NEW_NAME if self.tools.may_refresh(base) else self.tools.why_not(base)))
            if renew:
                self._renew_slot0()
            files_first = sorted(self._mounted, key=lambda lid: not self.tools.has_cut(lid.partition("::")[0]))  # then those behind them
            for lid in files_first:
                if lid == but or only not in ("", lid.partition("::")[0]) or not self._before_a_cut(self._handles.get(lid, "")):
                    continue
                try:
                    self.mount_file_text(lid, self._text_now(lid))
                except (CutWaits, FileNotLoaded, OSError) as exc:
                    out = True
                    if lid in self._mounted:
                        self.yoink_brick(lid, keep_in_ram=False)
                    if self.tools.may_refresh(lid.partition("::")[0]):  # a hidden name is not told to the model
                        self._pending_notices.append(f"{shown_name(lid)} is not loaded any more. {WAITS}" if isinstance(exc, CutWaits) else str(exc))
        finally:
            self._following = False
            if out and self.tools.cuts.damage:  # damaged while the chat runs: once, not for every file
                self.room.tell(self.tools.damaged_cuts())

    def _load_what_the_server_lost(self) -> bool:
        """The server has refused a question. Load again what it does not have, or has not as KVDeck thinks: it was started
        anew, or a request before has gone wrong halfway. False: that was not the reason."""
        rows = self.adapter.brick_rows() if hasattr(self.adapter, "brick_rows") else None
        if rows is None:
            return False
        lost = {
            h for h in self._active_engine_ids()
            if (row := rows.get(h)) is None or row.get("tier", "vram") != "vram" or row.get("state_stripped") and h not in self._stripped_handles
        }
        for h in lost:
            self._evict_exact_handle_safe(h)  # or the adapter would take it for loaded
            self._vram_handles.discard(h)
        self.watcher.forget_lost(rows)
        if self._t0_handle in lost:
            self._t0_handle = None
            self.ensure_t0_anchor()
        for lid in [lid for lid in self._mounted if self._handles.get(lid) in lost]:
            try:
                self.mount_file_text(lid, self._compiled[self._handles[lid]].content)
            except FileNotLoaded as exc:
                if lid in self._mounted:
                    self.yoink_brick(lid, keep_in_ram=False)
                self._pending_notices.append(str(exc))
                self.room.tell(str(exc))
        return bool(lost)

    def _has_any_referenced_handle_for(self, rel_path: str) -> bool:
        """True if ANY historical or active handle for `rel_path` is pinned by SessionTree."""
        refd = self.session_tree.referenced_handles()
        cur = self._handles.get(rel_path)
        if cur and cur in refd:
            return True
        for h, lid in self._handle_to_logical.items():
            if lid == rel_path and h in refd:
                return True
        return False

    def mount_file_text(self, rel_path: str, content: str, *, pin: bool = False) -> dict[str, Any]:
        """Extract/mount one file brick behind immutable T0 (Law #10) and the files already mounted, and seed AST-CoW digest."""
        self._refuse_hidden(rel_path)
        content = self._without_cuts(rel_path, content)
        self.follow_cuts(rel_path.partition("::")[0], but=rel_path)
        self.ensure_t0_anchor()
        sha = _sha12(content)
        old_handle = self._handles.get(rel_path)
        if old_handle is None:  # loaded, not only stored anew
            self.read_at[rel_path] = time.time()
        if rel_path in self.room.aside() and self.disk.has_text(rel_path, content) and not self._before_a_cut(old_handle or ""):
            return self.reload_brick(rel_path)  # the same brick, not another one behind the files of now

        if not self._uses_adapter_brick_store():
            body = _brick_body(rel_path, content)
            new_handle = f"text_api:{rel_path}:{sha}"
            toks = estimate_tokens(body)
            info: dict[str, Any] = {"helios_brick_id": new_handle, "tokens": toks, "tier": "text_api"}
        else:
            info = self._compile_file(rel_path, content)
            new_handle = str(info["helios_brick_id"])
            toks = int(info.get("tokens") or estimate_tokens(content))

            if old_handle and old_handle != new_handle:
                self._let_go(rel_path, old_handle)

        # Seed unified AST-CoW + HippocampalIndex baseline
        ast_sha = self.cow_tracker.seed_source(rel_path, content, brick_id=rel_path)
        self.hippocampal_index.register_brick(rel_path, file_paths=[rel_path], body_text=content)
        self._file_sources[rel_path] = content
        self._file_revs.setdefault(rel_path, 1)
        self.memory_core.world.ast_hashes[rel_path] = ast_sha
        if rel_path not in self.memory_core.world.brick_ids:
            self.memory_core.world.brick_ids.append(rel_path)

        self._handles[rel_path] = new_handle
        self._content_shas[rel_path] = sha
        self._handle_tokens[new_handle] = toks
        self._handle_to_logical[new_handle] = rel_path
        self._vram_handles.add(new_handle)
        self._ram_handles.discard(new_handle)
        self._ram_warm.discard(rel_path)
        if rel_path not in self._mounted:
            self._mounted.append(rel_path)
        if pin:
            self._pinned.add(rel_path)
        self.compactor.touch(rel_path, tokens=toks)
        self._last_join_table = ""

        mount_res = self._sync_bus_view()
        self.disk.loaded(rel_path, content)
        self.extensions.emit("on_brick_mount", {"path": rel_path, "info": info, "mount": mount_res})
        return {**info, "mount": mount_res}

    def patch_file_text(self, rel_path: str, content: str) -> dict[str, Any]:
        """AST-CoW gated single-brick hot-patch: skips GPU on COSMETIC_SILENT; emits Law #15 notice on semantic edit."""
        self._refuse_hidden(rel_path)
        content = self._without_cuts(rel_path, content)
        self.ensure_t0_anchor()
        self.room.need(rel_path)
        sha = _sha12(content)
        old_handle = self._handles.get(rel_path)
        old_src = self._file_sources.get(rel_path)

        # Unified fast-path AST-CoW + 3-hash behavioral_digest classification
        cow_ev: CoWEvent = self.cow_tracker.process_file_edit(
            rel_path,
            content,
            brick_id=rel_path,
            old_source=old_src,
            reason="runtime_patch_file",
        )
        self.memory_core.reflexes.record_cow(cow_ev.action)
        self.memory_core.world.ast_hashes[rel_path] = cow_ev.new_ast_hash

        # COSMETIC_SILENT fast-path: skip GPU re-extraction (0 ms GPU, 0 notices, 100% brick retention!)
        if cow_ev.action == "skip_cosmetic" and old_handle is not None:
            self._file_sources[rel_path] = content
            self._content_shas[rel_path] = sha
            mount_res = self._sync_bus_view()
            self._record_tm_span(
                track="memory",
                kind="ast_cow_skip",
                label=f"cow_skip:{rel_path}",
                duration_ms=cow_ev.ast_ms,
                touched_files=[rel_path],
                attributes={
                    "action": cow_ev.action,
                    "classification": cow_ev.classification,
                    "skipped_cosmetic": True,
                    "ast_ms": cow_ev.ast_ms,
                    "preserved_bricks_pct": cow_ev.preserved_bricks_pct,
                },
            )
            return {
                "ok": True,
                "helios_brick_id": old_handle,
                "skipped_cosmetic": True,
                "cow_action": cow_ev.action,
                "classification": cow_ev.classification,
                "new_signature": None,
                "notice": None,
                "cow_event": cow_ev.to_dict(),
                "cow_preserved": False,
                "preserved_handle": None,
                "mount": mount_res,
            }

        # Semantic edit: invalidate affected L3_events (cascading tombstones) & emit Law #15 AST notice
        rev = self._file_revs.get(rel_path, 1) + 1
        self._file_revs[rel_path] = rev
        tainted_ids = self.memory_core.history.invalidate_event_cascade(
            target=rel_path,
            reason=cow_ev.classification,
        )
        syms_desc = ", ".join(map(shown_name, cow_ev.changed_symbols)) if cow_ev.changed_symbols else shown_name(rel_path)
        self.memory_core.history.append_event(
            brick_id=rel_path,
            rev=rev,
            target=rel_path,
            change_summary=f"{cow_ev.classification} update ({syms_desc})",
            why=cow_ev.new_signature or "semantic workspace edit",
            source_tag="file_edit",
            event_id=f"edit:{rel_path}:r{rev}",
            verification_tier="verified_edit",
            metadata={"classification": cow_ev.classification, "changed_symbols": list(cow_ev.changed_symbols)},
        )
        if cow_ev.declarative_notice:
            self._pending_notices.append(cow_ev.declarative_notice)
            self._dirty_diffs.append(
                f"{shown_name(rel_path)} (rev {rev}, {cow_ev.classification}): {cow_ev.new_signature or syms_desc}"
            )
            self._dirty_diffs = self._dirty_diffs[-32:]

        # Invalidate any stale surgical AST slices (`rel_path::Symbol`) derived from the old file text.
        # First, so that the file is not compiled behind them.
        if "::" not in rel_path:
            stale_slices = [lid for lid in list(self._mounted) if lid.startswith(f"{rel_path}::")]
            for slid in stale_slices:
                try:
                    self.yoink_brick(slid, keep_in_ram=self._has_any_referenced_handle_for(slid))
                except Exception:
                    pass

        cow_preserved = False
        if not self._uses_adapter_brick_store():
            # Ring 1 TEXT_API: no GPU KV brick extraction; t0 prefix remains 100% immutable!
            new_handle = f"text_api:{rel_path}:{sha}"
            toks = estimate_tokens(_brick_body(rel_path, content))
            info: dict[str, Any] = {"helios_brick_id": new_handle, "tokens": toks, "tier": "text_api"}
        else:
            # True Copy-on-Write: NEVER call prefix-evicting `patch_brick(rel_path)` if ANY
            # historical or active handle for `rel_path` is referenced by another SessionTree branch!
            any_refd = self._has_any_referenced_handle_for(rel_path)
            if any_refd:
                info = self._compile_file(rel_path, content)
                new_handle = str(info["helios_brick_id"])
                if old_handle and old_handle != new_handle and old_handle in self._vram_handles:
                    if self.session_tree.is_handle_referenced(old_handle):
                        is_tail = bool(self._mounted and self._mounted[-1] == rel_path)
                        strip = self.bridge.should_strip_on_offload(self.adapter, is_tail=is_tail)
                        self._park_handles([old_handle], strip=strip)
                        self._vram_handles.discard(old_handle)
                        self._ram_handles.add(old_handle)
                    else:
                        self._vram_handles.discard(old_handle)
                cow_preserved = True
            else:
                info = self._compile_file(rel_path, content, replace=True)
                new_handle = str(info["helios_brick_id"])
                if old_handle and old_handle != new_handle:
                    self._vram_handles.discard(old_handle)
                    self._ram_handles.discard(old_handle)
                    self._handle_to_logical.pop(old_handle, None)
                    self._handle_tokens.pop(old_handle, None)
            toks = int(info.get("tokens") or estimate_tokens(content))

        self._file_sources[rel_path] = content
        self.hippocampal_index.register_brick(rel_path, file_paths=[rel_path], body_text=content)
        self._handles[rel_path] = new_handle
        self._content_shas[rel_path] = sha
        self._handle_tokens[new_handle] = toks
        self._handle_to_logical[new_handle] = rel_path
        self._vram_handles.add(new_handle)
        self._ram_handles.discard(new_handle)
        self._ram_warm.discard(rel_path)
        if rel_path not in self._mounted:
            self._mounted.append(rel_path)
        self.compactor.touch(rel_path, tokens=toks)
        self._last_join_table = ""

        mount_res = self._sync_bus_view()
        self.disk.loaded(rel_path, content)
        self._record_tm_span(
            track="memory",
            kind="ast_cow_refresh",
            label=f"cow_refresh:{rel_path}:{cow_ev.classification}",
            duration_ms=cow_ev.ast_ms,
            tokens=toks,
            touched_files=[rel_path],
            attributes={
                "action": cow_ev.action,
                "classification": cow_ev.classification,
                "skipped_cosmetic": False,
                "ast_ms": cow_ev.ast_ms,
                "preserved_bricks_pct": cow_ev.preserved_bricks_pct,
            },
        )
        l3_patch_res: Optional[dict[str, Any]] = None
        if self.enable_incremental_l3_patch:
            l3_patch_res = self.incremental_patch_l3(
                rel_path,
                content,
                classification=cow_ev.classification,
                new_signature=cow_ev.new_signature,
            )

        self.extensions.emit(
            "on_brick_edit",
            {
                "path": rel_path,
                "info": info,
                "mount": mount_res,
                "cow_preserved": cow_preserved,
                "classification": cow_ev.classification,
                "notice": cow_ev.declarative_notice,
            },
        )
        return {
            **info,
            "skipped_cosmetic": False,
            "cow_action": cow_ev.action,
            "classification": cow_ev.classification,
            "new_signature": cow_ev.new_signature,
            "notice": cow_ev.declarative_notice,
            "tainted_event_ids": tainted_ids,
            "cow_event": cow_ev.to_dict(),
            "cow_preserved": cow_preserved,
            "preserved_handle": old_handle if cow_preserved else None,
            "l3_patch": l3_patch_res,
            "mount": mount_res,
        }

    def yoink_brick(self, rel_path: str, *, keep_in_ram: bool = True) -> dict[str, Any]:
        """Move `rel_path` out of active VRAM into Host CPU RAM (or hard-evict if unreferenced)."""
        if rel_path not in self._handles:
            raise NotThere(f"{f'{shown_name(rel_path)} is not loaded' if rel_path else 'Usage: /yoink <file>'}. Loaded: {', '.join(map(shown_name, self._mounted)) or 'nothing'}.")
        self.room.forget(rel_path)
        hid = self._handles[rel_path]
        is_tail = bool(self._mounted and self._mounted[-1] == rel_path)
        is_sole = len(self._mounted) == 1 and is_tail
        if rel_path in self._mounted:
            self._mounted.remove(rel_path)

        # Protect CoW handles referenced by SessionTree from accidental hard eviction (active OR historical!)
        eff_keep_ram = keep_in_ram or self._has_any_referenced_handle_for(rel_path)
        if eff_keep_ram:
            strip = self.bridge.should_strip_on_offload(self.adapter, is_tail=is_tail, is_sole_tail=is_sole)
            tier_res = self._park_whole([hid], strip=strip)
            # Agents get this answer. Files of another project or hidden ones can be in the list of the server and among those that had to leave.
            tier_res = {k: v for k, v in tier_res.items() if k not in ("there", "where", "refused", "one_by_one")}
            self._vram_handles.discard(hid)
            self._ram_handles.add(hid)
            self._ram_warm.add(rel_path)
            mode = "ram_offload"
        else:
            tier_res = self.adapter.evict_brick(rel_path)
            self._handles.pop(rel_path, None)
            self._content_shas.pop(rel_path, None)
            self._vram_handles.discard(hid)
            self._ram_handles.discard(hid)
            self._handle_to_logical.pop(hid, None)
            self._handle_tokens.pop(hid, None)
            self._ram_warm.discard(rel_path)
            self.compactor.remove_tracking(rel_path)
            mode = "hard_evict"

        self._last_join_table = ""
        mount_res = self._sync_bus_view()
        self.extensions.emit("on_brick_evict", {"path": rel_path, "mode": mode, "mount": mount_res})
        return {"ok": True, "path": rel_path, "mode": mode, "tier_res": tier_res, "mount": mount_res}

    def reload_brick(self, rel_path: str) -> dict[str, Any]:
        """DMA-reload an offloaded brick from Host CPU RAM back into VRAM (0 prefill!).

        If a mounted file was compiled behind the same text meanwhile, the brick is compiled again behind the others. If the
        file has another text by now, that one is loaded.
        """
        if rel_path not in self._handles:
            raise NotThere(f"{shown_name(rel_path)} is not known here. /mount {shown_name(rel_path)} loads it." if rel_path else "Usage: /reload-brick <file>")
        self._refuse_hidden(rel_path)  # it may have been hidden while it was parked
        if self.disk.newer(rel_path):
            return {"ok": True, "recompiled": True, "changed_on_disk": True, **self.disk._load_now(rel_path)}
        hid = self._handles[rel_path]
        self._look_at_slot0()
        if self._before_a_cut(hid):
            return {"ok": True, "recompiled": True, **self.mount_file_text(rel_path, self._text_now(rel_path))}
        clashes = self.capability().native_kv_bricks and rel_path not in self._mounted and self._front_clashes(rel_path)
        knows = hasattr(self.adapter, "park_bricks") or self.capability().native_kv_bricks  # whether the same brick came back
        if clashes or knows and hid not in self._vram_handles and not self.room.fit(
            lambda: self._bring_back(hid), lid=rel_path, tokens=self._handle_tokens.get(hid, 0)
        ):
            old = hid
            rel = {"ok": True, "recompiled": True, **self._compile_file(rel_path, self._compiled[old].content)}
            hid = str(rel["helios_brick_id"])
            self._handles[rel_path] = hid
            self._handle_to_logical[hid] = rel_path
            self._handle_tokens[hid] = int(rel.get("tokens") or self._handle_tokens.get(old, 0))
            if hid != old and not self.session_tree.is_handle_referenced(old):
                self._evict_exact_handle_safe(old)
                self._ram_handles.discard(old)
                self._handle_tokens.pop(old, None)
                self._handle_to_logical.pop(old, None)
        else:
            rel = {"ok": True, "helios_brick_id": hid} if knows else self.adapter.reload_bricks([hid])
        self._ram_handles.discard(hid)
        self._vram_handles.add(hid)
        self._ram_warm.discard(rel_path)
        if rel_path not in self._mounted:
            self._mounted.append(rel_path)
        self.compactor.touch(rel_path, tokens=self._handle_tokens.get(hid))
        self._last_join_table = ""
        mount_res = self._sync_bus_view()
        return {**rel, "mount": mount_res}

    def _evict_exact_handle_safe(self, handle: str, for_room: bool = False) -> bool:
        """Evict an exact engine brick handle without appending a trailing '_' prefix (BUG-01 fix). True: the server has said that it is gone."""
        gone = lambda res: not isinstance(res, dict) or bool(res.get("ok", True)) and not res.get("deferred")  # noqa: E731
        evict_exact = getattr(self.adapter, "evict_exact_handle", None)
        if for_room and isinstance(self.adapter, HeliosAdapter):  # the card is full: also if another KVDeck uses it
            evict_exact = functools.partial(self.adapter.evict_exact_handle, for_room=True)
        if callable(evict_exact):
            try:
                return gone(evict_exact(handle))
            except Exception:
                pass
        try:
            return gone(self.adapter.evict_brick(handle, exact=True))
        except TypeError:
            try:
                return gone(self.adapter.evict_brick(handle))
            except Exception:
                return False
        except Exception:
            return False

    # ------------------------------------------------------------------
    # True CoW Tree Branching (/fork, /switch, /bookmark, /diff-branch, /gc)
    # ------------------------------------------------------------------

    def take_notes_of(self, manifest: Mapping[str, Any]) -> None:
        """The notes of a conversation, as its last answer left them, take the place of those that are there."""
        self.compactor.restore_w0_snapshot(manifest.get("w0_snapshot"))
        self._w0_capsules = list(manifest.get("w0_capsules") or [])

    def goes_on_from(self) -> str:
        """`kvdeck chat -c`: its notes are there again. Its files are not, and this line names them for the person."""
        node = self.session_tree.nodes.get(self.session_tree.head_id or "")
        kept = (node.kv_manifest if node else None) or {}
        self.take_notes_of(kept)
        lids = {lid.partition("::")[0] for lid in kept.get("mounted_bricks") or ()}
        self.disk.follow_what_was_told(lids)
        names = sorted({self.renamed.get(lid, lid) for lid in lids})
        names = [shown_name(n) for n in names if self.tools.may_load(n) and (self.workspace_root / n).is_file()]
        if not names:
            return ""
        return f"Loaded at its last answer, and not now: {', '.join(names)}. /mount FILE loads {'it' if len(names) == 1 else 'one'} again."

    def fork_session(self, from_node_id: Optional[str] = None, *, label: str = "") -> SessionNode:
        """Fork the session tree at `from_node_id` (default: head) preserving & reconciling the CoW KV manifest."""
        prev_head = self.session_tree.head_id
        eff_manifest = self.kv_manifest() if from_node_id is None else None
        node = self.session_tree.fork(from_node_id, label=label, kv_manifest=eff_manifest)
        self.conversation.anew = False  # the person has said where it goes on
        # BUG-22 fix: if forking from a historical node, reconcile live VRAM/RAM/W0 to match that fork!
        self.last_not_loaded = []
        if from_node_id is not None and node.parent_id != prev_head:
            self.switch_session(node.node_id)
        self.extensions.emit("on_fork", {"node_id": node.node_id, "parent_id": node.parent_id, "label": node.label})
        return node

    def bookmark_session(self, name: str) -> SessionNode:
        """Create a named CoW bookmark node at the current head with the live KV manifest."""
        node = self.session_tree.bookmark(name, kv_manifest=self.kv_manifest())
        return node

    def diff_branches(self, a_ref: str, b_ref: str) -> dict[str, Any]:
        """Diff live KV manifests, CoW handles, and W0 state between two nodes or bookmarks."""
        return self.session_tree.diff_branches(a_ref, b_ref)

    def switch_session(self, node_id: str) -> dict[str, Any]:
        """Switch active head to `node_id` (or bookmark), atomically reconciling VRAM/RAM handles and joining W0!"""
        resolved_id = self.session_tree.resolve_ref(node_id)
        gate = self.extensions.emit_gate(
            "on_switch",
            {"from_node_id": self.session_tree.head_id, "to_node_id": resolved_id},
        )
        if not gate.allowed:
            return {"ok": False, "vetoed": True, "reasons": gate.reasons, "gate": gate.to_dict()}

        # BUG-23 fix: read target manifest BEFORE mutating head or local handle sets!
        target_node = self.session_tree.nodes[resolved_id]
        manifest = target_node.kv_manifest or {}
        self.tools.named.update(manifest.get("named_by_person") or ())
        lids = [*(manifest.get("mounted_bricks") or ()), *(manifest.get("ram_warm_bricks") or ())]
        self.disk.follow_what_was_told({lid.partition("::")[0] for lid in lids})
        want_mounted, not_loaded = [], []
        for lid in manifest.get("mounted_bricks") or []:
            try:
                self._refuse_hidden(lid)
                if self._hidden_by_now(lid):
                    raise FileNotLoaded(lid, WorkspaceSecurityError(NEW_NAME), alone=True)
                want_mounted.append(lid)
            except FileNotLoaded as exc:  # hidden since then
                not_loaded.append(str(exc))
        not_loaded.extend(
            f"{shown_name(lid)} was put aside when the card was full. /mount {shown_name(lid)} loads it."
            for lid in manifest.get("put_aside") or () if lid not in self._handles and self.tools.may_refresh(lid.partition("::")[0])
        )
        want_ram = set(manifest.get("ram_warm_bricks") or [])
        want_handles: dict[str, str] = dict(manifest.get("handles") or {})
        want_shas: dict[str, str] = dict(manifest.get("content_shas") or {})
        want_set = set(want_mounted)

        # Resolve target VRAM handles (prefer exact handle stored in target manifest!)
        target_vram_handle_by_lid: dict[str, str] = {}
        self._look_at_slot0()
        for lid in want_mounted:
            h = want_handles.get(lid) or self._handles.get(lid)
            if h and not self._before_a_cut(h):
                target_vram_handle_by_lid[lid] = h
        want_vram_handles = set(target_vram_handle_by_lid.values())

        # Plan offload sets without mutating local tracking until adapter calls succeed
        protected = ({self._t0_handle} if self._t0_handle else set()) | self.watcher.compiled_rule_handles()
        to_offload_strip: list[str] = []
        to_offload_keep: list[str] = []
        offload_ram_lids: set[str] = set()
        for idx, lid in enumerate(list(self._mounted)):
            cur_h = self._handles.get(lid)
            if cur_h and cur_h not in want_vram_handles and cur_h not in protected and cur_h in self._vram_handles:
                is_tail = idx == len(self._mounted) - 1
                is_sole = len(self._mounted) == 1
                if self.bridge.should_strip_on_offload(self.adapter, is_tail=is_tail, is_sole_tail=is_sole):
                    to_offload_strip.append(cur_h)
                else:
                    to_offload_keep.append(cur_h)
                if lid not in want_set:
                    offload_ram_lids.add(lid)

        for cur_h in list(self._vram_handles):
            if cur_h not in want_vram_handles and cur_h not in protected and cur_h not in to_offload_strip and cur_h not in to_offload_keep:
                to_offload_strip.append(cur_h)

        # Execute adapter offload calls FIRST (fail cleanly with zero partial local corruption!)
        if to_offload_strip:
            self._park_whole(to_offload_strip, strip=True)
        if to_offload_keep:
            self._park_whole(to_offload_keep, strip=False)

        offloaded_all = to_offload_strip + to_offload_keep
        offloaded_count = len(offloaded_all)
        for cur_h in offloaded_all:
            self._vram_handles.discard(cur_h)
            self._ram_handles.add(cur_h)
        self._ram_warm.update(offload_ram_lids)

        # Plan DMA reload FIRST, execute adapter reload BEFORE mutating local tracking
        to_reload_pairs: list[tuple[str, str]] = []
        already_vram_pairs: list[tuple[str, str]] = []
        missing_lids: list[str] = []
        re_extracted: list[str] = []
        for lid in want_mounted:
            th = target_vram_handle_by_lid.get(lid)
            if th and th in self._ram_handles:
                to_reload_pairs.append((lid, th))
            elif th and th in self._vram_handles:
                already_vram_pairs.append((lid, th))
            else:
                missing_lids.append(lid)

        to_reload = [th for _, th in to_reload_pairs]
        if to_reload and (hasattr(self.adapter, "park_bricks") or not self.adapter.reload_bricks(to_reload).get("ok", True)):
            for pair in list(to_reload_pairs):
                try:
                    back = self._bring_back(pair[1])
                except ServerBusyError:  # room is made below, when it is known what is loaded
                    back = False
                if not back:
                    to_reload_pairs.remove(pair)
                    missing_lids.append(pair[0])
            missing_lids.sort(key=want_mounted.index)

        for lid, th in to_reload_pairs:
            self._ram_handles.discard(th)
            self._vram_handles.add(th)
            self._handles[lid] = th
            self._handle_to_logical[th] = lid
            self._ram_warm.discard(lid)
        for lid, th in already_vram_pairs:
            self._handles[lid] = th
            self._ram_warm.discard(lid)

        # Commit head pointer now that offload & reload succeeded
        target = self.session_tree.switch_to(resolved_id)
        self.conversation.goes_on()

        # Re-extract missing bricks with BUG-02 real ASTSymbolIndex slice extraction (no swallowed AttributeError!)
        re_extracted_set: set[str] = set()
        self._mounted = [lid for lid in want_mounted if lid not in missing_lids]  # these stand in front of the missing ones
        if any("::" in lid for lid in missing_lids):
            self.ast_index.sync()
        for lid in missing_lids:
            if (made := self._compiled.get(target_vram_handle_by_lid.get(lid, ""))) is not None:  # lost: the text of that branch
                try:
                    self.mount_file_text(lid, made.content)
                    re_extracted.append(lid)
                    re_extracted_set.add(lid)
                except FileNotLoaded as exc:
                    not_loaded.append(str(exc))
                continue
            if "::" in lid:
                base_rel, sym_name = lid.split("::", 1)
                full = self.workspace_root / base_rel
                if full.exists() and full.is_file():
                    try:
                        raw_src = self.tools.text_of(base_rel, full)
                    except CutWaits as exc:
                        not_loaded.append(str(exc))
                        continue
                    slice_res = self.ast_index.extract_surgical_slice(base_rel, raw_src, sym_name)
                    slice_text = str(slice_res.get("text") or raw_src)
                    try:
                        self.mount_file_text(lid, slice_text)
                    except FileNotLoaded as exc:
                        not_loaded.append(str(exc))
                        continue
                    re_extracted.append(lid)
                    re_extracted_set.add(lid)
                continue
            full = self.workspace_root / lid
            if full.exists() and full.is_file():
                try:
                    self.mount_file_text(lid, full.read_text(encoding="utf-8", errors="replace"))
                except FileNotLoaded as exc:
                    not_loaded.append(str(exc))
                    continue
                re_extracted.append(lid)
                re_extracted_set.add(lid)

        # Restore logical handle bindings & SHAs ONLY for reused handles (never poison freshly re-extracted SHAs!)
        for lid, h in want_handles.items():
            if lid not in want_set and (h in self._ram_handles or h in self._vram_handles):
                self._handles[lid] = h
                self._handle_to_logical[h] = lid
        for lid, sha in want_shas.items():
            if lid not in re_extracted_set and self._handles.get(lid) == want_handles.get(lid):
                self._content_shas[lid] = sha
                if made := self._compiled.get(self._handles.get(lid, "")):
                    self._file_sources[lid] = made.content  # or an edit made in the other branch would look like no change

        self._mounted = [lid for lid in want_mounted if lid in self._mounted]
        self._ram_warm.update(lid for lid in want_ram if lid in self._handles and lid not in want_set)
        self._ram_warm.difference_update(want_set)

        # Restore CoW W0 snapshot verbatim for target branch (branch-isolated facts!)
        existing_capsules = list(self._w0_capsules)
        target_capsules = list(manifest.get("w0_capsules") or [])
        merged_capsules = list(target_capsules)
        for cap in existing_capsules:
            if cap not in merged_capsules:
                merged_capsules.append(cap)
        self._w0_capsules = [c for c in merged_capsules if not self.forgotten_notes(of_capsule(c))][-24:]
        w0_snap = self.compactor.restore_w0_snapshot(manifest.get("w0_snapshot"))

        self._last_join_table = ""
        self.last_not_loaded = not_loaded
        other_on_disk = self.disk.keep_what_is_loaded()
        mount_res = self._sync_bus_view()
        return {
            "ok": True,
            "node_id": target.node_id,
            "mounted_bricks": list(self._mounted),
            "ram_warm_bricks": sorted(self._ram_warm),
            "handles": {lid: self._handles[lid] for lid in self._mounted if lid in self._handles},
            "offloaded_count": offloaded_count,
            "reloaded_count": len(to_reload_pairs),
            "re_extracted": re_extracted,
            "not_loaded": not_loaded,
            "other_on_disk": other_on_disk,
            "w0_revision": w0_snap.get("revision", 0),
            "mount": mount_res,
        }

    def garbage_collect(self) -> dict[str, Any]:
        """Evict unreferenced engine handles not pinned by active VRAM, T0, bookmarks, or watcher rules."""
        protected: set[str] = set(self._vram_handles) | self.watcher.compiled_rule_handles() | {self._handles[lid] for lid in self.room.aside()}
        if self._t0_handle:
            protected.add(self._t0_handle)
        known = set(self._vram_handles) | set(self._ram_handles) | set(self._handle_to_logical.keys())
        candidates = self.session_tree.garbage_collect_candidates(known, protected_handles=protected)

        evicted: list[str] = []
        for hid in candidates:
            lid = self._handle_to_logical.get(hid)
            self._evict_exact_handle_safe(hid)
            evicted.append(hid)
            self._ram_handles.discard(hid)
            self._vram_handles.discard(hid)
            self._handle_tokens.pop(hid, None)
            self._handle_to_logical.pop(hid, None)
            if lid and self._handles.get(lid) == hid:
                self._handles.pop(lid, None)
                self._content_shas.pop(lid, None)
                self._ram_warm.discard(lid)

        return {
            "ok": True,
            "evicted_handles": evicted,
            "evicted_count": len(evicted),
            "skipped_prefix_shared": [],
            "remaining_handles": len(self._handle_to_logical),
        }

    # ------------------------------------------------------------------
    # Two-Layer Compaction (/compact, /compact-auto)
    # ------------------------------------------------------------------

    def maybe_auto_compact(self, *, vram_token_budget: Optional[int] = None) -> dict[str, Any]:
        """Layer 1: lossless LRU offload of cold non-pinned VRAM bricks to `RAM_WARM` when over budget."""
        token_counts = {
            lid: self._handle_tokens.get(self._handles.get(lid, ""), 0)
            for lid in self._mounted
        }
        res = self.compactor.enforce_vram_budget(
            self._mounted,
            offload_fn=lambda lid: self.yoink_brick(lid, keep_in_ram=True),
            token_counts=token_counts,
            vram_token_budget=vram_token_budget,
            pinned=sorted(self._pinned),
        )
        if res.get("triggered"):
            self.extensions.emit("on_compact", {"layer": "vram_lru", **res})
        return res

    def commit_turn_capsule(
        self,
        summary: str,
        *,
        keep_facts: Optional[list[str]] = None,
        ruled_out: Optional[list[str]] = None,
        open_questions: Optional[list[str]] = None,
        call_graph_links: Optional[list[str]] = None,
        own: bool = False,
    ) -> SessionNode:
        """Append a Layer-2 `W0` Micro-Compact capsule and record a `compact` node in the SessionTree. `own`: in the person's words."""
        cap = {
            "capsule_id": f"C{len(self._w0_capsules) + 1}",
            "summary": str(summary).strip(),
            "keep_facts": list(keep_facts or []),
            "behind": self._in_front(),
            "ts": round(time.time(), 2),
            "own": own,
        }
        self._w0_capsules.append(cap)
        diff = self.compactor.commit_capsule(
            cap["summary"],
            keep_facts=keep_facts or (),
            ruled_out=ruled_out or (),
            open_questions=open_questions or (),
            call_graph_links=call_graph_links or (),
            own=own,
        )
        node = self.session_tree.append_node(
            kind="compact",
            label=cap["capsule_id"],
            turn_summary=cap["summary"],
            kv_manifest=self.kv_manifest(),
        )
        self.extensions.emit("on_turn_commit", {"capsule": cap, "diff": diff, "node_id": node.node_id})
        self.extensions.emit("on_compact", {"layer": "w0_capsule", "node_id": node.node_id, "diff": diff})
        return node

    # ------------------------------------------------------------------
    # Composable `.kvcore/`, Hot-Swappable `/soul`, 75% Context Lifecycle & Oracle
    # ------------------------------------------------------------------

    def set_l3_concept_map(self, markdown: str) -> None:
        """Set the frozen L3 Concept Map persisted in `02_episodic/l3_concept_map.md`."""
        self._l3_concept_map = str(markdown or "").strip()
        self.sync_kvcore_workspace()

    def incremental_patch_l3(
        self,
        rel_path: str,
        new_source: str,
        *,
        classification: str = "SIGNATURE_BREAKING",
        new_signature: Optional[str] = None,
        patch_fn: Optional[Any] = None,
        use_adapter: bool = False,
        max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
    ) -> dict[str, Any]:
        """Probe 5.5a: splice 1-brick contrastive Δ_goodies update into `.kvcore/02_episodic/l3_concept_map.md` + WAL span."""
        eff_fn = patch_fn if patch_fn is not None else self._l3_patch_fn
        res = incremental_patch_l3_section(
            self._l3_concept_map,
            rel_path,
            new_source,
            classification=classification,
            new_signature=new_signature,
            patch_fn=eff_fn,
            adapter=(self.adapter if (use_adapter and eff_fn is None) else None),
            max_tokens=max_tokens,
        )
        self._l3_concept_map = res["updated_concept_map"]
        self.sync_kvcore_workspace()
        self._record_tm_span(
            track="memory",
            kind="l3_incremental_patch",
            label=f"l3_patch:{res['file_path']}:{classification}",
            duration_ms=float(res["elapsed_ms"]),
            touched_files=[res["file_path"]],
            attributes={
                "classification": classification,
                "patch_mode": res["mode"],
                "max_tokens": res["max_tokens"],
                "elapsed_ms": res["elapsed_ms"],
                "core_sha256": self.memory_core.compute_core_sha256()[:16],
            },
        )
        return res

    def record_scar(
        self,
        *,
        attempt: str,
        obstruction: str,
        pivot: str,
        witness: str = "",
        target: str = "",
    ) -> dict[str, Any]:
        """Record a structured Obstruction->Pivot scar into `02_episodic/scars.jsonl` and L3 lessons."""
        rec = {
            "ts": round(time.time(), 6),
            "target": str(target or "").strip(),
            "attempt": str(attempt or "").strip(),
            "obstruction": str(obstruction or "").strip(),
            "pivot": str(pivot or "").strip(),
            "witness": str(witness or "").strip(),
        }
        self._scars.append(rec)
        lesson = f"Dead-End: {rec['attempt']} failed ({rec['obstruction']}) -> Pivot: {rec['pivot']}"
        self.memory_core.history.append_lesson(lesson)
        self.sync_kvcore_workspace()
        return rec

    def _render_scars_text(self) -> str:
        lines: list[str] = []
        for s in self._scars:
            wit = f" | witness: {s['witness']}" if s.get("witness") else ""
            lines.append(
                f"- Attempt: {s['attempt']} -> Obstruction: {s['obstruction']} -> Pivot: {s['pivot']}{wit}"
            )
        if lessons := without_forgotten(self, self.memory_core.history).lessons_md.strip():
            lines.append(lessons)
        return may_be_told(self, "\n".join(lines).strip())

    # What KVDeck itself tells a model about earlier edits, see `told`. A file can have been hidden or cut since.

    def ledger_to_tell(self, max_events: Optional[int] = None) -> str:
        return may_be_told(self, without_forgotten(self, self.memory_core.history).render_ledger(max_events, include_superseded=False))

    def notices_to_tell(self) -> list[str]:
        return lines_to_tell(self, (n for n in self._pending_notices if str(n or "").strip()))

    def diffs_to_tell(self) -> list[str]:
        return lines_to_tell(self, self._dirty_diffs)

    def _in_front(self) -> list[str]:
        """The files that an answer or a note of the model rests on: those that are loaded, and those behind the earlier answers and
        notes that it reads."""
        board = self.compactor.board
        return sorted({*(lid.partition("::")[0] for lid in self._mounted), *self.conversation.behind, *self.conversation.found, *board.files_behind(without=board.left_out())})

    def _hidden_by_now(self, lid: str) -> bool:
        """A bookmark has the text of a file as it was then. That file has another name now, and is hidden under it."""
        base = lid.partition("::")[0]
        return not os.path.lexists(self.workspace_root / base) and not self.may_tell_of(base)

    def may_tell_of(self, name: str) -> bool:
        """Whether a model may hear of what stood in this file, also if it was hidden under a name that it got later."""
        names = [name]
        while (to := self.renamed.get(name, "")) and to not in names and not self._is_back(name):
            names.append(name := to)
        return all(map(self.tools.may_refresh, names))

    def _is_back(self, name: str) -> bool:
        """The file stands under its old name again: it is the very file, or it has the very text that was read. That nothing is left under the
        new name says nothing: it can have been moved on or deleted there, and what stands here is another one."""
        was, path = self.was.get(name), self.workspace_root / name
        with contextlib.suppress(OSError):
            st = os.stat(path)
            if was and [st.st_dev, st.st_ino] == list(was["entry"]) and 0 < born(str(path), st) <= was["at"] + TICK_NS:
                return True
            return bool(was and "mark" in was) and st.st_size == was["size"] and text_mark(text_of(path.read_bytes())) == was["mark"]
        return False

    def _may_rest_on(self, files: Iterable[str]) -> bool:
        return all(map(self.may_tell_of, files))

    @property
    def cut_answers(self) -> Any:
        """What of the earlier answers and notes repeats something that the person has cut out of a file."""
        if self._cut_answers is None:
            from kvlink.studio.cut_answers import of_chat

            self._cut_answers = of_chat(self)
        return self._cut_answers

    def notes_to_tell(self) -> str:
        return may_be_told(self, self.compactor.render_w0_markdown())  # KVDeck's own notes at a compaction name what was edited

    def concept_map_to_tell(self) -> str:
        return may_be_told(self, self._l3_concept_map)

    @staticmethod
    def _atomic_write_bytes(path: Path, data: bytes) -> None:
        """Atomically write bytes via sibling temp file + `os.replace` (safe concurrent MCP/CLI reads)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
            os.replace(tmp_name, path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def sync_kvcore_workspace(self) -> Path:
        """Atomically sync both the 4-folder `.kvcore/` layout AND SHA-256 `manifest.json` bundle for shared MCP/CLI reads."""
        self.memory_core.world.workspace_root = str(self.workspace_root)
        self.memory_core.world.brick_ids = sorted(dict.fromkeys(list(self._mounted) + list(self._ram_warm)))
        self.talk_place.note()
        root = self.core_root
        d_soul = root / "01_soul"
        d_ep = root / "02_episodic"
        d_world = root / "03_world_mounts"
        d_ref = root / "04_reflex"
        for d in (root, d_soul, d_ep, d_world, d_ref):
            d.mkdir(parents=True, exist_ok=True)

        files = self.memory_core.serialized_files()
        # 1) 4-folder human/CLI layout (`01_soul/`, `02_episodic/`, `03_world_mounts/`, `04_reflex/`)
        self._atomic_write_bytes(d_soul / "basis.json", files["basis.json"])
        self._atomic_write_bytes(d_ep / "l3_events.jsonl", files["l3_events.jsonl"])
        self._atomic_write_bytes(d_ep / "l3_lessons.md", files["l3_lessons.md"])
        cmap_body = self._l3_concept_map or self.memory_core.history.lessons_md or "# L3 Concept Map\n"
        self._atomic_write_bytes(
            d_ep / "l3_concept_map.md",
            (cmap_body if cmap_body.endswith("\n") else (cmap_body + "\n")).encode("utf-8"),
        )
        scars_txt = "\n".join(json.dumps(s, sort_keys=True, ensure_ascii=False) for s in self._scars)
        self._atomic_write_bytes(d_ep / "scars.jsonl", ((scars_txt + "\n") if scars_txt else "").encode("utf-8"))
        deltas_txt = "\n".join(json.dumps(w, sort_keys=True, ensure_ascii=False) for w in self._wrap_deltas)
        self._atomic_write_bytes(d_ep / "wrap_deltas.jsonl", ((deltas_txt + "\n") if deltas_txt else "").encode("utf-8"))
        self._atomic_write_bytes(d_world / "world_mounts.json", files["world_mounts.json"])
        self._atomic_write_bytes(d_ref / "reflexes.json", files["reflexes.json"])

        # 2) Root-level SHA-256 verified bundle files (layer files first, manifest.json LAST) for `mcp_server`!
        for fname, blob in files.items():
            self._atomic_write_bytes(root / fname, blob)
        manifest = self.memory_core.build_manifest()
        manifest_bytes = (json.dumps(manifest, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        self._atomic_write_bytes(root / "manifest.json", manifest_bytes)
        return root

    def checkpoint_core(self, tag: Optional[str] = None) -> dict[str, Any]:
        """Atomically save a SHA-256 verified `.kvcore` checkpoint bundle and sync the workspace `.kvcore/` view."""
        self.sync_kvcore_workspace()
        bundle_path = save_checkpoint(self.memory_core, self.core_checkpoints_dir, tag=tag)
        # Also persist sidecar 02_episodic files inside a sibling metadata file if needed for rewind
        manifest = self.memory_core.build_manifest(tag=tag)
        rec = {
            "tag": manifest.get("tag"),
            "core_sha256": manifest["core_sha256"],
            "soul_id": self.memory_core.soul.soul_id,
            "layer_hashes": manifest["layer_hashes"],
            "bundle_path": str(bundle_path),
            "ts": round(time.time(), 6),
        }
        self._core_checkpoints.append(rec)
        return {"ok": True, **rec}

    def load_core(self, bundle_path: str | Path) -> dict[str, Any]:
        """Load and SHA-256 verify a `.kvcore/` checkpoint bundle into the active runtime."""
        loaded = load_checkpoint(bundle_path)
        self.memory_core = loaded
        self.sync_kvcore_workspace()
        manifest = loaded.build_manifest()
        return {
            "ok": True,
            "core_id": loaded.core_id,
            "soul_id": loaded.soul.soul_id,
            "core_sha256": manifest["core_sha256"],
            "layer_hashes": manifest["layer_hashes"],
            "bundle_path": str(Path(bundle_path).resolve()),
        }

    def rewind_core(self, ref: str = "prev") -> dict[str, Any]:
        """Rewind `.kvcore` to a prior SHA-256 verified checkpoint (`prev`, tag, SHA prefix, or path)."""
        key = str(ref or "prev").strip()
        target_path: Optional[Path] = None
        cand_path = self.talk_place.find(Path(key).resolve())
        if cand_path.is_dir() and (cand_path / "manifest.json").is_file():
            target_path = cand_path
        elif key in ("prev", "previous", "back", "-1"):
            if len(self._core_checkpoints) >= 2:
                target_path = Path(self._core_checkpoints[-2]["bundle_path"])
            elif len(self._core_checkpoints) == 1:
                target_path = Path(self._core_checkpoints[0]["bundle_path"])
        else:
            for rec in reversed(self._core_checkpoints):
                if rec.get("tag") == key or str(rec.get("core_sha256") or "").startswith(key):
                    target_path = Path(rec["bundle_path"])
                    break
            if target_path is None:
                saved = (c for p in self.talk_place.places() for c in sorted((p / "cores").glob("*.kvcore")))
                target_path = next((c for c in saved if key in c.name and (c / "manifest.json").is_file()), None)
        if target_path is None:
            return {"ok": False, "error": f"No .kvcore checkpoint matching {ref!r}"}
        return self.load_core(target_path)

    def swap_soul(self, soul_name_or_basis: str | SoulBasis) -> dict[str, Any]:
        """Hot-swap ONLY `01_soul/` while preserving 100% of `02_episodic/` + `03_world_mounts/` (Protocol A)."""
        old_soul_id = self.memory_core.soul.soul_id
        old_sha = self.memory_core.compute_core_sha256()
        old_layers = self.memory_core.layer_hashes()
        new_soul = resolve_soul_preset(soul_name_or_basis)

        # Ensure a pre-swap checkpoint exists so `/rewind` can always restore the prior Soul cleanly!
        if not self._core_checkpoints:
            self.checkpoint_core(tag=f"pre_soul_{old_soul_id}")

        composed = compose_cores(
            soul_from=new_soul,
            history_from=self.memory_core,
            world_from=self.memory_core,
            reflexes_from=self.memory_core,
            new_core_id=self.memory_core.core_id,
        )
        self.memory_core = composed
        ckpt = self.checkpoint_core(tag=f"soul_{new_soul.soul_id}")
        new_layers = self.memory_core.layer_hashes()
        self._record_tm_span(
            track="user",
            kind="soul_hotswap",
            label=f"soul:{old_soul_id}->{new_soul.soul_id}",
            attributes={
                "old_soul_id": old_soul_id,
                "new_soul_id": new_soul.soul_id,
                "history_preserved": new_layers["history"] == old_layers["history"],
                "world_preserved": new_layers["world"] == old_layers["world"],
                "core_sha256": ckpt["core_sha256"][:16],
            },
        )
        return {
            "ok": True,
            "old_soul_id": old_soul_id,
            "new_soul_id": new_soul.soul_id,
            "old_core_sha256": old_sha,
            "new_core_sha256": ckpt["core_sha256"],
            "layer_hashes": new_layers,
            "history_preserved": new_layers["history"] == old_layers["history"],
            "world_preserved": new_layers["world"] == old_layers["world"],
            "reflexes_preserved": new_layers["reflexes"] == old_layers["reflexes"],
            "checkpoint_path": ckpt["bundle_path"],
        }

    def estimate_context_tokens(self, extra_text: str = "") -> int:
        """Estimate active context window occupancy across T0, mounted bricks, L3 ledger, W0, the conversation, and current prompt.

        Loaded files count only where a server holds them: one that takes text gets their names, and their text when the model reads them."""
        t0_toks = self._handle_tokens.get(self._t0_handle or "", estimate_tokens(self._t0_text))
        mounted_toks = sum(
            self._handle_tokens.get(self._handles.get(lid, ""), estimate_tokens(self._file_sources.get(lid, "")))
            for lid in self._mounted
        ) if self.capability().native_kv_bricks else 0
        l3_toks = estimate_tokens(self.memory_core.history.render_ledger(include_superseded=False)) + estimate_tokens(self._l3_concept_map)
        w0_toks = estimate_tokens(self.notes_to_tell())
        extra_toks = estimate_tokens(extra_text) + sum(estimate_tokens(n) for n in self._pending_notices)
        return max(0, int(t0_toks + mounted_toks + l3_toks + w0_toks + extra_toks + self.conversation.tokens))

    def check_context_lifecycle(
        self,
        extra_text: str = "",
        *,
        current_tokens: Optional[int] = None,
        window_tokens: Optional[int] = None,
    ) -> ResetDecision:
        """Run the 75%-fill `ContextLifecycleManager` watchdog (`max_tokens = 262,144` standing default)."""
        cur = self.estimate_context_tokens(extra_text) if current_tokens is None else int(current_tokens)
        win = self.context_window_tokens if window_tokens is None else int(window_tokens)
        return self.context_lifecycle.check_context_fill(
            cur,
            win,
            l3_ledger=self.ledger_to_tell(),
            episode_label=self.memory_core.core_id,
            max_tokens=DEFAULT_THINKING_MAX_TOKENS,
            model=self.bridge.resolve_model_id(self.adapter),
        )

    def perform_context_wrap(
        self,
        *,
        reason: str = "fill_75",
        summary: Optional[str] = None,
        delta_goodies: Optional[str] = None,
        current_tokens: Optional[int] = None,
        window_tokens: Optional[int] = None,
        own: bool = False,
    ) -> dict[str, Any]:
        """Execute deliberate 75%-fill wrap (`L3_chrono_ledger` + `Δ_goodies`) and persist `.kvcore` checkpoint."""
        decision = self.check_context_lifecycle(current_tokens=current_tokens, window_tokens=window_tokens)
        own = own and bool(summary and str(summary).strip())
        eff_summary = (
            str(summary).strip()
            if summary and str(summary).strip()
            else f"Deliberate context wrap ({reason}; fill={decision.fill_ratio:.1%}, mounted={len(self._mounted)})"
        )
        eff_delta = (
            str(delta_goodies).strip()
            if delta_goodies and str(delta_goodies).strip()
            else f"Mounted={[lid for lid in self._mounted if self.tools.may_refresh(lid.partition('::')[0])]}; dirty={self.diffs_to_tell()[-6:]}"
        )
        ev = self.memory_core.history.append_event(
            brick_id=None,
            target="context_lifecycle",
            change_summary=eff_summary,
            why=eff_delta,
            source_tag="wrap_75",
            event_id=f"wrap:{len(self._wrap_deltas) + 1}",
            verification_tier="observed_test",
            metadata={"fill_ratio": round(decision.fill_ratio, 4), "reason": reason, **({"own": True} if own else {})},
        )
        wrap_rec = {
            "ts": round(time.time(), 6),
            "event_id": ev.event_id,
            "reason": reason,
            "fill_ratio": round(decision.fill_ratio, 4),
            "summary": eff_summary,
            "delta_goodies": eff_delta,
            "max_tokens": decision.max_tokens,
        }
        self._wrap_deltas.append(wrap_rec)
        node = self.commit_turn_capsule(eff_summary, keep_facts=[eff_delta] if eff_delta else None, own=own)
        ckpt = self.checkpoint_core(tag=f"wrap_{len(self._wrap_deltas)}")
        self._dirty_diffs.clear()
        self._record_tm_span(
            track="memory",
            kind="context_wrap_75",
            label=f"wrap:{reason}",
            attributes={
                "reason": reason,
                "fill_ratio": round(decision.fill_ratio, 4),
                "event_count": len(self.memory_core.history.events),
                "max_tokens": decision.max_tokens,
                "core_sha256": ckpt["core_sha256"][:16],
            },
        )
        return {
            "ok": True,
            "reason": reason,
            "decision": decision.to_dict(),
            "wrap": wrap_rec,
            "node_id": node.node_id,
            "core_sha256": ckpt["core_sha256"],
            "checkpoint_path": ckpt["bundle_path"],
            "event_count": len(self.memory_core.history.events),
        }

    def consult_oracle(
        self,
        question: str,
        *,
        failing_traceback: str = "",
        budget_tokens: int = DEFAULT_ORACLE_DOSSIER_BUDGET_TOKENS,
        template: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> dict[str, Any]:
        """Escalate a surgical compact dossier (~10k tok cap) to the configured cloud oracle and harvest L3 delta."""
        res = _consult_oracle_helper(
            question,
            oracle_adapter=self.oracle_adapter,
            oracle_fn=self.oracle_fn,
            l3_concept_map=self.concept_map_to_tell() or may_be_told(self, without_forgotten(self, self.memory_core.history).lessons_md),
            l3_events=self.ledger_to_tell(24),
            scars=self._render_scars_text(),
            ast_diffs=[*self.diffs_to_tell(), *self.notices_to_tell()],
            failing_traceback=failing_traceback,
            soul_id=self.memory_core.soul.soul_id,
            soul_principles=self.memory_core.soul.principles,
            budget_tokens=budget_tokens,
            max_tokens=max_tokens,
            template=template,
        )
        if res.get("ok") and res.get("answer"):
            self.memory_core.history.append_event(
                brick_id=None,
                target="consult_oracle",
                change_summary=f"Oracle guidance for: {question[:120]}",
                why=str(res["answer"])[:400],
                source_tag="reflection",
                event_id=f"oracle:{len(self.memory_core.history.events) + 1}",
                verification_tier="oracle",
            )
        return res

    def status_summary(self) -> dict[str, Any]:
        cap = self.capability()
        dec = self.check_context_lifecycle()
        cow = self.cow_tracker.summary()
        telem = self.bridge.telemetry()
        mcp_sav = self.mcp_experts.token_savings_report()
        return {
            "tier": cap.tier.value,
            "adapter": cap.adapter_name,
            "model": self.bridge.resolve_model_id(self.adapter) or cap.adapter_name,
            "has_oracle": self.has_oracle(),
            "offline": self.offline,
            "soul_id": self.memory_core.soul.soul_id,
            "core_sha256": self.memory_core.compute_core_sha256()[:12],
            "context_fill_pct": round(dec.fill_ratio * 100.0, 1),
            "wrap_threshold_pct": round(dec.fill_threshold * 100.0, 1),
            "should_wrap": dec.should_reset,
            "mounted_bricks": len(self._mounted),
            "ram_warm_bricks": len(self._ram_warm),
            "ast_cow_skip_rate": cow["skip_rate"],
            "ast_cow_edits": cow["total_edits"],
            "MeanGen": telem["MeanGen"],
            "MaxGen": telem["MaxGen"],
            "Cutoffs": telem["Cutoffs"],
            "head_id": self.session_tree.head_id,
            "context_files_count": len(self.context_files),
            "skills_count": len(self.skills),
            "prompt_templates_count": len(self.prompt_templates),
            "mcp_servers_count": mcp_sav["server_count"],
            "mcp_tools_count": mcp_sav["tool_count"],
            "mcp_experts_count": mcp_sav["expert_domain_count"],
            "mcp_saved_tokens": mcp_sav["saved_tokens"],
            "last_check_verdict": (
                self.last_check_report.get("verdict") if isinstance(self.last_check_report, dict) else None
            ),
        }

    def format_status_line(self) -> str:
        s = self.status_summary()
        return (
            f"[{s['tier'].upper()}] [soul:{s['soul_id']} @ {s['core_sha256']}] "
            f"[ctx:{s['context_fill_pct']:.1f}%/{s['wrap_threshold_pct']:.0f}%] "
            f"[AST-CoW skip:{s['ast_cow_skip_rate'] * 100:.0f}%] "
            f"[MeanGen:{s['MeanGen']} MaxGen:{s['MaxGen']} Cutoffs:{s['Cutoffs']}]"
        )

    # ------------------------------------------------------------------
    # Query Tail Construction & Streaming Turn Execution
    # ------------------------------------------------------------------

    def build_live_memory_tail(self, user_prompt: str) -> str:
        """Engine Law #10 + Law #3 + Law #15: keep LIVE OS MEMORY TABLE, W0 board, AST notices, and Join-Table strictly in tail."""
        parts = [
            TABLE,
            f"IN FRONT OF YOU: {', '.join(map(shown_name, self._mounted)) or '(none)'}",
            *put_away_line(self.parked(self.room.aside())),
            *self.room.lines_for_model(),
        ]
        w0_md = self.notes_to_tell()
        if w0_md or self.compactor.board.left_out():
            parts.append(w0_md.rstrip())
        elif self._w0_capsules:
            w0_lines = [f"- [{c['capsule_id']}] {c['summary']}" for c in self._w0_capsules if self._may_rest_on(c.get("behind") or ()) and not self.forgotten_notes(of_capsule(c)) and not self.cut_answers.goes(of_capsule(c))]
            parts += ["### W0 MICRO-COMPACT CAPSULES\n" + "\n".join(w0_lines)] * bool(w0_lines)
        if notices := self.notices_to_tell():
            parts.append("### DECLARATIVE FILE NOTICES\n" + "\n".join(n.rstrip() for n in notices))
        if self._last_join_table:
            parts.append(self._last_join_table.rstrip())
        parts.append(f"### USER REQUEST\n{user_prompt}")
        return "\n".join(parts)

    def table_beside_no_files(self) -> list[str]:
        """The table for a message that no stored file stands in front of: the model has seen of a loaded file what `read` has shown."""
        return [
            TABLE,
            f"LOADED (read one to see its text, unless it stands further below): {', '.join(map(shown_name, self._mounted)) or '(none)'}",
            *put_away_line(self.parked()),
        ]

    def build_two_plane_prompt(self, user_prompt: str) -> TwoPlanePrompt:
        """Compile a prefix-cache-safe Two-Plane prompt (immutable `t0` Soul+L3 Concept Map, append-only L3, volatile tail)."""
        self.ensure_t0_anchor()
        cap = self.capability()
        use_anthropic = (
            cap.supports_prefix_cache_control
            and str(getattr(self.adapter, "provider", "") or "").lower() in ("anthropic", "claude")
        )
        mem_lines = self.table_beside_no_files()
        if self._last_join_table:
            mem_lines.append(self._last_join_table.rstrip())
        ctx_section = render_context_files_section(self.context_files)
        skill_section = self._skill_index()
        # Avoid duplicating if already baked into self._t0_text
        eff_ctx = ctx_section if (ctx_section and ctx_section not in self._t0_text) else ""
        eff_skills = skill_section if (skill_section and skill_section not in self._t0_text) else ""
        has_active_l3 = bool(self.memory_core.history.active_events() or self.memory_core.history.lessons_md.strip())
        return TwoPlanePromptBuilder.build(
            system_prompt=self.system_prompt,
            user_prompt=user_prompt,
            soul_id=self.memory_core.soul.soul_id,
            soul_principles=self.memory_core.soul.principles,
            frozen_l3_concept_map=self.concept_map_to_tell(),
            t0_repo_map=self._t0_text,
            context_files_text=eff_ctx,
            skills_index_text=eff_skills,
            l3_events_text=(
                self.ledger_to_tell()
                if has_active_l3
                else ""
            ),
            scars_text=self._render_scars_text(),
            memory_table="\n".join(mem_lines),
            w0_markdown=self.notes_to_tell(),
            ast_notices=self.notices_to_tell(),
            dirty_diffs=self.diffs_to_tell() if not cap.native_kv_bricks else (),
            anthropic_cache_control=use_anthropic,
            tail_only=cap.native_kv_bricks,
        )

    def _say_what_stays_hidden(self) -> None:
        """One line, once, for each hidden file that has another name now. For the person: no model hears these names."""
        for line in self.rules.followed_notices():
            names = line["body"]["paths"]
            if "button" in line:  # the others are about files that nobody finds
                one = len(names) == 1 and (self.workspace_root / names[0]).is_file()
                self.room.tell(
                    f"{line['text'].removesuffix(goes_by_name(names))}" + (f"/mount {shown_name(names[0])} loads it in this chat. " if one else "")
                    + f"KVDeck Studio, Guardrails: {goes_by_name(names)}"
                )
                self.rules.seen_followed(names)

    def _card_lines(self) -> Iterator[dict[str, Any]]:
        self._say_what_stays_hidden()
        for text in self.room.told():
            yield {"type": "card_full", "text": text}

    def _due_as_text(self) -> dict[str, str]:
        """Loaded files that were compiled behind an old line and go along as text, name -> text (see `after_edit`). There is no note
        here, so with "note" they go as they are stored when their text would take too long."""
        how = self._workspace_config.get(after_edit.SETTING)
        on = how != "off"
        if hasattr(self.adapter, "measures"):
            self.adapter.measures = on or self._workspace_config.get(asked_file.SETTING) == "on"
        if not on:
            return {}
        speed = getattr(self.adapter, "reading_speed", float)()
        due, changed = self.repairs.due()
        if not due:
            return {}
        handles = tuple(self._active_engine_ids())
        made_of = lambda ids: (tuple(sorted((i, due[i]) for i in ids)), handles)  # noqa: E731
        tokens = lambda ids: sum(estimate_tokens(due[i]) for i in ids)  # noqa: E731
        seconds = lambda ids: tokens(ids) / speed if speed else math.inf  # noqa: E731
        go = after_edit.which(
            how, list(due), lambda ids: self.asker.takes(seconds(ids), made_of(ids) == self.asker.last), lambda: self.repairs.holding_lost_lines(due),
        )
        if go:
            self.asker.pays(seconds(go), made_of(go))
        self.asker.some = some = 0 < len(go) < len(due)
        info = {
            "how": "some" if some else "text" if go else "stored", "files": len(due), "changed": changed, "tokens": tokens(go or due),
            "seconds": seconds(due), **({"as_text": len(go)} if some else {}),
        }
        if self.asker.tell(info):
            self.room.tell(after_edit.words(info))
        return {i: due[i] for i in go}

    def _asked_along(self, as_text: Mapping[str, str], joined: Sequence[str]) -> str:
        """The text of the loaded files that the question points at, once more, for the place right before it (see `asked_file`)."""
        along = self.asker.along
        if along is None:
            return ""
        if self._workspace_config.get(asked_file.SETTING) != "on":
            along.now = frozenset()
            return along.section(())
        question = self.conversation.question  # with the text of the files that are attached to it: that is not needed twice
        files = [
            asked_file.File(lid, name, made.body) for lid in self._mounted
            if lid not in as_text and (made := self._compiled.get(self._handles.get(lid, ""))) and self.may_tell_of(name := lid.partition("::")[0])
            and not ((text := made.content.strip()) and text in question)
        ]
        beside = sum(map(estimate_tokens, as_text.values()))
        along.choose(
            files, tuple(joined), getattr(self.adapter, "reading_speed", float)(), after_edit.MOST_SECONDS - self.asker.spent,
            lambda: full_card.room_for_text(self.adapter.metrics() if hasattr(self.adapter, "metrics") else {}) - beside,
            known=self._known_by,
        )
        return along.section(files)

    def _known_by(self, rule: Callable[[Collection[str], Collection[str]], Iterable[str]]) -> list[str]:
        """The files of the project that a rule of `asked_file` finds, loaded or not, as far as the model may hear of them."""
        there = walk_names(str(self.workspace_root), _BASH_SCAN_SKIP_DIRS, PICTURE_LIMIT)[0]
        return [f for f in rule({lid.partition("::")[0] for lid in self._mounted}, there) if self.may_tell_of(f)]

    def _ask(self, user_prompt: str, max_tokens: int, tools: Optional[list[dict[str, Any]]]) -> Iterator[dict[str, Any]]:
        """Put the request together from what is loaded now, send it and wait for its first event, or for the server's no."""
        cap = self.capability()
        two_plane = self.build_two_plane_prompt(user_prompt)
        self._last_two_plane_prompt = two_plane

        if cap.native_kv_bricks:
            as_text = self._due_as_text()
            line = [after_edit.SOME_LINE + "\n\n"] if self.asker.some else []
            said = "".join(["### LOADED FILES AS PLAIN TEXT\n", *line, *as_text.values(), "\n"] if as_text else []) + self.conversation.in_front()
            tail_text = said + self.build_live_memory_tail(user_prompt)
            msgs: list[dict[str, Any]] = [{"role": "user", "content": tail_text}]
            # for the next question of this conversation, which adds to what was said, for another first one, and for the next round
            question = tail_text.rfind("\n### USER REQUEST\n") + 1  # `AgentLoop` has put its tools before it
            left_out = {self._handles[lid] for lid in as_text}
            brick_ids: Optional[list[str]] = [h for h in self._active_engine_ids() if h not in left_out]
            if again := self._asked_along(as_text, brick_ids):
                at = tail_text.rfind(f"### USER REQUEST\n{self.conversation.question}")
                question = at if at >= 0 else question
                tail_text = f"{tail_text[:question]}{again}{tail_text[question:]}"
                msgs = [{"role": "user", "content": tail_text}]
            kept_at = kept_start.usable(tail_text, [len(said), question, kept_start.last_line(tail_text)])
            self._tell_neighbours()
            eff_compose = self.compose_mode_for(brick_ids)
            eff_tail_only = True
        else:
            msgs = self.conversation.among(two_plane.messages, marked=two_plane.provider_format == "anthropic")
            brick_ids = None
            kept_at = []
            eff_compose = "none"
            eff_tail_only = False
        self._last_compose_mode = eff_compose

        if hidden := self.conversation.hidden_by_now():
            raise HiddenMeanwhile(hidden)
        stream = self.bridge.stream_completion(
            messages=msgs,
            brick_ids=brick_ids,
            compose_mode=eff_compose,
            tail_only=eff_tail_only,
            max_tokens=max_tokens,
            is_classifier=False,
            lane="main",
            tools=tools,
            kept_at=kept_at,
        )
        try:
            begun = full_card.until_it_speaks(stream)
        except ServerBusyError:
            if self.asker.along is None or not self.asker.along.refused():
                raise
            begun = None
        if begun is None:  # without the text beside the question, before any file leaves the card for it
            return self._ask(user_prompt, max_tokens, tools)
        if self.asker.along is not None:
            self.asker.along.went()
        self.room.joined = frozenset(h for lid in self._mounted if (h := self._handles.get(lid)))

        def whole() -> Iterator[dict[str, Any]]:
            with closing(stream):
                if begun:
                    yield from begun
                    yield from stream

        return whole()

    def _ask_with_all(self, *question: Any) -> Iterator[dict[str, Any]]:
        """`_ask`, and once more if the server has said no because it did not have all that is loaded."""
        if self._names_of_before and hasattr(self.adapter, "brick_rows"):  # after a change: read them now, and not after a refusal
            self._load_what_the_server_lost()
            self._names_of_before = False
        try:
            return self._ask(*question)
        except urllib.error.HTTPError as exc:
            if exc.code not in (400, 409) or not self._load_what_the_server_lost():  # it does not know a brick; it is parked
                raise
        return self._ask(*question)

    def run_turn(
        self,
        user_prompt: str,
        *,
        max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
        record_session_node: bool = True,
        tools: Optional[list[dict[str, Any]]] = None,
    ) -> Iterator[dict[str, Any]]:
        """Execute one turn across `TEXT_API` / `HYBRID` / `KV_NATIVE` via `BackendBridge` and optionally persist a SessionTree node."""
        events = self._run_turn(user_prompt, max_tokens=max_tokens, record_session_node=record_session_node, tools=tools)
        yield from self.conversation.watched(events) if record_session_node else events

    def _run_turn(
        self, user_prompt: str, *, max_tokens: int, record_session_node: bool, tools: Optional[list[dict[str, Any]]]
    ) -> Iterator[dict[str, Any]]:
        if self.is_aborted():
            yield {"type": "aborted", "round": 1, "stage": "before_model"}
            return
        self.room.answer = max_tokens
        if record_session_node:  # else the agent loop has said what the person asks
            self.room.new_question(user_prompt)
            self.conversation.asks(user_prompt)
            self.conversation.new_question(user_prompt, max_tokens)
        self.ensure_t0_anchor()
        self.follow_cuts()
        self.disk.look()
        elsewhere(self)
        self.room.before_question()
        self.extensions.emit("on_before_turn", {"prompt": user_prompt, "manifest": self.kv_manifest()})
        yield from self._card_lines()
        try:
            stream = self.room.fit(lambda: self._ask_with_all(user_prompt, max_tokens, tools))
        except ServerBusyError:
            yield from self._card_lines()
            raise
        except HiddenMeanwhile as exc:
            if not record_session_node:  # the agent loop ends the answer
                raise
            yield {"type": "content", "delta": str(exc)}
            return
        self.room.say_without()
        yield from self._card_lines()
        eff_compose = self._last_compose_mode

        if self._pending_notices:
            self._last_delivered_notices = list(self._pending_notices)
            self._pending_notices.clear()
        if self.capability().native_kv_bricks:  # else only names of files are sent
            self.disk.was_shown()
            self.saved.on_save.asked(set(self._active_engine_ids()))

        content_parts: list[str] = []
        done_ev: dict[str, Any] = {}
        broke: Optional[BrokeOff] = None
        try:
            for ev in stream:
                if self.is_aborted():
                    yield {"type": "aborted", "round": 1, "stage": "during_model"}
                    return
                if ev.get("type") == "content":
                    content_parts.append(str(ev.get("delta") or ""))
                elif ev.get("type") == "loop_telemetry" and ev.get("triggered"):
                    self.extensions.emit("on_loop_detected", dict(ev))
                elif ev.get("type") == "told":  # the answer stood still on a full card
                    yield from self._card_lines()
                    continue
                elif ev.get("type") == "done":
                    ev = done_ev = {**ev, "compose_mode": eff_compose, **(self.asker.along.receipt() if self.asker.along else {})}
                yield ev
        except BrokeOff as exc:
            broke = exc
        finally:
            close_fn = getattr(stream, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

        if self.is_aborted():
            yield {"type": "aborted", "round": 1, "stage": "after_model"}
            return

        raw_assistant = "".join(content_parts)
        if not record_session_node:
            if broke:
                raise broke
            return

        if broke:  # what was written stays, with the reason, and nothing in it counts
            cleaned_assistant, commit_diff = f"{raw_assistant}\n\n{broke}".lstrip(), None
        else:
            cleaned_assistant, commit_diff = self.compactor.ingest_assistant_output(raw_assistant)
        if commit_diff is not None:
            self.extensions.emit("on_turn_commit", {"diff": commit_diff, "source": "kv_commit_block"})
            yield {"type": "w0_commit", "diff": commit_diff}

        node = self.conversation.keep(
            user_text=user_prompt,
            assistant_text=cleaned_assistant,
            turn_summary=user_prompt[:64],
            kv_manifest=self.kv_manifest(),
        )
        self._record_tm_turn_frame(
            node_id=node.node_id,
            kind="kvdeck_turn",
            done_ev=done_ev,
            rounds=1,
            tool_count=0,
            outcome_ok=broke is None,
        )
        self.extensions.emit("on_after_turn", {"node_id": node.node_id, "done": done_ev})
        yield {"type": "session_node", "node_id": node.node_id, "kv_manifest": node.kv_manifest}
        if broke:
            raise broke

    def run_agent_loop(
        self,
        user_prompt: str,
        *,
        max_rounds: Optional[int] = None,
        max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
    ) -> Iterator[dict[str, Any]]:
        """Delegate a multi-round tool-calling turn to `AgentLoop`."""
        return self.agent_loop.run(user_prompt, max_rounds=max_rounds, max_tokens=max_tokens)

    # ------------------------------------------------------------------
    # Pi-Style Slash Command Router
    # ------------------------------------------------------------------

    def _join_command(self, mode: str) -> dict[str, Any]:
        """`/bus join [mode]`: show or set how loaded files are joined in this workspace, here and in Studio."""
        said = ""
        if mode:
            try:
                self._workspace_config.update({"compose_mode": mode})
            except OSError as exc:
                return {"ok": False, "error": f"The setting could not be saved: {exc}"}
            said = self._workspace_config.compose_notice
        now = self.compose_mode_for(self._active_engine_ids())
        lines = [said, f"Loaded files are joined with: {self.compose_setting()} (now {now})", f"Choices: {AUTO_COMPOSE_MODE}, {', '.join(COMPOSE_MODES)}"]
        return {"ok": True, "compose_setting": self.compose_setting(), "compose_mode": now, "output": "\n".join(filter(None, lines))}

    def handle_slash_command(self, line: str) -> dict[str, Any]:
        """Dispatch built-in Pi-style slash commands or dynamically loaded extension commands."""
        meant = (FileNotLoaded, OSError, WorkspaceSecurityError, ServerBusyError, NotThere, CoreIntegrityError)
        try:
            res = self._slash_command(line)
        except (*meant, RuntimeError) as exc:  # a chat does not end with a wrong word, nor because its server is not there
            url = str(getattr(self.adapter, "base_url", "") or "")
            said = backend_error_message(url, exc) if isinstance(exc, (OSError, RuntimeError)) else None
            if said is None and not isinstance(exc, meant):
                raise
            res = {"ok": False, "error": said or str(exc)}
        if lines := self.room.told():
            key = "output" if res.get("output") or not res.get("error") else "error"
            res[key] = "\n".join([str(res.get(key) or ""), *lines]).lstrip("\n")
        return res

    def _slash_command(self, line: str) -> dict[str, Any]:
        raw = line.strip()
        if not raw.startswith("/"):
            return {"ok": False, "error": "Not a slash command"}
        elsewhere(self, asks=False)
        parts = raw[1:].split(None, 1)
        cmd = parts[0].lower() if parts else "help"
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd == "model":
            if arg in ("", "look"):
                cap = self.capability()
                output = self._models_in_words(others=arg == "look")
                return {
                    "ok": True,
                    "model": self.bridge.resolve_model_id(self.adapter) or cap.adapter_name,
                    "adapter": cap.adapter_name,
                    "tier": cap.tier.value,
                    "models": [dict(r) for r in self._models_shown],
                    **self.questions_go_to(),
                    "output": output,
                }
            if arg.split()[0].lower() == "unload":
                return {"ok": False, "error": f"/model unload ends a model that KVDeck has loaded; name it by its number or name. {ONLY_A_PERSON.replace('load it', 'do that', 1)} Nothing was changed."}
            try:
                toks = shlex.split(arg)
            except ValueError:
                toks = arg.split()
            spec = ""
            base_url: Optional[str] = None
            idx = 0
            while idx < len(toks):
                if toks[idx] == "--base-url" and idx + 1 < len(toks):
                    base_url = toks[idx + 1]
                    idx += 2
                elif not spec:
                    spec = toks[idx]
                    idx += 1
                else:
                    idx += 1
            try:
                res = self.choose_model(spec, base_url=base_url)
            except ValueError as exc:
                return {"ok": False, "error": f"{exc}{self._other_service(spec) if not base_url else ''}"}
            from .cli import _window_of  # here, because that module imports this one

            self.context_window_tokens = max(4096, _window_of(body_of(self.adapter)))  # how much of the conversation goes along
            return {
                **res,
                "output": (
                    f"{res['new_model']} answers from now on.{self._files_in_words()}"
                    f"{self._where_in_words(' now')}{self._other_service(spec) if not base_url else ''}"
                    f"{res['preset_said'] and ' ' + res['preset_said']}"
                ),
            }
        if cmd == "soul":
            if not arg:
                presets = [p["soul_id"] for p in list_soul_presets()]
                return {
                    "ok": True,
                    "soul_id": self.memory_core.soul.soul_id,
                    "presets": presets,
                    "output": f"Active soul: {self.memory_core.soul.soul_id} (presets: {', '.join(presets)})",
                }
            try:
                res = self.swap_soul(arg)
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}
            return {
                **res,
                "output": (
                    f"Hot-swapped soul {res['old_soul_id']} -> {res['new_soul_id']} "
                    f"(02_episodic preserved={res['history_preserved']}, "
                    f"03_world_mounts preserved={res['world_preserved']}, sha={res['new_core_sha256'][:12]})"
                ),
            }
        if cmd == "wrap":
            res = self.perform_context_wrap(reason="manual_wrap", summary=arg or None, own=not self.program_speaks)
            return {
                **res,
                "output": f"Wrapped context -> node={res['node_id']} core_sha={res['core_sha256'][:12]} events={res['event_count']}",
            }
        if cmd == "rewind":
            res = self.rewind_core(arg or "prev")
            if not res.get("ok"):
                return res
            return {
                **res,
                "output": f"Rewound .kvcore -> {res['core_id']} (soul={res['soul_id']}, sha={res['core_sha256'][:12]})",
            }
        if cmd == "ask":
            if not arg:
                return {"ok": False, "error": "Usage: /ask <question>"}
            res = self.consult_oracle(arg)
            if not res.get("ok"):  # what was written before it broke off stays
                return {**res, "error": "\n\n".join(filter(None, (res.get("answer"), res.get("error"))))}
            return {**res, "output": str(res.get("answer") or "")}
        if cmd == "settings":
            try:
                return {"ok": True, "output": by_command(self.rules.switches, arg)}
            except (ValueError, OSError) as exc:
                return {"ok": False, "error": str(exc)}
        if cmd == "status":
            s = self.status_summary()
            return {"ok": True, "status": s, "output": self.format_status_line()}
        if cmd == "help":
            help_txt = (
                "Core commands: /model [NUMBER or [SERVICE/]NAME] [--base-url ADDRESS] | /soul [name] | /core | /wrap [summary] | /check [path] | "
                "/canary | /mcp [list|experts|discover <q>|reload|savings] | /tree [id] | /rewind [ref] | "
                "/ask <question> | /status | /settings [NAME on|off] | /think | /reload | /help | /quit\n"
                "KV / Session commands: /mount /ast-mount /yoink /forget /notes [FILE] /reload-brick /back /bus [join <mode>] "
                "/new /talks [move] /fork /switch /bookmark /diff-branch /gc /compact /compact-auto /watch\n"
                f"{HOW_NAMES_ARE_READ}. {OTHER_SERVICES}"
            )
            return {"ok": True, "output": help_txt}
        if cmd == "mcp":
            try:
                toks = shlex.split(arg) if arg else []
            except ValueError:
                toks = arg.split()
            sub = toks[0].lower() if toks else "list"
            if sub in ("list", "status", ""):
                return {
                    "ok": True,
                    "servers": self.mcp_experts.list_servers(),
                    "experts": self.mcp_experts.list_experts(),
                    "token_savings": self.mcp_experts.token_savings_report(),
                    "output": self.mcp_experts.format_summary_text(),
                }
            if sub == "experts":
                experts = self.mcp_experts.list_experts()
                sav = self.mcp_experts.token_savings_report()
                lines = [
                    f"MCP Domain Tool Experts ({len(experts)} domains, {sav['tool_count']} tools, "
                    f"saved {sav['saved_tokens']}t / {sav['saved_pct']:.1f}% vs flat T0):"
                ]
                for e in experts:
                    lines.append(
                        f"  [{e['domain']}] {e['tool_count']} tool(s) (~{e['flat_schema_tokens']}t flat): {e['sample_summary']}"
                    )
                if not experts:
                    lines.append("  (none registered)")
                return {"ok": True, "experts": experts, "token_savings": sav, "output": "\n".join(lines)}
            if sub == "reload":
                connect_live = "--connect" in toks[1:]
                res = self.mcp_experts.reload(connect_live=connect_live)
                sav = res["token_savings"]
                return {
                    **res,
                    "output": (
                        f"Reloaded MCP registry: {res['server_count']} server(s), {res['tool_count']} tool(s), "
                        f"{sav['expert_domain_count']} expert(s), saved {sav['saved_tokens']}t ({sav['saved_pct']:.1f}%)"
                    ),
                }
            if sub == "savings":
                sav = self.mcp_experts.token_savings_report()
                return {
                    "ok": True,
                    "token_savings": sav,
                    "output": (
                        f"MCP T0 Token Savings: flat={sav['flat_t0_tokens']}t vs progressive_tier0="
                        f"{sav['progressive_tier0_tokens']}t -> saved {sav['saved_tokens']}t "
                        f"({sav['saved_pct']:.1f}%, t0_prefix_growth={sav['t0_prefix_growth_bytes']}B)"
                    ),
                }
            if sub == "discover":
                dom_arg: Optional[str] = None
                top_k_arg = 4
                q_parts: list[str] = []
                i = 1
                while i < len(toks):
                    if toks[i] == "--domain" and i + 1 < len(toks):
                        dom_arg = toks[i + 1]
                        i += 2
                    elif toks[i] == "--top-k" and i + 1 < len(toks):
                        try:
                            top_k_arg = int(toks[i + 1])
                        except ValueError:
                            top_k_arg = 4
                        i += 2
                    else:
                        q_parts.append(toks[i])
                        i += 1
                query_str = " ".join(q_parts).strip()
                if not query_str:
                    return {"ok": False, "error": "Usage: /mcp discover <query> [--domain <d>] [--top-k N]"}
                disc = self.mcp_experts.discover(query_str, domain=dom_arg, top_k=top_k_arg)
                return {**disc, "output": disc["t2_card_block"]}
            return {
                "ok": False,
                "error": f"Unknown /mcp subcommand {sub!r}; expected list|experts|discover|reload|savings",
            }
        if cmd == "check":
            from .red_teamer import NO_MODEL, run_blind_red_team_check, what_fits

            target = arg.strip()
            sidecar = None if self.offline else self.sidecar_url
            not_read: list[str] = []
            artifact_text = ""
            artifact_label = target or "workspace"
            if target:
                try:
                    rel_str, full = self.tools.resolve_safe_path(target, person=True)
                    if full.is_file():
                        artifact_text, not_read = what_fits({rel_str: self.tools.text_of(rel_str, full)}, sidecar)
                        artifact_label = shown_name(rel_str)
                    else:
                        return {"ok": False, "error": f"File not found: {shown_name(rel_str)}"}
                except Exception as exc:
                    return {"ok": False, "error": str(exc)}
            else:
                # Inspect mounted files or fallback static check on workspace manifest
                if self._mounted:
                    artifact_text, not_read = what_fits({lid: self._file_sources.get(lid, "") for lid in self._mounted}, sidecar)
                    artifact_label = f"mounted({len(self._mounted)} files)"
                else:
                    artifact_text = self._t0_text or f"workspace={self.workspace_root.name}"
                    artifact_label = "workspace_snapshot"
            rep = run_blind_red_team_check(
                spec=f"Audit {artifact_label} against KVDeck standing orders and correctness invariants.",
                diff_or_config=artifact_text,
                sidecar_url=sidecar,
                artifact_label=artifact_label,
            ).partly(not_read)
            rep_dict = rep.to_dict()
            self.last_check_report = rep_dict
            findings_preview = "; ".join(
                f"[{f.severity}] {f.line_or_key}: {f.issue}" for f in (rep.findings if len(rep.findings) < 4 else [*rep.findings[:2], rep.findings[-1]])
            )
            out_msg = f"/check {artifact_label}: {rep.verdict} ({len(rep.findings)} finding(s))"
            if findings_preview:
                out_msg += f" — {findings_preview}"
            if rep.source == "local_static_fallback":
                out_msg += f". {NO_MODEL}"
            return {"ok": True, "report": rep_dict, "verdict": rep.verdict, "output": out_msg}
        if cmd == "canary":
            from .boot_canary import run_boot_canary

            b_url = str(getattr(self.adapter, "base_url", "") or "").strip() or "http://127.0.0.1:8010"
            rep = run_boot_canary(
                b_url,
                sidecar_url=None if self.offline else self.sidecar_url,
                tool_schemas=self.agent_loop.openai_tool_schemas(),
                require_reachable=False if (self.offline or not getattr(self.adapter, "base_url", None)) else True,
            )
            return {"ok": rep.ok, "report": rep.to_dict(), "output": rep.format_cli()}
        if cmd == "core":
            toks = arg.split(None, 1)
            sub = toks[0].lower() if toks else "status"
            rest = toks[1].strip() if len(toks) > 1 else ""
            if sub == "save":
                res = self.checkpoint_core(tag=rest or None)
                return {**res, "output": f"Saved .kvcore checkpoint sha={res['core_sha256'][:12]} -> {res['bundle_path']}"}
            if sub == "load":
                if not rest:
                    return {"ok": False, "error": "Usage: /core load <path.kvcore>"}
                res = self.load_core(rest)
                return {**res, "output": f"Loaded .kvcore {res['core_id']} (soul={res['soul_id']}, sha={res['core_sha256'][:12]})"}
            return {
                "ok": True,
                "core_id": self.memory_core.core_id,
                "soul_id": self.memory_core.soul.soul_id,
                "core_sha256": self.memory_core.compute_core_sha256(),
                "output": f".kvcore {self.memory_core.core_id} soul={self.memory_core.soul.soul_id} sha={self.memory_core.compute_core_sha256()[:12]}",
            }
        if cmd == "tree":
            if arg:
                toks = arg.split()
                if toks[0].lower() == "fork":
                    src = toks[1] if len(toks) > 1 else None
                    lbl = " ".join(toks[2:]) if len(toks) > 2 else ""
                    node = self.fork_session(src, label=lbl)
                    return {
                        "ok": True,
                        "node_id": node.node_id,
                        "output": "\n".join([f"Forked -> {node.node_id} ({node.label})", *self.last_not_loaded, self.session_tree.render_tree()]),
                    }
                res = self.switch_session(toks[0])
                if not res.get("ok"):
                    return {**res, "output": f"Switch vetoed: {res.get('reasons')}"}
                return {
                    **res,
                    "output": "\n".join([
                        f"Switched to {res['node_id']} (VRAM={res['mounted_bricks']}, RAM={res['ram_warm_bricks']})",
                        *res["not_loaded"],
                        self.session_tree.render_tree(),
                    ]),
                }
            return {"ok": True, "output": self.session_tree.render_tree()}
        if cmd == "bus" and arg.split()[:1] == ["join"]:
            return self._join_command(" ".join(arg.split()[1:]))
        if cmd == "bus":
            return {"ok": True, "manifest": self.kv_manifest(), "output": self._what_is_loaded()}
        if cmd == "new":
            self.conversation.begin_anew()
            return {"ok": True, "output": "New conversation. The files stay loaded. /tree shows the earlier one."}
        if cmd == "talks":
            return {"ok": True, "output": (self.talk_place.move if arg == "move" else self.talk_place.listed)(self.session_tree.path)}
        if cmd == "fork":
            toks = arg.split(None, 1)
            src = None
            if toks:
                try:
                    src = self.session_tree.resolve_ref(toks[0])
                except KeyError:
                    src = None
            lbl = toks[1] if (src and len(toks) > 1) else (arg if not src else "")
            node = self.fork_session(src, label=lbl)
            return {"ok": True, "node_id": node.node_id, "output": "\n".join([f"Forked -> {node.node_id} ({node.label})", *self.last_not_loaded])}
        if cmd == "switch":
            res = self.switch_session(arg)
            if not res.get("ok"):
                return {**res, "output": f"Switch vetoed: {res.get('reasons')}"}
            return {
                **res,
                "output": "\n".join([
                    f"Switched to {res['node_id']} (VRAM={res['mounted_bricks']}, RAM={res['ram_warm_bricks']})",
                    *res["not_loaded"],
                ]),
            }
        if cmd == "bookmark":
            if not arg:
                return {"ok": False, "error": "Usage: /bookmark <name>"}
            node = self.bookmark_session(arg)
            return {"ok": True, "node_id": node.node_id, "name": arg, "output": f"Bookmarked {arg} -> {node.node_id}"}
        if cmd == "diff-branch":
            toks = arg.split()
            if len(toks) != 2:
                return {"ok": False, "error": "Usage: /diff-branch <a_id> <b_id>"}
            return self.diff_branches(toks[0], toks[1])
        if cmd == "gc":
            res = self.garbage_collect()
            return {
                **res,
                "output": f"GC evicted {res['evicted_count']} unreferenced handle(s); remaining={res['remaining_handles']}",
            }
        if cmd == "mount":
            try:
                res = self.tools.read(arg, mount_to_kv=True, person=True)
            except ValueError as exc:  # no text, as a picture
                return {"ok": False, "error": str(exc)}
            stored, n = self.capability().native_kv_bricks, res["total_lines"]
            how = "It is stored on the model server." if stored else "This server cannot store files, so the model reads it when it needs it."
            return {**res, "output": f"Loaded {shown_name(res['path'])} ({n} line{'' if n == 1 else 's'}). {how}"}
        if cmd == "ast-mount":
            if not arg:
                return {"ok": False, "error": "Usage: /ast-mount <query> [--budget N]"}
            budget = self.compactor.vram_token_budget or 16384
            try:
                toks = shlex.split(arg)
            except ValueError:
                toks = arg.split()
            q_parts: list[str] = []
            idx = 0
            while idx < len(toks):
                if toks[idx] == "--budget" and idx + 1 < len(toks):
                    if not toks[idx + 1].isdecimal():
                        return {"ok": False, "error": "Usage: /ast-mount <query> [--budget N]"}
                    budget = int(toks[idx + 1])
                    idx += 2
                else:
                    q_parts.append(toks[idx])
                    idx += 1
            query = " ".join(q_parts).strip()
            res = self.ast_linker.sync_working_set(query, budget_tokens=budget)
            return {
                **res,
                "output": (
                    f"AST-mounted {len(res['mounted'])} brick(s) ({res['total_tokens']}t/{res['budget_tokens']}t): "
                    f"{res['mounted']} | reloaded={res['reloaded_from_ram']} yoinked={res['yoinked_to_ram']}"
                    + "".join(f"\nOnly parts of {shown_name(s['rel_path'])} are loaded. /mount {shown_name(s['rel_path'])} loads all of it" for s in res["surgical_slices"])
                    + "".join(f"\nNot loaded, over the budget: {shown_name(f['path'])} ({f['est_tokens']}t)" for f in res["left_out"])
                    + "".join(f"\n{line}" for line in res["not_loaded"])
                ),
            }
        if cmd == "yoink":
            res = self.yoink_brick(arg, keep_in_ram=True)
            return {**res, "output": f"Put {shown_name(arg)} away. /reload-brick {shown_name(arg)} brings it back"}
        if cmd == "forget":
            return forget(self, arg)
        if cmd == "notes":
            return {"ok": True, "output": notes_shown(self, arg)}
        if cmd == "reload-brick":
            self.disk.take_the_disk(arg)
            res = self.reload_brick(arg)
            if res.get("changed_on_disk"):
                return {**res, "output": f"Loaded {arg} as it is on disk now"}
            if res.get("recompiled"):
                return {**res, "output": f"Loaded {shown_name(arg)} again, behind the files that are loaded now"}
            return {**res, "output": f"{shown_name(arg)} is back"}
        if cmd == "back":
            return self.room.bring_back(arg.strip())
        if cmd == "reload":
            res = self.extensions.reload()
            w_res = self.watcher.reload_custom_rules()
            d_res = self.reload_discovery()
            return {
                "ok": True,
                **res,
                "rules": w_res,
                "discovery": d_res,
                "output": (
                    f"Reloaded {len(res['loaded'])} extension(s); tools={res['tools']}; "
                    f"cmds={res['commands']}; rules={w_res['total_rules']}; "
                    f"skills={len(d_res['skills'])}; templates={len(d_res['prompt_templates'])}"
                ),
            }
        if cmd == "compact":
            node = self.commit_turn_capsule(arg or "Manual turn compaction", own=bool(arg) and not self.program_speaks)
            return {"ok": True, "node_id": node.node_id, "output": f"Committed W0 capsule {node.label}: {node.turn_summary}"}
        if cmd == "compact-auto":
            budget = int(arg) if arg.isdigit() else self.compactor.vram_token_budget
            if budget is None:
                return {"ok": False, "error": "No VRAM budget configured; pass /compact-auto <tokens> or --vram-budget"}
            res = self.maybe_auto_compact(vram_token_budget=budget)
            return {
                **res,
                "output": (
                    f"Auto-compact ({res['before_tokens']}t -> {res['after_tokens']}t, budget={budget}t): "
                    f"offloaded={res['offloaded']}"
                ),
            }
        if cmd == "watch":
            toks = arg.split(None, 1)
            sub = toks[0].lower() if toks else "status"
            rest = toks[1].strip() if len(toks) > 1 else ""
            if sub in ("off", "advisory", "enforce"):
                new_mode = self.watcher.set_mode(sub)
                return {"ok": True, "mode": new_mode, "output": f"ConstitutionalWatcher mode -> {new_mode}"}
            if sub == "rules":
                rules = self.watcher.list_rules()
                lines = [f"- {r['rule_id']} ({r['source']}, compiled={r['compiled']}): {r['title']}" for r in rules]
                return {"ok": True, "rules": rules, "output": "\n".join(lines)}
            if sub == "audit":
                self.ensure_t0_anchor()
                rep = self.watcher.audit_action(
                    "bash",
                    {"command": rest},
                    t0_handle=self._t0_handle,
                    t0_text=self._t0_text,
                    workspace_handles=self._active_workspace_handles(),
                    workspace_tokens=self._active_workspace_tokens(),
                    t0_tokens=estimate_tokens(self._t0_text),
                    system_prompt=self.system_prompt,
                    compose_mode=self.compose_mode,
                    force_run=True,
                )
                self.last_watch_report = rep
                return {
                    "ok": True,
                    "report": rep.to_dict(),
                    "output": f"Watch audit passed={rep.passed} violations={len(rep.violations)} lanes={rep.lanes} reused={rep.reused_tokens}t",
                }
            rules = self.watcher.list_rules()
            return {
                "ok": True,
                "mode": self.watcher.mode,
                "rules": rules,
                "telemetry": self.bridge.telemetry(),
                "output": f"ConstitutionalWatcher mode={self.watcher.mode}, rules={len(rules)}, lanes={self.bridge.max_parallel_lanes(self.watcher.adapter)}",
            }
        if cmd in self.extensions.commands:
            out = self.extensions.commands[cmd].handler(arg)
            return {"ok": True, "command": cmd, "result": out, "output": str(out)}
        if cmd.startswith("skill:"):
            skill_key = cmd[len("skill:") :].strip().lower()
            matched_skill = next((s for s in self.skills if s.name.lower() == skill_key), None)
            if matched_skill is None:
                return {"ok": False, "error": f"Unknown skill: {skill_key!r}"}
            if why := self.rules.person_forbids(matched_skill.path):
                return {"ok": False, "error": f"{matched_skill.rel_path} is not loaded: {why}"}
            body = load_skill_body(matched_skill, cut_text=self.tools.cut_text)
            expanded = f"{body}\n\n{arg}".strip() if arg else body
            return {
                "ok": True,
                "skill": matched_skill.name,
                "path": str(matched_skill.path),
                "expanded_prompt": expanded,
                "output": expanded,
            }
        if cmd in self.prompt_templates:
            tmpl = self.prompt_templates[cmd]
            if why := self.rules.person_forbids(tmpl.path):
                return {"ok": False, "error": f"/{cmd} is not loaded: {why}"}
            expanded = expand_prompt_template(tmpl, arg)
            return {
                "ok": True,
                "template": tmpl.name,
                "path": str(tmpl.path),
                "expanded_prompt": expanded,
                "output": expanded,
            }
        if cmd in ("diff", "undo", "redo", "keep", "load", "files") and self.why_older is not None:
            return {"ok": False, "error": f"/{cmd} is a command of the newer agent. The older one answers in this window: {self.why_older()}."}
        return {"ok": False, "error": f"Unknown command: /{cmd}"}

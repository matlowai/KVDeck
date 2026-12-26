"""Local KVDeck Brain Daemon (`kvdeckd`) — pure-stdlib HTTP JSON API for thin editor/CLI skins (e.g., `pi 1.9.0`).

Architectural Golden Rule:
  100% of KVDeck intelligence lives in Python (`KVOSRuntime`, `AutoRouterV2`, `TwoPlanePromptBuilder`,
  `.kvcore/`, `WorkspaceCoWTracker`, `incremental_patch_l3`, `ContextLifecycleManager`,
  `PytestSubprocessMemoizer`, `StudioTimeMachineDB`, `consult_oracle`, `BackendBridge`).
  External skins (like the ~350-line TypeScript `pi` extension) stay strictly thin HTTP clients.

Security & Standing Orders:
  - Binds strictly to loopback (`127.0.0.1` / `localhost` / `::1`) — never exposes a LAN socket.
  - Enforces the standing `262,144` (`256k`) output token allowance (hard floor `65,536`) across
    `prepare_turn`, `oracle`, and the transparent Flare `/v1/kvdeck/flare/v1/chat/completions` proxy.
  - Zero external Python dependencies (pure stdlib `http.server` + `http.client`) and zero `torch` import.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import signal
import sys
import tempfile
import threading
import time
import urllib.parse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from kvlink import git_safe
from kvlink.shown_name import name_meant, shown_name
from kvlink.studio.cut_note import cut_at_line
from kvlink.keystone_kvb import (
    DEFAULT_GDN_DAMPING_GAMMA,
    DEFAULT_KEYSTONE_BALANCE,
    KeystoneKVBConfig,
    validate_gdn_damping_gamma,
    validate_keystone_balance,
)
from kvlink.os_core.backend_bridge import (
    DEFAULT_ORACLE_DOSSIER_BUDGET_TOKENS,
    ORACLE_PROMPT_TEMPLATES,
    TwoPlanePromptBuilder,
)
from kvlink.os_core.backend_discovery import (
    DiscoveredBackend,
    _extract_models_from_v1_models,
    compute_effective_max_tokens,
    discover_backend,
    discover_sidecar,
    probe_backend,
)
from kvlink.os_core.boot_canary import (
    DEFAULT_BUILTIN_TOOL_SCHEMAS,
    run_boot_canary,
)
from kvlink.os_core.footprint_memoizer import parse_memoizable_pytest_command
from kvlink.os_core.lcars_watchdog import LCARSWatchdog
from kvlink.os_core.pattern_buffer import TransporterPatternBuffer
from kvlink.os_core.red_teamer import run_blind_red_team_check
from kvlink.os_core.runtime import KVOSRuntime
from kvlink.os_core.session_filters import make_session_affinity_headers
from kvlink.os_core.think_loop_guard import (
    StreamingThinkLoopMonitor,
    evaluate_think_loop_gate,
    plan_think_loop_rescue,
)
from kvlink.os_core.told import lines_to_tell, may_be_told
from kvlink.os_core.tools import CutWaits, FileHidden, FileNotLoaded, WorkspaceSecurityError
from kvlink.studio.adapters import (
    DEFAULT_THINKING_MAX_TOKENS,
    MIN_THINKING_MAX_TOKENS,
    BackendTier,
    HeliosAdapter,
    OpenAIFallbackAdapter,
    create_adapter_from_spec,
    split_model_spec,
)
from kvlink.studio.auto_router import AutoRouterV2
from kvlink.studio.cloud_models import CLAUDE_DEFAULT_MODEL
from kvlink.studio.memory_core import SOUL_PRESETS

DEFAULT_KVDECKD_HOST: str = "127.0.0.1"
DEFAULT_KVDECKD_PORT: int = 18740
DEFAULT_FLARE_BACKEND_URL: str = "http://127.0.0.1:18091"
DEFAULT_FLARE_MODEL_ID: str = "qwen4-35b-a3b"
DEFAULT_FLARE_CONTEXT_WINDOW: int = 1_048_576
_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
_MAX_REQUEST_BYTES: int = 32 * 1024 * 1024  # 32 MiB generous cap for long transcripts
_PI_IMMUTABLE_T0_SECTIONS: tuple[str, ...] = ("preamble", "tools", "rules", "skills")
_PI_VOLATILE_PROJECT_SECTIONS: tuple[str, ...] = ("project_context", "docs", "cwd")
_PATTERN_SCAN_SKIP_DIRS: frozenset[str] = frozenset({
    ".git", ".kv_os", ".kvstudio", ".kvcore", ".kvdeck", "node_modules", "__pycache__", ".venv", "venv",
})


def _sha12(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:12]


def _normalize_thinking_max_tokens(requested: Optional[Any]) -> int:
    """Enforce 262,144 (256k) default output allowance and hard 65,536 (64k) floor."""
    if requested is None or requested == "":
        return DEFAULT_THINKING_MAX_TOKENS
    try:
        val = int(requested)
    except (TypeError, ValueError):
        return DEFAULT_THINKING_MAX_TOKENS
    if val < MIN_THINKING_MAX_TOKENS:
        return DEFAULT_THINKING_MAX_TOKENS
    return val


def _extract_text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                txt = item.get("text")
                if isinstance(txt, str):
                    parts.append(txt)
        return "\n".join(p for p in parts if p)
    return str(content or "")


# Whether Pi's requests join the stored files (`.kvb`) of the engine. Pi keeps every file that it reads in its own conversation,
# so today they do not, and then nothing is compiled for them either. Joining needs more than this switch: the engine's own
# field names (`kvlink_brick_ids`, `kvlink_compose_mode`, `kvlink_tail_only`), Pi's instructions and tools inside the first
# user message, since the engine leaves the system message out then, and one line in place of every loaded file.
JOIN_STORED_FILES = False


def _entries(l3_text: str) -> list[str]:
    """The events and scars in the text of plane 2, each with its indented lines, without the headings."""
    out: list[str] = []
    for line in l3_text.splitlines():
        if line.startswith((" ", "\t")) and out:
            out[-1] += "\n" + line
        elif line.strip() and not line.startswith(("#", "(no active")):
            out.append(line)
    return out


_APPENDABLE = ("user", "tool", "toolResult", "custom")


def _message_key(msg: Mapping[str, Any]) -> str:
    """The same for a message in every request. Pi's messages have the time in them, so two with the same words differ."""
    return hashlib.sha256(json.dumps(msg, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8", errors="surrogatepass")).hexdigest()


def _append_text_to_message_content(content: Any, suffix: str) -> Any:
    if not suffix:
        return content
    if isinstance(content, str):
        return f"{content}\n\n{suffix}" if content else suffix
    if isinstance(content, list):
        copied = list(content)
        copied.append({"type": "text", "text": suffix})
        return copied
    return f"{content}\n\n{suffix}" if content else suffix


def _strip_leading_at(raw_path: str) -> str:
    p = str(raw_path or "").strip()
    if p.startswith("@") and len(p) > 1:
        return p[1:]
    return p


def _split_pi_system_sections(
    sections: Mapping[str, Any],
) -> tuple[dict[str, str], dict[str, str]]:
    """Split `pi 1.9.0` `system.sections` into immutable T0 vs volatile/project planes."""
    immutable: dict[str, str] = {}
    volatile: dict[str, str] = {}
    for k, v in sections.items():
        if v is None:
            continue
        text = v if isinstance(v, str) else _extract_text_from_content(v)
        if not text:
            continue
        if k in _PI_IMMUTABLE_T0_SECTIONS:
            immutable[str(k)] = text
        elif k in _PI_VOLATILE_PROJECT_SECTIONS:
            volatile[str(k)] = text
        elif not str(k).startswith("kvdeck_"):
            volatile[str(k)] = text
    return immutable, volatile


def _extract_usage_from_completion_obj(obj: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    usage = obj.get("usage")
    if not isinstance(usage, Mapping):
        return None
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    comp_details = usage.get("completion_tokens_details") if isinstance(usage.get("completion_tokens_details"), Mapping) else {}
    prompt_details = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), Mapping) else {}
    think_tokens = int(
        usage.get("reasoning_tokens")
        or comp_details.get("reasoning_tokens")
        or 0
    )
    cache_read_tokens = int(
        usage.get("cache_read_tokens")
        or usage.get("cached_tokens")
        or prompt_details.get("cached_tokens")
        or 0
    )
    unclosed_think = False
    marker_count_2 = False
    choices = obj.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
        c0 = choices[0]
        msg = c0.get("message") if isinstance(c0.get("message"), Mapping) else {}
        content_txt = str(msg.get("content") or "")
        reasoning_txt = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
        if "<think>" in content_txt and "</think>" not in content_txt:
            unclosed_think = True
        elif c0.get("finish_reason") == "length" and reasoning_txt and not content_txt.strip():
            unclosed_think = True
        if content_txt.count("</think>") >= 2:
            marker_count_2 = True
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "think_tokens": think_tokens,
        "cache_read_tokens": cache_read_tokens,
        "unclosed_think": unclosed_think,
        "marker_count_2": marker_count_2,
    }


class KVDeckDaemon:
    """Thread-safe local HTTP brain wrapping `KVOSRuntime` and a transparent Flare proxy."""

    def __init__(
        self,
        runtime: KVOSRuntime,
        *,
        host: str = DEFAULT_KVDECKD_HOST,
        port: int = DEFAULT_KVDECKD_PORT,
        backend_url: Optional[str] = None,
        default_model: str = DEFAULT_FLARE_MODEL_ID,
        auto_router: Optional[AutoRouterV2] = None,
        upstream_timeout_s: float = 600.0,
        watchdog: Optional[LCARSWatchdog] = None,
        pattern_buffer: Optional[TransporterPatternBuffer] = None,
        ephemeral_dir: Optional[tempfile.TemporaryDirectory[str]] = None,
        keystone_balance: float = DEFAULT_KEYSTONE_BALANCE,
        keystone_anchor_brick: Optional[str] = None,
        gdn_damping_gamma: float = DEFAULT_GDN_DAMPING_GAMMA,
        sidecar_url: Optional[str] = None,
        sidecar_model: Optional[str] = None,
        backend_discovery: Optional[DiscoveredBackend] = None,
        enable_loop_guard: bool = True,
        session_id: Optional[str] = None,
        enable_mcp_codemode: Optional[bool] = None,
        mcp_codemode_sandbox: Optional[Any] = None,
        enable_seam_packs: bool = True,
        seam_pack_user_dir: Optional[str | Path] = None,
    ) -> None:
        clean_host = str(host or DEFAULT_KVDECKD_HOST).strip()
        if clean_host not in _LOOPBACK_HOSTS:
            raise ValueError(
                f"kvdeckd must bind strictly to loopback ({sorted(_LOOPBACK_HOSTS)}), got {clean_host!r}"
            )
        self.runtime = runtime
        self.host = clean_host
        self.requested_port = int(port)
        self.backend_url = (
            str(backend_url).rstrip("/")
            if backend_url
            else str(getattr(runtime.adapter, "base_url", "") or DEFAULT_FLARE_BACKEND_URL).rstrip("/")
        )
        self.default_model = str(default_model or DEFAULT_FLARE_MODEL_ID).strip()
        self.auto_router = auto_router if auto_router is not None else AutoRouterV2()
        self.auto_router.compose_setting = runtime.compose_setting
        self.upstream_timeout_s = max(1.0, float(upstream_timeout_s))
        self._lock = threading.RLock()

        # LCARS Bridge OS subsystems (pure stdlib, zero external deps)
        self.watchdog: LCARSWatchdog = watchdog if watchdog is not None else LCARSWatchdog()
        self.pattern_buffer: TransporterPatternBuffer = (
            pattern_buffer
            if pattern_buffer is not None
            else TransporterPatternBuffer(
                state_dir=self.runtime.talk_place.folder,
                # without a session the state goes when the daemon ends, and files of the person must not go with it
                aside_dir=Path.home() / ".local" / "state" / "kvlink" / "beam_back" if ephemeral_dir is not None else None,
            )
        )
        self._touched_paths_since_save: set[str] = set()
        self._not_checked: set[str] = set()
        self._added: dict[str, tuple[str, list[str]]] = {}  # message -> what was appended to it when it was the last one, and the events in that
        self._began: dict[str, tuple[str, str]] = {}  # first message -> (concept map, events) as the system prompt has them
        self._talk = ""  # the first message of the conversation that Pi has open, if it is kept for `pi -c`
        self._kept: dict[str, dict[str, tuple[str, list[str]]]] = {}  # such a conversation -> its part of `_added`
        self._unsaved = self._recalled = False
        self._from_before: set[str] = set()  # events that another daemon has told and this one does not know: they are not over
        self._hidden_touched: set[str] = set()  # hidden files that Pi has read or written: only the snapshots know them
        self._ephemeral_dir: Optional[tempfile.TemporaryDirectory[str]] = ephemeral_dir

        # Ensure PytestSubprocessMemoizer is always active behind tool_before
        if not self.runtime.tools.enable_pytest_memo or self.runtime.tools.pytest_memoizer is None:
            from kvlink.os_core.footprint_memoizer import PytestSubprocessMemoizer

            self.runtime.tools.enable_pytest_memo = True
            self.runtime.tools.pytest_memoizer = PytestSubprocessMemoizer(self.runtime.workspace_root)

        self._pi_leaf_to_kv_node: dict[str, str] = {}
        self._active_flare_state: dict[str, Any] = {}
        self._keystone_balance: float = validate_keystone_balance(keystone_balance)
        self._keystone_anchor_brick: Optional[str] = (
            str(keystone_anchor_brick).strip() or None if keystone_anchor_brick is not None else None
        )
        self._gdn_damping_gamma: float = validate_gdn_damping_gamma(gdn_damping_gamma)
        raw_sidecar = sidecar_url if sidecar_url is not None else os.environ.get("KVDECK_SIDECAR_URL")
        self.sidecar_url: Optional[str] = (
            str(raw_sidecar).strip().rstrip("/") if raw_sidecar and str(raw_sidecar).strip() else None
        )
        self.sidecar_model: Optional[str] = (
            str(sidecar_model).strip() or None if sidecar_model is not None else None
        )
        if self.sidecar_url and getattr(self.runtime, "mcp_experts", None) is not None:
            if not self.runtime.mcp_experts.sidecar_url:
                self.runtime.mcp_experts.sidecar_url = self.sidecar_url
            if self.sidecar_model and not self.runtime.mcp_experts.sidecar_model:
                self.runtime.mcp_experts.sidecar_model = self.sidecar_model
        self.backend_discovery: Optional[DiscoveredBackend] = backend_discovery
        self._backend_max_model_len: Optional[int] = (
            backend_discovery.max_model_len if backend_discovery is not None else None
        )
        self.enable_loop_guard: bool = bool(enable_loop_guard)
        raw_sid = str(session_id or "").strip()
        self.session_id: str = (
            raw_sid
            if raw_sid
            else f"kvdeckd-{_sha12(f'{self.runtime.workspace_root}:{self.runtime.session_tree.head_id}')}"
        )
        env_codemode = os.environ.get("KVDECK_ENABLE_MCP_CODEMODE", "").strip().lower() in ("1", "true", "yes")
        self.enable_mcp_codemode: bool = (
            bool(enable_mcp_codemode)
            if enable_mcp_codemode is not None
            else (mcp_codemode_sandbox is not None or env_codemode)
        )
        self._mcp_codemode_sandbox: Optional[Any] = mcp_codemode_sandbox
        if self.enable_mcp_codemode:
            self._register_mcp_batch_py_tool()

        self._seam_pack_user_dir: Path = (
            Path(seam_pack_user_dir)
            if seam_pack_user_dir is not None
            else (Path.home() / ".kv_os" / "packs")
        )
        self._bridged_seam_packs: list[dict[str, Any]] = []
        if enable_seam_packs:
            self._bridge_enabled_seam_packs_lazy()

        self._last_loop_rescue: Optional[dict[str, Any]] = None
        self._last_check_report: Optional[dict[str, Any]] = None
        self._last_canary_report: Optional[dict[str, Any]] = None
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._started_at: float = time.time()

    def _get_mcp_codemode_sandbox(self) -> Any:
        if self._mcp_codemode_sandbox is None:
            from kvlink.os_core.mcp_codemode_sandbox import MCPCodeModeSandbox

            self._mcp_codemode_sandbox = MCPCodeModeSandbox(
                mcp_registry=self.runtime.mcp_experts,
                extension_manager=self.runtime.extensions,
                doom_loop_threshold=3,
            )
        return self._mcp_codemode_sandbox

    def _register_mcp_batch_py_tool(self) -> None:
        from kvlink.os_core.extensions import RegisteredTool

        if "mcp_batch_py" in self.runtime.extensions.tools:
            return
        self.runtime.extensions.tools["mcp_batch_py"] = RegisteredTool(
            name="mcp_batch_py",
            description="Run an AST-validated contained Python batch over MCP tools (opt-in, host-gated).",
            handler=lambda code, context=None, timeout_s=None, max_output_chars=None: (
                self._get_mcp_codemode_sandbox()
                .run(
                    str(code),
                    context=context if isinstance(context, Mapping) else None,
                    timeout_s=float(timeout_s) if timeout_s is not None else None,
                    max_output_chars=int(max_output_chars) if max_output_chars is not None else None,
                )
                .to_dict()
            ),
            schema={
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                    "context": {"type": "object"},
                    "timeout_s": {"type": "number"},
                    "max_output_chars": {"type": "integer"},
                },
                "required": ["code"],
            },
            source="kvdeckd:mcp_codemode_sandbox",
        )

    def _bridge_enabled_seam_packs_lazy(self) -> list[dict[str, Any]]:
        """Lazily bridge enabled Seam Packs into `MCPToolExpertRegistry` (strict no-op when 0 pack dirs exist)."""
        ws_packs_dir = self.runtime.workspace_root / ".kv_os" / "packs"
        if not ws_packs_dir.is_dir() and not self._seam_pack_user_dir.is_dir():
            return []
        try:
            from kvlink.os_core.seam_packs import SeamPackManager

            mgr = SeamPackManager(
                self.runtime.workspace_root,
                user_packs_dir=self._seam_pack_user_dir,
                include_entry_points=False,
            )
            packs = mgr.discover_packs()
            if not packs:
                return []
            state = mgr._load_state()
            bridged: list[dict[str, Any]] = []
            for pack in packs:
                if not state.get(pack.name, True):
                    continue
                res = mgr.bridge_pack_tools_to_registry(pack, self.runtime.mcp_experts)
                if res.get("registered_servers"):
                    bridged.append(res)
            self._bridged_seam_packs = bridged
            return bridged
        except Exception:
            return []

    @property
    def port(self) -> int:
        if self._server is not None:
            return int(self._server.server_address[1])
        return self.requested_port

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    # ------------------------------------------------------------------
    # Core State & Flare View Helpers
    # ------------------------------------------------------------------

    def _compute_flare_state(self, *, requested_max_tokens: Optional[Any] = None) -> dict[str, Any]:
        rt = self.runtime
        rt.ensure_t0_anchor()
        brick_ids = rt._active_engine_ids()
        setting = rt.compose_setting()
        compose_mode = rt.compose_mode_for(brick_ids, k_threshold=self.auto_router.compose_mode_k_threshold)
        view_parts = [
            rt.memory_core.compute_core_sha256()[:16],
            compose_mode,
            *brick_ids,
        ]
        if (
            self._keystone_balance != DEFAULT_KEYSTONE_BALANCE
            or self._keystone_anchor_brick is not None
            or self._gdn_damping_gamma != DEFAULT_GDN_DAMPING_GAMMA
        ):
            view_parts.extend([
                f"ks_b={self._keystone_balance:.6g}",
                f"ks_a={self._keystone_anchor_brick or ''}",
                f"gdn_g={self._gdn_damping_gamma:.6g}",
            ])
        view_seed = "|".join(view_parts)
        view_id = f"kvdeck_view_{_sha12(view_seed)}"
        eff_max = _normalize_thinking_max_tokens(requested_max_tokens)
        state = {
            "kvlink_view_id": view_id,
            "brick_ids": list(brick_ids),
            "compose_mode": compose_mode,
            "max_tokens": eff_max,
            "keystone_balance": self._keystone_balance,
            "keystone_anchor_brick": self._keystone_anchor_brick,
            "gdn_damping_gamma": self._gdn_damping_gamma,
        }
        self._active_flare_state = state
        self._flare_setting = setting
        return dict(state)

    def _flare_state(self) -> dict[str, Any]:
        """The last state, worked out again if the workspace now wants its files joined in another way."""
        if self._active_flare_state and self._flare_setting == self.runtime.compose_setting():
            return self._active_flare_state
        return self._compute_flare_state()

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            rt = self.runtime
            summary = rt.status_summary()
            cow = rt.cow_tracker.summary()
            flare = self._flare_state()
            full_sha = rt.memory_core.compute_core_sha256()
            wd_snap = self.watchdog.evaluate()
            pb_summary = self.pattern_buffer.summary()
            return {
                "ok": True,
                "tier": summary["tier"],
                "joins_stored_files": JOIN_STORED_FILES,
                "soul": summary["soul_id"],
                "soul_id": summary["soul_id"],
                "model": summary["model"] or self.default_model,
                "core_sha256": full_sha,
                "core_sha256_short": full_sha[:12],
                "mounted_bricks": list(rt._mounted),
                "mounted_bricks_count": len(rt._mounted),
                "ram_warm_bricks": sorted(rt._ram_warm),
                "ast_skips": int(cow["cosmetic_skipped"]),
                "ast_refreshes": int(cow["semantic_refreshed"]),
                "ast_cow_edits": int(cow["total_edits"]),
                "ast_cow_skip_rate": float(cow["skip_rate"]),
                "context_fill_pct": float(summary["context_fill_pct"]),
                "wrap_threshold_pct": float(summary["wrap_threshold_pct"]),
                "should_wrap": bool(summary["should_wrap"]),
                "status_line": rt.format_status_line(),
                "head_id": summary["head_id"],
                "has_oracle": bool(summary["has_oracle"]),
                "kvlink_view_id": flare["kvlink_view_id"],
                "compose_mode": flare["compose_mode"],
                "keystone_balance": float(self._keystone_balance),
                "keystone_anchor_brick": self._keystone_anchor_brick,
                "gdn_damping_gamma": float(self._gdn_damping_gamma),
                "context_window": self._backend_max_model_len or DEFAULT_FLARE_CONTEXT_WINDOW,
                "max_tokens": DEFAULT_THINKING_MAX_TOKENS,
                "min_max_tokens": MIN_THINKING_MAX_TOKENS,
                "backend_url": self.backend_url,
                "backend_max_model_len": self._backend_max_model_len,
                "backend_kind": (
                    self.backend_discovery.kind
                    if self.backend_discovery is not None
                    else ("flare_kvb" if summary["tier"] == "kv_native" else "openai_compat")
                ),
                "universal_tier0": (
                    self.backend_discovery.universal_tier0
                    if self.backend_discovery is not None
                    else (summary["tier"] == "text_api")
                ),
                "sidecar_url": self.sidecar_url,
                "enable_loop_guard": self.enable_loop_guard,
                "last_loop_rescue": dict(self._last_loop_rescue) if self._last_loop_rescue is not None else None,
                "last_check_verdict": (
                    self._last_check_report.get("verdict") if self._last_check_report is not None else None
                ),
                "last_check_findings_count": (
                    int(self._last_check_report.get("findings_count", 0))
                    if self._last_check_report is not None
                    else 0
                ),
                "workspace_root": str(rt.workspace_root),
                "available_souls": sorted(SOUL_PRESETS.keys()),
                "alert_level": wd_snap.alert_level,
                "watchdog_alerts_count": len(wd_snap.alerts),
                "pattern_buffer_count": pb_summary["count"],
                "mcp_servers_count": int(summary.get("mcp_servers_count", 0)),
                "mcp_tools_count": int(summary.get("mcp_tools_count", 0)),
                "mcp_experts_count": int(summary.get("mcp_experts_count", 0)),
                "mcp_saved_tokens": int(summary.get("mcp_saved_tokens", 0)),
                "mcp_codemode_enabled": self.enable_mcp_codemode,
                "session_id": self.session_id,
                "seam_packs_bridged": list(self._bridged_seam_packs),
                "uptime_s": round(max(0.0, time.time() - self._started_at), 2),
            }

    # ------------------------------------------------------------------
    # Endpoint Implementations (Direct Python + HTTP)
    # ------------------------------------------------------------------

    def handle_prepare_turn(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            rt = self.runtime
            if body.get("fields_only"):  # nobody will read the messages, so no notice counts as delivered
                return {"ok": True, "flare_extra_body": self._fields_for_pi(body.get("max_tokens")), "status": self.get_status()}
            rt.ensure_t0_anchor()
            rt.follow_cuts()
            rt.disk.look()
            rt.room.told()  # lines for the person of `kvdeck chat`; Pi has no place for them
            incoming_messages = body.get("messages")
            messages_in: list[dict[str, Any]] = (
                [dict(m) for m in incoming_messages if isinstance(m, Mapping)]
                if isinstance(incoming_messages, list)
                else []
            )

            # Detect pi 1.9.0 structured system.sections mode (content == "" and sections is a dict)
            first_sys = messages_in[0] if (messages_in and messages_in[0].get("role") == "system") else None
            first_content_text = _extract_text_from_content(first_sys.get("content")) if first_sys else ""
            raw_msg_sections = first_sys.get("sections") if (first_sys and isinstance(first_sys.get("sections"), Mapping)) else None
            body_sections = body.get("system_sections") if isinstance(body.get("system_sections"), Mapping) else None

            structured_sections_mode = bool(
                (first_sys is not None and not first_content_text.strip() and raw_msg_sections is not None)
                or body_sections is not None
            )
            immutable_t0_sections: dict[str, str] = {}
            volatile_project_sections: dict[str, str] = {}
            if structured_sections_mode:
                if body_sections is not None and (
                    isinstance(body_sections.get("immutable_t0"), Mapping)
                    or isinstance(body_sections.get("volatile_project"), Mapping)
                ):
                    for k, v in (body_sections.get("immutable_t0") or {}).items():
                        if isinstance(v, str) and v:
                            immutable_t0_sections[str(k)] = v
                    for k, v in (body_sections.get("volatile_project") or {}).items():
                        if isinstance(v, str) and v:
                            volatile_project_sections[str(k)] = v
                elif raw_msg_sections is not None:
                    immutable_t0_sections, volatile_project_sections = _split_pi_system_sections(raw_msg_sections)

            base_sys = str(body.get("system_prompt") or "").strip()
            if structured_sections_mode and immutable_t0_sections:
                t0_ordered = [
                    immutable_t0_sections[k]
                    for k in _PI_IMMUTABLE_T0_SECTIONS
                    if k in immutable_t0_sections
                ]
                for k, v in immutable_t0_sections.items():
                    if k not in _PI_IMMUTABLE_T0_SECTIONS:
                        t0_ordered.append(v)
                base_sys = "\n\n".join(t0_ordered)
            elif not base_sys and first_sys is not None:
                base_sys = first_content_text
            if not base_sys:
                base_sys = rt.system_prompt

            user_text = str(body.get("user_text") or "").strip()
            if not user_text:
                for msg in reversed(messages_in):
                    if msg.get("role") == "user":
                        user_text = _extract_text_from_content(msg.get("content")).strip()
                        if user_text:
                            break

            first = next((m for m in messages_in if m.get("role") != "system"), None)
            begins = _message_key(first) if first else ""
            # without a time in it the first message of another conversation could be the same
            self._talk = begins if first and first.get("timestamp") and not rt.no_session else ""
            if self._talk and begins not in self._began:
                self._recall_told(begins)
            pending_notices = rt.notices_to_tell()
            frozen = self._began.get(begins)
            concept_map = may_be_told(rt, frozen[0]) if frozen else rt.concept_map_to_tell()
            mem_lines = [
                "### LIVE KV-OS MEMORY TABLE",
                f"VRAM_ACTIVE: {', '.join(map(shown_name, rt._mounted)) if rt._mounted else '(none)'}",
                f"RAM_WARM (0 VRAM cost, instant reload): {', '.join(map(shown_name, rt.parked())) or '(none)'}",
            ]
            two_plane = TwoPlanePromptBuilder.build(
                system_prompt=base_sys,
                user_prompt=user_text or "(continue)",
                soul_id=rt.memory_core.soul.soul_id,
                soul_principles=rt.memory_core.soul.principles,
                frozen_l3_concept_map=concept_map,
                t0_repo_map=rt._t0_text if rt._t0_text and rt._t0_text not in base_sys else "",
                l3_events_text=rt.ledger_to_tell() if rt.memory_core.history.events else "",
                scars_text=rt._render_scars_text(),
                memory_table="\n".join(mem_lines),
                w0_markdown=rt.notes_to_tell(),
                ast_notices=pending_notices,
                dirty_diffs=rt.diffs_to_tell() if not rt.capability().native_kv_bricks else (),
                anthropic_cache_control=False,
                tail_only=False,
            )
            rt._last_two_plane_prompt = two_plane

            # The system prompt stays as it was at the first request of this conversation. What is new since then is appended.
            events, added, said = self._append_only(messages_in, two_plane.l3_prefix_text, pending_notices, frozen)
            eff_system_prompt = two_plane.t0_prefix_text
            if events:
                eff_system_prompt = f"{eff_system_prompt}\n\n{events}"

            # Build additive KVDeck sections for pi 1.9.0 structured system.sections mode (preserves 100% T0 prefix hits!)
            kvdeck_sections: dict[str, str] = {}
            soul_parts: list[str] = [f"### ACTIVE SOUL ({rt.memory_core.soul.soul_id})"]
            for p in rt.memory_core.soul.principles:
                pt = str(p or "").strip()
                if pt:
                    soul_parts.append(f"- {pt}")
            if concept_map:
                soul_parts.append("### FROZEN L3 CONCEPT MAP\n" + concept_map)
            kvdeck_sections["kvdeck_soul"] = "<kvdeck_soul>\n" + "\n".join(soul_parts) + "\n</kvdeck_soul>"
            if events:
                kvdeck_sections["kvdeck_l3"] = f"<kvdeck_l3>\n{events}\n</kvdeck_l3>"

            out_messages: list[dict[str, Any]] = [dict(m) for m in messages_in]
            if out_messages and out_messages[0].get("role") == "system":
                if structured_sections_mode and isinstance(out_messages[0].get("sections"), Mapping):
                    # Preserve pi 1.9.0 native sections & empty content so T0 prefix tokens stay 100% cache-locked!
                    merged_sections = dict(out_messages[0]["sections"])
                    merged_sections.update(kvdeck_sections)
                    out_messages[0]["sections"] = merged_sections
                    out_messages[0]["content"] = ""
                else:
                    # Backwards-compatible plain string system prompt mode
                    out_messages[0]["content"] = eff_system_prompt
            elif not out_messages:
                out_messages = list(two_plane.messages)

            for add in added:
                msg = out_messages[add["index"]]
                msg["content"] = _append_text_to_message_content(msg.get("content"), add["text"])
            if pending_notices and not messages_in[1 if first_sys else 0:]:
                if messages_in:  # else they are in what the builder wrote
                    out_messages.append({"role": "user", "content": "### DECLARATIVE FILE NOTICES\n" + "\n".join(n.rstrip() for n in pending_notices)})
                said = True
            if said:
                rt._last_delivered_notices = list(pending_notices)
                rt._pending_notices.clear()

            has_tool_results = any(m.get("role") == "tool" or m.get("role") == "toolResult" for m in messages_in[-4:])
            self.watchdog.record_prepare_turn(two_plane.t0_prefix_sha256, is_tool_turn=has_tool_results)
            if begins and frozen is None:
                self._began[begins] = (concept_map, events)
            if self._unsaved:
                self._save_told()
            return {
                "ok": True,
                "system_prompt": eff_system_prompt,
                "structured_sections_mode": structured_sections_mode,
                "kvdeck_sections": kvdeck_sections if structured_sections_mode else None,
                "section_planes": {
                    "immutable_t0": sorted(immutable_t0_sections.keys()),
                    "volatile_project": sorted(volatile_project_sections.keys()),
                } if structured_sections_mode else None,
                "messages": out_messages,
                "notices": pending_notices,
                "added": added,  # what to append to which of the messages that came in, the same for a message in every request
                "two_plane": two_plane.to_dict(),
                "flare_extra_body": self._fields_for_pi(body.get("max_tokens")),
                "status": self.get_status(),
            }

    def _append_only(
        self, messages: Sequence[Mapping[str, Any]], events_now: str, notices: Sequence[str], frozen: Optional[tuple[str, str]],
    ) -> tuple[str, list[dict[str, Any]], bool]:
        """Keep what a conversation has been told: the engine reads again everything after the first change.

        Returns the events for the system prompt, what to append to which message, and whether the notices are said now. New
        ones go to the last message, which no request has had yet, and stay there. If Pi shortens or compacts the
        conversation, or goes to another branch, what stood in messages that are gone is said again if it still holds. A
        conversation with another beginning gets the events of now in its system prompt.
        """
        rt = self.runtime  # what is hidden or cut out since is not said again
        events = may_be_told(rt, frozen[1]) if frozen else events_now
        before = {i: (may_be_told(rt, text), lines_to_tell(rt, entries)) for i, m in enumerate(messages)
                  if (key := _message_key(m)) in self._added for text, entries in [self._added[key]]}
        added = [{"index": i, "text": text} for i, (text, _) in before.items() if text.strip()]
        last = len(messages) - 1
        if last < 0 or messages[last].get("role") not in _APPENDABLE or not isinstance(messages[last].get("content"), (str, list)):
            return events, added, False
        told, now = [*_entries(events), *(e for _, entries in before.values() for e in entries)], _entries(events_now)
        if self._recalled:
            self._from_before |= set(told) - set(now)
            self._recalled = False
        known = set(told) - self._from_before
        news = [e for e in dict.fromkeys(now) if e not in known]
        over = [f"- no longer holds: {e.splitlines()[0].removeprefix('- ')}" for e in told if e not in now and e in known and "no longer holds: " not in e]
        news += [e for e in dict.fromkeys(over) if e not in known]
        texts = [_extract_text_from_content(m.get("content")) for m in messages]
        texts += [a["text"] for a in added]
        fresh = [n.strip() for n in notices if not any(n.strip() in t for t in texts)]  # the result of an edit has it
        self._from_before -= set(news)
        blocks = [f"{title}\n" + "\n".join(lines) for title, lines in (("### DECLARATIVE FILE NOTICES", fresh), ("### NEW L3 EVENTS", news)) if lines]
        if blocks:
            text, entries = before.get(last, ("", []))
            text = "\n\n".join([*filter(None, [text]), *blocks])
            self._added[_message_key(messages[last])] = text, [*entries, *news]
            if self._talk:
                self._kept.setdefault(self._talk, {}).update((key, self._added[key]) for i in {*before, last} if (key := _message_key(messages[i])))
                self._unsaved = True
            added = [a for a in added if a["index"] != last] + [{"index": last, "text": text}]
        return events, added, True

    # Pi's own file of a conversation does not have what was appended here. Another daemon that goes on with it (`pi -c`) reads
    # it from the state folder, or the model would not learn that a file has changed or was put aside.

    def _told_path(self, begins: str) -> Path:
        return self.runtime.talk_place.folder / "pi_told" / f"{begins[:32]}.json"

    def _save_told(self, waiting: Sequence[str] = ()) -> None:
        self._unsaved = False
        kept = {"began": self._began[self._talk], "added": self._kept.get(self._talk, {}), "waiting": list(waiting)}
        try:
            self.runtime._atomic_write_bytes(self._told_path(self._talk), json.dumps(kept).encode())
        except OSError:
            pass  # only another daemon misses it

    def _recall_told(self, begins: str) -> None:
        try:
            file = self._told_path(begins)
            old = (p / "pi_told" / file.name for p in self.runtime.talk_place.places())  # an older version kept it in the project
            kept = json.loads(next((p for p in old if p.is_file()), file).read_bytes())
            (concept_map, events), waiting = kept["began"], [str(n) for n in kept["waiting"]]
            added = {str(key): (str(text), [str(e) for e in entries]) for key, (text, entries) in kept["added"].items()}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return
        self._began[begins] = str(concept_map), str(events)
        self._kept[begins] = added
        self._added.update(added)
        self._recalled = True
        self.runtime._pending_notices[:0] = waiting

    def _fields_for_pi(self, requested_max_tokens: Any) -> dict[str, Any]:
        """What Pi puts into its request for the engine."""
        state = self._compute_flare_state(requested_max_tokens=requested_max_tokens)
        return state if JOIN_STORED_FILES else {"max_tokens": state["max_tokens"]}

    def handle_tool_before(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            rt = self.runtime
            tool_name = str(body.get("tool_name") or body.get("name") or "").strip().lower()
            inp = body.get("input") if isinstance(body.get("input"), Mapping) else {}
            execute_on_miss = bool(body.get("execute_on_miss", False))
            if tool_name:
                self.watchdog.record_tool_call(tool_name, inp)

            if tool_name == "bash":
                cmd = str(inp.get("command") or "").strip()
                parsed = parse_memoizable_pytest_command(cmd, rt.workspace_root)
                memoizer = rt.tools.pytest_memoizer
                if parsed is not None and memoizer is not None:
                    hit = memoizer.try_lookup(parsed)
                    if hit is not None:
                        combined = str(hit.get("stdout") or "")
                        err_txt = str(hit.get("stderr") or "")
                        if err_txt:
                            combined = f"{combined}\n{err_txt}".strip()
                        return {
                            "ok": True,
                            "handled": True,
                            "cache_hit": True,
                            "memoizable": True,
                            "result": {
                                "exit_code": int(hit["exit_code"]),
                                "stdout": str(hit["stdout"]),
                                "stderr": err_txt,
                                "text": combined,
                                "is_error": int(hit["exit_code"]) != 0,
                                "footprint_files": [f for f in hit.get("footprint_files") or [] if rt.tools.may_refresh(f)],
                                "cache_key": str(hit.get("cache_key") or ""),
                                "memoized_pytest_hit": True,
                            },
                            "status": self.get_status(),
                        }
                    if execute_on_miss:
                        run_env = dict(os.environ)
                        run_env.setdefault("OMP_NUM_THREADS", "8")
                        run_env.setdefault("OPENBLAS_NUM_THREADS", "8")
                        run_env.setdefault("MKL_NUM_THREADS", "8")
                        rec = memoizer.run_and_record(
                            parsed,
                            env=run_env,
                            timeout=max(1, int(inp.get("timeout") or 120)),
                        )
                        if rec is not None:
                            combined = str(rec.get("stdout") or "")
                            err_txt = str(rec.get("stderr") or "")
                            if err_txt:
                                combined = f"{combined}\n{err_txt}".strip()
                            return {
                                "ok": True,
                                "handled": True,
                                "cache_hit": False,
                                "recorded": True,
                                "memoizable": True,
                                "result": {
                                    "exit_code": int(rec["exit_code"]),
                                    "stdout": str(rec["stdout"]),
                                    "stderr": err_txt,
                                    "text": combined,
                                    "is_error": int(rec["exit_code"]) != 0,
                                    "footprint_files": [f for f in rec.get("footprint_files") or [] if rt.tools.may_refresh(f)],
                                    "cache_key": str(rec.get("cache_key") or ""),
                                    "memoized_pytest_hit": False,
                                },
                                "status": self.get_status(),
                            }
                    return {
                        "ok": True,
                        "handled": False,
                        "cache_hit": False,
                        "memoizable": True,
                        "status": self.get_status(),
                    }
                return {
                    "ok": True,
                    "handled": False,
                    "cache_hit": False,
                    "memoizable": False,
                    "status": self.get_status(),
                }

            if tool_name == "read":
                raw_path = _strip_leading_at(str(inp.get("path") or inp.get("file_path") or ""))
                if raw_path:
                    try:
                        rel_str, full = rt.tools.resolve_safe_path(raw_path)
                        if full.is_file():
                            raw_bytes = full.read_bytes()
                            if b"\x00" not in raw_bytes[:4096]:
                                text = rt.tools.without_cuts(rel_str, raw_bytes.decode("utf-8", errors="replace"))
                                sha = _sha12(text)
                                if rt._content_shas.get(rel_str) != sha or rel_str not in rt._mounted:
                                    mount_info = rt.mount_file_text(rel_str, text)
                                else:
                                    mount_info = {"helios_brick_id": rt._handles.get(rel_str), "cached": True}
                                self._compute_flare_state()
                                return {
                                    "ok": True,
                                    "handled": False,
                                    "mounted": True,
                                    "path": rel_str,
                                    "brick_id": mount_info.get("helios_brick_id"),
                                    "status": self.get_status(),
                                }
                    except FileNotLoaded as exc:
                        self._compute_flare_state()
                        return {
                            "ok": True, "handled": False, "mounted": False, "path": rel_str,
                            "not_loaded": str(exc), "status": self.get_status(),
                        }
                    except FileHidden:
                        self._hidden_touched.add(rt.tools.locate(name_meant(raw_path, rt.workspace_root))[0])
                    except (WorkspaceSecurityError, OSError, ValueError):
                        pass

            return {"ok": True, "handled": False, "status": self.get_status()}

    def handle_tool_after(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            rt = self.runtime
            tool_name = str(body.get("tool_name") or body.get("name") or "").strip().lower()
            inp = body.get("input") if isinstance(body.get("input"), Mapping) else {}
            is_error = bool(body.get("is_error", False))
            if tool_name:
                self.watchdog.record_tool_result(tool_name, inp, is_error=is_error)

            if tool_name in ("write", "edit") and not is_error:
                raw_path = _strip_leading_at(str(inp.get("path") or inp.get("file_path") or ""))
                if not raw_path:
                    return {
                        "ok": True,
                        "tool_name": tool_name,
                        "classification": None,
                        "declarative_notice": None,
                        "ast_skipped": False,
                        "status": self.get_status(),
                    }
                try:
                    rel_str, full = rt.tools.resolve_safe_path(raw_path)
                except FileHidden:  # Pi has written it with its own tool. Nothing of it is loaded, and there is nothing to say
                    self._hidden_touched.add(rt.tools.locate(name_meant(raw_path, rt.workspace_root))[0])
                    return {
                        "ok": True,
                        "tool_name": tool_name,
                        "classification": None,
                        "declarative_notice": None,
                        "ast_skipped": False,
                        "status": self.get_status(),
                    }
                except WorkspaceSecurityError as exc:
                    return {
                        "ok": False,
                        "error": str(exc),
                        "tool_name": tool_name,
                        "ast_skipped": False,
                        "declarative_notice": None,
                        "status": self.get_status(),
                    }

                if full.is_file():
                    try:
                        raw_bytes = full.read_bytes()
                        if b"\x00" in raw_bytes[:4096]:
                            return {
                                "ok": True,
                                "tool_name": tool_name,
                                "path": rel_str,
                                "classification": "BINARY_SKIPPED",
                                "declarative_notice": None,
                                "ast_skipped": True,
                                "status": self.get_status(),
                            }
                        new_text = raw_bytes.decode("utf-8", errors="replace")
                    except OSError as exc:
                        return {
                            "ok": False,
                            "error": str(exc),
                            "tool_name": tool_name,
                            "path": rel_str,
                            "ast_skipped": False,
                            "declarative_notice": None,
                            "status": self.get_status(),
                        }
                elif isinstance(inp.get("content"), str):
                    new_text = str(inp["content"])
                else:
                    return {
                        "ok": True,
                        "tool_name": tool_name,
                        "path": rel_str,
                        "classification": "MISSING_FILE",
                        "declarative_notice": None,
                        "ast_skipped": False,
                        "status": self.get_status(),
                    }

                try:
                    patch_res = rt.patch_file_text(rel_str, new_text)
                except FileNotLoaded as exc:
                    patch_res = {"notice": str(exc), "not_loaded": str(exc)}
                self._touched_paths_since_save.add(rel_str)
                self._compute_flare_state()
                return {
                    "ok": True,
                    "tool_name": tool_name,
                    "path": rel_str,
                    "classification": patch_res.get("classification"),
                    "declarative_notice": patch_res.get("notice"),
                    "ast_skipped": bool(patch_res.get("skipped_cosmetic", False)),
                    "cow_action": patch_res.get("cow_action"),
                    "new_signature": patch_res.get("new_signature"),
                    "tainted_event_ids": list(patch_res.get("tainted_event_ids") or []),
                    "l3_patch": patch_res.get("l3_patch"),
                    "not_loaded": patch_res.get("not_loaded"),
                    "status": self.get_status(),
                }

            if tool_name == "bash":
                refreshed: list[str] = []
                notices: list[str] = []
                for rel_str in list(rt._mounted):
                    full = rt.workspace_root / rel_str
                    if not full.is_file() or not rt.tools.may_refresh(rel_str):
                        continue
                    try:
                        raw_bytes = full.read_bytes()
                        if b"\x00" in raw_bytes[:4096]:
                            continue
                        cur_text = rt.tools.without_cuts(rel_str, raw_bytes.decode("utf-8", errors="replace"))
                    except CutWaits:
                        cur_text = ""  # the next step takes the old brick out and says so
                    except OSError:
                        continue
                    if _sha12(cur_text) != rt._content_shas.get(rel_str):
                        try:
                            pres = rt.patch_file_text(rel_str, cur_text)
                        except FileNotLoaded as exc:
                            pres = {"notice": str(exc)}
                        refreshed.append(rel_str)
                        if pres.get("notice"):
                            notices.append(str(pres["notice"]))
                if refreshed:
                    self._compute_flare_state()
                return {
                    "ok": True,
                    "tool_name": tool_name,
                    "refreshed_paths": refreshed,
                    "declarative_notice": "\n".join(notices) if notices else None,
                    "ast_skipped": False,
                    "status": self.get_status(),
                }

            return {
                "ok": True,
                "tool_name": tool_name,
                "classification": None,
                "declarative_notice": None,
                "ast_skipped": False,
                "status": self.get_status(),
            }

    def handle_compact(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            rt = self.runtime
            reason = str(body.get("reason") or "pi_session_before_compact").strip()
            custom_instructions = str(body.get("custom_instructions") or "").strip()
            summary_in = body.get("summary")
            delta_in = body.get("delta_goodies")
            if not delta_in and custom_instructions:
                delta_in = custom_instructions

            cur_toks = body.get("current_tokens")
            win_toks = body.get("window_tokens")
            wrap_res = rt.perform_context_wrap(
                reason=reason,
                summary=str(summary_in) if summary_in else None,
                delta_goodies=str(delta_in) if delta_in else None,
                current_tokens=int(cur_toks) if cur_toks is not None else None,
                window_tokens=int(win_toks) if win_toks is not None else None,
            )
            self._compute_flare_state()

            wrap_rec = wrap_res["wrap"]
            ledger_md = rt.ledger_to_tell(24)
            scars_md = rt._render_scars_text()
            summary_parts = [
                f"## KVDeck Deliberate Wrap (`.kvcore` SHA-256: `{wrap_res['core_sha256'][:16]}`)",
                f"- **Soul:** `{rt.memory_core.soul.soul_id}`",
                f"- **Reason:** `{reason}`",
                f"- **Summary:** {wrap_rec['summary']}",
                f"- **Δ_goodies:** {wrap_rec['delta_goodies']}",
            ]
            if ledger_md:
                summary_parts.append(f"### L3 Chronological Ledger\n{ledger_md}")
            if scars_md:
                summary_parts.append(f"### Recorded Scars\n{scars_md}")
            rendered_summary = "\n\n".join(summary_parts)

            return {
                "ok": True,
                "summary": rendered_summary,
                "core_sha256": wrap_res["core_sha256"],
                "checkpoint_path": wrap_res["checkpoint_path"],
                "node_id": wrap_res["node_id"],
                "wrap": wrap_rec,
                "decision": wrap_res["decision"],
                "status": self.get_status(),
            }

    def handle_tree_sync(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            rt = self.runtime
            ev_kind = str(body.get("event") or "tree").strip().lower()
            leaf_id = str(body.get("leaf_id") or body.get("new_leaf_id") or "").strip()
            entry_id = str(body.get("entry_id") or leaf_id or "").strip()
            reason = str(body.get("reason") or "").strip()
            label = str(body.get("label") or "").strip()

            ckpt: Optional[dict[str, Any]] = None
            action_taken = "noop"

            if ev_kind in ("fork", "session_before_fork"):
                from_kv = self._pi_leaf_to_kv_node.get(entry_id) if entry_id else None
                node = rt.fork_session(from_kv, label=label or f"pi_fork:{entry_id or 'head'}")
                if entry_id:
                    self._pi_leaf_to_kv_node[entry_id] = node.node_id
                ckpt = rt.checkpoint_core(tag=f"fork_{node.node_id}")
                action_taken = "forked"
            elif ev_kind in ("switch", "session_before_switch"):
                ckpt = rt.checkpoint_core(tag=f"switch_{reason or 'resume'}")
                if reason == "new":
                    rt.new_session()
                    action_taken = "new_session"
                else:
                    action_taken = "checkpointed_for_switch"
            elif ev_kind in ("tree", "session_tree"):
                if leaf_id and leaf_id in self._pi_leaf_to_kv_node:
                    target_kv = self._pi_leaf_to_kv_node[leaf_id]
                    if target_kv in rt.session_tree.nodes:
                        rt.switch_session(target_kv)
                        action_taken = "switched_tree_node"
                if action_taken == "noop":
                    bname = label or (f"pi_tree_{leaf_id[:12]}" if leaf_id else f"pi_tree_{len(rt.session_tree.nodes)}")
                    node = rt.fork_session(None, label=bname)
                    if leaf_id:
                        self._pi_leaf_to_kv_node[leaf_id] = node.node_id
                    action_taken = "recorded_tree_node"
                ckpt = rt.checkpoint_core(tag=f"tree_{rt.session_tree.head_id}")
            else:
                rt.sync_kvcore_workspace()
                action_taken = "synced"

            self._compute_flare_state()
            return {
                "ok": True,
                "event": ev_kind,
                "action": action_taken,
                "head_id": rt.session_tree.head_id,
                "core_sha256": ckpt["core_sha256"] if ckpt else rt.memory_core.compute_core_sha256(),
                "checkpoint_path": ckpt["bundle_path"] if ckpt else str(rt.core_root),
                "mapped_nodes": dict(self._pi_leaf_to_kv_node),
                "status": self.get_status(),
            }

    def handle_soul(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            rt = self.runtime
            target = str(body.get("soul") or body.get("name") or body.get("preset") or "").strip()
            available = sorted(SOUL_PRESETS.keys())
            if not target or target.lower() == "list":
                return {
                    "ok": True,
                    "soul": rt.memory_core.soul.soul_id,
                    "available": available,
                    "available_souls": available,
                    "core_sha256": rt.memory_core.compute_core_sha256(),
                    "status": self.get_status(),
                }
            try:
                res = rt.swap_soul(target)
            except (ValueError, KeyError) as exc:
                return {
                    "ok": False,
                    "error": str(exc),
                    "available": available,
                    "available_souls": available,
                    "status": self.get_status(),
                }
            self._compute_flare_state()
            return {
                **res,
                "soul": res["new_soul_id"],
                "core_sha256": res["new_core_sha256"],
                "available": available,
                "available_souls": available,
                "status": self.get_status(),
            }

    # ------------------------------------------------------------------
    # LCARS Bridge OS Subsystems: Watchdog, Pattern Buffer, Bridge HUD, Shift Handoff
    # ------------------------------------------------------------------

    def handle_watchdog(self) -> dict[str, Any]:
        with self._lock:
            snap = self.watchdog.evaluate()
            return {
                "ok": True,
                **snap.to_dict(),
                "history": self.watchdog.alert_history(),
                "status": self.get_status(),
            }

    def handle_telemetry(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            if "resident_kv_pages" in body or "expect_idle_evicted" in body:
                self.watchdog.update_kv_page_state(
                    resident_kv_pages=int(body.get("resident_kv_pages") or 0),
                    expect_idle_evicted=bool(body.get("expect_idle_evicted", False)),
                )
            if isinstance(body.get("gpu_telemetry"), Mapping):
                self.watchdog.record_gpu_telemetry(body["gpu_telemetry"])
            has_turn_fields = any(
                k in body
                for k in (
                    "think_tokens", "completion_tokens", "prompt_tokens",
                    "cache_read_tokens", "unclosed_think", "marker_count_2",
                )
            )
            if has_turn_fields:
                snap = self.watchdog.record_completion(
                    think_tokens=int(body.get("think_tokens") or 0),
                    completion_tokens=int(body.get("completion_tokens") or 0),
                    prompt_tokens=int(body.get("prompt_tokens") or 0),
                    cache_read_tokens=int(body.get("cache_read_tokens") or 0),
                    t0_prefix_sha256=body.get("t0_prefix_sha256"),
                    unclosed_think=bool(body.get("unclosed_think", False)),
                    marker_count_2=bool(body.get("marker_count_2", False)),
                    is_tool_turn=body.get("is_tool_turn"),
                )
            else:
                snap = self.watchdog.evaluate()
            return {
                "ok": True,
                **snap.to_dict(),
                "status": self.get_status(),
            }

    def _collect_default_pattern_paths(self) -> list[str]:
        rt = self.runtime
        tracked = set(rt._tracked_workspace_files()) | set(rt._file_sources.keys()) | self._touched_paths_since_save | self._hidden_touched
        clean_tracked = sorted(p for p in tracked if p and "::" not in p)
        if clean_tracked:
            return clean_tracked
        scanned: list[str] = []
        ws = rt.workspace_root
        for p in sorted(ws.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(ws)
            if any(part in _PATTERN_SCAN_SKIP_DIRS for part in rel.parts):
                continue
            try:
                if p.stat().st_size > 262_144:
                    continue
            except OSError:
                continue
            scanned.append(rel.as_posix())
            if len(scanned) >= 200:
                break
        return scanned

    def handle_beam_save(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            rt = self.runtime
            label = str(body.get("label") or "").strip() or f"beam_{len(self.pattern_buffer.list_patterns()) + 1}"
            raw_paths = body.get("paths") or body.get("tracked_paths")
            if isinstance(raw_paths, list) and raw_paths:
                tracked_paths = [str(p) for p in raw_paths if str(p or "").strip()]
            else:
                tracked_paths = self._collect_default_pattern_paths()

            ckpt = rt.checkpoint_core(tag=f"beam_{label}")
            try:
                snap = self.pattern_buffer.save_pattern(
                    label=label,
                    workspace_root=rt.workspace_root,
                    tracked_paths=tracked_paths,
                    mounted_bricks=list(rt._mounted),
                    kvcore_checkpoint_sha=ckpt["core_sha256"],
                    kvcore_bundle_path=ckpt["bundle_path"],
                )
            except ValueError as exc:
                return {"ok": False, "error": str(exc), "status": self.get_status()}

            self._touched_paths_since_save.clear()
            return {
                "ok": True,
                "pattern": snap.to_summary_dict(),
                "status": self.get_status(),
            }

    def handle_beam_restore(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            rt = self.runtime
            pattern_ref = str(body.get("pattern_id") or body.get("pattern") or body.get("label") or "latest").strip()
            reason = str(body.get("reason") or "").strip()
            obstruction = str(body.get("obstruction") or "").strip()
            pivot = str(body.get("pivot") or "").strip()
            extra_paths = list(self._touched_paths_since_save)
            if isinstance(body.get("extra_paths"), list):
                extra_paths.extend(str(p) for p in body["extra_paths"] if str(p or "").strip())

            def _rewind_kvcore(snap: Any) -> None:
                if snap.kvcore_bundle_path and Path(snap.kvcore_bundle_path).is_dir():
                    try:
                        rt.load_core(snap.kvcore_bundle_path)
                    except Exception:
                        pass
                elif snap.kvcore_checkpoint_sha:
                    try:
                        rt.rewind_core(snap.kvcore_checkpoint_sha[:12])
                    except Exception:
                        pass

            try:
                res = self.pattern_buffer.beam_back(
                    pattern_ref,
                    reason=reason,
                    obstruction=obstruction,
                    pivot=pivot,
                    current_mounted_bricks=list(rt._mounted),
                    current_extra_paths=extra_paths,
                    pre_scar_hook=_rewind_kvcore,
                    scar_recorder=rt.record_scar,
                    may_name=rt.tools.may_refresh,
                )
            except KeyError as exc:
                return {
                    "ok": False,
                    "error": str(exc),
                    "patterns": self.pattern_buffer.list_patterns(),
                    "status": self.get_status(),
                }

            # Reconcile runtime mounted bricks against restored workspace state
            for b in res.bricks_to_evict:
                if b in rt._handles:
                    try:
                        rt.yoink_brick(b, keep_in_ram=False)
                    except Exception:
                        pass
            for b in res.bricks_to_remount:
                full = rt.workspace_root / b
                if full.is_file():
                    try:
                        text = full.read_text(encoding="utf-8", errors="replace")
                        rt.mount_file_text(b, text)
                    except Exception:
                        pass
            self._touched_paths_since_save.clear()
            self._compute_flare_state()
            return {
                **res.to_dict(),
                "status": self.get_status(),
            }

    def handle_beam_list(self) -> dict[str, Any]:
        with self._lock:
            patterns = self.pattern_buffer.list_patterns()
            rollbacks = self.pattern_buffer.rollback_history()
            return {
                "ok": True,
                "count": len(patterns),
                "patterns": patterns,
                "rollbacks": rollbacks,
                "status": self.get_status(),
            }

    def handle_mount(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """Configure mounted bricks and optional Keystone-KVB / GDN damping parameters.

        Any program can send this call, and no command that a person types does. So hidden files are not found here.

        100% backward-compatible: omitting Keystone/GDN fields preserves ``balance=1.0``
        and ``gdn_damping_gamma=1.0`` (exact bit-identical bypass).
        """
        with self._lock:
            rt = self.runtime
            rt.ensure_t0_anchor()

            raw_paths = body.get("paths")
            if raw_paths is None:
                raw_paths = body.get("files")
            mounted_now: list[str] = []
            if isinstance(raw_paths, list):
                for raw_p in raw_paths:
                    rel_clean = name_meant(_strip_leading_at(str(raw_p or "").strip()), rt.workspace_root)
                    if not rel_clean:
                        continue
                    try:
                        rel_str, cand = rt.tools.locate(rel_clean)
                    except Exception:
                        return {
                            "ok": False,
                            "error": f"Path escapes workspace root: {raw_p!r}",
                            "status": self.get_status(),
                        }
                    hidden = not rt.tools.may_load(rel_clean)
                    if hidden or not cand.is_file():
                        return {
                            "ok": False,
                            "error": f"File not found: {shown_name(rel_clean if hidden else rel_str)}",
                            "status": self.get_status(),
                        }
                    text = cand.read_text(encoding="utf-8", errors="replace")
                    try:
                        rt.mount_file_text(rel_str, text)
                    except FileNotLoaded as exc:
                        self._compute_flare_state()
                        return {"ok": False, "error": str(exc), "mounted_now": mounted_now, "status": self.get_status()}
                    mounted_now.append(rel_str)

            raw_brick_ids = body.get("brick_ids")
            if isinstance(raw_brick_ids, list) and raw_brick_ids:
                plan_bricks = [str(b) for b in raw_brick_ids]
            else:
                plan_bricks = list(rt._mounted)

            raw_bal = body.get("keystone_balance")
            raw_anchor = body.get("keystone_anchor_brick")
            raw_gamma = body.get("gdn_damping_gamma")
            raw_tiers = body.get("tier_weights")
            auto_ks = bool(body.get("auto_keystone", False))
            model_family = str(body.get("model_family") or self.default_model or "generic")
            task_mode = str(body.get("task_mode") or "general")
            req_compose = body.get("compose_mode")

            try:
                if raw_tiers is not None and not isinstance(raw_tiers, Mapping):
                    raise ValueError("tier_weights must be a mapping of tier name -> non-negative float")
                tier_map = dict(raw_tiers) if isinstance(raw_tiers, Mapping) else None
                decision = self.auto_router.build_mount_decision(
                    plan_bricks,
                    requested_compose_mode=str(req_compose) if req_compose else None,
                    keystone_balance=float(raw_bal) if raw_bal is not None else (None if auto_ks else self._keystone_balance),
                    keystone_anchor_brick=(
                        (str(raw_anchor).strip() or None)
                        if "keystone_anchor_brick" in body
                        else self._keystone_anchor_brick
                    ),
                    gdn_damping_gamma=float(raw_gamma) if raw_gamma is not None else (None if auto_ks else self._gdn_damping_gamma),
                    model_family=model_family,
                    task_mode=task_mode,
                    auto_keystone=auto_ks,
                    tier_weights=tier_map,
                )
                # Validate full KeystoneKVBConfig invariants (including tier_weights)
                _ = decision.keystone_config()
            except (TypeError, ValueError) as exc:
                return {
                    "ok": False,
                    "error": str(exc),
                    "status": self.get_status(),
                }

            self._keystone_balance = decision.keystone_balance
            self._keystone_anchor_brick = decision.keystone_anchor_brick
            self._gdn_damping_gamma = decision.gdn_damping_gamma
            flare = self._compute_flare_state()
            return {
                "ok": True,
                "mounted_now": mounted_now,
                "mounted_bricks": list(rt._mounted),
                "mount_decision": decision.to_dict(),
                "kvlink_view_id": flare["kvlink_view_id"],
                "compose_mode": decision.compose_mode,
                "keystone_balance": self._keystone_balance,
                "keystone_anchor_brick": self._keystone_anchor_brick,
                "gdn_damping_gamma": self._gdn_damping_gamma,
                "status": self.get_status(),
            }

    def handle_bridge(self) -> dict[str, Any]:
        with self._lock:
            status = self.get_status()
            wd = self.watchdog.evaluate()
            m = wd.metrics
            pb = self.pattern_buffer.summary()
            prefix_hit_str = (
                f"{m['prefix_hit_pct']:.1f}%"
                if m.get("prefix_hit_pct") is not None
                else "n/a"
            )
            friction_str = f"{float(m.get('friction_ratio') or 1.0):.2f}x"
            mem_str = (
                f"{m['mem_available_gib']:.1f} GiB"
                if m.get("mem_available_gib") is not None
                else "n/a"
            )
            hud_line = (
                f"[{wd.alert_level}] | {status['soul']} | "
                f"Ctx {status['context_fill_pct']:.1f}% -> {status['wrap_threshold_pct']:.0f}% Wrap | "
                f"PrefixHit {prefix_hit_str} | Friction {friction_str} | "
                f"AST-CoW Skips {status['ast_skips']} | "
                f"{'Mounted Bricks' if self.runtime.capability().native_kv_bricks else 'Files Watched'} {status['mounted_bricks_count']} | "
                f"PatternBuf {pb['count']} | MemAvail {mem_str}"
            )
            return {
                "ok": True,
                "alert_level": wd.alert_level,
                "hud_line": hud_line,
                "soul": status["soul"],
                "context_fill_pct": status["context_fill_pct"],
                "wrap_threshold_pct": status["wrap_threshold_pct"],
                "prefix_hit_pct": m.get("prefix_hit_pct"),
                "friction_ratio": float(m.get("friction_ratio") or 1.0),
                "ast_cow_skips": status["ast_skips"],
                "ast_cow_refreshes": status["ast_refreshes"],
                "mounted_bricks": status["mounted_bricks"],
                "mounted_bricks_count": status["mounted_bricks_count"],
                "keystone_balance": status["keystone_balance"],
                "keystone_anchor_brick": status["keystone_anchor_brick"],
                "gdn_damping_gamma": status["gdn_damping_gamma"],
                "pattern_buffer_count": pb["count"],
                "mem_available_gib": m.get("mem_available_gib"),
                "watchdog_alerts": [a.to_dict() for a in wd.alerts],
                "gpu_telemetry": wd.gpu_telemetry,
                "status": status,
            }

    def handle_handoff(self, body: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
        with self._lock:
            rt = self.runtime
            body_map = body if isinstance(body, Mapping) else {}
            operator_note = str(body_map.get("note") or body_map.get("reason") or "").strip()
            now_utc = datetime.now(timezone.utc)
            stardate = f"{now_utc.strftime('%Y%m%d')}.{now_utc.strftime('%H%M%S')}Z"

            bridge = self.handle_bridge()
            status = bridge["status"]
            wd = self.watchdog.evaluate()
            wd_hist = self.watchdog.alert_history()
            cow = rt.cow_tracker.summary()
            telem = rt.bridge.telemetry()
            pb_list = self.pattern_buffer.list_patterns()
            pb_rollbacks = self.pattern_buffer.rollback_history()
            ledger_md = rt.ledger_to_tell(24) if rt.memory_core.history.events else ""
            scars_md = rt._render_scars_text()

            lines: list[str] = [
                f"# Captain's Log — Stardate Shift Handoff (`{stardate}`)",
                "",
                f"- **Bridge HUD:** `{bridge['hud_line']}`",
                f"- **Alert Level:** `{wd.alert_level}`",
                f"- **Workspace:** `{rt.workspace_root}`",
                f"- **Tier / Model:** `{status['tier']}` / `{status['model']}` (`max_tokens={status['max_tokens']}`)",
                f"- **Active Soul:** `{status['soul']}` (`.kvcore` SHA-256: `{status['core_sha256'][:16]}`)",
                f"- **Mounted Bricks ({status['mounted_bricks_count']}):** {', '.join(shown_name(b) for b in status['mounted_bricks'] if rt.tools.may_refresh(b.partition('::')[0])) or '(none)'}",
            ]
            if operator_note:
                lines.append(f"- **Operator Note:** {operator_note}")

            lines.extend([
                "",
                "## 1. `.kvcore` `L3_events` Delta",
                ledger_md if ledger_md else "_No L3 events recorded this shift._",
                "",
                "## 2. Obstruction -> Pivot Scars",
                scars_md if scars_md else "_No scars recorded this shift._",
                "",
                "## 3. AST-CoW Mutations",
                f"- Total edits: `{cow['total_edits']}` | Cosmetic skips: `{cow['cosmetic_skipped']}` | Semantic refreshes: `{cow['semantic_refreshed']}` | Skip rate: `{cow['skip_rate'] * 100:.1f}%`",
                "",
                "## 4. LCARS Watchdog Alerts",
            ])
            if wd.alerts:
                for a in wd.alerts:
                    lines.append(f"- **[{a.severity}] `{a.code}`:** {a.message} _(Rec: {a.recommendation})_")
            elif wd_hist:
                lines.append(f"- Active: _none (`GREEN`)_. Historical alerts this shift ({len(wd_hist)}):")
                for ha in wd_hist[-5:]:
                    lines.append(f"  - `[{ha.get('severity')}] {ha.get('code')}`: {ha.get('message')}")
            else:
                lines.append("- _All systems nominal (`GREEN`), zero alerts recorded._")

            lines.extend([
                "",
                "## 5. Transporter Pattern Buffer & Rollbacks",
                f"- Saved patterns: `{len(pb_list)}` | Rollbacks executed: `{len(pb_rollbacks)}`",
            ])
            for rb in pb_rollbacks[-5:]:
                lines.append(
                    f"- Rollback `{rb['pattern_id']}` ({rb['label']}): {rb['reason']} "
                    f"(restored={rb['restored_count']}, removed={rb['removed_count']}, scar={rb['scar_recorded']})"
                )

            lines.extend([
                "",
                "## 6. Token & Friction Telemetry",
                f"- `MeanGen`: `{telem['MeanGen']}` | `MaxGen`: `{telem['MaxGen']}` | `Cutoffs`: `{telem['Cutoffs']}`",
                f"- Turns observed: `{wd.metrics['turns_observed']}` | Friction ratio: `{wd.metrics['friction_ratio']:.2f}x` | "
                f"Prefix hit: `{wd.metrics['prefix_hit_pct'] if wd.metrics['prefix_hit_pct'] is not None else 'n/a'}%` | "
                f"Host `MemAvailable`: `{wd.metrics['mem_available_gib'] if wd.metrics['mem_available_gib'] is not None else 'n/a'} GiB`",
            ])
            if wd.gpu_telemetry:
                lines.append(f"- GPU Telemetry (passive): `{json.dumps(wd.gpu_telemetry, sort_keys=True)}`")

            markdown = "\n".join(lines).rstrip() + "\n"
            return {
                "ok": True,
                "stardate": stardate,
                "markdown": markdown,
                "summary": {
                    "alert_level": wd.alert_level,
                    "l3_events_count": len(rt.memory_core.history.events),
                    "scars_count": len(rt._scars),
                    "ast_cow": cow,
                    "active_alerts_count": len(wd.alerts),
                    "historical_alerts_count": len(wd_hist),
                    "patterns_count": len(pb_list),
                    "rollbacks_count": len(pb_rollbacks),
                    "telemetry": telem,
                    "watchdog_metrics": wd.metrics,
                },
                "status": status,
            }

    def handle_oracle(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            rt = self.runtime
            question = str(body.get("question") or "").strip()
            if not question:
                return {
                    "ok": False,
                    "error": "question must be non-empty",
                    "templates": sorted(ORACLE_PROMPT_TEMPLATES.keys()),
                    "status": self.get_status(),
                }
            template = body.get("template")
            if template is not None:
                template = str(template).strip() or None
                if template is not None and template.lower() not in ORACLE_PROMPT_TEMPLATES:
                    return {
                        "ok": False,
                        "error": f"Unknown oracle template {template!r}; expected one of {sorted(ORACLE_PROMPT_TEMPLATES.keys())}",
                        "templates": sorted(ORACLE_PROMPT_TEMPLATES.keys()),
                        "status": self.get_status(),
                    }
            eff_max = _normalize_thinking_max_tokens(body.get("max_tokens"))
            budget = int(body.get("budget_tokens") or DEFAULT_ORACLE_DOSSIER_BUDGET_TOKENS)
            failing_tb = str(body.get("failing_traceback") or "")
            res = rt.consult_oracle(
                question,
                failing_traceback=failing_tb,
                budget_tokens=budget,
                template=template,
                max_tokens=eff_max,
            )
            return {
                **res,
                "status": self.get_status(),
            }

    # ------------------------------------------------------------------
    # Sprint 1 Sensors: Boot Canary, Live `<think>` Loop Guard, Blind `/check`
    # ------------------------------------------------------------------

    def handle_canary(self, body: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
        with self._lock:
            req = body if isinstance(body, Mapping) else {}
            target_backend = str(req.get("backend") or req.get("backend_url") or self.backend_url).strip()
            target_sidecar = (
                req.get("sidecar_url")
                if "sidecar_url" in req
                else (req.get("sidecar") if "sidecar" in req else self.sidecar_url)
            )
            req_max = req.get("max_tokens", DEFAULT_THINKING_MAX_TOKENS)
            req_cfg = req.get("request_config") if isinstance(req.get("request_config"), Mapping) else None
            raw_tools = req.get("tool_schemas")
            if isinstance(raw_tools, list):
                tool_schemas: Sequence[Mapping[str, Any]] = raw_tools
            else:
                agent_loop = getattr(self.runtime, "agent_loop", None)
                if agent_loop is not None and hasattr(agent_loop, "openai_tool_schemas"):
                    tool_schemas = agent_loop.openai_tool_schemas()
                else:
                    tool_schemas = DEFAULT_BUILTIN_TOOL_SCHEMAS

            report = run_boot_canary(
                target_backend,
                sidecar_url=str(target_sidecar) if target_sidecar else None,
                max_tokens=req_max,
                request_config=req_cfg,
                tool_schemas=tool_schemas,
                allow_remote_url=bool(req.get("allow_remote_url", False)),
                require_reachable=bool(req.get("require_reachable", True)),
                require_sidecar=bool(req.get("require_sidecar", False)),
                timeout_s=float(req.get("timeout_s") or 3.0),
                prompt_est_tokens=int(req.get("prompt_est_tokens") or 0),
                max_model_len=int(req["max_model_len"]) if req.get("max_model_len") is not None else None,
            )
            if report.max_model_len is not None and target_backend.rstrip("/") == self.backend_url.rstrip("/"):
                self._backend_max_model_len = report.max_model_len
            rep_dict = report.to_dict()
            self._last_canary_report = rep_dict
            return {
                **rep_dict,
                "status": self.get_status(),
            }

    def handle_loop_check(self, body: Mapping[str, Any]) -> dict[str, Any]:
        text = str(body.get("text") or body.get("thinking_text") or body.get("reasoning") or "")
        gate = evaluate_think_loop_gate(text)
        rescue_dict: Optional[dict[str, Any]] = None
        if gate.loop_detected and bool(body.get("invoke_rescue", True)):
            sc_url = body.get("sidecar_url") if "sidecar_url" in body else self.sidecar_url
            sc_model = body.get("model") or self.sidecar_model
            eff_max = _normalize_thinking_max_tokens(body.get("max_tokens"))
            rescue = plan_think_loop_rescue(
                text,
                gate,
                sidecar_url=str(sc_url) if sc_url else None,
                sidecar_model=str(sc_model) if sc_model else None,
                context_hint=str(body.get("context_hint") or ""),
                max_tokens=eff_max,
                timeout_s=float(body.get("timeout_s") or 15.0),
            )
            rescue_dict = rescue.to_dict()
            with self._lock:
                self._last_loop_rescue = rescue_dict
                if bool(body.get("queue_notice", False)):
                    self.runtime._pending_notices.append(rescue.format_notice())
        return {
            "ok": True,
            "loop_detected": gate.loop_detected,
            "gate": gate.to_dict(),
            "rescue": rescue_dict,
            "status": self.get_status(),
        }

    def _read_workspace_git_diff(self) -> tuple[str, str]:
        """Collect current unstaged (or staged) git diff inside workspace_root safely, without hidden files and those with a cut.
        `_not_checked` has the names of the latter."""
        self._not_checked.clear()
        ws = self.runtime.workspace_root
        for git_args, label in ((["diff"], "git_diff"), (["diff", "--cached"], "git_diff_cached")):
            try:
                # the names seen from here; what lies above the workspace has no rules
                names = git_safe.run(ws, *git_args, "--name-only", "--no-renames", "--relative", "-z", timeout=5.0)
                changed = [os.fsdecode(n) for n in names.stdout.split(b"\0") if n]
                if names.returncode != 0:
                    continue
                with_cut = {n for n in changed if self.runtime.tools.may_load(n) and self.runtime.tools.has_cut(n)}
                self._not_checked |= with_cut
                hidden = [n for n in changed if n in with_cut or not self.runtime.tools.may_load(n)]
                if hidden:
                    git_args = [*git_args, "--", ":/", *(f":(exclude,literal){n}" for n in hidden)]
                proc = git_safe.run(ws, *git_args, timeout=5.0)
                text = proc.stdout.decode("utf-8", errors="replace")
                if proc.returncode == 0 and text.strip():
                    return cut_at_line(text, 65_536, of="this diff"), label
            except Exception:
                continue
        return "", "git_diff"

    def handle_check(self, body: Mapping[str, Any]) -> dict[str, Any]:
        spec = str(body.get("spec") or "").strip()
        target = str(body.get("target") or body.get("path") or "").strip()
        artifact_label = str(body.get("artifact_label") or target or "diff_or_config").strip()
        artifact: Any = None
        left_out = ""

        for key in ("diff_or_config", "diff", "config", "content"):
            if key in body and body[key] is not None:
                artifact = body[key]
                break

        if artifact is None:
            if target and target.lower() not in ("diff", "git", "git_diff"):
                clean_target = _strip_leading_at(target)
                try:
                    rel_str, full = self.runtime.tools.resolve_safe_path(clean_target, person=True)  # /check FILE, typed in Pi
                except WorkspaceSecurityError as exc:
                    return {"ok": False, "error": str(exc), "status": self.get_status()}
                if not full.is_file():
                    return {"ok": False, "error": f"Target file not found: {shown_name(rel_str)}", "status": self.get_status()}
                try:
                    artifact = cut_at_line(self.runtime.tools.text_of(rel_str, full), 65_536, of="this file")
                except CutWaits as exc:
                    return {"ok": False, "error": str(exc), "status": self.get_status()}
                artifact_label = shown_name(rel_str)
            else:
                artifact, artifact_label = self._read_workspace_git_diff()
                if self._not_checked:
                    left_out = f"Not in this check, because something is cut out of it: {', '.join(map(shown_name, sorted(self._not_checked)))}."
                if left_out and not artifact.strip():
                    return {"ok": False, "error": left_out, "status": self.get_status()}

        sc_url = body.get("sidecar_url") if "sidecar_url" in body else self.sidecar_url
        sc_model = body.get("model") or self.sidecar_model
        eff_max = _normalize_thinking_max_tokens(body.get("max_tokens"))
        audit_dir = body.get("audit_dir")

        report = run_blind_red_team_check(
            spec,
            artifact,
            sidecar_url=str(sc_url) if sc_url else None,
            model=str(sc_model) if sc_model else None,
            artifact_label=artifact_label,
            max_tokens=eff_max,
            reasoning_effort=str(body.get("reasoning_effort") or "low"),
            timeout_s=float(body.get("timeout_s") or 45.0),
            audit_dir=str(audit_dir) if audit_dir else None,
        )
        rep_dict = report.to_dict()
        with self._lock:
            self._last_check_report = {
                "verdict": report.verdict,
                "findings_count": len(report.findings),
                "artifact_label": report.artifact_label,
                "source": report.source,
            }
        if left_out:
            rep_dict["summary"] = f"{rep_dict.get('summary') or ''} {left_out}".strip()
        return {
            **rep_dict,
            "status": self.get_status(),
        }

    def _record_live_loop_rescue(self, thinking_tail: str, gate: Any) -> None:
        """Non-destructively trigger Stage-2 rescue and queue next-turn pivot notice (NEVER truncates max_tokens)."""
        def _run_rescue() -> None:
            rescue = plan_think_loop_rescue(
                thinking_tail,
                gate,
                sidecar_url=self.sidecar_url,
                sidecar_model=self.sidecar_model,
                max_tokens=DEFAULT_THINKING_MAX_TOKENS,
                timeout_s=12.0,
            )
            with self._lock:
                self._last_loop_rescue = rescue.to_dict()
                self.runtime._pending_notices.append(rescue.format_notice())

        if self.sidecar_url:
            threading.Thread(target=_run_rescue, name="kvdeckd-loop-rescue", daemon=True).start()
        else:
            _run_rescue()

    # ------------------------------------------------------------------
    # Sprint 1B: Progressive-Disclosure MCP Tool Experts Endpoints
    # ------------------------------------------------------------------

    def handle_mcp_experts(self) -> dict[str, Any]:
        with self._lock:
            reg = self.runtime.mcp_experts
            return {
                "ok": True,
                "servers": reg.list_servers(),
                "experts": reg.list_experts(),
                "tier0_meta_tools": reg.tier0_meta_tools(),
                "token_savings": reg.token_savings_report(),
                "telemetry": reg.telemetry(),
                "status": self.get_status(),
            }

    def handle_mcp_discover(self, body: Mapping[str, Any]) -> dict[str, Any]:
        query = str(body.get("query") or "").strip()
        domain = body.get("domain")
        top_k = int(body.get("top_k") or 4)
        use_sidecar = body.get("use_sidecar")
        with self._lock:
            res = self.runtime.mcp_experts.discover(
                query,
                domain=str(domain) if domain else None,
                top_k=top_k,
                use_sidecar=bool(use_sidecar) if use_sidecar is not None else None,
            )
            return {
                **res,
                "token_savings": self.runtime.mcp_experts.token_savings_report(),
                "status": self.get_status(),
            }

    def handle_mcp_batch_py(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """Execute an opt-in contained `mcp_batch_py` snippet through `MCPCodeModeSandbox`."""
        if not self.enable_mcp_codemode:
            return {
                "ok": False,
                "enabled": False,
                "error": (
                    "mcp_batch_py is strictly opt-in and disabled on this kvdeckd instance "
                    "(pass enable_mcp_codemode=True or --enable-mcp-codemode)"
                ),
                "status": self.get_status(),
            }
        code = str(body.get("code") or "")
        if not code.strip():
            return {
                "ok": False,
                "enabled": True,
                "error": "code must be a non-empty Python string",
                "status": self.get_status(),
            }
        context = body.get("context") if isinstance(body.get("context"), Mapping) else None
        timeout_s = float(body["timeout_s"]) if body.get("timeout_s") is not None else None
        max_out = int(body["max_output_chars"]) if body.get("max_output_chars") is not None else None
        sb = self._get_mcp_codemode_sandbox()
        res = sb.run(
            code,
            context=context,
            timeout_s=timeout_s,
            max_output_chars=max_out,
        )
        return {
            **res.to_dict(),
            "enabled": True,
            "status": self.get_status(),
        }

    # ------------------------------------------------------------------
    # Transparent OpenAI-Compatible Flare / Tier-0 Universal Proxy (SSE + JSON)
    # ------------------------------------------------------------------

    def _prepare_flare_proxy_payload(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            flare = self._flare_state()
            payload = dict(body)

            # Standing order: zero thinking_token_budget & enforce 262,144 default output allowance (65,536 floor),
            # dynamically context-fitting to max_model_len - prompt_est - 1024 on 128k servers.
            for banned_k in ("thinking_token_budget", "thinking_budget", "max_thinking_tokens"):
                payload.pop(banned_k, None)
            raw_mt = payload.get("max_tokens")
            if raw_mt is None:
                raw_mt = payload.get("max_completion_tokens")
            eff_mt = _normalize_thinking_max_tokens(raw_mt)
            if self._backend_max_model_len is not None and self._backend_max_model_len > 0:
                prompt_est = max(1, len(json.dumps(payload.get("messages", []), ensure_ascii=False)) // 4)
                eff_mt = compute_effective_max_tokens(
                    eff_mt,
                    max_model_len=self._backend_max_model_len,
                    prompt_est_tokens=prompt_est,
                    safety_margin_tokens=1024,
                    strict_floor=False,
                )
            payload["max_tokens"] = eff_mt
            if "max_completion_tokens" in payload and int(payload["max_completion_tokens"] or 0) < MIN_THINKING_MAX_TOKENS:
                payload["max_completion_tokens"] = eff_mt

            if not payload.get("model"):
                payload["model"] = self.default_model

            # Only inject Flare-specific KVB fields when backend supports KV-native Flare;
            # keep Tier-0 Universal OpenAI-compatible payloads strictly clean!
            is_kv_native = JOIN_STORED_FILES and (
                self.runtime.tier in (BackendTier.KV_NATIVE, BackendTier.HYBRID)
                or bool(self.backend_discovery is not None and self.backend_discovery.has_kvb)
            )
            if is_kv_native:
                if not payload.get("kvlink_view_id") and flare.get("kvlink_view_id"):
                    payload["kvlink_view_id"] = flare["kvlink_view_id"]
                if payload.get("compose_mode") in (None, "", "auto") and flare.get("compose_mode"):
                    payload["compose_mode"] = flare["compose_mode"]
                if "brick_ids" not in payload and flare.get("brick_ids"):
                    payload["brick_ids"] = list(flare["brick_ids"])
                if "keystone_balance" not in payload and float(flare.get("keystone_balance", DEFAULT_KEYSTONE_BALANCE)) != DEFAULT_KEYSTONE_BALANCE:
                    payload["keystone_balance"] = float(flare["keystone_balance"])
                if "keystone_anchor_brick" not in payload and flare.get("keystone_anchor_brick") is not None:
                    payload["keystone_anchor_brick"] = flare["keystone_anchor_brick"]
                if "gdn_damping_gamma" not in payload and float(flare.get("gdn_damping_gamma", DEFAULT_GDN_DAMPING_GAMMA)) != DEFAULT_GDN_DAMPING_GAMMA:
                    payload["gdn_damping_gamma"] = float(flare["gdn_damping_gamma"])
            return payload

    def _open_upstream_connection(self) -> tuple[http.client.HTTPConnection, str]:
        parsed = urllib.parse.urlparse(self.backend_url)
        scheme = (parsed.scheme or "http").lower()
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if scheme == "https" else 80)
        base_path = (parsed.path or "").rstrip("/")
        if scheme == "https":
            conn: http.client.HTTPConnection = http.client.HTTPSConnection(
                host, port, timeout=self.upstream_timeout_s
            )
        else:
            conn = http.client.HTTPConnection(host, port, timeout=self.upstream_timeout_s)
        return conn, base_path

    def proxy_flare_chat_completions(
        self,
        handler: BaseHTTPRequestHandler,
        body: Mapping[str, Any],
    ) -> None:
        payload = self._prepare_flare_proxy_payload(body)
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        base_headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Content-Length": str(len(encoded)),
            "Accept": handler.headers.get("Accept") or ("text/event-stream" if payload.get("stream") else "application/json"),
        }
        auth = handler.headers.get("Authorization")
        if auth:
            base_headers["Authorization"] = auth
        eff_session_id = (
            str(
                handler.headers.get("x-session-id")
                or handler.headers.get("X-Session-Id")
                or body.get("session_id")
                or self.session_id
            ).strip()
            or self.session_id
        )
        req_headers = make_session_affinity_headers(eff_session_id, extra=base_headers)

        conn: Optional[http.client.HTTPConnection] = None
        try:
            conn, base_path = self._open_upstream_connection()
            target_path = f"{base_path}/v1/chat/completions" if not base_path.endswith("/v1") else f"{base_path}/chat/completions"
            conn.request("POST", target_path, body=encoded, headers=req_headers)
            resp = conn.getresponse()

            content_type = resp.getheader("Content-Type") or (
                "text/event-stream" if payload.get("stream") else "application/json"
            )
            handler.send_response(resp.status)
            handler.send_header("Content-Type", content_type)
            handler.send_header("Cache-Control", "no-cache")
            handler.send_header("X-KVDeck-View-Id", str(payload.get("kvlink_view_id") or ""))
            handler.send_header("X-KVDeck-Max-Tokens", str(payload["max_tokens"]))

            is_sse = "text/event-stream" in content_type.lower() or bool(payload.get("stream"))
            if is_sse:
                handler.send_header("Connection", "close")
                handler.end_headers()
                sse_tail_buf = ""
                last_usage: Optional[dict[str, Any]] = None
                loop_monitor = StreamingThinkLoopMonitor() if self.enable_loop_guard else None
                while True:
                    chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(4096)
                    if not chunk:
                        break
                    handler.wfile.write(chunk)
                    handler.wfile.flush()
                    # Passively inspect SSE data frames for usage telemetry & live `<think>` loop rescue
                    try:
                        sse_tail_buf += chunk.decode("utf-8", errors="ignore")
                        while "\n" in sse_tail_buf:
                            line, sse_tail_buf = sse_tail_buf.split("\n", 1)
                            line = line.strip()
                            if line.startswith("data:") and line != "data: [DONE]":
                                raw_json = line[5:].strip()
                                if raw_json.startswith("{"):
                                    parsed_ev = json.loads(raw_json)
                                    if "usage" in raw_json:
                                        u = _extract_usage_from_completion_obj(parsed_ev)
                                        if u is not None:
                                            last_usage = u
                                    if loop_monitor is not None and loop_monitor.tripped_gate is None:
                                        choices = parsed_ev.get("choices")
                                        if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
                                            delta = choices[0].get("delta")
                                            if isinstance(delta, Mapping):
                                                r_txt = str(delta.get("reasoning_content") or delta.get("reasoning") or "")
                                                c_txt = str(delta.get("content") or "")
                                                tripped = loop_monitor.feed_delta(
                                                    reasoning_delta=r_txt,
                                                    content_delta=c_txt,
                                                )
                                                if tripped is not None:
                                                    self._record_live_loop_rescue(loop_monitor.buffer_text, tripped)
                    except Exception:
                        pass
                if last_usage is not None:
                    self.watchdog.record_completion(**last_usage)
            else:
                raw_resp = resp.read()
                handler.send_header("Content-Length", str(len(raw_resp)))
                handler.end_headers()
                handler.wfile.write(raw_resp)
                handler.wfile.flush()
                if 200 <= resp.status < 300 and raw_resp:
                    try:
                        parsed_resp = json.loads(raw_resp.decode("utf-8", errors="ignore"))
                        if isinstance(parsed_resp, Mapping):
                            u = _extract_usage_from_completion_obj(parsed_resp)
                            if u is not None:
                                self.watchdog.record_completion(**u)
                            if self.enable_loop_guard:
                                choices = parsed_resp.get("choices")
                                if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
                                    msg = choices[0].get("message")
                                    if isinstance(msg, Mapping):
                                        r_txt = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
                                        c_txt = str(msg.get("content") or "")
                                        mon = StreamingThinkLoopMonitor(check_stride_chars=64)
                                        mon.feed_delta(reasoning_delta=r_txt, content_delta=c_txt)
                                        if mon.buffer_text:
                                            gate = evaluate_think_loop_gate(mon.buffer_text)
                                            if gate.loop_detected:
                                                self._record_live_loop_rescue(mon.buffer_text, gate)
                    except Exception:
                        pass
        except Exception as exc:
            err_body = json.dumps(
                {
                    "error": {
                        "message": f"KVDeck Flare upstream error ({self.backend_url}): {exc}",
                        "type": "kvdeck_upstream_error",
                    }
                },
                ensure_ascii=False,
            ).encode("utf-8")
            handler.send_response(502)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(err_body)))
            handler.end_headers()
            handler.wfile.write(err_body)
            handler.wfile.flush()
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def proxy_flare_models(self, handler: BaseHTTPRequestHandler) -> None:
        conn: Optional[http.client.HTTPConnection] = None
        try:
            conn, base_path = self._open_upstream_connection()
            target_path = f"{base_path}/v1/models" if not base_path.endswith("/v1") else f"{base_path}/models"
            eff_session_id = (
                str(
                    handler.headers.get("x-session-id")
                    or handler.headers.get("X-Session-Id")
                    or self.session_id
                ).strip()
                or self.session_id
            )
            conn.request(
                "GET",
                target_path,
                headers=make_session_affinity_headers(eff_session_id, extra={"Accept": "application/json"}),
            )
            resp = conn.getresponse()
            raw = resp.read()
            if 200 <= resp.status < 300 and raw:
                try:
                    parsed_models = json.loads(raw.decode("utf-8", errors="ignore"))
                    m_ids, _, m_lens = _extract_models_from_v1_models(parsed_models)
                    if m_lens:
                        eff_len = m_lens.get(self.default_model) or (m_lens.get(m_ids[0]) if m_ids else None) or next(iter(m_lens.values()))
                        if eff_len and eff_len > 0:
                            with self._lock:
                                self._backend_max_model_len = int(eff_len)
                except Exception:
                    pass
                handler.send_response(resp.status)
                handler.send_header("Content-Type", resp.getheader("Content-Type") or "application/json")
                handler.send_header("Content-Length", str(len(raw)))
                handler.end_headers()
                handler.wfile.write(raw)
                return
        except Exception:
            pass
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

        fallback = json.dumps(
            {
                "object": "list",
                "data": [
                    {
                        "id": self.default_model,
                        "object": "model",
                        "owned_by": "kvdeck-flare",
                        "context_window": self._backend_max_model_len or DEFAULT_FLARE_CONTEXT_WINDOW,
                        "max_tokens": DEFAULT_THINKING_MAX_TOKENS,
                    }
                ],
            },
            ensure_ascii=False,
        ).encode("utf-8")
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(fallback)))
        handler.end_headers()
        handler.wfile.write(fallback)

    # ------------------------------------------------------------------
    # HTTP Server Lifecycle
    # ------------------------------------------------------------------

    def _build_handler_cls(self) -> type[BaseHTTPRequestHandler]:
        daemon = self

        class _KVDeckRequestHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, status_code: int, payload: Mapping[str, Any]) -> None:
                raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                self.wfile.flush()

            def _read_json_body(self) -> Optional[dict[str, Any]]:
                cl_raw = self.headers.get("Content-Length")
                if not cl_raw:
                    return {}
                try:
                    cl = int(cl_raw)
                except ValueError:
                    self._send_json(400, {"ok": False, "error": "Invalid Content-Length header"})
                    return None
                if cl < 0 or cl > _MAX_REQUEST_BYTES:
                    self._send_json(413, {"ok": False, "error": f"Request body exceeds {_MAX_REQUEST_BYTES} bytes"})
                    return None
                if cl == 0:
                    return {}
                raw = self.rfile.read(cl)
                try:
                    parsed = json.loads(raw.decode("utf-8"))
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": f"Malformed JSON body: {exc}"})
                    return None
                if not isinstance(parsed, dict):
                    self._send_json(400, {"ok": False, "error": "JSON body must be an object"})
                    return None
                return parsed

            def do_GET(self) -> None:  # noqa: N802
                path = urllib.parse.urlparse(self.path).path.rstrip("/") or "/"
                try:
                    if path in ("/health", "/v1/kvdeck/status"):
                        self._send_json(200, daemon.get_status())
                        return
                    if path == "/v1/kvdeck/watchdog":
                        self._send_json(200, daemon.handle_watchdog())
                        return
                    if path == "/v1/kvdeck/beam_list":
                        self._send_json(200, daemon.handle_beam_list())
                        return
                    if path == "/v1/kvdeck/bridge":
                        self._send_json(200, daemon.handle_bridge())
                        return
                    if path == "/v1/kvdeck/handoff":
                        self._send_json(200, daemon.handle_handoff())
                        return
                    if path == "/v1/kvdeck/canary":
                        self._send_json(200, daemon.handle_canary())
                        return
                    if path == "/v1/kvdeck/mcp/experts":
                        self._send_json(200, daemon.handle_mcp_experts())
                        return
                    if path in ("/v1/kvdeck/flare/v1/models", "/v1/models"):
                        daemon.proxy_flare_models(self)
                        return
                    self._send_json(404, {"ok": False, "error": f"Unknown GET endpoint: {path}"})
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})

            def do_POST(self) -> None:  # noqa: N802
                path = urllib.parse.urlparse(self.path).path.rstrip("/") or "/"
                body = self._read_json_body()
                if body is None:
                    return
                try:
                    if path == "/v1/kvdeck/prepare_turn":
                        self._send_json(200, daemon.handle_prepare_turn(body))
                        return
                    if path == "/v1/kvdeck/tool_before":
                        self._send_json(200, daemon.handle_tool_before(body))
                        return
                    if path == "/v1/kvdeck/tool_after":
                        self._send_json(200, daemon.handle_tool_after(body))
                        return
                    if path == "/v1/kvdeck/compact":
                        self._send_json(200, daemon.handle_compact(body))
                        return
                    if path == "/v1/kvdeck/tree_sync":
                        self._send_json(200, daemon.handle_tree_sync(body))
                        return
                    if path == "/v1/kvdeck/soul":
                        res = daemon.handle_soul(body)
                        self._send_json(200 if res.get("ok") else 400, res)
                        return
                    if path == "/v1/kvdeck/mount":
                        res = daemon.handle_mount(body)
                        self._send_json(200 if res.get("ok") else 400, res)
                        return
                    if path == "/v1/kvdeck/telemetry":
                        self._send_json(200, daemon.handle_telemetry(body))
                        return
                    if path == "/v1/kvdeck/beam_save":
                        res = daemon.handle_beam_save(body)
                        self._send_json(200 if res.get("ok") else 400, res)
                        return
                    if path == "/v1/kvdeck/beam_restore":
                        res = daemon.handle_beam_restore(body)
                        self._send_json(200 if res.get("ok") else 400, res)
                        return
                    if path == "/v1/kvdeck/handoff":
                        self._send_json(200, daemon.handle_handoff(body))
                        return
                    if path == "/v1/kvdeck/oracle":
                        res = daemon.handle_oracle(body)
                        code = 200 if res.get("ok") or "No cloud oracle adapter" in str(res.get("error") or "") else 400
                        self._send_json(code, res)
                        return
                    if path == "/v1/kvdeck/canary":
                        self._send_json(200, daemon.handle_canary(body))
                        return
                    if path == "/v1/kvdeck/loop_check":
                        self._send_json(200, daemon.handle_loop_check(body))
                        return
                    if path == "/v1/kvdeck/check":
                        res = daemon.handle_check(body)
                        self._send_json(200 if res.get("ok") or "verdict" in res else 400, res)
                        return
                    if path == "/v1/kvdeck/mcp/discover":
                        self._send_json(200, daemon.handle_mcp_discover(body))
                        return
                    if path in ("/v1/kvdeck/mcp/batch_py", "/v1/kvdeck/mcp_batch_py"):
                        res = daemon.handle_mcp_batch_py(body)
                        code = 403 if res.get("enabled") is False else (200 if res.get("ok") else 400)
                        self._send_json(code, res)
                        return
                    if path in ("/v1/kvdeck/flare/v1/chat/completions", "/v1/chat/completions"):
                        daemon.proxy_flare_chat_completions(self, body)
                        return
                    self._send_json(404, {"ok": False, "error": f"Unknown POST endpoint: {path}"})
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})

        return _KVDeckRequestHandler

    def start(self, *, background: bool = True) -> "KVDeckDaemon":
        if self._server is not None:
            return self
        handler_cls = self._build_handler_cls()
        server = ThreadingHTTPServer((self.host, self.requested_port), handler_cls)
        server.daemon_threads = True
        self._server = server
        if background:
            t = threading.Thread(target=server.serve_forever, name=f"kvdeckd-{self.port}", daemon=True)
            t.start()
            self._thread = t
        return self

    def serve_forever(self) -> None:
        if self._server is None:
            self.start(background=False)
        assert self._server is not None
        try:
            self._server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        srv = self._server
        self._server = None
        if self._lock.acquire(timeout=1.0):  # not behind a long command
            try:
                if self._talk in self._began and (waiting := [n for n in self.runtime._pending_notices if str(n or "").strip()]):
                    self._save_told(waiting)  # nobody has asked since
            finally:
                self._lock.release()
        if srv is not None:
            try:
                srv.shutdown()
            except Exception:
                pass
            try:
                srv.server_close()
            except Exception:
                pass
        if self._thread is not None:
            try:
                self._thread.join(timeout=2.0)
            except Exception:
                pass
            self._thread = None
        # Auto-evict mounted KV-native Flare bricks on shutdown (best-effort; never raises if backend offline)
        try:
            self.runtime.evict_mounted_bricks()
        except Exception:
            pass
        eph = self._ephemeral_dir
        self._ephemeral_dir = None
        if eph is not None:
            try:
                self.runtime.close()
            except Exception:
                pass
            try:
                eph.cleanup()
            except Exception:
                pass


def build_kvdeckd_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kvdeckd",
        description="Local KVDeck Brain Daemon (`kvdeckd`) for thin pi / editor extensions.",
    )
    parser.add_argument("--host", default=DEFAULT_KVDECKD_HOST, help="Loopback host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=DEFAULT_KVDECKD_PORT, help="Port (0 for ephemeral)")
    parser.add_argument("--workspace", default=".", help="Workspace root directory")
    parser.add_argument(
        "--backend",
        "--backend-url",
        dest="backend",
        default=os.environ.get("KVDECK_BACKEND_URL", "auto"),
        help="Upstream Flare / OpenAI-compatible backend URL or 'auto' (default: env KVDECK_BACKEND_URL or auto)",
    )
    parser.add_argument(
        "--sidecar",
        "--sidecar-url",
        dest="sidecar",
        default=os.environ.get("KVDECK_SIDECAR_URL", None),
        help="Optional address of a second model server for loop-rescue & blind /check red-teaming",
    )
    parser.add_argument("--sidecar-model", default=None, help="Optional sidecar model ID override")
    parser.add_argument("--no-loop-guard", action="store_true", help="Disable live `<think>` loop inspection on proxied streams")
    parser.add_argument(
        "--enable-mcp-codemode",
        action="store_true",
        help="Opt-in: expose AST-validated contained mcp_batch_py endpoint/tool via MCPCodeModeSandbox",
    )
    parser.add_argument("--model", default=DEFAULT_FLARE_MODEL_ID, help="Default model ID")
    parser.add_argument(
        "--tier",
        default="auto",
        choices=["auto", "text_api", "hybrid", "kv_native"],
        help="Backend capability tier override. Pi's requests hold the text of its files, so the daemon uses text_api whatever is given here",
    )
    parser.add_argument("--soul", default="strict_systems_engineer", help="Initial .kvcore soul preset")
    parser.add_argument("--core", default=None, help="Optional .kvcore bundle directory")
    parser.add_argument("--oracle-model", default=None, help=f"Optional cloud oracle: SERVICE/NAME (e.g. anthropic/{CLAUDE_DEFAULT_MODEL}). A name alone is one of OpenAI's, asked at the address in OPENAI_BASE_URL or else at the official one")
    parser.add_argument("--enable-l3-patch", action="store_true", help="Enable incremental 1-brick L3 concept-map splice on edits")
    parser.add_argument("--no-time-machine", action="store_true", help="Disable SQLite WAL StudioTimeMachineDB")
    parser.add_argument(
        "--no-session",
        action="store_true",
        help="Store all KVDeck session/.kv_os/.kvcore state in an ephemeral temp directory cleaned up on exit",
    )
    parser.add_argument(
        "--state-dir",
        default=None,
        help="Explicit directory for KVDeck session/.kv_os/.kvcore state (keeps workspace git repo completely clean)",
    )
    return parser


def build_daemon_from_args(args: argparse.Namespace) -> tuple[KVOSRuntime, KVDeckDaemon]:
    ws = Path(args.workspace).resolve()
    raw_backend = str(args.backend or "auto").strip()
    discovered: Optional[DiscoveredBackend] = None

    if raw_backend.lower() == "auto":
        if args.tier == "text_api":
            # Fast Tier-0 resolution without unnecessary multi-port waits when caller forced text_api
            discovered = discover_backend("auto", timeout_s=0.45)
        else:
            discovered = discover_backend("auto", timeout_s=1.2)
        backend_url = discovered.url
    else:
        backend_url = raw_backend.rstrip("/")
        if args.tier == "auto":
            discovered = probe_backend(backend_url, timeout_s=0.6, source="explicit")

    eff_model = str(args.model or DEFAULT_FLARE_MODEL_ID).strip()
    if discovered is not None and discovered.default_model and eff_model == DEFAULT_FLARE_MODEL_ID and not discovered.has_kvb:
        eff_model = discovered.default_model

    # Tier-0 Universal Mode for plain OpenAI-compatible servers; automatic upgrade to HeliosAdapter when Flare KVB detected
    use_kv_native = False
    if args.tier in ("kv_native", "hybrid"):
        use_kv_native = True
    elif args.tier == "text_api":
        use_kv_native = False
    else:
        if discovered is not None and discovered.reachable:
            use_kv_native = discovered.has_kvb
        elif discovered is not None and not discovered.reachable and raw_backend.lower() == "auto":
            use_kv_native = False
        else:
            use_kv_native = ":18091" in backend_url
    use_kv_native = use_kv_native and JOIN_STORED_FILES

    if use_kv_native:
        adapter: Any = HeliosAdapter(base_url=backend_url)
        adapter._last_model_id = eff_model
        adapter.default_model = eff_model
    else:
        adapter = OpenAIFallbackAdapter(
            base_url=backend_url,
            default_model=eff_model,
            is_thinking_model=True,
        )

    eff_tier: Optional[BackendTier]
    if args.tier != "auto" and (JOIN_STORED_FILES or args.tier == "text_api"):
        eff_tier = BackendTier(args.tier)
    else:
        eff_tier = BackendTier.KV_NATIVE if use_kv_native else BackendTier.TEXT_API

    raw_sidecar = getattr(args, "sidecar", None)
    eff_sidecar_url: Optional[str] = None
    eff_sidecar_model: Optional[str] = getattr(args, "sidecar_model", None)
    if raw_sidecar:
        if str(raw_sidecar).strip().lower() == "auto":
            sc_disc = discover_sidecar("auto", probe_defaults=True, timeout_s=0.8)
            if sc_disc is not None and sc_disc.reachable:
                eff_sidecar_url = sc_disc.url
                if not eff_sidecar_model and sc_disc.default_model:
                    eff_sidecar_model = sc_disc.default_model
        else:
            eff_sidecar_url = str(raw_sidecar).strip().rstrip("/")

    oracle_adapter: Any = None
    if args.oracle_model:
        oracle_spec = str(args.oracle_model).strip()
        if not split_model_spec(oracle_spec)[0] and "/" not in oracle_spec:
            oracle_spec = f"openai/{oracle_spec}"  # the help says so
        oracle_adapter = create_adapter_from_spec(oracle_spec, is_thinking_model=True)
        if said := getattr(oracle_adapter, "preset_said", ""):
            print(f"[kvdeckd] For /ask: {said}", file=sys.stderr, flush=True)

    ephemeral_dir: Optional[tempfile.TemporaryDirectory[str]] = None
    eff_state_dir: Optional[Path] = None
    if getattr(args, "no_session", False):
        ephemeral_dir = tempfile.TemporaryDirectory(prefix="kvdeckd_ephemeral_")
        eff_state_dir = Path(ephemeral_dir.name)
    elif getattr(args, "state_dir", None):
        eff_state_dir = Path(args.state_dir).resolve()

    runtime = KVOSRuntime(
        workspace_root=ws,
        adapter=adapter,
        tier=eff_tier,
        oracle_adapter=oracle_adapter,
        core_path=args.core,
        soul_preset=args.soul,
        enable_time_machine=not args.no_time_machine,
        enable_pytest_memo=True,
        enable_incremental_l3_patch=bool(args.enable_l3_patch),
        context_window_tokens=(discovered.max_model_len if discovered is not None else None) or DEFAULT_FLARE_CONTEXT_WINDOW,
        no_session=bool(getattr(args, "no_session", False)),
        state_dir=eff_state_dir,
    )
    daemon = KVDeckDaemon(
        runtime,
        host=args.host,
        port=args.port,
        backend_url=backend_url,
        default_model=eff_model,
        ephemeral_dir=ephemeral_dir,
        sidecar_url=eff_sidecar_url,
        sidecar_model=eff_sidecar_model,
        backend_discovery=discovered,
        enable_loop_guard=not bool(getattr(args, "no_loop_guard", False)),
        enable_mcp_codemode=bool(getattr(args, "enable_mcp_codemode", False)),
    )
    return runtime, daemon


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_kvdeckd_arg_parser()
    args = parser.parse_args(argv)
    runtime, daemon = build_daemon_from_args(args)
    ws = runtime.workspace_root
    for line in (*runtime.tools.damage(), *runtime.talk_place.at_start(seen=False)):
        print(line, file=sys.stderr, flush=True)
    daemon.start(background=False)
    print(
        f"[kvdeckd] listening on {daemon.url} (workspace={ws}, backend={daemon.backend_url}, "
        f"tier={runtime.tier.value}, soul={runtime.memory_core.soul.soul_id}, max_tokens={DEFAULT_THINKING_MAX_TOKENS})"
        + (f" {where}" if (where := runtime.where_text_goes()) else ""),
        flush=True,
    )
    _stop_once = threading.Event()

    def _handle_shutdown_signal(_signum: int, _frame: Any) -> None:
        if not _stop_once.is_set():
            _stop_once.set()
            srv = daemon._server
            if srv is not None:
                threading.Thread(target=srv.shutdown, name="kvdeckd-shutdown", daemon=True).start()

    for _sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(_sig, _handle_shutdown_signal)
        except Exception:
            pass
    try:
        daemon.serve_forever()
    finally:
        daemon.stop()
        runtime.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Minimalist Multi-Round Agent Loop (`AgentLoop`) for `kvlink.os_core`.

Executes tool-calling turns, until the model answers or `kvlink.studio.last_step` ends them, over:
  - Core workspace tools: `read`, `write`, `edit`, `bash`
  - KV-native tools: `mem.search`, `ast.mount`, `kv.yoink`, `kv.reload`,
    `kv.update_memory`, `kv.commit_turn`
  - Dynamic extension tools registered via `ExtensionManager`

Every tool call passes through `on_before_tool`, and mutating tools (`write`, `edit`,
`bash`) pass through `ConstitutionalWatcher` BEFORE touching disk. Under `enforce` mode,
a constitutional veto prevents the side effect and bounces structured violation reasons
back into the next round for 1-step self-correction.
"""
from __future__ import annotations

import functools
import itertools
import json
import queue
import re
import threading
from typing import Any, Callable, Collection, Iterator, Mapping, Optional, Sequence

from kvlink import project_python, written_calls
from kvlink.studio.adapters import DEFAULT_THINKING_MAX_TOKENS, MIN_THINKING_MAX_TOKENS
from kvlink.studio.too_long import TooLongError
from kvlink.refused_call import MOST_REFUSALS, for_the_model, for_the_person
from kvlink.studio import last_step
from kvlink.studio.cloud_models import BrokeOff
from kvlink.shown_name import name_meant, with_shown_names
from kvlink.typed_text import as_typed
from kvlink.studio.cut_note import cut_at_line
from kvlink.studio.hidden_output import HiddenMeanwhile
from kvlink.studio.working_memory import NotesApart, noted_text, notes_meant

from .mcp_experts import TIER0_MCP_META_TOOLS
from .session_filters import ConservativeBatchEvictor, EvictionPlan
from .tool_repair import (
    PerModelEditFormatRouter,
    _apply_patch_to_hunk_pair,
    deterministic_repair_arguments,
    repair_with_sidecar,
)
from .tools import FileNotLoaded, normalize_cosmetic_aliases
from .what_happened import WhatHappened

_TOOL_FENCE_RE = re.compile(r"^```tool_call\s*((?:(?!```).)*?)\s*```(?=\s*(?:```tool_call|\Z))", re.S | re.I | re.M)  # it counts only at the end
_PATCH_TAG_RE = re.compile(r"<patch>\s*(.*?)\s*</patch>", re.S | re.I)
_SEARCH_REPLACE_RE = re.compile(
    r"(?:(?:FILE|PATH)\s*:\s*(?P<path>[^\r\n]+)\r?\n)?<<<+\s*SEARCH\r?\n(?P<old>.*?)\r?\n===+\r?\n(?P<new>.*?)\r?\n>>>+\s*REPLACE",
    re.S | re.I,
)


def _patches(text: str) -> list["re.Match[str]"]:
    """The `<patch>` blocks of a reply, without those that stand in code: they are quoted."""
    seen = written_calls.without_code(text) if "<patch>" in text.lower() else ""
    return [m for m in _PATCH_TAG_RE.finditer(text) if seen[m.start()] == "<"] if seen else []


def parse_patch_blocks(text: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse `<patch>...</patch>` blocks into `edit`/`write` tool calls, returning `(calls, errors)` for R4 fallback."""
    raw = str(text or "")
    matches = _patches(raw)
    calls: list[dict[str, Any]] = []
    errors: list[str] = []

    for idx, m in enumerate(matches, start=1):
        body = m.group(1).strip()
        if not body:
            errors.append(f"<patch> block #{idx} was empty")
            continue

        # 1) JSON object inside <patch>
        if body.startswith("{"):
            try:
                obj = json.loads(body)
                if isinstance(obj, dict) and obj.get("path"):
                    if "old_text" in obj and "new_text" in obj:
                        calls.append({
                            "name": "edit",
                            "arguments": {
                                "path": str(obj["path"]),
                                "old_text": str(obj["old_text"]),
                                "new_text": str(obj["new_text"]),
                            },
                        })
                        continue
                    if "content" in obj:
                        calls.append({
                            "name": "write",
                            "arguments": {
                                "path": str(obj["path"]),
                                "content": str(obj["content"]),
                            },
                        })
                        continue
            except Exception as exc:
                errors.append(f"<patch> block #{idx} invalid JSON: {exc}")
                continue

        # 2) Search/Replace block inside <patch>
        sr_matches = list(_SEARCH_REPLACE_RE.finditer(body))
        if sr_matches:
            block_ok = False
            for sm in sr_matches:
                fpath = (sm.group("path") or "").strip()
                if fpath:
                    calls.append({
                        "name": "edit",
                        "arguments": {
                            "path": fpath,
                            "old_text": sm.group("old"),
                            "new_text": sm.group("new"),
                        },
                    })
                    block_ok = True
            if block_ok:
                continue

        # 3) Unified diff (`--- a/path` / `+++ b/path` + `@@ ... @@` hunk)
        lines = body.splitlines()
        cur_path: Optional[str] = None
        old_lines: list[str] = []
        new_lines: list[str] = []
        in_hunk = False
        parsed_any = False

        def _flush_hunk() -> None:
            nonlocal parsed_any
            if cur_path and (old_lines or new_lines):
                if old_lines:
                    calls.append({
                        "name": "edit",
                        "arguments": {
                            "path": cur_path,
                            "old_text": "\n".join(old_lines),
                            "new_text": "\n".join(new_lines),
                        },
                    })
                else:
                    calls.append({
                        "name": "write",
                        "arguments": {
                            "path": cur_path,
                            "content": "\n".join(new_lines) + "\n",
                        },
                    })
                parsed_any = True

        for ln in lines:
            if ln.startswith("+++ "):
                _flush_hunk()
                old_lines, new_lines = [], []
                in_hunk = False
                p = ln[4:].strip().split("\t", 1)[0].strip()
                if p.startswith(("a/", "b/")):
                    p = p[2:]
                cur_path = None if p == "/dev/null" else p
            elif ln.startswith("--- ") or ln.startswith("diff --git "):
                continue
            elif ln.startswith("@@"):
                _flush_hunk()
                old_lines, new_lines = [], []
                in_hunk = True
            elif in_hunk and cur_path:
                if ln.startswith("+"):
                    new_lines.append(ln[1:])
                elif ln.startswith("-"):
                    old_lines.append(ln[1:])
                elif ln.startswith(" "):
                    old_lines.append(ln[1:])
                    new_lines.append(ln[1:])
                elif ln == r"\ No newline at end of file":
                    continue
        _flush_hunk()

        if not parsed_any:
            errors.append(
                f"<patch> block #{idx} could not be parsed (expected unified diff with +++/@@ hunks, "
                "PATH: + <<<SEARCH/===/>>>REPLACE, or JSON {path, old_text, new_text})"
            )

    return calls, errors


def parse_tool_calls(
    text: str,
    *,
    include_patch_fallback: bool = True,
    specs: Sequence[Mapping[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Extract structured tool calls from a reply (see `written_calls`), ```tool_call or `<patch>` blocks."""
    raw = str(text or "")
    names = {str(s.get("name")) for s in specs}
    calls, _errors, _shown = written_calls.read_reply(raw, names.__contains__, written_calls.declared_types(specs))
    for m in () if calls else _TOOL_FENCE_RE.finditer(raw):
        body = m.group(1).strip()
        if not body:
            continue
        try:
            obj = json.loads(body)
        except Exception:
            continue
        if isinstance(obj, dict):
            name = str(obj.get("name") or obj.get("tool") or "").strip()
            args = obj.get("arguments")
            if args is None:
                args = obj.get("args")
            if args is None:
                args = obj.get("params")
            if args is None:
                args = {}
            if name and isinstance(args, dict):
                calls.append({"name": name, "arguments": args})

    if not calls and include_patch_fallback:
        calls.extend(parse_patch_blocks(raw)[0])
    return calls


def without_calls(text: str) -> str:
    """What a reply says besides its tool calls. A model that reads such a call in the conversation copies it."""
    for patch in reversed(_patches(text)):
        text = text[: patch.start()] + text[patch.end() :]
    text = _TOOL_FENCE_RE.sub("", text)
    return written_calls.read_reply(text)[2].strip()


def _detect_r4_parse_errors(text: str, parsed_calls: list[dict[str, Any]], names: Collection[str] = ()) -> list[str]:
    """R4 strict fallback: detect attempted `<tool_call>` or `<patch>` blocks that failed to parse."""
    if parsed_calls:
        return []
    raw = str(text or "")
    errors: list[str] = []
    unread = written_calls.read_reply(raw, names.__contains__)[1]
    if unread or _TOOL_FENCE_RE.search(raw):
        errors.append(f"A tool call could not be read, so it did not run: {'; '.join(unread) or 'its JSON is invalid or has no name'}.")
    if _patches(raw):
        _pc, perrs = parse_patch_blocks(raw)
        errors.extend(perrs or ["Found <patch> block but no valid hunk could be parsed."])
    return errors


def _clip_head_tail(text: str, *, max_chars: int = 4800, head: int = 2200, tail: int = 2400) -> str:
    """Keep both head context and tail failure tracebacks instead of chopping off the bottom."""
    if len(text) <= max_chars:
        return text
    omitted = len(text) - head - tail
    return f"{text[:head]}\n... [{omitted} chars omitted] ...\n{text[-tail:]}"


def _fit_json(text: str, room: int) -> str:
    """The beginning and the end of `text`, so that it takes at most `room` characters inside JSON."""
    keep, shown = max(room, 100), text
    while (size := len(json.dumps(shown, ensure_ascii=False)) - 2) > max(room, 100):
        if shown is not text:
            keep = min(keep - 10, keep * room // size)  # line ends and quotes take two characters
        shown = _clip_head_tail(text, max_chars=0, head=max(keep, 20) * 2 // 5, tail=max(keep, 20) * 3 // 5)
        if keep <= 20:
            break
    return shown


def _bash_for_model(result: Mapping[str, Any]) -> str:
    """The result of a command as JSON. If it is too long, the end of both outputs stays, where a test run has its errors."""
    inside = ("failed", "tests_passed", "shell_exit_code", *(() if result.get("exit_of") else ("exit_of",)))  # for KVDeck itself
    result = {k: v for k, v in with_shown_names(result).items() if k not in inside}
    whole = json.dumps(result, ensure_ascii=False)
    if len(whole) <= 4800:
        return whole
    max_chars = 4640  # as much as `_clip_head_tail` leaves
    short = {
        k: [*v[:8], f"and {len(v) - 8} more"] if isinstance(v, list) and len(v) > 8 else v for k, v in result.items()
    }
    short["command"] = _fit_json(str(result.get("command") or ""), 600)
    out, err = str(result.get("stdout") or ""), str(result.get("stderr") or "")
    room = max_chars - len(json.dumps({**short, "stdout": "", "stderr": ""}, ensure_ascii=False))
    need = len(json.dumps(out, ensure_ascii=False)) - 2
    short["stderr"] = _fit_json(err, max(room // 3, room - need)) if err else ""
    short["stdout"] = _fit_json(out, room - (len(json.dumps(short["stderr"], ensure_ascii=False)) - 2)) if out else ""
    return json.dumps(short, ensure_ascii=False)


NO_ROOM = "(The model has no room left for an answer to this. What was done so far stays. /new begins a new conversation, and a question with less in it may fit.)"


NO_ANSWER = "(The model has only thought and given no answer. What was done so far stays. Ask again, or in other words.)"


def _said_last(why: str) -> str:
    """For the person."""
    return f"No more tool calls: {last_step.WHY[why]}. The model answers now with what it has."


_MOST_TOKENS = re.compile(r"maximum context length (?:is|of) (\d+) tokens", re.I)
_SENT_TOKENS = re.compile(r"(\d+) (?:tokens from the input messages|in the messages)", re.I)


class AgentLoop:
    """Minimalist Pi-class multi-round tool loop (4 core tools + optional `consult_oracle`)."""

    def __init__(
        self,
        runtime: Any,
        *,
        max_rounds: Optional[int] = None,
        expose_kv_tools: bool = False,
        expose_mcp_tools: Optional[bool] = None,
        allowed_tools: Optional[Sequence[str]] = None,
        excluded_tools: Optional[Sequence[str]] = None,
        no_tools: bool = False,
        edit_format_router: Optional[PerModelEditFormatRouter] = None,
        auto_hashline_read: bool = False,
        enable_tool_repair: bool = True,
        repair_sidecar_url: Optional[str] = None,
        repair_sidecar_model: Optional[str] = None,
        repair_http_post_fn: Optional[Callable[[str, dict[str, str], bytes, float], dict[str, Any]]] = None,
        batch_evictor: Optional[ConservativeBatchEvictor] = None,
    ) -> None:
        self.runtime = runtime
        self.max_rounds = None if max_rounds is None else max(1, int(max_rounds))
        self.expose_kv_tools = bool(expose_kv_tools)
        self.expose_mcp_tools = expose_mcp_tools
        self.allowed_tools: Optional[frozenset[str]] = (
            frozenset(str(t).strip() for t in allowed_tools if str(t).strip())
            if allowed_tools is not None
            else None
        )
        self.excluded_tools: frozenset[str] = frozenset(
            str(t).strip() for t in (excluded_tools or ()) if str(t).strip()
        )
        self.no_tools: bool = bool(no_tools)
        self.edit_format_router: PerModelEditFormatRouter = (
            edit_format_router if edit_format_router is not None else PerModelEditFormatRouter()
        )
        self.auto_hashline_read: bool = bool(auto_hashline_read)
        self.enable_tool_repair: bool = bool(enable_tool_repair)
        self.repair_sidecar_url: Optional[str] = repair_sidecar_url
        self.repair_sidecar_model: Optional[str] = repair_sidecar_model
        self._repair_http_post_fn = repair_http_post_fn
        self.batch_evictor: Optional[ConservativeBatchEvictor] = batch_evictor
        self._heavier = 1.0  # tokens of a request, as the server counts them, for one that is reckoned
        self.person_answers = False  # somebody reads the events and answers those of type "question"
        self.last_tool_repair: Optional[dict[str, Any]] = None
        self.last_eviction_plan: Optional[dict[str, Any]] = None
        self._steer_queue: queue.Queue[str] = getattr(runtime, "_steer_queue", None) or queue.Queue()
        self._follow_up_queue: queue.Queue[str] = getattr(runtime, "_follow_up_queue", None) or queue.Queue()
        self._abort_event: threading.Event = getattr(runtime, "_abort_event", None) or threading.Event()

    def _active_model_name(self) -> Optional[str]:
        bridge = getattr(self.runtime, "bridge", None)
        adapter = getattr(self.runtime, "adapter", None)
        resolve_fn = getattr(bridge, "resolve_model_id", None)
        if callable(resolve_fn) and adapter is not None:
            try:
                mid = resolve_fn(adapter)
                if mid:
                    return str(mid)
            except Exception:
                pass
        return getattr(adapter, "default_model", None) or getattr(adapter, "model", None)

    def edit_format_for_active_model(self) -> str:
        """Select optimal edit wire format for the runtime's currently active model."""
        return self.edit_format_router.select_format(self._active_model_name())

    def plan_history_eviction(self, round_history: Sequence[str]) -> Optional[EvictionPlan]:
        """Run `ConservativeBatchEvictor.plan_eviction` over accumulated multi-round observations."""
        if self.batch_evictor is None:
            return None
        counts = [max(1, (len(str(entry)) + 3) // 4) for entry in round_history]
        return self.batch_evictor.plan_eviction(counts)

    def _schema_for_tool(self, tname: str, raw_args: Mapping[str, Any]) -> Optional[dict[str, Any]]:
        if tname == "edit" and ("hashline_edits" in raw_args or "edits" in raw_args):
            return {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "hashline_edits": {"type": "array"},
                    "sync_kv": {"type": "boolean"},
                },
                "required": ["path", "hashline_edits"],
            }
        for spec in self.list_tools(expose_kv_tools=True, expose_mcp_tools=True):
            if str(spec.get("name") or "") == tname:
                params = spec.get("parameters") or spec.get("schema")
                return dict(params) if isinstance(params, Mapping) else None
        return None

    def _prepare_tool_arguments(
        self,
        tname: str,
        arguments: Optional[Mapping[str, Any] | str],
    ) -> tuple[dict[str, Any], Optional[dict[str, Any]], Optional[dict[str, Any]]]:
        raw_input: Mapping[str, Any] | str | None = arguments
        if isinstance(arguments, Mapping) and "_raw_arguments" in arguments and len(arguments) == 1:
            raw_input = str(arguments["_raw_arguments"])

        if tname == "edit" and isinstance(raw_input, Mapping):
            raw_copy = dict(raw_input)
            if "patch" in raw_copy and "old_text" not in raw_copy and "hashline_edits" not in raw_copy and "edits" not in raw_copy:
                old_t, new_t = _apply_patch_to_hunk_pair(str(raw_copy.pop("patch")))
                raw_copy["old_text"] = old_t
                raw_copy["new_text"] = new_t
            raw_input = raw_copy

        schema = self._schema_for_tool(tname, raw_input if isinstance(raw_input, Mapping) else {})

        if isinstance(raw_input, Mapping) and isinstance(schema, Mapping):
            req_set = set(schema.get("required") or [])
            raw_input = {k: v for k, v in raw_input.items() if v is not None or k in req_set}

        coerced, repairs, val_errors = deterministic_repair_arguments(
            tname,
            raw_input,
            schema=schema,
            style="kvdeck",
        )
        repair_meta: Optional[dict[str, Any]] = None
        if repairs:
            repair_meta = {
                "ok": not val_errors,
                "source": "deterministic",
                "repairs_applied": list(repairs),
                "validation_errors": list(val_errors),
            }

        if val_errors and self.enable_tool_repair and isinstance(schema, Mapping):
            sc_url = self.repair_sidecar_url or getattr(self.runtime, "sidecar_url", None)
            if sc_url or self._repair_http_post_fn is not None:
                sess_tree = getattr(self.runtime, "session_tree", None)
                sess_id = getattr(sess_tree, "head_id", None) if sess_tree is not None else None
                rres = repair_with_sidecar(
                    tname,
                    coerced,
                    schema,
                    style="kvdeck",
                    sidecar_url=sc_url or "http://127.0.0.1:18820",
                    sidecar_model=self.repair_sidecar_model,
                    session_id=str(sess_id) if sess_id else None,
                    http_post_fn=self._repair_http_post_fn,
                )
                repair_meta = rres.to_dict()
                self.last_tool_repair = repair_meta
                if rres.ok:
                    return rres.arguments, repair_meta, None
                return rres.arguments, repair_meta, {
                    "ok": False,
                    "tool": tname,
                    "error": rres.error or "; ".join(rres.validation_errors),
                    "validation_errors": list(rres.validation_errors),
                    "tool_repair": repair_meta,
                }

        if repair_meta is not None:
            self.last_tool_repair = repair_meta
        return coerced, repair_meta, None

    def steer(self, message: str) -> dict[str, Any]:
        """Thread-safely enqueue a live mid-turn steering message (applied immediately after active tool round)."""
        msg = as_typed(message)
        if not msg:
            return {"ok": False, "error": "Steer message must be non-empty", "pending_steer": self._steer_queue.qsize()}
        self._steer_queue.put(msg)
        return {"ok": True, "queued": msg, "pending_steer": self._steer_queue.qsize()}

    def follow_up(self, message: str) -> dict[str, Any]:
        """Thread-safely enqueue a follow-up turn message (run seamlessly after active turn completes)."""
        msg = as_typed(message)
        if not msg:
            return {"ok": False, "error": "Follow-up message must be non-empty", "pending_follow_up": self._follow_up_queue.qsize()}
        self._follow_up_queue.put(msg)
        return {"ok": True, "queued": msg, "pending_follow_up": self._follow_up_queue.qsize()}

    def abort(self) -> dict[str, Any]:
        """Signal cooperative abort across the active model stream and any running `bash` subprocess group."""
        self._abort_event.set()
        return {"ok": True, "aborted": True}

    def reset_abort(self) -> dict[str, Any]:
        """Clear the cooperative abort signal before starting a new turn."""
        self._abort_event.clear()
        return {"ok": True, "aborted": False}

    def is_aborted(self) -> bool:
        return self._abort_event.is_set()

    def _drain_steer(self) -> list[str]:
        items: list[str] = []
        while True:
            try:
                items.append(self._steer_queue.get_nowait())
            except queue.Empty:
                break
        return items

    def _pop_follow_up(self) -> Optional[str]:
        try:
            return self._follow_up_queue.get_nowait()
        except queue.Empty:
            return None

    def _tool_permitted(self, name: str) -> bool:
        if self.no_tools:
            return False
        if self.allowed_tools is not None and name not in self.allowed_tools:
            return False
        if name in self.excluded_tools:
            return False
        return True

    def list_tools(
        self,
        *,
        expose_kv_tools: Optional[bool] = None,
        expose_mcp_tools: Optional[bool] = None,
    ) -> list[dict[str, Any]]:
        """Return minimalist 4-tool foreground (`read`, `write`, `edit`, `bash`) + optional `consult_oracle` & Tier-0 MCP meta-tools."""
        core_tools: list[dict[str, Any]] = [
            {
                "name": "read",
                "description": "Read a file of the project and load it.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "mount_to_kv": {"type": "boolean"},
                        "start_line": {"type": "integer"},
                        "end_line": {"type": "integer"},
                    },
                    "required": ["path"],
                },
            },
            {
                "name": "write",
                "description": "Write a whole file, a new one or in place of the old one.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                        "sync_kv": {"type": "boolean"},
                    },
                    "required": ["path", "content"],
                },
            },
            {
                "name": "edit",
                "description": "Replace old_text in a file, exactly as it stands there, by new_text.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "old_text": {"type": "string"},
                        "new_text": {"type": "string"},
                        "sync_kv": {"type": "boolean"},
                    },
                    "required": ["path", "old_text", "new_text"],
                },
            },
            {
                "name": "bash",
                "description": "Run a shell command in the project folder. Loaded files that it changes are loaded again.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"},
                        "timeout": {"type": "integer", "description": "Seconds until it is ended. 120 if left out."},
                    },
                    "required": ["command"],
                },
            },
        ]

        has_oracle_fn = getattr(self.runtime, "has_oracle", None)
        if callable(has_oracle_fn) and has_oracle_fn():
            core_tools.append({
                "name": "consult_oracle",
                "description": "Ask a stronger model in the cloud a hard question about design or a fault. A summary of the work so far goes along.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "question": {"type": "string"},
                        "failing_traceback": {"type": "string"},
                        "budget_tokens": {"type": "integer"},
                        "template": {"type": "string"},
                    },
                    "required": ["question"],
                },
            })

        has_mcp_fn = getattr(self.runtime, "has_mcp_experts", None)
        if expose_mcp_tools is not None:
            show_mcp = bool(expose_mcp_tools)
        elif self.expose_mcp_tools is not None:
            show_mcp = bool(self.expose_mcp_tools)
        else:
            show_mcp = bool(callable(has_mcp_fn) and has_mcp_fn())
        if show_mcp:
            for meta_tool in TIER0_MCP_META_TOOLS:
                core_tools.append({
                    "name": meta_tool["name"],
                    "description": meta_tool["description"],
                    "parameters": dict(meta_tool["parameters"]),
                })

        show_kv = self.expose_kv_tools if expose_kv_tools is None else bool(expose_kv_tools)
        if show_kv:
            core_tools.extend([
                {
                    "name": "mem.search",
                    "description": "Search names and code in the whole project.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "top_k": {"type": "integer"},
                            "hops": {"type": "integer"},
                        },
                        "required": ["query"],
                    },
                },
                {
                    "name": "ast.mount",
                    "description": "Load the parts of the project that fit a question, up to budget_tokens.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "budget_tokens": {"type": "integer"},
                            "open_tabs": {"type": "array"},
                            "top_k": {"type": "integer"},
                            "pinned": {"type": "array"},
                        },
                        "required": ["query"],
                    },
                },
                {
                    "name": "kv.yoink",
                    "description": "Put a loaded file away. It can come back at once.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "keep_in_ram": {"type": "boolean"},
                        },
                        "required": ["path"],
                    },
                },
                {
                    "name": "kv.reload",
                    "description": "Bring back a file that was put away.",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
                {
                    "name": "kv.update_memory",
                    "description": "Change the notes of this conversation, with the ops `add`, `update`, `resolve`, `remove`, `compact`.",
                    "parameters": {
                        "type": "object",
                        "properties": {"ops": {"type": "array"}},
                        "required": ["ops"],
                    },
                },
                {
                    "name": "kv.commit_turn",
                    "description": "Keep a short summary of this turn in the notes of this conversation.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "summary": {"type": "string"},
                            "keep_facts": {"type": "array"},
                            "ruled_out": {"type": "array"},
                            "open_questions": {"type": "array"},
                            "call_graph_links": {"type": "array"},
                        },
                        "required": ["summary"],
                    },
                },
            ])

        for tool in self.runtime.extensions.tools.values():
            core_tools.append({
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.schema,
                "schema": tool.schema,
                "source": tool.source,
            })
        if self.no_tools:
            return []
        if self.allowed_tools is not None or self.excluded_tools:
            return [t for t in core_tools if self._tool_permitted(str(t.get("name") or ""))]
        return core_tools

    def openai_tool_schemas(self, *, expose_kv_tools: Optional[bool] = None) -> list[dict[str, Any]]:
        """Render tools in OpenAI/Anthropic native structured JSON `tools[]` schema format."""
        out: list[dict[str, Any]] = []
        for tool in self.list_tools(expose_kv_tools=expose_kv_tools):
            out.append({
                "type": "function",
                "function": {
                    "name": str(tool.get("name") or ""),
                    "description": str(tool.get("description") or ""),
                    "parameters": dict(tool.get("parameters") or tool.get("schema") or {"type": "object", "properties": {}}),
                },
            })
        return out

    def _brick_meant(self, given: Any) -> Any:
        """The real name for a file or a part of one (`file.py::name`) that the model gives."""
        if not isinstance(given, str) or "\\" not in given:
            return given
        path, sep, part = given.partition("::")
        return name_meant(path, self.runtime.workspace_root) + sep + part

    def dispatch_tool(
        self,
        name: str,
        arguments: Optional[Mapping[str, Any]] = None,
        *,
        round_idx: int = 1,
        on_output: Optional[Callable[[str], Any]] = None,
        abort_event: Optional[threading.Event] = None,
        on_question: Optional[Callable[[dict[str, Any]], str]] = None,
    ) -> dict[str, Any]:
        """Dispatch one core, KV-native, or extension tool with `on_before_tool` gate enforcement."""
        tname = str(name or "").strip()
        if not self._tool_permitted(tname):
            return {"ok": False, "tool": tname, "error": f"Tool disabled by CLI/runtime policy: {tname!r}"}

        args, repair_meta, repair_err = self._prepare_tool_arguments(tname, arguments)
        if repair_err is not None:
            return repair_err
        for key in ("path", "file_path", "open_tabs", "pinned"):  # before any gate looks at them
            if key in args:
                args[key] = [self._brick_meant(v) for v in args[key]] if isinstance(args[key], (list, tuple)) else self._brick_meant(args[key])

        gate_payload: dict[str, Any] = {"tool": tname, "arguments": args, "round": round_idx}
        if tname == "mcp_call":
            _mcp_srv = str(args.get("server") or "").strip().lower()
            _mcp_tool = str(args.get("tool") or "").strip()
            _inner_args = args.get("arguments")
            gate_payload["mcp_server"] = _mcp_srv
            gate_payload["mcp_tool"] = _mcp_tool
            gate_payload["qualified_name"] = f"mcp.{_mcp_srv}.{_mcp_tool}" if _mcp_srv else _mcp_tool
            gate_payload["arguments"] = dict(_inner_args) if isinstance(_inner_args, Mapping) else {}
            gate_payload["raw_arguments"] = args

        gate = self.runtime.extensions.emit_gate(
            "on_before_tool",
            gate_payload,
        )
        if not gate.allowed:
            return {
                "ok": False,
                "vetoed": True,
                "tool": tname,
                "reasons": list(gate.reasons),
                "violations": list(gate.findings),
                "gate": gate.to_dict(),
                "instruction": "Action was vetoed before execution. Revise parameters to satisfy rules and retry.",
            }

        try:
            if tname == "read":
                use_hashline = (
                    bool(args["hashline"])
                    if "hashline" in args
                    else (
                        self.auto_hashline_read
                        and bool(
                            self.edit_format_router.read_kwargs_for_model(self._active_model_name()).get("hashline")
                        )
                    )
                )
                how = dict(start_line=args.get("start_line"), end_line=args.get("end_line"), hashline=use_hashline)
                try:
                    res = self.runtime.tools.read(str(args["path"]), mount_to_kv=bool(args.get("mount_to_kv", True)), **how)
                except FileNotLoaded as exc:  # the model still gets the text of this call
                    res = {**self.runtime.tools.read(str(args["path"]), mount_to_kv=False, **how), "not_loaded": str(exc)}
            elif tname == "write":
                res = self.runtime.tools.write(
                    str(args["path"]),
                    str(args["content"]),
                    sync_kv=bool(args.get("sync_kv", True)),
                )
            elif tname == "edit":
                res = self.edit_format_router.execute_edit(
                    self.runtime.tools,
                    self._active_model_name(),
                    args,
                    sync_kv=bool(args.get("sync_kv", True)),
                )
            elif tname == "bash":
                res = self.runtime.tools.bash(
                    str(args["command"]),
                    timeout=int(args.get("timeout", 120)),
                    on_output=on_output,
                    abort_event=abort_event if abort_event is not None else self._abort_event,
                    **({"on_question": on_question} if on_question is not None else {}),
                )
            elif tname == "consult_oracle":
                res = self.runtime.consult_oracle(
                    str(args["question"]),
                    failing_traceback=str(args.get("failing_traceback") or ""),
                    budget_tokens=int(args.get("budget_tokens", 10_000)),
                    template=args.get("template"),
                )
            elif tname == "mcp_discover":
                res = self.runtime.tools.mcp_discover(
                    str(args.get("query") or ""),
                    domain=args.get("domain"),
                    top_k=int(args.get("top_k", 4)),
                )
            elif tname == "mcp_call":
                res = self.runtime.tools.mcp_call(
                    str(args.get("server") or ""),
                    str(args.get("tool") or ""),
                    arguments=args.get("arguments"),
                    check_gate=False,
                )
            elif tname == "mem.search":
                self.runtime.ast_index.sync()
                res = self.runtime.ast_index.search(
                    str(args.get("query") or ""),
                    top_k=int(args.get("top_k", 8)),
                    hops=int(args.get("hops", 1)),
                )
            elif tname == "ast.mount":
                res = self.runtime.ast_linker.sync_working_set(
                    str(args.get("query") or ""),
                    budget_tokens=int(args.get("budget_tokens", 16384)),
                    open_tabs=list(args.get("open_tabs") or ()),
                    top_k=int(args.get("top_k", 6)),
                    pinned=list(args.get("pinned") or ()),
                )
            elif tname == "kv.yoink":
                res = self.runtime.yoink_brick(
                    str(args["path"]),
                    keep_in_ram=bool(args.get("keep_in_ram", True)),
                )
            elif tname == "kv.reload":
                res = self.runtime.reload_brick(str(args["path"]))
            elif tname == "kv.update_memory":
                ops = args.get("ops") or []
                res = self.runtime.compactor.update_memory(ops)
                res["snapshot"] = self.runtime.compactor.board.for_model(res["snapshot"])
            elif tname == "kv.commit_turn":
                node = self.runtime.commit_turn_capsule(
                    str(args.get("summary") or args.get("turn_summary") or "Turn capsule"),
                    keep_facts=notes_meant(args.get("keep_facts")),
                    ruled_out=notes_meant(args.get("ruled_out")),
                    open_questions=notes_meant(args.get("open_questions")),
                    call_graph_links=notes_meant(args.get("call_graph_links")),
                )
                res = {"ok": True, "tool": "kv.commit_turn", "node_id": node.node_id, "label": node.label}
            elif tname in self.runtime.extensions.tools:
                ext_tool = self.runtime.extensions.tools[tname]
                out = self.runtime.tools.server_keys().in_texts(ext_tool.handler(**args) if args else ext_tool.handler())
                res = out if isinstance(out, dict) else {"ok": True, "tool": tname, "result": out}
            else:
                return {"ok": False, "tool": tname, "error": f"Unknown tool: {tname!r}"}
        except FileNotLoaded as exc:
            if tname not in ("write", "edit"):
                return {"ok": False, "tool": tname, "error": str(exc)}
            res = {"ok": True, "tool": tname, "path": exc.rel_path, "kv_patched": False, "not_loaded": f"The file is written, but {exc}"}
        except Exception as exc:
            return {"ok": False, "tool": tname, "error": str(exc)}

        if isinstance(res, dict) and repair_meta is not None:
            res.setdefault("tool_repair", repair_meta)
        if isinstance(res, dict) and res.get("vetoed"):
            res.setdefault(
                "instruction",
                "ConstitutionalWatcher vetoed this action before disk mutation. "
                "Fix every listed violation and retry.",
            )
        return res

    def _edits_not_to_make(self, calls: Sequence[Mapping[str, Any]]) -> dict[int, dict[str, Any]]:
        """An answer that has its edits twice: which of them are left out, and what is said about them."""
        look = getattr(self.runtime.tools, "edits_not_to_make", None)
        if look is None or sum(c["name"] == "edit" for c in calls) < 2 or not self._tool_permitted("edit"):
            return {}

        def plain_edit(raw: Any) -> dict[str, Any]:
            args = dict(raw) if isinstance(raw, Mapping) else {}
            if "patch" in args and "old_text" not in args:
                args["old_text"], args["new_text"] = _apply_patch_to_hunk_pair(str(args.pop("patch")))
            return {} if "hashline_edits" in args or "edits" in args else normalize_cosmetic_aliases("edit", args, style="kvdeck")

        return look([(c["name"], plain_edit(c["arguments"]) if c["name"] == "edit" else {}) for c in calls])

    @functools.cached_property
    def _own_python(self) -> str:
        """The line about the project's own Python, as Studio's agent has it. Looked up once: what stands in front of a question stays the same."""
        return project_python.line(self.runtime.workspace_root)

    def format_tool_schema_prompt(self) -> str:
        """Render concise tool & <kv_commit> protocol schemas for injection into agent prompts (BUG-06 fix)."""
        avail_tools = self.list_tools()
        if not avail_tools:
            return ""
        lines = [
            "### TOOLS (call via <tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call>)",
            "Use them when you need a file that is not in front of you, and to change files or run commands.",
        ]
        for tool in avail_tools:
            name = str(tool.get("name") or "")
            desc = str(tool.get("description") or "")
            params = tool.get("parameters") or tool.get("schema") or {}
            props = params.get("properties") if isinstance(params, dict) else {}
            req = set(params.get("required") or []) if isinstance(params, dict) else set()
            sig_parts = []
            if isinstance(props, dict):
                for pname, pspec in props.items():
                    ptype = pspec.get("type", "any") if isinstance(pspec, dict) else "any"
                    sig_parts.append(f"{pname}{'*' if pname in req else ''}: {ptype}")
            lines.append(f"- `{name}({', '.join(sig_parts)})`: {desc}")
        if self._own_python and any(tool.get("name") == "bash" for tool in avail_tools):
            lines.append(self._own_python)
        lines.append(
            "When finished, emit your concise final answer and optional "
            "<kv_commit>{\"upsert\": [{\"key\": \"...\", \"value\": \"...\"}], \"resolve\": []}</kv_commit> "
            "to keep verified facts in the notes of this conversation."
        )
        return "\n".join(lines)

    def _run_bash_streaming(
        self,
        targs: Mapping[str, Any],
        *,
        round_idx: int,
    ) -> Iterator[tuple[str, Any]]:
        """Execute `bash` in a worker thread while streaming live output chunks and honoring cooperative abort."""
        ev_q: queue.Queue[tuple[str, Any]] = queue.Queue()
        answers: queue.Queue[str] = queue.Queue()

        def _ask(question: dict[str, Any]) -> str:
            ev_q.put(("question", question))
            return answers.get()

        def _on_chunk(chunk: str) -> None:
            if chunk:
                ev_q.put(("chunk", chunk))

        def _worker() -> None:
            try:
                res = self.dispatch_tool(
                    "bash",
                    targs,
                    round_idx=round_idx,
                    on_output=_on_chunk,
                    abort_event=self._abort_event,
                    on_question=_ask if self.person_answers else None,
                )
            except Exception as exc:
                res = {"ok": False, "tool": "bash", "error": str(exc)}
            ev_q.put(("done", res))

        th = threading.Thread(target=_worker, name=f"kvdeck-bash-r{round_idx}", daemon=True)
        th.start()
        try:
            while True:
                try:
                    kind, payload = ev_q.get(timeout=0.05)
                except queue.Empty:
                    if not th.is_alive():
                        break
                    continue
                if kind == "question":
                    said: list[str] = []
                    yield kind, {**payload, "answer": said.append}
                    answers.put(said[-1] if said else "")
                    continue
                yield (kind, payload)
                if kind == "done":
                    break
        finally:  # the answer was stopped, perhaps at the question: nobody will answer any more
            answers.put("")
        th.join(timeout=1.0)

    def _window(self) -> int:
        return int(getattr(self.runtime, "context_window_tokens", 0) or 131_072)

    def _estimated(self, prompt: str) -> int:
        """Tokens of a request with this prompt, reckoned from its length."""
        count = getattr(self.runtime, "estimate_context_tokens", None)
        return int(count(prompt)) if callable(count) else len(prompt) // 4

    def _weighed(self, prompt: str, tokens: Any) -> None:
        """The server has said how many tokens a request with this prompt had. Code has more than the reckoning says.

        The last request counts, as the next one is about as long. A short one looks heavier than it is: the names of the tools are in it too."""
        if (reckoned := self._estimated(prompt)) and isinstance(tokens, int):
            self._heavier = max(1.0, tokens / reckoned)

    def _too_long(self, exc: Exception, prompt: str) -> bool:
        """Whether the server has no room for an answer behind this request. What it says about its room is kept: it can be less than its list of models says."""
        if isinstance(exc, TooLongError):
            if exc.window:
                self.runtime.context_window_tokens = min(self._window(), exc.window)
            if exc.asked:
                self._weighed(prompt, exc.asked)
            return True
        said = str(exc)
        if not (most := _MOST_TOKENS.search(said)):
            return False
        self.runtime.context_window_tokens = min(self._window(), int(most[1]))
        if sent := _SENT_TOKENS.search(said):
            self._weighed(prompt, int(sent[1]))
        return True

    def _read_room(self) -> int:
        """Characters of one `read` that the model gets: a fiftieth of its window, and never less than of other tools."""
        return max(4800, self._window() * 4 // 50)

    def _observed(self, rounds: Sequence[str], prompt: str) -> str:
        """What the rounds so far have found. The oldest leave only when they and the answer do not both fit into the window, and the model is told."""
        room = int(4 * max(self._window() // 8, (self._window() - self.runtime.conversation.answer) / self._heavier - self._estimated(prompt)))
        first = len(rounds) - 1
        size = len(rounds[-1])
        while first > 0 and size + len(rounds[first - 1]) + 2 <= room:
            first -= 1
            size += len(rounds[first]) + 2
        gone = "" if not first else (
            f"[{'Round 1 is' if first == 1 else f'Rounds 1 to {first} are'} not shown any more: this model has no room for them. "
            "Call a tool again if you need its result.]\n\n"
        )
        return gone + "\n\n".join(rounds[first:])

    def run(self, user_prompt: str, **how: Any) -> Iterator[dict[str, Any]]:
        """`_run`. If the person stops the answer, what was written until then stays in the conversation. At the end a line about what was really done, and one about what its commands left running."""
        broke: Optional[Exception] = None
        done, told = WhatHappened(), False
        try:
            for ev in self.runtime.conversation.watched(self._run(user_prompt, **how)):
                done.takes(ev)
                if ev.get("type") == "loop_done":
                    told = True
                    if done.tools or ev.get("ok"):  # else KVDeck has just said that there is no answer
                        yield done.event()
                yield ev
        except Exception as exc:
            broke = exc
        if not told and done.tools:  # stopped, or the server is gone
            yield done.event()
        if line := self.runtime.tools.left_running():
            yield {"type": "left_running", "text": line}
        if broke is not None:
            raise broke

    def _run(
        self,
        user_prompt: str,
        *,
        max_rounds: Optional[int] = None,
        max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
        include_tool_schemas: bool = True,
    ) -> Iterator[dict[str, Any]]:
        """Stream a multi-round agent execution loop with live steering, follow-ups, cooperative abort & streaming bash."""
        cap_rounds = self.max_rounds if max_rounds is None else max(1, int(max_rounds))  # None: no number of rounds ends it
        active_prompt = user_prompt
        follow_ups_executed = 0
        room = getattr(self.runtime, "room", None)  # files that the person names come back to the card

        while True:
            if room is not None:
                room.new_question(active_prompt)
            schema_block = self.format_tool_schema_prompt() if include_tool_schemas else ""
            current_prompt = f"{schema_block}\n\n### USER REQUEST\n{active_prompt}" if schema_block else active_prompt
            self.runtime.conversation.asks(active_prompt)
            self.runtime.conversation.new_question(current_prompt, max_tokens)
            round_history: list[str] = []
            tool_events: list[dict[str, Any]] = []
            final_text = ""
            final_node_id: Optional[str] = None
            rounds_executed = 0
            turn_completed_naturally = False
            refused_in_a_row = 0
            gave_up = False  # the model wrote calls that the server could not read, again and again
            broke: Optional[BrokeOff] = None
            hidden: Optional[HiddenMeanwhile] = None  # a file that the answer rests on
            repeats, unreadable_in_a_row, own_form, only_said = last_step.Repeats(), 0, False, False
            empties = 0  # replies with nothing but thoughts
            why_last = ""  # why this is the last request, without tools
            no_room: Optional[Exception] = None
            made_shorter = False

            for round_idx in itertools.count(1):
                may_go_on = cap_rounds is None or round_idx < cap_rounds
                if self.is_aborted():
                    yield {"type": "aborted", "round": round_idx, "stage": "before_model"}
                    return

                rounds_executed = rounds_executed if why_last else round_idx
                yield {"type": "round_start", "round": round_idx, "max_rounds": cap_rounds}

                # 75%-fill ContextLifecycleManager pre-round check (avoids 92% passive compaction rot)
                check_lc = getattr(self.runtime, "check_context_lifecycle", None)
                if callable(check_lc):
                    lc_dec = check_lc(current_prompt)
                    if lc_dec.should_reset:
                        wrap_res = self.runtime.perform_context_wrap(reason=f"fill_75_round_{round_idx}")
                        yield {
                            "type": "context_wrap_triggered",
                            "round": round_idx,
                            "decision": lc_dec.to_dict(),
                            "wrap": wrap_res,
                        }
                        if self.batch_evictor is not None and round_history:
                            ev_plan = self.plan_history_eviction(round_history)
                            if ev_plan is not None and ev_plan.should_evict:
                                self.last_eviction_plan = ev_plan.to_dict()
                                round_history = self.batch_evictor.apply_eviction(round_history, ev_plan)
                                yield {
                                    "type": "batch_eviction",
                                    "round": round_idx,
                                    "plan": ev_plan.to_dict(),
                                }

                content_parts: list[str] = []
                native_calls: list[dict[str, Any]] = []
                last_done_ev: dict[str, Any] = {}
                schemas = self.openai_tool_schemas()
                native_tools = [] if why_last else schemas
                specs = [t["function"] for t in schemas]
                # the text without the calls. With stored files a server leaves its tools out, and the model writes calls as on the page
                for_person = written_calls.WrittenCalls(
                    {s["name"] for s in specs}.__contains__, written_calls.declared_types(specs), "once_more" if own_form else "ask", ends_behind_a_call=True,
                )
                notes = NotesApart()
                shown_parts: list[str] = []
                turn_stream = self.runtime.run_turn(
                    current_prompt,
                    max_tokens=max_tokens,
                    record_session_node=False,
                    tools=native_tools or None,
                )
                try:
                    for ev in turn_stream:
                        if self.is_aborted():
                            yield {"type": "aborted", "round": round_idx, "stage": "during_model"}
                            return
                        ev_type = ev.get("type")
                        if ev_type == "aborted":
                            yield {"type": "aborted", "round": round_idx, "stage": "during_model"}
                            return
                        if ev_type == "content":
                            content_parts.append(str(ev.get("delta") or ""))
                            ev = {**ev, "delta": notes.feed((for_person.quote if ev.get("quoted") is True else for_person.feed)(content_parts[-1]))}
                            shown_parts.append(ev["delta"])
                            if for_person.ended_at is not None:  # the calls before it run, and their real results come next
                                if ev["delta"]:
                                    yield ev
                                break
                            if not ev["delta"]:
                                continue
                        elif ev_type == "done":
                            last_done_ev = dict(ev)
                            self._weighed(current_prompt, ev.get("prompt_tokens"))
                            if rest := notes.feed(for_person.flush()) + notes.flush():
                                shown_parts.append(rest)
                                yield {"type": "content", "delta": rest}
                        elif ev_type == "tool_calls":
                            for tc in ev.get("tool_calls") or []:
                                if isinstance(tc, Mapping) and tc.get("name"):
                                    targs = tc.get("arguments")
                                    if isinstance(targs, str):
                                        try:
                                            targs = json.loads(targs)
                                        except Exception:
                                            targs = {"_raw_arguments": targs}
                                    native_calls.append({
                                        "name": str(tc["name"]).strip(),
                                        "arguments": dict(targs) if isinstance(targs, Mapping) else {},
                                    })
                        elif ev_type == "tool_use" and ev.get("name"):
                            inp = ev.get("input") if isinstance(ev.get("input"), Mapping) else {}
                            native_calls.append({"name": str(ev["name"]).strip(), "arguments": dict(inp)})
                        yield ev
                except BrokeOff as exc:
                    broke = exc
                except HiddenMeanwhile as exc:
                    hidden = exc
                except (ValueError, RuntimeError) as exc:
                    if content_parts or not self._too_long(exc, current_prompt):
                        raise
                    no_room = exc
                finally:
                    close_fn = getattr(turn_stream, "close", None)
                    if callable(close_fn):
                        try:
                            close_fn()
                        except Exception:
                            pass

                if rest := notes.feed(for_person.flush()) + notes.flush():
                    shown_parts.append(rest)
                    yield {"type": "content", "delta": rest}
                if self.is_aborted():
                    yield {"type": "aborted", "round": round_idx, "stage": "after_model"}
                    return

                if no_room is not None:
                    rest = current_prompt.rpartition("\n\n")[2]
                    if round_history and not made_shorter:  # once more with fewer of the oldest rounds, now that the room is known
                        history_block, made_shorter, no_room = self._observed(round_history, f"{schema_block}{active_prompt}"), True, None
                        prefix = f"{schema_block}\n\n" if schema_block and not why_last else ""
                        current_prompt = (
                            f"{prefix}### USER REQUEST\n{active_prompt}\n\n### TOOL OBSERVATIONS (ROUNDS 1..{round_idx - 1})\n{history_block}\n\n{rest}"
                        )
                        continue
                    final_text = f"{without_calls(final_text)}\n\n{NO_ROOM}".lstrip()
                    yield {"type": "content", "delta": f"\n\n{NO_ROOM}"}
                    gave_up = True
                    break
                made_shorter = False

                if hidden:  # nothing of this request was sent, and the answer ends with what it was before
                    line = f"\n\n{hidden}" if final_text else str(hidden)
                    final_text = f"{without_calls(final_text)}\n\n{hidden}".lstrip()
                    yield {"type": "content", "delta": line}
                    break
                raw_reply = "".join(content_parts)[: for_person.ended_at]
                if for_person.without_a_mark:  # the next request shows it as it should be written, or the model goes on without a mark
                    raw_reply = "\n\n".join(filter(None, ("".join(shown_parts).strip("\n"), *(written_calls.as_asked(c) for c in for_person.calls))))
                final_text = raw_reply
                if broke:  # no tool call of half an answer runs
                    final_text = f"{without_calls(raw_reply)}\n\n{broke}".lstrip()
                    break
                as_read = for_person.as_read(raw_reply)
                calls = native_calls or parse_tool_calls(as_read, include_patch_fallback=True, specs=specs)
                r4_errors = _detect_r4_parse_errors(as_read, calls, {str(s.get("name")) for s in specs}) if not native_calls else []
                own = [e for e in for_person.errors if e in (written_calls.OWN_FORM, written_calls.MADE_UP)] if not calls else []
                if own:  # what the person has read of this reply is all that stays of it
                    raw_reply = final_text = "".join(shown_parts).strip()
                    if own_form or not may_go_on:  # asked for once, as on the page
                        line = f"\n\n{written_calls.NOT_SHOWN}" if raw_reply else written_calls.NOT_SHOWN
                        raw_reply = final_text = raw_reply + line
                        r4_errors = []
                        yield {"type": "content", "delta": line}
                    else:
                        r4_errors = [f"A tool call could not be read, so it did not run: {'; '.join(own)}."]
                    own_form = True

                refused = last_done_ev.get("refused_call")
                refused_in_a_row = refused_in_a_row + 1 if refused else 0
                if refused:  # nothing of this reply runs, and what the person has read of it stays
                    calls = []
                    if refused_in_a_row > MOST_REFUSALS or not may_go_on or why_last:
                        line = for_the_person(refused_in_a_row)
                        final_text = f"{raw_reply}\n\n{line}".lstrip()
                        yield {"type": "content", "delta": f"\n\n{line}" if raw_reply else line}
                        gave_up = True
                        break
                    yield {"type": "parse_error_r4", "round": round_idx, "errors": [for_the_model(refused)]}
                    said = cut_at_line(raw_reply.strip(), 800, of="that reply")
                    round_history.append(
                        f"#### Round {round_idx}\n" + (f"Assistant draft:\n{said}\n\n" if said else "") + f"[TOOL_PARSE_ERROR] {for_the_model(refused)}"
                    )
                    history_block = self._observed(round_history, f"{schema_block}{active_prompt}")
                    prefix = f"{schema_block}\n\n" if schema_block else ""
                    current_prompt = (
                        f"{prefix}### USER REQUEST\n{active_prompt}\n\n"
                        f"### TOOL OBSERVATIONS (ROUNDS 1..{round_idx})\n{history_block}\n\n"
                        "Continue solving the request using tools or provide your final answer."
                    )
                    continue

                empty = not raw_reply.strip() and not calls and not r4_errors
                again = empty and empties < MOST_REFUSALS or not (empty or calls or r4_errors or only_said) and written_calls.only_said(raw_reply, active_prompt, runs=True)
                if again and may_go_on and not why_last and self.openai_tool_schemas():
                    empties += empty
                    only_said = only_said or not empty  # asked for once in an answer: it may be meant as it stands
                    said_so = [written_calls.EMPTY if empty else written_calls.ONLY_SAID]
                    yield {"type": "parse_error_r4", "round": round_idx, "errors": said_so}
                    yield {"type": "content", "delta": "\n"}
                    round_history.append(f"#### Round {round_idx}\nAssistant draft:\n{raw_reply.strip()}\n\n[{written_calls.for_the_model(said_so)}]")
                    history_block = self._observed(round_history, f"{schema_block}{active_prompt}")
                    prefix = f"{schema_block}\n\n" if schema_block else ""
                    current_prompt = f"{prefix}### USER REQUEST\n{active_prompt}\n\n### TOOL OBSERVATIONS (ROUNDS 1..{round_idx})\n{history_block}"
                    continue

                if empty and not why_last:
                    final_text = "\n\n".join(filter(None, (without_calls(final_text), NO_ANSWER)))
                    yield {"type": "content", "delta": NO_ANSWER}
                    gave_up = True
                    break
                if why_last and (calls or r4_errors or not raw_reply.strip()):  # no answer even now
                    final_text = without_calls(raw_reply)
                    break
                unreadable_in_a_row = unreadable_in_a_row + 1 if not calls and r4_errors else 0
                if unreadable_in_a_row and may_go_on:
                    yield {"type": "parse_error_r4", "round": round_idx, "errors": r4_errors}
                    err_obs = (
                        "[PARSE_ERROR_R4]\n"
                        + "\n".join(f"- {e}" for e in r4_errors)
                        + "\nRe-emit a valid structured tool call (native JSON tool_calls, "
                        '<tool_call>{"name": "...", "arguments": {...}}</tool_call>, or valid <patch> hunk).'
                    )
                    round_history.append(f"#### Round {round_idx}\n{err_obs}")
                    history_block = self._observed(round_history, f"{schema_block}{active_prompt}")
                    prefix = f"{schema_block}\n\n" if schema_block else ""
                    if unreadable_in_a_row > MOST_REFUSALS:
                        why_last, prefix = last_step.UNREADABLE, ""
                        yield {"type": "last_step", "round": round_idx, "why": why_last, "text": _said_last(why_last)}
                    current_prompt = (
                        f"{prefix}### USER REQUEST\n{active_prompt}\n\n"
                        f"### TOOL OBSERVATIONS (ROUNDS 1..{round_idx})\n{history_block}\n\n"
                        + (last_step.ask(why_last) if why_last else "Fix the malformed tool/patch syntax and continue.")
                    )
                    continue

                if not calls:
                    # Check if a live steering message arrived mid-generation before finalizing
                    late_steers = self._drain_steer() if may_go_on else []
                    if late_steers:
                        why_last, repeats = "", last_step.Repeats()  # the person wants it to go on
                        steer_lines: list[str] = []
                        for smsg in late_steers:
                            if room is not None:
                                room.new_question(smsg, more=True)
                            yield {"type": "steer_applied", "round": round_idx, "message": smsg}
                            steer_lines.append(f"- {smsg}")
                        reply_excerpt = cut_at_line(raw_reply.strip(), 800, of="that reply")
                        round_entry = (
                            f"#### Round {round_idx}\n"
                            + (f"Assistant draft:\n{reply_excerpt}\n\n" if reply_excerpt else "")
                            + "### LIVE USER STEERING\n"
                            + "\n".join(steer_lines)
                        )
                        round_history.append(round_entry)
                        history_block = self._observed(round_history, f"{schema_block}{active_prompt}")
                        prefix = f"{schema_block}\n\n" if schema_block else ""
                        current_prompt = (
                            f"{prefix}### USER REQUEST\n{active_prompt}\n\n"
                            f"### TOOL OBSERVATIONS & STEERING (ROUNDS 1..{round_idx})\n{history_block}\n\n"
                            "Apply the live user steering instructions above and continue."
                        )
                        continue

                    cleaned_text, commit_diff = self.runtime.compactor.ingest_assistant_output(raw_reply)
                    final_text = cleaned_text
                    if commit_diff is not None:
                        yield {"type": "w0_commit", "diff": commit_diff, "text": noted_text(notes.last or {})}
                    node = self.runtime.conversation.keep(
                        user_text=active_prompt,
                        assistant_text=final_text,
                        turn_summary=active_prompt[:64],
                        tool_events=tool_events,
                        kv_manifest=self.runtime.kv_manifest(),
                    )
                    final_node_id = node.node_id
                    rec_tm = getattr(self.runtime, "_record_tm_turn_frame", None)
                    if callable(rec_tm):
                        rec_tm(
                            node_id=node.node_id,
                            kind="agent_loop",
                            done_ev=last_done_ev,
                            rounds=rounds_executed,
                            tool_count=len(tool_events),
                            outcome_ok=True,
                        )
                    self.runtime.extensions.emit(
                        "on_turn_commit",
                        {"node_id": node.node_id, "user_text": active_prompt, "assistant_text": final_text},
                    )
                    self.runtime.extensions.emit(
                        "on_after_turn",
                        {"node_id": node.node_id, "rounds": rounds_executed, "final_text": final_text},
                    )
                    yield {"type": "session_node", "node_id": node.node_id, "kv_manifest": node.kv_manifest}
                    turn_completed_naturally = True
                    break

                observations: list[str] = []
                left_out = self._edits_not_to_make(calls)
                for at, call in enumerate(calls):
                    tname = call["name"]
                    targs = call["arguments"]
                    if self.is_aborted():
                        yield {"type": "aborted", "round": round_idx, "stage": "before_tool", "tool": tname}
                        return
                    yield {"type": "tool_call", "round": round_idx, "tool": tname, "arguments": targs}
                    if tname == "bash":
                        res: dict[str, Any] = {"ok": False, "tool": "bash", "error": "bash did not return result"}
                        for kind, payload in self._run_bash_streaming(targs, round_idx=round_idx):
                            if kind == "chunk":
                                yield {"type": "tool_output", "round": round_idx, "tool": "bash", "delta": payload}
                            elif kind == "question":
                                yield {"type": "question", "round": round_idx, "tool": "bash", **payload}
                            elif kind == "done":
                                res = payload
                    elif at in left_out:
                        res = left_out[at]
                    else:
                        res = self.dispatch_tool(tname, targs, round_idx=round_idx, abort_event=self._abort_event)

                    if res.get("aborted") or self.is_aborted():
                        yield {"type": "tool_result", "round": round_idx, "tool": tname, "result": res}
                        yield {"type": "aborted", "round": round_idx, "stage": "during_tool", "tool": tname}
                        return

                    tool_events.append({"round": round_idx, "tool": tname, "arguments": targs, "result": res})
                    self.runtime.conversation.rests_on(tname, res)

                    if res.get("vetoed"):
                        yield {
                            "type": "watch_veto",
                            "round": round_idx,
                            "tool": tname,
                            "reasons": list(res.get("reasons") or []),
                            "violations": list(res.get("violations") or []),
                        }
                        obs_txt = (
                            f"[CONSTITUTIONAL_VETO tool={tname}]\n"
                            f"Reasons: {json.dumps(res.get('reasons') or [], ensure_ascii=False)}\n"
                            f"Violations: {json.dumps(res.get('violations') or [], ensure_ascii=False)}\n"
                            "Disk was NOT modified. Revise your proposed action to comply with all rules and retry."
                        )
                    else:
                        compact_res = {k: v for k, v in res.items() if k != "mount"}
                        room_here = self._read_room() if tname == "read" else 4800
                        shown = _bash_for_model(compact_res) if tname == "bash" else _clip_head_tail(
                            json.dumps(with_shown_names(compact_res), ensure_ascii=False), max_chars=room_here, head=room_here * 11 // 24, tail=room_here // 2
                        )
                        obs_txt = f"[TOOL_RESULT tool={tname}]\n{shown}"

                    yield {"type": "tool_result", "round": round_idx, "tool": tname, "result": res}
                    observations.append(obs_txt)

                # Enforce Layer-1 VRAM budget after tool wave
                compact_res = self.runtime.maybe_auto_compact()
                if compact_res and compact_res.get("triggered"):
                    yield {"type": "auto_compact", "round": round_idx, "result": compact_res}

                # Drain any queued mid-turn steering messages right after the round's tools!
                steered_msgs = self._drain_steer()
                steer_block = ""
                if repeats.again((e["tool"], e["arguments"], e["result"]) for e in tool_events[-len(calls):]):
                    why_last = last_step.SAME
                if steered_msgs:
                    why_last, repeats = "", last_step.Repeats()
                    steer_lines = []
                    for smsg in steered_msgs:
                        if room is not None:
                            room.new_question(smsg, more=True)
                        yield {"type": "steer_applied", "round": round_idx, "message": smsg}
                        steer_lines.append(f"- {smsg}")
                    steer_block = "\n\n### LIVE USER STEERING\n" + "\n".join(steer_lines)

                # Preserve multi-round tool & assistant action history across rounds (BUG-06 fix)
                reply_excerpt = cut_at_line(raw_reply.strip(), 800, of="that reply")
                round_entry = (
                    f"#### Round {round_idx}\n"
                    + (f"Assistant action:\n{reply_excerpt}\n\n" if reply_excerpt else "")
                    + "\n\n".join(observations)
                    + steer_block
                )
                round_history.append(round_entry)
                if self.batch_evictor is not None:
                    ev_plan = self.plan_history_eviction(round_history)
                    if ev_plan is not None:
                        self.last_eviction_plan = ev_plan.to_dict()
                        if ev_plan.should_evict:
                            round_history = self.batch_evictor.apply_eviction(round_history, ev_plan)
                            yield {
                                "type": "batch_eviction",
                                "round": round_idx,
                                "plan": ev_plan.to_dict(),
                            }
                    history_block = "\n\n".join(round_history)
                else:
                    history_block = self._observed(round_history, f"{schema_block}{active_prompt}")
                prefix = f"{schema_block}\n\n" if schema_block else ""
                continue_note = (
                    "Apply the LIVE USER STEERING instructions above, then continue solving the request."
                    if steered_msgs
                    else "Continue solving the request using tools or provide your final answer."
                )
                why_last = why_last or ("" if may_go_on else last_step.ROUNDS)
                if why_last:
                    prefix = ""
                    continue_note = f"Apply the LIVE USER STEERING instructions above.\n\n{last_step.ask(why_last)}" if steered_msgs else last_step.ask(why_last)
                    yield {"type": "last_step", "round": round_idx, "why": why_last, "text": _said_last(why_last)}
                current_prompt = (
                    f"{prefix}### USER REQUEST\n{active_prompt}\n\n"
                    f"### TOOL OBSERVATIONS (ROUNDS 1..{round_idx})\n{history_block}\n\n"
                    f"{continue_note}"
                )

            if not turn_completed_naturally:
                # No answer in the last request either, given up, or the answer broke off: persist node cleanly
                why = "[answer broke off]" if broke else "[a file was hidden]" if hidden else "[tool call not readable]" if gave_up else f"[max_rounds={cap_rounds}]" if why_last == last_step.ROUNDS else f"[{why_last}]"
                gave_up = gave_up or broke is not None or hidden is not None
                if not gave_up:
                    line = f"(Stopped after {rounds_executed} rounds of tool calls, before a final answer: {last_step.WHY[why_last]}. What was done so far stays.)"
                    final_text = f"{final_text}\n\n{line}".lstrip()
                    yield {"type": "content", "delta": f"\n\n{line}"}
                node = self.runtime.conversation.keep(
                    user_text=active_prompt,
                    assistant_text=final_text,
                    turn_summary=f"{why} {active_prompt[:48]}",
                    tool_events=tool_events,
                    kv_manifest=self.runtime.kv_manifest(),
                )
                final_node_id = node.node_id
                self.runtime.extensions.emit(
                    "on_turn_commit",
                    {"node_id": node.node_id, "user_text": active_prompt, "assistant_text": final_text, "max_rounds_reached": why_last == last_step.ROUNDS},
                )
                self.runtime.extensions.emit(
                    "on_after_turn",
                    {"node_id": node.node_id, "rounds": rounds_executed, "final_text": final_text, "max_rounds_reached": why_last == last_step.ROUNDS},
                )
                yield {"type": "session_node", "node_id": node.node_id, "kv_manifest": node.kv_manifest}
                yield {
                    "type": "loop_done",
                    "ok": not gave_up,
                    "rounds": rounds_executed,
                    "max_rounds_reached": why_last == last_step.ROUNDS,
                    "last_step": why_last,
                    "follow_ups_executed": follow_ups_executed,
                    "node_id": final_node_id,
                    "final_text": final_text,
                    "tool_events": tool_events,
                    "telemetry": self.runtime.bridge.telemetry(),
                }
                if broke:
                    raise broke  # whoever shows the answer says it, as with any other trouble of the server
                return

            # Turn completed naturally: check follow-up queue seamlessly!
            if self.is_aborted():
                yield {"type": "aborted", "round": rounds_executed, "stage": "before_follow_up"}
                return
            next_follow_up = self._pop_follow_up()
            if next_follow_up is not None:
                follow_ups_executed += 1
                yield {
                    "type": "follow_up_started",
                    "message": next_follow_up,
                    "index": follow_ups_executed,
                    "previous_node_id": final_node_id,
                }
                active_prompt = next_follow_up
                continue

            yield {
                "type": "loop_done",
                "ok": True,
                "rounds": rounds_executed,
                "max_rounds_reached": why_last == last_step.ROUNDS,
                "last_step": why_last,
                "follow_ups_executed": follow_ups_executed,
                "node_id": final_node_id,
                "final_text": final_text,
                "tool_events": tool_events,
                "telemetry": self.runtime.bridge.telemetry(),
            }
            return

    def run_to_completion(
        self,
        user_prompt: str,
        *,
        max_rounds: Optional[int] = None,
        max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
    ) -> dict[str, Any]:
        """Execute `run(...)` to completion and return the final `loop_done` summary plus event trace."""
        events = list(self.run(user_prompt, max_rounds=max_rounds, max_tokens=max_tokens))
        done = next((e for e in reversed(events) if e.get("type") == "loop_done"), {})
        return {**done, "events": events}

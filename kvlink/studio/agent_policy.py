"""Symmetrical Memory Policies (`LegacyLinearPolicy` vs `KVOSPolicy`), Shadow Ledger & Coding Agent Loop.

Architecture grounded in Mythos 5.2's 2026-12-10 review:
- `StudioKernel` remains the single state owner (no duplicate `KVOSRuntime` VRAM).
- Both policies share the EXACT same `CodingToolbox`, model, sampling, guardrails,
  and hard `>= 65,536` (`64k`) output ceiling on thinking models.
- `LegacyLinearPolicy` is a genuine, non-strawman append-only linear history with
  a byte-stable prefix so standard prefix caching works fairly.
- `KVOSPolicy` uses composable Studio KV bricks, `T0` anchor, AST slicing on large
  files (>8k tokens), `W0` working memory, LRU RAM-warm offload/reload on headroom
  pressure, and round-boundary Amend-in-Place mid-turn steering.
- `ShadowLedger` runs a silent `LegacyLinearPolicy` projection alongside `KVOSPolicy`
  (explicitly labeled `"projected, same trajectory"`).
"""
from __future__ import annotations

import contextlib
import dataclasses
import difflib
import functools
import hashlib
import http.client
import inspect
import itertools
import math
import json
import re
import threading
import time
import urllib.error
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Collection, Iterator, Mapping, Optional, Sequence

from kvlink import kept_start, project_python
from kvlink.join_table import pack_cohesive_files
from kvlink.os_core.coherency_kernel import route_hotswap_regime
from kvlink.os_core.rituals_and_semantic_ch3 import semantic_probe_key
from kvlink import written_calls
from kvlink.front_message import FRONT_MESSAGE
from kvlink.refused_call import MOST_REFUSALS, for_the_model, for_the_person
from kvlink.shown_name import shown_name, with_shown_names
from kvlink.studio.adapters import (
    HeliosAdapter,
    DEFAULT_THINKING_MAX_TOKENS,
    MIN_THINKING_MAX_TOKENS,
    extract_cached_tokens,
    came_without_state,
    select_compose_mode_for_k,
    takes_kept_at,
)
from kvlink.studio import after_edit, asked_file, read_ahead, take_back
from kvlink.studio.agent_room import FEW_CHARS, Room, as_file, sure
from kvlink.studio.cloud_models import BrokeOff, shown_address
from kvlink.studio.cut_note import cut_at_line, read_window
from kvlink.studio.full_card import Room as CardRoom, Turn, left_out_text, named_in, pages_of, put_aside_line
from kvlink.studio.coding_tools import (
    COMMAND_MAX_CHARS,
    MATCHED_FILE_TOOLS,
    CodingToolbox,
    format_head_tail,
    is_ephemeral_scratch_path,
)
from kvlink.studio.cuts import CutUnclear
from kvlink.studio.cuts import MARKS as CUT_MARKS
from kvlink.studio import second_try as second
from kvlink.studio import asked_tests, at_once, fetched, kept_texts, mailbox, old_answers, last_step, round_notes, stashes, stopping, thought_sums, thoughts, too_long
from kvlink.studio.guardrails import AccessDeniedByGuardrail, CallerView
from kvlink.studio.hidden_output import CutMeanwhile, HiddenMeanwhile
from kvlink.studio.part_ids import mark_of

VALID_CONTEXT_MODES: tuple[str, ...] = ("kv_os", "legacy")
DEFAULT_CONTEXT_MODE: str = "kv_os"

OWN_WRITES = ("write_file", "edit_file", take_back.TOOL)

# KVDeck-OS checkpoint policy and file working set
MAX_HOT_GPU_BRICKS: int = 8
MAX_HOT_BRICK_TOKENS: int = 36_000
# On: how many files stay loaded, how much of a file or an output is shown and when the talk is
# folded follow what the connected server says of its context and its free pages (`agent_room`). A server that does not say: the
# fixed numbers here.
ROOM_FROM_SERVER: bool = True
WHOLE_IN_FRONT: str = "THIS FILE IS IN FRONT OF YOU, WHOLE"
LOADED_WHOLE: str = (
    "loaded: the whole text of these files is in front of you, letter for letter, so you need not read one again before you edit it. "
    "If one changes, a later message says so, and that one counts"
)
TARGET_TAIL_TOKENS: int = 7_500
TAIL_COMPACT_HIGH_WATER: int = 48_000  # Historical tail-only control.
# Match the absolute trigger in the pi 1.9.0 benchmark (196608 minus 16384).
CONTEXT_COMPACT_HIGH_WATER: int = 180_224
KVOS_CONTEXT_WINDOW: int = 524_288
DEFAULT_CODING_MAX_TOKENS: int = DEFAULT_THINKING_MAX_TOKENS
# A run has no clock of its own: it ends with the answer or with Stop. Whoever wants a limit sets `agent_minutes` or names one.
# A connection on which nothing at all comes is another thing. A server without a graphics card says no word while it reads: 250,000 tokens at 150 a
# second take 28 minutes. Flare writes an empty line every 15 seconds, so there it only ends one that is really dead.
SILENT_S = 1_800.0
CRATE_PACK_MIN_SINGLE_FILES: int = 5
CRATE_MAX_SINGLE_CHARS: int = 10_000
CRATE_TARGET_CHARS: int = 16_000
CRATE_MAX_CHARS: int = 24_000


def validate_turn_timeout(seconds: float) -> float:
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("timeout_s must be a finite positive number")
    return float(seconds)


def default_coding_max_tokens_for_ctx(n_ctx: int) -> int:
    """Default to 256k (DEFAULT_CODING_MAX_TOKENS); gracefully fit smaller legacy n_ctx while enforcing >= 64k floor."""
    if int(n_ctx) > DEFAULT_CODING_MAX_TOKENS + MIN_THINKING_MAX_TOKENS:
        return DEFAULT_CODING_MAX_TOKENS
    return max(MIN_THINKING_MAX_TOKENS, min(DEFAULT_CODING_MAX_TOKENS, int(n_ctx) - 2 * MIN_THINKING_MAX_TOKENS))


def default_compact_high_water(n_ctx: int, output: int = MIN_THINKING_MAX_TOKENS) -> int:
    """Return CONTEXT_COMPACT_HIGH_WATER when it fits, else scale cleanly inside n_ctx - output."""
    eff_output = max(int(output), MIN_THINKING_MAX_TOKENS)
    available = int(n_ctx) - eff_output
    if available <= 1:
        raise ValueError("n_ctx must leave room for generation and prompt framing")
    if CONTEXT_COMPACT_HIGH_WATER < available:
        return CONTEXT_COMPACT_HIGH_WATER
    return max(1, min(available - 1, int(available * 0.85)))


def validate_compaction(value: int, scope: str, n_ctx: int, output: int) -> int:
    """Reserve the requested generation budget when setting a history checkpoint."""
    if scope not in ("prompt", "tail"):
        raise ValueError("compact_scope must be prompt or tail")
    if type(value) is not int or value <= 0:
        raise ValueError("compact_high_water must be a positive integer")
    if value >= n_ctx - max(output, MIN_THINKING_MAX_TOKENS):
        raise ValueError("compact_high_water must leave room for generation and prompt framing in n_ctx")
    return value


def context_of_server(adapter: Any, said: Optional[Mapping[str, Any]] = None) -> Optional[int]:
    """How many tokens a request to the connected server may have, answer included. None if it does not say. `said`: its `health`, if somebody has just asked."""
    try:
        said = adapter.health() if said is None else said
        return int(said.get("max_model_len") or said.get("n_ctx") or 0) or None
    except Exception:
        return None


def _sha16(text: str) -> str:
    return hashlib.sha256(str(text or "").encode("utf-8", errors="replace")).hexdigest()[:16]


def _is_cold_eviction_candidate(rel_path: str) -> bool:
    """Identify cold reference/doc/test/scratch files to offload to RAM_WARM before active `src/` files."""
    p = str(rel_path or "").strip().lower()
    if not p:
        return True
    if is_ephemeral_scratch_path(p):
        return True
    name = Path(p).name
    if name in ("readme.md", "package.json", "package-lock.json", "server.py", "license", "pyproject.toml"):
        return True
    if p.endswith((".md", ".txt", ".lock")):
        return True
    parts = Path(p).parts
    if any(seg in ("tests", "test", "docs", "__tests__") for seg in parts):
        return True
    if ".test." in name or name.startswith("test_"):
        return True
    return False


def validate_context_mode(mode: Optional[str]) -> str:
    val = str(mode or DEFAULT_CONTEXT_MODE).strip().lower()
    if val in ("kvos", "kv-os", "kv_os", "agentic"):
        return "kv_os"
    if val in ("legacy", "legacy_linear", "classic", "classic_flat", "turn_based", "linear", "append_only"):
        return "legacy"
    raise ValueError(f"context_mode must be one of {list(VALID_CONTEXT_MODES)} (got {mode!r})")


def normalize_model_round_receipt(
    *,
    round_index: int,
    stats: Optional[Mapping[str, Any]] = None,
    context_mode: str = DEFAULT_CONTEXT_MODE,
    bricks_mounted: Sequence[str] = (),
    tombstones_applied: int = 0,
    fallback_prompt_tokens: int = 0,
    fallback_completion_tokens: int = 0,
    fallback_think_tokens: int = 0,
    fallback_total_ms: float = 0.0,
    compose_ms: float = 0.0,
    extra: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """P0.2 normalized per-round model receipt preserving provider cache counters without dropping/zeroing."""
    st = dict(stats or {})
    cached = extract_cached_tokens(st)
    prompt_raw = st.get("prompt_tokens")
    prompt_tokens = (
        int(prompt_raw)
        if isinstance(prompt_raw, (int, float)) and not isinstance(prompt_raw, bool) and int(prompt_raw) > 0
        else int(fallback_prompt_tokens or 0)
    )
    comp_raw = st.get("completion_tokens")
    completion_tokens = (
        int(comp_raw)
        if isinstance(comp_raw, (int, float)) and not isinstance(comp_raw, bool)
        else int(fallback_completion_tokens or 0)
    )
    think_raw = st.get("think_tokens")
    think_tokens = (
        int(think_raw)
        if isinstance(think_raw, (int, float)) and not isinstance(think_raw, bool)
        else int(fallback_think_tokens or 0)
    )
    ttft_ms = round(float(st.get("ttft_ms") or 0.0), 2)
    if isinstance(st.get("total_ms"), (int, float)) and not isinstance(st.get("total_ms"), bool):
        total_ms = round(float(st["total_ms"]), 2)
    elif isinstance(st.get("wall_s"), (int, float)) and not isinstance(st.get("wall_s"), bool) and float(st["wall_s"]) > 0:
        total_ms = round(float(st["wall_s"]) * 1000.0, 2)
    else:
        total_ms = round(float(fallback_total_ms or 0.0), 2)
    tps_raw = st.get("tok_per_s") if st.get("tok_per_s") is not None else st.get("decode_tps")
    if isinstance(tps_raw, (int, float)) and not isinstance(tps_raw, bool):
        tok_per_s = round(float(tps_raw), 1)
    elif completion_tokens > 0 and total_ms > 0:
        tok_per_s = round(completion_tokens / max(1e-4, total_ms / 1000.0), 1)
    else:
        tok_per_s = 0.0
    eff_mode = validate_context_mode(context_mode)
    mounted_list = [str(b) for b in (bricks_mounted or ()) if str(b or "").strip()]
    rec: dict[str, Any] = {
        "round": int(round_index),
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached,
        "completion_tokens": completion_tokens,
        "think_tokens": think_tokens,
        "ttft_ms": ttft_ms,
        "total_ms": total_ms,
        "tok_per_s": tok_per_s,
        "context_mode": eff_mode,
        "bricks_mounted": mounted_list,
        "tombstones_applied": max(0, int(tombstones_applied or 0)),
        "compose_ms": round(float(compose_ms or 0.0), 2),
        "finish_reason": str(st.get("finish_reason") or "stop"),
        "cutoff": bool(st.get("cutoff") or str(st.get("finish_reason") or "") == "length"),
    }
    if extra:
        for k, v in extra.items():
            if k not in rec:
                rec[k] = v
    return rec


def aggregate_cached_tokens(round_receipts: Sequence[Mapping[str, Any]]) -> Optional[int]:
    """Sum provider-reported `cached_tokens` across rounds; return `None` if no round reported cache telemetry."""
    seen = False
    total = 0
    for rr in round_receipts:
        val = rr.get("cached_tokens")
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            seen = True
            total += max(0, int(val))
    return total if seen else None


def estimate_tokens(text: str) -> int:
    s = str(text or "")
    return max(0, (len(s) + 3) // 4)


def parse_coding_tool_calls(text: str, specs: Sequence[Mapping[str, Any]] = ()) -> tuple[list[dict[str, Any]], list[str]]:
    """The calls that stand in a reply as text, and what is wrong with those that cannot be read (see `written_calls`)."""
    names = {str(s.get("name")) for s in specs}
    calls, errors, _ = written_calls.read_reply(text, names.__contains__, written_calls.declared_types(specs))
    return calls, _for_the_agent(errors)


def _for_the_agent(errors: Sequence[str]) -> list[str]:
    return [f"A tool call could not be read, so nothing ran for it: {e}." for e in dict.fromkeys(errors)]


# Ways models write a tool call as plain text when nobody parsed it for them. Each one is a call the
# model meant to make, so a reply that ends on one is unfinished work, not an answer.
_TEXT_TOOL_CALL_RE = re.compile(
    r"<(?:\w+:)?function_calls>"                       # <function_calls>, <atem:function_calls>
    r"|<(?:\w+:)?invoke\s+name="                       # <invoke name="...">
    r"|<\|start\|>assistant\s+to=(?!user\b|self\b)\w"  # a turn addressed to a tool
    r"|</?tool_call>|<function=\w"                     # Qwen / Hermes
    r"|\[TOOL_CALLS\]|<\|python_tag\|>|<\|tool_calls?(?:_\w+)?\|>"
    r"|<\uff5ctool\u2581calls?\u2581begin\uff5c>"
)


def find_unreadable_tool_call(text: str, tool_names: Sequence[str] = ()) -> Optional[int]:
    """Position of a tool call written as text that KVDeck did not parse, or None.

    Markup quoted in code (see `untagged_calls.InCode`) is an example, not a call. A reply that is nothing
    but a call, or nothing but one JSON object naming a declared tool, counts even inside a fence.
    """
    raw = str(text or "")
    hit = _TEXT_TOOL_CALL_RE.search(written_calls.without_code(raw))
    if hit:
        return hit.start()
    body = raw.strip()
    if block := re.fullmatch(r"```\w*\s*((?:(?!```).)*)(?:```)?", body, re.S):
        body = block[1].strip()
    if _TEXT_TOOL_CALL_RE.match(body):
        return 0 if block else None  # else it stands in code at the beginning of an answer
    if body.startswith("{") and body.endswith("}"):
        try:
            obj = json.loads(body)
        except json.JSONDecodeError:
            return None
        if isinstance(obj, dict) and obj.get("name") in set(tool_names) and ({"arguments", "args", "parameters"} & set(obj)):
            return 0
    return None


def adapter_sends_native_tools(adapter: Any) -> bool:
    """True when the adapter itself says it supports structured tool calls AND its stream call can carry `tools`.

    An adapter that says nothing counts only if `tools` is a named argument. `**kwargs` alone proves nothing.
    """
    try:
        params = inspect.signature(adapter.stream_completion).parameters
    except (AttributeError, TypeError, ValueError):
        return False
    named = "tools" in params
    if not named and not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return False
    declared: Any = None
    if callable(getattr(adapter, "capability", None)):
        declared = getattr(adapter.capability(), "supports_native_tool_calls", None)
    if declared is None and callable(getattr(adapter, "capabilities", None)):
        declared = (adapter.capabilities() or {}).get("supports_native_tool_calls")
    return named if declared is None else bool(declared)


def format_openai_tools(specs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Convert Studio `CodingToolbox.tool_specs()` into canonical OpenAI `tools=[...]` schemas."""
    out: list[dict[str, Any]] = []
    for sp in specs:
        name = str(sp.get("name") or "").strip()
        if not name:
            continue
        params = sp.get("parameters")
        if not isinstance(params, Mapping):
            params = {"type": "object", "properties": {}}
        else:
            params = dict(params)
            params.setdefault("type", "object")
            params.setdefault("properties", {})
        out.append({
            "type": "function",
            "function": {
                "name": name,
                "description": str(sp.get("description") or "").strip(),
                "parameters": params,
            },
        })
    return out


def render_qwen_tools_system_prompt(base_sys: str, openai_tools: Sequence[Mapping[str, Any]]) -> str:
    """Render exact Qwen4 `<tools>...</tools>` system prompt for `T0` brick extraction (`kvlink_tail_only=True`)."""
    base = str(base_sys or "").strip()
    if not openai_tools:
        return base
    lines: list[str] = [
        base,
        "",
        "# Tools",
        "",
        "You may call one or more functions to assist with the user query.",
        "",
        "You are provided with function signatures within <tools></tools> XML tags:",
        "<tools>",
    ]
    for tool in openai_tools:
        lines.append(json.dumps(tool, ensure_ascii=False))
    lines.extend([
        "</tools>",
        "",
        "If you choose to call a function, use exactly this format:",
        "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>",
    ])
    return "\n".join(lines)


def front_with_tools(message: str, tools: Optional[Sequence[Mapping[str, Any]]] = None) -> str:
    """What stands in front of the files that are stored for the coding agent: `message` and the list of its tools, in the system's turn. Without `tools` all it can have.

    The list stood behind the files, in the person's turn. Qwen4 then wrote the first call as text in 90 of 1,440 replies, with 41,000 to 107,000 tokens of files (December 29, 2026).
    """
    return render_qwen_tools_system_prompt(message, tools if tools is not None else format_openai_tools(CodingToolbox.every_tool(include_kv_tools=True)))


def _format_tool_schema_block(specs: Sequence[Mapping[str, Any]], *, mode: str, native_tools: bool = False) -> str:
    if not specs:
        return ("You are a coding assistant in KVDeck. The person has switched off all tools for this question: you can read no further file, change nothing "
                "and run nothing. Answer from what stands here, and say so if something is missing. Never claim that you have changed or run anything.")
    lines = [
        "You are an autonomous coding agent running inside KVDeck.",
    ]
    if native_tools:
        lines.extend([
            "Use the declared tool functions directly. Never fabricate file contents or test results.",
            "Execution discipline: Keep planning brief (<= 10 lines inside <think>) and immediately emit your first concrete inspection or code edit/write tool call on Round 1 — never spend a giant <think> planning every file upfront. Work incrementally (1-2 files per turn) and run tests early. Before finishing, verify all imports/exports resolve cleanly (zero SyntaxError or missing exports) and that all new modules/plugins are actively registered at runtime.",
        ])
    else:
        lines.extend([
            "Call tools using exact JSON inside <tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call>.",
            "Never fabricate file contents or test results.",
            "Plan briefly once, then execute incrementally file-by-file instead of drafting full source code inside <think>.",
        ])
    if mode == "kv_os":
        lines.extend([
            "Workspace files from earlier are loaded for you. One that stands in front of you whole, as the memory table says, you can edit right away. Call `read_file(path)` before `edit_file` only for a file, or a part of one, that is not in front of you or has changed since (do NOT use shell `cat`/`sed` to inspect workspace files), and prefer `edit_file` for surgical updates.",
            # Last, and in these words: put shorter into the orders above, an agent that had changed two values looked at the result in 58 of 80 replies, with this in 80 of 80 (December 31, 2026)
            "Verify automated tests plus live runtime/render sanity checks before concluding.",
        ])
    if not native_tools:
        lines.append("### AVAILABLE TOOLS")
        for sp in specs:
            name = str(sp.get("name") or "")
            desc = str(sp.get("description") or "")
            props = (sp.get("parameters") or {}).get("properties") or {}
            req = set((sp.get("parameters") or {}).get("required") or [])
            params = ", ".join(
                f"{k}{'*' if k in req else ''}: {v.get('type', 'any') if isinstance(v, dict) else 'any'}"
                for k, v in props.items()
            )
            lines.append(f"- `{name}({params})`: {desc}")
    return "\n".join(lines)


@dataclass
class ComposedRequest:
    mode: str
    messages: list[dict[str, Any]]
    prompt_tokens: int
    brick_ids: list[str] = field(default_factory=list)
    checkpoint_id: Optional[str] = None
    tail_only: bool = False
    compose_mode: str = "naive_last"
    compose_ms: float = 0.0
    extract_ms: float = 0.0
    extract_tokens: int = 0
    tail_tokens: int = 0
    brick_tokens: int = 0
    tail_exceeds_bricks: bool = False
    mounted_files: list[str] = field(default_factory=list)
    files: set[str] = field(default_factory=set)  # whose text or name may be in it, with those on the bus below
    joined: set[str] = field(default_factory=set)
    safe_tokens: int = 0  # as prompt_tokens, but rather too many than too few
    kept_at: list[int] = field(default_factory=list)  # where the next question begins to differ (see `kept_start`)

    @property
    def to_send(self) -> list[dict[str, Any]]:
        """Behind loaded files without the system's message: the orders stand in the next one. A server that has the files stored leaves it out,
        one that gets them as text put it in front of them, and the model read the orders twice."""
        return self.messages[1:] if self.tail_only else self.messages


class ProjectNotes:
    """What the project says to agents (AGENTS.md), behind the orders of the agent. `make` gives the text, with the files that it is from
    (`kept_texts.Kept`), and is asked again when the person cuts something out of one of these or hides it while the agent works."""

    def __init__(self, made: "str | Callable[[], str]") -> None:
        self._make = made if callable(made) else None
        self._notes = made() if callable(made) else made

    @property
    def text(self) -> str:
        return f"\n\n{self._notes}" if self._notes else ""

    def again(self, now: kept_texts.Now) -> bool:
        """Whether it is another text now."""
        if self._make is None or now(self._notes) is self._notes:
            return False
        self._notes = self._make()
        return True


def _thinking(text: str) -> dict[str, str]:
    """For a message of the model: what it thought before it."""
    return {thoughts.FIELD: text} if text and text.strip() else {}


def _thinking_tokens(message: Mapping[str, Any]) -> int:
    return estimate_tokens(message[thoughts.FIELD]) if message.get(thoughts.FIELD) else 0


def _message_tokens(message: Mapping[str, Any]) -> int:
    called = [c.get("function") or {} for c in message.get("tool_calls") or () if isinstance(c, Mapping)]
    return estimate_tokens(str(message.get("content") or "")) + _thinking_tokens(message) + 6 + sum(estimate_tokens(f"{f.get('name')}{f.get('arguments')}") + 8 for f in called)


def _thought(policy: Any, thinking: str) -> str:
    """The thinking of the last answer, with what stood in its request."""
    return thoughts.kept(thinking, policy.had, policy.now.cuts if policy.now is not None else (), policy.asked_at, getattr(policy, "_steps_said", 0)) if thinking.strip() else ""


class LegacyLinearPolicy:
    """Genuine Pi-style append-only linear history with byte-stable prefix (honest control arm)."""

    mode = "legacy"

    def __init__(
        self,
        tool_specs: Sequence[Mapping[str, Any]],
        *,
        n_ctx: int = 196608,
        output_floor: int = MIN_THINKING_MAX_TOKENS,
    ) -> None:
        self.n_ctx = int(n_ctx)
        self.output_floor = int(output_floor)
        self._sys_prompt = _format_tool_schema_block(tool_specs, mode="legacy")
        self.messages: list[dict[str, str]] = [{"role": "system", "content": self._sys_prompt}]
        self.compactions: int = 0
        self.compaction_tokens_burned: int = 0
        self._stays: list[dict[str, str]] = []  # the task, then what the person wrote during it
        self._before: list[str] = []  # and what they wrote before it
        self.cumulative_prompt_tokens: int = 0
        self.uncached_delta_tokens: int = 0
        self._last_prefix_hash: str = ""
        self._last_prompt_tokens: int = 0
        self.look: Optional[Callable[[], kept_texts.Now]] = None  # what has become of the files behind the messages
        self.now: Optional[kept_texts.Now] = None  # the last look
        self.had: Collection[str] = ()  # the files whose text was in the last request
        self.asked_at = 0.0  # when that was put together
        self.thinking_told: list[str] = []  # for the person: what the model thought and does not get back any more
        self.notes = ProjectNotes("")

    @property
    def _system(self) -> str:
        return self._sys_prompt + self.notes.text

    def start_request(self, user_prompt: str, prior_turns: Sequence[Mapping[str, Any]] = ()) -> None:
        """Seed byte-stable append-only messages from prior turns (verbatim, ignoring paged_out)."""
        self.messages = [{"role": "system", "content": self._system}]
        for turn in prior_turns:
            u = str(turn.get("user") or "").strip()
            a = str(turn.get("assistant") or "").strip()
            if u:
                self.messages.append({"role": "user", "content": u})
            if a:
                self.messages.append({"role": "assistant", "content": old_answers.kept(a, turn), **_thinking(turn.get("thought"))})
        self.messages.append({"role": "user", "content": user_prompt})
        self._stays = [self.messages[-1]]
        self._before = [str(turn.get("user") or "") for turn in prior_turns]

    def typed(self) -> str:
        """What the person has written, before this run and in it."""
        return "\n".join([*self._before, *(m["content"] for m in self._stays)])

    def record_message(self, words: str) -> None:
        """What the person wrote during the run, as the mailbox words it."""
        self.messages.append({"role": "user", "content": words})
        self._stays.append(self.messages[-1])

    def record_assistant_reply(self, reply: str, thinking: str = "") -> None:
        thought = _thinking(_thought(self, thinking))
        if reply or thought:
            self.messages.append({"role": "assistant", "content": kept_texts.written(reply, self.had, "reply", self.now), **thought})

    def record_tool_outcome(self, call: Mapping[str, Any], result: Mapping[str, Any], *, sources: Sequence[kept_texts.Source] = ()) -> None:
        tname = str(call.get("name") or "")
        body = str(result.get("raw_text") or json.dumps(with_shown_names(result), ensure_ascii=False))
        self.messages.append({"role": "user", "content": f"[TOOL_RESULT {tname}]\n{body}"})
        mailbox.mark_imitation(self.messages[-1])
        if sources:
            told, arguments = self.messages[-1], call.get("arguments") or {}
            sources = kept_texts.as_asked(sources, arguments, self.now, self.had)
            told["content"] = kept_texts.Kept(told["content"], sources, kept_texts.kind_of(tname, result), f"[TOOL_RESULT {tname}]\n", kept_texts.what_ran(tname, arguments))
            asked = next((m for m in reversed(self.messages) if m["role"] == "assistant"), None)
            if asked is not None:
                asked["content"] = kept_texts.Kept(asked["content"], [*getattr(asked["content"], "sources", ()), *sources], "reply")

    def record_parse_errors(self, errors: Sequence[str]) -> None:
        if errors:
            self.messages.append({
                "role": "user",
                "content": "[TOOL_PARSE_ERROR]\n" + "\n".join(f"- {e}" for e in errors) + "\nPlease emit valid JSON inside <tool_call>...</tool_call>.",
            })

    def record_cutoff_recovery(self, round_idx: int, think_tokens: int) -> None:
        self.messages.append({
            "role": "user",
            "content": (
                f"[OUTPUT CEILING REACHED on round {round_idx} after ~{think_tokens} reasoning tokens before emitting a tool call.]\n"
                "Do NOT re-plan from scratch. Keep reasoning brief and immediately emit the next concrete tool call(s) (e.g., write_file for the next 1-2 files or run tests)."
            ),
        })

    def current_prompt_tokens(self) -> int:
        return sum(estimate_tokens(m.get("content", "")) + _thinking_tokens(m) + 6 for m in self.messages)

    def compose(self) -> ComposedRequest:
        self.now, self.asked_at = self.look() if self.look is not None else None, time.time()
        if self.now is not None and self.notes.again(self.now):
            self.messages[0] = {"role": "system", "content": self._system}
        messages = [dict(m) for m in self.messages] if self.now is None else self.now.messages(self.messages)
        self.had = self.now.along() if self.now is not None else ()
        ptok = sum(estimate_tokens(m.get("content", "")) + _thinking_tokens(m) + 6 for m in messages)
        # Honest prefix cache accounting: if previous messages prefix stayed byte-identical, only delta is uncached!
        prev_prefix_str = "\n".join(m["content"] for m in messages[:-1])
        cur_hash = str(hash(prev_prefix_str))
        if self._last_prompt_tokens > 0 and ptok >= self._last_prompt_tokens:
            delta_tok = max(0, ptok - self._last_prompt_tokens)
        else:
            delta_tok = ptok
        self.cumulative_prompt_tokens += ptok
        self.uncached_delta_tokens += delta_tok
        self._last_prefix_hash = cur_hash
        self._last_prompt_tokens = ptok
        return ComposedRequest(
            mode="legacy",
            messages=messages,
            prompt_tokens=ptok,
            brick_ids=[],
            checkpoint_id=None,
            tail_only=False,
        )

    def thinks_less(self) -> bool:
        """The server has refused the request for its length (`thoughts.less`). False: there is no thinking that could leave."""
        if told := thoughts.less(self.messages):
            self.thinking_told.append(told)
            self._last_prompt_tokens = 0
        return bool(told)

    def relieve(self) -> dict[str, Any]:
        """Legacy overflow relief: lossy summarizing compaction of oldest middle turns (breaks prefix cache!). What the model thought leaves before that."""
        if having := [m for m in self.messages[:-3] if m.get("reasoning_content")]:
            freed = sum(map(_thinking_tokens, having))
            for m in having:
                del m["reasoning_content"]
            self._last_prompt_tokens = 0
            self.thinking_told.append(thoughts.told_all())
            return {"action": "thinking_left", "freed_tokens": freed}
        if len(self.messages) <= 4:
            return {"action": "none", "compacted_messages": 0}
        sys_msg = self.messages[0]
        keep_tail = self.messages[-3:]
        dropped = self.messages[1:-3]
        stays = [m for m in dropped if len(self._stays) > 1 and any(m is s for s in self._stays)]
        dropped = [m for m in dropped if not any(m is s for s in stays)]
        if not dropped:
            return {"action": "none", "compacted_messages": 0}
        dropped_tok = sum(estimate_tokens(m.get("content", "")) for m in dropped)
        summary_lines = [f"- ({m['role']}) {m['content'].splitlines()[0][:140]}" for m in dropped if m.get("content")]
        begins = f"[COMPACTED HISTORY · {len(dropped)} messages / ~{dropped_tok}t summarized]\n"
        rest_on_nothing = [line for line, m in zip(summary_lines[:20], (m for m in dropped if m.get("content"))) if not isinstance(m["content"], kept_texts.Kept)]
        summary_msg = {  # the task can be among these, so it stays when the rest is left out
            "role": "user",
            "content": kept_texts.made_of(begins + "\n".join(summary_lines[:20]), dropped, "steps", "".join(f"{line}\n" for line in (begins.strip(), *rest_on_nothing))),
        }
        self.messages = [sys_msg, summary_msg, *stays, *keep_tail]
        self.compactions += 1
        self.compaction_tokens_burned += dropped_tok
        # Compaction invalidates the whole linear prefix cache!
        self._last_prompt_tokens = 0
        return {"action": "compact", "compacted_messages": len(dropped), "dropped_tokens": dropped_tok}


def changed_elsewhere_text(names: Sequence[str]) -> str:
    """For the person."""
    return f"Changed while the agent works, and not by it. It knows: {', '.join(map(shown_name, names[:4]))}{f' and {len(names) - 4} more' if len(names) > 4 else ''}."


def changed_files_told(notices: Sequence[str]) -> str:
    """Behind the output of the command that changed the files, once: three notices whole, of every other file its name."""
    more = [n.partition("\n")[0] for n in notices[3:]]
    return "\n".join(["", *notices[:3], *more, *(["Earlier quotes of these files are from before this command too, and so is their text where they are loaded. read_file gives the new one."] if more else [])]) if notices else ""


class KVOSPolicy:
    """Composable KV-OS memory policy backed directly by `StudioKernel` (single state owner).

    v3.1 Architecture:
    - Workspace files live in reusable VRAM KV bricks (`[T0, file_1, ...]`), stored once, behind the chat's own system
      message. The agent's orders and its list of tools (Qwen4's `<tools>...</tools>`) stand behind the files, at the start of
      its first message. They stood in front of the files until December 26, 2026: then the chat, too, answered under
      "immediately emit your first tool call" once the agent had run, and every file was stored again for the agent's first run.
    - Within a turn, maintains a true multi-turn OpenAI `session_tail` (`assistant(tool_calls)` ->
      `tool(compact KV-OS result)`) so the model plans ONCE instead of suffering single-turn
      "Groundhog Day" re-planning, while compacting older `write_file` payloads once mounted in VRAM.
    """

    mode = "kv_os"

    def __init__(
        self,
        kernel: Any,
        tool_specs: Sequence[Mapping[str, Any]],
        *,
        n_ctx: int = KVOS_CONTEXT_WINDOW,
        output_floor: int = MIN_THINKING_MAX_TOKENS,
        slice_threshold_tokens: int = 8000,
        trial_id: str = "",
        compact_high_water: Optional[int] = None,
        compact_scope: str = "prompt",
        thread_id: str = "",
        room_ctx: Optional[int] = None,
        narrowed: bool = False,
        project_notes: "str | Callable[[], str]" = "",
    ) -> None:
        self.kernel = kernel
        thinking = getattr(getattr(kernel.adapter, "capability", lambda: None)(), "is_thinking_model", True)
        self.room = None if room_ctx is None else Room.of(min(room_ctx, n_ctx), thinking=thinking)  # None: the fixed limits hold
        self.put_aside: list[str] = []  # files that had to leave in this turn, for the model to know
        self.thread_id = thread_id or kernel.active_thread_id  # the conversation the model works for
        self._asker = after_edit.Asker()  # of the kept opening message: which files behind an old line stand in it as text
        self.after_edit_told: list[dict[str, Any]] = []  # what the opening messages of this run said about such files
        self.asked_file: dict[str, Any] = {}  # the files of the task whose text stands once more in the opening message, for the receipt
        self._asked_went: dict[str, Any] = {}  # the same, of the last request with it that the server has let in
        self._asked_text = ""  # what the kept opening message has of it
        self._no_asked_text = False  # the server had no room for it in this answer
        self._opening_files: set[str] = set()  # loaded files that the kept opening message tells about
        self._opening_joined: set[str] = set()  # bricks that the kept opening message says are joined
        self._not_whole: set[str] = set()  # loaded bricks that are cut or only named in the opening message
        self.left_out: list[str] = []  # files the model does not have whole: put aside, cut or only named. For the person
        self.n_ctx = int(n_ctx)
        self.output_floor = int(output_floor)
        self.compact_scope = compact_scope
        # nobody chose a length for the talk: it is folded when the request would be too long for the server, not sooner
        self._fold_by_room = self.room is not None and compact_scope == "prompt" and compact_high_water in (None, CONTEXT_COMPACT_HIGH_WATER)
        if self.room is not None:
            self.output_floor = min(self.output_floor, self.room.answer)
        eff_limit = (
            default_compact_high_water(self.n_ctx, self.output_floor)
            if compact_high_water is None
            else compact_high_water
        ) if not self._fold_by_room else 0
        self.compact_high_water = self.room.prompt if self._fold_by_room else validate_compaction(
            eff_limit, compact_scope, self.n_ctx, self.output_floor
        )
        self._in_front: set[str] = set()  # loaded bricks that stand whole in the opening message or as bricks before it
        self._read_of: dict[str, tuple[str, str]] = {}  # tool call -> (file, its hash) of what was read whole
        self._capsules = 0  # earlier requests of this conversation at the start of `round_trace`
        self._talk_seen = 0  # messages of the talk that the last request had
        self.slice_threshold_tokens = int(slice_threshold_tokens)
        self.tool_specs: list[dict[str, Any]] = [dict(sp) for sp in tool_specs]
        self.openai_tools: list[dict[str, Any]] = format_openai_tools(self.tool_specs)
        self._use_native_tools: bool = bool(self.openai_tools and adapter_sends_native_tools(kernel.adapter))
        # Only real KV bricks replace the system message, so only behind them the orders and, if they do not stand in front (`_own_front`), the tools are written out.
        self._tools_in_bricks: bool = bool(
            self._use_native_tools and getattr(kernel.adapter, "supports_kv_bricks", False)
        )
        self._sys_prompt = _format_tool_schema_block(
            self.tool_specs,
            mode="kv_os",
            native_tools=self._use_native_tools,
        )
        if trial_id:
            self._sys_prompt = (
                f"Comparison session {trial_id}. You are a coding agent. "
                "Use only the declared tools. Inspect changes and report honestly what you verified."
            )
        self.notes = ProjectNotes(project_notes)
        reg = None if trial_id or narrowed else getattr(kernel, "tool_registry", None)  # it names tools that are switched off
        if reg is not None:
            try:
                reg.refresh_skills_and_rules()  # as they are now: one may be new, gone, hidden, or have lost a passage
                dir_info = reg.build_compact_directory(told=self.notes.text)
                dir_txt = str(dir_info.get("directory_text") or "").strip()
                if dir_txt:
                    self._sys_prompt = f"{self._sys_prompt}\n\n{dir_txt}"
            except Exception:
                pass
        if narrowed and self.tool_specs:
            self._sys_prompt = f"{self._sys_prompt}\n\nThe person allows only these tools for this question: {', '.join(sp['name'] for sp in self.tool_specs)}. If the work needs another one, say so."
        if not trial_id and (self.tool_specs or not narrowed) and (own := project_python.line(kernel.workspace_root)):
            self._sys_prompt = f"{self._sys_prompt}\n\n{own}"
        self._own_words = self._sys_prompt
        # What stands in front of the stored files. The same for every question and every start, also when the person allows fewer tools: that is said behind the
        # files. None: as for the chat, for a server that holds one copy of a file, which would be stored anew with every change between the two
        self._own_front: Optional[str] = front_with_tools(FRONT_MESSAGE) if isinstance(kernel.adapter, HeliosAdapter) and adapter_sends_native_tools(kernel.adapter) else None
        if trial_id and self._tools_in_bricks:  # a comparison stores its files anew, so that none of its sides finds them there
            session = f"Comparison session {trial_id}. {FRONT_MESSAGE}"
            self._own_front = front_with_tools(session, self.openai_tools) if self._own_front else session
        self._front_tokens = estimate_tokens(self._own_front or "")  # in none of the files' counts
        self._put_notes_behind()
        from kvlink.os_core.ast_mount import ASTSymbolIndex  # here, because that module loads kvlink.studio

        self._ast_index = ASTSymbolIndex(kernel.workspace_root, read=kernel._text_for_search, cut_state=kernel._cut_state, left_out=kernel.left_out_for_models)
        self.user_request: str = ""
        self._first_messages: list[dict[str, Any]] = []  # from the person, before the first request of the run
        self._later_messages: list[dict[str, Any]] = []  # the others. They stand in the tail too
        self.mutation_notices: dict[str, str] = {}  # file that a command changed since the agent read it -> the newest notice, which stands behind that command
        self.mutable_paths: set[str] = set()
        self.round_trace: list[str] = []
        self.session_tail: list[dict[str, Any]] = []
        self._folded_step_notes: list[str] = []
        self._tail_call_seq: int = 0
        self._opening_user_text: Optional[str] = None
        self._opening_rests_on: Any = None  # the cuts in its files and the earlier answers that it left out
        self.now = kept_texts.Now(None)  # the last look at what has become of the files behind the talk
        self.moved: Collection[str] = ()  # files that the agent itself has read and then moved or deleted: nobody hid them
        self.had: frozenset[str] = frozenset()  # the files whose text was in the last request. What the model writes then rests on them
        self._opening_had: frozenset[str] = frozenset()  # those in the opening message
        self._in_front_changed = False  # the system text or the opening was written again without something
        self.asked_at = 0.0  # when the last request was put together
        self.thinking_told: list[str] = []  # for the person: what the model thought and does not get back any more
        self.sums: Any = None  # `thought_sums.Sums`, if longer thinking is summed up beside the work
        self._no_thinking_of = 0  # earlier answers whose thinking has no room
        self.thinker = ""  # the model that thinks in this run
        self._to_sum: list[tuple[int, dict[str, Any]]] = []  # (step, its message) whose thinking is not long enough together yet
        self._summed: list[tuple[thought_sums.Group, list[dict[str, Any]]]] = []  # asked for, and still whole in these messages
        self._steps_said = 0  # answers of the model in this run, with and without tools
        self._thought_of: set[str] = set()  # cuts and hidden files after which the thinking from before them was forgotten
        self._orders_behind: Optional[bool] = None  # does the opening message hold the orders, because files are stored in front of it
        # Rust-inspired ownership state:
        # - `_mut_borrows`: last <=2 edited files kept standalone as Hot T2 `&mut` bricks (~150ms recompile)
        # - `_turn_borrows`: files read/edited in the active turn ('turn lifetime pin — un-evictable mid-turn!)
        # - `_read_counts`: per-turn `(path, hash)` read counts for thrash circuit-breaker
        self._mut_borrows: list[str] = []
        self._turn_borrows: set[str] = set()
        self._read_counts: dict[tuple[str, str], int] = {}
        # KVDeck-OS v3.5 Checkpoint-Composed Frozen-H_bus state:
        # When `_freeze_h_bus_mid_turn=True` (enabled by CodingAgentRunner), mid-turn reads/edits stay
        # strictly in the append-only tail so Helios `(H_bus, tail_token_ids)` prefix caching hits at
        # ~25-55ms TTFT; dirty/touched files flush into fresh `&T` KV crates cleanly at checkpoints!
        self._freeze_h_bus_mid_turn: bool = False
        self._dirty_files: set[str] = set()
        self.not_loaded: set[str] = set()  # files that a command of this run changed and that are not loaded for that
        self._turn_touched_files: list[str] = []
        self.checkpoint_flushes: int = 0
        self.crates_packed: int = 0
        self._replaced: list[dict[str, Any]] = []  # single files that now stand in a group and are still on the server
        # Persist LRU across multi-snap turns on StudioKernel (never lose track of inherited bricks!)
        shared_lru = getattr(kernel, "_coding_files_lru", None)
        if not isinstance(shared_lru, list):
            shared_lru = []
            try:
                kernel._coding_files_lru = shared_lru
            except Exception:
                pass
        self.mounted_files_lru: list[str] = shared_lru
        self._sync_lru_with_active_bricks()
        self.command_t3_outputs: dict[str, str] = {}
        self.offloads: int = 0
        self.extract_tokens_total: int = 0
        self.extract_ms_total: float = 0.0
        self.compose_ms_total: float = 0.0
        self.cumulative_prompt_tokens: int = 0

    def _put_notes_behind(self) -> None:
        self._sys_prompt = self._own_words + self.notes.text
        self._orders: str = (
            render_qwen_tools_system_prompt(self._sys_prompt, self.openai_tools)
            if self._tools_in_bricks and "\n<tools>\n" not in (self._own_front or "")
            else self._sys_prompt
        )

    def _sync_lru_with_active_bricks(self) -> None:
        """Keep `mounted_files_lru` synchronized with mounted non-T0 file bricks (cold files front-loaded)."""
        active_files: list[str] = []
        for b in list(getattr(self.kernel, "active_bricks", []) or []):
            if b.get("tier") in ("T0", "W0") or b.get("id") in ("t0_repo_anchor", "w0_working_memory"):
                continue
            members = b.get("members") or () if self.room is not None else ()
            for rel in (str(b.get("file") or "").strip(), *map(str, members)):
                if rel and rel not in active_files:
                    active_files.append(rel)
        active_set = set(active_files)
        # Drop evicted/offloaded entries no longer in active_bricks
        self.mounted_files_lru[:] = [p for p in self.mounted_files_lru if p in active_set]
        # Backfill inherited bricks not yet tracked (cold docs/tests first so src/ stays hot!)
        missing = [p for p in active_files if p not in self.mounted_files_lru]
        if missing:
            cold_missing = [p for p in missing if _is_cold_eviction_candidate(p)]
            hot_missing = [p for p in missing if not _is_cold_eviction_candidate(p)]
            self.mounted_files_lru[:0] = cold_missing + hot_missing

    def _needed_files(self) -> set[str]:
        """What the task names and what the agent has read or edited in this run. These are the last to be left out."""
        with self.kernel._lock:
            here = {str(f) for b in (*self.kernel.active_bricks, *self.kernel.vault_bricks.values()) for f in (b.get("file"), *(b.get("members") or ())) if f}
        return self._turn_borrows | set(named_in(self._asked(), here))

    def _asked(self) -> str:
        """The task and what the person wrote during it."""
        return "\n".join([self.user_request, *(m["content"] for m in (*self._first_messages, *self._later_messages))])

    def start_request(self, user_prompt: str, prior_turns: Sequence[Mapping[str, Any]] = ()) -> None:
        if self._freeze_h_bus_mid_turn and hasattr(self.kernel, "enable_coding_symbol_anchor"):
            self.kernel.enable_coding_symbol_anchor()
        self.user_request = str(user_prompt or "")
        self._first_messages, self._later_messages = [], []
        self.mutation_notices = {}
        self.round_trace = []
        self.session_tail = []
        self._folded_step_notes = []
        self._steps_said, self._to_sum, self._summed = 0, [], []
        self._tail_call_seq = 0
        self._opening_user_text = None
        self._mut_borrows = []
        self._turn_borrows = set()
        self._read_counts, self._read_of, self._talk_seen = {}, {}, 0
        # Retain any previously failed dirty files in self._dirty_files so a later checkpoint can retry them.
        self._turn_touched_files = []
        self.command_t3_outputs = {}
        self._sync_lru_with_active_bricks()
        # Preserve rich <= 1,200-char Turn Capsules across snaps (W0 + VRAM bricks carry code state!)
        most_u, most_a, turns = 400, 1200, list(prior_turns)[-4:]
        if self.room is not None:  # as many of the last ones, whole, as an eighth of the talk's room holds
            most_u = most_a = left = max(4 * (400 + 1200), 3 * self.room.talk(self.room.files) // 8)
            turns = []
            for turn in reversed(list(prior_turns)):
                left -= len(str(turn.get("user") or "")) + len(str(turn.get("assistant") or ""))
                if turns and left < 0:
                    break
                turns.insert(0, turn)
        turns, gone = thoughts.Room().fits(turns, TARGET_TAIL_TOKENS if self.room is None else self.room.talk(self.room.files) // 8)  # beside them
        self._no_thinking_of = gone  # of so many earlier answers
        self.thinking_told = [thoughts.told(gone)] if gone > self._told_before() else []
        self._capsules = 0
        for idx_t, turn in enumerate(turns, start=1):
            if turn.get("paged_out"):
                continue
            u = cut_at_line(str(turn.get("user") or "").strip(), most_u, of="that request")
            a = cut_at_line(str(turn.get("assistant") or "").strip(), most_a, of="that answer")
            if u or a:
                goal = f"[Prior Turn Capsule #{idx_t}]\nGoal: {u}\nOutcome: "
                self.round_trace.append(old_answers.kept(f"{goal}{a}", turn, goal) if a else f"{goal}{a}")
                self._capsules += 1
                if turn.get("thought"):  # as text: the steps are gone, and answers of the model without a call among its messages make it stop early
                    self.round_trace.append(kept_texts.like(turn["thought"], f"[What you thought during #{idx_t}, before that outcome. The person may not have read it]\n{turn['thought']}"))
                    self._capsules += 1

    def render_safe_t0_manifest(
        self,
        files: Sequence[str],
        outlines: Optional[Mapping[str, str]] = None,
    ) -> str:
        """Law #15 Addendum (`t0_anchor` hygiene): NEVER bake mutable-file v1 symbols into immutable `t0_anchor`.

        Static files may carry concise symbol outlines; mutable/edited files carry path-only handles so
        the immutable T0 anchor never contradicts a live hot-swapped v2 brick.
        """
        lines: list[str] = ["### WORKSPACE MANIFEST"]
        for rel in files:
            p = str(rel or "").strip()
            if not p:
                continue
            if p in self.mutable_paths:
                lines.append(f"- {shown_name(p)} (mutable — read live brick for current signatures)")
            else:
                out = str((outlines or {}).get(p) or "").strip()
                lines.append(f"- {shown_name(p)}: {out}" if out else f"- {shown_name(p)}")
        return "\n".join(lines)

    def choose_hotswap_action(
        self,
        *,
        read_flag: bool,
        gen_tokens: int = 0,
        behavioral_digest_changed: bool = True,
        context_tokens: int = 49152,
        thinking_open: bool = True,
    ) -> dict[str, Any]:
        """Delegate hot-swap policy to the locked Wave 1-D 3-Regime Production Matrix."""
        return route_hotswap_regime(
            read_flag=read_flag,
            gen_tokens=gen_tokens,
            behavioral_digest_changed=behavioral_digest_changed,
            context_tokens=context_tokens,
            thinking_open=thinking_open,
        )

    def record_message(self, words: str) -> None:
        """What the person wrote during the run, as the mailbox words it. The task stays, and nothing before this changes."""
        message = {"role": "user", "content": words}
        if not self.session_tail and self._opening_user_text is None:
            self._first_messages.append(message)
        else:
            self._later_messages.append(message)
            self.session_tail.append(message)

    def _estimate_session_tail_tokens(self) -> int:
        tok = 0
        for m in self.session_tail:
            tok += estimate_tokens(str(m.get("content") or "")) + _thinking_tokens(m) + 6
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") if isinstance(tc, Mapping) else {}
                tok += estimate_tokens(str(fn.get("name") or "")) + estimate_tokens(str(fn.get("arguments") or "")) + 8
        return tok

    def checkpoint_due(self, prompt_tokens: int, tail_tokens: int, brick_tokens: int = 0) -> bool:
        """Use the assembled prompt estimate or just retained tool history, never reasoning length."""
        if self._fold_by_room:
            return prompt_tokens > self.compact_high_water  # `ComposedRequest.safe_tokens`
        if self.room is not None:  # a big deck is no reason to fold the talk sooner than behind a small one
            prompt_tokens -= max(0, brick_tokens - MAX_HOT_BRICK_TOKENS)
        tokens = prompt_tokens if self.compact_scope == "prompt" else tail_tokens
        return tokens > self.compact_high_water

    def _compact_older_tail_turns(
        self,
        keep_recent_turns: int = 4,
        target_tail_tokens: int = TARGET_TAIL_TOKENS,
        *,
        force: bool = True,
    ) -> None:
        """Fold bulky tool spans strictly older than `keep_recent_turns` into concise prose summaries.

        Empirical Law #20 (In-Context Imitation Guard): NEVER replace `assistant.tool_calls[].arguments`
        with synthetic placeholder strings (`"[compacted ...]"`), because LLMs imitate their own recent
        `tool_calls` arguments verbatim on the next `write_file` call! Instead, keep the most recent
        `keep_recent_turns` tool turns 100% verbatim and fold strictly older bulky spans (`write_file`,
        `edit_file`, `run_command`, `read_file`, `grep_code`, `list_files`) into compact non-tool-call
        prose notes so `tail_tokens` stays bounded (~6k-14k) across 48-64 rounds.

        When `force=False` (checkpoint hysteresis for Helios `(H_bus, tail_token_ids)` prefix caching),
        skip compaction while `session_tail` is at or below the configured tail limit so `messages[1]` and
        prior tail turns remain 100% byte-identical and append-only between checkpoints!
        """
        if not force and (
            self.compact_scope != "tail" or self._estimate_session_tail_tokens() <= self.compact_high_water
        ):
            return
        keeps = [keep_recent_turns, min(keep_recent_turns, 3), min(keep_recent_turns, 2)]
        if self._fold_by_room:  # as many of the last steps as half the room of the talk holds, at least the last one
            target_tail_tokens, size, steps = self.room.after_fold(self._loaded_tokens()), 0, 0
            for m in reversed(self.session_tail):
                size += sure(estimate_tokens(str(m.get("content") or "") + str(m.get(thoughts.FIELD) or "") + json.dumps(m.get("tool_calls") or "")))
                if size > target_tail_tokens:
                    break
                steps += bool(m.get("tool_calls"))
            keeps = [max(1, steps)]
        for eff_keep in keeps:
            spans: list[tuple[int, int, bool]] = []
            i = 0
            n = len(self.session_tail)
            while i < n:
                m = self.session_tail[i]
                if m.get("role") == "assistant" and m.get("tool_calls"):
                    j = i + 1
                    while j < n and self.session_tail[j].get("role") == "tool":
                        j += 1
                    span_chars = sum(
                        len(str((tc.get("function") or {}).get("arguments") or ""))
                        for tc in (m.get("tool_calls") or [])
                        if isinstance(tc, Mapping)
                    ) + sum(
                        len(str(tm.get("content") or ""))
                        for tm in self.session_tail[i + 1 : j]
                    )
                    spans.append((i, j, span_chars > 500))
                    i = j
                else:
                    i += 1

            cutoff_idx = len(spans) - max(0, int(eff_keep))
            if cutoff_idx <= 0:
                return

            vram_files = {
                str(b.get("file") or "")
                for b in list(getattr(self.kernel, "active_bricks", []) or [])
                if b.get("file") and b.get("residency") == "VRAM_ACTIVE"
            }
            old_spans = [sp for sp in spans[:cutoff_idx] if sp[2]]
            if not old_spans:
                if self._estimate_session_tail_tokens() <= target_tail_tokens:
                    return
                continue

            # Rebuild session_tail replacing only strictly-old bulky spans with clean prose pairs
            # (never mutating any surviving `tool_calls` JSON!).
            old_start_map = {st: en for st, en, _ in old_spans}
            rebuilt: list[dict[str, Any]] = []
            idx = 0
            while idx < n:
                if idx in old_start_map:
                    end_idx = old_start_map[idx]
                    asst_m = self.session_tail[idx]
                    notes: list[str] = []
                    changed: list[str] = []
                    for tc in asst_m.get("tool_calls") or []:
                        fn = tc.get("function") if isinstance(tc, Mapping) else {}
                        fname = str(fn.get("name") or "")
                        raw_args = str(fn.get("arguments") or "")
                        try:
                            parsed = json.loads(raw_args)
                        except Exception:
                            parsed = {}
                        if fname in ("write_file", "edit_file") and isinstance(parsed, dict) and parsed.get("path"):
                            changed.append(str(parsed["path"]))
                        if fname == "write_file" and isinstance(parsed, dict):
                            rel_p = str(parsed.get("path") or "")
                            loc = str(parsed.get("content") or "").count("\n") + 1
                            loc_tag = "in VRAM_ACTIVE" if rel_p in vram_files else "on disk"
                            notes.append(f"wrote {shown_name(rel_p)} ({loc}L, {loc_tag})")
                        elif fname == "edit_file" and isinstance(parsed, dict):
                            notes.append(f"edited {shown_name(parsed.get('path') or '?')}")
                        elif fname == "read_file" and isinstance(parsed, dict):
                            notes.append(f"read {shown_name(parsed.get('path') or '?')}")
                        elif fname == "run_command" and isinstance(parsed, dict):
                            cmd_s = re.sub(r"\s+", " ", str(parsed.get("command") or "")).strip()[:72]
                            notes.append(f"ran `{cmd_s}`")
                        else:
                            notes.append(f"ran {fname}")
                    tool_summaries: list[str] = []
                    for tm in self.session_tail[idx + 1 : end_idx]:
                        txt = str(tm.get("content") or "").strip()
                        if not txt:
                            continue
                        nz_lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
                        if not nz_lines:
                            continue
                        first_ln = nz_lines[0][:110]
                        if str(tm.get("name") or "") == "run_command" and len(nz_lines) >= 2:
                            # Keep exit line + final summary line (pass/fail count or error tail)
                            exit_ln = next((ln for ln in nz_lines[:3] if ln.startswith("exit=")), nz_lines[0])[:80]
                            tail_ln = nz_lines[-1][:110]
                            tool_summaries.append(f"{exit_ln} -> {tail_ln}")
                        else:
                            tool_summaries.append(first_ln)
                    bullet = "- " + "; ".join(notes[:6])
                    if tool_summaries:
                        bullet += " => " + " | ".join(tool_summaries[:3])
                    # Empirical Law #20 Addendum: NEVER inject synthetic folded summaries into
                    # `role="assistant"` turns (models imitate repeated assistant prose and exit early!).
                    # Store in user-side `_folded_step_notes` and delete the old span cleanly from `session_tail`.
                    self._folded_step_notes.append(kept_texts.made_of(bullet[:420], self.session_tail[idx:end_idx], "steps", "- ", dict.fromkeys(changed)))
                    if str(asst_m.get(thoughts.FIELD) or "").startswith(thoughts.SUM_UP):  # it is short, and it is what matters of the step
                        self._folded_step_notes.append(asst_m[thoughts.FIELD])
                    if len(self._folded_step_notes) > 48 and self.room is None:
                        self._folded_step_notes = self._folded_step_notes[-48:]
                    idx = end_idx
                else:
                    rebuilt.append(self.session_tail[idx])
                    idx += 1
            self.session_tail = rebuilt
            if self._estimate_session_tail_tokens() <= target_tail_tokens:
                return

    def _compact_older_tail_write_args(self, keep_recent_turns: int = 4, *, force: bool = True) -> None:
        """Backward-compatible alias delegating to full `_compact_older_tail_turns()`."""
        self._compact_older_tail_turns(keep_recent_turns=keep_recent_turns, force=force)

    def record_assistant_reply(self, reply: str) -> None:
        # Strip tool_call payloads without inserting a `[tool_call]` token lookalike
        # (echoing `[tool_call]` into prompt history can cause models to imitate `[tool_call]` instead of `<tool_call>`).
        cleaned = written_calls.read_reply(reply)[2].strip()
        if cleaned:
            self.round_trace.append(kept_texts.written(f"Assistant: {cleaned[:600]}", self.had, now=self.now))

    def thinks_less(self) -> bool:
        """The server has refused a request with stored files for its length, although there should be room (`thoughts.less`). False: there is no thinking that could leave."""
        if told := thoughts.less(self.session_tail):
            self.thinking_told.append(told)
        return bool(told)

    def _told_before(self) -> int:
        """Of how many earlier answers the person was told in this conversation that their thinking has no room. From now on it is what is so now."""
        told = getattr(self.kernel, "agent_thinking_told", None)
        if told is None:
            return 0
        before, told[self.thread_id] = told.get(self.thread_id, 0), self._no_thinking_of
        return before

    def thinking_leaves(self) -> bool:
        """There is no room for the next request. What the model thought goes before anything else of the talk, the oldest first, until the talk is as short
        as folding would make it (`_compact_older_tail_turns`): so it does not happen again at the next step. Its last thinking stays. False: there is none."""
        room, freed = self.room, self.put_sums(anyway=True) if self.sums is not None else 0
        most = TARGET_TAIL_TOKENS if room is None else room.after_fold(self._loaded_tokens())
        earlier = [i for i, t in enumerate(self.round_trace[:self._capsules]) if getattr(t, "kind", "") == "thought"]
        if earlier:
            freed += sum(estimate_tokens(self.round_trace[i]) for i in earlier)
            self.round_trace = [t for i, t in enumerate(self.round_trace) if i not in earlier]
            self._capsules -= len(earlier)
            self._opening_user_text = None
            self._no_thinking_of += len(earlier)
            if self._no_thinking_of > self._told_before():
                self.thinking_told.append(thoughts.told(self._no_thinking_of))
        having = sorted([m for m in self.session_tail if m.get(thoughts.FIELD)][:-1], key=lambda m: m[thoughts.FIELD].startswith(thoughts.SUM_UP))  # sum-ups last
        gone: list[int] = []
        left = self._estimate_session_tail_tokens()
        for m in having:
            if left <= most:
                break
            left, freed = left - _thinking_tokens(m), freed + _thinking_tokens(m)
            gone.append(thoughts.step_of(m.pop(thoughts.FIELD)))
        if gone:
            self.thinking_told.append(thoughts.told_steps(min(gone), max(gone)))
        if left > most and (last := next((m for m in reversed(self.session_tail) if m.get(thoughts.FIELD)), None)) is not None:
            # one long thought: its end stays, and the talk stays whole. At least a quarter of what the talk may have, else the talk itself is what is long
            tokens = _thinking_tokens(last)
            if end := thoughts.shorter(last[thoughts.FIELD], 3 * max(most - (left - tokens), most // 4)):
                last[thoughts.FIELD] = end
                freed += tokens - _thinking_tokens(last)
                self.thinking_told.append(thoughts.told_end())
        # one that had neither words nor a call has nothing left in it
        self.session_tail = [m for m in self.session_tail if m.get("role") != "assistant" or m.get("content") or m.get("tool_calls") or m.get(thoughts.FIELD)]
        return freed > 0

    def record_assistant_turn(self, reply: str, calls: Sequence[Mapping[str, Any]], reader: Optional[written_calls.WrittenCalls] = None, thinking: str = "") -> list[str]:
        """Record a structured multi-turn assistant message with native `tool_calls` in `session_tail`. `reader`: has read this reply.
        `thinking`: what the model gets back of what it thought for it (`thoughts.step`)."""
        cleaned = (reader or written_calls.WrittenCalls()).words_of(reply)
        if cleaned:
            self.round_trace.append(kept_texts.written(f"Assistant: {cleaned[:600]}", self.had, now=self.now))
        if not self._freeze_h_bus_mid_turn:
            self._compact_older_tail_write_args(force=False)
        call_ids: list[str] = []
        self._steps_said += 1
        thought = _thinking(_thought(self, thinking))
        if calls:
            tcs_payload: list[dict[str, Any]] = []
            for c in calls:
                self._tail_call_seq += 1
                cid = str(c.get("id") or f"call_kvos_{self._tail_call_seq}")
                call_ids.append(cid)
                targs = c.get("arguments") if isinstance(c.get("arguments"), Mapping) else {}
                tcs_payload.append({
                    "id": cid,
                    "type": "function",
                    "function": {
                        "name": str(c.get("name") or ""),
                        "arguments": json.dumps(dict(targs), ensure_ascii=False),
                    },
                })
            self.session_tail.append({
                "role": "assistant",
                "content": kept_texts.written(cleaned if self.room is not None else cleaned[:600], self.had, now=self.now),
                **thought,
                "tool_calls": tcs_payload,
            })
        elif cleaned or thought:
            self.session_tail.append({"role": "assistant", "content": kept_texts.written(cleaned if self.room is not None else cleaned[:1200], self.had, now=self.now), **thought})
        if thought and self.sums is not None:
            self._to_sum.append((self._steps_said, self.session_tail[-1]))
            for group in thought_sums.groups([(n, m[thoughts.FIELD]) for n, m in self._to_sum if thoughts.FIELD in m]):
                self._summed.append((group, [m for n, m in self._to_sum if group.first <= n <= group.last]))
                self._to_sum = [(n, m) for n, m in self._to_sum if n > group.last]
                self.sums.ask(group, self.thread_id, self.thinker, self._typed)
        return call_ids

    def put_sums(self, anyway: bool = False) -> int:
        """Sum-ups that have come take the place of the thinking they stand for. All behind that place is read anew by the server, so only from there on
        where at least as much leaves as stands behind it. The newest stays whole until there is newer: the model is just carrying out what it thought
        there, and needs the details. `anyway`: the talk is written anew in any case, and room is short. Returns the tokens that left."""
        here = {id(m): i for i, m in enumerate(self.session_tail)}
        there = [(g, ms, text) for g, ms in (self._summed if anyway else self._summed[:-1]) if all(id(m) in here and thoughts.FIELD in m for m in ms) and (text := self.sums.got(g))]
        saves = [sum(map(_thinking_tokens, ms)) - estimate_tokens(text) for _, ms, text in there]
        for i, (_, ms, _) in enumerate(there):
            behind = sum(map(_message_tokens, self.session_tail[here[id(ms[0])] :])) - sum(saves[i:])
            if not anyway and sum(saves[i:]) < behind:
                continue
            for group, some, text in there[i:]:
                for m in some:
                    del m[thoughts.FIELD]
                some[0][thoughts.FIELD] = thought_sums.headed(group, text)
            done = {id(g) for g, _, _ in there[i:]}
            self._summed = [x for x in self._summed if id(x[0]) not in done]
            return sum(saves[i:])
        return 0

    def record_cutoff_recovery(self, round_idx: int, think_tokens: int) -> None:
        msg = (
            f"[OUTPUT CEILING REACHED on round {round_idx} after ~{think_tokens} reasoning tokens before emitting a tool call.]\n"
            "Do NOT re-plan already-completed files from scratch. Keep reasoning brief and immediately emit the next concrete tool call(s) "
            "(e.g., write_file for the next 1-2 files or run_command to verify tests)."
        )
        self.round_trace.append(f"[CUTOFF_RECOVERY R{round_idx}] nudged to emit concrete tool calls")
        self.session_tail.append({"role": "user", "content": msg})

    def _touch_file_lru(self, rel_path: str) -> None:
        if rel_path in self.mounted_files_lru:
            self.mounted_files_lru.remove(rel_path)
        self.mounted_files_lru.append(rel_path)
        if hasattr(self.kernel, "_touch"):
            self.kernel._touch([b["id"] for b in self.kernel.active_bricks if rel_path in (b.get("file"), *(b.get("members") or ()))])

    def _loaded_tokens(self) -> int:
        counted = bool(getattr(self.kernel.adapter, "supports_kv_bricks", False))  # by the server, once a file is compiled
        return sum(int(b.get("tokens") or 0) if counted and b.get("helios_brick_id") else as_file(int(b.get("tokens") or 0)) for b in self._loaded_bricks())

    def _read_entry(
        self, rel: str, numbered: str, result: Mapping[str, Any], chash: str, call_id: Optional[str], *, windowed: bool, loaded: bool,
    ) -> str:
        """What the agent gets for `read_file` when the server says its room: all of it, or whole lines and what is missing.

        A long text that is whole in front of the model already does not go a second time: a loaded file (asked again it does,
        so that a model that does not find its way there is not stuck), or one that was read whole and is still in the talk.
        """
        name = shown_name(rel)
        if len(numbered) > FEW_CHARS and not windowed:
            if loaded:
                return f"[{WHOLE_IN_FRONT}: {name} (hash={chash}). It is loaded, unchanged, and nothing is left out. With start_line and end_line you get lines with their numbers.]"
            above = [m for m in self.session_tail if self._read_of.get(str(m.get("tool_call_id"))) == (rel, chash)]
            if any(map(self._look().goes_along, (m.get("content") for m in above))):  # else a sentence stands there that says: read it again
                return f"[YOU HAVE READ THIS FILE WHOLE ABOVE: {name} (hash={chash}). It has not changed. With start_line and end_line you get lines with their numbers.]"
        first, last, total = (int(result.get(key) or 0) for key in ("start_line", "end_line", "total_lines"))
        added = sum(sure(estimate_tokens(str(m.get("content") or ""))) for m in self.session_tail[self._talk_seen:])
        entry = read_window(rel, numbered, first=first or 1, last=last, total=total, max_chars=self.room.read_chars(self._loaded_tokens(), added))
        if entry:
            return entry
        if not windowed and call_id:
            self._read_of[str(call_id)] = (rel, chash)
        return f"[READ_WINDOW {name} L{first}..{last}]\n{numbered}" if windowed else f"[READ_FILE {name}, whole]\n{numbered}"

    def _output_chars(self, least: int) -> int:
        return least if self.room is None else self.room.output_chars(self._loaded_tokens(), least)

    def _forget_loaded_texts(self) -> None:
        """The talk was folded and the files that were read are loaded now: their long texts in what stays of the talk go, or they would be there twice."""
        for m in self.session_tail:
            rel, chash = self._read_of.get(str(m.get("tool_call_id")), ("", ""))
            if not rel or len(str(m.get("content") or "")) <= FEW_CHARS:
                continue
            brick, _, stored = self._find_mounted_file(rel)
            if brick is not None and stored == chash and not brick.get("sliced"):
                m["content"] = f"[{WHOLE_IN_FRONT}: {shown_name(rel)} (hash={chash}). It was read here and is loaded now.]"
                del self._read_of[str(m.get("tool_call_id"))]

    def fold_talk(self) -> None:
        """Older steps become short notes in a new opening message, and the server reads the talk again."""
        self._compact_older_tail_turns(keep_recent_turns=4, force=True)
        self._forget_loaded_texts()
        self._opening_user_text = None
        # A short old quote may stay where the notice of the change is folded: the notice is said again, once, behind the newest step.
        told = [str(m.get("content") or "") for m in self.session_tail]
        view = self.kernel.model_view(self.thread_id)
        gone = [rel for rel, notice in self.mutation_notices.items() if not any(notice.strip() in t for t in told) and self.kernel.model_may_see(rel, view)]
        last = next((m for m in reversed(self.session_tail) if m.get("role") in ("tool", "user") and not any(m is p for p in self._later_messages)), None)
        if gone and last is not None:
            self.mutation_notices.update({rel: f"[file_changed {shown_name(rel)} · by a command, in an earlier step]" for rel in gone})
            last["content"] = kept_texts.like(last.get("content"), "\n".join([f"{last.get('content') or ''}\n", *(self.mutation_notices[rel] for rel in gone), "What stands above from before that step is their old text. Read again what you need of it."]))

    def _append_tail_tool_result(self, tool_call_id: Optional[str], tname: str, content: str) -> None:
        if not tool_call_id:
            return
        content = str(content or "")
        if len(content) > 12500 and self.room is None:
            content = cut_at_line(content, 12200, of="this result")
        self.session_tail.append({
            "role": "tool",
            "tool_call_id": str(tool_call_id),
            "name": str(tname),
            "content": content,
        })
        mailbox.mark_imitation(self.session_tail[-1])

    def _find_mounted_file(self, rel: str) -> tuple[Optional[dict[str, Any]], bool, str]:
        """Locate `rel` in active_bricks either as a standalone file brick or inside an immutable `&T` crate."""
        for b in list(getattr(self.kernel, "active_bricks", []) or []):
            if b.get("file") == rel:
                return b, False, str(b.get("content_hash") or _sha16(str(b.get("content") or "")))
            if b.get("kind") == "crate" and rel in (b.get("members") or ()):
                mh = (b.get("member_hashes") or {}).get(rel)
                if not mh:
                    mc = (b.get("member_contents") or {}).get(rel, "")
                    mh = _sha16(mc)
                return b, True, str(mh)
        return None, False, ""

    def _touch_mut_borrow(self, rel: str) -> None:
        if not rel:
            return
        if rel in self._mut_borrows:
            self._mut_borrows.remove(rel)
        self._mut_borrows.append(rel)
        if len(self._mut_borrows) > 2:
            self._mut_borrows = self._mut_borrows[-2:]

    def pack_immutable_crates(self) -> dict[str, Any]:
        """Engine Law #2 (Rust Crate Packing): pack small untouched `&T` files into cohesive 4k-6k crates.

        Keeps active `&mut` edited files (`_mut_borrows`) and large files (`>= 10k` chars) standalone,
        while packing sibling small files by directory so 12-40 small files live simultaneously inside
        2-4 GPU bricks with sharp GDN `decay_blend` fidelity and ZERO page-fault thrashing!

        Only where the server is short of room for the files as they are: a group saves the state of each file, but it has to
        be compiled, and every file behind it again. Groups that are there stay groups when room comes back.
        """
        over = self._too_much()
        if over is not None and over[0] <= 0 and over[1] <= 0:
            return {"action": "none", "packed_files": 0, "crates": sum(b.get("kind") == "crate" for b in self.kernel.active_bricks)}
        active = list(getattr(self.kernel, "active_bricks", []) or [])
        mut_set = set(self._mut_borrows[-2:])
        view = self.kernel.model_view(self.thread_id)

        # Gather standalone small packable files AND existing crates in the same directories
        packable_singles: list[dict[str, Any]] = []
        existing_crates: dict[str, dict[str, Any]] = {}
        non_t0_count = 0
        for b in active:
            if b.get("tier") in ("T0", "W0") or b.get("id") in ("t0_repo_anchor", "w0_working_memory"):
                continue
            non_t0_count += 1
            if b.get("kind") == "crate":
                existing_crates[b["id"]] = b
                continue
            rel = str(b.get("file") or "").strip()
            body = str(b.get("content") or "")
            if (
                rel
                and not b.get("pinned")
                and not b.get("sliced")
                and rel not in mut_set
                and self.kernel.model_may_see(rel, view)  # or a group would be hidden as a whole
                and len(body) < CRATE_MAX_SINGLE_CHARS
            ):
                packable_singles.append(b)

        if len(packable_singles) < 3 or non_t0_count <= CRATE_PACK_MIN_SINGLE_FILES:
            return {"action": "none", "packed_files": 0, "crates": len(existing_crates)}

        # Collect all member (path, text) pairs from packable singles + existing crates (re-packing cleanly)
        member_texts: dict[str, str] = {}
        replaced_ids: set[str] = set()
        for b in packable_singles:
            rel = str(b["file"])
            member_texts[rel] = str(b.get("content") or "")
            replaced_ids.add(b["id"])
        for cid, cb in existing_crates.items():
            replaced_ids.add(cid)
            mc = cb.get("member_contents") or {}
            for m in cb.get("members") or []:
                if m not in member_texts and m not in mut_set and m in mc:
                    member_texts[m] = str(mc[m])

        # Format each member with a clean `### FILE:` header for cohesive packing
        formatted_pairs: list[tuple[str, str]] = [
            (rel, f"### FILE: {shown_name(rel)}\n{txt.rstrip()}\n")
            for rel, txt in sorted(member_texts.items())
        ]
        packed_groups = pack_cohesive_files(
            formatted_pairs,
            target_chars=CRATE_TARGET_CHARS,
            max_chars=CRATE_MAX_CHARS,
        )

        # Ensure >= 2 non-T0 bricks remain if we started with >= 2 (keeps T0 repo anchor active!)
        kept_non_t0 = sum(
            1
            for b in active
            if b["id"] not in replaced_ids
            and b.get("tier") not in ("T0", "W0")
            and b.get("id") not in ("t0_repo_anchor", "w0_working_memory")
        )
        if kept_non_t0 + len(packed_groups) < 2:
            return {"action": "none", "packed_files": 0, "crates": len(existing_crates)}

        # A singleton can keep its existing standalone brick. If it came from
        # an old crate, that crate is being replaced and there is no standalone
        # brick to keep. Build a one-member crate for that file instead.
        standalone_paths = {str(b["file"]) for b in packable_singles}
        new_crate_bricks: list[dict[str, Any]] = []
        kept_single_paths: set[str] = set()
        dir_counters: dict[str, int] = {}
        for grp in packed_groups:
            members = list(grp.get("members") or [])
            if not members:
                continue
            if len(members) == 1 and members[0] in standalone_paths:
                kept_single_paths.add(members[0])
                continue
            parent_dir = str(Path(members[0]).parent.as_posix())
            dir_lbl = "root" if parent_dir in ("", ".") else parent_dir
            dir_slug = re.sub(r"[^a-zA-Z0-9]+", "_", dir_lbl).strip("_") or "root"
            p_idx = dir_counters.get(dir_slug, 0)
            dir_counters[dir_slug] = p_idx + 1
            cid = f"crate_{dir_slug}_{p_idx}"
            body = str(grp.get("text") or "")
            chash = _sha16(body)
            prev_cb = existing_crates.get(cid)
            if prev_cb is not None and str(prev_cb.get("content_hash") or "") == chash:
                # Bit-identical crate already live in VRAM -> preserve GPU handle (0ms no-op!)
                new_crate_bricks.append(prev_cb)
                continue
            new_crate_bricks.append({
                "id": cid,
                "entity_id": cid,
                "title": f"crate:{dir_lbl} ({len(members)} files)",
                "file": None,
                "crate_dir": dir_lbl,
                "tier": "T1",
                "kind": "crate",
                "members": members,
                "member_contents": {m: member_texts[m] for m in members},
                "member_hashes": {m: _sha16(member_texts[m]) for m in members},
                "residency": "TEXT_ONLY",
                "rev": (int(prev_cb.get("rev", 1)) + 1) if prev_cb else 1,
                "pinned": False,
                "tokens": max(64, estimate_tokens(body)),
                "content": body,
                "content_hash": chash,
                "tags": ["crate", "immutable_t1"],
                "excised_ranges": [],
            })

        if not new_crate_bricks:
            return {"action": "none", "packed_files": 0, "crates": len(existing_crates)}

        # Keep any lone files that didn't group with a sibling
        unpacked_ids = {b["id"] for b in packable_singles if str(b.get("file") or "") in kept_single_paths}
        drop_ids = replaced_ids - unpacked_ids
        packed_file_count = sum(len(cb["members"]) for cb in new_crate_bricks)
        before_n = len(active)

        with self.kernel._lock:
            remaining = [b for b in self.kernel.active_bricks if b["id"] not in drop_ids]
            self.kernel.active_bricks = self.kernel._order_bricks_by_laws(remaining + new_crate_bricks)
            self.kernel.bus_revision += 1

        after_n = len(self.kernel.active_bricks)
        self._replaced = [b for b in active if b["id"] in drop_ids and b.get("helios_brick_id")]
        self.crates_packed += 1
        return {
            "action": "pack_crates",
            "packed_files": packed_file_count,
            "crates": len(new_crate_bricks),
            "bricks_before": before_n,
            "bricks_after": after_n,
            "path": f"{len(new_crate_bricks)} crates ({packed_file_count} files)",
        }

    def _groups_are_there(self) -> None:
        """The groups are compiled, so the server has let go of the single files that they replace."""
        if self._replaced:
            self._replaced = []
            self.kernel._metrics_cache_ts = 0.0  # what was kept of the server's numbers is old now

    def flush_dirty_bricks(self, *, sync: bool = True) -> dict[str, Any]:
        """KVDeck-OS v3.5 Checkpoint Flush: promote dirty/touched files to KV bricks & pack cohesive `&T` crates.

        Called at Mid-Turn Compaction Checkpoints and Turn/Snap Completion so mid-turn `H_bus` stays
        100% frozen for Helios `(H_bus, tail_token_ids)` prefix caching while every completed turn/snap
        publishes fresh relocatable KV crates into GPU VRAM!
        """
        candidates = sorted(self._dirty_files | set(self._turn_touched_files))
        flushed: list[str] = []
        failed_files: list[dict[str, str]] = []
        retained_dirty: set[str] = set()
        if candidates:
            # Never compact away tool evidence if the source checkpoint cannot be built.
            # Leave dirty candidates pending on failure, and let the runner record the error.
            with self.kernel.defer_kv_sync(), self.kernel.graph.many_files():
                for rel in candidates:
                    if not rel or is_ephemeral_scratch_path(rel):
                        continue
                    try:
                        text, rel_posix, _, _ = self.kernel.text_for_model(rel, actor="agent")
                        existing, in_crate, stored_hash = self._find_mounted_file(rel_posix)
                        if existing is not None and stored_hash == _sha16(text) and not existing.get("sliced"):
                            continue
                        self.kernel.index_file(rel_posix, text)
                        small = len(text) < CRATE_MAX_SINGLE_CHARS
                        if in_crate and existing is not None:
                            prior = existing["member_contents"][rel_posix]
                            group_size = len(existing["content"]) - len(prior.rstrip()) + len(text.rstrip())
                            if not small or group_size > CRATE_MAX_CHARS:
                                # Mount first so a failed read cannot drop the original member.
                                with self.kernel._lock:
                                    origin = (existing["id"], list(existing["members"]))
                                    self.kernel.mount_file(rel_posix, tier="T1", actor="agent")
                                    self.kernel._replace_checkpoint_source(rel_posix, None, group_id=origin[0])
                                    promoted, _, _ = self._find_mounted_file(rel_posix)
                                    if promoted is not None:
                                        promoted["packed_origin"] = origin
                            else:
                                self.kernel._replace_checkpoint_source(rel_posix, text)
                        elif not self.kernel._replace_checkpoint_source(
                            rel_posix, text, restore_limit=CRATE_MAX_CHARS if small else 0,
                        ):
                            self.kernel.mount_file(rel_posix, tier="T1", actor="agent")
                        self._touch_file_lru(rel_posix)
                        flushed.append(rel_posix)
                    except FileNotFoundError:
                        if self.kernel._replace_checkpoint_source(rel, None):
                            flushed.append(rel)
                    except CutUnclear:
                        retained_dirty.add(rel)
                        failed_files.append({
                            "path": rel, "kind": "cut_unclear", "error": "This file is not loaded. The person has to decide about a cut in it.",
                        })
                    except AccessDeniedByGuardrail as exc:
                        retained_dirty.add(rel)
                        failed_files.append({
                            "path": rel,
                            "kind": "access_denied",
                            "mode": str(getattr(exc, "mode", "deny") or "deny"),
                            "error": str(exc),
                        })
                    except OSError as exc:
                        retained_dirty.add(rel)
                        failed_files.append({
                            "path": rel,
                            "kind": "io_error",
                            "error": str(exc),
                        })

        # At checkpoint boundaries, release transient `&mut` pins so all small files pack cleanly into `&T` crates!
        self._mut_borrows = []
        pack_res = self.pack_immutable_crates()

        with self.kernel.defer_kv_sync():  # or the first file that leaves has all changed ones stored, also those that leave after it
            offloaded_now = sum(1 for _ in self.make_room())

        # Text-only adapters do not implement a Helios brick extraction contract.
        if sync and getattr(self.kernel.adapter, "supports_kv_bricks", False):
            supports_bids = bool(getattr(self.kernel.adapter, "supports_brick_ids", False))
            sig_sync = inspect.signature(self.kernel.sync_kv).parameters
            sync_kw: dict[str, Any] = {}
            if "skip_mount" in sig_sync:
                sync_kw["skip_mount"] = supports_bids
            if "system_prompt" in sig_sync and self._own_front:
                sync_kw["system_prompt"] = self._own_front
            self.kernel.sync_kv(**sync_kw)
            self._groups_are_there()

        self._dirty_files.clear()
        self._dirty_files.update(retained_dirty)
        self._turn_touched_files.clear()
        if flushed or pack_res.get("action") == "pack_crates" or offloaded_now > 0:
            self.checkpoint_flushes += 1
        return {
            "action": "checkpoint_flush",
            "flushed_files": flushed,
            "failed_files": failed_files,
            "retained_dirty": sorted(retained_dirty),
            "pack_res": pack_res,
            "offloaded": offloaded_now,
        }

    def tell_not_loaded(self, tool_events: Sequence[dict[str, Any]], put_back: Collection[str] = ()) -> None:
        """At the end of a run, at its last command: the page shows it under the answer. `put_back`: files that are as before the run."""
        last = next((e for e in reversed(tool_events) if e.get("tool") == "run_command"), None)
        if last is not None and (files := [f for f in self.left_unloaded() if f not in put_back]):
            last["not_loaded"] = files

    def left_unloaded(self) -> list[str]:
        """For the person: those of `not_loaded` that are there, are text and may be read by models."""
        out = []
        for rel in sorted(self.not_loaded):
            with contextlib.suppress(OSError, ValueError):
                with open(self.kernel.workspace_root / rel, "rb") as f:
                    if b"\0" not in f.read(8192) and self.kernel.model_may_see(rel) and self._find_mounted_file(rel)[0] is None:
                        out.append(rel)
        return out

    def _changed_by_command(self, result: Mapping[str, Any], command: str = "") -> list[str]:
        """What a command or a line in a terminal has changed. Files that are loaded or were read in this run, and those that `command` names,
        are stored after the run or with the next fold. The others stay out: a build or a formatter can write hundreds that nobody asked
        about. The person is told and can load them (`not_loaded`). Returns the notices."""
        rescan = result.get("rescan") or {}
        changed = [c for c in (*(rescan.get("changed") or ()), *(rescan.get("meanwhile") or ())) if isinstance(c, Mapping) and c.get("path")]
        files = [rel for rel in dict.fromkeys(str(p) for p in (*(result.get("mutated_paths") or ()), *(c["path"] for c in changed)) if p)]
        same_name = Counter(f.rsplit("/", 1)[-1].lower() for f in files)
        named = {f for f in named_in(command, files) if f.lower() in command.lower() or same_name[f.rsplit("/", 1)[-1].lower()] == 1} if command else set()
        for rel in files:
            self.mutable_paths.add(rel)
            if is_ephemeral_scratch_path(rel):
                continue
            if rel in named or rel in self._dirty_files or rel in self._turn_touched_files or self._find_mounted_file(rel)[0] is not None:
                self._dirty_files.add(rel)
                self.not_loaded.discard(rel)
            elif result.get("tool") != "terminal":  # what a server in a terminal writes all the time is not told
                self.not_loaded.add(rel)
        notices = [str(n) for n in rescan.get("notices") or [] if n]
        for c in changed:
            begins = f"[file_changed {shown_name(str(c['path']))} rev "
            self.mutation_notices.update({str(c["path"]): n for n in notices if n.startswith(begins)})
        return notices

    def record_tool_outcome(
        self,
        call: Mapping[str, Any],
        result: Mapping[str, Any],
        *,
        tool_call_id: Optional[str] = None,
        sources: Sequence[kept_texts.Source] = (),
    ) -> None:
        """`sources`: the files behind this result, and the cuts that were known when they were read (`CodingToolbox.sources_of`)."""
        trace, tail, notices = len(self.round_trace), len(self.session_tail), dict(self.mutation_notices)
        self._record_tool_outcome(call, result, tool_call_id=tool_call_id)
        if not sources:
            return
        tool, arguments = str(call.get("name") or ""), call.get("arguments") or {}
        sources = kept_texts.as_asked(sources, arguments, self.now, self.had)
        kind, what = kept_texts.kind_of(tool, result), kept_texts.what_ran(tool, arguments)
        self.round_trace[trace:] = [kept_texts.Kept(t, sources, kind, what=what) for t in self.round_trace[trace:]]
        for m in self.session_tail[tail:]:
            m["content"] = kept_texts.Kept(m["content"], sources, kind, what=what)
        for f in (c["function"] for m in reversed(self.session_tail[:tail]) for c in m.get("tool_calls") or () if tool_call_id and c["id"] == tool_call_id):
            f["arguments"] = kept_texts.Kept(f["arguments"], sources, "called", what=what)
        self.command_t3_outputs = {k: v if isinstance(v, kept_texts.Kept) else kept_texts.Kept(v, sources, kind, what=what) for k, v in self.command_t3_outputs.items()}
        self.mutation_notices = {
            f: n if notices.get(f) == n else kept_texts.Kept(n, [s._replace(files=frozenset({f})) for s in sources[:2]], "edited") for f, n in self.mutation_notices.items()}

    def _record_tool_outcome(self, call: Mapping[str, Any], result: Mapping[str, Any], *, tool_call_id: Optional[str] = None) -> None:
        tname = str(call.get("name") or "")
        call_args = call.get("arguments") if isinstance(call.get("arguments"), Mapping) else {}
        supports_kv = bool(getattr(self.kernel.adapter, "supports_kv_bricks", False))
        if tname == "read_file" and result.get("ok"):
            rel = str(result.get("path") or "")
            content = str(result.get("content") or "")
            chash = str(result.get("content_hash") or _sha16(content))
            est_tok = int(result.get("est_tokens") or estimate_tokens(content))
            has_window = call_args.get("start_line") is not None or call_args.get("end_line") is not None
            window_txt = str(result.get("window_text") or "")
            raw_numbered = str(result.get("raw_text") or window_txt or content)
            name = shown_name(rel)
            is_ephemeral = is_ephemeral_scratch_path(rel)

            if rel:
                # Rust 'turn borrow pin: un-evictable for the duration of this turn!
                self._turn_borrows.add(rel)

            # Check if file is already mounted unchanged on GPU VRAM (standalone OR inside an immutable `&T` crate!)
            existing_b, in_crate, stored_hash = self._find_mounted_file(rel) if rel else (None, False, "")
            already_vram_unchanged = bool(
                existing_b is not None
                and existing_b.get("residency") == "VRAM_ACTIVE"
                and not existing_b.get("sliced")
                and (
                    (in_crate and stored_hash == chash)
                    or (not in_crate and str(existing_b.get("content") or "") == content)
                )
            )
            already_mounted_unchanged = bool(
                existing_b is not None
                and not existing_b.get("sliced")
                and (
                    (in_crate and stored_hash == chash)
                    or (not in_crate and str(existing_b.get("content") or "") == content)
                )
            )

            read_key = (rel, chash)
            self._read_counts[read_key] = self._read_counts.get(read_key, 0) + 1
            repeat_read_n = self._read_counts[read_key]
            is_dirty_in_tail = rel in self._dirty_files
            if is_dirty_in_tail or (existing_b is not None and existing_b["id"] in self._not_whole):
                already_vram_unchanged = False
                already_mounted_unchanged = False

            reloaded_from_ram = False
            if self._freeze_h_bus_mid_turn:
                # KVDeck-OS v3.5 Frozen-H_bus Mode: NEVER mutate active_bricks mid-turn on read_file
                # (keeps H_bus 100% invariant for Helios (H_bus, tail) prefix caching; promotes at checkpoint!)
                if rel and not is_ephemeral:
                    if rel not in self._turn_touched_files:
                        self._turn_touched_files.append(rel)
                    self._touch_file_lru(rel)
            elif rel and content and not is_ephemeral and not already_mounted_unchanged:
                # Fast-path zero-prefill RAM_WARM reload when this file was previously offloaded!
                vault_b = next(
                    (
                        b
                        for b in (getattr(self.kernel, "vault_bricks", {}) or {}).values()
                        if b.get("file") == rel and str(b.get("residency") or "") in ("RAM_WARM", "NVME_COLD")
                        and str(b.get("content") or "") == content
                    ),
                    None,
                )
                if vault_b is not None and supports_kv and hasattr(self.kernel, "apply_ids"):
                    try:
                        rel_res = self.kernel.apply_ids(
                            action="reload",
                            ids=[vault_b["id"]],
                            actor="agent",
                        )
                        reloaded_from_ram = bool(isinstance(rel_res, dict) and rel_res.get("ok"))
                        if reloaded_from_ram:
                            with self.kernel._lock:
                                popped = self.kernel.vault_bricks.pop(vault_b["id"], None)
                                if popped is not None:
                                    # Keep `&T` read reloads in T1 so active `&mut` Hot T2 and H_bus order stay stable!
                                    popped["tier"] = "T1"
                                    popped["residency"] = "VRAM_ACTIVE"
                                    popped["last_mount_source"] = "ram_reload"
                                    self.kernel.active_bricks = [
                                        ab for ab in self.kernel.active_bricks if ab["id"] != popped["id"]
                                    ] + [popped]
                                    self.kernel.active_bricks = self.kernel._order_bricks_by_laws(self.kernel.active_bricks)
                    except Exception:
                        reloaded_from_ram = False

                if not reloaded_from_ram:
                    # Mount as reusable KV brick (auto-slice files >slice_threshold_tokens via ASTSymbolIndex!)
                    mount_text = content
                    slice_meta = None
                    if est_tok > self.slice_threshold_tokens and rel.endswith(".py"):
                        try:
                            self._ast_index.sync()
                            sl = self._ast_index.extract_surgical_slice(rel, content, self._asked())
                            cand = str(sl.get("text") or "")
                            if cand.strip() and cand != content:
                                mount_text = cand
                                slice_meta = {
                                    "mode": "ast_surgical",
                                    "symbols": list(sl.get("symbols") or []),
                                    "full_tokens": est_tok,
                                    "sliced_tokens": estimate_tokens(mount_text),
                                }
                        except Exception:
                            mount_text = content
                            slice_meta = None
                    try:
                        # Mount read-only `&T` files in T1 (reserve Hot T2 strictly for `&mut` writes/edits!)
                        if slice_meta is not None:
                            self.kernel.mount_file(rel, tier="T1", content_override=mount_text, slice_meta=slice_meta, by=fetched.AGENT)
                        else:
                            self.kernel.mount_file(rel, tier="T1", by=fetched.AGENT)
                    except Exception:
                        pass
                    self.extract_tokens_total += estimate_tokens(mount_text)
                self._touch_file_lru(rel)
            elif rel and not is_ephemeral:
                # H_bus stability: already-mounted VRAM bricks stay at their exact tier & bus slot on read_file
                # so Helios `(H_bus, tail_token_ids)` prefix caching hits 100% across read-only rounds!
                self._touch_file_lru(rel)

            if rel:
                self.mutation_notices.pop(rel, None)

            has_t0_already = any(
                b.get("tier") == "T0" or b.get("id") == "t0_repo_anchor"
                for b in list(self.kernel.active_bricks)
            )
            if self.room is not None and (raw_numbered if has_window else content):
                entry = self._read_entry(
                    rel, raw_numbered, result, chash, tool_call_id, windowed=has_window,
                    loaded=already_mounted_unchanged and existing_b["id"] in self._in_front and repeat_read_n == 1,
                )
                self.round_trace.append(entry.partition("\n")[0])
                self._append_tail_tool_result(tool_call_id, tname, entry)
            elif has_window and window_txt:
                entry = read_window(
                    rel, raw_numbered, first=int(result.get("start_line") or 1), last=int(result.get("end_line") or 0),
                    total=int(result.get("total_lines") or 0), max_chars=8000,
                ) or f"[READ_WINDOW {name} L{call_args.get('start_line', 1)}..{call_args.get('end_line', 'EOF')}]\n{raw_numbered}"
                self.round_trace.append(entry)
                self._append_tail_tool_result(tool_call_id, tname, entry)
            elif is_ephemeral:
                excerpt = format_head_tail(raw_numbered, max_chars=6000)
                entry = f"[SCRATCH FILE {name} (not hot-mounted)]\n{excerpt}"
                self.round_trace.append(f"[READ_SCRATCH {name}] {result.get('summary')}")
                self._append_tail_tool_result(tool_call_id, tname, entry)
            elif already_vram_unchanged and repeat_read_n >= 3:
                # Thrash circuit-breaker: stop 18x redundant full-file re-reads on unchanged VRAM-pinned files!
                outline = str(result.get("outline") or result.get("summary") or name)
                loc_str = f"crate `{shown_name(existing_b.get('title'))}`" if in_crate and existing_b else "VRAM_ACTIVE"
                entry = (
                    f"[ALREADY MOUNTED IN VRAM_ACTIVE KV PREFIX · READ {repeat_read_n}x UNCHANGED: {name} ({loc_str}, hash={chash})]\n"
                    f"Outline: {outline}\n"
                    "This exact unchanged file is pinned in your live KV context for this turn. "
                    "Do NOT call read_file on it again — immediately call edit_file/write_file to apply your changes or run_command to verify (use start_line/end_line only if you need specific line numbers)."
                )
                self.round_trace.append(f"[ALREADY MOUNTED IN VRAM_ACTIVE KV PREFIX: {name} · repeat #{repeat_read_n}]")
                self._append_tail_tool_result(tool_call_id, tname, entry)
            elif already_vram_unchanged and (has_t0_already or not self._tools_in_bricks):
                rev = existing_b.get("rev", 1) if existing_b else 1
                loc_tag = f"inside {shown_name(existing_b.get('title'))}" if in_crate and existing_b else "loaded"
                body_out = raw_numbered if len(raw_numbered) <= 12000 else format_head_tail(raw_numbered, max_chars=12000)
                entry = f"[ALREADY MOUNTED IN VRAM_ACTIVE KV PREFIX: {name} · rev {rev} ({est_tok}t, {loc_tag})]\n{body_out}"
                self.round_trace.append(f"[ALREADY MOUNTED IN VRAM_ACTIVE KV PREFIX: {name} · rev {rev} ({est_tok}t, {loc_tag})]")
                self._append_tail_tool_result(tool_call_id, tname, entry)
            elif reloaded_from_ram:
                body_out = raw_numbered if len(raw_numbered) <= 12000 else format_head_tail(raw_numbered, max_chars=12000)
                entry = f"[RAM_WARM RELOADED -> VRAM_ACTIVE: {name} ({est_tok}t, 0 prefill)]\n{body_out}"
                self.round_trace.append(f"[RAM_RELOAD {name}] {est_tok}t")
                self._append_tail_tool_result(tool_call_id, tname, entry)
            elif self._freeze_h_bus_mid_turn or (rel and (not supports_kv or len(content) < 900 or (self._tools_in_bricks and not has_t0_already))):
                body_out = raw_numbered if len(raw_numbered) <= 12000 else format_head_tail(raw_numbered, max_chars=12000)
                entry = f"[READ_FILE {name} ({est_tok}t)]\n{body_out}" if self._freeze_h_bus_mid_turn else body_out
                self.round_trace.append(f"[READ_FILE {name}] {result.get('outline') or result.get('summary')}")
                self._append_tail_tool_result(tool_call_id, tname, entry)
            else:
                body_out = raw_numbered if len(raw_numbered) <= 12000 else format_head_tail(raw_numbered, max_chars=12000)
                entry = f"[KV_BRICK MOUNTED: {name} ({est_tok}t, VRAM_ACTIVE)]\n{body_out}"
                self.round_trace.append(f"[KV_BRICK MOUNTED: {name}] {result.get('outline') or result.get('summary')}")
                self._append_tail_tool_result(tool_call_id, tname, entry)
            return

        if tname in ("edit_file", "write_file") and result.get("ok"):
            rel = str(result.get("path") or "")
            if rel:
                self.mutable_paths.add(rel)
                self._turn_borrows.add(rel)
                # Clear repeat-read counter since file just mutated!
                self._read_counts = {k: v for k, v in self._read_counts.items() if k[0] != rel}
                if not is_ephemeral_scratch_path(rel):
                    self._dirty_files.add(rel)
                    if rel not in self._turn_touched_files:
                        self._turn_touched_files.append(rel)
                    self._touch_mut_borrow(rel)
                    self._touch_file_lru(rel)
                    self.extract_tokens_total += estimate_tokens(str(result.get("updated_content") or ""))
            entry = f"[{tname.upper()} OK] {result.get('summary')}"
            self.round_trace.append(entry)
            self._append_tail_tool_result(tool_call_id, tname, entry)
            return

        if tname == take_back.TOOL:  # the text that stands there now is in none of its messages, so it may read these files again
            self._read_counts = {k: v for k, v in self._read_counts.items() if k[0] not in (result.get("mutated_paths") or ())}
        if tname == "run_command":
            raw_cmd = re.sub(r"\s+", " ", str(call.get("arguments", {}).get("command") or "")).strip()
            runner, target = semantic_probe_key(raw_cmd)
            if (
                runner in ("pytest", "cargo_test", "cargo_build", "cargo_check", "go_test", "make", "cmake", "ctest", "gcc", "g++", "clang", "python")
                and target != "<inline>"
            ):
                cmd_key = f"{runner}:{target}"
            else:
                cmd_key = raw_cmd if len(raw_cmd) <= 120 else f"{raw_cmd[:120]} {mark_of(raw_cmd)}"  # two long commands can begin alike
            raw_txt = str(result.get("raw_text") or "")
            # Supersede earlier runs of the same semantic probe so stale pytest failures evaporate!
            self.command_t3_outputs[cmd_key] = raw_txt
            notices = self._changed_by_command(result, str(call_args.get("command") or ""))
            self.round_trace.append(f"[CMD_RESULT key={cmd_key!r}] {result.get('summary') or result.get('error')}")
            # The errors of a test run stand at the end, so what does not fit is left out in the middle.
            tail_cmd = str(result.get("for_model") or format_head_tail(raw_txt, max_chars=COMMAND_MAX_CHARS) or result.get("summary") or result.get("error") or "")
            self._append_tail_tool_result(tool_call_id, tname, tail_cmd + changed_files_told([n for n in notices if n.strip() not in tail_cmd]))
            return

        body = str(result.get("raw_text") or result.get("summary") or json.dumps(with_shown_names(result), ensure_ascii=False))
        self.round_trace.append(f"[TOOL_RESULT {tname}] {cut_at_line(body, 1600, of='this result')}")
        told = changed_files_told(self._changed_by_command(result)) if tname == "terminal" else ""
        self._append_tail_tool_result(tool_call_id, tname, cut_at_line(body, self._output_chars(3500), of="this result", more="Narrow the pattern to see them." if tname == "grep_code" else "Ask the tool for less." if tname.startswith("mcp.") else "") + told)

    def record_parse_errors(self, errors: Sequence[str]) -> None:
        if errors:
            msg = "[TOOL_PARSE_ERROR] " + " ; ".join(errors)
            self.round_trace.append(msg)
            self.session_tail.append({"role": "user", "content": msg})

    def compose(self, stored: Optional[Mapping[str, Any]] = None) -> ComposedRequest:
        """The next request, made of the files that a model may see in this conversation. `stored`: they are joined already, as this `sync_kv` said."""
        view = self.kernel.model_view(self.thread_id)
        for _ in range(3):
            self.now, self.asked_at = self._look(view), time.time()
            if self.notes.again(self.now):
                self._put_notes_behind()
                self._opening_user_text, self._in_front_changed = None, True  # it can hold the notes too
            if self._opening_files and (hidden := self.kernel.hidden_since(view, self._opening_files)):
                self._opening_user_text, self._in_front_changed = None, True  # it is written again without what was hidden
                self.now.hid.update(self._opening_had.intersection(hidden))
            opening = self._opening_user_text
            if opening is not None and (leaves_out := self._opening_now()) != self._opening_rests_on:
                self.now.met.update({f: cuts for f, cuts in leaves_out[0].items() if cuts - self._opening_rests_on[0].get(f, set())})
                self._opening_user_text = None  # nor with what was cut out, or with an answer that rests on a file hidden since
                self._in_front_changed |= leaves_out[1] != self._opening_rests_on[1]
            req = self._compose(view, stored)
            loaded = self.kernel.loaded_files(view)
            if self._opening_user_text is not opening:
                self._opening_rests_on, self._opening_had = self._opening_now(), frozenset(loaded)
            self._forget_what_it_thought(req.messages)
            self.had = self.now.along().union(loaded, self._opening_had, self.kernel.files_joined(view, req.joined))
            if not self.kernel.hidden_since(view, req.files, req.joined):
                return req
            self.cumulative_prompt_tokens -= req.prompt_tokens
        raise RuntimeError("Files were hidden again and again while the request was put together. Nothing was sent. Ask again.")

    def _look(self, view: Optional[CallerView] = None) -> kept_texts.Now:
        return kept_texts.Now(self.kernel, view or self.kernel.model_view(self.thread_id), functools.partial(old_answers.hidden_now, moved=self.moved), self._typed)

    def _typed(self) -> str:
        """What the person has written: before this run, as far as it goes along, and in it."""
        return "\n".join([*(getattr(t, "head", t) for t in self.round_trace[:self._capsules]), self._asked()])

    def _opening_now(self) -> tuple[dict[str, set[str]], list[str]]:
        """What the opening message has to leave out: the cuts in its files, and the earlier answers as they may go along."""
        return self.now.of(self._opening_files), [str(self.now(t)) for t in self.round_trace[:self._capsules]]

    def _forget_what_it_thought(self, sent: Sequence[Mapping[str, Any]]) -> None:
        """Some services get the model's own thinking back with its calls. From the first text on that is left out now, it may repeat it."""
        new, forget = set().union(self.now.hid, *self.now.met.values()) - self._thought_of, getattr(self.kernel.adapter, "forget_thinking", None)
        if (new or self._in_front_changed) and callable(forget):
            self._thought_of |= new
            in_front = self._in_front_changed or any(i in new for ids in self.now.of(self._opening_files).values() for i in ids)
            tail = sent[len(sent) - len(self.session_tail):] if self.session_tail else []
            forget([str(c["id"]) for m in tail for c in m.get("tool_calls") or ()] if in_front else kept_texts.calls_from(self.session_tail, tail))
        self._in_front_changed = False

    def _join(self, view: CallerView, files: set[str]) -> dict[str, Any]:
        """Has the files of the next request stored and joined, and says what `sync_kv` said."""
        supports_kv = bool(getattr(self.kernel.adapter, "supports_kv_bricks", False))
        supports_bids = bool(getattr(self.kernel.adapter, "supports_brick_ids", False))
        sync_res: dict[str, Any] = {}
        try:
            sig_sync = inspect.signature(self.kernel.sync_kv).parameters
            sync_kw: dict[str, Any] = {}
            if "skip_mount" in sig_sync:
                sync_kw["skip_mount"] = supports_bids
            if "picture" in sig_sync:
                sync_kw["picture"] = False
            if "system_prompt" in sig_sync and self._own_front:
                sync_kw["system_prompt"] = self._own_front
            asks = "asker" in sig_sync and self._freeze_h_bus_mid_turn  # else every step would write the text anew behind the talk
            if asks:
                if self._opening_user_text is None:
                    self._asker = self._new_asker()
                sync_kw["asker"] = self._asker
            room = getattr(self.kernel, "room_for_question", None)
            in_use = self._turn_borrows | set(self._mut_borrows[-2:])
            if self._opening_user_text is None:
                in_use |= self._needed_files()  # one that was put aside comes back now, with the new opening message
            else:  # not in the middle of a run: what was read of it is in the talk, and all would be read again
                with self.kernel._lock:
                    in_use -= {b.get("file") for b in self.kernel.vault_bricks.values() if b.get("aside") == "agent"} - files
            if self.room is not None:
                in_use = self._that_fit(in_use)
            with room(self, in_use, view, answer=self.output_floor) if room else contextlib.nullcontext():
                sync_res = self.kernel.sync_kv(view=view, **sync_kw) or {}
                if self._opening_user_text is None and self._compile_until_the_rest_fits(sync_res, view=view, **{n: v for n, v in sync_kw.items() if n not in ("asker", "picture")}):
                    if asks:
                        sync_kw["asker"] = self._asker = self._new_asker()
                    sync_res = self.kernel.sync_kv(view=view, **sync_kw) or {}
                if asks and self._asker.fixed is None:  # from here on they stay as they are, so that no step reads them again
                    self._asker.fixed = frozenset(sync_res.get("as_text_ids") or ()) - set(sync_res.get("waiting_ids") or ())
                    self.after_edit_told += self._asker.infos
                    self._asker.along.stands = True
                    self.asked_file = self._asker.along.receipt() or self.asked_file
                self._groups_are_there()
        except Exception:
            # Never use an old bus after a failed registry check or extraction.
            if supports_kv and supports_bids:
                raise
            sync_res = {}
        return sync_res

    def _compose(self, view: CallerView, stored: Optional[Mapping[str, Any]] = None) -> ComposedRequest:
        t0 = time.perf_counter()
        files = self.kernel.loaded_files(view)
        supports_kv = bool(getattr(self.kernel.adapter, "supports_kv_bricks", False))
        supports_bids = bool(getattr(self.kernel.adapter, "supports_brick_ids", False))
        sync_res = self._join(view, files) if stored is None else dict(stored)
        compose_ms = float(sync_res.get("compose_ms") or round((time.perf_counter() - t0) * 1000.0, 2))
        extract_ms = float(sync_res.get("extract_total_ms") or 0.0)
        self.compose_ms_total += compose_ms
        self.extract_ms_total += extract_ms

        here = self.kernel.loaded_files(view)  # a full card may have made some leave
        files |= here  # and those from before the sync: `compose` looks whether one was hidden meanwhile
        aside = [f for f in dict.fromkeys(self.put_aside) if f not in here and self.kernel.model_may_see(f, view)]
        if hasattr(self.kernel, "files_aside"):
            aside += [f for f in self.kernel.files_aside(view) if f not in aside]
        files |= set(aside)
        # Not the loaded files, but those that may be seen: text, names and headings all come from this list.
        mounted_bricks = self.kernel.filter_bricks_for_view(self.kernel.active_bricks, view, include_auto_t0=True)
        gpu_meta = list(sync_res.get("brick_meta") or [])
        gpu_ids = {str(m["id"]) for m in gpu_meta if isinstance(m, Mapping) and m.get("id")}
        if "brick_meta" in sync_res:
            brick_ids = [str(m["helios_brick_id"]) for m in gpu_meta if m.get("helios_brick_id")]
        else:
            brick_ids = list(sync_res.get("helios_brick_ids") or [
                str(b["helios_brick_id"]) for b in mounted_bricks if b.get("helios_brick_id")
            ])
        if not gpu_ids and brick_ids:
            gpu_ids = {str(b["id"]) for b in mounted_bricks if b.get("helios_brick_id")}
        eff_checkpoint_id = sync_res.get("checkpoint_id")
        # Slot 0 (T0) holds the system text. When it is missing, no brick can be used: `kvlink_tail_only` would drop it. A server that joins by checkpoint gets no brick without one. Then the files go along as text.
        has_t0_gpu = any((b.get("tier") == "T0" or b.get("id") == "t0_repo_anchor") and b["id"] in gpu_ids for b in mounted_bricks)
        if supports_kv and ((self._tools_in_bricks and not has_t0_gpu) or not (supports_bids or eff_checkpoint_id)):
            gpu_ids, brick_ids, eff_checkpoint_id = set(), [], None
        if self._freeze_h_bus_mid_turn and self._opening_joined - gpu_ids:
            self._opening_user_text = None  # it says of a brick that it is joined, and that is no longer so
        behind = bool(brick_ids or eff_checkpoint_id)
        if self._orders_behind != behind:  # the first files were stored in the middle of a run, or could not be used any more
            self._orders_behind, self._opening_user_text = behind, None  # else the agent would not know what it can call, or hear it twice
        mounted_files = [str(b.get("file") or b.get("id")) for b in mounted_bricks]
        brick_tokens = sum(int(b.get("tokens") or 0) for b in mounted_bricks if b["id"] in gpu_ids or not supports_kv and self.room is None)

        # What is not joined as a brick goes along as text. The table below is written from what is really in the request.
        snippets, as_text = self._loaded_as_text(mounted_bricks, gpu_ids) if supports_kv else ([], {})

        # Build compact LIVE KV-OS MEMORY TABLE + writable-path summary so Qwen4 always sees
        # exact VRAM_ACTIVE vs RAM_WARM vs TEXT_ONLY residency & RW permissions!
        mem_table_lines: list[str] = ["### LIVE KV-OS MEMORY TABLE"]
        vram_entries: list[str] = []
        part_entries: list[str] = []  # joined too, but not the whole file
        micro_entries: list[str] = []
        whole_entries: list[str] = []
        left_entries: list[str] = []
        text_entries: list[str] = []
        for b in mounted_bricks:
            if b.get("tier") == "T0" or b.get("id") == "t0_repo_anchor":
                continue
            toks_b = int(b.get("tokens") or 0)
            sl_tag = ", AST_SLICED" if b.get("sliced") else ""
            if b.get("kind") == "crate":
                most = None if as_text.get(b["id"]) in ("nothing", "beginning") else 12
                mem_list = ", ".join(shown_name(m) for m in (b.get("members") or [])[:most])
                lbl = f"{shown_name(b.get('title') or b['id'])} [{mem_list}]"
                tier_lbl = "several files, "
            else:
                lbl = str(b.get("file") or b.get("title") or b["id"])
                tier_lbl = "you have edited it, " if lbl in self._mut_borrows else ""
                lbl = shown_name(lbl) + (f", only {b.get('slice_label')}" if b.get("kind") == "subdoc" else "")
            if not supports_kv:
                text_entries.append(f"{lbl} ({tier_lbl}{toks_b}t{sl_tag})")
            elif b["id"] in gpu_ids:
                (vram_entries if _is_whole(b) else part_entries).append(f"{lbl} ({tier_lbl}{toks_b}t{sl_tag})")
            elif as_text.get(b["id"]) == "nothing":
                left_entries.append(f"{lbl} ({toks_b}t)")
            elif as_text.get(b["id"]) in ("whole", "beginning"):
                whole_entries.append(f"{lbl} ({tier_lbl}{toks_b}t{sl_tag}{', only the beginning' if as_text[b['id']] == 'beginning' else ''})")
            else:
                micro_entries.append(f"{lbl} ({tier_lbl}{toks_b}t, inline)")
        # Without these words the agent read a loaded file once more before its first edit in 27 of 78 runs. With files as text, where it was told
        # that they are in front of it, in 11 (December 28, 2026).
        if vram_entries:
            mem_table_lines.append(f"VRAM_ACTIVE ({LOADED_WHOLE}): " + "; ".join(vram_entries))
        if part_entries:
            mem_table_lines.append("VRAM_ACTIVE (loaded, but NOT the whole file; read_file shows what is missing, unless the person has cut it out): " + "; ".join(part_entries))
        if not vram_entries and not part_entries:
            mem_table_lines.append("VRAM_ACTIVE (loaded files): (none)")
        if text_entries:
            where = "read_file returns the text" if self.room is None else "the whole text is in front of you"
            mem_table_lines.append(f"TEXT_ONLY (mounted; {where}): " + "; ".join(text_entries))
        if whole_entries:
            mem_table_lines.append("TEXT_BELOW (mounted; the text is in this message): " + "; ".join(whole_entries))
        if left_entries:
            mem_table_lines.append("NOT_SHOWN (no room; you cannot see these, read_file returns the text): " + "; ".join(left_entries))
        if micro_entries:
            mem_table_lines.append("INLINE_MICRO_BRICKS (<900B): " + "; ".join(micro_entries))
        ram_warm = [
            b for b in self.kernel.filter_bricks_for_view(list(self.kernel.vault_bricks.values()), view)
            if str(b.get("residency") or "") in ("RAM_WARM", "NVME_COLD")
        ]
        files |= {str(f) for b in (*mounted_bricks, *ram_warm) for f in (b.get("file"), *(b.get("members") or ())) if f}
        if ram_warm:
            rw_list = [f"{shown_name(b.get('file') or b.get('title') or b['id'])} ({int(b.get('tokens') or 0)}t, {b.get('residency')})" for b in ram_warm[:12]]
            if more := [shown_name(b.get("file") or b.get("title") or b["id"]) for b in ram_warm[12:]]:
                rw_list.append(f"and {len(more)} more, by name only: {', '.join(more)}")
            mem_table_lines.append("RAM_WARM (0 attn tok, ~ms reload): " + "; ".join(rw_list))
        if aside:
            mem_table_lines.append(put_aside_line(aside))
        if hasattr(self.kernel, "about_the_project"):
            told, named = self.kernel.about_the_project(view, str(self.thread_id), here, "mem_search", "read_file")
            mem_table_lines += told
            files |= named
        try:
            g_snap = self.kernel.guardrails.get_summary() if hasattr(self.kernel, "guardrails") else {}
            rw_pats = g_snap.get("rw_patterns") or []
            def_mode = g_snap.get("default_file_mode", "ro")
            if rw_pats:
                mem_table_lines.append("WRITABLE_PATHS (rw): " + ", ".join(shown_name(p) for p in rw_pats) + f" (default: {def_mode})")
        except Exception:
            pass
        mem_table_block = "\n".join(mem_table_lines)

        # Law #3 + Rust `.rmeta` Interface Visibility: Rich Join-Table across standalone bricks,
        # crate members, AND `RAM_WARM` offloaded files (zero signature blindness across crates or RAM!)
        # In Frozen-H_bus mode, compute ONLY on opening / checkpoint rounds (where `_opening_user_text` is built).
        join_table_block = ""
        if not (self._freeze_h_bus_mid_turn and self.session_tail and self._opening_user_text is not None):
            try:
                from kvlink.studio.kernel import build_rich_join_table

                file_pairs: list[tuple[str, str]] = []
                seen_jt: set[str] = set()
                stale_flags: dict[str, str] = {}
                for b in mounted_bricks:
                    if b.get("tier") in ("T0", "W0") or b.get("id") in ("t0_repo_anchor", "w0_working_memory"):
                        continue
                    if b.get("kind") == "crate":
                        mc = b.get("member_contents") or {}
                        for m in b.get("members") or []:
                            if m not in seen_jt and mc.get(m):
                                seen_jt.add(m)
                                file_pairs.append((str(m), str(mc[m])))
                    elif b.get("file") and b.get("content"):
                        fid = str(b["file"])
                        if fid not in seen_jt:
                            seen_jt.add(fid)
                            file_pairs.append((fid, str(b["content"])))
                for rb in ram_warm[:16]:
                    if rb.get("kind") == "crate":
                        mc = rb.get("member_contents") or {}
                        for m in rb.get("members") or []:
                            if m not in seen_jt and mc.get(m):
                                seen_jt.add(m)
                                file_pairs.append((str(m), str(mc[m])))
                                stale_flags[str(m)] = str(rb.get("residency") or "RAM_WARM")
                    elif rb.get("file") and rb.get("content"):
                        fid = str(rb["file"])
                        if fid not in seen_jt:
                            seen_jt.add(fid)
                            file_pairs.append((fid, str(rb["content"])))
                            stale_flags[fid] = str(rb.get("residency") or "RAM_WARM")
                if len(file_pairs) >= 2:
                    join_table_block = build_rich_join_table(
                        file_pairs,
                        min_files=2,
                        stale_flags=stale_flags or None,
                    ).strip()
            except Exception:
                join_table_block = ""

        # Stable-first tail ordering (Mythos 5.2 fix: static tools -> stable request -> volatile W0/T3 last!)
        w0_snap = self.kernel.working_memory.for_model(self.kernel.working_memory.snapshot())
        w0_items = w0_snap.get("pinned_items") or w0_snap.get("items") or []
        w0_on_gpu = "w0_working_memory" in gpu_ids
        w0_block = ""
        if w0_items and not w0_on_gpu:
            w0_lines = [f"- [{it.get('id')}] ({it.get('section') or it.get('kind', 'fact')}): {it.get('text')}" for it in w0_items]
            w0_block = f"### W0 WORKING MEMORY (PINNED · rev {w0_snap.get('revision', 0)})\n" + "\n".join(w0_lines)

        cmd_block = ""
        if self.command_t3_outputs and not self.session_tail:
            recent_cmds = list(self.command_t3_outputs.items())[-4:]
            cmd_block = "### LATEST COMMAND OUTPUTS\n" + "\n\n".join(self.now(out) for _, out in recent_cmds)

        # Inline bricks cleanly WITHOUT double-prefilling GPU KV bricks!
        will_tail_only = behind
        inline_bricks_block = ""
        if snippets:
            small = set(as_text.values()) <= {"small"}
            inline_bricks_block = ("### ACTIVE MICRO-BRICKS (<900B)\n" if small else "### LOADED FILES AS TEXT\n") + "\n\n".join(snippets)
        elif not supports_kv and mounted_files and (not self.session_tail or self.room is not None and self._opening_user_text is None):
            snippets, text_room = [], 12_000 if self.room is None else self._text_room()
            for rel in self.mounted_files_lru[-6:] if self.room is None else sorted({str(f) for b in mounted_bricks for f in (b.get("file"), *(b.get("members") or ())) if f}):
                try:
                    text, _ = self.kernel.read_for_model(rel, view)
                except (FileNotFoundError, AccessDeniedByGuardrail):
                    continue
                except CutUnclear:
                    snippets.append(f"#### NOT LOADED: {shown_name(rel)}\nThe person cut something out of this file, and the file has changed since. "
                                    "Do not guess what is in it. The person has to decide in Studio.")
                    continue
                # With a checkpoint the adapter puts the text of these bricks in front of the request, so not again here.
                if eff_checkpoint_id and any(b["id"] in gpu_ids and rel in (b.get("file"), *(b.get("members") or ())) for b in mounted_bricks):
                    continue
                files.add(rel)
                name = shown_name(rel)
                shown = cut_at_line(text, text_room, of=name, more=f"Read on with read_file path={name} start_line={{next}}.")
                if self.room is not None:
                    if len(text) > text_room:
                        as_text.update({str(b["id"]): "beginning" for b in mounted_bricks if rel in (b.get("file"), *(b.get("members") or ()))})
                    text_room = max(1_000, text_room - len(text))
                snippets.append(f"#### MOUNTED BRICK: {name}\n{shown}")
            if snippets:
                inline_bricks_block = "### ACTIVE WORKSPACE BRICKS\n" + "\n\n".join(snippets)

        # When Helios runs `kvlink_tail_only=True`, it mounts `[T0, ...]` bricks as the prefix and skips `messages[0]`
        # (`role="system"`) and the list of tools. What the agent is to do and can call is then said here, behind the files.
        tool_proto_block = f"### CODING AGENT TOOL PROTOCOL\n{self._orders}" if will_tail_only else ""

        # In front of the task, once: the files of later steps the agent reads by itself, and each of them would cost its text again.
        asked_block = ""
        if self._asker.along is not None and (not self.session_tail or self._opening_user_text is None):
            from kvlink.studio.kernel import _format_brick_body

            asked_block = self._asker.along.section(asked_file.files_of((b for b in mounted_bricks if b["id"] in gpu_ids), _format_brick_body)).strip()

        # In front of the task too. Behind it the goal of the last request was the last thing that the model read: after a stop and "call it X instead" it now and then
        # went on with the old goal. It stood there from a time when each step wrote this message anew; now the steps stand behind it as messages.
        earlier_block = "### PRIOR CONTEXT\n" + "\n".join(filter(None, map(self.now, self.round_trace[:self._capsules]))) if self._capsules else ""

        kept_at: list[int] = []
        if not self.session_tail:
            same = [tool_proto_block, mem_table_block, join_table_block]
            kept_at = [len("\n\n".join(s for s in same if s)) + 2]  # the next task begins there, over the same files
            thought = [t for t in self.round_trace[:self._capsules] if getattr(t, "kind", "") == "thought"]
            if not asked_block and sum(map(estimate_tokens, thought)) >= kept_start.WORTH_KEEPING:  # and there in the same conversation, behind all that it brings along
                kept_at += filter(None, [kept_start.last_line("\n\n".join(s for s in (*same, earlier_block) if s))])
            steps = self.round_trace[self._capsules:][-10:]
            sections = [
                *same,
                asked_block,
                earlier_block,
                f"### ACTIVE USER REQUEST\n{self.user_request}",
                *map(self.now, self.mutation_notices.values()),
                inline_bricks_block,
                w0_block,
                cmd_block,
                "### RECENT STEPS\n" + "\n".join(map(self.now, steps)) if steps else "",
            ]
            opening_text = "\n\n".join(s for s in sections if s)
            self._opening_user_text, self._opening_files, self._opening_joined = opening_text, set(files), set(gpu_ids)
            self._asked_text = asked_block
            self._note_left_out(mounted_bricks, as_text, aside)
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": self._sys_prompt},
                {"role": "user", "content": opening_text},
                *(dict(m) for m in self._first_messages),
            ]
        else:
            # Compact older bulky turns ONLY at high-water checkpoints (force=False) so session_tail
            # and messages[1] stay 100% append-only & byte-identical between checkpoints for Helios (H_bus, tail) prefix caching!
            if not self._freeze_h_bus_mid_turn:
                self._compact_older_tail_write_args(force=False)
            # True multi-turn tail! Keep messages[1] byte-stable across rounds so Qwen4 never re-plans
            # from scratch. In Frozen-H_bus mode, messages[1] carries the checkpoint memory/join table
            # ONCE and tail_msgs stays 100% append-only (0 shifting 2.5k join-table re-prefills!).
            if self._opening_user_text is None:
                opening_sections = [
                    tool_proto_block,
                    mem_table_block if self._freeze_h_bus_mid_turn else "",
                    join_table_block if self._freeze_h_bus_mid_turn else "",
                    asked_block,
                    earlier_block,
                    f"### ACTIVE USER REQUEST\n{self.user_request}",
                    inline_bricks_block if self._freeze_h_bus_mid_turn else "",
                    w0_block if self._freeze_h_bus_mid_turn else "",
                ]
                self._opening_user_text, self._opening_files = "\n\n".join(s for s in opening_sections if s), set(files)
                self._opening_joined, self._asked_text = set(gpu_ids), asked_block
                self._note_left_out(mounted_bricks, as_text, aside)
            tail_msgs = self.now.messages(self.session_tail)
            self._talk_seen = len(self.session_tail)
            if not self._freeze_h_bus_mid_turn and tail_msgs[-1].get("role") in ("tool", "user"):
                last_m = tail_msgs[-1]
                last_m["content"] = "\n\n".join([str(last_m.get("content") or ""), *(p for p in (mem_table_block, join_table_block, inline_bricks_block, w0_block) if p)])
            opening_msg = self._opening_user_text
            if self._folded_step_notes:
                opening_msg = (
                    f"{opening_msg}\n\n### EARLIER COMPLETED STEPS (FOLDED)\n"
                    + "\n".join(filter(None, map(self.now, self._folded_step_notes[-24 if self.room is None else -self.room.talk(0) // 1_000:])))
                )
            messages = [
                {"role": "system", "content": self._sys_prompt},
                {"role": "user", "content": opening_msg},
                *(dict(m) for m in self._first_messages),
                *tail_msgs,
            ]

        # Count tail tokens accurately across multi-turn messages (excluding messages[0] when Helios tail_only=True)
        counted_msgs = messages[1:] if will_tail_only else messages
        tail_tokens = 0
        for m in counted_msgs:
            tail_tokens += estimate_tokens(str(m.get("content") or "")) + _thinking_tokens(m) + 6
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") if isinstance(tc, Mapping) else {}
                tail_tokens += estimate_tokens(str(fn.get("name") or "")) + estimate_tokens(str(fn.get("arguments") or "")) + 8
        total_prompt_tokens = brick_tokens + tail_tokens
        opening = estimate_tokens(str(messages[1]["content"]))
        self.cumulative_prompt_tokens += total_prompt_tokens

        # #376 Bug #2 client-side guard: unstripped primer-conditioned [b0, f1] (len <= 2) already holds
        # exact GDN(b0 + f1) -> use naive_last; use decay_blend when >= 3 bricks OR a reloaded brick is STRIPPED.
        has_stripped = any(came_without_state(b) for b in mounted_bricks)
        eff_compose_mode = self._way(len(brick_ids), has_stripped)
        # #376 Bug #1 visibility: flag when tail_tokens >= brick_tokens on tail_only calls.
        tail_exceeds_bricks = bool(brick_tokens > 0 and tail_tokens >= brick_tokens)

        return ComposedRequest(
            mode="kv_os",
            messages=messages,
            prompt_tokens=total_prompt_tokens,
            brick_ids=brick_ids,
            checkpoint_id=eff_checkpoint_id,
            tail_only=will_tail_only,
            compose_mode=eff_compose_mode,
            compose_ms=compose_ms,
            extract_ms=extract_ms,
            extract_tokens=self.extract_tokens_total,
            tail_tokens=tail_tokens,
            brick_tokens=brick_tokens,
            tail_exceeds_bricks=tail_exceeds_bricks,
            mounted_files=mounted_files,
            files=files | self._opening_files,
            joined=gpu_ids,
            safe_tokens=(brick_tokens if supports_kv else as_file(brick_tokens)) + as_file(opening + (self._front_tokens if will_tail_only else 0)) + sure(tail_tokens - opening),
            kept_at=kept_at,
        )

    def _way(self, pieces: int, stripped: bool = False) -> str:
        """How so many pieces are joined, the opening text included."""
        setting = getattr(self.kernel, "compose_setting", None)  # what the workspace has chosen
        return select_compose_mode_for_k(pieces, k_threshold=None, stripped=stripped, setting=setting() if callable(setting) else None)

    def _loaded_bricks(self) -> list[dict[str, Any]]:
        return [
            b for b in list(getattr(self.kernel, "active_bricks", []) or [])
            if (b.get("file") or b.get("kind") == "crate") and b.get("tier") not in ("T0", "W0")
        ]

    def _too_much(self) -> Optional[tuple[int, int, int, int]]:
        """(tokens, pages) that have to go because the server has no room for them, then the pages of a state, tokens of a page.

        None: the server does not say, then the fixed limits hold. What it calls free is free now, so what others have loaded
        or are being answered is already taken off. A server without stored files gets them as text: only its context counts.
        """
        if self.room is None:
            return None
        bricks = self._loaded_bricks()
        tokens = sum(int(b.get("tokens") or 0) for b in bricks) - self.room.files
        if not getattr(self.kernel.adapter, "supports_kv_bricks", False):
            return tokens, 0, 0, 1
        said = self.kernel._get_engine_metrics()
        room = CardRoom(said, self._way(len(bricks) + 1))
        if not room.known:
            return None
        need = room.for_answer(self.output_floor) + room.for_bricks(bricks)
        for b in self._replaced:  # the server holds them until the groups are compiled, and lets go of them then
            need -= room.given_back(b, pages_of(b, room.page))
        if room.short(need) > 0 and hasattr(self.kernel, "free_for"):  # what nobody has loaded goes first
            self.kernel.free_for(need)
            room = room.again(self.kernel._get_engine_metrics())
        left = room.free - need
        # Where the card alone is short, a state that leaves the computer's memory gives nothing. With a server that keeps the states
        # of most files there by itself, a file gives back its text, unless all states are read.
        with_state = left <= left.card and (room.reads_all or not (room.may_leave or room.elsewhere))
        return tokens, room.short(need), room.state if with_state else 0, room.page

    def make_room(self) -> Iterator[dict[str, Any]]:
        """Put files aside, one at a time, until the rest fits. Yields what was done."""
        over = self._too_much()
        if over is None:
            for _ in range(4):
                if (self.active_file_brick_count() <= MAX_HOT_GPU_BRICKS
                        and sum(int(b.get("tokens") or 0) for b in self._loaded_bricks()) <= MAX_HOT_BRICK_TOKENS):
                    return
                relief = self.relieve(force=False)
                if relief.get("action") == "none":
                    return
                yield relief
            return
        tokens, pages, state, page = over  # asked once, then counted: one file more is not worth a question
        left: list[str] = []
        while tokens > 0 or pages > 0:
            relief = self.relieve(force=False)
            if relief.get("action") == "none" and tokens > 0 and len(self._loaded_bricks()) > 1:
                relief = self.relieve(force=True)  # more was read in this run than the context holds: the longest unused of it goes
            if relief.get("action") == "none":
                break
            left.append(relief["brick_id"])
            tokens -= relief["freed_tokens"]
            pages -= 2 * -(-relief["freed_tokens"] // page) + state
            self.kernel._metrics_cache_ts = 0.0  # what was kept of the server's numbers is old now
            yield relief
        if left and getattr(self.kernel.adapter, "supports_kv_bricks", False):
            self.kernel.tell_aside(left)

    def takes_less(self, exc: too_long.TooLongError) -> bool:
        """The server has refused the request for its length. Its numbers hold from now on: files leave and the talk is folded until it
        fits by them. False: there is nothing more that could leave."""
        window, before = exc.window or (self.room.context if self.room else 0), self._size_now()
        if not window:
            return False
        room = Room.of(window, thinking=exc.answer >= MIN_THINKING_MAX_TOKENS)
        if self.room is not None and room.prompt >= self.room.prompt:  # that was known already, and the estimate was too low
            less = exc.over or self.room.prompt // 4
            room = dataclasses.replace(self.room, prompt=max(1, self.room.prompt - less), files=max(0, self.room.files - less))
        self.room, self.n_ctx, self._fold_by_room = room, min(self.n_ctx, room.context), self.compact_scope == "prompt"
        self.output_floor = min(self.output_floor, room.answer)
        if self.thinking_leaves():
            self._opening_user_text = None
            if self._size_now() < before:
                return True
        for _ in self.make_room():
            pass
        if self.session_tail:
            self.fold_talk()
        self._opening_user_text = None
        return self._size_now() < before

    def what_fills(self, exc: too_long.TooLongError) -> dict[str, int]:
        """The parts of a request that does not fit, in letters."""
        sent = {too_long.TALK: sum(len(str(m.get("content") or "")) + len(m.get(thoughts.FIELD) or "") for m in self.session_tail), too_long.QUESTION: len(self.user_request)}
        return {**sent, too_long.OWN: exc.letters - sum(sent.values())}

    def _size_now(self) -> int:
        """Letters of what could leave."""
        return sum(len(str(b.get("content") or "")) for b in self._loaded_bricks()) + sum(len(str(m.get("content") or "")) + len(m.get(thoughts.FIELD) or "") for m in self.session_tail) + sum(
            len(t) for t in self.round_trace[:self._capsules] if getattr(t, "kind", "") == "thought")

    def _that_fit(self, in_use: set[str]) -> set[str]:
        """Without the files that were put aside and for which the context has no room, also when files that this run does not need go."""
        with self.kernel._lock:
            back = [b for b in self.kernel.vault_bricks.values() if b.get("aside") and in_use & {b.get("file"), *(b.get("members") or ())}]
        back.sort(key=lambda b: int(b.get("tokens") or 0))
        coming, left = 0, []
        while back:
            coming += int(back[0].get("tokens") or 0)
            while coming + sum(int(b.get("tokens") or 0) for b in self._loaded_bricks()) > self.room.files:
                relief = self.relieve(force=False)
                if relief.get("action") == "none":
                    in_use = in_use - {f for b in back for f in (b.get("file"), *(b.get("members") or ()))}
                    back = back[:1]
                    break
                left.append(relief["brick_id"])
            back.pop(0)
        if left and getattr(self.kernel.adapter, "supports_kv_bricks", False):
            self.kernel.tell_aside(left)
        return in_use

    def _text_room(self, joined: int = 0) -> int:
        """Characters for loaded files that go as text: what the context holds beside the answer and the talk, 4 for a token."""
        if self.room is not None:  # 3.5 characters for a token, as in `as_file`
            return max(12_000, 7 * (self.room.files + self.room.after_fold(self.room.files) - joined) // 2)
        return max(12_000, 4 * (self.n_ctx - self.output_floor - self.compact_high_water))

    def _new_asker(self) -> after_edit.Asker:
        """Files behind an old line may go as text as far as all of it has room; a part of a file would be worse than its stored piece."""
        room = self._text_room(sum(int(b.get("tokens") or 0) for b in self._loaded_bricks()))
        along = asked_file.Along(self._asked(), room, stays=True)
        along.left_out = self._no_asked_text
        return after_edit.Asker(room, along)

    def new_answer(self) -> None:
        """What the server had no room for in the last answer may go along again."""
        self.asked_file, self._asked_went, self._no_asked_text = {}, {}, False

    def without_asked_text(self) -> bool:
        """The server had no room for a request. True: its opening message had the text of the task's files once more, and has it no longer.
        The rest of the message stays as it was."""
        if self._asker.along is None or not self._asker.along.refused():
            return False
        self._opening_user_text = (self._opening_user_text or "").replace(f"{self._asked_text}\n\n", "", 1)
        self._asked_text, self._no_asked_text, self.asked_file = "", True, self._asked_went
        return True

    def was_let_in(self) -> None:
        self._asked_went = self.asked_file

    def _compile_until_the_rest_fits(self, res: Mapping[str, Any], **sync_args: Any) -> bool:
        """Files that wait for a new compile go as text. If that is too much text, compile as many as needed now; a brick takes no room of it.

        Only when all loaded files then fit and some room for the talk is left. With more, the talk would be folded again and again.
        """
        loaded, done = self._loaded_bricks(), False
        if self.room is not None or not res.get("as_text_ids") or sum(int(b.get("tokens") or 0) for b in loaded) + 2 * TARGET_TAIL_TOKENS > self.compact_high_water:
            return False  # with the room of the server all loaded files fit as text too
        while waiting := set(res.get("waiting_ids") or ()):
            joined = {m["id"] for m in res["brick_meta"]} - waiting
            if sum(len(str(b.get("content") or "")) for b in loaded if b["id"] not in joined) <= self._text_room():
                break
            _, again = self.kernel._repair_front(res["waiting_ids"], **sync_args)
            if again is None:
                break
            res, done = again, True
        return done

    def _note_left_out(self, bricks: Sequence[Mapping[str, Any]], as_text: Mapping[str, str], aside: Sequence[str]) -> None:
        cut = [b for b in bricks if as_text.get(str(b["id"])) in ("nothing", "beginning")]
        self._not_whole = {str(b["id"]) for b in cut}
        self._in_front = {str(b["id"]) for b in bricks} - self._not_whole
        self.left_out = [*(str(f) for b in cut for f in (b.get("members") or [b.get("file") or b.get("title")])), *aside]

    def _loaded_as_text(self, bricks: Sequence[Mapping[str, Any]], joined: Collection[str]) -> tuple[list[str], dict[str, str]]:
        """The texts of the loaded bricks that are not joined, and for each such brick how much of it is there:

        "small" and "whole" are complete, of "beginning" the end is missing, "nothing" had no room.
        """
        room = self._text_room(sum(int(b.get("tokens") or 0) for b in bricks if str(b["id"]) in joined))
        texts: dict[str, str] = {}
        there: dict[str, str] = {}
        bodies = {
            str(b["id"]): str(b.get("content") or "").strip() or "(empty)" for b in bricks
            if b.get("tier") != "T0" and str(b["id"]) not in ("t0_repo_anchor", "w0_working_memory") and str(b["id"]) not in joined
        }
        waiting = [b for b in bricks if str(b["id"]) in bodies]
        if sum(map(len, bodies.values())) > room:  # what this run needs takes its room first
            needed = self._needed_files()
            waiting.sort(key=lambda b: not needed & {b.get("file"), *(b.get("members") or ())})
        for b in waiting:
            bid = str(b["id"])
            body = bodies[bid]
            there[bid] = "small" if len(body) < 900 else "whole"
            if len(body) > room:
                there[bid] = "beginning" if room >= 900 else "nothing"
            if there[bid] == "nothing":
                continue
            rel = shown_name(b.get("file") or "")
            more = f"Read on with read_file path={rel} start_line={{next}}." if rel and not b.get("sliced") else "read_file returns the rest."
            kind = "INLINE MICRO-BRICK" if there[bid] == "small" else "LOADED FILE"
            texts[bid] = f"#### {kind}: {rel or shown_name(b.get('title') or bid)}\n{cut_at_line(body, room, of=rel or 'this group of files', more=more)}"
            room -= min(len(body), room)
        return [texts[i] for i in bodies if i in texts], there

    def active_file_brick_count(self) -> int:
        return sum(
            1
            for b in list(getattr(self.kernel, "active_bricks", []) or [])
            if (b.get("file") or b.get("kind") == "crate")
            and b.get("tier") not in ("T0", "W0")
            and b.get("id") not in ("t0_repo_anchor", "w0_working_memory")
        )

    def _remember_aside(self, brick: Mapping[str, Any]) -> None:
        """Every later request names these files, also when the brick is lost, and one that is needed comes back.

        A group comes apart here: the next group of its folder gets the same id, and its texts could grow old.
        """
        vault = self.kernel.vault_bricks
        with self.kernel._lock:
            if brick.get("kind") != "crate":
                files = [vault.get(brick["id"])]
            else:
                vault.pop(brick["id"], None)
                files = []
                for name, text in (brick.get("member_contents") or {}).items():
                    eid = self.kernel.graph.ensure_file_entity(name, content=text)["id"]
                    vault[eid] = {
                        "id": eid, "entity_id": eid, "title": Path(name).name, "file": name, "tier": "T4", "kind": "file", "residency": "TEXT_ONLY", "rev": 1,
                        "pinned": False, "tokens": max(64, estimate_tokens(text)), "content": text, "content_hash": _sha16(text), "tags": [], "excised_ranges": [],
                    }
                    files.append(vault[eid])
            for b in files:
                if b is not None:
                    b["aside"] = "agent"
        self.kernel._save_persisted_vault()

    def relieve(self, *, force: bool = False) -> dict[str, Any]:
        """KV-OS 'turn-aware Hot Working-Set MMU relief: offload coldest unborrowed brick to RAM Warm."""
        self._sync_lru_with_active_bricks()
        loaded = [b for b in list(self.kernel.active_bricks) if b.get("file") or b.get("kind") == "crate"]
        loaded = [b for b in loaded if b.get("tier") not in ("T0", "W0")]
        if not force and len(loaded) == 1 and int(loaded[0].get("tokens") or 0) <= self.compact_high_water // 2:
            return {"action": "none", "offloaded": None, "path": None}  # the only thing loaded, and there is room for it

        # Collect evictable non-T0/non-W0 bricks (standalone files AND cold crates)
        brick_by_file: dict[str, dict[str, Any]] = {}
        crate_bricks: list[dict[str, Any]] = []
        for b in list(self.kernel.active_bricks):
            if b.get("tier") in ("T0", "W0") or b.get("id") in ("t0_repo_anchor", "w0_working_memory"):
                continue
            if b.get("kind") == "crate":
                crate_bricks.append(b)
                continue
            rel = str(b.get("file") or "").strip()
            if rel:
                brick_by_file[rel] = b

        # Rust 'turn borrow pinning: NEVER evict a file actively borrowed in this turn (nor the 2 hottest
        # LRU/mut-borrowed files) unless `force=True` under hard context-window overflow!
        protected: set[str] = set()
        needed = self._needed_files()
        if not force:
            protected.update(needed)
            protected.update(self._mut_borrows[-2:])
            if len(self.mounted_files_lru) > 2 or self.room is not None:
                protected.update(self.mounted_files_lru[-2:])

        candidates = [
            p
            for p in self.mounted_files_lru
            if p in brick_by_file
            and p not in protected
            and (force or not brick_by_file[p].get("pinned"))
        ]
        candidates = [p for p in candidates if p not in needed] or candidates  # with `force` these go last

        target_b: Optional[dict[str, Any]] = None
        victim: Optional[str] = None
        if self.room is not None:  # strictly the longest unused one, a crate counts as its last used member
            age = {p: i for i, p in enumerate(self.mounted_files_lru)}
            held = [(b, {str(b.get("file") or ""), *map(str, b.get("members") or ())}) for b in (*brick_by_file.values(), *crate_bricks)]
            open_to_leave = [(max(age.get(n, -1) for n in names), i) for i, (b, names) in enumerate(held)
                             if force or not (b.get("pinned") or names & protected)]
            if open_to_leave:
                target_b, names = held[min(open_to_leave)[1]]
                victim = str(target_b.get("file") or target_b.get("title") or target_b["id"])
                self.put_aside += sorted(names - {""})
                self._opening_user_text = None  # it says what is loaded
        elif candidates:
            cold_cands = [p for p in candidates if _is_cold_eviction_candidate(p)]
            victim = cold_cands[0] if cold_cands else candidates[0]
            if victim in self.mounted_files_lru:
                self.mounted_files_lru.remove(victim)
            target_b = brick_by_file[victim]
        elif crate_bricks:
            # Only offload an unborrowed crate when no unborrowed single-file victims exist
            for cb in crate_bricks:
                if not force and cb.get("pinned"):
                    continue
                mems = set(cb.get("members") or ())
                if not force and mems & needed:
                    continue
                target_b = cb
                victim = str(cb.get("title") or cb["id"])
                break

        if target_b is None or victim is None:
            return {"action": "none", "offloaded": None, "path": None}

        freed_tokens = int(target_b.get("tokens") or 0)

        supports_offload = bool(getattr(self.kernel.adapter, "supports_kv_bricks", False))
        ram_offloaded = False
        # One whose text is not stored yet just leaves. The server could only move its old text, after several requests for each file.
        if supports_offload and target_b.get("helios_brick_id") and hasattr(self.kernel, "apply_ids"):
            try:
                off_res = self.kernel.apply_ids(
                    action="offload",
                    ids=[target_b["id"]],
                    target="ram",
                    actor="agent",
                )
                ram_offloaded = bool(isinstance(off_res, dict) and off_res.get("ok"))
            except Exception:
                ram_offloaded = False
        if not ram_offloaded:
            try:
                self.kernel.evict_brick(target_b["id"], to_vault=True, exact_only=True)
            except Exception:
                pass
        if self.room is None or not getattr(self.kernel.adapter, "supports_kv_bricks", False):  # else `tell_aside` does it
            self._remember_aside(target_b)
        self.offloads += 1
        return {
            "action": "offload_ram_warm" if ram_offloaded else "evict_and_reextract",
            "offloaded": victim,
            "path": victim,
            "brick_id": target_b["id"],
            "freed_tokens": freed_tokens,
            "ram_warm": ram_offloaded,
            "honest_label": (
                "RAM Warm offload (0 prefill reload)"
                if ram_offloaded
                else "evict and re-extract (fallback adapter)"
            ),
        }


class ShadowLedger:
    """Ship-Tonight Power #1: Silent `LegacyLinearPolicy` estimator alongside KV-OS (projected, same trajectory)."""

    def __init__(self, tool_specs: Sequence[Mapping[str, Any]], *, n_ctx: int = 196608) -> None:
        self._shadow = LegacyLinearPolicy(tool_specs, n_ctx=n_ctx)
        self.kvos_cumulative_tokens: int = 0
        self.kvos_active_tokens: int = 0

    def start_request(self, user_prompt: str, prior_turns: Sequence[Mapping[str, Any]] = ()) -> None:
        self._shadow.start_request(user_prompt, prior_turns=prior_turns)

    def record_message(self, words: str) -> None:
        self._shadow.record_message(words)

    def record_assistant_reply(self, reply: str) -> None:
        self._shadow.record_assistant_reply(reply)

    def record_tool_outcome(self, call: Mapping[str, Any], result: Mapping[str, Any]) -> None:
        self._shadow.record_tool_outcome(call, result)

    def record_round(self, kvos_prompt_tokens: int) -> dict[str, Any]:
        req = self._shadow.compose()
        self.kvos_active_tokens = int(kvos_prompt_tokens)
        self.kvos_cumulative_tokens += int(kvos_prompt_tokens)
        return self.snapshot(last_shadow_prompt=req.prompt_tokens)

    def snapshot(self, *, last_shadow_prompt: Optional[int] = None) -> dict[str, Any]:
        proj_active = int(last_shadow_prompt if last_shadow_prompt is not None else self._shadow.current_prompt_tokens())
        proj_cum = int(self._shadow.cumulative_prompt_tokens)
        saved_cum = max(0, proj_cum - self.kvos_cumulative_tokens)
        saved_active = max(0, proj_active - self.kvos_active_tokens)
        return {
            "label": "projected, same trajectory",
            "projected_legacy_active_tokens": proj_active,
            "projected_legacy_cumulative_tokens": proj_cum,
            "projected_legacy_uncached_tokens": int(self._shadow.uncached_delta_tokens),
            "kvos_active_tokens": self.kvos_active_tokens,
            "kvos_cumulative_tokens": self.kvos_cumulative_tokens,
            "projected_active_tokens_saved": saved_active,
            "projected_cumulative_tokens_saved": saved_cum,
        }


def _is_whole(brick: Mapping[str, Any]) -> bool:
    """Whether a loaded brick holds all of its file: no part of it, not shortened, and nothing cut out by the person."""
    if brick.get("kind") == "subdoc" or brick.get("sliced"):
        return False
    texts = (brick.get("member_contents") or {}).values() if brick.get("kind") == "crate" else (brick.get("content"),)
    return not any(CUT_MARKS.search(str(text or "")) for text in texts)


def _more_than(first: str, second: str, half: bool = False, ran: bool = False) -> str:
    """What a reply says that the first one has not said yet: all of it, what stands behind the first, or nothing. A model that is told to repeat
    a text changes a word here and there. `half`: it was cut off. `ran`: a tool has run since the first, so a word that has changed can be what counts."""
    second = second.strip()
    if not first or (rest := second.removeprefix(first.strip())) != second and (not rest or rest[0].isspace()):
        return second if not first else rest.strip()
    a, b = first.split(), second.split()
    if half:  # then its words stand in the beginning of the first. The last one can be a piece of a word
        b = b[:-1]
        a = a[:2 * len(b)]
    if ran or max(len(a), len(b)) >= 1_000:  # the time of what follows grows with the square
        return "" if (a[:len(b)] if half else a) == b else second
    match = difflib.SequenceMatcher(None, a, b, autojunk=False)
    same = sum(m.size for m in match.get_matching_blocks()) >= 0.8 * len(b) if half else match.ratio() >= 0.8
    return "" if same else second


def _without_calls(reply: str, reader: Optional[written_calls.WrittenCalls] = None) -> str:
    at = written_calls.without_code(reader.as_read(reply) if reader else reply).find("<tool_call")
    return (reply if at < 0 else reply[:at]).strip()


def _on_the_way(said: Sequence[str], last: str, reader: Optional[written_calls.WrittenCalls] = None) -> str:
    """What a run that did not come to its end has told: before the tools of each round, and what it was writing when it ended."""
    last = _without_calls(last, reader)
    return "\n\n".join([*said, *([last] if last and last not in said[-1:] else [])])


class CodingAgentRunner:
    """Multi-round coding agent driver executing `LegacyLinearPolicy` or `KVOSPolicy` on `StudioKernel`."""

    def __init__(
        self,
        kernel: Any,
        *,
        mode: str = "kv_os",
        max_rounds: Optional[int] = None,
        timeout_s: Optional[float] = None,
        n_ctx: int = KVOS_CONTEXT_WINDOW,
        compact_high_water: Optional[int] = None,
        compact_scope: str = "prompt",
        max_tokens: Optional[int] = None,
        auto_approve_writes: bool = False,
        auto_approve_commands: bool = False,
        interactive_approvals: bool = False,
        trial_id: str = "",
        trial_shell: bool = False,
        model_id: Optional[str] = None,
        dpo_scale: Optional[float] = None,
        loop_detector_profile: Optional[str] = None,
        loop_breaker_mode: Optional[str] = None,
        thread_id: str = "",
        second_try: bool = False,
        only_tools: Optional[Collection[str]] = None,
        project_notes: "str | Callable[[], str]" = "",
    ) -> None:
        self.kernel = kernel
        self.second_try = bool(second_try)
        self.thread_id = thread_id or kernel.active_thread_id  # the conversation the model works for
        self.mode = validate_context_mode(mode)
        self.trial_id = str(trial_id or "")
        self.max_rounds = None if max_rounds is None else max(1, int(max_rounds))
        self.timeout_s = None if timeout_s is None else validate_turn_timeout(timeout_s)  # None: no clock
        self.n_ctx = max(MIN_THINKING_MAX_TOKENS + 4096, int(n_ctx))
        said, room_ctx = None, None  # asked once: it is five calls to the server, and every question waits for them
        if ROOM_FROM_SERVER and self.mode == "kv_os":
            with contextlib.suppress(Exception):
                said = kernel.adapter.health()
            room_ctx = context_of_server(kernel.adapter, said or {})
            if (numbers := (said or {}).get("gpu_metrics")) and hasattr(kernel, "note_engine_metrics"):
                kernel.note_engine_metrics(numbers)  # `_too_much` wants them in a moment
        if room_ctx is not None:
            if n_ctx == KVOS_CONTEXT_WINDOW:  # nobody chose a window
                self.n_ctx = room_ctx
            room_ctx = self.n_ctx = min(room_ctx, self.n_ctx)
        # Default to 256k (DEFAULT_CODING_MAX_TOKENS); gracefully fit smaller legacy n_ctx while enforcing >= 64k floor.
        if max_tokens is None:
            eff_max_tokens = default_coding_max_tokens_for_ctx(self.n_ctx)
        else:
            eff_max_tokens = max(MIN_THINKING_MAX_TOKENS, int(max_tokens))
        self.max_tokens = eff_max_tokens  # what is asked for. An adapter fits it to a smaller server
        resolved_mid = model_id or getattr(kernel.adapter, "model_id", None) or getattr(kernel.adapter, "default_model", None)
        if not resolved_mid and hasattr(kernel.adapter, "health"):
            try:
                h = said or kernel.adapter.health()
                if isinstance(h, dict) and h.get("model_id"):
                    resolved_mid = str(h["model_id"])
            except Exception:
                pass
        self.model_id = str(resolved_mid or "default")
        with contextlib.suppress(Exception):  # some servers take any name: only this says who answers there now
            said = said or kernel.adapter.health()
        self.thinker = str(model_id or (said or {}).get("model_id") or self.model_id)
        self.names_its_window = bool(context_of_server(kernel.adapter, said or {}))  # else thinking of earlier requests does not go along (`thoughts.Along`)
        self.dpo_scale = dpo_scale
        self.loop_detector_profile = loop_detector_profile
        self.loop_breaker_mode = loop_breaker_mode

        self._stream_chunks: list[tuple[str, str]] = []
        trial_tools = MATCHED_FILE_TOOLS | {"run_command"} if trial_shell else MATCHED_FILE_TOOLS
        self.toolbox = CodingToolbox(
            kernel,
            allowed_tools=trial_tools if trial_id else None if only_tools is None else frozenset(only_tools),
            thread_id=self.thread_id,
            mode=self.mode,
            auto_approve_writes=auto_approve_writes,
            auto_approve_commands=auto_approve_commands,
            interactive_approvals=interactive_approvals,
            defer_brick_refresh=(self.mode == "kv_os"),
            on_command_chunk=lambda strm, ln: self._stream_chunks.append((strm, ln)),
        )
        legacy_specs = self.toolbox.tool_specs(include_kv_tools=False)
        kvos_specs = self.toolbox.tool_specs(include_kv_tools=True)
        if self.mode == "legacy":
            self.policy: LegacyLinearPolicy | KVOSPolicy = LegacyLinearPolicy(
                legacy_specs,
                n_ctx=self.n_ctx,
                output_floor=self.max_tokens,
            )
            self.policy.look = lambda: kept_texts.Now(kernel, kernel.model_view(self.thread_id), functools.partial(old_answers.hidden_now, moved=self.toolbox.moved_files), self.policy.typed)
            self.policy.notes = ProjectNotes(project_notes)
            self.shadow: Optional[ShadowLedger] = None
        else:
            self.policy = KVOSPolicy(
                kernel,
                kvos_specs,
                trial_id=trial_id,
                thread_id=self.thread_id,
                n_ctx=self.n_ctx,
                compact_high_water=compact_high_water,
                compact_scope=compact_scope,
                output_floor=self.max_tokens,
                room_ctx=room_ctx,
                narrowed=only_tools is not None,
                project_notes=project_notes,
            )
            self.policy._freeze_h_bus_mid_turn = True
            self.policy.moved = self.toolbox.moved_files
            self.shadow = ShadowLedger(legacy_specs, n_ctx=self.n_ctx)

        self._earlier: set[str] = set()  # the files behind the earlier answers that go along
        self.cuts_at_start = kept_texts.known(kernel)
        self._cut_told: set[str] = set()  # cuts and hidden files during this run that the person was told of
        self.behind: set[str] = set()  # the files whose text it had, and those behind the earlier answers that it had
        self.so_far: dict[str, Any] = {}  # of the run that goes on now, for `broken_receipt`
        self._answer = stopping.current() or stopping.Answer(self.thread_id)
        self.mailbox = self._answer.mailbox

    def _adapter_takes(self) -> tuple[Mapping[str, inspect.Parameter], bool]:
        """The parameters of `stream_completion`, and whether it takes any other."""
        try:
            takes = inspect.signature(self.kernel.adapter.stream_completion).parameters
            return takes, any(p.kind == inspect.Parameter.VAR_KEYWORD for p in takes.values())
        except Exception:
            return {}, False

    def _to_send(self, req: ComposedRequest, headroom: int) -> dict[str, Any]:
        """What `stream_completion` gets for this request."""
        room = getattr(self.policy, "room", None)
        stream_kwargs: dict[str, Any] = {
            "model_id": self.model_id,
            "messages": req.to_send,
            "max_tokens": self.max_tokens if room is None else min(self.max_tokens, max(MIN_THINKING_MAX_TOKENS, headroom - 1_024)),
            "checkpoint_id": req.checkpoint_id if self.mode == "kv_os" else None,
            "tail_only": req.tail_only if self.mode == "kv_os" else False,
        }
        if self.mode == "kv_os" and req.brick_ids and getattr(self.kernel.adapter, "supports_brick_ids", False):
            stream_kwargs["brick_ids"] = req.brick_ids
            if req.kept_at and takes_kept_at(self.kernel.adapter):
                stream_kwargs["kept_at"] = req.kept_at
        # Forward overthinking controls & #376 compose_mode
        sig_params, accepts_var_kw = self._adapter_takes()
        if self.mode == "kv_os" and (accepts_var_kw or "compose_mode" in sig_params):
            stream_kwargs["compose_mode"] = req.compose_mode
        if (
            getattr(self.policy, "_use_native_tools", False)
            and getattr(self.policy, "openai_tools", None)
            and (accepts_var_kw or "tools" in sig_params)
        ):
            stream_kwargs["tools"] = self.policy.openai_tools
        if self.dpo_scale is not None and (accepts_var_kw or "dpo_scale" in sig_params):
            stream_kwargs["dpo_scale"] = self.dpo_scale
        if self.loop_detector_profile is not None and (accepts_var_kw or "loop_detector_profile" in sig_params):
            stream_kwargs["loop_detector_profile"] = self.loop_detector_profile
        if self.loop_breaker_mode is not None and (accepts_var_kw or "loop_breaker_mode" in sig_params):
            stream_kwargs["loop_breaker_mode"] = self.loop_breaker_mode
        return stream_kwargs

    def next_question(self, earlier: Sequence[Mapping[str, Any]] = ()) -> Optional[read_ahead.Begins]:
        """What the next question would begin with, as far as it does not depend on it. None if there is nothing worth reading ahead. No file is
        stored, moved or loaded for it. `earlier`: the answers so far, if what the model thought for them is to be read too."""
        if not isinstance(self.policy, KVOSPolicy):
            return None
        since, view, adapter = self.kernel.texts_so_far(), self.kernel.model_view(self.thread_id), self.kernel.adapter
        if view.horizon_rank is not None or view.strip_summaries:
            return None  # for such a conversation joining would store files anew, also on a full card
        self.policy.start_request("", earlier)
        req = self.policy.compose(self.kernel.sync_kv(view=view, skip_mount=getattr(adapter, "supports_brick_ids", False), picture=False, system_prompt=self.policy._own_front))
        text = kept_start.one_message(req.messages) if req.kept_at and (req.brick_ids or earlier and not isinstance(adapter, HeliosAdapter)) else None
        if text is None or estimate_tokens(text[:req.kept_at[-1]]) < kept_start.WORTH_KEEPING:
            return None
        same = text[:req.kept_at[-1]]
        kwargs = self._to_send(req, self.n_ctx - (req.prompt_tokens if self.policy.room is None else req.safe_tokens))
        system = [m for m in kwargs["messages"] if m["role"] == "system"]
        files = req.files | self.kernel.files_joined(view, req.joined) | (self.behind if earlier else set())

        def send(line: Any, end: str, upto: Optional[int] = None) -> Iterator[dict[str, Any]]:
            kwargs["messages"] = [*system, {"role": "user", "content": same + end}]
            return self.kernel.send_to_model(adapter, view, files, req.joined, since=since, **({} if line is None else {"line": line}), **({} if upto is None else {"upto": upto}), **kwargs)

        return read_ahead.Begins(req.prompt_tokens, send, same, len(same), len(req.kept_at), (self.model_id, *(req.brick_ids or ())))

    def abort(self) -> None:
        """Request clean cancellation of the active coding agent loop."""
        self._answer.stop()
        self.toolbox.stop()

    @property
    def _aborted(self) -> bool:
        """By the person, or because KVDeck is being closed (`Answer.ended`)."""
        return self._answer.stopped

    def run(
        self,
        user_prompt: str,
        *,
        prior_turns: Sequence[Mapping[str, Any]] = (),
        on_amendment_check: Optional[Any] = None,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield `(event_name, payload)` SSE tuples across all coding rounds + final receipt."""
        if self.mailbox.closed:  # the runner is used once more
            self.mailbox = self._answer.mailbox = mailbox.Mailbox()
        self.cuts_at_start = kept_texts.known(self.kernel)
        if isinstance(self.policy, KVOSPolicy):
            self.policy.new_answer()
        if self.second_try:
            events = second.run(self, user_prompt, prior_turns, on_amendment_check)
        else:
            events = self._run(user_prompt, prior_turns=prior_turns, on_amendment_check=on_amendment_check)
        try:
            while True:
                known = stopping.belongs_to(self._answer) if self.timeout_s is not None and stopping.current() is None else contextlib.nullcontext()
                with self.kernel.steps_of_an_agent(self.toolbox.run), known:  # its connections, so that they can be cut at the end of the time
                    try:
                        name, data = next(events)
                    except StopIteration:
                        return
                if name in ("done", "error") and (late := self.mailbox.close()):
                    yield mailbox.event(late, mailbox.TOO_LATE, data.get("rounds") or data.get("round") or 0)
                    data = {**data, "not_read": [m.text for m in late]}  # goes back to the person
                yield name, data
        except Exception:
            if late := self.mailbox.close():
                yield mailbox.event(late, mailbox.TOO_LATE, 0)
            raise
        finally:
            events.close()

    def time_is_up(self, started: float) -> bool:
        """For what follows on the clock of the same run. Without a limit it never is."""
        return self.timeout_s is not None and time.perf_counter() - started - self.toolbox.waited_s >= self.timeout_s

    def _rest(self, seconds: float, until: Optional[float]) -> None:
        """Between two rounds. Stop, the end of KVDeck and the end of the time end it. A message of the person does too: looked for each second, since nothing tells of one."""
        end = time.perf_counter() + seconds
        end = end if until is None else min(end, until)
        while (left := end - time.perf_counter()) > 0 and not self._aborted and not self.mailbox.waiting(mailbox.NEXT_STEP):
            self._answer.wait(threading.Event(), min(1.0, left))

    def _costs_nothing(self) -> bool:
        """Whether a request more is only a second of the person's own server. A paid one gets a word instead (`_meant_or_not`), as before."""
        return read_ahead.costs_nothing(self.kernel.adapter)

    def _how_to_call(self) -> str:
        if getattr(self.policy, "_use_native_tools", False):
            return "Call it again through the tool functions you were given, not as text."
        return 'Write it exactly as <tool_call>{"name": "...", "arguments": {...}}</tool_call>.'

    def _meant_or_not(self, why: str) -> str:
        return (
            "[HARNESS CHECKPOINT] If the person only wanted a plan or an explanation, or is to be asked first, or the work is done, call nothing and give the "
            f"same answer again as it is. Nothing was run for your last reply: {why}. If you meant to do it now, do it. {self._how_to_call()}"
        )

    def _note(self, words: str) -> None:
        """A word of KVDeck to the model, behind all that it has. Not the person's, so it goes with the steps when the talk is folded."""
        (self.policy.session_tail if isinstance(self.policy, KVOSPolicy) else self.policy.messages).append({"role": "user", "content": words})

    def broken_receipt(self, exc: Exception) -> dict[str, Any]:
        """The end of a run that an error of KVDeck itself has ended: what was said and done until then, and the error in one sentence."""
        so_far, words = self.so_far, " ".join(str(exc).split()) or type(exc).__name__
        if isinstance(exc, urllib.error.URLError) and not isinstance(exc, urllib.error.HTTPError):
            where = getattr(self.kernel.adapter, "base_url", "")
            words = f"the model server{f' at {shown_address(where)}' if where else ''} could not be reached ({getattr(exc.reason, 'strerror', None) or exc.reason})"
        files = sorted({str(p) for e in so_far.get("tool_events") or () for p in e.get("mutated_paths") or ()})
        stay = f" The files that it had changed stay as they are: {', '.join(map(shown_name, files))}." if files else " It had changed no file."
        end = f"(An error ended this run: {words.rstrip('.')}.{stay} Say \"go on\" and it goes on from here.)"
        if self.toolbox.stashes.left():
            end += f"\n\n{self.toolbox.stashes.for_the_person()}"
        if self.toolbox.thrown_away.left():
            end += f"\n\n{self.toolbox.thrown_away.for_the_person()}"
        said = _on_the_way(so_far.get("said") or (), _more_than(so_far.get("there") or "", "".join(so_far.get("content") or ()), half=True, ran=so_far.get("ran", False)), so_far.get("reader"))
        rounds, gen = list(so_far.get("round_timings") or ()), list(so_far.get("gen") or ())
        return {
            "ok": False, "broke_off": words, "final_text": "\n\n".join(filter(None, [*(so_far.get("answered") or ()), said, end])),
            "tool_events": list(so_far.get("tool_events") or ()), "thinking_text": "".join(so_far.get("thinking") or ()), "rounds": len(rounds),
            **({thoughts.NOTE: so_far[thoughts.NOTE]} if so_far.get(thoughts.NOTE) else {}),
            "round_timings": rounds, "round_receipts": rounds, "messages": list(so_far.get("messages") or ()), "total_gen": sum(gen), "max_gen": max(gen, default=0),
            "mean_gen": round(sum(gen) / max(1, len(gen)), 1), "completion_tokens": sum(gen), "context_mode": self.mode, "max_tokens_floor": self.max_tokens,
            "n_ctx": self.n_ctx, "wall_s": round(time.perf_counter() - so_far["began"], 3) if "began" in so_far else 0.0,
        }

    def _run(
        self,
        user_prompt: str,
        *,
        prior_turns: Sequence[Mapping[str, Any]] = (),
        on_amendment_check: Optional[Any] = None,
        started: Optional[float] = None,
        after_start: Optional[Callable[[], None]] = None,
        reads_mail: bool = True,
        asked_by: Sequence[mailbox.Message] = (),
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """One run. `started`: the clock of the run that this one belongs to. `after_start` may put more behind the question.
        `asked_by`: the messages that the question was made of."""
        t_wall0 = time.perf_counter() if started is None else started
        box = self.toolbox  # its deadline moves while a question to the person is open
        if started is None:
            box.waited_s = 0.0
        box.turn_s, box.turn_deadline = (0.0, None) if self.timeout_s is None else (self.timeout_s, t_wall0 + self.timeout_s + box.waited_s)
        timed_out = False

        def expired() -> bool:
            nonlocal timed_out
            if not self._aborted and box.turn_deadline is not None and time.perf_counter() >= box.turn_deadline:
                timed_out = True
            return timed_out

        def may_be_silent() -> float:
            """So long the model server may say nothing at all."""
            return SILENT_S if box.turn_deadline is None else min(SILENT_S, max(0.001, box.turn_deadline - time.perf_counter()))

        def stream_until_deadline(req: ComposedRequest, kwargs: dict[str, Any]) -> Iterator[dict[str, Any]]:
            if expired():
                return
            view = self.kernel.model_view(self.thread_id)

            def compose_again() -> None:
                nonlocal req, kwargs, view
                view = self.kernel.model_view(self.thread_id)
                self.policy.cumulative_prompt_tokens -= req.prompt_tokens  # only what is sent counts
                req = self.policy.compose()
                now = {"messages": req.to_send, "brick_ids": req.brick_ids, "compose_mode": req.compose_mode, "checkpoint_id": req.checkpoint_id}
                kwargs = {**kwargs, **{key: v for key, v in now.items() if key in kwargs}}

            def send() -> Iterator[dict[str, Any]]:
                """When the person cuts something out, or hides a file, in the moment before a request leaves, it is put together again without that."""
                nonlocal since
                while True:
                    now = self.policy.now  # the look with which this request was put together: only what it has left out does not count
                    texts = self.toolbox.read_files | self._earlier
                    texts -= now.gone(texts) if now is not None else set()
                    own = req.files | self.kernel.files_joined(view, req.joined)
                    self.behind |= own.union(texts & self.toolbox.read_files, self.policy.had)
                    try:
                        yield from self.kernel.send_to_model(self.kernel.adapter, view, own | texts, req.joined, self.toolbox.moved_files, since=since, **kwargs)
                        return
                    except (HiddenMeanwhile, CutMeanwhile):
                        pass
                    if self._aborted or expired():
                        return
                    since = self.kernel.texts_so_far()
                    compose_again()

            stream, begun = send(), []
            ended = threading.Event()

            def cut_at_the_end() -> None:
                """An adapter looks at the time only when words come, and empty lines keep a connection open. So the connection itself is cut."""
                while not ended.wait(max(1.0, box.turn_deadline - time.perf_counter())):  # each second once the time is over: one may just be opening
                    if expired():
                        self._answer.cut()

            if box.turn_deadline is not None:
                threading.Thread(target=cut_at_the_end, name="end-of-time", daemon=True).start()
            try:
                turn = Turn(getattr(self.kernel, "_room_lock", None))
                try:
                    without, extra = getattr(self.policy, "without_asked_text", bool), 0
                    for asked_times in itertools.count(1):
                        tries = asked_times - extra
                        if tries >= (5 if kwargs.get("brick_ids") and hasattr(self.kernel, "_opened") else 1):
                            break

                        def leave_out() -> bool:  # an extra goes before any file does, and asking without it is one try more
                            nonlocal extra
                            extra += (some := without())
                            return some

                        def think_less() -> bool:
                            nonlocal extra
                            extra += (some := self.policy.thinks_less())
                            return some

                        left = None if box.turn_deadline is None else lambda: box.turn_deadline - time.perf_counter()  # noqa: E731
                        with at_once.ask(
                            self.kernel.adapter, kwargs, may_wait=not turn.held, seconds_left=left, meanwhile=lambda: self.kernel._needs_nothing(self.policy),
                        ) as reader:
                            if reader.waited:
                                if expired():
                                    return
                                if "timeout_s" in kwargs:
                                    kwargs = {**kwargs, "timeout_s": may_be_silent()}
                                    stream = send()
                            opened = self.kernel._opened(reader.watch(stream), last=tries >= 3, tries=tries, turn=turn, key=self.policy, without=leave_out, shorter=think_less)
                        if opened is not None:
                            stream = opened
                            if isinstance(self.policy, KVOSPolicy):
                                self.policy.was_let_in()
                            break
                        compose_again()  # without the files that had to leave
                        stream = send()
                    while not kwargs.get("brick_ids"):  # files as text: the server says how much it takes
                        try:
                            first = next(stream, None)
                            begun = [] if first is None else [first]
                            break
                        except too_long.TooLongError as exc:
                            if expired() or isinstance(self.policy, LegacyLinearPolicy) and not self.policy.thinks_less():
                                raise
                            if isinstance(self.policy, KVOSPolicy) and not self.policy.takes_less(exc):
                                exc.args = (exc.words(self.policy.what_fills(exc), without=len(self.policy.put_aside)),)
                                raise
                            self.policy.cumulative_prompt_tokens -= req.prompt_tokens
                            req = self.policy.compose()
                            kwargs = {**kwargs, "messages": req.to_send, **({"checkpoint_id": req.checkpoint_id} if "checkpoint_id" in kwargs else {})}
                            stream = send()
                finally:
                    turn.give_back()
                for event in itertools.chain(begun, stream):
                    if expired():
                        return
                    yield event
            except Exception as exc:
                if not self._aborted and not (isinstance(exc, (OSError, http.client.HTTPException, BrokeOff)) and expired()):
                    raise
            finally:
                ended.set()
                close = getattr(stream, "close", None)
                if close is not None:
                    close()

        room_seen = len(getattr(self.kernel, "room_told", []))
        told_left_out: set[str] = set()
        after_edit_seen = len(getattr(self.policy, "after_edit_told", []))
        self.kernel.read_changed_files()
        self.toolbox.knows_what_is_loaded()
        self._earlier = {str(f) for t in prior_turns for f in t.get("rests_on") or ()}
        box.stashes.wanted = box.stashes.wanted or stashes.wanted(user_prompt)
        self.policy.start_request(user_prompt, prior_turns=prior_turns)
        if self.shadow is not None:
            self.shadow.start_request(user_prompt, prior_turns=prior_turns)
        if after_start is not None:
            after_start()

        round_gen_tokens: list[int] = []
        round_think_tokens: list[int] = []
        round_timings: list[dict[str, Any]] = []
        ttft_list_ms: list[float] = []
        cutoffs = 0
        consecutive_cutoffs = 0
        cutoff_recoveries = 0
        tool_specs = self.toolbox.tool_specs(include_kv_tools=True)
        tool_names = [str(sp.get("name") or "") for sp in tool_specs]
        unreadable_in_a_row = 0
        asked_again = False  # to write a call without a mark properly
        asked_to_do_it = False  # what it had only announced
        empties = 0  # replies with nothing but thoughts, in a row
        asked_anew = not self._costs_nothing()  # the same request once more, after a reply with its call as text
        may_stand = ""  # the reply that it was asked about just now. Without a call behind it, it is the answer
        there = ""  # the answer behind which KVDeck has asked something. A model can give it once more, and the person does not get it twice
        asked_at = 0  # how many tools had run by then
        asked_for_stash = False  # to take its changes out of git's stash
        refused_in_a_row = 0
        unreadable_tool_calls = 0
        unreadable_reply = ""
        failure_reason = ""
        incomplete_cutoff = False
        completed_reply = False
        min_headroom = self.n_ctx
        thinking_back: dict[str, int] = {}  # of the last request: what the model got back of its own thinking
        total_model_s = 0.0
        total_tool_s = 0.0
        total_ttft_ms = 0.0
        peak_p_loop = 0.0
        loop_triggers = 0
        repeated = ""  # what the person was told when thinking was ended because it repeated itself
        tool_events: list[dict[str, Any]] = []
        thinking_parts: list[str] = []
        p_loop_series: list[float] = []
        h_top20_series: list[float] = []
        final_text = ""
        answered: list[str] = []  # whole answers, after which a message was still there
        said: list[str] = []  # what stood before the tools of each round. A whole answer needs none of it; it is what is left of a run that was stopped
        to_do: list[mailbox.Message] = []  # messages for the next request
        in_request = list(asked_by)  # messages in a request that the model has not begun to answer
        messages_read: list[dict[str, Any]] = []
        rounds_executed = 0
        self.so_far = {
            "tool_events": tool_events, "thinking": thinking_parts, "round_timings": round_timings, "gen": round_gen_tokens,
            "answered": answered, "said": said, "messages": messages_read, "began": t_wall0,
        }

        def cut_meanwhile() -> Iterator[tuple[str, dict[str, Any]]]:
            """For the person, once for each cut and each hidden file: something that this run has read is left out now."""
            met = self.policy.now.met if self.policy.now is not None else {}
            if new := {f for f, ids in met.items() if ids - self._cut_told}:
                self._cut_told.update(*met.values())
                yield ("context_relief", {"round": round_idx, "mode": self.mode, "action": "left_out", "files": sorted(new), "honest_label": kept_texts.told(new)})
            if new := (self.policy.now.hid if self.policy.now is not None else set()) - self._cut_told:
                self._cut_told |= new
                yield ("context_relief", {"round": round_idx, "mode": self.mode, "action": "left_out", "files": sorted(new), "honest_label": kept_texts.told_hidden(new)})

        def thinking_told() -> Iterator[tuple[str, dict[str, Any]]]:
            while told := getattr(self.policy, "thinking_told", None):
                yield ("context_relief", {"round": round_idx, "mode": self.mode, "action": "left_out", "files": [], "honest_label": told.pop(0)})

        def _rel_ms() -> float:
            return round(max(0.0, (time.perf_counter() - t_wall0) * 1000.0), 2)

        def _emit_tl(ev_name: str, payload: Mapping[str, Any]) -> None:
            try:
                if hasattr(self.kernel, "emit"):
                    self.kernel.emit(ev_name, dict(payload))
            except Exception:
                pass

        thinks_back = thoughts.chosen(self.kernel) != thoughts.OFF and thoughts.goes_back(self.kernel.adapter, self.thinker)
        if isinstance(self.policy, KVOSPolicy):
            self.policy.thinker = self.thinker
            self.policy.sums = getattr(self.kernel, "thought_sums", None) if thinks_back and thoughts.chosen(self.kernel) == thoughts.MATTERS else None
        thought_steps: list[dict[str, Any]] = []
        self.so_far[thoughts.NOTE] = {"model": self.thinker, thoughts.PLACE: thoughts.place(self.kernel.adapter), "began": round(time.time(), 3), "steps": thought_steps}

        def thought_now(until: Optional[int] = None) -> str:
            """What goes back of the thinking of this step. It is noted in any case: the person can choose otherwise for the next request."""
            text = "".join(thinking_parts[round_think_from:])
            most = self.policy._output_chars(12_000) if isinstance(self.policy, KVOSPolicy) else 12_000
            step = thoughts.step(text, round_idx, round_think_at, repeated=round_repeated, cut=round_cut, call_at=until, stopped=self._aborted or bool(broke) or expired(), most=most)
            if step is None:
                return ""
            thought_steps.append(step)
            return thoughts.text_of(step, "".join(thinking_parts)) if thinks_back else ""

        wanted = asked_tests.asked(user_prompt) if "run_command" in tool_names else None
        seen = box.asked = None if wanted is None else asked_tests.Seen(wanted)
        only_commands = round_notes.OnlyCommands(limited=self.max_rounds is not None or self.timeout_s is not None, seen=seen)
        circles, came_since = round_notes.Circles(), False
        consecutive_read_only_rounds = 0
        wrapup_nudge_sent = False
        wrapup_round = (max(8, int(self.max_rounds * 0.82))
                        if self.max_rounds is not None and self.max_rounds >= 12 else None)

        for round_idx in itertools.count(1):
            if expired() or (self.max_rounds is not None and round_idx > self.max_rounds):
                break
            if self._aborted:
                yield ("aborted", {"round": round_idx, "reason": "aborted_by_human"})
                break
            rounds_executed = round_idx
            since = self.kernel.texts_so_far()

            if callable(on_amendment_check) and (said := on_amendment_check(round_idx, tool_events)):
                said = [said] if isinstance(said, str) else [s for s in said if s]
                if said and said[0].strip():
                    self.mailbox.put("\n".join(said))

            # KVDeck-OS v3.5 Checkpoint-Composed Frozen-H_bus MMU:
            # - Round 1: pack any inherited standalone files into cohesive `&T` crates ONCE before locking H_bus.
            # Tail-only controls check before compose. Prompt mode counts the assembled request below.
            if self.mode == "kv_os" and isinstance(self.policy, KVOSPolicy):
                if self.policy._freeze_h_bus_mid_turn:
                    need_compact_ckpt = (
                        self.policy.compact_scope == "tail" and bool(self.policy.session_tail)
                        and self.policy.checkpoint_due(0, self.policy._estimate_session_tail_tokens())
                    )
                    if round_idx == 1:
                        pack_res = self.policy.pack_immutable_crates()
                        if pack_res.get("action") == "pack_crates":
                            yield ("context_relief", {"round": round_idx, "mode": self.mode, **pack_res})
                        for relief in self.policy.make_room():
                            yield ("context_relief", {"round": round_idx, "mode": self.mode, **relief})
                    elif need_compact_ckpt:
                        flush_res = self.policy.flush_dirty_bricks(sync=False)
                        if not flush_res.get("failed_files"):
                            self.policy.fold_talk()
                        yield ("context_relief", {"round": round_idx, "mode": self.mode, **flush_res})
                else:
                    pack_res = self.policy.pack_immutable_crates()
                    if pack_res.get("action") == "pack_crates":
                        yield ("context_relief", {"round": round_idx, "mode": self.mode, **pack_res})
                    for relief in self.policy.make_room():
                        yield ("context_relief", {"round": round_idx, "mode": self.mode, **relief})
                        try:
                            if getattr(self.kernel, "time_machine", None) is not None and getattr(self.kernel, "active_thread_id", None):
                                r_sp = self.kernel.time_machine.record_standalone_span(
                                    thread_id=self.kernel.active_thread_id,
                                    track="kv_bus",
                                    kind="kv_relief",
                                    label=f"KV MMU: {relief.get('action', 'offload')} ({relief.get('path') or relief.get('freed_tokens', '')})",
                                    duration_ms=18.0,
                                    status="ok",
                                    agent_id="main",
                                    lane_kind="agent",
                                    signal_level="info",
                                    touched_files=[str(relief["path"])] if relief.get("path") else [],
                                    attributes={"round": round_idx, **relief},
                                )
                                _emit_tl("timeline_span_end", {"thread_id": self.kernel.active_thread_id, "span": r_sp})
                        except Exception:
                            pass

            if round_idx > 1 and (news := self.toolbox.changed_elsewhere())["notices"]:
                notices = self.policy._changed_by_command({"tool": "terminal", "rescan": news, "mutated_paths": news["deleted"]}) if isinstance(self.policy, KVOSPolicy) else news["notices"]
                self.policy.record_message(changed_files_told(notices).strip())
                names = [*(c["path"] for c in news["changed"] if not c["silent_swap"]), *news["deleted"]]
                yield ("context_relief", {"round": round_idx, "mode": self.mode, "action": "changed_elsewhere", "files": names, "honest_label": changed_elsewhere_text(names)})
            to_do += self.mailbox.take() if reads_mail else []
            if to_do:
                box.stashes.wanted = box.stashes.wanted or any(stashes.wanted(m.text) for m in to_do)
                words = self.mailbox.words(to_do)
                self.policy.record_message(words)
                if self.shadow is not None:
                    self.shadow.record_message(words)
                for kind, old_name, old_key in ((mailbox.WHEN_DONE, "agent_followup", "message"), (mailbox.NEXT_STEP, "agent_amendment", "new_request")):
                    if some := [m.text for m in to_do if m.when == kind]:
                        yield (old_name, {"round": round_idx, "mode": self.mode, old_key: "\n\n".join(some), "notice": words})
                if box.run is not None and any(m.when == mailbox.WHEN_DONE for m in to_do):  # the next task: a yes to read was for the answer before it
                    box.run.may_read = frozenset()
                in_request, to_do, there = [*in_request, *to_do], [], ""

            if isinstance(self.policy, KVOSPolicy) and self.policy.sums is not None:
                if box.let_read:  # what it thinks from now on holds text that the person has opened for this run only, and a sum-up can be asked for later
                    self.policy.sums = None
            if isinstance(self.policy, KVOSPolicy) and self.policy.sums is not None:
                self.policy.put_sums()
                self.policy.sums.answered()  # one that found no free place tries again
            req = self.policy.compose()
            if (isinstance(self.policy, KVOSPolicy) and self.policy.compact_scope == "prompt" and self.policy.checkpoint_due(req.safe_tokens if self.policy._fold_by_room else req.prompt_tokens, 0, req.brick_tokens)
                    and self.policy.thinking_leaves()):
                self.policy.cumulative_prompt_tokens -= req.prompt_tokens
                req = self.policy.compose()
            if (isinstance(self.policy, KVOSPolicy) and self.policy.compact_scope == "prompt"
                    and self.policy.session_tail and self.policy.checkpoint_due(req.safe_tokens if self.policy._fold_by_room else req.prompt_tokens, 0, req.brick_tokens)):
                # Only the recomposed request goes to inference. Count its prompt once.
                self.policy.cumulative_prompt_tokens -= req.prompt_tokens
                flush_res = self.policy.flush_dirty_bricks(sync=False)
                if not flush_res.get("failed_files"):
                    self.policy.fold_talk()
                yield ("context_relief", {"round": round_idx, "mode": self.mode,
                                          "trigger_prompt_tokens": req.prompt_tokens, **flush_res})
                req = self.policy.compose()
            room = getattr(self.policy, "room", None)
            headroom = self.n_ctx - (req.prompt_tokens if room is None else req.safe_tokens)
            if headroom < (self.max_tokens if room is None else room.answer):
                relief = self.policy.relieve(force=True) if isinstance(self.policy, KVOSPolicy) else self.policy.relieve()
                yield ("context_relief", {"round": round_idx, "mode": self.mode, **relief})
                try:
                    if getattr(self.kernel, "time_machine", None) is not None and getattr(self.kernel, "active_thread_id", None):
                        r_sp = self.kernel.time_machine.record_standalone_span(
                            thread_id=self.kernel.active_thread_id,
                            track="kv_bus",
                            kind="kv_relief",
                            label=f"KV Relief: {relief.get('action', 'offload')} ({relief.get('path') or relief.get('freed_tokens', '')})",
                            duration_ms=28.0,
                            status="warn",
                            agent_id="main",
                            lane_kind="agent",
                            signal_level="warn",
                            touched_files=[str(relief["path"])] if relief.get("path") else [],
                            attributes={"round": round_idx, **relief},
                        )
                        _emit_tl("timeline_span_end", {"thread_id": self.kernel.active_thread_id, "span": r_sp})
                except Exception:
                    pass
                req = self.policy.compose()
                headroom = self.n_ctx - (req.prompt_tokens if room is None else req.safe_tokens)
            min_headroom = min(min_headroom, headroom)
            thinking_back = {"tokens": sum(map(_thinking_tokens, req.messages)), "steps": sum(thoughts.FIELD in m for m in req.messages)}
            if earlier := [t for t in getattr(self.policy, "round_trace", ())[:getattr(self.policy, "_capsules", 0)] if getattr(t, "kind", "") == "thought"]:
                thinking_back = {**thinking_back, "tokens": thinking_back["tokens"] + sum(map(estimate_tokens, earlier)), "answers": len(earlier)}
            yield from thinking_told()

            for line in getattr(self.kernel, "room_told", [])[room_seen:]:
                yield ("context_relief", {"round": round_idx, "mode": self.mode, "action": "card_full", "honest_label": line["text"], **line})
            room_seen = len(getattr(self.kernel, "room_told", []))
            left_out = getattr(self.policy, "left_out", [])
            if set(left_out) - told_left_out:
                yield ("context_relief", {"round": round_idx, "mode": self.mode, "action": "left_out", "files": list(left_out), "honest_label": left_out_text(left_out)})
            told_left_out |= set(left_out)
            yield from itertools.chain(cut_meanwhile(), thinking_told())
            for info in getattr(self.policy, "after_edit_told", [])[after_edit_seen:]:
                after_edit_seen += 1
                yield ("context_relief", {"round": round_idx, "mode": self.mode, "action": "after_edit", "honest_label": after_edit.words(info), "after_edit": info})
            shadow_snap = self.shadow.record_round(req.prompt_tokens) if self.shadow is not None else None
            yield ("mount", {
                "round": round_idx,
                "context_mode": self.mode,
                "prompt_tokens": req.prompt_tokens,
                "headroom_tokens": headroom,
                "compose_mode": req.compose_mode,
                "compose_ms": req.compose_ms,
                "extract_total_ms": req.extract_ms,
                "tail_tokens": req.tail_tokens,
                "brick_tokens": req.brick_tokens,
                "tail_exceeds_bricks": req.tail_exceeds_bricks,
                "mounted_files": req.mounted_files,
                "shadow_ledger": shadow_snap,
            })

            # Stream completion from StudioKernel's active adapter
            t_m0 = time.perf_counter()
            stream_kwargs, (sig_params, _) = self._to_send(req, headroom), self._adapter_takes()

            content_parts: list[str] = []
            asked_at = len(tool_events) if may_stand else asked_at
            self.so_far["content"], self.so_far["there"], self.so_far["ran"] = content_parts, (there := may_stand or there), len(tool_events) > asked_at
            reader = written_calls.WrittenCalls(tool_names.__contains__, written_calls.declared_types(tool_specs), "once_more" if asked_again else "", ends_behind_a_call=True)
            self.so_far["reader"] = reader
            shown_parts: list[str] = []
            ends_with_a_call = False  # one that counts as quoted, with nothing behind it (`quoted_calls`): the block in front of it may only lack its end
            may_ask_anew = not asked_anew and bool(tool_names) and not there and not answered and (self.max_rounds is None or round_idx < self.max_rounds)
            held = written_calls.HeldBack(tool_names) if may_ask_anew else None
            untold: list[str] = []  # of a reply behind `there`, until it is known whether it says something else
            native_tool_calls: list[dict[str, Any]] = []
            last_stats: dict[str, Any] = {}
            round_think_chunks = 0
            round_think_from, round_think_at, round_repeated = len(thinking_parts), sum(map(len, thinking_parts)), False
            round_cut = False
            round_peak_p: Optional[float] = None
            round_p_loop_series: list[float] = []
            round_last_h20: Optional[float] = None
            round_think_start_ms = _rel_ms()
            round_first_content_ms: Optional[float] = None
            live_th_sid = f"live_th_r{round_idx}_{int(time.time() * 1000) % 100000}"
            live_out_sid: Optional[str] = None
            _emit_tl("timeline_span_start", {
                "thread_id": getattr(self.kernel, "active_thread_id", None),
                "span_id": live_th_sid,
                "agent_id": "main",
                "lane_kind": "agent",
                "track": "think",
                "label": f"<think> R{round_idx} (streaming…)",
                "rel_start_ms": round_think_start_ms,
            })
            if "timeout_s" in sig_params:
                stream_kwargs["timeout_s"] = may_be_silent()
            if "over" in sig_params:
                stream_kwargs["over"] = expired
            broke: Optional[BrokeOff] = None
            answer = stream_until_deadline(req, stream_kwargs)
            while True:
                try:
                    ev = next(answer, None)
                except BrokeOff as exc:
                    broke = exc
                    last_stats = {"finish_reason": "broke_off"}
                if in_request and not broke and not self._aborted and not timed_out and (ev or {}).get("type") != "error":
                    self.mailbox.arrived(in_request)
                    messages_read += [{"round": round_idx, **m.shown()} for m in in_request]
                    yield mailbox.event(in_request, mailbox.ARRIVED, round_idx)
                    in_request = []
                if broke or ev is None:
                    break
                for line in getattr(self.kernel, "room_told", [])[room_seen:]:  # the server had no room for this request
                    yield ("context_relief", {"round": round_idx, "mode": self.mode, "action": "card_full", "honest_label": line["text"], **line})
                room_seen = len(getattr(self.kernel, "room_told", []))
                left_out = getattr(self.policy, "left_out", [])
                if set(left_out) - told_left_out:  # the server took less than was reckoned
                    yield ("context_relief", {"round": round_idx, "mode": self.mode, "action": "left_out", "files": list(left_out), "honest_label": left_out_text(left_out)})
                    told_left_out |= set(left_out)
                yield from itertools.chain(cut_meanwhile(), thinking_told())
                if self._aborted:
                    yield ("aborted", {"round": round_idx, "reason": "aborted_by_human"})
                    break
                etype = ev.get("type")
                if etype == "content":
                    delta = str(ev.get("delta") or "")
                    if delta and round_first_content_ms is None:
                        round_first_content_ms = _rel_ms()
                        live_out_sid = f"live_out_r{round_idx}_{int(time.time() * 1000) % 100000}"
                        _emit_tl("timeline_span_end", {
                            "thread_id": getattr(self.kernel, "active_thread_id", None),
                            "span_id": live_th_sid,
                            "status": "ok",
                            "tokens": round_think_chunks,
                        })
                        _emit_tl("timeline_span_start", {
                            "thread_id": getattr(self.kernel, "active_thread_id", None),
                            "span_id": live_out_sid,
                            "agent_id": "main",
                            "lane_kind": "agent",
                            "track": "output",
                            "label": f"Reply R{round_idx} (streaming…)",
                            "rel_start_ms": round_first_content_ms,
                        })
                    content_parts.append(delta)
                    ends_with_a_call = ev.get("quoted") is True or ends_with_a_call and not delta.strip()
                    if shown := (reader.quote if ev.get("quoted") else reader.feed)(delta):
                        shown_parts.append(shown)
                        if there:
                            untold.append(shown)
                        elif shown := held.feed(shown) if held is not None else shown:
                            yield ("token", {"delta": shown, "round": round_idx})
                    if reader.ended_at is not None:  # the results come next, and the model would only make them up
                        last_stats = {"finish_reason": "tool_calls", "completion_tokens": len(content_parts) + round_think_chunks}
                        break
                elif etype in ("think", "reasoning"):
                    delta = str(ev.get("delta") or "")
                    if delta:
                        thinking_parts.append(delta)
                    round_think_chunks += 1
                    yield ("reasoning", {"delta": delta, "round": round_idx, "tokens": int(ev.get("tokens") or round_think_chunks)})
                elif etype == "tool_calls":
                    for tc in ev.get("tool_calls") or []:
                        if isinstance(tc, dict) and tc.get("name"):
                            native_tool_calls.append({
                                "id": str(tc.get("id") or ""),
                                "name": str(tc["name"]),
                                "arguments": tc.get("arguments") if isinstance(tc.get("arguments"), dict) else {},
                            })
                elif etype == "loop_telemetry":
                    p_l = ev.get("p_loop")
                    if isinstance(p_l, (int, float)):
                        peak_p_loop = max(peak_p_loop, float(p_l))
                        round_peak_p = float(p_l) if round_peak_p is None else max(round_peak_p, float(p_l))
                        val_r = round(float(p_l), 4)
                        p_loop_series.append(val_r)
                        round_p_loop_series.append(val_r)
                    if ev.get("nudge_close_think") or ev.get("triggered"):
                        loop_triggers += 1
                    yield ("loop_telemetry", {**ev, "round": round_idx})
                elif etype == "repeated":
                    repeated, round_repeated = ev["text"], True
                    yield ("context_relief", {"round": round_idx, "mode": self.mode, "action": "repeated", "honest_label": repeated, "text": repeated})
                elif etype == "entropy":
                    h_v = ev.get("h_top20") if ev.get("h_top20") is not None else ev.get("h20")
                    if isinstance(h_v, (int, float)):
                        round_last_h20 = round(float(h_v), 4)
                        h_top20_series.append(round_last_h20)
                    yield ("entropy", {**ev, "round": round_idx})
                elif etype == "done":
                    last_stats = dict(ev)
                elif etype == "error":
                    _emit_tl("timeline_span_end", {"thread_id": getattr(self.kernel, "active_thread_id", None), "span_id": live_th_sid, "status": "error"})
                    yield ("error", {"round": round_idx, "error": str(ev.get("error") or "adapter error")})
                    return
            answer.close()  # ends the request on the server too, also after a stop
            if rest := reader.flush():
                shown_parts.append(rest)
                if there:
                    untold.append(rest)
                elif rest := held.feed(rest) if held is not None else rest:
                    yield ("token", {"delta": rest, "round": round_idx})
            whole = "".join(content_parts)
            anew = (may_ask_anew and not (self._aborted or expired() or broke or reader.calls or native_tool_calls or last_stats.get("refused_call")) and last_stats.get("finish_reason") != "length"
                    and (written_calls.only_calls(whole, tool_names.__contains__) if tool_events else written_calls.wrote_a_call(whole, tool_names, user_prompt)))
            if held is not None and not anew and (rest := held.rest()):
                yield ("token", {"delta": rest, "round": round_idx})
            more = there and _more_than(there, "".join(untold), half=self._aborted or expired() or broke is not None or last_stats.get("finish_reason") == "length", ran=self.so_far["ran"])
            if more:
                yield ("token", {"delta": f"\n\n{more}", "round": round_idx})

            if self._aborted or expired():
                thought_now()
                final_text = more if there else "".join(content_parts) if self._aborted and "".join(content_parts).strip() else final_text
                _emit_tl("timeline_span_end", {"thread_id": getattr(self.kernel, "active_thread_id", None), "span_id": live_th_sid, "status": "warn"})
                if live_out_sid:
                    _emit_tl("timeline_span_end", {"thread_id": getattr(self.kernel, "active_thread_id", None), "span_id": live_out_sid, "status": "warn"})
                break

            round_end_ms = _rel_ms()
            round_think_end_ms = (
                round_first_content_ms
                if (round_first_content_ms is not None and round_think_chunks > 0)
                else round_end_ms
            )
            round_model_s = time.perf_counter() - t_m0
            total_model_s += round_model_s
            reply = "".join(shown_parts) if reader.without_a_mark else "".join(content_parts)[: reader.ended_at]
            final_text = more if there else reply
            gen_tok = int(last_stats.get("completion_tokens") or estimate_tokens(reply))
            think_tok = int(last_stats.get("think_tokens") or round_think_chunks)
            round_gen_tokens.append(gen_tok)
            round_think_tokens.append(think_tok)
            rt_ttft = float(last_stats.get("ttft_ms") or 0.0)
            total_ttft_ms += rt_ttft
            ttft_list_ms.append(round(rt_ttft, 2))
            finish_reason = str(last_stats.get("finish_reason") or "stop")
            round_cut = finish_reason == "length" or last_stats.get("closed_think") is False
            if round_cut:
                cutoffs += 1
            round_tombstones = 0
            if self.mode == "kv_os":
                round_tombstones = len(getattr(self.kernel, "t3_tombstones", ()) or ())
                act_core = getattr(self.kernel, "active_memory_core", None)
                if act_core is not None:
                    round_tombstones += sum(1 for ev in act_core.history.events if getattr(ev, "tainted", False))
            norm_rr = normalize_model_round_receipt(
                round_index=round_idx,
                stats=last_stats,
                context_mode=self.mode,
                bricks_mounted=list(req.brick_ids or []),
                tombstones_applied=round_tombstones,
                fallback_prompt_tokens=int(req.prompt_tokens or 0),
                fallback_completion_tokens=gen_tok,
                fallback_think_tokens=think_tok,
                fallback_total_ms=round(round_model_s * 1000.0, 2),
                compose_ms=float(req.compose_ms or 0.0),
                extra={
                    "server_prompt_tokens": last_stats.get("prompt_tokens"),
                    "mounted_tokens": req.brick_tokens if req.tail_only else 0,
                    "brick_ids": list(req.brick_ids or []),
                    "think_start_ms": round_think_start_ms,
                    "think_end_ms": round_think_end_ms,
                    "reply_start_ms": round_first_content_ms,
                    "reply_end_ms": round_end_ms,
                    "content_tokens": gen_tok,
                    "p_loop": round(round_peak_p, 4) if round_peak_p is not None else None,
                    "p_loop_series": round_p_loop_series[-32:] if round_p_loop_series else None,
                    "h_top20": round_last_h20,
                },
            )
            norm_rr["cutoff"] = round_cut
            round_timings.append(norm_rr)
            _emit_tl("timeline_span_end", {
                "thread_id": getattr(self.kernel, "active_thread_id", None),
                "span_id": live_th_sid,
                "status": "error" if round_cut or broke else "ok",
                "tokens": think_tok,
            })
            if live_out_sid:
                _emit_tl("timeline_span_end", {
                    "thread_id": getattr(self.kernel, "active_thread_id", None),
                    "span_id": live_out_sid,
                    "status": "error" if round_cut or broke else "ok",
                    "tokens": gen_tok,
                })

            if broke:  # no tool call of half an answer runs, and the server is not asked again by itself
                failure_reason = "broke_off"
                reply = more if there else reply
                yield ("token", {"delta": f"\n\n{broke}" if reply or there else str(broke), "round": round_idx})
                final_text = f"{reply[: find_unreadable_tool_call(reader.as_read(reply), tool_names)]}\n\n{broke}".lstrip()
                thought_now()
                if hasattr(self.policy, "record_assistant_turn"):
                    self.policy.record_assistant_turn(final_text, [])
                else:
                    self.policy.record_assistant_reply(final_text)
                break

            if anew:  # nothing has run, and the reply goes nowhere: the next request is this one again. KVDeck sends no seed, so the server draws another answer
                asked_anew, final_text = True, ""
                self.so_far["asked_anew"] = whole
                yield ("tool_parse_error", {"round": round_idx, "errors": [written_calls.ANEW], "will_retry": True})
                continue

            calls, parse_errors = list(reader.calls), _for_the_agent(reader.errors)
            asked_again = asked_again or reader.without_a_mark and not calls
            if native_tool_calls:
                calls = native_tool_calls + calls

            # A tool call nobody could read is not an answer: never let the turn end on it as a success.
            unreadable_at: Optional[int] = None
            thought_until: Optional[int] = None  # an unreadable call stands there in the thinking
            refused = last_stats.get("refused_call")  # the server could not read it either
            if refused:
                calls, parse_errors = [], []
                unreadable_at = find_unreadable_tool_call(reader.as_read(reply), tool_names)
                if unreadable_at is None:
                    unreadable_at = len(reply)
            elif not calls and not round_cut:
                unreadable_at = find_unreadable_tool_call(reader.as_read(reply), tool_names)
                if unreadable_at is None and not reply.strip():
                    # Some models leave the call inside their thinking and then say nothing.
                    if (thought_until := find_unreadable_tool_call("".join(thinking_parts[round_think_from:]), tool_names)) is not None:
                        unreadable_at = 0
                if unreadable_at is None and (parse_errors or finish_reason == "tool_calls"):
                    unreadable_at = len(reply)
            # Keep the broken markup out of the history, or the model copies it.
            kept_reply = reply if unreadable_at is None else reply[:unreadable_at]

            call_ids: list[str] = []
            if hasattr(self.policy, "record_assistant_turn"):
                call_ids = self.policy.record_assistant_turn(kept_reply, calls, reader, thinking=thought_now(thought_until))
            else:
                self.policy.record_assistant_reply(kept_reply, thinking=thought_now(thought_until))
            if self.shadow is not None:
                self.shadow.record_assistant_reply(reply)

            if refused:
                refused_in_a_row += 1
                unreadable_tool_calls += 1
                unreadable_reply = reply
                will_retry = refused_in_a_row <= MOST_REFUSALS and (self.max_rounds is None or round_idx < self.max_rounds)
                yield ("tool_parse_error", {"round": round_idx, "errors": [for_the_model(refused)], "will_retry": will_retry})
                if will_retry:
                    self.policy.record_parse_errors([for_the_model(refused)])
                    continue
                failure_reason = "refused_tool_call"
                final_text = f"{kept_reply}\n\n{for_the_person(refused_in_a_row)}".lstrip()
                break
            if unreadable_at is not None:
                unreadable_in_a_row += 1
                unreadable_tool_calls += 1
                unreadable_reply = reply
                consecutive_cutoffs = 0
                errors = list(parse_errors) or ["Your last reply had a tool call KVDeck could not read, so nothing ran."]
                will_retry = unreadable_in_a_row <= 1 and (self.max_rounds is None or round_idx < self.max_rounds)
                yield ("tool_parse_error", {"round": round_idx, "errors": errors, "will_retry": will_retry})
                if will_retry and not may_stand and reader.without_a_mark and reader.errors == [written_calls.OWN_FORM]:  # it can be an example as well
                    asked_to_do_it = True
                    may_stand, final_text = "".join(content_parts).strip(), ""
                    answered.append(may_stand)
                    self._note(self._meant_or_not("it ends with a tool call that is written as text"))
                    continue
                if will_retry:
                    self.policy.record_parse_errors([*errors, self._how_to_call()])
                    continue
                failure_reason = "unreadable_tool_call"
                final_text = (
                    "I stopped before finishing: the model asked for a tool in a form KVDeck could not read"
                    + (", twice in a row." if unreadable_in_a_row > 1 else ".")
                    + " That tool did not run. Try again, or use a model or server that supports tool calls."
                )
                break
            unreadable_in_a_row = 0

            if not calls and not parse_errors:
                if round_cut:
                    consecutive_cutoffs += 1
                    if consecutive_cutoffs <= 2 and (self.max_rounds is None or round_idx < self.max_rounds):
                        cutoff_recoveries += 1
                        if hasattr(self.policy, "record_cutoff_recovery"):
                            self.policy.record_cutoff_recovery(round_idx, think_tok)
                        yield ("cutoff_recovery", {
                            "round": round_idx,
                            "think_tokens": think_tok,
                            "recovery_attempt": cutoff_recoveries,
                        })
                        continue
                    incomplete_cutoff = True
                    break
                consecutive_cutoffs = refused_in_a_row = 0
                may_go_on = (self.max_rounds is None or round_idx < self.max_rounds) and not expired()
                if may_go_on and think_tok and not there and not reply.strip() and empties < MOST_REFUSALS:  # without a thought either it is the server that is silent. Seen on December 30, 2026: 20,000 tokens of thoughts, and the run was over
                    empties += 1
                    yield ("tool_parse_error", {"round": round_idx, "errors": [written_calls.EMPTY], "will_retry": True})
                    self._note(f"[HARNESS CHECKPOINT] There is no answer yet: {written_calls.EMPTY}. Make the next tool call, or answer with what you have. {self._how_to_call()}")
                    continue
                # the same request brought a call as text again: then in any form, since otherwise the run ends with `{"name": "run_command", ...}` as its answer
                again = "asked_anew" in self.so_far and not tool_events and written_calls.wrote_a_call(reply, tool_names, user_prompt)
                not_so = take_back.TOOL in tool_names and not tool_events and written_calls.says_it_takes_back(reply, user_prompt)
                if may_go_on and tool_names and not asked_to_do_it and (not_so or again or
                        ends_with_a_call and reply.rstrip().endswith("\n</function>") and not there or written_calls.no_answer_yet(reply, tool_names.__contains__, user_prompt)):
                    asked_to_do_it = True  # once in a run
                    why = written_calls.NOT_TAKEN_BACK if not_so else written_calls.NOT_DONE
                    yield ("tool_parse_error", {"round": round_idx, "errors": [why], "will_retry": True})
                    self._note(self._meant_or_not(why))
                    may_stand, final_text = reply, ""
                    answered.append(reply)  # it stays, however the run ends
                    continue
                if there:
                    final_text = reply = more
                may_stand = ""
                if may_go_on and not asked_for_stash and not box.stashes.wanted and box.can_run_more() and box.stashes.left():
                    asked_for_stash = True
                    self._note(box.stashes.ask())
                    answered.append(reply)
                    there, asked_at = reply or there, len(tool_events)
                    said.clear()
                    final_text = ""
                    continue
                if reads_mail and (self.max_rounds is None or round_idx < self.max_rounds) and not expired():
                    to_do = self.mailbox.take_or_close(close=not self.second_try)
                    if to_do:
                        answered.append(reply)
                        said.clear()
                        final_text = ""
                        continue
                completed_reply = bool(there or reply.strip())
                break
            consecutive_cutoffs = refused_in_a_row = empties = 0

            if parse_errors:
                self.policy.record_parse_errors(parse_errors)
                yield ("tool_parse_error", {"round": round_idx, "errors": parse_errors})
            words = more if there else _without_calls(reply, reader)
            if may_stand:  # it was no answer: a call has followed
                answered.remove(may_stand)
                said.append(may_stand)
                may_stand = there = ""
            if words:
                said.append(words)

            t_t0 = time.perf_counter()
            defer_ctx = (
                self.kernel.defer_kv_sync()
                if (self.mode == "kv_os" and hasattr(self.kernel, "defer_kv_sync"))
                else None
            )
            if defer_ctx is not None:
                defer_ctx.__enter__()
            round_had_code_edit = False
            round_had_cmd = False
            round_had_read = False
            came: list[tuple[str, Any, str]] = []  # each call of the round with its whole result
            round_changed = False
            try:
                left_out = self.toolbox.edits_not_to_make(calls)  # an answer that has its edits twice
                for idx_c, call in enumerate(calls):
                    if self._aborted or expired():
                        break
                    if call["name"] in OWN_WRITES:
                        round_had_code_edit = True
                    elif call["name"] == "run_command":
                        round_had_cmd = True
                    elif call["name"] in ("read_file", "list_files", "grep_code", "mem_search"):
                        round_had_read = True
                    tc_rel_start = _rel_ms()
                    live_tc_sid = f"live_tc_r{round_idx}_{len(tool_events)}_{int(time.time() * 1000) % 100000}"
                    _emit_tl("timeline_span_start", {
                        "thread_id": getattr(self.kernel, "active_thread_id", None),
                        "span_id": live_tc_sid,
                        "agent_id": "main",
                        "lane_kind": "agent",
                        "track": "tools",
                        "label": f"{call['name']} (running…)",
                        "rel_start_ms": tc_rel_start,
                    })
                    yield ("tool_call", {"round": round_idx, "tool": call["name"], "arguments": call["arguments"]})
                    if self._aborted or expired():
                        break
                    self._stream_chunks.clear()
                    tc_t0 = time.perf_counter()
                    if isinstance(self.policy, KVOSPolicy):
                        self.toolbox.command_chars = self.policy._output_chars(COMMAND_MAX_CHARS)
                    out = left_out.get(idx_c) or self.toolbox.execute(call["name"], call["arguments"])
                    tc_ms = round((time.perf_counter() - tc_t0) * 1000.0, 2)
                    tc_rel_end = _rel_ms()
                    for strm, ln in self._stream_chunks[:40]:
                        yield ("tool_stream", {"round": round_idx, "tool": call["name"], "stream": strm, "chunk": ln[:400]})
                    came.append((call["name"], call["arguments"], f"{out.get('raw_text') or out.get('error') or out.get('summary') or ''}{out.get('output_hash') or ''}"))
                    round_changed |= bool(out.get("mutated_paths"))
                    cid = call_ids[idx_c] if idx_c < len(call_ids) else None
                    sources = self.toolbox.last_sources if idx_c not in left_out else self.toolbox.sources_of(call["name"], call["arguments"], out, (), kept_texts.known(self.kernel))
                    if cid is not None and isinstance(self.policy, KVOSPolicy):
                        self.policy.record_tool_outcome(call, out, tool_call_id=cid, sources=sources)
                    else:
                        self.policy.record_tool_outcome(call, out, sources=sources)
                    if self.shadow is not None:
                        self.shadow.record_tool_outcome(call, out)
                    if call["name"] in OWN_WRITES and out.get("ok"):
                        only_commands.edited()
                        if seen is not None:
                            seen.changed(str(out.get("path") or call["arguments"].get("path") or ""))
                    elif call["name"] == "run_command":
                        round_had_code_edit |= only_commands.ran(str(out.get("command") or ""), out, in_stash=bool(box.stashes.left()))
                    rec_span_id = (out.get("span") or {}).get("span_id") if isinstance(out.get("span"), Mapping) else None
                    tool_events.append({
                        "round": round_idx,
                        "tool": call["name"],
                        "arguments": call["arguments"],
                        "ok": bool(out.get("ok")),
                        "duration_ms": float(out.get("duration_ms") or tc_ms),
                        "rel_start_ms": tc_rel_start,
                        "rel_end_ms": tc_rel_end,
                        "recorded_span_id": rec_span_id,
                        "classification": out.get("classification"),
                        "path": out.get("path"),
                        "summary": out.get("summary") or out.get("error") or "",
                        "raw_text": str(out.get("raw_text") or out.get("error") or "")[:4000],
                        "mutated_paths": list(out.get("mutated_paths") or []),
                        "approval_required": bool(out.get("approval_required")),
                        "denied": bool(out.get("denied")),
                        **({"tests_passed": out["tests_passed"]} if out.get("tests_passed") is not None else {}),
                    })
                    _emit_tl("timeline_span_end", {
                        "thread_id": getattr(self.kernel, "active_thread_id", None),
                        "span_id": live_tc_sid,
                        "status": "ok" if out.get("ok") else "error",
                        "duration_ms": float(out.get("duration_ms") or tc_ms),
                    })
                    yield ("tool_result", {
                        "round": round_idx,
                        "tool": call["name"],
                        "ok": bool(out.get("ok")),
                        "duration_ms": float(out.get("duration_ms") or tc_ms),
                        "summary": out.get("summary") or out.get("error") or "",
                        "mutated_paths": list(out.get("mutated_paths") or []),
                        "approval_required": bool(out.get("approval_required")),
                    })
            finally:
                if defer_ctx is not None:
                    defer_ctx.__exit__(None, None, None)
            took_s = time.perf_counter() - t_t0
            total_tool_s += took_s

            told = 0 if self.trial_id or self._aborted or expired() else circles.after_round(came, round_changed, time.time())
            if told:
                if told == 1:
                    self._note(round_notes.IN_CIRCLES)
                pause = circles.pause(told, took_s)
                yield ("context_relief", {"round": round_idx, "mode": self.mode, "action": "in_circles", "first": told == 1, "honest_label": round_notes.in_circles(calls, circles.since, pause)})
                came_since = True
                if time.time() - circles.since >= round_notes.GOES_ON_S:
                    failure_reason = last_step.SAME
                    line = "(Stopped: for three days the same calls gave the same results. What was done so far stays. Say \"go on\" and it goes on from here.)"
                    final_text = _on_the_way(said, line)
                    yield ("token", {"delta": f"\n\n{line}", "round": round_idx})
                    break
                self._rest(pause, box.turn_deadline)
            elif came_since:
                yield ("context_relief", {"round": round_idx, "mode": self.mode, "action": "in_circles", "honest_label": ""})  # the line goes away
                came_since = False

            # Lightweight macro-loop & round-budget steering nudges (skip during matched trials for A/B symmetry!)
            if self.mode == "kv_os" and isinstance(self.policy, KVOSPolicy) and not self.trial_id:
                note = only_commands.after_round(round_had_cmd, round_had_code_edit)
                if round_had_read and not round_had_code_edit and not round_had_cmd:
                    consecutive_read_only_rounds += 1
                else:
                    consecutive_read_only_rounds = 0
                if consecutive_read_only_rounds >= 5:
                    consecutive_read_only_rounds = 0
                    self.policy.session_tail.append({
                        "role": "user",
                        "content": (
                            "[HARNESS CHECKPOINT] 5 rounds in a row only read files. If the request asks for changes and you know enough, make them now. "
                            "If it asks a question, change nothing: answer it, or read on if something is still missing."
                        ),
                    })
                if note:
                    self.policy.session_tail.append({"role": "user", "content": note})
                time_warning = self.timeout_s is not None and time.perf_counter() >= t_wall0 + 0.82 * self.timeout_s + box.waited_s
                if not wrapup_nudge_sent and (time_warning or round_idx == wrapup_round):
                    wrapup_nudge_sent = True
                    rem = (f"{max(0, math.ceil(box.turn_deadline - time.perf_counter()))} seconds"
                           if time_warning or self.max_rounds is None else f"{self.max_rounds - round_idx} rounds")
                    no_more_commands = (box.time_for_commands() or 0) <= 0 and time_warning
                    self.policy.session_tail.append({
                        "role": "user",
                        "content": (
                            f"[HARNESS CHECKPOINT] {rem} remaining in this turn. "
                            + ("Give your answer now: what is done, what is not tested, what is still open. No command starts any more." if no_more_commands else
                               "Prioritize finishing end-to-end wiring/visual fixes, run one final verification pass, and provide a concise summary.")
                        ),
                    })

        # The new texts are on the deck when the run ends. The model server gets them after the answer (`store_when_quiet`).
        flush_errors: list[dict[str, str]] = []
        if self.mode == "kv_os" and isinstance(self.policy, KVOSPolicy) and self.policy._freeze_h_bus_mid_turn:
            flush_end = self.policy.flush_dirty_bricks(sync=False)
            if getattr(self.kernel.adapter, "supports_kv_bricks", False):
                self.kernel.store_when_quiet()
            flush_errors = list(flush_end.get("failed_files") or [])
            if (
                flush_end.get("flushed_files")
                or flush_errors
                or (flush_end.get("pack_res") or {}).get("action") == "pack_crates"
            ):
                yield ("context_relief", {"round": rounds_executed, "mode": self.mode, **flush_end})

        wall_s = round(time.perf_counter() - t_wall0, 3)
        mean_gen = round(sum(round_gen_tokens) / max(1, len(round_gen_tokens)), 1)
        max_gen = max(round_gen_tokens) if round_gen_tokens else 0
        capped = (self.max_rounds is not None and rounds_executed >= self.max_rounds
                  and not completed_reply and not timed_out and not self._aborted and not incomplete_cutoff
                  and not failure_reason)
        if timed_out:
            yield ("timeout", {"round": rounds_executed, "timeout_s": self.timeout_s})
        total_cached_tokens = aggregate_cached_tokens(round_timings)
        last_rr = round_timings[-1] if round_timings else {}
        total_ms = round(wall_s * 1000.0, 2)
        agg_tok_per_s = (
            float(last_rr.get("tok_per_s") or 0.0)
            if len(round_timings) == 1 and last_rr.get("tok_per_s")
            else round(sum(round_gen_tokens) / max(1e-4, total_model_s), 1)
        )
        all_bricks_mounted = list(dict.fromkeys(
            bid for rr in round_timings for bid in (rr.get("bricks_mounted") or ())
        ))
        final_tombstones_applied = int(last_rr.get("tombstones_applied") or 0)
        cfg_receipt = None
        if callable(getattr(self.kernel, "get_effective_config", None)):
            try:
                cfg_receipt = self.kernel.get_effective_config(
                    request_overrides={
                        "max_tokens": self.max_tokens,
                        "context_mode": self.mode,
                        "dpo_scale": self.dpo_scale,
                        "loop_detector_profile": self.loop_detector_profile,
                        "loop_breaker_mode": self.loop_breaker_mode,
                    },
                    prompt_tokens_est=int(last_rr.get("prompt_tokens") or 0),
                )
            except Exception:
                cfg_receipt = None
        if isinstance(self.policy, KVOSPolicy):
            self.policy.tell_not_loaded(tool_events, self.kernel.agent_runs.put_back(getattr(self.toolbox, "run", None)))
        receipt = {
            "ok": completed_reply and not timed_out and not self._aborted and not incomplete_cutoff,
            "timed_out": timed_out,
            "timeout_s": self.timeout_s,
            "max_rounds": self.max_rounds,
            "aborted": self._aborted,
            "incomplete_cutoff": incomplete_cutoff,
            "failure_reason": failure_reason,
            "unreadable_tool_calls": unreadable_tool_calls,
            "unreadable_reply": unreadable_reply,
            "cutoff_recoveries": cutoff_recoveries,
            "context_mode": self.mode,
            "rounds": rounds_executed,
            "round_timings": round_timings,
            "round_receipts": list(round_timings),
            "config_receipt": cfg_receipt,
            "prompt_tokens": int(last_rr.get("prompt_tokens") or self.policy.cumulative_prompt_tokens),
            "cached_tokens": total_cached_tokens,
            "completion_tokens": sum(round_gen_tokens),
            "ttft_ms": round(total_ttft_ms, 2),
            "total_ms": total_ms,
            "tok_per_s": agg_tok_per_s,
            "decode_tps": agg_tok_per_s,
            "bricks_mounted": all_bricks_mounted,
            "tombstones_applied": final_tombstones_applied,
            "max_rounds_reached": capped,
            "n_ctx": self.n_ctx,
            "compact_high_water": getattr(self.policy, "compact_high_water", None),
            "compact_scope": getattr(self.policy, "compact_scope", None),
            "max_tokens_floor": self.max_tokens,
            "mean_gen": mean_gen,
            "max_gen": max_gen,
            "total_gen": sum(round_gen_tokens),
            "think_tokens": sum(round_think_tokens),
            "cutoffs": cutoffs,
            "peak_p_loop": round(peak_p_loop, 4),
            "p_loop": round(peak_p_loop, 4) if p_loop_series else None,
            "h_top20": h_top20_series[-1] if h_top20_series else None,
            "p_loop_series": p_loop_series[-64:],
            "h_top20_series": h_top20_series[-64:],
            "loop_triggers": loop_triggers,
            "dpo_scale": self.dpo_scale,
            "loop_detector_profile": self.loop_detector_profile,
            "loop_breaker_mode": self.loop_breaker_mode,
            "min_headroom_tokens": min_headroom,
            "wall_s": wall_s,
            "model_s": round(total_model_s, 3),
            "tool_s": round(total_tool_s, 3),
            "total_ttft_ms": round(total_ttft_ms, 2),
            "ttft_list_ms": ttft_list_ms,
            "cumulative_prompt_tokens": int(self.policy.cumulative_prompt_tokens),
            "uncached_prompt_tokens": (
                int(self.policy.uncached_delta_tokens)
                if isinstance(self.policy, LegacyLinearPolicy)
                else int(self.policy.extract_tokens_total)
            ),
            "compactions": int(getattr(self.policy, "compactions", 0)),
            "offloads": int(getattr(self.policy, "offloads", 0)),
            "crates_packed": int(getattr(self.policy, "crates_packed", 0)),
            "checkpoint_flushes": int(getattr(self.policy, "checkpoint_flushes", 0)),
            "flush_errors": flush_errors,
            "retained_dirty_files": (
                sorted(self.policy._dirty_files) if isinstance(self.policy, KVOSPolicy) else []
            ),
            "stale_edits": int(self.toolbox.stale_edit_count),
            "bash_refreshed_files": list(self.toolbox.bash_refreshed_files),
            "unverified_edits": sorted(self.toolbox.mutated_paths_since_last_test),
            "shadow_ledger": self.shadow.snapshot() if self.shadow is not None else None,
            "tool_events": tool_events,
            "thinking_text": "".join(thinking_parts), thoughts.NOTE: self.so_far[thoughts.NOTE],
            **({"thinking_back": thinking_back} if thinking_back.get("tokens") else {}),
            "final_text": "" if timed_out else final_text,
            "messages": messages_read,
            **({"repeated": repeated} if repeated else {}),
            **({"asked_anew": self.so_far["asked_anew"][:4000]} if "asked_anew" in self.so_far else {}),  # what the model wrote and nobody was shown
            **getattr(self.policy, "asked_file", {}),
        }
        if self._aborted:  # what was written so far stays, but no half tool call
            receipt["final_text"] = _on_the_way(said, final_text, self.so_far.get("reader"))
        if answered:
            receipt["final_text"] = "\n\n".join(filter(str.strip, [*answered, receipt["final_text"]]))
        if in_stash := box.stashes.left():
            line = box.stashes.for_the_person()
            receipt["final_text"], receipt["in_stash"] = f"{receipt['final_text']}\n\n{line}".lstrip(), in_stash
            yield ("token", {"delta": f"\n\n{line}", "round": rounds_executed})
        if box.thrown_away.left():
            line = box.thrown_away.for_the_person()
            receipt["final_text"] = f"{receipt['final_text']}\n\n{line}".lstrip()
            yield ("token", {"delta": f"\n\n{line}", "round": rounds_executed})
        yield ("done", receipt)

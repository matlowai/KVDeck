"""Clean-Room 3-Stage Batched Sidecar Orchestrator for KVDeck Live Studio.

Apache-2.0 clean-room implementation (pure Python stdlib, zero GPU/torch imports).

Architecture:
  - Supports 3 orthogonal sidecar stages:
      1. `pre_turn`  — state/context injection before the primary assistant reply
      2. `parallel`  — concurrent scene/entity/goal trackers alongside generation
      3. `post_turn` — memory extraction, continuity audit, and tone/slop audit
  - Enforces bounded conversation lookback (default `5` turns, clamped `[1, 32]`)
    so sidecar prompts remain compact and never drift into unbounded context growth.
  - Groups all active tasks sharing `(stage, sidecar_url, model)` into a SINGLE
    OpenAI-compatible structured JSON-schema request (`response_format.type = "json_schema"`,
    `reasoning_effort = "low"`, `max_tokens = 262144` default with hard floor `>= 65536`,
    and ZERO `thinking_token_budget`), as servers with a grammar (`xgrammar`) take it.
  - Automatic per-task fallback: if a batched request fails transport, returns invalid JSON,
    or omits/corrupts any task payload, each failed task is retried individually with its
    isolated JSON schema.
  - Strict loopback / private-LAN URL validation (fail-closed on public internet URLs).
  - Optional durable local audit capture of raw responses & token IDs before JSON extraction.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Mapping, Optional, Sequence
import urllib.error
import urllib.parse
import urllib.request
import uuid

from kvlink.studio.part_ids import mark_of

# ---------------------------------------------------------------------------
# Standing Output-Allowance & Policy Constants
# ---------------------------------------------------------------------------

DEFAULT_SIDECAR_URL: str = ""  # nobody is asked until a person has named a server (`named_sidecar`)
DEFAULT_SIDECAR_MODEL: str = "default"  # the first one that the server lists
NO_SIDECAR: str = (
    "No second model server is named, so nothing was sent. Name one in ~/.config/kvdeck/servers.json, "
    '{"sidecar": {"address": "http://127.0.0.1:8001"}}, or in KVDECK_SIDECAR_URL, and start Studio again.'
)
DEFAULT_SIDECAR_MAX_TOKENS: int = 262_144
HARD_FLOOR_SIDECAR_MAX_TOKENS: int = 65_536
CONTEXT_FIT_SAFETY_MARGIN: int = 1024
DEFAULT_MODELS_PROBE_TIMEOUT_S: float = 3.0
DEFAULT_LOOKBACK_TURNS: int = 5
MIN_LOOKBACK_TURNS: int = 1
MAX_LOOKBACK_TURNS: int = 32
DEFAULT_REASONING_EFFORT: str = "low"
VALID_REASONING_EFFORTS: tuple[str, ...] = ("none", "low", "medium", "high")
VALID_SIDECAR_STAGES: tuple[str, ...] = ("pre_turn", "parallel", "post_turn")

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_SINGLE_LABEL_HOST_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")
_CONTEXT_LIMIT_ERR_RE = re.compile(
    r"(?:maximum context length is|supports at most)\s+(\d+)\s+(?:tokens|completion tokens)",
    re.IGNORECASE,
)
_INPUT_TOKENS_ERR_RE = re.compile(r"(\d+)\s+tokens\s+from\s+the\s+input", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Fail-Closed Security & Standing-Rule Validators
# ---------------------------------------------------------------------------


def is_allowed_sidecar_url(url: str) -> bool:
    """Allow strictly loopback, RFC-1918/private-LAN IPs, `.local`, or single-label LAN hostnames."""
    raw = str(url or "").strip()
    if not raw:
        return False
    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    host = parsed.hostname.lower()
    if host in ("localhost", "127.0.0.1", "::1") or host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return bool(ip.is_loopback or ip.is_private)
    except ValueError:
        return "." not in host and bool(_SINGLE_LABEL_HOST_RE.fullmatch(host))


def normalize_sidecar_url(url: str) -> str:
    """Validate and normalize an OpenAI-compatible sidecar chat-completions endpoint URL."""
    raw = str(url or "").strip()
    if not is_allowed_sidecar_url(raw):
        raise ValueError(
            f"Sidecar URL must target loopback or private LAN (http/https), got {url!r}"
        )
    parsed = urllib.parse.urlsplit(raw)
    path = parsed.path.rstrip("/")
    if not path:
        path = "/v1/chat/completions"
    elif path == "/v1":
        path = "/v1/chat/completions"
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, path, parsed.query, ""))


def named_sidecar() -> dict[str, str]:
    """The second model server that the person has named, for `SidecarOrchestrator`: KVDECK_SIDECAR_URL, or else the settings file."""
    from kvlink.studio.servers import named

    said = named()["sidecar"]
    address = os.environ.get("KVDECK_SIDECAR_URL", "").strip()
    if address.lower() in ("none", "off", "disabled"):
        return {}
    if address and address.lower() != "auto":
        said = {"address": address}
    try:
        return {"default_sidecar_url": normalize_sidecar_url(said["address"]), "default_model": said.get("model") or DEFAULT_SIDECAR_MODEL} if said else {}
    except ValueError as exc:
        print(f"[kvlink-studio] {exc}", flush=True)
        return {}


def derive_models_url(sidecar_url: str) -> str:
    """Derive the OpenAI-compatible `GET /v1/models` URL from a validated sidecar endpoint URL."""
    norm = normalize_sidecar_url(sidecar_url)
    parsed = urllib.parse.urlsplit(norm)
    path = parsed.path.rstrip("/")
    for suffix in ("/chat/completions", "/completions", "/responses", "/models"):
        if path.endswith(suffix):
            path = path[: -len(suffix)]
            break
    if not path:
        models_path = "/v1/models"
    elif path.endswith("/v1"):
        models_path = path + "/models"
    else:
        models_path = path + "/models"
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, models_path, "", ""))


def estimate_prompt_tokens(payload: Mapping[str, Any]) -> int:
    """Conservative pure-stdlib prompt token estimate covering messages + JSON schema."""
    chars = 0
    msgs = payload.get("messages")
    if isinstance(msgs, Sequence) and not isinstance(msgs, (str, bytes, bytearray)):
        for m in msgs:
            if isinstance(m, Mapping):
                chars += len(str(m.get("role") or ""))
                chars += len(str(m.get("content") or ""))
                chars += 16
    rf = payload.get("response_format")
    if isinstance(rf, Mapping):
        chars += len(json.dumps(rf, ensure_ascii=False))
    # Conservative ~3.0 chars/token + 128 tokens chat-template & grammar framing headroom
    return int((chars + 2) // 3) + 128


def compute_context_fit_max_tokens(
    requested_max_tokens: int = DEFAULT_SIDECAR_MAX_TOKENS,
    *,
    max_model_len: Optional[int] = None,
    prompt_tokens_est: int = 0,
    safety_margin: int = CONTEXT_FIT_SAFETY_MARGIN,
) -> int:
    """Compute context-fit `max_tokens = min(req, max_model_len - prompt_est - 1024)`.

    Standing-rule invariants:
      - Defaults to `262,144` when `max_model_len` is unknown or `>= 262,144 + prompt_est + 1024`.
      - Automatically fits `128k` (`131,072`) servers without HTTP 400
        while strictly enforcing the `>= 65,536` floor whenever context permits.
      - NEVER emits `thinking_token_budget` or artificial low caps (e.g. `<= 4096`); fails closed
        if the server context window cannot fit `prompt_est + 65,536 + safety_margin`.
    """
    req = validate_sidecar_max_tokens(requested_max_tokens)
    if max_model_len is None or int(max_model_len) <= 0:
        return req
    ctx_len = int(max_model_len)
    est = max(0, int(prompt_tokens_est))
    margin = max(0, int(safety_margin))
    available = ctx_len - est - margin
    if available >= req:
        return req
    if available >= HARD_FLOOR_SIDECAR_MAX_TOKENS:
        return available
    raise ValueError(
        f"Backend max_model_len ({ctx_len}) minus prompt_est ({est}) and safety_margin ({margin}) "
        f"= {available} cannot satisfy hard standing output floor >= {HARD_FLOOR_SIDECAR_MAX_TOKENS}"
    )


def validate_sidecar_max_tokens(value: Any) -> int:
    """Enforce standing reasoning output ceiling (`>= 65,536`, default `262,144`)."""
    val = int(DEFAULT_SIDECAR_MAX_TOKENS if value is None else value)
    if val < HARD_FLOOR_SIDECAR_MAX_TOKENS:
        raise ValueError(
            f"sidecar max_tokens ({val}) violates hard standing floor >= {HARD_FLOOR_SIDECAR_MAX_TOKENS} "
            f"(default {DEFAULT_SIDECAR_MAX_TOKENS})"
        )
    return val


def clamp_lookback_turns(value: Any, *, default: int = DEFAULT_LOOKBACK_TURNS) -> int:
    """Clamp bounded turn lookback into `[1, 32]` (default `5`)."""
    raw = default if value is None else int(value)
    return max(MIN_LOOKBACK_TURNS, min(MAX_LOOKBACK_TURNS, raw))


def validate_stage(stage: str) -> str:
    st = str(stage or "").strip().lower()
    if st not in VALID_SIDECAR_STAGES:
        raise ValueError(
            f"Invalid sidecar stage {stage!r}; expected one of {list(VALID_SIDECAR_STAGES)}"
        )
    return st


def validate_reasoning_effort(effort: Any) -> str:
    eff = str(DEFAULT_REASONING_EFFORT if effort is None else effort).strip().lower()
    if eff not in VALID_REASONING_EFFORTS:
        raise ValueError(
            f"Invalid reasoning_effort {effort!r}; expected one of {list(VALID_REASONING_EFFORTS)}"
        )
    return eff


# ---------------------------------------------------------------------------
# Task Spec & Built-In Clean-Room Sidecar Tasks
# ---------------------------------------------------------------------------


@dataclass
class SidecarTaskSpec:
    """Declarative specification for one sidecar analysis/extraction task."""

    task_id: str
    name: str
    stage: str
    instructions: str
    output_schema: dict[str, Any]
    sidecar_url: str = DEFAULT_SIDECAR_URL
    model: str = DEFAULT_SIDECAR_MODEL
    enabled: bool = True
    lookback_turns: int = DEFAULT_LOOKBACK_TURNS
    reasoning_effort: str = DEFAULT_REASONING_EFFORT
    max_tokens: int = DEFAULT_SIDECAR_MAX_TOKENS

    def __post_init__(self) -> None:
        tid = str(self.task_id or "").strip()
        if not tid or not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", tid):
            raise ValueError(f"Invalid sidecar task_id: {self.task_id!r}")
        self.task_id = tid
        self.name = str(self.name or tid).strip()
        self.stage = validate_stage(self.stage)
        self.instructions = str(self.instructions or "").strip()
        if not self.instructions:
            raise ValueError(f"Sidecar task {tid!r} requires non-empty instructions")
        if not isinstance(self.output_schema, dict) or self.output_schema.get("type") != "object":
            raise ValueError(
                f"Sidecar task {tid!r} output_schema must be a JSON Schema object with type='object'"
            )
        self.sidecar_url = normalize_sidecar_url(self.sidecar_url) if self.sidecar_url else ""
        self.model = str(self.model or DEFAULT_SIDECAR_MODEL).strip()
        if not self.model:
            raise ValueError(f"Sidecar task {tid!r} requires non-empty model")
        self.enabled = bool(self.enabled)
        self.lookback_turns = clamp_lookback_turns(self.lookback_turns)
        self.reasoning_effort = validate_reasoning_effort(self.reasoning_effort)
        self.max_tokens = validate_sidecar_max_tokens(self.max_tokens)

    def batch_key(self) -> tuple[str, str, str]:
        """Grouping key `(stage, sidecar_url, model)` for single-request JSON batching."""
        return (self.stage, self.sidecar_url, self.model)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "name": self.name,
            "stage": self.stage,
            "sidecar_url": self.sidecar_url,
            "model": self.model,
            "enabled": self.enabled,
            "lookback_turns": self.lookback_turns,
            "reasoning_effort": self.reasoning_effort,
            "max_tokens": self.max_tokens,
            "instructions": self.instructions,
            "output_schema": dict(self.output_schema),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "SidecarTaskSpec":
        if not isinstance(raw, Mapping):
            raise ValueError("Sidecar task specification must be a JSON object")
        if "thinking_token_budget" in raw and raw.get("thinking_token_budget") is not None:
            raise ValueError("thinking_token_budget is prohibited; use max_tokens >= 65536 only")
        schema = raw.get("output_schema")
        if not isinstance(schema, Mapping):
            schema = {
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "required": ["summary"],
                "additionalProperties": False,
            }
        return cls(
            task_id=str(raw.get("task_id") or ""),
            name=str(raw.get("name") or raw.get("task_id") or ""),
            stage=str(raw.get("stage") or "post_turn"),
            instructions=str(raw.get("instructions") or ""),
            output_schema=dict(schema),
            sidecar_url=str(raw.get("sidecar_url") or DEFAULT_SIDECAR_URL),
            model=str(raw.get("model") or DEFAULT_SIDECAR_MODEL),
            enabled=bool(raw.get("enabled", True)),
            lookback_turns=clamp_lookback_turns(raw.get("lookback_turns", DEFAULT_LOOKBACK_TURNS)),
            reasoning_effort=validate_reasoning_effort(raw.get("reasoning_effort", DEFAULT_REASONING_EFFORT)),
            max_tokens=validate_sidecar_max_tokens(raw.get("max_tokens", DEFAULT_SIDECAR_MAX_TOKENS)),
        )


def build_default_sidecar_tasks(
    *,
    sidecar_url: str = DEFAULT_SIDECAR_URL,
    model: str = DEFAULT_SIDECAR_MODEL,
    lookback_turns: int = DEFAULT_LOOKBACK_TURNS,
    max_tokens: int = DEFAULT_SIDECAR_MAX_TOKENS,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
) -> list[SidecarTaskSpec]:
    """Return clean-room default tasks covering `pre_turn`, `parallel`, and `post_turn`."""
    norm_url = normalize_sidecar_url(sidecar_url) if sidecar_url else ""
    lb = clamp_lookback_turns(lookback_turns)
    mt = validate_sidecar_max_tokens(max_tokens)
    eff = validate_reasoning_effort(reasoning_effort)
    return [
        SidecarTaskSpec(
            task_id="state_context_injector",
            name="Pre-Turn State & Context Injector",
            stage="pre_turn",
            sidecar_url=norm_url,
            model=model,
            lookback_turns=lb,
            max_tokens=mt,
            reasoning_effort=eff,
            instructions=(
                "Summarize active scene state, open constraints, and audience visibility cues "
                "from the recent turn window so the assistant stays consistent without mutating "
                "immutable prefix memory."
            ),
            output_schema={
                "type": "object",
                "properties": {
                    "context_brief": {"type": "string"},
                    "active_constraints": {"type": "array", "items": {"type": "string"}},
                    "epistemic_notes": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["context_brief", "active_constraints", "epistemic_notes"],
                "additionalProperties": False,
            },
        ),
        SidecarTaskSpec(
            task_id="scene_tracker",
            name="Parallel Scene & Entity Tracker",
            stage="parallel",
            sidecar_url=norm_url,
            model=model,
            lookback_turns=lb,
            max_tokens=mt,
            reasoning_effort=eff,
            instructions=(
                "Track the current location, present characters, and active short-term goals "
                "across the bounded lookback window."
            ),
            output_schema={
                "type": "object",
                "properties": {
                    "location": {"type": "string"},
                    "present_entities": {"type": "array", "items": {"type": "string"}},
                    "active_goals": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["location", "present_entities", "active_goals"],
                "additionalProperties": False,
            },
        ),
        SidecarTaskSpec(
            task_id="memory_extractor",
            name="Post-Turn Episodic Memory Extractor",
            stage="post_turn",
            sidecar_url=norm_url,
            model=model,
            lookback_turns=lb,
            max_tokens=mt,
            reasoning_effort=eff,
            instructions=(
                "Extract durable key-value facts and verbatim temporal/file anchors introduced "
                "in the latest turn for episodic storage."
            ),
            output_schema={
                "type": "object",
                "properties": {
                    "facts": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "key": {"type": "string"},
                                "value": {"type": "string"},
                            },
                            "required": ["key", "value"],
                            "additionalProperties": False,
                        },
                    },
                    "salient_summary": {"type": "string"},
                },
                "required": ["facts", "salient_summary"],
                "additionalProperties": False,
            },
        ),
        SidecarTaskSpec(
            task_id="continuity_check",
            name="Post-Turn Continuity Checker",
            stage="post_turn",
            sidecar_url=norm_url,
            model=model,
            lookback_turns=lb,
            max_tokens=mt,
            reasoning_effort=eff,
            instructions=(
                "Audit the latest assistant turn for contradictions against prior facts, "
                "state snapshots, or audience knowledge boundaries."
            ),
            output_schema={
                "type": "object",
                "properties": {
                    "consistent": {"type": "boolean"},
                    "issues": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["consistent", "issues"],
                "additionalProperties": False,
            },
        ),
        SidecarTaskSpec(
            task_id="tone_slop_audit",
            name="Post-Turn Tone & Repetition Audit",
            stage="post_turn",
            sidecar_url=norm_url,
            model=model,
            lookback_turns=lb,
            max_tokens=mt,
            reasoning_effort=eff,
            instructions=(
                "Score whether the latest reply matches the configured soul tone and flag "
                "cliche phrasing, filler repetition, or register drift."
            ),
            output_schema={
                "type": "object",
                "properties": {
                    "tone_aligned": {"type": "boolean"},
                    "repetition_flags": {"type": "array", "items": {"type": "string"}},
                    "coaching_note": {"type": "string"},
                },
                "required": ["tone_aligned", "repetition_flags", "coaching_note"],
                "additionalProperties": False,
            },
        ),
    ]


# ---------------------------------------------------------------------------
# Structured JSON-Schema Request Builder & Parser
# ---------------------------------------------------------------------------


def _slice_bounded_turns(
    turns: Sequence[Mapping[str, Any]],
    lookback_turns: int,
) -> list[dict[str, str]]:
    """Slice conversation history to the latest `lookback_turns` normalized `{role, content}` dicts."""
    lb = clamp_lookback_turns(lookback_turns)
    clean: list[dict[str, str]] = []
    for item in turns or ():
        if not isinstance(item, Mapping):
            continue
        role = str(item.get("role") or "user").strip().lower()
        if role not in ("system", "user", "assistant", "tool"):
            role = "user"
        content = str(item.get("content") or "").strip()
        if content:
            clean.append({"role": role, "content": content})
    return clean[-lb:]


def build_batched_json_schema_request(
    *,
    stage: str,
    tasks: Sequence[SidecarTaskSpec],
    turns: Sequence[Mapping[str, Any]],
    state_snapshot: Optional[Mapping[str, Any]] = None,
    soul_summary: Optional[Mapping[str, Any]] = None,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Build ONE OpenAI-compatible structured JSON-schema request for a batch of tasks."""
    if not tasks:
        raise ValueError("Cannot build sidecar request for an empty task batch")
    eff_stage = validate_stage(stage)
    eff_lookback = max(t.lookback_turns for t in tasks)
    eff_max_tokens = max(validate_sidecar_max_tokens(t.max_tokens) for t in tasks)
    eff_effort = validate_reasoning_effort(tasks[0].reasoning_effort)
    model = tasks[0].model

    bounded_turns = _slice_bounded_turns(turns, eff_lookback)

    schema_properties: dict[str, Any] = {}
    required_ids: list[str] = []
    task_briefs: list[dict[str, Any]] = []
    for t in tasks:
        schema_properties[t.task_id] = dict(t.output_schema)
        required_ids.append(t.task_id)
        task_briefs.append(
            {
                "task_id": t.task_id,
                "name": t.name,
                "instructions": t.instructions,
            }
        )

    combined_schema = {
        "type": "object",
        "properties": schema_properties,
        "required": required_ids,
        "additionalProperties": False,
    }

    system_prompt = (
        f"You are the KVDeck Studio {eff_stage} structured sidecar analyzer. "
        "Execute every requested task independently and return ONLY a single valid JSON object "
        "matching the provided JSON Schema, keyed by each task_id. Never invent measurements or facts."
    )
    user_payload: dict[str, Any] = {
        "stage": eff_stage,
        "lookback_turns": eff_lookback,
        "tasks": task_briefs,
        "recent_turns": bounded_turns,
    }
    if state_snapshot:
        user_payload["current_state_snapshot"] = dict(state_snapshot)
    if soul_summary:
        user_payload["soul_summary"] = dict(soul_summary)

    # Standing order: max_tokens >= 65536 (default 262144), ZERO thinking_token_budget.
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ],
        "max_tokens": eff_max_tokens,
        "temperature": float(temperature),
        "reasoning_effort": eff_effort,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": f"kvdeck_sidecar_{eff_stage}_batch",
                "strict": True,
                "schema": combined_schema,
            },
        },
    }
    return payload


def extract_json_object_from_content(content: str) -> dict[str, Any]:
    """Extract a JSON object from model text after removing optional `<think>...</think>` blocks."""
    raw = str(content or "").strip()
    if not raw:
        raise ValueError("Empty sidecar response content")
    # Strip thinking blocks ONLY for parsing; caller preserves original raw response durably first.
    cleaned = _THINK_BLOCK_RE.sub("", raw).strip()
    if not cleaned:
        raise ValueError("Sidecar response contained only a thinking block without JSON payload")

    # Fast path: direct JSON object
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Fenced ```json { ... } ``` block
    m = _FENCED_JSON_RE.search(cleaned)
    if m:
        parsed = json.loads(m.group(1))
        if isinstance(parsed, dict):
            return parsed

    # Outermost balanced `{ ... }` span
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(cleaned[start : end + 1])
        if isinstance(parsed, dict):
            return parsed

    raise ValueError("Sidecar response did not contain a parseable JSON object")


def _extract_choice_content_and_tokens(resp_obj: Mapping[str, Any]) -> tuple[str, list[int]]:
    choices = resp_obj.get("choices")
    if isinstance(choices, list) and choices:
        c0 = choices[0] if isinstance(choices[0], Mapping) else {}
        msg = c0.get("message") if isinstance(c0.get("message"), Mapping) else {}
        content = str(msg.get("content") or c0.get("text") or "")
        toks_raw = c0.get("token_ids") or msg.get("token_ids") or resp_obj.get("token_ids") or []
        token_ids = [int(t) for t in toks_raw if isinstance(t, int)] if isinstance(toks_raw, list) else []
        return content, token_ids
    if isinstance(resp_obj.get("content"), str):
        toks_raw = resp_obj.get("token_ids") or []
        token_ids = [int(t) for t in toks_raw if isinstance(t, int)] if isinstance(toks_raw, list) else []
        return str(resp_obj["content"]), token_ids
    return "", []


def _validate_task_output_against_schema(output: Any, schema: Mapping[str, Any]) -> tuple[bool, str]:
    if not isinstance(output, Mapping):
        return False, f"expected JSON object, got {type(output).__name__}"
    req = schema.get("required")
    if isinstance(req, list):
        missing = [k for k in req if k not in output]
        if missing:
            return False, f"missing required keys: {missing}"
    props = schema.get("properties")
    if isinstance(props, Mapping):
        for k, spec in props.items():
            if k not in output or not isinstance(spec, Mapping):
                continue
            expected_type = spec.get("type")
            val = output[k]
            if expected_type == "string" and not isinstance(val, str):
                return False, f"key {k!r} expected string, got {type(val).__name__}"
            if expected_type == "boolean" and not isinstance(val, bool):
                return False, f"key {k!r} expected boolean, got {type(val).__name__}"
            if expected_type == "array" and not isinstance(val, list):
                return False, f"key {k!r} expected array, got {type(val).__name__}"
            if expected_type == "object" and not isinstance(val, Mapping):
                return False, f"key {k!r} expected object, got {type(val).__name__}"
            if expected_type == "integer" and (not isinstance(val, int) or isinstance(val, bool)):
                return False, f"key {k!r} expected integer, got {type(val).__name__}"
            if expected_type == "number" and (not isinstance(val, (int, float)) or isinstance(val, bool)):
                return False, f"key {k!r} expected number, got {type(val).__name__}"
    return True, "ok"


# ---------------------------------------------------------------------------
# 3-Stage Batched Sidecar Orchestrator
# ---------------------------------------------------------------------------


class SidecarOrchestrator:
    """Thread-safe 3-stage batched JSON-schema sidecar orchestrator with per-task fallback."""

    def __init__(
        self,
        *,
        tasks: Optional[Sequence[SidecarTaskSpec]] = None,
        default_sidecar_url: str = DEFAULT_SIDECAR_URL,
        default_model: str = DEFAULT_SIDECAR_MODEL,
        default_lookback_turns: int = DEFAULT_LOOKBACK_TURNS,
        default_max_tokens: int = DEFAULT_SIDECAR_MAX_TOKENS,
        default_reasoning_effort: str = DEFAULT_REASONING_EFFORT,
        request_timeout_s: float = 30.0,
        transport_fn: Optional[Callable[[str, dict[str, Any]], dict[str, Any]]] = None,
        models_probe_fn: Optional[Callable[[str], Mapping[str, Any]]] = None,
        audit_dir: Optional[str | Path] = None,
    ) -> None:
        self._lock = threading.RLock()
        self.default_sidecar_url = normalize_sidecar_url(default_sidecar_url) if default_sidecar_url else ""
        self.default_model = str(default_model or DEFAULT_SIDECAR_MODEL).strip()
        self.default_lookback_turns = clamp_lookback_turns(default_lookback_turns)
        self.default_max_tokens = validate_sidecar_max_tokens(default_max_tokens)
        self.default_reasoning_effort = validate_reasoning_effort(default_reasoning_effort)
        self.request_timeout_s = max(1.0, float(request_timeout_s))
        self._transport_fn = transport_fn
        self._models_probe_fn = models_probe_fn
        self._model_limit_cache: dict[tuple[str, str], tuple[Optional[int], Optional[str]]] = {}
        self.audit_dir = Path(audit_dir) if audit_dir is not None else None
        self.enabled: bool = True

        init_tasks = (
            list(tasks)
            if tasks is not None
            else build_default_sidecar_tasks(
                sidecar_url=self.default_sidecar_url,
                model=self.default_model,
                lookback_turns=self.default_lookback_turns,
                max_tokens=self.default_max_tokens,
                reasoning_effort=self.default_reasoning_effort,
            )
        )
        self._tasks: dict[str, SidecarTaskSpec] = {t.task_id: t for t in init_tasks}
        self._run_history: list[dict[str, Any]] = []

    def get_config(self) -> dict[str, Any]:
        with self._lock:
            tasks_list = [t.to_dict() for t in self._tasks.values()]
            by_stage = {st: [] for st in VALID_SIDECAR_STAGES}
            for t in tasks_list:
                by_stage[t["stage"]].append(t["task_id"])
            return {
                "ok": True,
                "enabled": self.enabled,
                "default_sidecar_url": self.default_sidecar_url,
                "default_model": self.default_model,
                "default_lookback_turns": self.default_lookback_turns,
                "default_max_tokens": self.default_max_tokens,
                "hard_floor_max_tokens": HARD_FLOOR_SIDECAR_MAX_TOKENS,
                "default_reasoning_effort": self.default_reasoning_effort,
                "thinking_token_budget": None,
                "stages": list(VALID_SIDECAR_STAGES),
                "tasks_by_stage": by_stage,
                "tasks": tasks_list,
                "recent_runs": list(self._run_history[-10:]),
            }

    def update_config(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Validate & update orchestrator settings and/or task definitions (fail-closed)."""
        if not isinstance(payload, Mapping):
            raise ValueError("Sidecar config payload must be a JSON object")
        if "thinking_token_budget" in payload and payload.get("thinking_token_budget") is not None:
            raise ValueError("thinking_token_budget is prohibited; use max_tokens >= 65536 only")

        with self._lock:
            new_url = (
                payload["default_sidecar_url"] and normalize_sidecar_url(str(payload["default_sidecar_url"]))
                if payload.get("default_sidecar_url") is not None
                else self.default_sidecar_url
            )
            new_model = (
                str(payload["default_model"]).strip()
                if payload.get("default_model") is not None
                else self.default_model
            )
            if not new_model:
                raise ValueError("default_model must be non-empty")
            new_lookback = (
                clamp_lookback_turns(payload["default_lookback_turns"])
                if payload.get("default_lookback_turns") is not None
                else self.default_lookback_turns
            )
            new_max_tokens = (
                validate_sidecar_max_tokens(payload["default_max_tokens"])
                if payload.get("default_max_tokens") is not None
                else self.default_max_tokens
            )
            new_effort = (
                validate_reasoning_effort(payload["default_reasoning_effort"])
                if payload.get("default_reasoning_effort") is not None
                else self.default_reasoning_effort
            )

            # Validate full task list before mutating any state (atomic fail-closed)
            updated_tasks = dict(self._tasks)
            if "tasks" in payload and payload["tasks"] is not None:
                raw_tasks = payload["tasks"]
                if not isinstance(raw_tasks, list):
                    raise ValueError("'tasks' must be a list of sidecar task objects")
                replace_all = bool(payload.get("replace_tasks", False))
                if replace_all:
                    updated_tasks = {}
                for raw_t in raw_tasks:
                    if not isinstance(raw_t, Mapping):
                        raise ValueError("Each item in 'tasks' must be an object")
                    merged = dict(raw_t)
                    merged.setdefault("sidecar_url", new_url)
                    merged.setdefault("model", new_model)
                    merged.setdefault("lookback_turns", new_lookback)
                    merged.setdefault("max_tokens", new_max_tokens)
                    merged.setdefault("reasoning_effort", new_effort)
                    spec = SidecarTaskSpec.from_dict(merged)
                    updated_tasks[spec.task_id] = spec
            elif payload.get("propagate_defaults"):
                for tid, spec in list(updated_tasks.items()):
                    updated_tasks[tid] = SidecarTaskSpec(
                        task_id=spec.task_id,
                        name=spec.name,
                        stage=spec.stage,
                        instructions=spec.instructions,
                        output_schema=dict(spec.output_schema),
                        sidecar_url=new_url,
                        model=new_model,
                        enabled=spec.enabled,
                        lookback_turns=new_lookback,
                        reasoning_effort=new_effort,
                        max_tokens=new_max_tokens,
                    )

            if "enabled" in payload and payload["enabled"] is not None:
                self.enabled = bool(payload["enabled"])
            self.default_sidecar_url = new_url
            self.default_model = new_model
            self.default_lookback_turns = new_lookback
            self.default_max_tokens = new_max_tokens
            self.default_reasoning_effort = new_effort
            self._tasks = updated_tasks

        return self.get_config()

    def _save_audit_capture(
        self,
        *,
        run_id: str,
        stage: str,
        batch_label: str,
        url: str,
        request_payload: Mapping[str, Any],
        raw_response_body: str,
        parsed_response: Optional[Mapping[str, Any]],
        audit_dir_override: Optional[str | Path] = None,
    ) -> Optional[str]:
        target_dir = Path(audit_dir_override) if audit_dir_override is not None else self.audit_dir
        if target_dir is None:
            return None
        target_dir.mkdir(parents=True, exist_ok=True)
        _, token_ids = _extract_choice_content_and_tokens(parsed_response or {})
        raw_bytes = raw_response_body.encode("utf-8", errors="replace")
        record = {
            "run_id": run_id,
            "stage": stage,
            "batch_label": batch_label,
            "url": url,
            "captured_at_s": round(time.time(), 4),
            "request_max_tokens": request_payload.get("max_tokens"),
            "reasoning_effort": request_payload.get("reasoning_effort"),
            "thinking_token_budget": None,
            "raw_body_sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "token_ids": token_ids,
            "raw_body": raw_response_body,
            "request": dict(request_payload),
        }
        safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", batch_label)
        if safe_label != batch_label or len(safe_label) > 48:  # else the answer of another task of this run is written over
            safe_label = f"{safe_label[:48]}_{mark_of(batch_label)}"
        out_path = target_dir / f"{run_id}_{stage}_{safe_label}.json"
        out_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        return str(out_path)

    def clear_model_limit_cache(self) -> None:
        """Clear cached `/v1/models` `max_model_len` metadata."""
        with self._lock:
            self._model_limit_cache.clear()

    def _query_backend_model_limits(
        self,
        sidecar_url: str,
        model: str,
    ) -> tuple[Optional[int], Optional[str]]:
        """Query & cache `(max_model_len, resolved_model_id)` from `GET /v1/models` per endpoint."""
        models_url = derive_models_url(sidecar_url)
        cache_key = (models_url, str(model or "").strip())
        with self._lock:
            if cache_key in self._model_limit_cache:
                return self._model_limit_cache[cache_key]

        # Skip live network probing when running with an injected mock transport unless models_probe_fn is set
        if self._models_probe_fn is None and self._transport_fn is not None:
            return None, None

        raw_models: Optional[Mapping[str, Any]] = None
        try:
            if self._models_probe_fn is not None:
                res = self._models_probe_fn(models_url)
                if isinstance(res, Mapping):
                    raw_models = res
            else:
                req = urllib.request.Request(
                    models_url,
                    headers={"Accept": "application/json"},
                    method="GET",
                )
                with urllib.request.urlopen(req, timeout=DEFAULT_MODELS_PROBE_TIMEOUT_S) as resp:
                    parsed = json.loads(resp.read().decode("utf-8", errors="replace"))
                    if isinstance(parsed, Mapping):
                        raw_models = parsed
        except Exception:
            raw_models = None

        max_model_len: Optional[int] = None
        resolved_model_id: Optional[str] = None
        if raw_models is not None:
            data = raw_models.get("data")
            entries = [e for e in data if isinstance(e, Mapping)] if isinstance(data, list) else []
            chosen: Optional[Mapping[str, Any]] = None
            for e in entries:
                if str(e.get("id") or "").strip() == cache_key[1]:
                    chosen = e
                    break
            if chosen is None and entries:
                chosen = entries[0]
                if cache_key[1] == DEFAULT_SIDECAR_MODEL and str(chosen.get("id") or "").strip():
                    resolved_model_id = str(chosen["id"]).strip()
            if chosen is not None:
                for k in ("max_model_len", "context_length", "n_ctx", "max_context_length"):
                    v = chosen.get(k)
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and int(v) > 0:
                        max_model_len = int(v)
                        break

        result = (max_model_len, resolved_model_id)
        with self._lock:
            self._model_limit_cache[cache_key] = result
            if resolved_model_id:
                self._model_limit_cache[(models_url, resolved_model_id)] = (max_model_len, None)
        return result

    def _update_cached_model_limit(
        self,
        sidecar_url: str,
        model: str,
        actual_max_len: int,
        *,
        alias_model: Optional[str] = None,
    ) -> None:
        """Refine cached endpoint `max_model_len` when a server advertises a tighter runtime KV-pool ceiling."""
        models_url = derive_models_url(sidecar_url)
        with self._lock:
            cur = self._model_limit_cache.get((models_url, model))
            resolved_id = cur[1] if cur is not None else None
            self._model_limit_cache[(models_url, model)] = (int(actual_max_len), resolved_id)
            if alias_model and alias_model != model:
                self._model_limit_cache[(models_url, alias_model)] = (int(actual_max_len), model)

    def _prepare_context_fit_payload(
        self,
        url: str,
        payload: Mapping[str, Any],
    ) -> tuple[dict[str, Any], Optional[int], int]:
        """Clamp `max_tokens` dynamically to backend `max_model_len - prompt_est - 1024` (>= 65,536)."""
        out = dict(payload)
        if "thinking_token_budget" in out:
            raise ValueError("thinking_token_budget must NEVER be present in sidecar request payloads")
        model = str(out.get("model") or self.default_model)
        max_model_len, resolved_model = self._query_backend_model_limits(url, model)
        if resolved_model:
            out["model"] = resolved_model
        prompt_est = estimate_prompt_tokens(out)
        eff_max = compute_context_fit_max_tokens(
            int(out.get("max_tokens") or self.default_max_tokens),
            max_model_len=max_model_len,
            prompt_tokens_est=prompt_est,
            safety_margin=CONTEXT_FIT_SAFETY_MARGIN,
        )
        out["max_tokens"] = eff_max
        return out, max_model_len, prompt_est

    def _dispatch_request(
        self,
        url: str,
        payload: dict[str, Any],
        *,
        timeout_s: Optional[float] = None,
        already_fitted: bool = False,
        alias_model: Optional[str] = None,
    ) -> tuple[dict[str, Any], str]:
        """Send one OpenAI-compatible structured JSON-schema POST request with dynamic context-fit clamp."""
        norm_url = normalize_sidecar_url(url)
        if already_fitted:
            fitted_payload = dict(payload)
            prompt_est = estimate_prompt_tokens(fitted_payload)
        else:
            fitted_payload, _, prompt_est = self._prepare_context_fit_payload(norm_url, payload)
        validate_sidecar_max_tokens(fitted_payload.get("max_tokens"))
        if "thinking_token_budget" in fitted_payload:
            raise ValueError("thinking_token_budget must NEVER be present in sidecar request payloads")

        if self._transport_fn is not None:
            resp = self._transport_fn(norm_url, dict(fitted_payload))
            if not isinstance(resp, Mapping):
                raise ValueError("transport_fn must return a JSON-compatible mapping")
            resp_dict = dict(resp)
            return resp_dict, json.dumps(resp_dict, ensure_ascii=False)

        eff_timeout = self.request_timeout_s if timeout_s is None else max(1.0, float(timeout_s))
        for attempt in range(2):
            body = json.dumps(fitted_payload, ensure_ascii=False).encode("utf-8")
            req = urllib.request.Request(
                norm_url,
                data=body,
                headers={"Content-Type": "application/json", "Accept": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=eff_timeout) as resp:
                    raw_text = resp.read().decode("utf-8", errors="replace")
                payload["max_tokens"] = fitted_payload["max_tokens"]
                payload["model"] = fitted_payload["model"]
                break
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")[:500]
                # Some servers (e.g. SGLang KV-pool sizing) advertise max_model_len=131072 in /v1/models
                # but enforce a slightly tighter runtime context length (e.g. 124626). Refine cache once.
                if exc.code == 400 and attempt == 0:
                    m_ctx = _CONTEXT_LIMIT_ERR_RE.search(err_body)
                    if m_ctx:
                        actual_limit = int(m_ctx.group(1))
                        m_in = _INPUT_TOKENS_ERR_RE.search(err_body)
                        actual_prompt = max(prompt_est, int(m_in.group(1))) if m_in else prompt_est
                        self._update_cached_model_limit(
                            norm_url,
                            str(fitted_payload.get("model") or self.default_model),
                            actual_limit,
                            alias_model=alias_model,
                        )
                        new_max = compute_context_fit_max_tokens(
                            int(fitted_payload.get("max_tokens") or self.default_max_tokens),
                            max_model_len=actual_limit,
                            prompt_tokens_est=actual_prompt,
                            safety_margin=CONTEXT_FIT_SAFETY_MARGIN,
                        )
                        if new_max < int(fitted_payload["max_tokens"]):
                            fitted_payload["max_tokens"] = new_max
                            continue
                raise RuntimeError(f"HTTP {exc.code} from {norm_url}: {err_body}") from exc
        parsed = json.loads(raw_text) if raw_text.strip() else {}
        if not isinstance(parsed, dict):
            raise ValueError("Sidecar endpoint returned non-object JSON response")
        return parsed, raw_text

    def run_stage(
        self,
        stage: str,
        turns: Sequence[Mapping[str, Any]],
        *,
        state_snapshot: Optional[Mapping[str, Any]] = None,
        soul_summary: Optional[Mapping[str, Any]] = None,
        task_ids: Optional[Sequence[str]] = None,
        lookback_override: Optional[int] = None,
        audit_dir: Optional[str | Path] = None,
        timeout_s: Optional[float] = None,
    ) -> dict[str, Any]:
        """Run all enabled tasks for `stage`, batched by `(stage, sidecar_url, model)` with per-task fallback."""
        eff_stage = validate_stage(stage)
        run_id = f"sc_{uuid.uuid4().hex[:10]}"
        t0 = time.perf_counter()

        with self._lock:
            enabled_global = self.enabled
            filter_ids = {str(x).strip() for x in task_ids if str(x).strip()} if task_ids else None
            selected: list[SidecarTaskSpec] = []
            for spec in self._tasks.values():
                if spec.stage != eff_stage or not spec.enabled:
                    continue
                if filter_ids is not None and spec.task_id not in filter_ids:
                    continue
                if lookback_override is not None:
                    spec = SidecarTaskSpec(
                        task_id=spec.task_id,
                        name=spec.name,
                        stage=spec.stage,
                        instructions=spec.instructions,
                        output_schema=dict(spec.output_schema),
                        sidecar_url=spec.sidecar_url,
                        model=spec.model,
                        enabled=spec.enabled,
                        lookback_turns=clamp_lookback_turns(lookback_override),
                        reasoning_effort=spec.reasoning_effort,
                        max_tokens=spec.max_tokens,
                    )
                if not spec.sidecar_url and self.default_sidecar_url:  # named after the tasks were made
                    spec = replace(spec, sidecar_url=self.default_sidecar_url, model=self.default_model)
                selected.append(spec)

        if not enabled_global or selected and not any(spec.sidecar_url for spec in selected):
            return {
                "ok": True,
                "run_id": run_id,
                "stage": eff_stage,
                "skipped": True,
                "reason": NO_SIDECAR if enabled_global else "sidecar_orchestrator_disabled",
                "batches": [],
                "results": {},
                "errors": {},
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        # Group active tasks by exact `(stage, sidecar_url, model)` tuple
        grouped: dict[tuple[str, str, str], list[SidecarTaskSpec]] = {}
        for spec in selected:
            if not spec.sidecar_url:
                errors[spec.task_id] = NO_SIDECAR
                continue
            grouped.setdefault(spec.batch_key(), []).append(spec)

        results: dict[str, Any] = {}
        errors: dict[str, str] = {}
        batches_report: list[dict[str, Any]] = []
        audit_files: list[str] = []

        for b_idx, ((b_stage, b_url, b_model), group_tasks) in enumerate(grouped.items()):
            raw_batch_req = build_batched_json_schema_request(
                stage=b_stage,
                tasks=group_tasks,
                turns=turns,
                state_snapshot=state_snapshot,
                soul_summary=soul_summary,
            )
            batch_req, backend_max_model_len, prompt_tokens_est = self._prepare_context_fit_payload(
                b_url,
                raw_batch_req,
            )
            batch_ok = False
            batch_err: Optional[str] = None
            failed_tasks: list[SidecarTaskSpec] = []
            fallback_triggered = False
            fallback_task_ids: list[str] = []
            requests_sent = 0

            try:
                requests_sent += 1
                resp_obj, raw_body = self._dispatch_request(
                    b_url,
                    batch_req,
                    timeout_s=timeout_s,
                    already_fitted=True,
                    alias_model=b_model,
                )
                # Refresh cached backend limit in case server reported a tighter KV-pool ceiling
                updated_limit, _ = self._query_backend_model_limits(b_url, str(batch_req.get("model") or b_model))
                if updated_limit is not None:
                    backend_max_model_len = updated_limit
                saved = self._save_audit_capture(
                    run_id=run_id,
                    stage=b_stage,
                    batch_label=f"batch_{b_idx}",
                    url=b_url,
                    request_payload=batch_req,
                    raw_response_body=raw_body,
                    parsed_response=resp_obj,
                    audit_dir_override=audit_dir,
                )
                if saved:
                    audit_files.append(saved)
                content, _ = _extract_choice_content_and_tokens(resp_obj)
                parsed_batch = extract_json_object_from_content(content)

                for spec in group_tasks:
                    if spec.task_id not in parsed_batch:
                        failed_tasks.append(spec)
                        continue
                    valid, why = _validate_task_output_against_schema(
                        parsed_batch[spec.task_id],
                        spec.output_schema,
                    )
                    if valid:
                        results[spec.task_id] = dict(parsed_batch[spec.task_id])
                    else:
                        failed_tasks.append(spec)
                        errors[spec.task_id] = f"batch schema mismatch: {why}"
                batch_ok = len(failed_tasks) == 0
            except Exception as exc:
                batch_err = str(exc)
                failed_tasks = list(group_tasks)

            # Automatic per-task fallback when batch fails or drops any task
            if failed_tasks and len(group_tasks) > 1:
                fallback_triggered = True
                for spec in failed_tasks:
                    fallback_task_ids.append(spec.task_id)
                    single_req_raw = build_batched_json_schema_request(
                        stage=b_stage,
                        tasks=[spec],
                        turns=turns,
                        state_snapshot=state_snapshot,
                        soul_summary=soul_summary,
                    )
                    single_req, _, _ = self._prepare_context_fit_payload(b_url, single_req_raw)
                    try:
                        requests_sent += 1
                        s_resp, s_raw = self._dispatch_request(
                            b_url,
                            single_req,
                            timeout_s=timeout_s,
                            already_fitted=True,
                            alias_model=b_model,
                        )
                        saved = self._save_audit_capture(
                            run_id=run_id,
                            stage=b_stage,
                            batch_label=f"fallback_{spec.task_id}",
                            url=b_url,
                            request_payload=single_req,
                            raw_response_body=s_raw,
                            parsed_response=s_resp,
                            audit_dir_override=audit_dir,
                        )
                        if saved:
                            audit_files.append(saved)
                        s_content, _ = _extract_choice_content_and_tokens(s_resp)
                        s_parsed = extract_json_object_from_content(s_content)
                        cand = s_parsed.get(spec.task_id) if spec.task_id in s_parsed else s_parsed
                        valid, why = _validate_task_output_against_schema(cand, spec.output_schema)
                        if valid:
                            results[spec.task_id] = dict(cand)
                            errors.pop(spec.task_id, None)
                        else:
                            errors[spec.task_id] = f"fallback schema mismatch: {why}"
                    except Exception as fb_exc:
                        errors[spec.task_id] = f"fallback failed: {fb_exc}"
            elif failed_tasks:
                for spec in failed_tasks:
                    if spec.task_id not in errors:
                        errors[spec.task_id] = batch_err or "sidecar request failed"

            batches_report.append(
                {
                    "stage": b_stage,
                    "sidecar_url": b_url,
                    "model": b_model,
                    "task_ids": [t.task_id for t in group_tasks],
                    "batched_count": len(group_tasks),
                    "requests_sent": requests_sent,
                    "batch_ok": batch_ok,
                    "batch_error": batch_err,
                    "fallback_triggered": fallback_triggered,
                    "fallback_task_ids": fallback_task_ids,
                    "max_tokens": batch_req["max_tokens"],
                    "backend_max_model_len": backend_max_model_len,
                    "prompt_tokens_est": prompt_tokens_est,
                    "reasoning_effort": batch_req["reasoning_effort"],
                }
            )

        summary = {
            "ok": len(errors) == 0,
            "run_id": run_id,
            "stage": eff_stage,
            "tasks_requested": [t.task_id for t in selected],
            "batches": batches_report,
            "results": results,
            "errors": errors,
            "audit_files": audit_files,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        with self._lock:
            self._run_history.append(
                {
                    "run_id": run_id,
                    "stage": eff_stage,
                    "ok": summary["ok"],
                    "tasks_count": len(selected),
                    "batches_count": len(batches_report),
                    "fallback_count": sum(1 for b in batches_report if b["fallback_triggered"]),
                    "elapsed_ms": summary["elapsed_ms"],
                }
            )
            if len(self._run_history) > 50:
                del self._run_history[:-50]
        return summary

    def run_all_stages(
        self,
        turns: Sequence[Mapping[str, Any]],
        *,
        stages: Sequence[str] = VALID_SIDECAR_STAGES,
        state_snapshot: Optional[Mapping[str, Any]] = None,
        soul_summary: Optional[Mapping[str, Any]] = None,
        lookback_override: Optional[int] = None,
        audit_dir: Optional[str | Path] = None,
        timeout_s: Optional[float] = None,
    ) -> dict[str, Any]:
        """Run one or more stages in canonical order (`pre_turn`, `parallel`, `post_turn`)."""
        stage_list = [validate_stage(s) for s in (stages or VALID_SIDECAR_STAGES)]
        stage_reports: dict[str, Any] = {}
        merged_results: dict[str, Any] = {}
        merged_errors: dict[str, str] = {}
        total_batches = 0
        for st in stage_list:
            rep = self.run_stage(
                st,
                turns,
                state_snapshot=state_snapshot,
                soul_summary=soul_summary,
                lookback_override=lookback_override,
                audit_dir=audit_dir,
                timeout_s=timeout_s,
            )
            stage_reports[st] = rep
            merged_results.update(rep.get("results") or {})
            merged_errors.update(rep.get("errors") or {})
            total_batches += len(rep.get("batches") or ())
        return {
            "ok": len(merged_errors) == 0,
            "stages_run": stage_list,
            "total_batches": total_batches,
            "stage_reports": stage_reports,
            "results": merged_results,
            "errors": merged_errors,
        }

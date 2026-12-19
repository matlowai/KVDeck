r"""Higher-level tool-call repair middleware and per-model edit format router.

Wraps existing cosmetic alias normalization and hashline helpers in
``kvlink.os_core.tools`` (at HEAD 7a80bf0) without duplicating them, adding:

* ``PerModelEditFormatRouter``: selects the best logical ``edit`` wire format
  per detected model family (``hashline`` for open 30B/35B models such as
  Qwen4 / Igor, ``apply_patch`` for Codex / GPT-5, ``str_replace`` for
  Claude / Gemini) while delegating actual formatting and edits to ``tools.py``.
* Leaked ``<invoke name="...">...</invoke>`` XML fallback extractor and
  broken ``\uXXXX`` escape / scalar coercion repair before validation.
* ``repair_with_sidecar(...)``: optional single-pass ``reasoning_effort="low"``
  structured ``json_schema`` sidecar repair (e.g., Igor ``:18820``) using
  dynamic ``max_model_len`` clamping, sticky ``x-session-id``, and
  deterministic ``sort_keys=True`` JSON.

License: Apache-2.0 (100% clean-room stdlib Python, zero heavy ML imports).
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

from kvlink.os_core.backend_discovery import (
    compute_effective_max_tokens,
    is_loopback_or_private_lan,
    normalize_backend_url,
    query_max_model_len,
)
from kvlink.os_core.mcp_experts import validate_tool_arguments
from kvlink.os_core.tools import (
    compute_line_hash,
    format_hashline_text,
    normalize_cosmetic_aliases,
    parse_hashline_anchor,
)

DEFAULT_THINKING_MAX_TOKENS = 262_144
MIN_THINKING_MAX_TOKENS = 65_536

EDIT_FORMAT_HASHLINE = "hashline"
EDIT_FORMAT_STR_REPLACE = "str_replace"
EDIT_FORMAT_APPLY_PATCH = "apply_patch"
VALID_EDIT_FORMATS = (
    EDIT_FORMAT_HASHLINE,
    EDIT_FORMAT_STR_REPLACE,
    EDIT_FORMAT_APPLY_PATCH,
)

_INVOKE_BLOCK_RE = re.compile(
    r"<invoke\b[^>]*\bname\s*=\s*[\"']([^\"']+)[\"'][^>]*>(.*?)</invoke>",
    re.IGNORECASE | re.DOTALL,
)
_PARAM_BLOCK_RE = re.compile(
    r"<parameter\b[^>]*\bname\s*=\s*[\"']([^\"']+)[\"'][^>]*>(.*?)</parameter>",
    re.IGNORECASE | re.DOTALL,
)
_DOUBLE_UNICODE_RE = re.compile(r"\\\\u([0-9a-fA-F]{4})")
_BROKEN_UNICODE_RE = re.compile(r"(?<!\\)\\u([0-9a-fA-F]{1,3})(?![0-9a-fA-F])")

SIDECAR_REPAIR_JSON_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "tool_payload_repair",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["repaired", "arguments_json", "notes"],
            "properties": {
                "repaired": {"type": "boolean"},
                "arguments_json": {"type": "string"},
                "notes": {"type": "string"},
            },
        },
    },
}

SIDECAR_REPAIR_SYSTEM_PROMPT = (
    "You repair malformed JSON tool-call payloads so they strictly satisfy the "
    "provided JSON schema. Preserve the caller's exact intent, file paths, and "
    "code content without inventing unrelated changes. Output JSON only."
)

_APPLY_PATCH_PATTERNS = (
    "codex",
    "gpt-5",
    "gpt-4.1",
    "o3",
    "o4",
)
_STR_REPLACE_PATTERNS = (
    "claude",
    "opus",
    "sonnet",
    "haiku",
    "gemini",
)
_HASHLINE_PATTERNS = (
    "qwen",
    "muse",
    "glimmer",
    "igor",
    "deepseek",
    "nemochonk",
    "nemotron",
    "llama",
    "mistral",
    "devstral",
    "gemma",
    "phi-",
    "minimax",
    "glm",
)


@dataclass(frozen=True)
class ExtractedInvokeCall:
    """Tool call recovered from a leaked ``<invoke>`` XML block in model text."""

    tool_name: str
    arguments: dict[str, Any]
    raw_block: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "arguments": dict(self.arguments),
        }


@dataclass(frozen=True)
class ToolRepairResult:
    """Structured result from deterministic + optional sidecar tool repair."""

    ok: bool
    tool_name: str
    arguments: dict[str, Any]
    source: str
    repairs_applied: tuple[str, ...] = ()
    validation_errors: tuple[str, ...] = ()
    elapsed_ms: float = 0.0
    sidecar_url: Optional[str] = None
    effective_max_tokens: Optional[int] = None
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "tool_name": self.tool_name,
            "arguments": dict(self.arguments),
            "source": self.source,
            "repairs_applied": list(self.repairs_applied),
            "validation_errors": list(self.validation_errors),
            "elapsed_ms": round(self.elapsed_ms, 3),
            "sidecar_url": self.sidecar_url,
            "effective_max_tokens": self.effective_max_tokens,
            "error": self.error,
        }


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def repair_unicode_escapes(text: str) -> tuple[str, bool]:
    """Repair double-escaped or truncated ``\\uXXXX`` sequences in a string."""
    changed = False

    def _decode_double(match: re.Match[str]) -> str:
        nonlocal changed
        cp = int(match.group(1), 16)
        if 0xD800 <= cp <= 0xDFFF:
            return match.group(0)
        changed = True
        return chr(cp)

    fixed = _DOUBLE_UNICODE_RE.sub(_decode_double, text)

    def _fix_truncated(match: re.Match[str]) -> str:
        nonlocal changed
        digits = match.group(1)
        cp = int(digits.rjust(4, "0"), 16)
        if 0xD800 <= cp <= 0xDFFF:
            return match.group(0)
        changed = True
        return chr(cp)

    fixed = _BROKEN_UNICODE_RE.sub(_fix_truncated, fixed)
    return fixed, changed


def _coerce_value_for_schema(value: Any, prop_schema: Optional[Mapping[str, Any]]) -> tuple[Any, bool]:
    """Coerce string-encoded scalars/containers when schema type is explicit."""
    if not isinstance(prop_schema, Mapping):
        if isinstance(value, str):
            fixed, changed = repair_unicode_escapes(value)
            return fixed, changed
        return value, False

    expected = prop_schema.get("type")
    if isinstance(expected, list):
        expected_types = [t for t in expected if t != "null"]
        expected = expected_types[0] if len(expected_types) == 1 else None

    changed = False
    if isinstance(value, str):
        value, esc_changed = repair_unicode_escapes(value)
        changed = changed or esc_changed
        stripped = value.strip()
        if expected == "integer":
            if re.fullmatch(r"[+-]?\d+", stripped):
                return int(stripped), True
        elif expected == "number":
            if re.fullmatch(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", stripped):
                return float(stripped), True
        elif expected == "boolean":
            low = stripped.lower()
            if low in ("true", "1", "yes"):
                return True, True
            if low in ("false", "0", "no"):
                return False, True
        elif expected in ("array", "object"):
            if (expected == "array" and stripped.startswith("[")) or (
                expected == "object" and stripped.startswith("{")
            ):
                try:
                    parsed = json.loads(stripped)
                    if (expected == "array" and isinstance(parsed, list)) or (
                        expected == "object" and isinstance(parsed, dict)
                    ):
                        return parsed, True
                except json.JSONDecodeError:
                    pass
    elif isinstance(value, Mapping) and expected == "object":
        sub_props = prop_schema.get("properties")
        out: dict[str, Any] = {}
        for k, v in value.items():
            sub_schema = sub_props.get(k) if isinstance(sub_props, Mapping) else None
            nv, sub_ch = _coerce_value_for_schema(v, sub_schema)
            out[k] = nv
            changed = changed or sub_ch
        return out, changed
    elif isinstance(value, list) and expected == "array":
        item_schema = prop_schema.get("items") if isinstance(prop_schema.get("items"), Mapping) else None
        out_list = []
        for elem in value:
            ne, sub_ch = _coerce_value_for_schema(elem, item_schema)
            out_list.append(ne)
            changed = changed or sub_ch
        return out_list, changed

    return value, changed


def extract_leaked_invoke_blocks(text: str) -> list[ExtractedInvokeCall]:
    """Extract leaked ``<invoke name="...">...</invoke>`` XML tool calls from text.

    Supports both ``<parameter name="k">v</parameter>`` child elements and raw
    JSON object bodies inside ``<invoke>``.
    """
    if not text or "<invoke" not in text.lower():
        return []

    extracted: list[ExtractedInvokeCall] = []
    for match in _INVOKE_BLOCK_RE.finditer(text):
        tool_name = match.group(1).strip()
        body = match.group(2).strip()
        args: dict[str, Any] = {}

        params = list(_PARAM_BLOCK_RE.finditer(body))
        if params:
            for pm in params:
                pname = pm.group(1).strip()
                raw_val = pm.group(2)
                if raw_val.startswith("\n"):
                    raw_val = raw_val[1:]
                if raw_val.endswith("\n"):
                    raw_val = raw_val[:-1]
                fixed_val, _ = repair_unicode_escapes(raw_val)
                stripped = fixed_val.strip()
                if stripped.startswith("{") or stripped.startswith("["):
                    try:
                        args[pname] = json.loads(stripped)
                        continue
                    except json.JSONDecodeError:
                        pass
                args[pname] = fixed_val
        elif body.startswith("{"):
            fixed_body, _ = repair_unicode_escapes(body)
            try:
                parsed = json.loads(fixed_body)
                if isinstance(parsed, dict):
                    args = parsed
            except json.JSONDecodeError:
                args = {}

        extracted.append(
            ExtractedInvokeCall(
                tool_name=tool_name,
                arguments=args,
                raw_block=match.group(0),
            )
        )
    return extracted


def deterministic_repair_arguments(
    tool_name: str,
    arguments: Optional[Mapping[str, Any] | str],
    *,
    schema: Optional[Mapping[str, Any]] = None,
    style: str = "kvdeck",
) -> tuple[dict[str, Any], list[str], list[str]]:
    """Apply deterministic escape repair, scalar coercion, and ``tools.py`` alias normalization.

    Delegates cosmetic alias mapping and allowed-key filtering directly to
    ``kvlink.os_core.tools.normalize_cosmetic_aliases`` (zero duplication).
    """
    repairs: list[str] = []

    raw_dict: dict[str, Any] = {}
    if isinstance(arguments, str):
        fixed_str, esc_changed = repair_unicode_escapes(arguments.strip())
        if esc_changed:
            repairs.append("unicode_escape_repair")
        try:
            parsed = json.loads(fixed_str)
            if isinstance(parsed, dict):
                raw_dict = parsed
                repairs.append("json_string_parsed")
        except json.JSONDecodeError:
            leaked = extract_leaked_invoke_blocks(fixed_str)
            if leaked:
                raw_dict = dict(leaked[0].arguments)
                repairs.append("leaked_invoke_extracted")
    elif isinstance(arguments, Mapping):
        raw_dict = dict(arguments)

    normalized = normalize_cosmetic_aliases(tool_name, raw_dict, style=style)
    if normalized != raw_dict:
        repairs.append("tools_cosmetic_aliases")

    props = schema.get("properties") if isinstance(schema, Mapping) else None
    coerced: dict[str, Any] = {}
    any_coerced = False
    for k, v in normalized.items():
        prop_schema = props.get(k) if isinstance(props, Mapping) else None
        nv, ch = _coerce_value_for_schema(v, prop_schema)
        coerced[k] = nv
        any_coerced = any_coerced or ch
    if any_coerced:
        repairs.append("escape_and_scalar_coercion")

    errors: list[str] = []
    if isinstance(schema, Mapping):
        errors = validate_tool_arguments(schema, coerced)

    return coerced, repairs, errors


def build_sidecar_repair_payload(
    tool_name: str,
    arguments: Mapping[str, Any],
    schema: Mapping[str, Any],
    validation_errors: Sequence[str],
    *,
    model: str = "default",
    max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
    max_model_len: Optional[int] = None,
    reasoning_effort: str = "low",
) -> tuple[dict[str, Any], int]:
    """Build a compact deterministic JSON-schema repair payload for a local sidecar."""
    user_blob = _canonical_json(
        {
            "arguments": dict(arguments),
            "schema": dict(schema),
            "tool_name": tool_name,
            "validation_errors": list(validation_errors),
        }
    )
    prompt_est = max(64, (len(SIDECAR_REPAIR_SYSTEM_PROMPT) + len(user_blob)) // 3 + 64)
    eff_max = compute_effective_max_tokens(
        max_tokens,
        max_model_len=max_model_len,
        prompt_est_tokens=prompt_est,
        strict_floor=(max_model_len is None or max_model_len >= MIN_THINKING_MAX_TOKENS + prompt_est + 1024),
    )
    payload: dict[str, Any] = {
        "max_tokens": eff_max,
        "messages": [
            {"content": SIDECAR_REPAIR_SYSTEM_PROMPT, "role": "system"},
            {"content": user_blob, "role": "user"},
        ],
        "model": model,
        "reasoning_effort": reasoning_effort,
        "response_format": SIDECAR_REPAIR_JSON_SCHEMA,
        "temperature": 0.0,
    }
    return payload, eff_max


def repair_with_sidecar(
    tool_name: str,
    arguments: Optional[Mapping[str, Any] | str],
    schema: Mapping[str, Any],
    *,
    style: str = "kvdeck",
    sidecar_url: Optional[str] = None,
    sidecar_model: Optional[str] = None,
    session_id: Optional[str] = None,
    max_tokens: int = DEFAULT_THINKING_MAX_TOKENS,
    max_model_len: Optional[int] = None,
    reasoning_effort: str = "low",
    timeout_s: float = 10.0,
    allow_remote: bool = False,
    api_key: Optional[str] = None,
    http_post_fn: Optional[Callable[[str, dict[str, str], bytes, float], dict[str, Any]]] = None,
) -> ToolRepairResult:
    """Repair a tool payload deterministically first, escalating to a fast sidecar only on schema failure."""
    t0 = time.perf_counter()
    coerced, repairs, errors = deterministic_repair_arguments(
        tool_name,
        arguments,
        schema=schema,
        style=style,
    )
    if not errors:
        return ToolRepairResult(
            ok=True,
            tool_name=tool_name,
            arguments=coerced,
            source="deterministic",
            repairs_applied=tuple(repairs),
            validation_errors=(),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    if not sidecar_url:
        return ToolRepairResult(
            ok=False,
            tool_name=tool_name,
            arguments=coerced,
            source="deterministic_failed_no_sidecar",
            repairs_applied=tuple(repairs),
            validation_errors=tuple(errors),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            error="; ".join(errors),
        )

    norm_url = normalize_backend_url(sidecar_url)
    if not allow_remote and not is_loopback_or_private_lan(norm_url):
        return ToolRepairResult(
            ok=False,
            tool_name=tool_name,
            arguments=coerced,
            source="sidecar_blocked_remote",
            repairs_applied=tuple(repairs),
            validation_errors=tuple(errors),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            sidecar_url=norm_url,
            error=f"Refused non-loopback/non-private sidecar URL: {norm_url}",
        )

    resolved_max_len = max_model_len
    if resolved_max_len is None and http_post_fn is None:
        resolved_max_len = query_max_model_len(norm_url, model=sidecar_model, timeout_s=min(1.5, timeout_s))

    payload, eff_max = build_sidecar_repair_payload(
        tool_name,
        coerced,
        schema,
        errors,
        model=sidecar_model or "default",
        max_tokens=max_tokens,
        max_model_len=resolved_max_len,
        reasoning_effort=reasoning_effort,
    )

    endpoint = f"{norm_url}/chat/completions" if norm_url.endswith("/v1") else f"{norm_url}/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    if session_id:
        headers["x-session-id"] = session_id
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    body_bytes = _canonical_json(payload).encode("utf-8")
    try:
        if http_post_fn is not None:
            resp = http_post_fn(endpoint, headers, body_bytes, timeout_s)
        else:
            import urllib.request
            req = urllib.request.Request(endpoint, data=body_bytes, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout_s) as r:
                resp = json.loads(r.read().decode("utf-8"))
    except (TimeoutError, OSError, json.JSONDecodeError, ValueError) as exc:
        return ToolRepairResult(
            ok=False,
            tool_name=tool_name,
            arguments=coerced,
            source="sidecar_error",
            repairs_applied=tuple(repairs),
            validation_errors=tuple(errors),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            sidecar_url=norm_url,
            effective_max_tokens=eff_max,
            error=str(exc),
        )

    try:
        content = resp["choices"][0]["message"]["content"]
        parsed_outer = json.loads(content) if isinstance(content, str) else content
        if not isinstance(parsed_outer, Mapping) or not parsed_outer.get("repaired"):
            raise ValueError("Sidecar declined repair or returned malformed envelope")
        raw_args = parsed_outer.get("arguments_json", "{}")
        repaired_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
        if not isinstance(repaired_args, dict):
            raise ValueError("Sidecar arguments_json did not decode to an object")
    except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
        return ToolRepairResult(
            ok=False,
            tool_name=tool_name,
            arguments=coerced,
            source="sidecar_parse_error",
            repairs_applied=tuple(repairs),
            validation_errors=tuple(errors),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            sidecar_url=norm_url,
            effective_max_tokens=eff_max,
            error=str(exc),
        )

    final_args, post_repairs, post_errors = deterministic_repair_arguments(
        tool_name,
        repaired_args,
        schema=schema,
        style=style,
    )
    all_repairs = tuple(repairs + ["sidecar_json_schema_repair"] + post_repairs)
    return ToolRepairResult(
        ok=(len(post_errors) == 0),
        tool_name=tool_name,
        arguments=final_args,
        source="sidecar" if not post_errors else "sidecar_still_invalid",
        repairs_applied=all_repairs,
        validation_errors=tuple(post_errors),
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        sidecar_url=norm_url,
        effective_max_tokens=eff_max,
        error="; ".join(post_errors) if post_errors else None,
    )


def _apply_patch_to_hunk_pair(patch_text: str) -> tuple[str, str]:
    """Convert a single-hunk unified/apply_patch diff body into (old_text, new_text)."""
    old_lines: list[str] = []
    new_lines: list[str] = []
    for line in patch_text.splitlines():
        if line.startswith(("---", "+++", "@@", "***")) or line == r"\ No newline at end of file":
            continue
        if line.startswith("-"):
            old_lines.append(line[1:])
        elif line.startswith("+"):
            new_lines.append(line[1:])
        elif line.startswith(" "):
            old_lines.append(line[1:])
            new_lines.append(line[1:])
        else:
            old_lines.append(line)
            new_lines.append(line)
    return "\n".join(old_lines), "\n".join(new_lines)


@dataclass
class PerModelEditFormatRouter:
    """Selects the optimal logical ``edit`` wire format per model family.

    Delegates actual formatting and editing strictly to ``kvlink.os_core.tools``
    (``format_hashline_text``, ``WorkspaceKVTools.read``, ``WorkspaceKVTools.edit``,
    ``WorkspaceKVTools.edit_hashline``) so there is zero duplicated edit logic.
    """

    name: str = "per_model_edit_format_router"
    overrides: dict[str, str] = field(default_factory=dict)
    default_format: str = EDIT_FORMAT_STR_REPLACE

    def select_format(self, model_name: Optional[str]) -> str:
        """Choose ``hashline``, ``apply_patch``, or ``str_replace`` for ``model_name``."""
        if not model_name:
            return self.default_format
        low = model_name.strip().lower()
        for key, fmt in self.overrides.items():
            if key.lower() in low and fmt in VALID_EDIT_FORMATS:
                return fmt
        if any(pat in low for pat in _APPLY_PATCH_PATTERNS):
            return EDIT_FORMAT_APPLY_PATCH
        if any(pat in low for pat in _STR_REPLACE_PATTERNS):
            return EDIT_FORMAT_STR_REPLACE
        if any(pat in low for pat in _HASHLINE_PATTERNS):
            return EDIT_FORMAT_HASHLINE
        return self.default_format

    def read_kwargs_for_model(self, model_name: Optional[str]) -> dict[str, Any]:
        """Return extra ``WorkspaceKVTools.read(...)`` keyword args for ``model_name``."""
        return {"hashline": self.select_format(model_name) == EDIT_FORMAT_HASHLINE}

    def format_text_for_model(
        self,
        text: str,
        model_name: Optional[str],
        *,
        start_line: int = 1,
        end_line: Optional[int] = None,
    ) -> str:
        """Render file text using ``tools.format_hashline_text`` when hashline mode is active."""
        if self.select_format(model_name) == EDIT_FORMAT_HASHLINE:
            return format_hashline_text(text, start_line=start_line, end_line=end_line)
        lines = text.splitlines()
        s_idx = max(0, start_line - 1)
        e_idx = len(lines) if end_line is None else min(len(lines), end_line)
        return "\n".join(lines[s_idx:e_idx])

    def execute_edit(
        self,
        tools: Any,
        model_name: Optional[str],
        arguments: Mapping[str, Any],
        *,
        sync_kv: bool = True,
    ) -> dict[str, Any]:
        """Route a logical ``edit`` call to ``WorkspaceKVTools.edit`` / ``edit_hashline``."""
        fmt = self.select_format(model_name)
        raw = dict(arguments)

        if "patch" in raw and "old_text" not in raw and "hashline_edits" not in raw:
            old_t, new_t = _apply_patch_to_hunk_pair(str(raw.pop("patch")))
            raw["old_text"] = old_t
            raw["new_text"] = new_t

        normalized = normalize_cosmetic_aliases("edit", raw, style="kvdeck")
        path = normalized.get("path")
        if not path:
            raise ValueError("Missing required 'path' argument for edit")

        if normalized.get("hashline_edits") is not None:
            for op in normalized["hashline_edits"]:
                if isinstance(op, Mapping) and "anchor" in op:
                    parse_hashline_anchor(str(op["anchor"]))
            return tools.edit_hashline(path, normalized["hashline_edits"], sync_kv=sync_kv)

        result = tools.edit(
            path,
            old_text=normalized.get("old_text"),
            new_text=normalized.get("new_text"),
            sync_kv=sync_kv,
        )
        if isinstance(result, dict):
            result.setdefault("edit_format", fmt)
        return result


__all__ = [
    "DEFAULT_THINKING_MAX_TOKENS",
    "MIN_THINKING_MAX_TOKENS",
    "EDIT_FORMAT_HASHLINE",
    "EDIT_FORMAT_STR_REPLACE",
    "EDIT_FORMAT_APPLY_PATCH",
    "VALID_EDIT_FORMATS",
    "SIDECAR_REPAIR_JSON_SCHEMA",
    "ExtractedInvokeCall",
    "ToolRepairResult",
    "PerModelEditFormatRouter",
    "compute_line_hash",
    "format_hashline_text",
    "parse_hashline_anchor",
    "repair_unicode_escapes",
    "extract_leaked_invoke_blocks",
    "deterministic_repair_arguments",
    "build_sidecar_repair_payload",
    "repair_with_sidecar",
]

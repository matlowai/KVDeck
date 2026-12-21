"""Validate complete cockpit calls from provider JSON or ordered SSE records.

Only the response's structured tool channel is considered. Neither a text
completion nor a reasoning delta can stand in for a tool invocation.
"""
from __future__ import annotations

import json
import re
from typing import Any

from .cockpit_contract import COCKPIT_TOOL_MAP, resolve_cockpit_action_risk, validate_cockpit_tool_args

_MAX_CALLS = 8
_MAX_ARGS = 16384
_PRIVATE = re.compile(r"</?think\b|to=self<\|message\|>|<\|start\|>thought", re.I)


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("Duplicate JSON key")
        obj[key] = value
    return obj


def _arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, str):
        if len(raw) > _MAX_ARGS:
            raise ValueError("Oversized arguments")
        raw = json.loads(raw, object_pairs_hook=_unique)
    if not isinstance(raw, dict):
        raise ValueError("Expected argument object")
    # Also reject non-finite numbers in already-decoded argument objects.
    encoded = json.dumps(raw, allow_nan=False, ensure_ascii=False)
    if len(encoded.encode("utf-8")) > _MAX_ARGS or _PRIVATE.search(encoded):
        raise ValueError("Unsafe argument content")
    return raw


def _accept(name, arguments):
    if not isinstance(name, str) or name not in COCKPIT_TOOL_MAP:
        raise ValueError("Unknown tool")
    args = _arguments(arguments)
    valid, _ = validate_cockpit_tool_args(name, args)
    if not valid:
        raise ValueError("Invalid arguments")
    if name == "cockpit.resolve_inbox" and "decision_id" in args and "ref" in args:
        raise ValueError("Ambiguous target")
    if name == "cockpit.reprioritize_item" and "item_id" in args and "ref" in args:
        raise ValueError("Ambiguous target")
    ref = args.get("ref") or args.get("focus_ref") or args.get("artifact_ref")
    if ref and ref.startswith("#") and not all(
        args.get(k) for k in ("provider_id", "list_id", "list_revision")
    ):
        raise ValueError("Unbound ordinal")
    risk = resolve_cockpit_action_risk(name, args)
    return {"name": name, "arguments": args, "safe_on_barge_in": risk["risk"] == "read_ui"}


def _collect(frames, *, streamed, done):
    parts: dict[int, dict[str, Any]] = {}
    finished = False
    for frame in frames:
        if not isinstance(frame, dict) or frame.get("error") or frame.get("ok") is False:
            raise ValueError("Failed response")
        choices = frame.get("choices")
        if choices == [] and "tool_calls" not in frame:
            continue  # optional final usage-only record
        call_list = frame.get("tool_calls")
        reason = frame.get("finish_reason")
        incremental = False
        if choices is not None:
            if not isinstance(choices, list) or len(choices) != 1 or call_list is not None:
                raise ValueError("Ambiguous choice")
            choice = choices[0]
            if not isinstance(choice, dict) or type(choice.get("index", 0)) is not int or choice.get("index", 0) != 0:
                raise ValueError("Unknown choice")
            reason = choice.get("finish_reason")
            incremental = streamed and "delta" in choice
            if "delta" in choice and "message" in choice:
                raise ValueError("Ambiguous response")
            message = choice.get("delta" if incremental else "message", {})
            if not isinstance(message, dict) or message.get("role", "assistant") != "assistant":
                raise ValueError("Expected assistant response")
            call_list = message.get("tool_calls")
        if reason not in (None, "stop", "tool_calls"):
            raise ValueError("Incomplete response")
        if call_list is not None:
            indexes = set()
            if finished or not isinstance(call_list, list) or len(call_list) > _MAX_CALLS:
                raise ValueError("Invalid tool list")
            for pos, call in enumerate(call_list):
                if not isinstance(call, dict) or call.get("type", "function") != "function":
                    raise ValueError("Invalid call")
                index = call.get("index", None if incremental else pos)
                if type(index) is not int or not 0 <= index < _MAX_CALLS:
                    raise ValueError("Invalid index")
                if index in indexes:
                    raise ValueError("Duplicate fragment index")
                indexes.add(index)
                if index in parts and not incremental:
                    raise ValueError("Duplicate call")
                part = parts.setdefault(index, {"name": "", "args": [], "length": 0})
                if "id" in call:
                    ident = call["id"]
                    if not isinstance(ident, str) or not ident or ident != part.setdefault("id", ident):
                        raise ValueError("Changed call ID")
                if "function" in call:
                    if set(call) - {"function", "type", "index", "id"}:
                        raise ValueError("Ambiguous call shape")
                    fn = call["function"]
                    if not isinstance(fn, dict) or set(fn) - {"name", "arguments"}:
                        raise ValueError("Malformed function")
                else:
                    if set(call) - {"name", "arguments", "type", "index", "id"}:
                        raise ValueError("Unknown call fields")
                    fn = call
                if "name" in fn:
                    if not isinstance(fn["name"], str) or len(part["name"]) + len(fn["name"]) > 96:
                        raise ValueError("Malformed name")
                    part["name"] += fn["name"]
                if "arguments" in fn:
                    raw = fn["arguments"]
                    if isinstance(raw, dict) and not part["args"] and "object" not in part:
                        part["object"] = raw
                    elif isinstance(raw, str) and "object" not in part:
                        part["length"] += len(raw)
                        if part["length"] > _MAX_ARGS:
                            raise ValueError("Oversized fragments")
                        part["args"].append(raw)
                    else:
                        raise ValueError("Mixed argument shapes")
        finished |= reason is not None
    if streamed and not (finished or done):
        raise ValueError("Unterminated stream")
    result, ids, seen = [], set(), set()
    for index in range(len(parts)):
        part = parts[index]
        if "id" in part:
            if part["id"] in ids:
                raise ValueError("Duplicate call ID")
            ids.add(part["id"])
        call = _accept(part["name"], part.get("object", "".join(part["args"])))
        signature = json.dumps(call, sort_keys=True)
        if signature in seen:
            raise ValueError("Repeated call")
        seen.add(signature)
        result.append(call)
    return result


def extract_cockpit_calls(wire: list[str], *, streamed=False, done=False) -> list[dict[str, Any]]:
    """Reject an entire ambiguous, truncated or invalid batch before queueing any part."""
    try:
        return _collect((json.loads(raw, object_pairs_hook=_unique) for raw in wire),
                        streamed=streamed, done=done)
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError):
        return []

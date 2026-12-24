"""A tool call that the server refused because of how the model wrote it.

Flare reads the calls out of the model's text and checks them. If one cannot be read, the stream ends with an error event in place of
the call. That is the model's mistake, and it can write the call again: a run must not die from it. Every other error of the server
(no room, a broken connection, a fault of its own) is not among these words and stays what it was.
"""
from __future__ import annotations

import re
from typing import Any, Mapping, Optional

MOST_REFUSALS = 2  # in a row, after which the model may go on

# Flare's words in helios/src/output and helios/src/server/output.rs, whole. An unknown sentence is not the model's mistake.
_ABOUT_THE_CALL = re.compile(
    # any format
    r"tool function name is empty|tool call IDs must be nonempty and unique|incomplete emitted tool call"
    r"|tool arguments must encode a JSON object|tool arguments are not valid JSON: .*"
    r"|tool call must begin once with a sequential index and nonempty name"
    r"|(?:tool call|(?:DeepSeek|recipient|TML|XTML) tool call|tool call (?:name|ID|arguments)|tool arguments) exceeds? "
    r"(?:the )?\d MiB (?:parser bound|buffer bound|response bound|limit)"
    # Qwen
    r"|tool parameter names must be nonempty and unique|incomplete JSON parameter|unterminated tool parameter value|unterminated function name"
    r"|tool call requires a function tag|unexpected content after tool function|tool function requires parameter or closing tag"
    # GLM
    r"|incomplete (?:strict )?GLM tool call|GLM tool call requires an argument key|unterminated GLM argument (?:key|value)"
    r"|GLM argument names must be nonempty and unique|GLM argument requires a value tag|incomplete JSON argument"
    # calls with arguments as JSON
    r"|incomplete tool call (?:at end of generation|before next call opener|ID)|tool call missing function name"
    r"|tool call arguments must start with a JSON object|unexpected control token inside tool arguments"
    r"|invalid tagged JSON tool call: .*|incomplete strict tagged JSON tool call"
    r"|tagged JSON tool call (?:must be a JSON object|requires a nonempty string name|arguments must be a JSON object|arguments string is invalid JSON: .*)"
    r"|TML tool call received repeated invocation marker"
    # DeepSeek
    r"|incomplete DeepSeek tool call at end of response|invalid DeepSeek tool arguments: .*"
    # Gemma
    r"|tool call arguments exceed the nesting bound|tool call argument (?:is empty|requires a key|requires a key separator|key is empty)"
    r"|tool call arguments require comma separators|tool call requires (?:a call: prefix|brace-delimited arguments)"
    r"|incomplete strict Gemma call tool call|unexpected content after tool call arguments|unterminated tool call string"
    # MiniMax
    r"|XML tool call requires an invoke tag|unterminated XML (?:function name|invocation)"
    # Muse
    r"|recipient names an unavailable tool|recipient frames require exactly one ATEM invocation|tool recipient requires ATEM function calls"
    r"|ATEM invocation does not match its registered tool recipient|unexpected content after ATEM calls|ATEM call requires invoke name"
    r"|unterminated ATEM (?:invoke name|parameter name|parameter)|ATEM function name is empty|ATEM block contains no calls"
    r"|ATEM invoke requires parameter or closing tag|ATEM parameter names must be nonempty and unique"
    # XTML
    r"|XTML tool call indices must be consecutive and start at one|XTML argument types must match values and keys must be unique"
    r"|XTML call requires a (?:nonempty tool name|positive integer index)|unterminated XTML (?:call|argument|JSON arguments)"
    r"|XTML JSON call arguments must have type object|invalid XTML JSON arguments: .*|XTML argument requires a (?:key|type)",
    re.S,
)


def refused_call(event: Mapping[str, Any]) -> Optional[str]:
    """What the server found wrong with the model's tool call, if this event of a stream says that. Else None."""
    error = event.get("error")
    if not isinstance(error, Mapping) or error.get("type") != "server_error" or error.get("code") != "server_error":
        return None
    said = str(error.get("message") or "").strip()
    return " ".join(said.split())[:300] if _ABOUT_THE_CALL.fullmatch(said) else None


def for_the_model(said: str) -> str:
    return f"Your last tool call could not be read, so nothing in that reply ran: {said}. Write the call again, correctly."


def for_the_person(times: int) -> str:
    often = {1: "", 2: ", twice in a row", 3: ", three times in a row"}.get(times, f", {times} times in a row")
    return f"I stopped before finishing: the model wrote a tool call that the server could not read{often}. That call did not run. Ask again, or use another model."

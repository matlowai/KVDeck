"""How a run of tool calls ends when the model does not end it with an answer.

There is no fixed number of rounds. A run that only repeats itself ends, and so does one that has no room for more. The model then gets one
last request, without tools: it answers with what it has and says what is missing.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Iterable, Mapping

SAME = "same_call"
ROOM = "no_room"
UNREADABLE = "unreadable_calls"
ROUNDS = "round_limit"  # only where the caller has named one

WHY = {
    SAME: "the same tool call came three rounds in a row, with the same result",
    ROOM: "there is no room for more tool results",
    UNREADABLE: "no tool call of the last three replies could be read",
    ROUNDS: "the number of rounds that was set for it is used up",
}
TIMES = 3

_TOOK = re.compile(r"\b\d+(?:\.\d+)? ?(?:ms|s|sec|seconds)\b")  # "3 failed in 0.12s"
_NEW_EACH_TIME = {"bus_revision", "ts", "call_id", "approval_id", "kv", "mount", "cached"}  # how a file was loaded, not what it says


def ask(why: str) -> str:
    """For the model, behind all that the tools have found."""
    return (
        f"### LAST STEP\nThere are no tools any more: {WHY[why]}. "
        "Answer the request now with what you have found. If something is missing for a full answer, say what."
    )


def _steady(value: Any) -> Any:
    """A result without what is different each time although nothing has changed."""
    if isinstance(value, Mapping):
        return {str(k): _steady(v) for k, v in value.items() if not str(k).endswith("_ms") and k not in _NEW_EACH_TIME}
    if isinstance(value, (list, tuple)):
        return [_steady(v) for v in value]
    return _TOOK.sub("", value) if isinstance(value, str) else value


def hash_of(value: Any) -> str:
    return hashlib.sha256(json.dumps(_steady(value), sort_keys=True, default=str).encode("utf-8", "replace")).hexdigest()


class Repeats:
    """Notices when nothing new comes any more."""

    def __init__(self) -> None:
        self._rounds: dict[str, int] = {}

    def again(self, calls: Iterable[tuple[str, Any, Any]]) -> bool:
        """After each round, its calls as (tool, arguments, result). True when each of them came for the third round in a row."""
        now: dict[str, int] = {}
        for tool, arguments, result in calls:
            key = json.dumps([tool, arguments, _steady(result)], sort_keys=True, default=str)
            blocked = isinstance(result, Mapping) and result.get("doom_loop")  # an MCP tool has counted already, and counts on in its words
            now[key] = TIMES if blocked else self._rounds.get(key, 0) + 1
        self._rounds = now
        return bool(now) and min(now.values()) >= TIMES

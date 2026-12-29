"""The events of a chat answer in OpenAI's form, and afterwards whether it is whole.

A server that has no room left, or whose connection is lost, stops in the middle of an answer. Without a look at how the
stream ends, half an answer reads like a whole one, and a tool call out of it would run.

Servers end good answers differently: llama.cpp until autumn 2024 sends a reason but no [DONE], and Ollama can send [DONE]
without a reason. So each of the two is an end, and also a count of tokens that comes last. An answer is called broken only
when the server says so, or when it stops and none of the three came.
"""
from __future__ import annotations

import http.client
import json
from typing import Any, Callable, ContextManager, Iterator, Mapping, Optional

from kvlink.refused_call import refused_call
from kvlink.studio import quoted_calls
from kvlink.studio.cloud_models import GAVE_UP, broke_off

NO_ROOM = ("capacity_exhausted", "execution_capacity_exceeded")  # Flare
NO_ROOM_YET = "awaiting GPU retirement"  # the words of its older versions, which give no code
HELD = "Stored bricks hold it"  # so waiting frees nothing: something has to leave


def says_no_room(status: int, said: str) -> bool:
    """Whether a server refuses because its memory is full. The one place that knows how it says so."""
    return status == 503 and any(word in said for word in (NO_ROOM_YET, *NO_ROOM))
LOST = "the connection was lost"
SILENT = "nothing more came for a long time"
QUIET: dict[str, Any] = {"quiet": True}  # in place of an event, see `ChatStream`


class ChatStream:
    """Iterate it for the events, then call `must_be_whole`.

    `again` opens the same question anew. It is used once, if the server fails by itself before the answer has begun: nobody
    has read anything yet, so nobody needs to hear of it.

    `says_quiet`: `QUIET` comes for every line of the server that holds nothing. Flare writes one after 15 seconds without an event.
    `own_channel`: the model does not write its tool calls into its text. All other servers find them there, and also quoted ones (`quoted_calls`).
    A server can say of a reply that nothing in its text is a call (`quoted_calls.BY_TOKEN`): then all of the text is marked for the readers.
    """

    def __init__(self, answer: Any, again: Optional[Callable[[], ContextManager[Any]]] = None, says_quiet: bool = False, own_channel: bool = False) -> None:
        self._answer, self._again, self._says_quiet, self._own_channel = answer, again, says_quiet, own_channel
        self._finished = False  # the server named a reason for the end, and a good one
        self._ended = self._gave_up = self._usage_last = False
        self._usages = 0
        self._wrote = self._answered = self._by_token = False
        self._error: Any = None  # what the server said
        self._lost = ""

    def _lines(self) -> Iterator[bytes]:
        lines = iter(self._answer)
        while True:
            try:
                line = next(lines, None)
            except TimeoutError:
                self._lost = SILENT
                return
            except (http.client.HTTPException, OSError):
                self._lost = LOST
                return
            if line is None:
                break
            yield line
        # Python reads a cut stream to its end without a word. After a whole one, no piece is left open and no byte is missing.
        http1 = self._answer if isinstance(self._answer, http.client.HTTPResponse) else None
        if http1 is not None and (http1.length or http1.chunked and http1.chunk_left is not None):
            self._lost = LOST

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for event in self._whole() if self._own_channel else quoted_calls.as_text(self._whole()):
            yield quoted_calls.no_call_in(event) if self._by_token else event

    def _whole(self) -> Iterator[dict[str, Any]]:
        yield from self._events()
        if self._again and self._failed_before_a_word():
            with self._again() as answer:
                self.__init__(answer, says_quiet=self._says_quiet, own_channel=self._own_channel)  # type: ignore[misc]
                yield from self._events()

    def _failed_before_a_word(self) -> bool:
        e = self._error
        return isinstance(e, Mapping) and e.get("type") == e.get("code") == "server_error" and not (self._wrote or self._ended)

    def refused_for_room(self) -> bool:
        """The server had let the question in and then found no room to read it. It has not said a word, so it is a refusal like any other."""
        return isinstance(self._error, Mapping) and self._error.get("code") in NO_ROOM and not self._wrote

    def _events(self) -> Iterator[dict[str, Any]]:
        kind = ""
        for raw in self._lines():
            line = raw.decode("utf-8", errors="replace").strip()
            if line.startswith("error:"):  # llama.cpp until 2025 says it in place of `data:`
                self._error = self._error or _as_json(line[6:])
                continue
            if line.startswith("event:"):
                kind = line[6:].strip()
                continue
            if line.startswith(":") and self._says_quiet:
                yield QUIET
                continue
            if not line.startswith("data:"):
                kind = kind if line else ""
                continue
            chunk = line[5:].strip()
            if chunk == "[DONE]":
                self._ended = True
            if chunk == "[DONE]" or not chunk:
                continue
            try:
                event = json.loads(chunk)
            except ValueError:
                if raw.endswith(b"\n"):
                    raise
                self._lost = LOST
                return
            self._look(event, kind)
            yield event

    def _look(self, event: Mapping[str, Any], kind: str) -> None:
        if refused_call(event) is None:  # that one is the model's mistake
            error = event.get("error") or (event if kind == "error" or event.get("object") == "error" else None)
            self._error = self._error or error
        self._by_token = self._by_token or event.get(quoted_calls.BY_TOKEN) is True
        choices = event.get("choices") or []
        self._usage_last = bool(event.get("usage"))
        self._usages += self._usage_last
        if self._usage_last and not choices:
            self._ended = True
        if not choices:
            return
        delta = choices[0].get("delta") or {}
        self._answered = self._answered or bool(delta.get("content"))
        self._wrote = self._wrote or any(delta.get(k) for k in ("content", "reasoning_content", "reasoning", "tool_calls"))
        if reason := choices[0].get("finish_reason"):
            self._gave_up = reason in GAVE_UP
            self._ended = True
            self._finished = not self._gave_up

    def why_not_whole(self) -> Any:
        """What went wrong: the server's own error, or words. None: the answer is whole, or nothing says that it is not."""
        if self._finished:
            return None
        if self._error or self._gave_up:
            code = self._error.get("code") if isinstance(self._error, Mapping) else None
            if code in NO_ROOM:
                return f"it has no room at the moment ({self._error.get('message') or code})"
            return self._error or "no reason given"
        if self._ended or (self._usage_last and self._usages == 1):
            return None
        return self._lost or ("the answer has no end" if self._wrote else None)

    def must_be_whole(self, who: str, key: str = "") -> None:
        """Raises `BrokeOff`, with a sentence for the person, if it is not. Called before a tool call of the answer is given out."""
        if (why := self.why_not_whole()) is not None:
            raise broke_off(who, why, key, has_answer=self._answered)


def _as_json(text: str) -> Any:
    try:
        return json.loads(text) or "no reason given"
    except ValueError:
        return text.strip() or "no reason given"

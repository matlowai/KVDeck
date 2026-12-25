"""The second reader: when the model goes round in circles over bricks, ask once more with the files as plain text.

Now and then a model that reads files from bricks doubts what it has read and copies it out again and again, for minutes.
Normal reading of the same files hardly ever does. `race` watches the thinking. At the sign it asks the same question a second
time without bricks, while the first answer goes on. Whoever ends first is shown, and an answer that has begun always stays.
"""
from __future__ import annotations

import contextlib
import http.client
import re
import socket
import threading
import time
import urllib.request
from collections import deque
from typing import Any, Callable, Iterator, Optional

from kvlink.written_calls import holds_a_call

# The model says that it reads or recalls its prompt again. English only so far: another language is more lines here.
# None may match more than PHRASE_CHARS characters.
RE_READING = (
    r"re-?read",
    r"re-?check",
    r"look(?:ing)? (?:at|again)[^.\n]{0,40}(?:prompt|message|text|content|file|header)",
    r"the (?:prompt|message|human turn|user message|given text|actual text|raw text|file as (?:given|shown))"
    r"[^.\n]{0,25}(?:shows?|says?|reads?|is|has|begins|starts)",
    r"(?:actually|as) (?:given|shown|displayed)",
    r"i (?:recall|remember)",
    r"in the (?:prompt|human message|user message|user's message|message)",
)
PHRASE_CHARS = 100
TIMES, WITHIN = 10, 2_000  # so many phrases within so many tokens
PIECE, RUN = 80, 600  # the same piece of at most 80 characters, over and over for 600 characters and at least 12 times
LOOK_EVERY = 25  # tokens
ANSWER_ROOM = 8_192  # tokens of free memory for the second answer, beside its prompt
NOTE = "Answered from a direct read of your files."

_RE_READING = re.compile("|".join(RE_READING), re.I)
_KEEP = max(RUN, 12 * PIECE) + PHRASE_CHARS


class NoPlace(Exception):
    """The server has no free place, somebody waits, or a second reader is already at work."""


class Sign:
    """Reads the thinking piece by piece and says when it goes round in circles."""

    def __init__(self) -> None:
        self.tokens = 0
        self._new: list[str] = []
        self._text = ""
        self._from = 0  # searched up to here
        self._seen: deque[int] = deque(maxlen=TIMES)

    def feed(self, piece: str) -> str:
        """One token more. Gives back why the second reader should start, or nothing."""
        self.tokens += 1
        self._new.append(piece)
        if self.tokens % LOOK_EVERY:
            return ""
        text = self._text + "".join(self._new)
        self._new.clear()
        sure = max(0, len(text) - PHRASE_CHARS)  # a phrase that begins later may not be complete yet
        while (m := _RE_READING.search(text, self._from)) and m.start() < sure:
            self._seen.append(self.tokens)
            self._from = m.end()
        gone = max(0, len(text) - _KEEP)
        self._from = max(self._from, sure) - gone
        self._text = text = text[gone:]
        if len(self._seen) == TIMES and self._seen[-1] - self._seen[0] <= WITHIN:
            return "re-reading"
        for p in range(1, PIECE + 1):
            n = max(RUN, 12 * p)
            if len(text) >= n and text[-1] == text[-1 - p] and text[p - n:] == text[-n:-p]:
                return "repeats"
        return ""


class SecondReader:
    """One request in a thread of its own, which can be ended at any time, also while the server is still reading."""

    def __init__(self, ask: Callable[["SecondReader"], Iterator[dict[str, Any]]]) -> None:
        self.state = "running"  # then: answered, no answer, no free place, failed, ended
        self.thinking, self.answer = "", ""
        self.done: dict[str, Any] = {}
        self.tokens = 0
        self._over = False
        self._socket: Optional[socket.socket] = None
        self._begun, self._stopped = time.perf_counter(), 0.0
        threading.Thread(target=self._run, args=(ask,), name="second-reader", daemon=True).start()

    def connect(self, req: urllib.request.Request, timeout: float) -> Any:
        reader = self

        class Connection(http.client.HTTPConnection):
            def connect(self) -> None:
                super().connect()
                reader._socket = self.sock
                if reader._over:
                    raise ConnectionAbortedError("not needed any more")

        class Handler(urllib.request.HTTPHandler):
            def http_open(self, req: urllib.request.Request) -> Any:
                return self.do_open(Connection, req)

        return urllib.request.build_opener(Handler).open(req, timeout=timeout)

    def _run(self, ask: Callable[["SecondReader"], Iterator[dict[str, Any]]]) -> None:
        state, thinking, answer, done, calls = "no answer", [], [], {}, False
        try:
            with contextlib.closing(ask(self)) as events:  # type: ignore[type-var]
                for ev in events:
                    if self._over:
                        break
                    kind = ev.get("type")
                    self.tokens += kind in ("think", "content")
                    if kind == "think":
                        thinking.append(str(ev.get("delta") or ""))
                    elif kind == "content":
                        answer.append(str(ev.get("delta") or ""))
                    elif kind == "tool_calls":
                        calls = True
                    elif kind == "done":
                        done = ev
        except NoPlace:
            state = "no free place"
        except Exception:
            state = "failed"  # nobody is told: the first answer goes on
        self.thinking, self.answer, self.done = "".join(thinking), "".join(answer), done
        # Wanting a tool is not an answer. Without the count of its prompt the reply has broken off.
        calls = calls or holds_a_call(self.answer)
        if self.answer.strip() and done.get("prompt_tokens") and not done.get("cutoff") and not calls:
            state = "answered"
        self._stopped = time.perf_counter()
        self.state = "ended" if self._over else state

    def end(self) -> None:
        if self.state != "running":
            return
        self._over = True
        if self._socket is not None:
            with contextlib.suppress(OSError):
                self._socket.shutdown(socket.SHUT_RDWR)

    def numbers(self) -> dict[str, Any]:
        return {
            "state": "ended" if self._over else self.state,
            "tokens": int(self.done.get("completion_tokens") or self.tokens),
            "prompt_tokens": self.done.get("prompt_tokens"),
            "seconds": round((self._stopped or time.perf_counter()) - self._begun, 2),
        }


def race(
    first: Iterator[dict[str, Any]], ask: Callable[[SecondReader], Iterator[dict[str, Any]]], note: dict[str, Any],
) -> Iterator[dict[str, Any]]:
    """The events of `first`, or from some point on those of the second reader if that one has its answer first.

    `note` stays empty if there was no sign. Otherwise it says why the second reader was wanted, who was shown, and what both cost.
    """
    sign, second, answering = Sign(), None, False
    tokens, ttft, begun = 0, None, time.perf_counter()
    try:
        for ev in first:
            if second and not answering and second.state == "answered":
                first.close()  # type: ignore[attr-defined]
                note.update(shown="second", note=NOTE)
                yield {"type": "second_reader", "thinking": second.thinking}
                yield {"type": "content", "delta": second.answer}
                yield {**second.done, "ttft_ms": ttft or second.done.get("ttft_ms")}
                return
            kind = ev.get("type")
            if kind == "think":
                tokens += 1
                if not second and not answering and (why := sign.feed(str(ev.get("delta") or ""))):
                    second = SecondReader(ask)
                    note.update(shown="first", why=why, at_token=tokens)
            elif kind == "tool_calls" or (kind == "content" and str(ev.get("delta") or "").strip()):
                tokens += 1
                answering = True
                if second:
                    second.end()
            elif kind == "ttft":
                ttft = ev.get("ttft_ms")
            elif kind == "done":
                tokens = int(ev.get("completion_tokens") or tokens)
            yield ev
    finally:
        if second:
            second.end()
            note.update(first={"tokens": tokens, "seconds": round(time.perf_counter() - begun, 2)}, second=second.numbers())

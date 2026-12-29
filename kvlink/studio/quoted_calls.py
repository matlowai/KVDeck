"""A tool call that a server has read out of a quotation is text again, in its place in the answer, and nobody runs it.

Most model servers look for tool calls in the text of the model, and many take one that is only quoted for a real one. Seen on December 28, 2026
with Qwen4: asked what a file of notes says, it quoted `<function=run_command>` out of it, the server gave that out as a call, and the agent ran it.
All servers whose calls are made from text go through `chat_stream.ChatStream`, and so through here.

What a call began in is known from the text that the same reply has in front of it (`InCode`). For certain it is a quotation if it begins
    a line in a block between ``` or ~~~ that is open,
    a line that is indented by four or begins with `>`,
    or what stands between backticks.
Models write real calls right behind their last word, without a new line ("    - and then the tests.<tool_call>"), and forget a backtick or the end of
a block. So in a line of code that has words already, a call is a quotation only if the answer goes on behind it: with the closing backtick in the same
line, or elsewhere with anything at all. The text waits for that long. Text behind a call says nothing by itself: of more than 21,000 real calls of Qwen4 none
had any, but other models note something and then answer.

A server can also find a call in the thinking, which it ends there. So right behind thinking the same counts for the thinking, without the second rule.

A call that is quoted as plain text looks like a real one, and only the server knows better: Qwen4 begins its own calls with a single token (all of 14,923) and
writes the ones that it quotes in letters (all of 329). Our build of Flare goes by that and says so in the reply (`BY_TOKEN`). Then
Studio's coding agent reads no call out of its text. The older agent of `kvdeck chat`'s window goes on reading: with stored files Qwen4 writes
most of the calls that it means there in letters (380 of 566, December 28, 2026). Not because the prompt describes their form: that alone did it in 0 of 320.
"""
from __future__ import annotations

import copy
import json
import re
from typing import Any, Iterable, Iterator, Mapping, Optional, Sequence

from kvlink.untagged_calls import _FENCE, _INDENTED, _TICKS, InCode

Event = dict[str, Any]
BY_TOKEN = "kvlink_calls_by_token"  # in the first event of a reply: the server went by the token, and took nothing in the text for a call
ALL = "all"  # the mark `quoted` on the text of such a reply. On a call that was put back it is True
_FRONT = re.compile(r"[ \t>]*")
_BEGINS = re.compile(rf"[ \t>]*(?:{_FENCE.pattern})?")  # also behind the ``` itself: the server has kept the end of that line for itself
_BARE = re.compile(r"[ \t]*(?:`{3,}|~{3,})[ \t]*\r?")  # the end of a block, or the beginning of one inside it
_OPENS = re.compile(r"(?:^|[\s(\[{\"'*_:,;|/>\u2013\u2014-])`+\Z")


def as_text(events: Iterable[Event]) -> Iterator[Event]:
    """The events of a reply in OpenAI's form. A quoted call comes as `content` with the mark `quoted`, for the readers of written calls."""
    reply = _Reply()
    for event in events:
        choice = (event.get("choices") or [{}])[0]
        delta = choice.get("delta") or {}
        if thought := delta.get("reasoning_content") or delta.get("reasoning"):
            yield from reply.thinks(thought)
        text, calls, ends = delta.get("content") or "", [c for c in delta.get("tool_calls") or [] if isinstance(c, dict)], choice.get("finish_reason")
        if not calls and not (reply.waits and (text or ends)) and not (ends and reply.quoted):
            reply.says(text)
            yield event
            continue
        out = [*reply.text(text), *(e for c in calls for e in reply.call(c)), *(reply.end() if ends else ())]
        rest = {k: v for k, v in delta.items() if k not in ("content", "tool_calls")}
        reason = "stop" if ends == "tool_calls" and reply.quoted and not reply.real else ends
        yield {**event, "choices": [{**choice, "delta": rest, "finish_reason": reason}]}
        yield from out
    yield from reply.end()


def no_call_in(event: Event) -> Event:
    """This event of a reply that says `BY_TOKEN`, with its text marked."""
    first, *others = event.get("choices") or [{}]
    delta = first.get("delta") or {}
    return event if not delta.get("content") or delta.get("quoted") else {**event, "choices": [{**first, "delta": {**delta, "quoted": ALL}}, *others]}


class _Reply:
    def __init__(self) -> None:
        self.said: list[str] = []  # not looked at yet: most replies have no call, or nothing in front of it
        self.waits: list[str | list[Mapping[str, Any]]] = []  # the pieces of calls that are not passed on yet, and text behind them
        self.quoted = self.real = False  # whether there was such a call
        self._sure = False  # that those which wait are quoted
        self._code = InCode()
        self._begun: dict[int, tuple[Any, Optional[list[Mapping[str, Any]]]]] = {}  # number of a call: its id, and its pieces if it was not passed on
        self._behind_a_block = False  # those which wait begin right behind the end of one
        self._after_one = False  # nothing has come since the last quoted call
        self._thinks = False  # what was said last is thinking

    def says(self, text: str, thinks: bool = False) -> None:
        if text and thinks is not self._thinks:  # each begins anew
            self._thinks, self._code = thinks, InCode()
            self.said.clear()
        if text:
            self.said.append(text)

    def thinks(self, text: str) -> list[Event]:
        out = self.end()
        self.says(text, True)
        return out

    def text(self, text: str) -> list[Event]:
        if not text:
            return []
        if not self.waits:
            self.says(text)
            return [_event(content=text)]
        self.waits.append(text)
        quoted = self._sure or self._goes_on()
        return [] if quoted is None else self._settle(quoted)

    def call(self, piece: Mapping[str, Any]) -> list[Event]:
        at, name = int(piece.get("index") or 0), piece.get("id")
        if at in self._begun and (not name or name == self._begun[at][0] or not (piece.get("function") or {}).get("name")):  # more of one that has begun. Some servers give each piece a new id
            if (pieces := self._begun[at][1]) is None:
                return [_event(tool_calls=[piece])]
            pieces.append(piece)
            return []
        out = self._settle(True) if self._sure else []
        self._after_one = self._after_one and not self.said
        self._code.feed("".join(self.said))
        self.said.clear()
        line, pieces = self._code.line, [piece]
        self._sure = bool(self._code) and bool((self._code.fence() or _INDENTED.match(line)) and _BEGINS.fullmatch(line) or _OPENS.search(line))
        # A file that has a block itself, quoted in a block: its ``` ends the one around it, and the call begins there. Then the next line is one again.
        self._behind_a_block = not self._code and not self._thinks and bool(_BARE.fullmatch(line) or not line.strip() and _BARE.fullmatch(self._code.before))
        if not (self._code or self._behind_a_block) or self._thinks and not self._sure:
            self.real, self._begun[at] = True, (name, None)
            return [*out, _event(tool_calls=[piece])]
        self._begun[at] = name, pieces
        self.waits.append(pieces)
        return out

    def end(self) -> list[Event]:
        return self._settle(self._sure or bool(self._goes_on(True))) if self.waits else []

    def _goes_on(self, final: bool = False) -> Optional[bool]:
        """Whether the text behind a call says that the call is part of its line. None: it is too early to say."""
        behind = "".join(t for t in self.waits if isinstance(t, str))
        if self._behind_a_block:
            begins = behind.lstrip()[:3]
            return None if not begins or not final and begins in ("`", "``", "~", "~~") else begins in ("```", "~~~")
        if self._code.fence() or _INDENTED.match(self._code.line):
            return bool(behind.strip()) or None
        line, ends, _ = behind.partition("\n")
        code, at = copy.copy(self._code), 0
        code.feed(" ")  # the call stands between: the backtick behind it is not one with the backtick in front of it
        for ticks in _TICKS.finditer(line):
            if ticks.end() == len(behind) and not final:
                return None  # it can grow
            code.feed(line[at : ticks.end()])
            at = ticks.end()
            if not code:
                return True
        return False if ends else None

    def _settle(self, quoted: bool) -> list[Event]:
        """Passes on what waits: calls as text or as calls, and the text between and behind them."""
        out, waits = [], self.waits
        self.waits, self._sure = [], False
        for one in waits:
            if isinstance(one, str):
                self.says(one)
                out.append(_event(content=one))
            elif quoted:
                self.quoted = True
                out.append(_event(content=self._written(one), quoted=True))
            else:
                self.real = True
                out += [_event(tool_calls=[p]) for p in one]
                self._begun = {at: (name, None if pieces is one else pieces) for at, (name, pieces) in self._begun.items()}
        return out

    def _written(self, pieces: Sequence[Mapping[str, Any]]) -> str:
        """The call as Qwen writes it. What it had looked like is not known: the server has kept only its name and its arguments."""
        self._after_one = self._after_one and not self.said
        self._code.feed("".join(self.said))
        self.said.clear()
        parts = [p.get("function") or {} for p in pieces]
        name, raw = ("".join(str(f.get(k) or "") for f in parts) for k in ("name", "arguments"))
        try:
            fields = json.loads(raw or "{}")
        except ValueError:
            fields = None
        inside = [raw] if not isinstance(fields, dict) else [
            f"<parameter={k}>{v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}</parameter>" for k, v in fields.items()
        ]
        text, line = "\n".join([f"<function={name.strip()}>", *inside, "</function>"]), self._code.line
        if self._code.fence() or _INDENTED.match(line) or _BEGINS.fullmatch(line):
            begins = "\n" if self._after_one or _FENCE.match(line) else ""
            front = _FRONT.match(line)[0]  # type: ignore[index]
            text = (begins + text).replace("\n", "\n" + front)
        else:
            text = "".join([f"<function={name.strip()}>", *inside, "</function>"])
        self._code.feed(re.sub("[`~]", " ", text))  # a sign in a command neither ends nor begins the code around it
        self._after_one, self._thinks = True, False  # if it stood in the thinking, what follows goes on there, and comes as text
        return text


def _event(**delta: Any) -> Event:
    return {"choices": [{"index": 0, "delta": delta}]}

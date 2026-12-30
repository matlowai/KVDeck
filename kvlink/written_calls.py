"""Tool calls that a model writes into its answer as text: the one reader for Studio's chat, the coding agent and `kvdeck chat`.

A server that is given `tools` reads the calls itself. The chat does not send them: behind stored files a server leaves its own list
of tools out, so the list would have to stand before the files, and each change of it (another skin, an MCP server, a private
question) would compile all files again. So the chat describes its tools behind the files and reads the calls here. A model that is
asked for one form often writes the one it was trained on, so all of these are read:

    <tool_call>{"name": ..., "arguments": {...}}</tool_call>          what KVDeck asks for; also [tool_call], and a list of calls
    <tool_call><function=NAME><parameter=KEY>VALUE</parameter>...      Qwen, with or without the outer tag
    <tool_call><function NAME>...                                      the same with a blank for the =: only as the end of an answer, for a tool that looks
    <function=NAME>{...}</function>, {"name": ..., "parameters": ...}  Llama, the second only as the whole answer
    <invoke name="NAME"><parameter name="KEY">VALUE</parameter>...     MiniMax, Muse
    <tool_call name="NAME">{...}</tool_call>                          Qwen, now and then
    <tool_call>NAME<arg_key>KEY</arg_key><arg_value>VALUE</arg_value>  GLM
    <tool_call {...}, <function=NAME {...}                             the same with a mark that was not closed
    <tool_call>NAME(KEY="VALUE", KEY=3)                               Qwen, now and then, as the list of tools writes them
    [TOOL_CALLS][{...}], [TOOL_CALLS]NAME[ARGS]{...}                   Mistral
    <|start|>assistant to=NAME<|message|>{...}                         turns addressed to a tool

Markup in code is an example: it stays text and never runs. Code is a Markdown block between ``` or ~~~, a line that is indented by four or
begins with `>`, and what stands between backticks (`untagged_calls.InCode`). But some models put the call itself there (Qwen4 between backticks,
see `fixtures/calls_written_by_qwen4.json`). So one in a ``` block that names a tool which exists, with nothing behind it but more of them, is a
call; so is one alone on its line between backticks if its tool only looks, and one at the very end of an answer, in a code block that was never
closed. A call that cannot be read is not shown and does not run. It is in `errors`, so that the model can be told.
"""
from __future__ import annotations

import ast
import itertools
import json
import os
import re
from typing import Any, Callable, Collection, Iterator, Mapping, Optional, Sequence

from kvlink.untagged_calls import LOOKS, InCode, Untagged, does_it_now, only_begins, without_code

NOTES = frozenset(("kv.update_memory", "kv.commit_turn", "kv_w0_pin", "kv_w0_unpin"))  # tools that only note what the model says
MOST_CALLS = 100  # against a reply that goes round in circles; the model is told what did not run
FORM = 'Write it exactly as <tool_call>{"name": "...", "arguments": {...}}</tool_call>.'
BROKEN_OFF = "it breaks off before its end"
OWN_FORM = "it is in a form that is not known here"
MADE_UP = "it is in a form that is not known here, and what stood behind it as a result was written by you: nothing was run and nothing was read"
NOT_DONE = "it says that you will do something now, or holds a command as text, and has no tool call"
NOT_TAKEN_BACK = "it says that you take a change back, and no tool was called, so every file is as it was"
ONLY_SAID = "you wrote that you will look something up, and then ended without a tool call"
ANEW = "it wrote its tool call as text, so nothing ran, and KVDeck asked the same thing anew"
EMPTY = "your last reply held nothing but thoughts"
IN_THINKING = "it stands in your thinking, and the answer behind it is empty"
TOOLS_OFF = "(The model asked for a tool. Tools are off for this question, so nothing was run.)"
NOT_SHOWN = "(A tool call came through malformed and was not run.)"

_NS = r"(?:[\w-]{1,24}:)?"  # some makers put a name before their tags
_OPEN = re.compile(rf"<tool_call(?:\s*>|\s+(?=\{{)|\s+(?!name\b)\w+\s*=\s*\"[\w.\-]+\"\s*>)|\[tool_call\]|\[TOOL_CALLS\]|<\|python_tag\|>|<{_NS}(?:function_calls|tool_call)>")
_AGAIN = re.compile(rf"\s*(?:<?tool_call>|<{_NS}(?:function_calls|tool_call)>|<\|message\|>)")
_FUNCTION = re.compile(rf"<{_NS}(?:function\s*=\s*\"?([\w.\-]+)\"?|(?:invoke|tool_call)\s+name\s*=\s*\"([^\"<>]+)\"[^<>]*)\s*>")
_WITH_A_BLANK = re.compile(rf"<{_NS}function\s+([\w.\-]+)\s*>")  # prose writes it so too, `<function name>`, so `_opened` does not know it
_FUNCTION_OPEN = re.compile(rf"<{_NS}function\s*=\s*\"?([\w.\-]+)\"?\s+(?=\{{)")  # `>` was forgotten
_FUNCTION_MIXED_UP = re.compile(rf"<{_NS}function\s*=\s*\"?([\w.\-]+)\"?\s*[^\s\w.\->\"]")  # `<function=read(path*: "a.md")`
_FUNCTION_END = re.compile(rf"</{_NS}(?:function|invoke)>")
_PARAMETER = re.compile(rf"<{_NS}parameter(?:\s*=\s*\"?([\w.\-]+)\"?|\s+name\s*=\s*\"([^\"<>]+)\"[^<>]*)\s*>")
_PARAMETER_END = re.compile(rf"</{_NS}parameter>")
_CALL_END = re.compile(rf"</{_NS}(?:tool_call|function_calls)>|\[/tool_call\]|<\|eom\|>|<\uff5ctool\u2581calls\u2581end\uff5c>")
_BEHIND_A_CALL = re.compile(rf"\s*(?:{_CALL_END.pattern}|{_FUNCTION_END.pattern}|{_PARAMETER_END.pattern})")
_UNKNOWN_FORM = re.compile(r"<\|tool_calls?(?:_\w+)?\|>|<\uff5ctool\u2581calls?\u2581begin\uff5c>")
_GLM = re.compile(r"([\w.\-]+)\s*((?:<arg_key>.*?</arg_key>\s*<arg_value>.*?</arg_value>\s*)*)</tool_call>", re.S)
_GLM_PAIR = re.compile(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.S)
_MISTRAL = re.compile(r"([\w.\-]+)\s*(?:\[ARGS\])?\s*(?=\{)")
_PYTHON = re.compile(r"""([\w.\-]+)\(((?:[^()"']|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')*)\)""")
_PYTHON_BEGINS = re.compile(r"([\w.\-]+)\(")
_TOKEN = re.compile(r"<\|([A-Za-z_]{1,32})\|>")
_ADDRESSED = "assistant to="
_HEADER = re.compile(r"(<\|start\|>\s*)?assistant(?:\s+to=([\w.\-]+))?\s*<\|message\|>")
_NOT_A_TOOL = ("final", "all", "user", "self")
_QUOTE = re.compile(r"```[\w-]*[ \t]*\r?\n\s*|`(?!`)[ \t]*")  # a code block or a code span that begins
_PART_OF_A_QUOTE = re.compile(r"`{1,3}[\w-]{0,20}[ \t]*\r?")
_LINE_WITH_A_QUOTE = re.compile(r"^[ \t]*(?=`)", re.M)
_BARE = re.compile(r'\{\s*"(?:type|name|function|tool)"\s*:')
_BARE_NAME = re.compile(r'"(?:name|tool)"\s*:\s*"([^"]*)"')
_BEGINNINGS = ("<tool_call>", "</tool_call>", "[tool_call]", "[/tool_call]", "[TOOL_CALLS]", "<function=", "<invoke name=", "<tool_call name=", "<function_calls>", "<arg_key>")
_PART_OF_A_TAG = re.compile(rf"</?{_NS}[\w-]*(?:\s*=[^<>\n]*|\s[^<>\n]*)?")
_MAY_BEGIN = re.compile(r"<(?:[|/\w\uff5c]|\Z)|\[(?:/?[tT]|/?\Z)|assistant to=")  # quick, for texts full of brackets
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")

# A call in a form of the model's own. Every form is another one, so this asks for no form, only for the place of the name:
# `<NAME>`, `[NAME {...}]`, `<tool_call NAME>`, `<tool_use>{"name": "NAME"`, `<multitool_call><tool_name>NAME`, `[{"name": "NAME"`.
_LINE_BEGINS = re.compile(r"^[ \t]*(?=[<\[{])", re.M)
_NAME = r"[\"']?([A-Za-z][\w.\-]*)[\"']?"
_NAME_IS_A_MARK = re.compile(rf"[<\[]\s*{_NAME}\s*(?=[>{{(\[]|\s[\w-]+=)")
_NAME_IN_A_MARK = re.compile(rf"(?:<[^<>\n]{{1,60}}>\s*)*<[\w-]*(?:tool|call|invoke|function)[\w-]*[\s=]+(?:name=|code=)?{_NAME}[^<>\n]*>?")
_NAME_BEHIND_A_KEY = re.compile(r"(?:\"(?:name|tool|tool_name|function)\"\s*:\s*\"|<(?:tool_name|name|function)>\s*)([\w.\-]+)")
_ARGUMENTS = re.compile(r"\"(?:arguments|args|parameters|params|input)\"\s*:")
_NAME_COMES = 240  # signs from the beginning of the markup; the farthest name of the real ones stood at 45
_WORDS_BETWEEN = 3  # so many words outside quotes, marks and values may be left over in markup; more is a sentence
_A_RESULT = re.compile(r"<[\w-]*(?:response|results?|output)\b|\"(?:type|role)\"\s*:\s*\"(?:text|tool_result|tool_reference|tool)\"", re.I)
_RESULTS_BEGIN = re.compile(r"[>\]}][ \t]*\n\s*(?:\*\*|#+ *|\()?(?:tool )?(?:results?|outputs?|response|returned|ergebnis(?:se)?)\b[^\n]{0,40}\n", re.I)

_QUOTED = "\ufdd0"  # stands for a letter that nobody may read. It is no sign of any writing, so no text has it

Wants = Callable[[str, str], Optional[str]]


class _More(Exception):
    """Cannot be decided before more text has come. `until`: nothing changes before one of these is in it."""

    def __init__(self, until: Sequence[str] = ()) -> None:
        super().__init__()
        self.until = tuple(until)


class _Unreadable(Exception):
    """Meant as a call. `end`: where it is over, if that is known."""

    def __init__(self, why: str, end: Optional[int] = None) -> None:
        super().__init__(why)
        self.end = end


def _value(raw: str, want: Optional[str]) -> Any:
    """A value between tags. `want`: its type as the tool declares it. Without one, only what cannot be anything else is not a string."""
    raw = raw[1:] if raw.startswith("\n") else raw
    raw = raw[:-1] if raw.endswith("\n") else raw
    text = raw.strip()
    if want == "string" or not text:
        return raw
    if want == "boolean" and text.lower() in ("true", "false"):
        return text.lower() == "true"
    if want or text in ("true", "false", "null") or text[0] in '[{"' or _NUMBER.fullmatch(text):
        try:
            return json.loads(text, strict=False)
        except ValueError:
            pass
    return raw


def _from_object(obj: Any, to: Optional[str]) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise _Unreadable("it must be a JSON object")
    if isinstance(obj.get("function"), dict):
        obj = obj["function"]
    name = obj.get("name") or obj.get("tool")
    key = next((k for k in ("arguments", "args", "parameters", "params") if k in obj), None)
    if name and isinstance(name, str) and (key or to is None):
        args = obj.get(key) if key else None
    elif to is not None:
        name, args = to, obj
    else:
        raise _Unreadable("it has no name")
    if isinstance(args, str) and args.strip():
        try:
            args = json.loads(args, strict=False)
        except ValueError:
            pass
    args = {} if args in (None, "") else args
    if not isinstance(args, dict):
        raise _Unreadable(f"the arguments of {name} must be a JSON object")
    return {"name": name.strip(), "arguments": args}


def _names_a_tool(head: str, known: Callable[[str], bool]) -> bool:
    if re.match(r"\[[^\]\n]*\]\(", head):
        return False  # a link
    of_a_tool = head[0] in "[{" or re.match(r"<[^<>\n]*(?:tool|call|invoke|function)", head)  # another mark can hold a name too
    if re.match(r"\[?\s*\{", head) and not _ARGUMENTS.search(head):
        return False  # an object with a name, such as a package
    found = (_NAME_IS_A_MARK.match(head), _NAME_IN_A_MARK.match(head), _NAME_BEHIND_A_KEY.search(head) if of_a_tool else None)
    return any(m and known(m.group(1).strip(".-")) for m in found)


def _only_markup(text: str, known: Callable[[str], bool]) -> bool:
    """No sentence stands between the pieces. Also for a beginning: what is open at the end counts as closed."""
    text = re.sub(r'"(?:\\.|[^"\\])*(?:"|\\?\Z)', "", text, flags=re.S)
    text = re.sub(r"<(?:parameter|arg)\b[^<>]*>[^<>]*", "", text)  # its end mark is not always there
    text = re.sub(r"<([\w.:-]+)[^<>]*>[^<>]*(?:</\1[^<>]*>|</?[\w.:-]*\Z|\Z)", "", text)
    text = re.sub(r"<[^<>\n]*(?:>|\Z)", "", text)
    words = re.sub(r"[\[\]{}(),:=|/\s]+|\b(?:true|false|null|\d[\d.]*)\b", " ", text).split()
    return sum(not known(x.strip(".-")) for x in words) <= _WORDS_BETWEEN


def _wrote_its_result(text: str, known: Callable[[str], bool]) -> bool:
    """Behind the markup comes a line such as "Results:", and then what the model thinks that the tool would say."""
    m = _RESULTS_BEGIN.search(text)
    return bool(m) and _only_markup(text[: m.start() + 1], known)


class _OwnForms:
    """Holds back text that begins as a call in a form of the model's own does, until it is clear whether it goes on to the end that way.

    Then nobody reads markup, or a "result" that the model has written itself. Other text passes at once."""

    def __init__(self, known: Callable[[str], bool]) -> None:
        self._known, self._held, self._sure, self._looked = known, "", False, 0
        self._code = InCode()

    def _let_through(self, n: int) -> str:
        out, self._held = self._held[:n], self._held[n:]
        self._sure = False
        self._code.feed(out)
        return out

    def feed(self, text: str, final: bool = False) -> str:
        self._held += text
        out = ""
        while self._held:
            if self._sure:
                if not final and len(self._held) - self._looked < 200:
                    break  # not after every token
                self._looked = len(self._held)
                if _only_markup(self._held, self._known) or _wrote_its_result(self._held, self._known):
                    break
                out += self._let_through(len(self._held))
                break
            line_begins = not self._code.line.strip(" \t")
            m = next((m for m in _LINE_BEGINS.finditer(self._held) if m.start() or line_begins), None)
            if m is None:
                last = self._held.rpartition("\n")
                spaces = 0 if final or last[2].strip(" \t") or not (last[1] or line_begins) else len(last[2])
                out += self._let_through(len(self._held) - spaces)
                break
            out += self._let_through(m.end())
            if not self._code and _names_a_tool(self._held[:_NAME_COMES], self._known):
                self._sure, self._looked = True, 0
            elif not final and not self._code and len(self._held) < _NAME_COMES and _only_markup(self._held, self._known):
                break  # the name may still come
            else:
                out += self._let_through(1)
        return out

    def end(self) -> tuple[str, Optional[str]]:
        """(text that is one after all, what is wrong with the call that is held)."""
        out = self.feed("", final=True)
        held, self._held = self._held, ""
        if not held.strip():
            return out + held, None
        if _wrote_its_result(held, self._known):
            return out, MADE_UP
        if held.rstrip().rstrip("`").rstrip()[-1:] not in tuple(">]}"):
            return out + held, None
        pieces = re.split(r"\n\s*\n(?=[<\[{])", held)
        made_up = _A_RESULT.search(held) or any(not p.startswith("</") and not _names_a_tool(p[:_NAME_COMES], self._known) for p in pieces[1:])
        return out, MADE_UP if made_up else OWN_FORM


class WrittenCalls:
    """Splits an answer, as it comes in, into the text for the person and the tool calls.

    `known`: whether a tool of this name exists. Needed only where nothing but the name says that something is a call.
    `wants`: the declared type of a parameter ("string", "integer", ...), for the forms that write values without quotes.
    `own_forms`: an answer that ends in a call of the model's own form is not shown and stands in `errors`. "once_more": it was asked
    for again already, so it may be meant as it stands and is shown, but never a result that the model has written itself.
    `ends_behind_a_call`: the first text behind a call ends the answer: `ended_at` says where, and nothing behind it is shown or read. The
    result is not there yet, so the model can only make it up (`<function_results>...`, "### TOOL RESULT", and then the next call, which
    rests on it). Calls right behind each other stay. Behind a call that only notes something (`NOTES`) stands the answer itself (72 recorded
    cases, mostly "OK."): that is no result, and it stays.
    """

    def __init__(
        self, known: Optional[Callable[[str], bool]] = None, wants: Optional[Wants] = None, own_forms: str = "", ends_behind_a_call: bool = False,
    ) -> None:
        self._untagged = Untagged(known, wants or (lambda tool, key: None), own_forms == "once_more") if known and ends_behind_a_call else None
        self._call_at: Optional[int] = None  # characters of the text in front of the first call with a mark whose result matters
        self._noted_at: list[int] = []  # and in front of each call before it
        self._behind_a_mark = False
        self._ends, self._fed = ends_behind_a_call, 0
        self.ended_at: Optional[int] = None  # characters of the answer up to there
        self._own, self._own_forms = _OwnForms(known) if known and own_forms else None, own_forms
        self._quotes: list[str] = []
        self._not_read = 0  # characters in them
        self._put_back: Iterator[str] = iter(())
        self.calls: list[dict[str, Any]] = []
        self.errors: list[str] = []
        self.not_kept = 0  # calls after the most that one reply may have
        self._known, self._wants = known or (lambda name: False), wants or (lambda tool, key: None)
        self._buf = self._out = ""
        self._code = InCode()  # of what the person has so far
        self._quote = False  # all of this is the inside of a code block
        self._mode = "text"  # text | after (a call) | skip (the rest of one that cannot be read)
        self._beginning = True  # nothing but the answer's first characters can make a whole answer one call
        self._until: tuple[str, ...] = ()
        self._braces: Optional[tuple[int, int, int, bool, bool]] = None

    def quote(self, text: str) -> str:
        """`feed` for text that is only shown, and nobody reads it: a call that a server has read out of a quotation, or a whole reply whose
        server says that no call is in its text (`studio.quoted_calls`)."""
        self._quotes.append(text)
        self._not_read += len(text)
        self._put_back = itertools.chain(self._put_back, text)
        return self.feed(_QUOTED * len(text))

    def as_read(self, reply: str) -> str:
        """A reply for whoever looks for calls in it after this reader: as long as it is, without the letters of what was quoted."""
        if self.only_shown:
            return _QUOTED * len(reply)
        for text in self._quotes:
            reply = reply.replace(text, _QUOTED * len(text))
        return reply

    @property
    def only_shown(self) -> bool:
        """Nothing in this reply is for a reader: its server has given out the calls."""
        return 0 < self._not_read == self._fed

    def words_of(self, reply: str) -> str:
        """A reply without the calls in it."""
        return (reply if self.only_shown else read_reply(reply)[2]).strip()

    def _with_quotes(self, shown: str) -> str:
        return "".join(next(self._put_back, c) if c == _QUOTED else c for c in shown) if self._quotes else shown

    def feed(self, delta: str) -> str:
        return self._with_quotes(self._feed(delta))

    def _feed(self, delta: str) -> str:
        if self.ended_at is not None:
            return ""
        seen = max(0, len(self._buf) - 24)
        self._buf += delta
        self._fed += len(delta)
        if self._until and not any(u in self._buf[seen:] for u in self._until):
            return ""
        shown = self._without_untagged(self._run(False))
        return self._own.feed(shown) if self._own and shown else shown

    def _without_untagged(self, shown: str, final: bool = False) -> str:
        """Text without a call that has no mark (see `untagged_calls`). It ends the answer like any other. Behind one with a mark nobody looks."""
        if not self._untagged or not self._untagged.over and self._behind_a_mark:
            return shown
        before = shown if self._call_at is None else shown[: max(0, self._call_at - len(self._out) + len(shown))]
        out = self._untagged.feed(before, final)
        if self._untagged.over:
            noted = self.calls[: sum(at <= self._untagged.passed for at in self._noted_at)]
            self.calls = noted + ([self._untagged.call] if self._untagged.call else [])
            self.errors = [] if self._untagged.call else [MADE_UP if self._untagged.behind.strip() else OWN_FORM]
            self.ended_at, self._buf = self._fed, ""
        elif self._call_at is not None:
            self._behind_a_mark = True
            out += self._untagged.let_go() + shown[len(before) :]
        return out

    @property
    def without_a_mark(self) -> bool:
        """The call that ended the answer had no mark: it stands in `calls` or, if the model has to write it properly first, in `errors`."""
        return self._untagged is not None and self._untagged.over

    def flush(self) -> str:
        return self._with_quotes(self._flush())

    def _flush(self) -> str:
        shown = "" if self._untagged and self._untagged.over else self._without_untagged(self._run(True), True)
        if not self._own:
            return shown
        shown = self._own.feed(shown)
        held = self._own._held
        rest, why = self._own.end()
        if why == OWN_FORM and self._own_forms == "once_more":
            return shown + rest + held[len(rest) :]
        if why:
            self.errors.append(why)
        return shown + rest

    def _run(self, final: bool) -> str:
        start = len(self._out)
        self._until = ()
        while self._buf:
            try:
                self._step(final)
            except _More as more:
                self._until = more.until
                break
        return self._out[start:]

    def _take(self, n: int, *, show: bool = False) -> None:
        piece, self._buf = self._buf[:n], self._buf[n:]
        self._braces = None
        if show and self._ends and self._call_at is not None and piece.strip():
            self.ended_at, self._buf = self._fed - len(self._buf) - len(piece.lstrip()), ""
            return
        if show:
            self._out += piece
            self._code.feed(piece)
            self._beginning = self._beginning and not piece.strip()

    def _step(self, final: bool) -> None:
        """Takes what can be decided now out of the buffer, or raises `_More`."""
        if self._mode == "after":
            return self._after(final)
        if self._mode == "skip":
            return self._skip(final)
        if self._beginning and self._whole_answer(final):
            return None
        quote = self._next_quote()
        if quote == 0:
            if self._code or not self._quoted(final):
                self._take(len(self._buf) - len(self._buf.lstrip("`")), show=True)
            return None
        at = min((i for i in (*map(self._buf.find, ("<", "[", _ADDRESSED)), quote) if i >= 0), default=-1)
        if at < 0:
            keep = 0 if final else next((n for n in range(len(_ADDRESSED) - 1, 0, -1) if self._buf.endswith(_ADDRESSED[:n])), 0)
            self._take(len(self._buf) - keep, show=True)
            if self._buf:
                raise _More
            return None
        if at:
            return self._take(at, show=True)
        if not self._code.line and (fence := self._code.fence()):
            if not final and ("<tool_call".startswith(self._buf) or re.fullmatch(r"<tool_call\s*", self._buf)):
                raise _More
            if _OPEN.match(self._buf) and self._behind_a_block_left_open(fence, final):
                return None
        if not _MAY_BEGIN.match(self._buf) or self._code:
            return self._take(1, show=True)
        try:
            begun = self._opened()
            if begun is None:
                return self._take(1, show=True)
            n, to, sure = begun
            if n and to is None and not sure:  # a mark that says nothing to the person
                return self._take(n)
            found = self._body(n, to, final, sure)
        except _More:
            if not final:
                raise
            if self._is_a_call_that_begins():
                self._note(BROKEN_OFF)
                return self._take(len(self._buf))
            # The first characters of a mark that did not come any more. One or two of them can be ordinary text.
            cut = self._buf.startswith("<|") or len(self._buf) > 2 and any(b.startswith(self._buf) for b in _BEGINNINGS)
            return self._take(len(self._buf), show=not cut)
        except _Unreadable as exc:
            self._note(str(exc))
            self._mode = "after" if exc.end else "skip"
            mark = _OPEN.match(self._buf)
            return self._take(exc.end or (mark.end() if mark else 1))
        if found is None:
            return self._take(1, show=True)
        end, calls = found
        self._keep(calls)
        self._take(end)
        self._mode, self._beginning = "after", False

    def _inside(self, text: str) -> tuple["WrittenCalls", bool]:
        """A reader of what stands in a code block, and whether that is nothing but calls of tools that exist."""
        reader = WrittenCalls(self._known, self._wants)
        reader._quote = True
        shown = reader.feed(text) + reader.flush()
        return reader, not shown.strip() and all(self._known(c["name"]) for c in reader.calls)

    def _behind_a_block_left_open(self, fence: str, final: bool) -> bool:
        """A call on a line of its own, in a code block that never ends: the model has forgotten to close the block, and the call is meant.
        With the end of the block behind it, it is an example."""
        if f"\n{fence}" in self._buf:
            return False
        if not final:
            raise _More((fence,))
        reader, only_calls = self._inside(self._buf)
        if not only_calls or reader.errors or not reader.calls:
            return False
        self._keep(reader.calls)
        self._take(len(self._buf))
        self._mode, self._beginning = "after", False
        return True

    def _next_quote(self) -> int:
        """Where the next line begins whose first sign is a backtick, or -1. 0: the buffer begins with that sign."""
        for m in _LINE_WITH_A_QUOTE.finditer(self._buf):
            if m.start() or not self._code.line.strip():
                return m.start() or m.end()
        return -1

    def _quoted(self, final: bool) -> bool:
        """The buffer begins with a backtick. Takes calls in a code block or between backticks that end the answer. False: it is ordinary text."""
        buf, at, calls, errors = self._buf, 0, [], []
        while True:
            mark = _QUOTE.match(buf, at)
            if not final and (_PART_OF_A_QUOTE.fullmatch(buf, at) or mark and mark.end() >= len(buf)):
                raise _More
            if not mark:
                return False
            inside = buf[mark.end() :]
            if not final and self._may_open(inside):
                raise _More
            named = _BARE_NAME.search(inside) if _BARE.match(inside) else None
            if not (named and self._known(named.group(1)) or _OPEN.match(inside)):
                return False
            ticks = re.match("`+", mark.group(0)).group(0)  # type: ignore[union-attr]
            closing = "\n" + ticks if "\n" in mark.group(0) else ticks
            end = inside.find(closing)
            if end < 0 and not final:
                raise _More((ticks,))
            reader, only_calls = self._inside(inside[: end if end >= 0 else len(inside)])
            if not only_calls or not reader.calls and end >= 0:
                return False
            if closing == ticks and ("\n" in inside[: max(end, 0)] or any(c["name"] not in LOOKS for c in reader.calls)):
                return False  # the real ones stood on one line, and all of them only looked
            calls, errors = calls + reader.calls, errors + reader.errors
            behind = inside[end + len(closing) :] if end >= 0 else ""
            at = len(buf) - len(behind.lstrip())
            if at >= len(buf):
                if not final:
                    raise _More
                break
            if buf[at] != "`":
                self._take(at, show=True)
                return True
        self._keep(calls)
        self.errors += errors
        self._take(at)
        self._mode, self._beginning = "after", False
        return True

    def _keep(self, calls: Sequence[dict[str, Any]]) -> None:
        if self._call_at is None and not all(c["name"] in NOTES for c in calls):
            self._call_at = len(self._out)
        elif self._call_at is None:
            self._noted_at += [len(self._out)] * len(calls)
        room = MOST_CALLS - len(self.calls)
        self.calls += calls[:room]
        self.not_kept += max(0, len(calls) - room)

    def _note(self, why: str) -> None:
        self._beginning = False
        self.errors.append(why)

    def _is_a_call_that_begins(self) -> bool:
        head = _HEADER.match(self._buf)
        return bool(_OPEN.match(self._buf) or _FUNCTION.match(self._buf) or head and head.group(2))

    # What stands at the beginning of the buffer

    def _opened(self) -> Optional[tuple[int, Optional[str], bool]]:
        """(length of the mark, tool that a turn is addressed to, whether a call must follow), or None for ordinary text."""
        buf = self._buf
        if buf.startswith((_ADDRESSED, "<|start|>")):
            head = _HEADER.match(buf)
            if head:
                to = head.group(2)
                return head.end(), None if to in (None, *_NOT_A_TOOL) else to.removeprefix("functions."), to not in (None, *_NOT_A_TOOL)
            if len(buf) < 160 and "<|message|>" not in buf and not (buf.startswith(_ADDRESSED) and "\n" in buf):
                raise _More
            return None if buf.startswith(_ADDRESSED) else (len("<|start|>"), None, False)
        if _UNKNOWN_FORM.match(buf):
            raise _Unreadable("its form is not known here")
        if m := _OPEN.match(buf):
            return m.end(), None, True
        if _FUNCTION.match(buf):
            return 0, None, False
        if m := _FUNCTION_OPEN.match(buf):
            return m.end(), m.group(1), True
        if re.fullmatch(r"<tool_call\s*", buf):
            raise _More
        if m := _BEHIND_A_CALL.match(buf):
            return m.end(), None, False
        if m := _TOKEN.match(buf):
            return m.end(), None, False
        if any(b.startswith(buf) for b in _BEGINNINGS) or re.fullmatch(rf"<\|[A-Za-z_]{{0,32}}\|?|<\uff5c[^\s<>]{{0,24}}|</?{_NS}\w{{0,24}}|<{_NS}function\s*=[\w.\-\"\s]{{0,80}}|<{_NS}(?:invoke|tool_call)\s[^<>\n]{{0,80}}", buf):
            raise _More
        return None

    def _body(self, at: int, to: Optional[str], final: bool, sure: bool) -> Optional[tuple[int, list[dict[str, Any]]]]:
        """The call that begins at `at`: (its end, the calls). None: it was only spoken of. `sure`: a mark for calls stands before it."""
        buf = self._buf
        while m := _AGAIN.match(buf, at):
            at = m.end()
        at += len(buf[at:]) - len(buf[at:].lstrip())
        rest = buf[at : at + 200]
        if not rest or any(b.startswith(rest) for b in (*_BEGINNINGS, "tool_call>", "<|message|>")):
            raise _More
        if rest[0] == "{" or re.match(r"\[\s*(\{|$)", rest):
            return self._json(at, to, final)
        if _FUNCTION.match(buf, at):
            return self._tags(at, final, sure)
        if (m := _WITH_A_BLANK.match(buf, at)) and not self._quote and not self._code.line and m[1] in LOOKS and self._known(m[1]):
            try:
                found = self._tags(at, final, sure, m)
            except (_Unreadable, _More):
                if not final:
                    raise _More from None
                return None
            end = found[0] if found else at
            while m := _BEHIND_A_CALL.match(buf, end):
                end = m.end()
            behind = buf[end:].lstrip()
            if not final and any(b.startswith(behind) for b in _BEGINNINGS):
                raise _More
            return None if behind and not _OPEN.match(behind) else found
        if m := _FUNCTION_OPEN.match(buf, at):
            return self._json(m.end(), m.group(1), final)
        if re.fullmatch(rf"<{_NS}(?:function|invoke|tool_call\s)[^<>]*|<[\w-]*:?\w*", rest):
            raise _More
        if sure and (m := _FUNCTION_MIXED_UP.match(buf, at)) and self._known(m.group(1)):
            raise _Unreadable("the name and the fields are mixed up in its tag")
        if buf.startswith("[TOOL_CALLS]") and (m := _MISTRAL.match(buf, at)):
            return self._json(m.end(), m.group(1), final)
        if buf.startswith("<tool_call>") and (m := re.match(r"([\w.\-]+)\s*(<arg_key>|</tool_call>|(?:<[\w/]*)?$)", rest)):
            if whole := _GLM.match(buf, at):
                name, pairs = whole.group(1), _GLM_PAIR.findall(whole.group(2))
                if not pairs and not self._known(name):
                    return None
                return whole.end(), [{"name": name, "arguments": {k.strip(): _value(v, self._wants(name, k.strip())) for k, v in pairs}}]
            if final and m.group(2) == "":
                return None
            raise _More(("</tool_call>",) if m.group(2) == "<arg_key>" else ())
        if buf.startswith("<tool_call") and (m := _PYTHON_BEGINS.match(buf, at)) and self._known(m.group(1)):
            return self._python(at, m.group(1), final)
        if to or buf.startswith(("[TOOL_CALLS]", "<|python_tag|>")):
            if buf.startswith("[TOOL_CALLS]") and re.fullmatch(r"[\w.\-]*(?:\[\w*\]?)?\s*", rest):
                raise _More
            raise _Unreadable("what stands in it is neither JSON nor tags")
        if sure and re.match(r'[^\s{<]{1,40}\s{0,2}(?:\{\s*"name"|<function=)', rest):
            raise _Unreadable("something stands between its tag and its JSON")
        return None

    # The forms

    def _python(self, at: int, name: str, final: bool) -> tuple[int, list[dict[str, Any]]]:
        whole = _PYTHON.match(self._buf, at)
        if whole is None:
            if final:
                raise _Unreadable(BROKEN_OFF)
            raise _More((")",))
        try:
            call = ast.parse(f"f({whole.group(2)})", mode="eval").body
            if not isinstance(call, ast.Call) or call.args or not all(k.arg for k in call.keywords):
                raise ValueError
            words = {"true": True, "false": False, "null": None}
            args = {str(k.arg): words[k.value.id] if isinstance(k.value, ast.Name) else ast.literal_eval(k.value) for k in call.keywords}
        except (ValueError, SyntaxError, KeyError, RecursionError, MemoryError):
            raise _Unreadable(f"the arguments of {name} cannot be read", whole.end()) from None
        return whole.end(), [{"name": name, "arguments": args}]

    def _json(self, at: int, to: Optional[str], final: bool) -> Optional[tuple[int, list[dict[str, Any]]]]:
        end, in_string = self._closing_brace(at)
        if end is None:
            if mended := self._mended(at, final):
                return mended
            if not final:
                raise _More
            raise _Unreadable(BROKEN_OFF, len(self._buf) if in_string or not _CALL_END.search(self._buf, at) else None)
        raw = self._buf[at:end]
        try:
            obj = json.loads(raw, strict=False)
        except ValueError as exc:
            if to is None and '"name"' not in raw:
                return None  # `<tool_call>{...}` as an example
            raise _Unreadable(f"its JSON cannot be read ({getattr(exc, 'msg', exc)}, near: {raw[max(0, getattr(exc, 'pos', 0) - 40) :][:80]!r})", end)
        try:
            return end, [_from_object(o, None if to == "tool_call" else to) for o in (obj if isinstance(obj, list) else [obj])]
        except _Unreadable as exc:
            raise _Unreadable(str(exc), end) from None

    def _mended(self, at: int, final: bool) -> Optional[tuple[int, list[dict[str, Any]]]]:
        """A whole call that lacks only its last signs: `{"name": ..., "arguments": {...}` or `... "command": "ls</tool_call>`.

        Of 28 calls of Qwen4 that could not be read, 26 were so (Dec 26), and three in a row ended the work. A text that is not closed
        counts only as a command and with the closing mark behind it: a file that is written must not end where a quote was forgotten."""
        buf, (_, i, depth, in_string, escaped) = self._buf, self._braces or (0, 0, 0, False, True)
        if in_string:
            mark = re.search(r"</[\w:]*tool_call>\s*\Z", buf[max(at, i - 60) :]) if final and not escaped else None
            if not mark or len(_OPEN.findall(buf, at)):
                return None
            end = len(buf) - len(mark.group())
            if buf[at:end].rstrip().endswith(("`", "}")):  # another sign stands where the quote should be: is it part of the command?
                return None
            closing = '"' + "}" * depth
        else:
            if i < len(buf) and not (_CALL_END.match(buf, i) or _OPEN.match(buf, i)) or i == len(buf) and not final:
                return None
            end, closing = i, "}" * depth
        if not 1 <= depth <= 2 or not in_string and (depth != 1 or not buf[at:end].rstrip().endswith("}")):
            return None
        try:
            call = _from_object(json.loads(buf[at:end] + closing, strict=False), None)
        except (ValueError, _Unreadable):
            return None
        if not self._known(call["name"]) or not call["arguments"] or in_string and list(call["arguments"])[-1] != "command":
            return None
        return end, [call]

    def _closing_brace(self, at: int) -> tuple[Optional[int], bool]:
        """The index behind the JSON value that begins at `at`, and whether the text ends inside a string. Goes on where it was."""
        begun, i, depth, in_string, escaped = self._braces if self._braces and self._braces[0] == at else (at, at, 0, False, False)
        buf = self._buf
        while i < len(buf):
            ch = buf[i]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
            elif ch == '"':
                in_string = True
            elif ch == "<":  # never in JSON: the value ends here without its last brace
                break
            elif ch in "{[":
                depth += 1
            elif ch in "}]":
                depth -= 1
                if depth <= 0:
                    return i + 1, False
            i += 1
        self._braces = (begun, i, depth, in_string, escaped)
        return None, in_string

    def _tags(self, at: int, final: bool, sure: bool, tag: Optional["re.Match[str]"] = None) -> Optional[tuple[int, list[dict[str, Any]]]]:
        buf = self._buf
        m = tag or _FUNCTION.match(buf, at)
        name, args = (m.group(1) or m.group(2)).strip(), {}
        at, whole_tag = m.end(), "tool_call" in m.group(0)[:36]
        first = True
        while True:
            at += len(buf[at:]) - len(buf[at:].lstrip())
            if at >= len(buf):
                raise _More
            if m := _FUNCTION_END.match(buf, at):
                return m.end(), [{"name": name, "arguments": args}]
            if (not first or whole_tag) and _CALL_END.match(buf, at):  # all its values are whole, only the inner end is missing
                return at, [{"name": name, "arguments": args}]
            if m := _PARAMETER.match(buf, at):
                key, begin = (m.group(1) or m.group(2)).strip(), m.end()
                if key in args:  # nobody knows which one is meant
                    raise _Unreadable(f"the parameter {key} of {name} is written twice")
                end, at = self._value_end(begin, final)
                args[key], first = _value(buf[begin:end], self._wants(name, key)), False
                continue
            if first and buf[at] == "{":
                end, _ = self._closing_brace(at)
                if end is None:
                    raise _More
                try:
                    args = json.loads(buf[at:end], strict=False)
                except ValueError as exc:
                    raise _Unreadable(f"the arguments of {name} cannot be read ({getattr(exc, 'msg', exc)})", end) from None
                at, first = end, False
                continue
            if _PART_OF_A_TAG.fullmatch(buf, at):
                raise _More
            if re.match(r"<parameter\s*=\s*>", buf[at : at + 40]):
                raise _Unreadable(f"a parameter of {name} has no name")
            if first and not sure:
                return None  # `<function=name>` in a sentence
            raise _Unreadable(f"between the parameters of {name} stands text without a tag")

    def _value_end(self, begin: int, final: bool) -> tuple[int, int]:
        """Where a value ends, and where its closing tag does. The value may hold such tags itself, for example in a file about them."""
        buf, depth, inner = self._buf, 0, None
        for m in re.finditer(rf"{_PARAMETER.pattern}|{_PARAMETER_END.pattern}", buf[begin:]):
            if not m.group(0).startswith("</"):
                depth += 1
                continue
            behind = buf[begin + m.end() :].lstrip()
            ends = bool(_PARAMETER.match(behind) or _FUNCTION_END.match(behind) or _CALL_END.match(behind))
            if depth:
                depth -= 1
                inner = inner or (begin + m.start(), begin + m.end()) if ends else inner
                continue
            if ends:
                return begin + m.start(), begin + m.end()
            if not behind or _PART_OF_A_TAG.fullmatch(behind) or re.fullmatch(r"\[/?\w*", behind):
                raise _More
        if final and inner:  # the value names an opening tag that is never closed
            return inner
        raise _More(("parameter>", "function>", "invoke>", "tool_call>", "function_calls>"))

    # Around the calls

    def _after(self, final: bool) -> None:
        if m := _BEHIND_A_CALL.match(self._buf):
            return self._take(m.end())
        rest = self._buf.lstrip()
        if not rest or re.fullmatch(rf"</?{_NS}\w*|\[/?\w*|<\|\w*\|?", rest):
            if not final:
                raise _More
            return self._take(len(self._buf))
        self._mode = "text"
        another = _OPEN.match(rest) or _FUNCTION.match(rest) or _HEADER.match(rest)
        if another:
            self._take(len(self._buf) - len(rest))
        elif not final and re.fullmatch(r'[,;]?\s*(?:\{\s*(?:"\w{0,4}"?\s*)?)?', rest):
            self._mode = "after"
            raise _More
        elif re.match(r'[,;]?\s*\{\s*"name"\s*:', rest):  # several in one tag
            self._buf = "<tool_call>" + rest.lstrip(",; \n")
        return None

    def _skip(self, final: bool) -> None:
        following = _OPEN.search(self._buf)
        region = self._buf[: following.start()] if following else self._buf
        ends = list(_CALL_END.finditer(region))
        if ends:
            self._mode = "after"
            return self._take(ends[-1].end())
        if following:
            self._mode = "text"
            return self._take(following.start())
        self._take(len(self._buf) if final else max(0, len(self._buf) - 40))
        if not final:
            raise _More
        return None

    def _whole_answer(self, final: bool) -> bool:
        """An answer that is nothing but one call without a mark."""
        lead = self._buf.lstrip()
        if not lead:
            if final:
                self._beginning = False
                return False
            raise _More
        if lead[0] == "{":
            named = _BARE_NAME.search(lead)
            if _BARE.match(lead) and (self._known(named.group(1)) if named else len(lead) < 300) or not final and re.fullmatch(r'\{\s*(?:"\w{0,8}"?\s*)?', lead):
                if not final:
                    raise _More(("}", '"'))
                calls = self._bare(lead)
                if calls:
                    self._keep(calls)
                    self._note_nothing_shown()
                    return True
        self._beginning = False
        return False

    @staticmethod
    def _may_open(text: str) -> bool:
        return any(b.startswith(text) for b in _BEGINNINGS) or bool(re.fullmatch(r'<\|?\w*\|?|\{\s*(?:"\w{0,8}"?\s*:?\s*(?:"[^"]*)?)?', text))

    def _note_nothing_shown(self) -> None:
        self._beginning = False
        self._take(len(self._buf))
        self._mode = "after"

    def _bare(self, text: str) -> list[dict[str, Any]]:
        calls: list[dict[str, Any]] = []
        read = json.JSONDecoder(strict=False)
        while text:
            try:
                obj, end = read.raw_decode(text)
                call = _from_object(obj, None)
            except (ValueError, _Unreadable):
                return []
            inner = obj["function"] if isinstance(obj.get("function"), dict) else obj
            if not self._known(call["name"]) or not {"arguments", "args", "parameters"} & set(inner):
                return []
            calls.append(call)
            text = text[end:].lstrip(" \t\r\n;,")
        return calls


def read_reply(
    text: str, known: Optional[Callable[[str], bool]] = None, wants: Optional[Wants] = None,
) -> tuple[list[dict[str, Any]], list[str], str]:
    """The calls of a whole reply, what is wrong with those that cannot be read, and the text without either."""
    reader = WrittenCalls(known, wants)
    shown = reader.feed(str(text or "")) + reader.flush()
    return reader.calls, reader.errors, shown


def as_asked(call: Mapping[str, Any]) -> str:
    """A call in the form that KVDeck asks for."""
    return f"<tool_call>{json.dumps({'name': call['name'], 'arguments': call['arguments']}, ensure_ascii=False)}</tool_call>"


def holds_a_call(text: str) -> bool:
    calls, errors, _ = read_reply(text)
    return bool(calls or errors)


def declared_types(specs: Sequence[Mapping[str, Any]], schema: str = "parameters") -> Wants:
    """`wants` for tools with a JSON schema under the key `schema`."""
    types = {
        (str(s.get("name")), str(key)): spec["type"]
        for s in specs for key, spec in ((s.get(schema) or {}).get("properties") or {}).items()
        if isinstance(spec, Mapping) and isinstance(spec.get("type"), str)
    }
    return lambda tool, key: types.get((tool, key))


SHORT_ANSWER = 60  # words. The real ones had 15 and 22 (Dec 25); an answer that says so at the end of a long text has answered something
_CHANGE_NOTHING = r"\b(?:do not|don't|dont|never|without) (?:run|chang|edit|touch|start|execut|do)\w*|\b(?:run|change|edit|touch|do) nothing\b"
_ONLY_TELL = re.compile(  # in the question of the person
    rf"\b(?:only|just) (?:tell|say|explain|describe|answer)\b|{_CHANGE_NOTHING}"
    r"|\b(?:what|how|which|where|why)\b[^.?!\n]*\bwould you\b|\bhow (?:will|do) you (?:start|begin)\b|\bwhat(?:'s| is| are|s)\b[^.?!\n]*\b(?:plan|steps?)\b", re.I)
_A_SHELL_BLOCK = re.compile(  # `run_command` alone on a line, the command in a block under it, and behind that nothing but a remark in brackets
    r"^[ \t*_#>-]*`?run_command`?[ \t*_:]*\r?\n\s*```(?:bash|sh|shell|console|json)?[ \t]*\r?\n(?:(?!```).)+```\s*(?:[*_]*[(\[][^\n]*[)\]][*_]*\s*)?\Z", re.M | re.S)


_OPENS_A_CALL = re.compile(r"<(?:tool_call>|function[= ]\w|(?:\w+:)?invoke\b)")
_THE_CALL = re.compile(r"[ \t]*\n\s*(?:```|~~~|`?(?:[<\[{]|[\w.]+\())")  # code behind an announcement. Another one is the answer: "Let me look.", `heron-300`


_MADE_UP_END = re.compile(r"</([\w:|-]{2,40})>{1,2}\s*\Z")


def _without_made_up_call(text: str) -> str:
    """The text in front of a call between marks that nobody knows, if the reply ends with one. Seen on December 28, 2026, behind "I'll start by
    reading the first file in the trail.": `<<VS_TOOL_CALL>{"name": ..., "arguments": ...}<</VS_TOOL_CALL>`. It does not run."""
    end = _MADE_UP_END.search(text, max(0, len(text) - 80))
    start = text.find(f"<{end[1]}>") if end else -1
    if end is None or not 0 <= start < end.start():
        return text
    try:
        call = json.loads(text[start + len(end[1]) + 2 : end.start()].strip("<> \t\r\n"))
    except ValueError:
        return text
    return text[:start].rstrip("< \t\r\n") if isinstance(call, dict) and "name" in call and {"arguments", "args", "parameters"} & call.keys() else text


def only_said(text: str, asked: str = "", runs: bool = False) -> bool:
    """Whether an answer without a tool call only announces one, perhaps with the command or the call as code behind it. If in doubt it is an
    answer: of 43,873 short ones that we have kept, this holds for 54, and each of them breaks off there.

    `asked`: what the person wanted. `runs`: the model can run commands."""
    text = _without_made_up_call(text.replace("<br>", " ").replace("\u2019", "'").rstrip())
    said = without_code(text).rstrip()
    if "\n" in text[len(said) :] and not _THE_CALL.match(text, len(said)):
        return False
    return len(said.split()) <= SHORT_ANSWER and (does_it_now(said, runs) or only_begins(said, runs)) and not _ONLY_TELL.search(asked)


def _made_as_text(text: str, known: Callable[[str], bool]) -> bool:
    """It says that it does something now, and ends with a call as text."""
    calls, errors, shown = read_reply(text, known)
    if not (calls or errors):  # in a form that nobody can read, such as `<tool_call><parameter=name>run_command`: seen on December 28, 2026
        opens = _OPENS_A_CALL.search(without_code(text))
        return bool(opens and re.search(r"</[\w:]+>\s*\Z", text) and does_it_now(text[: opens.start()], True, True))
    front = os.path.commonprefix((text, shown))
    ends = not re.sub(r"</?[^<>]*>?", "", shown[len(front) :]).strip()
    return ends and does_it_now(front, True, True)


def only_calls(text: str, known: Callable[[str], bool]) -> bool:
    """A reply that begins with a call as text and is nothing else. Seen on December 29, 2026: `<invoke name="edit_file">...`, the word "Magnetic",
    `<invoke name="read_file">...`. "It says: " and a call is a quotation."""
    if only_code_calls(text, known):
        return True
    calls, errors, shown = read_reply(text, known)
    return bool(calls or errors) and not os.path.commonprefix((text.strip(), shown.strip())).rstrip("<") and len(re.findall(r"\w+", re.sub(r"</?[^<>]*>?", "", shown))) <= _WORDS_BETWEEN


_A_MARK = r"\s*(?:<\|?\w{1,24}\|?>\s*)?"  # one sign of the model's own in front: `<ctrl93>`
_CODE_CALL = r"""([A-Za-z]\w*)\(((?:[^()"']|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')*)\)\s*"""
_CODE_CALLS = re.compile(rf"{_A_MARK}(?:{_CODE_CALL})+", re.S)
_ONE_CODE_CALL = re.compile(_CODE_CALL, re.S)


def only_code_calls(text: str, known: Callable[[str], bool]) -> bool:
    """A reply that is nothing but calls as code. Seen on December 30, 2026, as the whole answer of the coding agent: `<ctrl93>grep_code(pattern="_LABEL",
    max_matches=40)`. `read_file(path)` names a function, and `open("a.md")` can be the line that was asked for: so with a value, and a name that has a `_`."""
    if not _CODE_CALLS.fullmatch(text):
        return False
    calls = [m.groups() for m in _ONE_CODE_CALL.finditer(text)]
    return all("_" in name and known(name) and re.search(r"[=\"']", values) for name, values in calls)


_A_TAG = re.compile(rf"</?{_NS}(?:tool_(?:calls?|results?|response)|function_(?:calls|results)|invoke)\b|<{_NS}(?:function|parameter)\s*(?:=|\s*name\b)|</{_NS}(?:function|parameter)>")
_ABOUT_CALLS = re.compile(r"\b(?:tool|function)[ -]?(?:calls?|use)\b|\bcall\w*\s+(?:\w+\s+){0,2}tools?\b|<(?:tool_call|function|invoke)\b", re.I)  # in the question of the person


_TOOL_CALL = r"tool[ _]?(?:call|use|result)[\W_]*"  # how a line with a name can begin: `**Tool Call: run_command**`
_SAYS_CALL = re.compile(r"^[\W_]*tool[ _]?call[\W_]*$", re.M | re.I)
_AN_OBJECT = re.compile(r"^[^\w\n]*\{\s*\"(?:name|tool|function|command)\"", re.M)  # `${"name": "run_command", ...}`
_A_COMMAND = re.compile(r"^[^\w\n]*\{\s*\"command\"", re.M)  # `{"name": "demo"}` is somebody's package.json; with the name of a tool behind it `_name_marks` finds it


_DOES_IT = re.compile(r"\W*(?:(?:ok|okay|sure|now|first|right|alright|good|great)\b\W*){0,2}(?:I'll|I will|I am going to|I'm going to|let me)\s+(?!(?:show|explain|describe|answer|tell|quote|give|write|need|not?|only)\b)", re.I)


def _name_marks(tools: Collection[str]) -> tuple[re.Pattern[str], re.Pattern[str], re.Pattern[str]]:
    """The name of a tool where only a call has it: behind `"name":` or in front of `{`, behind `Tool call:`, or alone on a line. There not as a point
    of a list, and not a plain word: `## Terminal` is a heading."""
    one = "|".join(map(re.escape, sorted(tools, key=len, reverse=True)))
    names = "|".join(re.escape(t) for t in sorted(tools, key=len, reverse=True) if "_" in t) or r"(?!)"
    return re.compile(rf"\"(?:name|tool|function)\"\s*:\s*\"(?:{one})\"|\b(?:{one})\s*\{{"), re.compile(rf"^[\W_]*{_TOOL_CALL}(?:{one})\b", re.M | re.I), re.compile(rf"^(?![ \t]*[-*+][ \t])(?:(?!\n)[\W_])*(?:{names})[\W_]*$", re.M | re.I)


def _acts(text: str) -> bool:
    return bool(_DOES_IT.match(text.replace("\u2019", "'")) or _A_TAG.match(text.strip()))


def wrote_a_call(text: str, tools: Collection[str], asked: str = "") -> bool:
    """Whether a reply without a real call holds one as text, in any form: for a run that has done nothing yet. It never runs, since it may be a
    quotation. The same request is sent once more: the model then mostly calls properly, and when it was told of its mistake it wrote text again.

    It has to begin with the call, or with "I'll", "Let me": "NOTES.md says this:" and a call is a quotation. If the person asks about the tools
    themselves, an answer can show one, and it is none either."""
    if not tools or _ONLY_TELL.search(asked) or _ABOUT_CALLS.search(asked) or any(re.search(rf"\b{re.escape(t)}\b", asked) for t in tools if "_" in t):
        return False
    if only_code_calls(text, set(tools).__contains__):
        return True
    if not _acts(text):
        return False
    known, (marks, behind, alone), plain = set(tools).__contains__, _name_marks(tools), without_code(text)
    calls, errors, _ = read_reply(text, known)
    return bool(calls or errors or any(mark.search(plain) for mark in (_A_TAG, _A_COMMAND, _SAYS_CALL, marks)) or behind.search(text) or alone.search(text))


class HeldBack:
    """Shows a reply while it comes, but nothing from where a written call begins, until it is known what becomes of the reply (`wrote_a_call`).
    What stands in a code block or behind a backtick is shown at once: that is a quotation."""

    def __init__(self, tools: Collection[str]) -> None:
        self._tools, (_, self._behind, self._alone) = tuple(tools), _name_marks(tools)
        self._text, self._shown, self._begun = "", 0, False

    def feed(self, delta: str) -> str:
        self._text += delta
        if self._begun or not self._shown and self._may_be_code():
            return ""
        if self._text.count("```") % 2 or self._shown and not _acts(self._text):  # it explains something: what comes in it is a quotation
            return self.rest()
        line = self._text.rfind("\n") + 1
        since = self._text.rfind("\n", 0, self._shown) + 1  # a sign in front of the name can have been shown already
        found = _A_TAG.search(self._text, self._shown), _AN_OBJECT.search(self._text, since), self._behind.search(self._text, since), self._alone.search(self._text, since, line)
        begins = [m.start() for m in found if m and self._text[m.start() - 1 : m.start()] != "`"]
        self._begun = bool(begins)
        if not begins:  # it may be just beginning
            last = re.sub(r"^[\W_]+", "", self._text[line:]).lower()
            name = re.sub(f"^{_TOOL_CALL}", "", last).rstrip("`*_: ")  # empty: only signs so far, like `$`, or `Tool call:`
            could_be = any(t.startswith(name) for t in self._tools) or any(w.startswith(last.replace("_", " ")) for w in ("tool call", "tool use", "tool result"))
            if self._text[line:].strip() and could_be or re.search(r"\{\s*\"?\w{0,8}\Z", self._text[line:]):
                begins.append(line)
            if m := re.search(r"(?<!`)<[/\w:]*\Z", self._text[self._shown :]):
                begins.append(self._shown + m.start())
        return self._up_to(min(begins, default=len(self._text)))

    def _may_be_code(self) -> bool:
        """Whether all of it so far can still become `only_code_calls`."""
        done = _CODE_CALLS.match(self._text)
        left = self._text[done.end() :] if done else re.sub(f"^{_A_MARK}", "", self._text)
        name, opened, _ = left.partition("(")
        if not left.strip():
            return bool(done) or self._text.strip() != ""
        return name in self._tools if opened else any("_" in t and t.startswith(name) for t in self._tools)

    def rest(self) -> str:
        """It is an answer after all."""
        return self._up_to(len(self._text))

    def _up_to(self, at: int) -> str:
        out = self._text[self._shown : at]
        self._shown = max(self._shown, at)
        return out


def _only_looks(text: str, known: Callable[[str], bool]) -> bool:
    """Whether the calls in this text can change nothing and start nothing. "Change nothing" in the request does not speak of them. Seen on
    December 30, 2026: a search as text was the whole answer to "Give the value of each and the file. Change nothing." """
    names = [m[1] for m in _ONE_CODE_CALL.finditer(text)] if only_code_calls(text, known) else [str(c["name"]) for c in read_reply(text, known)[0]]
    return bool(names) and all(re.match(r"(?:read|list|grep|search|find)(?:_|$)", n) for n in names)


def no_answer_yet(text: str, known: Callable[[str], bool], asked: str = "") -> bool:
    """The same for a coding agent. It can also hold the command as text under the name of the tool. Seen on December 28, 2026: a run ended so
    after nine seconds, with nothing done. It is asked once whether it meant a call.

    A call can stand at its end too: if the server says which calls are real, nobody reads one out of the text (`WrittenCalls.only_shown`), and with
    any server it can have a form that nobody can read. Seen in 3 of 13,167 replies of Qwen4, each the first of its run: `<invoke name=...>` behind
    "I'll start by ...". It does not run, but the model is asked."""
    if _made_as_text(text, known) or only_calls(text, known):
        return not _ONLY_TELL.search(asked) or _only_looks(text, known) and not _ONLY_TELL.search(re.sub(_CHANGE_NOTHING, "", asked, flags=re.I))
    block = _A_SHELL_BLOCK.search(text) if known("run_command") else None
    if block and does_it_now(text[: block.start()].rstrip().rpartition("\n")[2], True, True):
        return not _ONLY_TELL.search(asked)
    return only_said(text, asked, runs=True)


_TAKES_BACK = re.compile(
    r"\s*(?:I'll|I will|I am going to|I'm going to|Let me)\s+(?:now\s+|just\s+)?(?:(?:take|put|roll)\b(?! (?:a|another|one) (?:\w+ )?(?:step|look)\b)[^.\n]{0,60}\bback|undo|revert|restore)\b"
    r"(?![^.\n]*\b(?:only (?:if|when|once|after)|if you|unless|nothing)\b)", re.I)


def says_it_takes_back(text: str, asked: str = "") -> bool:
    """Whether an answer begins with "I'll take back the change from my last answer." Nothing in it has called a tool: then it is not so, and one of
    them went on with "The undo is complete". Seen in 3 of 360 such requests (December 29, 2026). Of 320 answers without a call it holds for these."""
    return bool(_TAKES_BACK.match(text.replace("\u2019", "'"))) and not _ONLY_TELL.search(asked)


def for_the_model(errors: Sequence[str], ran: int = 0) -> str:
    """What to say about calls that could not be read. `ran`: how many others of the same reply did."""
    why = "; ".join(dict.fromkeys(errors))
    if list(errors) == [ONLY_SAID]:
        return f"If your last reply was meant as your answer, give it again as it is. But {why}. If you still want to look, make the call now. {FORM}"
    if list(errors) == [EMPTY]:
        return f"There is no answer yet: {why}. Make the next tool call, or answer with what you have. {FORM}"
    if ran:
        return f"{len(errors)} more tool call(s) of that reply could not be read and did not run: {why}. {FORM}"
    return f"Your last reply had a tool call that could not be read, so nothing in it ran: {why}. If you still need it, write it again. {FORM}"

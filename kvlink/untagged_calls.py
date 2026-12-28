"""Tool calls that a model writes without any mark: the name of a tool on a line, and right behind it an object with that tool's fields.

    `list_workspace_files`                 Qwen4 behind stored files, December 26, 2026. Behind the `*` it went on with a list of files
                                           that it had made up, "read" one of them, and told the person that it had checked it.
    * {
      "prefix": "pelican/"
    }

    *pelican/__init__.py

Or the call stands on a line as code, and the answer ends there: `list_workspace_files(prefix="pelican/")`, "Let me run that now." The person
then waits for something that never comes (10 of 35,141 answers in our trials, most of them the first one of a conversation).

Used through `written_calls.WrittenCalls`. A tool that only reads, lists or searches runs. For any other the model is asked to write the
call properly: nothing is changed on such a reading. What stands behind the call is never shown and never sent on.

A text that only speaks of a tool stays text: the name must stand alone on its line, the fields must fit, and in a code block, which is how
an example is written, it counts only if nothing or a made-up result follows.
"""
from __future__ import annotations

import functools
import json
import re
from typing import Any, Callable, Mapping, Optional

# Tools that only look: the fields they need, and those they can have besides. None: any.
LOOKS: Mapping[str, tuple[frozenset[str], Optional[frozenset[str]]]] = {
    name: (frozenset(needs.split()), None if more is None else frozenset(more.split()))
    for name, needs, more in (
        ("read_workspace_file", "path", "start_line end_line"), ("read_file", "path", "start_line end_line"), ("read", "path", "start_line end_line mount_to_kv"),
        ("list_workspace_files", "", "prefix limit"), ("list_files", "", "subdir pattern limit"), ("grep_code", "pattern", "subdir max_matches"),
        ("mem.search", "query", "scope hops top_k skip seed_entities"), ("mem_search", "query", "scope hops top_k skip"), ("catalog.query", "", "plan kql from where select order_by group_by limit"),
        ("docs_kb.search", "query", None), ("tools.search", "query", None),
    )
}
_SHELLS = ("bash", "run_command", "terminal")  # under their name a block can hold the command itself
_FIELDS = frozenset(  # of tools that change something or run something
    "path file files content text old_text new_text command cmd key value kind ops query pattern brick_id action target patch args turn_summary type lens lens_id name url id".split()
)
_BULLET = r"[ \t]*(?:(?:[-*+\u2022]|#{1,6}|\d{1,3}[.)])[ \t]+)?"
_NAME_LINE = re.compile(
    _BULLET + r"(?:\*\*|__)?(?:(?:tool|function)[ _-]?(?:call|use)?[ \t]*:?(?:\*\*|__)?[ \t]*)?(?:\*\*|__)?[`\"]?([A-Za-z][\w.\-]*)[`\"]?(?:\(\))?(?:\*\*|__)?[ \t]*"
    r"(?::|[\u2014\u2013-][^\n`{]{1,160}:)?(?:\*\*|__)?[ \t]*", re.I,
)
# Without a backtick only these names are waited for: else the first word of each line would come late.
_NAMES = (*LOOKS, *_SHELLS, "edit", "write", "edit_file", "write_file")
_BEGINS = re.compile(_BULLET + r"[*_]{0,2}(?:(?:tool|function)[ _-]?(?:call|use)?[ \t]*:?[*_]{0,2}[ \t]*)?[*_]{0,2}", re.I)
_TOOL_CALL = re.compile(_BULLET + r"[*_]{0,2}(?:t(?:o(?:o(?:l[ _-]?(?:c(?:a(?:l{1,2})?)?|u(?:se?)?)?)?)?)?|f(?:u(?:n(?:c(?:t(?:i(?:o(?:n[ _-]?(?:c(?:a(?:l{1,2})?)?)?)?)?)?)?)?)?)?)", re.I)  # a part of it
_BEHIND_A_NAME = re.compile(r"[`\"]?[()]{0,2}[*_]{0,2}[ \t]*(?::|[\u2014\u2013-][^\n`{]{0,160}:?)?[*_ \t]*")
_BEFORE_IT = re.compile(r"(?:\s|<br\s*/?>|[*+\u2022-][ \t]+(?=[{`]))*")
_BLOCK = re.compile(r"(```+)([\w-]*)[ \t]*\r?\n")
_NAMED = re.compile(r'\{\s*"(?:name|tool)"\s*:\s*"([^"\n]{1,80})"\s*,\s*"(?:arguments|args|parameters|params|input)"\s*:')
_MAY_BE_NAMED = re.compile(r'\{\s*(?:"\w{0,4}(?:"\s*(?::\s*(?:"[^"\n]{0,80}(?:"\s*(?:,\s*(?:"\w{0,10}(?:"\s*)?)?)?)?)?)?)?)?')
_A_RESULT = re.compile(
    r"[*_#>\s]*(?:(?:the )?(?:tool |function |command )?(?:results?|outputs?|response|returned|ergebnis(?:se)?)\b[^\n]{0,40}(?:\n|:|\Z)|round \d+|\{\s*\"(?:ok|result|error)\"|exit(?:[ _]?code)?[ =:]+\d|<[\w-]*(?:result|output|response))",
    re.I,
)
_AS_CODE = re.compile(_BULLET + r"`{0,2}([A-Za-z][\w.\-]*)\((?=[^)\s])(.*)", re.S)  # with nothing in the brackets it is a name, see _NAME_LINE
_CODE_ENDS = re.compile(r"\)`{0,2}[ \t]*[.:;]?[ \t]*\r?\Z")
_FIELD = re.compile(r"""\s*(\w+)\s*[=:]\s*("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|-?\d+|true|false|null|True|False|None)\s*(?:,|\Z)""")
_WORDS: Mapping[str, Any] = {"true": True, "True": True, "false": False, "False": False, "null": None, "None": None}
_LAST_WORDS = 80  # characters of one line behind a call as code, as in "Let me run that now.". Behind more than that it was part of a text
_TELLS = 60  # characters behind a block that say whether a result or a sentence follows


class _Wait(Exception):
    """More text has to come first."""


class Untagged:
    """Lets text through, holds back what begins as such a call does, and stops at the call.

    `once_more`: the model was asked before to write it properly. Then one with nothing behind it may be meant as text, and is shown."""

    def __init__(self, known: Callable[[str], bool], wants: Callable[[str, str], Optional[str]], once_more: bool = False) -> None:
        self._known, self._wants, self._again = known, wants, once_more
        self._held, self._begins, self._fences = "", True, 0
        self._scan: tuple[int, int, int, bool, bool] = (-1, 0, 0, False, False)
        self._shown_as_code = False  # a call as code was part of the text: then so are those behind it
        self._marked = False  # the last line was nothing but a mark
        self.passed = 0  # characters that were let through
        self.call: Optional[dict[str, Any]] = None  # one that may run
        self.over = False  # a call was found, and nothing behind it counts
        self.behind = ""  # what had come behind it by then

    def feed(self, text: str, final: bool = False) -> str:
        if self.over:
            return ""
        self._held += text
        out = ""
        while self._held and not self.over:
            line_ends = self._held.find("\n") + 1
            if self._begins and self._fences % 2 == 0:
                try:
                    n = self._call(final)
                except _Wait:
                    break
                if n is None:  # it is one
                    break
                line_ends = n or line_ends
            if not line_ends and not final and self._begins and self._held.strip(" \t") in ("`", "``", ""):
                break  # the beginning of a code block, perhaps
            out += self._pass(line_ends or len(self._held))
        return out

    def let_go(self) -> str:
        """What is held is text: a call with a mark comes next."""
        out, self._held = self._held, ""
        return out

    def _pass(self, n: int) -> str:
        out, self._held = self._held[:n], self._held[n:]
        self.passed += len(out)
        self._scan = (-1, 0, 0, False, False)
        lines = out.split("\n")
        self._fences += sum(line.lstrip(" \t").startswith("```") for line in (lines if self._begins else lines[1:]))
        self._begins = out.endswith("\n")
        if last := out.rstrip().rpartition("\n")[2].strip():
            self._marked = self._begins and re.fullmatch(r"<[^<>]+>", last) is not None
        return out

    def _call(self, final: bool) -> Optional[int]:
        """None: a call was found. Else how many characters are text for certain, 0 for this line."""
        held = self._held
        start = len(held) - len(held.lstrip(" \t"))
        if held[start : start + 1] == "{":
            named = _NAMED.match(held, start)
            if self._marked:  # `<tool_use>` before it: a form of the model's own, which `written_calls` knows
                return 0
            if not named:
                if not final and _MAY_BE_NAMED.fullmatch(held, start):
                    raise _Wait
                return 0
            return self._object(named[1], start, final) if self._known(named[1]) else 0
        line, ends, _ = held.partition("\n")
        code = _AS_CODE.match(line)
        if code and code[1] in LOOKS and self._known(code[1]) and not self._shown_as_code:
            return self._as_code(line + ends, final)
        name = _NAME_LINE.match(line)
        if name and self._known(name[1]) and line[name.end() : name.end() + 1] == "{":
            return self._object(name[1], name.end(), final)
        if not ends and not final:
            if len(line) < 260 and self._may_be_one(line):
                raise _Wait
            return 0
        if not name or name.end() != len(line.rstrip("\r")) or not self._known(name[1]):
            return 0
        at = _BEFORE_IT.match(held, len(line)).end()  # type: ignore[union-attr]
        if at >= len(held) or not final and re.fullmatch(r"[*+\u2022-][ \t]*|`{1,2}|<[br\s/]{0,5}", held[at:]):
            if final:
                return 0
            raise _Wait
        if held[at] == "{":
            return self._object(name[1], at, final)
        block = _BLOCK.match(held, at)
        if not block:
            if not final and re.fullmatch(r"```+[\w-]*[ \t]*\r?", held[at:]):
                raise _Wait
            return 0
        return self._block(name[1], block, final)

    def _as_code(self, line: str, final: bool) -> Optional[int]:
        """It counts only at the end of an answer: others may stand behind it, a line of last words, or a result that the model made up."""
        if not line.endswith("\n") and not final:
            if len(line) < 400:
                raise _Wait
            return 0
        found = self._said_as_code(line)
        if found is None:
            return 0
        rest = self._held[len(line) :].lstrip()
        while (next_line := rest.partition("\n"))[1] and self._said_as_code(next_line[0]):
            rest = next_line[2].lstrip()
        made_up = _A_RESULT.match(rest) is not None and rest != ""
        last = rest.rstrip()
        if not made_up:
            if "\n" in last or len(last) > _LAST_WORDS and not self._said_as_code(last):
                self._shown_as_code = True
                return len(line)
            if not final:
                raise _Wait
        self._found(*found, len(line))
        self.behind = rest if made_up else ""
        return None

    def _said_as_code(self, line: str) -> Optional[tuple[str, dict[str, Any]]]:
        code = _AS_CODE.match(line.rstrip("\n"))
        ends = _CODE_ENDS.search(code[2]) if code else None
        if not code or not ends or code[1] not in LOOKS or not self._known(code[1]):
            return None
        inside, fields, at = code[2][: ends.start()].strip(), {}, 0
        if not inside.startswith("{"):
            while at < len(inside):
                if not (one := _FIELD.match(inside, at)):
                    return None
                fields[one[1]], at = self._value(one[2]), one.end()
            inside = json.dumps(fields)
        found = self._fits(code[1], inside)
        return (code[1], found) if found else None

    @staticmethod
    def _value(text: str) -> Any:
        if text in _WORDS:
            return _WORDS[text]
        if text[0] not in "\"'":
            return int(text)
        try:
            return json.loads(text, strict=False)
        except ValueError:  # in single quotes, or a pattern as "\d+"
            return re.sub(r"\\([\"'\\])", r"\1", text[1:-1])

    @staticmethod
    def _may_be_one(line: str) -> bool:
        if _TOOL_CALL.fullmatch(line):
            return True
        rest = line[_BEGINS.match(line).end() :]  # type: ignore[union-attr]
        quoted = rest[:1] in ("`", '"')
        word = re.match(r"(?:[A-Za-z][\w.\-]*)?", rest[quoted:])[0]  # type: ignore[index]
        behind = rest[quoted + len(word) :]
        if not quoted and word and (word not in _NAMES if behind else not any(n.startswith(word) for n in _NAMES)):
            return False
        return _BEHIND_A_NAME.fullmatch(behind) is not None

    def _object(self, name: str, at: int, final: bool) -> Optional[int]:
        end = self._closes(at)
        if end is None:
            if final:
                return 0
            raise _Wait
        found = self._fits(name, self._held[at:end])
        if found is None:
            return 0
        if self._again and name not in LOOKS and not self._held[end:].strip():
            if final:
                return len(self._held)
            raise _Wait
        return self._found(name, found, end)

    def _block(self, name: str, block: "re.Match[str]", final: bool) -> Optional[int]:
        held = self._held
        closes = held.find("\n" + block[1], block.end() - 1)
        if closes < 0:
            if final:
                return 0
            raise _Wait
        end = closes + 1 + len(block[1])
        inside = held[block.end() : closes].strip()
        found = self._fits(name, inside) if inside.startswith("{") else None
        if found is None and name in _SHELLS and inside and inside[0] != "{" and block[2].lower() in ("", "bash", "sh", "shell", "console"):
            found = {"command": inside}
        if found is None:
            return end
        behind = held[_BEFORE_IT.match(held, end).end() :]  # type: ignore[union-attr]
        if not final and (not behind or "\n" not in behind and len(behind) < _TELLS):
            raise _Wait
        next_name = _NAME_LINE.fullmatch(behind.partition("\n")[0].rstrip())
        made_up = _A_RESULT.match(behind) or behind.startswith("```") or next_name and self._known(next_name[1])
        if behind and not made_up or not behind and self._again and name not in LOOKS:
            return end
        return self._found(name, found, end)

    def _found(self, name: str, arguments: dict[str, Any], end: int) -> None:
        self.over, self.behind, self._held = True, self._held[end:], ""
        if name in LOOKS:
            self.call = {"name": name, "arguments": arguments}

    def _fits(self, name: str, text: str) -> Optional[dict[str, Any]]:
        try:
            found = json.loads(text, strict=False)
        except ValueError:
            return None
        inner = next((found[k] for k in ("arguments", "args", "parameters", "params", "input") if isinstance(found.get(k), dict)), None)
        if inner is not None and (found.get("name") or found.get("tool") or name) == name:
            found = inner
        fields = set(found)
        if name in LOOKS:
            needs, more = LOOKS[name]
            return found if needs <= fields and (more is None or fields <= needs | more) else None
        return found if any(k in _FIELDS or self._wants(name, k) for k in fields) else None

    def _closes(self, at: int) -> Optional[int]:
        """Where the object that begins at `at` ends. Goes on where it was."""
        begun, i, depth, quoted, escaped = self._scan
        if begun != at:
            i, depth, quoted, escaped = at, 0, False, False
        held = self._held
        while i < len(held):
            ch = held[i]
            i += 1
            if quoted:
                quoted, escaped = escaped or ch != '"', ch == "\\" and not escaped
            elif ch == '"':
                quoted = True
            elif ch in "{[":
                depth += 1
            elif ch in "}]":
                depth -= 1
                if not depth:
                    return i
        self._scan = (at, i, depth, quoted, escaped)
        return None


LEFT_OUT = "[The rest of this answer is left out: it was made of tool results that the model had written itself. No tool had run for it.]"
_MADE_UP_MARK = re.compile(r"^[ \t]*(?:</?(?:tool_response|tool_result|function_results?|tool_call)\b|\[TOOL_RESULT\b|#{2,4} TOOL RESULT\b)", re.M)


@functools.lru_cache(maxsize=512)
def without_made_up(answer: str) -> str:
    """An earlier answer as a model gets it again. Where it had made up a call and its result, it ends.

    With one such answer in a conversation Qwen4 wrote most later ones in the same way and read no file any more (December 26, 2026). For the
    person the answer stays as it was."""
    reader = Untagged(_NAMES.__contains__, lambda tool, key: None)
    kept = reader.feed(answer) + reader.feed("", final=True)
    if reader.over and not reader.behind.strip():
        return answer  # a call that nobody has answered: nothing was made up
    for m in _MADE_UP_MARK.finditer(kept):
        if len(re.findall(r"^[ \t]*```", kept[: m.start()], re.M)) % 2 == 0:
            kept = kept[: m.start()]
            break
    return answer if kept == answer else f"{kept.rstrip()}\n\n{LEFT_OUT}".lstrip()

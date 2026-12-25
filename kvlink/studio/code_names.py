"""Where a name is defined, by one text pattern per language. No parser: it looks only for the names that are asked for, when they are asked for."""
from __future__ import annotations

from functools import lru_cache
import re
from typing import Iterator, Optional, Pattern, Tuple

_TS_WORDS = r"(?:(?:public|private|protected|static|readonly|override|abstract|async|get|set|declare)[ \t]+)*"
_PATTERNS = {
    "rs": (
        r"^[ \t]*(?:pub(?:\([^)]*\))?[ \t]+)?(?:(?:default|async|unsafe|const|extern(?:[ \t]+\"[^\"]*\")?)[ \t]+)*"
        r"(?:fn|struct|enum|trait|union|type|const|static(?:[ \t]+mut)?|macro_rules!)[ \t]+NAME\b"
    ),
    "ts": (
        r"^[ \t]*(?:(?:export|default|declare|abstract|async|const)[ \t]+)*(?:function\*?|class|interface|enum|type|namespace)[ \t]+NAME\b"
        r"|^(?:export[ \t]+)?(?:declare[ \t]+)?(?:const|let|var)[ \t]+NAME\b"
        rf"|^[ \t]+{_TS_WORDS}\*?[ \t]*\#?NAME[ \t]*(?:<[^>\n]*>)?\((?:[^()\n]|\([^()\n]*\))*\)[ \t]*(?::[^\n=;]+)?\{{"
        rf"|^(?P<in>[ \t]+){_TS_WORDS}\*?[ \t]*\#?NAME[ \t]*(?:<[^>\n]*>)?\([ \t]*\n(?:.*\n){{1,30}}?(?P=in)\)[^\n=;]*\{{[ \t]*$"
        rf"|^[ \t]+{_TS_WORDS}\*?[ \t]*\#?NAME[ \t]*=[ \t]*(?:async[ \t]*)?\([^\n]*=>"
    ),
    "cpp": (
        r"^[ \t]*(?:template[ \t]*<[^\n]*>[ \t]*)?(?:typedef[ \t]+)?(?:class|struct|union|enum(?:[ \t]+(?:class|struct))?)[ \t]+"
        r"(?:[A-Z][A-Z0-9_]*[ \t]+)?NAME\b(?=[^;()\n]*(?:\{|$))(?![ \t]*[;*&])"
        r"|^(?![ \t]*(?:return|else|if|for|while|switch|case|delete|new|throw|using|goto|do|co_return)\b)[\w:<>,*&~ \t\[\]]*(?<![\w.>])~?NAME[ \t]*"
        r"\([^;{}]{0,1500}\)[^;{}()]{0,200}(?::[^;{}]{0,1500})?\{"
        r"|^[ \t]*\#[ \t]*define[ \t]+NAME\b"
        r"|^[ \t]*(?:(?:static|inline|extern)[ \t]+)*(?:constexpr|const)[ \t]+[\w:<>* \t]*?[ \t*]NAME[ \t]*(?:\[[^\]\n]*\][ \t]*)?[={]"
    ),
}
_LANGUAGE = {
    **dict.fromkeys(("rs",), "rs"), **dict.fromkeys(("ts", "tsx", "js", "jsx", "mjs", "cjs", "mts", "cts"), "ts"),
    **dict.fromkeys(("c", "cc", "cpp", "cxx", "h", "hh", "hpp", "cu", "cuh"), "cpp"),
}
_HOLDER = re.compile(r"^[ \t]*(?:[\w()]+[ \t]+)*?(?:impl|trait|class|struct|interface|enum|union|namespace)\b")
_WORD = re.compile(r"[A-Za-z_$][\w$]*")


@lru_cache(maxsize=512)
def _pattern(language: str, name: str) -> Pattern[str]:
    return re.compile(_PATTERNS[language].replace("NAME", re.escape(name)), re.M)


@lru_cache(maxsize=16)
def _any_of(language: str, names: Tuple[str, ...]) -> Pattern[str]:
    return re.compile(_PATTERNS[language].replace("NAME", f"(?:{'|'.join(map(re.escape, names))})"), re.M)


def definitions(path: str, text: str, name: str, among: Tuple[str, ...] = ()) -> Iterator[Tuple[int, frozenset]]:
    """(place in the text, names of what holds it) for each definition of `name`. Nothing for a language without a pattern.
    `among`: all names that are looked for. A pattern for each of them takes two milliseconds, so one for all says first whether a line can define any."""
    language = _LANGUAGE.get(path.rpartition(".")[2].lower())
    if language is None or name not in text:
        return
    gate, at, end = _any_of(language, among) if len(among) > 1 else None, 0, 0
    while (at := text.find(name, at)) >= 0:  # each pattern has the name in its first line: so only lines with it are tried, not every line of the file
        start = text.rfind("\n", 0, at) + 1
        if start >= end and (gate is None or gate.match(text, start)) and (m := _pattern(language, name).match(text, start)):
            yield start, _held_by(language, text, m, name)
            at = end = m.end()
        if (at := text.find("\n", at)) < 0:
            return


def _held_by(language: str, text: str, m: "re.Match[str]", name: str) -> frozenset:
    line = m.group(0)
    if language == "cpp":
        got = re.search(rf"([\w:]+)(?:<[^>\n]*>)?::[ \t]*~?{re.escape(name)}[ \t]*\(", line)
        if got:
            return frozenset(got.group(1).split("::"))
    depth = len(line) - len(line.lstrip(" \t"))
    end = m.start()
    while depth and end > 0:  # upwards to the next line that stands further left
        start = text.rfind("\n", 0, end - 1) + 1
        above = text[start:end].rstrip()
        indent = len(above) - len(above.lstrip(" \t"))
        if above and indent < depth and above.lstrip()[:1] not in "{})]#/*":
            return frozenset(_WORD.findall(above)) if _HOLDER.match(above) else frozenset()
        end = start
    return frozenset()


def first_definition(path: str, text: str, name: str, holder: Optional[str] = None) -> Optional[int]:
    """Place of the first definition; with `holder` only one that stands in it (`Class.part`)."""
    return next((at for at, held in definitions(path, text, name) if holder is None or holder in held), None)


def knows(path: str) -> bool:
    return path.rpartition(".")[2].lower() in _LANGUAGE

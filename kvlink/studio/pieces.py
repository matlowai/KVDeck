"""Where a text is cut into pieces for the search, by language. No parser: one pattern per language finds the lines on which something begins.

A piece is what stands together: a function, a method, an object, a section of a component. A piece that is longer than MOST is cut further: at
an empty line, else at a line, and in a very long line (minified code, data) behind a bracket or a comma. The places depend on the text only,
never on a question, so what is stored of a piece can be used again.
"""
from __future__ import annotations

import bisect
import re
from typing import List, NamedTuple, Pattern, Sequence, Tuple

MOST = 6_000  # characters: a longer function says too many things for one place in a list. On 307 repairs of 67 projects 2,500 found all files for 1.6 of 100 fewer, 12,000 for 0.7 fewer (Dec 25)

SECTION = 24_000  # characters, about 6,000 tokens: a loaded text takes a state on the card as large as that, so smaller ones would cost more than they say

_N = r"([A-Za-z_$][\w$]*)"
_NOT = r"(?!(?:if|for|while|switch|catch|return|function|else|do|with|await|yield|new|throw|case|typeof|super|import|export|match|loop)\b)"
_JS = (
    rf"^[ \t]*(?:(?:export|default|declare|abstract|async)[ \t]+)*(?:function\b[ \t]*\*?|class|interface|enum|namespace|type)[ \t]+{_N}"
    rf"|^(?:export[ \t]+)?(?:declare[ \t]+)?(?:const|let|var)[ \t]+{_N}\b(?=[^\n]*(?:[{{(\[=`]|=>)[ \t]*$)"
    rf"|^[ \t]{{1,12}}(?:(?:public|private|protected|static|override|readonly|async|get|set)[ \t]+)*[*#]?{_NOT}{_N}[ \t]*(?:<[^>\n]*>)?\([^\n;]*\{{[ \t]*$"
    rf"|^[ \t]{{1,12}}(?:(?:public|private|protected|static|readonly)[ \t]+)*#?{_N}[ \t]*[:=][ \t]*(?:async\b[ \t]*)?(?:function\b[^\n]*|\([^\n]*=>[^\n]*|[\w$]+[ \t]*=>[^\n]*|\{{)[ \t]*$"
)
_WORDS = (  # languages in which a word says that something begins
    r"^[ \t]*(?:(?:pub(?:\([^)\n]*\))?|public|private|protected|internal|static|final|override|virtual|abstract|sealed|open|data|inline|async|export|local|partial|case|suspend|default|unsafe|const|extern(?:[ \t]+\"[^\"\n]*\")?)[ \t]+)*"
    rf"(?:fn|fun|func|function|def|defp|defmodule|sub|class|interface|struct|enum|union|trait|object|module|record|protocol|extension|macro_rules!|cdef|cpdef|type|mod(?=[^\n;]*\{{))[ \t]+(?:self\.)?{_N}"
)
_PATTERNS = {
    "py": rf"^[ \t]*(?:async[ \t]+)?(?:def|class|cdef|cpdef)[ \t]+{_N}\b",
    "js": _JS,
    "vue": rf"^<(?:template|script|style)\b[^\n]*>|{_JS}",
    "rs": rf"{_WORDS}|^[ \t]*(?:unsafe[ \t]+)?impl\b(?:<[^\n]*?>)?[ \t]+(?:[^\n{{]*?[ \t]for[ \t]+)?(?:&|'\w+[ \t]|mut[ \t]|dyn[ \t]|[\w]+::)*{_N}",
    "go": rf"^func[ \t]+(?:\([^)\n]*\)[ \t]*)?{_N}|^type[ \t]+{_N}|^(?:var|const)[ \t]+(?:{_N}|\()",
    "cpp": (
        rf"^[ \t]*(?:template[ \t]*<[^\n]*>[ \t]*)?(?:typedef[ \t]+)?(?:class|struct|union|namespace|enum(?:[ \t]+(?:class|struct))?)[ \t]+(?:[A-Z][A-Z0-9_]*[ \t]+)?{_N}\b(?=[^;()\n]*(?:\{{|$))(?![ \t]*[;*&])"
        rf"|^(?!(?:return|else|if|for|while|switch|case|delete|new|throw|using|goto|do|typedef)\b)[A-Za-z_][\w:<>,*&~ \t]*?(?<![\w.>])~?{_N}[ \t]*\([^;{{}}]{{0,1500}}\)[^;{{}}()=]{{0,200}}\{{"
        rf"|^[ \t]+(?!(?:return|else|if|for|while|switch|case|delete|new|throw|using|goto|do|catch)\b)[\w:<>,*&~][\w:<>,*&~ \t]*[ \t*&]~?{_N}[ \t]*\([^;{{}}\n]*\)[^;{{}}()=\n]*\{{"
    ),
    "java": rf"{_WORDS}|^[ \t]+(?:(?:public|private|protected|internal|static|final|override|virtual|async|abstract|synchronized)[ \t]+)+[\w<>\[\],.? ]*?{_N}[ \t]*\([^;{{}}\n]*\)[^;\n]*$",
    "words": _WORDS,
    "md": r"^#{1,4}[ \t]+([^\n]+?)[ \t]*$",
}
_ENDINGS = {
    "py": "py pyi pyx pxd", "js": "js mjs cjs jsx ts mts cts tsx", "vue": "vue svelte astro", "rs": "rs", "go": "go", "cpp": "c cc cpp cxx h hh hpp hxx inl ipp tpp cu cuh cl metal m mm",
    "java": "java cs", "words": "kt kts scala groovy swift dart php rb lua ex exs jl zig fs nim r tcl sol", "md": "md markdown mdx",
}
_LANGUAGE = {e: k for k, v in _ENDINGS.items() for e in v.split()}
_COMPILED: dict[str, Pattern[str]] = {}


class Piece(NamedTuple):
    kind: str  # "symbol", "heading", "header" (what stands before the first), "part" (a further part of a long one), "file"
    symbol: str
    start: int  # characters from the beginning of the file
    end: int
    line_start: int
    line_end: int


def _begins(ending: str, text: str) -> List[Tuple[int, str]]:
    kind = _LANGUAGE.get(ending)
    if kind is None:
        return []
    if kind not in _COMPILED:
        _COMPILED[kind] = re.compile(_PATTERNS[kind], re.M)
    return [(m.start(), next((g for g in m.groups() if g), "")) for m in _COMPILED[kind].finditer(text)]


_SOFT = re.compile(r"[}\])>;,]|\s")


def windows(text: str, start: int, end: int, most: int = MOST) -> List[Tuple[int, int]]:
    """`text[start:end]` in parts of at most `most` characters: they end at an empty line, else at a line, else behind a bracket, comma or space."""
    out = []
    while end - start > most:
        low, high = start + most // 2, start + most
        at = text.rfind("\n\n", low, high) + 1 or text.rfind("\n", low, high) + 1
        if not at:
            at = max((text.rfind(sign, low, high) + 1 for sign in "}]);"), default=0) or max(text.rfind(sign, low, high) + 1 for sign in ", \t") or high
        out.append((start, at))
        start = at
    out.append((start, end))
    return out


def cut(path: str, text: str, most: int = MOST) -> List[Piece]:
    if not text.strip():
        return []
    name = path.rpartition("/")[2]
    stem, _, ending = name.rpartition(".")
    stem, ending = stem or name, ending.lower()
    begins = _begins(ending, text)
    kind = "heading" if _LANGUAGE.get(ending) == "md" else "symbol"
    spans = [(kind if sym else "header", sym or stem, a, b) for (a, sym), b in zip(begins, [a for a, _ in begins[1:]] + [len(text)])]
    first = begins[0][0] if begins else len(text)
    if text[:first].strip():
        spans.insert(0, ("header" if begins else "file", stem, 0, first))
    lines = [m.start() for m in re.finditer("\n", text)]
    out: List[Piece] = []
    for kind, sym, a, b in spans:
        for i, (x, y) in enumerate(windows(text, a, b, most)):
            if i and not text[x:y].strip():
                continue
            last = y - 1 if text[y - 1 : y] == "\n" else y
            out.append(Piece("part" if i else kind, sym, x, y, bisect.bisect_left(lines, x) + 1, max(bisect.bisect_left(lines, x) + 1, bisect.bisect_left(lines, last) + 1)))
    return out


def sections(spans: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """A long file in stretches of about SECTION characters, given its pieces in order: (first piece, the piece behind the last). A piece is never divided,
    and the stretches are the same for every question, so one that is stored can be used again."""
    out, first = [], 0
    for i, (_, end) in enumerate(spans):
        if i > first and end - spans[first][0] > SECTION:
            out.append((first, i))
            first = i
    return out + [(first, len(spans))] if spans else []


def begins_with(path: str, line: str, name: "re.Pattern[str]") -> bool:
    """Whether something begins in this line whose name fits."""
    return any(name.search(symbol) for _, symbol in _begins(path.rpartition(".")[2].lower(), line))

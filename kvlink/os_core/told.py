"""What KVDeck itself tells a model about earlier edits: the list of events, notices of changed files and the lessons.

These lines are made when a file is edited, and name the file and what is new in it. They go along with every question, some of
them also in the next chat. So they are looked through each time: a line about a file that is hidden by now is left out, and so
is one with a word that was cut out of its file since. Nothing is deleted: when the person takes the lock or the cut back, the lines
are there again.
"""
from __future__ import annotations

import re
from typing import TYPE_CHECKING, Iterable

from kvlink.shown_name import name_behind, shown_name
from kvlink.studio.line_ends import text_of

from .tools import CutWaits

if TYPE_CHECKING:
    from .runtime import KVOSRuntime

_NAME = re.compile(r"[^\s`'\"\[\](){}<>,;=]*[./][^\s`'\"\[\](){}<>,;=]*[^\s`'\"\[\](){}<>,;=.:]")  # what may be the path of a file
_WORD = re.compile(r"\w{3,}")
_BEGINS = re.compile(r"\[file_|- |#|\s*$")  # a line without one of these belongs to what stands above it


def _pieces(text: str) -> list[list[str]]:
    """Events and notices with the lines that belong to each."""
    out: list[list[str]] = []
    for line in text.split("\n"):
        if out and not _BEGINS.match(line):
            out[-1].append(line)
        else:
            out.append([line])
    return out


def may_be_told(rt: "KVOSRuntime", text: str) -> str:
    """This text without the lines that a model may not read now."""
    if not text.strip():
        return text
    # A name counts if the person hides it, or if KVDeck has worked with that file. `.env` or a place outside the project, in a note
    # or in what a server says, is no hidden content by itself.
    known = {lid.partition("::")[0] for lid in (*rt._file_sources, *rt._handles, *(e.brick_id or "" for e in rt.memory_core.history.events))}
    names = {n for name in known if name and (n := shown_name(name)) in text} | set(_NAME.findall(text))
    hidden, gone = [], {}
    for shown in names:
        name = name_behind(shown).partition("::")[0]
        if not rt.may_tell_of(name) and (name in known or rt.rules.person_hides(name)):
            hidden.append(shown)
        elif rt.tools.has_cut(name):
            try:
                raw = text_of((rt.workspace_root / name).read_bytes())
                gone[shown] = set(_WORD.findall(raw)) - set(_WORD.findall(rt.tools.without_cuts(name, raw)))
            except (OSError, CutWaits):
                hidden.append(shown)
    if not hidden and not gone:
        return text
    is_named = {n: re.compile(rf"(?<![\w./-]){re.escape(n)}(?![\w/-]|\.\w)") for n in (*hidden, *gone)}

    def quiet(words: str, about: str) -> bool:
        return any(is_named[n].search(words) for n in hidden) or any(
            is_named[n].search(about) and not cut.isdisjoint(_WORD.findall(words)) for n, cut in gone.items())

    out = []
    for first, *more in _pieces(text):
        whole = "\n".join([first, *more])
        if quiet(first, first) or first.startswith("[file_") and quiet(whole, whole):
            continue
        out += [first, *(line for line in more if not quiet(line, whole))]
    return "\n".join(out)


def lines_to_tell(rt: "KVOSRuntime", lines: Iterable[str]) -> list[str]:
    return [line for line in lines if may_be_told(rt, line) == line]

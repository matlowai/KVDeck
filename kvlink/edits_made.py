"""Models often write their whole set of edits twice in one answer, word for word or with corrections.

Made one after the other, a second copy finds its lines gone and hears of an error that is none. Or, where the new text holds the old one (a line put
behind another), it is made a second time. And of a corrected set the draft stays in the files. So `one_version` looks at all edits of an answer before
the first is made, and `EditsMade` remembers those of the conversation.
"""
from __future__ import annotations

import hashlib
from typing import Callable, Optional, Sequence

from kvlink.shown_name import shown_name

ALREADY = "Nothing was changed: this same edit was already made, and {path} has the new text. To make it a second time, take more lines around it."

TWICE = "Left out: this same edit stands more than once in the answer. It counts once."
DRAFT = "Not made: a later version of this edit stands in the same answer. The later version was taken."
NONE_FITS = "Nothing was changed: the answer has several versions of this edit, and none of them fits the files as a whole. {why} Send one complete set, each edit once."

Edit = tuple[str, str, str]  # path, old text, new text


def _misfit(edits: Sequence[Edit], read: Callable[[str], Optional[str]]) -> str:
    """Why these edits cannot all be made, one after the other. Empty if they can. Nothing is written."""
    now: dict[str, Optional[str]] = {}
    for path, old, new in edits:
        text = now[path] if path in now else read(path)
        count = text.count(old) if text is not None and old else 0
        if text is None or count != 1:
            return f"In {shown_name(path)} the old text of an edit stands {count} times." if text is not None else f"{shown_name(path)} cannot be read."
        now[path] = text.replace(old, new, 1)
    return ""


def one_version(edits: Sequence[Edit], read: Callable[[str], Optional[str]]) -> dict[int, tuple[bool, str]]:
    """The edits of one answer that are not to be made: {place in `edits`: (whether all is well, what to say)}. Empty where no place is edited twice.

    First every edit once, without word-for-word copies. If those do not all fit: the edits from some place in the answer on, if every place that is
    edited before is edited there too, and they fit. The shortest such set is taken, and alone. If there is none, no edit is made."""
    if len({e[:2] for e in edits}) == len(edits):
        return {}

    def copies(start: int) -> list[int]:
        return [i for i in range(start, len(edits)) if edits[i] in edits[start:i]]

    def rest(start: int, without: list[int]) -> list[Edit]:
        return [edits[i] for i in range(start, len(edits)) if i not in without]

    again = copies(0)
    why = _misfit(rest(0, again), read)
    if not why:
        return {i: (True, TWICE) for i in again}
    if len({e[:2] for e in edits}) == len(set(edits)):  # only copies: the rest is an answer like any other, and each edit says itself what is wrong
        return {i: (True, TWICE) for i in again}
    for start in range(len(edits) - 1, 0, -1):
        if {e[:2] for e in edits[:start]} <= {e[:2] for e in edits[start:]} and not _misfit(rest(start, copies(start)), read):
            return {i: (True, DRAFT) for i in range(start)} | {i: (True, TWICE) for i in copies(start)}
    return {i: (False, NONE_FITS.format(why=why)) for i in range(len(edits))}


def not_to_make(calls: Sequence[Optional[Edit]], read: Callable[[str], Optional[str]]) -> dict[int, tuple[bool, str]]:
    """`one_version` for the tool calls of one answer, None for each that is no edit. Only edits that follow each other are looked at together: a command
    or a whole new file between them may change what they find."""
    out: dict[int, tuple[bool, str]] = {}
    start = 0
    for i in range(len(calls) + 1):
        if i == len(calls) or calls[i] is None:
            out.update({start + k: v for k, v in one_version([c for c in calls[start:i] if c is not None], read).items()})
            start = i + 1
    return out


class EditsMade:
    """For one agent and one conversation. Only fingerprints are kept, no text."""

    def __init__(self) -> None:
        self._made: set[str] = set()

    @staticmethod
    def _key(path: str, old: str, new: str) -> str:
        return hashlib.sha256("\0".join((path, str(len(old)), old, new)).encode("utf-8", errors="surrogatepass")).hexdigest()

    def add(self, path: str, old: str, new: str) -> None:
        self._made.add(self._key(path, old, new))

    def stands(self, path: str, text: str, old: str, new: str) -> bool:
        """Whether this same edit was made before and `text`, the file as it is now, still has what it wrote.

        False as soon as somebody took it back: then it is an edit like any other."""
        if self._key(path, old, new) not in self._made or new not in text:
            return False
        return text.count(old) == text.count(new) * new.count(old) if new else old not in text

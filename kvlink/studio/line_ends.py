"""A file that Studio writes back keeps the bytes of every line that nobody changed: line ends, byte order mark, odd bytes.

Editors in a browser and language models hand back plain line ends whatever the file has. So Studio works on plain text,
and `as_before` puts the lines of the old file back where the text is still the same.
"""
from __future__ import annotations

import collections
import difflib
import os
import re
from typing import Optional

BOM = b"\xef\xbb\xbf"
MOST_COMPARED = 4_000_000  # old lines times new lines; above that, changed stretches only get the usual line end


def text_of(data: bytes) -> str:
    """The text as it stands in the file, with its line ends."""
    return data.decode("utf-8", errors="replace")


def plain(text: str) -> str:
    """The same text with one kind of line end."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def place_of(text: str, offset: int) -> int:
    """Where in this text a place is that was counted in `plain(text)`."""
    ahead = 0
    for m in re.finditer("\r\n", text):
        if m.start() - ahead >= offset:
            break
        ahead += 1
    return offset + ahead


def from_editor(text: str, place: int, unit: str = "characters") -> Optional[int]:
    """Where in this text a place is that an editor gave. None: there is no such place.

    An editor has one character for every line end. In a browser (`unit` "utf16") an emoji counts as two.
    """
    shown = plain(text)
    if place < 0:
        return None
    if unit == "utf16" and not shown.isascii():
        try:
            place = len(shown.encode("utf-16-le", "surrogatepass")[: 2 * place].decode("utf-16-le"))
        except UnicodeDecodeError:  # in the middle of a character
            return None
    if place > len(shown):
        return None
    return place_of(text, place)


def _lines(data: bytes) -> list[tuple[bytes, bytes]]:
    parts = re.split(rb"(\r\n|\r|\n)", data)
    lines = list(zip(parts[::2], [*parts[1::2], b""]))
    return lines if lines[-1][0] else lines[:-1]


def as_before(old: Optional[bytes], new: str, mark: bool = True) -> bytes:
    """`new` as bytes for the file that holds `old` now (None: there is none).

    Where `new` has only plain line ends, a line that was there keeps its own, also with another text, and a new line gets that of the line above.
    If `new` has other line ends too, they are meant. `mark`: a byte order mark at the beginning stays.
    """
    data = new.encode("utf-8")
    if old is None:
        return data.replace(b"\n", os.linesep.encode())
    if b"\r" not in old and not old.startswith(BOM):
        try:
            old.decode("utf-8")
            return data
        except UnicodeDecodeError:
            pass
    had_mark = old.startswith(BOM)
    was = _lines(old[len(BOM) :] if had_mark else old)
    now = _lines(data.removeprefix(BOM))
    own_ends = b"\r" in data
    a, b = [text_of(text) for text, _ in was], [text_of(text) for text, _ in now]
    first = 0
    while first < min(len(a), len(b)) and a[first] == b[first]:
        first += 1
    last = 0
    while last < min(len(a), len(b)) - first and a[-1 - last] == b[-1 - last]:
        last += 1
    same = {i: i for i in range(first)}
    same.update({len(b) - 1 - i: len(a) - 1 - i for i in range(last)})
    x, y = a[first : len(a) - last], b[first : len(b) - last]
    if len(x) * len(y) <= MOST_COMPARED:
        for m in difflib.SequenceMatcher(None, x, y, autojunk=False).get_matching_blocks():
            same.update({first + m.b + i: first + m.a + i for i in range(m.size)})
    ends = {i: was[j][1] for i, j in same.items()}
    i = j = 0
    for i2, j2 in [*sorted(same.items()), (len(b), len(a))]:  # a line that was changed keeps its line end too
        ends.update({i + n: was[j + n][1] for n in range(min(i2 - i, j2 - j))})
        i, j = i2 + 1, j2 + 1
    usual = collections.Counter(end for _, end in was if end).most_common(1)
    above = usual[0][0] if usual else b"\n"
    out = [BOM] if data and (had_mark and mark or data.startswith(BOM) and not had_mark) else []
    for i, (text, end) in enumerate(now):
        old_text = was[same[i]][0] if i in same else text
        if end and not own_ends:
            end = above = ends.get(i) or above
            if end == b"\n" and not old_text and out and out[-1] == b"\r":
                end = b"\r\n"  # or the two would be read as one line end
        out += [old_text, end]
    return b"".join(out)

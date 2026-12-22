"""The echo recipe: what a file is read behind while it is compiled into a brick.

A line is found again in a joined memory, and a walk through all files works, only if the line has read the same KIND of
line in the files before it. The chain gives it that by reading every earlier file in full. Here a new file is shown,
of every earlier file, only

  - its title (first line) and, if it has one, its closing line,
  - the lines that look like a line of the new file: the very same line, or the same line with other numbers or other
    quoted words, each with the class or function it stands in,
  - the first two lines of every coarse kind that both files have (def, class, import, NAME = ..., a heading ...); of a
    file that is mostly like the new one all such lines, so that the new file also learns what it lacks,
  - lines at the left edge that most earlier files have, such as "import os", even if the new file has none like them.

A passage that both files share word for word (three lines in a row or more) is NOT shown. What a file has read before,
its brick keeps only as "same as before", and that is lost when the other file is taken out.

Plain text in, plain text out: no model, no tokenizer, nothing invented. Files that come later never matter.
Left-out lines are replaced by a blank line on purpose. A mark such as "..." makes the model call the real files truncated.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Callable, Iterable, Sequence

SHARED = 3  # so many equal lines in a row are a shared passage
FIRST = 2  # so many first lines of every coarse kind
ALIKE = 0.5  # from this share of shared and look-alike lines on, a file is a look-alike
MOST = 2000  # characters, at most, that an earlier file leaves in a front

_FILLER = re.compile(r"\n#(?: x)* *\n*\Z")  # the comment line that fills the last page of a brick
_END = re.compile(r"\n[^\w\n]{0,8}end\b[^\n]{0,20}\bfile\b[^\n]*\n*\Z", re.I)  # === END FILE a.py ===
_QUOTED = re.compile(r"\"[^\"]*\"(?!\s*:)|'[^']*'(?!\s*:)")  # but not a key such as "port":
_KIND = re.compile(
    r"(\s*)(async def|def|class|from|import|function|export|const|let|var|interface|type|enum|package|use|pub|fn|func"
    r"|struct|impl|trait|#{1,6}(?= )|[-*](?= )|\d+\.(?= )|\|)(?!\w)"
    r"|(\s*)[\"']?[A-Za-z_][\w.-]*[\"']?\s*(?::[^=\n]{0,40})?=(?!=)|(\s*)[\"'][\w.-]+[\"']\s*:"
)
_IMPORT = re.compile(r"import |from |use ")


def shape(line: str) -> str:
    """A line without its values: numbers and quoted words are left out, a quoted key stays."""
    return re.sub(r"\d+", "0", _QUOTED.sub("$", line)).strip()


def kind_of(line: str) -> tuple[int, str] | None:
    """How far a line is indented and with which word or sign it begins; None for other lines."""
    m = _KIND.match(line)
    if not m:
        return None
    if m[2]:
        return len(m[1]), re.sub(r"\d+", "0", m[2])
    return len(m[3] if m[3] is not None else m[4]), "="


def _says(line: str) -> bool:
    return len(re.findall(r"[^\W\d_]", shape(line))) > 3  # brackets, "else:" and the like say nothing


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


class _File:
    """Title, lines and closing line of a file, and what is needed to compare it."""

    def __init__(self, text: str) -> None:
        m = _FILLER.search(text)
        text = (text[: m.start() + 1] if m else text.rstrip("\n") + "\n").lstrip("\n")
        m = _END.search(text)
        self.title, _, rest = (text[: m.start()] if m else text.rstrip("\n")).partition("\n")
        self.end = m[0].strip("\n") if m else ""
        self.lines = rest.split("\n")
        self.telling = [i for i, line in enumerate(self.lines) if _says(line)]
        self.shape = {i: shape(self.lines[i]) for i in self.telling}
        self.kind = {i: kind_of(self.lines[i]) for i in self.telling}
        self.shapes = set(self.shape.values())
        self.kinds = set(self.kind.values()) - {None}
        words = [self.lines[i].strip() for i in self.telling]
        self.rows = [tuple(words[n : n + SHARED]) for n in range(len(words) - SHARED + 1)]
        self.above: dict[int, int] = {}  # the class or function a line stands in
        open_: list[int] = []
        for i, line in enumerate(self.lines):
            if line.strip():
                while open_ and _indent(self.lines[open_[-1]]) >= _indent(line):
                    open_.pop()
                if open_:
                    self.above[i] = open_[-1]
                open_.append(i)


def _shared(old: _File, new: _File) -> set[int]:
    """Lines of the old file in passages that the new file has too, word for word."""
    rows = set(new.rows)
    return {old.telling[n + k] for n, row in enumerate(old.rows) if row in rows for k in range(SHARED)}


def _echo(old: _File, new: _File, usual: set[str]) -> str:
    """What the new file is shown of an old one."""
    lines, both, shared = old.lines, old.kinds & new.kinds, _shared(old, new)
    rest = [i for i in old.telling if i not in shared]
    keep = {i for i in rest if old.shape[i] in new.shapes}
    alike = len(shared) + len(keep) >= ALIKE * len(old.telling)
    keep |= {i for i in rest if old.shape[i] in usual}
    seen: Counter[tuple[int, str]] = Counter()
    for i in rest:
        if old.kind[i] in both:
            seen[old.kind[i]] += 1
            if alike or seen[old.kind[i]] <= FIRST:
                keep.add(i)
    for i in list(keep):
        while i in old.above and old.above[i] not in keep:
            i = old.above[i]
            keep.add(i)
    out, last, size = [old.title], -1, len(old.title) + len(old.end)
    for i in sorted(keep):
        gap = i > last + 1 and out[-1].strip() != ""
        size += len(lines[i]) + 1 + gap
        if size > MOST:
            break
        out += [""] * gap + [lines[i]]
        last = i
    return "\n".join(out + [old.end] * bool(old.end)) + "\n"


def _usual(files: Sequence[_File], new: _File) -> set[str]:
    """Shapes of lines at the left edge that at least half of the files like this one have; an import may stand in a single
    one. Files are alike when they have a kind of line in common."""
    alike = [old for old in files if old.kinds & new.kinds]
    count: Counter[str] = Counter()
    for old in alike:
        count.update({s for i, s in old.shape.items() if old.lines[i][:1].strip() and old.kind[i]})
    return {s for s, n in count.items() if 2 * n >= len(alike) and (n > 1 or _IMPORT.match(s))}


def shown(earlier: Sequence[str], this_file: str) -> list[str]:
    """What this file is shown of each earlier file, one text per file, in order."""
    files, new = [_File(text) for text in earlier], _File(this_file)
    usual = _usual(files, new)
    return [_echo(old, new, usual) for old in files]


def fronts_of(files: Sequence[str]) -> list[list[str]]:
    """The same for a whole project that is compiled for the first time: one list per file. Each file is read once."""
    parsed = [_File(text) for text in files]
    out = []
    for k, new in enumerate(parsed):
        usual = _usual(parsed[:k], new)
        out.append([_echo(old, new, usual) for old in parsed[:k]])
    return out


def echo(slot0: str, files_in_front: Sequence[str], this_file: str, whole_pages: Callable[[str], str] = lambda t: t) -> str:
    """The text a file is compiled behind. whole_pages ends a text on a whole page, as it does for real files; without it
    the engine glues its own filler to the title of the brick. slot0 must end on a whole page already."""
    return slot0 + "".join(whole_pages(text) for text in shown(files_in_front, this_file))


def left_in_front(files_in_front: Sequence[str], this_file: str) -> dict[int, list[str]]:
    """Which earlier files left lines in the front of this file, and which lines (title included). For "forget" and for
    hidden files: a brick whose front holds a line of such a file has to be compiled again without it."""
    return {i: [line for line in text.split("\n") if line.strip()] for i, text in enumerate(shown(files_in_front, this_file))}

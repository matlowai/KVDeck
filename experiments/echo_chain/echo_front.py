"""The echo recipe, version 8: what a file is read behind while it is compiled into a brick.

What changed since version 7: nothing in what a file is shown, the fronts are the same text for text. Only the rule for
near twins that must be compiled again is exact now. Version 7 asked whether one of the files that a brick had read whole
is still mounted. That is not enough: when the third version of a file kept lines that came with the second one, and the
second one is edited or taken out, the third holds these lines only as "same as before", and nobody holds them in full.
Version 7 did not see it, because the first version was still there, and the reader then copied the line of the first
version. Now by_reference() says which passages a brick holds only as "same as before", store that list with the brick
instead of stood_whole(); and repairs() asks for each passage whether a mounted file before the brick still has it. Give
it the texts as they are now, so an edited file counts with its new text.

A line is found again in a joined memory, and a walk through all files works, only if the line has read the same KIND of
line in the files before it. The chain gives it that by reading every earlier file in full. Here a new file is shown, of
every earlier file, only

  - its title (first line) and, if it has one, its closing line,
  - the lines that look like a line of the new file, each with the class or function it stands in,
  - the first two lines of every coarse kind that both files have (def, class, import, NAME = ..., a heading ...); of a
    file that is mostly like the new one all such lines, so that the new file also learns what it lacks,
  - lines at the left edge that most earlier files have, such as "import os", even if the new file has none like them.

A line looks like another one when it is the same but for numbers and quoted words, when it gives a value to the same
name, when it is a table row that begins alike, or, if it is long, when at least half of its word pairs are the same.

What a file has read before, its brick keeps only as "same as before", and that is lost when the other file is taken out.
So a passage that both files share word for word is not shown, and of a long line only the words around what differs.

Near twins, files that are the same but for a few lines, are the exception. They get mixed up when neither has read the
other. So a new file is shown its near twins whole, up to three, and the bricks must be watched: every line that a brick
holds only as "same as before" must stand in a mounted file before it. repairs() names the bricks to compile again after
a file was removed or edited, and when two decks are joined. Where nothing can be compiled again, use twins=0: all copies
stay possible, but the model thinks much longer about near twins, sometimes without an end.

Plain text in, plain text out: no model, no tokenizer, nothing invented. Files that come later never matter.
Left-out lines are replaced by a blank line on purpose. A mark such as "..." makes the model call the real files truncated.
"""
from __future__ import annotations

import difflib
import re
from collections import Counter, defaultdict
from typing import Callable, Collection, Hashable, Mapping, Sequence

TWINS = 3  # so many near twins are shown whole, the nearest first
TWIN = 0.7  # from this share of equal lines on, two files are near twins
ALIKE = 0.5  # from this share of look-alike lines on, a file is mostly like the new one
SHARED = 3  # so many equal lines in a row are a shared passage
LONG = 16  # a line of more words is not shown in full
NEAR = 6  # but so many words on either side of its values
FIRST = 2  # so many first lines of every coarse kind
MOST = 2000  # characters, at most, of a file that is no near twin

_FILLER = re.compile(r"\n#(?: x)* *\n*\Z")  # the comment line that fills the last page of a brick
_END = re.compile(r"\n[^\w\n]{0,8}end\b[^\n]{0,20}\bfile\b[^\n]*\n*\Z", re.I)  # === END FILE a.py ===
_QUOTED = re.compile(r"(?:\"[^\"]*\"|'[^']*')(\s*:)?")  # with a colon behind it, it is a key such as "port":
_FIELD = re.compile(r"([\"']?[A-Za-z_][\w./-]*(?: [\w./-]+){0,3}[\"']?) ?[:=] ?[^\s()\[\]{}]+(?: [^\s()\[\]{}]+){0,4}")
_CELL = re.compile(r"\s*[|,;\t]\s*")
_KIND = re.compile(
    r"(\s*)(async def|def|class|from|import|function|export|const|let|var|interface|type|enum|package|use|pub|fn|func"
    r"|struct|impl|trait|#{1,6}(?= )|[-*](?= )|\d+\.(?= )|\|)(?!\w)"
    r"|(\s*)(?:[\"']?[A-Za-z_][\w.-]*[\"']?\s*(?::[^=\n]{0,40})?=(?!=)|[\"'][\w.-]+[\"']\s*:|[A-Za-z_][\w.-]*: +\S)"
)
_EMPTY = frozenset("else return returnnone returntrue returnfalse pass break continue finally begin done then".split())
_IMPORT = re.compile(r"import |from |use ")


def _unquoted(line: str) -> str:
    return _QUOTED.sub(lambda m: m[0] if m[1] else "$", line)


def shape(line: str) -> str:
    """A line without its values."""
    line = re.sub(r"\d+", "0", _unquoted(line)).strip()
    if m := _FIELD.fullmatch(line):
        return m[1] + "="
    if not re.search(r"[()\[\]{}=]", line):
        cells = _CELL.split(line.strip("|, "))
        if len(cells) > 2 and all(len(cell.split()) < 5 for cell in cells):
            return f"row {len(cells)} {cells[0]} {cells[1]}"
    return line


def kind_of(line: str) -> tuple[int, str] | None:
    """How far a line is indented and with which word or sign it begins; None for other lines."""
    m = _KIND.match(line)
    if not m:
        return None
    if m[2]:
        return len(m[1]), re.sub(r"\d+", "0", m[2])
    return len(m[3]), "="


def _says(line: str) -> bool:
    """Brackets, "else:", "return None", "i = 0" and the like say nothing."""
    line = _unquoted(line).strip()
    letters = "".join(re.findall(r"[^\W\d_]", line)).lower()
    if len(letters) > 3:
        return letters not in _EMPTY
    field = _FIELD.fullmatch(line)
    return bool(field) and len(field[1]) > 1


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _pairs(line: str) -> set[tuple[str, str]]:
    """The word pairs of a long line, else nothing."""
    words = re.findall(r"\w+", re.sub(r"\d+", "0", line))
    return set(zip(words, words[1:])) if len(words) > 5 else set()


class _File:
    """Title, lines and closing line of a file, and what is needed to compare it."""

    def __init__(self, text: str) -> None:
        m = _FILLER.search(text)
        self.text = text = (text[: m.start() + 1] if m else text.rstrip("\n") + "\n").lstrip("\n")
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
        self.pairs = {i: p for i in self.telling if (p := _pairs(self.lines[i]))}
        self.where: dict[tuple[str, str], list[int]] = defaultdict(list)
        for i, pairs in self.pairs.items():
            for pair in pairs:
                self.where[pair].append(i)
        self.above: dict[int, int] = {}  # the class or function a line stands in
        open_: list[int] = []
        for i, line in enumerate(self.lines):
            if line.strip():
                while open_ and _indent(self.lines[open_[-1]]) >= _indent(line):
                    open_.pop()
                if open_:
                    self.above[i] = open_[-1]
                open_.append(i)

    def like(self, pairs: set[tuple[str, str]]) -> str | None:
        """The long line here that has the most of these word pairs, if that is at least half of them."""
        count: Counter[int] = Counter()
        for pair in pairs:
            if len(self.where.get(pair, ())) <= 50:
                count.update(self.where.get(pair, ()))
        return next((self.lines[i] for i, n in count.most_common(5) if 2 * n >= max(len(pairs), len(self.pairs[i]))), None)


def _compare(old: _File, new: _File) -> tuple[set[int], dict[int, str | None], float]:
    """Lines of the old file in passages that the new file has too, word for word; the other lines that look like a line
    of the new file, long ones with that line; and the share of both."""
    rows = set(new.rows)
    shared = {old.telling[n + k] for n, row in enumerate(old.rows) if row in rows for k in range(SHARED)}
    like = {}
    for i in old.telling:
        if i not in shared:
            line = new.like(old.pairs[i]) if i in old.pairs else None
            if line or old.shape[i] in new.shapes:
                like[i] = line
    return shared, like, (len(shared) + len(like)) / len(old.telling) if shared or like else 0.0


def _equal(one: _File, two: _File) -> float:
    """The share of lines that stand word for word in the other file too, from the side where it is smaller."""
    a, b = ({file.lines[i].strip() for i in file.telling} for file in (one, two))
    return len(a & b) / max(len(a), len(b)) if a and b else 0.0


def _short(line: str, other: str | None) -> list[str]:
    """A long line by the words around what the other line has not, or around its numbers and quoted words; without any
    of these by its first words."""
    words = [m.span() for m in re.finditer(r"\S+", line)]
    if len(words) <= LONG:
        return [line]
    near: set[int] = set()
    if other:
        blocks = difflib.SequenceMatcher(None, line.split(), other.split(), autojunk=False).get_matching_blocks()
        same = {n for b in blocks for n in range(b.a, b.a + b.size)}
        values = [(n, n) for n in range(len(words)) if n not in same]
    else:
        spans = [m.span() for m in [*re.finditer(r"\d+", line), *_QUOTED.finditer(line)] if not (m.lastindex and m[1])]
        inside = [[n for n, (a, b) in enumerate(words) if a < end and b > start] for start, end in spans]
        values = [(i[0], i[-1]) for i in inside]
    for first, last in values:
        near.update(range(max(0, first - NEAR), last + NEAR + 1))
    show = sorted(n for n in near if n < len(words)) or list(range(NEAR))
    out: list[str] = []
    for i, n in enumerate(show):
        word = line[slice(*words[n])]
        if i and show[i - 1] == n - 1:
            out[-1] += " " + word
        else:
            out.append(line[: _indent(line)] + word)
    return out


def _echo(old: _File, new: _File, shared: set[int], like: dict[int, str | None], usual: set[str], alike: bool) -> str:
    """What the new file is shown of an old one that is no near twin."""
    lines, both = old.lines, old.kinds & new.kinds
    rest = [i for i in old.telling if i not in shared]
    keep = {i for i in rest if i in like or old.shape[i] in usual}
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
        part = _short(lines[i], like.get(i))
        size += sum(len(line) + 1 for line in part) + gap
        if size > MOST:
            break
        out += [""] * gap + part
        last = i
    return "\n".join(out + [old.end] * bool(old.end)) + "\n"


def _usual(files: Sequence[_File], new: _File) -> set[str]:
    """Shapes of lines at the left edge that at least half of the files like this one have; an import may stand in a single
    one. Files are alike here when they have a kind of line in common."""
    alike = [old for old in files if old.kinds & new.kinds]
    count: Counter[str] = Counter()
    for old in alike:
        count.update({s for i, s in old.shape.items() if old.lines[i][:1].strip() and old.kind[i]})
    return {s for s, n in count.items() if 2 * n >= len(alike) and (n > 1 or _IMPORT.match(s))}


def _shown(files: Sequence[_File], new: _File, twins: int) -> tuple[list[str], list[int]]:
    equal = [_equal(old, new) if twins else 0.0 for old in files]
    near = [i for i, share in enumerate(equal) if share >= TWIN]
    whole = sorted(sorted(near, key=lambda i: (equal[i], i), reverse=True)[:twins])
    usual = _usual(files, new)
    out = []
    for i, old in enumerate(files):
        if i in whole:
            out.append(old.text)
        else:
            shared, like, share = _compare(old, new)
            out.append(_echo(old, new, shared, like, usual, share >= ALIKE))
    return out, whole


def shown(earlier: Sequence[str], this_file: str, twins: int = TWINS) -> list[str]:
    """What this file is shown of each earlier file, one text per file, in order."""
    return _shown([_File(text) for text in earlier], _File(this_file), twins)[0]


def by_reference(earlier: Sequence[str], this_file: str, twins: int = TWINS, chain: bool = False) -> list[tuple[int, int]]:
    """The passages of this file (numbers of their first and last line) that it has read in a file that stood whole in
    front of it. The brick keeps them only as "same as before". Store this list with the brick, repairs() asks for it.

    chain=True: for a brick of the chain, which has read every earlier file whole. There a passage counts when it has at
    least three equal lines in a row, a single line only when it is long or when the other file is a near twin."""
    files, new = [_File(text) for text in earlier], _File(this_file)
    whole = [i for i, old in enumerate(files) if _equal(old, new) >= TWIN] if chain else _shown(files, new, twins)[1]
    rows = {row for old in (files if chain else [files[i] for i in whole]) for row in old.rows}
    read = {line.strip() for i in whole for line in files[i].lines}
    if chain:
        read.update(line.strip() for old in files for line in old.lines if len(line.split()) > LONG)
    out: list[tuple[int, int]] = []
    last = -1  # the last row that belongs to the passage at the end of the list
    for n, row in enumerate(new.rows):
        if row in rows:
            end = new.telling[n + SHARED - 1]
            if out and last == n - 1:
                out[-1] = (out[-1][0], end)
            else:
                out.append((new.telling[n], end))
            last = n
    inside = {i for first, end in out for i in range(first, end + 1)}
    single = [(i, i) for i in new.telling if i not in inside and new.lines[i].strip() in read]
    return sorted(out + single)


def fronts_of(files: Sequence[str], twins: int = TWINS) -> list[list[str]]:
    """The same for a whole project that is compiled for the first time: one list per file. Each file is read once."""
    parsed = [_File(text) for text in files]
    return [_shown(parsed[:k], new, twins)[0] for k, new in enumerate(parsed)]


def echo(
    slot0: str,
    files_in_front: Sequence[str],
    this_file: str,
    whole_pages: Callable[[str], str] = lambda text: text,
    twins: int = TWINS,
) -> str:
    """The text a file is compiled behind. whole_pages ends a text on a whole page, as it does for real files; without it
    the engine glues its own filler to the title of the brick. slot0 must end on a whole page already."""
    return slot0 + "".join(whole_pages(text) for text in shown(files_in_front, this_file, twins))


def repairs(mounted: Mapping[Hashable, str], reference: Mapping[Hashable, Collection[tuple[int, int]]]) -> list[Hashable]:
    """Which bricks have to be compiled again, each behind the mounted files that come before it. Ask after a file was
    removed or edited, and when two decks are joined.

    mounted: body by file as it is now, in the order in which the files were compiled. reference: by_reference() of every
    brick, as it was when that brick was compiled. A brick is named when a passage that it holds only as "same as before"
    stands in no mounted file before it any more, or when it has never read the near twin before it. Of bricks made with
    echo() only near twins are ever named."""
    again: list[Hashable] = []
    before: list[_File] = []
    lines: set[str] = set()
    rows: set[tuple[str, ...]] = set()
    for name, text in mounted.items():
        this, same = _File(text), list(reference.get(name, ()))
        if any(not _stands(this, first, last, lines, rows) for first, last in same) or any(
            _equal(old, this) >= TWIN and not _has_read(old, this, same) for old in before
        ):
            again.append(name)
        before.append(this)
        lines.update(line.strip() for line in this.lines)
        rows.update(this.rows)
    return again


def _stands(this: _File, first: int, last: int, lines: set[str], rows: set[tuple[str, ...]]) -> bool:
    """Does this passage stand in one of the files with these lines and rows of lines?"""
    words = [this.lines[i].strip() for i in this.telling if first <= i <= last]
    if len(words) < SHARED:
        return lines.issuperset(words)
    return all(tuple(words[n : n + SHARED]) in rows for n in range(len(words) - SHARED + 1))


def _has_read(old: _File, this: _File, same: Collection[tuple[int, int]]) -> bool:
    """Has this file read most of what it has in common with the old one?"""
    there = {line.strip() for line in old.lines}
    common = [i for i in this.telling if this.lines[i].strip() in there]
    return 2 * sum(any(first <= i <= last for first, last in same) for i in common) >= len(common)


def left_in_front(files_in_front: Sequence[str], this_file: str, twins: int = TWINS) -> dict[int, list[str]]:
    """Which earlier files left lines in the front of this file, and which lines (title included). For "forget" and for
    hidden files: a brick whose front holds a line of such a file has to be compiled again without it."""
    return {i: [line for line in text.split("\n") if line.strip()] for i, text in enumerate(shown(files_in_front, this_file, twins))}

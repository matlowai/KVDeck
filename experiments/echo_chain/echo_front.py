"""The echo recipe, version 10: what a file is read behind while it is compiled into a brick.

What changed since version 8, and why (version 9 lived for ten minutes; it lacked the last sentence of point 2):

  1. After an edit, repairs() also names every later near twin that has read the changed passage in the edited file, even
     when another file still holds that passage. Reason: such a brick still says "the first file has this line too". In
     tests with three versions of a file, the first one edited, the third was then quoted with the new line of the first.
     For this, by_reference() now also gives the names of the files a passage was read in, and takes names.
  2. echo() has a new argument, later: when a file is edited, it is also shown the files that were compiled after it, by
     contrast lines only. Reason: a file that stood first had read nothing, so its changed line was never read next to the
     same line of the others; one import line, changed in the first of eight configs, was then mostly quoted as it stands
     in the other seven. The file keeps its place in the order. Near twins among the later files are left out: shown by
     their old lines, they made the reader swap the two files; they read this one whole when they are compiled again.
  3. A long line is compared clause by clause. So sheets of rules that share most of their sentences are near twins now:
     they stand in front whole, and repairs() watches them. Reason: shown only by the words that differ, they were read
     right, but in some answers only after 8,000 to 34,000 tokens of thinking.

All other files are shown the same lines as in versions 7 and 8, text for text.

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
other. So a new file is shown its near twins whole, up to three, and the bricks must be watched: a passage that a brick
holds only as "same as before" must stand in a mounted file before it, and still in every file it was read in. repairs()
names the bricks to compile again after a file was removed or edited, and when two decks are joined. Where nothing can be
compiled again, use twins=0: all copies stay possible, but the model thinks much longer about near twins, sometimes
without an end.

A front is made from the texts of other files, never from their bricks, so bricks can be compiled in any order.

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


def _cut(line: str) -> list[str]:
    """The line, or, if it is long, its clauses: two sheets of rules share most of a paragraph, but not all of it."""
    if len(line.split()) <= LONG:
        return [line.strip()]
    return [piece for piece in re.split(r"(?<=[.,;:!?]) +", line.strip()) if _says(piece)]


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
        self.pieces = [piece for i in self.telling for piece in _cut(self.lines[i])]  # what is compared for near twins
        self.said = set(self.pieces)
        self.threes = {tuple(self.pieces[n : n + SHARED]) for n in range(len(self.pieces) - SHARED + 1)}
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
    """The share of lines, and of clauses of long lines, that stand word for word in the other file too, from the side
    where it is smaller."""
    return len(one.said & two.said) / max(len(one.said), len(two.said)) if one.said and two.said else 0.0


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


def by_reference(
    earlier: Mapping[Hashable, str], this_file: str, twins: int = TWINS, chain: bool = False
) -> list[tuple[int, int, list[Hashable]]]:
    """The passages of this file that it has read in files that stood whole in front of it, and the names of these files.
    The brick keeps such a passage only as "same as before", and it knows that these files have it too. Store this list
    with the brick, repairs() asks for it. The numbers are those of the first and the last line of the passage, counted
    without lines that say nothing; a long line counts clause by clause. earlier: body by name.

    chain=True: for a brick of the chain, which has read every earlier file whole. There a passage counts when it has at
    least three equal lines in a row, a single line only when the other file is a near twin."""
    files, new = {name: _File(text) for name, text in earlier.items()}, _File(this_file)
    if chain:
        near = [name for name, old in files.items() if _equal(old, new) >= TWIN]
    else:
        near = [list(files)[i] for i in _shown(list(files.values()), new, twins)[1]]
    out: list[tuple[int, int, list[Hashable]]] = []
    last = -1  # the last three lines that belong to the passage at the end of the list
    for n in range(len(new.pieces) - SHARED + 1):
        three = tuple(new.pieces[n : n + SHARED])
        if who := [name for name in (files if chain else near) if three in files[name].threes]:
            first = out.pop()[0] if out and last == n - 1 and out[-1][2] == who else n
            out.append((first, n + SHARED - 1, who))
            last = n
    inside = {i for first, end, _ in out for i in range(first, end + 1)}
    for i, piece in enumerate(new.pieces):
        if i not in inside and (who := [name for name in near if piece in files[name].said]):
            out.append((i, i, who))
    return sorted(out, key=lambda passage: passage[:2])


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
    later: Sequence[str] = (),
) -> str:
    """The text a file is compiled behind. whole_pages ends a text on a whole page, as it does for real files; without it
    the engine glues its own filler to the title of the brick. slot0 must end on a whole page already. later: only when a
    file is compiled again after an edit, the files that come after it, as they are now."""
    new = _File(this_file)
    others = [text for text in later if _equal(_File(text), new) < TWIN]
    return slot0 + "".join(map(whole_pages, shown(files_in_front, this_file, twins) + shown(others, this_file, 0)))


def _held(passage: Sequence[str], files: Sequence[_File]) -> bool:
    """Does this passage stand in these files? Of three lines or more, every three in a row must stand in one of them."""
    if len(passage) < SHARED:
        return all(any(piece in file.said for file in files) for piece in passage)
    threes = (tuple(passage[n : n + SHARED]) for n in range(len(passage) - SHARED + 1))
    return all(any(three in file.threes for file in files) for three in threes)


def repairs(
    mounted: Mapping[Hashable, str], reference: Mapping[Hashable, Collection[tuple[int, int, Collection[Hashable]]]]
) -> list[Hashable]:
    """Which bricks have to be compiled again, each behind the mounted files that come before it. Ask after a file was
    removed or edited, and when two decks are joined.

    mounted: body by name as it is now, in the order in which the files were compiled first. reference: by_reference() of
    every brick, as it was when that brick was compiled. A brick is named

      - when a passage that it holds only as "same as before" stands in no mounted file before it any more,
      - when a file in which it has read this passage was edited and has it no longer: the brick would still say that
        this file has it,
      - when it has never read the near twin before it.

    Of bricks made with echo() only near twins are ever named."""
    files = {name: _File(text) for name, text in mounted.items()}
    before: list[_File] = []
    again: list[Hashable] = []
    for name, this in files.items():
        same = [(this.pieces[first : last + 1], who) for first, last, who in reference.get(name, ())]
        read = {piece for passage, _ in same for piece in passage}
        if (
            any(not _held(passage, before) for passage, _ in same)
            or any(not _held(passage, [files[old]]) for passage, who in same for old in who if old in files)
            or any(_equal(old, this) >= TWIN and 2 * len(read & old.said) < len(this.said & old.said) for old in before)
        ):
            again.append(name)
        before.append(this)
    return again


def left_in_front(files_in_front: Sequence[str], this_file: str, twins: int = TWINS) -> dict[int, list[str]]:
    """Which earlier files left lines in the front of this file, and which lines (title included). For "forget" and for
    hidden files: a brick whose front holds a line of such a file has to be compiled again without it."""
    return {i: [line for line in text.split("\n") if line.strip()] for i, text in enumerate(shown(files_in_front, this_file, twins))}

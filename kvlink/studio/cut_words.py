"""Which sentences of a text repeat what the person has cut out of a file.

A model has written an answer while the passage was there. After the cut a sentence of it goes no further if it has one of these, and of all
that models may read it stands only in the passage:
- a number of two digits or more, however its digits are grouped, a word with a digit in it, or a name (a capital inside a sentence),
- a word that is what a line is about: the last one behind ":", "=" or "is", or one of a passage of up to four words ("The password is swordfish"),
- two words, also names in code, that stand together in one sentence or line of the passage,
- four words in a row.
What the person has typed in the conversation counts as readable: it goes to the model anyway.

One ordinary word alone is not enough: whoever cuts a page to make room cuts many words that a small project has nowhere else, and then a third of
the conversation would go. Measured on long answers of a real model; docs/CHANGES.md has the numbers, under December 28, 2026.

The same thing in other words ("over four million", a translation), and a single digit, are not found. Nothing here knows of files or of a list;
see `cut_answers`.
"""
from __future__ import annotations

import re
from typing import Collection, Iterable, Iterator, NamedTuple, Optional

from kvlink.studio.mem_search import SMALL_WORDS

ROW = 4  # words. Three in a row are often a turn of speech, and a short sentence has four
FEW = 40  # so many words are looked for one by one in a text; with more of them it is quicker to take the text apart once
MANY_CAPITALS = 1 / 5  # of the words inside sentences. German has more and English fewer: where every noun has a capital it makes no name
ENOUGH = 20  # words; in fewer the share says nothing, and one name in "We fire Al in May" is a fifth

_SAY_NOTHING = SMALL_WORDS | {"true", "false", "none", "null", "nil", "off"}
_TOKEN = re.compile(r"\w+|[%€$£]")
_GAP = r"[ \u00a0\u202f.,'’_-]?"  # what stands between the digits of one number: 4,200,000, 4 200 000, 47 11, 2027-03-14
_DIGITS = re.compile(r"\d+(?:[ \u00a0\u202f.,'’_-]\d+)*")  # digits with such gaps
_THOUSANDS = re.compile(r"(?<![\w.,])\d{1,3}(?:([ \u00a0\u202f.,'’])\d{3})(?:\1\d{3})*(?!\w)")
_CHAIN = re.compile(r"(?<!\w)\d+(?:[ \u00a0\u202f.,'’-]\d+)+(?!\w)")
_CAMEL = re.compile(r"[^\W\d_A-Z][A-Z]")
_VALUE = re.compile(r"(?:[:=]|\b(?:is|are|was|were|called|named|ist|sind|war|heißt|est|es)\b)[\s\"'“‘„`*(]*([^\W\d]{3,})[\s\"'”’“`*.!?;,)]*$", re.IGNORECASE)
_SENTENCE = re.compile(r"(?<=[.!?…])[\"'”’)\]*_`]*\s+(?=[\"'“‘(\[*_`]*[^\W_a-z])|(?<=[。！？])")
_FENCE = re.compile(r"\s*(?:```|~~~)")
_NO_GAPS = re.compile("[\u0e00-\u0e7f\u3040-\u30ff\u3400-\u9fff]{2,}")  # Thai, Japanese, Chinese: no gaps between words


class Units(NamedTuple):
    """What a passage could give away, in small letters; a number as its digits alone. One of `sure`, `numbers` or `rows` is enough, of `plain` it
    takes two that stand together in one of the `lines`."""

    sure: frozenset[str] = frozenset()
    numbers: frozenset[str] = frozenset()
    plain: frozenset[str] = frozenset()
    rows: frozenset[tuple[str, ...]] = frozenset()
    lines: frozenset[frozenset[str]] = frozenset()

    def without(self, other: "Units") -> "Units":
        return Units(*(a - b for a, b in zip(self[:4], other[:4])), self.lines)

    def within(self, other: "Units") -> "Units":
        return Units(*(a & b for a, b in zip(self[:4], other[:4])), self.lines)

    def __bool__(self) -> bool:
        return any(map(len, self[:4]))

    def enough(self) -> bool:
        """Whether a sentence with all of it would go."""
        return bool(self.sure or self.numbers or self.rows) or any(len(line & self.plain) > 1 for line in self.lines)


NOTHING = Units()


def union(some: Iterable[Units]) -> Units:
    some = list(some)
    return Units(*(frozenset().union(*(u[i] for u in some)) for i in range(5))) if some else NOTHING


def _tokens(text: str) -> list[str]:
    found, out = _TOKEN.findall(text.casefold()), []  # type: ignore[var-annotated]
    if text.isascii() or not _NO_GAPS.search(text):
        return found
    for t in found:
        out += [t[i : i + 2] for i in range(len(t) - 1)] if _NO_GAPS.fullmatch(t) else [t]
    return out


def _rows(tokens: list[str]) -> set[tuple[str, ...]]:
    rows = zip(*(tokens[i:] for i in range(ROW)))
    return {r for r in rows if sum(t not in _SAY_NOTHING and (len(t) > 1 or not t.isalpha()) for t in r) >= 2}


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def _numbers(passage: str) -> set[str]:
    """Each run of digits, and those that belong together as one. Of 4,200,000 the 200 says nothing."""
    alone = _THOUSANDS.sub(" ", passage)
    whole = {_digits(m[0]) for where in (_THOUSANDS, _CHAIN) for m in where.finditer(passage)}
    return whole | {m for m in re.findall(r"(?<!\w)\d+(?!\w)", alone) if len(m) > 1}


def units(passage: str, prose: bool = True) -> Units:
    """Everything in a passage that could give it away. Which of it stands elsewhere too is another question. `prose`: not of a program, where a
    capital makes a class and no name."""
    sure, plain, names, lines = set(), set(), set(), []  # type: ignore[var-annotated]
    inside = 0
    for line in passage.split("\n"):
        for a, b in _sentences(line, 0):
            here, first = set(), True
            for m in _TOKEN.finditer(line, a, b):
                word, low = m[0], m[0].casefold()
                if any(c.isdigit() for c in word):
                    sure |= set() if word.isdigit() else {low}
                elif _NO_GAPS.fullmatch(word):
                    here.update(_tokens(word))
                elif len(word) > 1 and low not in _SAY_NOTHING:
                    if word[0].isupper() and not first and "_" not in word and not _CAMEL.search(word):
                        names.add(low)
                    if len(word) > 2:
                        here.add(low)
                inside += not first
                first = False
            if m := _VALUE.search(line[a:b]):
                sure |= {m[1].casefold()} - _SAY_NOTHING
            plain |= here
            lines.append(frozenset(here))
    tokens = _tokens(passage)
    if prose and (inside < ENOUGH or len(names) <= MANY_CAPITALS * inside):
        sure |= names
    if len(tokens) <= ROW:
        sure |= plain
    return Units(frozenset(sure), frozenset(_numbers(passage)), frozenset(plain - sure), frozenset(_rows(tokens)), frozenset(x for x in lines if len(x) > 1))


def _number(digits: str) -> "re.Pattern[str]":
    return re.compile(rf"(?<!\d){_GAP.join(digits)}(?!\d)")


def _numbers_at(low: str, wanted: Collection[str]) -> Iterator[tuple[int, str]]:
    """Where these numbers begin in a text, however their digits are grouped there. A table that was cut out has thousands: then the text is gone
    through once, and not once for each."""
    if len(wanted) <= FEW:
        yield from ((m.start(), n) for n in wanted if n[0] in low for m in _number(n).finditer(low))
        return
    sizes = {len(n) for n in wanted}
    longest = max(sizes)
    for run in _DIGITS.finditer(low):
        groups = [(m.start(), m[0]) for m in re.finditer(r"\d+", run[0])]
        for i, (at, _) in enumerate(groups):
            digits = ""
            for _, more in groups[i:]:
                digits += more
                if len(digits) > longest:
                    break
                if len(digits) in sizes and digits in wanted:
                    yield run.start() + at, digits


def _sentences(line: str, at: int) -> list[tuple[int, int]]:
    cuts = [0, *(m.end() for m in _SENTENCE.finditer(line)), len(line)]
    return [(at + a, at + b) for a, b in zip(cuts, cuts[1:]) if b > a]


def pieces(text: str) -> list[tuple[int, int]]:
    """Where the sentences of a text stand. A line in a block of code or a row of a table is one."""
    out, at, code = [], 0, False
    for line in text.split("\n"):
        if _FENCE.match(line):
            code = not code
        elif line.strip():
            out += [(at, at + len(line))] if code or line.lstrip().startswith("|") else _sentences(line, at)
        at += len(line) + 1
    return out


def those_in(wanted: Units, text: str) -> Units:
    """Which of these stand in this text."""
    if not wanted:
        return NOTHING
    low = text.casefold()
    words = wanted.sure | wanted.plain
    near = {w for w in words if w in low} if len(words) <= FEW else words
    in_rows = {w for r in wanted.rows for w in r}
    in_rows = {w for w in in_rows if w in low} if len(in_rows) <= FEW else in_rows
    rows = {r for r in wanted.rows if in_rows.issuperset(r)}
    tokens = _tokens(low) if near or rows else []
    there = near.intersection(tokens)
    return Units(
        wanted.sure & there, frozenset(n for _, n in _numbers_at(low, wanted.numbers)), wanted.plain & there,
        frozenset(rows.intersection(zip(*(tokens[i:] for i in range(ROW))))), wanted.lines)


def _places(low: str) -> Iterator[tuple[int, str]]:
    for m in _TOKEN.finditer(low):
        if _NO_GAPS.fullmatch(m[0]):
            yield from ((m.start() + i, m[0][i : i + 2]) for i in range(len(m[0]) - 1))
        else:
            yield m.start(), m[0]


def repeats(text: str, only: Units) -> list[tuple[int, int]]:
    """The sentences of this text that repeat the passage. `only`: what stands in the passage alone."""
    if not only or not (here := those_in(only, text)):
        return []
    low = "".join(c if len(d := c.casefold()) != 1 else d for c in text)  # as long as the text, so that the places are those of the text
    hit = {i for i, _ in _numbers_at(low, here.numbers)}
    tokens = list(_places(low))
    hit |= {i for i, t in tokens if t in here.sure}
    if here.rows:
        hit |= {tokens[i + k][0] for i, r in enumerate(zip(*([t for _, t in tokens[k:]] for k in range(ROW)))) if r in here.rows for k in range(ROW)}
    plain = [(i, t) for i, t in tokens if t in here.plain]
    together = [some for line in here.lines if len(some := line & here.plain) > 1]

    def two(a: int, b: int) -> bool:
        said = {t for i, t in plain if a <= i < b}
        return len(said) > 1 and any(len(said & some) > 1 for some in together)

    return [(a, b) for a, b in pieces(text) if any(a <= i < b for i in hit) or two(a, b)]


def without(text: str, gone: Collection[tuple[int, int]], why: str) -> Optional[str]:
    """The text with a mark in place of these sentences, one for those that follow each other. None: hardly anything of it is left."""
    if not gone:
        return text
    every = pieces(text)
    if 2 * sum(b - a for a, b in gone) > sum(b - a for a, b in every):
        return None
    out, at, last = [], 0, -1
    for i, (a, b) in enumerate(every):
        if (a, b) not in gone:
            continue
        if last < 0 or last != i - 1:
            out += [text[at:a], f"[{why}]", " " if text[a:b][-1:].isspace() else ""]
        at, last = b, i
    return "".join([*out, text[at:]])

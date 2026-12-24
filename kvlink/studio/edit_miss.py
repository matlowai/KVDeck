"""What a model is told when the old_text of an edit does not fit. Nothing is ever changed here.

`text` is the file as the model may read it (what `read_file` shows: without what the person cut out). Only that text
is searched and quoted. Where there is doubt the answer is None, and the tool says what it has always said.
"""
from __future__ import annotations

import bisect
import collections
import difflib
import re
from typing import Optional

from kvlink.studio import cuts, line_ends

# "Near": score = 1 - edit distance over lines / lines of old_text. At least NEAR, and LEAD above any other place.
NEAR, LEAD = 0.8, 0.1
# Limits, so that the answer comes at once. Beyond one of them nothing is said.
MOST_TEXT, MOST_OLD, MOST_LINE, MOST_PLACES, MOST_COMPARED, MOST_SHOWN = 3_000_000, 40, 300, 12, 2_000_000, 2400


class _TooMuch(Exception):
    pass


class _Known(dict):
    """Costs of pairs of lines that were compared, and the work done for them."""

    work = 0


def _lines(text: str) -> list[str]:
    return text.removesuffix("\n").split("\n")


def _gap(line: str) -> float:
    return 1.0 if line.strip() else 0.25


def _cost(a: str, b: str, known: _Known) -> float:
    """0: the same line. 0.1: the same but for blanks around it. Else the share of letters that differ, if under 0.4."""
    if a == b:
        return 0.0
    x, y = a.strip(), b.strip()
    if x == y:
        return 0.1
    if not x or not y or max(len(x), len(y)) > MOST_LINE or 2 * min(len(x), len(y)) <= 0.6 * (len(x) + len(y)):
        return 1.0
    got = known.get((x, y))
    if got is None:
        known.work += len(x) * len(y)  # about what one comparison takes
        if known.work > MOST_COMPARED:
            raise _TooMuch
        m = difflib.SequenceMatcher(None, x, y, autojunk=False)
        ratio = m.ratio() if m.quick_ratio() > 0.6 else 0.0
        got = known[x, y] = 1.0 - ratio if ratio > 0.6 else 1.0
    return got


def _ends(part: list[str], old: list[str], known: _Known, first: int = 0, skew: int = 0, band: Optional[int] = None) -> list[tuple[float, int, int]]:
    """(score, start, end) of the best stretch that ends at each line of `part`.

    `band`: `old` is expected to begin at line `skew` of `part`; its lines are only compared that far from there."""
    n = len(old)
    prev = [(0.0, 0)]
    for s in old:
        prev.append((prev[-1][0] + _gap(s), 0))
    out = []
    for j, line in enumerate(part, 1):
        cur = [(0.0, j)] + [(1e9, j)] * n
        low, high = (1, n) if band is None else (max(1, j - skew - band), min(n, j - skew + band))
        for i in range(low, high + 1):
            s = old[i - 1]
            cur[i] = min(
                (prev[i - 1][0] + _cost(s, line, known), prev[i - 1][1]),
                (cur[i - 1][0] + _gap(s), cur[i - 1][1]),
                (prev[i][0] + _gap(line), prev[i][1]),
            )
        prev = cur
        distance, start = cur[n]
        if start < j and distance < 1e9:
            out.append((1 - distance / n, first + start, first + j))
    return out


def _starts(text: str, lines: list[str], old: list[str], by_words: bool = True) -> Optional[list[int]]:
    """Where a stretch like `old` may begin: by lines and rare words of it that stand in the file. None: too many places."""
    votes: collections.Counter[int] = collections.Counter()
    wanted: dict[str, list[int]] = collections.defaultdict(list)
    for k, s in enumerate(old):
        if len(s.strip()) >= 4:
            wanted[s.strip()].append(k)
    found: dict[str, list[int]] = collections.defaultdict(list)
    for j, line in enumerate(lines):
        s = line.strip()
        if s in wanted:
            found[s].append(j)
    for s, at in found.items():
        if len(at) <= 200:
            for j in at:
                for k in wanted[s]:
                    votes[j - k] += 1.0 / len(at)
    words: dict[str, int] = {}
    for k, s in enumerate(old if by_words else []):
        for w in sorted(re.findall(r"\w{3,}", s), key=len, reverse=True)[:3]:
            words.setdefault(w, k)
    breaks = [m.start() for m in re.finditer("\n", text)] if words else []
    for w, k in list(words.items())[:60]:
        many = text.count(w)
        if not 0 < many <= 40:
            continue
        at_char = text.find(w)
        while at_char >= 0:
            votes[bisect.bisect_left(breaks, at_char) - k] += 1.0 / many
            at_char = text.find(w, at_char + len(w))
    ranked: list[tuple[int, float]] = []
    taken: set[int] = set()
    for start, v in sorted(votes.items(), key=lambda x: (-x[1], x[0])):
        if start not in taken:
            ranked.append((start, v))
            taken.update(range(start - 2, start + 3))
            if len(ranked) > MOST_PLACES:
                break
    if len(ranked) > MOST_PLACES and ranked[MOST_PLACES][1] >= 0.8 * ranked[0][1]:
        return None  # more places than are compared here could be as good
    # A place with far fewer lines and words in common than the first cannot come near it.
    return [start for start, v in ranked[:MOST_PLACES] if v >= 0.25 * ranked[0][1]]


def _nearest(text: str, lines: list[str], old: list[str]) -> Optional[tuple[int, int]]:
    """The one stretch of lines near `old`, or None."""
    n, known = len(old), _Known()
    margin = max(3, n // 4)
    places: list[tuple[float, int, int]] = []
    seen: list[int] = []

    def compare(starts: list[int]) -> None:
        for s in starts:
            if all(abs(s - other) > 2 for other in seen):
                seen.append(s)
                a, b = max(0, s - margin), min(len(lines), s + n + margin)
                places.extend(_ends(lines[a:b], old, known, a, s - a, margin))

    def best() -> tuple[float, int, int]:
        return max(places, key=lambda p: (p[0], p[2] - p[1]))

    try:
        compare(_starts(text, lines, old) or [])
        if not places or best()[0] < NEAR - 1e-9:
            return None
        # A twin of the place found may hold none of the rare words of old_text. Look for it by the lines that were found.
        there = lines[best()[1]:best()[2]]
        twins = _starts(text, lines, there, by_words=len(there) <= 3)  # longer twins share whole lines
        if twins is None:
            return None
        compare(twins)
    except _TooMuch:
        return None
    if not places:
        return None
    score, a, b = best()
    second = max((p[0] for p in places if p[2] <= a or p[1] >= b), default=0.0)
    return (a, b) if score >= NEAR - 1e-9 and score - second >= LEAD - 1e-9 else None


def _done(text: str, lines: list[str], old: list[str], new: list[str]) -> Optional[tuple[int, int]]:
    """Where `new` stands already, at the one place that `old` speaks of."""
    if sum(bool(s.strip()) for s in new) < 2 or sum(len(s.strip()) for s in new) < 20:
        return None  # one line, or a short one, stands somewhere by chance
    had = {s.strip() for s in old}
    if not any(s.strip() and s.strip() not in had for s in new):
        return None  # only takes lines away: that the rest is there says nothing
    piece, whole = "\n" + "\n".join(new) + "\n", "\n" + text.removesuffix("\n") + "\n"
    at = whole.find(piece)
    if at < 0 or whole.find(piece, at + 1) >= 0:
        return None
    a = whole.count("\n", 0, at)
    b = a + len(new)
    try:
        like = max((p[0] for p in _ends(lines[a:b], old, _Known())), default=0.0)
    except _TooMuch:
        return None
    return (a, b) if like >= 0.5 else None


def _short(line: str) -> str:
    return f"`{line[:100]}{'...' if len(line) > 100 else ''}`"


def _differences(old: list[str], there: list[str]) -> list[str]:
    if [s.strip() for s in old] == [s.strip() for s in there]:
        return ["- only the blanks differ (indent or line ends)"]
    said: list[str] = []
    for op, i, i2, j, j2 in difflib.SequenceMatcher(None, old, there, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        pairs = min(i2 - i, j2 - j)
        said += [f"- yours {_short(old[i + k])} / file {_short(there[j + k])}" for k in range(pairs)]
        said += [f"- your line {_short(s)} is not there" for s in old[i + pairs:i2]]
        said += [f"- the file has {_short(s)}, which you left out" for s in there[j + pairs:j2]]
    return said[:3] + (["- and more"] if len(said) > 3 else [])


def _span(a: int, b: int) -> str:
    return f"line {a + 1}" if b - a == 1 else f"lines {a + 1}-{b}"


def edit_miss(text: str, path: str, old_text: str, new_text: str, *, tool: str = "edit_file", read: str = "read_file") -> Optional[str]:
    """The message for an edit whose old_text does not stand exactly once in `text`, or None for the tool's own words."""
    old_text, new_text = line_ends.plain(old_text), line_ends.plain(new_text)
    if not old_text.strip() or len(text) > MOST_TEXT:
        return None
    count = text.count(old_text)
    if count == 1:
        return None
    if count > 1:
        at, i = [], text.find(old_text)
        while i >= 0 and len(at) < 8:
            at.append(str(text.count("\n", 0, i) + 1))
            i = text.find(old_text, i + len(old_text))
        more = " and more" if count > len(at) else ""
        return (f"old_text matched {count} times in {path}, at lines {', '.join(at)}{more}. Nothing changed. "
                "Send it again with more lines around the one you mean, so that it stands once.")
    old, lines = _lines(old_text), _lines(text)
    if len(old) > MOST_OLD or sum(len(s.strip()) for s in old) < 8:
        return None
    near = _nearest(text, lines, old)
    done = _done(text, lines, old, _lines(new_text)) if new_text.strip() else None
    if near and lines[near[0]:near[1]] == _lines(new_text):
        done = near  # the one place that old_text speaks of reads as new_text already
    if done and (near is None or (done[0] <= near[0] and near[1] <= done[1])):
        return f"{tool} changed nothing: this text is already in {path}, at {_span(*done)}. Do not send it again."
    if near is None:
        return None
    a, b = near
    there = lines[a:b]
    block = "\n".join(there)
    # Next to a cut the lines are not offered: an edit there is refused anyway.
    if text.count(block) != 1:
        return None
    at = text.find(block)
    if any(at < m.end() + cuts.SIDE and at + len(block) > m.start() - cuts.SIDE for m in cuts.MARKS.finditer(text)):
        return None
    head = f"{tool} changed nothing: old_text is not in {path}."
    if len(block) > MOST_SHOWN:
        return f"{head}\nNearest place: {_span(a, b)}. Read them with {read} and send old_text again exactly as they stand there."
    return "\n".join([
        head,
        f"Nearest place, {_span(a, b)}. Did you mean this?",
        "<<<<<<<",
        block,
        ">>>>>>>",
        "It differs from your old_text here:",
        *_differences(old, there),
        f"If this is the place, call {tool} again with these lines as old_text, and keep in new_text every one of them "
        f"that you did not mean to change. If not, {read} {_span(a, b)}.",
    ])

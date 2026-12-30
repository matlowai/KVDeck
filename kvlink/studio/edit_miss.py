"""What a model is told when the old_text of an edit does not fit. Nothing is ever changed here.

`text` is the file as the model may read it (what `read_file` shows: without what the person cut out). Only that text
is searched and quoted. A place is named only where it is the one: by nearly equal lines (`_nearest`, short old_text),
else by the rare lines that are equal (`_anchored`). Where neither is sure, only what is certain is said: which line of
old_text is the first that the file does not have, and where its other lines stand if they stand once (`_stops`).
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
# Limits, so that the answer comes at once. MOST_TEXT: a larger file is not looked at. MOST_LINE: a longer line is neither
# compared letter by letter nor quoted. MOST_PLACES: so many places are compared. MOST_COMPARED: letters times letters,
# about 30 ms of comparing. MOST_SHOWN: letters of the file in one answer, about 600 tokens.
MOST_TEXT, MOST_LINE, MOST_PLACES, MOST_COMPARED, MOST_SHOWN = 3_000_000, 300, 12, 2_000_000, 2400
# Line by line, every line against every line, is done up to DP_OLD lines: the work grows with the square, and at 40
# lines it is about 20 ms. A longer old_text is placed by its equal lines alone.
DP_OLD = 40
# Up to so many lines the place is shown whole, ready to be sent back. Of a longer one most lines are those that the
# model has just sent, so only the places that differ are shown, each with one line around it.
WHOLE = 20
# A line of fewer than TELLING letters (a bracket, `else:`), or one that stands more than COMMON times, places nothing.
TELLING, COMMON = 4, 50
# Fewer letters than this in lines that are equal can be equal by chance.
ENOUGH = 20
MOST_LINES = 200_000  # lines compared to find the stretches that old_text and the file share: about 30 ms
DEFINES = re.compile(r"(?:(?:export|public|private|protected|static|async|pub)\s+)*(?:def|class|function|func|fn|struct|interface)\s+\w")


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


def _nearest(text: str, lines: list[str], old: list[str]) -> tuple[Optional[tuple[int, int]], bool]:
    """(the one stretch of lines near `old` or None, whether two or more stretches are about as near: then nobody may choose)."""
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
            return None, False
        # A twin of the place found may hold none of the rare words of old_text. Look for it by the lines that were found.
        there = lines[best()[1]:best()[2]]
        twins = _starts(text, lines, there, by_words=len(there) <= 3)  # longer twins share whole lines
        if twins is None:
            return None, True
        compare(twins)
    except _TooMuch:
        return None, False
    if not places:
        return None, False
    score, a, b = best()
    second = max((p[0] for p in places if p[2] <= a or p[1] >= b), default=0.0)
    if score < NEAR - 1e-9:
        return None, False
    return ((a, b), False) if score - second >= LEAD - 1e-9 else (None, True)


def _done(text: str, lines: list[str], old: list[str], new: list[str]) -> Optional[tuple[int, int]]:
    """Where `new` stands already, at the one place that `old` speaks of."""
    if sum(bool(s.strip()) for s in new) < 2 or sum(len(s.strip()) for s in new) < ENOUGH:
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
    if len(old) > DP_OLD or len(new) > DP_OLD:
        like = difflib.SequenceMatcher(None, [s.strip() for s in old], [s.strip() for s in lines[a:b]], autojunk=False).ratio()
    else:
        try:
            like = max((p[0] for p in _ends(lines[a:b], old, _Known())), default=0.0)
        except _TooMuch:
            return None
    return (a, b) if like >= 0.5 else None


def _anchored(plain: list[str], old: list[str]) -> Optional[tuple[int, int]]:
    """The one stretch of lines that holds most of the rare lines of `old`, in their order, or None.

    `plain` is the file and `old` the old_text, both without the blanks around each line. At least 3 lines and half of the
    telling lines of `old` have to be there, as much as two lines that stand once. No other stretch may weigh half as much,
    or hold three quarters as many lines: a copy of a function has the same lines, none of them rare."""
    n = len(old)
    wanted = {s for s in old if len(s) >= TELLING}
    count = collections.Counter(s for s in plain if s in wanted)
    weight = {s: 1.0 / c for s, c in count.items() if c <= COMMON}
    telling = sum(len(s) >= TELLING for s in old)
    if telling < 3 or not weight:
        return None
    wheres: dict[str, list[int]] = collections.defaultdict(list)
    for k, s in enumerate(old):
        if s in weight:
            wheres[s].append(k)
    votes: collections.Counter[int] = collections.Counter()
    for j, s in enumerate(plain):
        for k in wheres.get(s, ()):
            votes[j - k] += weight[s]
    slack = max(3, n // 2)  # as far as lines left out or put in may move the rest
    starts: list[int] = []
    for start, _ in sorted(votes.items(), key=lambda x: (-x[1], x[0])):
        if all(abs(start - other) > slack for other in starts):
            starts.append(start)
            if len(starts) == MOST_PLACES:
                break
    found: list[tuple[float, int, int, int]] = []  # weight, lines matched, start, end
    mine = [k for k, s in enumerate(old) if s in weight]  # the other lines are not compared: blank ones make it slow
    at = [j for j, s in enumerate(plain) if s in weight]
    for start in starts:
        theirs = at[bisect.bisect_left(at, start - slack) : bisect.bisect_left(at, start + n + slack)]
        m = difflib.SequenceMatcher(None, [old[k] for k in mine], [plain[j] for j in theirs], autojunk=False)
        pairs = [(mine[i + t], theirs[j + t]) for i, j, size in m.get_matching_blocks() for t in range(size)]
        if pairs:
            (k, j), (k2, j2) = pairs[0], pairs[-1]
            found.append((sum(weight[old[i]] for i, _ in pairs), len(pairs), max(0, j - k), min(len(plain), j2 + n - k2)))
    if not found:
        return None
    w, many, a, b = max(found, key=lambda f: (f[0], f[1]))
    if many < 3 or 2 * many < telling or w < 2.0 - 1e-9:
        return None
    if any(2 * other >= w or 4 * others >= 3 * many for other, others, x, y in found if y <= a or x >= b):
        return None
    return a, b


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


def _near_cut(text: str, lines: list[str], a: int, b: int) -> bool:
    at = sum(len(s) + 1 for s in lines[:a])
    end = at + sum(len(s) + 1 for s in lines[a:b])
    return any(at < m.end() + cuts.SIDE and end > m.start() - cuts.SIDE for m in cuts.MARKS.finditer(text))


def _parts(lines: list[str], old: list[str], a: int, b: int) -> tuple[list[str], int]:
    """The places where lines a to b differ from `old`, as far as MOST_SHOWN lets them be quoted, and how many are not."""
    groups: list[list[tuple[str, int, int, int, int]]] = []
    for op in difflib.SequenceMatcher(None, old, lines[a:b], autojunk=False).get_opcodes():
        if op[0] == "equal":
            continue
        if groups and op[1] - groups[-1][-1][2] <= 2:  # their lines around them would meet
            groups[-1].append(op)
        else:
            groups.append([op])
    out: list[str] = []
    room, left = MOST_SHOWN, 0
    for group in groups:
        i, i2, j, j2 = group[0][1], group[-1][2], group[0][3], group[-1][4]
        x, y = max(a, a + j - 1), min(b, a + j2 + 1)
        block = "\n".join(lines[x:y])
        if len(block) > room or any(len(s) > MOST_LINE for s in lines[x:y]):
            left += 1
            continue
        room -= len(block)
        out += [f"At {_span(x, y)} the file has:", "<<<<<<<", block, ">>>>>>>", *_differences(old[i:i2], lines[a + j : a + j2])]
    return out, left


def _show(text: str, lines: list[str], old: list[str], a: int, b: int, head: str, tool: str, read: str) -> Optional[str]:
    """The message that names lines a to b as the place meant. None: nothing of it may be quoted."""
    there = lines[a:b]
    block = "\n".join(there)
    # Next to a cut the lines are not offered: an edit there is refused anyway.
    if text.count(block) != 1 or _near_cut(text, lines, a, b):
        return None
    if len(there) <= WHOLE and len(old) <= DP_OLD and len(block) <= MOST_SHOWN:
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
    if [s.strip() for s in old] == [s.strip() for s in there]:
        first = next(k for k in range(len(there)) if old[k] != there[k])
        return (f"{head}\nNearest place, {_span(a, b)}: only the blanks differ (indent or line ends), first at line {a + first + 1}, "
                f"which reads {_short(there[first])}. Send old_text with the indent of the file.")
    parts, more = _parts(lines, old, a, b)
    if not parts:
        return f"{head}\nNearest place: {_span(a, b)}. Read them with {read} and send old_text again exactly as they stand there."
    rest = (f"It differs in {more} more place{'s' if more > 1 else ''}, not shown: {read} {_span(a, b)}." if more
            else "Its other lines stand there as you sent them.")
    return "\n".join([
        head,
        f"Nearest place, {_span(a, b)}. It differs from your old_text here:",
        *parts,
        rest,
        f"If this is the place, call {tool} again with old_text as the file has it: all of it, or only the few lines around "
        "what you change, as long as they stand once.",
    ])


def _stops(lines: list[str], plain: list[str], old: list[str], head: str) -> Optional[str]:
    """Without a sure place: the first line of `old` that the file does not have, and where other lines of it stand, if once."""
    mine = [s.strip() for s in old]
    absent, run, first = None, None, False
    wanted = set(mine)
    at: dict[str, list[int]] = collections.defaultdict(list)
    for j, s in enumerate(plain):
        if s in wanted:
            at[s].append(j)
    absent = next((k for k, s in enumerate(mine) if s and s not in at), None)

    # Every stretch of lines that old_text and the file share and that holds a line which is not too common.
    shared: list[tuple[int, int, int]] = []  # first line of old, line of the file, how many
    reached: dict[int, int] = {}
    work = 0
    for k, s in enumerate(mine):
        if len(s) < TELLING or len(at.get(s, ())) > COMMON:
            continue
        for j in at.get(s, ()):
            if k < reached.get(j - k, 0):
                continue
            i, end = k, k + 1
            while i and j - k + i and mine[i - 1] == plain[j - k + i - 1]:
                i -= 1
            while end < len(mine) and j - k + end < len(plain) and mine[end] == plain[j - k + end]:
                end += 1
            reached[j - k] = end
            shared.append((i, j - k + i, end - i))
            work += end - i
            if work > MOST_LINES:
                return None

    def told(i: int, j: int, size: int) -> Optional[tuple[int, int, int]]:
        """(first line of old, how many, line of the file) if these lines say something and stand once."""
        while size and not mine[i + size - 1]:
            size -= 1
        while size and not mine[i]:
            i, j, size = i + 1, j + 1, size - 1
        # One line, or two of twenty, stand somewhere by chance: a place takes 2 lines that are half of old_text, or 3.
        # The line that names a function or class is one that says which place is meant.
        filled = sum(map(bool, mine[i : i + size]))
        few = filled < 2 or filled < 3 and 2 * filled < sum(map(bool, mine))
        if sum(map(len, mine[i : i + size])) < ENOUGH or few and not DEFINES.match(mine[i]):
            return None
        part = mine[i : i + size]
        rare = min(range(size), key=lambda t: len(at.get(part[t], ())))
        where = at.get(part[rare], [])
        if len(where) > COMMON:
            return None
        twice = [x for x in where if x >= rare and plain[x - rare : x - rare + size] == part]
        return (i, size, j) if len(twice) == 1 else None

    start = next(k for k, s in enumerate(mine) if s)
    # the longest stretch from the first line of old_text on; if that says nothing, the longest of all
    for begun in (True, False):
        some = [x for x in shared if not begun or x[0] <= start < x[0] + x[2]]
        if some:
            run = told(*max(some, key=lambda x: (x[2], -x[0])))
        if run is not None:
            first = begun
            break
    said = [head]
    if run is None and not absent:  # nothing but that the first line is not there: the tool's own words say as much
        return None
    if absent is not None:
        said.append(f"Line {absent + 1} of your old_text is the first that is not in the file: {_short(old[absent])}.")
    else:
        said.append("Every line of your old_text is in the file, but not one after the other as you sent them.")
    if run is not None:
        i, size, at = run
        which = f"Line {i + 1}" if size == 1 else f"Lines {i + 1}-{i + size}"
        indent = "" if old[i : i + size] == lines[at : at + size] else " (with another indent)"
        goes_on = ""
        k, j = i + size, at + size
        while k < len(old) and not mine[k]:
            k += 1
        while j < len(plain) and not plain[j]:
            j += 1
        if first and k < len(old) and j < len(plain) and len(plain[j]) <= MOST_LINE and plain[j] != mine[k]:
            goes_on = f" There line {j + 1} reads {_short(lines[j])}, where your line {k + 1} is {_short(old[k])}."
        said.append(f"{which} of your old_text {'stands' if size == 1 else 'stand'} in the file once, at {_span(at, at + size)}{indent}.{goes_on}")
    return "\n".join(said)


def edit_miss(text: str, path: str, old_text: str, new_text: str, *, tool: str = "edit_file", read: str = "read_file", changed: bool = False) -> Optional[str]:
    """The message for an edit whose old_text does not stand exactly once in `text`, or None for the tool's own words.

    `changed`: the file is another one than the model had last."""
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
    if sum(len(s.strip()) for s in old) < 8:
        return None
    since = f"\nThe file has changed since you read it: {read} it before you send another edit." if changed else ""
    near, twins = _nearest(text, lines, old) if len(old) <= DP_OLD else (None, False)
    done = _done(text, lines, old, _lines(new_text)) if new_text.strip() else None
    if near and lines[near[0]:near[1]] == _lines(new_text):
        done = near  # the one place that old_text speaks of reads as new_text already
    if done and (near is None or (done[0] <= near[0] and near[1] <= done[1])):
        return f"{tool} changed nothing: this text is already in {path}, at {_span(*done)}. Do not send it again."
    head = f"{tool} changed nothing: old_text is not in {path}."
    plain = [s.strip() for s in lines]
    spot = near if near or twins else _anchored(plain, [s.strip() for s in old])
    if spot and (said := _show(text, lines, old, *spot, head, tool, read)):
        return said + since
    # Beside a cut even "this line is not in the file" says something about what was taken out.
    if cuts.MARKS.search(text):
        return None
    said = _stops(lines, plain, old, head)
    return said + since if said else None

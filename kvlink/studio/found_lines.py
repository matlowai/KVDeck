"""What the model sees of a long list of files or matches: something of everything, the likeliest first, and never a silent end."""
from __future__ import annotations

import re
from typing import Mapping, Optional, Sequence

from kvlink.shown_name import shown_name
from kvlink.studio import pieces
from kvlink.text_files import is_program

SHOWN = 220  # characters of a matching line; it is said when a line is longer
IN_MANY = 40  # matches of a search in several files if no number is given, about 1,200 tokens. Of one file that is named all of them come


def overview(names: Sequence[str], lines: int, count: Optional[Mapping[str, int]] = None) -> tuple[list[tuple[str, int]], bool]:
    """([(file, 0) or (folder/, files in it)], whether anything is folded) in at most about `lines` lines, sorted by name.

    The largest folder is opened again and again as long as the list stays short enough. With `count` everything has its number from there."""
    of = (lambda n: count[n]) if count is not None else (lambda n: 0)
    if len(names) <= lines:
        return [(n, of(n)) for n in names], False
    parts: dict[str, list[str]] = {"": list(names)}  # folder with "/" -> the files below it
    single: list[str] = []
    closed: dict[str, list[str]] = {}
    while parts:
        folder = max(parts, key=lambda f: (len(parts[f]), f))
        below = parts.pop(folder)
        inner: dict[str, list[str]] = {}
        files = []
        for n in below:
            head, slash, _ = n[len(folder):].partition("/")
            inner.setdefault(folder + head + "/", []).append(n) if slash else files.append(n)
        if folder and len(single) + len(closed) + len(parts) + len(files) + len(inner) > lines:
            closed[folder] = below
            continue
        parts.update(inner)
        single += files
    if len(single) > lines:  # one folder with thousands of files: the first of them, and one line for the others
        single, rest = sorted(single)[: lines - 1], sorted(single)[lines - 1 :]
        closed["(more files here)"] = rest
    if count is None:
        return sorted([(n, 0) for n in single] + [(f, len(b)) for f, b in closed.items()]), True
    return sorted([(n, of(n)) for n in single] + [(f, sum(map(of, b))) for f, b in closed.items()], key=lambda x: (-x[1], x[0])), True


def for_whole_text(pattern: str) -> Optional["re.Pattern[str]"]:
    """The pattern for a quick look at a whole file: if it does not match there, no line of the file matches. None: this cannot be said of it."""
    if re.search(r"\(\?[!<a-zA-Z(>]|\\[AZz]|[*+?}]\+", pattern):
        return None
    try:
        return re.compile(pattern, re.M)
    except re.error:
        return None


def spread(in_file: Mapping[str, Sequence[tuple[int, str]]], rx: "re.Pattern[str]", most: int) -> tuple[list[tuple[str, int, str]], dict[str, int]]:
    """([(file, line number, line)], file -> matches that are not among them).

    First the project's own program, there the files whose name matches, then those where a match is the place at which something begins,
    then those with more matches. If there is no room for all, every file has its best line before one has its second."""
    begins = {f: [i for i, (_, line) in enumerate(found) if pieces.begins_with(f, line, rx)] for f, found in in_file.items()}

    def place(f: str) -> tuple[bool, bool, bool, int, str]:
        return not is_program(f), not rx.search(f.rpartition("/")[2]), not begins[f], -len(in_file[f]), f

    order = sorted(in_file, key=place)
    best = {f: list(dict.fromkeys([*begins[f], *range(len(in_file[f]))])) for f in order}
    taken: dict[str, list[int]] = {}
    left, turn = most, 0
    while left and any(len(best[f]) > turn for f in order):
        for f in order:
            if left and len(best[f]) > turn:
                taken.setdefault(f, []).append(best[f][turn])
                left -= 1
        turn += 1
    out = []
    for f in order:
        for i in sorted(taken.get(f, ())):
            number, line = in_file[f][i]
            line = line.rstrip()  # what stands in front stays: a model takes the line from here into an edit
            if len(line) > SHOWN:
                at = max(0, (m.start() if (m := rx.search(line)) else 0) - 60)  # a very long line: the part with the match
                line = f"{line[at : at + SHOWN]} [characters {at + 1} to {min(len(line), at + SHOWN)} of {len(line)}]" if at else f"{line[:SHOWN]} [first {SHOWN} of {len(line)} characters]"
            out.append((f, number, line))
    return out, {f: n for f in order if (n := len(in_file[f]) - len(taken.get(f, ())))}


def cut(shown: int, in_file: Mapping[str, Sequence[object]], left: Mapping[str, int], named: str) -> str:
    """What is said when matches are left out: how many, of which files, and what shows them. `named`: the search was only in this one file."""
    total = sum(map(len, in_file.values()))
    head = f"[Cut here: {shown:,} of {total:,} matching lines"
    if named:
        return f"{head} are shown. All of them: max_matches={total}.]"
    where = "; ".join(f"{shown_name(name)} {count:,}" for name, count in overview(list(left), 12, left)[0])
    return f"{head} in {len(in_file):,} files are shown, the likeliest files first. Not shown: {where}. To see them, name one file as subdir (of that all are shown), narrow the pattern, or raise max_matches.]"

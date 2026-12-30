"""What the model is told of a file that was changed, besides its name. Only what can be read off the texts before and after: a wrong note costs a
model more than none, because it believes it and looks no further."""
from __future__ import annotations

import ast
import difflib
import json
import sys
import tomllib
from typing import Sequence

LISTED = 160  # characters of a list of changed lines. Whoever has to look at so many places reads the file again, and a longer list only costs


def why_not_read(path: str, text: str) -> str:
    """Why a program cannot read this file as what its name says, with the line. Empty: it can, or nobody here can tell."""
    kind, text = path.rpartition(".")[2].lower(), text.removeprefix("\ufeff")
    try:
        if kind in ("py", "pyi"):
            ast.parse(text)
        elif kind == "json":
            json.loads(text)
        elif kind == "toml":
            tomllib.loads(text)
    except SyntaxError as exc:
        return f"line {exc.lineno}: {exc.msg} (read with Python {sys.version_info[0]}.{sys.version_info[1]})"  # the project's own can be a newer one
    except json.JSONDecodeError as exc:
        return f"line {exc.lineno}: {exc.msg}"
    except tomllib.TOMLDecodeError as exc:
        return str(exc)
    except (ValueError, RecursionError, MemoryError):
        return ""
    return ""


def counts(diff: Sequence[str]) -> str:
    """"+3 -1 lines", as Git counts them, of a unified diff."""
    return f"+{sum(x.startswith('+') for x in diff[2:])} -{sum(x.startswith('-') for x in diff[2:])} lines"  # the first two name the file


def _apart(some: Sequence[str], others: Sequence[str]) -> int:
    """In how many places `some` has lines that `others` has nowhere."""
    there = set(others)
    alone = [x not in there for x in some]
    return sum(now and not before for before, now in zip([False, *alone], alone))


def changed_lines(was: str, now: str) -> str:
    """Where `now` is not as `was`, in the numbers of `now`: "3, 12-18, after 40 (2 taken out)". Empty: line by line it is the same text."""
    old, new = was.splitlines(), now.splitlines()
    at, end = 0, 0
    while at < min(len(old), len(new)) and old[at] == new[at]:
        at += 1
    while end < min(len(old), len(new)) - at and old[-1 - end] == new[-1 - end]:
        end += 1
    old, new = old[at:len(old) - end], new[at:len(new) - end]
    # To pair the lines of a large file that is changed all over takes many seconds (20,000 lines, every third: 15). So many places are never listed
    if (least := max(_apart(new, old), _apart(old, new))) > LISTED // 3:  # one place takes three characters or more
        return f"at least {least} places from {at + 1} to {at + max(len(new), 1)}"
    places = [
        (at + a + 1, at + b, f"after {at + a} ({j - i} taken out)" if a == b else str(at + a + 1) if b == a + 1 else f"{at + a + 1}-{at + b}")
        for kind, i, j, a, b in difflib.SequenceMatcher(None, old, new).get_opcodes() if kind != "equal"
    ]
    said = ", ".join(p[2] for p in places)
    return said if len(said) <= LISTED else f"{len(places)} places from {places[0][0]} to {max(places[-1][:2])}"

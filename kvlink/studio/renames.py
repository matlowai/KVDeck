"""A file that was renamed or moved outside Studio is the same file. Which one it is, is worked out here; nothing is changed.
It has to be sure: notes and links that go to the wrong file are worse than notes that wait.

Sure means one of three things, and only one file on each side that fits:
- it is the same entry of the file system (device and number), and its text or most of its headings and names are the same.
  The number alone is no proof: file systems give the number of a deleted file to the next new one.
- it has the same text, letter for letter, and came to its place after the old file was last seen. An older copy does not
  become the file, and one from the same tick of the clock may be older.
- it is back at a path that it had before (git does that), and its text or most of its headings and names are the same.
All count together: a copy that got the number of the deleted file is no better than the copy beside it.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional

SHORTEST = 40  # so many characters make a text that is no accident; a shorter one counts only with the same number


def text_mark(text: str) -> str:
    """Of the text with plain line ends, as different readers hand it over."""
    return hashlib.sha256(text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8", errors="replace")).hexdigest()[:16]


def seen_now(path: Path, text: Optional[str]) -> Optional[dict[str, Any]]:
    """What is kept of a file to know it again. `text` None: nothing may be kept of its text."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return {"at": st.st_ctime_ns, "size": st.st_size, "entry": [st.st_dev, st.st_ino], **({"mark": text_mark(text)} if text else {}),
            **({"short": True} if text and len(text) < SHORTEST else {})}


def _alike(old: Mapping[str, Any], new: Mapping[str, Any]) -> bool:
    a, b = ({str(n) for key in ("headings", "classes", "functions") for n in meta.get(key) or []} for meta in (old, new))
    return bool(a and b) and 2 * len(a & b) >= max(len(a), len(b))


def find(
    known: Iterable[tuple[str, Mapping[str, Any], Mapping[str, Any], Iterable[str]]],
    new: Mapping[str, os.stat_result],
    is_gone: Callable[[str], bool],
    look: Callable[[str], Optional[tuple[str, Mapping[str, Any]]]],
    marks: Mapping[str, str] = {},
) -> dict[str, str]:
    """{old path: new path}. `known`: path, what was seen, what the file names, paths from before. `look`: text and names of a new file.
    `marks`: of new files whose text is at hand, so that files of the same size need no look at the disk."""
    by_entry: dict[tuple[int, ...], list[str]] = {}
    by_size: dict[int, list[str]] = {}
    for path, st in new.items():
        by_entry.setdefault((st.st_dev, st.st_ino), []).append(path)
        by_size.setdefault(st.st_size, []).append(path)
    looked: dict[str, Optional[tuple[str, Mapping[str, Any]]]] = {}

    def text_of(path: str) -> tuple[str, Mapping[str, Any]]:
        if path not in looked:
            looked[path] = look(path)
        return looked[path] or ("", {})

    found: dict[str, list[str]] = {}
    unsure: set[str] = set()
    for old, seen, names, before in known:
        mark = seen.get("mark")
        same = dict.fromkeys([*by_entry.get((seen["entry"][0], seen["entry"][1]), ()), *(p for p in before if p in new)])
        like = by_size.get(seen["size"], ()) if mark and not seen.get("short") else ()
        if like:
            like = [p for p in like if new[p].st_ctime_ns >= seen["at"] and marks.get(p, mark) == mark]
        if not (same or like) or not is_gone(old):
            continue
        fits = [p for p in same if (mark and text_mark(text_of(p)[0]) == mark) or _alike(names, text_of(p)[1])]
        sure = {*fits, *(p for p in like if new[p].st_ctime_ns > seen["at"])}
        found[old] = [*fits, *(p for p in like if p not in fits and text_mark(text_of(p)[0]) == mark)]
        if not sure.issuperset(found[old]):
            unsure.add(old)
    claimed = [p for fits in found.values() for p in fits]
    return {old: fits[0] for old, fits in found.items() if len(fits) == 1 and old not in unsure and claimed.count(fits[0]) == 1}

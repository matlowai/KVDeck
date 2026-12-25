"""Which tags a person wrote at the beginning of a file, read generously: a tag that hides a file must not fail on a comma.

The head is what stands between two lines `---` at the top, in any kind of text file. Lists in one line or in several, words
with or without quotes, `#`, capitals and comments, `tag:` and `tags:`, and `private: true` all count.
"""
from __future__ import annotations

import os
import re
import stat
import time
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional

LONGEST_HEAD = 256 * 1024
_KEY = re.compile(r"""^\s*(["']?)([\w .-]+?)\1\s*:(?:\s+|$)(.*)$""")
_TAGS = re.compile(r"""^\s*(["']?)(tags?)\1\s*:(.*)$""", re.I)  # also without a space after the colon
_COMMENT = re.compile(r"\s#(?:\s.*)?$")
_YES = {"true", "yes", "on", "1", "y"}


def settled(changed_ns: int, looked_ns: int) -> bool:
    """Whether the time of a file can show the next change. File systems count in ticks of some milliseconds: what is changed
    right after a look can keep the same time. So a look right after a change does not count for later."""
    return changed_ns < looked_ns - 50_000_000


def plain_tag(tag: object) -> str:
    """As tags are compared: no `#`, no quotes, small letters."""
    return _plain(str(tag))


@lru_cache(maxsize=4096)
def _plain(tag: str) -> str:
    return tag.strip().strip("'\"").strip().lstrip("#").strip().lower()


def head_of(text: str) -> Optional[list[str]]:
    """The lines of the head. None: there is none, or it does not end."""
    top = text.lstrip("\ufeff \t\r\n")
    if not top.lstrip().startswith("---"):
        return None  # nearly every file, and asked before every question: without cutting the whole text into lines
    lines = top.splitlines()
    if not lines or lines[0].strip() != "---":
        return None
    for i, line in enumerate(lines[1:], 1):
        if line.strip() in ("---", "..."):
            return lines[1:i]
    return None


def _split(value: str, in_list: bool) -> list[str]:
    parts = value.replace("[", ",").replace("]", ",").split(",")
    if not in_list and len(parts) == 1:
        parts = value.split()  # "tags: private draft"
    return [t for t in map(plain_tag, parts) if t]


def _first_reader(text: str, name: str) -> list[str]:
    """What the reader of the index finds. It alone decided once, so whatever it finds goes on hiding."""
    from kvlink.studio.graph import MarkdownProseIndexer

    if not text.startswith("---") or Path(name).suffix.lower() not in MarkdownProseIndexer.MD_EXTS:
        return []
    found: list[str] = []
    for part in {text, text.encode("utf-8", errors="replace")[:4096].decode("utf-8", errors="replace")}:
        fields = MarkdownProseIndexer.parse_frontmatter(part)[0]
        tags = fields.get("tags")
        found += map(str, tags) if isinstance(tags, list) else [tags] if isinstance(tags, str) else []
        found += ["spoiler_locked"] if fields.get("spoiler_locked") is True else []
    return [t for t in map(plain_tag, found) if t]


def tags_of(text: str, name: str = "") -> set[str]:
    """Every tag in the head, and every word that is set to yes, as `plain_tag` writes them. `a/b` counts as `a` too."""
    found = _first_reader(text, name)
    collecting = open_list = False
    for line in head_of(text) or []:
        line = _COMMENT.sub("", line).rstrip()
        if not line.strip() or line.lstrip().startswith("# "):
            continue
        if open_list or collecting and line.lstrip().startswith("-"):
            found += _split(line.strip().removeprefix("-"), in_list=True)
            open_list = open_list and "]" not in line
            continue
        key = _TAGS.match(line) or _KEY.match(line)
        if key is None:
            if collecting:  # a value that goes on in the next line
                found += _split(line, in_list=False)
            continue
        name, value = key[2].strip().lower(), key[3].strip()
        collecting = name in ("tag", "tags")
        if collecting:
            found += _split(value, in_list=value.startswith("["))
            open_list = "[" in value and "]" not in value
        elif plain_tag(value) in _YES:
            found.append(plain_tag(name))
    return {part for t in found for part in (t, t.split("/")[0])}


def without_effect(text: str, hiding: Iterable[str], name: str = "") -> str:
    """A tag that hides files stands near the beginning, but not so that it hides this one. Returns the tag, or nothing."""
    words = {plain_tag(t) for t in hiding}
    if words & tags_of(text, name):
        return ""
    top = text.lstrip("\ufeff \t\r\n").splitlines()[:40]
    lines = head_of(text)
    if lines is None:
        lines = top if top and top[0].strip() == "---" else [x for x in top if re.match(r"\W*tags?\s*[:=]", x, re.I)]
    said = {w for x in lines for w in re.findall(r"[\w-]+", x.lower())}
    return min(words & said, default="")


class HeadReader:
    """The tags of files on disk. A file is read again when anything about it has changed."""

    def __init__(self) -> None:
        self._known: dict[str, tuple[tuple[int, ...], frozenset[str]]] = {}

    def tags(self, path: Path | str) -> frozenset[str]:
        try:
            looked = time.time_ns()
            st = os.stat(path)
            now = (st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino)
            known = self._known.get(str(path))
            if known is not None and known[0] == now:
                return known[1]
            if not stat.S_ISREG(st.st_mode):
                return frozenset()  # opening a pipe waits for ever
            with open(path, "rb") as f:
                data = f.read(4096)
                if data.lstrip(b"\xef\xbb\xbf \t\r\n").startswith(b"---"):
                    data += f.read(LONGEST_HEAD)
        except OSError:
            return frozenset()
        tags = frozenset(tags_of(data.decode("utf-8", errors="replace"), os.path.basename(path)))
        if settled(max(st.st_mtime_ns, st.st_ctime_ns), looked):
            self._known[str(path)] = (now, tags)
        else:
            self._known.pop(str(path), None)
        return tags

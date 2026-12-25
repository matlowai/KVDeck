"""The texts of keys, to keep them out of everything that goes to an outside agent, whatever the person allows it: the keys that KVDeck
itself stores for agents, and those in the files that hold keys by their name (`.env`, `*.pem`, `*.key`, `.npmrc`, `secrets/`).

From what a command printed, each key goes, wherever it came from, and for an agent that does not act as the person also the other lines of such a
file (remarks, notes in `secrets/`). From other results goes what a copy of such a file looks like: the line with
the name of the setting and the key, or the lines of a certificate. So a note of the person that mentions a password stays readable for an
agent that acts as the person. By text: a program that disguises a key before it prints it is not noticed. Nor is a key that is only letters
or only digits: such values (`POSTGRES_PASSWORD=postgres`, `MAX_TOKENS=262144`) stand in ordinary output too.

All of it is one switch of the person, `hide_keys` (`kvlink.switches`). In many projects the keys open nothing real, and an agent may well have them.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Iterator, NamedTuple, Optional

from kvlink.folder_walk import SEARCH_LIMIT, walk_names
from kvlink.studio.guardrails import ENV_TEMPLATE, USUAL_SECRETS, fits_any
from kvlink.studio.mcp_connector import stored_keys, without_keys

NOT_SHOWN = "[a key, not shown]"
LINE_NOT_SHOWN = "[a line of a hidden file, not shown]"
_PATTERNS = tuple(sorted(USUAL_SECRETS))
_ENDINGS = (".example", ".sample", ".template", ".dist")  # beside `.env`: what stands there too is no secret
_LARGEST = 1 << 20
_SETTING = re.compile(r"(?:export\s+)?(?:([\w./:@-]+?)\s*=|([\w./@-]+)\s*:)\s*(.+)")
_CALLED_SECRET = re.compile(r"key|token|secret|pass|pwd|cred|auth(?!or(?!iz))|private|salt|seed|dsn", re.I)
_IN_ADDRESS = re.compile(r"://[^\s:/@]*:([^\s/@]{4,})@")
_PLAIN = re.compile(r"[A-Za-z]*|[\d.:]*|(?:[a-z]+://)?(?:localhost|127\.0\.0\.1|0\.0\.0\.0|\[::1\])(?::\d+)?(?:/[a-z/]*)?")

_LIKE_A_KEY = re.compile(r"(?=[A-Za-z0-9]*\d)(?=[A-Za-z0-9]*[A-Za-z])[A-Za-z0-9]{16,}")  # `STRIPE_LIVE=rk_live_9876543210abcdef`: no name of a model and no address looks so
_ORDINARY = re.compile(r"[A-Za-z ]*|(?:~|\.{0,2})/[\w./ -]*")  # words, or a place on the disk: for values that are not called a key


def hides_keys(kernel: Any) -> bool:
    """Whether keys are kept from outside agents: on, unless the person has switched it off."""
    return kernel.guardrails.switches.on("hide_keys")


def holds_keys(rel_posix: str) -> bool:
    """Whether a file with this name is there to hold keys."""
    return fits_any(rel_posix.lower(), _PATTERNS) and not ENV_TEMPLATE.fullmatch(rel_posix)


class _Found(NamedTuple):
    keys: set[str]
    others: set[str]  # values that are not called a key
    lines: dict[str, str]  # as they stand in the file -> without the key
    prose: set[str]  # remarks and notes: no key, and hidden all the same


def value_of(said: str) -> str:
    """The value of a setting as programs read it: without its quotes, and without a remark behind it."""
    said = said.strip()
    in_quotes = re.match(r"""(['"])(.*?)\1\s*(?:#.*)?$""", said)
    return in_quotes[2] if in_quotes else re.split(r"\s#", said)[0].strip().strip("'\"")


def tells_something(name: str, value: str) -> bool:
    """Whether the value of a setting, without its name, is something that only this file says: it is called a key or the like, looks like one, holds a
    password, or is a sentence. `us-east-1`, `gpt-4o-mini` and `Europe/Berlin` stand in many texts."""
    return bool(_CALLED_SECRET.search(name) or _LIKE_A_KEY.search(value) or _IN_ADDRESS.search(value) or value.count(" ") >= 2)


def _is_prose(line: str) -> bool:
    """A line that says something, and that no other text has by chance."""
    return len(line) >= 12 and bool(re.search(r"[^\W\d_]{3}", line))


def keys_in(name: str, text: str) -> set[str]:
    """What is called a key in a file that holds keys."""
    return _keys_in(name, text).keys


def _in_json(data: Any, called: str = "") -> Iterator[str]:
    """The texts that are called a key, each line for itself: a certificate stands in one text."""
    if isinstance(data, (dict, list)):
        for name, value in data.items() if isinstance(data, dict) else ((called, v) for v in data):
            yield from _in_json(value, str(name))
    elif isinstance(data, str) and _CALLED_SECRET.search(called):
        yield from (line for line in data.splitlines() if len(line) >= 6 and not line.startswith("-----") and not _PLAIN.fullmatch(line))


def _keys_in(name: str, text: str) -> _Found:
    keys: set[str] = set()
    others: set[str] = set()
    lines: dict[str, str] = {}
    prose: set[str] = set()
    whole = name.lower().endswith((".pem", ".key"))
    if name.lower().endswith(".json"):
        with contextlib.suppress(ValueError, RecursionError):
            keys.update(_in_json(json.loads(text)))
            all_lines = [line for line in map(str.strip, text.splitlines()) if line]
            lines = {line: _out(line, keys) for line in all_lines if any(k in line for k in keys)}
            return _Found(keys, others, lines, {line for line in all_lines if line not in lines and len(line) >= 20 and _is_prose(line)})
    for line in map(str.strip, text.splitlines()):
        if not line or line.startswith(("#", "-----")):
            prose.update([line] if line.startswith("#") and _is_prose(line) else [])
            continue
        said = _SETTING.fullmatch(line)
        if said is None or whole:
            if " " not in line and len(line) >= (12 if whole else 24):  # a line of a certificate, or a file that is a key
                keys.add(line)
                lines[line] = NOT_SHOWN
            elif not whole and _is_prose(line):
                prose.add(line)
            continue
        value = value_of(said[3])
        mine = {k for k in _IN_ADDRESS.findall(value) if not _PLAIN.fullmatch(k)}
        if _PLAIN.fullmatch(value):
            pass
        elif _CALLED_SECRET.search(said[1] or said[2]) and len(value) >= 6 or "://" not in value and _LIKE_A_KEY.search(value):
            mine.add(value)
        elif len(value) >= 8 and not _ORDINARY.fullmatch(value):
            others.add(value)
        elif " " in value and len(line) >= 20:  # `Note: we leave in May`
            prose.add(line)
        if mine:
            keys |= mine
            lines[line] = _out(line, mine)
    return _Found(keys, others, lines, prose)


def _out(text: str, keys: Iterable[str]) -> str:
    for key in sorted((k for k in keys if k in text), key=len, reverse=True):
        text = text.replace(key, NOT_SHOWN)
    return text


class KeyTexts:
    """Of one project. The files are looked for when a command has run or may run, and read again only if they changed."""

    def __init__(self, root: Path, on: Callable[[], bool] = lambda: True) -> None:
        self.root, self.on = str(root), on  # `on`: `hides_keys`. KVDeck's own keys, which open the rights of agents, stay out in any case
        self._names: Any = None
        self._read: dict[str, tuple[tuple[int, int], _Found]] = {}

    def look(self) -> None:
        """Files that hold keys may have come. Those that are gone are still known: a command may have moved one."""
        names, _ = walk_names(self.root, frozenset({".git", "node_modules", "__pycache__", ".venv", "venv"}), SEARCH_LIMIT)
        self._names = {n for n in names if holds_keys(n)}

    def _text(self, name: str) -> str:
        return Path(self.root, name).read_text(encoding="utf-8", errors="replace")

    def _all(self) -> dict[str, _Found]:
        if self._names is None:
            self.look()
        out = {}
        for name in self._names | self._read.keys():
            path = os.path.join(self.root, name)
            try:
                st = os.stat(path)
                mark = st.st_mtime_ns, st.st_size
                if name not in self._read or self._read[name][0] != mark:
                    if st.st_size > _LARGEST:
                        continue
                    found = _keys_in(name, self._text(name))
                    beside = ""
                    for end in _ENDINGS if os.path.basename(name).startswith(".env") else ():
                        with contextlib.suppress(OSError):
                            beside += self._text(os.path.join(os.path.dirname(name), f".env{end}"))
                    self._read[name] = mark, _Found({k for k in found.keys if k not in beside}, {v for v in found.others if v not in beside},
                                                    {a: b for a, b in found.lines.items() if a not in beside}, {p for p in found.prose if p not in beside})
            except OSError:
                if name not in self._read:
                    continue
            out[name] = self._read[name][1]
        return out

    def hide_from_output(self, text: str, stands_open: Callable[[str], bool] = lambda _: False, may_have: Optional[Collection[str]] = None) -> str:
        """What a command printed: without anything that stands in such a file. `stands_open`: whether a value stands in a file for everybody too.
        `may_have`: the files whose other lines, those without a key, this agent may have. None: of all, because it acts as the person."""
        found = self._all() if self.on() else {}
        others = {v for f in found.values() for v in f.others if v in text and not stands_open(v)}
        if may_have is not None:
            printed = {line.strip() for line in text.splitlines()}
            for line in sorted({p for name, f in found.items() if name not in may_have for p in f.prose if p in (text if len(p) >= 20 else printed) and not stands_open(p)}, key=len, reverse=True):
                text = text.replace(line, LINE_NOT_SHOWN)
        return without_keys(_out(text, others.union(*(f.keys for f in found.values()))), stored_keys())

    def hide_in(self, value: Any) -> Any:
        """The texts of an answer (one, or all in it) without what is a copy of such a file."""
        lines, own = {a: b for f in (self._all().values() if self.on() else ()) for a, b in f.lines.items()}, stored_keys()

        def clean(v: Any) -> Any:
            if isinstance(v, str):
                for line in sorted((k for k in lines if k in v), key=len, reverse=True):
                    v = v.replace(line, lines[line])
                return without_keys(v, own)
            if isinstance(v, dict):
                return {k: clean(x) for k, x in v.items()}
            return [clean(x) for x in v] if isinstance(v, (list, tuple)) else v

        return clean(value)


def not_keys(names: Iterable[str], hiding: bool) -> set[str]:
    """Without the files whose texts are taken out word by word, and line by line. `hiding`: `hides_keys`; if not, they are hidden files like any other."""
    return {n for n in names if not (hiding and holds_keys(n))}

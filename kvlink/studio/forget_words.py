"""Forget, for the places that hold commands and questions and not files: the record of what was allowed, and the list of events.

A command can hold the text of a file (`cat > story.md <<X`). What names the file or has a line of it is taken out there; that
something was allowed, when and in which run stays in the record.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Mapping

GONE = "[forgotten]"
_LINE = 12  # a shorter line says nothing about where it comes from


def about(names: Collection[str], texts: Iterable[bytes], said: Iterable[str]) -> Callable[[str], bool]:
    """Whether a string names one of these files or holds a line of these texts. `said`: all strings that will be asked about."""
    name = re.compile("|".join(rf"(?<![\w.-]){re.escape(os.path.basename(n))}(?![\w-])" for n in names) or r"(?!)")
    everything = "\0".join(said)
    everything += "\0" + everything.replace("\\n", "\n").replace('\\"', '"')
    lines = {line.strip() for t in texts for line in t.decode("utf-8", "replace").splitlines()}
    found = [line for line in lines if len(line) >= _LINE and line in everything]

    def hit(text: str) -> bool:
        plain = text.replace("\\n", "\n").replace('\\"', '"')
        return bool(name.search(text)) or any(line in text or line in plain for line in found)

    return hit


def strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from strings(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from strings(v)


def without(value: Any, hit: Callable[[str], bool]) -> Any:
    if isinstance(value, str):
        return GONE if hit(value) else value
    if isinstance(value, dict):
        return {k: without(v, hit) for k, v in value.items()}
    return [without(v, hit) for v in value] if isinstance(value, (list, tuple)) else value


def in_audit(path: Path, root: str, names: Collection[str], texts: Mapping[str, bytes]) -> set[str]:
    """Which of these files the commands of this project can be about: one look for all, since `clean_audit` writes, and most names of a long list
    are in no command."""
    said: list[str] = []
    with contextlib.suppress(OSError), open(path, "rb") as f:
        for line in f:
            with contextlib.suppress(ValueError, AttributeError, TypeError):
                entry = json.loads(line)
                if entry.get("workspace") == root and entry.get("meta"):
                    said += strings(entry["meta"])
    everything = "\0".join(said)
    everything += "\0" + everything.replace("\\n", "\n").replace('\\"', '"')
    lines = lambda n: (line.strip() for line in texts.get(n, b"").decode("utf-8", "replace").splitlines())  # noqa: E731
    return {n for n in names if os.path.basename(n) in everything or any(len(line) >= _LINE and line in everything for line in lines(n))} if said else set()


def clean_audit(path: Path, root: str, names: Collection[str], texts: Collection[bytes], before: float = float("inf")) -> bool:
    """The commands of this project that are about these files leave the record, those until `before`. False: it did not work.

    Each line keeps its length and its place, filled up with blanks. So a line that another Studio adds meanwhile is not lost, and a crash
    in the middle spoils nothing."""
    try:
        with open(path, "r+b") as f:
            at, mine = 0, []
            for line in f:
                try:
                    entry = json.loads(line)
                    if entry.get("workspace") == root and entry.get("meta") and entry.get("ts", 0) <= before:
                        mine.append((at, len(line), entry))
                except (ValueError, AttributeError, TypeError):
                    pass
                at += len(line)
            hit = about(names, texts, (s for _, _, e in mine for s in strings(e["meta"])))
            for at, size, entry in mine:
                if (meta := without(entry["meta"], hit)) != entry["meta"]:
                    new = json.dumps({**entry, "meta": meta}, ensure_ascii=False).encode()
                    if len(new) >= size:
                        new = json.dumps({**entry, "meta": {}}, ensure_ascii=False).encode()
                    f.seek(at)
                    f.write(new.ljust(size - 1))
            f.flush()
            os.fsync(f.fileno())
        return True
    except FileNotFoundError:
        return True
    except OSError:
        return False

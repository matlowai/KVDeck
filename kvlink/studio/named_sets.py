"""The file with the sets of loaded files that a person has saved under a name.

Several KVDecks can have one project open. Each change reads the file anew, changes only what was asked for, and writes it, all under
one lock. A window that has not heard of a set cannot take it away so.
"""
from __future__ import annotations

import contextlib
import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from kvlink.paths import owner_only

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]

Sets = list[dict[str, Any]]


def stamp(path: Path) -> Any:
    try:
        st = path.stat()
    except OSError:
        return None
    return st.st_mtime_ns, st.st_size, st.st_ino


def read(path: Path) -> Optional[tuple[Sets, bool]]:
    """The sets, and whether something has ever been cut out in this project. None: there is no file, or it cannot be read."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    items = raw.get("snapshots") if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        return None
    return [s for s in items if isinstance(s, dict) and s.get("id")], bool(isinstance(raw, dict) and raw.get("cuts_made"))


@contextlib.contextmanager
def alone(path: Path) -> Iterator[None]:
    """Only one KVDeck at a time changes this file."""
    fd = None
    try:
        if fcntl is not None:
            fd = os.open(path.with_suffix(".lock"), os.O_RDWR | os.O_CREAT, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        if fd is not None:
            os.close(fd)


def change(path: Path, workspace: Path, known: tuple[Sets, bool], alter: Callable[[Sets, bool], tuple[Sets, bool]]) -> tuple[Sets, bool]:
    """Read, alter and write as one step. `known`: what this KVDeck knows, for a file that is not there or not readable. Raises OSError
    if it could not be written; the file is then as it was."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with alone(path):
        sets, cuts_made = alter(*(read(path) or known))
        payload = {
            "version": 1, "workspace": str(workspace), "updated_at": round(time.time(), 3), "snapshots": sets,
            **({"cuts_made": True} if cuts_made else {}),
        }
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        try:
            owner_only(tmp)
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(tmp, path)
        except OSError:
            tmp.unlink(missing_ok=True)
            raise
    return sets, cuts_made

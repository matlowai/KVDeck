"""What Undo has to know of the files on disk before it deletes one or writes over it: what stands there now, and whether it may be the only copy of something."""
from __future__ import annotations

import contextlib
import ctypes
import errno
import hashlib
import os
import secrets
import stat
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Mapping, Optional

from kvlink.studio.file_tags import settled


def mark(data: Optional[bytes]) -> str:
    return "" if data is None else hashlib.sha256(data).hexdigest()


def mark_now(kernel: Any, rel: str, going: Collection[str] = ()) -> str:
    """The `mark` of what stands under this name. A large file is read in pieces, and again only if it changed.

    A link, a file behind a link, a folder and what cannot be read have marks that fit no file: Undo must not write through a link.
    A folder with nothing in it but files that go as well (`going`) is no hindrance, nor is such a file where a folder has to be.
    """
    root = str(kernel.workspace_root)
    path = os.path.join(root, rel)
    try:
        if os.path.realpath(path) != path:
            return "a link"
        st = os.stat(path)
        if stat.S_ISDIR(st.st_mode):
            inside = (os.path.relpath(os.path.join(at, f), root).replace(os.sep, "/") for at, folders, files in os.walk(path)
                      for f in (*files, *(d for d in folders if os.path.islink(os.path.join(at, d)))))
            return "a folder" if any(f not in going for f in inside) else ""
        if not stat.S_ISREG(st.st_mode):
            return "no file"
        state = st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino
        if (known := kernel._file_marks.get(rel)) is not None and known[0] == state:
            return known[1]
        looked = time.time_ns()
        with open(path, "rb") as f:
            found = hashlib.file_digest(f, "sha256").hexdigest()
    except (FileNotFoundError, NotADirectoryError):
        while not os.path.lexists(path):
            path = os.path.dirname(path)
        return "" if os.path.isdir(path) or os.path.relpath(path, root).replace(os.sep, "/") in going else "no folder"
    except OSError:
        return "not to be read"
    if settled(max(st.st_mtime_ns, st.st_ctime_ns), looked):
        kernel._file_marks[rel] = state, found
    return found


def change_places(new: Optional[Path], place: Path, was: Optional[bytes], data: Optional[bytes]) -> bool:
    """Put `new` there (its text is `data`; None: nothing) and take away what stands there. False: it was not `was`, and stands there again.

    Nobody can write into the file between the look and the change: the look comes after it."""
    if new is not None and _exchange(new, place):
        out, under = _bytes(new), data
        if out == was:
            return True
        for _ in range(3):
            if not _exchange(new, place):
                _put_where_nothing_is(new, place)
                break
            back = _bytes(new)
            if back == under:
                break
            out, under = back, out  # somebody wrote once more meanwhile: that is the newest text, and belongs there
        return False
    aside = place.with_name(f"{place.name}.kvstudio.{os.getpid()}.{secrets.token_hex(6)}.tmp")
    with contextlib.suppress(FileNotFoundError, NotADirectoryError):
        os.rename(place, aside)
    if _bytes(aside) != was:
        if os.path.lexists(aside) and _put_where_nothing_is(aside, place):
            aside.unlink(missing_ok=True)
        return False
    try:
        there = new is None or _put_where_nothing_is(new, place)  # False: somebody has just made one
    except OSError:
        if os.path.lexists(aside) and _put_where_nothing_is(aside, place):
            aside.unlink(missing_ok=True)
        raise
    aside.unlink(missing_ok=True)
    return there


class Meanwhile:
    """What KVDeck itself writes while one command runs, the person's saves and Undo: file -> its text and `agent_runs.whole` of it. None in the
    place of both: the step of another command has the file."""

    def __init__(self) -> None:
        self.files: dict[str, Optional[tuple[Optional[bytes], tuple[int, ...]]]] = {}


def _bytes(place: Path) -> Optional[bytes]:
    try:
        return place.read_bytes()
    except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
        return None


def _put_where_nothing_is(new: Path, place: Path) -> bool:
    """Never over something. The other name of `new` stays."""
    try:
        os.link(new, place)
    except FileExistsError:
        return False
    except OSError as e:
        if e.errno not in (errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS, errno.EMLINK, errno.EINVAL):
            raise
        if os.path.lexists(place):  # a disk without links (exFAT)
            return False
        os.rename(new, place)
    return True


def _exchange(a: Path, b: Path) -> bool:
    """Two files change their names in one moment. False: one is not there, or this system or disk cannot do it."""
    try:
        libc, names = ctypes.CDLL(None, use_errno=True), (os.fsencode(a), os.fsencode(b))
        if sys.platform == "darwin":
            return libc.renamex_np(*names, 2) == 0
        return libc.renameat2(-100, names[0], -100, names[1], 2) == 0
    except (AttributeError, OSError, TypeError):
        return False


def on_the_disk(places: Iterable[Path]) -> None:
    """These files are written through: they would be there also after a power cut. Many at once, the disk takes them together."""
    with ThreadPoolExecutor(16) as many:
        list(many.map(_through, places))


def _through(place: Path) -> None:
    try:
        fd = os.open(place, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError as e:
        if e.errno not in (errno.EINVAL, errno.EOPNOTSUPP, errno.EBADF, errno.EACCES):
            raise
    finally:
        os.close(fd)


STAYS = "it stays"  # in the place of a mark, for a file that may be the only copy of something: it fits no file, so Undo leaves it


def only_copies(old: Mapping[str, tuple[Optional[bytes], str]], now: Mapping[str, str], command: Collection[str], made: Collection[str] = ()) -> list[str]:
    """Files that Undo would delete or write over, though they may be the only copy of a text that does not come back.

    `old`: files that Undo leaves as they are, each with what stood there and the mark of what was written ("": it was deleted).
    `now`: the marks of the files in question. The same text is such a copy. And if a file was deleted, whatever a command
    wrote may be one: packed, or put together with others. If a file was changed, that holds for what a command had made by then (`made`).
    """
    texts = {mark(data) for data, _ in old.values() if data}
    gone = any(data and not wrote for data, wrote in old.values())
    return [f for f, m in now.items() if m and (m in texts or gone and f in command or bool(texts) and f in made)]


def names_of(files: Iterable[str], renames: Collection[tuple[str, str]], later: bool = False) -> set[str]:
    """These files under every name that they had. `renames`: (old, new). `later`: only the names that came after these."""
    names = set(files)
    while more := {n for old, new in renames if old in names or not later and new in names for n in (old, new)} - names:
        names |= more
    return names


def same_file(files: Iterable[str], renames: Collection[tuple[str, str]], there: Callable[[str], bool]) -> set[str]:
    """These files under every name that they had, as far as that is sure. `there`: whether a file has this name on the disk now.

    After a rename the old name can be given to a new file: two names that are both on the disk are two files, and an old name can be one that both had."""
    out: set[str] = set()
    for f in files:
        out.add(f)
        if not (names := names_of([f], renames) - {f}):
            continue
        on, later = {n for n in names if there(n)}, names_of([f], renames, later=True)
        now = set() if there(f) else on & later  # what it is called now
        if there(f):  # the file that got another name left this one, so what is here now is a new one, unless it came back
            names = {n for n in names if n not in later or f in names_of([n], renames, later=True)}
        if len(now) > 1:
            now = set()
        out |= now | {n for n in names - on if not names_of([n], renames, later=True) & (on - now)}
    return out


LOADED = ("kv_mount", "kv_evict", "kv_reorder", "kv_pin", "thread_open")  # steps on what is loaded, not on a text


def last_steps(steps: list[dict[str, Any]], most: int = 80) -> list[dict[str, Any]]:
    """The last steps of the undo list: so many on what is loaded, and so many others. Files that are loaded one after the other would else push out
    what an agent has written, and with it the only way to take that back. A run is there whole or not at all, and the last run is there: half of one
    would be taken back without a word."""
    last = {id(e) for some in ([e for e in steps if e.get("kind") in LOADED], [e for e in steps if e.get("kind") not in LOADED]) for e in some[-most:]}
    runs = {e["run"] for e in steps if id(e) in last and e.get("run")} | {next((e["run"] for e in reversed(steps) if e.get("run")), "")}
    return [e for e in steps if id(e) in last or e.get("run") and e["run"] in runs]

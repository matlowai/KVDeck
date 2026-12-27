"""A project folder is known again when it was renamed: by its number on the disk and by those of the things in it."""
from __future__ import annotations

import contextlib
import ctypes
import functools
import hashlib
import itertools
import json
import os
import shutil
import struct
from pathlib import Path
from typing import Any, Iterable, Optional, TypeVar

K = TypeVar("K")


try:
    _statx: Any = ctypes.CDLL(None).statx
except (AttributeError, OSError, TypeError):  # not Linux, or an old system
    _statx = None


def born(path: str, st: os.stat_result) -> int:
    """When this file was made, in ns. 0: the file system does not tell."""
    for key, times in (("st_birthtime_ns", 1), ("st_birthtime", 10**9)):
        if value := getattr(st, key, 0):
            return int(value * times)
    if _statx is None:
        return 0
    out = ctypes.create_string_buffer(256)
    try:
        if _statx(-100, os.fsencode(path), 0, 0x800, out) or not struct.unpack_from("I", out, 0)[0] & 0x800:
            return 0
    except (OSError, ValueError, ctypes.ArgumentError):
        return 0
    seconds, ns = struct.unpack_from("qI", out, 0x50)
    return seconds * 10**9 + ns if struct.unpack_from("Q", out, 0x20)[0] == st.st_ino else 0


class KnownFolder:
    def __init__(self, project: Path) -> None:
        self.project = project
        self._inside = self._look()

    def _look(self) -> dict[str, int]:
        """The numbers of the things in it. With these and its own a folder is known again when it was renamed."""
        self._own: dict[str, int] = {}
        with contextlib.suppress(OSError), os.scandir(self.project) as entries:
            st = self.project.stat()
            self._own = {"ino": st.st_ino, "born": born(str(self.project), st), "disk": os.statvfs(self.project).f_fsid if hasattr(os, "statvfs") else 0}
            return {e.name: e.inode() for e in sorted(entries, key=lambda e: not e.is_dir()) if e.name != "lost+found"}
        return {}

    def _whose(self) -> dict[str, Any]:
        """What is written down beside the things that are kept for this project."""
        return {"path": str(self.project), **self._own, "inside": dict(itertools.islice(self._inside.items(), 200))}

    def _is_mine(self, note: dict[str, Any], sure: bool = True) -> bool:
        """The name alone may have been used again, and so may the number: the time at which the folder was made tells them apart."""
        same_name, was, inside = note.get("path") == str(self.project), note.get("inside") or {}, self._inside
        if (os.path.ismount(self.project) or not same_name) and note.get("disk") != self._own.get("disk"):
            return False  # the top folders of all disks have the same numbers, and so may the folders of two new ones
        if self._own and note.get("ino") == self._own["ino"]:
            if note.get("born") and self._own["born"]:
                return note["born"] == self._own["born"]
            return same_name or any(inside.get(n) == i for n, i in was.items())
        # exFAT and others give new numbers now and then
        return not sure and same_name and bool(was) and all(n in inside for n in was) and not self._was_renamed(note)

    def _restored(self, note: dict[str, Any]) -> bool:
        """The same path with new numbers and most of the names, as from a backup or a new clone."""
        was = note.get("inside") or {}
        if os.path.ismount(self.project) and note.get("disk") != self._own.get("disk"):
            return False  # another disk at the same place
        return note.get("path") == str(self.project) and bool(was) and 2 * len(was.keys() & self._inside.keys()) >= len(was) and not self._was_renamed(note)

    def _was_renamed(self, note: dict[str, Any]) -> bool:
        """Whether the folder of this note lies beside this one, under another name: then this one is new."""
        with contextlib.suppress(OSError), os.scandir(self.project.parent) as beside:
            for e in beside:
                if e.inode() == note.get("ino") and e.path != str(self.project) and e.is_dir(follow_symlinks=False):
                    if note.get("born") and (birth := born(e.path, e.stat(follow_symlinks=False))):
                        return birth == note["born"]
                    was = note.get("inside") or {}
                    return 2 * len(was.keys() & set(os.listdir(e.path))) >= len(was)
        return False

    def _mine_of(self, notes: Iterable[tuple[K, dict[str, Any]]]) -> Optional[K]:
        """What is kept under the note of this folder, if there is one."""
        notes = list(notes)
        for fits in (self._is_mine, lambda note: self._is_mine(note, False), self._restored):
            if (found := next(((key,) for key, note in notes if fits(note)), None)) is not None:
                return found[0]
        return None


# --- under which name the state of a project is kept ---
#
# STATE/projects/NAME.PATH.NUMBER.json says whose NAME is. Conversations, Undo, passages that were cut out, notes about hidden files and the
# settings of a project have NAME in their file names. It is made of the path at the first start, and stays when the folder is renamed.
# PATH is the hash of its path now, NUMBER its number on the disk: there may be thousands of projects, and only those that fit are read.


def of_the_path(project: Path) -> str:
    return hashlib.sha256(str(project).encode("utf-8")).hexdigest()[:12]


def _note(file: Path) -> dict[str, Any]:
    with contextlib.suppress(OSError, ValueError):
        note = json.loads(file.read_bytes())
        if isinstance(note, dict) and isinstance(note.get("path"), str) and isinstance(note.get("inside", {}), dict):
            return note
    return {}


def _find(folder: KnownFolder, state: Path) -> str:
    """Another program can be exchanging a note at this moment, for one with the new path: then it is looked for again."""
    mine = {of_the_path(folder.project), str(folder._own.get("ino"))}

    def about(files: list[Path]) -> list[Path]:
        return [f for f in files if mine & set(f.name.split("."))]

    while True:
        listed = _listed(state)
        name = _looked_for(folder, state, listed)
        if about(_listed(state)) == about(listed):
            return name


def _listed(state: Path) -> list[Path]:
    return sorted((state / "projects").glob("*.json"))


def _looked_for(folder: KnownFolder, state: Path, listed: list[Path]) -> str:
    own, number = of_the_path(folder.project), str(folder._own.get("ino"))
    parts = [(f, f.name.split(".")) for f in listed]
    taken = {p[0] for _, p in parts}
    notes = [(p[0], _note(f)) for f, p in parts if len(p) == 4 and p[1] != "was" and (own == p[1] or number == p[2])]
    if name := folder._mine_of((n, note) for n, note in notes if note):
        return name
    # The computer went off while it was written: its name still says enough.
    if name := next((p[0] for f, p in parts if p[1:3] == [own, number] and not _note(f)), ""):
        return name
    # Older versions wrote such notes only beside the graph and beside the talks. The state itself was kept by the path that stands in there.
    for file in (*sorted(state.glob("graph/*/folder.json")), *sorted(state.glob("chat/*/.kv_os/folder.json"))):
        note = _note(file)
        if note and note["path"] != str(folder.project) and folder._is_mine(note) and (name := of_the_path(Path(note["path"]))) not in taken:
            if not any(state.glob(f"timemachine_{own}.db")):  # else it has been worked in under the new name
                return name
    name = next(n for n in (f"{own}{f'_{i}' if i else ''}" for i in itertools.count()) if n not in taken)
    # Another folder was taken for this one, which had been renamed and lay elsewhere. What is hidden stays hidden in both.
    if former := folder._mine_of((p[0], note) for f, p in parts if p[1:2] == ["was"] and number == p[2] and (note := _note(f))):
        _copy_what_hides(state, former, name)
    return name


def _copy_what_hides(state: Path, former: str, name: str) -> None:
    for folder, begins in ((state / "cuts", f"cuts_{former}"), (state / "hidden", f"hidden_{former}")):
        for file in folder.glob(f"{begins}.*"):
            new = file.with_name(file.name.replace(former, name, 1))
            with contextlib.suppress(OSError):
                if not new.exists():
                    shutil.copy2(file, new)


@functools.lru_cache(maxsize=256)
def _name(project: Path, state: Path, number: tuple[int, int]) -> str:
    """Asked once: all parts of a program must use the same one, whatever is done in the folder meanwhile."""
    return _find(KnownFolder(project), state)


def name_of(project: Path, state: Path) -> str:
    """Writes nothing, but for the copies of `_copy_what_hides`."""
    number = (0, 0)
    with contextlib.suppress(OSError):
        number = ((st := project.stat()).st_ino, born(str(project), st))
    return _name(project, state, number)


def claim(project: Path, state: Path, *, always: bool = True) -> None:
    """At the start and at the end of a program that keeps something: write down whose the name is.
    `always`: False if this program may keep nothing here. Then it is written down only if there is something to find again."""
    name, folder = name_of(project, state), KnownFolder(project)
    if not folder._own:
        return  # there is no such folder
    notes, new = state / "projects", folder._whose()
    file = notes / f"{name}.{of_the_path(project)}.{new['ino']}.json"
    before = [f for f in notes.glob(f"{name}.*.json") if f != file and ".was." not in f.name]
    was = _note(file) or next(filter(None, map(_note, before)), {})
    if not (always or was or any((state / f).exists() for f in (f"config_{name}.json", f"timemachine_{name}.db", f"hidden/hidden_{name}.json"))):
        return
    with contextlib.suppress(OSError):  # it cannot be written: then a renamed folder is not found again
        if not new["born"] and not (project / ".kvdeck").exists():
            (project / ".kvdeck").mkdir()  # by its number the folder is known again, whatever is saved in it. Git does not see empty folders
            folder._inside = folder._look()
            new = folder._whose()
        if new != was or before:
            notes.mkdir(parents=True, exist_ok=True, mode=0o700)
            if was and not folder._is_mine(was):  # a backup in its place, or so it seems: should the one from before come back, it is known
                _write(notes / f"{name}.was.{was.get('ino')}.json", was)
            _write(file, new)
            for old in before:
                old.unlink(missing_ok=True)


def _write(file: Path, note: dict[str, Any]) -> None:
    aside = file.with_name(f".{os.getpid()}_{file.stem}")
    with os.fdopen(os.open(aside, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as f:
        json.dump(note, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(aside, file)

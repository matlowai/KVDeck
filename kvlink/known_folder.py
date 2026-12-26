"""A project folder is known again when it was renamed: by its number on the disk and by those of the things in it."""
from __future__ import annotations

import contextlib
import itertools
import os
from pathlib import Path
from typing import Any


class KnownFolder:
    def __init__(self, project: Path) -> None:
        self.project = project
        self._inside = self._look()

    def _look(self) -> dict[str, int]:
        """The numbers of the things in it. With these and its own a folder is known again when it was renamed."""
        self._own: dict[str, int] = {}
        with contextlib.suppress(OSError), os.scandir(self.project) as entries:
            self._own = {"ino": self.project.stat().st_ino, "disk": os.statvfs(self.project).f_fsid if hasattr(os, "statvfs") else 0}
            return {e.name: e.inode() for e in sorted(entries, key=lambda e: not e.is_dir()) if e.name != "lost+found"}
        return {}

    def _whose(self) -> dict[str, Any]:
        """What is written down beside the things that are kept for this project."""
        return {"path": str(self.project), **self._own, "inside": dict(itertools.islice(self._inside.items(), 200))}

    def _is_mine(self, note: dict[str, Any], sure: bool = True) -> bool:
        """The name alone may have been used again, and so may the number."""
        same_name, was, inside = note.get("path") == str(self.project), note.get("inside") or {}, self._inside
        if (os.path.ismount(self.project) or not same_name) and note.get("disk") != self._own.get("disk"):
            return False  # the top folders of all disks have the same numbers, and so may the folders of two new ones
        if note.get("ino") == self._own.get("ino"):
            return any(inside.get(n) == i for n, i in was.items()) or same_name and (not was or any(n in inside for n in was if not n.startswith(".")))
        return not sure and same_name and bool(was) and all(n in inside for n in was)  # exFAT and others give new numbers now and then

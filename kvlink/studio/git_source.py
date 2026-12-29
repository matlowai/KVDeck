"""Folders called build, dist or target: mostly what a compiler or bundler made, sometimes source. What Git tracks in them is source.

Without Git, or if Git does not answer, they are left out as a whole.
"""
from __future__ import annotations

import os
import subprocess
import threading
from typing import NamedTuple, Optional

from kvlink import git_safe
from kvlink.folder_walk import BUILT


class Source(NamedTuple):
    files: frozenset[str]  # tracked files below a folder with such a name
    folders: frozenset[str]  # every folder that leads to one of them
    git: bool = True

    def leaves_out(self, name: str, folder: bool = False) -> bool:
        """A file, or a `folder`, below such a folder that is no source. Without Git nobody can say that; then the caller's own list of names decides.
        A file can have such a name too (a script called build): it is no folder with output."""
        return self.git and any(part in BUILT for part in name.split("/")[: None if folder else -1]) and name not in self.files and name not in self.folders


NOTHING = Source(frozenset(), frozenset(), False)
_kept: dict[str, tuple[tuple[int, ...], Source]] = {}
_lock = threading.Lock()


def _index_of(root: str) -> Optional[str]:
    """The file in which Git keeps what it tracks: it is another one after each `git add`, `commit` or `switch`."""
    folder = os.path.realpath(root)
    while True:
        git = os.path.join(folder, ".git")
        if os.path.isdir(git):
            return os.path.join(git, "index")
        if os.path.isfile(git):  # a submodule or a second checkout: the file says where
            with open(git, encoding="utf-8", errors="replace") as f:
                return os.path.join(folder, f.read(4096).removeprefix("gitdir:").strip(), "index")
        above = os.path.dirname(folder)
        if above == folder:
            return None
        folder = above


def index_stamp(root: str) -> Optional[tuple[int, ...]]:
    """Another one after each `git add`, `commit` or `switch`. None: no project of Git, or nothing was ever added."""
    try:
        if (index := _index_of(root)) is None:
            return None
        st = os.stat(index)
    except OSError:
        return None
    return st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino


def source_in_built(root: str) -> Source:
    """Asked at every listing; Git itself is asked only when its index has changed."""
    try:
        if (stamp := index_stamp(root)) is None:
            return NOTHING
        with _lock:
            kept = _kept.get(root)
        if kept and kept[0] == stamp:
            return kept[1]
        got = git_safe.run(root, "ls-files", "-z", "--", *(f":(glob)**/{name}/**" for name in BUILT), timeout=10)
        got.check_returncode()
        files = frozenset(f for f in got.stdout.decode("utf-8", errors="surrogateescape").split("\0") if f)
        found = Source(files, frozenset("/".join(parts[:n]) for f in files for parts in (f.split("/"),) for n in range(1, len(parts))))
    except (OSError, ValueError, subprocess.SubprocessError):
        return NOTHING
    with _lock:
        _kept[root] = stamp, found
    return found

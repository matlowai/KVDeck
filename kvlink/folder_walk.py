"""The files of a folder, for listing and searching them and for the picture of them before and after a command."""
from __future__ import annotations

import os
from typing import Any, Collection, Optional

BUILT = ("build", "dist", "target")  # folders that a compiler or bundler fills, if Git does not track what is in them

# Last limits, against folders with hundreds of thousands of files. A model is told when one of them is reached.
LIST_LIMIT = 200_000  # only names are looked at
SEARCH_LIMIT = 50_000  # every file is read
PICTURE_LIMIT = 20_000  # every command pays this, before and after


def walk_names(root: str, skip_dirs: Collection[str], limit: int, odd: Optional[set[str]] = None, source: Any = None) -> tuple[list[str], bool]:
    """Names of the files below `root`, "/" between folders, always in the same order. True: there are more than `limit`.

    `odd` gets the links to folders and, with a "/" behind them, the empty folders, those that are skipped and those of `source` of which only a part is looked at.
    `source` (`git_source.Source`): what is no build output although a folder above it is called build, dist or target."""
    names: list[str] = []
    for folder, folders, files in os.walk(root):
        inside = folder[len(root):].strip(os.sep).replace(os.sep, "/")
        path = lambda name, inside=inside: f"{inside}/{name}" if inside else name
        if source is not None:
            there = len(files) + len(folders)
            files = [f for f in files if not source.leaves_out(path(f))]
            folders[:] = [d for d in folders if d in BUILT or not source.leaves_out(path(d))]
            if odd is not None and len(files) + len(folders) < there:
                parts = inside.split("/")
                odd.add("/".join(parts[: 1 + next(n for n, part in enumerate(parts) if part in BUILT)]) + "/")
        skipped = [d for d in folders if d in skip_dirs and not (d in BUILT and source is not None and path(d) in source.folders)]  # not `node_modules` or `venv` because Git has a "dist" in them
        folders[:] = sorted(d for d in folders if d not in skipped and not d.startswith(".kv"))
        if odd is not None:
            odd.update(f"{inside}/{d}" if inside else d for d in folders if os.path.islink(os.path.join(folder, d)))
            odd.update(f"{inside}/{d}/" if inside else f"{d}/" for d in skipped)
            if inside and not files and not folders and not os.listdir(folder):
                odd.add(f"{inside}/")
        for name in sorted(files):
            if len(names) >= limit:
                return names, True
            names.append(f"{inside}/{name}" if inside else name)
    return names, False


def in_built(name: str) -> bool:
    """Whether this file lies in a folder called build, dist or target."""
    return not {*name.split("/")[:-1]}.isdisjoint(BUILT)


def walk_place(name: str) -> list[tuple[int, str]]:
    """Sorts names as `walk_names` meets them: a folder's own files come before its folders."""
    *folders, last = name.split("/")
    return [*((1, f) for f in folders), (0, last)]

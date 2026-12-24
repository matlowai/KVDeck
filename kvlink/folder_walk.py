"""The files of a folder, for listing and searching them and for the picture of them before and after a command."""
from __future__ import annotations

import os
from typing import Collection

# Last limits, against folders with hundreds of thousands of files. A model is told when one of them is reached.
LIST_LIMIT = 200_000  # only names are looked at
SEARCH_LIMIT = 50_000  # every file is read
PICTURE_LIMIT = 20_000  # every command pays this, before and after


def walk_names(root: str, skip_dirs: Collection[str], limit: int) -> tuple[list[str], bool]:
    """Names of the files below `root`, "/" between folders, always in the same order. True: there are more than `limit`."""
    names: list[str] = []
    for folder, folders, files in os.walk(root):
        folders[:] = sorted(d for d in folders if d not in skip_dirs and not d.startswith(".kv"))
        inside = folder[len(root):].strip(os.sep).replace(os.sep, "/")
        for name in sorted(files):
            if len(names) >= limit:
                return names, True
            names.append(f"{inside}/{name}" if inside else name)
    return names, False


def walk_place(name: str) -> list[tuple[int, str]]:
    """Sorts names as `walk_names` meets them: a folder's own files come before its folders."""
    *folders, last = name.split("/")
    return [*((1, f) for f in folders), (0, last)]

"""Small things about paths that are easy to get wrong."""
from __future__ import annotations

import os
from pathlib import Path


def without_dot_slash(path: str) -> str:
    """The path without "./" in front. `lstrip("./")` would also take the dot off ".env" and turn it into another name."""
    while path.startswith("./"):
        path = path[2:].lstrip("/")
    return path


def owner_only(path: Path | str, mode: int = 0o600) -> bool:
    """Only the owner may read this file (made if it is missing) or, with 0o700, this folder.

    False: the disk does not keep that, as exFAT and some network drives. That is no reason to stop.
    """
    try:
        if mode == 0o600:
            Path(path).touch(mode=mode)
        os.chmod(path, mode)
        return os.name != "posix" or not os.stat(path).st_mode & 0o077
    except OSError:
        return False

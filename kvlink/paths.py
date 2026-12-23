"""One small thing about paths, so that nobody does it with `str.lstrip`."""
from __future__ import annotations


def without_dot_slash(path: str) -> str:
    """The path without "./" in front. `lstrip("./")` would also take the dot off ".env" and turn it into another name."""
    while path.startswith("./"):
        path = path[2:].lstrip("/")
    return path

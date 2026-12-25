"""Where a name begins, and what begins in a file: for "go to definition" and the list of functions in the editor.

No parser: the places are those at which the search cuts files (`pieces`), and the links between files are its links (`links`). So it is right
for functions, classes, methods and objects, and a name that is only a parameter or a loop variable has no place.
"""
from __future__ import annotations

import re
from typing import Any, Mapping, Optional

from kvlink.studio import links, pieces
from kvlink.studio.mem_search import _declares
from kvlink.studio.text_search import units
from kvlink.text_files import is_program


def outline(path: str, text: str) -> list[dict[str, Any]]:
    """Functions, methods, classes, headings: {name, line}, in the order of the file."""
    return [{"name": p.symbol, "line": p.line_start} for p in pieces.cut(path, text) if p.kind in ("symbol", "heading")]


def _read(kernel: Any, path: str) -> str:
    try:
        raw = (kernel.workspace_root / path).read_bytes()
    except OSError:
        return ""
    return "" if b"\0" in raw[:4096] else raw.decode("utf-8", errors="replace")


def _places(path: str, text: str, name: str) -> list[dict[str, Any]]:
    word, whole = re.compile(rf"(?<![\w$]){re.escape(name)}(?![\w$])"), re.compile(rf"^{re.escape(name)}$")
    out = []
    for n, line in enumerate(re.split(r"\r\n?|\n", text), start=1):
        if (m := word.search(line)) and (pieces.begins_with(path, line, whole) or _declares(line, name)):
            out.append({"path": path, "line": n, "column": units(line[:m.start()]) + 1, "length": units(name), "text": line.strip()[:200]})
    return out


def defined(kernel: Any, view: Any, name: str, path: str, line: int = 1, text: Optional[str] = None, owner: str = "") -> list[dict[str, Any]]:
    """The places at which `name`, seen in line `line` of `path`, begins: the likeliest first. `text`: the file as it stands in the editor.
    `owner`: "Sacrifice" if `Sacrifice.name` stands there; then the file in which that begins is the first to look at.

    What this file has itself or takes from a file that it names is the answer. Only if there is nothing, all files are looked at."""
    here = _read(kernel, path) if text is None else text
    if owner and owner not in ("this", "self", "super"):
        for home in dict.fromkeys(p["path"] for p in defined(kernel, view, owner, path, line, here)):
            if found := _places(home, here if home == path else _read(kernel, home), name):
                return found
    own = _places(path, here, name)
    if own:  # the last one above the cursor: a name can be used in several functions of a file
        above = [p for p in own if p["line"] <= line]
        first = above[-1] if above else own[0]
        return [first, *(p for p in own if p is not first)]
    paths = [f["path"] for f in kernel.list_files(view=view, include_hashes=False, include_ignored=False)]
    linked = [b for a, b in links.between({path: links.named(path, here)}, paths) if a == path]
    found = [p for f in linked for p in _places(f, _read(kernel, f), name)]
    if not found:  # a component is named by its file
        found = [{"path": f, "line": 1, "column": 1, "length": 0, "text": f} for f in linked if f.rpartition("/")[2].partition(".")[0].lower() == name.replace("-", "").lower()]
    if not found:
        sign = name.encode()
        for f in paths:
            if f != path and sign in _bytes(kernel, f):
                found += _places(f, _read(kernel, f), name)
        found.sort(key=lambda p: (not is_program(p["path"]), -links._shared(p["path"], path), p["path"], p["line"]))
    return found


def _bytes(kernel: Any, path: str) -> bytes:
    try:
        return (kernel.workspace_root / path).read_bytes()
    except OSError:
        return b""


def answer(kernel: Any, view: Any, body: Mapping[str, Any]) -> dict[str, Any]:
    """{path, text} -> what begins there; with a `name` and a `line` -> where that begins."""
    path, text = str(body.get("path") or ""), str(body.get("text") or "")
    if name := str(body.get("name") or ""):
        return {"ok": True, "places": defined(kernel, view, name, path, int(body.get("line") or 1), text, str(body.get("owner") or ""))}
    return {"ok": True, "places": outline(path, text)}

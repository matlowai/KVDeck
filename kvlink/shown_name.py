"""How the name of a file stands in a text for a model: on one line, whatever signs it has.

Linux allows a line break in a file name. Written as it is, the rest of the name stands on a line of its own and reads like words of KVDeck.
"""
from __future__ import annotations

import os
import re
from typing import Any

# Line ends and other control signs, signs that turn the direction of writing, bytes that are no text, and the marks that a chat is made of.
# No others: some blanks, joined emoji and letters of many scripts count as "not printable" in Python and are ordinary in names.
_SIGNS = re.compile(
    "[\x00-\x1f\x7f-\x9f\u061c\u200e\u200f\u2028-\u202e\u2066-\u206f\ud800-\udfff]"
    r"|<(?=\|[^\s|<>]{1,128}\|>|/?(?:tool_call|tool_response|think)>)"
)
_WRITTEN = re.compile(r"\\(?:\\|[nrt]|x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4})")
_SHORT = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}
_NAME_KEYS = frozenset({
    "path", "file", "files", "members", "uri", "mounted", "mutated_paths", "scout_files", "visible_files", "brick_id", "from_files",
    "refreshed_files", "created_files", "deleted_files", "footprint_files", "reloaded_from_ram", "reused_vram", "extracted", "yoinked_to_ram", "hot_last",
})


def _escape(m: re.Match[str]) -> str:
    c = m[0]
    return _SHORT.get(c) or (f"\\x{ord(c):02x}" if ord(c) < 256 else f"\\u{ord(c):04x}")


def shown_name(name: object) -> str:
    """The name for the model. Without such signs it is the name itself; with one, a backslash in it is doubled, so that `name_behind` is sure."""
    text = str(name)
    return _SIGNS.sub(_escape, text.replace("\\", "\\\\")) if _SIGNS.search(text) else text


def plain_text(text: object) -> str:
    """What a model wrote, for the person's terminal: signs that would move the cursor or change the colour are shown as such."""
    return "".join(c if c in "\n\t" else _SIGNS.sub(_escape, c) for c in str(text))


def name_behind(written: str) -> str:
    """The name that `shown_name` wrote like this, or `written` itself if it did not write it."""
    if "\\" not in written:
        return written
    name = _WRITTEN.sub(lambda m: "\\" if m[0] == "\\\\" else {"n": "\n", "r": "\r", "t": "\t"}.get(m[0][1]) or chr(int(m[0][2:], 16)), written)
    return name if _SIGNS.search(name) else written


def name_meant(written: str, root: os.PathLike[str] | str) -> str:
    """The real name for a path that a model gives. A file that has exactly the written name comes first, as always."""
    name = name_behind(written)
    if name == written or os.path.lexists(os.path.join(root, written)):
        return written
    if os.path.lexists(os.path.join(root, name)):
        return name
    folder, _, last = name.rpartition("/")  # a new file in a folder with such a name
    before = written.rpartition("/")
    new = folder and before[2] == last and os.path.isdir(os.path.join(root, folder)) and not os.path.lexists(os.path.join(root, before[0]))
    return name if new else written


def names_meant(arguments: Any, root: os.PathLike[str] | str, keys: frozenset[str]) -> dict[str, Any]:
    """The arguments of a tool call with the real names in place of the written ones, before any rule looks at them."""

    def real(value: Any) -> Any:
        return name_meant(value, root) if isinstance(value, str) else [real(v) for v in value] if isinstance(value, (list, tuple)) else value

    return {k: real(v) if k in keys else v for k, v in dict(arguments or {}).items()}


def with_shown_names(value: Any, key: str = "") -> Any:
    """What a tool found, for a model, as JSON: the names of files in it as `shown_name` writes them, all other texts as they are."""
    if isinstance(value, dict):
        return {k: with_shown_names(v, str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [with_shown_names(v, key) for v in value]
    return shown_name(value) if isinstance(value, str) and key in _NAME_KEYS else value

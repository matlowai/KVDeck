"""The numbers (ids) of files and of parts of files, made from their names so that a person can read them in a log.

A name was cut at 40 characters for it. A part of a file in a deep folder then had nothing of the part in its number, and the second
part that was loaded took the place of the first. Now a name that is cut, or that has letters which a number cannot have, gets a mark
of the whole name in front. All other numbers are the ones from before, and what has a number keeps it.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional

if TYPE_CHECKING:
    from kvlink.studio.kernel import StudioKernel

CUT = 40
# 12 hex digits are 48 bits. 100,000 parts, all with the same first 40 characters, are 5 billion pairs. Two of them have the same mark in
# one of 56,000 such projects (with 8 digits there would be about one such pair in each). The graph also looks whether a number is taken
# (`free_id`), so even then nothing is lost. The mark alone has to do only where nobody can look, as in another KVDeck.
MARK = 12


def mark_of(name: str) -> str:
    return hashlib.sha256(name.encode("utf-8", errors="surrogatepass")).hexdigest()[:MARK]


def _slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]+", "_", text).strip("_").lower()


def cut_id(prefix: str, name: str) -> str:
    """As all versions until December 27, 2026 made it."""
    return f"{prefix}_{_slug(name)[:CUT] or 'item'}"


def marked_id(prefix: str, name: str, n: int = 0) -> str:
    """The mark stands in front: a number from before is then no piece of a new one, and none begins like another."""
    return f"{prefix}_{mark_of(f'{name}{chr(0)}{n}' if n else name)}_{_slug(name)[:CUT] or 'item'}"


def slugify_id(prefix: str, name: str) -> str:
    return marked_id(prefix, name) if len(_slug(name)) > CUT or not name.isascii() else cut_id(prefix, name)


def every_id(prefix: str, name: str) -> list[str]:
    """What another KVDeck may call it, whose graph is older or knows a second file with such a name."""
    return list(dict.fromkeys((cut_id(prefix, name), marked_id(prefix, name))))


def free_id(prefix: str, name: str, taken: Callable[[str], bool]) -> str:
    """`taken`: something else has this number. That can be for `a-b` and `a_b`, for a renamed file and a new one under its old name, or by chance."""
    found, n = slugify_id(prefix, name), 0
    while taken(found):
        found, n = marked_id(prefix, name, n), n + 1
    return found


# --- which part it is ---

KEPT = ("slice_key", "slice_label", "asked", "source_chars", "file_range", "file_hash")


def told(ent: Mapping[str, Any]) -> dict[str, Any]:
    """What a brick out of the graph has to know, so that it can be loaded again: which part of its file it is."""
    return {k: v for k in KEPT if (v := (ent.get("meta") or {}).get(k))}


def file_of(part: Mapping[str, Any]) -> str:
    """The file of a part, loaded or in the graph. After a rename only the address in the graph has the new name."""
    uri = str(part.get("uri") or "")
    return str(part.get("file") or uri.startswith("file://") and uri[7:] or (part.get("meta") or {}).get("source_file") or "")


def label_of(part: Mapping[str, Any]) -> str:
    """`chars:0..100`, `word@0..16000`, or the name of an entry of a JSON file. A list from before has it only in the title."""
    if label := part.get("slice_label") or (part.get("meta") or {}).get("slice_label"):
        return str(label)
    title, name = str(part.get("title") or ""), Path(file_of(part)).name
    return title[len(name) + 2 : -1] if name and title.startswith(f"{name} [") and title.endswith("]") else ""


def _is_json(name: str) -> bool:
    return name.lower().endswith(".json")


def _word(label: str, json: bool = False) -> str:
    """What such a label says besides the place, or nothing: `word@0..16000`, and `[3:name]` for an entry of a list in a JSON file."""
    return m[1] if (m := re.fullmatch(r"\[\d+:(.+)\]" if json else r"(.+)@\d+\.\.\d+", label, re.S)) else ""


def same_label(name: str, one: str, other: str) -> bool:
    """Whether two labels mean one part of this file. A word stands for the first place that has it, wherever that is now, so a second place
    of it can only be loaded by its characters. Large and small letters are the same there. Two words at one place have one text."""
    if one == other:
        return True
    if _is_json(name):
        return _word(one, True) != "" and _word(one, True) == _word(other, True)
    return _slug(one) == _slug(other) or _word(one) != "" and _word(one).lower() == _word(other).lower()


def _asked(part: Mapping[str, Any]) -> list[dict[str, Any]]:
    """What may have been asked for to get this part, the likeliest first."""
    asked = part.get("asked") or (part.get("meta") or {}).get("asked") or {}
    known = {k: asked.get(k) for k in ("slice_key", "start_char", "end_char")}
    if any(v is not None for v in known.values()):
        return [known]
    label = label_of(part)
    if place := re.fullmatch(r"chars:(\d+)\.\.(\d+)", label):
        return [{"slice_key": None, "start_char": int(place[1]), "end_char": int(place[2])}]
    if not _is_json(file_of(part)):
        words = [_word(label)]
    else:
        words = [label, *(m[1] for form in (r"\[(\d+)\]", r"\[\d+:(.*)\]", r"\w+\[\w+=(.*)\]", r"(?:summary|arms)\.(.*)") if (m := re.fullmatch(form, label, re.S)))]
    return [{"slice_key": w, "start_char": None, "end_char": None} for w in words if w]


def called(row: Mapping[str, Any]) -> list[str]:
    """Under which names this part may have been written down when it was forgotten (`forgotten_since.part_names`)."""
    return [*filter(None, [label_of(row)]), *(str(a["slice_key"]) for a in _asked(row) if a["slice_key"])]


def is_meant(row: Mapping[str, Any], found: Optional[Mapping[str, Any]], file: str) -> bool:
    """Whether `found`, which has the number that stands in this row of an older list, is what the row means. One number could stand for
    several parts then, and for a whole file. `file`: where the file of the row is now."""
    if not found or row.get("kind") != "subdoc":
        return True
    if found.get("kind") != "subdoc" or file_of(found) not in ("", file):
        return False
    if len(str(row["id"])) != len("subdoc_") + CUT and not _is_json(file) or (label := label_of(row)) and same_label(file, label, label_of(found)):
        return True
    wanted, there = _asked(row), _asked(found)
    return not wanted or not there or any(a == b for a in wanted for b in there)


def bring(k: "StudioKernel", row: Mapping[str, Any], file: str, actor: str) -> Optional[dict[str, Any]]:
    """Load the part that a row of an older list means, out of its file as it is now. None: it is not there. A file that is hidden, or
    with a cut that does not fit any more, is refused as always."""
    from kvlink.studio.guardrails import AccessDeniedByGuardrail

    label = label_of(row)
    with k.deck.on_the_way(), k.quietly():
        for asked in _asked(row):
            try:
                if _is_json(file) and not same_label(file, k._slice_of(file, k.text_for_model(file, actor=actor)[0], **asked)[1], label):
                    continue  # another entry has this word in its name
                return dict(k.mount_subdoc(file, **asked, actor=actor)["brick"])
            except AccessDeniedByGuardrail:
                raise
            except (KeyError, ValueError, OSError):
                continue
    return None

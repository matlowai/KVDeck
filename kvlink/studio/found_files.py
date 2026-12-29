"""Load the files a question needs: KVDeck's own search picks them, best first, as many as the server has room for.

Without this nothing is loaded for a question that a person pastes: the model sees at most ten names and has to open files one by one.
It happens for the first question of a conversation. What is loaded already stays and costs nothing; nothing leaves the card for it.

A long file (`mem_search.LONG`) is not loaded whole: its sections stand in the list one by one, each with its own points, and only those that are chosen are loaded.

Tests, texts and data speak the language of the reports and would push the program aside, so they stand behind it (`in_order`).
"""
from __future__ import annotations

import re
import time
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Any, NamedTuple

from kvlink.shown_name import shown_name
from kvlink.studio import agent_room, full_card
from kvlink.studio.adapters import DEFAULT_THINKING_MAX_TOKENS
from kvlink.studio.card_pages import STATES_KEPT, Pages
from kvlink.text_files import is_program

SETTING = "load_found_files"
MOST = {"100k": 100_000, "200k": 200_000}  # tokens that are stored for one question; "all": what the server has room for
FETCHED = "KVDeck's search"  # stands in the deck as who loaded these files
NAMES = 60  # so many names of files without room are told to the model, best first

_ABOUT = re.compile(r"(?i)\b(tests?|testing|test suite|docs?|documentation|readme|changelog|docstrings?|typos?)\b")


def in_order(hits: Sequence[Mapping[str, Any]], question: str) -> list[Mapping[str, Any]]:
    """The program first, in the order of the search; behind it tests, texts and data. A file that the question names keeps its place, and
    a question whose first line is about tests or documents keeps the order of the search."""
    if _ABOUT.search(question.strip().split("\n", 1)[0]):
        return list(hits)
    front = [is_program(str(h["path"])) or str(h["path"]).rpartition("/")[2] in question for h in hits]
    return [h for h, f in zip(hits, front) if f] + [h for h, f in zip(hits, front) if not f]


class Wanted(NamedTuple):
    """A file, or a section of a long one: characters `start` to `end`."""

    path: str
    tokens: int
    start: int = 0
    end: int = 0
    lines: tuple[int, int] = (0, 0)

    @property
    def what(self) -> Any:  # as `kernel.load_together` takes it
        return (self.path, self.start, self.end) if self.end else self.path


def one_by_one(hits: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """The hits with the sections of a long file in its place, each where its own points put it."""
    out = [{**h, **s} for h in hits for s in h.get("sections") or ({},)]
    return sorted(out, key=lambda h: -float(h.get("score") or 0.0)) if any("sections" in h for h in out) else out


def pick(hits: Iterable[Mapping[str, Any]], loaded: Collection[str], tokens: int, pages: int, page: int = 64, state: int = 0, may_leave: int = 0) -> tuple[list[Wanted], int, list[str]]:
    """(what to load, its tokens, the found files without room). `tokens`, `pages`: the room. What does not fit is passed over.
    `may_leave`: for so many states the computer's memory has room, and the server sends them there by itself."""
    chosen, used, no_room = [], 0, []
    for h in hits:
        path, size = str(h["path"]), max(64, int(h.get("est_tokens") or 0))
        if path in loaded:
            continue
        text = 2 * -(-size // page)
        own = 0 if STATES_KEPT <= len(chosen) < STATES_KEPT + may_leave else state
        need = Pages(text + own, text)  # as `full_card.Room.for_bricks` counts a file that is still to be stored
        if used + size > tokens or need > pages or need.card > Pages(pages).card:
            no_room.append(path)
            continue
        chosen.append(Wanted(path, size, *((h["start"], h["end"], (h["line_start"], h["line_end"])) if "sections" in h else ())))
        used += size
        pages -= need
    have = {w.path for w in chosen}
    return chosen, used, [p for p in dict.fromkeys(no_room) if p not in have]


def how_many(res: Mapping[str, Any]) -> dict[str, Any]:
    """What a model hears when the search has found more than it gives. Nothing if that is all."""
    until, found = int(res.get("skipped") or 0) + len(res.get("hits") or ()), int(res.get("found") or 0)
    return {"found": found, "not_shown": f"At least {found - until} more files match and are not in this list; skip={until} gives the next ones."} if found > until else {}


def load_for(kernel: Any, question: str, view: Any, health: Mapping[str, Any], how: str) -> dict[str, Any]:
    """Search and load. Says what happened, also when no file was loaded: nothing found, no room, not readable, or a server that does not tell its room."""
    t0 = time.perf_counter()
    out: dict[str, Any] = {"files": [], "parts": {}, "because": {}, "tokens": 0, "found": 0, "no_room": 0, "next": [], "further": 0, "not_read": [], "note": "", "search_ms": 0.0, "load_ms": 0.0}
    context = int(health.get("max_model_len") or 0)
    room = kernel.card(health.get("gpu_metrics") or {})
    if not context or not room.known:
        return {**out, "searched": False, "text": "No file was loaded for this question: the server does not say how much room it has."}
    here = list(kernel._files_on_card())
    with kernel._lock:
        aside = {f for b in kernel.vault_bricks.values() if b.get("aside") for f in _names_of(b)}
        held = sum(int(b.get("tokens") or 0) for b in kernel.active_bricks)
    # `as_file`: KVDeck counts four signs a token, a file has up to a sixth more
    tokens = max(0, agent_room.Room.of(context).files * 6 // 7 - held)
    tokens = min(tokens, MOST.get(how, tokens))
    pages = room.free + kernel.kept.gives(room) - room.for_answer(DEFAULT_THINKING_MAX_TOKENS) - room.for_bricks(here)
    res = kernel.mem_search_query(question, top_k=1_000_000, view=view)
    hits, note = res["hits"], str(res.get("note") or "")
    searched = time.perf_counter()
    loaded = kernel.loaded_files(view) | aside  # what had to leave a full card does not come back by a search
    files, _, no_room = pick(in_order(one_by_one(hits), question), loaded, tokens, pages, room.page, room.state, room.may_leave)
    done = set(kernel.load_together([w.what for w in files], view, f"Loaded {len({w.path for w in files})} files for your question", FETCHED)) if files else set()
    got = [w for w in files if w.what in done]
    names = list(dict.fromkeys(w.path for w in got))
    used = sum(w.tokens for w in got)
    parts: dict[str, list[tuple[int, int]]] = {}
    for w in sorted(got, key=lambda w: w.start):
        if w.end:
            parts.setdefault(w.path, []).append(w.lines)
    because = {str(h["path"]): h.get("because") or "" for h in hits if str(h["path"]) in set(names)}
    not_read = [f for f in dict.fromkeys(w.path for w in files) if f not in names and kernel.is_path_visible_in_view(f, view)]  # one that was hidden meanwhile is not spoken of
    if names:
        of_long = f", of {len(parts)} long {'one' if len(parts) == 1 else 'ones'} only the sections that fit it" if parts else ""
        said = f"{len(names)} files loaded for this question (about {used:,} tokens{of_long})" + (f"; {len(no_room):,} more were found but have no room." if no_room else ".")
    elif no_room:
        said = f"No file was loaded for this question: {len(no_room):,} were found, but there is no room for them."
    elif hits and not files:
        said = "What the search found for this question was loaded already."
    elif hits:
        said = "No file was loaded for this question."
    else:
        said = "The search found no file for this question."
    if not_read:
        said += f" Found, but could not be read: {', '.join(map(shown_name, not_read))}."
    return {
        **out, "searched": True, "files": names, "parts": parts, "because": because, "tokens": used, "found": len(hits), "no_room": len(no_room), "next": no_room[:NAMES], "further": len(no_room[NAMES:]),
        "not_read": not_read, "note": note, "search_ms": round((searched - t0) * 1000.0, 1), "load_ms": round((time.perf_counter() - searched) * 1000.0, 1),
        "text": f"{said} {note}".strip(),
    }


MANY = 5000  # files that are counted one by one, each against the rules of what may be seen: half a second. The model only needs to know that there are many


def the_project(name: str, files: int, shown: int, search: str, read: str) -> str:
    """Without this line a model that sees no file says that there is none, or that something does not exist, and does not look.
    `files`: more than `MANY` stands for any larger number. `read` empty: it has no tools for this answer. Told to look all the same, it wrote its search down in place of the answer."""
    has = f"PROJECT: the folder {shown_name(name)} with {f'more than {MANY:,}' if files > MANY else f'{files:,}'} files. "
    if shown >= files and files <= MANY:
        return has + "All of them are in front of you."
    if not read:
        return has + (f"Only {shown:,} of them are in front of you" if shown else "None of them is in front of you") + ", and you cannot open others for this answer."
    now = f"Only {shown:,} of them are in front of you; {search} finds the others" if shown else f"None of them is in front of you yet; {search} finds them"
    return has + now + f" and {read} shows them. Look there before you say that something is not there."


def for_the_model(found: Mapping[str, Any], loaded: Collection[str], read: str = "read_workspace_file") -> str:
    """What stands in the table of memory: what the search for the first question found and the model cannot see, or that it found nothing."""
    if not found.get("searched"):
        return ""
    lines = []
    if parts := {n: p for n, p in (found.get("parts") or {}).items() if n in loaded}:
        lines.append(
            f"LOADED IN PART (long files: only these lines are in front of you, counted when they were loaded{f'; {read} shows the others' if read else ''}): "
            + "; ".join(f"{shown_name(n)} lines {', '.join(f'{a}-{b}' for a, b in p)}" for n, p in parts.items())
        )
    if names := [n for n in found["next"] if n not in loaded]:
        lines.append(
            f"FOUND, NOT LOADED (the search found them for the first question, there was no room; you cannot see them now{f', {read} shows one' if read else ''}), best first: "
            + "; ".join(map(shown_name, names)) + (f"; and {found['further']} more, further down" if found["further"] else "")
        )
    if names := [n for n in found["not_read"] if n not in loaded]:
        lines.append("FOUND, COULD NOT BE READ: " + "; ".join(map(shown_name, names)))
    if not found["found"]:
        lines.append("The search for the first question found no file.")
    if found["note"]:
        lines.append(f"About that search: {found['note']}")
    return "\n".join(lines)


def _names_of(brick: Mapping[str, Any]) -> list[str]:
    return [str(brick["file"])] if brick.get("file") else [str(m) for m in brick.get("members") or ()]

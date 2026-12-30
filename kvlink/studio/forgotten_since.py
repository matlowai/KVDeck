"""Files that were forgotten, in Studio or with `/forget` in `kvdeck chat`: no older list loads them again.

Both programs write into the same file, `forgotten.jsonl` beside the kept conversations of the project (`talk_place`). Lists are named
snapshots, Studio's conversations, and the files of the last time that come back with a new start. Forgetting is no ban: once a file is
loaded again by its name it is loaded, and lists bring it back again. That time is kept here.
"""
from __future__ import annotations

import contextlib
import json
import time
from typing import TYPE_CHECKING, Any, Collection, Iterable, Mapping, Optional, Sequence

from kvlink.shown_name import shown_name
from kvlink.studio.part_ids import CUT
from kvlink.talk_place import TalkPlace

if TYPE_CHECKING:
    from kvlink.studio.kernel import StudioKernel

FORGOTTEN = "forgotten since then; load it by name if you want it"
KEY = "loaded_after_forgetting"
AHEAD = "forgotten_seen_first"  # `TalkPlace.seen_first`
STAYS = (
    "The file itself stays on the disk. The conversation stays too, and its record on this computer, with what the model read, printed or noted. "
    "Answers that quote the file go to the model again with your next questions, but not what it thought with the file in front of it; a new conversation begins without them."
)


class ForgottenSince(LookupError):
    """This file was forgotten after the list was made."""


def line(names: Sequence[str]) -> str:
    """For the person."""
    return f"Forgotten since then, not loaded: {', '.join(map(shown_name, names))}. Load {'it' if len(names) == 1 else 'one'} by name if you want it." if names else ""


def not_heard(name: str, why: str) -> str:
    """For the person. `why`: `TalkPlace.theirs`."""
    return f"KVDeck's list of forgotten files is in this project (.kv_os), and {why}. It could be somebody else's, so your other KVDecks take nothing out because of it. Forget {shown_name(name)} there too."


def part_names(brick: Mapping[str, Any]) -> list[str]:
    """Under which a loaded part of a file is written down when it is forgotten, and found by others. None: it is the whole file.

    What was asked for, and the id of the brick, but not one that an older version may have cut: other parts of a file with a long path have
    that one too (`part_ids`)."""
    if brick.get("kind") != "subdoc":
        return []
    asked, brick_id = brick.get("asked") or {}, str(brick.get("id") or "")
    key = brick.get("slice_key") or asked.get("slice_key") or brick.get("slice_label") or f"chars:{asked.get('start_char')}..{asked.get('end_char')}"
    return [str(key), *([brick_id] if len(brick_id) != len("subdoc_") + CUT else [])]


class Since:
    def __init__(self, kernel: "StudioKernel") -> None:
        self._k = kernel
        self._seen: Any = None
        self._all: dict[str, float] = {}  # whoever wrote it: no list loads these files
        self._whole: dict[str, float] = {}  # without those of which only a part was forgotten
        self._parts: dict[tuple[str, str], float] = {}
        self._own: tuple[dict[str, float], dict[tuple[str, str], float]] = {}, {}  # what is surely this person's: only because of this something is deleted
        self.unsure: dict[str, float] = {}  # `TalkPlace.unsure`, the last time of each: nothing is deleted because of these, and the person hears of it
        self._older = -1  # so many renames were known when that was decided. -1: no line is that old
        self._place: Optional[TalkPlace] = None
        self._ahead: dict[float, float] = {}
        with contextlib.suppress(Exception):  # there is none
            self._ahead.update((float(said), float(at)) for said, at in json.loads(kernel.time_machine.get_meta(AHEAD) or "{}").items())

    def write(self, names: Iterable[str], at: Optional[float] = None, notes: Optional[dict[str, Any]] = None, part: Collection[str] = (), last: bool = False) -> str:
        """Why it could not be written down, or nothing."""
        try:
            return self.talks(anew=True).forget_files(sorted(names), at, notes, part, last)
        except Exception as e:
            return str(e) or type(e).__name__

    def talks(self, anew: bool = False) -> TalkPlace:
        if anew or self._place is None:  # the first `kvdeck chat` of this project may have made its folder since
            self._place = TalkPlace(self._k.workspace_root)
            self._place.seen_first = self._ahead
        return self._place

    def _look(self) -> None:
        with contextlib.suppress(Exception):  # a folder that cannot be read: nothing is known then
            place, n = self.talks(), len(self._ahead)
            if (seen := place.forgotten_stamp()) != self._seen or self._older >= 0 and self._older != len(self._k._renames()) or max((*self._all.values(), *self._parts.values()), default=0.0) > time.time() + 1:  # or the clock was put right since
                rows, own = place.forgotten_rows(), place.own_rows()
                self._all, self._whole, self._parts = place.forgotten(rows), place.forgotten(rows, whole=True), place.forgotten_parts(rows)
                renames = self._k._renames() if any(r.get("name") and not r.get("sure") for r in own) else None
                unsure = place.unsure(own, renames) if renames is not None else set()
                own = [r for r in own if r.get("sure") or (str(r.get("name")), r["at"]) not in unsure]
                self._own = place.forgotten(own, whole=True), place.forgotten_parts(own)
                self.unsure = {n: at for n, at in sorted(unsure) if at > self._own[0].get(n, 0.0)}
                self._older = -1 if renames is None else len(renames)
                self._seen = seen
            if len(self._ahead) != n and self._k.auto_persist:
                self._k.time_machine.set_meta(AHEAD, json.dumps(self._ahead))

    def known(self) -> tuple[dict[str, float], dict[tuple[str, str], float], Any]:
        """File -> when this person forgot it last. File and part -> the same for a part. The third: another one as soon as that changes."""
        self._look()
        return *self._own, self._seen

    def _forgotten(self) -> dict[str, float]:
        self._look()
        return self._all

    def when_loaded(self, name: str) -> float:
        return self._loaded().get(name, 0.0) if name in self._forgotten() else time.time()

    def _loaded(self) -> dict[str, float]:
        with contextlib.suppress(ValueError, TypeError):
            if isinstance(kept := json.loads(self._k.time_machine.get_meta(KEY) or "{}"), dict):
                return {str(n): float(at) for n, at in kept.items()}
        return {}

    @staticmethod
    def _unclear(loaded: Mapping[str, float], name: str) -> float:
        """When a version until December 27, 2026 noted a load of this file: it did not say whether that was a part, or which."""
        parts = {key: when for key, when in loaded.items() if key.startswith(f"{name}\0")}
        return parts.get(f"{name}\0\0", 0.0) if (at := loaded.get(name, 0.0)) in parts.values() else at

    def loaded_again(self, name: str, part: Collection[str] = ()) -> None:
        """Somebody has loaded this file by its name, or this `part` of it (`part_names`). Only noted if it, or a part of it, had been forgotten."""
        at = max(self._forgotten().get(name, 0.0), *(when for (n, _), when in self._parts.items() if n == name), 0.0)
        keys, loaded = [name, *(f"{name}\0{p}" for p in part or [""])], self._loaded()
        if not at or all(loaded.get(key, 0.0) > at for key in keys):
            return
        if old := self._unclear(loaded, name):
            loaded[f"{name}\0\0"] = old
        with contextlib.suppress(Exception):  # the disk is full: an older list leaves it out, and says so
            self._k.time_machine.set_meta(KEY, json.dumps({**loaded, **dict.fromkeys(keys, time.time())}, ensure_ascii=False))

    def out_of(self, names: Iterable[Optional[str]], at: float, part: Collection[str] = (), sure: bool = True) -> list[str]:
        """Which of these files were forgotten after `at`, when the list was made, and not loaded again since. `at` 0: the list keeps no time.
        `part`: the list has only this part of the file (`part_names`). Then it does not matter that another part was forgotten, or loaded again.
        `sure`: False if a note of an older version, which did not say what was loaded again, can mean another part."""
        forgotten = self._forgotten()
        names = [n for n in dict.fromkeys(str(n) for n in names if n) if n in forgotten or any((n, p) in self._parts for p in part)]
        loaded = self._loaded() if names else {}

        def out(n: str) -> bool:
            again = loaded.get(n, 0.0)
            if not part:
                return forgotten.get(n, 0.0) > max(at, again)
            this = max(loaded.get(f"{n}\0{p}", 0.0) for p in ("", *part))
            if sure:
                this = max(this, self._unclear(loaded, n))
            return self._whole.get(n, 0.0) > max(at, this) or max(self._parts.get((n, p), 0.0) for p in part) > max(at, this)

        return [n for n in names if out(n)]

    def ever(self, names: Iterable[Optional[str]], at: float) -> bool:
        """Whether one of these files was forgotten after `at`, also if it was loaded again since: for what the model thought before that."""
        forgotten = self._forgotten()
        return any(forgotten.get(str(n), 0.0) > at for n in names if n)

    def any_since(self, at: float) -> bool:
        """Whether any file was."""
        return any(when > at for when in self._forgotten().values())

    def any_of(self, names: Iterable[Optional[str]], at: float, part: Collection[str] = ()) -> bool:
        return bool(self.out_of(names, at, part))

"""Files that were forgotten, in Studio or with `/forget` in `kvdeck chat`: no older list loads them again.

Both programs write into the same file, `forgotten.jsonl` beside the kept conversations of the project (`talk_place`). Lists are named
snapshots, Studio's conversations, and the files of the last time that come back with a new start. Forgetting is no ban: once a file is
loaded again by its name it is loaded, and lists bring it back again. That time is kept here.
"""
from __future__ import annotations

import contextlib
import json
import time
from typing import TYPE_CHECKING, Any, Iterable, Optional, Sequence

from kvlink.shown_name import shown_name
from kvlink.talk_place import TalkPlace

if TYPE_CHECKING:
    from kvlink.studio.kernel import StudioKernel

FORGOTTEN = "forgotten since then; load it by name if you want it"
KEY = "loaded_after_forgetting"
STAYS = (
    "The file itself stays on the disk. The conversation stays too, and its record on this computer, with what the model read, printed or noted. "
    "Answers that quote the file go to the model again with your next questions; a new conversation begins without them."
)


class ForgottenSince(LookupError):
    """This file was forgotten after the list was made."""


def line(names: Sequence[str]) -> str:
    """For the person."""
    return f"Forgotten since then, not loaded: {', '.join(map(shown_name, names))}. Load {'it' if len(names) == 1 else 'one'} by name if you want it." if names else ""


class Since:
    def __init__(self, kernel: "StudioKernel") -> None:
        self._k = kernel
        self._read: tuple[Any, dict[str, float]] = (None, {})
        self._place: Optional[TalkPlace] = None

    def write(self, names: Iterable[str], at: Optional[float] = None, notes: Optional[dict[str, Any]] = None) -> str:
        """Why it could not be written down, or nothing."""
        try:
            return self.talks(anew=True).forget_files(sorted(names), at, notes)
        except Exception as e:
            return str(e) or type(e).__name__

    def talks(self, anew: bool = False) -> TalkPlace:
        if anew or self._place is None:  # the first `kvdeck chat` of this project may have made its folder since
            self._place = TalkPlace(self._k.workspace_root)
        return self._place

    def _forgotten(self) -> dict[str, float]:
        with contextlib.suppress(Exception):  # a folder that cannot be read: nothing is known then
            if (seen := self.talks().forgotten_stamp()) != self._read[0]:
                self._read = seen, self.talks().forgotten()
        return self._read[1]

    def _loaded(self) -> dict[str, float]:
        with contextlib.suppress(ValueError, TypeError):
            if isinstance(kept := json.loads(self._k.time_machine.get_meta(KEY) or "{}"), dict):
                return {str(n): float(at) for n, at in kept.items()}
        return {}

    def loaded_again(self, name: str) -> None:
        """Somebody has loaded this file by its name. Only noted if it had been forgotten."""
        at = self._forgotten().get(name)
        if at is None or (loaded := self._loaded()).get(name, 0.0) > at:
            return
        with contextlib.suppress(Exception):  # the disk is full: an older list leaves it out, and says so
            self._k.time_machine.set_meta(KEY, json.dumps({**loaded, name: time.time()}, ensure_ascii=False))

    def out_of(self, names: Iterable[Optional[str]], at: float) -> list[str]:
        """Which of these files were forgotten after `at`, when the list was made, and not loaded again since. `at` 0: the list keeps no time."""
        forgotten = self._forgotten()
        named = [n for n in dict.fromkeys(str(n) for n in names if n) if n in forgotten]
        loaded = self._loaded() if named else {}
        return [n for n in named if forgotten[n] > max(at, loaded.get(n, 0.0))]

    def any_of(self, names: Iterable[Optional[str]], at: float) -> bool:
        return bool(self.out_of(names, at))

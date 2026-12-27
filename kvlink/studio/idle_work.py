"""What KVDeck stores again on the model server while nobody asks: whether there is room for it, and one line that says what was done.

It is only for a better place. The old brick of a file is good until the new one is there, so nothing may leave a full card for it.
"""
from __future__ import annotations

import threading
from typing import Any, Iterable, Mapping, Optional

from kvlink.studio.full_card import Room


def _seconds(seconds: float) -> str:
    n = max(1, round(seconds))
    return f"{n} second{'s' if n != 1 else ''}"


def storing(files: int, seconds: float) -> str:
    """For the person, after a run of the agent that has changed a lot."""
    return (f"The answer is done. The model server stores {files} changed file{'s' if files != 1 else ''} now, which takes about {_seconds(seconds)}. "
            "You can go on: a question that comes earlier waits until the rest is stored, and gets the new text.")


def reading(files: int, seconds: float) -> str:
    """For the person, after the change to another local model."""
    return (f"The model reads your {files} file{'s' if files != 1 else ''} now, which takes about {_seconds(seconds)}. "
            "You can ask at once: your question goes first.")


def have_read(files: int, seconds: float) -> str:
    return f"The model has read your {files} file{'s' if files != 1 else ''}, in {seconds:.1f} seconds."


class IdleWork:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._files, self._last = 0, ""
        self._free: Optional[int] = None  # pages that were free when the last round began
        self._need = 0
        self.full = False  # nothing more is stored now
        self._refused: Optional[tuple[Optional[int], int, int]] = None  # by the server: free pages then, pages wanted, revision of the deck

    def may_begin(self, room: Room, bricks: Iterable[Mapping[str, Any]], revision: int) -> bool:
        """After a refusal only when so much more is free as the work takes: the server needs more than the pages of the files,
        and how much more it does not say. A server that gives no numbers is asked again when the deck has changed."""
        need = room.for_bricks(bricks) if room.known else 0
        with self._lock:
            self._free, self._need = (room.free if room.known else None), need
            self.full = room.known and room.short(need) > 0
            if self._refused and not self.full:
                free, wanted, then = self._refused
                self.full = (room.free < free + max(need, wanted)) if room.known and free is not None else revision == then
            if not self.full:
                self._refused = None
            return not self.full

    def no_room(self, revision: int, copies: bool = False) -> None:
        """`copies`: there was none to join pieces. How much that takes nobody says, so after the next change or answer it is tried again."""
        with self._lock:
            self._refused, self.full = None if copies else (self._free, self._need, revision), True

    def stored(self, at: str) -> None:
        with self._lock:
            self._files, self._last = self._files + 1, at

    def line(self) -> str:
        """For the overview. Empty when nothing was done and nothing is held back."""
        with self._lock:
            n, last, full = self._files, self._last, self.full
        done = f"while nobody asked, {n} file{'s were' if n > 1 else ' was'} stored again in a better place, last at {last}" if n else ""
        return done + ("; " if done and full else "") + ("no files are stored again now, the card has no room" if full else "")

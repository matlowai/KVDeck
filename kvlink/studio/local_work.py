"""Who is asking the local model now, so that it is not exchanged in the middle of a piece of work.

An answer with tools, the coding agent or a comparison asks the model several times, and each time names files that are stored on its
server. Another server does not know them. So a change waits until such work has ended, and then happens by itself; the person can stop
the work instead. An answer in one step holds the change up only until it is on its way: it then ends well although its files are taken off.
"""
from __future__ import annotations

import threading
from typing import Any, Callable, Mapping, Optional

from kvlink.studio import stopping


class AtWork(ValueError):
    def __init__(self, what: str) -> None:
        super().__init__(f"The local model is still needed: {what}. Nothing was changed. Try again when that has ended, or stop it.")
        self.what = what


class Work:
    """One piece of work. It ends with `over`, or when nobody holds it any more: a stream that the reader has left."""

    def __init__(self, all_of_it: "LocalWork", what: str, stop: Optional[Callable[[], Any]]) -> None:
        answer = stopping.current()
        self.what, self.stop, self._all = what, stop or (answer.stop if answer is not None else None), all_of_it

    def over(self) -> None:
        self._all._over(id(self))

    __del__ = over


class LocalWork:
    def __init__(self, ended: Callable[[], None]) -> None:
        self._lock = threading.RLock()  # `over` may come from the garbage collector while this thread is in here
        self._now: dict[int, tuple[str, Optional[Callable[[], Any]]]] = {}  # not the work itself, or it would never be let go
        self._ended = ended  # called when nothing is left and a change waits
        self._wish: dict[str, Any] = {}  # the change that waits

    def begin(self, what: str, stop: Optional[Callable[[], Any]] = None) -> Work:
        work = Work(self, what, stop)
        with self._lock:
            self._now[id(work)] = work.what, work.stop
        return work

    def _over(self, key: int) -> None:
        with self._lock:
            if self._now.pop(key, None) is None or self._now or not self._wish:
                return
        threading.Thread(target=self._ended, name="change-the-model", daemon=True).start()

    def now(self) -> str:
        """What is being done, in words; empty if nothing."""
        with self._lock:
            return " and ".join(dict.fromkeys(what for what, _ in self._now.values()))

    def wait_with(self, wish: Mapping[str, Any]) -> None:
        with self._lock:
            self._wish = dict(wish)
            if self._now:
                return
        threading.Thread(target=self._ended, name="change-the-model", daemon=True).start()  # it has ended just now

    def wish(self, take: bool = False) -> dict[str, Any]:
        """The change that waits. `take`: it is made or given up now."""
        with self._lock:
            wish = dict(self._wish)
            if take:
                self._wish = {}
            return wish

    def stop(self) -> None:
        with self._lock:
            stops = [stop for _, stop in self._now.values() if stop]
        for stop in stops:
            stop()

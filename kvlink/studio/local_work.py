"""Who is asking the local model now, so that it is not exchanged in the middle of a piece of work.

An answer with tools, the coding agent or a comparison asks the model several times, and each time names files that are stored on its
server. Another server does not know them. So a change waits until such work has ended, and then happens by itself; the person can stop
the work instead. While a model is being unloaded and another one loaded (`loading.py`), it is the other way round: new work waits until that is over.
An answer in one step holds the change up only until it is on its way: it then ends well although its files are taken off.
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


class BeingLoaded(ValueError):
    def __init__(self) -> None:
        super().__init__("A local model is just being loaded. Wait until that has ended, or cancel it. Nothing was changed.")


class LocalWork:
    def __init__(self, ended: Callable[[], None]) -> None:
        self._lock = threading.Condition(threading.RLock())  # `over` may come from the garbage collector while this thread is in here
        self._now: dict[int, tuple[str, Optional[Callable[[], Any]]]] = {}  # not the work itself, or it would never be let go
        self._ended = ended  # called when nothing is left and a change waits
        self._wish: dict[str, Any] = {}  # the change that waits
        self._holder: Optional[int] = None  # the thread that loads a model, as long as new work has to wait for it
        self._doors: list[threading.Event] = []  # one for each that waits

    def begin(self, what: str, stop: Optional[Callable[[], Any]] = None) -> Work:
        """Waits while a model is being loaded, so not to be called with a lock that others need. If the person stops this answer meanwhile, it goes on
        without being counted: it asks no model any more."""
        work, answer = Work(self, what, stop), stopping.current()
        while True:
            with self._lock:
                if self._holder is None:
                    self._now[id(work)] = work.what, work.stop
                    return work
                self._doors.append(door := threading.Event())
            if not (answer.wait(door, threading.TIMEOUT_MAX) if answer is not None else door.wait()) or answer is not None and answer.stopped:
                return work

    def hold(self, given_up: threading.Event) -> bool:
        """For who loads a model: waits until the work of now has ended, and from that moment on new work waits. False: given up meanwhile (`look_again` tells)."""
        with self._lock:
            while self._now:
                if given_up.is_set():
                    return False
                self._lock.wait()
            self._holder, self._wish = threading.get_ident(), {}  # a change that waited is the older wish
            return True

    def look_again(self) -> None:
        with self._lock:
            self._lock.notify_all()

    def let_go(self) -> None:
        with self._lock:
            self._holder = None
            doors, self._doors = self._doors, []
        for door in doors:
            door.set()

    def held_by_another(self) -> bool:
        """Whether a model is being loaded, and not by this thread: then nobody else changes the server."""
        with self._lock:
            return self._holder not in (None, threading.get_ident())

    def _over(self, key: int) -> None:
        with self._lock:
            if self._now.pop(key, None) is None or self._now:
                return
            self._lock.notify_all()
            if not self._wish:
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

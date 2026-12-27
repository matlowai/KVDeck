"""Questions that this KVDeck asks at the same moment.

The server says how much room there is now. A question that has been asked and does not run yet is not in that number, so eight
questions that come together would all see the same room. Each question therefore says here that it comes, that it runs, and that
its answer has ended.

What a question takes before its answer is written: one copy of all files it goes with, their text without their states, and beside
it a state and its own text. Questions with the same files share one copy. When a file leaves or comes back the files are others,
and the next question needs a copy of its own, while the old one is still being read. So for a while it costs less to wait until
an answer has ended than to put files away, and store them again later. How long: until the waiting has cost as much as storing
those files again, as this KVDeck has measured it on this server. Nobody knows when an answer ends, but so the two together never
cost more than twice the better one.
"""
from __future__ import annotations

import contextlib
import threading
from typing import Any, Callable, Collection, Hashable, Iterator

from kvlink.studio import stopping
from kvlink.studio.card_pages import Pages

OWN_TOKENS = 8_192  # what goes along beside the files: rules, tools, map, the talk so far. Seen: 3,000 to 7,000 tokens


class Asked:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._files: dict[Hashable, frozenset[Any]] = {}  # question -> the stored files it goes with
        self._runs: set[Hashable] = set()  # what these hold the server counts itself
        self._waits: set[threading.Event] = set()
        self._storings, self._storing_s = 0, 0.0

    def stored(self, seconds: float) -> None:
        with self._lock:
            self._storings, self._storing_s = self._storings + 1, self._storing_s + seconds

    @property
    def one_storing(self) -> float:
        """Seconds that storing a file has taken so far, on average. 0: not known yet."""
        with self._lock:
            return self._storing_s / self._storings if self._storings else 0.0

    def comes(self, key: Hashable, files: Collection[Any]) -> None:
        with self._lock:
            self._files[key] = frozenset(files)
            self._runs.discard(key)

    def runs(self, key: Hashable) -> None:
        with self._lock:
            if key in self._files:
                self._runs.add(key)
                self._tell()  # the server knows now what it really takes

    def ends(self, key: Hashable) -> None:
        with self._lock:
            self._runs.discard(key)
            if self._files.pop(key, None) is not None:
                self._tell()

    def _tell(self) -> None:
        for event in self._waits:
            event.set()

    def beside(self, key: Hashable) -> bool:
        with self._lock:
            return any(k != key for k in self._files)

    def need(self, key: Hashable, files: Collection[Any], text: int, room: Any) -> Pages:
        """Pages for this question and for all that were asked and do not run yet. `text`: pages of one copy of its files."""
        with self._lock:
            there = {f for k, f in self._files.items() if k != key and k in self._runs}
            come = [frozenset(files), *(f for k, f in self._files.items() if k != key and k not in self._runs)]
        copies = len(set(come) - there)  # one for all that go with the same files, and none if an answer that runs reads it already
        return sum((room.with_state(-(-OWN_TOKENS // room.page)) for _ in come), Pages(text * copies))

    @contextlib.contextmanager
    def news(self) -> Iterator[Callable[[float], bool]]:
        """Inside, call what you get to wait until an answer begins or ends. What happened since the beginning of this block counts."""
        event = threading.Event()
        with self._lock:
            self._waits.add(event)
        try:
            yield lambda seconds: stopping.wait(event, seconds)
        finally:
            with self._lock:
                self._waits.discard(event)

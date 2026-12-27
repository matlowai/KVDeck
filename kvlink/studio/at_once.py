"""Questions that come at the same moment, for instance from eight agents of one person: what they have in common is done once.

Each question looks at the same files, joins the same deck, and sends the same table of files behind it, which the model server then
reads for each of them. The first question goes ahead as if it were alone. Those that come while it is at it wait for its end, and
find the work done. A question waits once for each kind of work and then goes on, whatever the first one has come to. The exception
is a first one that a person has stopped: then the next goes ahead.
"""
from __future__ import annotations

import contextlib
import hashlib
import itertools
import threading
import time
from typing import Any, Callable, ContextManager, Iterator, Mapping, Optional, Sequence

from kvlink import kept_start
from kvlink.studio import stopping


SILENT_S = 16.0  # Flare writes an empty line after 15 seconds of silence, and then it takes up to a second to see whether the question waits
# in vain. Older versions write none, so the others look at the clock too


class OwnWork:
    """KVDeck puts one question together at a time, the one that came first before the others. Eight at once take turns in Python and wait
    for each other at every look at a file, so the first one left as late as the last, and all later than one after the other. What the
    first one has done, joining a changed deck and making the table of its files, the others find done.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._numbers = itertools.count()
        self._line: dict[threading.Event, int] = {}  # whose turn it is or who waits for it -> the number of the question
        self._at_it: Optional[threading.Event] = None
        self._mine = threading.local()

    def number(self) -> int:
        """For a question that has just come. Its work is done in several parts, and it keeps its place between them."""
        return next(self._numbers)

    def begin(self, number: int) -> threading.Event:
        """Waits for its turn. The caller must hold nothing that a question before it may need, and has to call `over` with the result."""
        turn = self._mine.turn = threading.Event()
        with self._lock:
            self._line[turn] = number
            self._next()
        if not turn.is_set():
            stopping.wait(turn, None)  # Stop ends it too; then the answer ends at its next step
        return turn

    def _next(self) -> None:
        if self._at_it is None and self._line:
            self._at_it = min(self._line, key=self._line.__getitem__)
            self._at_it.set()

    def over(self, turn: Optional[threading.Event] = None) -> None:
        """The next one may begin. Without `turn` it is the one of this thread, before something that can take long and does nothing for
        the others."""
        turn = turn or getattr(self._mine, "turn", None)
        with self._lock:
            if self._line.pop(turn, None) is not None and self._at_it is turn:
                self._at_it = None
                self._next()

    @contextlib.contextmanager
    def turn(self, number: int) -> Iterator[None]:
        turn = self.begin(number)
        try:
            yield
        finally:
            self.over(turn)


class Reader:
    """One question on its way to the model server. As a context manager it ends when the server has begun to answer or has refused."""

    def __init__(self, reads: Optional[OneReads] = None, text: str = "", keys: Optional[dict[int, str]] = None) -> None:
        self._reads, self.text, self.keys = reads, text, keys or {}
        self.over = threading.Event()  # nobody waits for it any more
        self.waiting: dict[threading.Event, Reader] = {}  # one for each that waits: Stop sets the event of the one it ends, and only that
        self.stopped = False
        self.shared = 0  # so many characters another question had read before this one left
        self.waited = False
        self.asked_at = time.monotonic()  # or when files have left the card for it
        self.refused = False  # the server has waited for room for it, in vain

    def __enter__(self) -> Reader:
        if self._reads is not None:
            self._reads.here.reader = self
        return self

    def __exit__(self, wrong: Any, *_: Any) -> None:
        if self._reads is not None:
            self._reads.here.reader = None
            self._reads.ended(self, False, made_room=self.refused and wrong is None)

    def watch(self, stream: Iterator[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        """The first word shows that the server has read the question, and kept the places in it."""
        if self._reads is None:
            yield from stream
            return
        for event in stream:
            if not self.over.is_set():
                # "told": it stands still on a full card. "done" without a word before it: its connection was cut, perhaps by Stop.
                self._reads.ended(self, event.get("type") not in ("told", "done"))
            if event.get("type") == "done":
                self._reads.judge(self, event)
            yield event


class OneReads:
    """For one model server: which beginnings behind which files it is reading now, and which it has read. No text is kept here."""

    LAST = 64  # beginnings read last, 64 letters each. One that is forgotten is waited for once more, for the time of a short question

    def __init__(self, tokens_before: Callable[[str, Sequence[int]], list[int]]) -> None:
        self._tokens_before = tokens_before
        self._lock = threading.Lock()
        self._reading: dict[str, Reader] = {}
        self._read: dict[str, None] = {}
        self.here = threading.local()
        self.helps = True  # False after a question waited and the server had kept nothing, until it is seen to keep something

    def ask(
        self, request: Mapping[str, Any], may_wait: bool = True, meanwhile: Callable[[], ContextManager[Any]] = contextlib.nullcontext,
        seconds_left: Optional[Callable[[], float]] = None,
    ) -> Reader:
        """Call it right before the last look at what may be sent, because it can wait. `request`: what `stream_completion` gets.

        `may_wait`: False for one that holds something which the one ahead may need. `meanwhile` is open while it waits. `seconds_left`:
        until the time of the one who asks is over.
        """
        text = kept_start.one_message(request.get("messages") or ()) if request.get("brick_ids") else None
        places = kept_start.usable(text, request.get("kept_at") or ()) if text else []
        if not text or not places:
            return Reader()
        # Behind other files the same words are another reading.
        begun, at, keys = hashlib.sha256(repr((request.get("model_id"), request.get("compose_mode"), request["brick_ids"])).encode()), 0, {}
        for place in places:
            begun.update(text[at:place].encode("utf-8", "surrogatepass"))
            at, keys[place] = place, begun.hexdigest()
        me, ahead = Reader(self, text, keys), None
        while True:
            with self._lock:
                me.shared = max((p for p, key in keys.items() if key in self._read), default=0)
                if me.shared:
                    self._note_read(keys[me.shared])  # asked for again
                ahead = self._worth_waiting_for(me) if may_wait and self.helps and (ahead is None or ahead.stopped) else None
                if ahead is None:
                    for key in keys.values():
                        if key not in self._read:
                            self._reading.setdefault(key, me)
                    return me
                ahead.waiting[go_on := threading.Event()] = me
            me.waited = True
            with meanwhile():
                stopping.wait(go_on, SILENT_S if seconds_left is None else max(0.0, min(SILENT_S, seconds_left())))

    def _worth_waiting_for(self, me: Reader) -> Optional[Reader]:
        for place in sorted(me.keys, reverse=True):
            ahead = self._reading.get(me.keys[place])
            if ahead is None or place <= me.shared:
                continue
            if place - me.shared < 4 * kept_start.WORTH_KEEPING:  # characters: these tables have 3.2 to 4.2 for a token
                return None
            # Without waiting both share the server, and this one's first word comes after about twice its own text. With waiting it comes
            # after the whole text of the other one and its own rest. That is more behind a very long conversation.
            return ahead if len(ahead.text) - me.shared + len(me.text) - place <= 2 * (len(me.text) - me.shared) else None
        return None

    def _note_read(self, key: str) -> None:
        self._read.pop(key, None)
        self._read[key] = None  # the last one at the end
        if len(self._read) > self.LAST:
            del self._read[next(iter(self._read))]

    def ended(self, reader: Reader, read: bool, made_room: bool = False) -> None:
        """`made_room`: files have just left the card for it. Those that wait want the same room. Their time begins anew, as that of the
        first one does when it asks again: the pages may still be on their way, and one without time would be refused and move more files."""
        with self._lock:
            if reader.over.is_set():
                return
            for key in reader.keys.values():
                if self._reading.get(key) is reader:
                    del self._reading[key]
                if read:
                    self._note_read(key)
            reader.stopped = stopping.stopped()
            reader.over.set()
            for go_on, other in reader.waiting.items():
                if made_room:
                    other.asked_at = time.monotonic()
                go_on.set()

    def asked_at(self) -> float:
        """From when on the time of this thread's question counts: since it came here, before it waited for another one, or since files made
        room for that one. Now, if it did not come here."""
        reader = getattr(self.here, "reader", None)
        return time.monotonic() if reader is None else reader.asked_at

    def refused(self) -> None:
        """The server has waited for room for the question of this thread, in vain. The others go on when files have made room for it."""
        if (reader := getattr(self.here, "reader", None)) is not None:
            reader.refused = True

    def goes_slowly(self) -> None:
        """The server has no place for the question of this thread now, or has said nothing for a while. The others go on without it."""
        if (reader := getattr(self.here, "reader", None)) is not None:
            self.ended(reader, False)

    def judge(self, reader: Reader, done: Mapping[str, Any]) -> None:
        """Was the shared part really there? A server may not keep it, or may have dropped it for want of room."""
        text, reader.text = reader.text, ""
        if not reader.shared or done.get("cached_tokens") is None or not (
            counts := self._tokens_before(text, [p for p in reader.keys if p <= reader.shared])
        ):
            return
        fresh, shared = int(done.get("prompt_tokens") or 0) - int(done["cached_tokens"]), counts[-1]
        rest = shared * (len(text) - reader.shared) / reader.shared
        if fresh < shared:
            self.helps = True
        elif rest < shared / 2:  # with a longer rest the numbers do not tell
            with self._lock:
                self._read.pop(reader.keys[reader.shared], None)
            self.helps = self.helps and not reader.waited


def ask(adapter: Any, request: Mapping[str, Any], **how: Any) -> Reader:
    """`OneReads.ask` of this adapter, if it has one. Without it a question goes as if it were alone."""
    reads = getattr(adapter, "one_reads", None)
    return reads.ask(request, **how) if isinstance(reads, OneReads) else Reader()

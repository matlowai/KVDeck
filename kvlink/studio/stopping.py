"""Stop: the person ends an answer that is running.

The thread that writes an answer is most of the time waiting: for the model server, for a yes or no, for a tool. Asking a
flag in between is not enough then. So each answer knows what it waits for, and Stop ends the waiting: the connection to the
model server is cut, which frees its room there, and an open question counts as answered with no.

A file that is just being compiled is not cut off. It gets done, and the next file does not begin.
"""
from __future__ import annotations

import contextlib
import http.client
import socket
import threading
import time
import urllib.request
import uuid
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence

from kvlink.shown_name import shown_name
from kvlink.studio import mailbox, told_of_undo
from kvlink.untagged_calls import without_made_up

HEADER = "X-KVDeck-Answer"  # the name of an answer, by which the page stops this one and no later one
WAIT_S = 3.0  # so long Stop waits for the end, then it says that something still runs
ORDER_S = 20.0  # so long the next question waits until a stopped answer is in the conversation

_here = threading.local()


class Stopped(Exception):
    """Raised where an answer would begin something new after Stop."""

    def __init__(self) -> None:
        super().__init__("Stopped.")


class Answer:
    def __init__(self, thread_id: str) -> None:
        self.id = f"ans_{uuid.uuid4().hex[:12]}"
        self.thread_id = thread_id
        self.over = threading.Event()
        self.ended = False  # not the person stopped it: KVDeck itself is ending
        self.mailbox = mailbox.Mailbox()  # what the person writes to it while it works
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._sockets: list[socket.socket] = []
        self._events: list[threading.Event] = []

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    def stop(self) -> None:
        with self._lock:
            self._stop.set()
            sockets, events = list(self._sockets), list(self._events)
        for event in events:
            event.set()
        for sock in sockets:
            with contextlib.suppress(OSError):
                socket.socket.shutdown(sock, socket.SHUT_RDWR)  # wakes the reader; an SSLSocket's own would pull its state away

    def cut(self) -> None:
        """The time that was set for it is over. The connections end as at Stop, but the answer goes on to its last words."""
        with self._lock:
            sockets = list(self._sockets)
        for sock in sockets:
            with contextlib.suppress(OSError):
                socket.socket.shutdown(sock, socket.SHUT_RDWR)

    def _connected(self, sock: socket.socket) -> None:
        with self._lock:
            self._sockets = [s for s in self._sockets if s.fileno() >= 0] + [sock]
            if self._stop.is_set():
                raise Stopped

    def wait(self, event: threading.Event, timeout: float) -> bool:
        with self._lock:
            if self._stop.is_set():
                return False
            self._events.append(event)
        try:
            return event.wait(timeout)
        finally:
            with self._lock:
                self._events.remove(event)


class Answers:
    """The answers that are running now."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._running: dict[str, Answer] = {}

    @contextlib.contextmanager
    def begin(self, thread_id: str, name: str = "") -> Iterator[Answer]:
        """Everything this thread does inside belongs to one answer. `name`: the one that the page has given it."""
        answer = Answer(thread_id)
        answer.id = name or answer.id
        with self._lock:
            before = [a for a in self._running.values() if a.thread_id == thread_id and a.stopped]
            self._running[answer.id] = answer
        for a in before:
            a.over.wait(ORDER_S)
        _here.answer = answer
        try:
            yield answer
        finally:
            _here.answer = None
            with self._lock:
                self._running.pop(answer.id, None)
            answer.over.set()

    def stop(self, answer_id: str) -> dict[str, Any]:
        """`running`: something could not be interrupted and is still being finished."""
        with self._lock:
            answer = self._running.get(answer_id)
        if answer is None:
            return {"ok": True, "running": False}
        answer.stop()
        return {"ok": True, "running": not answer.over.wait(WAIT_S)}

    def stop_all(self, seconds: float) -> None:
        """KVDeck is ending. Each answer writes down what it has, and nobody waits longer than `seconds` for all of them."""
        with self._lock:
            running = list(self._running.values())
        for answer in running:
            answer.ended = True
            answer.stop()
        end = time.monotonic() + seconds
        for answer in running:
            answer.over.wait(max(0.0, end - time.monotonic()))


# What the thread of an answer calls. Without an answer that can be stopped, each does the usual thing.

def current() -> Optional[Answer]:
    return getattr(_here, "answer", None)


@contextlib.contextmanager
def belongs_to(answer: Answer) -> Iterator[None]:
    """What this thread asks inside belongs to `answer` and ends with it; afterwards to the one from before again."""
    before = current()
    _here.answer = answer
    try:
        yield
    finally:
        _here.answer = before


@contextlib.contextmanager
def becomes(turn_id: str) -> Iterator[None]:
    """What is answered in this thread inside gets this id in the conversation. So whoever finds the question's note later knows whether it is there."""
    _here.turn = turn_id
    try:
        yield
    finally:
        _here.turn = None


def turn_id(kernel: Any, thread_id: Optional[str]) -> str:
    """The id for an answer that gets its place in this conversation now."""
    given = getattr(_here, "turn", None)
    taken = given is None or any(t.get("id") == given for t in list((kernel.threads.get(str(thread_id)) or {}).get("turns") or ()))
    return f"turn_{uuid.uuid4().hex[:8]}" if taken else str(given)


def stopped() -> bool:
    answer = current()
    return answer is not None and answer.stopped


def check() -> None:
    if stopped():
        raise Stopped


def wait(event: threading.Event, timeout: float) -> bool:
    answer = current()
    return event.wait(timeout=timeout) if answer is None else answer.wait(event, timeout)


def sleep(seconds: float) -> None:
    if current() is None:
        time.sleep(seconds)
    else:
        wait(threading.Event(), seconds)


def urlopen(req: urllib.request.Request, timeout: float, *handlers: Any) -> Any:
    """`urllib.request.urlopen`, whose connection Stop can cut."""
    answer = current()
    if answer is None:
        return urllib.request.build_opener(*handlers).open(req, timeout=timeout) if handlers else urllib.request.urlopen(req, timeout=timeout)
    check()

    def noted(kind: Callable[..., http.client.HTTPConnection]) -> Callable[..., http.client.HTTPConnection]:
        class Connection(kind):  # type: ignore[misc,valid-type]
            def connect(self) -> None:
                super().connect()
                answer._connected(self.sock)

        return Connection

    class Http(urllib.request.HTTPHandler):
        def do_open(self, http_class: Any, req: Any, **kw: Any) -> Any:
            return super().do_open(noted(http_class), req, **kw)

    class Https(urllib.request.HTTPSHandler):
        def do_open(self, http_class: Any, req: Any, **kw: Any) -> Any:
            return super().do_open(noted(http_class), req, **kw)

    return urllib.request.build_opener(*handlers, Http, Https).open(req, timeout=timeout)


def leave_behind(call: Callable[[], Any]) -> Any:
    """`call()`, but Stop does not wait for it: a program outside of KVDeck may take minutes and has no way to be told."""
    if current() is None:
        return call()
    ready, out = threading.Event(), {}

    def run() -> None:
        try:
            out["result"] = call()
        except BaseException as exc:
            out["error"] = exc
        ready.set()

    threading.Thread(target=run, name="outside-tool", daemon=True).start()
    while not ready.is_set():
        wait(ready, 3600.0)
        check()
    if "error" in out:
        raise out["error"]
    return out["result"]


# The mark of a stopped answer: `stopped` in its receipt.

def mark(files: Sequence[str], not_read: Optional[Sequence[str]] = None) -> dict[str, Any]:
    """`not_read`: messages of the person that were waiting for the model's next step."""
    answer = current()
    return {"files": sorted(set(files)), **({"ended": True} if answer is not None and answer.ended else {}), **({"not_read": list(not_read)} if not_read else {})}


def as_told(turns: Sequence[Mapping[str, Any]], may_name: Callable[[str], bool] = lambda _: True) -> list[Mapping[str, Any]]:
    """The turns of a conversation as a model reads them: with what the person wrote meanwhile, and a stopped answer says at its end that the person stopped it.

    It stays an ordinary answer in words, never empty, so every service takes it. Tool results that the model had made up are left out.
    `may_name`: whether these lines may name a file (`old_answers.may_name`); the others are only counted.
    """
    return [_with_undo(_told(t, may_name) if (t.get("receipt") or {}).get("stopped") else t, may_name) for t in map(mailbox.as_told, map(_without_made_up, turns))]


def _named(files: Sequence[str], may_name: Callable[[str], bool]) -> str:
    names = [shown_name(f) for f in files if may_name(f)]
    more = len(files) - len(names)
    return ", ".join(names) + (f"{' and ' if names else ''}{more} {'more ' * bool(names)}file{'s' * (more > 1)}" if more else "")


def _with_undo(turn: Mapping[str, Any], may_name: Callable[[str], bool]) -> Mapping[str, Any]:
    """An answer whose changes the person, or the agent for them, has taken back since: else the model tells of them as if they were there."""
    from kvlink.studio.old_answers import WITHHELD

    whole, part = ((turn.get("receipt") or {}).get(key) for key in (told_of_undo.WHOLE, told_of_undo.PART))
    if not (whole or part) or turn.get("assistant") == WITHHELD:
        return turn
    own = {*((turn.get("receipt") or {}).get(told_of_undo.BY_AGENT) or ())}
    notes = []
    for who, its in (("The person has", lambda f: f not in own), ("You have", lambda f: f in own)):
        if files := [f for f in whole or () if its(f)]:
            notes.append(f"[{who} taken back what this answer changed in: {_named(files, may_name)}. These files are as they were before it.]")
        if files := [f for f in part or () if its(f)]:
            notes.append(f"[{who} taken back a part of what this answer changed in: {_named(files, may_name)}. Read these files before you say what stands there.]")
    note = " ".join(notes)
    return {**turn, "assistant": f"{str(turn.get('assistant') or '').rstrip()}\n\n{note}".lstrip()}


def _without_made_up(turn: Mapping[str, Any]) -> Mapping[str, Any]:
    said = str(turn.get("assistant") or "")
    left = without_made_up(said)
    return turn if left == said else {**turn, "assistant": left}


def _told(turn: Mapping[str, Any], may_name: Callable[[str], bool]) -> dict[str, Any]:
    from kvlink.studio.old_answers import WITHHELD

    text, mark = str(turn.get("assistant") or "").rstrip(), turn["receipt"]["stopped"]
    note = "[The person stopped this answer here.]" if text else "[The person stopped this answer before its first word.]"
    if mark.get("ended") or mark.get("error"):
        note = "[This answer broke off here. The person did not stop it.]" if text else "[No answer came to this.]"
    # `done` in the mark is for the person: the words of a command can be words of a file that was hidden since.
    if text != WITHHELD and mark.get("ended") and (done := _done_until_then(mark, may_name)):
        note = f"{note[:-1]} {done}]"
    elif mark.get("files"):
        note = f"{note[:-1]} What it had changed in files stays.]"
    return {**turn, "assistant": f"{text}\n\n{note}".lstrip()}


def _done_until_then(mark: Mapping[str, Any], may_name: Callable[[str], bool]) -> str:
    """For the model: what an answer had done when KVDeck was ended in the middle of it, without the words of its commands."""
    files, n = list(mark.get("files") or ()), int(mark.get("commands") or 0)
    parts = [f"changed {_named(files, may_name)}"] * bool(files) + [f"run {n} command{'s' * (n > 1)}"] * bool(n)
    said = [f"Until then it had {' and '.join(parts)}. What it had changed in files stays."] if parts else []
    if mark.get("under_way"):
        said.append("One more command was asked for then. Whether it ran, and what it may have changed, is not known.")
    return " ".join(said)

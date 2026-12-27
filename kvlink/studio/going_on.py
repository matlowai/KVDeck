"""An answer goes on when the page that asked has gone: it was loaded again, its tab was closed, or the phone went to sleep.

The question is on the disk from the moment it is sent. Every page of this KVDeck can read a running answer, from its beginning, and
stop it. If the answer never becomes a turn of the conversation (no model server, KVDeck itself ended), its question is kept as one
that was not answered, with what had been written.

Not for incognito: nothing of that is kept, so without its page the answer ends.
"""
from __future__ import annotations

import contextlib
import json
import os
import queue
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Optional

from kvlink.studio import stopping

NOTE_S = 5.0  # so often what has been written goes to the disk while an answer runs. By the clock: words come many times a second
PAGE_S = 20.0  # so long one write waits for a page that takes nothing, such as one on a sleeping phone. Then the answer goes on without it


class Line:
    """One running answer: what it has said so far, and who reads it."""

    def __init__(self, answer: stopping.Answer, question: str, kind: str, note: Optional[Path], settle: Callable[["Line"], None], behind: Callable[[], list[str]]) -> None:
        self.id, self.thread_id, self.question, self.kind, self.since = answer.id, answer.thread_id, question, kind, round(time.time(), 3)
        self.kept = False  # its turn stands in the conversation
        self.before: set[Any] = set()  # the turns that were there when it began
        self.error = ""
        self.settle = settle
        self.behind = behind  # the files that its words may rest on: one of them can be hidden from models later
        self._note, self._noted = note, 0.0
        self._lock = threading.Lock()
        self._past: list[tuple[str, dict[str, Any], list[str]]] = []  # words that follow each other are one entry
        self._readers: list[queue.SimpleQueue[Optional[tuple[str, dict[str, Any]]]]] = []
        self._over = False
        self.write()

    def public(self) -> dict[str, Any]:
        return {"id": self.id, "thread_id": self.thread_id, "question": self.question, "kind": self.kind, "since": self.since}

    def say(self, name: str, payload: Mapping[str, Any]) -> None:
        self.thread_id = str(payload.get("thread_id") or self.thread_id)  # the coding agent may open a conversation of its own
        if name == "error":
            self.error = str(payload.get("error") or "")
        if name == "done":  # whoever reads this finds the question in the conversation
            self.kept = self.kept or payload.get("persisted") is False  # it was decided to keep nothing: a service took its answer back
            self.settle(self)
        rest = {k: v for k, v in payload.items() if k != "delta"}
        with self._lock:
            if isinstance(payload.get("delta"), str) and self._past and self._past[-1][2] and self._past[-1][:2] == (name, rest):
                self._past[-1][2].append(payload["delta"])
            else:
                self._past.append((name, rest, [payload["delta"]] if isinstance(payload.get("delta"), str) else []))
            for reader in self._readers:
                reader.put((name, dict(payload)))
        if time.monotonic() - self._noted > NOTE_S:
            self.write()

    def follow(self) -> Iterator[tuple[str, dict[str, Any]]]:
        """From the beginning to the end, for a page that came later."""
        mine: queue.SimpleQueue[Optional[tuple[str, dict[str, Any]]]] = queue.SimpleQueue()
        with self._lock:
            past = [(name, {**rest, **({"delta": "".join(words)} if words else {})}) for name, rest, words in self._past]
            if self._over:
                mine.put(None)
            else:
                self._readers.append(mine)
        try:
            yield from past
            while (said := mine.get()) is not None:
                yield said
        finally:
            with self._lock:
                self._readers = [r for r in self._readers if r is not mine]

    def text(self) -> str:
        with self._lock:
            return "".join(w for name, _, words in self._past if name in ("content", "token") for w in words)

    def write(self) -> None:
        self._noted = time.monotonic()
        if self._note is None:
            return
        with contextlib.suppress(OSError):  # a full disk must not end the answer
            self._note.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            new = self._note.with_suffix(".new")
            with open(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as f:
                json.dump({**self.public(), "text": self.text(), "behind": self.behind(), "by": _this_program()}, f, ensure_ascii=False)
            os.replace(new, self._note)

    def end(self) -> None:
        with self._lock:
            self._over = True
            readers, self._readers = self._readers, []
        for reader in readers:
            reader.put(None)
        if self._note is not None:
            with contextlib.suppress(OSError):
                self._note.unlink()


class Lines:
    """The running answers of this KVDeck that go on without a page."""

    def __init__(self, kernel: Any) -> None:
        self.kernel = kernel
        self._lock = threading.Lock()
        self._running: dict[str, Line] = {}
        self._folder: Optional[Path] = None
        if kernel.auto_persist:
            self._folder = Path(kernel.state_dir) / Path(kernel.time_machine_path).stem.replace("timemachine", "running")
            self._take_in()

    @contextlib.contextmanager
    def begin(self, answer: stopping.Answer, question: str, kind: str) -> Iterator[Line]:
        self._without_the_failed_one(answer.thread_id, question)
        line = Line(answer, question, kind, self._folder / f"{answer.id}.json" if self._folder else None, self._settle, lambda: self._behind(answer.thread_id))
        with self.kernel._lock:
            line.before = {t.get("id") for thr in self.kernel.threads.values() for t in thr.get("turns") or []}
        with self._lock:
            self._running[line.id] = line
        self._tell("answer_began", line)
        try:
            yield line
        finally:
            try:
                self._settle(line)
            finally:
                with self._lock:
                    self._running.pop(line.id, None)
                line.end()
                self._tell("answer_ended", line)

    def running(self) -> list[dict[str, Any]]:
        with self._lock:
            return [line.public() for line in self._running.values()]

    def follow(self, answer_id: str) -> Optional[Line]:
        with self._lock:
            return self._running.get(answer_id)

    def _behind(self, thread_id: str) -> list[str]:
        """Every loaded file, and what the answer has read besides: rather one too many than one that is missing."""
        from kvlink.studio.kernel import _files_of

        with self.kernel._lock:
            return sorted({f for b in self.kernel.active_bricks for f in _files_of(b)} | set(self.kernel._rests_on_now.get(thread_id) or ()))

    def _settle(self, line: Line) -> None:
        """If the answer has not become a turn, its question becomes one."""
        if line.kept:
            return
        kernel = self.kernel
        with kernel._lock:
            line.kept = any(t.get("id") not in line.before for t in (kernel.threads.get(line.thread_id) or {}).get("turns") or [])
        if not line.kept:
            line.kept = True
            self._keep({**line.public(), "behind": line.behind()}, line.text(), {"error": line.error or "KVDeck does not know why."})

    def _keep(self, line: Mapping[str, Any], text: str, why: Mapping[str, Any]) -> None:
        kernel, tid = self.kernel, str(line["thread_id"])
        with kernel._lock:
            thread = kernel.threads.get(tid)
            if thread is None and kernel._is_gone(tid):  # deleted meanwhile
                return
            if thread is None:  # it broke off before the conversation was made
                tid = kernel.create_thread(title=str(line["question"])[:60], select=not kernel.threads)["id"]
                thread = kernel.threads[tid]
            now = round(time.time(), 3)
            turns = thread.setdefault("turns", [])
            turns.append({
                "id": f"turn_{uuid.uuid4().hex[:8]}", "user": str(line["question"]), "assistant": text, "kind": str(line["kind"]), "turn_index": len(turns),
                "paged_out": False, "has_thinking": False, "persisted": True, "ts": now, "receipt": {"stopped": {"files": [], **why}, "behind": list(line.get("behind") or ())},
            })
            thread["updated_at"] = now
        kernel._persist_thread_context(tid)

    def _without_the_failed_one(self, thread_id: str, question: str) -> None:
        """The same question again, after no answer had come at all: it stands there once."""
        with self.kernel._lock:
            turns = (self.kernel.threads.get(thread_id) or {}).get("turns") or []
            last = turns[-1] if turns else {}
            if (last.get("receipt") or {}).get("stopped", {}).get("error") and not last.get("assistant") and last.get("user") == question:
                turns.pop()

    def _tell(self, reason: str, line: Line) -> None:
        self.kernel.emit("state_sync", {"reason": reason, "thread_id": line.thread_id, "answer_id": line.id})

    def _take_in(self) -> None:
        """What was running when KVDeck was ended without a word, as by a power cut. Not what another KVDeck on this project is answering now."""
        for note in sorted(self._folder.glob("*.json")) if self._folder and self._folder.is_dir() else ():
            try:
                line = json.loads(note.read_text(encoding="utf-8"))
                if not _still_runs(line.get("by") or {}):
                    self._keep(line, str(line.get("text") or ""), {"ended": True})
                    note.unlink()
            except (OSError, ValueError, KeyError, AttributeError):
                continue


def _started(pid: int) -> str:
    """When this program began, so that a later one with the same number is not taken for it. Empty where the system does not say it so."""
    with contextlib.suppress(OSError, IndexError):
        return Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace").rpartition(")")[2].split()[19]
    return ""


def _this_program() -> dict[str, Any]:
    return {"pid": os.getpid(), "started": _started(os.getpid())}


def _still_runs(by: Mapping[str, Any]) -> bool:
    pid = by.get("pid")
    if not isinstance(pid, int) or pid <= 0 or pid == os.getpid():
        return False
    if by.get("started"):
        return _started(pid) == by["started"]
    if os.name == "nt":  # there the call below would end the program
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        pass
    return True

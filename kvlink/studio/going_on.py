"""An answer goes on when the page that asked has gone: it was loaded again, its tab was closed, or the phone went to sleep.

The question is on the disk from the moment it is sent. Every page of this KVDeck can read a running answer, from its beginning, and
stop it. If the answer never becomes a turn of the conversation (no model server, KVDeck itself ended), its question is kept as one
that was not answered, with what had been written and done. `kvdeck chat` with Studio's agent keeps its questions in the same way.

The note on the disk goes only when the answer stands in the store. Until then every KVDeck on this project tries it again with each look
(`Lines.look`), once this one has ended or could not store it. The answer has its id from the question's, so it stands there once, whoever comes first.

Not for incognito: nothing of that is kept, so without its page the answer ends.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import queue
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional, Sequence

from kvlink.shown_name import plain_text, shown_name
from kvlink.studio import stopping
from kvlink.studio.told_of_undo import TOOK

NOTE_S = 5.0  # so often what has been written goes to the disk while an answer runs. By the clock: words come many times a second
_running_here: set[str] = set()  # the answers that run in this program, by their ids
PAGE_S = 20.0  # so long one write waits for a page that takes nothing, such as one on a sleeping phone. Then the answer goes on without it


class Line:
    """One running answer: what it has said so far, and who reads it."""

    def __init__(self, answer: stopping.Answer, question: str, kind: str, note: Optional[Path], settle: Callable[["Line"], None], behind: Callable[[], list[str]],
                 done: Callable[[str], dict[str, Any]] = lambda _: {}, stored: Callable[[str], bool] = lambda _: False) -> None:
        self.id, self.thread_id, self.question, self.kind, self.since = answer.id, answer.thread_id, question, kind, round(time.time(), 3)
        self.turn_id = turn_id(answer.id)  # of its answer in the conversation
        self.kept = False  # its turn stands in the store, or it was decided to keep nothing
        self.whole: Optional[Mapping[str, Any]] = None  # its turn, which could not be stored
        self._stored, self._was_stored = stored, False
        self.error = ""
        self.settle = settle
        self.behind = behind  # the files that its words may rest on: one of them can be hidden from models later
        self.done = done  # what its tools have done so far
        self._at: dict[str, Any] = {}  # the tool that runs now
        self._note, self._noted = note, 0.0
        self._lock = threading.Lock()
        self._past: list[tuple[str, dict[str, Any], list[str]]] = []  # words that follow each other are one entry
        self._readers: list[queue.SimpleQueue[Optional[tuple[str, dict[str, Any]]]]] = []
        self._over = False
        self.write()

    def stored(self) -> bool:
        """Whether its conversation stands in the store, or did: then one that is not there any more was deleted."""
        self._was_stored = self._was_stored or self._stored(self.thread_id)
        return self._was_stored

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
        if name == "tool_call":
            self._at = {"tool": payload.get("tool"), "command": (payload.get("arguments") or {}).get("command")}
        elif name in ("tool_result", "done", "error"):
            self._at = {}
        if name == "tool_result" or self._at.get("command") and name == "tool_call" or time.monotonic() - self._noted > NOTE_S:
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
        out = ""
        with self._lock:
            for name, _, words in self._past:
                if name in ("content", "token"):
                    out += "".join(words)
                elif name == "tool_call" and out.strip():  # what is said after a tool is a paragraph of its own
                    out = f"{out.rstrip()}\n\n"
        return out.rstrip("\n")

    def write(self) -> None:
        self._noted = time.monotonic()
        if self._note is None:
            return
        with contextlib.suppress(OSError):  # a full disk must not end the answer
            self._note.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            new = self._note.with_suffix(".new")
            more = {"turn": self.whole} if self.whole is not None else {}
            with open(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as f:
                json.dump({**self.public(), "text": self.text(), "behind": self.behind(), "done": self.done(self.thread_id), "at": self._at, "error": self.error,
                           "stored": self.stored(), "by": _this_program(), **more}, f, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())  # the computer can go off too
            os.replace(new, self._note)

    def end(self) -> None:
        with self._lock:
            self._over = True
            readers, self._readers = self._readers, []
        for reader in readers:
            reader.put(None)
        if self._note is not None and self.kept:
            with contextlib.suppress(OSError):
                self._note.unlink()


class Lines:
    """The running answers of this KVDeck that go on without a page."""

    def __init__(self, kernel: Any) -> None:
        self.kernel = kernel
        self._lock = threading.Lock()
        self._running: dict[str, Line] = {}
        self._folder: Optional[Path] = None
        self._others: dict[str, tuple[int, dict[str, Any]]] = {}  # note -> when it was written, and by whom: read once for each writing
        self._looks = threading.Lock()
        if kernel.auto_persist:
            self._folder = Path(kernel.state_dir) / Path(kernel.time_machine_path).stem.replace("timemachine", "running")
            self._take_in()

    def look(self) -> None:
        """What other KVDecks on this project have done since: in the conversations, and answers that broke off with them."""
        from kvlink.studio import talks  # here, because that module needs this one

        with contextlib.suppress(sqlite3.Error):  # then this one goes on with what it has, and looks again the next time
            talks.take_in(self.kernel)
        self._take_in()

    @contextlib.contextmanager
    def begin(self, answer: stopping.Answer, question: str, kind: str) -> Iterator[Line]:
        from kvlink.studio import talks

        self.look()  # an answer that another KVDeck has added to this conversation belongs before this one
        with contextlib.suppress(sqlite3.Error):
            talks.take_in_notes(self.kernel, answer.thread_id)
        self._without_the_failed_one(answer.thread_id, question)
        store, line = self.kernel.time_machine, None
        _running_here.add(answer.id)
        try:
            line = Line(answer, question, kind, self._folder / f"{answer.id}.json" if self._folder else None, self._settle, lambda: self._behind(answer.thread_id), self._done,
                        lambda tid: self._folder is not None and store.knows(tid))
            if self._folder is not None:
                with contextlib.suppress(sqlite3.Error):  # a full disk must not refuse a question
                    store.to_the_disk()  # its conversation can have been made just now
            with self._lock:
                self._running[line.id] = line
            self._tell("answer_began", line)
            with stopping.becomes(line.turn_id):
                yield line
        finally:
            try:
                if line is not None:
                    self._settle(line)
            finally:
                _running_here.discard(answer.id)
                with self._lock:
                    self._running.pop(answer.id, None)
                if line is not None:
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

    def _done(self, thread_id: str) -> dict[str, Any]:
        """What the coding agent has done in this conversation since the question. Without the outputs: the note is written anew after each tool."""
        runner = self.kernel._active_coding_runners.get(thread_id)
        if runner is None:
            return {}
        events = [{k: v for k, v in e.items() if k != "raw_text"} for e in list(runner.so_far.get("tool_events") or ())]
        run = runner.toolbox.run
        return {"run": getattr(run, "id", ""), "tool_events": events, **({TOOK: run.took_back} if getattr(run, "took_back", "") else {})}

    def elsewhere(self) -> set[str]:
        """The conversations in which another KVDeck on this project is answering now."""
        return {str(said["thread_id"]) for _, said in self._notes() if said.get("thread_id") and _still_runs(said)}

    def _notes(self) -> Iterator[tuple[Path, dict[str, Any]]]:
        """What is known of each answer that has a note, without its words."""
        there: dict[str, tuple[int, dict[str, Any]]] = {}
        for note in sorted(self._folder.glob("*.json")) if self._folder else ():
            with contextlib.suppress(OSError, ValueError):  # it has just ended
                at = note.stat().st_mtime_ns
                if (known := self._others.get(note.name)) is None or known[0] != at:
                    if not isinstance(said := json.loads(note.read_text(encoding="utf-8")), dict):
                        continue
                    known = at, {key: said.get(key) for key in ("id", "thread_id", "by")}
                there[note.name] = known
                yield note, known[1]
        self._others = there

    def _settle(self, line: Line) -> None:
        """If the answer has not become a turn, its question becomes one. If it could not be stored, its note stays, with all of it."""
        if line.kept:
            return
        kernel, turn = self.kernel, None
        try:
            with kernel._lock:
                there = next((t for t in (kernel.threads.get(line.thread_id) or {}).get("turns") or () if t.get("id") == line.turn_id), None)
                # The older way to a cloud service keeps its answers in memory only.
                if there is not None and (self._folder is None or str(there.get("context_mode") or "").startswith("cloud:") or kernel.time_machine.has_answer(line.turn_id)):
                    line.kept = True
                    return
                turn = json.loads(json.dumps(there, default=str)) if there is not None else None
            if turn is None:
                turn = self._turn({**line.public(), "behind": line.behind()}, line.text(), {"error": line.error or "KVDeck does not know why."})
                self._put(line.thread_id, turn, line.question, was_stored=line.stored())
            else:
                self._store(line.thread_id, turn)
            line.kept = True
        except (sqlite3.Error, OSError):  # another program holds the store, or the disk is full
            line.whole = turn
            line.write()

    def _store(self, tid: str, turn: Mapping[str, Any]) -> bool:
        """False: it stands there already, or its conversation was deleted. One that an agent has put aside gets it. Raises if it could not be written."""
        store = self.kernel.time_machine
        if not store.knows(tid):
            self.kernel._persist_thread_context(tid)  # if it is in memory: it could not be stored either
        if store.has_answer(str(turn["id"])):
            return False
        return bool(store.record_turn_frame(thread_id=tid, turn_record=turn, turn_index=0, kind=str(turn["kind"]), world_inputs={},
                                            tool_events=(turn.get("receipt") or {}).get("tool_events") or (), once=True)["stored"])

    def _turn(self, line: Mapping[str, Any], text: str, why: Mapping[str, Any]) -> dict[str, Any]:
        """The question of an answer that never came to its end, as a turn of its conversation."""
        now = round(float(line.get("since") or 0) if why.get("ended") else 0, 3) or round(time.time(), 3)
        did, at = line.get("done") or {}, line.get("at") or {}
        events = list(did.get("tool_events") or ())
        files, mark = _changed(events), dict(why)
        if why.get("ended") and (said := until_then_words(events, at)):
            mark.update(done=said, **({"commands": n} if (n := len(_commands(events))) else {}), **({"under_way": True} if at.get("command") else {}))
        receipt = {"stopped": {"files": files, **mark}, "behind": sorted({*(line.get("behind") or ()), *files}),  # it has written those: its words may repeat them
                   **({"coding_agent": True, "tool_events": events} if events else {}), **({"run": did["run"]} if did.get("run") else {}), **({TOOK: did[TOOK]} if did.get(TOOK) else {})}
        return {
            "id": turn_id(str(line.get("id") or "")), "user": str(line["question"]), "assistant": text, "kind": str(line["kind"]),
            "paged_out": False, "has_thinking": False, "persisted": True, "ts": now, "receipt": receipt,
        }

    def _put(self, tid: str, turn: dict[str, Any], question: str, was_stored: bool = False) -> None:
        """Into its conversation, in memory and in the store. Raises if it could not be stored; then it is only in memory."""
        kernel, ended = self.kernel, "ended" in turn["receipt"].get("stopped", ())
        with kernel._lock:
            thread = kernel.threads.get(tid)
            deleted = thread is None and (was_stored or kernel._is_gone(tid))
            if thread is None and not deleted:  # it broke off before the conversation was made. Two KVDecks that find it make the same one
                tid = f"thr_{hashlib.sha256(str(turn['id']).encode()).hexdigest()[:8]}"
                if (thread := kernel.threads.get(tid)) is None:
                    kernel.create_thread(title=question[:60], select=not kernel.threads, thread_id=tid)
                    thread = kernel.threads[tid]
            new = thread is not None and all(t.get("id") != turn["id"] for t in thread.get("turns") or ())
            if thread is not None and new:
                thread["turns"] = [*(thread.get("turns") or ()), {**turn, "turn_index": len(thread.get("turns") or ())}]
                thread["updated_at"] = max(float(thread.get("updated_at") or 0), float(turn["ts"]))
        if new and not ended:  # else the files of the conversation are not loaded yet, and it would lose them
            kernel._persist_thread_context(tid)
        self._store(tid, turn)

    def _without_the_failed_one(self, thread_id: str, question: str) -> None:
        """The same question again, after no answer had come at all: it stands there once."""
        with self.kernel._lock:
            thread = self.kernel.threads.get(thread_id) or {}
            turns = thread.get("turns") or []
            last = turns[-1] if turns else {}
            if (last.get("receipt") or {}).get("stopped", {}).get("error") and not last.get("assistant") and last.get("user") == question:
                thread["turns"] = turns[:-1]
                self.kernel.time_machine.delete_frames(thread_id, [str(last["id"])])

    def _tell(self, reason: str, line: Line) -> None:
        self.kernel.emit("state_sync", {"reason": reason, "thread_id": line.thread_id, "answer_id": line.id})

    def _take_in(self) -> None:
        """What was running when KVDeck was ended without a word, as by a power cut, and what could not be stored. Not what is being answered now."""
        with self._looks:
            for note, said in self._notes():
                if _still_runs(said):
                    continue
                with contextlib.suppress(OSError, ValueError, KeyError, AttributeError, TypeError, sqlite3.Error):
                    line = json.loads(note.read_text(encoding="utf-8"))
                    turn = line.get("turn") or self._turn(line, str(line.get("text") or ""), {"ended": True})
                    self._put(str(line["thread_id"]), turn, str(line["question"]), was_stored=bool(line.get("stored")))
                    note.unlink()


def turn_id(answer_id: str) -> str:
    """The id of an answer in its conversation, from the id under which it was asked."""
    return f"turn_{answer_id.removeprefix('ans_') or uuid.uuid4().hex[:8]}"


def _changed(events: Iterable[Mapping[str, Any]]) -> list[str]:
    return sorted({str(p) for e in events for p in e.get("mutated_paths") or ()})


def _commands(events: Iterable[Mapping[str, Any]]) -> list[str]:
    return [str((e.get("arguments") or {}).get("command") or "") for e in events if e.get("tool") == "run_command" and not e.get("denied")]


def until_then_words(events: Sequence[Mapping[str, Any]], at: Mapping[str, Any]) -> str:
    """For the person: what an answer had done when KVDeck was ended in the middle of it. Empty: nothing that lasts. No model gets this, see `stopping.as_told`."""
    commands = _commands(events)
    parts = [f"changed {', '.join(map(shown_name, files))}"] if (files := _changed(events)) else []
    if commands:
        parts.append(f"run {len(commands)} command{'s' * (len(commands) > 1)}{', the last' * (len(commands) > 1)}: `{_first_line(commands[-1])}`")
    said = [f"Until then it had {' and '.join(parts)}."] if parts else []
    if at.get("command"):
        said.append(f"Next came `{_first_line(str(at['command']))}`. Whether it ran, and what it may have changed, is not known, and Undo cannot take that back.")  # it can have waited for a yes
    return " ".join(said)


def _first_line(command: str) -> str:
    first, more, _ = plain_text(command).strip().partition("\n")
    return first + " ..." * bool(more)


def _started(pid: int) -> str:
    """When this program began, so that a later one with the same number is not taken for it. Empty where the system does not say it so."""
    with contextlib.suppress(OSError, IndexError):
        return Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace").rpartition(")")[2].split()[19]
    return ""


def _this_program() -> dict[str, Any]:
    return {"pid": os.getpid(), "started": _started(os.getpid())}


def _still_runs(note: Mapping[str, Any]) -> bool:
    """Whether the program that has written this note still answers."""
    by = note.get("by") or {}
    pid = by.get("pid")
    if not isinstance(pid, int) or pid <= 0:
        return False
    if pid == os.getpid():
        return note.get("id") in _running_here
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

"""The conversations of a project as one list, whoever held them: the page, the window of `kvdeck chat`, a single question.

They share one store, but each KVDeck has read it at its start. What another one has written since is taken in here (`take_in`): when the list
is shown, before each question, and when the page reads its state. And each KVDeck says which conversation is open in it (`Open`), so that the list can say it.
"""
from __future__ import annotations

import contextlib
import json
import os
import secrets
from pathlib import Path
from typing import Any, Mapping, NamedTuple, Optional

from kvlink.studio.going_on import _still_runs, _this_program

PAGE, WINDOW = "page", "window"
DELETED = "This conversation was deleted on the page."
NO_NAME = frozenset({"", "New Chat", "Main Workbench", "Untitled Chat", "Session", "KV-OS Coding Session", "Legacy Coding Session", "KV-OS Agentic Session", "Legacy Turn-Based Session"})  # names that say nothing


class Talk(NamedTuple):
    id: str
    name: str  # the first question, or the name that the person has given it
    last: str  # the last question
    questions: int
    at: float  # of the last one


def take_in(kernel: Any) -> None:
    """What another KVDeck on this project has written since: conversations and answers that are new, those that it has taken out, and what it has changed
    in others. What stands in the store counts. What only this one has, because it could not be stored, stays (`StudioTimeMachineDB.news`)."""
    if not kernel.auto_persist:
        return
    store = kernel.time_machine
    with kernel._lock:  # nobody sees half of it, and no question begins in between
        if (news := store.news(open_here=kernel.active_thread_id)) is None:
            return
        for tid in news.gone:
            _drop(kernel, tid)
        for tid, thr in news.new.items():
            if (mine := kernel.threads.get(tid)) is not None:  # begun in both at once, as the first one of a project
                known = {t["id"] for t in thr["turns"]}
                thr["turns"] += [t for t in mine.get("turns") or () if t.get("id") not in known]
            kernel.threads[tid] = thr
        for tid, fields in news.fields.items():
            if tid in kernel.threads:
                kernel.threads[tid].update(fields)
        for tid in news.without.keys() | news.more.keys():
            if (mine := kernel.threads.get(tid)) is not None:  # else it is just being deleted here
                gone, place = {*(news.without.get(tid) or ()), *(t["id"] for t in news.more.get(tid) or ())}, news.order.get(tid) or {}  # a new one can be here already
                turns = [t for t in mine.get("turns") or () if t.get("id") not in gone]
                for new in news.more.get(tid) or ():
                    at = len(turns)
                    while at and place.get(turns[at - 1].get("id"), (-1, 0.0)) > place[new["id"]]:
                        at -= 1
                    turns.insert(at, new)
                    mine["updated_at"] = max(float(mine.get("updated_at") or 0), new["ts"])
                mine["turns"] = turns
        for thr in kernel.threads.values() if news.changed else ():
            for turn in thr.get("turns") or ():
                if (now := news.changed.get(turn.get("id"))) is not None:
                    turn.update(assistant=now["assistant"], receipt=now["receipt"])
                    kernel.__dict__.get("_files_behind_turns", {}).pop(turn["id"], None)
        chosen = store.answers_with()
        for tid, thr in kernel.threads.items():
            if chosen.get(tid) != thr.get("answer_with"):
                thr.pop("answer_with", None)
                thr.update({"answer_with": chosen[tid]} if tid in chosen else {})


def take_in_notes(kernel: Any, tid: str) -> None:
    """Before a question in the open conversation: what the model has noted in another KVDeck since, and what went with answers that were taken out there."""
    with kernel._lock:
        if not kernel.auto_persist or tid != kernel.active_thread_id or tid in kernel._active_coding_runners:
            return
        if (theirs := kernel.time_machine.notes_elsewhere(tid, kernel.working_memory.snapshot())) is not None:
            kernel.working_memory.restore_snapshot(theirs)
            kernel._sync_w0_brick(drop_empty=True)


def _drop(kernel: Any, tid: str) -> None:
    """Another KVDeck has deleted this conversation."""
    if kernel.threads.pop(tid, None) is None:
        return  # this one has done it itself
    kernel._left_out_of.pop(tid, None)
    if kernel.active_thread_id == tid:
        if not kernel.threads:
            kernel.create_thread(title="Main Workbench", select=True, project_id=kernel.active_lens_id)
        else:
            kernel.active_thread_id = next(iter(kernel.threads))


def why_gone(kernel: Any, tid: str) -> str:
    """For the person who has this conversation open: that it is not there any more. Empty: it is."""
    if tid in kernel.threads:
        return ""
    if kernel.time_machine.get_meta(f"put_aside:{tid}"):
        return "An agent has deleted this conversation. The page has it under “Conversations that agents have deleted”, and can bring it back."
    return DELETED


def _when(turn: Mapping[str, Any]) -> float:
    return float(turn.get("timestamp") or turn.get("ts") or 0)


def _one_line(text: Any) -> str:
    return " ".join(str(text or "").split())


def all_of(kernel: Any) -> list[Talk]:
    """Those with a question in them, the newest first."""
    take_in(kernel)
    out = []
    with kernel._lock:
        for tid, thr in kernel.threads.items():
            if turns := thr.get("turns") or []:
                title, first = _one_line(thr.get("title")), _one_line(turns[0].get("user"))
                own = title not in NO_NAME and not first.startswith(title.rstrip("."))
                out.append(Talk(tid, title if own else first, _one_line(turns[-1].get("user")), len(turns), _when(turns[-1])))
    return sorted(out, key=lambda t: -t.at)


class Open:
    """Which conversation is open in this KVDeck, for the others on this project: a small file for each, as long as it runs."""

    def __init__(self, kernel: Any, who: str) -> None:
        self.kernel, self.who, self._folder, self._file = kernel, who, None, None
        if kernel.auto_persist:
            self._folder = Path(kernel.state_dir) / Path(kernel.time_machine_path).stem.replace("timemachine", "open")
            self._file = self._folder / f"{os.getpid()}_{secrets.token_hex(4)}.json"
            self.now("")

    def now(self, tid: str) -> None:
        if self._file is None:
            return
        with contextlib.suppress(OSError):  # only a line in a list depends on it
            self._file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            half = self._file.with_suffix(".new")
            half.write_text(json.dumps({"who": self.who, "thread": tid, "by": _this_program()}), encoding="utf-8")
            os.replace(half, self._file)

    def others(self) -> dict[str, str]:
        """Conversation -> where it is open: "page" or "window"."""
        out: dict[str, str] = {}
        for file in self._folder.glob("*.json") if self._folder else ():
            with contextlib.suppress(OSError, ValueError, AttributeError):
                if file == self._file:
                    continue
                said = json.loads(file.read_text(encoding="utf-8"))
                if not _still_runs({"by": said.get("by")}):
                    file.unlink()
                    continue
                tid: Optional[str] = said.get("thread") or (self.kernel.time_machine.get_meta("active_thread_id") if said.get("who") == PAGE else None)
                if tid:
                    out[tid] = str(said.get("who"))
        return out

    def close(self) -> None:
        if self._file is not None:
            with contextlib.suppress(OSError):
                self._file.unlink()
            self._file = None

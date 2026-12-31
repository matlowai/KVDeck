"""What a program of an agent writes after the step that started it: a build that takes longer than the wait, a server, a program at the end of an answer.

Whether such a program still runs can be known, and its end is an event. Who wrote a file cannot: the system does not say it without the rights of
the administrator, and the person may work in any editor meanwhile. So what changes in this time is noted with the texts from before it, as `late`
in a step of the undo list, and Undo does not take it by itself (`AgentRuns._changes`). The person is told, and one press takes it back too.

What KVDeck knows to be somebody else's is not noted: what it wrote itself (the person's saves, Undo), the step of another agent, and files that are as
Git has them after somebody has moved Git. A program that has left its session (`setsid`, a container) is not seen.
"""
from __future__ import annotations

import contextlib
import hashlib
import os
import re
import select
import socket
import stat
import subprocess
import threading
import time
from typing import TYPE_CHECKING, Any, Collection, Iterable, NamedTuple, Optional

from kvlink import git_safe
from kvlink.studio import agent_shell, ordinary_harm, undo_marks
from kvlink.studio.git_reading import git_may_change
from kvlink.studio.git_source import index_stamp
from kvlink.studio.terminals import CommandOver, NoTerminal, Session, Terminal

if TYPE_CHECKING:
    from kvlink.studio.agent_runs import AgentRuns, Run, Texts
    from kvlink.studio.coding_tools import CodingToolbox

A_PROMPT_COMES_S = 2.0  # as in `agent_shell._wait`: who has a prompt without any text is through after that
UNSEEN = "what may have been written after KVDeck ended by "  # begins such an entry among what Undo cannot take back, beside names of files


class Programs:
    """What one step has left running: of a command, and in a terminal of the agent, all of the session; in one of the person only what the line of the
    agent has started, which are other groups than those that were `there` before: a program of the person can start more of its own at any moment."""

    def __init__(self, session: Session, line: str, there: Optional[Collection[int]] = None, since: Optional[int] = None) -> None:
        """`since`: the place in the output of a terminal at which the line was typed."""
        self.session, self.line, self.over = session, line, False
        self.name = _short(" ".join(line.split()))
        self._there, self._since = there, since
        self._groups: set[int] = set()
        self.first_ones()
        if isinstance(session, Terminal) and (name := session.runs()) not in ("", "a program") and not name.endswith(" -i"):  # else it has only just begun
            self.named([session.in_front()])

    def in_front(self) -> str:
        """Whether the shell of a terminal is not through with the line, also between two programs of a loop. As long as nothing has come out since the line was
        typed, it has not even read it: it shows what it reads. "perhaps": it waits for a line, but its prompt does not stand there. The person can have
        one without any text."""
        t = self.session
        try:
            if not isinstance(t, Terminal) or t.ended is not None or self._there is not None and t.proc.pid in t.sent_to:
                return ""
            if agent_shell._state(t) != "prompt" or t.start + len(t.out) == self._since:
                return "yes"
            return "perhaps" if self._since is not None and not agent_shell._prompt_stands(t, self._since) else ""
        except NoTerminal:
            return ""

    def first_ones(self) -> list[int]:
        """Those that no other one of them has started. When they have ended, one more look is due."""
        its = self.session.behind()
        if self._there is not None:
            group = {pid: p.group for pid, p in self.session._known.items()}
            if self.session.proc.pid not in self.session.sent_to:  # until the person sends the shell a line, all that is new there is of this one
                self._groups |= {group[pid] for pid in its if pid in group} - {*self._there}
            its = {pid: above for pid, above in its.items() if group.get(pid) in self._groups}
        first = [pid for pid, above in its.items() if above not in its]
        self.named(first)
        return first

    def named(self, first: Iterable[int]) -> None:
        """Of a loop the line says more than the program that runs in it at this moment, or the shell that KVDeck has started for it."""
        if not re.search(r"\bdo\b", self.line):
            self.name = _short(", ".join(n for pid in first if (n := Session._name_of(pid)) != "a program" and not n.startswith("bash -lc"))) or self.name

    def wait_for_the_end(self, terminals: Any, stop: socket.socket) -> bool:
        """False: KVDeck closes. On a system that cannot tell, it is over at once, and what comes later is nobody's."""
        with terminals.ear() as ear:
            front = ""
            while True:
                handles: list[int] = []
                try:
                    heard = _emptied(ear)  # before the look, or what comes between the two is lost
                    was, front = front, self.in_front()
                    if front == was == "perhaps" and not heard:
                        front = ""
                    if not front:
                        if not (first := self.first_ones()):
                            return True
                        for pid in first:
                            with contextlib.suppress(ProcessLookupError):  # it has just ended
                                handles.append(os.pidfd_open(pid))
                                if (p := ordinary_harm._stat(pid)) is None or p.start != self.session._known.get(pid, p).start:
                                    os.close(handles.pop())  # the number belongs to another program now
                    if not _all_of(handles, stop, ear if front else None, A_PROMPT_COMES_S if front == "perhaps" else None):
                        return False
                except (AttributeError, OSError):  # no handles before Linux 5.3
                    return True
                finally:
                    for handle in handles:
                        os.close(handle)

    def goes_on_without_us(self) -> bool:
        """When KVDeck ends, its terminals close, and what runs there ends with them unless it does not listen (`nohup`)."""
        if self.over or isinstance(self.session, CommandOver):
            return not self.over
        for pid in self.session.behind():
            with contextlib.suppress(OSError, ValueError, StopIteration), open(f"/proc/{pid}/status") as f:
                if int(next(ln for ln in f if ln.startswith("SigIgn:")).split()[1], 16) & 1:
                    return True
        return False


def _short(name: str) -> str:
    """For one line on the page: files without their folders."""
    return re.sub(r"(?<!\S)/\S*/(?=\S)", "", name)[:60]


def _emptied(ear: socket.socket) -> bool:
    """Whether something had come."""
    with contextlib.suppress(BlockingIOError):
        return bool(ear.recv(1 << 16))
    return False


def _all_of(handles: Collection[int], stop: socket.socket, ear: Optional[socket.socket], patience: Optional[float] = None) -> bool:
    """Until all of these programs have ended, or a terminal has printed something. With a prompt a shell says that it waits again. `patience`: in seconds."""
    looks, left = select.poll(), {*handles}
    for one in (*handles, stop, *([ear] if ear is not None else ())):
        looks.register(one, select.POLLIN)
    while left or ear is not None:
        if not (heard := looks.poll(None if patience is None else patience * 1000)):
            return True
        for fd, _ in heard:
            if fd == stop.fileno():
                return False
            if fd not in left:
                return True
            looks.unregister(fd)
            left.discard(fd)
    return True


class _Time(NamedTuple):
    """From the end of one step on."""
    before: Any  # the picture of the folder
    texts: Texts
    writes: Any  # what KVDeck itself writes since then
    began: int
    steps: dict[str, dict[str, Any]]
    saved: list[dict[str, Any]]
    git: Any


class _Answer:
    """One run of an agent that has left something running."""

    def __init__(self, box: CodingToolbox) -> None:
        doing = box.kernel._doing
        self.box, self.run = box, box.run
        self.by, self.who = getattr(doing, "by", ""), getattr(doing, "who", "")
        self.programs: list[Programs] = []
        self.time: Optional[_Time] = None
        self.since = box.step_began / 1e9  # when the step began that has left the first of them
        self.in_hand: Optional[Texts] = None  # those with which a look is at work now
        self.lock = threading.RLock()  # taken before the lock of the kernel, never after it

    def still(self) -> list[Programs]:
        return [p for p in self.programs if not p.over]

    def begin(self, now: Any, began: int, writes: Any) -> None:
        from kvlink.studio.agent_runs import Texts

        k, texts = self.box.kernel, Texts(self.box.workspace_root)
        texts._kept = self.box._texts._kept if self.time is None else self.time.texts._kept
        texts.note(now, k.agent_runs.ran_on.texts())
        writes.files = {f: w for f, w in writes.files.items() if w is not None}  # the step that has just ended is no other one
        self.programs = self.still()
        # A log grows also between the end of the step and this moment. What an own step has of a file since then goes on in it all the same.
        steps = {**k.steps_that_stand(late=True), **{f: e for f, e in newest_of(k, self.run).items() if e["ts"] >= self.since}}
        self.time = _Time(now, texts, writes, began, steps, k.undo_stack[-1:], index_stamp(str(k.workspace_root)))
        self._remember(True)

    def end(self, after: Any = None) -> None:
        """What is otherwise now is noted. `after`: the picture, if somebody has just taken one."""
        t, self.time = self.time, None
        if t is None:
            return
        self.in_hand, k = t.texts, self.box.kernel
        unseen = tuple(n for n, what in t.before.other.items() if what)  # not looked at then: a file there is not new because it is seen now
        if after is None or after.end is not None or t.before.end is not None or unseen and any(f.startswith(unseen) for f in after.keys() - t.before.keys()):
            after = self.box._snapshot_stat(since=t.before)
        k.command_ends(t.writes)
        with k.agent_runs.ran_on.notes:
            self._note(t, after)
        self.in_hand = None

    def has_news(self, now: Any) -> bool:
        """Whether something has changed since the last look that `_note` would note. `now`: a picture that somebody else has taken."""
        from kvlink.studio.agent_runs import differ

        t = self.time
        return bool(new := differ(t.before, now) - t.writes.files.keys()) and bool(new - self._logs_of_others(new, t.texts))

    def _logs_of_others(self, names: Collection[str], texts: Texts) -> set[str]:
        """Files that have merely grown since the last look, and that a step of another answer has: that one goes on (`goes_on_in`), and holds the text once."""
        with (k := self.box.kernel)._lock:
            newest = k._newest_steps()
        return {f for f in names if f in newest and newest[f].get("run") not in (None, self.run.id) and grew(k.workspace_root / f, texts.get(f))}

    def _note(self, t: _Time, after: Any) -> None:
        from kvlink.studio.agent_runs import differ

        k = self.box.kernel
        new = differ(t.before, after)
        if not new and not t.writes.files:
            return
        own = {f: w for f, w in t.writes.files.items() if w is not None}
        newer = k.saved_since(t.saved).union(t.writes.files)
        steps = {f: e for f, e in t.steps.items() if f not in newer and e.get("run") == self.run.id and grew(k.workspace_root / f, t.texts.get(f))}
        others = newer - own.keys() | self._logs_of_others(new, t.texts)
        names, line = ", ".join(dict.fromkeys(p.name for p in self.programs)), "; ".join(p.line for p in self.programs)
        moved = t.git != index_stamp(str(k.workspace_root))
        by_it = moved and git_may_change(line, k.workspace_root)
        if moved and not by_it:
            others |= _as_git_has(k.workspace_root, new - others, t.texts)
        with k._lock:  # the step of another agent has the text from before it: then it is not lost
            found = {f: m for f, m in t.writes.found.items() if (kept := t.texts.get(f)) is None or not any(k._files_before(e).get(f) == kept[0] for e in k.undo_stack)}
        with k.steps_of_an_agent(self.run, by=self.by, who=self.who):
            k.agent_runs.note_command(line, t.texts, t.before, after, t.began, steps, others, self.run, by_it, own, t.writes.names, found, late=names)

    def next_time(self) -> None:
        """A look in between: what was until now is noted, and the time goes on."""
        began, writes = time.time_ns(), self.box.kernel.command_begins()
        now = self.box._snapshot_stat(since=self.time.before if self.time is not None else None)
        texts = self.time
        self.end(now)
        if self.still():
            self.time = texts  # its texts are at hand
            self.begin(now, began, writes)

    def _remember(self, on: bool) -> None:
        """In a step on the disk, for the case that KVDeck ends before the program: what that writes then nobody sees (`undo_kept`)."""
        k = self.box.kernel
        with k._lock:
            steps = k.agent_runs._steps(self.run.id)
            marked = [e for e in (steps if on else k.undo_stack) if e.get("goes_on") and e.get("run") == self.run.id]  # one that was taken back can stand again
            if on and steps and not marked:
                steps[-1]["goes_on"] = [p.name for p in self.still()]
            for e in marked if not on else ():
                e.pop("goes_on")
        if on and steps and not marked or marked and not on:
            k.agent_runs._keep()


class RanOn:
    def __init__(self, runs: AgentRuns) -> None:
        self.runs, self.kernel = runs, runs.kernel
        self._of: dict[str, _Answer] = {}
        self.notes = threading.RLock()  # one notes after the other, or two claim the same file. Taken after the lock of an answer and before that of the kernel
        self._stop, self._closing = socket.socketpair()

    def step_begins(self, box: CodingToolbox, now: Any, writes: Any = None) -> None:
        """Or a look at a terminal. `now`: the picture that it has taken. `writes`: what hears for the step already. What is noted here was before it.
        A program of an earlier answer can have written too, a server mostly. That is noted before the step as well: the text would belong to nobody after it."""
        for one in self._own_first(box.run):
            own = box.run is not None and one.run.id == box.run.id
            with one.lock:
                if one.time is None or not own and not one.has_news(now):
                    continue
                heard = {*writes.files} if writes is not None else set()
                if own:
                    one.end(now)
                else:
                    one.next_time()
                for f in [f for f, w in writes.files.items() if w is None and f not in heard] if writes is not None else ():
                    del writes.files[f]

    def _own_first(self, run: Optional[Run]) -> list[_Answer]:
        """These answers, that of the step before the others: who notes a file first has it, and its line is the one that is in sight."""
        return sorted(self._of.values(), key=lambda one: run is None or one.run.id != run.id)

    def before_write(self, rel: str, run: Optional[Run]) -> None:
        """Before an agent writes this file with a tool of KVDeck: what a program of any answer did to it until now is noted, or that text would belong to
        nobody. The whole folder is looked at only if this file is not as at the last look."""
        from kvlink.studio.agent_runs import whole

        for one in self._own_first(run):
            with one.lock:
                if (t := one.time) is None:
                    continue
                now: Any = None
                with contextlib.suppress(OSError):
                    now = whole(os.stat(self.kernel.workspace_root / rel))
                if now != ((t.writes.files[rel] or (None, ()))[1] or None if rel in t.writes.files else t.before.whole.get(rel)):
                    one.next_time()

    def goes_on_in(self, box: CodingToolbox) -> dict[str, dict[str, Any]]:
        """Before a further step of the same run, for logs of programs, also of another answer: the step in which what this one finds changed goes on, if the
        file has merely grown by then too (`grew`). Else each command beside a server would leave a step with the whole log of before. A log also grows in
        the moment between two looks. So the step that has it ends with the text that is noted now for the next one, and nothing lies between the two.

        Any other file gets a step of its own: what lies between the two can be a text of the person, and Undo of the second one has to bring it back."""
        out: dict[str, dict[str, Any]] = {}
        if box.run is None or not (on := [one for one in list(self._of.values()) if one.still()]):
            return out
        since, during = min(one.since for one in on), ", ".join(dict.fromkeys(p.name for one in on for p in one.still()))
        with self.kernel._lock:
            for f, e in newest_of(self.kernel, box.run).items():
                rev, text = e["revert"], box._texts.get(f)
                if text is None or e["ts"] < since:
                    continue
                alone = f in (rev.get("late") or ())  # nothing of a step is in it yet: the next one begins anew behind it
                if (now := undo_marks.mark(text[0])) != rev["wrote"][f] != undo_marks.STAYS:
                    rev["wrote"][f] = now
                    if not alone:
                        rev["late_too"] = {**(rev.get("late_too") or {}), f: during}
                was = self.kernel._files_before(e).get(f)
                if f in (rev.get("late_too") or ()) and (was is None or text[0].startswith(was)):  # the step itself made it, or added to it. Without `late_too` it stands as the step left it
                    out[f] = e
        return out

    def step_ended(self, box: CodingToolbox, line: str, now: Any, session: Session, runs: bool, there: Optional[Collection[int]] = None, since: Optional[int] = None) -> None:
        """`now`: the picture after it. `runs`: whether something of `session` goes on, or has not begun yet. `there`, `since`: see `Programs`."""
        if box.run is None or not runs and box.run.id not in self._of:
            return  # nearly always
        one = self._of.setdefault(box.run.id, _Answer(box))
        with one.lock:
            self._of[box.run.id] = one  # its last program can have ended in this moment
            if runs and not any(p.session is session and there is None for p in one.still()):
                its = Programs(session, line, there, since)
                if there is None or its._groups or its.in_front():
                    one.programs = [*one.still(), its]
                    threading.Thread(target=self._watch, args=(one, its), daemon=True, name="what a step left running").start()
            if one.still():
                one.begin(now, *box.looked)
            else:
                self._forget(one)

    def _watch(self, one: _Answer, its: Programs) -> None:
        if not its.wait_for_the_end(self.kernel.terminals, self._stop):
            return
        with one.lock:
            its.over = True
            if one.still() or self._closing.fileno() < 0:
                return
            noted = one.time is not None  # else a step is at work, and what changes is its own
            one.end()
            self._forget(one)
        if noted:
            self.kernel.emit("state_sync", {"reason": "ran_on", "run_id": one.run.id})

    def _forget(self, one: _Answer) -> None:
        if self._of.get(one.run.id) is one:
            del self._of[one.run.id]
        one._remember(False)

    def look(self, run_ids: Iterable[str]) -> None:
        """What is on the disk now is noted: at the end of a run, and before Undo. Not under the lock of the kernel."""
        for run_id in run_ids:
            if (one := self._of.get(run_id)) is not None:
                with one.lock:
                    if one.time is not None:
                        one.next_time()

    def later_than(self, ts: float) -> list[str]:
        """The answers after this step that have left something running, the newest first."""
        return [i for i, one in reversed(list(self._of.items())) if one.since > ts and one.still()]

    def names(self, run_ids: Iterable[str]) -> list[str]:
        """What still runs of these answers."""
        return list(dict.fromkeys(p.name for i in run_ids if (one := self._of.get(i)) is not None for p in one.still()))

    def texts(self) -> list[Texts]:
        """All that is held for these answers."""
        return [t for one in list(self._of.values()) for t in (one.box._texts, one.time and one.time.texts, one.in_hand) if t is not None]

    def forget(self, names: Collection[str]) -> None:
        for texts in self.texts():
            texts.forget(names)

    def close(self) -> None:
        self._closing.close()  # the watchers go
        for one in list(self._of.values()):
            with one.lock:
                one.end()
                if not any(p.goes_on_without_us() for p in one.still()):
                    one._remember(False)
        self._of.clear()


def newest_of(k: Any, run: Run) -> dict[str, dict[str, Any]]:
    """The last step on each file, if this run made it and the person has not kept it."""
    with k._lock:
        return {f: e for f, e in k._newest_steps().items() if e.get("run") == run.id and f not in (e.get("run_kept") or ())}


def grew(place: Any, was: Optional[tuple[bytes, int]]) -> bool:
    """Whether what stood in this file stands there still, with more behind it, as in a log. Then nothing of it is gone."""
    with contextlib.suppress(OSError):
        if was is not None and os.path.realpath(place) == str(place) and stat.S_ISREG((st := os.stat(place)).st_mode) and st.st_size >= len(was[0]):  # not a pipe, which would wait for ever
            with open(place, "rb") as f:
                return f.read(len(was[0])) == was[0]
    return False


def _as_git_has(root: Any, names: Collection[str], texts: Texts) -> set[str]:
    """Those of these files that stand as in Git's index, and those that are gone and of which Git has the text: somebody has switched, pulled or committed."""
    out: set[str] = set()
    with contextlib.suppress(OSError, ValueError, subprocess.SubprocessError):
        listed = git_safe.run(root, "ls-files", "-s", "-z").stdout.split(b"\0")
        index = {os.fsdecode(name): said.split()[1].decode() for said, _, name in (row.partition(b"\t") for row in listed) if name}
        gone: dict[str, str] = {}
        for f in names:
            with contextlib.suppress(FileNotFoundError, NotADirectoryError):
                if _blob((root / f).read_bytes()) == index.get(f):
                    out.add(f)
                continue
            if (kept := texts.get(f)) is not None:
                gone[f] = _blob(kept[0])
        if gone:
            known = git_safe.run(root, "cat-file", "--batch-check", data="\n".join([*gone.values(), ""]).encode()).stdout.decode().split("\n")
            out.update(f for f, said in zip(gone, known) if " blob " in said)
    return out


def _blob(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()

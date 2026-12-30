"""A coding run that ends with failing tests gets one more try, if the person has switched that on (`second_try`).

The agent's own edits are set aside, the question is asked again with the failed edits and the end of the tests behind it, and the same
test command runs again. The better result stays. What holds at every moment:

- A file that somebody else changed is never set back or written over. Then there is no second try, or everything stays as it is.
- The agent's files stand all as the first try left them or all as the second did. Stop, a time limit, an error: the first.
- Only a command runs that already ran in this run, letter for letter. The agent's are asked for as always; a yes to the test command
  covers the one run that KVDeck makes to compare.
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Collection, Iterator, Mapping, Optional, Sequence

from kvlink.shown_name import shown_name
from kvlink.studio import kept_texts, mailbox, thoughts
from kvlink.studio.git_reading import git_may_change
from kvlink.studio.guardrails import AccessDeniedByGuardrail, is_no_file
from kvlink.studio.undo_marks import last_steps, mark as _mark

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]

Files = dict[str, Optional[bytes]]  # None: there is no such file

IN_A_SECOND_TRY = frozenset({
    "read_file", "list_files", "grep_code", "mem_search", "edit_file", "write_file", "run_command", "kv_w0_pin", "kv_w0_unpin", "kv_offload",
})
MOST_BYTES = 8_000_000  # of the files that are set aside
MOST_EDITS = 40_000  # characters of the failed edits that are shown
_TEST = re.compile(r"\b(?:pytest|unittest|cargo\s+test|npm\s+test|vitest)\b")
_READS = re.compile(r"\s*(?:tail|cat|head|less|more|grep|rg|sed|awk|wc|ls|echo)\b")
_COLOUR = re.compile(r"\x1b\[[0-9;]*m")

_LAST = (
    " This is the second and last try. Do not remove, skip or weaken tests. "
    "Of commands only those can run that already ran before in exactly the same form{like}."
)
AGAIN = (
    "[HARNESS CHECKPOINT] The tests failed, so all the edits above were taken back: the files stand again as they were before them. "
    "Find out what was wrong with them. Keep what was good, or do it another way, and make the whole change again, also the parts that were right."
    + _LAST.format(like=", like the test command above")
)
AFRESH = "[HARNESS CHECKPOINT] An earlier try at this failed its tests and was taken back. It cannot be shown." + _LAST.format(like="")


# --- what a test command said ---


def is_test(command: str) -> bool:
    """`tail pytest.log` only reads what an earlier test wrote."""
    return any(_TEST.search(part) and not _READS.match(part) for part in re.split(r"[;&|\n]", command))


@dataclass(frozen=True)
class Result:
    passed: int
    failed: int
    names: frozenset[str]  # of the failing tests, as far as they stand in the output
    said: frozenset[str]  # with their messages

    @property
    def ran(self) -> int:
        return self.passed + self.failed

    @property
    def all_named(self) -> bool:
        return len(self.names) == self.failed


def read_result(output: str) -> Optional[Result]:
    """The counts of pytest, unittest, cargo, vitest or jest. None: there are none, so this was no test, or nobody can tell how it went."""
    text = _COLOUR.sub("", output).replace("\r\n", "\n")
    passed = failed = 0
    counts = re.findall(r"^=*[ \t]*(\d+ [a-z][\w ,]*?) in \d[\d.]*s\b", text, re.M)  # pytest
    counts += re.findall(r"^test result: \w+\. (.*)$", text, re.M)  # cargo
    counts += re.findall(r"^[ \t]*Tests:?[ \t]+(\d.*)$", text, re.M)  # vitest, jest
    for line in counts:
        for n, what in re.findall(r"(\d+) (passed|failed|errors?)\b", line):
            passed, failed = passed + int(n) * (what == "passed"), failed + int(n) * (what != "passed")
    for ran, how in re.findall(r"^Ran (\d+) tests? in .*\n\s*(OK|FAILED.*)", text, re.M):  # unittest
        bad = sum(int(n) for n in re.findall(r"(?:failures|errors)=(\d+)", how))
        skipped = sum(int(n) for n in re.findall(r"skipped=(\d+)", how))
        passed, failed = passed + max(0, int(ran) - bad - skipped), failed + bad
    if not passed + failed:
        return None
    named = re.findall(r"^(?:FAILED|ERROR) ([^\s(].*?)(?: - (.*))?$", text, re.M) + re.findall(r"^(?:FAIL|ERROR): (\S.*)()$", text, re.M)
    named += re.findall(r"^test (\S+) \.\.\. FAILED()$", text, re.M)
    return Result(passed, failed, frozenset(n for n, _ in named), frozenset(re.sub(r"0x[0-9a-fA-F]+", "0x", f"{n} {why}") for n, why in named))


def _uncovered(names: frozenset[str], by: frozenset[str]) -> frozenset[str]:
    """The names that are not among `by`. If a whole file could not be loaded, all its tests failed."""
    return frozenset(n for n in names if n not in by and n.split("::")[0] not in by)


def better(before: Optional[Result], one: Result, two: Optional[Result], ended_well: bool = True) -> tuple[bool, str]:
    """Whether the second try stays, and what is said about the two. Unclear or equal: the first, as without a second try.

    `before`: the same command before the first edit, if the agent ran it. `ended_well`: exit number 0 of the second.
    """
    def left(n: int) -> str:
        return f"{n} test{'' if n == 1 else 's'} failing" if n else "none"

    start = f"The first try left {left(one.failed)}"
    if two is None:
        return False, f"{start}. What the tests said after the second could not be read."
    if two.ran < one.ran:
        return False, f"{start}. After the second fewer tests ran, so they cannot be compared."
    both = f"{start}, the second {left(two.failed)}"
    if not two.failed:
        return ended_well, f"{both}." if ended_well else f"{both}, but the command ended with an error."
    if not (one.all_named and two.all_named):
        return False, f"{both}. It is not clear which tests those are."
    if two.names == one.names:
        return False, f"{both}, the same ones."

    def weight(names: frozenset[str]) -> tuple[int, int]:
        return sum("::" not in n and " " not in n and n.endswith(".py") for n in names), len(names)

    if before is not None and before.all_named:
        lost = [weight(_uncovered(r.names, before.names)) for r in (one, two)]
        if lost[1] > lost[0]:
            return False, f"{both}, but more that did not fail before the run."
        return lost[1] < lost[0] or weight(two.names) < weight(one.names), f"{both}."
    if _uncovered(two.names, one.names):
        return False, f"{both}, but not only the same ones."
    return True, f"{both}."


def shorten(output: str, *, most: int = 5, each: int = 2500, room: int = 9000) -> str:
    """The failing tests of pytest with different errors: where it stood, what was wrong, how it ended. Else the beginning and the end."""
    from kvlink.studio.coding_tools import format_head_tail

    text = _COLOUR.sub("", output)
    parts = re.split(r"^_{3,} (.+?) _{3,}$", text, flags=re.M)
    shown, seen, more = [], set(), []
    for name, body in zip(parts[1::2], parts[2::2]):
        lines = re.split(r"^={3,} .*$", body, maxsplit=1, flags=re.M)[0].strip("\n").split("\n")
        wrong = [i for i, l in enumerate(lines) if re.match(r"E( |$)", l)]
        error = lines[wrong[0]] if wrong else lines[-1]
        if error in seen or len(shown) >= most:
            more.append(name)
            continue
        seen.add(error)
        keep = sorted({*[i for i, l in enumerate(lines) if re.match(r">( |$)", l)][-3:], *wrong[:12], *range(max(0, len(lines) - 14), len(lines))})
        cut = "\n".join(("[...]\n" if at and i != keep[at - 1] + 1 else "") + lines[i] for at, i in enumerate(keep))
        shown.append(f"{name}\n{format_head_tail(cut, max_chars=each, head_ratio=0.4)}")
    if not shown:
        return format_head_tail(text.strip(), max_chars=4500)
    counts = re.findall(r"^=*[ \t]*(\d+ [a-z][\w ,]*? in \d[\d.]*s\b)", text, re.M)
    names = "\nThese failed too:\n" + "\n".join(f"- {n}" for n in more[:20]) + (f"\n- and {len(more) - 20} more" if len(more) > 20 else "") if more else ""
    return format_head_tail("\n\n".join(shown), max_chars=room) + "\n" + names + "\n" + "\n".join(counts)


# --- what the agent did ---


@dataclass(frozen=True)
class Test:
    command: str
    result: Result
    output: str
    ended_well: bool
    edits: int  # made before it
    seen: frozenset[str]  # files that the agent could see then
    cuts: tuple[str, ...]


class RunLog:
    """What the agent did in one run, as far as a second try needs it. In memory; the `Note` is for a crash."""

    def __init__(self, toolbox: Any) -> None:
        self.kernel = kernel = toolbox.kernel
        self.toolbox = toolbox
        self.now: Files = {}  # the agent's files as its last edit left them
        self.back: Files = {}  # the same files in the other state: before the run, and in the second try after the first
        self.folders: set[Path] = set()  # that the agent made
        self.calls: list[dict[str, Any]] = []
        self.allowed: dict[str, int] = {}  # commands that ran and changed nothing, with their time limit
        self.tests: list[Test] = []
        self.hindrance = ""  # the first reason against a second try
        self.others: list[str] = []  # files of the agent that somebody else changed between two edits
        self.left: list[str] = []  # files that changed while a command of the second try ran
        self.second = False  # the first try is over: only `allowed` runs, and no edit is asked for
        self.own = False  # KVDeck itself runs the test command
        self.stopped = False
        self._coming: Optional[tuple[str, Optional[bytes], bytes]] = None
        self._note: Optional[Note] = None
        self._undo: list[dict[str, Any]] = []
        self._older = {e["id"] for e in kernel.undo_stack}

    def cannot(self, why: str) -> None:
        self.hindrance = self.hindrance or why

    # The toolbox tells these.

    def will_write(self, rel: str, was: Optional[bytes], new: bytes) -> None:
        if self._note is not None:
            self._note.add({} if rel in self.back else {rel: was}, {rel: [_mark(was), _mark(new)]})
        if rel in self.now and self.now[rel] != was:
            self.others.append(rel)
        for folder in (self.kernel.workspace_root / rel).parents:
            if folder.exists():
                break
            self.folders.add(folder)
        self._coming = rel, was, new

    def wrote(self, tool: str, arguments: dict[str, Any], *, asked: bool) -> None:
        if self._coming is None:
            return
        rel, was, new = self._coming
        self._coming = None
        self.back.setdefault(rel, was)
        self.now[rel] = new
        self.calls.append({"name": tool, "arguments": arguments})
        if asked:
            self.cannot("an edit needed your yes, and a second try would write without it")
        if self._note is not None:
            with contextlib.suppress(OSError):  # then the note still knows both versions
                self._note.add({}, {rel: [_mark(new)]})

    def ran(
        self, command: str, timeout: int, output: str, *, exit_code: int, cut_off: bool,
        created: Sequence[str], changed: Sequence[str], hidden_changed: bool, all_seen: bool, seen: Collection[str],
    ) -> None:
        test = is_test(command)
        moved = [*changed, *(() if test else created), *(["a hidden file"] if hidden_changed else ())]
        if self.second:
            self.left += [f for f in moved if f not in self.left]
        elif moved:
            self.cannot(f"{moved[0]} changed while a command ran, and KVDeck cannot take that back")
        elif not all_seen:
            self.cannot("this folder is too large to see what commands change in it")
        elif git_may_change(command, self.kernel.workspace_root):
            self.cannot("a command had git in it, and KVDeck cannot take back what git does")
        else:
            self.allowed.setdefault(command, timeout)
        if test and not cut_off and (result := read_result(output)) is not None:
            self.tests.append(Test(command, result, output, exit_code == 0, len(self.calls), frozenset(seen), tuple(self.kernel.cut_ids())))

    def other_tool(self, name: str) -> bool:
        """Whether a tool may run of which nobody knows what it does."""
        self.cannot("the agent took back an earlier change, and a second try could not begin from there" if name == "undo_last_answer" else f"the agent used {name}, and KVDeck cannot take back what that did")
        return not self.second

    def only_these(self) -> str:
        return "Not run: in this second try only these commands can run, in exactly this form:\n" + "\n".join(self.allowed)

    # The run asks these.

    def failure(self) -> Optional[Test]:
        """The last test of the first try, if it failed after an edit and not in the same way before."""
        last = self.tests[-1] if self.tests else None
        if last is None or not last.edits or not last.result.failed:
            return None
        before = self.before(last.command)
        return None if before is not None and before == last.result else last

    def before(self, command: str) -> Optional[Result]:
        return next((t.result for t in reversed(self.tests) if t.command == command and not t.edits), None)

    def why_not(self) -> str:
        """Why the first try cannot be set aside. Empty if it can."""
        if self.hindrance:
            return self.hindrance
        if self.left:
            return f"{_names(self.left)} changed while a command ran, and KVDeck cannot take that back"
        if changed := self.changed():
            return f"{_names(changed)} changed after the agent's edit"
        try:
            hidden = [f for f in self.now if not self.toolbox._may_see(f) or self.kernel.has_cut(f)]
        except RuntimeError as exc:  # the conversation was deleted
            return str(exc)
        if hidden:
            return f"{_names(hidden)} is hidden from the agent or has a cut"
        if sum(len(d or b"") for d in (*self.now.values(), *self.back.values())) > MOST_BYTES:
            return "the files are too large"
        return ""

    def changed(self) -> list[str]:
        """Files of the agent that are not as its last edit left them."""
        return [*self.others, *(f for f, data in self.now.items() if f not in self.others and _on_disk(self.kernel, f) != data)]

    def something_was_hidden(self, test: Test) -> bool:
        """Since this test ran. Then what it printed, and what the agent wrote, may hold text that must not be sent any more."""
        if set(self.kernel.cut_ids()) - set(test.cuts):
            return True
        view = self.kernel.model_view(self.toolbox.thread_id)
        return any(not self.toolbox._may_see(f, view) for f in test.seen if (self.kernel.workspace_root / f).exists())

    # The exchange. The undo list always holds only the try whose files stand there.

    def set_aside(self, thread: str) -> None:
        """An exception: no file was touched."""
        self._note = Note.begin(self.kernel)
        if self._note is not None:
            self._note.add(self.now, {f: [_mark(d), _mark(self.back[f])] for f, d in self.now.items()}, thread=thread)
        self._exchange()
        with self.kernel._lock:
            self._undo = list(self.kernel.undo_stack)
            self.kernel.undo_stack = [e for e in self._undo if not self._mine(e)]
        self.kernel.undo_kept.keep()
        if self._note is not None:
            with contextlib.suppress(OSError):
                self._note.add({}, {f: [_mark(d)] for f, d in self.now.items()})

    def put_back(self) -> None:
        self._exchange()
        with self.kernel._lock:
            known = {e["id"] for e in self._undo}
            self.kernel.undo_stack = last_steps([*self._undo, *(e for e in self.kernel.undo_stack if e["id"] not in known and not self._mine(e))])
        self.kernel.undo_kept.keep()

    def _mine(self, event: Mapping[str, Any]) -> bool:
        return event["id"] not in self._older and event["revert"].get("in_a_run") and event["revert"].get("path") in self.now

    def _exchange(self) -> None:
        from kvlink.studio.kernel import RevisionConflictError

        if self.others:
            raise RevisionConflictError(self.others[0], "the agent's text", "another text", conflicts=[{"path": f} for f in self.others])
        self.kernel.exchange_files(self.back, self.now)
        self.back, self.now = self.now, dict(self.back)
        self.toolbox.stands_again(self.now)
        for folder in sorted(self.folders, reverse=True):
            with contextlib.suppress(OSError):  # it is not empty
                folder.rmdir()

    def let_go(self, keep: bool = False) -> None:
        if self._note is not None:
            self._note.close(keep)
            self._note = None


def _on_disk(kernel: Any, rel: str) -> Optional[bytes]:
    if is_no_file(Path(kernel.workspace_root) / rel):
        return None
    try:
        return _bytes_of(Path(kernel.workspace_root) / rel)
    except OSError:
        return None


def _bytes_of(place: Path) -> Optional[bytes]:
    """What stands there. None: there is no such file."""
    try:
        return place.read_bytes()
    except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
        return None


def _names(files: Collection[str]) -> str:
    return shown_name(next(iter(files))) + (f" and {len(files) - 1} more" if len(files) > 1 else "")


# --- when KVDeck ends in the middle ---


class CannotStart(RuntimeError):
    """The words are for the person."""


class Note:
    """The first try's files while they are set aside, one line of JSON for each change, in a file next to Studio's data base.

    Whoever holds the lock on it is in a second try. A text in it that nobody holds is from one that was broken off: the person sees a notice
    and decides (`notice`, `bring_back`, `forget`). KVDeck does nothing by itself.
    """

    def __init__(self, fd: int) -> None:
        self._fd = fd

    @staticmethod
    def path(kernel: Any) -> Path:
        return Path(kernel.time_machine_path).with_suffix(".second_try")

    @classmethod
    def claim(cls, kernel: Any) -> Optional[Note]:
        """None: somebody is in a second try right now."""
        fd = os.open(cls.path(kernel), os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return cls(fd)
        except OSError:
            os.close(fd)
            return None

    @classmethod
    def begin(cls, kernel: Any) -> Optional[Note]:
        """For a new second try. None: this kernel keeps nothing on disk."""
        if not kernel.auto_persist:
            return None
        if fcntl is None:
            raise CannotStart("this system cannot lock files")
        note = cls.claim(kernel)
        if note is None:
            raise CannotStart("another conversation is in a second try in this folder")
        if old := note.read():
            note.close(keep=True)
            title = (kernel.threads.get(old["thread"]) or {}).get("title")
            raise CannotStart("a notice about an earlier second try waits for you" + (f' in the conversation "{title}"' if title else ""))
        os.ftruncate(note._fd, 0)  # half a line from before would spoil the first one
        return note

    def add(self, first: Files, now: Mapping[str, Sequence[str]], **more: str) -> None:
        packed = {f: None if d is None else base64.b64encode(d).decode() for f, d in first.items()}
        data = (json.dumps({"first": packed, "now": now, **more}) + "\n").encode()
        if os.write(self._fd, data) != len(data):
            raise OSError("the disk is full")
        os.fsync(self._fd)

    def read(self) -> Optional[dict[str, Any]]:
        """`first`: the files of the first try. `now`: the marks of what KVDeck last wrote there. None: damaged."""
        with os.fdopen(os.dup(self._fd), "rb") as f:
            f.seek(0)
            lines = f.read().split(b"\n")
        out: dict[str, Any] = {"first": {}, "now": {}, "thread": ""}
        for line in lines:
            with contextlib.suppress(ValueError, KeyError, TypeError, AttributeError):  # the last one can be half
                part = json.loads(line)
                out["first"].update({f: None if d is None else base64.b64decode(d) for f, d in part["first"].items()})
                out["now"].update(part["now"])
                out["thread"] = part.get("thread") or out["thread"]
        usable = set(out["first"]) == set(out["now"]) and all(isinstance(marks, list) for marks in out["now"].values())
        return out if out["first"] and usable and isinstance(out["thread"], str) and "\0" not in "".join(out["first"]) else None

    def close(self, keep: bool = False) -> None:
        """Never raises: the answer of the run comes after this."""
        with contextlib.suppress(OSError):
            if not keep:
                os.ftruncate(self._fd, 0)
        with contextlib.suppress(OSError):
            os.close(self._fd)


def _left_over(kernel: Any) -> tuple[Optional[Note], Optional[dict[str, Any]]]:
    """The note of a second try that was broken off, held, and what stands in it (None: damaged)."""
    try:
        if fcntl is None or not kernel.auto_persist or not Note.path(kernel).stat().st_size:
            return None, None
        note = Note.claim(kernel)
    except OSError:
        return None, None
    if note is None:
        return None, None
    try:
        return note, note.read()
    except OSError:
        return note, None


def _changed_since(kernel: Any, found: Mapping[str, Any]) -> list[str]:
    return [f for f in found["first"] if _mark(_on_disk(kernel, f)) not in found["now"].get(f, ())]


def notice(kernel: Any) -> Optional[dict[str, str]]:
    """The line with its two buttons, in the conversation that it is about, or in every one if that is gone."""
    note, found = _left_over(kernel)
    if note is None:
        return None
    note.close(keep=True)
    if found is None:
        text = "The coding agent's second try was broken off, and KVDeck's record of it is damaged. Its first try cannot be brought back."
        return {"text": text, "button": "Delete the record", "call": "/api/studio/second_try/forget", "close": "/api/studio/second_try/forget"}
    if found["thread"] in kernel.threads and found["thread"] != kernel.active_thread_id:
        return None
    text = "The coding agent's second try was broken off in the middle. "
    if changed := _changed_since(kernel, found):
        text += f"{_names(changed)} changed since, so its first try cannot be brought back."
    else:
        text += f"{_names(found['first'])}: as the second try left it, perhaps unfinished. The tests failed after the first try too."
    return {"text": text, "button": "Bring back the first try", "call": "/api/studio/second_try/back", "close": "/api/studio/second_try/forget"}


def bring_back(kernel: Any) -> dict[str, Any]:
    """The person pressed the button. Refused if one of the files is not as KVDeck left it."""
    note, found = _left_over(kernel)
    if note is None:
        return {"ok": False, "error": "There is no first try to bring back."}
    if found is None:
        note.close(keep=True)
        return {"ok": False, "error": "The record is damaged. The first try cannot be brought back."}
    done = False
    try:
        if changed := _changed_since(kernel, found):
            return {"ok": False, "error": f"Not done: {_names(changed)} changed since, and that would be lost."}
        kernel.exchange_files(found["first"], {f: _on_disk(kernel, f) for f in found["first"]}, "The coding agent's first try, brought back")
        done = True
        return {"ok": True}
    except Exception as exc:
        return {"ok": False, "error": f"Not done: {_reason(exc)}"}
    finally:
        note.close(keep=not done)


def forget(kernel: Any) -> dict[str, Any]:
    note, _ = _left_over(kernel)
    if note is not None:
        note.close()
    return {"ok": True}


def forget_texts(kernel: Any, names: Collection[str], before: Optional[float] = None) -> dict[str, str]:
    """These files leave the record of a second try that was broken off. Returns what could not be cleaned: `second` can be tried again.
    `before`: only if nothing was written into it after that."""
    if fcntl is None or not kernel.auto_persist or not Note.path(kernel).exists():
        return {}
    if before is not None and Note.path(kernel).stat().st_mtime > before:
        return {}
    note = Note.claim(kernel)
    if note is None:
        return {"second": "the coding agent's second try that runs now, until it ends"}
    try:
        found = note.read()
        if found is None:  # damaged: nobody can tell what is in it, and it may hold the only copy of another file
            return {"damaged": "KVDeck's damaged record of a second try (“Delete the record” in the line about it deletes it)"} if os.fstat(note._fd).st_size else {}
        if not names & found["first"].keys():
            return {}
        os.ftruncate(note._fd, 0)
        if first := {f: d for f, d in found["first"].items() if f not in names}:
            note.add(first, {f: m for f, m in found["now"].items() if f in first}, thread=found["thread"])
        return {}
    except OSError:
        return {"second": "the record of the coding agent's second try"}
    finally:
        note.close(keep=True)


def _reason(exc: Exception) -> str:
    if files := [c["path"] for c in getattr(exc, "conflicts", ())]:
        return f"{_names(files)} changed meanwhile"
    if isinstance(exc, AccessDeniedByGuardrail):
        return f"{shown_name(exc.target)}: {exc.reason}"
    if isinstance(exc, OSError) and exc.filename:
        return f"{exc.strerror}: {shown_name(Path(str(exc.filename)).name.split('.kvstudio.')[0])}"
    return str(exc)


# --- the run ---


def show_first_try(runner: Any, calls: Sequence[Mapping[str, Any]], test: Optional[Test]) -> None:
    """The failed edits and the end of the tests behind the question, as every coding run has them: calls of the agent and answers of its tools.

    So what a test wrote stands where tools answer, and never among the words of the person. `test` None: nothing of it may be shown."""
    from kvlink.studio.coding_tools import format_head_tail

    history = [runner.policy, *([runner.shadow._shadow] if runner.shadow is not None else [])]
    if test is None:
        for policy in history:
            (policy.session_tail if hasattr(policy, "session_tail") else policy.messages).append({"role": "user", "content": AFRESH})
        return
    size = sum(len(str(v)) for c in calls for v in c["arguments"].values())
    each = None if size <= MOST_EDITS else max(400, MOST_EDITS // (2 * len(calls)))
    calls = [{"name": c["name"], "arguments": {
        k: v if each is None or k == "path" else format_head_tail(v, max_chars=each) for k, v in c["arguments"].items()
    }} for c in calls]
    command = {"name": "run_command", "arguments": {"command": test.command}}
    said = f"$ {test.command}\n{shorten(test.output)}"
    results: list[dict[str, Any]] = [{"ok": True, "summary": "Made.", "raw_text": "Made."} for _ in calls]
    results.append({"ok": False, "raw_text": said, "for_model": said, "summary": f"{test.result.failed} failed"})
    files = frozenset(runner.kernel.in_the_project([str(c["arguments"]["path"]) for c in calls if c["arguments"].get("path")]))
    sources = [kept_texts.Source(files, runner.cuts_at_start), kept_texts.Source(files, None)]
    for policy in history:
        if hasattr(policy, "record_assistant_turn"):
            ids = policy.record_assistant_turn("", [*calls, command])
            for call, result, cid in zip([*calls, command], results, ids):
                policy.record_tool_outcome(call, result, tool_call_id=cid, sources=sources)
            policy.session_tail.append({"role": "user", "content": AGAIN})
        else:
            policy.record_assistant_reply("\n".join(f"<tool_call>{json.dumps(c, ensure_ascii=False)}</tool_call>" for c in [*calls, command]))
            for call, result in zip([*calls, command], results):
                policy.record_tool_outcome(call, result, sources=sources)
            policy.messages.append({"role": "user", "content": AGAIN})


_ADDED = ("rounds", "completion_tokens", "total_gen", "think_tokens", "cutoffs", "ttft_ms", "total_ttft_ms", "model_s", "tool_s",
          "cutoff_recoveries", "unreadable_tool_calls", "loop_triggers")
_JOINED = ("round_timings", "round_receipts", "tool_events", "messages", "ttft_list_ms", "p_loop_series", "h_top20_series", "bricks_mounted")
_HOW_IT_ENDED = ("ok", "timed_out", "incomplete_cutoff", "failure_reason", "max_rounds_reached", "unreadable_reply", "unverified_edits", "final_text")


def _later(data: Mapping[str, Any], rounds: int) -> dict[str, Any]:
    return {**data, "round": data["round"] + rounds} if isinstance(data.get("round"), int) else dict(data)


def _both(one: Mapping[str, Any], two: Mapping[str, Any]) -> dict[str, Any]:
    """One receipt for two runs with one clock, one conversation memory and one toolbox: the rest of `two` counts for both already."""
    out = dict(two)
    out.update({k: one[k] + two[k] for k in _ADDED})
    for k in _JOINED:
        out[k] = [*one[k], *(_later(x, one["rounds"]) if isinstance(x, Mapping) else x for x in two[k])]
    out["bricks_mounted"] = list(dict.fromkeys(out["bricks_mounted"]))
    out["thinking_text"] = "\n\n".join(t for t in (one["thinking_text"], two["thinking_text"]) if t)
    if one.get(thoughts.NOTE) and two.get(thoughts.NOTE):
        before = len(out["thinking_text"]) - len(two["thinking_text"])
        out[thoughts.NOTE] = {**one[thoughts.NOTE], "steps": [*one[thoughts.NOTE]["steps"], *thoughts.moved(two[thoughts.NOTE]["steps"], before, one["rounds"])]}
    out["max_gen"], out["peak_p_loop"] = max(one["max_gen"], two["max_gen"]), max(one["peak_p_loop"], two["peak_p_loop"])
    out["min_headroom_tokens"] = min(one["min_headroom_tokens"], two["min_headroom_tokens"])
    out["mean_gen"] = round(out["total_gen"] / max(1, out["rounds"]), 1)
    out["tok_per_s"] = out["decode_tps"] = round(out["total_gen"] / max(1e-4, out["model_s"]), 1)
    out["max_rounds"] = one["max_rounds"]
    return out


def _part(runner: Any, text: str, used: int, **how: Any) -> Iterator[tuple[str, dict[str, Any]]]:
    """One run more on the same clock and the same number of rounds."""
    limit = runner.max_rounds
    runner.max_rounds = None if limit is None else limit - used
    try:
        with contextlib.closing(runner._run(text, **how)) as events:
            for name, data in events:
                yield name, data if name == "done" else _later(data, used)
    finally:
        runner.max_rounds = limit


def run(runner: Any, prompt: str, prior: Sequence[Mapping[str, Any]], check: Optional[Callable[..., Any]]) -> Iterator[tuple[str, dict[str, Any]]]:
    """`CodingAgentRunner.run` with a second try. The events are those of one run."""
    started, limit, out = time.perf_counter(), runner.max_rounds, None
    runner.toolbox.waited_s = 0.0
    with contextlib.closing(_tries(runner, prompt, prior, check, started)) as events:
        for name, data in events:
            if name == "done":
                out = data
            else:
                yield name, data
    if out is None:
        return
    # What the person wrote meanwhile is the next question. When nothing is left, the mailbox closes.
    while out["ok"] and not runner._aborted and (limit is None or out["rounds"] < limit) and not runner.time_is_up(started):
        said = runner.mailbox.take_or_close()
        if not said:
            break
        runner.toolbox.log = None
        text, now = "\n\n".join(m.text for m in said), None
        yield "agent_followup", {"round": out["rounds"], "message": text, "notice": ""}
        before = mailbox.as_told({"user": prompt, "assistant": out["final_text"], "receipt": out})
        with contextlib.closing(_part(runner, text, out["rounds"], started=started, prior_turns=[*prior, before], on_amendment_check=check, asked_by=said)) as events:
            for name, data in events:
                if name == "done":
                    now = data
                else:
                    yield name, data
        if now is None:
            return
        out = {**_both(out, now), "final_text": f"{out['final_text']}\n\n{now['final_text']}".rstrip(), **({"second_try": out["second_try"]} if "second_try" in out else {})}
    yield "done", out


def _tries(runner: Any, prompt: str, prior: Sequence[Mapping[str, Any]], check: Optional[Callable[..., Any]], started: float) -> Iterator[tuple[str, dict[str, Any]]]:
    kernel, toolbox, limit = runner.kernel, runner.toolbox, runner.max_rounds
    log = toolbox.log = RunLog(toolbox)

    def test(command: str, events: list[dict[str, Any]], at: int) -> Iterator[tuple[str, dict[str, Any]]]:
        """KVDeck runs the agent's test command. It is shown like a call of the agent."""
        call = {"command": command}
        yield "tool_call", {"round": at, "tool": "run_command", "arguments": call}
        if runner._aborted:
            return
        t0 = time.perf_counter()
        log.own = True
        try:
            out = toolbox.execute("run_command", call)
        except Exception as exc:  # the conversation was deleted, for example
            out = {"ok": False, "error": str(exc)}
        finally:
            log.own = False
        t1 = time.perf_counter()
        seen = {"round": at, "tool": "run_command", "ok": bool(out.get("ok")), "duration_ms": round((t1 - t0) * 1000, 2),
                "summary": out.get("summary") or out.get("error") or "", "mutated_paths": list(out.get("mutated_paths") or []), "approval_required": False}
        events.append({**seen, "arguments": call, "rel_start_ms": round((t0 - started) * 1000, 2), "rel_end_ms": round((t1 - started) * 1000, 2),
                       "recorded_span_id": None, "classification": None, "path": None, "raw_text": str(out.get("raw_text") or "")[:4000], "denied": False})
        yield "tool_result", seen

    steered, first = False, None
    for name, data in runner._run(prompt, prior_turns=prior, on_amendment_check=check, started=started):
        steered = steered or name in ("agent_amendment", "agent_followup")
        if name == "done":
            first = data
        else:
            yield name, data
    log.second = True
    failed = log.failure() if first is not None and first["ok"] else None
    if first is None:
        return
    if failed is None:
        yield "done", first
        return

    used = first["rounds"]
    why = "the request was changed or added to during the run" if steered else log.why_not()
    if not why and failed.edits < len(log.calls):  # it edited once more after its last test
        if toolbox.asks_for_commands():
            why = "the agent edited once more after that, and your yes to the test covers only one more run"
        else:
            n = len(log.tests)
            yield from test(failed.command, first["tool_events"], used)
            failed = log.failure() if len(log.tests) > n else None
            if failed is None or runner._aborted:
                yield "done", {**first, "aborted": runner._aborted, "ok": not runner._aborted, "unverified_edits": sorted(toolbox.mutated_paths_since_last_test)}
                return
            why = log.why_not()
    if not why and (limit is not None and used >= limit or runner.time_is_up(started)):
        why = "the limit of this run is reached"
    if not why:
        try:
            shown = None if log.something_was_hidden(failed) else failed
            log.set_aside(runner.thread_id)
        except Exception as exc:
            why = _reason(exc)
            log.let_go()
    if why:
        line = f"The last test run failed. No second try: {why}."
        yield "token", {"delta": f"\n\n{line}", "round": used}
        yield "done", {**first, "final_text": f"{first['final_text']}\n\n{line}", "second_try": {"kept": None, "line": line}}
        return

    second, taken, changed, line, result = None, False, False, "The second try was broken off before it was done.", None
    stuck: Optional[Exception] = None
    closed = False
    try:
        yield "token", {"delta": "\n\nThe tests still fail. KVDeck set these edits aside and tries once more.\n\n", "round": used}
        calls, tests = list(log.calls), len(log.tests)
        try:
            for name, data in _part(runner, prompt, used, started=started, prior_turns=prior, reads_mail=False, after_start=lambda: show_first_try(runner, calls, shown)):
                if name == "done":
                    second = data
                elif name == "error":
                    line = f"The second try was broken off ({data.get('error')})."
                elif name != "timeout":
                    yield name, data
                if runner.mailbox.waiting(mailbox.NEXT_STEP):
                    changed, line = True, "You changed the request, so the second try was ended."
                    break
        except Exception as exc:  # without a second try this run would have ended well
            line = f"The second try was broken off ({exc})."
        if not runner._aborted and second is not None and second["ok"] and not changed:
            if len(log.calls) == len(calls):
                line = "The second try changed nothing."
            else:
                last = log.tests[-1] if len(log.tests) > tests else None
                if last is None or last.command != failed.command or last.edits < len(log.calls):
                    tests = len(log.tests)
                    for name, data in test(failed.command, second["tool_events"], second["rounds"]):
                        yield name, _later(data, used)
                    last = log.tests[-1] if len(log.tests) > tests else None
                if log.changed():  # the tests did not judge the agent's work alone
                    line = "The two tries were not compared."
                else:
                    result = last.result if last is not None else None
                    taken, line = better(log.before(failed.command), failed.result, result, last is None or last.ended_well)
        if runner._aborted:
            taken, line = False, "The second try was stopped."
    except GeneratorExit:
        closed = True  # nobody hears the line
        raise
    finally:
        if not taken:
            try:
                log.put_back()
            except Exception as exc:
                stuck = exc
        theirs = log.changed() if stuck is not None else []
        log.let_go(keep=stuck is not None and (closed or not theirs))
    if stuck is None:
        line += " The second was taken." if taken else " The first was kept."
    elif theirs:
        rest = ", the others as the second try left them" if len(log.now) > len(set(theirs)) else ""
        line += f" {_names(theirs)} changed meanwhile, so KVDeck set nothing back: {_names(theirs)} as changed{rest}."
    else:
        line += f" The first could not be brought back ({_reason(stuck)}), so all files stand as the second left them."
        line += " A notice offers to try that again." if kernel.auto_persist else ""
    if log.left:
        line += f" {_names(log.left)} changed while a command ran."
    keep = second if taken else first
    out = _both(first, second) if second is not None else dict(first)
    out.update({k: keep[k] for k in _HOW_IT_ENDED})
    if not taken and stuck is None:
        toolbox.mutated_paths_since_last_test.clear()
        toolbox.mutated_paths_since_last_test.update(first["unverified_edits"])
    out["unverified_edits"] = sorted(toolbox.mutated_paths_since_last_test)
    out.update(aborted=runner._aborted, ok=not runner._aborted, final_text=f"{keep['final_text']}\n\n{line}")
    out["second_try"] = {
        "kept": "neither" if stuck is not None else "second" if taken else "first", "line": line,
        **{name: {"passed": r.passed, "failed": r.failed} for name, r in (("first", failed.result), ("second", result)) if r is not None},
    }
    yield "token", {"delta": f"\n\n{line}", "round": out["rounds"]}

    yield "done", out

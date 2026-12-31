"""What an agent throws away that was not its own work, because nobody told it.

"Take your change back" is often done with `git checkout -- FILE`. That is right for a file that stood as in the last commit before the agent's
first edit. If the person had changed it and not committed yet, their lines go too, and nothing says so: Git has never seen them. In a comparison
with a real model on December 28, 2026 this happened in 5 of 216 tries, all 5 in one task, which was tried six times.
KVDeck has the text from before the agent's first edit for Undo. So the agent hears behind the command which lines were not its own, and puts them
back (`after`). If it does not, the person reads at the end what is gone.

The other way to lose them: the agent looks at `git diff`, sees its own work and that of the person as one, and tidies up "a stray comment". So behind
its first `git diff` after an edit it hears what was there before it, and which such lines its own edits have taken out (`not_yours`).

Only told, nothing is written or refused here: a person may have asked to lose all changes. Seen are files that such a command brought back to the
last commit, and new files that it took away. What is on another branch or in a stash is not gone, and nothing is said of it. Not seen: a git command in a script, what the person has written after the agent's first edit, and
files that are hidden from models.
"""
from __future__ import annotations

import difflib
import hashlib
import os
import re
from typing import Any, Callable, Collection, Iterable, Mapping, Optional

from kvlink import git_safe
from kvlink.shown_name import shown_name
from kvlink.studio import undo_marks
from kvlink.studio.agent_runs import _files_of

_GOES_BACK = re.compile(r"\bgit\b[^;&|\n]*\s(?:checkout|restore|reset|clean|switch)\b")
_LOOKS = re.compile(r"\bgit\b[^;&|\n]*\sdiff\b")
MOST = 6000  # letters of the lines that are shown to the model, of all files together, about a page of code: to copy more by hand is where a model slips. Undo has it all
LOOKED_BACK = 20  # places that HEAD had last (its reflog): a branch that the agent leaves, and commits that it has made


def _lines(data: Optional[bytes]) -> Optional[list[str]]:
    return [] if data is None else None if b"\0" in data[:4096] else data.decode("utf-8", "replace").replace("\r\n", "\n").splitlines()


def _gone(was: Optional[bytes], commit: Optional[bytes]) -> Optional[str]:
    """The lines that stood there and that the commit does not have, with what is around them. Empty: there are none. None: it is no text."""
    old, new = _lines(commit), _lines(was)
    if old is None or new is None:
        return None if was != commit else ""
    return "\n".join(line for line in list(difflib.unified_diff(old, new, lineterm="", n=2))[2:])


class ThrownAway:
    def __init__(self, kernel: Any) -> None:
        self._kernel = kernel
        self._said: set[tuple[str, str]] = set()  # once for each request is enough
        self._gone: dict[str, Optional[bytes]] = {}  # file -> its text right after the command. As long as it stands so, nothing was put back

    def _before_the_agent(self, run: Any) -> dict[str, Optional[bytes]]:
        """Each file that this conversation has changed, as it was before its first change that still stands."""
        k = self._kernel
        with k._lock:
            turns = (k.threads.get(run.thread_id) or {}).get("turns") or ()
            runs = {run.id, *((t.get("receipt") or {}).get("run") for t in turns)}
            out: dict[str, Optional[bytes]] = {}
            for step in k.undo_stack:
                if step.get("run") in runs and not step["reverted"] and not step["revert"].get("late"):
                    for name, data in k._files_before(step).items():
                        out.setdefault(name, data)
        return out

    def _taken_out_by_the_person(self, name: str, new: set[str], stood: Optional[bytes]) -> bool:
        """None of these lines stood there any more, and they went between two steps of the agent. If a step of the agent took them out, the person
        still misses them: in 2 of 48 tries (December 28, 2026) its first edit had left out a remark, and `git checkout` came much later."""
        k = self._kernel
        if not new or stood is None or new & {*(_lines(stood) or ())}:
            return False
        with k._lock:
            steps = [(k._files_before(e).get(name), _files_of(e)[name]) for e in k.undo_stack if not e["reverted"] and e.get("run") and name in _files_of(e) and not e["revert"].get("late")]
        for (was, wrote), then in zip(steps, [*(text for text, _ in steps[1:]), stood]):
            if new & {*(_lines(was) or ())} and not new & {*(_lines(then) or ())}:
                return undo_marks.mark(then) != wrote
        return False

    def _now(self, name: str) -> Optional[bytes]:
        try:
            return (self._kernel.workspace_root / name).read_bytes()
        except OSError:
            return None

    def _in_a_commit(self, before: Mapping[str, Optional[bytes]]) -> set[str]:
        """The files of which nothing is lost, because Git has it: `git checkout main` changes files too, and what stood there is on the other branch.
        Either a commit where HEAD was before, or a stash, has the same text. Or, where the agent has committed on the way, each line that differs from
        the last commit is known from one: a new line stands in it, a missing one is missing there too. What a person took out and did not commit is not."""
        root = self._kernel.workspace_root
        places: list[str] = []
        for ref, most in (("HEAD", LOOKED_BACK), ("refs/stash", 3)):  # it stops at the first that is not there, and has written those before it
            got = git_safe.run(root, "rev-parse", ref, *(f"{ref}@{{{n}}}" for n in range(1, most)), timeout=5).stdout.decode("ascii", "replace").split()
            places += [at for at in got if re.fullmatch(r"[0-9a-f]{40,64}", at)]
            if not places:
                return set()
        names = [name for name in before if "\n" not in name]
        places = list(dict.fromkeys(places))
        asks = "".join(f"{at}:./{name}\n" for name in names for at in places).encode("utf-8", "surrogateescape")
        found = git_safe.run(root, "cat-file", "--batch-check", data=asks, timeout=20).stdout.splitlines()
        if len(found) != len(names) * len(places):
            return set()
        ids = [row.split()[0].decode() if row.split()[1:2] == [b"blob"] else "" for row in found]
        blobs = {name: ids[n * len(places):(n + 1) * len(places)] for n, name in enumerate(names)}
        out = {name for name in names if self._id(before[name], blobs[name]) in blobs[name]}
        rest = {name: was for name in names if name not in out and (was := _lines(before[name])) is not None}
        texts = self._texts_of(dict.fromkeys(at for name in rest for at in blobs[name] if at))
        for name, was in rest.items():
            had = [{*lines} for at in dict.fromkeys(blobs[name]) if at and (lines := texts.get(at)) is not None]
            last = texts.get(blobs[name][0]) or []  # the first place is where HEAD is now
            new, gone = {line for line in was if line.strip()} - {*last}, {line for line in last if line.strip()} - {*was}
            if (new or gone) and new <= set().union(*had) and all(any(line not in lines for lines in had) for line in gone):
                out.add(name)
        return out

    @staticmethod
    def _id(data: Optional[bytes], like: Collection[str]) -> Optional[str]:
        """The name that Git gives this text."""
        whole = b"blob %d\0" % len(data or b"") + (data or b"")
        return None if data is None else (hashlib.sha256 if any(len(at) == 64 for at in like) else hashlib.sha1)(whole).hexdigest()

    def _texts_of(self, ids: Collection[str]) -> dict[str, Optional[list[str]]]:
        rest = git_safe.run(self._kernel.workspace_root, "cat-file", "--batch", data="".join(f"{at}\n" for at in ids).encode(), timeout=20).stdout if ids else b""
        out: dict[str, Optional[list[str]]] = {}
        while rest:
            head, _, rest = rest.partition(b"\n")
            size = int(head.split()[2])
            out[head.split()[0].decode()], rest = _lines(rest[:size]), rest[size + 1:]
        return out

    def after(self, command: str, run: Any, touched: Collection[str], stood: Callable[[str], Optional[bytes]]) -> str:
        """For the model, behind the result of the command. `touched`: the files that it has changed or taken away. `stood`: the text of one right before it.
        Empty: nothing of others is gone."""
        if run is None or not touched or not _GOES_BACK.search(command):
            return ""
        root, before, parts, left, room = self._kernel.workspace_root, self._before_the_agent(run), [], [], MOST
        before = {name: before[name] for name in sorted(touched) if before.get(name) is not None}
        kept = self._in_a_commit(before) if before else ()
        for name in before:
            if name in kept:
                continue
            got = git_safe.run(root, "cat-file", "blob", f"HEAD:./{name}", timeout=5)
            commit = got.stdout if got.returncode == 0 else None
            now = self._now(name)
            if _lines(now) != _lines(commit) or _lines(now) is None and now != commit or now is None and commit is not None:
                continue  # it does not stand as in the commit, so this was something else
            lines = _gone(before[name], commit)
            if lines == "":
                continue
            if lines and self._taken_out_by_the_person(name, {line[1:] for line in lines.splitlines() if line[:1] == "+" and line[1:].strip()}, stood(name)):
                continue
            if not self._kernel.model_may_see(name, content=(before[name] or b"").decode("utf-8", "replace")):
                continue
            self._gone[name] = now
            shown = lines and len(lines) <= room and not self._kernel._cuts.touches(self._kernel._cut_path(name))  # else a passage that the person has cut out would come back
            if shown:
                room -= len(lines)
                parts.append(f"{shown_name(name)}:\n{lines}")
            else:
                left.append(name)
        if left:
            parts.append(f"{_names(left)}: they cannot be shown here. Tell the person that Undo of this answer has them")
        if not parts:
            return ""
        return ("This command has also thrown away changes that are not yours: they were there before your first edit, and no commit has them.\n"
                + "\n".join(parts) + "\nPut exactly these lines (+) back now, and nothing of your own, unless the person has asked to lose them too. Say in your answer what you have put back.")

    def not_yours(self, command: str, run: Any) -> str:
        """For the model, behind a `git diff`: what of it was there before its first edit. Empty: all of it is its own, or it has changed nothing."""
        if run is None or not _LOOKS.search(command) or not (before := self._before_the_agent(run)):
            return ""
        root, k, parts = self._kernel.workspace_root, self._kernel, []
        got = git_safe.run(root, "diff", "--name-only", "--relative", "-z", "HEAD", timeout=5)
        names = [os.fsdecode(name) for name in got.stdout.split(b"\0") if name] if got.returncode == 0 else []
        kept = self._in_a_commit({name: before[name] for name in names if before.get(name) is not None})
        room, more, out = MOST, 0, []
        with k._lock:  # its edits of which the steps are with another KVDeck, the page for instance: without them the agent's own work would count as the person's
            turns = list((k.threads.get(run.thread_id) or {}).get("turns") or ())
        own = {str((e.get("arguments") or {}).get("path")) for t in turns for e in (t.get("receipt") or {}).get("tool_events") or () if e.get("ok") and e.get("tool") in ("edit_file", "write_file")}
        for name in names:
            if name in kept or name not in before and name in own:
                continue
            if name not in before:
                lines: Optional[str] = "all of it"
            else:
                blob = git_safe.run(root, "cat-file", "blob", f"HEAD:./{name}", timeout=5)
                lines = _gone(before[name], blob.stdout if blob.returncode == 0 else None)
                if lines == "":
                    continue
                stands = set(_lines(self._now(name)) or ())
                if lines and (new := [line[1:] for line in lines.splitlines() if line[:1] == "+"]) and not stands & {line for line in new if line.strip()}:
                    # The agent has worked on these, perhaps as it was asked to. If it takes its change back by hand it does not know that they were there
                    if (name, "out") in self._said or self._taken_out_by_the_person(name, {line for line in new if line.strip()}, self._now(name)):
                        continue
                    self._said.add((name, "out"))
                    if len(lines) <= room and not k._cuts.touches(k._cut_path(name)) and k.model_may_see(name, content=(before[name] or b"").decode("utf-8", "replace")):
                        room -= len(lines)
                        out.append(f"{shown_name(name)}:\n{lines}")
                    continue
                if not lines or len(lines) > room or k._cuts.touches(k._cut_path(name)):
                    lines = "a part of it"
            if (name, lines) in self._said or not k.model_may_see(name):
                continue
            self._said.add((name, lines))
            part = f"{shown_name(name)}:{chr(10) if chr(10) in lines else ' '}{lines}"
            if len(part) > room:
                more += 1
                continue
            room -= len(part)
            parts.append(part)
        took = ("Your own edits have taken out or changed lines (+) that were there before your first edit and that no commit has. "
                "That may be right. But if you take your change back, they belong there again:\n" + "\n".join(out)) if out else ""
        if not parts:
            return took
        return ("Not all of these changes are yours. These were there before your first edit, and no commit has them:\n" + "\n".join(parts) + (f"\nand {more} more files that you have not changed or only in part" if more else "")
                + "\nLeave them as they are, also when you take your own change back, unless the person asks for more." + (f"\n{took}" if took else ""))

    def left(self) -> list[str]:
        """The files in which nothing has been put back."""
        return [name for name, then in self._gone.items() if self._now(name) == then]

    def for_the_person(self) -> str:
        return f"({_names(self.left())}: a git command of the agent has also thrown away changes from before its work, which no commit has. Undo of this answer brings them back.)"


def _names(files: Iterable[str], most: int = 6) -> str:  # one or two lines of a window
    names = list(files)
    return ", ".join(map(shown_name, names[:most])) + (f" and {len(names) - most} more" if len(names) > most else "")

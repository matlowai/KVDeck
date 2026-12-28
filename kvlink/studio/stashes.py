"""What an agent has put into `git stash` and left there.

`git stash; python -m pytest; git stash pop` shows an agent whether a test failed before its change too. If the command is ended in between, the
repair lies in the stash and no longer in the files. In 195 runs on real commits our model used the stash in 46, and in 2 the finished repair was
still in it when the run ended (December 28, 2026). So the agent hears of a new stash right behind the command, and of one that is left before it
ends. KVDeck only reads git's own list. It never takes anything out of a stash, puts anything in, or deletes one.

Not seen: a stash in a repository in a folder below, unless the command says `cd FOLDER` or `git -C FOLDER`; and git's newer form of its list
(reftable). One that a script makes counts as nobody's, and the person can make one too while the agent works, so what is not clear is only spoken of.
"""
from __future__ import annotations

import os
import re
import shlex
from pathlib import Path
from typing import Callable, Iterator, Optional

_LEFT_RUNNING = re.compile(r"(?<![&>])&(?![&>])|\b(?:nohup|setsid)\b")
_WORD = r"(?:\"[^\"\n]*\"|'[^'\n]*'|[^\s;&|()\"']+)"
# `git stash`, `git -C app stash push`, `bash -c 'git stash'`: where a command begins. Not `ls test_stash.py`, and not what only looks or takes out.
_MAKES_ONE = re.compile(
    rf"(?:^|[;&|(\n`{{!]|\s-l?c\s+[\"']|\b(?:then|do|else|sudo|env|time|nohup|setsid|exec|timeout\s+(?:(?:-\S+|[A-Z]+|\d\S*)\s+)*\d\S*)\s)\s*(?:\w+={_WORD}?\s+)*(?:\S*/)?git\s+(?:-[Cc]\s*{_WORD}\s+|--?[\w-]+(?:={_WORD})?\s+)*"
    r"stash\b(?!\s+(?:list|show|pop|apply|drop|clear|branch|create)\b)")
_FOLDER = re.compile(rf"(?:^|[;&|(\n{{])\s*(?:cd|pushd)\s+(?:--\s+)?({_WORD})|\bgit\s+-C\s*({_WORD})")
_WANTED = re.compile(  # "stash my changes", "put it into the stash", "leg das in den Stash". Not "fix the stash command", "a stash that is empty"
    r"(?<!\bthe )(?<!\ba )(?<!\bthis )\bstash(?:e|en)?\s+(?:my|the|these|those|this|that|all|your|it|them|everything|what|changes|meine|die|das|alles)\b"
    r"|\b(?:into|on|in den|auf den)\s+(?:(?:a|the|my|git's)\s+)?(?:git\s+)?stash\b(?=\s*(?:[.,;:!?)`]|$|(?:and|then|for|please|und|bitte)\b))"
    r"|\b(?:do|run|make|use)\s+(?:a\s+)?`?git stash\b", re.I)


def _list_of(folder: Path) -> Optional[str]:
    """The file in which git keeps the list of stashes of the project that this folder is in, also below its top or in a worktree. It need not be there."""
    top = str(folder)
    try:
        while not os.path.lexists(own := os.path.join(top, ".git")):
            if top == (top := os.path.dirname(top)):
                return None
        if not os.path.isdir(own):  # a worktree or a submodule
            own = os.path.join(top, Path(own).read_text(encoding="utf-8", errors="replace").partition(":")[2].strip())
            if os.path.isfile(shared := os.path.join(own, "commondir")):
                own = os.path.join(own, Path(shared).read_text(encoding="utf-8", errors="replace").strip())
        return os.path.normpath(os.path.join(own, "logs", "refs", "stash"))
    except OSError:
        return None


def _marks(place: Optional[str]) -> list[str]:
    try:
        lines = Path(place).read_bytes().splitlines() if place else []
    except (OSError, ValueError):  # ValueError: a file of git that names the place is full of zeros
        return []
    return [parts[1].decode("ascii", "replace") for line in reversed(lines) if len(parts := line.split(b" ", 2)) == 3]


def there(folder: Path) -> list[str]:
    """The marks of the stashes, the newest first, as `git stash list` counts them. Each line of git's list is "OLD NEW Name <mail> time\ttext"."""
    return _marks(_list_of(folder))


def wanted(request: str) -> bool:
    """Whether the person seems to have asked for a stash. Words can deceive ("do not stash"), so it only saves a question to the model."""
    return _WANTED.search(request) is not None


class Stashes:
    """Those that came while one agent worked, and which of them its commands have made. `others`: whether another agent works in this project now."""

    def __init__(self, root: Path, others: Callable[[], bool] = lambda: False) -> None:
        self._root, self._others = root, others
        self._places: dict[str, str] = {}  # each list that was looked at, with its folder as a command would name it. Empty: the project's own
        self._known: set[str] = set()  # those that were there at the last look
        self._mine: set[str] = set()
        self._later = False  # a `git stash` was left running, so one can come after it
        self.wanted = False  # the person seems to have asked for one, so the model is not asked at the end why it is there. The person hears of it all the same

    def _folders(self, command: str, stands_in: Optional[str]) -> Iterator[Path]:
        """Where this command may run git: the project's folder, where the terminal stands, and what is named in it, one `cd` behind the other."""
        yield self._root
        here = Path(stands_in) if stands_in else self._root
        yield here
        for m in _FOLDER.finditer(command):
            to = here / (m[1] or m[2]).strip("\"'")
            here = to if m[1] else here
            yield to

    def before(self, command: str = "", stands_in: Optional[str] = None) -> None:
        """Before each command, so that only what comes during it counts as new. `stands_in`: the folder of its terminal."""
        now = {mark for _, mark in self._all()}
        if self._later and not self._others():
            self._mine.update(now - self._known)
        self._known |= now
        for folder in self._folders(command, stands_in):
            if (place := _list_of(folder)) and place not in self._places:
                name = os.path.relpath(folder, self._root)
                self._places[place] = "" if name == "." else name
                self._known.update(_marks(place))

    def _all(self) -> list[tuple[str, str]]:
        """(its name as `git stash pop` takes it, behind it the folder if it is not the project's; its mark)."""
        return [(f"stash@{{{n}}}{f' in {where}' if where else ''}", mark) for place, where in self._places.items() for n, mark in enumerate(_marks(place))]

    def after(self, command: str, still_runs: bool = False) -> str:
        """For the model, behind the result of a command that has left one more than there was. Empty: there is none. `still_runs`: in a terminal."""
        named = _MAKES_ONE.search(command) is not None
        self._later |= named and (still_runs or _LEFT_RUNNING.search(command) is not None)
        now = self._all()
        new = {mark for _, mark in now} - self._known
        self._known |= new
        if not new:
            return ""
        at = [name for name, mark in now if mark in new]
        if named or self._later and not self._others():
            self._mine |= new
        if not named:
            return f"While this ran, something was put into git's stash: {', '.join(at)}. If this command did it, take it out before you go on. If not, leave it alone."
        if still_runs:
            return f"Changes lie in git's stash now: {', '.join(at)}. They may not be in the files until what still runs takes them out again. See that it does."
        return f"This command has left changes in git's stash: {', '.join(at)}. They may not be in the files now: look with `git status`. {self._take_out(at)}"

    def _take_out(self, at: list[str]) -> str:
        whose = "Another agent works in this project too, so look first with `git stash show -p` whether they are yours. " if self._others() else ""
        return f"{whose}If they are missing there, take them out with {_pops(at)}, unless the person has asked for a stash."

    def _left(self) -> list[str]:
        return [name for name, mark in self._all() if mark in self._mine] if self._mine else []

    def left(self) -> str:
        """The names of those that a command of this agent has made and that are still there."""
        return ", ".join(self._left())

    def ask(self) -> str:
        """For the model that wants to end."""
        return (
            f"[HARNESS CHECKPOINT] Changes that a command of yours put into git's stash are still there: {self.left()}. They may not be in the files now: look with `git status`. "
            f"{self._take_out(self._left())} If the files hold these changes already, leave the stash and say so. "
            "Your answer above stays as it is: add only how it stands now, in one or two sentences."
        )

    def for_the_person(self) -> str:
        return (
            f"(What the agent put into git's stash is still there: {self.left()}. If changes are missing in the files, "
            f"you get them back in the project's folder with {_pops(self._left())}.)"
        )


def _pop(name: str) -> str:
    mark, _, where = name.partition(" in ")
    return f"`git {f'-C {shlex.quote(where)} ' if where else ''}stash pop {mark}`"


def _pops(names: list[str]) -> str:
    """One command for each, the oldest first: the numbers of the others stay as they are."""
    return ", then ".join(map(_pop, reversed(names)))

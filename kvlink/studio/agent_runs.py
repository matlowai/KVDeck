"""One run of the coding agent, as the person meets it: what it changed, one Undo for all of it, and the yes that holds until it ends.

The steps of a run are ordinary steps of the undo list (`StudioKernel._push_undo`) with the name of the run in them. Everything
about what a run changed is read from there, so it is there wherever the undo list is.

A yes to a question that is only about reading hidden files lets the model read the files that it names until the run ends (`read_by_yes`). Commands
that only look and are written plainly (`reads_plainly`) need no question for these then; all others ask as before, also each line in a terminal of the agent, since a program can send a file away or write its text into another.

"Yes for this run" is a yes to commands, given by a click. It ends with the run, with Stop, or with a click. What it does not
With the setting "Commands of the coding agent" on auto, as it comes, each run of KVDeck's own agent begins with it. What it does not
cover is asked about as before (`asks_anyway`), and output that holds the text of a hidden file waits for the person (`shows_hidden`).
Neither sees through everything: a program can put a name together, or send a file away without printing it. That holds for every
command that a person says yes to.
"""
from __future__ import annotations

import contextlib
import copy
import glob
import os
import re
import stat
import subprocess
import time
import urllib.parse
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Mapping, Optional, Sequence

from kvlink import git_safe
from kvlink.folder_walk import in_built, walk_place
from kvlink.host_memory import total_ram_gib
from kvlink.project_python import surroundings
from kvlink.shown_name import shown_name
from kvlink.studio import one_line_programs, second_try, stopping, undo_marks
from kvlink.studio.file_tags import settled
from kvlink.studio.git_source import index_stamp
from kvlink.studio.hidden_output import ONLY_NAMES, CommandFiles, HiddenOutput, files_shown, in_last_commit
from kvlink.studio.key_texts import hides_keys
from kvlink.studio.mcp_connector import agents_folder, notices_folder
from kvlink.studio.ordinary_harm import SHOWS, harm, only_looks, reads_plainly, without_texts
from kvlink.studio.ran_on import UNSEEN, RanOn, grew
from kvlink.studio.runs_later import WHY
from kvlink.studio.told_of_undo import ToldOfUndo
from kvlink.studio.undo_shelf import NotKept, NotRestored

COMMAND = "term.run_command"
NOT_LOOKED_AT = "not looked at"  # a folder with files that nobody notes
OUTPUT = "term.read_output"  # may the model read what a command printed?
# How the lines of an output say from which file they are: a search in several files, a change that git shows, an error in Python.
_LINE_OF = [re.compile(p, re.M) for p in (r"^([^\n:]+?)[:-]\d+[:-]", r"^([^\n:]+):", r"^diff --git a/(.+) b/", r"^(?:\+\+\+|---) [ab]/(.+?)\t?$", r'^\s*File "(.+?)", line \d+')]
_READ_S = 2.0  # so long a command waits at most until the texts of a large project are noted


class Run:
    def __init__(self, thread_id: str) -> None:
        self.id = f"run_{uuid.uuid4().hex[:10]}"
        self.thread_id = thread_id
        self.yes = False
        self.auto = False  # it came with the setting, not with a click
        self.on_right_of = ""  # an outside agent whose right this yes is (`pilot_rights`). It has a line of its own on the page
        self.may_read: frozenset[str] = frozenset()  # hidden files that the person lets the model read in this run
        self.rules = ""  # those of the moment in which the person said so. With others it holds no more
        self.covered = 0  # commands that ran without a question
        self.gate: Any = None  # of a helper: asks the agent that started it (`pilots.Pilots`), before it writes and before it runs a command
        self.seen = False  # the line about it was closed
        self.stopped = False  # by the person. It can take a while until it ends
        self.not_back: list[str] = []  # what Undo cannot take back
        self.wrote = False  # to files, as far as Undo can take it back
        self.took_back = ""  # the Undo by which it took back an earlier answer (`take_back`)
        self.read: set[str] = set()  # files that it has read
        self.beside: set[str] = set()  # runs that were at work at the same time
        self.against: list[str] = []  # files that a command wrote although a rule forbids it to agents


class Texts:
    """What stands in the files of the project, so that what a command does to them can be taken back."""

    def __init__(self, root: Path) -> None:
        self.root = str(root)
        self._kept: dict[str, tuple[tuple[int, ...], bytes, int]] = {}

    def note(self, picture: Any, others: Iterable[Texts] = ()) -> None:
        """Before a command. Only files that changed since the last one are read, the small ones first. `others`: what they have of the same state is not read
        again, and lies in the memory once."""
        kept = {f: k for its in others for f, k in list(its._kept.items()) if f in picture and picture.whole.get(f) == k[0]}
        kept.update({f: k for f, k in self._kept.items() if picture.whole.get(f) == k[0]})
        used, until, most = sum(len(k[1]) for k in kept.values()), time.monotonic() + _READ_S, _room()
        for name in sorted((f for f in picture if f in picture.whole and f not in kept), key=lambda f: (in_built(f), picture[f][1])):  # and what is often made anew behind the rest
            size = picture[name][1]
            if used + size > most or time.monotonic() > until:
                break
            with contextlib.suppress(OSError):
                looked = time.time_ns()
                with open(os.path.join(self.root, name), "rb") as f:
                    st, data = os.fstat(f.fileno()), f.read()
                kept[name] = whole(st) if settled(max(st.st_mtime_ns, st.st_ctime_ns), looked) else (), data, stat.S_IMODE(st.st_mode)  # (): it is read again next time
                used += size
        self._kept = kept

    def get(self, name: str) -> Optional[tuple[bytes, int]]:
        found = self._kept.get(name)
        return None if found is None else found[1:]

    def forget(self, names: Collection[str]) -> None:
        self._kept = {f: k for f, k in self._kept.items() if f not in names}

    def hold(self, size: int, mark: str, but: Collection[str]) -> bool:
        """Whether a file with this text stood in the project before the command. `but`: files that do not count."""
        return any(len(k[1]) == size and second_try._mark(k[1]) == mark for f, k in self._kept.items() if f not in but)

    def shown(self, text: str, but: Collection[str]) -> bool:
        """Whether this stands in a file that models may see. `but`: files that do not count. Nor does what a bundler made: it writes keys of a hidden file into it."""
        return any(text.encode() in k[1] for f, k in self._kept.items() if f not in but and not in_built(f))


def whole(st: os.stat_result) -> tuple[int, ...]:
    """All that shows that a file changed, and which file it is. The first two as in the picture of the folder."""
    return st.st_mtime_ns, st.st_size, st.st_ctime_ns, st.st_mode, st.st_nlink, st.st_dev, st.st_ino


def differ(before: Any, after: Any) -> set[str]:
    """The names under which two pictures of the folder do not show the same."""
    out = before.other.keys() ^ after.other.keys() | {f for f, to in after.other.items() if before.other.get(f) != to}
    return out | before.whole.keys() - after.whole.keys() | {f for f, w in after.whole.items() if before.whole.get(f) != w}


def _room() -> int:
    """So much of the memory the texts for Undo may take: a tenth of what is free."""
    free = total_ram_gib(line_start="MemAvailable:")
    return 256 * 2**20 if free is None else int(free * 2**30 / 10)


def _files_of(step: Mapping[str, Any]) -> dict[str, str]:
    return step["revert"].get("wrote") or {} if step["kind"] in ("file_write", "multi_file_commit") else {}


def _late(step: Mapping[str, Any]) -> dict[str, str]:
    """The files of a step that changed only while a program of the agent ran on after its step, and that program: it or the person did it (`ran_on`)."""
    return step["revert"].get("late") or {}


def perhaps_the_persons(step: Mapping[str, Any]) -> dict[str, str]:
    """These, and those that the step itself had changed, and that changed once more in such a time (`late_too`)."""
    return {**_late(step), **(step["revert"].get("late_too") or {})}


def _not_by_commands(steps: Iterable[Mapping[str, Any]]) -> set[str]:
    """The files that one of these steps changed otherwise than by a command."""
    return {f for e in steps for f in {*_files_of(e)}.difference(e["revert"].get("command") or ())}


def _as_text(data: Optional[bytes]) -> Optional[str]:
    return None if data is None or b"\0" in data[:4096] else data.decode("utf-8", errors="replace")


IN_GIT = "what git itself keeps"  # among what Undo cannot take back, beside names of files


def _some(names: Collection[str], most: int = 2) -> str:
    named = [shown_name(n) for n in list(names)[:most]]
    return ", ".join(named) + (f" and {len(names) - most} more" if len(names) > most else "")


def _names_hidden(names: Sequence[str]) -> str:
    """With all of them: a yes gives them all."""
    if len(names) > 5:
        return f"It names {len(names)} files that are hidden from models: {all_names(names)}."
    return f"It names {all_names(names)}, which {'are' if len(names) > 1 else 'is'} hidden from models."


def all_names(names: Sequence[str]) -> str:
    *first, last = map(shown_name, names)
    return f"{', '.join(first)} and {last}" if first else last


def until_it_ends(names: Collection[str]) -> str:
    return f"A yes lets the model read {'them' if len(names) > 1 else 'it'} until this answer ends."


_IN_WORDS = re.compile(r"""-C\s+('[^']*'|"[^"]*"|\S+)""")
_GIT_IN = re.compile(r"""(?:^|\s)git((?:\s+(?:-C\s+(?:'[^']*'|"[^"]*"|\S+)|--no-pager))*)(?=\s|$)""")


class AgentRuns:
    def __init__(self, kernel: Any) -> None:
        self.kernel = kernel
        self.git_is_fine: set[str] = set()  # folders for which the person has said yes to what Git starts there (`git_starts`)
        self._output = HiddenOutput(kernel.workspace_root)
        self._now: dict[str, Run] = {}
        self._ended: dict[str, Run] = {}
        self._last: Optional[Run] = None
        self._in_git: dict[str, tuple[Any, bool]] = {}  # see `_is_in_git`
        self._back: Optional[dict[str, Any]] = None  # the steps that `undo` took back last. The texts are on the shelf (`undo_shelf`)
        self.told = ToldOfUndo(kernel, _files_of)
        self.ran_on = RanOn(self)

    # --- a run ---

    def begin(self, thread_id: str) -> Run:
        run = Run(thread_id)
        with self.kernel._lock:
            for other in self._now.values():
                other.beside.add(run.id)
                run.beside.add(other.id)
            self._now[run.id] = self._last = run
        self._keep(look=True)  # a file can be hidden since the last look, by a rules file written by hand
        return run

    def first_step(self, run_id: str) -> None:
        """A run writes to the files: the lines about the runs before it go, their steps stay. A question that changes nothing leaves them."""
        run = self._now.get(run_id)
        if run is None or run.wrote:
            return
        run.wrote = True
        if not run.took_back:  # else the person can still bring back what this very answer took back
            self._back = None
            self.kernel.shelf.say()
        for e in self.kernel.undo_stack:
            if e.get("run") and e["run"] not in run.beside:
                e["run_seen"] = True
        self._ended = {i: r for i, r in self._ended.items() if i in run.beside}

    def end(self, run: Run) -> None:
        self.ran_on.look([run.id])
        with self.kernel._lock:
            run.yes, run.may_read = False, frozenset()
            if self.what_changed(run.id):
                self._ended[run.id] = run
                if (steps := self._steps(run.id)) and (head := self._head()):
                    steps[-1]["head"] = head
            self._now.pop(run.id, None)
        self._name_them(run)
        self.kernel.terminals.end_idle(run=run.id)
        self.kernel.emit("state_sync", {"reason": "agent_run_ended", "run_id": run.id})

    def works(self) -> bool:
        return bool(self._now)

    def several(self) -> bool:
        return len(self._now) > 1

    def is_over(self, run: Optional[Run]) -> bool:
        return run is None or run.stopped or run.id not in self._now

    def current(self) -> Optional[Run]:
        """The run that this thread works for."""
        return self._now.get(getattr(self.kernel._doing, "run", ""))

    # --- yes for this run ---

    def say_yes(self, run_id: str) -> bool:
        """Called where a question is answered with yes, by the person."""
        run = self._now.get(run_id)
        if run is not None:
            run.yes, run.auto = True, False
        return run is not None

    def let_read(self, run_id: str | stopping.Answer, names: Collection[str], rules: str) -> None:
        """The person has said yes to a question that named these hidden files. `run_id`: or the answer, in the chat of the page, which has no runs.
        `rules`: `Guardrails.rules_now` from before that. It is not asked for here: the kernel's lock is held, and who changes a rule holds that of the rules."""
        if (run := self._now.get(run_id) if isinstance(run_id, str) else run_id) is not None:
            run.may_read, run.rules = frozenset(names).union(run.may_read if run.rules == rules else ()), rules

    def read_by_yes(self, run: Optional[Run | stopping.Answer]) -> frozenset[str]:
        """The hidden files that the person lets the model read until this run, or this answer in the chat, ends. None as soon as a rule has changed."""
        if run is None or not run.may_read or isinstance(run, Run) and self.is_over(run) or run.rules != self.kernel.guardrails.rules_now():
            return frozenset()
        return run.may_read

    def question(self, command: str, stays: bool = True) -> tuple[list[str], bool, str]:
        """For a question about this command: the hidden files whose text a yes gives, whether the command only reads them, so that the yes holds
        until the run ends, and why it is asked, with all of these names. `stays`: whether a yes in this run can hold for more than one command."""
        names = sorted(self.hidden_by_name(command))
        why = self.asks_anyway(command, names)  # what else there is: that it sends work away, or a hidden file that is no file here any more
        if not names:
            return [], False, why
        if stays and not why and self._only_reads(command):
            return names, True, f"{_names_hidden(names)} {until_it_ends(names)}"
        return names, False, f"{why} {_names_hidden(names)}".lstrip()

    def _only_reads(self, command: str) -> bool:
        """`reads_plainly`, and the programs are not some that lie in the project itself, as in `.venv/bin`: an agent can have written those."""
        if not reads_plainly(command):
            return False
        root, inside = os.path.realpath(self.kernel.workspace_root), lambda p: f"{p}/".startswith(f"{root}/")
        folders = {f for _, _, places in self._files.pieces(command) for f in places}  # an entry of PATH that is empty or relative counts from where it runs
        places = {os.path.normpath(os.path.join(root, f, d)) for d in surroundings(self.kernel.workspace_root).get("PATH", "").split(os.pathsep) for f in folders}
        return not any(os.path.lexists(os.path.join(d, p)) for d in places if inside(d) or inside(os.path.realpath(d)) for p in (*SHOWS, "bash", "sh"))

    def git_starts(self, command: str) -> str:
        """The folder in which Git, if this command asks it to show something, can start a program that the project itself brings along: one that its settings name, or
        a hook. A folder that came with an archive can hold such, but a filter for notebooks is one too: a yes holds for the folder until KVDeck ends.
        Empty: none. It costs about 70 ms, so it is asked only where commands need a yes."""
        plain = re.sub(r"\\\n", "", command)
        plain = re.sub(r"\d?>&\d", " ", re.sub(r"\\(\w)", r"\1", re.sub(r"""(['"])([\w./~+-]*)\1""", r"\2", plain)))  # `"git"`, `docs/"r"`, `g\it`, `cd r 2>&1`
        plain = re.sub(r"(?:\$PWD|\$\{PWD\}|~\+)(?=/)", ".", plain)
        there: dict[str, None] = {}
        for part, _, folders in self._files.pieces(plain):
            if not (m := _GIT_IN.search(part)):
                continue
            for to in _IN_WORDS.findall(m[1]):  # `git -C docs/r status`
                folders = [os.path.join(f, os.path.expanduser(to.strip("'\""))) for f in folders]
            there.update(dict.fromkeys(folders))
        root = self.kernel.workspace_root
        found = [g for f in there for g in (sorted(glob.glob(f, root_dir=root)) if re.search(r"[*?\[]", f) else [f])]
        names = {shown_name(name) if (name := os.path.normpath(f)) != "." else "this project": f for f in found}
        return next((name for name, f in names.items() if name not in self.git_is_fine and git_safe.starts_programs(root / f)), "")

    def begin_with_yes(self, run: Run) -> None:
        run.yes = run.auto = True

    def is_open(self, run: Run) -> bool:
        """Whether commands of this run need no question now. The setting counts at once."""
        return run.yes and not (run.auto and self.kernel.config_store.get("agent_commands") != "auto")

    def ask_again(self, run_id: str = "", reading: bool = False) -> dict[str, Any]:
        """`reading`: only the yes to read hidden files ends. The one to commands goes on, also where the setting gave it."""
        if reading:
            with self.kernel._lock:
                for run in self._now.values():
                    if run_id in ("", run.id):
                        run.may_read = frozenset()
            self.kernel.guardrails.record_audit("approval_resolve", "human", COMMAND, "deny", "Yes to read hidden files taken back")
            self.kernel.emit("state_sync", {"reason": "agent_run_asks_again", "run_id": run_id})
            return {"ok": True}
        with self.kernel._lock:
            asked = [run for run in self._now.values() if run_id in ("", run.id)]
            for run in asked:
                run.yes, run.may_read = False, frozenset()
        for who in {run.on_right_of for run in asked if run.on_right_of}:  # else the next command would have the same yes again
            with contextlib.suppress(KeyError, ValueError):  # it has left meanwhile
                self.kernel.pilots.choose(who, "asks")
        self.kernel.guardrails.record_audit("approval_resolve", "human", COMMAND, "deny", "Yes for this run taken back")
        self.kernel.emit("state_sync", {"reason": "agent_run_asks_again", "run_id": run_id})
        return {"ok": True}

    def yes_now(self) -> list[dict[str, Any]]:
        """For the page: each yes of the person that holds now. With `reads`: the hidden files that the model may read until the run ends."""
        rules = self.kernel.guardrails.rules_now() if any(r.may_read for r in list(self._now.values())) else ""  # not under our lock, see `let_read`
        with self.kernel._lock:
            runs = [r for r in self._now.values() if not r.on_right_of]
            return [{"run_id": r.id, "thread_id": r.thread_id, "commands": r.covered} for r in runs if r.yes and not r.auto] + [
                {"run_id": r.id, "thread_id": r.thread_id, "reads": [shown_name(n) for n in sorted(r.may_read)]} for r in runs if r.may_read and r.rules == rules]

    def covers(self, run: Optional[Run], command: str, own_shell: bool = False) -> bool:
        """Whether this command runs without a question: the person said yes for the run, or has the setting on auto, or it only looks.
        `own_shell`: it is typed into a terminal of the agent, where `cat` can be something else by now. A yes to read holds for one line there."""
        if run is None or stopping.stopped() or run.id not in self._now:
            return False
        looks = run.gate is None and not run.on_right_of and not self.is_open(run) and only_looks(command) and not self.git_starts(command)
        if not (looks or self.is_open(run)) or self.asks_anyway(command, self.read_by_yes(run) if not own_shell and self._only_reads(command) else ()):
            return False
        with self.kernel._lock:
            if not (looks or self.is_open(run)) or run.id not in self._now:
                return False
            run.covered += 1
        why = "It only looks" if not self.is_open(run) else "Commands of the coding agent: auto" if run.auto else "Yes for this run"
        self.kernel.guardrails.record_audit("approval_resolve", "human", COMMAND, "allow", why, {"run_id": run.id, "command": command[:2000]})
        self.kernel.emit("state_sync", {"reason": "agent_run_command", "run_id": run.id})
        return True

    def asks_anyway(self, command: str, may_read: Collection[str] = ()) -> str:
        """Why a yes for the run does not cover this command: it names or takes away a hidden file, it writes where a rule keeps agents
        from it, it sends work to others, it reaches for KVDeck itself, where the rights of agents are kept, or it does harm that Undo does not reach.
        `may_read`: hidden files that are no reason."""
        g, root = self.kernel.guardrails, self.kernel.workspace_root
        command = without_texts(command)
        plain = re.sub(r"\d*>&[\d-]", " ", re.sub(r"\\\n", "", command))
        while (less := _SAID.sub(r"\1text", plain)) != plain:
            plain = less
        if _TO_A_SHELL.search(plain) and _SENDS.search(plain):  # `echo 'git push' | sh`
            return "It sends work to others, and Undo does not reach that."
        if any(_posts_away(piece) for piece in _IN_ONE_PIECE.findall(_with_texts(plain)) if _POSTS.match(piece.lstrip())):  # `curl "https://a.example/?b=1&c=2" -d @file`
            return "It sends work to others, and Undo does not reach that."
        if any(port in _ports() for port in _HERE.findall(plain)):
            return "It talks to KVDeck itself, where you choose what an agent may do."
        for part, then, folders in self._files.pieces(one_line_programs.in_one_piece(_LEFT_OUT.sub(" ", plain))):
            words = part.split()
            first = os.path.basename(words[0].strip("'\"")) if words else ""
            only_names = first in ONLY_NAMES and not (then.startswith("|") and then != "||") and not re.search(r"\$\(|`|<\(", part)
            runs = part if first not in _READERS or first in ("git", "python", "python3", "node", "pytest", "find") else "".join(re.findall(r"(?:\$\(|`|<\().*", part))  # `echo $(git push)`
            if not only_names and (_SENDS.search(runs) or _to_far_away(runs) or _posts_away(runs)):
                return "It sends work to others, and Undo does not reach that."
            if not (only_names and ">" not in part) and self._names_our_own(part, folders):
                return "It names a place where KVDeck keeps its own things, such as the rights of agents."
            if cleans := re.search(r"\bgit\s(?:.*\s)?clean(\s.*)", part):
                also_ignored = re.search(r"\s-[a-zA-Z]*[xX]", cleans[1])
                really = re.search(r"\s(?:-[a-zA-Z]*f|--force\b)", cleans[1]) and not re.search(r"\s(?:-[a-zA-Z]*n|--dry-run\b)", cleans[1])
                for folder in self._files.in_project(folders) if also_ignored or really else ():
                    if one := self._files.first_hidden_in(folder) if also_ignored else self._hidden_unknown_to_git(folder):
                        return f"It deletes {shown_name(one)}, which is hidden from models."
            only_reads = first in _READERS and not re.search(r"\s-(?:delete|exec|i\b|-in-place)", part)
            if first in ("python", "python3", "node") and one_line_programs.writes(part):
                only_reads = False
            if first in ("sed", "awk"):  # `-i` stands also in `-ni`, and `w` writes a file
                only_reads = not re.search(r"\s-(?:[a-zA-Z]*i|-in-place)|(?:[\s\d/;{'\"$])w\s", part)
            takes_away = first in ("rm", "mv") or re.search(r"\s-delete\b|\bgit\s+(?:rm|mv)\s(?!.*--cached)", part)
            for sign, raw, found in self._files.named(_writes_into(part, first), folders):
                if only_names and not sign:
                    continue
                if found is None:  # the rest would run without anybody having looked
                    return f"{shown_name(raw)} names too many files to look at each of them first."
                for rel in found:
                    if rel == "." or rel in may_read:
                        continue
                    mode, why = g.evaluate_path_mode(rel)[:2]
                    if mode == "deny" or g.is_locked_path(rel) or os.path.isfile(root / rel) and not self.kernel.model_may_see(rel):
                        return _names_hidden([rel])
                    if takes_away and os.path.isdir(root / rel) and (inside := self._files.first_hidden_in(rel)):
                        return f"It takes away {shown_name(inside)}, which is hidden from models."
                    if not sign and why.startswith("Default mode") and re.fullmatch(r"['\"]?[\w-]+['\"]?", raw) and not os.path.lexists(root / rel):
                        continue  # `npm test`: a word, and nobody has written a rule about it
                    if mode != "rw" and (sign or not only_reads):
                        pattern = raw.strip("'\"") if re.search(r"[*?\[{]", raw) else ""  # the name of the file stands nowhere then
                        how = f"{shown_name(pattern)} in it also fits {shown_name(rel)}" if pattern else f"It names {shown_name(rel)}"
                        return f"{how}, and there agents have to ask{', because it runs by itself later' if why == WHY else ''}."
        return harm(command, root)

    def _hidden_unknown_to_git(self, folder: str) -> str:
        """The first hidden file that `git clean -f` takes away: Git does not know it and does not ignore it."""
        with contextlib.suppress(OSError, ValueError, subprocess.SubprocessError):
            place = self.kernel.workspace_root / folder
            got = git_safe.run(place, "ls-files", "-z", "--others", "--exclude-standard", timeout=5)
            if got.returncode == 0:
                names = [os.path.normpath(f"{folder}/{os.fsdecode(n)}").replace(os.sep, "/") for n in got.stdout.split(b"\0") if n]
                with self.kernel.guardrails.one_look():
                    return next((n for n in names if not self.kernel.model_may_see(n)), "")
        return self._files.first_hidden_in(folder)

    def _names_our_own(self, part: str, folders: Sequence[str]) -> bool:
        """Whether this piece of a command names the folder where KVDeck keeps the rights of agents and the texts for Undo, or something in it."""
        root = self.kernel.workspace_root
        own = {os.path.realpath(p) for p in (agents_folder().parent, self.kernel.state_dir)}
        own = {p for p in own if not os.path.realpath(root).startswith(p + os.sep) and p != os.path.realpath(root)}
        for _, _, name in self._files.words(re.sub(r"\$(?:HOME\b|\{HOME\})", "~", part), folders):
            with contextlib.suppress(OSError, ValueError):
                if any(os.path.commonpath([os.path.realpath(os.path.join(root, f, os.path.expanduser(name))), p]) == p for f in folders for p in own):
                    return True
        return False

    @property
    def _files(self) -> CommandFiles:
        from kvlink.studio.coding_tools import _SCAN_SKIP_DIRS

        k = self.kernel
        return CommandFiles(k.workspace_root, k.guardrails, k.model_may_see, _SCAN_SKIP_DIRS)

    def hidden_named(self, command: str) -> list[str]:
        """The files hidden from models whose text this command can bring out, as far as its words show it."""
        return self._files.hidden_named(command, hides_keys(self.kernel))

    def without_hidden_lines(self, command: str, output: str, hidden: Collection[str]) -> str:
        """The output of a search without its lines from these hidden files, and with one line that says so."""
        folders = [f for _, _, places in self._files.pieces(command) for f in places] if hidden else ()
        return self._output.without_lines(command, output, hidden, folders)[0]

    def without_changes(self, command: str, output: str, may_have: Collection[str]) -> str:
        """What git shows without the changes of hidden files, except `may_have`. What stood in them once is not known by its text."""
        return self._output.without_changes(output, command, self._files, may_have)

    def shows_hidden(self, output: str, hidden: Iterable[str], texts: Texts, run: Optional[Run], command: str = "", hides_keys: bool = False, keys_out: bool = False,
                     headings: bool = True) -> list[str]:
        """The hidden files whose text is in this output. What this run wrote into a file that models may see does not make it open. `headings`: as in `HiddenOutput.shown`."""
        own = {f for e in self._steps(run.id) for f in _files_of(e)} | {*run.not_back} if run is not None else set()

        def stands_open(lines: Collection[str]) -> set[str]:
            found = {t for t in lines if texts.shown(t, own)}
            left = set(lines) - found
            return found | (in_last_commit(self.kernel.workspace_root, {f for f in own - set(hidden) if not in_built(f)}, left) if left and own else set())

        return self._output.shown(output, sorted(hidden), stands_open, command, self._files, hides_keys, keys_out, headings)

    def hidden_by_name(self, command: str) -> set[str]:
        """The hidden files that a command names itself: a yes to it is one to their text."""
        named = self.named(command)
        with self.kernel.guardrails.one_look():
            return {n for n in named if not self.kernel.model_may_see(n)}

    def named(self, command: str) -> set[str]:
        """The files of the project that a command names itself."""
        files = self._files
        return {n for part, _, folders in files.pieces(re.sub(r"\\\n", "", command)) for _, _, found in files.named(part, folders) for n in found or ()
                if os.path.isfile(self.kernel.workspace_root / n)}

    def named_in_output(self, command: str, printed: str) -> set[str]:
        """The files of the project of which an output says that lines of it are from there (`_LINE_OF`)."""
        names, root = {n for form in _LINE_OF for n in form.findall(printed)}, self.kernel.workspace_root
        folders = {".", *(f for _, _, places in self._files.pieces(command) for f in places)} if names else ()
        found = {os.path.normpath(os.path.join(f, n)).replace(os.sep, "/") for n in names for f in folders if os.path.isfile(root / f / n)}
        return self.kernel.in_the_project(found)

    def files_shown(self, command: str, printed: str, there: Collection[str]) -> set[str]:
        """The files whose text a command has shown the model. `there`: those that models may see."""
        return files_shown(command, printed, self._files, there)

    # --- what a command did to the files ---

    def note_command(self, command: str, texts: Texts, before: Any, after: Any, began: int, steps: Mapping[str, dict[str, Any]], newer: Collection[str], run: Optional[Run], git: bool,
                     own: Mapping[str, tuple[Optional[bytes], tuple[int, ...]]] = {}, names: Mapping[str, str] = {},
                     found: Mapping[str, str] = {}, late: str = "") -> None:
        """After a command: what it changed, made and deleted is one step of the undo list.

        `began`: when it began (ns). `steps`: files whose change goes with an earlier step, and that step. `newer`: files that belong to the step
        of another command meanwhile. `git`: git keeps something else now than before. `own`: what KVDeck itself wrote meanwhile (the person's saves,
        Undo), the text and `whole` of it. That is what stood there before the command: if it stands there still, the command did nothing to it.
        `names`: {name now: name before the command} of files that the person renamed meanwhile.
        `found`: {name before the command: mark of what stood there when KVDeck wrote first}. If the command had changed that already, no step has its
        text from before the command, and the person finds it in "Kept by Undo".

        Undo deletes what is made here and writes over what is changed here. So a file goes into the step only if it is sure that the
        command wrote it. All others are named (`left`): links and what lies behind them, hidden files, files that are older than the
        command and were not in the project (moved in from outside, or from a folder that is not looked at), and those that do not fit.
        And if a text is gone that Undo cannot bring back, whatever commands made may be its only copy, moved or packed. Then all of that stays.

        `late`: this is not about the command, but about the time after it, while this program of it ran on. The person may have done what changed, so
        the step says that of its files, and nothing that somebody else may have done counts against the run or its other steps.
        """
        k, root = self.kernel, self.kernel.workspace_root
        before, own = self._with_own(self._renamed_since(before, names), after, own)
        text_of = lambda f: texts.get(names.get(f, f)) if f not in own else None if own[f][0] is None else (own[f][0], stat.S_IMODE(own[f][1][3]))  # noqa: E731
        files, wrote, rights, left, made = [], {}, {}, [], {}
        gone, touched, room = False, [], _room()
        numbers: Optional[tuple[dict[tuple[int, ...], str], set[tuple[int, ...]]]] = None  # of the files from before the command: whose it was, and of those that are still there
        by_commands = {f for e in k.undo_stack if not e["reverted"] for f in e["revert"].get("command") or ()}  # Undo takes these away too
        new = differ(before, after)
        for name in sorted(new.union(f for f in own if any(f in seen for seen in (before, after, before.hidden, after.hidden, before.other, after.other)))):
            was, now = before.whole.get(name), after.whole.get(name)
            if name in newer or was == now and name not in own and before.other.get(name) == after.other.get(name):
                continue
            if name not in before and name not in before.hidden and name not in before.other and before.end is not None and walk_place(name) > before.end:
                continue  # it may have been there all along
            if name in before.other or name in after.other:
                if name.endswith("/") and (name not in before.other or os.path.lexists(root / name)):
                    continue  # an empty folder that is new, or not empty any more
                left.append(name)
                gone = gone or was is not None or before.other.get(name) == NOT_LOOKED_AT
                continue
            if name in before.hidden or name in after.hidden and name not in before:
                same = was is not None and now is not None and (was[:2], was[5:]) == (now[:2], now[5:])
                if not same or was[3] != now[3]:
                    left.append(name)
                gone = gone or was is not None and not same and not (late and now is not None)  # the person edits `.env` while a server runs
                continue
            if run is not None and not late and k.guardrails.evaluate_path_mode(name)[0] in ("ro", "deny"):
                run.against.append(name)
            kept = text_of(name) if was is not None else None
            if was is not None and kept is None:
                if now is None or (was[:2], was[5:]) != (now[:2], now[5:]):
                    gone = True
                elif was[3] == now[3]:
                    continue  # only a link to it is new
                left.append(name)
                continue
            mark = undo_marks.mark_now(k, name) if now is not None else ""
            same = kept is not None and mark == second_try._mark(kept[0])
            if kept is not None:
                rights[name] = kept[1]
            if same and was[3] == now[3]:
                continue
            if now is not None and not same:
                if numbers is None:
                    numbers = {w[5:]: f for f, w in before.whole.items()}, {w[5:] for f, w in after.whole.items() if f in before.whole and w[4] == 1 and w[6]}
                renamed = text_of(numbers[0].get(now[5:], ""))
                from_outside = settled(now[0], began) and not (renamed and second_try._mark(renamed[0]) == mark) and not texts.hold(now[1], mark, by_commands)
                if " " in mark or now[1] > room or from_outside or was is None and now[5:] in numbers[1]:
                    left.append(name)
                    gone = gone or was is not None
                    continue
                made[name] = mark
            touched.append(name)
            if name not in steps:
                files.append({"path": name, "previous_bytes": kept and kept[0]})
                wrote[name] = mark
        if gone:
            left += made
            files = [f for f in files if f["path"] not in made]
            wrote = {f: m for f, m in wrote.items() if f not in made}
            left += self._all_stay(run) if not late else []
        with k._lock:
            for name in touched:
                if name in steps and name not in left:
                    rev = steps[name]["revert"]
                    rev["command"] = sorted({*(rev.get("command") or ()), name})
                    if name in rights:
                        rev.setdefault("rights", {}).setdefault(name, rights[name])
                    if late and name not in _late(steps[name]):
                        rev["late_too"] = {**(rev.get("late_too") or {}), name: late}
        k.command_belongs_to({f: e for f, e in steps.items() if f not in left})
        if files:
            gone_to = {m: f for f, m in made.items() if f in wrote}
            moved = {f["path"]: gone_to[m] for f in files if not wrote[f["path"]] and (m := undo_marks.mark(f["previous_bytes"])) in gone_to}
            k._push_undo("multi_file_commit", f"Command {' '.join(command.split())[:60]}{', after its step: by it or by you' if late else ''}",
                         {"files": files, "wrote": wrote, "rights": {f: m for f, m in rights.items() if f in wrote}, "command": list(wrote), **({"moved": moved} if moved else {}),
                          **({"late": dict.fromkeys(wrote, late)} if late else {})})
        held = {f["path"] for f in files}
        over = {name: kept for name in new & before.whole.keys() if name not in held and before.whole[name] != after.whole.get(name) and (kept := text_of(name)) is not None
                and undo_marks.mark_now(k, name) != undo_marks.mark(kept[0]) and not grew(root / name, kept)}  # of a log nothing is gone: else each step would put the whole of it there
        lost = {name: kept for name, mark in found.items() if (kept := texts.get(name)) is not None and undo_marks.mark(kept[0]) != mark}
        left += lost
        over.update(lost)
        if over:  # no step has these texts, so Undo will not bring them back. The person can
            k.shelf.add(f"Command {' '.join(command.split())[:60]}", over)
        if run is not None:
            if late:
                with k._lock:
                    if left and (its := self._steps(run.id)):
                        its[-1]["late_left"] = {**(its[-1].get("late_left") or {}), **dict.fromkeys(left, late)}
                left = []
            if git:
                left.append(IN_GIT)
            run.not_back += [f for f in dict.fromkeys(left) if f not in run.not_back]
            self._name_them(run)

    @staticmethod
    def _renamed_since(before: Any, names: Mapping[str, str]) -> Any:
        """The picture from before a command as if these files had had their names of now."""
        if not names:
            return before
        out = copy.copy(before)
        out.hidden, out.whole, out.other = dict(before.hidden), dict(before.whole), dict(before.other)
        for d, was in ((out, before), (out.hidden, before.hidden), (out.whole, before.whole), (out.other, before.other)):
            for old in names.values():
                d.pop(old, None)
            d.update({new: was[old] for new, old in names.items() if old in was})
        return out

    def _with_own(self, before: Any, after: Any, own: Mapping[str, tuple[Optional[bytes], tuple[int, ...]]]) -> tuple[Any, dict[str, tuple[Optional[bytes], tuple[int, ...]]]]:
        """The picture from before a command as if KVDeck had written its files just before that, and those of them that count."""
        k = self.kernel
        own = {f: w for f, w in own.items() if f in before.whole or f in after.whole or not os.path.lexists(k.workspace_root / f)}  # else nobody looks at its place
        if not own:
            return before, own
        out = copy.copy(before)
        out.hidden, out.whole, out.other = dict(before.hidden), dict(before.whole), {f: to for f, to in before.other.items() if f not in own}
        for f, (data, state) in own.items():
            hidden = f in before.hidden or f in after.hidden or f not in before and f not in after and not k.model_may_see(f)
            for d in (out, out.hidden, out.whole):
                d.pop(f, None)
            if data is not None:
                out.whole[f] = state
                (out.hidden if hidden else out)[f] = state[:2]
        return out, own

    def _all_stay(self, run: Optional[Run]) -> list[str]:
        """A text is gone that Undo cannot bring back. What earlier commands made may be the only copy, so Undo leaves it."""
        out = []
        with self.kernel._lock:
            for e in self.kernel.undo_stack:
                its = e["revert"].get("wrote") or {}
                for name in e["revert"].get("command") or () if not e["reverted"] else ():
                    if its.get(name):
                        its[name] = undo_marks.STAYS
                        out += [name] if run is not None and e.get("run") == run.id else []
        return out

    def _name_them(self, run: Run) -> None:
        """What Undo cannot take back is kept with the last step, so that it is also known after a restart."""
        with self.kernel._lock:
            steps = self._steps(run.id)
            if steps and run.not_back:
                steps[-1]["left"] = list(run.not_back)
        self._keep()

    def _left(self, run_id: str) -> list[str]:
        with self.kernel._lock:
            run = self._ended.get(run_id) or self._now.get(run_id)
            return list(dict.fromkeys([*(run.not_back if run else ()), *(f for e in self._steps(run_id) for f in e.get("left") or ())]))

    def _keep(self, look: bool = False) -> None:
        """The undo list on disk, if there is one, hears what changed in the steps."""
        kept = getattr(self.kernel, "undo_kept", None)
        if kept is not None:
            kept.keep(look)

    # --- what a run changed, and Undo for all of it ---

    def _steps(self, run_id: str) -> list[dict[str, Any]]:
        """`run_id`: one run, or several with "+" between them."""
        runs = run_id.split("+")
        return [e for e in self.kernel.undo_stack if e.get("run") in runs and not e["reverted"]]

    def _newest(self) -> str:
        return next((e["run"] for e in reversed(self.kernel.undo_stack) if e.get("run")), "")

    def _changes(self, run_id: str, late: bool = False) -> tuple[dict[str, tuple[Optional[bytes], str, Optional[int]]], list[str]]:
        """Each file of the run: what stood there before it, the mark of what the run left there, its rights. And the files where somebody else
        wrote in between: to set those back would take that away too. A file that the person kept while the run was at work begins there.
        `late`: with what a program of the run or the person did (`ran_on`), as if the program had done it. Without it that is somebody else's: a
        file begins behind it, and one that the run had changed before that is among those with something in between."""
        out: dict[str, tuple[Optional[bytes], str, Optional[int]]] = {}
        broken: set[str] = set()
        for e in self._steps(run_id):
            broken.update(e.get("left") or ())
            wrote, rights = _files_of(e), e["revert"].get("rights") or {}
            if not wrote:
                continue
            for name, data in self.kernel._files_before(e).items():
                if name in (e.get("run_kept") or ()):
                    out.pop(name, None)
                    broken.discard(name)
                elif not late and name in _late(e) and name not in out:
                    continue
                elif name in out:
                    if not late and name in perhaps_the_persons(e):
                        broken.add(name)
                    if second_try._mark(data) != out[name][1]:
                        broken.add(name)
                    out[name] = out[name][0], wrote.get(name, ""), rights.get(name) if out[name][2] is None else out[name][2]
                else:
                    out[name] = data, wrote.get(name, ""), rights.get(name)
                    if not late and name in perhaps_the_persons(e):
                        broken.add(name)
        return out, sorted(broken & out.keys())

    # --- what a program of a run or the person did after a step (`ran_on`) ---

    def late_files(self, run_id: str) -> dict[str, tuple[str, str]]:
        """Those that Undo leaves for this reason and could take back: what happened to each, and during which program. Not one that somebody has changed
        since, that stands as it did before, or that a program made and Git ignores."""
        with self.kernel._lock:
            if not (during := {f: name for e in self._steps(run_id) for f, name in perhaps_the_persons(e).items()}):
                return {}  # nearly always
            files, broken = self._changes(run_id, late=True)
            during = {f: name for f, name in during.items() if f in files and f not in broken}
            there = {f: undo_marks.mark_now(self.kernel, f) for f in during}
            begins: dict[str, Optional[bytes]] = {}
            for e in reversed(self._steps(run_id)):
                begins.update({f: d for f, d in self.kernel._files_before(e).items() if f in _late(e)})
            by_agent = {f for e in self._steps(run_id) for f in _files_of(e) if not there.get(f, "-")} - {f for f, e in self.kernel._newest_steps().items() if f in perhaps_the_persons(e)}  # it is gone, and its last step did that
            out = {f: (("made" if begins.get(f, b"") is None else "changed") if there[f] or f in by_agent else "deleted", name) for f, name in during.items()
                   if files[f][1] == there[f] != undo_marks.mark(files[f][0])}
        ignored = self._not_of_the_project([f if out[f][0] == "made" else "" for f in out])
        return {f: out[f] for f, aside in zip(list(out), ignored) if not aside}

    def would_go(self, run_id: str, late: bool = False) -> tuple[set[str], str]:
        """The files that a press on "Undo all of it" takes as things stand, or with `late` one on "Take that back too", and why others stay."""
        only = self.late_files(run_id) if late else None
        if late and not only:
            return set(), ""
        res = self._take_back(run_id, only, {}, None, late, asks=True)
        return {*res.get("back", ())}, res.get("text", "")

    def late_text(self, run_id: str, all_of_them: bool = True) -> str:
        """What the person has to know to decide. Empty: there is nothing of that kind. `all_of_them`: with the name of each file, because the press that
        this stands beside takes each. Nobody may lose sight of one: they can have worked on it for hours."""
        if not (late := self.late_files(run_id)):
            return ""
        with self.kernel._lock:
            beyond = {f for e in self._steps(run_id) for f in e.get("late_left") or ()} - late.keys()
        named = lambda names: _some(names) if not all_of_them else all_names(names) if len(names) <= 5 else f"{len(names)} files ({all_names(names)})"  # noqa: E731  # as in `_names_hidden`
        done = [f"{named(names)} {'was' if len(names) == 1 else 'were'} {what}" for what in ("changed", "made", "deleted") if (names := [f for f, (how, _) in late.items() if how == what])]
        programs = ", ".join(f"\u201c{name}\u201d" for name in dict.fromkeys(name for _, name in late.values()))
        said = f"While {programs} ran on after its step, {' and '.join([', '.join(done[:-1]), done[-1]] if done[1:] else done)}, by that program or by you: KVDeck cannot tell."
        return said + (f" {_some(sorted(beyond))} changed then too, and Undo does not reach that." if beyond else "")

    def late_state(self, run_id: str) -> str:
        """Stands for these files with what is in them now. A press on a line that tells of them holds for that and for nothing that came later."""
        now = {f: undo_marks.mark_now(self.kernel, f) for f in self.late_files(run_id)}
        return undo_marks.mark(repr(sorted(now.items())).encode())[:16] if now else ""

    def undo_late(self, run_id: str, told: str) -> dict[str, Any]:
        """The person takes these back too. `told`: the `late_state` of the line that they have read."""
        if told != self.late_state(run_id):
            self.ran_on.look(run_id.split("+"))
            self.kernel.emit("state_sync", {"reason": "ran_on", "run_id": run_id})
            return {"ok": False, "code": "CHANGED_SINCE", "error": "More has changed since this line was written, so nothing was taken back. It says now what there is."}
        return self.undo(run_id, [*self.late_files(run_id)], late=True)

    # --- file by file: the person looks at each and keeps it, or takes it back ---

    def _waiting(self) -> dict[str, str]:
        """Files that agents changed and the person has not kept, and the runs that did it since the file was kept last."""
        out: dict[str, list[str]] = {}
        for e in self.kernel.undo_stack:
            if e.get("run") and not e["reverted"]:
                for f in _files_of(e):
                    if f in (e.get("run_kept") or ()):
                        out.pop(f, None)
                    elif e["run"] not in out.setdefault(f, []):
                        out[f].append(e["run"])
        return {f: "+".join(runs) for f, runs in out.items()}

    def waiting(self) -> dict[str, Any]:
        """For the person: these files, with what is new in them. `read`: what the last run has read besides."""
        k, rows = self.kernel, []
        with k._lock:
            waiting = self._waiting()
            for runs in dict.fromkeys(waiting.values()):
                (files, broken), steps = self._changes(runs, late=True), self._steps(runs)
                late = {f: name for e in steps for f, name in perhaps_the_persons(e).items()}
                moved = {new: old for e in steps for old, new in (e["revert"].get("moved") or {}).items() if old in files}  # not one that was kept
                for f in (f for f in files if waiting.get(f) == runs):
                    was, mark, _ = files[f]
                    there = undo_marks.mark_now(k, f)
                    if undo_marks.mark(was) == there or not there and f in moved.values():
                        continue  # it has its old text again, or stands in the list under its new name
                    before, now = _as_text(files.get(moved.get(f, f), (was,))[0]), self._on_disk(f)
                    old, new = Counter((before or "").splitlines()), Counter((now or "").splitlines())
                    held = "It may be the only copy of a text that is gone." if mark == undo_marks.STAYS else "Somebody changed it since." if there != mark or f in broken else ""
                    rows.append({"path": f, "was": moved.get(f, ""), "new": was is None and f not in moved, "gone": not there, "held": held,
                                 **({"late": f"It changed while \u201c{late[f]}\u201d ran on after its step, by that program or by you.", "mark": there} if f in late and not held else {}),
                                 "command": all(f in (e["revert"].get("command") or ()) for e in steps if f in _files_of(e)), "added": (new - old).total(), "removed": (old - new).total(), "ts": max(e["ts"] for e in steps if f in _files_of(e))})
            for r, aside in zip(rows, self._not_of_the_project([r["path"] if r["new"] and r["command"] else "" for r in rows])):
                if aside:
                    r["aside"] = True
            read = sorted(self._last.read - {r["path"] for r in rows}) if self._last is not None else []
            return {"ok": True, "files": sorted(rows, key=lambda r: -r["ts"]), "read": read, "works": bool(self._now)}

    def _not_of_the_project(self, names: Sequence[str]) -> list[bool]:
        """For each file that a command made: does Git ignore it? The store of a test tool, a build: nobody looks at those one by one. "": not asked."""
        ignored = self.kernel._git_ignored_paths() if any(names) else frozenset()
        return [bool(n) and git_safe.is_ignored(n, ignored) for n in names]

    def before_and_now(self, name: str) -> tuple[Optional[str], Optional[str]]:
        """A waiting file as it was before the agent, and as it is on the disk. None: there is no such file, or it is no text."""
        with self.kernel._lock:
            runs = self._waiting().get(name, "")
            files = self._changes(runs, late=True)[0]
            moved = next((old for e in self._steps(runs) for old, new in (e["revert"].get("moved") or {}).items() if new == name and old in files), name)
            return _as_text(files.get(moved, (None,))[0]), self._on_disk(name)

    def _on_disk(self, name: str) -> Optional[str]:
        try:
            return _as_text(self.kernel.guardrails.check_file_access(name, op="read", actor="human")[0].read_bytes())
        except (OSError, PermissionError):
            return None

    def left_it_so(self, name: str) -> bool:
        """What stands on the disk is what the last step of an agent left there, or what taking that step back has put there."""
        with self.kernel._lock:
            step = next((e for e in reversed(self.kernel.undo_stack) if e.get("run") and name in _files_of(e)), None)
            if step is None or name in perhaps_the_persons(step):
                return False
            left = undo_marks.mark(self.kernel._files_before(step).get(name)) if step["reverted"] else _files_of(step)[name]
            return left == undo_marks.mark_now(self.kernel, name)

    def keep_files(self, names: Collection[str]) -> dict[str, Any]:
        """The person has looked at these changes and keeps them. They can still be taken back step by step."""
        with self.kernel._lock:
            names = self._with_moves(names)
            for e in self.kernel.undo_stack:
                if e.get("run") and not e["reverted"] and (its := _files_of(e).keys() & names):
                    e["run_kept"] = sorted({*(e.get("run_kept") or ()), *its})
            done = {e["run"] for e in self.kernel.undo_stack if e.get("run")} - {r for runs in self._waiting().values() for r in runs.split("+")}
            for run_id in done & {*self._ended, *(e["run"] for e in self.kernel.undo_stack if e.get("run") and not e.get("run_seen"))}:
                self.seen(run_id)  # the line above the page has nothing left to ask
        self._keep()
        self.kernel.emit("state_sync", {"reason": "kept_changes"})
        return {"ok": True}

    def undo_files(self, names: Collection[str], late: Mapping[str, str] = {}) -> dict[str, Any]:
        """Take back what agents did to these files since the person kept them last. `late`: those of which the list has said that perhaps the person did some
        of it, each with the `mark` that stood there. Of others what came late stays, or the file does."""
        with self.kernel._lock:
            chosen = self._with_moves(f for f, mark in late.items() if undo_marks.mark_now(self.kernel, f) == mark)
            waiting, names = self._waiting(), self._with_moves(names)
            groups: dict[tuple[str, bool], set[str]] = {}
            for f in names & waiting.keys():
                groups.setdefault((waiting[f], f in chosen), set()).add(f)
            if not groups:
                return {"ok": False, "code": "NOTHING", "error": "There is nothing to take back."}
        all_said = [self.undo(runs, only, late=its) for (runs, its), only in groups.items()]  # not under the lock, see `undo`
        ok = any(r["ok"] for r in all_said)
        text = " ".join(r.get("text") or r.get("error") or "" for r in all_said)
        return {"ok": ok, "text": text} if ok else {"ok": False, "code": all_said[0]["code"], "error": text}

    def _with_moves(self, names: Collection[str]) -> set[str]:
        """A file that was moved is one change under two names."""
        pairs = [pair for e in self.kernel.undo_stack if e.get("run") for pair in (e["revert"].get("moved") or {}).items()]
        return {*names, *(f for pair in pairs if {*pair} & {*names} for f in pair)}

    def _as_before(self, files: Mapping[str, tuple[Optional[bytes], str, Optional[int]]], rights: Mapping[str, Optional[int]]) -> set[str]:
        """Files that stand again as they were before the run: a build wrote them, and the agent, Git or the person put them back."""
        return {f for f, (was, _, mode) in files.items()
                if undo_marks.mark(was) == undo_marks.mark_now(self.kernel, f) and (mode is None or rights.get(f, mode) == mode)}

    def put_back(self, run: Optional[Run]) -> set[str]:
        with self.kernel._lock:
            files = self._changes(run.id)[0] if run is not None else {}
            return self._as_before(files, self._rights(files))

    def what_changed(self, run_id: str, aside: bool = True, hears: Optional[Callable[[str], bool]] = None) -> str:
        """One line for the person. Empty if the run changed nothing. Without `aside`: nothing of what a command made and Git ignores.
        `hears`: for an agent, which files it may be told of. The others are left out."""
        with self.kernel._lock:
            files, _ = self._changes(run_id)
            run = self._ended.get(run_id) or self._now.get(run_id)
            left, now = sorted(self._left(run_id), key=lambda f: not f.startswith(UNSEEN)), self._rights(files)
            same = self._as_before(files, now)  # looks at every file, so once
            files = {f: row for f, row in files.items() if f not in same}
        new = [f for f, (was, mark, _) in files.items() if was is None and mark]
        against = list(run.against) if run else []
        if hears is not None:
            files, left, against = {f: row for f, row in files.items() if hears(f)}, [f for f in left if f == IN_GIT or f.startswith(UNSEEN) or hears(f)], [f for f in against if hears(f)]
            new = [f for f in new if f in files]
        if not aside:
            out = self._aside(files)
            new, files = [f for f in new if f not in out], {f: row for f, row in files.items() if f not in out}
        gone = [f for f, (was, mark, _) in files.items() if was is not None and not mark]
        changed = [f for f, (was, mark, mode) in files.items() if was is not None and mark and (second_try._mark(was) != mark or mode is not None and now.get(f, mode) != mode)]
        by_text = {files[n][1]: n for n in new}
        moved = {f: by_text[mark] for f in gone if (mark := second_try._mark(files[f][0])) in by_text}
        new, gone = [f for f in new if f not in moved.values()], [f for f in gone if f not in moved]
        parts = [f"{verb} {_some(names)}" for verb, names in (
            ("changed", changed), ("made", new), ("moved", [f"{a} to {b}" for a, b in moved.items()]), ("deleted", gone)) if names]
        if not parts and not left:
            return ""
        said = f"The agent {', '.join(parts[:-1])}{' and ' if len(parts) > 1 else ''}{parts[-1]}." if parts else "The agent ran commands."
        if against:
            said += f" A command wrote {_some(against)}, where a rule of yours keeps agents out."
        if left:
            said += f" Undo cannot take back {_some(left)}."
        return said

    def _aside(self, files: Collection[str]) -> set[str]:
        """Those of these files that a command made and Git ignores."""
        with self.kernel._lock:
            waiting = self._waiting()
            besides, first = {r: _not_by_commands(self._steps(r)) for r in {*waiting.values()}}, {r: self._changes(r)[0] for r in {*waiting.values()}}
        made = [f for f in files if (r := waiting.get(f)) and f in first[r] and first[r][f][0] is None and f not in besides[r]]  # there was none before agents came
        return {f for f, is_out in zip(made, self._not_of_the_project(made)) if is_out}

    def beyond_undo(self, run_id: str, left: Optional[Collection[str]] = None) -> list[str]:
        """What this run did that Undo does not reach, without a name: "git", and "files" if Git does not ignore them. For its receipt: where no step
        was made, as by `git commit`, nothing else says it later."""
        left = self._left(run_id) if left is None else left
        names = [n.rstrip("/") for n in left if n != IN_GIT]
        return [what for what, so in (("git", IN_GIT in left), ("files", not all(self._not_of_the_project(names)))) if so]

    def files_that_count(self, run_id: str) -> set[str]:
        """What this run changed, the person has not kept, and is not as before again. Without what a command made and Git ignores."""
        with self.kernel._lock:
            files, _ = self._changes(run_id)
            files = files.keys() - self._as_before(files, self._rights(files))
        return files - self._aside(files)

    def notices(self) -> list[dict[str, str]]:
        """The line after a run, until it is closed, taken back or followed by a run that changes files. After two runs at once there are two, the newest first.
        `whole`: the page must not cut it short, since the button takes each file that stands in it."""
        out = []
        with self.kernel._lock:
            back = self.kernel.shelf.lines()
            for undo, text in back:
                out.append({"text": text, "button": "Bring it back", "call": f"/api/studio/agent/changes/again?run={urllib.parse.quote(undo)}",
                            "close": f"/api/studio/agent/changes/seen?run={urllib.parse.quote(undo)}", "list": True, "quiet": True})
            done = {undo for undo, _ in back} | ({self._back["run"]} if self._back else set())
            if self._now:
                return out
            for run_id in dict.fromkeys([*(e["run"] for e in reversed(self.kernel.undo_stack) if e.get("run")), *reversed(self._ended)]):
                ended = self._ended.get(run_id)
                if any(e.get("run_seen") for e in self._steps(run_id)) or ended is not None and ended.seen:
                    continue
                text, late = self.what_changed(run_id, aside=False) if run_id not in done else "", self.late_text(run_id, all_of_them=False)
                files, broken = self._changes(run_id) if text else ({}, ())
                if late and files.keys() <= {*broken}:
                    text, files = "", {}  # nothing is left that Undo could take without the word of the person
                if (text or late) and not self._is_in_git(run_id):
                    what = "undo" if text and files else "seen"
                    if late or any(perhaps_the_persons(e) for e in self._steps(run_id)):  # rare. Only a press that takes something is offered: else one that can do nothing would stand there for ever, and the other never come
                        goes, why = self.would_go(run_id) if files else (set(), "")
                        if not goes:
                            goes, but = self.would_go(run_id, late=True)
                            what, text, late = "undo_late" if goes else "seen", f"{text} {why}".strip(), f"{self.late_text(run_id)} {but}".strip()
                    said = " ".join(filter(None, [text, late, "\u201cUndo all of it\u201d leaves that as it is." if late and what == "undo" else ""]))
                    address = "/api/studio/agent/changes/{}?run=" + run_id + (f"&told={self.late_state(run_id)}" if what == "undo_late" else "")
                    button = {"undo": "Undo all of it", "undo_late": "Take that back too", "seen": "OK"}[what]
                    out.append({"text": said, "button": button, "call": address.format(what), "close": address.format("seen"), "quiet": True, **({"whole": True} if what == "undo_late" else {})})
        return out

    def _head(self) -> str:
        """The commit that is checked out."""
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            got = git_safe.run(self.kernel.workspace_root, "rev-parse", "--verify", "-q", "HEAD", timeout=3)
            return got.stdout.decode().strip() if got.returncode == 0 else ""
        return ""

    def _is_in_git(self, run_id: str) -> bool:
        """Whether the line after a run is out of date: the person has committed what the run left, or is on a branch that does not have it.
        The steps stay in the undo list.
        Git is asked only if its index or one of these files has changed."""
        head = next((e["head"] for e in reversed(self._steps(run_id)) if e.get("head")), "")  # "": the run is of an earlier version
        stamp = index_stamp(str(self.kernel.workspace_root))
        if stamp is None:
            return False
        files = {f: mark for f, (_, mark, _) in self._changes(run_id, late=True)[0].items()}
        now = {f: undo_marks.mark_now(self.kernel, f) for f in files}
        key = stamp, tuple(sorted(now.items()))
        if self._in_git.get(run_id, (None,))[0] != key:
            self._in_git[run_id] = key, bool(files) and self._look_in_git(head, files, {f: m for f, m in files.items() if now[f] == m})
        return self._in_git[run_id][1]

    def _look_in_git(self, head: str, files: Collection[str], there: Mapping[str, str]) -> bool:
        """`head`: the commit at the end of the run. `files`: all of the run. `there`: those that are as it left them, and their marks."""
        root, gone = self.kernel.workspace_root, [f for f, mark in there.items() if not mark]
        if there and (not head or self._head() in ("", head)):
            return False
        with contextlib.suppress(OSError, ValueError, subprocess.SubprocessError):
            names = [f":(literal){f}" for f in there or files]
            for at in range(0, len(names), 200):  # a command line has a longest length
                got = git_safe.run(root, "status", "--porcelain", "-z", "--untracked-files=all", "--ignored", "--", *names[at : at + 200], timeout=5)
                if got.returncode or got.stdout:
                    return False
            for f in gone:  # a file that Git never had is not in it because it is gone
                if git_safe.run(root, "cat-file", "-e", f"{head}:./{f}", timeout=3).returncode:
                    return False
            return True
        return False

    def seen(self, run_id: str) -> dict[str, Any]:
        with self.kernel._lock:
            if any(undo == run_id for undo, _ in self.kernel.shelf.lines()):
                self.kernel.shelf.say()
            for e in self.kernel.undo_stack:
                if e.get("run") == run_id:
                    e["run_seen"] = True
            if run_id in self._ended:
                self._ended[run_id].seen = True
        self._keep()
        return {"ok": True}

    def undo(self, run_id: str, only: Optional[Collection[str]] = None, doer: Optional[Run] = None, late: bool = False) -> dict[str, Any]:
        """Take back what this run did to the files. A file that somebody changed since, or in between, stays as it is and is named.
        `run_id`: see `_steps`. `only`: these files; without it all that the person has not kept. `doer`: a later run of the agent does it
        (`take_back`), and not the person. `late`: see `_changes`. The person has chosen it."""
        if not late:  # else only what the person was told of
            self.ran_on.look(run_id.split("+"))
        back: dict[str, Optional[bytes]] = {}
        res = self._take_back(run_id, only, back, doer, late)
        if back:
            self._show(back, "undo:agent_run")  # not under the lock: the loaded files are stored again, and the page would wait as long as the server reads
        return res

    def _take_back(self, run_id: str, only: Optional[Collection[str]], back: dict[str, Optional[bytes]], doer: Optional[Run], late: bool = False, asks: bool = False) -> dict[str, Any]:
        """`undo`, without what the page and the loaded files show. `back` gets what stands in the files now. `asks`: see `_undo`."""
        from kvlink.studio.kernel import RevisionConflictError

        k = self.kernel
        with k._lock:
            if self._now.keys() & {*run_id.split("+")}:
                return {"ok": False, "code": "STILL_RUNS", "error": "The agent is still at work. Stop it first."}
            files, broken = self._changes(run_id, late)
            own_steps = [e for e in self._steps(run_id) if _files_of(e)]
            rest = files.keys() - only if only is not None else ()
            command = {f for e in own_steps for f in e["revert"].get("command") or ()}
            copies = {f for f, (_, mark, _) in files.items() if mark == undo_marks.STAYS}
            large, room = set(), _room()  # what is taken back is held, for "Bring it back"
            for f in sorted(files.keys() - copies, key=self._size):
                room -= self._size(f)
                large.update([f] if room < 0 else [])
            unkept, why = set(), ""
            with k.guardrails.one_look():
                closed = {f for f in files if f in broken or self._closed(f)}
            while True:
                try:
                    return self._undo(run_id, files, own_steps, command, closed, copies, large, unkept, why, back, rest, doer, late, asks)
                except NotKept as e:  # without these, then. That can hold up others too
                    unkept, why = unkept | set(e.files), e.why
                except RevisionConflictError as e:
                    return {"ok": False, "code": "CHANGED_SINCE", "error": f"{shown_name(e.path)} changed in this moment. Nothing was taken back."}
                except NotRestored as e:
                    return {"ok": False, "code": "NOT_POSSIBLE", "half": True, "error": str(e)}
                except OSError as e:
                    return {"ok": False, "code": "NOT_POSSIBLE", "error": f"A file could not be written ({e.strerror}). Nothing was taken back."}

    def _undo(self, run_id: str, files: dict[str, tuple[Optional[bytes], str, Optional[int]]], own_steps: list[dict[str, Any]], command: set[str],
              closed: set[str], copies: set[str], large: set[str], unkept: set[str], why: str, now_there: dict[str, Optional[bytes]],
              rest: Collection[str] = (), doer: Optional[Run] = None, late: bool = False, asks: bool = False) -> dict[str, Any]:
        """`closed`, `copies`, `large`, `unkept`: files that stay, each for its reason. `rest`: files that nobody wants back.
        `now_there` gets what it put into the files. `asks`: only which files would go, and in words why others would not."""
        k = self.kernel
        kept_in = {e["id"]: {*(e.get("run_kept") or ())} for e in own_steps}
        stands = {e["id"]: {*(_late(e) if not late else ())} for e in own_steps}  # stays in its step, with the text from before it
        # What stood there before a late change is not gone, and nothing has to stay as its only copy. But what a later step of the agent moved away or wrote over
        # is, and it can be the text of the person. With `late` they have read the name of each file, and all that goes is kept.
        safe = {e["id"]: {*perhaps_the_persons(e)} if not late else {*rest}.union(*map(perhaps_the_persons, own_steps)) for e in own_steps}
        undo = f"{run_id} {time.time_ns()}" if rest or late or any(kept_in.values()) or any(stands.values()) else run_id  # a second Undo of the same run is one of its own, with its own "Bring it back"
        with k._lock:
            copies = set(copies)
            stay = closed | copies | large | unkept | {*rest}
            more = {""}
            while more:  # what stays can be the reason why another has to
                going = {f for f, (was, _, _) in files.items() if was is None and f not in stay}
                now = {f: undo_marks.mark_now(k, f, going) for f in files}
                already = {f for f, (was, mark, _) in files.items() if now[f] == undo_marks.mark(was) != mark} - stay  # an Undo that was broken off did it, or the person
                more = {f for f in files if now[f] != files[f][1]} - stay - already
                if not more:
                    old = {f"{e['id']} {f}": (d, _files_of(e).get(f, "")) for e in own_steps for f, d in k._files_before(e).items() if f in (stay | kept_in[e["id"]]) - safe[e["id"]]
                           and undo_marks.mark_now(k, f) != undo_marks.mark(d)}  # it has its old text again (`git checkout`), so nothing of it is gone
                    # What stood in a file before the run may have been packed or copied before the run changed it, not later.
                    changed = max((i for i, e in enumerate(own_steps) for f, d in k._files_before(e).items() if d and f in (stay | kept_in[e["id"]]) - safe[e["id"]]), default=-1)
                    early = any(d is None and f in command for e in own_steps[:changed + 1] for f, d in k._files_before(e).items())
                    made = {f for f in command if early and f in files and files[f][0] is None}
                    more = set(undo_marks.only_copies(old, {f: m for f, m in now.items() if f not in stay}, command, made))
                    copies |= more
                stay |= more
            others = sorted(stay - copies - large - unkept - {*rest})
            mixed = [f for f in others if not late and now[f] == files[f][1] and any(f in perhaps_the_persons(e) for e in own_steps)]
            others = [f for f in others if f not in mixed]
            reasons = ((mixed, "also changed while a program ran on after its step, by that program or by you, so it stays"), (others, "changed since, so it stays as it is"), (copies, "may be the only copy of a text that is gone, so it stays"),
                       (large, "is too large to take back now, so it stays"), (unkept, f"could not be kept first, because {why}, so it stays"))
            kept = " ".join(f"{_some(sorted(names))} {reason}." for names, reason in reasons if names)
            why_stays = {f: f"it {reason.partition(', so it stays')[0]}" for names, reason in reasons for f in names}
            back = {f: v for f, v in files.items() if f not in stay}
            if asks:
                return {"ok": bool(back), "back": sorted(back), "text": kept}
            if not back:
                return {"ok": False, "code": "CHANGED_SINCE" if stay else "NOTHING", "error": kept or "There is nothing to take back.", "why_stays": why_stays}
            before = {f: v[0] for f, v in back.items()}
            moved = {old: new for e in own_steps for old, new in (e["revert"].get("moved") or {}).items()}
            between: dict[str, dict[str, bytes]] = {}  # what stood in a file while the run went on
            for e in own_steps:
                for f, d in k._files_before(e).items():
                    if d is not None and f in back and f not in kept_in[e["id"]] | stands[e["id"]] and d != before[f]:
                        between.setdefault(f, {})[undo_marks.mark(d)] = d
            k._put_files({f: d for f, d in before.items() if f not in already}, marks={f: v[1] for f, v in back.items()},
                         keep=lambda was, put: self.stays_hidden(put, moved) or k.shelf.keep(undo, "The agent took its own change back" if doer else "Undo of a run of the agent", was, put, moved, {f: v[2] for f, v in back.items()}, {f: d.values() for f, d in between.items()}))
            self._set_rights({f: v[2] for f, v in back.items()})
            changed_steps, stays = [], sorted({*stay, *self._left(run_id)})
            went: dict[str, set[str]] = {}
            for e in self._steps(run_id):
                own = _files_of(e)
                here = stay | kept_in.get(e["id"], set()) | stands.get(e["id"], set())
                went.setdefault(e["run"], set()).update(own.keys() - here)
                if own and not own.keys() & here:
                    e["reverted"] = True
                    changed_steps.append((e, None))
                elif own and own.keys() - here:
                    changed_steps.append((e, e["revert"]))
                    e["revert"] = {**e["revert"], "files": [f for f in e["revert"]["files"] if f["path"] in here], "wrote": {f: m for f, m in own.items() if f in here}}
            goes_on = [f"{', '.join(f'“{n}”' for n in names)} still runs and can write again."] if (names := self.ran_on.names(run_id.split("+"))) and not doer else []
            noted = "+".join(dict.fromkeys(e["run"] for e in k.undo_stack if e.get("run") and not e["reverted"] and perhaps_the_persons(e)))  # also of other answers
            if not late and noted and (both := [f for f in self.late_files(noted) if f in back]):
                kept = f"{kept} In {_some(both)} an earlier change stays, because it may be {'the work of the person' if doer else 'yours'}.".strip()
            text = " ".join(filter(None, [f"{'The agent has taken its own change back' if doer else 'Taken back'}: {_some([f for f in back if f not in moved.values()] or list(back), 4)}.", kept, *goes_on]))
            self._back = {"run": undo, "steps": changed_steps}
            for run, names in went.items():
                self.told.back(run, names, by_agent=doer is not None)
            if doer is not None:
                doer.took_back = undo
            self._offer(undo, text)
        now_there.update(before)
        return {"ok": True, "text": text, "stays": stays, "why_stays": why_stays, "back": sorted(back), "already": sorted(already)}

    def stays_hidden(self, put: Mapping[str, Optional[bytes]], moved: Mapping[str, str]) -> None:
        """Before Undo gives a file its earlier name again. `moved`: {earlier name: name}. If the person has hidden it under the name that it
        has now, it stays hidden: what comes back can be a text that the rules have never seen."""
        rules = self.kernel.guardrails
        for old, new in moved.items():
            if put.get(old) is not None and rules.hidden_by_own_rule(new) and not rules.hidden_by_own_rule(old):
                rules.follow(old, new)

    def _closed(self, name: str) -> bool:
        """Whether a file cannot be set back now: a rule forbids it also to the person, or its folder may not be written."""
        try:
            place = self.kernel.guardrails.check_file_access(name, op="write", actor="human", audit=False, own=True)[0]
        except PermissionError:
            return True
        return not os.access(next((p for p in place.parents if os.path.exists(p)), place.parent), os.W_OK)

    def _size(self, name: str) -> int:
        try:
            return os.stat(self.kernel.workspace_root / name).st_size
        except OSError:
            return 0

    def _offer(self, undo: str, text: str) -> None:
        """The line after Undo. A file that the person saved while a command ran cannot be told from the command's own, so it names what went and offers it."""
        rows = self.kernel.shelf.rows(undo)
        if any(r["sha"] for r in rows.values()):
            text += " Everything that stood there is kept, also if you saved something yourself in between."
        if rows:
            self.kernel.shelf.say(undo, text)

    def step_taken_back(self, step: Mapping[str, Any]) -> None:
        """After Undo of one step. A line comes if a file went, or if a command wrote it: the text may be the person's. Not after each edit, there Redo is at hand."""
        rev = step["revert"]
        if rev.get("wrote") and (rev.get("command") or any(r["sha"] and not r["put"] for r in self.kernel.shelf.rows(step["id"]).values())):
            self._offer(step["id"], f"Taken back: {_some(list(self.kernel._files_before(step)), 4)}.")

    def again(self, undo: str) -> dict[str, Any]:
        """Undo was pressed by mistake: what it took back stands again, also after a restart. `undo`: a run, or one step."""
        k = self.kernel
        with k._lock:
            rows = k.shelf.rows(undo)
            if not rows and (self._back is None or self._back["run"] != undo):  # none: the run had changed nothing in the end, so only its steps come back
                return {"ok": False, "code": "NOTHING", "error": "There is nothing to bring back."}
            going = {f for f, r in rows.items() if not r["sha"]}
            now = {f: undo_marks.mark_now(k, f, going) for f in rows}
            rights = self._rights(rows)
            todo = {f: r for f, r in rows.items() if now[f] == r["put"] and (r["put"] != r["sha"] or rights.get(f) != r["mode"])}
            stay = {f: "changed since" for f in rows if f not in todo and now[f] != rows[f]["sha"]}
            with k.guardrails.one_look():
                stay.update({f: "cannot be written now" for f in todo if self._closed(f)})
                renames = k._renames()
                stay.update({f: f"has the text of {shown_name(name)}, which is hidden from models now" for f in todo if (name := self._shows(rows[f], renames))})
            texts = {rows[f]["sha"]: why for f, why in stay.items()}
            stay.update({f: texts[r["put"]] for f, r in todo.items() if not r["sha"] and r["put"] in texts})  # a move: if the new name stays away, the old one stays
            todo = {f: r for f, r in todo.items() if f not in stay}
            res = self._put_back(todo, f"{undo} again", "“Bring it back”")
            named = " ".join(f"{_some([f for f, w in stay.items() if w == why])} {why}." for why in dict.fromkeys(stay.values()))
            if not res["ok"]:
                return res
            if stay and not todo:
                return {"ok": False, "code": "CHANGED_SINCE", "error": f"{named} So nothing was brought back. The texts are in the list of what Undo keeps."}
            steps = self._back["steps"] if self._back is not None and self._back["run"] == undo else [(e, None) for e in k.undo_stack if e["id"] == undo and e["reverted"]]
            if steps and not stay:
                for e, revert in steps:
                    if revert is None:
                        e["reverted"] = False
                    else:
                        e["revert"] = revert
            else:
                self._as_a_step(todo, res["was"], res["rights"])
            self.told.again({e["run"] for e, _ in steps if e.get("run")} or undo.partition(" ")[0].split("+"), todo.keys(), bool(steps and not stay))
            self._back = None
            k.shelf.done(undo)
        self._show({f: k.shelf.text(r["sha"]) if r["sha"] else None for f, r in todo.items()}, "again:agent_run")
        text = f"{named} Not brought back; the text is in the list of what Undo keeps." if stay else ""
        if text:
            k.emit("notice", {"text": text})
        return {"ok": True, "text": text}

    def one_back(self, number: int) -> dict[str, Any]:
        """One text from the list. If another one stands in the file now, that one is kept instead, so nothing is lost either way."""
        k = self.kernel
        with k._lock:
            row = k.shelf.one(number)
            if row is None:
                return {"ok": False, "code": "NOTHING", "error": "This text is not kept any more."}
            name, now = shown_name(row["path"]), undo_marks.mark_now(k, row["path"])
            if now == row["sha"]:
                return {"ok": True, "text": f"{name} has this text already."}
            if " " in now or self._closed(row["path"]):
                return {"ok": False, "code": "NOT_POSSIBLE", "error": f"{name} cannot be written now. You can save the text somewhere else with “Download”."}
            if hidden := self._shows(row, k._renames()):
                return {"ok": False, "code": "HIDDEN", "error": f"{name} has the text of {shown_name(hidden)}, which is hidden from models now. Hide {name} too, or save the text somewhere else with “Download”."}
            res = self._put_back({row["path"]: {**row, "put": now}}, f"one {number}", "another text was brought back here")
            if not res["ok"]:
                return res
            self._as_a_step({row["path"]: row}, res["was"], res["rights"])
        self._show({row["path"]: k.shelf.text(row["sha"])}, "again:one_file")
        return {"ok": True, "text": f"{name} is back." + (" The text that stood there is in the list now." if now else "")}

    def _put_back(self, rows: Mapping[str, Mapping[str, Any]], undo: str, why: str) -> dict[str, Any]:
        """These texts from the shelf into their files, all or none. What stands there goes on the shelf first. `was`, `rights`: what stood there."""
        from kvlink.studio.kernel import RevisionConflictError

        k, texts = self.kernel, {}
        for f, r in rows.items():
            texts[f] = k.shelf.text(r["sha"]) if r["sha"] else None
            if r["sha"] and texts[f] is None:
                return {"ok": False, "code": "DAMAGED", "error": f"The kept text of {shown_name(f)} cannot be read. Nothing was changed."}
        rights = self._rights(rows)
        try:
            was = k._put_files(texts, marks={f: r["put"] for f, r in rows.items()}, keep=lambda old, put: k.shelf.keep(undo, why, old, put, rights={f: r["mode"] for f, r in rows.items()}))
        except RevisionConflictError as e:
            return {"ok": False, "code": "CHANGED_SINCE", "error": f"{shown_name(e.path)} changed in this moment. Nothing was changed."}
        except NotKept as e:
            return {"ok": False, "code": "NO_ROOM", "error": f"{_some(e.files)} could not be kept first, because {e.why}. Nothing was changed."}
        except NotRestored as e:
            return {"ok": False, "code": "NOT_POSSIBLE", "error": str(e)}
        except OSError as e:
            return {"ok": False, "code": "NOT_POSSIBLE", "error": f"A file could not be written ({e.strerror}). Nothing was changed."}
        self._set_rights({f: r["mode"] for f, r in rows.items()})
        return {"ok": True, "was": was, "rights": rights}

    def _as_a_step(self, rows: Mapping[str, Mapping[str, Any]], was: Mapping[str, Optional[bytes]], rights: Mapping[str, Optional[int]]) -> None:
        """The person can take this back too."""
        if rows:
            self.kernel._push_undo("multi_file_commit", f"Brought back {_some(list(rows))}", {
                "files": [{"path": f, "previous_bytes": was[f]} for f in rows], "wrote": {f: r["sha"] for f, r in rows.items()},
                "rights": {f: m for f, m in rights.items() if m is not None}})

    def _shows(self, row: Mapping[str, Any], renames: Collection[tuple[str, str]]) -> str:
        """The hidden file whose text models could read if this one is brought back: the same file under an older name."""
        hidden = self.kernel.undo_kept._hidden
        if not row["sha"] or hidden(row["path"]):
            return ""
        names = undo_marks.names_of([row["path"], *filter(None, [row["came"]])], renames)
        return next((n for n in sorted(names) if hidden(n)), "")

    def kept(self) -> dict[str, Any]:
        """For the settings: every text that Undo keeps, the last one first. For the person only, it names hidden files too."""
        k = self.kernel
        with k._lock:
            rows = k.shelf.all()
            return {"ok": True, "size": k.shelf.size(), "files": [
                {"id": r["id"], "path": shown_name(r["path"]), "size": r["size"], "saved": r["saved"], "ts": r["ts"], "why": r["why"],
                 "stands": undo_marks.mark_now(k, r["path"]) == r["sha"]} for r in rows]}

    def forget(self, names: Collection[str], marks: Collection[str] = (), before: Optional[float] = None) -> bool:
        """The texts of these files leave what "Bring it back" holds, and what the running agent holds for Undo. `marks`: more texts that go.
        `before`: of the shelf only what was kept until then. False: the shelf could not be cleaned."""
        back = self._back
        for i, (e, rev) in enumerate(back["steps"] if back is not None else ()):
            if rev is not None:
                back["steps"][i] = e, {**rev, "files": [f for f in rev["files"] if f["path"] not in names], "wrote": {f: m for f, m in rev["wrote"].items() if f not in names}}
        for runner in list(self.kernel._active_coding_runners.values()):
            runner.toolbox._texts.forget(names)
        self.ran_on.forget(names)
        self.kernel._leave_to_others(names)
        return self.kernel.shelf.forget(names, marks, before)

    def _rights(self, files: Iterable[str]) -> dict[str, Optional[int]]:
        out: dict[str, Optional[int]] = {}
        for f in files:
            with contextlib.suppress(OSError):
                out[f] = stat.S_IMODE(os.stat(self.kernel.workspace_root / f).st_mode)
        return out

    def _set_rights(self, rights: Mapping[str, Optional[int]]) -> None:
        for f, mode in rights.items():
            if mode is not None:
                with contextlib.suppress(OSError):
                    place = self.kernel.workspace_root / f
                    if stat.S_IMODE(os.stat(place).st_mode) != mode:
                        os.chmod(place, mode)
                        self.kernel.tell_rights(f)

    def _show(self, files: Mapping[str, Optional[bytes]], reason: str) -> None:
        k = self.kernel
        with contextlib.suppress(Exception):  # the files are right; the next question looks at them again
            k._show_files(files)
        gone = {f for f, data in files.items() if data is None}
        with k.graph.many_files():
            for name in gone:
                with contextlib.suppress(Exception):
                    k._index_file(name, "")
        with k._lock:
            steps, loaded = {e["id"] for e in k.undo_stack}, [b["id"] for b in k.active_bricks if b.get("file") in gone]
        with k.defer_kv_sync():  # what is left is stored when the server is quiet, as in `_show_files`
            for brick in loaded:  # a file that the agent made is not kept as one that is missing
                with contextlib.suppress(Exception):
                    k.evict_brick(brick)
        if loaded:
            with contextlib.suppress(Exception):
                k._store_soon()
        with k._lock:  # and that is no step of its own. What the person has unloaded meanwhile is one
            k.undo_stack = [e for e in k.undo_stack if e["id"] in steps or e["kind"] != "kv_evict" or not gone.intersection(e.get("files") or ())]
        self._keep()
        k.emit("state_sync", {"reason": reason})


# What git is told to write into a commit, and what a search leaves out. Words in quotes there are no files.
_SAID = re.compile(r"""(\bgit\s[^;&|\n'"]*?\s(?:-[a-zA-Z]*m|--message)[\s=]*)(?:'[^']*'|"[^"`$]*")""")
_LEFT_OUT = re.compile(r"""\s--exclude(?:-dir)?[=\s]\s*(?:'[^']*'|"[^"`$]*"|[^\s;&|$`'"]+)""")
# Others see it, and Undo does not reach it. What only reads (`gh release view`) is not here.
_SENDS = re.compile(r"(?<![\w.-])(?:" + "|".join((
    r"git(?:\s+(?:-[cC]\s+\S+|-\S+))*\s+(?:(?:(?:subtree|lfs)\s+)?push|send-email|svn\s+dcommit)",
    r"(?:gh|glab)\s+(?:pr|mr|issue|release|repo|gist|snippet|label|project|workflow|run|ci|secret|variable)\s+"
    r"(?!(?:list|view|status|diff|checks|checkout|clone|download|watch|develop|lint|trace|get|set-default)\b)\w",
    r"gh\s+api(?=.*\s(?:-X\s*|--method[\s=]+)(?:POST|PUT|PATCH|DELETE)|.*\s(?:-[fF]|--field|--raw-field|--input)\b)",
    r"(?:npm|pnpm|bun|yarn(?:\s+npm)?)(?:\s+-\S+(?:\s+[^\s-]\S*)?)*?\s+(?:publish|unpublish|deprecate|dist-tag\s+(?:add|rm)|(?:run\s+)?(?:release|publish|deploy)(?![\w./]))",
    r"(?:cargo|poetry|uv|flit|hatch|pdm|maturin|lerna|changeset|vsce|ovsx|(?:dart|flutter)\s+pub|wrangler)(?:\s+-\S+)*\s+(?:publish|yank|upload|deploy)(?![\w./])",
    r"(?:twine|anaconda|hf|huggingface-cli)\s+upload|gem\s+(?:push|yank)|mix\s+hex\.publish|(?:dotnet\s+)?nuget\s+push|semantic-release",
    r"(?:docker|podman|buildah|helm|oras)\s+(?:(?:image|compose|manifest)\s+)?push|docker\s.*\s--push(?![\w-])|skopeo\s+copy",
    r"(?:netlify|firebase|fly|flyctl|serverless|sls|eb|heroku|gcloud\s.*)\s+deploy|vercel(?![\w./])|(?:mvn|mvnw)\s(?:.*\s)?deploy|gradlew?\s(?:.*\s)?publish\w*",
    r"make\s(?:.*\s)?(?:publish|deploy|upload)(?![\w./])",
    r"(?:rsync|scp)\s.*\s(?:[\w.@-]+:|rsync://)\S*\s*$|"
    r"rclone\s(?:.*\s)?(?:copy|copyto|sync|move|moveto)\s(?:.*\s)?[^\s-]\S*\s+['\"]?:?[\w.@-]+:\S*(?:\s+-\S+(?:\s+[^\s-]\S*)?)*\s*$|"  # its goal, with options behind it
    r"(?:aws\s+s3|gsutil(?:\s+-\w+)*|gcloud\s+storage)\s+(?:cp|mv|sync|rsync)\s.*\s(?:s3|gs)://\S*(?:\s+-\S+(?:\s+[^\s-]\S*)?)*(?:\s+\d*>.*)?\s*$",  # its goal, with options behind it
    r"gh\s+pr\s+(?:create|comment|edit|merge|close|review)\b|(?:vercel|netlify|flyctl|fly)\s+(?:.*\s)?--prod\b",
    r"(?:scp|rsync)(?=\s.*\s[\w.@-]+:\S*\s*$)",
)) + ")")
_TO_A_SHELL = re.compile(r"\|\s*(?:\S*/)?(?:ba|z|da|k)?sh(?:\s|$)")
_READERS = frozenset("cat ls head tail grep egrep fgrep rg wc diff cmp file stat less more echo printf tree du find sort uniq cut jq git pytest python python3 node test cd".split())


# Options with a word behind them, which is no folder.
_TAKES_A_WORD = {
    "rclone": frozenset("--exclude --exclude-from --include --include-from --filter --filter-from --files-from --config --log-file --log-level --bwlimit "
                        "--transfers --checkers --max-depth --tpslimit --buffer-size --drive-chunk-size --timeout --compare-dest --copy-dest --max-age --min-age --max-size --min-size --backup-dir --suffix --stats --retries".split()),
    "rsync": frozenset("-e --rsh -f --filter --exclude --exclude-from --include --include-from --files-from --log-file --bwlimit --backup-dir --suffix "
                       "--partial-dir --link-dest --compare-dest --copy-dest --port --timeout --chmod --password-file --rsync-path --max-size --min-size -T --temp-dir".split()),
    "scp": frozenset("-c -D -F -i -J -l -o -P -S -X".split()),
}


def _to_far_away(part: str) -> bool:
    """`rclone copy|sync|move`, `rsync` and `scp`: whether a place on another computer (`name:folder`) stands behind the first one."""
    words = [re.sub(r"['\"]|\\(?=.)", "", w) for w in re.findall(r"(?:'[^']*'|\"[^\"]*\"|\\.|[^\s\\])+", part)]
    at = next((i for i, w in enumerate(words) if os.path.basename(w.lstrip("$(`{")) in _TAKES_A_WORD), None)
    if at is None:
        return False
    program, rest = os.path.basename(words[at].lstrip("$(`{")), iter(words[at + 1:])
    if program == "rclone" and not any(w in ("copy", "copyto", "sync", "move", "moveto") for w in rest):  # `rest` goes on behind this word
        return False
    places = []
    for w in rest:
        if w in _TAKES_A_WORD[program]:
            next(rest, "")
        elif not w.startswith("-"):
            places.append(w)
    return any(re.match(r":?[\w.@ -]+:|rsync://", w) for w in places[1:])


# `$(cat a.py)`, but not what only makes a small text.
_A_FILES_TEXT = r"(?:\$\(|`)(?!\s*(?:date|uuidgen|hostname|whoami|id|pwd|echo|printf|openssl\s+rand|jq\s+(?:-\w*c\w*\s+)?-\w*n)\b)"
_KEPT = re.compile(r"(?<![\w$])([A-Za-z_]\w*)=(\"?" + _A_FILES_TEXT + r"[^\s\"`;&|()]+)")
# `curl` and `wget` send a file. To a program on this computer that is ordinary work; so each address counts, not a word somewhere in the line.
_POSTS = re.compile(r"(?<![\w.-])(?:curl(?=.*\s(?:-[a-zA-Z]*T|--upload-file|(?:-[a-zA-Z]*[dF]|--json|--data(?:-\w+)?|--form)[\s=]*"
                    r"(?:['\"]?(?:[\w-]+=)?@|['\"]?[\w-]+=<|(?:\"(?:[^\"\\]|\\.)*?|[^\s'\"]*?)" + _A_FILES_TEXT + r")))|wget(?=.*\s--(?:post|body)-file))")
_IN_ONE_PIECE = re.compile(r"""(?:'[^']*'|"(?:[^"\\]|\\.)*"|\\.|[^;&|\n'"\\])+""")
_WORD = re.compile(r"""(?:'[^']*'|"(?:[^"\\]|\\.)*"|\\.|[^\s\\])+""")
_VALUE_BEHIND = "AbcCdDeEFhHKmoPQrtTuUwxXyYz"  # curl: these letters take the next word, or the rest of this one
_NO_VALUE = frozenset("--silent --show-error --fail --fail-with-body --location --insecure --include --head --verbose --compressed --globoff --get --http1.1 --http2 "
                      "--no-buffer --no-progress-meter --progress-bar --parallel --remote-name --remote-header-name --ipv4 --ipv6 --create-dirs --location-trusted "
                      "--quiet --no-verbose --no-check-certificate --server-response --content-on-error --spider --debug --no-proxy --continue --timestamping".split())


def _with_texts(command: str) -> str:
    """`T=$(cat a.py); curl -d "$T"`: with what the variable was set to in its place, as far as it tells that this is the text of a file."""
    for name, value in _KEPT.findall(command) if "curl" in command else ():
        command = re.sub(rf"\$(?:{name}\b|\{{{name}\}})", lambda _: value.strip('"') + (")" if "$(" in value else "`"), command)
    return command


def _writes_into(part: str, first: str) -> str:
    """With `>` before the file that an option of a program writes: `sort -o a.txt`."""
    option = {"sort": r"-o|--output[\s=]", "find": r"-fprint0?\s|-fprintf\s|-fls\s", "pytest": r"--junit-?xml[\s=]"}.get(first)
    return re.sub(rf"(\s(?:{option}))\s*(?=[^\s>])", r"\1 >", part) if option else part


def _posts_away(part: str) -> bool:
    """Whether a `curl` or `wget` in here sends a file to an address that is not on this computer, or to one that nobody can see here."""
    for m in _POSTS.finditer(part):
        words, places, curl = iter(_WORD.findall(part[m.end():])), [], m[0] == "curl"
        for w in words:
            w = re.sub(r"\\(.)|['\"]", r"\1", w)
            if w.startswith("#"):
                break
            if re.match(r"\d*[<>]", w):
                if re.fullmatch(r"\d*[<>]+", w):
                    next(words, "")
            elif w.startswith("--"):
                name, _, value = w.partition("=")
                value = value or ("" if "=" in w or name in _NO_VALUE else re.sub(r"['\"]", "", next(words, "")))
                places += [value] if name in ("--url", "--proxy", "--connect-to") else []
            elif w.startswith("-") and len(w) > 1:
                at = next((i for i, c in enumerate(w) if i and c in (_VALUE_BEHIND if curl else "OoPUeaitTwQDIXRAlB")), 0)
                value = (w[at + 1:] or re.sub(r"['\"]", "", next(words, ""))) if at else ""
                places += [value] if curl and at and w[at] == "x" else []
            else:
                places.append(w)
        if not places or not all(map(on_this_computer, places)):
            return True
    return False


def on_this_computer(address: str) -> bool:
    with contextlib.suppress(ValueError):
        host = urllib.parse.urlsplit(address if "://" in address else f"//{address}").hostname or ""
        return host == "localhost" or host.endswith(".localhost") or host in ("::1", "0.0.0.0") or bool(re.fullmatch(r"127(?:\.\d{1,3}){3}", host))
    return False


_HERE = re.compile(r"(?:localhost|127(?:\.\d{1,3}){3}|0\.0\.0\.0|\[::1\]):(\d+)")


def _ports() -> set[str]:
    """Where a KVDeck of this person listens now."""
    return {p.stem for p in notices_folder().glob("*.json")}

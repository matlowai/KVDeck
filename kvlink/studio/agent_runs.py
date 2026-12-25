"""One run of the coding agent, as the person meets it: what it changed, one Undo for all of it, and the yes that holds until it ends.

The steps of a run are ordinary steps of the undo list (`StudioKernel._push_undo`) with the name of the run in them. Everything
about what a run changed is read from there, so it is there wherever the undo list is.

"Yes for this run" is a yes to commands, given by a click. It ends with the run, with Stop, or with a click. What it does not
With the setting "Commands of the coding agent" on auto, as it comes, each run of KVDeck's own agent begins with it. What it does not
cover is asked about as before (`asks_anyway`), and output that holds the text of a hidden file waits for the person (`shows_hidden`).
Neither sees through everything: a program can put a name together, or send a file away without printing it. That holds for every
command that a person says yes to.
"""
from __future__ import annotations

import contextlib
import glob
import itertools
import os
import re
import stat
import subprocess
import time
import urllib.parse
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Collection, Iterable, Iterator, Mapping, Optional, Sequence

from kvlink import git_safe
from kvlink.folder_walk import PICTURE_LIMIT, walk_names, walk_place
from kvlink.host_memory import total_ram_gib
from kvlink.shown_name import shown_name
from kvlink.studio import second_try, stopping, undo_marks
from kvlink.studio.file_tags import settled
from kvlink.studio.key_texts import hides_keys, holds_keys, keys_in, not_keys, value_of
from kvlink.studio.mcp_connector import agents_folder, notices_folder
from kvlink.studio.ordinary_harm import harm, only_looks, without_texts
from kvlink.studio.undo_shelf import NotKept, NotRestored

COMMAND = "term.run_command"
NOT_LOOKED_AT = "not looked at"  # a folder with files that nobody notes
OUTPUT = "term.read_output"  # may the model read what a command printed?
MOST_LOOKED_AT = 5_000  # files one pattern of a command may name; each is held against the rules. For more the person is asked
MOST_BRACES = 200  # names that {a,b}{c,d}... stands for, the same way
_READ_S = 2.0  # so long a command waits at most until the texts of a large project are noted


class Run:
    def __init__(self, thread_id: str) -> None:
        self.id = f"run_{uuid.uuid4().hex[:10]}"
        self.thread_id = thread_id
        self.yes = False
        self.auto = False  # it came with the setting, not with a click
        self.on_right_of = ""  # an outside agent whose right this yes is (`pilot_rights`). It has a line of its own on the page
        self.covered = 0  # commands that ran without a question
        self.gate: Any = None  # of a helper: asks the agent that started it (`pilots.Pilots`), before it writes and before it runs a command
        self.seen = False  # the line about it was closed
        self.not_back: list[str] = []  # what Undo cannot take back
        self.wrote = False  # to files, as far as Undo can take it back
        self.read: set[str] = set()  # files that it has read
        self.beside: set[str] = set()  # runs that were at work at the same time
        self.against: list[str] = []  # files that a command wrote although a rule forbids it to agents


class Texts:
    """What stands in the files of the project, so that what a command does to them can be taken back."""

    def __init__(self, root: Path) -> None:
        self.root = str(root)
        self._kept: dict[str, tuple[tuple[int, ...], bytes, int]] = {}

    def note(self, picture: Any) -> None:
        """Before a command. Only files that changed since the last one are read, the small ones first."""
        kept = {f: k for f, k in self._kept.items() if picture.whole.get(f) == k[0]}
        used, until, most = sum(len(k[1]) for k in kept.values()), time.monotonic() + _READ_S, _room()
        for name in sorted((f for f in picture if f in picture.whole and f not in kept), key=lambda f: picture[f][1]):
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
        """Whether this stands in a file that models may see. `but`: files that do not count."""
        return any(text.encode() in k[1] for f, k in self._kept.items() if f not in but)


def whole(st: os.stat_result) -> tuple[int, ...]:
    """All that shows that a file changed, and which file it is. The first two as in the picture of the folder."""
    return st.st_mtime_ns, st.st_size, st.st_ctime_ns, st.st_mode, st.st_nlink, st.st_dev, st.st_ino


def _room() -> int:
    """So much of the memory the texts for Undo may take: a tenth of what is free."""
    free = total_ram_gib(line_start="MemAvailable:")
    return 256 * 2**20 if free is None else int(free * 2**30 / 10)


def _files_of(step: Mapping[str, Any]) -> dict[str, str]:
    return step["revert"].get("wrote") or {} if step["kind"] in ("file_write", "multi_file_commit") else {}


def _as_text(data: Optional[bytes]) -> Optional[str]:
    return None if data is None or b"\0" in data[:4096] else data.decode("utf-8", errors="replace")


def _some(names: Collection[str], most: int = 2) -> str:
    named = [shown_name(n) for n in list(names)[:most]]
    return ", ".join(named) + (f" and {len(names) - most} more" if len(names) > most else "")


class AgentRuns:
    def __init__(self, kernel: Any) -> None:
        self.kernel = kernel
        self._now: dict[str, Run] = {}
        self._ended: dict[str, Run] = {}
        self._last: Optional[Run] = None
        self._back: Optional[dict[str, Any]] = None  # the steps that `undo` took back last. The texts are on the shelf (`undo_shelf`)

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
        run.wrote, self._back = True, None
        self.kernel.shelf.say()
        for e in self.kernel.undo_stack:
            if e.get("run") and e["run"] not in run.beside:
                e["run_seen"] = True
        self._ended = {i: r for i, r in self._ended.items() if i in run.beside}

    def end(self, run: Run) -> None:
        with self.kernel._lock:
            run.yes = False
            if self.what_changed(run.id):
                self._ended[run.id] = run
            self._now.pop(run.id, None)
        self._name_them(run)
        self.kernel.terminals.end_idle(run=run.id)
        self.kernel.emit("state_sync", {"reason": "agent_run_ended", "run_id": run.id})

    def works(self) -> bool:
        return bool(self._now)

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

    def begin_with_yes(self, run: Run) -> None:
        run.yes = run.auto = True

    def is_open(self, run: Run) -> bool:
        """Whether commands of this run need no question now. The setting counts at once."""
        return run.yes and not (run.auto and self.kernel.config_store.get("agent_commands") != "auto")

    def ask_again(self, run_id: str = "") -> dict[str, Any]:
        with self.kernel._lock:
            asked = [run for run in self._now.values() if run_id in ("", run.id)]
            for run in asked:
                run.yes = False
        for who in {run.on_right_of for run in asked if run.on_right_of}:  # else the next command would have the same yes again
            with contextlib.suppress(KeyError, ValueError):  # it has left meanwhile
                self.kernel.pilots.choose(who, "asks")
        self.kernel.guardrails.record_audit("approval_resolve", "human", COMMAND, "deny", "Yes for this run taken back")
        self.kernel.emit("state_sync", {"reason": "agent_run_asks_again", "run_id": run_id})
        return {"ok": True}

    def yes_now(self) -> list[dict[str, Any]]:
        with self.kernel._lock:
            return [{"run_id": r.id, "thread_id": r.thread_id, "commands": r.covered} for r in self._now.values() if r.yes and not r.auto and not r.on_right_of]

    def covers(self, run: Optional[Run], command: str) -> bool:
        """Whether this command runs without a question: the person said yes for the run, or has the setting on auto, or it only looks."""
        if run is None or stopping.stopped() or run.id not in self._now:
            return False
        looks = run.gate is None and not run.on_right_of and only_looks(command)
        if not (looks or self.is_open(run)) or self.asks_anyway(command):
            return False
        with self.kernel._lock:
            if not (looks or self.is_open(run)) or run.id not in self._now:
                return False
            run.covered += 1
        why = "It only looks" if not self.is_open(run) else "Commands of the coding agent: auto" if run.auto else "Yes for this run"
        self.kernel.guardrails.record_audit("approval_resolve", "human", COMMAND, "allow", why, {"run_id": run.id, "command": command[:2000]})
        self.kernel.emit("state_sync", {"reason": "agent_run_command", "run_id": run.id})
        return True

    def asks_anyway(self, command: str) -> str:
        """Why a yes for the run does not cover this command: it names or takes away a hidden file, it writes where a rule keeps agents
        from it, it sends work to others, it reaches for KVDeck itself, where the rights of agents are kept, or it does harm that Undo does not reach."""
        g, root = self.kernel.guardrails, self.kernel.workspace_root
        command = without_texts(command)
        plain = re.sub(r"\d*>&[\d-]", " ", re.sub(r"\\\n", "", command))
        while (less := _SAID.sub(r"\1text", plain)) != plain:
            plain = less
        if _TO_A_SHELL.search(plain) and _SENDS.search(plain):  # `echo 'git push' | sh`
            return "It sends work to others, and Undo does not reach that."
        if any(_posts_away(piece) for piece in _IN_ONE_PIECE.findall(plain) if _POSTS.match(piece.lstrip())):  # `curl "https://a.example/?b=1&c=2" -d @file`
            return "It sends work to others, and Undo does not reach that."
        if any(port in _ports() for port in _HERE.findall(plain)):
            return "It talks to KVDeck itself, where you choose what an agent may do."
        for part, then, folders in self._pieces(_LEFT_OUT.sub(" ", plain)):
            words = part.split()
            first = os.path.basename(words[0].strip("'\"")) if words else ""
            only_names = first in _ONLY_NAMES and not (then.startswith("|") and then != "||") and not re.search(r"\$\(|`|<\(", part)
            runs = part if first not in _READERS or first in ("git", "python", "python3", "node", "pytest", "find") else "".join(re.findall(r"(?:\$\(|`|<\().*", part))  # `echo $(git push)`
            if not only_names and (_SENDS.search(runs) or _to_far_away(runs) or _posts_away(runs)):
                return "It sends work to others, and Undo does not reach that."
            if not (only_names and ">" not in part) and self._names_our_own(part, folders):
                return "It names a place where KVDeck keeps its own things, such as the rights of agents."
            if cleans := re.search(r"\bgit\s(?:.*\s)?clean(\s.*)", part):
                also_ignored = re.search(r"\s-[a-zA-Z]*[xX]", cleans[1])
                really = re.search(r"\s(?:-[a-zA-Z]*f|--force\b)", cleans[1]) and not re.search(r"\s(?:-[a-zA-Z]*n|--dry-run\b)", cleans[1])
                for folder in self._in_project(folders) if also_ignored or really else ():
                    if one := self._hidden_in(folder) if also_ignored else self._hidden_unknown_to_git(folder):
                        return f"It deletes {shown_name(one)}, which is hidden from models."
            only_reads = first in _READERS and not re.search(r"\s-(?:delete|exec|i\b|-in-place)", part)
            if first in ("sed", "awk"):  # `-i` stands also in `-ni`, and `w` writes a file
                only_reads = not re.search(r"\s-(?:[a-zA-Z]*i|-in-place)|(?:[\s\d/;{'\"$])w\s", part)
            takes_away = first in ("rm", "mv") or re.search(r"\s-delete\b|\bgit\s+(?:rm|mv)\s(?!.*--cached)", part)
            for sign, raw, found in self._named(part, folders):
                if only_names and not sign:
                    continue
                if found is None:  # the rest would run without anybody having looked
                    return f"{shown_name(raw)} names too many files to look at each of them first."
                for rel in found:
                    if rel == ".":
                        continue
                    mode, why = g.evaluate_path_mode(rel)[:2]
                    if mode == "deny" or g.is_locked_path(rel) or (root / rel).is_file() and not self.kernel.model_may_see(rel):
                        return f"It names {shown_name(rel)}, which is hidden from models."
                    if takes_away and (root / rel).is_dir() and (inside := self._hidden_in(rel)):
                        return f"It takes away {shown_name(inside)}, which is hidden from models."
                    if not sign and why.startswith("Default mode") and re.fullmatch(r"['\"]?[\w-]+['\"]?", raw) and not os.path.lexists(root / rel):
                        continue  # `npm test`: a word, and nobody has written a rule about it
                    if mode != "rw" and (sign or not only_reads):
                        return f"It names {shown_name(rel)}, and there agents have to ask."
        return harm(command, root)

    def _pieces(self, command: str) -> Iterator[tuple[str, str, list[str]]]:
        """The commands in one line, each with what stands behind it (`&&`, `|`), and the folder in which it runs: `cd docs && rm a.md` is about
        docs/a.md. More than one folder where it is not sure that the `cd` will work."""
        pieces = re.split(r"([;&|\n]+)", _no_sums(re.sub(r"(?:&|\d*)>{1,2}\s*/dev/null\b", " ", command)))
        folders, outside, been = ["."], [], []
        for part, then in zip(pieces[::2], [*pieces[1::2], ""]):
            yield part, then, folders
            if re.match(r"\s*\(", part):  # `(cd docs && ls)`: behind the bracket it is the old folder again
                outside.append(folders)
            if re.match(r"[\s({]*(?:popd\b|cd\s+-\s*$)", part):  # back to one that it was in
                folders = list(dict.fromkeys([".", *been]))
            elif (goes := _GOES.match(part)) and then not in ("|", "|&", "&"):
                to = os.path.expanduser(re.sub(r"\\(.)", r"\1", goes[1].strip("'\"")))
                new = [os.path.normpath(os.path.join(f, to)) for f in folders]
                certain = then != "||" and "$" not in to and all((self.kernel.workspace_root / n).is_dir() for n in new)
                folders = new if certain else list(dict.fromkeys([".", folders[-1], new[-1]]))
                been += folders
            if outside and part.count(")") > part.count("("):
                folders = outside.pop()

    def _in_project(self, folders: Iterable[str]) -> list[str]:
        """These folders by their names in the project, without those outside. A folder around the project stands for all of it."""
        root, out = self.kernel.workspace_root, []
        for folder in folders:
            with contextlib.suppress(PermissionError, OSError, ValueError, RuntimeError):
                around = root.resolve().is_relative_to((root / folder).resolve())
                out.append("." if around else self.kernel.guardrails.canonicalize_path(folder)[2])
        return out

    def _hidden_unknown_to_git(self, folder: str) -> str:
        """The first hidden file that `git clean -f` takes away: Git does not know it and does not ignore it."""
        with contextlib.suppress(OSError, ValueError, subprocess.SubprocessError):
            place = self.kernel.workspace_root / folder
            got = git_safe.run(place, "ls-files", "-z", "--others", "--exclude-standard", timeout=5)
            if got.returncode == 0:
                names = [os.path.normpath(f"{folder}/{os.fsdecode(n)}").replace(os.sep, "/") for n in got.stdout.split(b"\0") if n]
                with self.kernel.guardrails.one_look():
                    return next((n for n in names if not self.kernel.model_may_see(n)), "")
        return self._hidden_in(folder)

    def _named(self, part: str, folders: Sequence[str] = (".",)) -> Iterator[tuple[str, str, Optional[list[str]]]]:
        """The places in the project that a piece of a command names, each with ">" before it if it is written to, and the word that names
        them. None instead of the places: they are too many to look at each of them. `folders`: where the command runs (`_pieces`)."""
        for sign, raw, name in self._words(part, folders):
            if not name or name.startswith("-") and "/" not in name:
                continue
            found = [_below(f, os.path.expanduser(name)) for f in folders]
            if re.search(r"[*?\[{]", name):
                with contextlib.suppress(OSError, ValueError, re.error):
                    names = _braces(name)
                    found = list(itertools.islice((_below(f, m) for f in folders for n in names for m in glob.iglob(n, root_dir=self.kernel.workspace_root / f, recursive=True)), MOST_LOOKED_AT + 1))
                    if len(found) > MOST_LOOKED_AT or len(names) >= MOST_BRACES:
                        yield sign, raw, None
                        continue
            there = []
            for one in found:
                with contextlib.suppress(PermissionError, OSError, ValueError, RuntimeError):  # not in this project
                    there.append(self.kernel.guardrails.canonicalize_path(one)[2])
            yield sign, raw, there

    def _words(self, part: str, folders: Sequence[str]) -> Iterator[tuple[str, str, str]]:
        """The words of a piece of a command that can be names: the ">" before each, the word as it stands there, and without its quotes. A name with
        spaces is in quotes, and so is much else. So it counts only if such a file or folder is there, or the folder in which it would be made."""
        for sign, raw in re.findall(r"(>?)\s*((?:\\[ (),;&'=:@]|[^\s<>()`=,:@;&|])+)", part):
            if re.search(r"\w|[*?.~/]", raw):
                yield sign, raw, re.sub(r"[\\'\"]", "", raw)
        for sign, raw in _WITH_QUOTES.findall(part):
            for said in (raw, *(m[0] for m in _IN_QUOTES.finditer(raw[1:-1]))):  # `python3 -c "open('my notes/a.md')"`
                name = re.sub(r"\\(.)|['\"]", r"\1", said)
                if not re.search(r"[\s(),;&=:@]", name) or "\n" in name or len(name) > 1000:
                    continue
                with contextlib.suppress(OSError, ValueError):
                    for place in (self.kernel.workspace_root / f / os.path.expanduser(name) for f in folders):
                        if os.path.lexists(place) or re.search(r"[*?\[]", name) and "/" in name or (sign or "/" in name) and place.parent.is_dir():
                            yield sign, said, name
                            break

    def _names_our_own(self, part: str, folders: Sequence[str]) -> bool:
        """Whether this piece of a command names the folder where KVDeck keeps the rights of agents and the texts for Undo, or something in it."""
        root = self.kernel.workspace_root
        own = {os.path.realpath(p) for p in (agents_folder().parent, self.kernel.state_dir)}
        own = {p for p in own if not os.path.realpath(root).startswith(p + os.sep) and p != os.path.realpath(root)}
        for _, _, name in self._words(re.sub(r"\$(?:HOME\b|\{HOME\})", "~", part), folders):
            with contextlib.suppress(OSError, ValueError):
                if any(os.path.commonpath([os.path.realpath(os.path.join(root, f, os.path.expanduser(name))), p]) == p for f in folders for p in own):
                    return True
        return False

    def hidden_named(self, command: str) -> list[str]:
        """The files hidden from models whose text this command can bring out, as far as its words show it: those that it names, and for a
        search through folders all that lie there. Of files that hold keys only those that it names itself: the keys come out in no case, and the
        rest only after a yes to exactly this file."""
        out: set[str] = set()
        keys: set[str] = set()
        for part, _, folders in self._pieces(re.sub(r"\\\n", "", command)):
            words = part.split()
            first = os.path.basename(words[0].strip("'\"")) if words else ""
            if first in _ONLY_NAMES and not re.search(r"\$\(|`|<\(", part):
                continue
            through = first in ("rg", "ag", "ack") or first.endswith("grep") and re.search(r"\s-(?:[a-zA-Z]*[rR]|-(?:dereference-)?recursive)", part) or first == "git" and " grep " in part
            named = []
            for _, _, found in self._named(part, folders):
                if found is None:  # any of them may be among so many
                    out.update(self._all_hidden_in("."))
                named += found or ()
            places = [rel for rel in named if (self.kernel.workspace_root / rel).is_dir()]
            for folder in (places or self._in_project(folders)) if through else ():
                out.update(self._all_hidden_in(folder))
            hidden = {rel for rel in named if (self.kernel.workspace_root / rel).is_file() and not self.kernel.model_may_see(rel)}
            out |= hidden
            keys.update(filter(holds_keys, hidden))
        return sorted(not_keys(out, hides_keys(self.kernel)) | keys)

    def _all_hidden_in(self, folder: str) -> list[str]:
        from kvlink.studio.coding_tools import _SCAN_SKIP_DIRS

        inside = walk_names(str(self.kernel.workspace_root / folder), _SCAN_SKIP_DIRS, PICTURE_LIMIT)[0]
        with self.kernel.guardrails.one_look():
            return [n for f in inside if not self.kernel.model_may_see(n := os.path.normpath(f"{folder}/{f}").replace(os.sep, "/"))]

    def _hidden_in(self, folder: str) -> str:
        """The first file below this folder that is hidden from models."""
        from kvlink.studio.coding_tools import _SCAN_SKIP_DIRS

        inside = walk_names(str(self.kernel.workspace_root / folder), _SCAN_SKIP_DIRS, PICTURE_LIMIT)[0]
        with self.kernel.guardrails.one_look():
            return next((n for f in inside if not self.kernel.model_may_see(n := os.path.normpath(f"{folder}/{f}").replace(os.sep, "/"))), "")

    def shows_hidden(self, output: str, hidden: Iterable[str], texts: Texts, run: Optional[Run]) -> list[str]:
        """The hidden files whose text is in this output. By whole lines, and by the values of settings.

        What stands in a file that models may see is no secret (`.env.example`), unless this run wrote it there. Nor is a plain word
        ("development") or an address on this computer, if the setting is not called a password, a key or the like."""
        if not output.strip():
            return []
        said, room = output, 32 * 2**20
        lines = {line.strip() for line in output.splitlines()}
        own = {f for e in self._steps(run.id) for f in _files_of(e)} | {*run.not_back} if run is not None else set()
        found = []
        for name in sorted(hidden):
            path = self.kernel.workspace_root / name
            try:
                size = path.stat().st_size
                if size > room:
                    continue
                room -= size
                text = path.read_bytes().decode("utf-8", "replace")
            except OSError:
                continue
            if any(key in said and not texts.shown(key, own) for key in (keys_in(name, text) if holds_keys(name) else ())):
                found.append(name)
                continue
            for line in map(str.strip, text.splitlines()):
                setting = re.match(r"(?:export\s+)?([\w.-]+)\s*=\s*(.*)", line)
                value = value_of(setting[2]) if setting else ""
                if setting and _NO_SECRET.fullmatch(value) and not _SECRET.search(setting[1]):
                    continue
                shown = value if len(value) >= 8 and value in said else line if len(line) >= 20 and line in said or len(line) >= 12 and line in lines else ""
                if shown and not texts.shown(shown, own):
                    found.append(name)
                    break
        return found

    # --- what a command did to the files ---

    def note_command(self, command: str, texts: Texts, before: Any, after: Any, began: int, steps: Mapping[str, dict[str, Any]], newer: Collection[str], run: Optional[Run], git: bool) -> None:
        """After a command: what it changed, made and deleted is one step of the undo list.

        `began`: when it began (ns). `steps`: files whose change goes with an earlier step, and that step. `newer`: files that somebody
        saved in Studio meanwhile. `git`: git keeps something else now than before.

        Undo deletes what is made here and writes over what is changed here. So a file goes into the step only if it is sure that the
        command wrote it. All others are named (`left`): links and what lies behind them, hidden files, files that are older than the
        command and were not in the project (moved in from outside, or from a folder that is not looked at), and those that do not fit.
        And if a text is gone that Undo cannot bring back, whatever commands made may be its only copy, moved or packed. Then all of that stays.
        """
        k, root = self.kernel, self.kernel.workspace_root
        files, wrote, rights, left, made = [], {}, {}, [], {}
        gone, touched, room = False, [], _room()
        numbers: Optional[tuple[dict[tuple[int, ...], str], set[tuple[int, ...]]]] = None  # of the files from before the command: whose it was, and of those that are still there
        by_commands = {f for e in k.undo_stack if not e["reverted"] for f in e["revert"].get("command") or ()}  # Undo takes these away too
        for name in sorted({*before, *after, *before.hidden, *after.hidden, *before.other, *after.other}):
            was, now = before.whole.get(name), after.whole.get(name)
            if name in newer or was == now and before.other.get(name) == after.other.get(name):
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
                gone = gone or was is not None and not same
                continue
            if run is not None and k.guardrails.evaluate_path_mode(name)[0] in ("ro", "deny"):
                run.against.append(name)
            kept = texts.get(name) if was is not None else None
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
                renamed = texts.get(numbers[0].get(now[5:], ""))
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
            left += self._all_stay(run)
        with k._lock:
            for name in touched:
                if name in steps and name not in left:
                    rev = steps[name]["revert"]
                    rev["command"] = sorted({*(rev.get("command") or ()), name})
                    if name in rights:
                        rev.setdefault("rights", {}).setdefault(name, rights[name])
        k.command_belongs_to({f: e for f, e in steps.items() if f not in left})
        if files:
            gone_to = {m: f for f, m in made.items() if f in wrote}
            moved = {f["path"]: gone_to[m] for f in files if not wrote[f["path"]] and (m := undo_marks.mark(f["previous_bytes"])) in gone_to}
            k._push_undo("multi_file_commit", f"Command {' '.join(command.split())[:60]}",
                         {"files": files, "wrote": wrote, "rights": {f: m for f, m in rights.items() if f in wrote}, "command": list(wrote), **({"moved": moved} if moved else {})})
        held = {f["path"] for f in files}
        over = {name: kept for name, was in before.whole.items() if name not in held and was != after.whole.get(name) and (kept := texts.get(name)) is not None
                and undo_marks.mark_now(k, name) != undo_marks.mark(kept[0])}
        if over:  # no step has these texts, so Undo will not bring them back. The person can
            k.shelf.add(f"Command {' '.join(command.split())[:60]}", over)
        if run is not None:
            if git:
                left.append("what git itself keeps")
            run.not_back += [f for f in dict.fromkeys(left) if f not in run.not_back]
            self._name_them(run)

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

    def _changes(self, run_id: str) -> tuple[dict[str, tuple[Optional[bytes], str, Optional[int]]], list[str]]:
        """Each file of the run: what stood there before it, the mark of what the run left there, its rights. And the files where somebody else
        wrote in between: to set those back would take that away too. A file that the person kept while the run was at work begins there."""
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
                elif name in out:
                    if second_try._mark(data) != out[name][1]:
                        broken.add(name)
                    out[name] = out[name][0], wrote.get(name, ""), rights.get(name) if out[name][2] is None else out[name][2]
                else:
                    out[name] = data, wrote.get(name, ""), rights.get(name)
        return out, sorted(broken & out.keys())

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
                (files, broken), steps = self._changes(runs), self._steps(runs)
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
                                 "added": (new - old).total(), "removed": (old - new).total(), "ts": max(e["ts"] for e in steps if f in _files_of(e))})
            read = sorted(self._last.read - {r["path"] for r in rows}) if self._last is not None else []
            return {"ok": True, "files": sorted(rows, key=lambda r: -r["ts"]), "read": read, "works": bool(self._now)}

    def before_and_now(self, name: str) -> tuple[Optional[str], Optional[str]]:
        """A waiting file as it was before the agent, and as it is on the disk. None: there is no such file, or it is no text."""
        with self.kernel._lock:
            runs = self._waiting().get(name, "")
            files = self._changes(runs)[0]
            moved = next((old for e in self._steps(runs) for old, new in (e["revert"].get("moved") or {}).items() if new == name and old in files), name)
            return _as_text(files.get(moved, (None,))[0]), self._on_disk(name)

    def _on_disk(self, name: str) -> Optional[str]:
        try:
            return _as_text(self.kernel.guardrails.check_file_access(name, op="read", actor="human")[0].read_bytes())
        except (OSError, PermissionError):
            return None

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

    def undo_files(self, names: Collection[str]) -> dict[str, Any]:
        """Take back what agents did to these files since the person kept them last."""
        with self.kernel._lock:
            waiting, names = self._waiting(), self._with_moves(names)
            groups: dict[str, set[str]] = {}
            for f in names & waiting.keys():
                groups.setdefault(waiting[f], set()).add(f)
            if not groups:
                return {"ok": False, "code": "NOTHING", "error": "There is nothing to take back."}
            all_said = [self.undo(runs, only) for runs, only in groups.items()]
        ok = any(r["ok"] for r in all_said)
        text = " ".join(r.get("text") or r.get("error") or "" for r in all_said)
        return {"ok": ok, "text": text} if ok else {"ok": False, "code": all_said[0]["code"], "error": text}

    def _with_moves(self, names: Collection[str]) -> set[str]:
        """A file that was moved is one change under two names."""
        pairs = [pair for e in self.kernel.undo_stack if e.get("run") for pair in (e["revert"].get("moved") or {}).items()]
        return {*names, *(f for pair in pairs if {*pair} & {*names} for f in pair)}

    def what_changed(self, run_id: str) -> str:
        """One line for the person. Empty if the run changed nothing."""
        with self.kernel._lock:
            files, _ = self._changes(run_id)
            run = self._ended.get(run_id) or self._now.get(run_id)
            left, now = self._left(run_id), self._rights(files)
        new = [f for f, (was, mark, _) in files.items() if was is None and mark]
        gone = [f for f, (was, mark, _) in files.items() if was is not None and not mark]
        changed = [f for f, (was, mark, mode) in files.items() if was is not None and mark and (second_try._mark(was) != mark or mode is not None and now.get(f, mode) != mode)]
        moved = {f: n for f in gone for n in new if second_try._mark(files[f][0]) == files[n][1]}
        new, gone = [f for f in new if f not in moved.values()], [f for f in gone if f not in moved]
        parts = [f"{verb} {_some(names)}" for verb, names in (
            ("changed", changed), ("made", new), ("moved", [f"{a} to {b}" for a, b in moved.items()]), ("deleted", gone)) if names]
        if not parts and not left:
            return ""
        said = f"The agent {', '.join(parts[:-1])}{' and ' if len(parts) > 1 else ''}{parts[-1]}." if parts else "The agent ran commands."
        if run and run.against:
            said += f" A command wrote {_some(run.against)}, where a rule of yours keeps agents out."
        if left:
            said += f" Undo cannot take back {_some(left)}."
        return said

    def notices(self) -> list[dict[str, str]]:
        """The line after a run, until it is closed, taken back or followed by a run that changes files. After two runs at once there are two, the newest first."""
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
                if any(e.get("run_seen") for e in self._steps(run_id)) or ended is not None and ended.seen or run_id in done:
                    continue
                if text := self.what_changed(run_id):
                    what = "undo" if self._changes(run_id)[0] else "seen"
                    address = "/api/studio/agent/changes/{}?run=" + run_id
                    out.append({"text": text, "button": "Undo all of it" if what == "undo" else "OK", "call": address.format(what), "close": address.format("seen"), "quiet": True})
        return out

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

    def undo(self, run_id: str, only: Optional[Collection[str]] = None) -> dict[str, Any]:
        """Take back what this run did to the files. A file that somebody changed since, or in between, stays as it is and is named.
        `run_id`: see `_steps`. `only`: these files; without it all that the person has not kept."""
        from kvlink.studio.kernel import RevisionConflictError

        k = self.kernel
        with k._lock:
            if self._now.keys() & {*run_id.split("+")}:
                return {"ok": False, "code": "STILL_RUNS", "error": "The agent is still at work. Stop it first."}
            files, broken = self._changes(run_id)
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
                    return self._undo(run_id, files, own_steps, command, closed, copies, large, unkept, why, rest)
                except NotKept as e:  # without these, then. That can hold up others too
                    unkept, why = unkept | set(e.files), e.why
                except RevisionConflictError as e:
                    return {"ok": False, "code": "CHANGED_SINCE", "error": f"{shown_name(e.path)} changed in this moment. Nothing was taken back."}
                except NotRestored as e:
                    return {"ok": False, "code": "NOT_POSSIBLE", "error": str(e)}
                except OSError as e:
                    return {"ok": False, "code": "NOT_POSSIBLE", "error": f"A file could not be written ({e.strerror}). Nothing was taken back."}

    def _undo(self, run_id: str, files: dict[str, tuple[Optional[bytes], str, Optional[int]]], own_steps: list[dict[str, Any]], command: set[str],
              closed: set[str], copies: set[str], large: set[str], unkept: set[str], why: str, rest: Collection[str] = ()) -> dict[str, Any]:
        """`closed`, `copies`, `large`, `unkept`: files that stay, each for its reason. `rest`: files that nobody wants back."""
        k = self.kernel
        kept_in = {e["id"]: {*(e.get("run_kept") or ())} for e in own_steps}
        undo = f"{run_id} {time.time_ns()}" if rest or any(kept_in.values()) else run_id  # a second Undo of the same run is one of its own, with its own "Bring it back"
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
                    old = {f"{e['id']} {f}": (d, _files_of(e).get(f, "")) for e in own_steps for f, d in k._files_before(e).items() if f in stay | kept_in[e["id"]]}
                    # What stood in a file before the run may have been packed or copied before the run changed it, not later.
                    changed = max((i for i, e in enumerate(own_steps) for f, d in k._files_before(e).items() if d and f in stay | kept_in[e["id"]]), default=-1)
                    early = any(d is None and f in command for e in own_steps[:changed + 1] for f, d in k._files_before(e).items())
                    made = {f for f in command if early and f in files and files[f][0] is None}
                    more = set(undo_marks.only_copies(old, {f: m for f, m in now.items() if f not in stay}, command, made))
                    copies |= more
                stay |= more
            others = sorted(stay - copies - large - unkept - {*rest})
            kept = " ".join(f"{_some(sorted(names))} {reason}." for names, reason in (
                (others, "changed since, so it stays as it is"), (copies, "may be the only copy of a text that is gone, so it stays"),
                (large, "is too large to take back now, so it stays"), (unkept, f"could not be kept first, because {why}, so it stays")) if names)
            back = {f: v for f, v in files.items() if f not in stay}
            if not back:
                return {"ok": False, "code": "CHANGED_SINCE" if stay else "NOTHING", "error": kept or "There is nothing to take back."}
            before = {f: v[0] for f, v in back.items()}
            moved = {old: new for e in own_steps for old, new in (e["revert"].get("moved") or {}).items()}
            between: dict[str, dict[str, bytes]] = {}  # what stood in a file while the run went on
            for e in own_steps:
                for f, d in k._files_before(e).items():
                    if d is not None and f in back and f not in kept_in[e["id"]] and d != before[f]:
                        between.setdefault(f, {})[undo_marks.mark(d)] = d
            k._put_files({f: d for f, d in before.items() if f not in already}, marks={f: v[1] for f, v in back.items()},
                         keep=lambda was, put: self.stays_hidden(put, moved) or k.shelf.keep(undo, "Undo of a run of the agent", was, put, moved, {f: v[2] for f, v in back.items()}, {f: d.values() for f, d in between.items()}))
            self._set_rights({f: v[2] for f, v in back.items()})
            changed_steps, stays = [], sorted({*stay, *self._left(run_id)})
            for e in self._steps(run_id):
                own = _files_of(e)
                here = stay | kept_in.get(e["id"], set())
                if own and not own.keys() & here:
                    e["reverted"] = True
                    changed_steps.append((e, None))
                elif own and own.keys() - here:
                    changed_steps.append((e, e["revert"]))
                    e["revert"] = {**e["revert"], "files": [f for f in e["revert"]["files"] if f["path"] in here], "wrote": {f: m for f, m in own.items() if f in here}}
            text = " ".join(filter(None, [f"Taken back: {_some([f for f in back if f not in moved.values()] or list(back), 4)}.", kept]))
            self._back = {"run": undo, "steps": changed_steps}
            self._offer(undo, text)
        self._show(before, "undo:agent_run")
        return {"ok": True, "text": text, "stays": stays}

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
            place = self.kernel.guardrails.check_file_access(name, op="write", actor="human", audit=False)[0]
        except PermissionError:
            return True
        return not os.access(next((p for p in place.parents if p.exists()), place.parent), os.W_OK)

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
                    os.chmod(self.kernel.workspace_root / f, mode)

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
        for brick in loaded:  # a file that the agent made is not kept as one that is missing
            with contextlib.suppress(Exception):
                k.evict_brick(brick)
        with k._lock:  # and that is no step of its own
            k.undo_stack = [e for e in k.undo_stack if e["id"] in steps or e["kind"] != "kv_evict"]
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
_NO_SECRET = re.compile(r"[A-Za-z]*|(?:[a-z]+://)?(?:localhost|127\.0\.0\.1|0\.0\.0\.0|\[::1\])(?::\d+)?(?:/[a-z/]*)?")
_SECRET = re.compile(r"key|token|secret|pass|pwd|cred|auth|private|salt|seed|pin|dsn", re.I)
_ONLY_NAMES = frozenset("echo printf ls test [".split())  # they do not open the files that they name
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


# `curl` and `wget` send a file. To a program on this computer that is ordinary work; so each address counts, not a word somewhere in the line.
_POSTS = re.compile(r"(?<![\w.-])(?:curl(?=.*\s(?:-[a-zA-Z]*T|--upload-file|(?:-[a-zA-Z]*[dF]|--json|--data(?:-\w+)?|--form)[\s=]*['\"]?(?:[\w-]+=)?@))|wget(?=.*\s--(?:post|body)-file))")
_IN_ONE_PIECE = re.compile(r"""(?:'[^']*'|"(?:[^"\\]|\\.)*"|\\.|[^;&|\n'"\\])+""")
_WORD = re.compile(r"""(?:'[^']*'|"(?:[^"\\]|\\.)*"|\\.|[^\s\\])+""")
_VALUE_BEHIND = "AbcCdDeEFhHKmoPQrtTuUwxXyYz"  # curl: these letters take the next word, or the rest of this one
_NO_VALUE = frozenset("--silent --show-error --fail --fail-with-body --location --insecure --include --head --verbose --compressed --globoff --get --http1.1 --http2 "
                      "--no-buffer --no-progress-meter --progress-bar --parallel --remote-name --remote-header-name --ipv4 --ipv6 --create-dirs --location-trusted "
                      "--quiet --no-verbose --no-check-certificate --server-response --content-on-error --spider --debug --no-proxy --continue --timestamping".split())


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
        if not places or not all(map(_on_this_computer, places)):
            return True
    return False


def _on_this_computer(address: str) -> bool:
    with contextlib.suppress(ValueError):
        host = urllib.parse.urlsplit(address if "://" in address else f"//{address}").hostname or ""
        return host == "localhost" or host.endswith(".localhost") or host in ("::1", "0.0.0.0") or bool(re.fullmatch(r"127(?:\.\d{1,3}){3}", host))
    return False


_HERE = re.compile(r"(?:localhost|127(?:\.\d{1,3}){3}|0\.0\.0\.0|\[::1\]):(\d+)")


def _ports() -> set[str]:
    """Where a KVDeck of this person listens now."""
    return {p.stem for p in notices_folder().glob("*.json")}


# A step into a folder, also `cd -P docs` and `pushd docs`, and with its output sent somewhere.
_GOES = re.compile(r"""[\s({]*(?:(?:builtin|command)\s+)?(?:cd|pushd)\s+(?:-[LPe@n]+\s+|--\s+)*('[^']*'|"[^"]*"|(?:[^\s'"\\<>-]|\\.)(?:[^\s'"\\<>]|\\.)*)\s*(?:\d*>{1,2}\s*[^\s<>]+\s*)*$""")
_IN_QUOTES = re.compile(r"""'[^']*'|"(?:[^"\\]|\\.)*\"""")
_WITH_QUOTES = re.compile(r"""(>?)\s*((?:[^\s'"<>();&|`]*(?:'[^']*'|"(?:[^"\\]|\\.)*"))+[^\s'"<>();&|`]*)""")
_QUOTED = re.compile(r"""\\.|(?:(?<=\s)|^)#[^\n]*|'[^']*'|"(?:[^"\\]|\\.)*\"""")
_LONE_STAR = re.compile(r"(?<![^\W\d])(?<![./*-])\*+(?![./*-])(?![^\W\d])")
# Here a star in quotes is a list of files all the same: what is in the quotes is run, or it is a pattern of names. Or it is not sure where the quotes end.
_STAR_COUNTS = re.compile(r"\$\(|\$'|`|<<|(?:^|[^\w.-])(?:(?:ba|z|da|fi|k)?sh|eval|watch|su|find|git\s+rm)\s|\b(?:system|popen|subprocess|child_process|i?glob)\b")


def _no_sums(command: str) -> str:
    """Without stars in quotes that no letter, dot or slash touches: in `python3 -c "print(2 * 3)"` and `select * from users` they name no files."""
    if _STAR_COUNTS.search(command):
        return command
    quoted = [m.span() for m in _QUOTED.finditer(command)]
    return _LONE_STAR.sub(lambda m: " " if any(a < m.start() < b for a, b in quoted) else m[0], command)


def _below(folder: str, name: str) -> str:
    return name if folder == "." else os.path.join(folder, name)


def _braces(name: str) -> list[str]:
    m = re.search(r"\{([^{}]*,[^{}]*)\}", name)
    return [n for alt in m.group(1).split(",") for n in _braces(name[:m.start()] + alt + name[m.end():])][:MOST_BRACES] if m else [name]

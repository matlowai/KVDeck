"""Where Studio keeps the graph of a project and its lenses: in the state folder of the person.

Until December 26, 2026 they lay in the project, in `.kvstudio/`. Git took them along (`git add -A`), and after a change of the
branch Studio wrote them again, so that Git refused to go back. Ignoring them would not have been enough: once they are
committed, Git compares them all the same.

    STATE/graph/NAME/graph.json      files, links, orders
    STATE/graph/NAME/lenses/*.json
    STATE/graph/NAME/folder.json     whose they are, so that a renamed project finds them, and what was read in the project

In the project they are only read: the graph as long as there is none here, as after `git clone`, and a lens each time that
somebody has changed its file. What people write themselves (`guardrails.json`, `class.json`, `skins/`) stays there.
"""
from __future__ import annotations

import contextlib
import hashlib
import itertools
import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional

from kvlink import git_safe
from kvlink.known_folder import KnownFolder
from kvlink.paths import owner_only
from kvlink.studio.cuts import project_name

GRAPH = "graph.json"
OURS = (GRAPH, "lenses/code_default.json", "lenses/book_manuscript.json")  # what Studio itself has written there, unasked


def _mark(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class GraphPlace(KnownFolder):
    def __init__(self, project: Path, state: Path) -> None:
        super().__init__(project)
        self.in_project, self._all = project / ".kvstudio", state / "graph"
        self.folder = self._find()
        self._note = self._read_note(self.folder)
        self._read: dict[str, str] = dict(self._note.get("read") or {})  # file in the project -> hash of what was read there
        self._mine = False  # whether it is written down in this run whose folder it is
        self.committed: list[str] = []  # of OURS, those that Git has
        self.unsaved = False  # whether one of them is not as in the last commit

    @staticmethod
    def _read_note(folder: Path) -> dict[str, Any]:
        with contextlib.suppress(OSError, ValueError):
            note = json.loads((folder / "folder.json").read_bytes())
            if isinstance(note, dict) and all(isinstance(note.get(k, {}), dict) for k in ("inside", "read")):
                return note
        return {}

    def _find(self) -> Path:
        notes = {f.parent: note for f in sorted(self._all.glob("*/folder.json")) if (note := self._read_note(f.parent)).get("path")}

        def restored(note: dict[str, Any]) -> bool:
            """The same path with new numbers and most of the names, as from a backup or a new clone."""
            was = note.get("inside") or {}
            return note["path"] == str(self.project) and 2 * len(was.keys() & self._inside.keys()) >= len(was)

        free = (self._all / f"{project_name(self.project)}{f'_{n}' if n else ''}" for n in itertools.count())
        return (
            next((f for sure in (True, False) for f, note in notes.items() if self._is_mine(note, sure)), None)
            or next((f for f, note in notes.items() if restored(note)), None)
            or next(f for f in free if f not in notes)
        )

    def was_renamed(self) -> bool:
        """The project had another path when its folder here was written to last."""
        return self._note.get("path") not in (None, str(self.project))

    def ready(self) -> Path:
        """The folder, to write into. The first time in a run it is written down whose it is: a new project has nothing in it at its start."""
        if not self._mine or not self.folder.is_dir():
            self._all.parent.mkdir(parents=True, exist_ok=True)
            for folder in (self._all, self.folder):
                folder.mkdir(exist_ok=True)
                owner_only(folder, 0o700)
            self._inside = self._look()
            self.note()
            self._mine = True
        return self.folder

    def note(self, **more: Any) -> None:
        new = {**self._note, **self._whose(), "read": self._read, **more}
        if new != self._note or not (self.folder / "folder.json").exists():
            aside = self.folder / f".{os.getpid()}_folder.json"
            aside.write_text(json.dumps(new), encoding="utf-8")
            os.replace(aside, self.folder / "folder.json")
            self._note = new

    # --- what lies in the project ---

    def new_in_project(self, name: str) -> Optional[str]:
        """The text of this file in the project, if it is not the one that was taken over last."""
        with contextlib.suppress(OSError, ValueError):
            data = (self.in_project / name).read_bytes()
            if self._read.get(name) != _mark(data):
                return data.decode("utf-8")
        return None

    def took(self, texts: Mapping[str, str]) -> None:
        self._read.update({name: _mark(text.encode("utf-8")) for name, text in texts.items()})
        self.ready()
        self.note()

    def _in_git(self, *how: str) -> Optional[set[str]]:
        """Those of OURS that `git ls-files` names. None: Git does not answer, or this is no project of Git."""
        with contextlib.suppress(Exception):
            got = git_safe.run(self.project, "ls-files", "-z", *how, "--", *(f".kvstudio/{n}" for n in OURS), timeout=5)
            if got.returncode == 0:
                return {os.fsdecode(n).removeprefix(".kvstudio/") for n in got.stdout.split(b"\0") if n}
        return None

    def clear_up(self, hidden: bool = False) -> None:
        """Called when everything that was read in the project is saved here. Of what Studio itself has left there, the files that the next
        `git add -A` would take along go, if nobody has changed them since. What Git has already is the person's to decide, and what
        Git ignores, or a project without Git, bothers nobody: another computer may still begin with it, where the folder is shared.
        `hidden`: the graph knows files that are hidden from models. An old one can have their headings, so it goes there too."""
        there = [n for n in OURS if (self.in_project / n).is_file()]
        if not there or any((self.project / p).is_symlink() for n in there for p in (f".kvstudio/{n}", ".kvstudio/lenses", ".kvstudio")):
            return
        in_git = self._in_git()
        go = (self._in_git("--others", "--exclude-standard") or set()).intersection(there)
        if hidden and GRAPH in there and (GRAPH not in in_git if in_git is not None else not any(os.path.lexists(p / ".git") for p in (self.project, *self.project.parents))):
            go.add(GRAPH)
        for name in go:
            with contextlib.suppress(OSError):
                file = self.in_project / name
                if (self.folder / name).is_file() and _mark(file.read_bytes()) == self._read.get(name):
                    file.unlink()
        for folder in (self.in_project / "lenses", self.in_project):
            with contextlib.suppress(OSError):  # something else is in it
                folder.rmdir()
        if not self._note.get("told"):
            self.committed = sorted((in_git or set()).intersection(there))
            self.unsaved = bool(self.committed and self._in_git("--modified"))

    def notices(self) -> list[dict[str, str]]:
        """Once, for a project whose history has these files."""
        if not self.committed or self._note.get("told"):
            return []
        names = [f".kvstudio/{n}" for n in self.committed]
        text = (
            f"KVDeck used to write {' and '.join(names)} into this project, and {'it is' if len(names) == 1 else 'they are'} in Git. It keeps such things outside "
            f"the project now and no longer changes {'this file' if len(names) == 1 else 'these files'}. To take {'it' if len(names) == 1 else 'them'} out, "
            f"run this in the project folder and commit: git rm -f {' '.join(names)}"
        )
        if self.unsaved:
            text += " (Until then Git may refuse to change the branch, because KVDeck's last changes there are not committed.)"
        return [{"text": text, "button": "OK", "call": "/api/studio/graph/seen", "close": "/api/studio/graph/seen"}]

    def seen(self) -> None:
        self.ready()
        self.note(told=True)

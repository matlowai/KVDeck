"""Where `kvdeck chat` and `kvdeckd` keep talks, and how they find them again.

New ones go to the state folder of the person: in the project a model reads them with an ordinary command (`grep -r`). What older versions
have left there stays as it is. `-c` and `/talks` look at both places, and only `/talks move` takes the old ones out.

    STATE/chat/NAME/         .kv_os/ and .kvcore/ with the names that they had in the project, and .kv_os/folder.json: whose they are
    STATE/chat/NAME/moved/   the same, brought by `/talks move`

The setting is "home" or "project": KVDECK_TALKS, or "talks" in ~/.config/kvdeck/settings.json. If nothing is set, it is "project" where the
state folder cannot be written, and in a container with a mounted project: there it lies in the container's own layer, and the project does not.
"""
from __future__ import annotations

import contextlib
import filecmp
import itertools
import json
import math
import os
import re
import shlex
import shutil
import time
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Optional, Sequence

from kvlink import git_safe
from kvlink.known_folder import KnownFolder
from kvlink.shown_name import shown_name

NEAR_S = 600  # two talks that ended so close to each other: the person hears which one is taken
NOTES = ("wrap_deltas.jsonl", "scars.jsonl")  # about talks, in a core
CORE_FILES = (*NOTES, "manifest.json", "basis.json", "l3_events.jsonl", "l3_lessons.md", "l3_concept_map.md", "world_mounts.json", "reflexes.json")


@dataclass
class Talk:
    path: Path
    at: float  # the time of its last entry
    question: str  # the last one
    begins: bytes  # its first line has a number of its own, which only copies share
    doubt: str = ""  # why it may be a talk of another person or of another folder

    def when(self) -> str:
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(self.at))


def state_root() -> Path:
    from kvlink.studio.cuts import state_folder  # late: `kvlink.studio` loads a lot

    return state_folder(Path.home() / ".local" / "state" / "kvlink" / "studio_audit.jsonl")


def _there(path: Path) -> Path:
    return next(p for p in (path, *path.parents) if p.exists())


def ends_soon(path: Path) -> bool:
    """It lies in the own layer of a container, which goes with it: we are in a container, and the path is on the same disk as "/"."""
    if not (os.path.exists("/.dockerenv") or os.path.exists("/run/.containerenv") or "KUBERNETES_SERVICE_HOST" in os.environ):
        return False
    return _there(path).stat().st_dev == os.stat("/").st_dev


def _read(path: Path) -> dict[str, Any]:
    with contextlib.suppress(OSError, ValueError):
        return data if isinstance(data := json.loads(path.read_bytes()), dict) else {}
    return {}


FORGOTTEN = "forgotten.jsonl"


def _files(place: Path) -> list[Path]:
    return [place / "session.jsonl", *sorted(place.glob("sessions/*.jsonl"))]


def _last(path: Path) -> Optional[Talk]:
    """What stands at the end of a talk. None: there is no question in it."""
    try:
        f = open(path, "rb")
    except OSError as exc:  # `begins` is its name: it is like no other
        return Talk(path, path.lstat().st_mtime, "", os.fsencode(path), f"it cannot be read ({exc.strerror})") if isinstance(exc, PermissionError) else None
    with contextlib.suppress(OSError), f:
        begins, size = f.read(100), f.seek(0, os.SEEK_END)
        for start in dict.fromkeys((max(size - (1 << 20), 0), 0)):
            f.seek(start)
            at = 0.0
            for line in reversed(f.read().split(b"\n")):
                with contextlib.suppress(ValueError, TypeError, AttributeError):  # cut off, or no line of a talk
                    said = json.loads(line)
                    at = at or float(said.get("timestamp") or 0)
                    if said.get("user_text"):
                        return Talk(path, at, str(said["user_text"]), begins)
    return None


def kept_at(core: Path) -> Path:
    """A core that is not where its name in the project says."""
    for p in (core, *core.parents):
        if p.name in (".kvcore", ".kv_os"):
            return TalkPlace(p.parent).find(core)
    return core


class TalkPlace(KnownFolder):
    def __init__(self, project: str | Path, *, given: Optional[Path] = None) -> None:
        """`given`: a folder for everything that this start writes. Then no other is looked at."""
        self.project = Path(project).resolve()
        self.begins: dict[Optional[Path], Path] = {}  # a file that is not there yet -> the talk that goes on in it
        self.said: list[str] = []  # for the person
        self.taken: Optional[Talk] = None  # with which `-c` goes on
        self.seen_first: dict[float, float] = {}  # a time to come in the list of forgotten files -> when that line was seen here first
        self._own_rows: tuple[Any, list[dict[str, Any]]] = (None, [])
        self.given, self.in_project, self._unasked = given is not None, False, ""  # `_unasked`: why it is the project although nobody has said so
        if given is not None:
            self.folder, self.kvcore = given, given / "kvcore"
            return
        wish = os.environ.get("KVDECK_TALKS") or _read(Path.home() / ".config" / "kvdeck" / "settings.json").get("talks")
        if wish and wish not in ("home", "project"):
            self.said.append(f"The setting for talks is {wish!r}. Known are home and project.")
            wish = None
        super().__init__(self.project)
        self._all = state_root() / "chat"
        self._unasked = "" if wish else "cannot be written to" if not os.access(_there(self._all), os.W_OK) else "ends with the container" if ends_soon(self._all) and not ends_soon(self.project) else ""
        self.in_project = wish == "project" or bool(self._unasked)
        self._home = self._find_home()
        here = self.project if self.in_project else self._home
        self.folder, self.kvcore = here / ".kv_os", here / ".kvcore"

    # --- which folder in the state folder belongs to this project ---

    def _find_home(self) -> Path:
        from kvlink.studio.cuts import project_name

        self._others = {f.parents[1]: note for f in sorted(self._all.glob("*/.kv_os/folder.json")) if (note := _read(f)).get("path")}
        free = (self._all / f"{project_name(self.project)}{f'_{n}' if n else ''}" for n in itertools.count())
        mine = self._mine_of(self._others.items()) or next(f for f in free if f not in self._others)
        self._others.pop(mine, None)
        return mine

    def note(self, **more: Any) -> None:
        """Whose it is, before each writing: a new project has nothing in it at first."""
        if self.given:
            return
        file = self.folder / "folder.json"
        if not self.in_project:
            with contextlib.suppress(OSError):
                (self.project / ".kvdeck").mkdir(exist_ok=True)  # by its number a renamed folder is known again, also one that was empty. Git does not see empty folders
        with contextlib.suppress(OSError):
            self._inside = self._look()
            new = {**(was := _read(file)), **self._whose(), **more}
            if not self.in_project:
                self._all.parent.mkdir(parents=True, exist_ok=True)
                for folder in (self._all, self._home):
                    folder.mkdir(exist_ok=True, mode=0o700)
            self.folder.mkdir(exist_ok=True)
            if new != was:
                aside = file.with_name(f".{os.getpid()}_folder.json")
                aside.write_text(json.dumps(new), encoding="utf-8")
                os.replace(aside, file)

    # --- what was forgotten ---

    def forget_files(self, names: Iterable[str], at: Optional[float] = None, notes: Optional[dict[str, Any]] = None, part: Collection[str] = (), last: bool = False) -> str:
        """Written down for all talks of this project, also those that are not open, and for Studio, which writes here too. Returns why it could not be.
        `notes`: the line about the notes that go with the file (`forgotten_notes.row_of`). `part`: only this part of the file was forgotten, under
        each of these names. Then no list leaves the file out, except when it was the `last` part of it: then those that load the whole file do."""
        at = at or time.time()
        said: list[dict[str, Any]] = [{"part": sorted(part), "of": sorted(names), "at": at}] if part else []
        said += [{"name": n, "at": at, "sure": True, **({"part_only": True} if part else {})} for n in names if last or not part]  # "sure": see `unsure`
        rows = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in (*said, *([notes] if notes else [])))
        try:
            self.note()
            self.folder.mkdir(parents=True, exist_ok=True)
            fd = os.open(self.folder / FORGOTTEN, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o666 if self.in_project else 0o600)
            with os.fdopen(fd, "ab") as f:
                f.write(rows.encode("utf-8", errors="replace"))
        except OSError as exc:
            return exc.strerror or str(exc)
        return ""

    def theirs(self) -> str:
        """Why the list of forgotten files in the project may be of somebody else, although this person keeps talks there. Or nothing."""
        if self.given or not self.in_project:
            return ""
        return "Git is at work" if self._git_at_work() else self._doubt()(self.folder / FORGOTTEN)

    def own_rows(self) -> list[dict[str, Any]]:
        """As `forgotten_rows`, without a list that may have come with the project: because of that one no list loads a file, but nothing is deleted."""
        if (seen := self.forgotten_stamp()) != self._own_rows[0] or any(row["at"] > time.time() + 1 for row in self._own_rows[1]):  # or the clock was put right since
            foreign = self.project / ".kv_os"
            self._own_rows = seen, self.forgotten_rows([p for p in self.places() if self.given or p != foreign or self.in_project and not self.theirs()])
        return self._own_rows[1]

    def forgotten_stamp(self) -> list[tuple[str, int, int]]:
        """Another one as soon as somebody has forgotten a file."""
        seen = [(".git", 0, 0)] if self.in_project and self._git_at_work() else []  # what it brings is known as its own only when it is through
        for place in self.places():
            with contextlib.suppress(OSError):
                st = (place / FORGOTTEN).stat()
                seen.append((str(place), st.st_mtime_ns, st.st_size))
        return seen

    def forgotten_rows(self, places: Optional[Iterable[Path]] = None) -> list[dict[str, Any]]:
        out = []
        for place in self.places() if places is None else places:
            with contextlib.suppress(OSError):
                file = place / FORGOTTEN
                now, below, rows = min(file.stat().st_mtime, time.time()), math.inf, []
                for line in reversed(file.read_bytes().split(b"\n")):
                    with contextlib.suppress(ValueError, TypeError, KeyError):  # a line that broke off
                        row = json.loads(line)
                        at = said = float(row["at"])
                        # A folder from elsewhere, or a clock that was ahead, can name a time to come, and the file could not be loaded until then.
                        # Such a line counts from when it was seen first, and is not younger than those below it. One second: the disk's clock runs a little behind.
                        if said in self.seen_first or said > now + 1:
                            at = min(self.seen_first.setdefault(said, now), below)
                        below = min(below, at)
                        rows.append({**row, "at": at})
                out += reversed(rows)
        return out

    def forgotten(self, rows: Optional[list[dict[str, Any]]] = None, whole: bool = False) -> dict[str, float]:
        """File -> when /forget, or Forget in Studio, took it out for the last time. What was kept before that must not load it again.
        `whole`: without files of which only a part was forgotten."""
        out: dict[str, float] = {}
        for row in self.forgotten_rows() if rows is None else rows:
            if row.get("name") and not (whole and row.get("part_only")):
                out[str(row["name"])] = max(out.get(str(row["name"]), 0.0), row["at"])
        return out

    def unsure(self, rows: list[dict[str, Any]], renames: Collection[tuple[str, str]]) -> set[tuple[str, float]]:
        """Files, each with the time at which a version of KVDeck until December 27, 2026 forgot it together with others. After a rename it wrote down every name that the
        file ever had, also one that a new file has now, and nobody can tell which of them was meant, or whose text lies under it. Only the name
        is sure to which all others lead by known `renames`, and what was written alone."""
        from kvlink.studio.undo_marks import names_of  # late: `kvlink.studio` loads a lot

        together: dict[float, set[str]] = {}
        for row in rows:
            if row.get("name") and not row.get("sure"):
                together.setdefault(row["at"], set()).add(str(row["name"]))
        later = lambda n: names_of([n], renames, later=True)  # noqa: E731
        return {(n, at) for at, names in together.items() if len(names) > 1 for n in names if later(n) & names != {n} or any(n not in later(m) for m in names)}

    def forgotten_parts(self, rows: list[dict[str, Any]]) -> dict[tuple[str, str], float]:
        """File and name of a part -> when that part was forgotten last. "" is what was loaded as the whole file, while parts of it stayed."""
        return {(str(n), str(p)): r["at"] for r in sorted(rows, key=lambda r: r["at"]) if isinstance(r.get("part"), list) and isinstance(r.get("of"), list) for n in r["of"] for p in r["part"]}

    # --- talks ---

    def _roots(self) -> list[Path]:
        """Folders with `.kv_os` and `.kvcore`. New things go into the first."""
        return [] if self.given else list(dict.fromkeys([self.folder.parent, self._home, *sorted(self._home.glob("moved*")), self.project]))

    def talk_files(self) -> list[Path]:
        return [f for place in self.places() for f in _files(place)]

    def places(self) -> list[Path]:
        return [r / ".kv_os" for r in self._roots()] or [self.folder]

    def _top(self) -> Optional[Path]:
        return next((p for p in (self.project, *self.project.parents) if (p / ".git").is_file() or (p / ".git" / "HEAD").exists()), None)

    @staticmethod
    def _git_folder(top: Path) -> Path:
        git = top / ".git"
        return top / git.read_text().removeprefix("gitdir:").strip() if git.is_file() else git

    def _git_at_work(self) -> bool:
        """It writes the files first and its index last, and until then nobody can tell that they are its own."""
        with contextlib.suppress(OSError, ValueError):
            return (top := self._top()) is not None and (self._git_folder(top) / "index.lock").exists()
        return True

    def _in_git(self) -> Optional[set[str]]:
        """None: Git gives no answer about this folder."""
        with contextlib.suppress(Exception):
            got = git_safe.run(self.project, "ls-files", "-z", "--", ".kv_os", ".kvcore")
            if got.returncode == 0:
                return {os.fsdecode(n) for n in got.stdout.split(b"\0") if n}
        # Not installed, or it does not trust the folder, as root in a container. The names of the files stand in its index as they are.
        top = self._top()
        if top is None:
            return set()  # an empty `.git` is no repository
        with contextlib.suppress(OSError, ValueError):
            index = self._git_folder(top) / "index"
            data = index.read_bytes() if index.exists() else b"DIRC\0\0\0\2"
            if data[4:8] in (b"\0\0\0\2", b"\0\0\0\3") and b"link\0" not in data:  # else names are shortened, or stand in another file
                here = b"" if top == self.project else os.fsencode(self.project.relative_to(top).as_posix()) + b"/"
                return {os.fsdecode(n) for n in re.findall(re.escape(here) + rb"(\.kv(?:_os|core)/[^\0]+)\0", data)}
        return None

    def _not_mine(self, path: Path, in_git: Optional[set[str]]) -> str:
        """In a container the numbers of users say nothing, and what root wrote on a computer came from one."""
        try:
            if hasattr(os, "geteuid") and not self._unasked and path.stat().st_uid not in (0, os.geteuid()):
                return "it belongs to another user"
        except OSError as exc:
            return f"it cannot be read ({exc.strerror})"
        return "it may be in Git" if in_git is None else "it is in Git" if path.relative_to(self.project).as_posix() in in_git else ""

    def _doubt(self) -> Callable[[Path], str]:
        """Why a talk that lies in the project may be a talk of another person or of another folder."""
        note, in_git = _read(self.project / ".kv_os" / "folder.json"), self._in_git()
        held = f"it was held in {shown_name(note['path'])}" if note.get("path") not in (None, str(self.project)) and not self._is_mine(note) else ""
        return lambda path: held or self._not_mine(path, in_git)

    def talks(self) -> list[Talk]:
        """The newest first, by what stands in them: a copy, Git or a backup gives a file any date."""
        found = [t for place in self.places() for t in map(_last, _files(place)) if t]
        old = self.project / ".kv_os"
        if not self.given and (here := [t for t in found if t.path.is_relative_to(old)]):
            doubt = self._doubt()
            for talk in here:
                talk.doubt = talk.doubt or doubt(talk.path)
        kept: list[Talk] = []
        # The longest first, not the newest: a clock that was ahead would put a talk before the copy in which it went on.
        for talk in sorted(found, key=lambda t: t.path.stat().st_size if t.path.exists() else 0, reverse=True):
            with contextlib.suppress(OSError):  # it is gone meanwhile
                if not any(k.begins == talk.begins and (talk.doubt or not k.doubt) and k.path.read_bytes().startswith(talk.path.read_bytes()) for k in kept):
                    kept.append(talk)  # else somebody went on with a copy of it
        return sorted(kept, key=lambda t: t.at, reverse=True)

    def newest(self) -> Optional[Talk]:
        """The one that `-c` takes. If it could well be another one, the person hears so. One that is perhaps not theirs is named and not taken,
        unless they have chosen to keep talks in the project, where these travel along."""
        talks = self.talks()
        if not talks:
            said = "There is no earlier conversation of this folder."
            for folder, note in self._others.items():  # a name used again, or a folder that came from another disk
                path = Path(note["path"])
                if (path == self.project or (path.name == self.project.name or note.get("ino") == self._own.get("ino")) and not path.exists()) and (talk := _last(folder / ".kv_os" / "session.jsonl")):
                    said += f" Another folder {shown_name(path)} had one: kvdeck chat --session {shlex.quote(str(talk.path))}"
            self.said.append(said)
            return None
        self.taken = next((t for t in talks if not t.doubt), next((t for t in talks if t.question), None) if self.in_project and not self._unasked else None)
        if not (taken := self.taken):
            self.said.append(f"No earlier talk here is surely yours. The newest is of {talks[0].when()}, but {talks[0].doubt}. To go on with it: kvdeck chat --session {shlex.quote(str(talks[0].path))}")
            return None
        other = next((t for t in talks if t is not taken and t.at > taken.at - NEAR_S), None)
        if taken.doubt or other:
            more = " Without -c a new one begins."
            if other:
                more = f" Another one is {'newer' if other.at > taken.at else 'about as new'}{other.doubt and f', but {other.doubt}'}: kvdeck chat --session {shlex.quote(str(other.path))}"
            self.said.append(f"This goes on with the talk of {taken.when()}, {taken.path}{taken.doubt and f' ({taken.doubt}, so it may not be yours)'}.{more}")
        return taken

    def go_on(self, talk: Talk) -> Path:
        """The file in which it goes on. A talk from another place stays there as it is, and a copy goes on here."""
        if talk.path.is_relative_to(self.folder):
            return talk.path
        file = self.folder / "session.jsonl"
        if file.exists():
            file = self.folder / "sessions" / f"session_{int(time.time() * 1000)}.jsonl"
        self.begins[file] = talk.path
        return file

    def named(self, path: Path) -> Path:
        """`--session FILE`. With a talk of another folder, or one in the project that is perhaps not theirs, a copy goes on here: `-c` finds
        that one from then on, and what this person says is not written into a file of others, or into Git."""
        path = self.find(self.project / path)
        if not self.given and path.is_file() and not path.is_relative_to(self.folder) and not path.is_relative_to(self._home):
            others = path.is_relative_to(self._all) or path.is_relative_to(self.project / ".kv_os") and self._doubt()(path)
            if others and (talk := _last(path)):
                file = self.go_on(talk)
                self.said.append(f"This goes on in a copy, which -c finds from now on: {file}")
                return file
        return path

    def find(self, path: Path) -> Path:
        """What the person names, also if it is kept elsewhere now: `.kvcore`, `.kv_os/cores/NAME`, `.kv_os/session.jsonl`."""

        def there(p: Path) -> bool:
            return p.exists() and (p.suffix != ".kvcore" and p.name != ".kvcore" or any((p / n).is_file() for n in ("manifest.json", "01_soul/basis.json")))

        if there(path) or not path.is_relative_to(self.project) or path.relative_to(self.project).parts[:1] not in ((".kv_os",), (".kvcore",)):
            return path
        return next((p for r in self._roots() if there(p := r / path.relative_to(self.project))), path)

    # --- what older versions have left in the project ---

    def _old(self) -> list[Path]:
        """Only what KVDeck itself has written about talks. Of `.kvcore` nothing, if there are no notes about talks in it."""
        base, core = self.project / ".kv_os", self.project / ".kvcore"
        found = [p for p in _files(base) if p.is_file() and (_last(p) or p.name.startswith("session"))]
        found += [p for p in sorted(base.glob("pi_told/*.json")) if re.fullmatch(r"[0-9a-f]{12,64}", p.stem)]
        cores = [*sorted(base.glob("cores/*.kvcore")), *([core] if any(p.is_file() and p.stat().st_size for p in (core / "02_episodic" / n for n in NOTES)) else [])]
        found += [p for c in cores for p in sorted(c.rglob("*")) if p.name in CORE_FILES and p.is_file()]
        return [*found, base / "folder.json"] if found and (base / "folder.json").is_file() else found

    def at_start(self, *, seen: bool = True) -> list[str]:
        """What the person hears before the first question. `seen`: False if it goes to a place where perhaps nobody reads it."""
        if self._unasked:
            if not _read(self.folder / "folder.json").get("told"):
                self.said.append(f"Your home folder here {self._unasked}, so talks are kept in the project (.kv_os). KVDECK_TALKS=home or =project settles it.")
                self.note(told=seen)
        elif not self.given and not self.in_project and not _read(self.folder / "folder.json").get("told") and self._old():
            self.said.append(f"Earlier talks of this project are in {self.project / '.kv_os'}. They stay there and -c finds them, but a model can find them too, "
                             "if it searches there with a command. /talks move brings them to your home folder.")
            if seen:
                self.note(told=True)
        said, self.said = self.said, []
        return said

    @staticmethod
    def _on_the_disk(to: Path, names: Sequence[Path]) -> None:
        """The copies and their names are written out before anything goes. Only these: `os.sync` waits for every disk of the computer, for minutes if
        something large goes to a slow USB drive just then (seen on December 30, 2026)."""
        for path in [*(to / n for n in names), *sorted({f for n in names for f in (to / n).parents if f.is_relative_to(to.parent)})]:
            with contextlib.suppress(OSError):  # not copied, or a system that opens no folders
                fd = os.open(path, os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)

    def move(self, open_now: Optional[Path] = None) -> str:
        """Copy, compare, and only when all copies are written take the old ones out of the project."""
        if self.given or self.in_project:
            return "By your setting (KVDECK_TALKS) talks are kept in the project. Nothing was moved."
        names = [p.relative_to(self.project) for p in self._old() if p != open_now]
        if not names:
            return "There are no talks of older versions in the project, or only the one that is open now."
        self.note(told=True)
        in_git, ending = self._in_git(), ends_soon(self._home)
        why = {n: "the home folder ends with the container" if ending else "behind a link" if (p := self.project / n).resolve() != p else self._not_mine(p, in_git) for n in names}

        def same(name: Path) -> bool:
            with contextlib.suppress(OSError):
                return filecmp.cmp(self.project / name, to / name, shallow=False)
            return False

        # What an older version has written since the last move goes into a folder of its own.
        for to in (self._home / f"moved{f'_{n}' if n else ''}" for n in itertools.count()):
            if all(same(name) or not (to / name).exists() for name in names):
                break
        stays: Counter[str] = Counter()
        for name in names:
            with contextlib.suppress(OSError):  # then it is not the same
                if not why[name] and not (to / name).exists():  # what stays is not copied: in the home folder it would count as theirs
                    (to / name).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(self.project / name, part := to / f"{name}.part")
                    os.replace(part, to / name)
        self._on_the_disk(to, names)
        # Of a core first what makes it one, last what tells `_old` that it is ours: broken off here, the next `move` goes on.
        for name in sorted(names, key=lambda n: (n.name in (*NOTES, "folder.json")) - (n.name in ("manifest.json", "basis.json"))):
            path = self.project / name
            try:
                if reason := why[name] or ("" if same(name) else "it cannot be copied"):
                    stays[reason] += 1
                else:
                    path.unlink()
            except OSError as exc:
                stays[exc.strerror or str(exc)] += 1
        for folder in sorted({f for n in names for f in n.parents if f.parts}, reverse=True):
            with contextlib.suppress(OSError):  # something else is in it
                (self.project / folder).rmdir()
        left = f" Still in the project, where a model can read them: {', '.join(f'{n} ({why})' for why, n in stays.items())}." if stays else ""
        gone = len(names) - sum(stays.values())
        return f"Taken out of the project: {gone} of {len(names)} files.{f' They are in {to}.' if gone else ''}{left}"

    def listed(self, now: Optional[Path] = None) -> str:
        """`/talks`: all that begin in one folder go into one file, so each file has its talks below it, the newest first."""
        from kvlink.os_core.session_tree import SessionTree  # late: it loads a lot

        rows = []
        for t in self.talks():
            rows.append(f"{t.path}{t.doubt and f' ({t.doubt})'}")
            talks: dict[str, Any] = {}  # the first question of each -> the last one
            first: dict[Optional[str], str] = {}
            with contextlib.suppress(OSError):
                for n in SessionTree(t.path).nodes.values():
                    first[n.node_id] = first.get(n.parent_id) or (n.node_id if n.user_text else "")
                    if n.user_text:
                        talks[first[n.node_id]] = n
            for n in sorted(talks.values(), key=lambda n: n.timestamp, reverse=True):
                row = f"  {replace(t, at=n.timestamp).when()}  {' '.join(shown_name(n.user_text).split())[:60]}"
                rows.append(row + (f"  /switch {n.node_id}" if t.path == now else ""))
        return "\n".join([*rows, f"New ones go to {self.folder}. kvdeck chat --session FILE goes on with the last one in a file, /talks move brings old ones out of the project."])

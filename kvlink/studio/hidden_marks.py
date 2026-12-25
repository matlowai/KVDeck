"""A file that the person hid by name stays hidden when another program gives it another name.

A rule knows a name. For every name in the person's rules, KVDeck notes what the file is: its number in the file system with
its time of birth, and a keyed hash of its text, also of the seven texts before. When a program of KVDeck is asked about some
file, `find` says whether it is one of these. So it does not matter whether KVDeck ran when the file was renamed.

- The same number and birth: the same file, whatever stands in it now. A new file that gets the number of a deleted one has
  another birth. Where the file system tells no birth, only the text counts.
- Exactly the same text in a file made after the rule: the same file if the hidden name is gone, for example after `git switch`.
  While the hidden name is there it is a copy, and hidden only as long as nobody changes it.
- A hidden folder that is gone: the folder with its number, or a new one that holds half of its files and mostly them. A
  single file of it, if git (or a copy) made it anew with the same text. A file that somebody moved out has kept its number
  and is open, as is everything that is taken out of a hidden folder that still exists.

Similar text does not count: it would hide the cleaned `config.example` and the next note from the same template.

The notes are kept beside the list of cuts, never in the project, with a key and a seal, for their owner only. Whoever can
read notes and key can test guesses of a whole text.
"""
from __future__ import annotations

import contextlib
import ctypes
import glob
import hashlib
import hmac
import json
import os
import re
import secrets
import stat
import struct
import time
import unicodedata
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, NamedTuple, Optional

from kvlink.studio.cuts import CutList, fcntl, project_name
from kvlink.studio.file_tags import settled

TEXTS = 8  # so many states of a text are kept
NUMBERS = 256  # so many files that had the name one after the other: many editors make a new one with every save
MOST_FILES = 2000  # of a hidden folder
LONG, LONG_IN_FOLDER, LONG_WALK = 64 << 20, 8 << 20, 64 << 20  # bytes: longer files are known by their number only
TELLING = 8  # letters and digits. An empty `__init__.py` is no sign of anything
_TELLS = re.compile(rb"(?:[^0-9A-Za-z\x80-\xff]*[0-9A-Za-z\x80-\xff]){%d}" % TELLING)
TICK = 10_000_000  # ns: clocks of file systems go in steps
AT_ONCE = 2 * 10**9  # ns: git makes the new files before it takes the old folder away
LATER = 60 * 10**9  # ns: what comes so long after a hidden folder went has nothing to do with it

_END = re.compile(r"(?:~|\.~\d+~|\.(?:bak|orig|rej|tmp|sw[m-p]))$", re.I)
_MIDDLE = re.compile(r"\.sync-conflict-\d{8}-\d{6}(?:-\w+)?(?=\.|$)| \([^/()]*conflicted copy[^/()]*\)(?=\.|$)|_(?:BASE|LOCAL|REMOTE|BACKUP)_\d+(?=\.|$)")


def beside(name: str) -> str:
    """`plan.md` for what editors, git and sync programs lay beside it, as `plan.md~`, `.plan.md.swp` or `plan.sync-conflict-....md`. Else nothing."""
    folder, _, last = name.rpartition("/")
    first = _END.sub("", _MIDDLE.sub("", last))
    if re.search(r"\.sw[m-p]$", last):
        first = first.removeprefix(".")
    if len(first) > 2 and first[0] == first[-1] == "#":
        first = first[1:-1]
    return f"{folder}/{first}".lstrip("/") if first and first != last else ""


try:
    _statx: Any = ctypes.CDLL(None).statx
except (AttributeError, OSError, TypeError):  # not Linux, or an old system
    _statx = None


def born(path: str, st: os.stat_result) -> int:
    """When this file was made, in ns. 0: the file system does not tell."""
    for key, times in (("st_birthtime_ns", 1), ("st_birthtime", 10**9)):
        if value := getattr(st, key, 0):
            return int(value * times)
    if _statx is None:
        return 0
    out = ctypes.create_string_buffer(256)
    try:
        if _statx(-100, os.fsencode(path), 0, 0x800, out) or not struct.unpack_from("I", out, 0)[0] & 0x800:
            return 0
    except (OSError, ValueError, ctypes.ArgumentError):
        return 0
    seconds, ns = struct.unpack_from("qI", out, 0x50)
    return seconds * 10**9 + ns if struct.unpack_from("Q", out, 0x20)[0] == st.st_ino else 0


def _joined(first: list[Any], then: list[Any], most: int) -> list[Any]:
    return [*first, *(one for one in then if one not in first)][:most]


class Found(NamedTuple):
    name: str  # the file as it was asked for, or the folder above it that is a hidden one
    was: str  # the name that a rule hides
    copy: bool = False  # the file with that name is still there
    same: bool = False  # it is that file, on another way


class Damaged(Exception):
    pass


class HiddenMarks:
    """The notes of one project. The caller sees to it that one thread at a time asks."""

    def __init__(self, root: Path, state: Path) -> None:
        self.root = str(root)
        self._folder, name = state / "hidden", project_name(root)
        self._file, self._key_file = self._folder / f"hidden_{name}.json", self._folder / f"hidden_{name}.key"
        self._when, self._when_next = self._folder / f"hidden_{name}.when", 0  # changed when a hidden folder was there last, for the next program
        self.names: tuple[str, ...] = ()
        self._ruled: tuple[str, ...] = ()
        self.trouble = ""  # why files are not followed as they should be, for the person
        self.state = object()  # another one whenever an answer may be another one
        self._key = b""
        self._data: dict[str, Any] = self._nothing()
        self._stamp: Any = "never read"
        self._next = 0.0
        self._walks: dict[str, float] = {}
        self._there: dict[str, int] = {}  # folder -> when it was there last
        self._texts: dict[tuple[int, ...], Any] = {}
        self._folders: dict[tuple[str, str], Any] = {}
        self._index: Any = None
        self._folders_here: list[str] = []

    @staticmethod
    def _nothing() -> dict[str, Any]:
        # of: name that was found -> the name in the rule. told: what the person has closed. shown: name -> number and birth of the file, and the name in the rule. twins: open since before the rule -> its text
        # had: name that a hidden file had for a while -> its first name, since when it has that one again, and when that one went (0: it is there)
        return {"version": 1, "rows": {}, "of": {}, "told": {}, "shown": {}, "twins": {}, "had": {}}

    # --- on disk ---

    @contextlib.contextmanager
    def locked(self, what: str = "hidden") -> Iterator[None]:
        """One program at a time. `rules`: for the rules file of the project, taken before the other one if both are needed."""
        self._folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(self._folder / f"{what}_{self._file.stem[7:]}.lock", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)

    def _load(self) -> bool:
        """Take over what another program has written since. Whether there was anything."""
        now = CutList._stat(self._file), CutList._stat(self._key_file)
        if now == self._stamp:
            return False
        data, key = self._nothing(), self._key or secrets.token_bytes(32)
        if now[1] is not None:
            key = self._key_file.read_bytes()
        if now[0] is not None:
            try:
                data = json.loads(self._file.read_bytes())
                seal = data.pop("seal")
                if now[1] is None or len(key) != 32 or not hmac.compare_digest(str(seal), CutList._seal(data, key)) or data["version"] != 1:
                    raise Damaged
                data = {**self._nothing(), **data}
            except (ValueError, KeyError, TypeError, AttributeError):
                raise Damaged from None
        elif len(key) != 32:
            raise Damaged
        if key != self._key:
            self._texts.clear()
        self._data, self._key, self._stamp, self._index, self.state = data, key, now, None, object()
        self.use(self._ruled)
        return True

    def _begin_anew(self) -> None:
        for p in (self._file, self._key_file):
            if p.exists():
                os.replace(p, p.with_name(f"{p.name}.damaged-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"))
        self._key, self._stamp = b"", "never read"
        self._load()
        self.trouble = (
            "KVDeck's notes about your hidden files were damaged and begin anew. What your rules name is hidden as before. "
            "A hidden file that was renamed meanwhile may be visible: Guardrails lists the rules that fit no file."
        )

    def _keep(self, change: Callable[[], bool]) -> None:
        """Make a change here and on disk, as one step between programs too. `change` says whether there is anything to do."""
        try:
            damaged = False
            try:
                self._load()
            except Damaged:
                damaged = True
            if not damaged and not change():
                return
            with self.locked():
                try:
                    self._load() and change()
                except Damaged:
                    self._begin_anew()
                    change()
                self._index, self.state = None, object()
                if not self._key_file.exists():
                    CutList._write(self._key_file, self._key)
                CutList._write(self._file, json.dumps({**self._data, "seal": CutList._seal(self._data, self._key)}).encode())
                self._stamp = CutList._stat(self._file), CutList._stat(self._key_file)
            if self.trouble.startswith("KVDeck cannot"):
                self.trouble = ""
        except OSError as why:
            self._key = self._key or secrets.token_bytes(32)
            if change() or not self.trouble:
                self._index, self.state = None, object()
            self.trouble = (
                f"KVDeck cannot keep its notes about your hidden files ({why.strerror}: {self._file}). What your rules name is hidden "
                "as before, but a hidden file that another program renames may become visible."
            )

    # --- what is noted ---

    def tidy(self, rules: Path) -> None:
        """What a program that was killed while it wrote has left behind. Who holds the lock is the only one that writes."""
        for what, file in (("rules", rules), ("hidden", self._file), ("hidden", self._key_file)):
            if fcntl is not None and (left := list(file.parent.glob(f"{glob.escape(file.name)}.*.tmp"))):
                with contextlib.suppress(OSError), self.locked(what):
                    for one in left:
                        one.unlink(missing_ok=True)

    def use(self, names: Iterable[str]) -> None:
        """The names in the rules that hold now, without wildcards. Brackets can be only brackets: then there is such a file.
        What was found under another name goes on being noted, also when an older rules file came back that does not know it."""
        self._ruled = tuple(names)
        ruled = set(self._ruled)
        found = {n for n, was in self._data["of"].items() if ruled & {was, *(p.as_posix() for p in Path(was).parents)}}
        names = tuple(sorted(ruled | found))
        if names != self.names:
            self.names, self._next, self.state, self._index = names, 0.0, object(), None

    def _is_name(self, name: str) -> bool:
        return "[" not in name or name in self._data["rows"] or os.path.exists(self._path(name))

    def _path(self, name: str) -> str:
        path = os.path.join(self.root, name)
        if not name.isascii() and not os.path.lexists(path):  # a file from a Mac writes "é" as two letters
            other = os.path.join(self.root, unicodedata.normalize("NFD", name))
            path = other if os.path.lexists(other) else path
        return path

    def _stat(self, path: str) -> Optional[os.stat_result]:
        try:
            st = os.stat(path)
            if stat.S_ISREG(st.st_mode) or stat.S_ISDIR(st.st_mode):
                return st
        except (OSError, ValueError):
            pass
        return None

    def look(self) -> None:
        """Note how the named files are now. This is asked with every question, so with many names not each time."""
        if self.names and time.monotonic() >= self._next:
            self._keep(self._note_all)
            if any(at > self._when_next for at in self._there.values()):
                self._when_next = time.time_ns() + 10**9
                with contextlib.suppress(OSError):
                    self._when.touch(0o600)

    def _note_all(self) -> bool:
        began = time.monotonic()
        new = any([self._note(name) for name in self.names if self._is_name(name)])
        new = any([self._note_had(name) for name in list(self._data["had"])]) or new
        now = time.monotonic()
        self._next = now + min(0.05, 20 * (now - began))
        return new

    def _note_had(self, name: str) -> bool:
        """A name that a hidden file had for a while. It is free for good once another file has it beside the first one."""
        was, _, gone = record = self._data["had"][name]
        if not self.is_there(was):
            record[2] = gone or time.time_ns()
            return not gone
        record[2] = 0
        if (st := self._stat(path := self._path(name))) and time.time_ns() - (born(path, st) or st.st_ctime_ns) > AT_ONCE:  # git has both for a moment
            del self._data["had"][name]
            return True
        return bool(gone)

    def _has_it_again(self, name: str) -> Optional[Found]:
        """The first name went, and at that moment something came under the name that the hidden file had before: `git switch`, there and
        back. It is the hidden file, also if its text was changed there and nobody has seen that."""
        for up in (name, *(p.as_posix() for p in Path(name).parents)):
            if up in self._data["had"] and not self.is_there(self._data["had"][up][0]):
                self._next = 0.0
                self.look()
                was, back, gone = self._data["had"].get(up) or ("", 0, 0)
                st = self._stat(path := self._path(up))
                if gone and st and back - TICK <= (born(path, st) or st.st_ctime_ns) <= gone + LATER and any(f"{was}/".startswith(f"{n}/") for n in self.names):
                    return Found(up, was)
        return None

    def _note(self, name: str) -> bool:
        rows, path, now = self._data["rows"], self._path(name), time.time_ns()
        st, row = self._stat(path), rows.get(name)
        if st is not None:
            known = [] if row is None or row["gone"] else row["who"] if row["folder"] else row["files"][""]["who"]
            if (not known or known[0][0] != st.st_ino) and os.path.realpath(path) != path:
                return False  # through a link: the file has a name of its own, and keeps it when the link goes
        if st is None:
            if row is None or row["gone"]:
                return False
            row.update(gone=now, last=max(self._there.get(name, 0), (self._when.stat().st_mtime_ns if self._when.exists() else 0), row["first"]))
            return True
        folder, new = stat.S_ISDIR(st.st_mode), False
        if row is None or row["folder"] != folder:
            was = self._data["of"].get(name, name)  # what was found belongs to the rule from its beginning
            first = min([now, *(rows[up]["first"] for up in (was, *(p.as_posix() for p in Path(was).parents)) if up in rows)])
            row = rows[name] = {"folder": folder, "first": first, "gone": 0, "last": 0, "who": [], "files": {}}
            self._walks.pop(name, None)
            new = True
        if row["gone"]:
            row["gone"], new = 0, True
            self._walks.pop(name, None)
        if not folder:
            return self._note_file(row["files"].setdefault("", {"who": [], "texts": []}), path, st, NUMBERS, LONG) or new
        self._there[name] = now
        new = self._add([st.st_ino, born(path, st)], row["who"], NUMBERS) or new
        if (began := time.monotonic()) >= self._walks.get(name, 0.0):
            new = self._walk(row, path, now) or new
            self._walks[name] = time.monotonic() + 20 * (time.monotonic() - began)
        return new

    @staticmethod
    def _add(who: list[int], to: list[list[int]], most: int) -> bool:
        if to and to[0] == who:
            return False
        to[:] = [who, *(w for w in to if w != who)][:most]
        return True

    def _walk(self, row: dict[str, Any], top: str, now: int) -> bool:
        files, there, new, left = row["files"], set(), False, LONG_WALK
        for folder, dirs, names in os.walk(top):
            for one in names:
                path = os.path.join(folder, one)
                try:
                    st = os.lstat(path)
                except OSError:
                    continue
                if not stat.S_ISREG(st.st_mode) or len(there) >= MOST_FILES:
                    continue
                there.add(tail := os.path.relpath(path, top).replace(os.sep, "/"))
                f = files.setdefault(tail, {"who": [], "texts": []})
                known = f.get("stamp") == [st.st_mtime_ns, st.st_ctime_ns, st.st_size]
                new = f.pop("missed", 0) > 0 or new
                new = self._note_file(f, path, st, TEXTS, min(LONG_IN_FOLDER, left)) or new
                left -= 0 if known else min(st.st_size, left)
            if len(there) >= MOST_FILES:
                dirs.clear()
        for tail in [t for t in files if t not in there]:  # taken out of a folder that is still there: open, unless the folder is just going
            if now - files[tail].setdefault("missed", now) > LATER:
                del files[tail]
                new = True
        return new

    def _note_file(self, f: dict[str, Any], path: str, st: os.stat_result, numbers: int, most: int) -> bool:
        stamp = [st.st_mtime_ns, st.st_ctime_ns, st.st_size]
        if f.get("stamp") == stamp and f["who"] and f["who"][0][0] == st.st_ino:
            return False
        looked = time.time_ns()
        new = self._add([st.st_ino, born(path, st)], f["who"], numbers)
        text = self._text(path, st, most)
        if text and (not f["texts"] or f["texts"][0][0] != text[0]):
            f["texts"] = [text, *(t for t in f["texts"] if t[0] != text[0])][:TEXTS]
            new = True
        f["stamp"] = stamp if settled(max(stamp[:2]), looked) and st.st_size <= most else None
        return new

    def _text(self, path: str, st: os.stat_result, most: int = LONG) -> Optional[list[Any]]:
        """Keyed hash of a text, its size, and what the size is with the line ends of Linux and of Windows. None: it says nothing."""
        if st.st_size > most or st.st_size < TELLING:
            return None
        known = (st.st_ino, st.st_dev, st.st_mtime_ns, st.st_ctime_ns, st.st_size)
        if known in self._texts:
            return self._texts[known]
        looked = time.time_ns()
        try:
            with open(path, "rb") as f:
                raw = f.read(most + 1)
        except OSError:
            return None
        plain = raw.replace(b"\r\n", b"\n")
        out = None
        if _TELLS.match(plain, 0, 4096):
            out = [hmac.new(self._key, plain, hashlib.sha256).hexdigest()[:32], len(raw), len(plain), len(plain) + plain.count(b"\n")]
        if settled(max(known[2:4]), looked):
            if len(self._texts) >= 1 << 14:
                self._texts.clear()
            self._texts[known] = out
        return out

    # --- the question ---

    def _ready(self) -> tuple[dict[int, set[str]], set[int], dict[str, dict[str, list[str]]], list[str]]:
        if self._index is None:
            numbers: dict[int, set[str]] = {}
            sizes: set[int] = set()  # only a file of such a size is read
            texts: dict[str, dict[str, list[str]]] = {}  # hash -> name in the rules -> the files in it, "" for the name itself
            gone = []
            for name in self.names:
                if (row := self._data["rows"].get(name)) is None:
                    continue
                for tail, f in row["files"].items():
                    if not row["folder"]:
                        for number, _ in f["who"]:
                            numbers.setdefault(number, set()).add(name)
                    if row["gone"] or not row["folder"]:
                        for text in f["texts"]:
                            sizes.update(text[1:])
                            texts.setdefault(text[0], {}).setdefault(name, []).append(tail)
                if row["folder"] and row["gone"]:
                    gone.append(name)
            self._index = numbers, sizes, texts, gone
            self._folders_here = [n for n in self.names if (row := self._data["rows"].get(n)) and row["folder"] and not row["gone"]]
        return self._index

    def find(self, name: str, st: Optional[os.stat_result] = None) -> Optional[Found]:
        """Whether this file is a hidden one that has another name now, or an exact copy of it. `st`: how it is, if known."""
        found = self._find(name, st)
        if found and (found.copy or found.same) and not os.path.exists(self._path(found.was)):  # it went since the last look
            self._next = 0.0
            found = self._find(name)
        return found

    def _find(self, name: str, st: Optional[os.stat_result] = None) -> Optional[Found]:
        if not self.names:
            return None
        self.look()
        path = self._path(name)
        if (st := st or self._stat(path)) is None:
            return None
        numbers, sizes, texts, gone = self._ready()
        if any(not os.path.exists(self._path(n)) for n in self._folders_here):  # its files are open while it is there
            self._next = 0.0
            self.look()
            numbers, sizes, texts, gone = self._ready()
        if self._data["had"] and (found := self._has_it_again(name)):
            return found
        rows, folders = self._data["rows"], []
        up = name if stat.S_ISDIR(st.st_mode) else os.path.dirname(name)
        while gone and up:
            folders.append(up)
            up = os.path.dirname(up)
        for was in gone:
            for one in folders:
                if self._is_folder(was, rows[was], one):
                    return Found(one, was)
        if not stat.S_ISREG(st.st_mode):
            return None
        if found := self._by_number(name, path, st, numbers):
            return found
        text = self._text(path, st) if st.st_size in sizes else None
        if text is None or text[0] not in texts:
            return None
        birth = born(path, st)
        since = birth or st.st_ctime_ns
        if self._data["twins"].get(name) == text[0]:
            return None  # also when Git took it away and brought it back
        if all(since < rows[was]["first"] - TICK for was in texts[text[0]]):  # it stood there when the person made the rule
            self._keep(lambda: self._data["twins"].update({name: text[0]}) is None)
            return None
        for was, tails in sorted(texts[text[0]].items()):
            row = rows[was]
            if since < row["first"] - TICK:
                continue
            if not row["folder"]:
                return Found(name, was, copy=not row["gone"])
            if not row["last"] - AT_ONCE <= since <= row["gone"] + LATER:
                continue
            for tail in tails:  # what somebody has moved out keeps its number, git and `cp` make a new file at that moment
                f = row["files"][tail]
                if not (birth and [st.st_ino, birth] in f["who"]) and row["gone"] - f.get("missed", row["gone"]) <= LATER:
                    return Found(name, f"{was}/{tail}")
        return None

    def _by_number(self, name: str, path: str, st: os.stat_result, numbers: dict[int, set[str]]) -> Optional[Found]:
        if st.st_ino in numbers and (birth := born(path, st)):
            for was in sorted(numbers[st.st_ino]):
                row = self._data["rows"][was]
                if [st.st_ino, birth] in (who := row["files"][""]["who"]):
                    return Found(name, was, same=not row["gone"] and who[0] == [st.st_ino, birth])
        return None

    def is_another(self, name: str) -> Optional[Found]:
        """Whether a hidden file has taken the place of one that the person has shown."""
        self.look()
        path = self._path(name)
        if (st := self._stat(path)) is None or not (found := self._by_number(name, path, st, self._ready()[0])):
            return None
        return found if [st.st_ino, born(path, st)] not in [w[:2] for w in self._data["shown"].values()] else None

    def _is_folder(self, was: str, row: dict[str, Any], name: str) -> bool:
        """Whether this is the hidden folder that is gone: the same one, or a new one with half of its files and not much else."""
        path = self._path(name)
        st = self._stat(path)
        if st is None or not stat.S_ISDIR(st.st_mode):
            return False
        now, began = (st.st_mtime_ns, st.st_ino, self.state), time.monotonic()
        if (known := self._folders.get((was, name))) and known[0] == now and began < known[2]:
            return known[1]
        birth, looked = born(path, st), time.time_ns()
        yes = bool(birth and [st.st_ino, birth] in row["who"])
        if not yes and row["files"] and not (birth and birth < row["first"] - TICK):
            with contextlib.suppress(OSError):
                if {t.split("/")[0] for t in row["files"]} & set(os.listdir(path)):
                    hits, sizes = 0, self._ready()[1]
                    for tail, f in row["files"].items():
                        if (one := self._stat(p := os.path.join(path, tail))) and stat.S_ISREG(one.st_mode):
                            text = self._text(p, one) if one.st_size in sizes else None
                            hits += bool((b := born(p, one)) and [one.st_ino, b] in f["who"] or text and any(t[0] == text[0] for t in f["texts"]))
                    if hits and hits * 2 >= len(row["files"]):
                        count = 0
                        for _, _, names in os.walk(path):
                            count += len(names)
                            if count > hits * 2:
                                break
                        yes = count <= hits * 2
        if settled(st.st_mtime_ns, looked):
            if len(self._folders) >= 1 << 14:
                self._folders.clear()
            self._folders[was, name] = now, yes, time.monotonic() + 1 + 20 * (time.monotonic() - began)  # deeper down something can change
        return yes

    # --- what the person decides ---

    def found_as(self, name: str, was: str) -> None:
        def change() -> bool:
            st = self._stat(path := self._path(name))
            if st and self._data["shown"].get(name, [])[:2] == [st.st_ino, born(path, st)]:
                return False  # the person has shown it in another program meanwhile
            new = self._data["of"].get(name) != was
            self._data["of"][name] = was
            new = self._data["had"].pop(name, None) is not None or new
            new = self._note(name) or new  # at once: it may have its first name back before the next look (`went_back`)
            return self._data["shown"].pop(name, None) is not None or new
        self._keep(change)
        self.use(self._ruled)

    def went_back(self, name: str, was: str) -> bool:
        """Whether the hidden file that was found under `name` has its first name again (`mv` back, git, Undo), so that what stands
        under `name` from now on is another file. By its number and birth, or by exactly the same text if `name` is gone."""
        row, there = self._data["rows"].get(name), self._stat(path := self._path(was))
        if row is None or there is None:
            return False
        birth, here = born(path, there), self._stat(other := self._path(name))
        if birth and [there.st_ino, birth] in (row["who"] if row["folder"] else row["files"][""]["who"]):
            return here is None or [here.st_ino, born(other, here)] != [there.st_ino, birth]
        if here is not None or row["folder"] or not stat.S_ISREG(there.st_mode):
            return False
        text = self._text(path, there)
        return text is not None and any(t[0] == text[0] for t in row["files"][""]["texts"])

    def let_go(self, name: str, was: str) -> None:
        """Forget a name that a hidden file had. How the file was under it is noted with its first name from now on."""
        def change() -> bool:
            row, to = self._data["rows"].pop(name, None), self._data["rows"].get(was)
            if row is not None and not self.is_there(name):
                self._data["had"][name] = [was, time.time_ns(), 0]
            if row is not None and (st := self._stat(path := self._path(name))) and not row["folder"]:  # another file has the name now, perhaps noted already
                f, other, text = row["files"][""], [st.st_ino, born(path, st)], self._text(path, st)
                f = {**f, "who": [w for w in f["who"] if w != other], "texts": [t for t in f["texts"] if not text or t[0] != text[0]]}
                row = {**row, "files": {"": f}}
            if row is not None and to is not None and row["folder"] == to["folder"]:
                self._data["rows"][was] = to = {**to, "who": _joined(to["who"], row["who"], NUMBERS), "files": dict(to["files"])}
                for tail, f in row["files"].items():
                    had = to["files"].get(tail, {"who": [], "texts": []})
                    to["files"][tail] = {**had, "who": _joined(had["who"], f["who"], TEXTS if row["folder"] else NUMBERS), "texts": _joined(had["texts"], f["texts"], TEXTS)}
            return any([row is not None, *(self._data[part].pop(name, None) is not None for part in ("of", "told"))])
        self._keep(change)
        self.use(n for n in self._ruled if n != name)

    def first_name(self, name: str) -> str:
        return str(self._data["of"].get(name, name))

    def show(self, names: dict[str, str]) -> None:
        """Models may see these, as long as no other hidden file takes the place of one. {name: the name in the rule}"""
        def change() -> bool:
            for name, was in names.items():
                self._data["of"].pop(name, None)
                self._data["told"].pop(name, None)
                self._data["had"].pop(name, None)
                if st := self._stat(path := self._path(name)):
                    self._data["shown"][name] = [st.st_ino, born(path, st), was]
            return True
        self._keep(change)
        self.use(self._ruled)

    def keep_only(self, names: Iterable[str]) -> None:
        """The person has saved the rules. What they do not name any more is forgotten."""
        self.use(names)
        def change() -> bool:
            old = [(part, n) for part in ("rows", "of", "told") for n in self._data[part] if n not in self.names]
            old += [("had", n) for n, (was, *_) in self._data["had"].items() if not any(f"{was}/".startswith(f"{up}/") for up in self.names)]
            for part, n in old:
                del self._data[part][n]
            return bool(old)
        if self._file.exists():
            self._keep(change)
        self.look()  # the file can be renamed before anybody asks

    def told(self, name: str) -> Optional[str]:
        return self._data["told"].get(name)

    def tell(self, what: dict[str, str]) -> None:
        def change() -> bool:
            new = any(self._data["told"].get(n) != was for n, was in what.items())
            self._data["told"].update(what)
            return new
        self._keep(change)

    def missing(self) -> list[str]:
        """Names in the rules that fit no file now."""
        return [n for n in self.names if self._is_name(n) and not self.is_there(n)]

    def knows(self, name: str) -> bool:
        """Whether it was noted what file this name means."""
        return name in self._data["rows"]

    def is_there(self, name: str) -> bool:
        return os.path.lexists(self._path(name))

    def is_lost(self, name: str) -> bool:
        """Whether this name fitted a file once and nobody knows where that is now, and the line about it was not closed."""
        known = [w[2] for w in self._data["shown"].values()] + [was for n, was in self._data["of"].items() if self.is_there(n)]
        return name in self._data["rows"] and name not in self._data["told"] and not any(f"{was}/".startswith(f"{name}/") for was in known)

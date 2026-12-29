"""What Undo took away or wrote over, whoever had written it, and what a command destroyed that Undo cannot bring back. Undo destroys nothing: each text is here first, then the file is changed.

Nobody can tell whether a file was saved by a command or by the person in another editor while the command ran. So Undo does not
ask. It takes the file back, says so, and offers it again ("Bring it back"), also after a restart and also one file alone.

It is one data base in the state folder, for the owner only. The order is: write the texts here, read them again from the disk and
compare them, and only then touch the files. If a text cannot be kept, Undo leaves that file as it is and names it. Nothing leaves
by itself. The settings show the size, with "Empty it". Forget takes the texts of a file out, under every name that it had. A damaged
data base stays aside until "Empty it": nobody can tell whose texts are in it, and it may hold the only copy of another file. No model
gets anything from here, and no search looks here: only calls with the person's token read it.
"""
from __future__ import annotations

import contextlib
import glob
import hashlib
import os
import sqlite3
import stat
import threading
import time
import zlib
from pathlib import Path
from typing import Any, Callable, Collection, Mapping, Optional

from kvlink.paths import owner_only
from kvlink.shown_name import shown_name
from kvlink.studio.forget_words import about

PIECE = 8 * 2**20  # a large file is kept in pieces: one entry of the data base cannot hold more than 1 GB
_TABLES = (
    "CREATE TABLE IF NOT EXISTS texts(sha TEXT, n INTEGER, data BLOB, PRIMARY KEY(sha, n))",
    "CREATE TABLE IF NOT EXISTS files(id INTEGER PRIMARY KEY AUTOINCREMENT, undo TEXT, path TEXT, sha TEXT, size INTEGER, mode INTEGER, saved REAL, ts REAL, why TEXT, put TEXT, came TEXT)",
    "CREATE INDEX IF NOT EXISTS of_undo ON files(undo)",
    "CREATE TABLE IF NOT EXISTS lines(undo TEXT PRIMARY KEY, text TEXT)",  # what is offered above the page now
)
_FILES = "id, undo, path, sha, size, mode, saved, ts, why, put, came"


class NotKept(OSError):
    """These files could not be kept, so nothing was changed."""

    def __init__(self, files: Collection[str], why: str) -> None:
        super().__init__(0, why)
        self.files, self.why = list(files), why


class NotRestored(OSError):
    """Undo stopped in the middle, and these files could not be put back. Their texts are on the shelf."""

    def __init__(self, files: Collection[str], why: str) -> None:
        named = ", ".join(map(shown_name, files))
        super().__init__(f"Undo stopped in the middle ({why}). Changed all the same: {named}. What stood there is in the list “Kept by Undo”.")


class Shelf:
    """`sha`: the mark of what stood in a file ("": there was no file). `put`: the mark of what Undo put there ("": it took the file away).
    `came`: the name that the file had before a command moved it."""

    def __init__(self, kernel: Any, path: Optional[Path]) -> None:
        self.kernel, self._path, self._db = kernel, path, None
        self._lock = threading.RLock()
        self._why = ""
        self._lines = self._ask("SELECT undo, text FROM lines")  # the page asks for them all the time

    # -- the data base

    def _ready(self) -> Optional[sqlite3.Connection]:
        """Opened anew if it did not work before: a full disk gets room again."""
        if self._db is None:
            try:
                self._db = self._open()
                self._why = ""
            except (OSError, sqlite3.Error) as e:
                self._why = _words(e)
        return self._db

    def _open(self) -> sqlite3.Connection:
        for again in (False, True):
            if self._path is not None:
                self._path.parent.mkdir(mode=0o700, exist_ok=True)
                owner_only(self._path)
            db = sqlite3.connect(str(self._path or ":memory:"), check_same_thread=False, timeout=5.0, isolation_level=None)
            try:
                # FULL: what is written is on the disk before a file of the project is touched, also if the power fails then.
                for line in ("PRAGMA auto_vacuum=FULL", "PRAGMA synchronous=FULL", "PRAGMA secure_delete=ON", *_TABLES, f"SELECT {_FILES} FROM files LIMIT 1",
                             "SELECT sha, n, data FROM texts LIMIT 1", "SELECT undo, text FROM lines LIMIT 1"):
                    db.execute(line).fetchall()
                return db
            except sqlite3.OperationalError:  # full, locked, no rights: the file itself is whole
                db.close()
                raise
            except sqlite3.DatabaseError:
                db.close()
                if again or self._path is None:
                    raise
                self._set_aside()
        raise AssertionError

    def _set_aside(self) -> None:
        """What is damaged stays on the disk, and a new one is begun."""
        assert self._path is not None
        name = f"{self._path.stem}.damaged{time.time_ns()}"
        for end in ("-journal", ""):  # a journal that is left here would be written into the new one
            with contextlib.suppress(FileNotFoundError):
                os.replace(f"{self._path}{end}", self._path.with_name(name + end))

    @contextlib.contextmanager
    def _writing(self) -> Any:
        """All of it or nothing."""
        db = self._ready()
        if db is None:
            raise sqlite3.OperationalError(self._why)
        db.execute("BEGIN IMMEDIATE")
        try:
            yield db
            db.execute("COMMIT")
        except BaseException:
            with contextlib.suppress(sqlite3.Error):
                db.execute("ROLLBACK")
            raise

    def _ask(self, line: str, *args: Any) -> list[tuple[Any, ...]]:
        with self._lock:
            db = self._ready()
            try:
                return db.execute(line, args).fetchall() if db is not None else []
            except sqlite3.Error:
                return []

    # -- before Undo changes a file

    def keep(self, undo: str, why: str, was: Mapping[str, Optional[bytes]], put: Mapping[str, Optional[bytes]], moved: Mapping[str, str] = {},
             rights: Mapping[str, Optional[int]] = {}, between: Mapping[str, Collection[bytes]] = {}) -> None:
        """Keep what stands in these files, before `put` is written there. `NotKept` names those that could not be kept.
        `undo`: which Undo it is. They are kept with it, and brought back together. `moved`: old name -> new name.
        `rights`: those that Undo sets. `between`: texts that stood in the file earlier in the same run. They go from the undo list with it."""
        root, rows, came = self.kernel.workspace_root, [], {new: old for old, new in moved.items()}
        for rel, data in was.items():
            mode, saved = None, None
            with contextlib.suppress(OSError):
                st = os.stat(root / rel)
                mode, saved = stat.S_IMODE(st.st_mode), st.st_mtime
            if data == put[rel] and (data is None or rights.get(rel) in (None, mode)):
                continue
            rows.append((undo, rel, data, mode, saved, _mark(put[rel]), came.get(rel, "")))
        for rel, texts in between.items():
            rows += [(f"{undo} between", rel, data, None, None, "", came.get(rel, "")) for data in texts]
        with self._lock:
            for again in (True, False):
                try:
                    self._write(why, rows)
                    return
                except (OSError, sqlite3.Error, zlib.error, MemoryError) as e:
                    said = _words(e)
                    if not (again and self._path is not None and type(e) is sqlite3.DatabaseError):  # damaged
                        break
                    self.close()
                    with contextlib.suppress(OSError):
                        self._set_aside()
            left = []
            files: dict[str, list[tuple[Any, ...]]] = {}
            for row in rows:
                files.setdefault(row[1], []).append(row)
            for rel, its in sorted(files.items(), key=lambda f: sum(len(r[2] or b"") for r in f[1])):  # as many files as there is room for, each by itself
                try:
                    self._write(why, its)
                except (OSError, sqlite3.Error, zlib.error, MemoryError):
                    left.append(rel)
            if left:
                raise NotKept(left, said)

    def add(self, why: str, texts: Mapping[str, tuple[bytes, int]]) -> None:
        """Texts, with their rights, that no step of the undo list has: a command put a link in the place of the file, say."""
        if not texts:
            return
        with contextlib.suppress(OSError, sqlite3.Error, zlib.error, MemoryError), self._lock:
            undo = f"command {time.time_ns()}"
            self._write(why, [(undo, rel, data, mode, None, "", "") for rel, (data, mode) in texts.items()])

    def _write(self, why: str, rows: Collection[tuple[Any, ...]]) -> None:
        now, marks = round(time.time(), 3), set()
        with self._writing() as db:
            for undo, rel, data, mode, saved, put, came in rows:
                sha = _mark(data)
                marks.add(sha)
                if data is not None and _text(db, sha) is None:
                    db.execute("DELETE FROM texts WHERE sha=?", (sha,))  # it is damaged
                    for n, at in enumerate(range(0, len(data) or 1, PIECE)):
                        db.execute("INSERT INTO texts VALUES(?,?,?)", (sha, n, zlib.compress(data[at:at + PIECE], 1)))
                db.execute("DELETE FROM files WHERE undo=? AND path=? AND sha=?", (undo, rel, sha))  # the same Undo pressed again
                db.execute(f"INSERT INTO files({_FILES[4:]}) VALUES(?,?,?,?,?,?,?,?,?,?)", (undo, rel, sha, len(data or b""), mode, saved, now, why, put, came))
        self._check(marks - {""})

    def _check(self, marks: Collection[str]) -> None:
        """Read again from the disk, by a reader that knows nothing of what was written."""
        db = self._db if self._path is None else sqlite3.connect(f"{self._path.absolute().as_uri()}?mode=ro", uri=True, timeout=5.0)
        try:
            for sha in marks:
                if _text(db, sha) is None:
                    raise sqlite3.OperationalError("what was written is not what the disk gives back")
        finally:
            if db is not self._db:
                db.close()

    # -- what is here

    def text(self, sha: str) -> Optional[bytes]:
        with self._lock:
            db = self._ready()
            try:
                return _text(db, sha) if db is not None else None
            except sqlite3.Error:
                return None

    def rows(self, undo: str) -> dict[str, dict[str, Any]]:
        """The files of this Undo, as they were before the last time that it was pressed."""
        return {r["path"]: r for r in self._read("WHERE undo=? ORDER BY id", undo)}

    def one(self, number: int) -> Optional[dict[str, Any]]:
        return next(iter(self._read("WHERE id=? AND sha!=''", number)), None)

    def all(self) -> list[dict[str, Any]]:
        """For the person: every text that is kept, the last one first."""
        return self._read("WHERE id IN (SELECT MAX(id) FROM files WHERE sha!='' GROUP BY path, sha) ORDER BY id DESC")

    def _read(self, which: str, *args: Any) -> list[dict[str, Any]]:
        return [dict(zip(_FILES.split(", "), row)) for row in self._ask(f"SELECT {_FILES} FROM files {which}", *args)]

    def size(self) -> int:
        """On the disk, with everything that belongs to it."""
        out = 0
        for part in self._parts():
            with contextlib.suppress(OSError):
                out += part.stat().st_size
        return out if self._ask("SELECT 1 FROM files LIMIT 1") or self._damaged() else 0

    def _damaged(self) -> list[Path]:
        """Put aside, here and by the undo list. Nothing reads them."""
        return [] if self._path is None else [*self._path.parent.glob(f"{self._path.stem}.damaged*"), *self.kernel.undo_kept.damaged()]

    def _parts(self) -> list[Path]:
        return [] if self._path is None else [p for p in (self._path, self._path.with_name(self._path.name + "-journal"), *self._damaged()) if p.exists()]

    def tidy(self) -> None:
        """After an Undo that was broken off a file for the exchange can lie beside the real one. It goes if its text is kept here, or is the one that Undo was writing."""
        rows = self._read("WHERE undo=(SELECT undo FROM files ORDER BY id DESC LIMIT 1)")
        known = {r["sha"] for r in rows} | {r["put"] for r in rows}
        names: dict[Path, set[str]] = {}
        for r in rows:
            place = self.kernel.workspace_root / r["path"]
            names.setdefault(place.parent, set()).add(place.name)
        for folder, its in names.items():  # each folder once: there can be thousands of files in it, and this is at every start
            with contextlib.suppress(OSError):
                for left in list(folder.glob("*.kvstudio.*.tmp")):
                    if left.name.rsplit(".kvstudio.", 1)[0] in its and not _runs(left.name.split(".")[-3]) and not left.is_symlink() and _mark(left.read_bytes()) in known:
                        left.unlink()

    # -- the line above the page

    def lines(self) -> list[tuple[str, str]]:
        return list(self._lines)

    def say(self, undo: str = "", text: str = "") -> None:
        """The line about the last Undo. An older one goes, what it was about stays here. No text: there is none any more."""
        lines = [(undo, text)] if text else []
        if lines == self._lines:
            return
        self._lines = lines
        with contextlib.suppress(OSError, sqlite3.Error), self._lock, self._writing() as db:
            db.execute("DELETE FROM lines")
            db.executemany("INSERT INTO lines VALUES(?,?)", lines)

    def done(self, undo: str) -> None:
        """It was brought back. Its texts stay in the list, but if it is taken back once more, that is another Undo."""
        with contextlib.suppress(OSError, sqlite3.Error), self._lock, self._writing() as db:
            db.execute("UPDATE files SET undo=undo || ' ' || ? WHERE undo=?", (time.time_ns(), undo))
        self.say()

    # -- what goes

    def forget(self, names: Collection[str], marks: Collection[str] = (), before: Optional[float] = None) -> bool:
        """The texts of these files go, also from before a move, and the same texts under other names (`marks`: more of them).
        `before`: only what was kept until then. False: it could not be done."""
        names = set(names)
        return self._take_out(lambda rows: {s for _, p, s, came in rows if p in names or came in names} | set(marks), names, before=before)

    def drop(self, number: int) -> bool:
        """The person does not want this text any more. It may be here under this name more than once."""
        row = self.one(number)
        return row is None or self._take_out(lambda rows: set(), (), [(row["path"], row["sha"])])

    def empty(self) -> bool:
        """The person wants the room back."""
        return self._take_out(lambda rows: set(), None)

    def _take_out(self, which: Callable[[list[tuple[Any, ...]]], set[str]], names: Optional[Collection[str]], these: Collection[tuple[str, str]] = (),
                  before: Optional[float] = None) -> bool:
        """`names` None: everything, also what is damaged."""
        with self._lock:
            damaged = self._damaged() if names is None else []
            for part in damaged:
                with contextlib.suppress(OSError):
                    part.unlink()
            if self._ready() is None:
                return False
            try:
                with self._writing() as db:
                    rows = db.execute("SELECT undo, path, sha, came FROM files WHERE ts <= ?", (float("inf") if before is None else before,)).fetchall()
                    gone = which(rows) - {""}
                    out = [r for r in rows if names is None or r[1] in names or r[2] in gone or (r[1], r[2]) in these]
                    db.executemany("DELETE FROM files WHERE undo=? AND path=? AND sha=? AND came=?", out)
                    if names:  # the words of a command can be words of the file
                        spoken, theirs = about(names, (), ()), {r[0] for r in out}
                        for number, undo, why in db.execute("SELECT id, undo, why FROM files").fetchall():
                            if undo in theirs or spoken(why):
                                db.execute("UPDATE files SET why='Undo' WHERE id=?", (number,))
                    if out:
                        db.execute("DELETE FROM texts WHERE sha NOT IN (SELECT sha FROM files)")
            except (OSError, sqlite3.Error):
                return False
            if any(undo == line[0] for line in self._lines for undo, _, sha, _ in out if sha):
                self.say()
            return not any(part.exists() for part in damaged)

    def with_text(self, text: bytes) -> list[str]:
        """Files that are kept with this whole text in them, among others (two files that a command put together)."""
        found = {r["sha"] for r in self.all() if r["size"] > len(text) and text in (self.text(r["sha"]) or b"")}
        return sorted({r["path"] for r in self.all() if r["sha"] in found})

    def close(self) -> None:
        with self._lock:
            if self._db is not None:
                self._db.close()
            self._db = None


def _runs(pid: str) -> bool:
    if os.name != "posix":  # there this call would end the program
        return True
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except (OSError, ValueError, OverflowError):
        pass
    return True


def _mark(data: Optional[bytes]) -> str:
    return "" if data is None else hashlib.sha256(data).hexdigest()


def _text(db: sqlite3.Connection, sha: str) -> Optional[bytes]:
    """None: it is not here, or it is not what was written."""
    try:
        data = b"".join(zlib.decompress(row[0]) for row in db.execute("SELECT data FROM texts WHERE sha=? ORDER BY n", (sha,)))
    except zlib.error:
        return None
    return data if _mark(data) == sha else None


def _words(e: BaseException) -> str:
    said = str(getattr(e, "strerror", "") or e).lower()
    if "full" in said or "no space" in said or "too large" in said or "quota" in said:
        return "the disk is full"
    if "readonly" in said or "read-only" in said or "permission" in said or "unable to open" in said:
        return "KVDeck may not write in its own folder"
    return f"KVDeck's own folder cannot be written ({str(e)[:80]})"

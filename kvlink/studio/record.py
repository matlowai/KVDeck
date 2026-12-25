"""One line per question: which files were offered, which were loaded, which were really needed. For choosing better files later.

The lines stand in the table `ledger` of the project's time machine, on this computer only. They are only added; a correction is
a new line that names the old one. No line holds text of a question, an answer or a file. Files and names stand there as hashes
with a key that lies in a file of its own, ordinary words only if they are among `WORDS`.

- Writing happens after the answer, in a thread of its own. A question never waits for it, and whatever is in doubt is not written.
- A file that models may not see leaves nothing in a line but "left_out", which can have other reasons too. If it is hidden later
  its lines go, and so they do with Forget and with a conversation that is deleted. A file that is gone from the project may have
  been moved to a hidden place, so its entry goes too, with the next start or the next change of the rules.
- If something cannot be taken out, for example on a full disk, the key is destroyed. Then no line says anything any more.
- "need" is only said when something outside the model shows it: words of the answer stand in this file and in no other that was
  there, tests passed after it was changed, or the person took the change back.
"""
from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
import queue
import re
import secrets
import shutil
import sqlite3
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Collection, Iterable, Iterator, Mapping, Optional

from kvlink.folder_walk import LIST_LIMIT, walk_names
from kvlink.paths import owner_only, without_dot_slash
from kvlink.typed_text import looks_like_a_file

if TYPE_CHECKING:
    from kvlink.studio.kernel import StudioKernel

SETTING = "needed_files"
KIND = "file_choice"
SHARE = 100  # the record takes at most 1 % of what is free on its disk; the oldest lines leave first
FIT_EVERY = 200  # lines
GLANCE_S = 30.0  # after an answer the files of the record are asked for again, but not more often: it reads the head of each
MOST_SPANS = 200  # pieces of one answer that are looked for in the files
SHORTEST = 12  # characters of a quoted piece; shorter ones stand in many files by chance
WORDS = frozenset(
    "a about add after all an and any are as at be been before between bug but by call called calls can cannot change changed check "
    "class code config could create default define defined delete describe difference do does doing done each error every explain "
    "expected fail failed fails false field file files find fix for from function get give happen happens has have how i if import in "
    "init input instead into is it its key like line lines list load make many me method missing module more must name need needs new no "
    "none not null of on one only or order other output over parameter pass path please print project read refactor remove rename "
    "return returned returns run same set should show so some string style summarize test tests than that the their them then there "
    "these they this to too true two type under update use used uses using value variable version was we were what when where which "
    "who why will with without work works write wrong you your".split()
)
_TOKEN = re.compile(r"[^\W\d][\w./:\\-]*(?:\(\))?|\d[\w.,:%-]*|\S")
_CODE_NAME = re.compile(r"[A-Za-z_]\w*(?:(?:\.|::)[A-Za-z_]\w*)*\Z")
_CODE = re.compile(r"[^\W\d]\w*(?:(?:\.|::)\w+)*")
_LABEL = re.compile(r"[a-z][a-z0-9_]{0,23}\Z")
_GREP_LINE = re.compile(r"^(.+?):\d+: ", re.M)
_NOT_THERE = re.compile(
    r"\b(?:(?:is|are|was|were)(?:n[’']t| not) (?:in|part of|among|included in|present in|shown in) (?:the |any |any of the )?(?:loaded|provided|mounted|given|available|files)"
    r"|(?:do|does|can|could)(?:n[’']t| ?not) (?:see|find|contain|include|appear)[^.\n]{0,60}\b(?:files?|context|loaded|provided|mounted)\b)", re.I,
)
_ONE_FILE = ("read_file", "read_workspace_file", "kv.mount_subdoc", "kv_mount_file")


def is_code_name(word: str) -> bool:
    """`load_rows`, `RowReader.next`, `maxRows`: written as nobody writes an ordinary word."""
    bare = word.removesuffix("()")
    if len(max(re.split(r"\W+", bare), key=len)) < 3:  # e.g.
        return False
    return bool(_CODE_NAME.match(bare)) and (bare != word or "_" in bare or "." in bare or "::" in bare or bool(re.search(r"[a-z0-9][A-Z]", bare)))


def _kind_of(word: str) -> str:
    bare = word.removesuffix("()")
    if "." in bare or "::" in bare:
        return "part"
    return "class" if bare[:1].isupper() and not bare.isupper() else "function" if bare != word or bare.islower() else "value" if bare.isupper() else "name"


def wording(question: str, may_say: Callable[[str], bool] = lambda path: True) -> tuple[str, list[str], int]:
    """(the question without what it is about, the names in it, how many ordinary words it has). "~" stands for anything else,
    also for a path that is hidden or is none: `may_say`."""
    out: list[str] = []
    names: list[str] = []
    plain = 0
    for word in _TOKEN.findall(re.sub(r"(?s)```.*?(?:```|\Z)", " ~ ", question[:20_000])):
        bare = word.rstrip(".,:-/\\")
        if not bare or not (bare[0].isalnum() or bare[0] == "_"):
            put = "~" if word == "~" else ""
        elif bare[0].isdigit():
            put = "NUM"
        elif "/" in bare or looks_like_a_file(bare):
            put = "PATH" if may_say(bare) else "~"
        elif is_code_name(bare):
            put = "NAME"
            names.append(bare.removesuffix("()"))
        else:
            plain += 1
            put = bare.lower() if bare.lower() in WORDS else "~"
        if put and not (put == "~" and out and out[-1] == "~"):
            out.append(put)
    return " ".join(out[:80]), list(dict.fromkeys(names)), plain


def quoted(answer: str, question: str) -> list[str]:
    """Pieces of the answer that nobody writes by chance: lines of code, quoted passages, names in code. What the question said is not among them."""
    found: list[str] = []
    for block in re.findall(r"(?ms)^ *```[^\n]*\n(.*?)(?:^ *```|\Z)", answer):
        found += (line.strip() for line in block.splitlines())
    text = re.sub(r"(?ms)^ *```.*?(?:^ *```|\Z)", "\n", answer)
    inline = [m[1].strip() for m in re.finditer(r"`([^`\n]+)`", text)]
    found += inline
    found += (m[1].strip() for m in re.finditer(r"[\"“]([^\"“”\n]+)[\"”]", text))
    long = [f for f in found if len(f) >= SHORTEST and re.search(r"\w\W+\w", f)]
    named = [n for part in (*inline, text) for n in _CODE.findall(part) if len(n) >= 8 and is_code_name(n)]
    return [f for f in dict.fromkeys([*long, *named]) if f not in question][:MOST_SPANS]


def commit_of(root: Path) -> str:
    """The commit that is checked out, read from git's own files. "" if there is none, or it cannot be told without git."""
    with contextlib.suppress(OSError, UnicodeDecodeError):
        head = (root / ".git" / "HEAD").read_text().strip()
        if head.startswith("ref: "):
            ref = head[5:]
            try:
                head = (root / ".git" / ref).read_text().strip()
            except OSError:
                packed = (root / ".git" / "packed-refs").read_text()
                head = next((line.split()[0] for line in packed.splitlines() if line.endswith(f" {ref}")), "")
        return head[:12] if re.fullmatch(r"[0-9a-f]{40,64}", head) else ""
    return ""


class Noted:
    """One question while it is answered. Holds only what is there anyway, until the line is written."""

    def __init__(self, mark: Optional[str], who: str, thread: str, asked: str, view: Any) -> None:
        self.mark, self.who, self.thread, self.asked, self.view = mark, who, thread, asked, view  # no mark: nothing will be written
        self.began = time.time()
        self.loaded: Optional[list[Mapping[str, Any]]] = None
        self.at_last: list[Mapping[str, Any]] = []
        self.fresh: set[Any] = set()

    def sent(self, bricks: Iterable[Mapping[str, Any]], joined: Iterable[Mapping[str, Any]] = (), only: Optional[Collection[str]] = None) -> None:
        """These bricks went to the model. The first request says what was loaded. `only`: the files that fitted in."""
        if self.mark is None:
            return
        self.at_last = [b for b in bricks if only is None or b.get("file") in only]
        if self.loaded is None:
            self.loaded = self.at_last
        self.fresh.update(m["id"] for m in joined if not m.get("cached"))


class _File:
    def __init__(self) -> None:
        self.how: set[str] = set()
        self.points: dict[str, float] = {}
        self.texts: list[str] = []
        self.tokens = 0
        self.fresh = False
        self.need: Optional[bool] = None  # nobody knows


class Record:
    def __init__(self, kernel: StudioKernel) -> None:
        self.kernel = kernel
        self.path: Optional[Path] = Path(kernel.time_machine_path) if kernel.auto_persist else None
        self.key_path = Path(kernel.state_dir) / f"{Path(kernel.time_machine_path).stem.replace('timemachine', 'record', 1)}.key"
        self.trouble = ""
        self._db: Optional[sqlite3.Connection] = None
        self._lock = threading.RLock()  # for the connection, held for moments
        self._mark: Optional[str] = None  # as it stood when this Studio last looked
        self._names: dict[str, str] = {}  # hash -> file, of what is in the record, as far as known
        self._jobs: queue.SimpleQueue[Any] = queue.SimpleQueue()
        self._thread: Optional[threading.Thread] = None
        self._starting = threading.Lock()
        self._glanced = self._written = 0.0
        self._unwashed = False
        self.follow()

    # ---------------------------------------------------------------- called by the kernel, none of it waits or fails

    @property
    def on(self) -> bool:
        return self.path is not None and self.kernel.config_store.get(SETTING) == "on"

    def stay_out(self) -> None:
        """This kernel works in a copy of a project. What it reads there says nothing about the project."""
        self.path = None

    def follow(self) -> None:
        """The start, or the setting has changed. Lines from before are looked through whether it is on or off."""
        if self.path is not None and (self.on or self.key_path.exists()):
            self._do(self._begin)

    def begins(self, who: str, thread: str, asked: str, view: Any = None) -> Noted:
        """`view`: of the question, if it is narrower than that of its conversation."""
        if self.on and self._mark is None:
            self._do(self._begin)  # just started, or something went wrong before
        return Noted(self._mark if self.on else None, who, str(thread), str(asked or ""), view)

    def ends(self, noted: Noted, turn: Mapping[str, Any], *, tools: Iterable[Mapping[str, Any]] = (), room: int = 0, run: Optional[Mapping[str, Any]] = None) -> None:
        """The answer is there. `run`: what a run of the coding agent handed over at its end."""
        if noted.mark is not None:
            stands = None
            if run is not None and run.get("second_try"):  # the undo list holds the steps of the try that stayed
                stands = {f for e in list(self.kernel.undo_stack) if e["ts"] >= noted.began - 1 and not e["reverted"] for f in self.kernel._files_before(e)}
            self._do(self._write, noted, turn, list(tools), room, run, stands)

    def undone(self, step: Mapping[str, Any], files: Collection[str]) -> None:
        """The person took this step back. If a run of the coding agent made it, its change was not wanted."""
        if self.on and self._mark and files:
            self._do(self._taken_back, self._mark, float(step["ts"]), list(files))

    def renamed(self, moved: Iterable[Mapping[str, str]]) -> None:
        if self.path is not None and self.key_path.exists():
            self._do(self._follow_names, [(m["from"], m["to"]) for m in moved])

    # ---------------------------------------------------------------- taking out. Done when these return

    def look(self, at_start: bool = False) -> bool:
        """The rules may have changed: lines about files that models may not see now go, and entries of files that are gone.

        False, as with the others: it is still there, and could not be made unreadable either.
        """
        pairs: list[tuple[str, str]] = []

        def read(db: sqlite3.Connection, key: bytes) -> bool:
            pairs[:] = db.execute("SELECT DISTINCT file, thread FROM ledger_files").fetchall()
            keys.append(key)
            return False

        keys: list[bytes] = []
        if not self._take_out(read, at_start):
            return False
        if not pairs:
            return True
        try:  # without a lock on anything: this can take a second in a large project
            want, root = {f for f, _ in pairs}, str(self.kernel.workspace_root)
            names = {h: n for n in walk_names(root, _skipped(), LIST_LIMIT)[0] if (h := self._hash(keys[0], "file", n)) in want}
            with self.kernel.guardrails.one_look():
                views = {t: self._view(t) for t in {t for _, t in pairs}}
                may = {(f, v): v is not None and self.kernel.model_may_see(names[f], v) for f, v in {(f, views[t]) for f, t in pairs if f in names}}
                hidden = [(f, t) for f, t in pairs if f in names and not may[f, views[t]]]
        except Exception:
            self._mark = None
            return self._destroy_key()
        self._names = names

        def drop(some: list[tuple[str, str]]) -> bool:
            return self._take_out(lambda db, key: any([
                self._drop(db, db.execute("SELECT id FROM ledger_files WHERE file=? AND thread=?", pair).fetchall()) for pair in some]), at_start)

        def leave_out(some: list[str]) -> bool:
            return self._take_out(lambda db, key: bool([self._leave_out(db, file) for file in some]), at_start)

        # In small steps, each less than a second: the conversations are written into the same data base.
        gone = [f for f in want if f not in names]
        return all(drop(hidden[n:n + 1000]) for n in range(0, len(hidden), 1000)) and all(leave_out(gone[n:n + 20]) for n in range(0, len(gone), 20))

    def forget_files(self, files: Iterable[Any]) -> bool:
        names = {str(f) for f in files if f}
        names |= self.kernel.in_the_project(names)
        return not names or self._take_out(lambda db, key: any([
            self._drop(db, db.execute("SELECT id FROM ledger_files WHERE file=?", (self._hash(key, "file", n),)).fetchall()) for n in names]))

    def forget_conversation(self, thread: str) -> bool:
        return self._take_out(lambda db, key: self._drop(db, db.execute("SELECT id FROM ledger WHERE thread=?", (str(thread),)).fetchall()))

    def cut(self, file: str) -> bool:
        """Something was cut out of this file. Names from questions may have stood there."""
        def strip(db: sqlite3.Connection, key: bytes) -> bool:
            rows = db.execute("SELECT id, said FROM ledger WHERE id IN (SELECT id FROM ledger_files WHERE file=?)", (self._hash(key, "file", file),)).fetchall()
            for i, said in rows:
                self._put(db, i, _without_names(json.loads(said)))
            return bool(rows)
        return self._take_out(strip)

    def empty(self) -> bool:
        done = self._destroy_key()  # what an old copy of the lines holds says nothing now
        return self._take_out(lambda db, key: False) and done  # lines without their key go

    # ---------------------------------------------------------------- reading

    def status(self) -> dict[str, Any]:
        out: dict[str, Any] = {"on": self.on, "lines": 0, "since": None, "bytes": 0, "trouble": self.trouble}
        with contextlib.suppress(sqlite3.Error, OSError), self._lock:
            if db := self._open():
                n, since, size = db.execute("SELECT COUNT(*), MIN(id) / 1e6, COALESCE(SUM(LENGTH(said)),0) FROM ledger WHERE kind=? AND corrects IS NULL", (KIND,)).fetchone()
                out.update(lines=n, since=since, bytes=size)
        return out

    def lines(self) -> list[dict[str, Any]]:
        """The lines, oldest first, with their corrections put in."""
        with self._lock:
            db = self._open()
            rows = db.execute("SELECT id, thread, corrects, said FROM ledger WHERE kind=? ORDER BY id", (KIND,)).fetchall() if db else []
        out: dict[int, dict[str, Any]] = {}
        for i, thread, corrects, said in rows:
            line = json.loads(said)
            if corrects is None:
                out[i] = {"id": i, "at": i / 1e6, "thread": thread, **line}
            elif old := out.get(corrects):
                no = {f["f"] for f in line["files"] if f.get("need") is False}
                for f in old["files"]:
                    if f["f"] in no:
                        f["need"] = False
                old["check"], old["learn"] = line["check"], old["learn"] and any(f.get("need") for f in old["files"])
        return list(out.values())

    # ---------------------------------------------------------------- the thread

    def _do(self, job: Any, *args: Any) -> None:
        with self._starting:
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="kvdeck-record", daemon=True)
                self._thread.start()
        self._jobs.put((job, args))

    def _run(self) -> None:
        while (job := self._jobs.get()) is not None:
            try:
                job[0](*job[1])
            except Exception as e:  # a line that is not written is no loss
                full = isinstance(e, sqlite3.Error) and "full" in str(e) or isinstance(e, OSError) and e.errno == 28
                self.trouble = "The disk is full, so nothing is added." if full else "The last line could not be written."
            job = None  # it holds the answer and the texts

    def settled(self, wait: float = 10.0) -> bool:
        """Whether everything that was asked for so far is done."""
        done = threading.Event()
        if self._thread is None:
            return True
        self._jobs.put((done.set, ()))
        return done.wait(wait)

    def close(self) -> None:
        if self._thread is not None:
            self._jobs.put(None)
            self._thread.join(2.0)
        with self._lock:
            if self._unwashed and self._db is not None:
                self._wash(self._db)
            if self._db is not None:
                with contextlib.suppress(sqlite3.Error):
                    self._db.close()
            self._db, self.path = None, None

    # ---------------------------------------------------------------- the table and the key

    def _open(self, make: bool = False) -> Optional[sqlite3.Connection]:
        """None: there is no record here. `make`: then begin one."""
        if self._db is None and self.path is not None and (make or self.path.exists()):
            db = sqlite3.connect(str(self.path), check_same_thread=False, timeout=5.0, isolation_level=None)
            try:
                there = db.execute("SELECT 1 FROM sqlite_master WHERE name='ledger_files'").fetchone()
                db.execute("PRAGMA secure_delete=ON").fetchall()  # what goes is written over
                if not there and make:
                    db.execute("BEGIN IMMEDIATE")
                    db.execute("CREATE TABLE IF NOT EXISTS ledger(id INTEGER PRIMARY KEY, kind TEXT, thread TEXT, corrects INTEGER, said TEXT)")  # id: the time in µs, so no gap tells of a line that went
                    db.execute("CREATE TABLE IF NOT EXISTS ledger_files(file TEXT, id INTEGER, thread TEXT, PRIMARY KEY(file, id)) WITHOUT ROWID")
                    db.execute("CREATE INDEX IF NOT EXISTS ledger_threads ON ledger(thread)")
                    db.execute("CREATE INDEX IF NOT EXISTS ledger_corrections ON ledger(corrects) WHERE corrects IS NOT NULL")
                    db.execute("COMMIT")
            except BaseException:
                db.close()
                raise
            if there or make:
                self._db = db
            else:
                db.close()
        return self._db

    @contextlib.contextmanager
    def _change(self, db: sqlite3.Connection) -> Iterator[None]:
        db.execute("BEGIN IMMEDIATE")
        try:
            yield
            db.execute("COMMIT")
        except BaseException:
            if db.in_transaction:
                db.execute("ROLLBACK")
            raise

    @staticmethod
    def _meta(db: sqlite3.Connection, key: str, value: Optional[str] = None) -> Optional[str]:
        if value is not None:
            db.execute("INSERT OR REPLACE INTO meta(key, value) VALUES(?,?)", (key, value))
            return value
        row = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def _key(self, db: sqlite3.Connection, make: bool = False) -> Optional[bytes]:
        """The key that fits the lines. If it is gone or another one, the lines say nothing any more and go. Inside a change."""
        with contextlib.suppress(FileNotFoundError):
            key = self.key_path.read_bytes()
            if len(key) == 32 and self._meta(db, "record_key") == self._hash(key, "check", ""):
                return key
        self._unwashed |= db.execute("DELETE FROM ledger WHERE kind=?", (KIND,)).rowcount > 0
        db.execute("DELETE FROM ledger_files")
        self._names.clear()
        if not make:
            return None
        key = secrets.token_bytes(32)
        new = self.key_path.with_suffix(".new")
        owner_only(new)
        try:
            with open(new, "wb") as f:
                f.write(key)
                f.flush()
                os.fsync(f.fileno())
            os.replace(new, self.key_path)
        except OSError:
            with contextlib.suppress(OSError):
                new.unlink()
            raise
        self._meta(db, "record_key", self._hash(key, "check", ""))
        return key

    def _destroy_key(self) -> bool:
        with contextlib.suppress(OSError):
            with open(self.key_path, "r+b") as f:  # in place, so that a full disk is no obstacle
                f.write(bytes(32))
                f.flush()
                os.fsync(f.fileno())
        with contextlib.suppress(OSError):
            self.key_path.unlink()
        self._names.clear()
        with contextlib.suppress(OSError):
            if not self.key_path.exists() or self.key_path.read_bytes() == bytes(32):
                return True
        self.trouble = f"Something could not be taken out of the record of needed files. Delete {self.key_path}: without it nobody can read the record."
        self.kernel.emit("notice", {"text": self.trouble, "level": "warning"})
        return False

    @staticmethod
    def _hash(key: bytes, what: str, name: str) -> str:
        return hmac.new(key, f"{what}\0{name}".encode("utf-8", "surrogateescape"), hashlib.sha256).hexdigest()[:16]

    def _take_out(self, what: Callable[[sqlite3.Connection, bytes], bool], at_start: bool = False) -> bool:
        """`what` in one change, with a new mark first. If that fails the key goes, and with it the meaning of every line.

        `at_start`: nobody has asked for it now, so a data base that is in use is no reason for that.
        """
        if self.path is None:
            return True
        self._mark = None
        try:
            with self._lock:
                db = self._open()
                if db is None:
                    return True
                with self._change(db):
                    mark = str(self._meta(db, "record_mark", secrets.token_hex(8)))  # not a number, which would count what was hidden
                with self._change(db):  # whoever writes now has asked under the old mark, and is refused
                    key = self._key(db, make=self.on)
                    gone = key is not None and what(db, key)
                if gone or self._unwashed:
                    self._wash(db)
                self._mark = mark
            return True
        except Exception as e:
            return at_start and "locked" in str(e) or self._destroy_key()

    def _drop(self, db: sqlite3.Connection, ids: Iterable[tuple[int]]) -> bool:
        """These lines and their corrections. `ids`: rows with one column."""
        left = [i for (i,) in ids]
        for i in left:  # it grows
            row = db.execute("SELECT said FROM ledger WHERE id=?", (i,)).fetchone()
            if row is None:
                continue
            left += [c for (c,) in db.execute("SELECT id FROM ledger WHERE corrects=?", (i,))]
            db.executemany("DELETE FROM ledger_files WHERE file=? AND id=?", [(f["f"], i) for f in json.loads(row[0])["files"]])
            db.execute("DELETE FROM ledger WHERE id=?", (i,))
        return bool(left)

    @staticmethod
    def _put(db: sqlite3.Connection, i: int, line: Mapping[str, Any]) -> None:
        db.execute("UPDATE ledger SET said=? WHERE id=?", (json.dumps(line, separators=(",", ":")), i))

    def _leave_out(self, db: sqlite3.Connection, file: str) -> None:
        """The entry of a file that is gone from the project. The rest of its lines stays."""
        for i, said in db.execute("SELECT id, said FROM ledger WHERE id IN (SELECT id FROM ledger_files WHERE file=?)", (file,)).fetchall():
            line = _without_names(json.loads(said))  # nobody knows which file they stood in
            line["files"] = [f for f in line["files"] if f["f"] != file]
            self._put(db, i, {**line, "left_out": True, "learn": line["learn"] and any(f.get("need") for f in line["files"])})
        db.execute("DELETE FROM ledger_files WHERE file=?", (file,))

    def _wash(self, db: sqlite3.Connection) -> None:
        """What was taken out also leaves the write-ahead file. Another Studio can be in the way: then with the next line."""
        with contextlib.suppress(sqlite3.Error):
            self._unwashed = True
            self._unwashed = bool(db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0])

    # ---------------------------------------------------------------- what may stand in a line

    def _view(self, thread: str, view: Any = None) -> Any:
        """What a model that works for this conversation may see. None: nothing, it was deleted in this moment."""
        k = self.kernel
        if thread not in k.threads:  # a conversation of another Studio on this project
            return view or k.resolve_view(None, actor="agent")
        try:
            return k.model_view(thread, view=view)
        except RuntimeError:
            return None

    def _may_see(self, file: str, thread: str, content: Optional[str] = None, view: Any = None) -> bool:
        seen = self._view(thread, view)
        return seen is not None and self.kernel.model_may_see(file, seen, content=content)

    # ---------------------------------------------------------------- the jobs of the thread

    def _begin(self) -> None:
        if self._mark is None:
            with self._lock:
                if self._open(make=self.on) is None:
                    return
            self.look(at_start=True)

    def _follow_names(self, moved: list[tuple[str, str]]) -> None:
        with self._lock:
            db = self._open()
            threads = [t for (t,) in db.execute("SELECT DISTINCT thread FROM ledger_files")] if db else []
        views = {t: self._view(t) for t in threads}
        may = {(new, v): v is not None and self.kernel.model_may_see(new, v) for _, new in moved for v in set(views.values())}

        def follow(db: sqlite3.Connection, key: bytes) -> bool:
            for old, new in moved:
                was, now = self._hash(key, "file", old), self._hash(key, "file", new)
                for i, thread, said in db.execute("SELECT id, thread, said FROM ledger WHERE id IN (SELECT id FROM ledger_files WHERE file=?)", (was,)).fetchall():
                    if may.get((new, views.get(thread))):
                        db.execute("UPDATE ledger SET said=? WHERE id=?", (said.replace(was, now), i))
                        db.execute("INSERT OR REPLACE INTO ledger_files VALUES(?,?,?)", (now, i, thread))
                    else:
                        self._drop(db, [(i,)])
                db.execute("DELETE FROM ledger_files WHERE file=?", (was,))
                self._names.pop(was, None)
            return True

        self._take_out(follow)

    def _write(self, noted: Noted, *how: Any) -> None:
        if not self.on or noted.thread not in self.kernel.threads:
            return
        with self.kernel.guardrails.one_look():
            line, files, names = self._line(noted, *how)
        self._add(noted.mark, noted.thread, line, files, names)
        self.trouble = ""
        if not self._glanced or time.monotonic() - self._glanced > GLANCE_S:
            self._glanced = time.monotonic()
            k = self.kernel
            view = k.resolve_view(None, actor="agent")
            with k.guardrails.one_look():
                hidden = any((k.workspace_root / n).exists() and not k.model_may_see(n, view) for n in dict(self._names).values())
            if hidden:
                self.look()

    def _add(self, mark: Optional[str], thread: str, line: dict[str, Any], files: Mapping[str, _File], names: Iterable[str], corrects: Optional[int] = None) -> None:
        with self._lock:
            db = self._open(make=True)
            assert db is not None
            with self._change(db):
                if self._meta(db, "record_mark") != mark:
                    self._mark = self._meta(db, "record_mark")
                    return  # something was hidden, forgotten or emptied since the question, perhaps by another Studio
                key = self._key(db)
                if key is None:  # it was destroyed: the next question begins anew
                    self._mark = None
                    return
                known = {self._hash(key, "file", n): n for n in files}
                texts = {} if line.get("commit", True) else {n: self._hash(key, "text", "\0".join(f.texts))[:8] for n, f in files.items() if f.texts}
                line["files"] = [_entry(self._hash(key, "file", n), f, texts.get(n)) for n, f in files.items()]
                line["names"] = [[n[0], self._hash(key, "name", n[1:])] if n[1:] else [n] for n in names]
                i = time.time_ns() // 1000
                while db.execute("SELECT 1 FROM ledger WHERE id=?", (i,)).fetchone():
                    i += 1
                db.execute("INSERT INTO ledger VALUES(?,?,?,?,?)", (i, KIND, thread, corrects, json.dumps(line, separators=(",", ":"))))
                db.executemany("INSERT INTO ledger_files VALUES(?,?,?)", [(h, i, thread) for h in known])
                self._names.update(known)
                self._written += 1
                if self._written % FIT_EVERY == 1:
                    self._fit(db)
            if self._unwashed:
                self._wash(db)

    def _fit(self, db: sqlite3.Connection) -> None:
        size = db.execute("SELECT COALESCE(SUM(LENGTH(said)),0) FROM ledger WHERE kind=?", (KIND,)).fetchone()[0]
        room = (shutil.disk_usage(self.kernel.state_dir).free + size) // SHARE
        if size <= room:
            return
        for i, length in db.execute("SELECT id, LENGTH(said) FROM ledger WHERE kind=? ORDER BY id", (KIND,)).fetchall():
            if size <= room * 9 // 10:
                break
            size -= length if self._drop(db, [(i,)]) else 0

    def _taken_back(self, mark: str, ts: float, names: list[str]) -> None:
        with self._lock:
            db = self._open()
            if db is None:
                return
            with self._change(db):
                key = self._key(db)
                rows = db.execute(
                    f"SELECT id, thread, said FROM ledger WHERE corrects IS NULL AND id IN (SELECT id FROM ledger_files WHERE file IN ({','.join('?' * len(names))})) "
                    "ORDER BY id DESC LIMIT 50", [self._hash(key, "file", n) for n in names]).fetchall() if key else []
                here = {self._hash(key, "file", n): n for n in names} if key else {}
        for i, thread, said in rows:
            line, at = json.loads(said), i / 1e6
            changed = {f["f"] for f in line["files"] if "changed" in f["how"]} & set(here)
            if line["who"] == "agent" and changed and at - line["s"] - 2 <= ts <= at + 1:
                files = {n: _File() for h, n in here.items() if h in changed and self._may_see(n, thread)}
                for f in files.values():
                    f.need = False
                if files:
                    new = {"v": 1, "who": "person", "check": {"by": "person", "said": "no"}, "learn": False}
                    self._add(mark, thread, new, files, (), corrects=i)
                return

    # ---------------------------------------------------------------- making a line

    def _line(self, noted: Noted, turn: Mapping[str, Any], tools: list[Mapping[str, Any]], room: int, run: Optional[Mapping[str, Any]],
              stands: Optional[set[str]]) -> tuple[dict[str, Any], dict[str, _File], list[str]]:
        """The line without its hashes, the files in it, and the names of the question: a letter for the kind, then the name if a file here holds it."""
        k, found = self.kernel, {}  # type: ignore[var-annotated]

        def at(name: Any) -> _File:
            return found.setdefault(str(name), _File())

        for b in noted.loaded or ():
            if b.get("auto_generated") or b.get("tier") == "W0" or b.get("kind") == "tool_output":
                continue
            texts = b.get("member_contents") or {}
            for name in b.get("members") or [b.get("file") or b.get("source_file")]:
                if name:
                    f = at(name)
                    f.how.add("loaded")
                    f.texts.append(str(texts.get(name) or b.get("content") or ""))
                    f.tokens += int(b.get("tokens") or 0) // max(1, len(b.get("members") or ()))
                    f.fresh |= b.get("id") in noted.fresh
        for b in noted.at_last:  # the model loaded these itself on the way
            if b.get("file") and b["file"] not in found and b.get("kind") != "tool_output" and not b.get("auto_generated") and b.get("tier") != "W0":
                at(b["file"]).how.add("read")
                at(b["file"]).texts.append(str(b.get("content") or ""))
        checks = self._of_a_run(run, stands, at) if run is not None else self._of_a_chat(tools, at)

        places: dict[str, _File] = {}
        left_out = False

        def place(name: str) -> str:
            """The name under which the rules know this file. "" if it is not there, or models may not see it."""
            _, _, resolved, rel = k.guardrails.evaluate_path_mode(name)
            there = resolved is not None and not _in_skipped(rel) and (k.workspace_root / rel).is_file()
            return rel if there and self._may_see(rel, noted.thread, None, noted.view) else ""

        for name, f in found.items():
            rel = place(name)
            if rel and ("loaded" not in f.how or all(self._may_see(rel, noted.thread, text, noted.view) for text in f.texts)):
                places[rel] = _both(places[rel], f) if rel in places else f
            else:
                left_out = True

        for b in list(k.active_bricks):  # the model was not shown these, so they are not among what it was sent
            left_out = left_out or any(not place(str(n)) for n in b.get("members") or [b.get("file")] if n and n not in found)

        def may_say(path: str) -> bool:
            path = without_dot_slash(path.replace("\\", "/")).lstrip("/")
            fits = [f for rel, f in places.items() if f"/{rel}".endswith(f"/{path}")]
            if not fits and (rel := place(path)):
                fits = [places.setdefault(rel, _File())]
            for f in fits:
                f.how.add("named")
            return bool(fits)

        said, names, plain = wording(noted.asked, may_say)
        texts = [t for f in places.values() for t in f.texts]
        kinds = [_kind_of(n)[0] + (n if any(all(part in t for part in re.split(r"\W+", n)) for t in texts) else "") for n in names]

        answer, receipt = str(turn.get("assistant") or ""), turn.get("receipt") or {}
        how = "stopped" if "stopped" in receipt or receipt.get("aborted") or receipt.get("timed_out") else "broke_off" if receipt.get("broke_off") else (
            "not_there" if run is None and _NOT_THERE.search(answer[:2000]) else "given")
        if run is None and how == "given":
            for piece in quoted(answer, noted.asked):
                holds = [f for f in places.values() if any(piece in t for t in f.texts)]
                if len(holds) == 1:
                    holds[0].need = True
            checks = {"by": "words"} if any(f.need for f in places.values()) else {"by": None}
        elif how != "given":
            for f in places.values():
                f.need = None
            checks = {"by": None}
        need = any(f.need for f in places.values())
        line: dict[str, Any] = {
            "v": 1, "who": noted.who, "turn": str(turn.get("id") or ""), "commit": commit_of(k.workspace_root), "asked": said, "plain": plain,
            "s": round(time.time() - noted.began, 1), "room": int(room or 0), "answer": how, "check": checks if need or checks.get("by") == "test" else {"by": None},
            "learn": need,
        }
        if again := (run or {}).get("second_try"):
            line["again"] = {"why": "tests", **{a: b for a, b in again.items() if a in ("kept", "first", "second")}}
        if left_out:
            line["left_out"] = True
        return line, places, kinds

    @staticmethod
    def _of_a_chat(tools: list[Mapping[str, Any]], at: Any) -> dict[str, Any]:
        from kvlink.studio.kernel import files_read_by

        for call in tools:
            result = (call.get("result") or {}).get("result") if (call.get("result") or {}).get("ok") else None
            if not isinstance(result, Mapping):
                continue
            hits = [h for h in result.get("hits") or () if isinstance(h, Mapping) and h.get("path")]
            for h in hits:
                f = at(h["path"])
                f.how.add("offered")
                for part, points in (h.get("rrf_breakdown") or {}).items():
                    if _LABEL.match(str(part)) and isinstance(points, (int, float)):
                        f.points[part] = max(f.points.get(part, 0.0), round(float(points), 5))
            name = str(call.get("name"))
            for file in files_read_by(name, call.get("arguments") or {}, result) - {str(h["path"]) for h in hits}:
                f = at(file)
                if name in _ONE_FILE:
                    f.how.add("read")
                    f.texts.append(str(result.get("text") or result.get("content") or ""))
                else:
                    f.how.add("found")
        return {"by": None}

    @staticmethod
    def _of_a_run(run: Mapping[str, Any], stands: Optional[set[str]], at: Any) -> dict[str, Any]:
        """What a coding run read and changed. If its tests passed after the last change, the files it changed were needed."""
        from kvlink.studio.second_try import is_test, read_result

        before = last = None
        changed: dict[str, bool] = {}  # file -> it was there before
        for e in run.get("tool_events") or ():
            tool, file = e.get("tool"), e.get("path")
            if tool == "run_command":
                command = str((e.get("arguments") or {}).get("command") or "")
                if is_test(command) and (result := read_result(str(e.get("raw_text") or ""))):
                    last = (result.passed, result.failed) if e.get("ok") or result.failed else None
                    before = last if not changed else before
            elif not e.get("ok"):
                continue
            elif tool in ("edit_file", "write_file"):
                for name in e.get("mutated_paths") or ():
                    if stands is None or name in stands:
                        changed.setdefault(name, e.get("classification") != "CREATED")
                        last = None  # tests from before say nothing about this
            elif tool == "read_file" and file:
                at(file).how.add("read")
            elif tool == "grep_code":
                for name in set(_GREP_LINE.findall(str(e.get("raw_text") or ""))):
                    at(name).how.add("found")
        kept = (run.get("second_try") or {}).get("kept")
        passed = last is not None and last[0] > 0 and last[1] == 0 and kept in (None, "second")
        for name, was in changed.items():
            f = at(name)
            f.how.add("changed" if was else "made")
            f.need = passed and was or None
        out: dict[str, Any] = {"by": "test" if passed and changed else None}
        if passed and changed and before is not None:
            out["before"] = list(before)  # passed, failed
        return out


def _both(a: _File, b: _File) -> _File:
    a.how |= b.how
    a.points.update(b.points)
    a.texts += b.texts
    a.tokens, a.fresh, a.need = a.tokens + b.tokens, a.fresh or b.fresh, a.need or b.need
    return a


def _entry(file: str, f: _File, text: Optional[str]) -> dict[str, Any]:
    """`t`: tokens. `new`: its text was sent to the model for this question and was not there before. `x`: which text it was, without git."""
    return {"f": file, "how": sorted(f.how), **({"t": f.tokens} if f.tokens else {}), **({"new": True} if f.fresh else {}), **({"x": text} if text else {}),
            **({"points": f.points} if f.points else {}), **({} if f.need is None else {"need": f.need})}


def _without_names(line: dict[str, Any]) -> dict[str, Any]:
    """The names of the question keep their kind only, and nothing says which text a file had."""
    files = [{a: b for a, b in f.items() if a != "x"} for f in line["files"]]
    return {**line, "files": files, "names": [n[:1] for n in line.get("names") or ()]}


def _skipped() -> frozenset[str]:
    from kvlink.studio.coding_tools import _SCAN_SKIP_DIRS

    return _SCAN_SKIP_DIRS


def _in_skipped(file: str) -> bool:
    """Folders of tools and packages, which nobody walks through."""
    skip = _skipped()
    return any(part in skip or part.startswith(".kv") for part in file.split("/")[:-1])

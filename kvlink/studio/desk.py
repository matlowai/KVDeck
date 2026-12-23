"""The Desk: questions agents ask the operator, the answers, and the threads of work.

    python3 -P -m kvlink.studio.desk ask "Which site first?" --option "a|Site A|Starts today" --option "b|Site B" --recommend a
    python3 -P -m kvlink.studio.desk wait q-0123456789ab
    python3 -P -m kvlink.studio.desk listen            # sleep until the operator writes to this session
    python3 -P -m kvlink.studio.desk list
    python3 -P -m kvlink.studio.desk withdraw q-0123456789ab
    python3 -P -m kvlink.studio.desk thread my-thread --title "..." --goal "..." --state moving

An answer or a message is direction, not permission. Every agent here runs as the same Linux user, so no file can
prove that a yes came from the operator. Questions of kind "approval" are therefore never answered here.
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import datetime as dt
import fcntl
import hashlib
import json
import os
import queue
import re
import secrets
import select
import stat
import struct
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterator, Optional

from kvlink.studio.harness_bridge import HarnessBridge, clean, clean_tree, iso

NOT_PERMISSION = ("This is direction, not permission. It does not allow you to push, publish, delete, spend or deploy. "
                  "For any of those, ask the operator in your own terminal.")
KINDS = ("direction", "approval")
THREAD_STATES = ("moving", "waiting", "parked", "done")
MAX_UNREAD = 20
SHOWN_CLOSED = 50   # answered and withdrawn questions in a snapshot; all of them stay in the file
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,99}")


class DeskError(ValueError):
    def __init__(self, code: str, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.code, self.status = code, status


def desk_dir() -> Path:
    return Path(os.environ.get("KVDECK_DESK_DIR") or Path.home() / ".local/state/kvlink/desk").expanduser()


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _text(value: Any, name: str, limit: int, *, needed: bool = False) -> str:
    if value is not None and not isinstance(value, str):
        raise DeskError("BAD_FIELD", f"{name} must be text")
    if value and len(value) > limit:
        raise DeskError("TOO_LONG", f"{name} is longer than {limit} characters; put it in a file and name the file as evidence")
    out = clean(value, limit)
    if needed and not out:
        raise DeskError("BAD_FIELD", f"{name} is empty")
    return out


def _id(value: Any, name: str) -> Optional[str]:
    if value in (None, ""):
        return None
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise DeskError("BAD_FIELD", f"{name} may hold letters, digits and . _ : / - only, at most 100")
    return value


class Desk:
    """One owner-only JSON file, replaced whole, with a lock file so two writers never lose a change."""

    def __init__(self, folder: Any = None) -> None:
        self.dir = Path(folder) if folder else desk_dir()
        self.file = self.dir / "desk.json"

    def _folder(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        st = os.lstat(self.dir)
        if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
            raise DeskError("BAD_FOLDER", f"{self.dir} is not a folder owned by you", 500)
        if stat.S_IMODE(st.st_mode) != 0o700:
            os.chmod(self.dir, 0o700)

    def read(self) -> dict[str, Any]:
        try:
            data = json.loads(self.file.read_bytes())
        except FileNotFoundError:
            data = {}
        except (OSError, ValueError) as e:
            # Never start again from empty: that would throw away the operator's answers.
            raise DeskError("DESK_UNREADABLE", f"{self.file} cannot be read ({type(e).__name__}); it was left as it is", 500) from e
        if not isinstance(data, dict) or not all(isinstance(data.get(k, {}), dict) for k in ("questions", "threads", "seen", "messages")):
            raise DeskError("DESK_UNREADABLE", f"{self.file} has an unknown form; it was left as it is", 500)
        return {"version": 1, "questions": data.get("questions", {}), "threads": data.get("threads", {}), "seen": data.get("seen", {}),
                "messages": data.get("messages", {})}

    @contextlib.contextmanager
    def change(self) -> Iterator[dict[str, Any]]:
        self._folder()
        fd = os.open(self.dir / "lock", os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            data = self.read()
            before = json.dumps(data, sort_keys=True)
            yield data
            if json.dumps(data, sort_keys=True) != before:
                self._write(data)
        finally:
            os.close(fd)

    def _write(self, data: dict[str, Any]) -> None:
        tmp = self.dir / f".desk.{os.getpid()}.{secrets.token_hex(4)}"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh, ensure_ascii=False, indent=1)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.file)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise

    # -- questions

    def ask(self, text: str, *, options: Any = (), recommended: Optional[str] = None, why: str = "", blocks: str = "",
            kind: str = "direction", agent_id: Optional[str] = None, thread_id: Optional[str] = None, evidence: Any = ()) -> dict[str, Any]:
        if kind not in KINDS:
            raise DeskError("BAD_FIELD", "kind is direction or approval")
        opts = []
        for o in options:
            opts.append({"id": _id(o.get("id"), "option id") or str(len(opts) + 1),
                         "label": _text(o.get("label"), "option label", 300, needed=True),
                         "effect": _text(o.get("effect"), "option effect", 800)})
        ids = [o["id"] for o in opts]
        if len(set(ids)) != len(ids) or len(ids) > 12:
            raise DeskError("BAD_FIELD", "options need different ids, at most 12")
        if recommended and recommended not in ids:
            raise DeskError("BAD_FIELD", "the recommended option is not one of the options")
        q = {"id": "q-" + secrets.token_hex(6), "thread_id": _id(thread_id, "thread"), "agent_id": _id(agent_id, "agent"),
             "asked_utc": now(), "text": _text(text, "question", 4000, needed=True), "options": opts, "recommended": recommended or None,
             "why": _text(why, "why", 2000), "blocks": _text(blocks, "blocks", 1000), "kind": kind,
             "evidence": [{"label": _text(e.get("label"), "evidence label", 200), "path": _text(e.get("path"), "evidence path", 1000, needed=True)}
                          for e in list(evidence)[:20]],
             "status": "open", "answer": None, "source": "asked"}
        with self.change() as d:
            d["questions"][q["id"]] = q
        return q

    def question(self, qid: Any) -> dict[str, Any]:
        q = self.read()["questions"].get(qid) if isinstance(qid, str) else None
        if not q:
            raise DeskError("NO_SUCH_QUESTION", "There is no question with that id", 404)
        return q

    def answer(self, qid: Any, option_id: Any = None, text: Any = None) -> dict[str, Any]:
        """One answer to one question. The words of a question never change, so its id stands for them."""
        if isinstance(qid, str) and qid.startswith("found-"):
            raise DeskError("ANSWER_IN_TERMINAL", "This question was seen in a session, not asked here. Answer it in that session's terminal.", 409)
        said = _text(text, "answer", 4000)
        with self.change() as d:
            q = d["questions"].get(qid) if isinstance(qid, str) else None
            if not q:
                raise DeskError("NO_SUCH_QUESTION", "There is no question with that id", 404)
            if q["kind"] != "direction":
                raise DeskError("APPROVAL_NOT_HERE", "This asks for permission, and the Desk cannot prove who says yes. Answer it in the agent's terminal.", 403)
            if q["status"] != "open":
                raise DeskError("ALREADY_CLOSED", f"This question is already {q['status']}", 409)
            if option_id not in (None, "") and option_id not in [o["id"] for o in q["options"]]:
                raise DeskError("NO_SUCH_OPTION", "That option does not belong to this question")
            if not option_id and not said:
                raise DeskError("EMPTY_ANSWER", "Choose an option or write an answer")
            q["answer"] = {"option_id": option_id or None, "text": said, "answered_utc": now()}
            q["status"] = "answered"
        return q

    def withdraw(self, qid: str) -> dict[str, Any]:
        with self.change() as d:
            q = d["questions"].get(qid)
            if not q:
                raise DeskError("NO_SUCH_QUESTION", "There is no question with that id", 404)
            if q["status"] != "open":
                raise DeskError("ALREADY_CLOSED", f"This question is already {q['status']}", 409)
            q["status"] = "withdrawn"
        return q

    def wait(self, qid: str, timeout: Optional[float] = None) -> Optional[dict[str, Any]]:
        """Sleep until the question is closed. None when the time ran out."""
        def closed() -> Optional[dict[str, Any]]:
            q = self.question(qid)
            return q if q["status"] != "open" else None
        return self._until(closed, timeout)

    def _until(self, look: Any, timeout: Optional[float]) -> Any:
        self._folder()
        end = time.monotonic() + timeout if timeout else None
        notices = Notices()
        told = notices.add(str(self.dir))  # before the first look, so nothing slips in between
        try:
            while True:
                found = look()
                if found:
                    return found
                left = None if end is None else end - time.monotonic()
                if left is not None and left <= 0:
                    return None
                if not told:
                    time.sleep(min(2.0, left or 2.0))  # a timer only where no notifications can be had, such as macOS
                elif select.select([notices.fd], [], [], left)[0]:
                    notices.read()
        finally:
            notices.close()

    # -- messages from the operator to one session

    def say(self, agent_id: Any, text: Any) -> dict[str, Any]:
        aid = _id(agent_id, "agent")
        if not aid:
            raise DeskError("BAD_FIELD", "a message needs an agent")
        with self.change() as d:
            if sum(m["agent_id"] == aid and not m["read_utc"] for m in d["messages"].values()) >= MAX_UNREAD:
                raise DeskError("TOO_MANY", f"{MAX_UNREAD} messages already wait for this session, which has not read them", 409)
            m = {"id": "m-" + secrets.token_hex(6), "agent_id": aid, "text": _text(text, "message", 4000, needed=True),
                 "sent_utc": now(), "read_utc": None}
            d["messages"][m["id"]] = m
        return m

    def said(self, agent_id: str) -> list[dict[str, Any]]:
        return [m for m in self.read()["messages"].values() if m["agent_id"] == agent_id][-40:]

    def hear(self, agent_id: str) -> list[dict[str, Any]]:
        """The messages this session has not read. Each is handed out once."""
        if all(m["read_utc"] or m["agent_id"] != agent_id for m in self.read()["messages"].values()):
            return []
        with self.change() as d:
            new = [m for m in d["messages"].values() if m["agent_id"] == agent_id and not m["read_utc"]]
            for m in new:
                m["read_utc"] = now()
        return new

    def _ear(self, agent_id: str) -> Path:
        return self.dir / "listening" / hashlib.sha256(agent_id.encode()).hexdigest()[:32]

    def listen(self, agent_id: Any, timeout: Optional[float] = None) -> list[dict[str, Any]]:
        """Sleep until the operator writes. While it sleeps it holds a lock, which ends with the process however it ends."""
        aid = _id(agent_id, "agent")
        if not aid:
            raise DeskError("BAD_FIELD", "say which session listens: --agent claude:<session id>")
        self._folder()
        ear = self._ear(aid)
        ear.parent.mkdir(exist_ok=True, mode=0o700)
        fd = os.open(ear, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH)
            os.pwrite(fd, b"1", 0)  # a change the page is told about; closing the file is the other one
            return self._until(lambda: self.hear(aid), timeout) or []
        finally:
            os.close(fd)

    def listening(self, agent_id: str) -> bool:
        try:
            fd = os.open(self._ear(agent_id), os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
        except OSError:
            return False
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return False
        except BlockingIOError:
            return True
        finally:
            os.close(fd)

    # -- threads

    def thread(self, tid: str, **fields: Any) -> dict[str, Any]:
        """Create a thread or change some of its fields. Fields given as None stay as they are."""
        key = _id(tid, "thread id")
        if not key:
            raise DeskError("BAD_FIELD", "a thread needs an id")
        with self.change() as d:
            t = d["threads"].get(key) or _thread({"id": key, "title": key})
            for name, value in fields.items():
                if value is None:
                    continue
                if name == "queue_ids":
                    value = [_id(v, name) for v in value if v][:100]
                elif name == "agent_ids":
                    value = [_text(v, name, 200) for v in value if v][:100]  # ids or names, looked up when shown
                elif name == "evidence":
                    value = [_text(v, name, 1000) for v in value][:50]
                elif name == "state" and value not in THREAD_STATES:
                    raise DeskError("BAD_FIELD", "state is one of " + ", ".join(THREAD_STATES))
                else:
                    value = _text(value, name, 2000)
                t[name] = value
            t["updated_utc"] = now()
            d["threads"][key] = t
        return t

    def threads(self, notes: list[str]) -> list[dict[str, Any]]:
        """The Desk's own threads, then those in the file named by KVDECK_DESK_THREADS. The newer of two wins."""
        data = self.read()
        out = {k: _thread(t) for k, t in data["threads"].items()}
        name = os.environ.get("KVDECK_DESK_THREADS")
        if not name:
            return list(out.values())
        path = Path(name).expanduser()
        try:
            if path.stat().st_size > 5_000_000:
                raise ValueError("too large")
            rows = json.loads(path.read_bytes())
            rows = rows.get("threads") if isinstance(rows, dict) else rows
            rows = [_thread(r) for r in rows if isinstance(r, dict) and r.get("id")]
            file_time = iso(path.stat().st_mtime)
        except (OSError, ValueError, TypeError, RecursionError) as e:
            notes.append(f"Threads file: {'not found' if isinstance(e, FileNotFoundError) else 'could not be read'} ({clean(path, 300)})")
            return list(out.values())
        # A thread without its own time gets the time its words last changed, not the time the whole file was
        # saved. Otherwise one edit would make every thread look fresh and none would ever go cold.
        marks = {r["id"]: hashlib.sha256(json.dumps({**r, "updated_utc": None}, sort_keys=True).encode()).hexdigest()[:16]
                 for r in rows if not r["updated_utc"]}
        if any((data["seen"].get(i) or [None])[0] != m for i, m in marks.items()):
            with self.change() as d:
                for i, m in marks.items():
                    if (d["seen"].get(i) or [None])[0] != m:
                        d["seen"][i] = [m, file_time]
                data = d
        for r in rows:
            r["updated_utc"] = r["updated_utc"] or data["seen"][r["id"]][1]
            if r["id"] not in out or (r["updated_utc"] or "") > (out[r["id"]]["updated_utc"] or ""):
                out[r["id"]] = r
        return list(out.values())


def _thread(r: dict[str, Any]) -> dict[str, Any]:
    t: dict[str, Any] = {k: clean(r.get(k), 2000) for k in ("id", "title", "goal", "state", "last_result", "next_step", "reason")}
    t["updated_utc"] = clean(r.get("updated_utc"), 40) or None
    if t["state"] not in THREAD_STATES:
        t["state"] = "waiting"
    for k in ("agent_ids", "queue_ids", "evidence"):
        v = r.get(k)
        t[k] = clean_tree(v, 1000) if isinstance(v, list) else []
    if isinstance(r.get("agents"), list):  # a file written by hand may name them here
        t["agent_ids"] += clean_tree(r["agents"], 1000)
    return t


def link_threads(threads: list[dict[str, Any]], agents: list[dict[str, Any]], names: dict[str, str], notes: list[str]) -> None:
    """Turn the agents a thread names (id, agents-log name or exact helper title) into ids, and tell each agent its thread."""
    known = {a["id"]: a for a in agents}
    titles: dict[str, list[str]] = {}
    for a in agents:
        if a["parent_id"]:
            titles.setdefault(a["title"], []).append(a["id"])
    owners: dict[str, list[str]] = {}
    for t in threads:
        found: list[str] = []
        lost: list[str] = []
        for name in t["agent_ids"]:
            name = str(name)
            hits = [name] if name in known else [names[name]] if names.get(name) in known else titles.get(name, [])
            found += [h for h in hits if h not in found]
            if not hits:
                lost.append(name)
        t["agent_ids"] = found
        for a in found:
            owners.setdefault(a, []).append(t["id"])
        if lost:
            notes.append(f"Thread {t['id']}: not in the list of agents: " + ", ".join(clean(n, 100) for n in lost[:10]))

    def threads_of(aid: Optional[str], depth: int = 0) -> list[str]:
        if aid in owners or aid not in known or depth > 8:
            return owners.get(aid or "", [])
        up = threads_of(known[aid]["parent_id"], depth + 1)
        return up if len(up) == 1 else []  # with several, guessing one would be wrong

    for a in agents:
        mine = threads_of(a["id"])
        a["thread_id"] = mine[0] if mine else None


class Notices:
    """File notifications for a few folders: inotify, or fanotify when this account has no inotify handles left.

    The usual limit is 128 per account and code editors use many. `fd` is -1 when neither can be had.
    """

    # written, closed, moved out, moved in, created, deleted: both systems use the same numbers
    MASK = 0x2 | 0x8 | 0x40 | 0x80 | 0x100 | 0x200
    LOST, FOLDER = 0x4000, 0x40000000  # too many at once to list; this one is about a folder

    def __init__(self) -> None:
        self.fd, self._fan, self._wd = -1, False, {}
        with contextlib.suppress(OSError, AttributeError):
            self._libc = ctypes.CDLL(None, use_errno=True)
            self.fd = self._libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
            if self.fd < 0:
                self.fd = self._libc.fanotify_init(0x1 | 0x2 | 0x400 | 0x800, os.O_RDONLY)  # no wait, name each file
                self._fan = self.fd >= 0

    def _mark(self, how: int, folder: str) -> int:
        return self._libc.fanotify_mark(self.fd, how | 0x8, ctypes.c_uint64(self.MASK | self.FOLDER | 0x08000000), -100, os.fsencode(folder))

    def add(self, folder: str) -> bool:
        if self.fd < 0:
            return False
        if self._fan:
            return self._mark(0x1, folder) == 0
        wd = self._libc.inotify_add_watch(self.fd, os.fsencode(folder), self.MASK)
        if wd >= 0:
            self._wd[folder] = wd
        return wd >= 0

    def drop(self, folder: str) -> None:
        if self._fan:
            self._mark(0x2, folder)
        elif folder in self._wd:
            self._libc.inotify_rm_watch(self.fd, self._wd.pop(folder))

    def read(self) -> list[tuple[int, str]]:
        """Everything that has arrived, as (what happened, file name). Never waits."""
        out: list[tuple[int, str]] = []
        with contextlib.suppress(BlockingIOError):
            while self.fd >= 0:
                data, at = os.read(self.fd, 65536), 0
                while at < len(data):
                    if self._fan:  # a 24-byte head, then a record: 12 bytes, a handle that tells its size, the name
                        size, _, _, head, what = struct.unpack_from("IBBHQ", data, at)
                        name = b""
                        if size > head + 20:
                            name = data[at + head + 20 + struct.unpack_from("I", data, at + head + 12)[0]:at + size]
                        at += size
                    else:
                        _, what, _, size = struct.unpack_from("iIII", data, at)
                        name = data[at + 16:at + 16 + size]
                        at += 16 + size
                    out.append((what, os.fsdecode(name.split(b"\0")[0])))
        return out

    def close(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1


class Watcher:
    """Tells listening pages that something they show has changed, without saying what.

    It sleeps on file and process notifications. Only when one arrives does it look, and only when a question,
    answer, thread or session state is different does it speak. It runs while at least one page listens.
    """

    GATHER_S = 0.25  # a turn writes many lines at once: let them arrive, then look once
    REST_S = 2.0     # and look at most this often, however busy the sessions are

    def __init__(self, look: Any, bridge: HarnessBridge) -> None:
        self._look, self._bridge = look, bridge
        self._lock = threading.Lock()
        self._listeners: list[Any] = []
        self._bell: Optional[int] = None
        self.deaf = False  # no file notifications could be had

    def join(self, q: Any) -> None:
        with self._lock:
            self._listeners.append(q)
            if self._bell is None:
                hear, self._bell = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
                threading.Thread(target=self._run, args=(hear, self._bell), name="kvdeck-desk-watch", daemon=True).start()
                return  # it speaks once when it is ready, so nothing between loading and listening is lost
        self._tell([q])

    def leave(self, q: Any) -> None:
        with self._lock:
            if q in self._listeners:
                self._listeners.remove(q)
            if not self._listeners and self._bell is not None:
                os.close(self._bell)  # the thread sees the pipe end
                self._bell = None

    def _tell(self, to: list[Any]) -> None:
        for q in to:
            with contextlib.suppress(queue.Full):
                q.put_nowait(("desk_changed", {"changed_utc": now()}))

    def _mark(self) -> str:
        s = self._look()
        # Words count only for sessions the operator is talking to; the others would ring all day.
        seen = [[(a["id"], a["state"], a["title"], a["thread_id"], a["listening"], a["unread"], a["last_text"] if a["talking"] else "") for a in sorted(s["agents"], key=lambda a: a["id"])],
                [(q["id"], q["status"], q["thread_id"]) for q in s["questions"]], sorted(s["threads"], key=lambda t: t["id"])]
        return hashlib.sha256(json.dumps(seen, sort_keys=True).encode()).hexdigest()

    def _run(self, hear: int, bell: int) -> None:
        notices = Notices()
        self.deaf = notices.fd < 0
        added: dict[str, tuple[int, str]] = {}  # folder -> which folder that was, and the file names that matter
        ends: dict[int, int] = {}               # process id -> a handle that wakes us when the process ends
        matters = re.compile("(?!)")

        def follow() -> bool:
            """Bring the watches up to date; True when something new is watched."""
            nonlocal matters
            fresh = False
            wanted, pids = self._bridge.watch()
            wanted[str(desk_dir())] = r"desk\.json"
            wanted[str(desk_dir() / "listening")] = "[0-9a-f]{32}"
            if os.environ.get("KVDECK_DESK_THREADS"):
                path = Path(os.environ["KVDECK_DESK_THREADS"]).expanduser()
                wanted[str(path.parent)] = re.escape(path.name) + "|" + wanted.get(str(path.parent), "(?!)")
            for folder, pattern in wanted.items():
                try:
                    now_there = (os.stat(folder).st_ino, pattern)
                except OSError:
                    added.pop(folder, None)
                    continue
                if added.get(folder) != now_there and notices.add(folder):
                    added[folder] = now_there
                    fresh = True
            for folder in set(added) - set(wanted):
                del added[folder]
                notices.drop(folder)
            matters = re.compile("|".join(sorted({p for _, p in added.values()})) or "(?!)")
            for pid in set(ends) - set(pids):
                os.close(ends.pop(pid))
            for pid in set(pids) - set(ends):
                with contextlib.suppress(OSError, AttributeError):
                    ends[pid] = os.pidfd_open(pid)
                    fresh = True
            return fresh

        def news() -> bool:
            return any(what & (notices.LOST | notices.FOLDER) or matters.fullmatch(name) for what, name in notices.read())

        try:
            Desk()._folder()
            (desk_dir() / "listening").mkdir(exist_ok=True, mode=0o700)
            last = None
            while True:
                try:
                    mark = self._mark()
                    if follow():         # something may have changed just before we began to watch it
                        mark = self._mark()
                except Exception:        # an odd file must not end the notifications
                    mark = last
                rest = time.monotonic() + self.REST_S
                with self._lock:
                    to = list(self._listeners)
                if mark != last:
                    last = mark
                    self._tell(to)
                while True:
                    ready = select.select([hear, *([] if self.deaf else [notices.fd]), *ends.values()], [], [])[0]
                    if hear in ready:
                        return
                    gone = [p for p, h in ends.items() if h in ready]
                    for p in gone:
                        os.close(ends.pop(p))
                    if news() or gone:
                        break
                if select.select([hear], [], [], max(self.GATHER_S, rest - time.monotonic()))[0]:
                    return
                news()
        except (OSError, ValueError, DeskError):
            return
        finally:
            with self._lock:
                if self._bell == bell and self._listeners:  # we stopped on an error: let the next page start us again
                    os.close(bell)
                    self._bell = None
            notices.close()
            for h in (hear, *ends.values()):
                with contextlib.suppress(OSError):
                    os.close(h)


# ---------------------------------------------------------------- what the server shows

OFF = {"ok": False, "code": "DESK_OFF",
       "error": "The Desk is off. It reads your private coding sessions on this computer, so only you turn it on: "
                "start KVDeck with KVDECK_DESK=1."}


def is_on() -> bool:
    return os.environ.get("KVDECK_DESK", "").strip() == "1"


def snapshot(bridge: HarnessBridge, desk: Desk) -> dict[str, Any]:
    seen = bridge.snapshot()
    notes = list(seen["omissions"])
    sent: list[dict[str, Any]] = []
    try:
        store = desk.read()
        asked = sorted(store["questions"].values(), key=lambda q: q["asked_utc"], reverse=True)
        sent = list(store["messages"].values())
        threads = desk.threads(notes)
    except (DeskError, OSError) as e:
        asked, threads = [], []
        notes.append(f"Desk store: {clean(e, 300)}")
    day_ago = iso(time.time() - 86400) or ""
    for a in seen["agents"]:
        mine = [m for m in sent if m["agent_id"] == a["id"]]
        a["listening"] = desk.listening(a["id"])
        a["unread"] = sum(not m["read_utc"] for m in mine)
        a["talking"] = any(m["sent_utc"] >= day_ago for m in mine)
    closed = [q for q in asked if q["status"] != "open"]
    if len(closed) > SHOWN_CLOSED:
        notes.append(f"Desk: {len(closed) - SHOWN_CLOSED} older closed questions are not shown")
    link_threads(threads, seen["agents"], seen["names"], notes)
    owner = {a["id"]: a["thread_id"] for a in seen["agents"]}
    for q in seen["questions"]:
        q["thread_id"] = owner.get(q["agent_id"])
    return {"ok": True, "observed_utc": seen["observed_utc"],
            "questions": [q for q in asked if q["status"] == "open"] + seen["questions"] + closed[:SHOWN_CLOSED],
            "threads": threads, "agents": seen["agents"], "omissions": notes}


class DeskApi:
    """The four routes. The server has already checked that a person is asking."""

    def __init__(self) -> None:
        self._bridge: Optional[HarnessBridge] = None
        self._watcher: Optional[Watcher] = None
        self._lock = threading.Lock()

    def _ready(self) -> HarnessBridge:
        with self._lock:
            if self._bridge is None:
                self._bridge = HarnessBridge()
                self._watcher = Watcher(lambda: snapshot(self._bridge, Desk()), self._bridge)
            return self._bridge

    def listen(self, q: Any) -> None:
        """Put ("desk_changed", ...) in this queue whenever the Desk changes. Does nothing while the Desk is off."""
        if is_on():
            self._ready()
            self._watcher.join(q)

    def leave(self, q: Any) -> None:
        if self._watcher:
            self._watcher.leave(q)

    def handle(self, method: str, path: str, query: dict[str, list[str]], body: Any = None) -> tuple[int, dict[str, Any]]:
        if not is_on():
            return 503, OFF
        try:
            bridge = self._ready()
            if (method, path) == ("GET", "/api/desk/snapshot"):
                seen = snapshot(bridge, Desk())
                if self._watcher and self._watcher.deaf:
                    seen["omissions"].append("Live updates are off: this account has no file notifications left. Reload to see changes, or raise "
                                             "fs.inotify.max_user_instances.")
                return 200, seen
            if (method, path) == ("GET", "/api/desk/agent"):
                found = bridge.agent((query.get("id") or [""])[0])
                if found:
                    found["said"] = Desk().said(found["agent"]["id"])
                return (200, {"ok": True, **found}) if found else (
                    404, {"ok": False, "code": "NO_SUCH_AGENT", "error": "No agent with that id is in the current list"})
            if (method, path) == ("POST", "/api/desk/answer"):
                body = body if isinstance(body, dict) else {}
                return 200, {"ok": True, "question": Desk().answer(body.get("id"), body.get("option_id"), body.get("text"))}
            if (method, path) == ("POST", "/api/desk/say"):
                body = body if isinstance(body, dict) else {}
                aid = body.get("agent_id")
                found = bridge.agent(aid) if isinstance(aid, str) else None
                if not found:
                    return 404, {"ok": False, "code": "NO_SUCH_AGENT", "error": "No agent with that id is in the current list"}
                if found["agent"]["parent_id"]:
                    raise DeskError("ASK_THE_PARENT", "A helper only hears the session that started it. Write to that one.", 409)
                if found["agent"]["state"] == "ended":
                    raise DeskError("SESSION_CLOSED", "This session is closed. Open it again to talk to it.", 409)
                return 200, {"ok": True, "message": Desk().say(aid, body.get("text"))}
            return 404, {"ok": False, "code": "NOT_FOUND", "error": "No such Desk route"}
        except DeskError as e:
            return e.status, {"ok": False, "code": e.code, "error": str(e)}
        except OSError as e:
            return 500, {"ok": False, "code": "DESK_STORAGE", "error": f"The Desk's files could not be used ({type(e).__name__})"}


# ---------------------------------------------------------------- the command

def _me() -> Optional[str]:
    """The asking session, when its harness says so. A helper cannot be told from its parent this way."""
    env = os.environ
    if env.get("CLAUDE_CODE_SESSION_ID"):
        return "claude:" + env["CLAUDE_CODE_SESSION_ID"]
    return "codex:" + env["CODEX_THREAD_ID"] if env.get("CODEX_THREAD_ID") else None


def _option(raw: str) -> dict[str, str]:
    parts = [p.strip() for p in raw.split("|", 2)]
    if len(parts) < 2:
        raise DeskError("BAD_FIELD", 'write an option as "id|label" or "id|label|what it leads to"')
    return {"id": parts[0], "label": parts[1], "effect": parts[2] if len(parts) > 2 else ""}


def _pair(raw: str) -> dict[str, str]:
    label, sep, path = raw.partition("=")
    return {"label": label, "path": path} if sep else {"label": os.path.basename(raw), "path": raw}


def show(q: dict[str, Any]) -> str:
    out = [f"Question {q['id']} ({q['kind']}, {q['status']}, asked {q['asked_utc']})", q["text"]]
    out += [f"  [{o['id']}] {o['label']}" + (f": {o['effect']}" if o["effect"] else "") + ("  (recommended)" if o["id"] == q["recommended"] else "")
            for o in q["options"]]
    a = q["answer"]
    if a:
        label = next((o["label"] for o in q["options"] if o["id"] == a["option_id"]), "")
        out += [f"Answer ({a['answered_utc']}): " + " ".join(x for x in (f"[{a['option_id']}] {label}" if a["option_id"] else "", a["text"]) if x),
                NOT_PERMISSION]
    return "\n".join(out)


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="python3 -P -m kvlink.studio.desk", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    q = s.add_parser("ask", help="ask the operator something; prints the question's id")
    q.add_argument("text", help="the question ('-' reads it from standard input)")
    q.add_argument("--option", action="append", default=[], metavar="ID|LABEL|EFFECT")
    q.add_argument("--recommend"); q.add_argument("--why", default=""); q.add_argument("--blocks", default="", help="what cannot go on without an answer")
    q.add_argument("--kind", choices=KINDS, default="direction", help="approval: push, publish, delete, spend or deploy; shown, but answered in your terminal")
    q.add_argument("--agent", default=_me()); q.add_argument("--thread"); q.add_argument("--evidence", action="append", default=[], metavar="LABEL=PATH")
    q.add_argument("--wait", action="store_true", help="then sleep until it is answered")
    q = s.add_parser("wait", help="sleep until a question is answered (exit 3: time ran out, 4: withdrawn)")
    q.add_argument("id"); q.add_argument("--timeout", type=float)
    q = s.add_parser("listen", help="sleep until the operator writes to this session on the Desk (exit 3: time ran out)")
    q.add_argument("--agent", default=_me()); q.add_argument("--timeout", type=float)
    q = s.add_parser("list", help="open questions"); q.add_argument("--all", action="store_true"); q.add_argument("--json", action="store_true")
    q = s.add_parser("withdraw", help="take a question back"); q.add_argument("id")
    q = s.add_parser("thread", help="create or change a thread; without fields, show it")
    q.add_argument("id")
    for name in ("title", "goal", "last-result", "next-step", "reason"):
        q.add_argument("--" + name)
    q.add_argument("--state", choices=THREAD_STATES)
    # --agent takes an agent id, an agents-log name or a helper's exact title
    for name in ("agent", "queue", "evidence"):
        q.add_argument("--" + name, action="append", help="repeat for more; replaces the list")
    a = p.parse_args(argv)
    desk = Desk()
    try:
        if a.cmd == "ask":
            made = desk.ask(sys.stdin.read() if a.text == "-" else a.text, options=[_option(o) for o in a.option], recommended=a.recommend,
                            why=a.why, blocks=a.blocks, kind=a.kind, agent_id=a.agent, thread_id=a.thread, evidence=[_pair(e) for e in a.evidence])
            print(made["id"], flush=True)
            if a.kind == "approval":
                print("The Desk only shows this. The operator answers it in your terminal.", file=sys.stderr)
            if not a.wait or a.kind == "approval":
                return 0
            a.id, a.timeout = made["id"], None
        if a.cmd in ("ask", "wait"):
            if desk.question(a.id)["kind"] == "approval" and not a.timeout:
                raise DeskError("APPROVAL_NOT_HERE", "An approval is never answered here, so waiting would not end. Ask in your terminal.")
            done = desk.wait(a.id, a.timeout)
            if done is None:
                print("no answer yet", file=sys.stderr)
                return 3
            print(show(done))
            return 0 if done["status"] == "answered" else 4
        if a.cmd == "listen":
            heard = desk.listen(a.agent, a.timeout)
            if not heard:
                print("nothing yet", file=sys.stderr)
                return 3
            for m in heard:
                print(f"Written on the operator's KVDeck Desk to this session ({m['sent_utc']}):\n{m['text']}\n")
            print(NOT_PERMISSION + "\nReply in this session as usual: the Desk shows what you write here. Then run listen again.")
            return 0
        if a.cmd == "list":
            rows = [q for q in desk.read()["questions"].values() if a.all or q["status"] == "open"]
            print(json.dumps(rows, ensure_ascii=False, indent=1) if a.json else "\n\n".join(map(show, rows)) or "no open questions")
        elif a.cmd == "withdraw":
            print(f"withdrawn {desk.withdraw(a.id)['id']}")
        elif a.cmd == "thread":
            given = {"title": a.title, "goal": a.goal, "state": a.state, "last_result": a.last_result, "next_step": a.next_step,
                     "reason": a.reason, "agent_ids": a.agent, "queue_ids": a.queue, "evidence": a.evidence}
            if any(v is not None for v in given.values()):
                t = desk.thread(a.id, **given)
            else:
                t = next((t for t in desk.threads([]) if t["id"] == a.id), None)
                if not t:
                    raise DeskError("NO_SUCH_THREAD", "There is no thread with that id")
            print(json.dumps(t, ensure_ascii=False, indent=1))
        return 0
    except DeskError as e:
        print(f"desk: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

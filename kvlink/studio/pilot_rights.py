"""What the person has chosen for each of their agents: "asks me", "yes for this session", "acts as me" (this session, or every one).

A choice belongs to one agent's own pass: a key that its connector has made itself (`mcp_connector.Connector.key`). Two programs
that give themselves the same name, or the same session, are two agents here if their keys differ. Only the page can choose, with
the person's token (`server.py`); nothing in the table of actions does.

"Acts as me" for every session belongs to a program and a project. At the press Studio makes a key for the two and puts it into the
person's home folder; here only its hash is kept. The connector knows which program has started it (`started_by.py`), and shows the key
that lies there for this program. Take back deletes both, so an old key opens nothing.

"Acts as me" for one session holds again when that session is opened again (`returns`), and the page shows it until it is taken back. A
session that could not be known again, or that an agent has started, loses it when it ends.

That no agent gives itself this right:
- Threat: an agent with "yes for this session" runs commands with the person's account. It can write this list, or put back an old one.
- Promise: a row counts only if Studio wrote it after a press on the page. A Studio that runs has its rows in memory: the list on the disk can
  take a right away, but gives none. For the next start each row is sealed, and every change makes a new seal, so an old list is worth nothing.
- And the other way: Take back works also from another project's Studio, and if the seal or the list is lost, everybody asks again.
- The person moves things: list and seal lie in one folder, `~/.local/state/kvlink`. Moved together the rights hold, one without the other gives none.
- Not promised: a program that the agent has written can read the seal, or press the buttons of the page. KVDeck asks before a command whose words
  name this folder or KVDeck's own address (`agent_runs.asks_anyway`), and does not look into scripts.
"""
from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Callable, Collection, Mapping, NamedTuple

from kvlink.studio.mcp_connector import agents_folder, every_id, every_key_file, seal_file

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]

ASKS, SESSION, ME = "asks", "session", "me"
EVERY = "every"  # "acts as me", also in the other sessions of this program in this project
PAGE = "page:"  # agents in the browser: their pass comes with the person's token, and ends with the tab


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


class From(NamedTuple):
    """Where a session comes from, as its connector has seen it."""
    program: str = ""  # empty: not known
    by_agent: bool = False
    right: str = ""  # the name of the right for every session
    key: str = ""  # hash of the key for it that this session has shown
    returns: bool = False  # opened again it is known again
    outside: bool = False  # it works in another folder than the project's


class Rights:
    def __init__(self, project: Path) -> None:
        self.project, self._lock = str(project), threading.RLock()
        self._keys: dict[str, str] = {}  # agent -> hash of its key
        self._here: dict[str, str] = {}  # agent -> choice that ends with Studio or the agent
        self._from: dict[str, From] = {}
        self._pressed = {i: r["key"] for i, r in self._kept().items()}  # rows that were there at the start, or that a press here has made since

    # "Acts as me" outlasts Studio. It stands in the person's home folder and is read each time, so taking it back holds everywhere at once.

    @staticmethod
    def _file() -> Path:
        return agents_folder() / "act_as_me.json"

    @staticmethod
    def _seals() -> list[str]:
        with contextlib.suppress(OSError, ValueError):
            return seal_file().read_text(encoding="utf-8").split()
        return []

    @staticmethod
    def _seal(seal: str, name: str, row: Mapping[str, Any]) -> str:
        said = json.dumps([name, {k: v for k, v in row.items() if k != "seal"}], sort_keys=True)
        return hmac.new(seal.encode(), said.encode(), hashlib.sha256).hexdigest()

    def _kept(self) -> dict[str, dict[str, Any]]:
        """The rows with a good seal. Damaged or not there: nobody has the right."""
        for again in (True, True, False):  # another Studio may have changed the seal between the two looks
            with contextlib.suppress(OSError, ValueError, AttributeError):
                rows = {i: r for i, r in json.loads(self._file().read_text(encoding="utf-8")).items() if isinstance(r, dict) and r.get("key")}
                seals = self._seals()
                good = {i: r for i, r in rows.items() if any(hmac.compare_digest(self._seal(s, i, r), str(r.get("seal"))) for s in seals)}
                if len(good) == len(rows) or not again:
                    return good
        return {}

    def _change(self, change: Callable[[dict[str, dict[str, Any]]], Any]) -> None:
        folder = agents_folder()
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        with open(folder / ".lock", "w") as lock:  # another Studio may write too
            if fcntl is not None:
                fcntl.flock(lock, fcntl.LOCK_EX)
            with contextlib.suppress(FileNotFoundError):  # any other trouble with reading stops the change: writing now would lose what stands there
                self._set_aside_if_damaged()
            rows, new = self._kept(), secrets.token_urlsafe(32)
            change(rows)
            # First both seals, then the list, then the new one alone: whoever reads in between finds one that fits.
            self._put(seal_file(), "\n".join([*self._seals()[-2:], new]))
            self._put(self._file(), json.dumps({i: {**r, "seal": self._seal(new, i, r)} for i, r in rows.items()}, indent=1))
            self._put(seal_file(), new)

    def _set_aside_if_damaged(self) -> None:
        """A store that nobody can read gives nobody a right. Before a new one is written it is kept beside it, for the person to look at."""
        there = self._file().read_bytes()
        try:
            whole = isinstance(json.loads(there), dict)
        except ValueError:
            whole = False
        if there and not whole:
            os.replace(self._file(), self._file().with_name(f"act_as_me.damaged-{time.time_ns()}.json"))

    @staticmethod
    def _put(file: Path, text: str) -> None:
        new = file.with_name(f".{secrets.token_hex(4)}.{file.name}")  # a key file keeps its ending, which nobody may open
        with os.fdopen(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(new, file)

    def _name(self, who: str) -> str:
        """The row of this right. One session can work in several projects, and has a row for each."""
        return who if who.startswith("every:") else f"{who}@{_hash(self.project)[:12]}"

    def _row(self, who: str) -> dict[str, Any]:
        name = self._name(who)
        row = self._kept().get(name) or {}
        return row if row and row.get("project") == self.project and self._pressed.get(name) == row["key"] else {}

    def who_is(self, who: str, key: str) -> str:
        """The name of this agent inside KVDeck. Somebody else's key makes somebody else of it, whatever it says of itself."""
        mark = _hash(key)
        with self._lock:
            held = self._keys.get(who) or self._row(who).get("key")
            if held not in (None, mark):
                who = f"{who}~{mark[:12]}"
            self._keys[who] = mark
            return who

    def comes_from(self, who: str, program: str, by_agent: bool, key: str, returns: bool = False, outside: bool = False) -> None:
        """What its connector says with each request. The program is only a word; the key counts, and not in a hand that should not have it."""
        with self._lock:
            key = "" if by_agent or outside else key
            self._from[who] = From(program, by_agent, every_id(program, self.project) if program else "", _hash(key) if key else "", returns and not by_agent, outside)

    def came(self, who: str) -> From:
        return self._from.get(who, From())

    def can_every(self, who: str) -> bool:
        """Whether there is something by which a new session would be known again, and this one is the person's own."""
        came = self.came(who)
        return bool(came.program) and not came.by_agent and not came.outside and not who.startswith(PAGE)

    def by_every(self, who: str) -> bool:
        """This session acts as the person because every one of its program does."""
        came = self.came(who)
        return bool(came.key) and self._row(came.right).get("key") == came.key

    def keeps(self, who: str) -> bool:
        """This one session acts as the person, also when it is opened again."""
        with self._lock:
            row = self._row(who)
            return bool(row) and row["key"] == self._keys.get(who) and not (row.get("returns", True) and self.came(who).by_agent)

    def keeps_key(self, who: str) -> bool:
        """Whether this session needs its key when it is opened again: it acts as the person here or in another project."""
        return self.keeps(who) or any(r.get("who") == who and r["key"] == self._keys.get(who) for r in self._kept().values())

    def of(self, who: str) -> str:
        with self._lock:
            return ME if self.keeps(who) or self.by_every(who) else self._here.get(who, ASKS)

    def every(self, here: Collection[str] = ()) -> list[dict[str, Any]]:
        """All rights that hold without anybody being here, for the page: also those of other folders, so that they can be taken back.
        `one`: of a single session that is closed now. `here`: the sessions of this project that are not."""
        here = {self._name(w) for w in here}
        return [{"id": i, "name": r.get("name"), "since": r.get("since"), "folder": Path(r["project"]).name, "here": r["project"] == self.project,
                 "there": Path(r["project"]).is_dir(), **({} if i.startswith("every:") else {"one": True})}
                for i, r in self._kept().items() if isinstance(r.get("project"), str) and (i.startswith("every:") or r.get("returns", True) and i not in here)]

    def choose(self, who: str, name: str, choice: str) -> None:
        with self._lock:
            if choice not in (ASKS, SESSION, ME, EVERY) or who not in self._keys or choice == EVERY and not self.can_every(who):
                raise ValueError("This agent is not here any more.")
            came = self.came(who)
            if choice != EVERY and self.by_every(who):
                self.end_every(came.right)
            self._here.pop(who, None)
            if choice == SESSION or choice == ME and who.startswith(PAGE):
                self._here[who] = choice
            row = {"name": name, "project": self.project, "since": round(time.time()), "program": came.program, "returns": came.returns}
            if choice == ME and not who.startswith(PAGE):
                self._pressed[self._name(who)] = self._keys[who]
                self._change(lambda rows: rows.update({self._name(who): {**row, "who": who, "key": self._keys[who]}}))
            elif self._name(who) in self._pressed:
                self._forget(self._name(who))
            if choice == EVERY and not self.by_every(who):
                key = secrets.token_urlsafe(32)
                agents_folder().mkdir(parents=True, exist_ok=True, mode=0o700)
                self._put(every_key_file(came.right), key)
                self._pressed[came.right] = _hash(key)
                self._change(lambda rows: rows.update({came.right: {**row, "key": _hash(key)}}))
                self._from[who] = came._replace(key=_hash(key))  # its connector shows the key from the next request on

    def _forget(self, *names: str) -> None:
        for name in names:
            self._pressed.pop(name, None)
        self._change(lambda rows: [rows.pop(name, None) for name in names])

    def end_every(self, right: str) -> str:
        """At once for all sessions of this program in that project, also for one that had the right for itself. Or for one session that is
        closed now. Returns the agent's name."""
        with self._lock:
            kept = self._kept()
            row = kept[right]
            if not right.startswith("every:"):
                self._forget(right)
                who = Path(str(row.get("who"))).name
                if not any(r.get("who") == who for i, r in kept.items() if i != right):  # else the session needs its key in another project
                    with contextlib.suppress(OSError):
                        (agents_folder() / f"{who}.key").unlink(missing_ok=True)
                return str(row.get("name") or "An agent")
            for who, came in self._from.items():
                if came.right == right and self.of(who) == ME:
                    self._here.pop(who, None)
            same = (row.get("project"), row.get("program"))
            self._forget(*(i for i, r in kept.items() if i == right or (r.get("project"), r.get("program")) == same))
            with contextlib.suppress(OSError):
                every_key_file(right).unlink(missing_ok=True)
            return str(row.get("name") or "An agent")

    def left(self, who: str) -> None:
        """The agent's program has ended: with it "yes for this session", the hold on its name, and all that could not be known again."""
        with self._lock:
            if self._row(who).get("returns", True) is False:
                self._forget(self._name(who))
            for each in (self._here, self._keys, self._from):
                each.pop(who, None)

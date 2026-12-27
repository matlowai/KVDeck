""""Unload X and load Y?" One question, one yes of a person, then KVDeck ends the one model server and starts the other.

What holds here, whoever calls:
- Nothing is started or ended but through `Loader.yes` with the token of a question that was made just before and is used once.
  Only the page (with the person's key) and the typing loop of `kvdeck chat` may call it. Agents, tools, RPC and scripts have no way to it.
- Only a server that KVDeck has started itself is ended: process number, start time and start of the computer must be those of its note.
- What the question said is looked at again right before the ending. If somebody new uses the old model, the question comes again.
- If the new model does not come, the old one is loaded again by the same yes.

The notes of what was started lie in the state folder, one for each address. A server stays when KVDeck ends, and the next KVDeck knows it.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import secrets
import select
import shutil
import signal
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path
from typing import Any, Callable, Mapping, NamedTuple, Optional, Protocol

from kvlink import host_memory
from kvlink.studio import servers, starts
from kvlink.studio.brick_fronts import FrontStore, fcntl
from kvlink.studio.ordinary_harm import _stat
from kvlink.studio.starts import Start, covered, visible

# Becomes the server. Before that: ordinary signals, and if memory runs out the system shall end this program before the person's others.
_BECOMES_THE_SERVER = """
import json, os, signal, sys
for s in (signal.SIGHUP, signal.SIGINT, signal.SIGQUIT, signal.SIGTERM, signal.SIGPIPE): signal.signal(s, signal.SIG_DFL)
try:
    with open("/proc/self/oom_score_adj", "w") as f: f.write("800")
except OSError: pass
with os.fdopen(int(sys.argv[1]), "rb") as f: program, folder, words = json.loads(f.read())
try:
    os.chdir(folder)
    os.execv(program, words)
except OSError as e: sys.exit(f"{program}: {e.strerror}")
"""
_A_UNIT = re.compile(r"kvdeck-model-[0-9a-f]{12}\.scope")
_ANSI = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|[@-Z\\-_])")


class NotNow(ValueError):
    """Why nothing is loaded, said to the person."""


class _Cancelled(Exception):
    pass


class Host(Protocol):
    """What the page's KVDeck and the terminal's each know themselves."""

    who: str  # how another KVDeck names this one

    def in_use(self) -> tuple[str, str]: ...  # address and model of the local server that answers here; empty: none
    def files(self) -> int: ...  # how many are loaded
    def others(self, address: str) -> Mapping[str, bool]: ...  # other KVDecks at this server, and whether each has files loaded there
    def busy(self, address: str) -> Optional[bool]: ...  # whether something else is asking it now. None: it does not say
    def reads_in(self, address: str, model: str) -> Optional[float]: ...  # seconds for the loaded files, if that was measured
    def working(self) -> str: ...  # what of this KVDeck needs the model now, in words
    def hold(self, given_up: threading.Event) -> bool: ...  # waits until that has ended, then lets new questions wait. False: given up
    def let_go(self) -> None: ...
    def change(self, address: str, adapter: str, model: str) -> None: ...  # the ordinary change; reads the files again
    def watched(self) -> bool: ...  # whether a page or a chat is open
    def tell(self) -> None: ...  # `state` has changed, or the person has cancelled: `hold` looks again


class Running(NamedTuple):
    """A server that KVDeck has started."""

    address: str
    model: str
    adapter: str
    start: Start
    pid: int
    began: int  # as `Program.start`
    boot: str
    unit: str  # its scope, if the system has such

    @property
    def ours(self) -> bool:
        """Whether anything of it runs. A note is only a file: where the system keeps groups, only the one that KVDeck has made for this server counts, so a wrong
        note can name no other program. The group counts also when the first program has ended and its workers have not."""
        if not self.unit:
            return self.lives and not _scopes()
        return self.on_the_way() or bool(self.in_its_group())  # in this order, see `programs_of`

    def on_the_way(self) -> bool:
        """In its first moment the program is not in its group yet, but it has the name of the group among its words."""
        with contextlib.suppress(OSError):
            return bool(_A_UNIT.fullmatch(self.unit)) and self.lives and f"--unit={self.unit}" in starts._read(self.pid, "cmdline")
        return False

    def in_its_group(self) -> set[int]:
        if not _A_UNIT.fullmatch(self.unit):
            return set()
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            group = Path(f"/proc/{self.pid}/cgroup").read_text(encoding="utf-8").strip().rpartition("::")[2] if self.lives else ""
            if not group.endswith(f"/{self.unit}"):
                group = subprocess.run(["systemctl", "--user", "show", "-P", "ControlGroup", self.unit], capture_output=True, text=True, timeout=10, start_new_session=True).stdout.strip()
            if group.endswith(f"/{self.unit}"):
                return {int(p) for p in Path(f"/sys/fs/cgroup{group}/cgroup.procs").read_text(encoding="ascii").split()}
        return set()

    @property
    def lives(self) -> bool:
        return self.boot == _boot() and (now := _stat(self.pid)) is not None and now.start == self.began and not now.over


class _Plan(NamedTuple):
    row_id: str
    row: Mapping[str, Any]  # what is to be loaded; empty: nothing, the other one is only unloaded
    start: Optional[Start]
    way: str  # load, beside, swap, wait (for a server that was started elsewhere), unload
    old: str  # the name of the model that is in the way or stays
    old_address: str
    old_pid: tuple[int, int]  # number and start time
    ours: Optional[Running]
    room: Optional[bool]  # whether both fit, by what was measured
    uses: Mapping[str, bool]
    busy: Optional[bool]


def short(model: str) -> str:
    return visible(model.rsplit("/", 1)[-1])[:120]


def _seconds(n: float) -> str:
    return "1 second" if round(n) == 1 else f"{n:.0f} seconds"


def _boot() -> str:
    with contextlib.suppress(OSError):
        return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
    return ""


def folder() -> Path:
    """The same for all KVDecks of this person, whatever project they are on."""
    return Path(os.environ.get("KVLINK_STATE_DIR") or Path.home() / ".local" / "state" / "kvlink") / "local_servers"


def _file(address: str, ending: str) -> Path:
    return folder() / f"{re.sub(r'[^0-9A-Za-z.]+', '_', servers.place(address))}{ending}"


def running() -> list[Running]:
    """The servers that KVDeck has started and that still run."""
    out = []
    for file in sorted(folder().glob("*.json")) if folder().is_dir() else ():
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
            said = json.loads(file.read_text(encoding="utf-8"))
            s = said["start"]
            start = Start(tuple(s["words"]), s["folder"], tuple((k, v) for k, v in s["env"]), bool(s["seen"]), tuple(s["files"]))
            one = Running(said["address"], said["model"], said["adapter"], start, int(said["pid"]), int(said["began"]), said["boot"], said["unit"])
            if one.ours:
                out.append(one)
    return out


def _write(one: Running) -> None:
    folder().mkdir(parents=True, exist_ok=True, mode=0o700)
    FrontStore._write(_file(one.address, ".json"), json.dumps({**one._asdict(), "start": one.start._asdict()}).encode())


def programs_of(one: Running, before: Mapping[int, int] = {}) -> dict[int, int]:
    """All that belongs to it, with start times: its scope, its session, and what these have started, also with a session of its own.
    `before`: what was found at an earlier look. It counts as long as it is the same program."""
    on_the_way = one.on_the_way()  # before the group is read: it goes into it between two looks, and the other way round neither would see it
    group = one.in_its_group()
    found = {pid for pid, began in before.items() if (p := _stat(pid)) is not None and p.start == began} | group
    if one.lives and (not one.unit or one.pid in group or on_the_way):  # else the note names a program that is none of ours
        found.add(one.pid)
        found |= {int(n) for n in os.listdir("/proc") if n.isdigit() and (p := _stat(int(n))) is not None and p.session == one.pid}
    return {pid: p.start for pid in starts.with_children(found) if (p := _stat(pid)) is not None and not p.over}


_STEP = re.compile(r"\[\s*(OK|PENDING)\s*\]")  # how our engine tells its steps: one that went well is no reason why the start failed


def _log_lines(address: str, most: int = 1) -> list[str]:
    """The last lines that the server has printed, without colours and without keys."""
    try:
        with open(_file(address, ".log"), "rb") as f:
            at = max(0, os.fstat(f.fileno()).st_size - 8192)
            f.seek(at)
            said = _ANSI.sub("", f.read().decode(errors="replace")).replace("\r", "\n")
            if at:  # the first line is only its end, and a key in it would not be known as one
                said = said.partition("\n")[2]
    except OSError:
        return []
    return [covered(line.strip())[:300] for line in said.splitlines() if line.strip()][-most:]


def _mib(pids: Mapping[int, int]) -> int:
    """The computer's memory that these programs hold; what they share is counted once."""
    total = 0
    for pid in pids:
        with contextlib.suppress(OSError, ValueError, StopIteration):
            with open(f"/proc/{pid}/smaps_rollup", encoding="ascii") as f:
                total += next(int(line.split()[1]) for line in f if line.startswith("Pss:"))
    return total >> 10


def not_approved(start: Start) -> bool:
    """Whether our engine would refuse this model because nobody has approved its publisher. Asks the engine without a card. In doubt no: then the engine says it itself."""
    words = list(start.words)
    if os.path.basename(words[0]) != "flare" or words[1:2] != ["run"] or len(words) < 3 or words[2].startswith("-"):
        return False
    of_ours = []
    trust = Path.home() / ".config" / "flare" / "trust.toml"
    for i, word in enumerate(words):
        name, is_, value = word.partition("=")
        if name in ("--trust-store", "--core-cache", "--config"):
            value = value if is_ else words[i + 1] if i + 1 < len(words) else ""
            of_ours += [name, value]
            trust = Path(start.place, value) if name == "--trust-store" else trust
    try:
        said = subprocess.run([start.program, "models", "inspect", "--json", *of_ours, words[2]], capture_output=True, text=True, timeout=20, cwd=start.place,
                              env=start.surroundings(), stdin=subprocess.DEVNULL, start_new_session=True)  # Ctrl+C in the chat's window is not for it
        if said.returncode:
            return "is not a configured publisher" in said.stderr
        by = json.loads(said.stdout)["core"]["publisher"]
        try:
            trusted = tomllib.loads(trust.read_text(encoding="utf-8")).get("trusted") or []
        except FileNotFoundError:
            trusted = []
        return not any(t.get("fingerprint") == by["fingerprint"] and t.get("namespace") == by["namespace"] for t in trusted)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.SubprocessError):
        return False


def _approve_first(model: str, start: Start) -> str:
    return f"The publisher of {short(model)} is not approved yet. Do that once at the terminal, then choose the model again:\n{start.shown()}"


class Loader:
    """One for each KVDeck."""

    def __init__(self, known: servers.Known, host: Host) -> None:
        self.known, self.host = known, host
        self._lock = threading.RLock()
        self._asked: Optional[tuple[str, _Plan, bool]] = None  # the question that is open, and whether it was asked at this computer. The next one takes its place
        self._works: Optional[threading.Thread] = None
        self._now: dict[str, Any] = {}
        self._held = False  # whether new questions wait
        self._given_up, self._hard = threading.Event(), False
        self._wake = -1  # wakes the thread that waits for programs. Open only while there is one

    # --- the question ---

    def _plan(self, row_id: str, unload: bool = False) -> _Plan:
        if not starts.possible():
            raise NotNow("KVDeck can load models on Linux only. Start the server yourself; KVDeck finds it as soon as it runs.")
        in_use, in_use_model = self.host.in_use()
        ours = running()
        by_place = {servers.place(r.address): r for r in ours}
        if unload:
            row = next((r for r in self.known.rows()[0] if r["id"] == row_id), None)
            if row is None or (one := by_place.get(servers.place(row["backend_url"]))) is None:
                raise NotNow("KVDeck did not start this model, so it does not end it. End it where it was started.")
            return _Plan(row_id, {}, None, "unload", one.model, one.address, (one.pid, one.began), one, None, self.host.others(one.address), self.host.busy(one.address))
        row = next((r for r in self.known.rows()[0] if r["id"] == row_id), None)
        start = self.known.start_of(row_id)
        if row is None or start is None:
            raise NotNow("KVDeck does not know how this model is started. Start it yourself once while KVDeck is open; after that KVDeck can load it.")
        at = servers.place(row["backend_url"])
        if at in by_place and by_place[at].start.key == start.key and by_place[at].lives:
            raise NotNow(f"{short(row['model_id'] or by_place[at].model)} runs already or is being loaded.")

        # Who is in the way? First whoever has the port, then the one that answers, then one that KVDeck has left running.
        same_port = starts.listened(row["backend_url"])
        address = row["backend_url"] if same_port else ""
        if not address and in_use and servers.here(in_use) and starts.listened(in_use) and not starts.changes_itself(in_use):
            address = in_use
        one = by_place.get(at) or (by_place.get(servers.place(address)) if address else ours[-1] if ours else None)  # one of ours at this address may still be loading
        same_port = same_port or at in by_place
        if one is None and not address:
            return _Plan(row_id, row, start, "load", "", "", (0, 0), None, None, {}, None)
        if one:
            address, old, pid, began = one.address, one.model, one.pid, one.began
        else:
            names, it = self.known.ask(address).names, host_memory.pid_at_port(starts._port(address))
            old = names[0] if names else in_use_model if servers.place(address) == servers.place(in_use) else ""
            pid, began = (it, stat.start) if it and (stat := _stat(it)) else (0, 0)
        if same_port and row["model_id"] and old and short(row["model_id"]) == short(old) and one is None:
            raise NotNow(f"{short(old)} runs already.")

        room, last = None, self.known.starts.last(start).get("cards")
        if last and all(last.values()):  # nothing measured, as without an NVIDIA card, counts as no
            free = starts.free_on_cards()
            its = set(starts.cards_of(set(programs_of(one)) if one else starts.with_children({pid}) if pid else set()))
            room = all(free.get(card, 0) >= need for card, need in last.items())
            if its and last and not its & set(last) and not same_port:
                return _Plan(row_id, row, start, "load", old, address, (pid, began), one, room, {}, None)  # it is on another card
        way = "beside" if (room or not pid and one is None) and not same_port else "swap" if one else "wait"  # without a number it belongs to another user: it stays, and the engine sees whether there is room
        if way != "swap":
            return _Plan(row_id, row, start, way, old, address, (pid, began), one, room, {}, None)
        return _Plan(row_id, row, start, way, old, address, (pid, began), one, room, self.host.others(address), self.host.busy(address))

    def _beside_too(self, p: _Plan) -> bool:
        """A server that was started elsewhere is not ended, so it does no harm to try whether there is room beside it."""
        return p.way == "wait" and p.room is None and p.old_address != p.row["backend_url"] and not starts.listened(p.row["backend_url"])

    def question(self, row_id: str, *, at_this_computer: bool, unload: bool = False, why: str = "") -> dict[str, Any]:
        """The question for this row, with the token for the yes. Nothing is changed by it.
        `at_this_computer`: whether the person sits here. From elsewhere, as from a phone, only a command that was confirmed here can be used."""
        with self._lock:
            if self._works is not None:
                raise NotNow(f"KVDeck is just loading {short(self._now.get('model', ''))}. Wait until that has ended, or cancel it.")
            p = self._plan(row_id, unload)
            new, old = short(p.row.get("model_id") or p.row.get("name") or "the model") if p.row else "", short(p.old or "the model there")
            known = p.start is None or self.known.starts.confirmed(p.start)
            self._from_here(p, at_this_computer)
            lines, yes, no, beside = [why] if why else [], f"Load {new}", "Not now", ""
            if p.way == "unload":
                title, yes, no = f"Unload {old}?", f"Unload {old}", f"Keep {old}"
            elif p.way == "swap":
                title, yes, no = f"Unload {old} and load {new}?", f"Unload {old}, load {new}", f"Keep {old}"
            elif p.way == "wait":
                if not p.old_pid[0]:
                    raise NotNow(f"{old} runs at {p.old_address} and was started elsewhere, by a program that KVDeck cannot watch. End it there, then choose {new} again.")
                how = " with Ctrl+C in its window" if in_a_terminal(p.old_pid[0]) else ""
                title, yes, no = f"Load {new} when you have ended {old}?", "Go on when it is ended", f"Keep {old}"
                lines.append(f"{old} was started elsewhere, so KVDeck does not end it. End it there{how}; KVDeck goes on by itself as soon as it is gone.")
                beside = f"Load {new} beside it" if self._beside_too(p) else ""
                if beside:
                    lines.append("Whether there is room for both is not known.")
            else:
                if p.way == "beside" and not p.room:
                    lines.append(f"{old} belongs to another user of this computer. Whether there is room for both is not known.")
                title = f"Load {new}?" + (f" {old} stays loaded{', there is room for both' if p.room else ''}." if p.old else "")
            if p.row and self._same_port(p):
                lines.append(f"Both use port {starts._port(p.row['backend_url'])}.")
            if p.way in ("swap", "unload"):
                if doing := self.host.working():
                    lines.append(f"{old} is still needed: {doing}. KVDeck waits until that has ended.")
                same = p.row and self._same_port(p)
                for name, has_files in p.uses.items():
                    loses = " and loses the files that it has loaded there" if has_files else ""
                    lines.append(f"Another KVDeck uses it: {name}. It gets no more answers from {old}{loses}{f', and is answered by {new} then' if same else ''}.")
                lines.append(f"Something else is asking {old} now; its answer breaks off." if p.busy else f"KVDeck cannot see whether other programs use {old}." if p.busy is None else "")
            last = self.known.starts.last(p.start) if p.start else {}
            if p.row and (n := self.host.files()):
                takes = self.host.reads_in(p.row["backend_url"], p.row["model_id"])
                lines.append(f"Your {'loaded file is' if n == 1 else f'{n} loaded files are'} read again{f', in about {_seconds(takes)}' if takes and takes >= 1 else ''}.")
            if seconds := last.get("seconds"):
                lines.append(f"Last time it was loaded in {_seconds(seconds)}.")
            free, needs = host_memory.total_ram_gib(line_start="MemAvailable:"), (last.get("memory") or 0) / 1024
            if p.way == "swap" and free is not None and p.ours:
                free += (self.known.starts.last(p.ours.start).get("memory") or 0) / 1024
            if free is not None and needs > free:
                lines.append(f"It needed {needs:.0f} GB of the computer's memory last time. {free:.0f} GB {f'will be free without {old}' if p.way == 'swap' else 'are free'}.")
            token = secrets.token_urlsafe(16)
            self._asked = token, p, at_this_computer
            return {"token": token, "title": title, "lines": [line for line in lines if line], "yes": yes, "no": no, "beside": beside,
                    "command": p.start.shown() if p.start else "", "confirmed": known}

    @staticmethod
    def _same_port(p: _Plan) -> bool:
        return bool(p.old) and servers.place(p.row["backend_url"]) == servers.place(p.old_address)

    def _from_here(self, p: _Plan, at_this_computer: bool) -> None:
        if p.start and not at_this_computer and not self.known.starts.confirmed(p.start):
            raise NotNow(f"KVDeck has never loaded {short(p.row.get('model_id') or 'this model')} with this command. Choose it once at the computer on which KVDeck runs, with the page opened there at its own address (127.0.0.1, not through a proxy), and say yes there. After that it works from here too.")

    def yes(self, token: str, *, at_this_computer: bool, beside: bool = False) -> dict[str, Any]:
        """The person's yes to the open question. {}: it is being done, `state` tells how far. Else the question again, because something has changed."""
        with self._lock:
            asked, self._asked = self._asked, None
            if asked is None or not secrets.compare_digest(asked[0].encode(), str(token).encode()):
                raise NotNow("This question is not open any more. Choose the model again.")
            if self._works is not None:
                raise NotNow("KVDeck is just loading a model.")
            p, at_this_computer = asked[1], asked[2] and at_this_computer
            if why := self._new_since(p, self._plan(p.row_id, not p.row)):
                return self.question(p.row_id, at_this_computer=at_this_computer, unload=not p.row, why=why)
            self._from_here(p, at_this_computer)
            if p.start:
                self.known.starts.confirm(p.start)
            self._given_up.clear()
            self._wake = os.eventfd(0, os.EFD_NONBLOCK | os.EFD_CLOEXEC)
            self._now = {"phase": "checks", "model": p.row.get("model_id", ""), "old": p.old, "since": time.time()}
            self._works = threading.Thread(target=self._do, args=(p, beside and self._beside_too(p)), name="load-a-model", daemon=True)
            self._works.start()
            return {}

    @staticmethod
    def _new_since(then: _Plan, now: _Plan) -> str:
        if (then.start and then.start.key) != (now.start and now.start.key):
            return "The command for this model has changed since the question."
        if then.way != now.way or then.old_pid != now.old_pid:
            return "Something has changed since the question."
        return Loader._new_users(then, now.uses, now.busy)

    @staticmethod
    def _new_users(then: _Plan, uses: Mapping[str, bool], busy: Optional[bool]) -> str:
        if new := [name for name in uses if name not in then.uses]:
            return f"Since the question {short(then.old)} is used by another KVDeck too: {', '.join(new)}."
        return f"Since the question something else has begun to ask {short(then.old)}." if busy and then.busy is False else ""

    # --- what the person sees and can press meanwhile ---

    def state(self) -> dict[str, Any]:
        """`phase`: checks, waits_for_end, waits_for_work, ends (`ends` says which), loads, back; or what came of the last one in `said`. Empty: nothing."""
        with self._lock:
            now = dict(self._now)
        if "phase" in now:
            now["seconds"] = round(time.time() - now["since"], 1)
            now["questions_wait"] = self._held
            if now["phase"] == "waits_for_work":
                now["waits_for"] = self.host.working()
            now["can_cancel"] = now["phase"] not in ("checks", "ends")
        if now.get("phase") in ("loads", "back"):
            line = next(iter(_log_lines(now.pop("address", ""))), "")
            now["line"] = "" if starts.APPROVES in line else line
        return now

    def seen(self) -> None:
        """The person has read what came of it."""
        with self._lock:
            if self._works is not None or not self._now:
                return
            self._now = {}
        self._tell()  # another window that shows it

    def cancel(self, phase: str) -> None:
        """`phase`: what the person saw when they pressed. A second press for the new model does not also stop the old one that comes back.
        While a model is being ended there is nothing to cancel: it has been told already."""
        with self._lock:
            if self._now.get("phase") != phase or phase in ("checks", "ends"):
                return
            self._given_up.set()
        self._stir()
        self._tell()

    def end_now(self) -> None:
        """The old model does not end by itself, and the person does not want to wait."""
        self._hard = True
        self._stir()

    def _stir(self) -> None:
        with self._lock:
            if self._wake >= 0:
                os.eventfd_write(self._wake, 1)

    def wait(self, seconds: Optional[float] = None) -> bool:
        """For the terminal, which has nothing else to do meanwhile. False: still at it."""
        if (works := self._works) is not None:
            works.join(seconds)
            return not works.is_alive()
        return True

    def _phase(self, phase: str, **more: Any) -> None:
        with self._lock:
            self._now = {"phase": phase, "model": self._now.get("model", ""), "old": self._now.get("old", ""), "since": time.time(), **more}
        self._tell()

    def _tell(self) -> None:
        with contextlib.suppress(Exception):  # who listens must not stop what is being done
            self.host.tell()

    # --- after the yes ---

    def _do(self, p: _Plan, beside: bool) -> None:
        said, ok, again = "", False, ""
        self._turn = -1
        try:
            said, ok, again = self._steps(p, beside)
        except _Cancelled:
            said = "Nothing was changed."
        except NotNow as exc:
            said = str(exc)
        except Exception as exc:  # it must not end in silence
            said = f"KVDeck could not finish this: {exc}"
        finally:
            if self._turn >= 0:
                with contextlib.suppress(OSError):
                    (folder() / "changing.json").unlink(missing_ok=True)
                os.close(self._turn)
            with self._lock:
                self._now = {"said": said, "ok": ok, "model": p.row.get("model_id", ""), "old": p.old, **({"again": p.row_id, "unload": not p.row, "why": again} if again else {})}
                self._works = None
                os.close(self._wake)
                self._wake = -1
            self._tell()

    def _take_turn(self, p: _Plan) -> None:
        """One change at a time on this computer. The system lets go of the lock if KVDeck ends."""
        folder().mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(folder() / "changing.lock", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            other = _changing()
            raise NotNow(f"Another KVDeck ({other.get('who', 'not known')}) is just loading {short(other.get('new') or 'a model')}. Nothing was changed.") from None
        self._turn = fd
        try:
            FrontStore._write(folder() / "changing.json", json.dumps({"who": self.host.who, "new": p.row.get("model_id", "")}).encode())
        except OSError as exc:  # then the note of the new server could not be written either
            raise NotNow(f"KVDeck cannot write into {folder()}: {exc.strerror}. Nothing was changed.") from None

    def _steps(self, p: _Plan, beside: bool) -> tuple[str, bool, str]:
        """What is said at the end, whether it is what the person wanted, and why the question has to come again."""
        new, old = short(p.row.get("model_id") or "The model") if p.row else "", short(p.old)
        if p.start:
            self._check(p)
        if p.way == "wait" and not beside:
            self._phase("waits_for_end")
            self._until_gone(p.old_pid)
            if not self.host.watched():  # nobody shall find a model loaded at night because a window was closed for another reason
                return f"{old} has ended. Nobody was here any more, so {new} was not loaded.", False, ""
            if starts.listened(p.row["backend_url"]):
                raise NotNow(f"{old} has ended, but something else listens at {p.row['backend_url']} now. It may have been started again by itself. Nothing was changed.")
        self._take_turn(p)  # not before the waiting: other KVDecks can go on meanwhile
        # Questions wait only while no model can answer them. One that stays loaded goes on until the other one is there.
        if not (nobody_answers := p.way in ("swap", "unload") or not p.old or p.way == "wait" and not beside):
            assert p.start is not None
            try:
                one, took = self._load(p.start, p.row["backend_url"], p.row["model_id"], p.row["adapter"], "loads")
            except _Cancelled:
                return f"Cancelled, {new} was not loaded. {old} answers as before.", False, ""
            except NotNow as exc:
                return f"{exc}\n{old} still runs." + (" If the card is full, end it where it was started and choose again." if p.way == "wait" else ""), False, ""
        self._phase("waits_for_work")
        if not self.host.hold(self._given_up):
            if not nobody_answers:
                self._end(one)
            raise _Cancelled
        self._held = True
        try:
            if not nobody_answers:
                return self._change(one, took)
            if p.way in ("swap", "unload") and p.ours:
                if why := self._new_users(p, self.host.others(p.old_address), self.host.busy(p.old_address)):
                    return "", False, why
                if self._given_up.is_set():
                    raise _Cancelled
                self._end(p.ours)
            if not p.row or p.start is None:
                return f"{old} is unloaded.", True, ""
            try:
                if self._given_up.is_set():
                    raise _Cancelled
                one, took = self._load(p.start, p.row["backend_url"], p.row["model_id"], p.row["adapter"], "loads")
            except _Cancelled:
                return self._back(p, f"Cancelled, {new} was not loaded.")
            except Exception as exc:  # whatever it is, the old one comes back
                return self._back(p, str(exc) if isinstance(exc, NotNow) else f"{new} was not loaded: {exc}")
            return self._change(one, took)
        finally:
            self._held = False
            self.host.let_go()

    def _change(self, one: Running, took: float) -> tuple[str, bool, str]:
        try:
            self.host.change(one.address, one.adapter, one.model)
        except Exception as exc:
            return f"{short(one.model)} is loaded, but KVDeck could not change to it: {exc} Choose it in the list.", False, ""
        return f"{short(one.model)} answers from now on. It was loaded in {_seconds(took)}.", True, ""

    def _check(self, p: _Plan) -> None:
        """All that can be known before anything is ended."""
        assert p.start is not None
        if gone := p.start.missing():
            raise NotNow(f"{short(p.row['model_id'] or 'This model')} cannot be loaded: {gone}. Nothing was changed.")
        if not_approved(p.start):
            raise NotNow(_approve_first(p.row["model_id"], p.start))

    def _back(self, p: _Plan, why: str) -> tuple[str, bool, str]:
        """The new one did not come. What KVDeck has ended for it comes back."""
        if p.way != "swap" or p.ours is None:
            return why + (f"\n{short(p.old)} is off. Choose it to load it." if p.way == "wait" and p.old else ""), False, ""
        self._given_up.clear()  # it was for the new one. A second time it is for this one
        one = p.ours
        if not self.known.starts.confirmed(one.start):  # its note is only a file. What nobody has confirmed is not started, here neither
            return f"{why}\n{short(one.model)} is off. Choose it to load it.", False, ""
        try:
            again, took = self._load(one.start, one.address, one.model, one.adapter, "back")
        except Exception as exc:
            too = str(exc) or f"Loading {short(one.model)} again was cancelled."
            return f"{why}\n{short(one.model)} did not come back either: {too}\nNo local model runs now. Your files and the conversation are kept; choose a model to load it.", False, ""
        said, changed, _ = self._change(again, took)
        return f"{why}\n{f'{short(one.model)} answers again.' if changed else said}", False, ""

    # --- ending ---

    def _sleep_until(self, handles: list[int], seconds: Optional[float] = None) -> set[int]:
        """Until one of these programs has ended, somebody has pressed something, or the time is over. The programs that have ended."""
        look = select.poll()
        for fd in (*handles, *([self._wake] if self._wake >= 0 else ())):
            look.register(fd, select.POLLIN)
        ready = {fd for fd, _ in look.poll(None if seconds is None else int(seconds * 1000))}
        if self._wake in ready:
            with contextlib.suppress(OSError):
                os.eventfd_read(self._wake)
        return ready - {self._wake}

    def _until_gone(self, which: tuple[int, int]) -> None:
        """Until a server that KVDeck did not start has ended by itself, with the programs that it has started: these can hold the card."""
        its = {pid: p.start for pid in starts.with_children({which[0]}) if (p := _stat(pid)) is not None} if (first := _stat(which[0])) and first.start == which[1] else {}
        for pid, began in its.items():
            with contextlib.suppress(ProcessLookupError):
                handle = os.pidfd_open(pid)
                try:
                    while (now := _stat(pid)) is not None and now.start == began and not now.over:
                        if self._given_up.is_set():
                            raise _Cancelled
                        self._sleep_until([handle])
                finally:
                    os.close(handle)

    def _end(self, one: Running) -> None:
        """Tells all programs of this server to end, and waits until all have. The handle is taken first and then looked at again, so that no other program that has got the number is told."""
        its, told = programs_of(one), {}  # what was told, and with which signal
        self._hard = False  # a press is for this one, not for another that is ended later
        self._phase("ends", ends=one.model)
        while its:
            handles: dict[int, int] = {}
            try:
                for pid, began in its.items():
                    with contextlib.suppress(OSError):
                        handle = handles[pid] = os.pidfd_open(pid)
                        sign = signal.SIGKILL if self._hard else signal.SIGTERM
                        if told.get((pid, began)) != sign and (now := _stat(pid)) is not None and now.start == began:
                            signal.pidfd_send_signal(handle, sign)
                            told[pid, began] = sign
                self._sleep_until(list(handles.values()), None if handles else 0.1)  # none: all are just gone, or too many files are open
            finally:
                for handle in handles.values():
                    os.close(handle)
            its = programs_of(one, its)
        with contextlib.suppress(OSError):
            _file(one.address, ".json").unlink(missing_ok=True)
        self.known.ended(one.address)

    # --- starting ---

    def _load(self, start: Start, address: str, model: str, adapter: str, phase: str) -> tuple[Running, float]:
        if starts.listened(address):
            raise NotNow(f"Something else listens at {address}, so {short(model)} cannot be loaded there.")
        began = time.monotonic()
        unit = f"kvdeck-model-{secrets.token_hex(6)}.scope" if _scopes() else ""
        one = Running(address, model, adapter, start, 0, 0, _boot(), unit)
        self._phase(phase, address=address)
        if unit:
            _write(one)  # before the start: if KVDeck is ended in between, the next one finds the server by the name of its group
        try:
            one, proc = self._begin(one)
            _write(one)
            one = self._until_it_answers(one, proc)
        except BaseException:
            self._end(one)
            raise
        took, its = time.monotonic() - began, programs_of(one)
        with contextlib.suppress(OSError):
            self.known.starts.note(start, seconds=round(took, 1), cards=starts.cards_of(set(its)), memory=_mib(its))
        self.known.ask(address)
        return one, took

    @staticmethod
    def _begin(one: Running) -> tuple[Running, subprocess.Popen[bytes]]:
        start, log = one.start, _file(one.address, ".log")
        folder().mkdir(parents=True, exist_ok=True, mode=0o700)
        with contextlib.suppress(FileNotFoundError):
            os.replace(log, log.with_suffix(".before.log"))
        what, told = os.pipe()  # not as a word: the words of a program can be read by all, and the system writes them into its journal
        words = [sys.executable, "-I", "-c", _BECOMES_THE_SERVER, str(what)]
        if one.unit:
            words = [_scopes(), "--user", "--scope", "--quiet", "--collect", "--description=A model server started by KVDeck", f"--unit={one.unit}", "--", *words]
        try:
            with os.fdopen(os.open(log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_APPEND, 0o600), "wb") as out:
                proc = subprocess.Popen(words, stdin=subprocess.DEVNULL, stdout=out, stderr=out, env=start.surroundings(), cwd="/", start_new_session=True, pass_fds=(what,))
        except BaseException:
            os.close(told)
            raise
        finally:
            os.close(what)
        threading.Thread(target=proc.wait, name="model-server-ended", daemon=True).start()  # so that nothing is left of it when it ends
        with contextlib.suppress(BrokenPipeError), os.fdopen(told, "wb") as f:  # it has ended already: then its log says why
            f.write(json.dumps([start.program, start.place, start.words]).encode())
        stat = _stat(proc.pid)
        return one._replace(pid=proc.pid, began=stat.start if stat else 0), proc

    def _until_it_answers(self, one: Running, proc: subprocess.Popen[bytes]) -> Running:
        from kvlink.os_core.backend_discovery import _http_get_probe, fitting, model_at_home

        name = short(one.model or "The model")
        quiet: set[str] = set()  # other ports of this server, which say nothing about models
        with contextlib.suppress(ProcessLookupError):
            handle = os.pidfd_open(one.pid)
            try:
                while one.lives:
                    if self._given_up.is_set():
                        raise _Cancelled
                    if starts.listened(one.address):
                        if host_memory.pid_at_port(starts._port(one.address)) not in programs_of(one):
                            if starts.listened(one.address):  # not only just ended
                                raise NotNow(f"{name} was not loaded: another program listens at {one.address} now.")
                            continue
                        if _http_get_probe(one.address, "/v1/models", timeout_s=2.5)[0] in (401, 403):
                            raise NotNow(f"{name} was not loaded: its server wants a key, and KVDeck has none for a server that it loads. Take the key out of the command.")
                        there = model_at_home(one.address, timeout_s=2.5)
                        loading = _http_get_probe(one.address, "/health", timeout_s=2.5)[0] == 503
                        if there.names and not loading:
                            if one.model and not fitting(there.names, one.model):
                                raise NotNow(f"{name} was not loaded: this command loads {', '.join(there.names)}.")
                            one = one._replace(model=(fitting(there.names, one.model) if one.model else there.names)[0], adapter=there.stores or one.adapter)
                            _write(one)
                            return one
                    else:
                        for other in starts.listens_at(set(programs_of(one))):
                            if other not in quiet and starts._port(other) != starts._port(one.address):  # it may have begun just now
                                if model_at_home(other, timeout_s=1.0).names:
                                    raise NotNow(f"{name} was not loaded: its server answers at {other}, and the list says {one.address}. Write the same port in both.")
                                if _http_get_probe(other, "/v1/models", timeout_s=1.0)[0] != 503:
                                    quiet.add(other)
                    self._sleep_until([handle], 0.25)  # asked again and again: no system tells when another program begins to answer
            finally:
                os.close(handle)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(5)
        if proc.returncode == -signal.SIGINT:  # Ctrl+C in the chat's window, in the moment before the server had a session of its own: the chat says so itself
            self._given_up.wait(1.0)
        if self._given_up.is_set():
            raise _Cancelled
        lines = _log_lines(one.address, 4)
        lines = [line for line in lines if not _STEP.match(line)] or lines
        if any(starts.APPROVES in line or "publisher" in line and "review" in line for line in lines):
            raise NotNow(_approve_first(one.model, one.start))
        if proc.returncode == 0:
            raise NotNow(f"{name} was not loaded: the command ended at once. It must stay in the foreground as long as the server runs.")
        raise NotNow(f"{name} was not loaded." + ("\nThe server said: " + "\n".join(lines) if lines else ""))


_has_scopes: Optional[str] = None


def _scopes() -> str:
    """The program for it, if the system can keep a server's programs together in a group of their own; else empty. Then all of them are found again, and if the memory runs out not KVDeck's own group is ended."""
    global _has_scopes
    if _has_scopes is None:
        _has_scopes = ""
        if program := shutil.which("systemd-run"):  # by KVDeck's own PATH, not by one in a command
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                if not subprocess.run([program, "--user", "--scope", "--quiet", "--collect", "--", "true"], stdin=subprocess.DEVNULL, capture_output=True, timeout=10, start_new_session=True).returncode:
                    _has_scopes = program
    return _has_scopes


def in_a_terminal(pid: int) -> bool:
    """Whether Ctrl+C in a window plainly ends it: started by a shell that has a terminal."""
    with contextlib.suppress(OSError, ValueError, IndexError):
        tty = int(Path(f"/proc/{pid}/stat").read_bytes().rpartition(b")")[2].split()[4])
        above = _stat(pid)
        shell = _stat(above.above) if above else None
        return bool(tty and above and shell and shell.session == above.above and re.fullmatch(r"-?(?:ba|z|da|k|c|tc|fi)?sh", os.path.basename(starts._read(above.above, "cmdline")[0])))
    return False


def _changing() -> dict[str, Any]:
    with contextlib.suppress(OSError, ValueError):
        said = json.loads((folder() / "changing.json").read_text(encoding="utf-8"))
        return said if isinstance(said, dict) else {}
    return {}


def left_half() -> str:
    """One sentence if a KVDeck was ended in the middle of a change. Said once; the list says what runs."""
    if not _changing() or fcntl is None:
        return ""
    with contextlib.suppress(OSError):
        fd = os.open(folder() / "changing.lock", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)  # not while one is at it
            (folder() / "changing.json").unlink(missing_ok=True)
        finally:
            os.close(fd)
        return "KVDeck was ended while it changed the local model. The menu with the models shows what runs now."
    return ""

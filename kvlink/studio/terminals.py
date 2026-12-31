"""Terminals of the code view: real shells in the project's folder, each on a pty. The person types in the page, an agent through `agent_shell`.

A shell belongs to KVDeck, not to the page: a reload finds it again with its last output. When KVDeck ends, however it was started, the pty
closes and the shell and its programs end, as when the window of a terminal is closed. Nothing of the output is written to the disk, and none
of it goes through `kernel.emit`: those events are kept and are given out without a key.
"""
from __future__ import annotations

import base64
import contextlib
import json
import os
import re
import select
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import weakref
from typing import Any, Iterator, Mapping, Optional

from kvlink import project_python
from kvlink.studio import ordinary_harm
from kvlink.studio.ordinary_harm import Program
from kvlink.whose_code import as_given

# Not `pty.fork`: its second shell inherits the open end of the first one, and after `nohup` a shell would not hear that KVDeck is gone.
_BECOMES_THE_SHELL = (
    "import os,sys,signal,fcntl,termios;[signal.signal(s,signal.SIG_DFL) for s in (signal.SIGHUP,signal.SIGINT,signal.SIGQUIT,signal.SIGTERM,signal.SIGPIPE)];"
    "fcntl.ioctl(0,termios.TIOCSCTTY,0);os.execvp(sys.argv[1],sys.argv[1:])"
)
NOT_HERE = "There is no terminal in KVDeck on Windows yet. Everything else works, and in WSL the terminal does too."
PIECE = 1 << 16  # one read from a pty, and what goes to the page at a time
AT_ONCE = 1 << 20  # so much goes out in one answer, then the page asks again when it has shown it. A browser takes in what comes without end, and its memory fills (`yes`)

_AN_ANSWER = re.compile(r"(?:\x1b\[[?>=]?[\d;]*[cnRuyIO]|\x1b[\]P][^\x07\x1b]*(?:\x07|\x1b\\))+")
_HAS_A_PROMPT = re.compile(r"(?:\S*/)?-?(?:(?:(?:ba|z|da|k|tc|c|fi)?sh|ssh|mosh|psql|mysql|sqlite3)(?:\s|$)|i?python[\d.]*$)")  # shells inside the shell, and others that take lines
_PLAIN = re.compile(r"[^\x00-\x09\x0b-\x1f\x7f]*")


class NoTerminal(ValueError):
    """Said to whoever asked."""


def possible() -> bool:
    try:
        import fcntl  # noqa: F401  (not on Windows)
        import termios  # noqa: F401
    except ImportError:
        return False
    return True


_TO_ITS_GROUP = 4  # PIDFD_SIGNAL_PROCESS_GROUP


def moment() -> int:
    """Now, as `Program.start`."""
    return int(time.clock_gettime(time.CLOCK_BOOTTIME) * os.sysconf("SC_CLK_TCK")) if hasattr(time, "CLOCK_BOOTTIME") else 0


def programs() -> dict[int, Program]:
    """All that run on this computer. Empty where there is no /proc."""
    pids = (int(p) for p in (os.listdir("/proc") if os.path.isdir("/proc/self") else ()) if p.isdigit())
    return {pid: p for pid in pids if (p := ordinary_harm._stat(pid)) is not None and not p.over}


class Session:
    """The programs that a shell has started, that of a terminal or that of one command: all that has not left its session (`setsid`), also what does
    not end with it (`nohup`). The number of a session can be given out again when all of them have ended. So after the end of the shell they count
    only if the system says that it is the same one, or if one of them is older than that end or known from before."""

    session = 0  # the number of its shell
    over: Optional[int] = None  # the `moment` at which the shell had ended

    def __init__(self) -> None:
        self._known: dict[int, Program] = {}

    def behind(self, there: Optional[Mapping[int, Program]] = None) -> dict[int, int]:
        """What runs besides the shell itself, each with the one that started it. `there`: `programs()`, if somebody has just looked."""
        its = {pid: p for pid, p in (programs() if there is None else there).items() if p.session == self.session and pid != self.session}
        if self.over is not None and not self._is_the_same() and not any(p.start <= self.over or pid in self._known and self._known[pid].start == p.start for pid, p in its.items()):
            its = {}  # none, or the number belongs to another program now
        self._known = its
        return {pid: p.above for pid, p in its.items()}

    def _is_the_same(self) -> bool:
        return False

    def left(self) -> str:
        """The names of what runs besides the shell. Empty: nothing."""
        its = self.behind()
        return ", ".join(self._name_of(pid) for pid, above in its.items() if above not in its)

    def end_the_rest(self) -> None:
        """What did not end with the shell. A server has three seconds to close its files, as long as a person waits for a button."""
        for sign, patience in ((signal.SIGTERM, 3.0), (signal.SIGKILL, 1.0)):
            end = time.monotonic() + patience
            told: set[int] = set()
            while (its := self.behind()) and time.monotonic() < end:
                for pid in its.keys() - told:
                    self._tell(pid, sign)
                told |= its.keys()
                time.sleep(0.05)  # no system tells when the last one of a session is gone

    def _tell(self, pid: int, sign: signal.Signals) -> None:
        """To this program and to no other that has got its number since the look: the handle is taken first, then looked at again."""
        known, handle = self._known.get(pid), None
        with contextlib.suppress(OSError):
            with contextlib.suppress(AttributeError, OSError):  # an old system has no handles
                handle = os.pidfd_open(pid)
            try:
                now = ordinary_harm._stat(pid)
                if known is None or now is None or (now.start, now.session) != (known.start, known.session):
                    return
                signal.pidfd_send_signal(handle, sign) if handle is not None else os.kill(pid, sign)
            finally:
                if handle is not None:
                    os.close(handle)

    @staticmethod
    def _name_of(front: int) -> str:
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            if os.path.isdir("/proc/self"):
                with open(f"/proc/{front}/cmdline", "rb") as f:
                    words = f.read().split(b"\0")
                return " ".join([os.path.basename(words[0].decode(errors="replace")), *(as_given(w.decode(errors="replace")) for w in words[1:3])]).strip() or "a program"
            return as_given(subprocess.run(["ps", "-ww", "-o", "command=", "-p", str(front)], capture_output=True, text=True, timeout=5).stdout).strip()[:60] or "a program"
        return "a program"


class CommandOver(Session):
    """The shell of one command of an agent, for what goes on when it has ended. Without /proc nobody can know that."""

    GRACE = 1.0  # seconds. What ends by itself in that time is not worth a word

    def __init__(self, session: int, by: str = "", run: Any = None) -> None:
        """Made while the shell runs, or nobody has asked yet how it ended: its number is its own until then."""
        super().__init__()
        self.session, self.by, self.run = session, by or "KVDeck", run
        self.id, self.name = f"command_{session}_{time.time_ns()}", f"A command of {time.strftime('%H:%M')}"
        self.ripe = 0.0
        self._handle = -1
        with contextlib.suppress(AttributeError, OSError):
            self._handle = os.pidfd_open(session)
            weakref.finalize(self, os.close, self._handle)

    def shell_ended(self) -> None:
        """To be said at once when the shell has ended."""
        if self.over is None:
            self.over, self.ripe = moment(), time.monotonic() + self.GRACE

    def _is_the_same(self) -> bool:
        """The handle stands for this shell for ever, and Linux 6.9 and later can ask by it whether anything of its group still runs. While it does, the number is not given out again."""
        with contextlib.suppress(AttributeError, OSError):
            signal.pidfd_send_signal(self._handle, 0, None, _TO_ITS_GROUP)
            return True
        return False

    goes_on = runs = Session.left

    def left_at_once(self) -> bool:
        """Right after the end of the shell: whether something of its session runs on. All that it started has a higher number than the shell, unless the
        system has begun again from below, so only those are looked at. `behind` looks at every program of the computer."""
        try:
            with open("/proc/loadavg") as f:
                last = int(f.read().split()[-1])
            newer = (pid for n in os.listdir("/proc") if n.isdigit() and (self.session < (pid := int(n)) <= last or last < self.session and (pid <= last or pid > self.session)))
            self._known = {pid: p for pid in newer if (p := ordinary_harm._stat(pid)) is not None and p.session == self.session and not p.over}
        except (OSError, ValueError, IndexError):
            return False
        return bool(self._known)

    def close(self) -> None:
        """Its shell has ended already."""

    @staticmethod
    def that_go_on(them: list[CommandOver]) -> list[CommandOver]:
        there = programs() if them else {}
        return [c for c in them if c.behind(there)]

    @staticmethod
    def one_line(them: list[CommandOver]) -> str:
        """For `kvdeck chat`, which has no buttons: what still runs of these commands, and how to end it. Waits until that can be said."""
        if not (them := CommandOver.that_go_on(them)):
            return ""
        time.sleep(max(0.0, max(c.ripe for c in them) - time.monotonic()))
        names = [n for c in them if (n := c.left())]
        groups = sorted({p.group for c in them for p in c._known.values()})
        return f"Started by a command and still running: {', '.join(names)}. To end it: kill -- {' '.join(f'-{g}' for g in groups)}" if names and groups else ""


class Terminal(Session):
    def __init__(self, number: int, name: str, by: str, folder: str, env: Mapping[str, str], cols: int, rows: int, keep: int, heard: Any) -> None:
        super().__init__()
        self.id, self.name, self.by, self.folder = f"term_{number}_{time.time_ns()}", name, by, folder
        self.typed_by, self.typed_at = "", 0.0  # the agent that typed here last
        self.allowed: set[str] = set()  # agents that may use this terminal of the person
        self.read_at: dict[str, int] = {}  # how far each agent has read
        self.seen_to: dict[str, int] = {}  # the same, with a last line that had not ended yet
        self.sets: dict[str, str] = {}  # variables that agents have set here
        self.half = ""  # a line of an agent that is not finished
        self.moves = False  # the line of an agent that runs now goes to another folder at its end
        self.person_line = ""  # what the person has typed of a line that is not sent
        self.person_was_here = False  # the person has sent a line to the shell
        self.sent_to: set[int] = set()  # what was in front when the person sent something, since the last line of an agent
        self.owner = ""  # the id of the agent `by`: another one can come later with the same name
        self.run = ""  # the run of KVDeck's own agent that opened it
        self.keep, self._heard = keep, heard
        self.start, self.out = 0, bytearray()  # the last output, and how much came before it
        self.ended: Optional[int] = None
        self.closed = False  # it is on its way out, and still in the list until its thread has seen that
        self._lock = threading.Lock()
        self._front = (0, "")
        self.cols, self.rows = cols, rows
        self.fd, shell_end = os.openpty()
        self._stop, self._stopped = socket.socketpair()
        try:
            self.size(cols, rows)
            os.set_blocking(self.fd, False)
            shell = env.get("SHELL") or "/bin/bash"
            self.shell = shell if os.access(shell, os.X_OK) else "/bin/sh"
            self.proc = subprocess.Popen([sys.executable, "-I", "-c", _BECOMES_THE_SHELL, self.shell, "-i"], stdin=shell_end, stdout=shell_end, stderr=shell_end,
                                         cwd=folder, env=dict(env), start_new_session=True)
        except BaseException:
            os.close(self.fd)
            raise
        finally:
            os.close(shell_end)
        self.session = self.proc.pid
        threading.Thread(target=self._read, daemon=True, name=self.id).start()
        threading.Thread(target=self._wait, daemon=True, name=f"{self.id} end").start()

    def _wait(self) -> None:
        code = self.proc.wait()
        self.over = moment()
        self.ended = code
        self.close()

    def _read(self) -> None:
        try:
            while True:
                ready = select.select([self.fd, self._stopped], [], [])[0]
                try:
                    data = os.read(self.fd, PIECE) if self.fd in ready else b""
                except BlockingIOError:
                    data = b""
                    if self._stopped not in ready:
                        continue
                if not data:  # closed, and what the shell had said is read
                    break
                with self._lock:
                    self.out += data
                    if (over := len(self.out) - self.keep) > self.keep // 4:  # not at every read
                        del self.out[:over]
                        self.start += over
                self._heard()
        except OSError:  # nobody holds the other end any more
            pass
        with self._lock:
            os.close(self.fd)
            self.fd = -1
        self._heard(self)

    def since(self, at: int) -> tuple[int, bytes]:
        """What came after this place, at most one piece. If the text there is gone it goes on with the newest: who reads more slowly than a
        program prints would else stay behind for ever. 0 is a page that is new here, and gets all that is kept."""
        with self._lock:
            end = self.start + len(self.out)
            at = min(at, end) if at >= self.start else max(self.start, end - PIECE) if at > 0 else self.start
            return at, bytes(self.out[at - self.start:at - self.start + PIECE])

    def write(self, data: bytes, if_free: bool = False) -> None:
        """`if_free`: only if the person has not begun a line, looked at in the moment of writing."""
        while data:
            if self.fd < 0:
                raise NoTerminal("This terminal has ended")
            ready = select.select([self._stopped], [self.fd], [])  # a program that does not read holds up only who types here
            if self._stopped in ready[0]:
                raise NoTerminal("This terminal has ended")
            with contextlib.suppress(BlockingIOError), self._lock:  # closed meanwhile, its number may belong to another file already
                if if_free and self.person_line:
                    raise NoTerminal(f"The person is typing in {self.name}.")
                data = data[os.write(self.fd, data):] if self.fd >= 0 else data
                if_free = False

    def size(self, cols: int, rows: int) -> None:
        import fcntl
        import termios

        self.cols, self.rows = cols, rows = max(2, min(cols, 2000)), max(1, min(rows, 1000))  # what a pty takes
        if self.fd >= 0:
            fcntl.ioctl(self.fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))

    def in_front(self) -> int:
        """The group of the program that has the keyboard now: the shell itself, or what runs in it."""
        with contextlib.suppress(OSError):
            return os.tcgetpgrp(self.fd) or self.proc.pid  # 0: the shell has only just been started and has not taken the terminal yet
        return self.proc.pid

    def takes_lines(self) -> bool:
        """Do letters wait for Enter? What is typed while such a program runs (`sleep`, `make`) can come to the shell after it. Not so in `vim` or `less`."""
        import termios

        with contextlib.suppress(OSError, ValueError, termios.error):
            return bool(termios.tcgetattr(self.fd)[3] & termios.ICANON)
        return False

    def runs(self) -> str:
        """The name of the program that runs in the shell. Empty: it waits for a line."""
        front = self.in_front()
        if front == self.proc.pid or self.fd < 0:
            return ""
        if front != self._front[0] or self._front[1] in (f"{os.path.basename(self.shell)} -i", "a program"):  # a program that just begins is still a second one of the shell, or has no name yet
            self._front = front, self._name_of(front)
        return self._front[1]

    def goes_on(self) -> str:
        """What runs here, also behind the prompt (`npm run dev &`). Empty: nothing. Where there is no /proc only what is in front is seen."""
        return self.runs() or self.left()

    def close(self) -> None:
        self.closed = True
        with contextlib.suppress(OSError):
            self._stop.close()

    def told(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "by": self.by, "runs": self.runs(), "typed_by": self.typed_by, "typed_at": self.typed_at, "cols": self.cols, "rows": self.rows}


class Terminals:
    def __init__(self, kernel: Any) -> None:
        self.kernel = kernel
        self._all: dict[str, Terminal] = {}
        self._left: dict[str, Terminal | CommandOver] = {}  # shells and commands of agents that have ended while a program of theirs goes on
        self._just_over: list[CommandOver] = []  # nobody has looked yet whether something of them goes on
        self._closing = threading.Event()
        self._made = 0
        self._lock = threading.RLock()
        self._ears: set[socket.socket] = set()  # one for each page that listens
        self._outputs: list[dict[str, Any]] = []  # commands that agents ran, and what these got to read of them
        self._noted = int(time.time() * 1000)  # a page that was open before this start has the numbers of the last one
        self.from_elsewhere = False  # the start option

    def open(self, *, cols: int = 80, rows: int = 24, by: str = "", owner: str = "", name: str = "", env: Optional[Mapping[str, str]] = None) -> Terminal:
        """`by`: the agent whose terminal it is. Without one it is the person's, with the person's own surroundings."""
        if not possible():
            raise NoTerminal(NOT_HERE)
        if env is None:
            env = {k: v for k, v in project_python.surroundings(self.kernel.workspace_root).items() if not k.startswith(("KVDECK_", "KVLINK_"))}  # an agent that the person starts here acts as the person
        env = {**env, "TERM": "xterm-256color", "COLORTERM": "truecolor"}
        with self._lock:
            self._made += 1
            try:
                t = Terminal(self._made, name or f"Terminal {self._made}", by, str(self.kernel.workspace_root), env, cols, rows, self.kernel.config_store.get("terminal_keep_mb") * 2**20, self._heard)
            except OSError as e:
                raise NoTerminal(f"No shell could be started ({e.strerror})") from e
            t.owner = owner or by
            self._all[t.id] = t
        self.kernel.guardrails.record_audit("terminal_open", by or "human", t.name, "allow", f"{t.shell} in the project's folder")
        self._heard()
        return t

    def typed(self, number: str, text: str) -> None:
        """By the person."""
        t, data = self.get(number), text.encode("utf-8", "surrogatepass")
        if _AN_ANSWER.fullmatch(text):
            return t.write(data)  # xterm.js itself, asked by a program
        front = t.runs()
        program = bool(front) and not _HAS_A_PROMPT.match(front)
        for_a_line = not program or t.takes_lines()
        if "\r" in text or "\n" in text:
            t.person_was_here |= not program
            t.sent_to.add(t.in_front())
        with t._lock:
            line, t.person_line = t.person_line, t.person_line + text  # until all of it has arrived no agent types in between
        t.write(data)
        if "\x03" in text:
            t.half = ""
        for sign in text:  # until it is sent, thrown away or taken back
            if sign in "\r\n" and not program and _PLAIN.fullmatch(line) and ordinary_harm.waits(line, os.path.basename(t.shell) not in ("zsh", "fish")):
                line += "\n"  # the shell asks for the rest: `git commit -m "one`, `for f in *; do`
            elif sign in "\x7f\b":
                line = line[:-1] if _PLAIN.fullmatch(line) else line  # after arrow up or Tab more stands there than was typed
            else:
                line = "" if sign in "\r\n\x03\x15" or program and sign in "\x04\x1a\x1c" else line + sign if line or sign != "\x04" else ""
        t.person_line = line if for_a_line else ""  # else letters for a program

    def changed(self) -> None:
        self._heard()

    def end_idle(self, *, run: str = "", owner: str = "") -> None:
        """The agent's own shells go with its run, or with the agent, unless something was left running in one on purpose or the person is typing there."""
        for t in self.all():
            if (run and t.run == run or owner and t.owner == owner) and not t.person_line and not t.goes_on():
                t.close()

    def no_more(self, who: str) -> None:
        """This agent has the person's yes for terminals of others no longer."""
        for t in self.all():
            t.allowed.discard(who)

    def notices(self) -> list[dict[str, Any]]:
        """What agents left running, so that nothing goes on unseen."""
        runs_now, out = self.kernel.agent_runs, []
        for t in {**self._left, **self._all}.values():
            if not runs_now.is_over(t.run) if isinstance(t, CommandOver) else runs_now.works():
                continue
            if t.by and (runs := t.goes_on()):
                out.append({"text": f"{t.name} still runs \u201c{runs}\u201d, started by {t.by}.", "button": "End it", "call": "/api/studio/terminals/close", "body": {"id": t.id}, "quiet": True})
            else:
                self._left.pop(t.id, None)
        return out

    def get(self, number: str) -> Terminal:
        t = self._all.get(number)
        if t is None:
            raise NoTerminal("This terminal has ended")
        return t

    def all(self) -> list[Terminal]:
        return list(self._all.values())

    def close(self, number: str, by: str = "human") -> None:
        t = self._left.get(number) or self.get(number)
        self.kernel.guardrails.record_audit("terminal_close", by, t.name, "allow", t.runs().split(" ")[0])  # not its words: `mysql -psecret`
        t.close()
        if t.by:  # in the person's own terminal `nohup` means what it means in every window
            t.end_the_rest()  # `notices` forgets it when nothing goes on

    def command_over(self, command: CommandOver) -> None:
        """Costs the command nothing: somebody else looks what it has left running."""
        command.shell_ended()
        with self._lock:
            self._just_over.append(command)
            if len(self._just_over) == 1:
                threading.Thread(target=self._look_behind, daemon=True, name="what commands left").start()

    def _look_behind(self) -> None:
        """One look for all commands of the last second: with many programs on the computer it takes 40 ms of the processor."""
        while not self._closing.wait(max(0.0, self._just_over[-1].ripe - time.monotonic())):  # nothing tells what will still run in a second
            now = time.monotonic()
            ripe = [c for c in list(self._just_over) if c.ripe <= now]
            left = CommandOver.that_go_on(ripe)
            with self._lock:
                self._left.update({c.id: c for c in left})
                self._just_over = [c for c in self._just_over if c not in ripe]
                more = bool(self._just_over)
            if left:
                self.kernel.emit("state_sync", {"reason": "left_running"})
            if not more:
                return

    def close_all(self) -> None:
        self._closing.set()
        for t in self.all():
            t.close()

    def note(self, command: str, who: str, exit_code: int, text: str, exit_of: str = "", failed: Optional[bool] = None) -> None:
        """A command of an agent has ended. `text`: what the agent got, so without what is hidden from it. `exit_of`: whose code it is."""
        with self._lock:
            self._noted += 1
            self._outputs.append({"n": self._noted, "command": command, "who": who, "exit": exit_code, "exit_of": exit_of, "failed": exit_code != 0 if failed is None else failed, "text": text, "ts": time.time()})
            room = self.kernel.config_store.get("terminal_keep_mb") * 2**20
            while len(self._outputs) > 1 and sum(len(o["text"]) for o in self._outputs) > room:
                del self._outputs[0]
        self._heard()

    def _heard(self, gone: Optional[Terminal] = None) -> None:
        with self._lock:
            if gone is not None:
                if gone.by and gone.goes_on():
                    self._left[gone.id] = gone
                self._all.pop(gone.id, None)
            for ear in self._ears:
                with contextlib.suppress(BlockingIOError, OSError):  # it has not looked yet at the last knock
                    ear.send(b"x")

    @contextlib.contextmanager
    def ear(self) -> Iterator[socket.socket]:
        """It can be read when a terminal has printed something, or when one has come or gone."""
        here, ear = socket.socketpair()
        here.setblocking(False)
        ear.setblocking(False)
        with self._lock:
            self._ears.add(ear)
        try:
            yield here
        finally:
            with self._lock:
                self._ears.discard(ear)
            here.close()
            ear.close()

    def stream(self, at: Mapping[str, int], waits_at: socket.socket) -> Iterator[bytes]:
        """For one page: which terminals there are, and what comes out of each after the place that it has (`at`), a line of JSON for each.
        It ends when the page is gone (`waits_at`), or with `more` after `AT_ONCE`."""
        here, ear = socket.socketpair()
        ear.setblocking(False)
        at, told, stirred, sent = dict(at), "", False, 0
        with self._lock:
            self._ears.add(ear)
        been = {t.id: t.start + len(t.out) for t in self.all() if not at.get(t.id)}  # said before this page came: what a program asked there is answered
        try:
            while True:
                terms = self.all()
                now = json.dumps({"terminals": [t.told() for t in terms]})
                if now != told:
                    told, stirred = now, True  # just between two programs the shell itself has a second name for a moment
                    yield now.encode() + b"\n"
                more = False
                for o in [o for o in self._outputs if o["n"] > at.get("output", 0)]:
                    at["output"] = o["n"]
                    yield json.dumps({"output": o}).encode() + b"\n"
                for t in terms:
                    was = at.get(t.id, 0)
                    place, data = t.since(was)
                    if data:
                        at[t.id] = place + len(data)
                        more = True
                        sent += len(data)
                        yield json.dumps({"id": t.id, "at": place, "to": at[t.id], "anew": place != was, "old": place < been.get(t.id, 0), "data": base64.b64encode(data).decode()}).encode() + b"\n"
                if sent >= AT_ONCE:
                    yield b'{"more": true}\n'
                    return
                if more:
                    stirred = True
                    continue
                # Nothing tells when a program starts or ends in a shell. It does so just after something was printed, so one more look then, until two are the same.
                ready = select.select([here, waits_at], [], [], 0.3 if stirred else None)[0]
                stirred = False
                if here in ready:
                    here.recv(4096)
                elif waits_at not in ready:
                    continue
                elif not waits_at.recv(1, socket.MSG_PEEK):
                    return
        except OSError:
            return
        finally:
            with self._lock:
                self._ears.discard(ear)
            here.close()
            ear.close()


def somebody_else(connection: socket.socket) -> bool:
    """Does the program at the other end belong to another user of this computer? The system knows it on Linux. Root is nobody else: it may do
    all anyway, and hands on what comes by Tailscale. Where nobody can tell: no."""
    with contextlib.suppress(OSError, ValueError, IndexError):
        ends = [(ip.partition("%")[0], port) for ip, port, *_ in (connection.getpeername(), connection.getsockname())]
        for table, as_number in (("/proc/net/tcp", _as_ipv4), ("/proc/net/tcp6", _as_ipv6)):  # a program can also come to 127.0.0.1 from an IPv6 socket
            with contextlib.suppress(OSError), open(table) as f:
                these = [f"{as_number(ip)}:{port:04X}" for ip, port in ends]
                for words in map(str.split, f):
                    if words[1:3] == these:
                        return int(words[7]) not in (0, os.getuid())
    return False


def _as_ipv4(ip: str) -> str:
    """An address as the system lists it: numbers of four bytes, each in the order of this computer."""
    return f"{struct.unpack('=I', socket.inet_aton(ip.removeprefix('::ffff:')))[0]:08X}"


def _as_ipv6(ip: str) -> str:
    return "".join(f"{n:08X}" for n in struct.unpack("=4I", socket.inet_pton(socket.AF_INET6, ip if ":" in ip else f"::ffff:{ip}")))


HANDED_ON = ("x-forwarded-for", "x-forwarded-host", "x-forwarded-proto", "forwarded", "x-real-ip", "via", "cf-connecting-ip", "tailscale-user-login")


def local(headers: Mapping[str, str], address: str) -> bool:
    """Is it this computer? The connection, the name and the Origin have to say so, and nobody may have handed the request on: a proxy that
    writes the name anew looks like this computer otherwise. An ssh tunnel to the same port counts as this computer: nothing in the request
    tells it apart, and who can log in here can start programs here without KVDeck."""
    from urllib.parse import urlsplit

    head = {k.lower(): v for k, v in headers.items()}
    ours = ("127.0.0.1", "::1", "localhost")
    host, origin = head.get("host", "").lower(), head.get("origin", "").lower()
    if address.removeprefix("::ffff:") not in ours or any(h in head for h in HANDED_ON):
        return False
    with contextlib.suppress(ValueError):
        return urlsplit(f"//{host}").hostname in ours and urlsplit(origin).netloc == host
    return False

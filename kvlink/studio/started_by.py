"""Which program has started `kvdeck mcp`, and whether that program was itself started by an agent.

An agent says its name itself, so a name proves nothing. The system's list of running programs is a better witness. It is no proof
either: a session that was cut loose from the agent that started it can look like one of the person's.
"""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Callable, NamedTuple, Optional, Sequence

AGENTS = {"claude", "codex", "agy", "pi", "gemini", "opencode", "cursor-agent", "aider", "goose", "qwen", "crush", "amp", "droid", "copilot"}
# They only pass a start on.
BETWEEN = {"sh", "bash", "zsh", "fish", "dash", "ksh", "env", "timeout", "nohup", "setsid", "npm", "npm-cli", "npx", "npx-cli", "uv", "uvx"}
MARKS = ("CLAUDE_PID", "KVDECK_SHELL_OF")  # in the shell of an agent: the number of the program that this shell belongs to
SESSION = "CLAUDE_CODE_SESSION_ID"  # Claude Code gives it to all that it starts, also to commands in its shell
_RUNS_SCRIPTS = re.compile(r"(node(js)?|bun|deno|python[\d.]*)(\.exe)?")
_VERSION = re.compile(r"v?\d+(\.\d+)+(_\d+)?(-(alpha|beta|rc|nightly|canary)[\w.]*)?|(?<=/)\d+(?=/)")


class Program(NamedTuple):
    pid: int
    name: str
    file: str  # the same after an update: without version numbers
    script: bool = False  # run by node, python and the like
    part: bool = False  # a process that a large program (an editor, a desktop app) starts of itself for its own work


class Starter(NamedTuple):
    program: str = ""  # `Program.file`; empty: not known
    by_agent: bool = False


def program(pid: int, exe: str, argv: Sequence[str], folder: str = "") -> Program:
    exe = exe.removesuffix(" (deleted)")  # updated while it runs
    first = argv[0] if argv else exe
    name, script, part = os.path.basename(first).lstrip("-"), "", any(" --type=" in f" {a}" for a in argv)
    if _RUNS_SCRIPTS.fullmatch(os.path.basename(exe)):
        if _RUNS_SCRIPTS.fullmatch(name):
            if any(a in ("-c", "-e", "--eval", "-p") for a in argv[1:2]) or not (script := next((a for a in argv[1:] if not a.startswith("-")), "")):
                return Program(pid, name, "")  # code without a file: nothing to know it by again
            name = Path(script).stem
            if folder and os.path.exists(os.path.join(folder, script)):
                script = os.path.normpath(os.path.join(folder, script))
        script = script or name  # some give themselves a title in place of their command line
    return Program(pid, name, _VERSION.sub("*", exe + (f" {script}" if script else "")), bool(script), part)


def _from_proc(pid: int) -> tuple[int, Program]:
    here = Path("/proc") / str(pid)
    above = int((here / "stat").read_text(errors="replace").rsplit(")", 1)[1].split()[1])
    argv = [a for a in (here / "cmdline").read_text(errors="replace").split("\0") if a]
    try:
        exe = os.readlink(here / "exe")
    except OSError:  # another user's
        exe = argv[0] if argv else ""
    try:
        folder = os.readlink(here / "cwd")
    except OSError:
        folder = ""
    return above, program(pid, exe, argv, folder)


def _from_ps() -> Callable[[int], tuple[int, Program]]:
    """Where there is no /proc, as on macOS. One look at all of them."""
    def rows(what: str) -> list[list[str]]:
        out = subprocess.run(["ps", "-axww", "-o", what], capture_output=True, text=True, timeout=5, check=True).stdout
        return [r for r in (line.split(None, 2) for line in out.splitlines()) if len(r) == 3 and r[0].isdigit()]

    argv = {int(p): a.split() for p, _, a in rows("pid=,ppid=,args=")}
    files = {int(p): (int(above), exe) for p, above, exe in rows("pid=,ppid=,comm=")}
    return lambda pid: (files[pid][0], program(pid, files[pid][1], argv.get(pid, [])))


def above_us() -> list[Program]:
    """The program that has started this one, the one that started that, and so on."""
    out: list[Program] = []
    try:
        look, pid = _from_proc if Path("/proc/self/stat").exists() else _from_ps(), os.getppid()
        while pid > 1 and len(out) < 64:
            pid, one = look(pid)
            out.append(one)
    except (OSError, ValueError, IndexError, KeyError, subprocess.SubprocessError):
        pass  # what was seen until here
    return out


def _marks(pid: int) -> list[int]:
    """The marks that a program was started with. Only these names are looked at. Without /proc: those that have come down to us."""
    try:
        rows = (Path("/proc") / str(pid) / "environ").read_text(errors="replace").split("\0")
    except OSError:
        rows = [f"{k}={os.environ.get(k, '')}" for k in MARKS]
    return [int(v) for k, _, v in (r.partition("=") for r in rows) if k in MARKS and v.isdigit()]


def _runs(pid: int) -> bool:
    if os.name == "nt":  # there this call would end the program
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        pass
    return True


def _own(chain: Sequence[Program]) -> Optional[int]:
    """Where in the list the program stands that uses us. None: it cannot be told."""
    at = next((i for i, p in enumerate(chain) if p.name not in BETWEEN), None)
    return None if at is None or not chain[at].file or at and chain[at].name not in AGENTS else at  # behind a shell it could be a terminal


def starter(above: Optional[Sequence[Program]] = None, marks: Callable[[int], Sequence[int]] = _marks, runs: Callable[[int], bool] = _runs) -> Starter:
    chain = above_us() if above is None else list(above)
    if (at := _own(chain)) is None:
        return Starter()
    own, rest = chain[at], chain[at + 1:]
    # Directly above may stand a script that only starts the real program (`codex` from npm), or the program that this is a part of. The same
    # program without such a sign is an agent that has started another one: a shell with a single command gives its place to that command.
    if rest and rest[0].script and not own.script and rest[0].name == own.name:
        rest = rest[1:]
    part = own
    while part.part and rest and rest[0].file == own.file:
        part, rest = rest[0], rest[1:]
    # A mark of a program that has ended is an old one: a terminal that an agent once opened keeps it for ever.
    marked = any(m not in [p.pid for p in chain[:at + 1]] and runs(m) for m in marks(own.pid))
    return Starter(own.file, marked or any(p.name in AGENTS or p.file == own.file for p in rest))


def _had(pid: int, name: str) -> Optional[str]:
    """What stood under this name in the environment that a program was started with. None: it cannot be seen."""
    try:
        rows = (Path("/proc") / str(pid) / "environ").read_bytes().split(b"\0")
    except OSError:
        return None
    return next((r.partition(b"=")[2].decode("utf-8", "replace") for r in rows if r.startswith(name.encode() + b"=")), "")


def session_of(above: Sequence[Program], said: str, starter: Starter, had: Callable[[int, str], Optional[str]] = _had) -> str:
    """`said`, the id of a session that was handed to us, if it is surely the one of the program that has started us. That program must have
    set it itself: one that it was started with is somebody else's, passed on. Empty: we belong to a session of our own."""
    at = _own(above)
    if not said or at is None or starter.by_agent or had(above[at].pid, SESSION) == said:
        return ""
    return said

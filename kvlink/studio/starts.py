"""How the model servers of this computer are started, so that KVDeck can load a model that is not running.

A command comes from one of two places, never from a project, a model's answer or a web request:
- the person's `servers.json`: `"start": "flare run ... --port 8010"`, if wanted with `"folder"`. That file is only read.
- what KVDeck saw while the server ran, noted in `starts.json` beside it. A note is no permission: the first time, the question
  shows the whole command, and the person's yes confirms exactly this one.

Linux only: what runs here is read from /proc. Elsewhere nothing is noted and nothing can be loaded.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Iterable, Iterator, NamedTuple, Optional, Sequence
from urllib.parse import urlsplit

from kvlink import host_memory
from kvlink.studio.brick_fronts import FrontStore, fcntl
from kvlink.studio.ordinary_harm import _stat

APPROVES = "--dangerously-a"  # Flare: `--dangerously-approve-key`, `--dangerously-accept-publisher`. Only a person at the terminal approves a publisher
HANDS_ON = {"docker", "podman", "sudo", "doas", "ssh", "tmux", "screen", "systemctl", "systemd-run"}  # they give the server to somebody else, who goes on when they are ended
_OF_THE_SHELL = re.compile(r"[;|&<>`\n]|\$[({A-Za-z_]")
_SERVER = re.compile(r"(?:flare(?:-.*)?|(?:llama-server|llamafile|koboldcpp|tabby|text-generation).*|vllm|sglang)(?:\.exe)?", re.I)
_SERVER_IN_PYTHON = re.compile(r"(?:vllm|sglang|mlx_lm|llama_cpp|koboldcpp|tabby).*|flare|llama-server", re.I)  # the script or the module
_CHANGES_ITSELF = re.compile(r"ollama|lm-?studio|lms$", re.I)  # they load and unload their models when they are asked
_PYTHON = re.compile(r"python[\d.]*")
_NOTED = re.compile(r"VIRTUAL_ENV|CONDA_PREFIX|LD_LIBRARY_PATH|XDG_CACHE_HOME|(?:CUDA|HF|HIP|ROCR|GGML|LLAMA|VLLM|SGLANG)_\w+")
_KEY_VARIABLE = re.compile(r"(?:LLAMA|VLLM|SGLANG|FLARE)\w*_KEY", re.I)  # such a server wants a key, and KVDeck's list has none for it
_SECRET_NAME = re.compile(r".*(?:key|token|secret|password)", re.I)
_KEY_FLAG = re.compile(r"--?(?:(?:[\w-]*[_-])?(?:api|access|secret|auth|hf|hub|admin|private|ssh)[_-]?(?:key|token)|hft|auth|token|secret|password)", re.I)
_KEY_IN_ADDRESS = re.compile(r"(://[^\s/@:]*:)[^\s/@]+(?=@)|([?&][\w-]*(?:key|token|secret|password|auth)=)[^\s&#]+", re.I)
_KEY_IN_LINE = re.compile(
    r"""(--?(?:api|hf)[_-](?:key|token)\s+|(?:api|access|secret|auth|hf|hub|private)[ _-]?(?:key|token)s?["']?\s*(?:[=:]\s*|is\s+)[\[({]?\s*["']?|\bBearer\s+|\bAPI key\s+(?=\S*\d)|["'][\w-]*(?:key|token|secret|password)["']\s*:\s*\[?\s*["']|(?<![\w.-])[\w-]*(?:_KEY|_TOKEN|_SECRET|PASSWORD)=|password["']?\s*[=:]\s*["']?)([^\s"'\])},]+)""", re.I)
_KEYS_IN_LIST = re.compile(r"((?:api|access|hf)[ _-]?(?:key|token)s?[\"']?\s*[=:]\s*)\[[^\]]*\]?", re.I)
_A_MODEL = re.compile(r".*\.(?:gguf|safetensors)", re.I)
HIDDEN = "•••"


class NoStart(ValueError):
    """Why a command cannot be used, said to the person."""


def possible() -> bool:
    return hasattr(os, "pidfd_open") and fcntl is not None and os.path.isdir("/proc/self/fd")


def visible(text: str) -> str:
    """Without signs that change how the rest is shown, or push it out of sight: they are written out."""
    return "".join(c if c.isprintable() else c.encode("unicode_escape").decode("ascii") for c in text)


def covered(line: str) -> str:
    """A line that a server has printed, without the keys in it."""
    return visible(_no_keys(line))


def _no_keys(text: str) -> str:
    return _KEY_IN_ADDRESS.sub(lambda m: f"{m[1] or m[2]}{HIDDEN}", _KEY_IN_LINE.sub(rf"\1{HIDDEN}", _KEYS_IN_LIST.sub(rf"\1{HIDDEN}", text)))


def _without_keys(words: Sequence[str]) -> list[str]:
    """Word by word, before they are put into quotes: a pattern over the whole line would stop in the middle of a key with a space."""
    out, is_key = [], False
    for word in words:
        name, sets, _ = word.partition("=")
        if is_key:
            word = HIDDEN
        elif sets and (_KEY_FLAG.fullmatch(name) or re.fullmatch(r"\w+", name) and _SECRET_NAME.fullmatch(name)):
            word = f"{name}={HIDDEN}"
        is_key = not is_key and _KEY_FLAG.fullmatch(word) is not None
        out.append(_no_keys(word))
    return out


def _quoted(word: str) -> str:
    return visible(word if HIDDEN in word else shlex.quote(word))


class Start(NamedTuple):
    words: tuple[str, ...]
    folder: str = ""  # empty: the home folder. Never the project: `python -m something` would run a file of the project
    env: tuple[tuple[str, str], ...] = ()
    seen: bool = False  # noted while it ran: then `env` is all that it had of these variables
    files: tuple[str, ...] = ()  # words that were files or folders when it was noted

    @property
    def key(self) -> str:
        return hashlib.sha256(json.dumps([self.words, self.place, self.env]).encode()).hexdigest()

    @property
    def place(self) -> str:
        return self.folder or str(Path.home())

    @property
    def program(self) -> str:
        """The file that is run. Empty: it is not there."""
        first = os.path.join(self.place, self.words[0])
        return first if os.sep in self.words[0] and os.path.isfile(first) and os.access(first, os.X_OK) else ""

    def shown(self) -> str:
        """In full, as it could be typed at a terminal, only with keys covered."""
        said = [f"{k}={HIDDEN if _SECRET_NAME.fullmatch(k) else _quoted(v)}" for k, v in self.env]
        return f"cd {_quoted(self.place)}\n{' '.join([*said, *map(_quoted, _without_keys(self.words))])}"

    def surroundings(self) -> dict[str, str]:
        """The person's environment, without the keys of cloud services and without what steers KVDeck itself."""
        from kvlink.studio.cloud_providers import PROVIDER_ENV_VARS

        keys = {*PROVIDER_ENV_VARS.values(), "GOOGLE_API_KEY"}
        out = {k: v for k, v in os.environ.items() if k not in keys and not k.startswith(("KVDECK_", "KVLINK_")) and not (self.seen and _NOTED.fullmatch(k))}
        return {**out, **dict(self.env)}

    def missing(self) -> str:
        """Why this command cannot run, as far as that can be seen beforehand. Empty: nothing is known."""
        if not self.program:
            return f"{visible(self.words[0])} is not there any more, or may not be run"
        if not os.path.isdir(self.place):
            return f"The folder {visible(self.place)} is not there any more"
        with contextlib.suppress(OSError), open(self.program, "rb") as f:
            if (first := f.read(4)) and not first.startswith((b"#!", b"\x7fELF")):
                return f"{visible(self.program)} is a script without a first line that says what runs it, as #!/bin/sh"
        models = [v for w in self.words[1:] for v in (w.partition("=")[2] if w.startswith("-") else w,) if _A_MODEL.fullmatch(v) and "://" not in v]
        for word in {*self.files, *(v for v in models if os.sep in v)}:
            if not os.path.exists(os.path.join(self.place, word)):
                return f"{visible(word)} is not there any more"
        return ""


def _refused(words: Sequence[str], env: Iterable[tuple[str, str]] = ()) -> str:
    """Why KVDeck does not start such a command."""
    first = os.path.basename(words[0])
    if first in HANDS_ON:
        return (f"KVDeck cannot start a server with {first} yet: it could not surely end it again. Start it yourself; KVDeck finds it as soon as it runs. "
                "Or name the server's own program here")
    if any(APPROVES in w for w in (*words, *(v for _, v in env))):
        return "it approves a publisher's key. Do that once at the terminal, then take these words out of the command"
    return ""


def from_words(said: Any, folder: Any = "") -> Start:
    """`start` of the person's settings file, one line or a list of words."""
    if not isinstance(said, (str, list)) or not said:
        raise NoStart('"start" must be a command in one line')
    try:
        words = shlex.split(said) if isinstance(said, str) else [str(w) for w in said]
    except ValueError as exc:
        raise NoStart(f'"start" cannot be read: {exc}') from exc
    if isinstance(said, str):  # what stands in quotes means itself, but a $ does so only in single ones
        bare = re.sub(r"\\.|'[^']*'", "", said, flags=re.S)
        if sign := _OF_THE_SHELL.search(re.sub(r'"(?:\\.|[^"\\$`])*"', "", bare, flags=re.S)):
            raise NoStart(f'"start" is run without a shell, so {visible(sign[0])} has no meaning there. Write one plain command, or put it into a script and name that')
    env = []
    while words and (m := re.fullmatch(r"([A-Za-z_]\w*)=(.*)", words[0], re.S)):
        env.append((m[1], os.path.expanduser(m[2])))
        words = words[1:]
    if not words or not words[0]:
        raise NoStart('"start" names no program')
    if why := _refused(words, env):
        raise NoStart(why)
    where = os.path.expanduser(str(folder or ""))
    if where and not os.path.isabs(where):
        raise NoStart('"folder" must be a whole path, as /home/me/models')
    words = [os.path.expanduser(w) for w in words]
    # Its whole path from the beginning, shown and confirmed with it: a file of this name that comes into another folder of PATH later is another command.
    first = words[0]
    words[0] = os.path.normpath(os.path.join(where or str(Path.home()), first)) if os.sep in first else shutil.which(first, path=dict(env).get("PATH")) or first
    return Start(tuple(words), where, tuple(env))


# --- what runs here ---


def _read(pid: int, what: str) -> list[str]:
    return Path(f"/proc/{pid}/{what}").read_bytes().removesuffix(b"\0").decode(errors="surrogateescape").split("\0")


def _script(words: Sequence[str]) -> tuple[str, bool]:
    """What a Python runs, and whether that is a module (`-m`)."""
    rest = iter(words[1:])
    for word in rest:
        if word == "-m":
            return next(rest, ""), True
        if word in ("-W", "-X"):
            next(rest, "")
        elif not word.startswith("-"):
            return os.path.basename(word), False
        elif word in ("-c", "-"):
            break
    return "", False


def _is_server(words: Sequence[str]) -> bool:
    first = os.path.basename(words[0])
    return bool(_SERVER_IN_PYTHON.fullmatch(_script(words)[0]) if _PYTHON.fullmatch(first) else _SERVER.fullmatch(first))


def _changes_itself(words: Sequence[str]) -> bool:
    first = os.path.basename(words[0])
    return bool(_CHANGES_ITSELF.search(_script(words)[0] if _PYTHON.fullmatch(first) else first))


def cards_of(pids: set[int]) -> dict[str, int]:
    """How much memory these programs hold on each card, in MiB. The card by its own number: the usual one depends on who asks."""
    out: dict[str, int] = {}
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        said = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory,gpu_uuid", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
        for row in said.splitlines():
            pid, used, card = (*(p.strip() for p in row.split(",")), "", "")[:3]
            if pid.isdigit() and int(pid) in pids:
                out[card] = out.get(card, 0) + (int(used) if used.isdigit() else 0)
    return out


def free_on_cards() -> dict[str, int]:
    out: dict[str, int] = {}
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        said = subprocess.run(["nvidia-smi", "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
        for row in said.splitlines():
            card, _, free = (p.strip() for p in row.partition(","))
            if free.isdigit():
                out[card] = int(free)
    return out


def with_children(pids: set[int]) -> set[int]:
    """These programs and all that they have started."""
    below: dict[int, list[int]] = {}
    for name in os.listdir("/proc"):
        if name.isdigit() and (p := _stat(int(name))) is not None and not p.over:
            below.setdefault(p.above, []).append(int(name))
    out, look = set(pids), list(pids)
    while look:
        for child in below.get(look.pop(), ()):
            if child not in out:
                out.add(child)
                look.append(child)
    return out


def _port(address: str) -> int:
    parts = urlsplit(address)
    return parts.port or (443 if parts.scheme == "https" else 80)


def listened(address: str) -> bool:
    """Whether any program of this computer listens at this port, also one of another user. Only looked at: to try the port would be in the way of a server that takes it just now."""
    for name in ("tcp", "tcp6"):
        with contextlib.suppress(OSError):
            for row in Path(f"/proc/net/{name}").read_text(encoding="ascii").splitlines()[1:]:
                here = row.split()
                if here[3] == "0A" and int(here[1].rpartition(":")[2], 16) == _port(address):
                    return True
    return False


def listens_at(pids: set[int]) -> list[str]:
    """The addresses at which these programs listen."""
    sockets = set()
    for pid in pids:
        with contextlib.suppress(OSError):
            for handle in os.listdir(f"/proc/{pid}/fd"):
                with contextlib.suppress(OSError):
                    sockets.add(os.readlink(f"/proc/{pid}/fd/{handle}"))
    ports = set()
    for name in ("tcp", "tcp6"):
        with contextlib.suppress(OSError):
            for row in map(str.split, Path(f"/proc/net/{name}").read_text(encoding="ascii").splitlines()[1:]):
                if row[3] == "0A" and f"socket:[{row[9]}]" in sockets:
                    ports.add(int(row[1].rpartition(":")[2], 16))
    return [f"http://127.0.0.1:{port}" for port in sorted(ports)]


def server_at(address: str) -> Optional[int]:
    """The model server of this person that listens there. Not who only passes on what comes (`ssh -L`, `socat`)."""
    pid = host_memory.pid_at_port(_port(address))
    while pid is not None:  # a server can let programs listen that it has started
        above = _stat(pid)
        with contextlib.suppress(OSError):
            if above is not None and above.above > 1 and _is_server(_read(above.above, "cmdline")) and _stat(above.above):
                pid = above.above
                continue
        break
    if pid is None:
        return None
    try:
        known = _is_server(_read(pid, "cmdline"))
    except OSError:
        return None
    return pid if known or cards_of(with_children({pid})) else None


def changes_itself(address: str) -> bool:
    """Ollama and LM Studio: nobody has to load or unload anything for them."""
    pid = host_memory.pid_at_port(_port(address)) if possible() else None
    with contextlib.suppress(OSError):
        return pid is not None and _changes_itself(_read(pid, "cmdline"))
    return False


def start_of(pid: int) -> Optional[Start]:
    """The command of a server that runs. None: it could not be started with it again, or KVDeck does not take it over."""
    try:
        words, folder, exe = _read(pid, "cmdline"), os.readlink(f"/proc/{pid}/cwd"), os.readlink(f"/proc/{pid}/exe").removesuffix(" (deleted)")
        env = dict(row.split("=", 1) for row in _read(pid, "environ") if "=" in row)
        apart = "docker" in (where := Path(f"/proc/{pid}/cgroup").read_text()) or "containerd" in where or "libpod" in where
        apart = apart or os.readlink(f"/proc/{pid}/root") != "/"
    except (OSError, ValueError):
        return None
    noted = tuple(sorted((k, v) for k, v in env.items() if _NOTED.fullmatch(k) and not _SECRET_NAME.fullmatch(k)))
    if apart or not words[0] or _changes_itself(words) or _refused(words, noted) or _without_keys(words) != words or any(map(_KEY_VARIABLE.fullmatch, env)):
        return None
    if any(re.match(r"--api-key-file(?:=|$)", w) for w in words):
        return None
    script, module = _script(words)
    if _PYTHON.fullmatch(os.path.basename(words[0])) and not script:
        return None
    first = words[0]  # as it was typed: the system's name for a Python would lose its environment
    first = os.path.normpath(os.path.join(folder, first)) if os.sep in first else shutil.which(first, path=env.get("PATH")) or ""
    if not first or os.path.realpath(first) != os.path.realpath(exe):
        return None
    there = tuple(w for w in words[1:] if os.sep in w and not w.startswith("-") and os.path.exists(os.path.join(folder, w)))
    if module and all(map(os.path.isabs, there)):
        folder = ""  # `python -m vllm` would take a `vllm.py` that lies there by then, and nothing in the command needs the folder
    return Start((first, *words[1:]), folder, noted, True, there)


# --- the note ---


class Starts:
    """`starts.json`: the commands that were seen, which of them the person has confirmed, and what each took last time. Also the servers that the
    person has added on the page (`added`): their own `servers.json` is never written. For all KVDecks of this person."""

    def __init__(self, file: Path) -> None:
        self.file = file
        self._lock = threading.RLock()
        self._mine: dict[str, dict[str, Any]] = {}  # what this KVDeck knows of commands itself, also if it cannot write the file

    def _load(self) -> dict[str, Any]:
        try:
            said = json.loads(self.file.read_text(encoding="utf-8"))
            if isinstance(said, dict) and isinstance(said.get("seen"), list) and isinstance(said.get("commands"), dict):
                return said
        except (OSError, ValueError):
            pass
        return {"seen": [], "commands": {}}  # what is lost is learned again

    @contextlib.contextmanager
    def _changed(self) -> Iterator[dict[str, Any]]:
        """Read, change and write as one step, also between two KVDecks."""
        with self._lock:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self.file.with_suffix(".lock"), os.O_RDWR | os.O_CREAT, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                before = json.dumps(said := self._load())
                yield said
                if (now := json.dumps(said)) != before:
                    FrontStore._write(self.file, json.dumps(json.loads(now), indent=1).encode())
            finally:
                os.close(fd)

    def seen(self) -> list[tuple[str, str, str, Start]]:
        """Address, model, how files go there, command."""
        from kvlink.studio.hardware import validate_backend_url

        out = []
        for one in self._load()["seen"]:
            with contextlib.suppress(KeyError, TypeError, ValueError, AttributeError):
                words, env = tuple(map(str, one["words"])), tuple((str(k), str(v)) for k, v in one["env"])
                if words and not _refused(words, env) and validate_backend_url(str(one["address"])) and one["adapter"] in ("openai", "helios", "llama_cpp"):
                    out.append((str(one["address"]), str(one["model"]), str(one["adapter"]), Start(words, str(one["folder"]), env, True, tuple(map(str, one["files"])))))
        return out

    def notice(self, address: str, model: str, adapter: str) -> None:
        """Whoever answers there now with this model: how it was started."""
        if not possible() or not model or (pid := server_at(address)) is None or (start := start_of(pid)) is None:
            return
        if any(s[:3] == (address, model, adapter) and s[3].key == start.key for s in self.seen()):
            return
        with contextlib.suppress(OSError), self._changed() as said:  # a full disk is no reason not to answer
            said["seen"] = [s for s in said["seen"] if isinstance(s, dict) and (s.get("address"), s.get("model")) != (address, model)]
            said["seen"].append({"address": address, "model": model, "adapter": adapter, "words": start.words, "folder": start.folder, "env": start.env, "files": start.files})

    def forget(self, address: str, model: str) -> None:
        with self._changed() as said:
            said["seen"] = [s for s in said["seen"] if isinstance(s, dict) and (s.get("address"), s.get("model")) != (address, model)]

    def added(self) -> list[tuple[str, str, list[str]]]:
        """Address, how files go there, and the models it had when it was asked last."""
        from kvlink.studio.hardware import validate_backend_url

        out = []
        said = self._load().get("added")
        for one in said if isinstance(said, list) else []:
            with contextlib.suppress(KeyError, TypeError, ValueError, AttributeError):
                if validate_backend_url(str(one["address"])) and one["adapter"] in ("openai", "helios", "llama_cpp") and isinstance(one["models"], list):
                    out.append((str(one["address"]), str(one["adapter"]), [str(m) for m in one["models"]]))
        return out

    def add(self, address: str, adapter: str, models: Sequence[str]) -> None:
        if (address, adapter, list(models)) in self.added():
            return
        with self._changed() as said:
            before = said.get("added")
            rest = [s for s in before if isinstance(s, dict)] if isinstance(before, list) else []
            now = {"address": address, "adapter": adapter, "models": list(models)}
            known = [s.get("address") for s in rest]
            said["added"] = [now if s.get("address") == address else s for s in rest] + ([] if address in known else [now])

    def take_off(self, address: str) -> None:
        with self._changed() as said:
            before = said.get("added")
            said["added"] = [s for s in before if isinstance(s, dict) and s.get("address") != address] if isinstance(before, list) else []

    def confirmed(self, start: Start) -> bool:
        return bool(self.last(start).get("confirmed"))

    def last(self, start: Start) -> dict[str, Any]:
        """What is known of exactly this command: `confirmed`, and from its last start `seconds`, `cards` (MiB for each) and `memory` (MiB)."""
        said = self._load()["commands"].get(start.key)
        said = {**(said if isinstance(said, dict) else {}), **self._mine.get(start.key, {})}
        cards = said.get("cards")
        number = (int, float)
        return {"confirmed": said.get("confirmed"), **{k: said[k] for k in ("seconds", "memory") if isinstance(said.get(k), number)},
                "cards": cards if isinstance(cards, dict) and all(isinstance(n, number) for n in cards.values()) else {}}

    def note(self, start: Start, **what: Any) -> None:
        self._mine[start.key] = {**self._mine.get(start.key, {}), **what}
        with contextlib.suppress(OSError), self._changed() as said:  # a folder that cannot be written is no reason not to load a model
            before = said["commands"].get(start.key)
            said["commands"][start.key] = {**(before if isinstance(before, dict) else {}), **what}

    def confirm(self, start: Start) -> None:
        self.note(start, confirmed=time.strftime("%Y-%m-%d %H:%M"))

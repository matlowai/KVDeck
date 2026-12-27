"""Which Python a command gets in the person's project: the one that a fresh terminal in that folder would have, never KVDeck's own.

The README installs KVDeck into an environment of its own and starts it from there. Then its folder stands first in PATH, and every command
that KVDeck runs inherits that: `python -m pytest` in the project asked KVDeck's Python, which knows nothing of the project. Of 16 runs of the
coding agent on a project with its tests in `.venv`, 13 said or acted as if the tests could not be run on this computer (December 26, 2026).
"""
from __future__ import annotations

import base64
import contextlib
import functools
import hashlib
import importlib.metadata
import os
import re
import shutil
import sys
import threading
from pathlib import Path
from typing import Mapping, Optional

BIN, PYTHON = ("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")
US = ("kvlink", "kvdeck")
BROUGHT_ALONG = ("pip", "setuptools", "wheel", "distribute", "pkg-resources", "uv")  # by whatever makes an environment
IN_THE_FOLDER = (".venv", "venv", "env")  # `python -m venv`, uv, PDM, Hatch and Poetry when told so


def _same(a: str, b: Path) -> bool:
    return bool(a) and os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))


def _plain(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


@functools.lru_cache(maxsize=4)
def others_in(prefix: str) -> tuple[str, ...]:
    """The packages of this environment that neither KVDeck nor anything it needs has brought, from the records of what is installed there.
    None: it was made for KVDeck. Any: it is the person's, with KVDeck in it. Extras count as needed, whether they were asked for or not."""
    needs: dict[str, set[str]] = {}
    for at in {p for p in sys.path if p and Path(p).is_dir() and Path(os.path.realpath(p)).is_relative_to(os.path.realpath(prefix))}:
        for d in importlib.metadata.distributions(path=[at]):
            if name := d.metadata["Name"]:  # a broken record has none
                needs.setdefault(_plain(name), set()).update(_plain(m[0]) for r in d.requires or () if (m := re.match(r"[A-Za-z0-9][\w.-]*", r)))
    ours, look = set(BROUGHT_ALONG), [*US]
    while look:
        if (name := look.pop()) not in ours:
            ours.add(name)
            look += needs.get(name, ())
    return tuple(sorted(set(needs) - ours))


@functools.lru_cache(maxsize=1)
def _names() -> tuple[str, ...]:
    """KVDeck's commands, as pyproject.toml has them under `scripts`, from the record of its installation."""
    found: set[str] = set()
    for name in US:
        with contextlib.suppress(importlib.metadata.PackageNotFoundError):
            found |= {e.name for e in importlib.metadata.distribution(name).entry_points if e.group == "console_scripts"}
    return tuple(sorted(found))


def _commands(ours: Path, home: Path) -> Optional[Path]:
    """A folder with nothing in it but links to KVDeck's commands (`kvdeck`, `kvlink-studio` and so on), so that they go on working in a terminal
    of the page. A command names its Python itself, so no `python`, `pip` or `pytest` of KVDeck's comes along. None: it cannot be made. On Windows
    there is no terminal in the page and links need special rights, so it is not made there."""
    if os.name == "nt":
        return None
    place = home / ".config" / "kvdeck" / "commands" / hashlib.sha256(str(ours).encode()).hexdigest()[:12]  # each KVDeck has its own
    try:
        for name in _names():
            link, to = place / name, ours / BIN / name
            if not to.is_file() or link.is_symlink() and os.readlink(link) == str(to):
                continue
            place.mkdir(parents=True, exist_ok=True)
            new = place / f".{name}.{os.getpid()}.{threading.get_ident()}"
            new.symlink_to(to)
            os.replace(new, link)  # at once, for others may start a command now
    except OSError:
        return None
    return place if place.is_dir() else None


def surroundings(root: Path, env: Optional[Mapping[str, str]] = None) -> dict[str, str]:
    """`env` (this program's) without the environment that was made for KVDeck; only its commands are still found. What stays: one in the folder of the project, any other that
    the person has switched on, and one that KVDeck shares with packages of the person's, for they may be what the project needs."""
    out = dict(os.environ if env is None else env)
    ours = Path(os.path.realpath(sys.prefix))
    conda = (ours / "conda-meta").is_dir()
    if not conda and sys.prefix == sys.base_prefix or ours.is_relative_to(Path(root).resolve()) or conda and not out.get("CONDA_EXE") or others_in(sys.prefix):
        return out
    before = [p for p in out.get("PATH", "").split(os.pathsep) if p]
    path = [p for p in before if not _same(p, ours / BIN)]
    if conda and len(path) < len(before):  # `conda activate` had put this one in the place of the first, which a new terminal has
        first = str(Path(out["CONDA_EXE"]).parent)
        if _same(first, ours / BIN):
            return out  # KVDeck is in the first one itself
        path = [first, *(p for p in path if p != first)]
    if len(path) < len(before) and (commands := _commands(ours, Path(out.get("HOME") or Path.home()))) and str(commands) not in path:
        path.append(str(commands))  # at the end: a `kvdeck` that the person has comes first
    out["PATH"] = os.pathsep.join(path)
    for name in ("VIRTUAL_ENV", "CONDA_PREFIX"):
        if _same(out.get(name, ""), ours):
            for gone in (name, "VIRTUAL_ENV_PROMPT") if name == "VIRTUAL_ENV" else (name, "CONDA_DEFAULT_ENV", "CONDA_PROMPT_MODIFIER"):
                out.pop(gone, None)
    return out


def _python_in(place: Path) -> Optional[Path]:
    python = place / BIN / PYTHON
    return python if os.access(python, os.X_OK) and ((place / "pyvenv.cfg").is_file() or (place / "conda-meta").is_dir()) else None


def _read(file: Path) -> str:
    try:
        return file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _poetry(root: Path, env: Mapping[str, str]) -> Optional[Path]:
    """Poetry keeps them in its cache, under the name of the project and a mark of the folder."""
    project = _read(root / "pyproject.toml")
    if "[tool.poetry]" not in project and not (root / "poetry.lock").is_file():
        return None
    name = re.search(r"^\[(?:tool\.poetry|project)\][^\[]*?^name\s*=\s*[\"']([^\"']+)", project, re.M | re.S)
    if name is None:
        return None
    mark = base64.urlsafe_b64encode(hashlib.sha256(os.path.normcase(str(root)).encode()).digest()).decode()[:8]
    begins = re.sub(r"[ $`!*@\"\\\r\n\t]", "_", re.sub(r"[-_.]+", "-", name[1]).lower())[:42] + f"-{mark}-py"
    home = Path(env.get("HOME") or Path.home())
    caches = [Path(p) for p in (env.get("POETRY_VIRTUALENVS_PATH"), env.get("POETRY_CACHE_DIR") and f"{env['POETRY_CACHE_DIR']}/virtualenvs") if p]
    for cache in (*caches, home / ".cache/pypoetry/virtualenvs", home / "Library/Caches/pypoetry/virtualenvs"):
        if cache.is_dir():
            some = sorted(p for p in cache.iterdir() if p.name.startswith(begins))
            if len(some) == 1:  # of several nobody can say from outside which one is in use
                return _python_in(some[0])
    return None


def _conda(root: Path, env: Mapping[str, str]) -> Optional[Path]:
    """An environment with the name that `environment.yml` gives it."""
    name = re.search(r"^name:\s*[\"']?([\w.-]+)", _read(root / "environment.yml") or _read(root / "environment.yaml"), re.M)
    if name is None:
        return None
    home = Path(env.get("HOME") or Path.home())
    bases = [Path(env["CONDA_EXE"]).parent.parent] if env.get("CONDA_EXE") else []
    for base in (*bases, home / ".conda", *(home / n for n in ("miniconda3", "anaconda3", "miniforge3", "mambaforge", "micromamba"))):
        if python := _python_in(base / "envs" / name[1]):
            return python
    return None


def of_project(root: Path, env: Optional[Mapping[str, str]] = None) -> Optional[Path]:
    """The Python of the project's own environment, as far as it can be seen without running anything."""
    root, env = Path(root).resolve(), os.environ if env is None else env
    for name in IN_THE_FOLDER:
        if python := _python_in(root / name):
            return python
    return _poetry(root, env) or _conda(root, env)


def line(root: Path, env: Optional[Mapping[str, str]] = None) -> str:
    """For the coding agent, only if it is true: the project has a Python of its own, and `python` alone is another one."""
    env = surroundings(root) if env is None else env
    python = of_project(root, env)
    if python is None:
        return ""
    switched_on = env.get("VIRTUAL_ENV") or env.get("CONDA_DEFAULT_ENV", "base") != "base" and env.get("CONDA_PREFIX")
    if switched_on and not _same(switched_on, Path(sys.prefix)):
        return ""  # the person has chosen it for this project. The one with KVDeck in it was needed to start KVDeck
    first = shutil.which("python", path=env.get("PATH", ""))
    if first and _same(os.path.dirname(first), python.parent):
        return ""
    root = Path(root).resolve()
    said = python.relative_to(root).as_posix() if python.is_relative_to(root) else str(python)
    tests = any((python.parent / f"pytest{end}").is_file() for end in ("", ".exe"))
    return (f"This project has its own Python with its packages: {said}{f' (tests: {said} -m pytest)' if tests else ''}. "
            f"{'`python` alone is another one' if first else 'There is no `python` alone'}, so use this one for tests and scripts.")

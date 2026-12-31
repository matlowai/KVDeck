"""What KVDeck leaves out, hides or protects by itself: one table, and one place that says whether each of these is on.

Each is a choice of the person. The nearest one counts: for this project, for all projects, else the default. They stand in the person's state
folder and not in the project. The folder of a project can have wishes too (`"switches"` in `.kvstudio/guardrails.json`), but
it comes from somebody else perhaps: they count only where they are stricter, and what the person has chosen for this project goes before them.

Nobody else decides such a thing by a list of their own. Whoever leaves something out says so, and names the switch (`how`)."""
from __future__ import annotations

import contextlib
import json
import os
import secrets
import threading
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, NamedTuple, Optional

from kvlink.known_folder import name_of, of_the_path

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]


class Switch(NamedTuple):
    key: str
    says: str  # what it does, as it stands on the settings page
    off: str  # what happens when it is off
    default: bool
    stricter: bool = True  # the side that shows less or allows less


# The defaults are what KVDeck did before there were switches. Another default needs a matched comparison first.
# `leave_out_repeats` came later, with a cut that holds for old answers too. How much it leaves out was measured before (docs/CHANGES.md).
SWITCHES: tuple[Switch, ...] = (
    Switch("hide_secret_files", "Hide files with passwords (.env, *.pem, id_rsa and others) and the keys of connected servers from models.",
           "Off: models can read them like any other file, and the keys where a command prints them.", True),
    Switch("hide_keys", "Hide passwords and keys from your other agents, such as Claude Code.",
           "Off: they get them as they are. The Desk shows them too if you choose off for all projects.", True),
    Switch("hide_git_ignored", "Leave files that Git ignores out of the lists and searches of models.",
           "Off: models find them too. A file that is named is read either way.", False),
    Switch("list_all_text", "List every kind of text file for models, also .xml, .csv and .ini.",
           "Off: only code, documents and build files. The coding agent finds every kind either way.", False, stricter=False),
    Switch("leave_out_repeats", "Leave out of earlier answers and notes of models what repeats a passage that you cut out of a file.",
           "Off: models get them whole. What tools had read of the file stays out either way.", True),
)
BY_KEY: Mapping[str, Switch] = {s.key: s for s in SWITCHES}

PROJECT, EVERYWHERE, FOLDER, DEFAULT, DAMAGED = "project", "everywhere", "folder", "default", "damaged"


def state_home() -> Path:
    return Path(os.environ.get("KVLINK_STATE_DIR") or Path.home() / ".local" / "state" / "kvlink")


def how(key: str) -> str:
    """What opens it, for a sentence that a model or a person reads."""
    to = "off" if BY_KEY[key].stricter else "on"
    return f"the setting `{key}` {to}, which only the person turns (on the Settings page, or `/settings {key} {to}` in the terminal)"


def _checked(raw: Any) -> dict[str, Any]:
    """What stands in the file, or an error: a choice that is not understood must not count as none."""
    def part(value: Any, what: str) -> dict[str, Any]:
        if not isinstance(value, dict):
            raise ValueError(f"{what} has to be an object in braces")
        return value

    def choices(value: Any, what: str) -> None:
        if wrong := [k for k, v in part(value, what).items() if k in BY_KEY and not isinstance(v, bool)]:
            raise ValueError(f"{wrong[0]} has to be true or false")

    choices(part(raw, "the file").get(EVERYWHERE, {}), EVERYWHERE)
    for its in part(raw.get("projects", {}), "projects").values():
        choices(part(its, "a project").get("switches", {}), "switches")
    return raw


def _of(raw: Any) -> dict[str, bool]:
    return {k: v for k, v in raw.items() if k in BY_KEY and isinstance(v, bool)} if isinstance(raw, Mapping) else {}


class Switches:
    """Those of one project, or without `root` those for everything. Read again whenever the file changed: Studio and the terminal can both be open."""

    def __init__(self, root: "Optional[str | Path]" = None, state: Optional[Path] = None, folder: Callable[[], Any] = dict) -> None:
        self.root = str(Path(root).resolve(strict=False)) if root is not None else ""
        self.path = Path(state or state_home()) / "switches.json"
        self._folder = folder  # what the project's own rules file says
        self._lock = threading.RLock()
        self._stamp: Any = "never read"
        self._kept: dict[str, Any] = {}
        self._found: tuple[Any, str] = (None, "")
        self._read_well = False
        self.damage = ""

    def _rows(self) -> dict[str, Any]:
        with self._lock:
            why: Any = None
            try:
                st = os.stat(self.path)
                stamp: Any = (st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino)
            except FileNotFoundError:
                stamp = None
            except OSError as e:
                stamp = why = str(e)
            if stamp != self._stamp:
                self._stamp, self.damage = stamp, ""
                try:
                    if why:
                        raise ValueError(why)
                    self._kept = _checked(json.loads(self.path.read_text(encoding="utf-8"))) if stamp else {}
                    self._read_well = True
                except (OSError, ValueError, RecursionError) as e:
                    now = "those from before go on" if self._read_well else "KVDeck leaves out as much as it can"
                    self.damage = (f"Your settings for what is left out cannot be read, so {now} ({self.path}: {e}). Repair the file, or begin anew: "
                                   "the old one is kept beside it.")
            return self._kept

    def _key(self, projects: Mapping[str, Any]) -> str:
        """Under which key this project stands there: its name, which stays when the folder is renamed. In older files it is the path of that time."""
        if self._found[0] is not projects:  # asked for each file
            name = name_of(Path(self.root), self.path.parent)
            self._found = projects, name if name in projects else next((path for path in projects if of_the_path(Path(path)) == name), name)
        return self._found[1]

    def _chosen(self, where: str) -> dict[str, bool]:
        rows = self._rows()
        if where == EVERYWHERE:
            return _of(rows.get(EVERYWHERE))
        its = rows.get("projects")
        its = its.get(self._key(its)) if self.root and isinstance(its, Mapping) else None
        return _of(its.get("switches")) if isinstance(its, Mapping) else {}

    def look(self, key: str) -> tuple[bool, str]:
        """How it stands, and who has said so."""
        one = BY_KEY[key]
        chosen = self._chosen(PROJECT)
        if self.damage and not self._read_well:
            return one.stricter, DAMAGED  # nobody knows what the person has chosen
        if key in chosen:
            return chosen[key], PROJECT
        value, where = (chosen[key], EVERYWHERE) if key in (chosen := self._chosen(EVERYWHERE)) else (one.default, DEFAULT)
        if value != one.stricter and _of(self._folder()).get(key) == one.stricter:
            return one.stricter, FOLDER
        return value, where

    def on(self, key: str) -> bool:
        return self.look(key)[0]

    def set(self, key: str, value: Optional[bool], where: str = PROJECT) -> None:
        """The person's choice, None takes it back. Callers make sure that it is the person who asks."""
        if key not in BY_KEY:
            raise ValueError(f"There is no setting {key!r}. There are: {', '.join(BY_KEY)}")
        if value is not None and not isinstance(value, bool):
            raise ValueError(f"{key} is on or off")
        if where not in (PROJECT, EVERYWHERE) or where == PROJECT and not self.root:
            raise ValueError("A setting is for this project or for all projects")
        with self._lock, self._alone():
            self._stamp = "never read"
            rows = json.loads(json.dumps(self._rows()))  # as they are now, also if another program has just changed one
            if self.damage:
                raise ValueError(self.damage)
            its = rows
            if where == PROJECT and isinstance(there := rows.get("projects"), dict) and (old := self._key(there)) in there:
                there[name_of(Path(self.root), self.path.parent)] = there.pop(old)
            self._found = (None, "")
            for name in (EVERYWHERE,) if where == EVERYWHERE else ("projects", name_of(Path(self.root), self.path.parent), "switches"):
                its[name] = its = its[name] if isinstance(its.get(name), dict) else {}
            its.pop(key, None)
            if value is not None:
                its[key] = value
            new = self.path.with_name(f".{secrets.token_hex(4)}.{self.path.name}")
            with os.fdopen(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as f:
                f.write(json.dumps(rows, indent=1, sort_keys=True) + "\n")
            os.replace(new, self.path)
            self._stamp, self._kept = "never read", rows

    def begin_anew(self) -> None:
        """The person gives up a damaged file. It is kept beside the new one."""
        with self._lock, self._alone():
            self._stamp = "never read"
            self._rows()
            if self.damage:
                os.replace(self.path, self.path.with_name(f"{self.path.name}.damaged-{secrets.token_hex(3)}"))
            self._stamp, self._kept = "never read", {}

    @contextlib.contextmanager
    def _alone(self) -> Iterator[None]:
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with open(self.path.with_name(f".{self.path.name}.lock"), "w") as lock:
            if fcntl is not None:
                with contextlib.suppress(OSError):  # some network disks have no locks
                    fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def all(self) -> list[dict[str, Any]]:
        """For the settings page and the terminal. `overruled`: who has said something else and does not count here."""
        out = []
        for s in SWITCHES:
            value, where = self.look(s.key)
            said = ((PROJECT, self._chosen(PROJECT)), (FOLDER, _of(self._folder())), (EVERYWHERE, self._chosen(EVERYWHERE)))
            out.append({"key": s.key, "says": s.says, "off": s.off, "on": value, "from": where, "default": s.default,
                        "overruled": [who for who, its in said if who != where and its.get(s.key, value) != value],
                        "everywhere": self._chosen(EVERYWHERE).get(s.key), "project": self._chosen(PROJECT).get(s.key)})
        return out


_for_everything: dict[Path, Switches] = {}


def everywhere() -> Switches:
    """For what belongs to no project."""
    home = state_home()
    if home not in _for_everything:
        _for_everything[home] = Switches(state=home)
    return _for_everything[home]


WHO_SAID = {PROJECT: "yours for this project", FOLDER: "asked for by the project's folder", EVERYWHERE: "yours for all projects", DEFAULT: "as KVDeck comes",
            DAMAGED: "your settings cannot be read"}


def _who(row: Mapping[str, Any]) -> str:
    others = {PROJECT: "yours for this project", FOLDER: "the folder's wish", EVERYWHERE: "yours for all projects"}
    return WHO_SAID[row["from"]] + "".join(f"; it goes before {others[o]}" for o in row["overruled"] if o != FOLDER or row["from"] == PROJECT)


def as_lines(switches: Switches) -> str:
    """`/settings` in the terminal."""
    rows = switches.all()
    wide = max(len(r["key"]) for r in rows)
    return "\n".join(filter(None, [switches.damage, *(f"{r['key']:<{wide}}  {'on ' if r['on'] else 'off'}  {r['says']} ({_who(r)})" for r in rows),
                                   "Change one with /settings NAME on|off|default, for all projects with `everywhere` behind it."
                                   + (" Begin anew with /settings anew." if switches.damage else "")]))


def by_command(switches: Switches, words: str) -> str:
    """`/settings [NAME [on|off|default] [everywhere]]`, typed by the person. ValueError says what is wrong with it."""
    said = words.split()
    if not said:
        return as_lines(switches)
    if said == ["anew"]:
        switches.begin_anew()
        return as_lines(switches)
    key = said[0].replace("-", "_").lower()
    if key not in BY_KEY:
        raise ValueError(f"There is no setting {said[0]!r}. There are: {', '.join(BY_KEY)}")
    everywhere = [w.lower() for w in said[2:]] == ["everywhere"]
    if len(said) > 1:
        if said[1].lower() not in ("on", "off", "default") or len(said) > 2 and not everywhere:
            raise ValueError("Say /settings NAME on|off|default, and `everywhere` behind it for all projects.")
        switches.set(key, {"on": True, "off": False}.get(said[1].lower()), EVERYWHERE if everywhere else PROJECT)
    value, where = switches.look(key)
    line = f"{key} is {'on' if value else 'off'} here ({WHO_SAID[where]}). {BY_KEY[key].says} {BY_KEY[key].off}"
    return line + (" Your choice for this project goes before the one for everything." if everywhere and where == PROJECT else "")

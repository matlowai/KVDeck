"""The one place that calls Git.

Git answers here as in the user's own terminal, with one difference: the settings that come with a project never name a
program, and never lead Git to files outside of it. Git lists all settings with their origin; what the project itself sets
and is not on the list below is set back for this one call, to the user's own value if there is one. What the user has set
for all projects always counts.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Collection, Mapping, Optional

COMMANDS = frozenset({
    "add", "cat-file", "commit", "diff", "hash-object", "ls-files", "ls-tree", "read-tree", "rev-parse", "show", "status", "update-index", "write-tree",
})
# Settings that name no program. Names as Git lists them: section and last part in small letters.
HARMLESS = re.compile(
    r"core\.(repositoryformatversion|filemode|bare|logallrefupdates|ignorecase|precomposeunicode|symlinks|autocrlf|eol|safecrlf|quotepath|worktree|excludesfile"
    r"|attributesfile|abbrev|whitespace|longpaths|sparsecheckout|sparsecheckoutcone|untrackedcache|preloadindex|trustctime|checkstat|compression|loosecompression"
    r"|bigfilethreshold|sharedrepository|commentchar|commentstring|protecthfs|protectntfs|checkroundtripencoding|splitindex|commitgraph|multipackindex|fscache|hidedotfiles)"
    r"|extensions\.[^.]+|include\.path|includeif\..+\.path|url\..+\.(insteadof|pushinsteadof)|http\.([^.]+|.+\.[^.]+)|user\.(name|email|signingkey|useconfigonly)"
    r"|remote\..+\.(url|pushurl|fetch|push|tagopt|prune|prunetags|mirror|promisor|partialclonefilter|skipdefaultupdate|skipfetchall|gh-resolved|followremotehead)"
    r"|gc\.(auto|autodetach|autopacklimit|logexpiry|packrefs|pruneexpire|worktreepruneexpire|reflogexpire|reflogexpireunreachable|bigpackthreshold|aggressivedepth|aggressivewindow|writecommitgraph|cruftpacks)"
    r"|branch\..+|submodule\..+\.(url|active|branch|ignore|update|fetchrecursesubmodules|path|shallow)|submodule\.(active|recurse|fetchjobs|propagatebranches)"
    r"|(status|color|advice|pull|push|fetch|rebase|rerere|pack|index|feature|maintenance|init|log|merge|i18n|column)\.[^.]+|color\..+"
    r"|diff\.(renames|renamelimit|algorithm|context|interhunkcontext|noprefix|mnemonicprefix|srcprefix|dstprefix|ignoresubmodules|submodule|statgraphwidth|statnamewidth|indentheuristic"
    r"|wordregex|colormoved|colormovedws|orderfile|suppressblankempty|autorefreshindex|wserrorhighlight|relative|dirstat|tool|guitool)"
    r"|diff\..+\.(xfuncname|funcname|binary|wordregex|algorithm|cachetextconv)|filter\..+\.required"
    r"|lfs\.(repositoryformatversion|url|pushurl|fetchexclude|fetchinclude|locksverify|allowincompletepush)|lfs\..+\.(access|locksverify)"
)
# Programs that we know by name, in exactly the words that their own setup writes into a project.
KNOWN = re.compile(
    r"filter\.lfs\.(clean|smudge|process)\n(git-lfs (clean|smudge)( --skip)? -- %f|git-lfs filter-process( --skip)?)"
    r'|filter\.git-crypt(-[\w-]+)?\.(clean|smudge)\n"?git-crypt"? (clean|smudge)( --key-name=[\w-]+)?|diff\.git-crypt(-[\w-]+)?\.textconv\n"?git-crypt"? diff( --key-name=[\w-]+)?'
    r"|filter\.nbstripout\.(clean|smudge)\n(nbstripout|cat)|diff\.ipynb\.textconv\nnbstripout -t"
)
KEEP_S = 2.0  # one look at a project asks Git several times; the settings are read once for all of them
_kept: dict[tuple[object, ...], tuple[float, Any]] = {}
ON_OR_OFF = ("", "true", "yes", "on", "1", "false", "no", "off", "0")


def _path() -> str:
    """The user's PATH without empty and relative entries: those would find programs in the folder that is opened."""
    return os.pathsep.join(p for p in os.environ.get("PATH", os.defpath).split(os.pathsep) if os.path.isabs(p))


def _env(more: Optional[Mapping[str, str]] = None) -> dict[str, str]:
    # A look never goes to the network, not even for an object that a partial clone lacks. The second name is for Git before 2.45.
    return {**os.environ, "PATH": _path(), "GIT_OPTIONAL_LOCKS": "0", **(more or {}), "GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": "none"}


def _program() -> str:
    found = shutil.which("git", path=_path())
    if found is None:
        raise FileNotFoundError("Git is not installed")
    return found


def _once(read: Callable[..., Any]) -> Callable[..., Any]:
    def kept(folder: Path | str, env: Mapping[str, str]) -> Any:
        key = (read.__name__, str(folder), *sorted((k, v) for k, v in env.items() if k.startswith(("GIT_", "XDG_")) or k in ("HOME", "PATH")))
        now = time.monotonic()
        if key not in _kept or now - _kept[key][0] > KEEP_S:
            for old in [k for k, (at, _) in list(_kept.items()) if now - at > KEEP_S]:
                _kept.pop(old, None)
            _kept[key] = (now, read(folder, env))
        return _kept[key][1] if key in _kept else read(folder, env)
    kept.now = read  # type: ignore[attr-defined]
    return kept


def _top(folder: Path | str) -> str:
    """The folder that the project's `.git` stands in."""
    here = os.path.realpath(folder)
    return next((str(p) for p in (Path(here), *Path(here).parents) if os.path.lexists(p / ".git")), here)


@_once
def _set_back(folder: Path | str, env: Mapping[str, str]) -> list[tuple[str, str]]:
    """What has to be set differently for this call. `git config` only reads: it starts nothing."""
    got = subprocess.run([_program(), "config", "--list", "--show-scope", "--null", "--includes"], cwd=folder, env=env, capture_output=True, timeout=5)
    fields = got.stdout.decode("utf-8", errors="surrogateescape").split("\0")
    users: dict[str, list[str]] = {}
    projects: list[tuple[str, str]] = []
    for scope, entry in zip(fields[::2], fields[1::2]):
        name, _, value = entry.partition("\n")
        if scope in ("local", "worktree"):
            projects.append((name, value))
        else:
            users.setdefault(name, []).append(value)
    out: list[tuple[str, str]] = []
    if any(n == "core.worktree" for n, _ in projects) and not env.get("GIT_WORK_TREE") and not env.get("GIT_DIR"):
        # Files somewhere else as the files of the project: a difference would show their text. Submodules use it too, and stay inside.
        tree, top = subprocess.run([_program(), "rev-parse", "--show-toplevel"], cwd=folder, env=env, capture_output=True, timeout=5), _top(folder)
        if tree.returncode or not Path(os.path.realpath(os.fsdecode(tree.stdout.rstrip(b"\n")))).is_relative_to(top):
            out.append(("core.worktree", top))  # see `_with`
    for name in dict.fromkeys(n for n, v in projects if not HARMLESS.fullmatch(n) and not KNOWN.fullmatch(f"{n}\n{v}") and not (n == "core.fsmonitor" and v.lower() in ON_OR_OFF)):
        out += [(name, value) for value in ["", *users.get(name, [])]]
        if name.startswith("filter.") and not users.get(name):
            out.append((name.rpartition(".")[0] + ".required", "false"))
    return [*out, ("core.hooksPath", os.devnull)]


@_once
def _inner_projects(folder: Path | str, env: Mapping[str, str]) -> list[Path]:
    """Folders in the index that are projects of their own (submodules)."""
    got = subprocess.run([_program(), "ls-files", "-z", "--stage", "--full-name", ":/"], cwd=folder, env=env, capture_output=True, timeout=20)
    names = [os.fsdecode(line.split(b"\t", 1)[1]) for line in got.stdout.split(b"\0") if line.startswith(b"160000 ")]
    if not names:
        return []
    top = subprocess.run([_program(), "rev-parse", "--show-toplevel"], cwd=folder, env=env, capture_output=True, timeout=5)
    return [link for name in names if ((link := Path(os.fsdecode(top.stdout.rstrip(b"\n")), name)) / ".git").exists()]


def _with(env: dict[str, str], settings: list[tuple[str, str]]) -> dict[str, str]:
    if tree := dict(settings).get("core.worktree"):  # Git reads this one from the project only, but the variable counts more
        env["GIT_WORK_TREE"] = tree
    first = int(env.get("GIT_CONFIG_COUNT") or 0)
    for i, (name, value) in enumerate(settings, first):
        env[f"GIT_CONFIG_KEY_{i}"], env[f"GIT_CONFIG_VALUE_{i}"] = name, value
    env["GIT_CONFIG_COUNT"] = str(first + len(settings))
    return env


def _ordinary(folder: Path, depth: int = 0) -> bool:
    """Git looks into an inner project with the settings of that one, and what we set back does not reach there."""
    env = _env()
    if depth > 8 or len(_set_back(folder, env)) > 1:
        return False
    return all(_ordinary(inner, depth + 1) for inner in _inner_projects(folder, _with(env, [("core.hooksPath", os.devnull)])))


# What Git starts when it only shows something, if the settings name it. The second: to fetch what a partial clone lacks. A name between the dots can be empty.
_STARTS = re.compile(r"core\.(?:fsmonitor|alternaterefscommand)|diff\.(?:external|.*\.(?:textconv|command))|filter\..*\.(?:clean|smudge|process)|gpg\.(?:.+\.)?program")
_FETCHES = re.compile(r"core\.(?:sshcommand|gitproxy|askpass)|credential\..+|protocol\..+|remote\..+\.(?:uploadpack|vcs)")
_AT_ONCE = 8  # projects looked at side by side: 150 submodules one after the other took 9 s. Each look is three short calls of Git


def _starts_here(folder: Path) -> tuple[bool, list[Path]]:
    """Whether Git, typed here, can start something that this project brings along, and the projects inside it."""
    try:
        env = _env()
        names = [name for name, value in _set_back.now(folder, env) if not value]  # as they are now: a command can have set one a moment ago
        if any(_STARTS.fullmatch(n) for n in names):
            return True, []
        ask = lambda *a: subprocess.run([_program(), *a], cwd=folder, env=env, capture_output=True, timeout=5).stdout  # noqa: E731
        if any(_FETCHES.fullmatch(n) for n in names) and re.search(rb"promisor|extensions\.partialclone", ask("config", "--list", "--name-only")):
            return True, []
        hook = os.fsdecode(ask("rev-parse", "--git-path", "hooks/post-index-change").rstrip(b"\n"))  # `git status` writes its index anew, and then this one runs
        if hook and os.access(os.path.join(folder, hook), os.X_OK):
            return True, []
        return False, _inner_projects.now(folder, _with(env, [("core.hooksPath", os.devnull), ("core.fsmonitor", "")]))
    except (OSError, ValueError, subprocess.SubprocessError):
        return os.path.isdir(folder), []


def starts_programs(folder: Path | str) -> bool:
    """Whether `git diff` or `git status`, typed in this folder, can start a program that the project itself brings along, or one inside it."""
    seen: set[str] = set()  # each only once: links from one to the next would else be followed for ever
    now = [Path(folder)]
    with ThreadPoolExecutor(_AT_ONCE) as side_by_side:
        while now:
            new = {os.path.realpath(p): p for p in now}
            now = []
            for starts, inner in side_by_side.map(_starts_here, [p for real, p in new.items() if real not in seen]):
                if starts:
                    side_by_side.shutdown(wait=False, cancel_futures=True)
                    return True
                now += inner
            seen.update(new)
    return False


def run(folder: Path | str, *args: str, data: Optional[bytes] = None, env: Optional[Mapping[str, str]] = None, timeout: float = 10) -> subprocess.CompletedProcess[bytes]:
    """`git ARGS` in `folder`, whatever `returncode` says."""
    if args[0] not in COMMANDS:
        raise ValueError(f"git {args[0]} is not used here")
    asked = _env(env)
    changed = _set_back(folder, asked)
    asked = _with(asked, changed)
    quiet: list[str] = []
    if args[0] in ("diff", "show") and any(re.fullmatch(r"diff\.(external|.+\.(textconv|command))", name) for name, _ in changed):
        quiet = ["--no-ext-diff", "--no-textconv"]
    if args[0] in ("diff", "status") and not all(map(_ordinary, _inner_projects(folder, asked))):
        quiet.append("--ignore-submodules=dirty")  # says still whether its commit is another one
    return subprocess.run([_program(), args[0], *quiet, *args[1:]], cwd=folder, input=data, capture_output=True, timeout=timeout, env=asked)


def new(folder: Path | str, message: str, env: Mapping[str, str]) -> None:
    """Make `folder` a project of its own with all its files in a first commit."""
    subprocess.run([_program(), "init", "-q"], cwd=folder, env=_env(), capture_output=True, timeout=15)
    run(folder, "add", "-A", timeout=30)
    run(folder, "commit", "-q", "-m", message, env=env, timeout=30)


def ignored_paths(folder: Path | str) -> frozenset[str]:
    """Files and whole folders that Git ignores here. Empty when this is no usable Git checkout."""
    try:
        got = run(folder, "ls-files", "-z", "--others", "--ignored", "--exclude-standard", "--directory", timeout=5)
        got.check_returncode()
        out = got.stdout.decode("utf-8", errors="surrogateescape")
    except (OSError, subprocess.SubprocessError):
        return frozenset()
    paths = frozenset(p.rstrip("/") for p in out.split("\0") if p)
    return frozenset() if paths & {"", "."} else paths  # the workspace itself is ignored: hide nothing


def is_ignored(name: str, ignored: Collection[str]) -> bool:
    """Whether this name, or a folder that it is in, is one of `ignored`."""
    while name and ignored:
        if name in ignored:
            return True
        name = name.rpartition("/")[0]
    return False


def ignored_for(named: str, ignored: frozenset[str]) -> frozenset[str]:
    """What a search in the folder `named` leaves out. Whoever names a folder that Git ignores wants to look into it, so then nothing."""
    return frozenset() if is_ignored(named.strip("/ "), ignored) else ignored

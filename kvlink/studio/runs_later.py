"""Files that run by themselves later: when a folder is opened or entered, at a commit, at a push, or when a coding agent starts.

An agent writes in the whole project without asking, and Undo takes that back. For these files Undo can come too late: a text in
a foreign project can tell the agent to write one, and it runs before anybody has looked. So the agent asks for each text
that it wants to write there. What the person starts themselves (tests, `make`, `npm install`) is not here: nothing happens before they do so.

This holds in every project. The rules file of a project cannot switch it off, because it comes with the project.
"""
from __future__ import annotations

import contextlib
import os
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional

_FOLDERS = (
    # editors, when the folder is opened
    r"\.vscode", r"\.idea", r"\.zed", r"\.devcontainer",
    # git, at a commit
    r"\.husky", r"\.githooks",
    # the server, at a push
    r"\.(?:github|gitea|forgejo)/(?:workflows|actions)", r"\.circleci", r"\.gitlab/ci", r"\.woodpecker", r"\.buildkite", r"\.semaphore", r"\.tekton",
    # the desktop and the shell, for those who open their settings as a project
    r"\.config/(?:autostart|systemd|fish|kvdeck)", r"\.local/state/kvlink/local_servers", r"\.bashrc\.d",
)
# Coding agents, when they start: hooks, tools and servers. Their texts (*.md, *.mdc) steer an agent as CLAUDE.md does, and start nothing.
_AGENTS = (r"\.claude", r"\.cursor", r"\.codex", r"\.gemini", r"\.pi", r"\.opencode", r"\.kiro")
_FILES = (
    r"[^/]*\.code-workspace", r"\.exrc", r"\.nvimrc", r"\.nvim\.lua", r"\.dir-locals\.el",
    r"\.pre-commit-config\.yaml", r"\.?lefthook(?:-local)?\.(?:ya?ml|toml|json)",
    r"\.gitlab-ci\.yml", r"\.travis\.yml", r"azure-pipelines\.yml", r"bitbucket-pipelines\.yml", r"\.drone\.yml", r"\.woodpecker\.ya?ml", r"jenkinsfile",
    r"\.?appveyor\.yml",
    r"\.mcp\.json", r"opencode\.jsonc?", r"\.roo/mcp\.json", r"\.devin/hooks[^/]*\.json",
    r"\.(?:bashrc|bash_profile|bash_login|bash_logout|profile|zshrc|zshenv|zprofile|zlogin|zlogout|kshrc|inputrc)", r"\.?mise\.toml", r"\.envrc", r"\.gitconfig",
)
_THESE = re.compile(rf"(?:.*/)?(?:(?:{'|'.join(_FOLDERS)})(?:/.*)?|(?:{'|'.join(_AGENTS)})(?:/(?!.*\.mdc?\Z).*)?|(?:{'|'.join(_FILES)}))", re.S)

WHY = "It runs by itself later"


@lru_cache(maxsize=1 << 14)
def _runs_later(name: str) -> bool:
    return bool(_THESE.fullmatch(unicodedata.normalize("NFC", name).replace("\\", "/").strip("/").lower()))


def runs_later(names: Iterable[str]) -> bool:
    """By the name alone, also in capitals: some systems do not tell .VSCode from .vscode."""
    return any(map(_runs_later, names))


def hooks_folder(root: Path) -> Optional[str]:
    """The folder in the project that git runs its hooks from, if the settings of git name one (`core.hooksPath`). Not read: what they include.

    Asked for every write and every file that is looked at, so the settings are read again only if one of them changed."""
    top = str(root)
    while not os.path.lexists(os.path.join(top, ".git")):
        if top == (top := os.path.dirname(top)):
            return None
    home, own = os.path.expanduser("~"), os.path.join(top, ".git")
    if not os.path.isdir(own):  # a worktree or a submodule
        with contextlib.suppress(OSError):
            own = os.path.join(top, Path(own).read_text(encoding="utf-8", errors="replace").partition(":")[2].strip())
            own = os.path.join(own, Path(own, "commondir").read_text(encoding="utf-8", errors="replace").strip())
    settings = os.path.join(home, ".config/git/config"), os.path.join(home, ".gitconfig"), os.path.join(own, "config")  # the last one counts
    return _named_in(str(root), top, tuple((p, _changed(p)) for p in settings))


def _changed(path: str) -> tuple[int, ...]:
    try:
        st = os.stat(path)
    except OSError:
        return ()
    return st.st_mtime_ns, st.st_ctime_ns, st.st_size


@lru_cache(maxsize=64)
def _named_in(root: str, top: str, settings: tuple[tuple[str, tuple[int, ...]], ...]) -> Optional[str]:
    named = ""
    for path, there in settings:
        with contextlib.suppress(OSError):
            section = ""
            for m in _SETTING.finditer(Path(path).read_text(encoding="utf-8", errors="replace") if there else ""):
                section = m[1].lower() if m[1] else section
                named = re.split(r"\s[#;]", m[2])[0].strip().strip('"') if m[2] and section == "core" else named
    if not named:
        return None
    inside = os.path.relpath(os.path.realpath(os.path.join(top, os.path.expanduser(named))), root).replace(os.sep, "/")
    return None if inside.split("/")[0] in (".", "..") else inside


_SETTING = re.compile(r"^[ \t]*(?:\[\s*([\w.-]+[^\]\n]*)\]|hookspath[ \t]*=[ \t]*(.*))", re.I | re.M)

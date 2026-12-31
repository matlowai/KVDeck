"""Layer 1: Kernel-Enforced Guardrails Reference Monitor & Capability Policy Engine.

Security invariants enforced deterministically in Python before any listing,
reading, writing, KV extraction, or WebMCP dispatch:
  1. Deny-Wins Precedence: any matching `deny` rule overrides `rw`/`ro`/`confirm_write`,
     regardless of rule order.
  2. Tighten-Only Repo Policy: user-level security floor (`~/.config/kvlink/studio_floor.json`
     or built-in floor) sets minimum restrictions; workspace `.kvstudio/guardrails.json`
     may ONLY tighten rules (`rw -> confirm_write -> ro -> deny`, `auto -> confirm -> deny`),
     never loosen a floor `deny` or promote a restricted tool into `auto`.
  3. Audit Log Outside Workspace: append-only JSONL written to
     `~/.local/state/kvlink/studio_audit.jsonl` (configurable for tests) so workspace `ro`
     access can never leak denied paths.
  4. Canonical Path Resolution + Symlink / `O_NOFOLLOW` Safety: resolves via
     `Path.resolve(strict=False)` + containment check + `os.O_NOFOLLOW` on file open.
  5. Zero Existence Oracle: agent/untrusted reads return uniform NotFound for both
     missing and `deny`-blocked paths; listings silently strip denied paths.
  6. Human-Only Policy Mutation + Host/Origin/Content-Type CSRF Verification.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import hmac
import json
import os
import re
import secrets
import stat
import sys
import threading
import time
import difflib
import errno
import posixpath
import unicodedata
import urllib.parse
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Iterator, Mapping, Optional, Sequence

from kvlink.paths import owner_only
from kvlink.shown_name import shown_name
from kvlink.studio.cuts import state_folder
from kvlink.studio.file_tags import HeadReader, plain_tag, settled
from kvlink.studio.hidden_marks import HiddenMarks, beside
from kvlink.studio.old_defaults import RULES_VERSION, agent_writes, without_old_default, without_old_mcp_rule
from kvlink.studio.runs_later import WHY, hooks_folder, runs_later
from kvlink.switches import Switches

_ON_ITS_WAY = re.compile(r"\.kvstudio\.\d+\.[0-9a-f]{12}\.tmp$")  # see `StudioKernel._beside`


@dataclass(frozen=True)
class CallerView:
    """Immutable view-scoped security context for all kernel reads, graph queries, mounts, and prompts.

    Principal is ALWAYS derived server-side (never self-declared over HTTP).
    When `horizon_rank` is set (ordered-prefix cap), ONLY items with an explicit integer
    rank <= `horizon_rank` are visible (strictly fail-closed for unpositioned items).
    """

    principal: str = "agent"            # "human" | "agent" (NEVER self-declared over HTTP!)
    view_id: str = "agent"
    horizon_rank: Optional[int] = None  # Ordered-prefix cap; None = unbounded
    extra_deny_tags: tuple[str, ...] = ()
    strip_summaries: bool = False       # True for blind / capped views so Brick-0 omits synopses


DEFAULT_RANK_KEYS: tuple[str, ...] = (
    "order_rank",
    "revealed_at_rank",
    "rank",
    "sequence",
    "chapter",
)

FILE_MODE_RANK: dict[str, int] = {
    "rw": 0,
    "confirm_write": 1,
    "ro": 2,
    "deny": 3,
}

WEBMCP_TIER_RANK: dict[str, int] = {
    "auto": 0,
    "confirm": 1,
    "deny": 2,
}

MANDATORY_IMMUTABLE_PATHS: tuple[str, ...] = (
    ".kvstudio",
    ".kvstudio/**",
    ".kvstudio/guardrails.json",
    ".kvstudio/audit.jsonl",
    ".git",
    ".git/**",
)

RESERVED_WEBMCP_NAMESPACES: tuple[str, ...] = (
    "studio",
    "fs",
    "kernel",
    "guardrails",
    "kv",
    "catalog",
    "mem",
    "cockpit",
)

# Sandboxed iframe skins (built-in or external) are additionally blocked from claiming `ui.*`
# so they can never hijack host Code IDE / shell UI-piloting tools.
IFRAME_RESERVED_WEBMCP_NAMESPACES: tuple[str, ...] = (
    "ui",
    "kv",
    "studio",
    "fs",
    "kernel",
    "guardrails",
    "catalog",
    "mem",
    "cockpit",
)

# Only trusted built-in module skins (`trust_mode == "module"` & `source == "builtin"`)
# may register UI-scoped KV visual tools; kernel core tools own `catalog.query` & `kv.apply_ids`.
TRUSTED_BUILTIN_KV_UI_TOOLS: tuple[str, ...] = (
    "kv.highlight_pages",
)

MANDATORY_DENY_WEBMCP: tuple[str, ...] = (
    "studio.edit_guardrails",
    "studio.reveal_denied",
    "studio.set_horizon",
    "book.set_horizon",
    "kv.set_horizon",
    "fs.delete_outside_workspace",
)

# Hidden from models, in every folder and also in capitals. The person can open them, but for those that a rule below denies.
AGENT_HIDDEN: tuple[str, ...] = tuple(f"**/{name}" for name in (
    # what is in a folder that is named like a file with passwords; the files themselves are denied below
    ".env*/**", "*.pem/**", "*.key/**", ".env*", "*.pem", "*.key", ".npmrc", "secrets/**", ".git", ".git/**", ".kvstudio/**", ".kv_os/**",
    # files in which programs keep passwords and keys
    ".netrc", "_netrc", ".pypirc", ".git-credentials", ".pgpass", ".my.cnf", ".htpasswd", ".dockercfg", ".terraformrc",
    ".docker/config.json", ".kube/config", ".cargo/credentials*", ".gem/credentials", ".ssh/**", ".gnupg/**", ".config/gcloud/**",
    ".aws/credentials*", ".aws/config", ".aws/sso/**", ".aws/login/cache/**", ".aws/cli/cache/**",
    ".azure/accessTokens.json", ".azure/msal_token_cache*", ".azure/service_principal_entries.json", ".yarnrc.yml",
    ".aws/boto/cache/**", ".claude/.credentials.json", ".codex/auth.json", ".config/gh/hosts.yml",
    "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519", "*.p12", "*.pfx", "*.jks", "*.keystore", "*.kdbx", "*.ppk",
))
HIDDEN_BUT_ENV: tuple[str, ...] = tuple(p for p in AGENT_HIDDEN if p != "**/.env*")

# Of all these, what is no file with passwords but the inside of Git and of KVDeck. It stays when the person switches `hide_secret_files` off.
INNER_FOLDERS: tuple[str, ...] = tuple(p for p in AGENT_HIDDEN if re.match(r"\*\*/\.(?:git|kvstudio|kv_os)(?:/|$)", p))

# In `kvdeck chat` a person loads a file by naming it. Of our own patterns only these hold then too, for files and folders.
NOT_EVEN_BY_NAME: tuple[str, ...] = (".env", ".env.*", "*.pem", "*.key", ".npmrc", ".kvstudio", ".kv_os")
# What the chat hides from models when the person has set nothing. This is less than the studio hides (AGENT_HIDDEN), on
# purpose: here people work on their own code, and a folder `secrets/`, a `.envrc` or a note with `private: true` belongs to
# it. So only the files above, and those that hold nothing but keys or passwords. The rules, locks and tags that the person
# has set count here as they do there.
CHAT_HIDDEN: tuple[str, ...] = (*NOT_EVEN_BY_NAME,
    "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519", "*.ppk", "*.p12", "*.pfx", "*.jks", "*.keystore", "*.kdbx",
    ".netrc", "_netrc", ".pgpass", ".git-credentials", ".aws/credentials",
)
CHAT_INNER: tuple[str, ...] = (".kvstudio", ".kv_os")  # as INNER_FOLDERS

# User-level built-in security floor (workspace policy may ONLY tighten beyond this)
USUAL_SECRETS = frozenset({".env*", "**/.env*", "**/secrets/**", "**/*.pem", "**/*.key", ".npmrc", "**/.npmrc"})
DEFAULT_USER_SECURITY_FLOOR: dict[str, Any] = {
    "version": 1,
    "default_file_mode": "rw",
    "immutable_paths": list(MANDATORY_IMMUTABLE_PATHS),
    "rules": [
        {"pattern": ".env*", "mode": "deny", "reason": "Floor: secrets never enter agent view or GPU VRAM"},
        {"pattern": "**/.env*", "mode": "deny", "reason": "Floor: nested secrets never enter agent view or GPU VRAM"},
        {"pattern": "**/secrets/**", "mode": "deny", "reason": "Floor: private credentials"},
        {"pattern": "**/*.pem", "mode": "deny", "reason": "Floor: private key material"},
        {"pattern": "**/*.key", "mode": "deny", "reason": "Floor: private key material"},
        {"pattern": ".npmrc", "mode": "deny", "reason": "Floor: package registry credentials"},
        {"pattern": "**/.npmrc", "mode": "deny", "reason": "Floor: package registry credentials"},
        {"pattern": ".git", "mode": "deny", "reason": "Floor: git internal metadata"},
        {"pattern": ".git/**", "mode": "deny", "reason": "Floor: git internal metadata"},
        {"pattern": ".kvstudio", "mode": "deny", "reason": "Floor: Studio kernel metadata hidden from agents"},
        {"pattern": ".kvstudio/**", "mode": "deny", "reason": "Floor: Studio kernel metadata hidden from agents"},
        {"pattern": ".kv_os", "mode": "deny", "reason": "Floor: KV-OS extensions & runtime metadata hidden from agents"},
        {"pattern": ".kv_os/**", "mode": "deny", "reason": "Floor: KV-OS extensions & runtime metadata hidden from agents"},
        {"pattern": ".kvstudio/guardrails.json", "mode": "deny", "reason": "Floor: immutable policy file"},
    ],
    "deny_tags": ["secret", "private"],
    "webmcp_policy": {
        "default": "auto",
        "auto": [],
        "confirm": [
            "term.run_command",
            "ui.apply_edit",
            "book.reorder_scenes",
            "kv.evict_pinned",
            "kv.switch_lens",
            "kv_switch_lens",
            "kv_excise_range",
            "kv.apply_ids",
            "kv.offload_nvme",
            "kv.mount_subdoc",
            "cockpit.resolve_inbox",
            "cockpit.rate_media",
            "cockpit.reprioritize_item",
            "cockpit.mount_l0_brick",
            "cockpit.agent_bridge",
        ],
        "deny": list(MANDATORY_DENY_WEBMCP),
    },
}

DEFAULT_WORKSPACE_POLICY: dict[str, Any] = {
    "version": RULES_VERSION,
    "default_file_mode": "rw",  # agents write without asking, and Undo takes it back. See `runs_later` for what they ask about
    "immutable_paths": list(MANDATORY_IMMUTABLE_PATHS),
    "rules": [
        {"pattern": ".env*", "mode": "deny", "reason": "Secrets never enter agent view or GPU VRAM"},
        {"pattern": "**/.env*", "mode": "deny", "reason": "Nested secrets never enter agent view or GPU VRAM"},
        {"pattern": "**/secrets/**", "mode": "deny", "reason": "Private credentials"},
        {"pattern": "**/*.pem", "mode": "deny", "reason": "Private key material"},
        {"pattern": "**/*.key", "mode": "deny", "reason": "Private key material"},
        {"pattern": ".npmrc", "mode": "deny", "reason": "Registry credentials"},
        {"pattern": ".kvstudio", "mode": "deny", "reason": "Studio kernel metadata hidden from agents"},
        {"pattern": ".kvstudio/**", "mode": "deny", "reason": "Studio kernel metadata hidden from agents"},
        {"pattern": "notes/ending_spoilers/**", "mode": "deny", "reason": "Spoiler shield"},
        {"pattern": "migrations/**", "mode": "confirm_write", "reason": "Schema changes require approval"},
    ],
    "deny_tags": ["secret", "private", "spoiler_locked"],
    "horizon_rank": None,
    "locked_paths": [],
    "rank_overrides": {},
    "rank_keys": list(DEFAULT_RANK_KEYS),
    "lens_policy": {
        "agent_can_switch_lens": True,
        "locked_lenses": ["spoiler_free_beta"],
    },
    "webmcp_policy": {
        "default": "confirm",
        "auto": [
            "ui.open_file",
            "ui.highlight_lines",
            "ui.set_preview",
            "ui.scroll_to_entity",
            "kv.highlight_pages",
            "catalog.query",
            "mem.search",
            "kv.update_memory",
            "kv.commit_turn",
            "book.open_scene",
            "book.highlight_passage",
            "graph.focus_node",
            "graph.filter_kind",
            "book.toggle_corkboard",
            "book.focus_scene",
            "book.open_character_card",
            "book.add_margin_comment",
            "graph.focus_node",
            "graph.filter_kind",
            "list_workspace_files",
            "read_workspace_file",
            "kv_mount_file",
            "kv_evict_brick",
            "put_away",
            "cockpit.briefing",
            "cockpit.focus_view",
            "cockpit.list_inbox",
            "cockpit.inspect_media",
            "cockpit.list_queue",
            "cockpit.trace_retro",
        ],
        "confirm": [
            "ui.apply_edit",
            "book.reorder_scenes",
            "kv.evict_pinned",
            "kv.switch_lens",
            "kv_switch_lens",
            "kv_excise_range",
            "kv.apply_ids",
            "kv.offload_nvme",
            "kv.mount_subdoc",
            "cockpit.resolve_inbox",
            "cockpit.rate_media",
            "cockpit.reprioritize_item",
            "cockpit.mount_l0_brick",
            "cockpit.agent_bridge",
            "term.run_command",
        ],
        "deny": list(MANDATORY_DENY_WEBMCP),
    },
    "mcp_policy": {
        "default_tool_ttl_turns": 2,
    },
}


class AccessDeniedByGuardrail(PermissionError):
    """Raised when Layer 1 Guardrails block a filesystem, entity, or tool operation."""

    def __init__(self, target: str, reason: str, actor: str = "agent", mode: str = "deny") -> None:
        self.target = target
        self.reason = reason
        self.actor = actor
        self.mode = mode
        super().__init__(f"AccessDeniedByGuardrail({mode}): {shown_name(target)} — {reason}")


def canonical_args_sha256(arguments: Any) -> str:
    """Deterministic SHA-256 over canonical JSON tool arguments for approval binding."""
    encoded = json.dumps(arguments, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@lru_cache(maxsize=4096)  # depends on the text of the pattern alone; asked thousands of times per question
def _compile_glob(pattern: str) -> re.Pattern[str]:
    """Compile a POSIX glob pattern supporting `**`, `*`, `?` to a regex."""
    pat = pattern.strip().replace("\\", "/")
    if pat.startswith("./"):
        pat = pat[2:]
    pat = pat.lstrip("/")

    out: list[str] = ["^"]
    i = 0
    n = len(pat)
    while i < n:
        c = pat[i]
        if c == "*":
            if i + 1 < n and pat[i + 1] == "*":
                if i + 2 < n and pat[i + 2] == "/":
                    out.append("(?:.+/)?")
                    i += 3
                elif i > 0 and pat[i - 1] == "/":
                    out.append(".*")
                    i += 2
                else:
                    out.append(".*")
                    i += 2
            else:
                out.append("[^/]*")
                i += 1
        elif c == "?":
            out.append("[^/]")
            i += 1
        elif c == "[":
            j = i + 1
            if j < n and pat[j] in ("!", "^"):
                j += 1
            if j < n and pat[j] == "]":
                j += 1
            while j < n and pat[j] != "]":
                j += 1
            if j >= n:
                out.append(re.escape(c))
                i += 1
            else:
                stuff = re.sub(r"([\\\[&|~])", r"\\\1", pat[i + 1 : j])
                if stuff.startswith("!"):
                    stuff = "^" + stuff[1:]
                out.append(f"[{stuff}]")
                i = j + 1
        else:
            out.append(re.escape(c))
            i += 1
    try:
        return re.compile("".join(out) + r"\Z", re.DOTALL)  # a name can hold a line break
    except re.error:  # such as [z-a], which can only be meant as a name
        return re.compile(re.escape(pat) + r"\Z")


@lru_cache(maxsize=1 << 16)  # a name and a pattern: the answer never changes
def glob_match(rel_posix: str, pattern: str) -> bool:
    """Match a normalized workspace-relative POSIX path against a glob pattern."""
    # The same letter can be written in two ways: a file from a Mac has another form of "é" than one typed here.
    norm = unicodedata.normalize("NFC", rel_posix).replace("\\", "/").strip("/")
    pat = unicodedata.normalize("NFC", pattern).strip().replace("\\", "/").strip("/")
    if not pat:
        return False
    if _compile_glob(pat).match(norm):
        return True
    if pat.endswith("/**") and norm == pat[:-3]:
        return True
    return False


@lru_cache(maxsize=256)
def _all_as_one(patterns: tuple[str, ...]) -> re.Pattern[str]:
    """One pattern that fits what any of these fits by `glob_match`, so that a file is asked about once and not 57 times."""
    plain = [p for p in (unicodedata.normalize("NFC", p).strip().replace("\\", "/").strip("/") for p in patterns) if p]
    either = [f"(?s:{_compile_glob(p).pattern})" for p in plain] + [re.escape(p[:-3]) + r"\Z" for p in plain if p.endswith("/**")]
    return re.compile("|".join(either) or "(?!)")


@lru_cache(maxsize=1 << 17)  # more than two questions for each file of a large project, or a list throws out what the next one needs
def fits_any(rel_posix: str, patterns: tuple[str, ...]) -> bool:
    return _all_as_one(patterns).match(unicodedata.normalize("NFC", rel_posix).replace("\\", "/").strip("/")) is not None


# `.env.example` and the like say which settings there are, without the secrets. They are made to be read, so our own
# patterns for `.env` do not count for them. What the person has written counts.
ENV_TEMPLATE = re.compile(r"(.*/)?\.env\.(example|sample|template|dist)", re.I)
ENV_PATTERNS = frozenset({".env*", "**/.env*"})


@lru_cache(maxsize=1 << 17)
def in_our_list(rel_posix: str) -> bool:
    """Whether our own list for agents hides this name."""
    return fits_any(rel_posix.lower(), HIDDEN_BUT_ENV if ENV_TEMPLATE.fullmatch(rel_posix) else AGENT_HIDDEN)


def is_secret_file(rel_posix: str) -> bool:
    """Whether this name is one that usually holds passwords or keys. The one place that knows; whether they are hidden says `hide_secret_files`."""
    name = plain_path(rel_posix)
    return in_our_list(name) and not fits_any(name.lower(), INNER_FOLDERS)


def goes_by_name(names: Sequence[str]) -> str:
    """What the button that shows a hidden file does, for the person: on another Git branch, another file can have this name."""
    if len(names) == 1:
        return f"Show it goes by the name: models may then see whatever is called {shown_name(names[0])}."
    return "Show them goes by the names: models may then see whatever is called so."


def _is_shipped_deny(rule: Mapping[str, Any]) -> bool:
    return rule.get("mode") == "deny" and (rule in DEFAULT_USER_SECURITY_FLOOR["rules"] or rule in DEFAULT_WORKSPACE_POLICY["rules"])


_NOTHING: Mapping[str, Any] = {}


@lru_cache(maxsize=8)
def _one_pattern(names: tuple[str, ...]) -> re.Pattern[str]:
    return re.compile("|".join(f"(?:{_compile_glob(p).pattern})" for n in names for p in (f"**/{n}", f"**/{n}/**")))


def _named_like(rel_posix: str, names: tuple[str, ...]) -> str:
    """The first of these names that a file has, or a folder that it is in."""
    if not _one_pattern(names).match(rel_posix) or ENV_TEMPLATE.fullmatch(rel_posix):
        return ""
    return next((n for n in names if glob_match(rel_posix, f"**/{n}") or glob_match(rel_posix, f"**/{n}/**")), "")


class OwnRules:
    """What the person has set, without what we ship, and the answers for files that were asked about since."""

    def __init__(self, blind: bool, sets: list[tuple[list[dict[str, Any]], str]], hidden: HiddenNames, tags: frozenset[str], immutable: tuple[str, ...]) -> None:
        self.blind = blind
        self.sets = sets
        self.hidden = hidden
        self.tags = tags
        self.immutable = immutable
        self.answers: dict[str, tuple[tuple[int, ...], bool]] = {}  # path as given -> (size, times and number of the file, hidden)


def _without_env(rules: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    ours = [*DEFAULT_USER_SECURITY_FLOOR["rules"], *DEFAULT_WORKSPACE_POLICY["rules"]]
    return [r for r in rules if not (r.get("pattern") in ENV_PATTERNS and r in ours)]


# For models a deny rule covers everything in a folder of that name, for the person only what the pattern says. Studio's own
# rules of this form are for files; what is in folders of such names is in AGENT_HIDDEN.
FILES_ONLY = frozenset({".env*", "**/.env*", "**/*.pem", "**/*.key", ".npmrc", "**/.npmrc"})


class HiddenNames:
    """Locks and deny rules as models meet them, made ready once and not for every file.

    A name means the file, or everything in the folder. Brackets in it can also be just brackets (`app/[id]`). A name that
    leads through a link means what the link leads to, and a second name (hard link) of a locked file is locked too. So are
    the backups that programs lay beside it. `follow`: whether a file is a hidden one that got another name. `shown`: files
    and folders that the person has opened. For them neither of these two counts, unless `follow` is asked about them with
    True and says that another hidden file has taken their place.
    """

    def __init__(self, root: Path, patterns: Iterable[str], follow: Callable[[str, bool, Optional[os.stat_result]], bool] = lambda *a: False, shown: Iterable[str] = ()) -> None:
        self.root = str(root)
        self._follow, self.shown = follow, frozenset(shown)
        self.names: set[str] = set()
        self.globs: list[re.Pattern[str]] = []
        self.files: set[tuple[int, int]] = set()
        self._named: dict[str, bool] = {}
        self._beside: dict[str, bool] = {}
        self._looked_at = time.time_ns()
        self._looked_in: dict[str, Any] = {}  # folders that were passed on the way: a link made or changed later shows there
        for pattern in dict.fromkeys(patterns):
            name = plain_path(pattern)
            if not name:
                continue
            for one in {name, self._behind_links(name)}:
                self.names |= {one, one.removesuffix("/**")}
                if re.search(r"[*?\[]", one):
                    self.globs += {_compile_glob(one), _compile_glob(one.replace("[", "[[]"))}

    @staticmethod
    def _stamp(folder: str) -> Any:
        try:
            st = os.stat(folder)
            return st.st_mtime_ns, st.st_ino, st.st_dev
        except (OSError, ValueError):
            return None

    def _behind_links(self, name: str) -> str:
        here, rest, links = self.root, name.split("/"), 0
        while rest:
            self._looked_in.setdefault(here, self._stamp(here))
            step = os.path.join(here, rest[0])
            try:
                st = os.lstat(step)
                if stat.S_ISLNK(st.st_mode):
                    target, links = os.path.normpath(os.path.join(here, os.readlink(step))), links + 1
                    if links > 40 or not (target + "/").startswith(self.root + "/"):
                        break  # a circle, or out of the project, where models see nothing
                    here, rest = self.root, [p for p in target[len(self.root):].split("/") if p] + rest[1:]
                    continue
            except (OSError, ValueError):
                break  # not there, or from here on a pattern
            here = step
            del rest[0]
            if not rest and stat.S_ISREG(st.st_mode):
                self.files.add((st.st_dev, st.st_ino))
        return "/".join([*(p for p in here[len(self.root):].split("/") if p), *rest])

    def still_right(self) -> bool:
        for folder, was in self._looked_in.items():
            if self._stamp(folder) != was or was is not None and not settled(was[0], self._looked_at):
                return False
        return True

    def _by_name(self, rel_posix: str) -> bool:
        """The part of the answer that nothing on disk can change. New rules make a new object, so it is worked out once."""
        known = self._named.get(rel_posix)
        if known is None:
            parts = plain_path(rel_posix).split("/")
            names = ["/".join(parts[:n]) for n in range(len(parts), 0, -1)]
            known = any(name in self.names or any(g.match(name) for g in self.globs) for name in names)
            if len(self._named) >= 1 << 16:
                self._named.clear()
            self._named[rel_posix] = known
        return known

    def _by_name_beside(self, rel_posix: str) -> bool:
        known = self._beside.get(rel_posix)
        if known is None:
            first = beside(rel_posix)
            known = bool(first) and self._by_name(first)
            if len(self._beside) >= 1 << 16:
                self._beside.clear()
            self._beside[rel_posix] = known
        return known

    def __contains__(self, rel_posix: str) -> bool:
        return self.hides(rel_posix)

    def hides(self, rel_posix: str, st: Optional[os.stat_result] = None) -> bool:
        """`st`: how the file is, if the caller has just looked. A look at each file is most of what this takes."""
        if self._by_name(rel_posix):
            return True
        if self.files:
            with contextlib.suppress(OSError, ValueError):
                st = st or os.stat(os.path.join(self.root, rel_posix))
                if (st.st_dev, st.st_ino) in self.files:
                    return True
        if self.shown and any(up in self.shown for name in (plain_path(rel_posix),) for up in (name, beside(name), *(p.as_posix() for p in Path(name).parents))):
            return self._follow(rel_posix, True, st)
        return self._by_name_beside(rel_posix) or self._follow(rel_posix, False, st)


def _no_link_in(path: str) -> bool:
    """Whether this is the real path of something that exists, asked of the system anew each time and in one go. `realpath`
    looks at every folder from the root down, 12 looks for a file that lies deep. False: nobody knows, ask `realpath`.

    The file is not read (O_PATH). The system names what it has opened, and only the same name, letter for letter, counts.
    """
    if not hasattr(os, "O_PATH"):
        return False
    try:
        fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
    except (OSError, ValueError):
        return False
    try:
        return os.readlink(f"/proc/self/fd/{fd}") == path
    except OSError:
        return False
    finally:
        os.close(fd)


def is_no_file(path: Path) -> bool:
    """A pipe, a socket or a device. Opening a pipe waits until another program writes into it, perhaps for ever."""
    try:
        mode = os.stat(path).st_mode
    except (OSError, ValueError):
        return False
    return not (stat.S_ISREG(mode) or stat.S_ISDIR(mode))


def plain_path(path: str) -> str:
    """One way to write a path or pattern in the project: no `./`, `//` or `/.`, and letters such as "é" in one form."""
    path = unicodedata.normalize("NFC", str(path)).strip().replace("\\", "/").removeprefix("file://")
    path = posixpath.normpath(path.strip("/") or ".")
    return "" if path == "." else path


KNOWN_KEYS = frozenset((
    "version", "default_file_mode", "rules", "deny_tags", "horizon_rank", "locked_paths", "rank_overrides", "entity_ranks", "rank_keys",
    "lens_policy", "webmcp_policy", "mcp_policy", "immutable_paths", "deny_paths", "followed", "shown_paths", "switches",
))
# Written by KVDeck and not by hand. `followed`: a hidden file that another program renamed -> the name in the rule. The new name
# is in `locked_paths` too. `shown_paths`: files that the person has opened with "Show it". They are not followed.
FOUND_KEYS = ("locked_paths", "followed", "shown_paths")


def _as_list(value: Any, name: str) -> list[Any]:
    """One word, or one rule, where a list belongs is a list of one. Anything else is a mistake that must not go unnoticed."""
    if value is None:
        return []
    if isinstance(value, (str, Mapping)):
        return [value]
    if isinstance(value, list):
        return value
    raise ValueError(f"{name} has to be a list")


def _meant(key: Any) -> str:
    """The key that somebody meant who wrote this one, or nothing. A leading `_` and `locked_paths_note` are for notes."""
    word = str(key).strip().lower().replace("-", "_")
    if key in KNOWN_KEYS or word.startswith("_") or any(word.startswith(k + "_") for k in KNOWN_KEYS):
        return ""
    return next(iter(difflib.get_close_matches(word, KNOWN_KEYS, n=1, cutoff=0.8)), "")


def _checked(raw: Any) -> dict[str, Any]:
    """Rules from a file, or an error that says what is wrong with them."""
    if not isinstance(raw, dict):
        raise ValueError("it has to be an object in braces")
    for key in raw:  # a rule that is not understood must not be left out without a word
        if meant := _meant(key):
            if meant not in raw:
                raise ValueError(f"{key!r} is not known, it has to be {meant!r}")
    out = {k: v for k, v in raw.items() if v is not None}
    for key in ("lens_policy", "webmcp_policy", "mcp_policy", "rank_overrides", "entity_ranks", "followed", "switches"):
        if not isinstance(out.get(key, {}), Mapping):
            raise ValueError(f"{key} has to be an object in braces")
    if "webmcp_policy" in out:
        tools = out["webmcp_policy"] = dict(out["webmcp_policy"])
        for key in ("auto", "confirm", "deny"):
            if key in tools:
                tools[key] = _as_list(tools[key], f"{key} in webmcp_policy")
    if "deny_paths" in out:  # the name in the first design of Studio
        paths = _as_list(out.pop("deny_paths"), "deny_paths")
        out["rules"] = [*_as_list(out.get("rules"), "rules"), *({"pattern": p, "mode": "deny"} for p in paths)]
    for key in ("rules", "locked_paths", "deny_tags", "immutable_paths", "shown_paths"):
        if key in out:
            out[key] = _as_list(out[key], key)
    for key in ("locked_paths", "deny_tags", "immutable_paths", "shown_paths"):
        for one in out.get(key, []):
            if not isinstance(one, str):
                raise ValueError(f"{key} has to be a list of words in quotes, and this is none: {json.dumps(one)[:80]}")
    for one in out.get("rules", []):
        if not isinstance(one, Mapping) or not str(one.get("pattern") or "").strip() or one.get("mode") not in FILE_MODE_RANK:
            raise ValueError(f"a rule needs a pattern and a mode ({', '.join(FILE_MODE_RANK)}): {one}")
    return out


def _coerce_rank(value: Any) -> Optional[int]:
    try:
        return None if value in (None, "") else int(value)
    except (TypeError, ValueError):
        return None


def _more_restrictive_file_mode(a: str, b: str) -> str:
    ra = FILE_MODE_RANK.get(a, 3)
    rb = FILE_MODE_RANK.get(b, 3)
    return a if ra >= rb else b


def _more_restrictive_webmcp_tier(a: str, b: str) -> str:
    ra = WEBMCP_TIER_RANK.get(a, 2)
    rb = WEBMCP_TIER_RANK.get(b, 2)
    return a if ra >= rb else b


def _eval_rule_set_mode(candidates: Sequence[str], rules: Sequence[dict[str, Any]], default_mode: str) -> tuple[str, str]:
    """Evaluate a single policy's rules with strict deny-wins precedence."""
    return _ready_rules(_rows(rules), default_mode)(tuple(candidates))


def _rows(rules: Iterable[Mapping[str, Any]]) -> tuple[tuple[str, str, str], ...]:
    return tuple([(str(r.get("mode") or ""), str(r.get("pattern") or ""), str(r.get("reason") or "")) for r in rules])


@lru_cache(maxsize=16)
def _ready_rules(rows: tuple[tuple[str, str, str], ...], default_mode: str) -> Callable[[tuple[str, ...]], tuple[str, str]]:
    """The answers of these rules for names. They depend on nothing but the words of the rules, which are compared each time."""

    @lru_cache(maxsize=1 << 14)
    def answer(candidates: tuple[str, ...]) -> tuple[str, str]:
        # Pass 1: Deny ALWAYS wins regardless of rule order
        for mode, pat, reason in rows:
            if mode == "deny" and any(glob_match(rel, pat) for rel in candidates):
                return "deny", reason or f"Matched deny rule '{pat}'"

        # Pass 2: Non-deny rules (most restrictive match if multiple, or last specific rule)
        matched_mode: Optional[str] = None
        matched_reason = ""
        for mode, pat, reason in rows:
            if mode in FILE_MODE_RANK and mode != "deny" and any(glob_match(rel, pat) for rel in candidates):
                matched_mode, matched_reason = mode, reason or f"Matched rule '{pat}' ({mode})"

        eff = matched_mode or (default_mode if default_mode in FILE_MODE_RANK else "ro")
        return eff, matched_reason or f"Default mode ({eff})"

    return answer


def _eval_webmcp_policy(tool_name: str, wpol: Mapping[str, Any]) -> str:
    deny_set = set(wpol.get("deny") or [])
    confirm_set = set(wpol.get("confirm") or [])
    auto_set = set(wpol.get("auto") or [])
    default_tier = str(wpol.get("default") or "confirm")

    if tool_name in deny_set:
        return "deny"
    # Namespace wildcard support like `studio.*`
    for dpat in deny_set:
        if dpat.endswith(".*") and tool_name.startswith(dpat[:-1]):
            return "deny"
    if tool_name in confirm_set:
        return "confirm"
    if tool_name in auto_set:
        return "auto"
    return default_tier if default_tier in WEBMCP_TIER_RANK else "confirm"


def evaluate_structured_curator_rule(rule: Mapping[str, Any], entity: Mapping[str, Any]) -> Optional[str]:
    """Safely evaluate structured JSON curator predicates (NEVER uses `eval()`)."""
    if not isinstance(rule, Mapping):
        return None
    action = str(rule.get("action") or "").strip()
    if not action:
        return None
    if "kind" in rule and str(entity.get("kind") or "") != str(rule["kind"]):
        return None
    if "tier" in rule and str(entity.get("tier") or entity.get("tier_hint") or "") != str(rule["tier"]):
        return None
    if "pinned" in rule and bool(entity.get("pinned", False)) != bool(rule["pinned"]):
        return None
    if "min_age_turns" in rule:
        if int(entity.get("age_turns", 0)) < int(rule["min_age_turns"]):
            return None
    if "has_tag" in rule:
        tags = set(str(t) for t in (entity.get("tags") or []))
        if str(rule["has_tag"]) not in tags:
            return None
    return action


class GuardrailsEngine:
    """Kernel-enforced reference monitor with tighten-only floor and external audit log."""

    def __init__(
        self,
        workspace_root: Path | str,
        human_token: Optional[str] = None,
        policy: Optional[dict[str, Any]] = None,
        floor_path: Optional[Path | str] = None,
        audit_path: Optional[Path | str] = None,
        extra_allowed_hosts: Sequence[str] = (),
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve(strict=False)
        self.extra_allowed_hosts: tuple[str, ...] = tuple(
            str(h).strip().lower() for h in extra_allowed_hosts if str(h).strip()
        )
        self.kvstudio_dir = self.workspace_root / ".kvstudio"
        self.policy_path = self.kvstudio_dir / "guardrails.json"
        self.floor_path = (
            Path(floor_path)
            if floor_path is not None
            else (Path.home() / ".config" / "kvlink" / "studio_floor.json")
        )
        # Audit log stored OUTSIDE workspace so workspace `ro` can never expose denied paths
        self.audit_path = (
            Path(audit_path)
            if audit_path is not None
            else (Path.home() / ".local" / "state" / "kvlink" / "studio_audit.jsonl")
        )
        if self.audit_path.exists():
            owner_only(self.audit_path)  # it holds commands, and older ones made it readable for everybody
        # What the person has switched on and off. The folder's own wishes count only where they are stricter.
        self.switches = Switches(self.workspace_root, state_folder(self.audit_path), lambda: (self._on_disk.get(str(self.policy_path)) or {}).get("switches"))
        self.human_token = secrets.token_urlsafe(32) if human_token is None else str(human_token).strip()
        self._lock = threading.RLock()
        self._pass = threading.local()  # see `one_look`
        self._damaged: dict[str, str] = {}  # rules files that cannot be read, with the reason
        self._odd: dict[str, str] = {}  # rules files with a key that is not known, but looks like one
        self._accepted: dict[str, dict[str, Any]] = {}  # what stood in each file when its rules were taken over as a whole
        self._on_disk: dict[str, dict[str, Any]] = {}
        self._read_at: dict[str, Any] = {}
        self._read_well: set[str] = set()  # rules files that this Studio has read, or that did not exist
        self._also: list[tuple[list[dict[str, Any]], str]] = []  # rules and default of files that were written by hand meanwhile
        self._hidden: Optional[HiddenNames] = None
        self._hidden_from: tuple[Any, ...] = ()
        self._heads = HeadReader()
        self._own: Optional[OwnRules] = None
        self._own_from: tuple[Any, ...] = ()
        self._marks = HiddenMarks(self.workspace_root, state_folder(self.audit_path))
        self._names_checked = 0.0
        self._not_written = ""
        self.old_default = False  # the rules file still holds the read-only setting that KVDeck shipped once
        self._lost: set[str] = set()  # names in the rules that fitted no file while all files were asked about
        self.kept_copy: Optional[Path] = None  # of a damaged rules file that was replaced by saving in Studio
        self._floor: dict[str, Any] = self._load_floor()
        self._policy: dict[str, Any] = self._normalize_workspace_policy(
            policy if policy is not None else self._load_workspace_policy_from_disk()
        )
        self._well_read()
        self._hidden_now()  # what is hidden by name is known from the start on, not from the first question
        self._marks.tidy(self.policy_path)

    def _well_read(self) -> None:
        self._read_well |= {str(p) for p in (self.floor_path, self.policy_path)} - set(self._damaged)
        self._accepted = {n: copy.deepcopy(r) for n, r in self._on_disk.items()}

    def _load_floor(self) -> dict[str, Any]:
        return self._as_floor(self._read_rules(self.floor_path))

    @staticmethod
    def _as_floor(user_floor: Optional[dict[str, Any]]) -> dict[str, Any]:
        floor = copy.deepcopy(DEFAULT_USER_SECURITY_FLOOR)
        if user_floor is not None:
            if user_floor.get("default_file_mode") in FILE_MODE_RANK:
                floor["default_file_mode"] = _more_restrictive_file_mode(
                    floor["default_file_mode"], user_floor["default_file_mode"]
                )
            if isinstance(user_floor.get("rules"), list):
                floor["rules"].extend(user_floor["rules"])
            if isinstance(user_floor.get("deny_tags"), list):
                for t in user_floor["deny_tags"]:
                    if t not in floor["deny_tags"]:
                        floor["deny_tags"].append(str(t))
            if isinstance(user_floor.get("immutable_paths"), list):
                for ip in user_floor["immutable_paths"]:
                    if ip not in floor["immutable_paths"]:
                        floor["immutable_paths"].append(str(ip))
            if isinstance(user_floor.get("webmcp_policy"), dict):
                uw = user_floor["webmcp_policy"]
                for b in ("confirm", "deny"):
                    for tn in uw.get(b) or []:
                        if tn not in floor["webmcp_policy"][b]:
                            floor["webmcp_policy"][b].append(str(tn))
        for req in MANDATORY_IMMUTABLE_PATHS:
            if req not in floor["immutable_paths"]:
                floor["immutable_paths"].append(req)
        for tn in MANDATORY_DENY_WEBMCP:
            if tn not in floor["webmcp_policy"]["deny"]:
                floor["webmcp_policy"]["deny"].append(tn)
        return floor

    def _load_workspace_policy_from_disk(self) -> dict[str, Any]:
        raw = self._read_rules(self.policy_path)
        return {} if raw is None else raw

    @staticmethod
    def _stamp(path: Path) -> Optional[tuple[int, ...]]:
        try:
            st = os.stat(path)
            return st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino
        except OSError:
            return None

    def _note_read(self, path: Path) -> None:
        looked, stamp = time.time_ns(), self._stamp(path)
        self._read_at[str(path)] = (stamp, stamp is None or settled(max(stamp[:2]), looked))

    def _read_rules(self, path: Path) -> Optional[dict[str, Any]]:
        """The rules in a file; None if there is no file, or if it is damaged. Then `damage` says so."""
        name = str(path)
        self._note_read(path)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            slips = {k: m for k in raw if (m := _meant(k)) and m not in raw} if isinstance(raw, dict) else {}
            rules = _checked({k: v for k, v in raw.items() if k not in slips} if slips else raw)
            if path == self.policy_path:
                rules, self.old_default = without_old_default(rules)
            self._odd[name] = " ".join(f"{path} says {k!r}. That is not known and has no effect. Is it meant to be {m!r}?" for k, m in slips.items())
        except FileNotFoundError:
            self._odd.pop(name, None)
            if name in self._damaged and name not in self._read_well:  # what stood in it was never known, so taking it away repairs nothing
                self._damaged[name] = f"{path} was damaged and is gone now"
                return None
            rules = None
        except (OSError, ValueError, RecursionError) as why:
            self._damaged[name] = f"{path} cannot be read: {why}"
            self.record_audit("guardrails_damaged", "kernel", name, "deny", str(why))
            return None
        self._damaged.pop(name, None)
        self._on_disk[name] = rules or {}
        if rules is not None and (others := sorted(str(k) for k in set(rules) - KNOWN_KEYS if not str(k).startswith("_"))):
            print(f"[kvlink-studio] {path}: not known and without effect: {', '.join(others)}", file=sys.stderr, flush=True)
        return rules

    def damage(self) -> str:
        """Why models get nothing at the moment, or nothing."""
        with self._lock:
            self._look_again()
            if not self._damaged:
                return ""
            what = "are damaged, so models see no files" if self._blind() else "cannot be read as they are now, so those from before go on"
            return f"The rules for what models may see {what}. " + "; ".join(self._damaged.values())

    def _blind(self) -> bool:
        """A rules file is damaged and was never read since the start: nobody knows what it hides."""
        return bool(set(self._damaged) - self._read_well)

    def odd_words(self) -> str:
        with self._lock:
            return " ".join(filter(None, self._odd.values()))

    def _loosened(self) -> list[str]:
        """What a rules file hid when it was taken over, and does not hide any more."""
        out = []
        for name, before in self._accepted.items():
            now = self._on_disk.get(name) or {}
            if name in self._damaged or now == before:
                continue
            ours = before.get("followed") or {}  # such a name can go with a branch, and the file is followed again
            out += [str(p) for p in before.get("locked_paths") or [] if p not in (now.get("locked_paths") or []) and p not in ours]
            left = [r.get("pattern") for r in now.get("rules") or [] if r.get("mode") == "deny"]
            out += [str(r.get("pattern")) for r in before.get("rules") or [] if r.get("mode") == "deny" and r.get("pattern") not in left]
            out += [f"tag {t}" for t in before.get("deny_tags") or [] if t not in (now.get("deny_tags") or [])]
        return list(dict.fromkeys(out))

    def looser_on_disk(self) -> str:
        """One line for the person, who can take it over with a click. A program that writes the file cannot."""
        with self._lock:
            self._look_again()
            gone = self._loosened()
        return f"The rules file on disk does not hide this any more: {', '.join(gone[:3])}{f' and {len(gone) - 3} more' if len(gone) > 3 else ''}. In Studio it is still hidden." if gone else ""

    def take_over_files(self) -> None:
        """The rules files count as they are on disk. Callers make sure that it is the person who asks."""
        with self._lock:
            self._look_again()
            if self._damaged:
                raise ValueError(self.damage())
            self._floor = self._as_floor(self._on_disk.get(str(self.floor_path)) or None)
            self._policy = self._normalize_workspace_policy(self._on_disk.get(str(self.policy_path)) or {})
            self._also, self._hidden = [], None
            self._accepted = {n: copy.deepcopy(r) for n, r in self._on_disk.items()}
            self._marks.keep_only(self._names_to_follow())
        self.record_audit("guardrails_update", "human", ".kvstudio/guardrails.json", "allow", "Rules on disk taken over")

    def add_hiding(self, raw: Mapping[str, Any]) -> None:
        """What these rules hide is hidden from now on. What they allow does not count."""
        raw = _checked(dict(raw))
        with self._lock:
            for key, value in (
                ("rules", [r for r in raw.get("rules", []) if r.get("mode") == "deny"]), ("deny_tags", raw.get("deny_tags", [])),
                ("locked_paths", self._clean_locks(raw.get("locked_paths", []))), ("immutable_paths", raw.get("immutable_paths", [])),
            ):
                old = self._policy.get(key) or []
                self._policy[key] = [*old, *(v for v in value if v not in old)]
            if raw.get("followed"):
                self._policy["followed"] = {**raw["followed"], **(self._policy.get("followed") or {})}

    def _tighten(self, raw: Mapping[str, Any], default: str) -> None:
        """From now on both hold, the rules so far and these: of each the one that allows less."""
        self.add_hiding(raw)
        now = (copy.deepcopy(list(raw.get("rules") or [])), str(raw.get("default_file_mode") or default))
        if now not in self._also:
            self._also.append(now)
        old, new = _coerce_rank(self._policy.get("horizon_rank")), _coerce_rank(raw.get("horizon_rank"))
        self._policy["horizon_rank"] = min((h for h in (old, new) if h is not None), default=None)
        ranks = self._policy.get("rank_overrides") or {}
        for name, rank in self._normalize_workspace_policy(dict(raw))["rank_overrides"].items():
            if name in ranks:  # a file without a number here has one in its head perhaps, and that one goes on
                ranks[name] = max(ranks[name], rank)
        for key in ("deny", "confirm"):
            tools = self._policy.setdefault("webmcp_policy", {})
            more = (raw.get("webmcp_policy") or {}).get(key) or []
            tools[key] = [*(tools.get(key) or []), *(t for t in more if t not in (tools.get(key) or []))]

    @contextlib.contextmanager
    def one_look(self) -> Iterator[None]:
        """Every file that this thread asks about in the block is judged by the rules as they are at its beginning.

        For a loop over files: the rules are read and made ready once and not for every file, as if all files were asked about
        at one moment. Only the rules, never an answer about a file, and nothing is kept after the block. So nothing that takes
        long, or that sends anything, may stand in it.
        """
        if getattr(self._pass, "seen", None) is not None:
            yield
            return
        self._pass.seen = {}
        try:
            yield
        finally:
            self._pass.seen = None

    def _once(self, what: Any, make: Callable[[], Any]) -> Any:
        seen = getattr(self._pass, "seen", None)
        if seen is None:
            return make()
        if what not in seen:
            seen[what] = make()
        return seen[what]

    def _look_again(self) -> None:
        """Somebody wrote a rules file by hand. Where it allows less, it counts at once. Where it allows more, it counts after
        the next start, or when the rules are saved in Studio: a program must not be able to open a file by writing here.

        Only a file that could not be read since the start counts as a whole as soon as it is repaired.
        """
        for path in (self.floor_path, self.policy_path):
            if self._read_at.get(str(path)) == (self._stamp(path), True):
                continue
            before_it = self._on_disk.get(str(path)) or {}
            raw = self._read_rules(path)
            if str(path) in self._damaged or raw is None:
                continue
            first = str(path) not in self._read_well
            self._read_well.add(str(path))
            if first or not self._loosened():
                self._accepted[str(path)] = copy.deepcopy(raw)
            if path == self.floor_path:
                if first:
                    self._floor = self._as_floor(raw)
                self._tighten({"default_file_mode": self._as_floor(raw)["default_file_mode"], **{k: v for k, v in raw.items() if k != "default_file_mode"}}, "rw")
            elif first:
                before, self._policy = self._policy, self._normalize_workspace_policy(raw)
                self.add_hiding({k: before.get(k) or [] for k in ("rules", "deny_tags", "locked_paths", "immutable_paths")})
            elif all(raw.get(k) == before_it.get(k) for k in {*raw, *before_it} - set(FOUND_KEYS)):  # a file was followed
                self.add_hiding({k: raw[k] for k in FOUND_KEYS if k in raw})
            else:
                self._tighten(raw, str(DEFAULT_WORKSPACE_POLICY["default_file_mode"]))

    @staticmethod
    def _clean_locks(raw: Any) -> list[str]:
        return [p for p in map(plain_path, _as_list(raw, "locked_paths")) if p]

    def denied_tags(self) -> list[str]:
        return list(self._once("tags", self._denied_tags_now))

    def _denied_tags_now(self) -> list[str]:
        with self._lock:
            self._look_again()
            return [str(t) for t in (*(self._floor.get("deny_tags") or []), *(self._policy.get("deny_tags") or []))]

    def _normalize_workspace_policy(self, raw: dict[str, Any]) -> dict[str, Any]:
        merged = copy.deepcopy(DEFAULT_WORKSPACE_POLICY)
        raw, old = without_old_default(without_old_mcp_rule(_checked(raw)))
        if self.workspace_root == Path.home() or self.workspace_root in Path.home().parents:
            merged["default_file_mode"] = "ro"  # everything that the person has is no project
            if old or self.old_default:
                raw.pop("default_file_mode", None)
        for key in (
            "version",
            "default_file_mode",
            "rules",
            "deny_tags",
            "horizon_rank",
            "locked_paths",
            "rank_overrides",
            "rank_keys",
            "lens_policy",
            "webmcp_policy",
            "mcp_policy",
        ):
            if key in raw:
                if isinstance(merged.get(key), dict) and isinstance(raw[key], dict):
                    merged[key].update(raw[key])
                else:
                    merged[key] = copy.deepcopy(raw[key])

        if raw.get("switches"):
            merged["switches"] = dict(raw["switches"])

        # Sanitize human-only horizon_rank (Optional[int])
        raw_h = merged.get("horizon_rank")
        if raw_h is None or raw_h == "":
            merged["horizon_rank"] = None
        else:
            try:
                merged["horizon_rank"] = int(raw_h)
            except (TypeError, ValueError):
                merged["horizon_rank"] = None

        # Sanitize human-only locked_paths (list of POSIX globs/paths)
        merged["locked_paths"] = self._clean_locks(merged.get("locked_paths"))

        # Sanitize human-only rank_overrides (and optional entity_ranks alias)
        clean_ranks: dict[str, int] = {}
        for map_key in ("rank_overrides", "entity_ranks"):
            rmap = raw.get(map_key) if isinstance(raw.get(map_key), Mapping) else (
                merged.get(map_key) if isinstance(merged.get(map_key), Mapping) else {}
            )
            for k, v in rmap.items():
                sk = str(k or "").strip()
                if sk.startswith("file://"):
                    sk = sk[len("file://") :]
                sk = sk.replace("\\", "/").lstrip("/")
                if not sk:
                    continue
                try:
                    clean_ranks[sk] = int(v)
                except (TypeError, ValueError):
                    continue
        merged["rank_overrides"] = clean_ranks

        # Sanitize rank_keys
        raw_rkeys = merged.get("rank_keys")
        if isinstance(raw_rkeys, list) and raw_rkeys:
            merged["rank_keys"] = [str(k).strip().lower() for k in raw_rkeys if str(k).strip()]
        else:
            merged["rank_keys"] = list(DEFAULT_RANK_KEYS)

        # Merge mandatory + floor immutable paths
        immut = list(raw.get("immutable_paths") or [])
        for req in list(MANDATORY_IMMUTABLE_PATHS) + list(self._floor.get("immutable_paths") or []):
            if req not in immut:
                immut.append(req)
        merged["immutable_paths"] = immut
        merged["version"] = RULES_VERSION  # so from here on "ro" is somebody's choice

        # Merge floor deny_tags (workspace cannot remove floor deny_tags)
        dtags = list(merged.get("deny_tags") or [])
        for ft in self._floor.get("deny_tags") or []:
            if ft not in dtags:
                dtags.append(ft)
        merged["deny_tags"] = dtags

        # Enforce mandatory deny WebMCP tools in normalized view too
        wpol = merged.setdefault("webmcp_policy", {})
        deny_list = list(wpol.get("deny") or [])
        for tool_name in list(MANDATORY_DENY_WEBMCP) + list(self._floor.get("webmcp_policy", {}).get("deny") or []):
            if tool_name not in deny_list:
                deny_list.append(tool_name)
        wpol["deny"] = deny_list

        # What was followed goes with the rule that it came from
        followed = {plain_path(k): plain_path(str(v)) for k, v in (raw.get("followed") or {}).items()}
        own = [p for p in merged["locked_paths"] if p not in followed]
        denied = [str(r.get("pattern") or "") for r in (*merged["rules"], *(self._floor.get("rules") or [])) if r.get("mode") == "deny"]
        rules = HiddenNames(self.workspace_root, [*own, *denied]) if followed else None
        followed = {k: v for k, v in followed.items() if k and rules is not None and (rules._by_name(v) or is_secret_file(v))}  # a name from our own list hides without a rule. Also while that is switched off: it may be switched on again
        merged["locked_paths"] = [*own, *followed]
        for key, value in (("followed", followed), ("shown_paths", list(dict.fromkeys(self._clean_locks(raw.get("shown_paths")))))):
            if value:
                merged[key] = value
        return merged

    # --- a hidden file that another program gives another name, see `hidden_marks` ---

    def _names_to_follow(self) -> list[str]:
        """The files and folders that the person's rules name. Our own list goes by names alone."""
        denied = [str(r.get("pattern") or "") for rules, _ in self._rule_sets() for r in rules if r.get("mode") == "deny" and not _is_shipped_deny(r)]
        names = [plain_path(p).removesuffix("/**") for p in (*(self._policy.get("locked_paths") or []), *denied)]
        return [n for n in names if n and not re.search(r"[*?]", n) and n.split("/")[0] not in (".git", ".kvstudio", ".kv_os")]

    def names_without_file(self) -> list[str]:
        """Names in the person's rules that fit no file now, and nobody knows where that is."""
        with self._lock:
            self._hidden_now()
            found = self._policy.get("followed") or {}
            return [n for n in self._marks.missing() if n not in found and n not in found.values() and not self._marks.knows(n)]

    def follow_all(self, found: Mapping[str, str], known: Collection[str]) -> None:
        """`follow` for all of these: {name now: name before}. `known`: all files as they were called before. When a folder that a rule names
        has got a new name as a whole, the folder is followed, not each file: what is put into it later is hidden too."""
        with self._lock:
            ruled, folders = self._names_to_follow(), {}
            taken = {up.as_posix() for name in known for up in Path(name).parents} if found else set()
            for name, was in found.items():
                n = next((n for n in ruled if was.startswith(f"{n}/")), "")
                top = name.removesuffix(was[len(n):]) if n else name
                if n and top and top != name and top not in taken and not self._marks.is_there(n):
                    folders[top] = n
                else:
                    self.follow(name, was)
            for top, n in folders.items():
                self._add_followed(plain_path(top), self._first_name(n))

    def follow(self, name: str, was: str) -> None:
        """A program knows the file `was` again as `name`, and a rule hides `was`. Nobody had noted what file that is: the rule was
        written by hand, and the file got its new name before KVDeck was asked about any file again."""
        with self._lock:
            if self.hidden_by_own_rule(was):
                self._add_followed(plain_path(name), self._first_name(plain_path(was)))

    def named_below(self, name: str) -> list[str]:
        """The names in the person's rules, without wildcards, that mean this file or folder, or something in it."""
        with self._lock:
            return [n for n in self._names_to_follow() if f"{n}/".startswith(f"{name}/")]

    def keep_hidden(self, names: Mapping[str, str]) -> None:
        """{name that a file gets now: name so far}: the person renames a hidden file in KVDeck. The new name is hidden before the file has it."""
        with self._lock:
            for name, was in names.items():
                self._add_followed(plain_path(name), self._first_name(plain_path(was)))

    def not_kept_hidden(self, names: Iterable[str]) -> None:
        """There was no such rename, or the person took it back: what has one of these names now is another file."""
        with self._lock:
            followed = self._policy.get("followed") or {}
            self._let_go([n for n in map(plain_path, names) if n in followed])

    def _let_go_of_empty_names(self) -> None:
        """A followed file has its first name back. The name that it had meanwhile is free: a new file may get it, and that is
        another one, which must not vanish with the reason that it was the hidden one."""
        followed = self._policy.get("followed") or {}
        if not followed or time.monotonic() < self._names_checked:
            return
        self._names_checked = time.monotonic() + 0.05
        ruled = {n for n in self._names_to_follow() if n not in followed}  # the first name has to be hidden by a rule of its own
        self._let_go([name for name, was in followed.items() if any(f"{was}/".startswith(f"{n}/") for n in ruled) and self._marks.went_back(name, was)])

    def _let_go(self, back: Collection[str]) -> None:
        followed = self._policy.get("followed") or {}
        if not back:
            return

        def without(raw: dict[str, Any]) -> dict[str, Any]:
            return {**raw, "locked_paths": [p for p in raw.get("locked_paths") or [] if p not in back],
                    "followed": {k: v for k, v in (raw.get("followed") or {}).items() if k not in back}}
        for name in back:
            self.record_audit("file_followed", "kernel", name, "allow", f"The hidden file is {followed[name]} again")
        self._policy = without(self._policy)
        with contextlib.suppress(OSError, ValueError, TypeError), self._marks.locked("rules"):  # else another start does it
            raw = self._rules_on_disk()
            if raw is not None and any(name in (raw.get("followed") or {}) for name in back):
                self._write_rules(without(raw))
        for name in back:
            self._marks.let_go(name, followed[name])

    def _hidden_names(self, patterns: Iterable[str]) -> HiddenNames:
        self._marks.use(self._names_to_follow())
        self._marks.look()
        return HiddenNames(self.workspace_root, patterns, self._is_followed, self._policy.get("shown_paths") or ())

    def _is_followed(self, name: str, shown: bool, st: Optional[os.stat_result]) -> bool:
        if not self._marks.names:
            return False
        with self._lock:
            found = self._marks.is_another(name) if shown else self._marks.find(name, st)
            if found is None:
                return False
            if not found.copy and (not found.same or found.was == found.name):  # the second: an older rules file came back
                self._add_followed(plain_path(found.name), self._first_name(found.was))
            return True

    def _first_name(self, name: str) -> str:
        return str((self._policy.get("followed") or {}).get(name) or self._marks.first_name(name))

    def _add_followed(self, name: str, was: str) -> None:
        """The new name stands in the rules from now on, so it stays hidden however the file is edited, and on another computer."""
        locks = self._policy.get("locked_paths") or []
        if name in locks or name == was:
            return
        self._marks.found_as(name, was)
        if "*" in name:  # as a rule it would hide others too. In the notes it is followed all the same
            return
        self._policy["locked_paths"] = [*locks, name]
        self._policy["followed"] = {**(self._policy.get("followed") or {}), name: was}
        opened = name in (self._policy.get("shown_paths") or [])  # another file has this name now
        if opened:
            self._policy["shown_paths"] = [p for p in self._policy["shown_paths"] if p != name]
        self.record_audit("file_followed", "kernel", name, "deny", f"It was {was}, which a rule hides")
        try:
            with self._marks.locked("rules"):
                raw = self._rules_on_disk()
                shown = _as_list((raw or {}).get("shown_paths"), "shown_paths")
                if raw is not None and (opened or name not in shown):
                    if opened and name in shown:
                        raw["shown_paths"] = [p for p in shown if p != name]
                    raw["locked_paths"] = list(dict.fromkeys([*_as_list(raw.get("locked_paths"), "locked_paths"), name]))
                    raw["followed"] = {**(raw.get("followed") or {}), name: was}
                    self._write_rules(raw)
        except (OSError, ValueError, TypeError) as why:
            self._not_written = f"{self.policy_path} cannot be written ({why}), so {name} stays hidden here, but not in a copy of the project."

    def _rules_on_disk(self) -> Optional[dict[str, Any]]:
        try:
            raw = json.loads(self.policy_path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else None
        except FileNotFoundError:
            return {"version": 1}
        except ValueError:
            return None  # `damage` says so

    def _write_rules(self, rules: Mapping[str, Any]) -> None:
        self.kvstudio_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.policy_path.with_suffix(f".json.{os.getpid()}.{secrets.token_hex(4)}.tmp")
        try:
            tmp.write_text(json.dumps(rules, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, self.policy_path)
        except OSError:
            tmp.unlink(missing_ok=True)
            raise

    @contextlib.contextmanager
    def _writing_rules(self) -> Iterator[None]:
        """While the person changes the rules no other program of KVDeck writes them."""
        with contextlib.ExitStack() as stack:
            with contextlib.suppress(OSError):
                stack.enter_context(self._marks.locked("rules"))
            yield

    def show_it(self, paths: Iterable[str]) -> None:
        """Models may see these files, although they are hidden ones under another name, or backups of one. Callers make sure
        that it is the person who asks. A rule that names a file itself still counts."""
        names = [n for n in dict.fromkeys(map(plain_path, paths)) if n]
        if not names:
            return
        with self._lock, self._writing_rules():
            self._look_again()
            if self._damaged:
                raise ValueError(self.damage())

            def shown(raw: dict[str, Any]) -> dict[str, Any]:
                found = raw.get("followed") or {}
                out = {**raw, "shown_paths": list(dict.fromkeys([*(raw.get("shown_paths") or []), *names]))}
                if found:
                    out["followed"] = {k: v for k, v in found.items() if k not in names}
                    out["locked_paths"] = [p for p in raw.get("locked_paths") or [] if p not in found or p not in names]
                return out

            now = shown(_checked(self._rules_on_disk() or {}))
            self._marks.show({n: self._first_name(n) for n in names})  # first, or another program takes one of them for a second hidden file
            self._write_rules(now)
            self._policy, self._hidden = shown(self._policy), None
            self._note_read(self.policy_path)
            self._on_disk[str(self.policy_path)] = copy.deepcopy(now)
            self._accepted[str(self.policy_path)] = shown(self._accepted.get(str(self.policy_path)) or {})
            self._read_well.add(str(self.policy_path))
        for name in names:
            self.record_audit("guardrails_update", "human", name, "allow", "The person wants models to see this file")

    def is_shown(self, rel_posix: str) -> bool:
        with self._lock:
            return plain_path(rel_posix) in (self._policy.get("shown_paths") or [])

    def found_names(self) -> dict[str, Any]:
        """For the person: hidden files under another name, and names in the rules that fit no file."""
        with self._lock:
            self._hidden_now()
            found = self._policy.get("followed") or {}
            followed = [
                {"path": k, "was": v, "text": f"{shown_name(k)} stays hidden from models. It was {shown_name(v)}. {goes_by_name([k])}"}
                for k, v in found.items() if self._marks.is_there(k)
            ]
            now = [(f["was"] + "/", shown_name(f["path"])) for f in followed]
            gone = [n for n in self._marks.missing() if n not in found]
            return {"followed": followed, "no_file": [{"rule": n, "now": [path for was, path in now if was.startswith(n + "/")]} for n in gone]}

    def followed_notices(self) -> list[dict[str, Any]]:
        """A line for each hidden file that was found under another name or was not found any more, until the person has closed it."""
        with self._lock:
            marks = self._marks
            new = [f for f in self.found_names()["followed"] if marks.told(f["path"]) != f["was"]]
            lost = [n for n in sorted(self._lost & self._without_file()) if marks.is_lost(n)]
        at = "/api/studio/guardrails/"

        def line(text: str, paths: list[str], button: str = "") -> dict[str, Any]:
            show = {"button": button, "call": at + "show_it"} if button else {}
            return {"text": text, **show, "close": at + "seen", "body": {"paths": paths}, **({} if button == "Show it" else {"close_button": "All right"})}

        def some(paths: list[str]) -> str:
            return f"{', '.join(map(shown_name, paths[:2]))} and {len(paths) - 2} more"

        out = []
        if len(paths := [f["path"] for f in new]) > 2:
            out.append(line(f"{len(paths)} files stay hidden from models under other names: {some(paths)}. Guardrails lists them. {goes_by_name(paths)}", paths, "Show them"))
        else:
            out += [line(f["text"], [f["path"]], "Show it") for f in new]
        if len(lost) > 2:
            out.append(line(f"{len(lost)} hidden files are gone, and KVDeck found them under no other name: {some(lost)}. If one has another name now, models can see it: hide it under that name.", lost))
        else:
            out += [line(f"{shown_name(n)} is gone, and KVDeck found it under no other name. If it has one, models can see it: hide it under that name.", [n]) for n in lost]
        return out

    def seen_followed(self, paths: Iterable[str]) -> None:
        with self._lock:
            found = self._policy.get("followed") or {}
            self._marks.tell({p: found.get(p, "") for p in paths})

    def not_followed(self) -> str:
        """Why files may not be followed as they should be, or nothing."""
        with self._lock:
            return " ".join(filter(None, (self._marks.trouble, self._not_written)))

    def sign_hidden(self, rows: Iterable[dict[str, Any]], there: Mapping[str, os.stat_result], all_files: bool = False) -> None:
        """Put the reason at each file of a list for the person that is hidden from models by its name. `there`: how the files are."""
        lost = self._without_file() if all_files else set()
        with self.one_look():
            for row in rows:
                if why := self.why_hidden(row["path"], there.get(row["path"])):
                    row["hidden"] = why
        if all_files:
            self._lost = lost & self._without_file()

    def _without_file(self) -> set[str]:
        return {n["rule"] for n in self.found_names()["no_file"] if not n["now"]}

    def misses_a_file(self) -> bool:
        """Whether a hidden file is gone and not all files have been asked about since."""
        with self._lock:
            return any(self._marks.is_lost(n) for n in self._without_file() - self._lost)

    def why_hidden(self, rel_posix: str, st: Optional[os.stat_result] = None) -> str:
        """For the person: that this file is hidden from models by its name, and why. Else nothing."""
        if not self.is_locked_path(rel_posix, st):
            return ""
        name = plain_path(rel_posix)
        with self._lock:
            followed = self._policy.get("followed") or {}
            for up in (name, *(p.as_posix() for p in Path(name).parents)) if followed else ():
                if up in followed:
                    here = "It" if up == name else shown_name(up)
                    return f"Hidden from models. {here} was {shown_name(followed[up])}."
            hidden = self._hidden_now()
            if hidden is None or hidden._by_name(name):
                return "Hidden from models."
            if (first := beside(name)) and hidden._by_name(first):
                return f"Hidden from models, as {shown_name(first)} is."
            if (found := self._marks.find(name)) and found.copy:
                return f"Hidden from models: it has the same text as {shown_name(self._first_name(found.was))}. It opens when you change it."
        return "Hidden from models."

    def _keep_damaged_file(self) -> Optional[Path]:
        """The person saves rules in Studio, and the file so far cannot be read. It may hold locks, so a copy stays beside it."""
        if str(self.policy_path) not in self._damaged or not self.policy_path.exists():
            return None
        copy_path = self.policy_path.with_name(f"guardrails.damaged-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}.json")
        fd = os.open(copy_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(self.policy_path.read_bytes())
        return copy_path

    def get_policy(self) -> dict[str, Any]:
        with self._lock:
            self._look_again()
            return copy.deepcopy(self._policy)

    def get_policy_horizon_rank(self) -> Optional[int]:
        with self._lock:
            val = self._policy.get("horizon_rank")
            return int(val) if val is not None else None

    def get_rank_override(self, key: str) -> Optional[int]:
        sk = str(key or "").strip()
        if sk.startswith("file://"):
            sk = sk[len("file://") :]
        sk = sk.replace("\\", "/").lstrip("/")
        if not sk:
            return None
        with self._lock:
            rmap = self._policy.get("rank_overrides") or {}
            if sk in rmap:
                return int(rmap[sk])
        return None

    def get_rank_keys(self) -> tuple[str, ...]:
        with self._lock:
            rkeys = self._policy.get("rank_keys")
            if isinstance(rkeys, list) and rkeys:
                return tuple(str(k) for k in rkeys)
        return DEFAULT_RANK_KEYS

    def verify_human_token(self, token: Optional[str]) -> bool:
        if not self.human_token:
            return False
        tok = (token or "").strip()
        return bool(tok) and hmac.compare_digest(tok, self.human_token)

    def get_summary(self) -> dict[str, Any]:
        pol = self.get_policy()
        rules = pol.get("rules") or []
        floor_rules = self._floor.get("rules") or []
        deny_pats = list(dict.fromkeys(
            [r["pattern"] for r in floor_rules if r.get("mode") == "deny"]
            + [r["pattern"] for r in rules if r.get("mode") == "deny"]
        ))
        return {
            "version": pol.get("version", 1),
            "default_file_mode": pol.get("default_file_mode", "ro"),
            "immutable_paths": list(pol.get("immutable_paths") or []),
            "deny_patterns": deny_pats,
            "confirm_write_patterns": [r["pattern"] for r in rules if r.get("mode") == "confirm_write"],
            "rw_patterns": [r["pattern"] for r in rules if r.get("mode") == "rw"],
            "ro_patterns": [r["pattern"] for r in rules if r.get("mode") == "ro"],
            "deny_tags": list(pol.get("deny_tags") or []),
            "horizon_rank": pol.get("horizon_rank"),
            "locked_paths": list(pol.get("locked_paths") or []),
            "rank_overrides": dict(pol.get("rank_overrides") or {}),
            "rank_keys": list(pol.get("rank_keys") or DEFAULT_RANK_KEYS),
            "lens_policy": dict(pol.get("lens_policy") or {}),
            "webmcp_policy": dict(pol.get("webmcp_policy") or {}),
            "mcp_policy": dict(pol.get("mcp_policy") or {}),
            "policy_file_exists": self.policy_path.exists(),
            "agent_writes": agent_writes(str(pol.get("default_file_mode")), self.old_default),
            "damage": self.damage(),
            "audit_path": str(self.audit_path),
            "rules": rules,
        }

    # ------------------------------------------------------------------
    # External Append-Only Audit Log (Outside Workspace)
    # ------------------------------------------------------------------

    def record_audit(
        self,
        event: str,
        actor: str,
        target: str,
        decision: str,
        reason: str = "",
        meta: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        entry = {
            "ts": round(time.time(), 3),
            "workspace": str(self.workspace_root),
            "event": event,
            "actor": actor,
            "target": target,
            "decision": decision,
            "reason": reason,
            "meta": meta or {},
        }
        with self._lock:
            try:
                self.audit_path.parent.mkdir(parents=True, exist_ok=True)
                if not self.audit_path.exists():
                    owner_only(self.audit_path)
                with self.audit_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            except OSError:
                pass
        return entry

    def recent_audit(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            if not self.audit_path.exists():
                return []
            try:
                lines = self.audit_path.read_text(encoding="utf-8", errors="replace").splitlines()
                out: list[dict[str, Any]] = []
                for ln in lines[-limit:]:
                    if ln.strip():
                        try:
                            out.append(json.loads(ln))
                        except json.JSONDecodeError:
                            pass
                return out
            except OSError:
                return []

    # ------------------------------------------------------------------
    # Host Rebinding, Origin, Content-Type & Human-Token Verification
    # ------------------------------------------------------------------

    def _is_host_allowed(self, hostname: str, allowed_hosts: Sequence[str]) -> bool:
        host = hostname.lower()
        if host in allowed_hosts:
            return True
        for rule in self.extra_allowed_hosts:
            if rule.startswith(".") and host.endswith(rule) and len(host) > len(rule):
                return True
            if host == rule:
                return True
        return False

    def verify_host_header(
        self,
        headers: Mapping[str, str],
        expected_port: Optional[int] = None,
        allowed_hosts: Sequence[str] = ("127.0.0.1", "localhost", "[::1]", "::1"),
    ) -> tuple[bool, str]:
        """Validate `Host` header on EVERY request to defeat DNS-rebinding attacks."""
        low = {k.lower(): v for k, v in headers.items()}
        host_hdr = (low.get("host") or "").strip()
        if not host_hdr:
            return False, "Missing Host header"
        parsed = urllib.parse.urlparse(f"http://{host_hdr}")
        hostname = (parsed.hostname or "").lower()
        if not self._is_host_allowed(hostname, allowed_hosts):
            return False, f"Disallowed Host header: {host_hdr}"
        if (
            expected_port is not None
            and parsed.port is not None
            and parsed.port != expected_port
            and hostname in allowed_hosts
        ):
            return False, f"Host port mismatch: {parsed.port} != {expected_port}"
        return True, "ok"

    def verify_human_request(
        self,
        headers: Mapping[str, str],
        allowed_hosts: Sequence[str] = ("127.0.0.1", "localhost", "[::1]", "::1"),
        require_json_content_type: bool = False,
    ) -> tuple[bool, str]:
        """Verify per-session X-Studio-Human-Token, Origin/Referer, and JSON Content-Type."""
        low = {k.lower(): v for k, v in headers.items()}

        if require_json_content_type:
            ct = (low.get("content-type") or "").split(";")[0].strip().lower()
            if ct != "application/json":
                return False, f"Content-Type must be application/json (got '{ct or 'none'}')"

        origin = (low.get("origin") or "").strip()
        if origin:
            if origin.lower() == "null":
                return False, "Origin: null is rejected on privileged requests"
            parsed = urllib.parse.urlparse(origin)
            host = (parsed.hostname or "").lower()
            if not self._is_host_allowed(host, allowed_hosts):
                return False, f"Disallowed Origin host: {host}"

        referer = (low.get("referer") or "").strip()
        if referer:
            parsed_r = urllib.parse.urlparse(referer)
            rhost = (parsed_r.hostname or "").lower()
            if rhost and not self._is_host_allowed(rhost, allowed_hosts):
                return False, f"Disallowed Referer host: {rhost}"

        token = (low.get("x-studio-human-token") or "").strip()
        if not token:
            auth_hdr = (low.get("authorization") or "").strip()
            if auth_hdr.lower().startswith("bearer "):
                token = auth_hdr[7:].strip()
        if not self.human_token:
            return False, "No human_token configured on GuardrailsEngine"
        if not token or not hmac.compare_digest(token, self.human_token):
            return False, "Missing or invalid X-Studio-Human-Token"

        return True, "ok"

    def update_policy(
        self,
        new_policy: dict[str, Any],
        headers: Mapping[str, str],
        actor: str = "human",
    ) -> dict[str, Any]:
        """Human-only mutation of `.kvstudio/guardrails.json` (still bounded by user floor)."""
        ok, reason = self.verify_human_request(headers)
        if not ok or actor != "human":
            self.record_audit("guardrails_update", actor, ".kvstudio/guardrails.json", "deny", reason)
            raise AccessDeniedByGuardrail(".kvstudio/guardrails.json", reason, actor=actor, mode="deny")

        with self._lock, self._writing_rules():
            self._look_again()
            # A page can have read the rules before a file was followed or shown.
            shown = self._policy.get("shown_paths") or []
            followed = {**(self._policy.get("followed") or {}), **(new_policy.get("followed") or {})}
            normalized = self._normalize_workspace_policy({
                **new_policy, "shown_paths": shown, "followed": {k: v for k, v in followed.items() if k not in shown},
                "locked_paths": [p for p in _as_list(new_policy.get("locked_paths"), "locked_paths") if p not in followed],
            })
            self.kept_copy = self._keep_damaged_file()
            self._policy, self.old_default = normalized, False
            self._also = []
            self._read_well.add(str(self.policy_path))
            self._write_rules(normalized)
            self._note_read(self.policy_path)
            self._damaged.pop(str(self.policy_path), None)
            self._odd.pop(str(self.policy_path), None)
            self._on_disk[str(self.policy_path)] = copy.deepcopy(normalized)
            self._accepted[str(self.policy_path)] = copy.deepcopy(normalized)
            self._marks.keep_only(self._names_to_follow())
        self.record_audit("guardrails_update", "human", ".kvstudio/guardrails.json", "allow", "Policy updated via verified human token")
        return self.get_policy()

    # ------------------------------------------------------------------
    # Canonical Path Containment, Symlink/Hardlink Safety & Tighten-Only Eval
    # ------------------------------------------------------------------

    def name_in_project(self, path: str) -> Optional[str]:
        """The name of this path in the project, "." for the project itself, None if it is not in it. Asked several times for
        every file in every search. `Path.relative_to` builds every folder above the file each time, which took most of a search."""
        root = str(self.workspace_root)
        if path.startswith(root + os.sep):
            return path[len(root) + 1:].replace(os.sep, "/")
        try:
            return Path(path).relative_to(self.workspace_root).as_posix()
        except ValueError:
            return None

    def canonicalize_path(self, raw_path: str) -> tuple[Path, str, str]:
        """Resolve `raw_path` safely inside `workspace_root` preventing symlink escape."""
        if not raw_path or "\x00" in raw_path:
            raise AccessDeniedByGuardrail(str(raw_path), "Empty or invalid path", mode="deny")

        cleaned = raw_path.strip()
        if cleaned.startswith("file://"):
            cleaned = cleaned[len("file://") :]

        candidate = cleaned if os.path.isabs(cleaned) else os.path.join(str(self.workspace_root), cleaned.lstrip("/"))

        # Check lexical path first (catches `..` traversal AND symlink-named secrets)
        plain = os.path.normpath(candidate)
        lex_rel = self.name_in_project(plain)
        if lex_rel is None:
            raise AccessDeniedByGuardrail(raw_path, "Path traversal outside workspace root", mode="deny")

        # Resolve symlinks (including dangling leaf symlinks) and verify containment
        if plain == candidate and _no_link_in(candidate):
            return Path(candidate), lex_rel, lex_rel
        real = os.path.realpath(candidate)
        try:
            os.stat(real)
        except OSError as e:
            if e.errno == errno.ELOOP:  # one such link must not end a run, nor keep Studio from starting
                raise AccessDeniedByGuardrail(raw_path, "Links in a circle", mode="deny") from None
        res_rel = self.name_in_project(real)
        if res_rel is None:
            raise AccessDeniedByGuardrail(raw_path, "Symlink or path resolves outside workspace root", mode="deny")
        resolved = Path(real)
        return resolved, res_rel, lex_rel

    def hides_secrets(self) -> bool:
        return bool(self._once("hide_secret_files", lambda: self.switches.on("hide_secret_files")))

    def _in_our_list(self, rel_posix: str) -> bool:
        return in_our_list(rel_posix) if self.hides_secrets() else fits_any(rel_posix.lower(), INNER_FOLDERS)

    def _as_switched(self, rules: Iterable[dict[str, Any]], own: bool = False) -> list[dict[str, Any]]:
        """These rules, without the ones that we ship for files with passwords if the person has switched that off, or opens the file themselves
        (`own`). What they wrote themselves stays."""
        if self.hides_secrets() and not own:
            return list(rules)
        return [r for r in rules if not (r.get("pattern") in USUAL_SECRETS and _is_shipped_deny(r))]

    def _chat_list(self, names: tuple[str, ...]) -> tuple[str, ...]:
        return names if self.hides_secrets() else CHAT_INNER

    def is_immutable_path(self, rel_posix: str) -> bool:
        return fits_any(rel_posix, self._once("immutable", lambda: tuple(self._policy.get("immutable_paths") or MANDATORY_IMMUTABLE_PATHS)))

    def is_locked_by_name(self, rel_posix: str) -> bool:
        """Whether the person locked this one file, not a folder or a pattern that it was in."""
        with self._lock:
            self._look_again()
            return plain_path(rel_posix) in (self._policy.get("locked_paths") or [])

    def hidden_by_name(self) -> Callable[[str], bool]:
        """The question whether a name is hidden, for many files at once: by the names in the rules as they are now, without a look at the files."""
        hidden = self._hidden_now()
        return lambda name: hidden is None or hidden._by_name(name) or self._in_our_list(name)

    def is_locked_path(self, rel_posix: str, st: Optional[os.stat_result] = None) -> bool:
        """Return True if `rel_posix` is locked from agent access in human-only Layer 1 Guardrails."""
        norm = rel_posix.replace("\\", "/").lstrip("/")
        if aside := _ON_ITS_WAY.search(norm):  # KVDeck was killed while it wrote this file, and its text lies beside it
            return self.is_locked_path(norm[:aside.start()])
        if self._in_our_list(norm):
            return True
        hidden = self._once("hidden", self._hidden_now)
        return hidden is None or hidden.hides(norm, st)

    def _hidden_now(self) -> Optional[HiddenNames]:
        """Locks and deny rules, made ready. None: nobody knows what the rules hide, so everything is hidden."""
        with self._lock:
            self._look_again()
            if self._blind():
                return None
            self._let_go_of_empty_names()
            parts = (self._policy.get("locked_paths"), self._policy.get("rules"), self._floor.get("rules"), len(self._also), self._policy.get("shown_paths"), self.hides_secrets())
            if self._hidden is None or any(a is not b for a, b in zip(parts, self._hidden_from)) or not self._hidden.still_right():
                rules = self._as_switched([*(parts[1] or []), *(parts[2] or []), *(r for also, _ in self._also for r in also)])
                denied = [str(r.get("pattern") or "") for r in rules if r.get("mode") == "deny"]
                self._hidden_from = parts
                self._hidden = self._hidden_names([*(parts[0] or []), *(p for p in denied if p not in FILES_ONLY)])
            else:
                self._marks.look()  # also when a hidden file is asked for by its name: this is when its text is noted
            return self._hidden

    def hidden_by_own_rule(self, rel_posix: str) -> bool:
        """Whether something hides this path that the person has written, not one of the patterns for secrets that we ship."""
        ours = [r for r in (*DEFAULT_USER_SECURITY_FLOOR["rules"], *DEFAULT_WORKSPACE_POLICY["rules"]) if r["pattern"] in USUAL_SECRETS]
        with self._lock:
            self._look_again()
            if self._blind():
                return True
        own = [([r for r in rules if r not in ours], default) for rules, default in self._rule_sets()]
        return self._hides([rel_posix], own)

    def _rule_sets(self, own: bool = False) -> list[tuple[list[dict[str, Any]], str]]:
        """Every set of rules that holds, each with its default mode."""
        with self._lock:
            return [(self._as_switched(rules, own), default) for rules, default in (
                (self._floor.get("rules") or [], str(self._floor.get("default_file_mode") or "rw")),
                (self._policy.get("rules") or [], str(self._policy.get("default_file_mode") or "ro")), *self._also,
            )]

    def rules_now(self) -> str:
        """Everything that decides which names are hidden, as one text: while it is the same, so are the answers for a name."""
        def words() -> str:
            with self._lock:
                self._look_again()
                p = self._policy
                return repr((self._rule_sets(), self.denied_tags(), p.get("locked_paths"), p.get("shown_paths"), p.get("horizon_rank"), sorted(self._damaged), self.hides_secrets()))
        return str(self._once("words", words))

    def _hides(self, names: Sequence[str], sets: Sequence[tuple[list[dict[str, Any]], str]]) -> bool:
        """Whether these rules or a lock hide a file from models. `names`: the file's own, and where a link leads."""
        if any(_eval_rule_set_mode(names, rules, default)[0] == "deny" for rules, default in sets):
            return True
        with self._lock:
            locks = list(self._policy.get("locked_paths") or [])
        denied = [str(r.get("pattern") or "") for rules, _ in sets for r in rules if r.get("mode") == "deny"]
        with self._lock:
            hidden = self._hidden_names([*locks, *(p for p in denied if p not in FILES_ONLY)])
        return any(name in hidden for name in names)

    # ------------------------------------------------------------------
    # For `kvdeck chat` and `kvdeckd`, which have no studio kernel. Paths as they were given, not where links lead.
    # ------------------------------------------------------------------

    def hides_from_models(self, raw_path: str) -> bool:
        """What the person has set, and CHAT_HIDDEN. Not the reading limit: that needs the studio's graph.

        The answer is kept until the rules or the file change."""
        own, looked = self._own_rules(), time.time_ns()
        try:
            st = os.stat(self.workspace_root / raw_path)
            now = (st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino, st.st_dev)
        except (OSError, ValueError):
            return self._hides_now(raw_path, own)
        known = own.answers.get(raw_path)
        if known is not None and known[0] == now:
            return known[1]
        hides = self._hides_now(raw_path, own)
        if settled(max(now[:2]), looked):
            own.answers[raw_path] = now, hides
        return hides

    def _hides_now(self, raw_path: str, own: OwnRules) -> bool:
        names, real = self._places(raw_path)
        if own.blind or not names:
            return True
        behind = "/".join(Path(real).parts[-2:])  # a link may lead out of the project
        return (
            any(_named_like(name.lower(), self._chat_list(CHAT_HIDDEN)) for name in (*names, behind))
            or any(fits_any(name, own.immutable) for name in names) or self._person_hides(names, real, own)
        )

    def hides_folder(self, rel_posix: str) -> bool:
        """Whether everything in this folder is hidden from models, so that nobody needs to look into it."""
        own = self._own_rules()
        return own.blind or bool(_named_like(rel_posix.lower(), self._chat_list(CHAT_HIDDEN))) or rel_posix in own.hidden

    def what_hides(self) -> object:
        """Another object as soon as other files can be hidden than before."""
        return self._own_rules()

    def _own_rules(self) -> OwnRules:
        with self._lock:
            self._look_again()
            files = [self._on_disk.get(str(p), _NOTHING) for p in (self.floor_path, self.policy_path)]
            self._let_go_of_empty_names()  # first, or a new file under such a name is noted as the hidden one
            self._marks.look()
            now = (
                self._floor, self._policy, *(self._policy.get(k) for k in ("rules", "deny_tags", "locked_paths", "immutable_paths", "shown_paths")),
                self._marks.state, *files, len(self._also), self._blind(), self.hides_secrets(),
            )
            if self._own is None or len(now) != len(self._own_from) or any(a is not b for a, b in zip(now, self._own_from)) or not self._own.hidden.still_right():
                # rules that allow something say something only where everything else is denied
                sets = [([r for r in rules if not _is_shipped_deny(r) and "deny" in (default, r.get("mode"))], default) for rules, default in self._rule_sets()]
                denied = [str(r.get("pattern") or "") for rules, _ in sets for r in rules if r.get("mode") == "deny"]
                locks = self._policy.get("locked_paths") or []
                self._own = OwnRules(
                    self._blind(), sets, self._hidden_names([*locks, *(p for p in denied if p not in FILES_ONLY)]), self._own_tags(files),
                    tuple(p for p in self._policy.get("immutable_paths") or () if p not in MANDATORY_IMMUTABLE_PATHS),
                )
                self._own_from = (*now[:7], self._marks.state, *now[8:])  # the names may have been new to the marks
            return self._own

    def _own_tags(self, files: Sequence[Mapping[str, Any]]) -> frozenset[str]:
        """Tags that hide files because the person said so. A list as we ship it, which Studio saves too, says nothing."""
        ours = [{plain_tag(t) for t in shipped["deny_tags"]} for shipped in (DEFAULT_USER_SECURITY_FLOOR, DEFAULT_WORKSPACE_POLICY)]
        lists = [{plain_tag(t) for t in _as_list(raw.get("deny_tags"), "deny_tags")} for raw in (*files, *self._accepted.values())]
        listed = set().union(*(tags for tags in lists if tags not in ours))
        return frozenset(t for t in map(plain_tag, self.denied_tags()) if t in listed or not any(t in tags for tags in ours))

    def person_hides(self, raw_path: Path | str) -> bool:
        """As `hides_from_models`, but only what the person has set. For files that the program itself looks up (AGENTS.md,
        skills): some of them are in folders of our own list, and links may lead out of the project."""
        return self._person_hides(*self._places(raw_path), self._own_rules())

    def _person_hides(self, names: Sequence[str], real: str, own: OwnRules) -> bool:
        return (
            own.blind or any(_eval_rule_set_mode(names, rules, default)[0] == "deny" for rules, default in own.sets)
            or any(name in own.hidden for name in names)
            or bool(own.tags and own.tags & self._heads.tags(Path(real)))
        )

    def person_forbids(self, raw_path: Path | str) -> str:
        """The deny rule of the person that keeps a file out although it was named, in words, or nothing. Locks do not count."""
        names = self._names_of(raw_path)
        for own, default in self._own_rules().sets:
            if _eval_rule_set_mode(names, own, default)[0] == "deny":
                denied = [str(r.get("pattern")) for r in own if r.get("mode") == "deny"]
                rule = next((p for p in denied if any(glob_match(n, p) for n in names)), "")
                return f"the deny rule {rule!r} in your Guardrails forbids it." if rule else "your Guardrails deny every file that no rule allows."
        return ""

    def refuses_by_name(self, raw_path: Path | str) -> str:
        """Why a file stays out even if the person names it, in words, or nothing."""
        for name in self._names_of(raw_path)[-1:]:  # where links lead
            if rule := _named_like(name, self._chat_list(NOT_EVEN_BY_NAME)):
                return f"KVDeck's own rule {rule!r} forbids it" + (" (KVDeck's settings)." if rule in CHAT_INNER else f" (passwords, keys). `/settings hide_secret_files off` opens it.")
        return self.person_forbids(raw_path)

    def _names_of(self, raw_path: Path | str) -> list[str]:
        """A file's name in the project as it was given, and the one where links lead, if that is in the project too."""
        return self._places(raw_path)[0]

    def _places(self, raw_path: Path | str) -> tuple[list[str], str]:
        """`_names_of`, and the real path of the file, which can be outside. Asked for every file, so without `Path`."""
        root = str(self.workspace_root)
        given = os.path.join(root, raw_path)
        plain = os.path.normpath(given)
        inside = plain[len(root):].strip(os.sep).split(os.sep) if plain.startswith(root + os.sep) else None
        if inside is None or ".." in given or any(os.path.islink(os.path.join(root, *inside[:n])) for n in range(1, len(inside) + 1)):
            real = os.path.realpath(given)
        else:
            real = plain
        both = dict.fromkeys(p for p in (plain, real) if p.startswith(root + os.sep))
        return [p[len(root) + 1:].replace(os.sep, "/") for p in both], real

    def _modes_now(self, template: bool, own: bool = False) -> list[Callable[[tuple[str, ...]], tuple[str, str]]]:
        """Every set of rules that holds now, made ready: the floor, the project's, and those written by hand meanwhile.
        `template`: for `.env.example` and the like."""
        with self._lock:
            self._look_again()
            sets = self._rule_sets(own)
        return [_ready_rules(_rows(_without_env(rules) if template else rules), default) for rules, default in sets]

    def evaluate_path_mode(self, raw_path: str, own: bool = False) -> tuple[str, str, Optional[Path], str]:
        """Evaluate effective mode (`deny` | `ro` | `rw` | `confirm_write`) with tighten-only floor.

        `own`: the person opens or saves this file themselves, for nobody else. Our list of files with passwords is there for models and not for them."""
        try:
            resolved, res_rel, lex_rel = self.canonicalize_path(raw_path)
        except AccessDeniedByGuardrail as e:
            return "deny", e.reason, None, raw_path

        candidates = [res_rel] if res_rel == lex_rel else [res_rel, lex_rel]

        template = all(map(ENV_TEMPLATE.fullmatch, candidates))
        floor, repo, *also = self._once(f"modes {template} {own}", lambda: self._modes_now(template, own))
        names = tuple(candidates)

        # Evaluate user security floor first (deny-wins)
        floor_mode, floor_reason = floor(names)
        # Evaluate workspace policy second (deny-wins)
        repo_mode, repo_reason = repo(names)

        # Tighten-only merge: workspace can NEVER loosen the user floor!
        if FILE_MODE_RANK.get(floor_mode, 3) >= FILE_MODE_RANK.get(repo_mode, 3):
            eff_mode, eff_reason = floor_mode, floor_reason
        else:
            eff_mode, eff_reason = repo_mode, repo_reason

        for more in also:
            mode, reason = more(names)
            if FILE_MODE_RANK.get(mode, 3) > FILE_MODE_RANK.get(eff_mode, 3):
                eff_mode, eff_reason = mode, reason

        if eff_mode == "rw" and (runs_later(candidates) or (
            (hooks := self._once("hooks", lambda: hooks_folder(self.workspace_root))) and any(f"{n}/".startswith(f"{hooks}/") for n in candidates)
        )):
            eff_mode, eff_reason = "confirm_write", WHY

        if eff_mode in ("rw", "confirm_write") and any(self.is_immutable_path(rel) for rel in candidates):
            eff_mode, eff_reason = "ro", "Immutable policy/system path"
        return eff_mode, eff_reason, resolved, res_rel

    def check_file_access(
        self,
        raw_path: str,
        op: str = "read",
        actor: str = "agent",
        approval_granted: bool = False,
        audit: bool = True,
        own: bool = False,
    ) -> tuple[Path, str, str]:
        """Enforce path guardrails for `read`, `write`, `mount`, or `delete`. `own`: see `evaluate_path_mode`."""
        mode, reason, resolved, rel_posix = self.evaluate_path_mode(raw_path, own and actor != "agent")

        if resolved is None:
            if audit:
                self.record_audit(f"file_{op}", actor, raw_path, "deny", reason)
            raise AccessDeniedByGuardrail(raw_path, reason, actor=actor, mode="deny")
        if is_no_file(resolved):
            raise AccessDeniedByGuardrail(rel_posix, "This is a pipe or a device, not a file", actor=actor, mode="deny")

        if op in ("write", "delete", "edit") and self.is_immutable_path(rel_posix):
            msg = f"Immutable path cannot be modified via file {op}"
            if audit:
                self.record_audit(f"file_{op}", actor, rel_posix, "deny", msg)
            raise AccessDeniedByGuardrail(rel_posix, msg, actor=actor, mode="deny")

        if actor == "agent" and op in ("read", "mount") and self.is_immutable_path(rel_posix):
            msg = "Kernel policy and system files are hidden from agent context"
            if audit:
                self.record_audit(f"file_{op}", actor, rel_posix, "deny", msg)
            raise AccessDeniedByGuardrail(rel_posix, msg, actor=actor, mode="deny")

        if actor == "agent" and self.is_locked_path(rel_posix):
            msg = self.damage() or "Path is locked from agent access by Layer 1 Guardrails"
            if audit:
                self.record_audit(f"file_{op}", actor, rel_posix, "deny", msg)
            raise AccessDeniedByGuardrail(rel_posix, msg, actor=actor, mode="deny")

        if mode == "deny":
            if audit:
                self.record_audit(f"file_{op}", actor, rel_posix, "deny", reason)
            raise AccessDeniedByGuardrail(rel_posix, reason, actor=actor, mode="deny")

        if op in ("write", "delete", "edit"):
            if mode == "ro" and actor == "agent":
                msg = f"Path is read-only for agents ({reason})"
                if audit:
                    self.record_audit(f"file_{op}", actor, rel_posix, "deny", msg)
                raise AccessDeniedByGuardrail(rel_posix, msg, actor=actor, mode="ro")
            if mode == "confirm_write" and actor == "agent" and not approval_granted:
                msg = f"Path requires explicit human approval before write ({reason})"
                if audit:
                    self.record_audit(f"file_{op}", actor, rel_posix, "confirm_required", msg)
                raise AccessDeniedByGuardrail(rel_posix, msg, actor=actor, mode="confirm_write")

        return resolved, rel_posix, mode

    def safe_read_text(self, raw_path: str, actor: str = "agent", max_bytes: Optional[int] = None, own: bool = False) -> tuple[str, str, str, bool]:
        """Open and read a regular workspace file safely using `O_NOFOLLOW` to prevent TOCTOU symlink swaps.

        Wave U5: `max_bytes` defaults to `None` (no silent truncation; skips binary files via null-byte check).
        """
        resolved, rel_posix, mode = self.check_file_access(raw_path, op="read", actor=actor, own=own)
        # Verify the path is not a symlink pointing outside and open with O_NOFOLLOW
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(str(resolved), flags)
        except FileNotFoundError:
            raise FileNotFoundError(f"File not found: {rel_posix}")
        except OSError as e:
            self.record_audit("file_read_nofollow", actor, rel_posix, "deny", str(e))
            raise AccessDeniedByGuardrail(rel_posix, f"Unsafe file open rejected: {e}", actor=actor, mode="deny")
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise AccessDeniedByGuardrail(rel_posix, "Target is not a regular file", actor=actor, mode="deny")
            with os.fdopen(fd, "rb") as fh:
                if max_bytes is not None and int(max_bytes) > 0:
                    raw_bytes = fh.read(int(max_bytes) + 1)
                else:
                    raw_bytes = fh.read()
        except Exception:
            try:
                os.close(fd)
            except OSError:
                pass
            raise
        if b"\x00" in raw_bytes[:8192]:
            raise AccessDeniedByGuardrail(rel_posix, "Binary file rejected by safe_read_text", actor=actor, mode="deny")
        truncated = bool(max_bytes is not None and int(max_bytes) > 0 and len(raw_bytes) > int(max_bytes))
        if truncated and max_bytes is not None:
            raw_bytes = raw_bytes[: int(max_bytes)]
        text = raw_bytes.decode("utf-8", errors="replace")
        return text, rel_posix, mode, truncated

    def is_path_visible_to_agent(self, raw_path: str) -> bool:
        """Silent visibility check (zero audit spam, zero existence oracle)."""
        mode, _, resolved, rel_posix = self.evaluate_path_mode(raw_path)
        if resolved is None or mode == "deny":
            return False
        if self.is_immutable_path(rel_posix) or self.is_locked_path(rel_posix):
            return False
        return True

    def filter_visible_paths(self, rel_paths: Iterable[str], actor: str = "agent") -> list[str]:
        out: list[str] = []
        for p in rel_paths:
            if actor == "agent":
                if self.is_path_visible_to_agent(p):
                    out.append(p)
            else:
                mode, _, resolved, _ = self.evaluate_path_mode(p)
                if resolved is not None and mode != "deny":
                    out.append(p)
        return out

    # ------------------------------------------------------------------
    # Entity Tag & Lens Guardrails
    # ------------------------------------------------------------------

    def check_entity_access(
        self,
        entity: Mapping[str, Any],
        op: str = "read",
        actor: str = "agent",
        extra_deny_tags: Optional[Iterable[str]] = None,
        audit: bool = True,
    ) -> None:
        denied_tags = {plain_tag(t) for t in (*self.denied_tags(), *(extra_deny_tags or ()))}
        ent_tags = {plain_tag(t) for t in (entity.get("tags") or [])}
        hit = sorted(ent_tags & denied_tags)
        ent_id = str(entity.get("id") or entity.get("title") or "unknown")
        if hit:
            reason = f"Entity carries denied tag(s): {', '.join(hit)}"
            if audit:
                self.record_audit(f"entity_{op}", actor, ent_id, "deny", reason, {"tags": hit})
            raise AccessDeniedByGuardrail(ent_id, reason, actor=actor, mode="deny")

        uri = str(entity.get("uri") or "")
        if uri.startswith("file://"):
            rel_path = uri[len("file://") :]
            self.check_file_access(rel_path, op=op, actor=actor, audit=audit)

    def is_entity_visible(
        self,
        entity: Mapping[str, Any],
        actor: str = "agent",
        extra_deny_tags: Optional[Iterable[str]] = None,
    ) -> bool:
        try:
            self.check_entity_access(entity, op="read", actor=actor, extra_deny_tags=extra_deny_tags, audit=False)
            return True
        except AccessDeniedByGuardrail:
            return False

    def check_lens_switch(self, target_lens_id: str, current_lens_id: str, actor: str = "agent") -> tuple[bool, str]:
        if actor == "human":
            return True, "ok"
        with self._lock:
            lpol = dict(self._policy.get("lens_policy") or {})
        if not lpol.get("agent_can_switch_lens", True):
            reason = "Lens switching by agents is disabled by guardrails"
            self.record_audit("lens_switch", actor, target_lens_id, "deny", reason)
            return False, reason
        locked = set(lpol.get("locked_lenses") or [])
        if current_lens_id in locked:
            reason = f"Current lens '{current_lens_id}' is locked by guardrails"
            self.record_audit("lens_switch", actor, target_lens_id, "deny", reason)
            return False, reason
        return True, "ok"

    # ------------------------------------------------------------------
    # WebMCP Tool Policy (Tighten-Only Floor + Namespace Enforcement)
    # ------------------------------------------------------------------

    def get_webmcp_tier(self, tool_name: str) -> str:
        """Return `auto` | `confirm` | `deny` merging user floor with workspace policy (tighten-only)."""
        name = (tool_name or "").strip()
        if not name or name in MANDATORY_DENY_WEBMCP or name.startswith("studio."):
            return "deny"
        with self._lock:
            floor_wpol = self._floor.get("webmcp_policy") or {}
            repo_wpol = self._policy.get("webmcp_policy") or {}
        floor_tier = _eval_webmcp_policy(name, floor_wpol)
        repo_tier = _eval_webmcp_policy(name, repo_wpol)
        return _more_restrictive_webmcp_tier(floor_tier, repo_tier)

    def check_webmcp_namespace(
        self,
        tool_name: str,
        allowed_namespaces: Sequence[str],
        trust_mode: str = "iframe",
        source: str = "external",
    ) -> tuple[bool, str]:
        """Ensure a skin can ONLY register tools inside its declared `webmcp_namespace`.

        Mythos 5.2 hardening:
          - `RESERVED_WEBMCP_NAMESPACES` (`studio`, `fs`, `kernel`, `guardrails`, `kv`, `catalog`)
            cannot be claimed by external/workspace skins.
          - Only trusted built-in module skins (`trust_mode == "module"` and `source == "builtin"`)
            may register the narrow UI-scoped `kv.highlight_pages` visual tool.
          - Kernel core tools exclusively own `catalog.query`, `kv.apply_ids`, and KV mutations.
        """
        name = (tool_name or "").strip()
        if "." not in name:
            return False, f"WebMCP tool '{name}' must be namespaced (e.g. '<ns>.<action>')"
        ns = name.split(".", 1)[0]
        allowed = {str(n).strip() for n in allowed_namespaces if str(n).strip()}
        if trust_mode == "iframe" and ns in IFRAME_RESERVED_WEBMCP_NAMESPACES:
            return False, f"Reserved namespace '{ns}.*' cannot be registered by iframe skins"
        if ns in RESERVED_WEBMCP_NAMESPACES:
            if (
                ns == "kv"
                and trust_mode == "module"
                and source == "builtin"
                and name in TRUSTED_BUILTIN_KV_UI_TOOLS
                and "kv" in allowed
            ):
                return True, "ok"
            if (
                ns == "cockpit"
                and trust_mode == "module"
                and source == "builtin"
                and "cockpit" in allowed
            ):
                return True, "ok"
            return False, f"Reserved kernel namespace '{ns}.*' cannot be registered by skins"
        if ns not in allowed:
            return False, f"Tool '{name}' outside skin's declared webmcp_namespace ({sorted(allowed)})"
        return True, "ok"

    def get_mcp_rule(self, server_id: str, tool_name: str) -> str:
        """What the rules say about a tool of a connected server: "deny", "confirm" (it asks each time) or nothing, and then the person's choice for it counts."""
        with self._lock:
            self._look_again()
            rule = self._policy.get("mcp_policy") or {}
        names = {tool_name, f"mcp.{server_id}.{tool_name}"}
        if names.intersection(map(str, _as_list(rule.get("deny_tools"), "deny_tools"))):
            return "deny"
        mode = str(rule.get("default_tool_mode") or "auto").strip().lower()
        if mode == "auto" or names.intersection(map(str, _as_list(rule.get("allowed_auto_tools"), "allowed_auto_tools"))):
            return ""
        return "deny" if mode == "deny" else "confirm"

    def get_default_tool_ttl(self) -> int:
        with self._lock:
            mpol = self._policy.get("mcp_policy") or {}
            return max(1, int(mpol.get("default_tool_ttl_turns", 2)))

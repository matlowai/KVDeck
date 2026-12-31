"""Pi-inspired minimalist workspace tools (`read`, `write`, `edit`, `bash`) wired to KV Bricks.

Key shift from append-only coding agents:
  - `read(path)` mounts the file as an addressable KV brick in VRAM (returning a compact
    manifest handle + optional line window instead of pasting the full file into chat history).
  - `write(path, content)` and `edit(path, old_text, new_text)` pass through veto-capable
    pre-action gates (`on_before_write`, `on_before_edit` + `ConstitutionalWatcher`) BEFORE
    touching disk, then hot-patch ONLY that single KV brick (0 ms cascade on neighbors!).
  - `bash(command)` passes through `on_before_bash`, hashes tracked workspace files before
    and after execution, runs inside `workspace_root` with BLAS/OpenMP thread caps
    (`OMP_NUM_THREADS=8`), and automatically refreshes any tracked files mutated on disk!
"""
from __future__ import annotations

import codecs
import difflib
import hashlib
import os
import re
import selectors
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Collection, Iterable, Mapping, Optional, Sequence

from kvlink import project_python, whose_code
from kvlink.edits_made import ALREADY, EditsMade, not_to_make
from kvlink.git_safe import ignored_paths
from kvlink.folder_walk import PICTURE_LIMIT, walk_names, walk_place
from kvlink.shown_name import name_meant, shown_name

from .extensions import GateDecision
from .footprint_memoizer import PytestSubprocessMemoizer, parse_memoizable_pytest_command

if TYPE_CHECKING:
    from kvlink.studio.cuts import CutList
    from kvlink.studio.guardrails import GuardrailsEngine
    from kvlink.studio.hidden_output import HiddenOutput

_BASH_SCAN_SKIP_DIRS = frozenset({
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    ".venv",
    "venv",
    ".kv_os",
    ".kvstudio",
    "target",
    "dist",
    "build",
})


class _Stats(dict):
    """`(mtime_ns, size)` of the files of the workspace, taken before or after a command."""

    end: Optional[list] = None  # where the walk stopped, if the folder was too large for it


class FileNotLoaded(RuntimeError):
    """A file could not be compiled. It is not loaded, all other files are as before."""

    def __init__(self, rel_path: str, reason: Exception, alone: bool) -> None:
        why = str(reason)
        if "context" in why and not isinstance(reason, WorkspaceSecurityError):  # "prompt of N tokens exceeds this server's context", "sequence exceeds model context"
            why = (
                "it is too long for the model's context." if alone
                else "the loaded files fill the model's context. Take one out with /yoink FILE, then load it again."
            )
        self.rel_path = rel_path
        super().__init__(f"{shown_name(rel_path)} is not loaded: {why}")


class WorkspaceSecurityError(PermissionError):
    """Raised when a tool attempts to escape `workspace_root` or access hidden files."""


class FileHidden(WorkspaceSecurityError, FileNotFoundError):
    """Guardrails hides the file. A model hears what it hears of a file that does not exist, a person which rule it is."""


_HASHLINE_ANCHOR_RE = re.compile(r"^\s*(\d+)\s*:\s*([0-9a-fA-F]{2,8})\s*$")

_PI_STYLE_ALIASES: dict[str, dict[str, str]] = {
    "read": {"path": "file_path", "filepath": "file_path", "file": "file_path", "filename": "file_path"},
    "write": {"path": "file_path", "filepath": "file_path", "file": "file_path", "filename": "file_path", "text": "content"},
    "edit": {
        "path": "file_path",
        "filepath": "file_path",
        "file": "file_path",
        "filename": "file_path",
        "old_str": "old_string",
        "old_text": "old_string",
        "new_str": "new_string",
        "new_text": "new_string",
    },
    "bash": {"cmd": "command", "shell_command": "command"},
}

_PI_STYLE_ALLOWED: dict[str, frozenset[str]] = {
    "read": frozenset({"file_path", "mount_to_kv", "start_line", "end_line", "hashline"}),
    "write": frozenset({"file_path", "content", "sync_kv"}),
    "edit": frozenset({"file_path", "old_string", "new_string", "hashline_edits", "sync_kv"}),
    "bash": frozenset({"command", "timeout"}),
}

_KVDECK_STYLE_ALIASES: dict[str, dict[str, str]] = {
    "read": {"file_path": "path", "filepath": "path", "file": "path", "filename": "path"},
    "write": {
        "file_path": "path",
        "filepath": "path",
        "file": "path",
        "filename": "path",
        "text": "content",
        "body": "content",
    },
    "edit": {
        "file_path": "path",
        "filepath": "path",
        "file": "path",
        "filename": "path",
        "old_str": "old_text",
        "old_string": "old_text",
        "new_str": "new_text",
        "new_string": "new_text",
        "edits": "hashline_edits",
    },
    "bash": {"cmd": "command", "shell_command": "command"},
}

_KVDECK_STYLE_ALLOWED: dict[str, frozenset[str]] = {
    "read": frozenset({"path", "mount_to_kv", "start_line", "end_line", "hashline"}),
    "write": frozenset({"path", "content", "sync_kv"}),
    "edit": frozenset({"path", "old_text", "new_text", "hashline_edits", "sync_kv"}),
    "bash": frozenset({"command", "timeout"}),
}


def normalize_cosmetic_aliases(
    tool_name: str,
    arguments: Optional[Mapping[str, Any]],
    *,
    style: str = "kvdeck",
) -> dict[str, Any]:
    """Silently normalize cosmetic argument aliases and strip unknown keys.

    - `style="pi"`: maps `old_str` -> `old_string`, `new_str` -> `new_string`, `path` -> `file_path`, strips unknown keys.
    - `style="kvdeck"`: maps `old_str`/`old_string` -> `old_text`, `new_str`/`new_string` -> `new_text`, `file_path` -> `path`, strips unknown keys.
    """
    tname = str(tool_name or "").strip().lower()
    raw = dict(arguments or {})
    if style == "pi":
        alias_map = _PI_STYLE_ALIASES.get(tname)
        allowed = _PI_STYLE_ALLOWED.get(tname)
    else:
        alias_map = _KVDECK_STYLE_ALIASES.get(tname)
        allowed = _KVDECK_STYLE_ALLOWED.get(tname)
    if alias_map is None or allowed is None:
        return raw

    out: dict[str, Any] = {}
    # First copy already-canonical keys so explicit canonical args take precedence over aliases
    for k, v in raw.items():
        if k in allowed:
            out[k] = v
    # Then fill from cosmetic aliases when canonical key was not supplied
    for k, v in raw.items():
        if k in alias_map:
            canon = alias_map[k]
            if canon not in out and canon in allowed:
                out[canon] = v
    return out


def compute_line_hash(line_text: str) -> str:
    """Return a compact 3-hex-char content hash for `hashline` (`line:hash| text`) anchors."""
    return hashlib.sha256(str(line_text).encode("utf-8", errors="replace")).hexdigest()[:3]


def format_hashline_text(
    text: str,
    *,
    start_line: int = 1,
    end_line: Optional[int] = None,
) -> str:
    """Render file lines in `line:hash| text` format for drift-proof local-model edits."""
    lines = str(text or "").splitlines()
    if not lines:
        return ""
    s = max(1, int(start_line or 1))
    e = min(len(lines), int(end_line or len(lines)))
    if s > e:
        return ""
    return "\n".join(f"{i}:{compute_line_hash(lines[i - 1])}| {lines[i - 1]}" for i in range(s, e + 1))


def parse_hashline_anchor(anchor: str) -> tuple[int, str]:
    """Parse a `line:hash` anchor (e.g. `'12:a3f'`) into `(12, 'a3f')`."""
    m = _HASHLINE_ANCHOR_RE.match(str(anchor or ""))
    if not m:
        raise ValueError(f"Invalid hashline anchor {anchor!r}; expected '<line>:<hex_hash>' (e.g. '12:a3f')")
    return int(m.group(1)), m.group(2).lower()


def _format_edit_collision_error(rel_str: str, before: str, old_text: str, count: int) -> str:
    """Build a self-healing multi-match error reporting exact line numbers and surrounding snippets."""
    lines = before.splitlines()
    match_blocks: list[str] = []
    search_pos = 0
    for occ_idx in range(1, min(count, 8) + 1):
        pos = before.find(old_text, search_pos)
        if pos == -1:
            break
        search_pos = pos + max(1, len(old_text))
        start_ln = before.count("\n", 0, pos) + 1
        span_lines = max(1, old_text.count("\n") + 1)
        end_ln = min(len(lines), start_ln + span_lines - 1)
        ctx_s = max(1, start_ln - 1)
        ctx_e = min(len(lines), end_ln + 1)
        snippet_lines = [f"    {ln}: {lines[ln - 1]}" for ln in range(ctx_s, ctx_e + 1)]
        match_blocks.append(f"  Match #{occ_idx} (lines {start_ln}-{end_ln}):\n" + "\n".join(snippet_lines))
    return (
        f"Target string matched {count} times in {rel_str}; include more surrounding context to disambiguate:\n"
        + "\n".join(match_blocks)
    )


def _format_edit_not_found_error(rel_str: str, before: str, old_text: str) -> str:
    """Build a self-healing not-found error with closest line hint when available."""
    lines = before.splitlines()
    first_probe = next((ln.strip() for ln in old_text.splitlines() if ln.strip()), "")
    if first_probe and lines:
        stripped = [ln.strip() for ln in lines]
        close = difflib.get_close_matches(first_probe, stripped, n=2, cutoff=0.55)
        if close:
            hints: list[str] = []
            for cand in close:
                try:
                    idx = stripped.index(cand) + 1
                    hints.append(f"  line {idx}: {lines[idx - 1]}")
                except ValueError:
                    continue
            if hints:
                return (
                    f"Exact target string not found in {rel_str}. Closest line(s):\n"
                    + "\n".join(hints)
                )
    return f"Exact target string not found in {shown_name(rel_str)}"


def text_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:12]


def is_text(raw: bytes) -> bool:
    return b"\x00" not in raw[:4096]


def _hash_file_bytes(path: Path) -> Optional[str]:
    if not path.exists() or not path.is_file():
        return None
    try:
        data = path.read_bytes()
    except OSError:
        return None
    return hashlib.sha256(data).hexdigest()


def _extract_veto(gate_res: Any, tool_name: str, target_info: dict[str, Any]) -> Optional[dict[str, Any]]:
    if gate_res is None or gate_res is True:
        return None
    if isinstance(gate_res, GateDecision):
        if gate_res.allowed:
            return None
        return {
            "ok": False,
            "vetoed": True,
            "tool": tool_name,
            **target_info,
            "reasons": list(gate_res.reasons),
            "violations": list(gate_res.findings),
            "gate": gate_res.to_dict(),
        }
    if gate_res is False:
        return {
            "ok": False,
            "vetoed": True,
            "tool": tool_name,
            **target_info,
            "reasons": [f"Pre-action gate vetoed {tool_name}"],
            "violations": [],
        }
    if isinstance(gate_res, Mapping):
        if gate_res.get("allowed") is False or gate_res.get("vetoed") is True or gate_res.get("veto") is True:
            reasons = list(gate_res.get("reasons") or [])
            if not reasons and gate_res.get("reason"):
                reasons = [str(gate_res["reason"])]
            return {
                "ok": False,
                "vetoed": True,
                "tool": tool_name,
                **target_info,
                "reasons": reasons or [f"Pre-action gate vetoed {tool_name}"],
                "violations": list(gate_res.get("violations") or gate_res.get("findings") or []),
                "gate": dict(gate_res),
            }
    return None


class CutWaits(WorkspaceSecurityError):
    """A passage was cut out of the file, and nobody can tell where it is now. The person has to decide, in the studio."""

    def __init__(self, rel_path: str, reason: str) -> None:
        self.reason = f"{reason}. Open this folder in KVDeck Studio, Memory Lab asks what to do."
        super().__init__(f"{shown_name(rel_path)} is not loaded: {self.reason}")


class WorkspaceKVTools:
    """Minimalist 4-tool workspace core backed by live KV brick mount/patch callbacks & pre-action gates."""

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        on_mount_file: Callable[[str, str], dict[str, Any]],
        on_patch_file: Callable[[str, str], dict[str, Any]],
        on_before_write: Optional[Callable[[str, str], Any]] = None,
        on_before_edit: Optional[Callable[[str, str, str, str], Any]] = None,
        on_before_bash: Optional[Callable[[str], Any]] = None,
        on_list_tracked_files: Optional[Callable[[], Sequence[str]]] = None,
        on_file_deleted: Optional[Callable[[str], Any]] = None,
        enable_pytest_memo: bool = False,
        mcp_registry: Optional[Any] = None,
        on_before_mcp_call: Optional[Callable[[dict[str, Any]], Any]] = None,
        rules: Optional["GuardrailsEngine"] = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self._rules = rules
        self._cuts: Optional["CutList"] = None
        self.named: set[str] = set()  # hidden files that the person has loaded by naming them, in this chat
        self.asks_first: Callable[[], bool] = lambda: False  # the setting "Commands of the coding agent"
        self.just_named: set[str] = set()  # of these, by a yes to a question while this answer is made
        self.given: set[str] = set()  # hidden files that nobody can load, and whose text in an output the person lets the model read
        self.by_yes: set[str] = set()  # of `named`: by a yes to a question and not by /mount. It ends with the talk
        self.just_shown: set[str] = set()  # files whose text a command has shown the model while this answer is made
        self._no: set[str] = set()  # files that the person has said no to while this answer is made
        self._yes_to_all = False  # commands of this answer
        self._made_by_commands: set[str] = set()  # what stands there can be a copy of a hidden file
        self._with_server_keys: set[str] = set()  # files that a command has made and that hold a key of a connected server
        self._output: Optional["HiddenOutput"] = None
        self._sizes: dict[str, int] = {}  # of the files at the last command
        self._printed: list[tuple[str, frozenset[str]]] = []  # outputs that this answer has got, and what was hidden then
        self._hiding: Any = None  # `what_hides` when they were looked at last
        self._on_mount_file = on_mount_file
        self._on_patch_file = on_patch_file
        self._on_before_write = on_before_write
        self._on_before_edit = on_before_edit
        self._on_before_bash = on_before_bash
        self._on_list_tracked_files = on_list_tracked_files
        self._on_file_deleted = on_file_deleted
        self._mcp_registry = mcp_registry
        self._on_before_mcp_call = on_before_mcp_call
        self._touched_files: set[str] = set()
        self.known: dict[str, str] = {}  # file -> `text_sha` of the text that the model had of it last: read, loaded or written by itself
        self._edits_made = EditsMade()
        self._over: list[Any] = []  # commands (`CommandOver`) of which nobody has said yet what they left running
        self._no_bash_now = threading.Event()
        self._no_bash_now.set()
        self.enable_pytest_memo: bool = bool(enable_pytest_memo)
        self.pytest_memoizer: Optional[PytestSubprocessMemoizer] = (
            PytestSubprocessMemoizer(self.workspace_root) if self.enable_pytest_memo else None
        )

    @property
    def rules(self) -> "GuardrailsEngine":
        """The rules of KVDeck Studio for this folder. There is no second list here."""
        if self._rules is None:
            from kvlink.studio.guardrails import GuardrailsEngine  # here, to keep the import of this module light

            self._rules = GuardrailsEngine(self.workspace_root)
        return self._rules

    def server_keys(self) -> Any:
        """The keys of connected servers (`studio.server_keys`), to take them out of what a model reads."""
        from kvlink.studio.server_keys import of_chat  # here, to keep the import of this module light

        return of_chat(self.rules, self._mcp_registry)

    def _mark_in(self, text: str) -> dict[str, str]:
        """What is said when our mark went into a file or a command: there it is no key."""
        from kvlink.studio.key_texts import MARK_WRITTEN, NOT_SHOWN
        from kvlink.studio.server_keys import NONE

        return {"note": MARK_WRITTEN} if NOT_SHOWN in text and self.server_keys() != NONE else {}

    def holds_server_key(self, rel_str: str) -> str:
        """Why no model gets this file, or nothing: a command has copied the key of a connected server into it. The person can load it by its name."""
        if rel_str not in self._with_server_keys or rel_str in self.named or not self.rules.switches.on("hide_secret_files"):
            return ""
        return f"{shown_name(rel_str)} is not loaded: it holds a key of a connected server. A command shows the rest of it."

    def may_load(self, path: str, *, person: bool = False) -> bool:
        """Whether a model may see this file, or with `person` whether it may be loaded because the person names it."""
        return not (self.rules.refuses_by_name(path) if person else self.rules.hides_from_models(path))

    def may_refresh(self, rel_path: str) -> bool:
        """As `may_load` for a model, and also a file that the person has named: it belongs to the talk."""
        return self.may_load(rel_path) or rel_path in self.named and self.may_load(rel_path, person=True)

    def git_ignored(self) -> frozenset[str]:
        """What is left out of lists and search because Git ignores it, with the switch `hide_git_ignored` on. Files that the person has named stay."""
        if not self.rules.switches.on("hide_git_ignored"):
            return frozenset()
        return frozenset(i for i in ignored_paths(self.workspace_root) if not any(n == i or n.startswith(i + "/") for n in self.named))

    def may_enter(self, folder: str) -> bool:
        """Whether there can be a file in this folder that a model may see."""
        return not self.rules.hides_folder(folder) or any(name.startswith(folder + "/") for name in self.named)

    def why_not(self, path: str) -> str:
        """For the person: what keeps this file out."""
        return self.rules.refuses_by_name(path) or f"your Guardrails or KVDeck's own list hide it from models. /mount {shown_name(path)} loads it."

    # Passages that the person cut out of a file in the studio. A cut counts in the whole file as it is on disk, so every text
    # that is loaded or shown is read again from there and goes through `without_cuts` once.

    @property
    def cuts(self) -> "CutList":
        if self._cuts is None:
            from kvlink.studio.cuts import list_for_chat

            self._cuts = list_for_chat(self.workspace_root, self.rules.audit_path)
        return self._cuts

    def damage(self) -> list[str]:
        """What to tell the person at the start: rules or cuts that cannot be read, one line each."""
        lost = self.damaged_cuts()
        shut = f"{self.cuts.closed[0].upper()}{self.cuts.closed[1:]}. If you cut something out of a file in KVDeck Studio, it is loaded here." if self.cuts.closed else ""
        return [line for line in (self.rules.damage(), lost, shut, self.rules.not_followed()) if line]

    def damaged_cuts(self) -> str:
        self.cuts.look()
        return f"{self.cuts.damage[0].upper()}{self.cuts.damage[1:]}, so no file is loaded. Open this folder in KVDeck Studio to decide." if self.cuts.damage else ""

    def _cut_name(self, rel_path: str) -> str:
        from kvlink.studio.cuts import one_name

        return one_name(rel_path)

    def has_cut(self, rel_path: str) -> bool:
        return not self.cuts.empty() and self.cuts.touches(self._cut_name(rel_path))

    def cut_state(self, rel_path: str) -> int:
        """Changes when another text of the file may be shown although the file is the same. 0: nothing is cut out."""
        return self.cuts.version + 1 if self.has_cut(rel_path) else 0

    def without_cuts(self, rel_path: str, whole: str) -> str:
        """What may be loaded of this text of the file. Raises CutWaits."""
        if not self.has_cut(rel_path):
            return whole
        from kvlink.studio.cuts import CutUnclear

        try:
            return self.cuts.apply(self._cut_name(rel_path), whole).text
        except CutUnclear as exc:
            raise CutWaits(rel_path, exc.reason) from exc

    def cut_text(self, path: Path) -> Optional[str]:
        """What is left of a file that something was cut out of. None: nothing was. Empty: nobody can tell what."""
        if self.cuts.empty():
            return None
        real = path.resolve()
        if not real.is_relative_to(self.workspace_root) or not self.has_cut(rel := real.relative_to(self.workspace_root).as_posix()):
            return None
        try:
            return self.without_cuts(rel, real.read_bytes().decode("utf-8", errors="replace"))
        except CutWaits:
            return ""

    def text_of(self, rel_path: str, full: Path) -> str:
        """The text of a file as it may be shown. Raises CutWaits."""
        if not self.has_cut(rel_path):
            return full.read_text(encoding="utf-8", errors="replace")
        return self.without_cuts(rel_path, full.read_bytes().decode("utf-8", errors="replace"))

    def locate(self, rel_path: str) -> tuple[str, Path]:
        """Name and place of a path in the workspace. Asks no rule."""
        raw = str(rel_path or "").strip()
        if not raw:
            raise WorkspaceSecurityError("Path must be non-empty")
        candidate = (self.workspace_root / raw).resolve()
        try:
            rel = candidate.relative_to(self.workspace_root)
        except ValueError as exc:
            raise WorkspaceSecurityError(f"Path escapes workspace root: {rel_path!r}") from exc
        return rel.as_posix(), candidate

    def is_there(self, name: str) -> bool:
        """Whether a file has this name, allowed or not."""
        return bool(name.strip()) and os.path.isfile(self.workspace_root / name_meant(name, self.workspace_root))

    def resolve_safe_path(self, rel_path: str, *, person: bool = False) -> tuple[str, Path]:
        """As `locate`, for a file that is allowed. `person`: the person has typed this name, it is not a model that asks.

        A model may also have what the person has named before: who loads a file and says "change it" means that file."""
        rel_path = name_meant(str(rel_path or ""), self.workspace_root)
        rel_str, candidate = self.locate(rel_path)
        raw = rel_path.strip()
        if not self.may_load(raw, person=person or rel_str in self.named):
            name = os.path.relpath(os.path.normpath(self.workspace_root / raw), self.workspace_root)  # not where a link leads
            raise FileHidden(f"{shown_name(name)} is not loaded: {self.why_not(raw)}" if person else f"Workspace file not found: {shown_name(name)}")
        if not person and (why := self.holds_server_key(rel_str)):
            raise WorkspaceSecurityError(why)
        return rel_str, candidate

    def read(
        self,
        path: str,
        *,
        mount_to_kv: bool = True,
        start_line: Optional[int] = None,
        end_line: Optional[int] = None,
        hashline: bool = False,
        person: bool = False,
    ) -> dict[str, Any]:
        """Read a workspace file and mount it directly onto the live KV bus (supports opt-in `hashline` mode)."""
        rel_str, full = self.resolve_safe_path(path, person=person)
        if not os.path.isfile(full):  # also for a name that is longer than a name can be
            raise FileNotFoundError(f"Workspace file not found: {shown_name(rel_str)}")
        raw_bytes = full.read_bytes()
        self.resolve_safe_path(path, person=person)  # it can have become another file since it was asked for
        if b"\x00" in raw_bytes[:4096]:
            raise ValueError(f"Refusing to mount binary file: {shown_name(rel_str)}")
        try:
            text = self.without_cuts(rel_str, raw_bytes.decode("utf-8", errors="replace"))
        except CutWaits:
            if person:
                raise
            from kvlink.studio.cuts import WAITS

            raise WorkspaceSecurityError(WAITS) from None
        lines = text.splitlines()
        self._touched_files.add(rel_str)
        if not person:
            self.known[rel_str] = text_sha(text)

        kv_info: Optional[dict[str, Any]] = None
        if person and not self.may_load(rel_str):  # one that is hidden only later is not meant by this
            self.named.add(rel_str)
            self.by_yes.discard(rel_str)
        if mount_to_kv:
            kv_info = self._on_mount_file(rel_str, text)

        snippet: Optional[str] = None
        if hashline:
            s = max(1, int(start_line or 1))
            e = min(len(lines), int(end_line or len(lines)))
            snippet = format_hashline_text(text, start_line=s, end_line=e)
        elif start_line is not None or end_line is not None:
            s = max(1, int(start_line or 1))
            e = min(len(lines), int(end_line or len(lines)))
            snippet = "\n".join(f"{i}: {lines[i - 1]}" for i in range(s, e + 1))
        elif lines:
            max_default_lines = 250
            e = min(len(lines), max_default_lines)
            snippet = "\n".join(f"{i}: {lines[i - 1]}" for i in range(1, e + 1))
            if len(lines) > max_default_lines:
                snippet += f"\n... [{len(lines) - max_default_lines} more lines; pass start_line/end_line to view]"

        res: dict[str, Any] = {
            "ok": True,
            "tool": "read",
            "path": rel_str,
            "total_lines": len(lines),
            "bytes": len(raw_bytes),
            "mounted_to_kv": bool(mount_to_kv),
            "kv": kv_info,
            "snippet": snippet,
        }
        if hashline:
            res["hashline"] = True
        return res

    def _knows(self, rel_str: str, raw: bytes) -> bool:
        """Whether the model had this very text of the file. Line ends do not count."""
        from kvlink.studio.line_ends import plain, text_of

        text = text_of(raw)
        return self.known.get(rel_str) in (text_sha(text), text_sha(plain(text)))

    def _knows_now(self, rel_str: str) -> bool:
        try:
            return self._knows(rel_str, (self.workspace_root / rel_str).read_bytes())
        except OSError:
            return False

    def _learn(self, rel_str: str) -> None:
        try:
            self.known[rel_str] = text_sha((self.workspace_root / rel_str).read_bytes().decode("utf-8", errors="replace"))
        except OSError:
            self.known.pop(rel_str, None)

    def _refuse_unseen_change(self, rel_str: str, raw: Optional[bytes]) -> None:
        """Before the model writes a whole file: what somebody else changed since it had the file would be lost."""
        if rel_str not in self.known or raw is not None and self._knows(rel_str, raw):
            return
        if raw is None:
            del self.known[rel_str]  # so that it can be made anew
            raise ValueError(f"{shown_name(rel_str)} was deleted or renamed since you read it, not by you. Nothing is written. If it is to exist again, write it once more.")
        raise ValueError(f"{shown_name(rel_str)} has changed since you read it, not by you. Nothing is written. Read it again, then write it.")

    def _put(
        self, rel_str: str, full: Path, old: Optional[bytes], text: str, sync_kv: bool, *, whole: bool = False,
    ) -> tuple[int, Optional[dict[str, Any]]]:
        """Write `text` over `old`. Lines that did not change keep their bytes, and the brick gets the text as it is in the file.
        `whole`: the model has written all of it."""
        from kvlink.studio.line_ends import as_before, text_of

        from kvlink.studio.key_texts import NOT_SHOWN

        if old is not None and NOT_SHOWN in text and NOT_SHOWN not in (now := text_of(old)) and self.server_keys().out_of(now) != now:
            raise ValueError(f"In your text stands {NOT_SHOWN} in the place of a key that you were not shown. Writing it would lose the key. Change other places with edit.")
        data = as_before(old, text)
        knows = whole or old is not None and self._knows(rel_str, old)
        try:
            full.write_bytes(data)
        except OSError:
            if old is not None:  # the disk is full, for instance: the file is empty now, or a part of the new text
                full.write_bytes(old)
            raise
        self._touched_files.add(rel_str)
        if knows:
            self.known[rel_str] = text_sha(text_of(data))
        return len(data), self._on_patch_file(rel_str, text_of(data)) if sync_kv else None

    def write(self, path: str, content: str, *, sync_kv: bool = True) -> dict[str, Any]:
        """Write/overwrite a file inside workspace (gated before disk write) and CoW hot-patch its KV brick."""
        rel_str, full = self.resolve_safe_path(path)
        if full.is_file() and self.has_cut(rel_str):  # the model does not know the whole text and would delete the rest
            from kvlink.studio.cuts import WAITS, WHOLE

            raise WorkspaceSecurityError(WAITS if self.cuts.damage else WHOLE.format("edit"))
        if self._on_before_write is not None:
            veto = _extract_veto(self._on_before_write(rel_str, content), "write", {"path": rel_str})
            if veto is not None:
                return veto

        old = full.read_bytes() if full.is_file() else None
        self._refuse_unseen_change(rel_str, old)
        full.parent.mkdir(parents=True, exist_ok=True)
        size, kv_info = self._put(rel_str, full, old, content, sync_kv, whole=True)
        return {
            "ok": True,
            "tool": "write",
            "path": rel_str,
            "bytes": size,
            **({"created": True} if old is None else {}),
            **self._mark_in(content),
            "kv_patched": bool(sync_kv),
            "kv": kv_info,
        }

    def edit(
        self,
        path: str,
        old_text: Optional[str] = None,
        new_text: Optional[str] = None,
        *,
        sync_kv: bool = True,
        hashline_edits: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> dict[str, Any]:
        """Exact string-replacement (or opt-in `hashline_edits`) patch with self-healing collisions & O(1) CoW KV refresh."""
        if hashline_edits is not None:
            return self.edit_hashline(path, hashline_edits, sync_kv=sync_kv)
        if old_text is None or new_text is None:
            raise ValueError("edit requires either (old_text, new_text) or hashline_edits")
        rel_str, full = self.resolve_safe_path(path)
        if not full.exists():
            raise FileNotFoundError(f"Workspace file not found: {shown_name(rel_str)}")
        from kvlink.studio.line_ends import plain, text_of

        raw = full.read_bytes()
        before, old_text, new_text = plain(text_of(raw)), plain(old_text), plain(new_text)
        beside = self._edit_beside_cuts(rel_str, text_of(raw), old_text, new_text) if self.has_cut(rel_str) else None
        if beside is not None:
            before = beside["seen"]  # the file with its gaps
        if self._edits_made.stands(rel_str, before, old_text, new_text):
            return {"ok": True, "tool": "edit", "path": rel_str, "replaced": 0, "note": ALREADY.format(path=shown_name(rel_str))}
        count = before.count(old_text)
        if count == 0:
            from kvlink.studio.edit_miss import edit_miss

            said = edit_miss(before, shown_name(rel_str), old_text, new_text, tool="edit", read="read")
            raise ValueError(said or _format_edit_not_found_error(shown_name(rel_str), before, old_text))
        if count > 1:
            raise ValueError(_format_edit_collision_error(shown_name(rel_str), before, old_text, count))
        after = before.replace(old_text, new_text, 1)

        if self._on_before_edit is not None:
            veto = _extract_veto(
                self._on_before_edit(rel_str, old_text, new_text, after),
                "edit",
                {"path": rel_str},
            )
            if veto is not None:
                return veto

        self._edits_made.add(rel_str, old_text, new_text)
        _, kv_info = self._put(rel_str, full, raw, after if beside is None else beside["updated"], sync_kv)
        return {
            "ok": True,
            "tool": "edit",
            "path": rel_str,
            "replaced": 1,
            **self._mark_in(new_text),
            "kv_patched": bool(sync_kv),
            "kv": kv_info,
        }

    def edits_not_to_make(self, calls: Sequence[tuple[str, Mapping[str, Any]]]) -> dict[int, dict[str, Any]]:
        """The tool calls of one answer, before the first is run -> the results of those edits that are left out (`edits_made.one_version`)."""
        from kvlink.studio.line_ends import plain, text_of

        def edit_of(name: str, args: Mapping[str, Any]) -> Optional[tuple[str, str, str]]:
            path, old, new = (args.get(k) for k in ("path", "old_text", "new_text"))
            if name != "edit" or not (isinstance(path, str) and isinstance(old, str) and isinstance(new, str)):
                return None
            try:
                rel = self.resolve_safe_path(path)[0]
                return None if self.has_cut(rel) else (rel, plain(old), plain(new))  # edits beside a cut are looked at one by one
            except Exception:
                return None  # the edit itself says what is wrong

        def read(rel: str) -> Optional[str]:
            try:
                return plain(text_of((self.workspace_root / rel).read_bytes()))
            except OSError:
                return None

        edits = [edit_of(name, args) for name, args in calls]
        return {
            i: {"ok": ok, "tool": "edit", "path": edits[i][0], "replaced": 0, "note" if ok else "error": say}
            for i, (ok, say) in not_to_make(edits, read).items()
        }

    def _edit_beside_cuts(self, rel_str: str, whole: str, old_text: str, new_text: str) -> dict[str, Any]:
        """As the studio lets its agents edit such a file: away from the cut."""
        from kvlink.studio import cuts

        def apply(text: str) -> cuts.AfterCuts:
            return self.cuts.apply(self._cut_name(rel_str), text)

        try:
            done = cuts.edit_beside(apply(whole), whole, old_text, new_text, apply)
        except cuts.CutUnclear:
            raise WorkspaceSecurityError(cuts.WAITS) from None
        if done.get("error"):
            raise WorkspaceSecurityError(done["error"])
        return done

    def edit_hashline(
        self,
        path: str,
        edits: Sequence[Mapping[str, Any]],
        *,
        sync_kv: bool = True,
    ) -> dict[str, Any]:
        """Apply drift-proof `line:hash| text` edits (verifying every line hash before gating & writing)."""
        rel_str, full = self.resolve_safe_path(path)
        if not full.exists():
            raise FileNotFoundError(f"Workspace file not found: {shown_name(rel_str)}")
        if self.has_cut(rel_str):
            from kvlink.studio.cuts import WAITS

            raise WorkspaceSecurityError(WAITS if self.cuts.damage else "The person cut something out of this file. Change it with old_text and new_text, not by line numbers.")
        if not edits:
            raise ValueError("hashline_edits must be a non-empty list of edits")

        from kvlink.studio.line_ends import plain, text_of

        raw = full.read_bytes()
        before = plain(text_of(raw))
        lines = before.splitlines()
        with_ends = before.splitlines(keepends=True)  # not each of them ends with a line feed: a form feed counts too

        parsed_ops: list[tuple[int, int, str, list[str]]] = []
        for idx, item in enumerate(edits, start=1):
            if not isinstance(item, Mapping):
                raise ValueError(f"hashline edit #{idx} must be an object")
            if "anchor" in item and item["anchor"] is not None:
                s_ln, s_hash = parse_hashline_anchor(str(item["anchor"]))
            elif "line" in item and "hash" in item:
                s_ln, s_hash = int(item["line"]), str(item["hash"]).strip().lower()
            else:
                raise ValueError(f"hashline edit #{idx} requires 'anchor' ('line:hash') or ('line', 'hash')")

            if s_ln < 1 or s_ln > len(lines):
                raise ValueError(f"hashline edit #{idx}: line {s_ln} out of range (1..{len(lines)}) in {shown_name(rel_str)}")
            actual_s_hash = compute_line_hash(lines[s_ln - 1])
            if actual_s_hash != s_hash:
                raise ValueError(
                    f"hashline mismatch in {shown_name(rel_str)} at line {s_ln}: expected {s_ln}:{s_hash}, "
                    f"current line is `{s_ln}:{actual_s_hash}| {lines[s_ln - 1]}`"
                )

            if item.get("end_anchor") is not None:
                e_ln, e_hash = parse_hashline_anchor(str(item["end_anchor"]))
                if e_ln < s_ln or e_ln > len(lines):
                    raise ValueError(
                        f"hashline edit #{idx}: end_anchor line {e_ln} out of range ({s_ln}..{len(lines)}) in {shown_name(rel_str)}"
                    )
                actual_e_hash = compute_line_hash(lines[e_ln - 1])
                if actual_e_hash != e_hash:
                    raise ValueError(
                        f"hashline end_anchor mismatch in {shown_name(rel_str)} at line {e_ln}: expected {e_ln}:{e_hash}, "
                        f"current line is `{e_ln}:{actual_e_hash}| {lines[e_ln - 1]}`"
                    )
            else:
                e_ln = s_ln

            raw_new = item.get("new_text")
            if raw_new is None:
                raw_new = item.get("new_string", item.get("new_str", ""))
            new_str = str(raw_new)
            new_lines_list = [] if (bool(item.get("delete")) and new_str == "") else (new_str.splitlines() if new_str else [""])
            old_chunk = "\n".join(lines[s_ln - 1 : e_ln])
            parsed_ops.append((s_ln, e_ln, old_chunk, new_lines_list))

        # Verify non-overlapping ranges and apply bottom-up so earlier line numbers stay exact
        sorted_check = sorted(parsed_ops, key=lambda x: (x[0], x[1]))
        for i in range(1, len(sorted_check)):
            if sorted_check[i][0] <= sorted_check[i - 1][1]:
                raise ValueError(
                    f"Overlapping hashline edits in {shown_name(rel_str)}: lines {sorted_check[i - 1][0]}-{sorted_check[i - 1][1]} "
                    f"and {sorted_check[i][0]}-{sorted_check[i][1]}"
                )

        updated = list(with_ends)
        last_end = with_ends[-1][len(lines[-1]) :]
        old_summaries: list[str] = []
        new_summaries: list[str] = []
        for s_ln, e_ln, old_chunk, new_lines_list in sorted(parsed_ops, key=lambda x: x[0], reverse=True):
            end = with_ends[e_ln - 1][len(lines[e_ln - 1]) :]
            updated[s_ln - 1 : e_ln] = [f"{line}\n" for line in new_lines_list[:-1]] + [f"{line}{end}" for line in new_lines_list[-1:]]
            old_summaries.append(old_chunk)
            new_summaries.append("\n".join(new_lines_list))

        after = "".join(updated)
        if not last_end:  # a file without an end on its last line stays so when that line is taken out
            after = after.removesuffix("\n")
        if self._on_before_edit is not None:
            veto = _extract_veto(
                self._on_before_edit(rel_str, "\n".join(old_summaries), "\n".join(new_summaries), after),
                "edit",
                {"path": rel_str, "hashline": True},
            )
            if veto is not None:
                return veto

        _, kv_info = self._put(rel_str, full, raw, after, sync_kv)
        return {
            "ok": True,
            "tool": "edit",
            "hashline": True,
            "path": rel_str,
            "replaced": len(parsed_ops),
            "kv_patched": bool(sync_kv),
            "kv": kv_info,
        }

    def _collect_tracked_rel_paths(self) -> list[str]:
        candidates = set(self._touched_files)
        if self._on_list_tracked_files is not None:
            try:
                for item in self._on_list_tracked_files():
                    base = str(item or "").split("::", 1)[0].strip()
                    if base:
                        candidates.add(base)
            except Exception:
                pass
        safe_paths: list[str] = []
        for rel in sorted(candidates):
            try:
                clean_rel, _ = self.locate(rel)
                safe_paths.append(clean_rel)
            except WorkspaceSecurityError:
                continue
        return safe_paths

    def _snapshot_workspace_stats(
        self, max_files: Optional[int] = None, since: Optional[Mapping[str, Any]] = None,
    ) -> "_Stats":
        """Fast stat-only (mtime_ns, size) sweep to avoid 2x full-workspace SHA-256 reads on every bash()."""
        tracked = set(self._collect_tracked_rel_paths())
        stats = _Stats()
        for rel in {*tracked, *(since or ())}:  # what was there before is looked for, wherever the walk stops
            p = self.workspace_root / rel
            try:
                st = p.stat()
                stats[rel] = (int(st.st_mtime_ns), int(st.st_size)) if p.is_file() else None
            except OSError:
                stats[rel] = None
        root = str(self.workspace_root)
        names, more = walk_names(root, _BASH_SCAN_SKIP_DIRS, PICTURE_LIMIT if max_files is None else max_files)
        if more and names:
            stats.end = walk_place(names[-1])
        for rel in names:
            full = os.path.join(root, rel)
            if os.path.islink(full):  # under the name of where it leads, if that is in the workspace
                try:
                    rel = self.locate(rel)[0]
                except (OSError, WorkspaceSecurityError):
                    continue
                full = os.path.join(root, rel)
            if stats.get(rel) is None:
                try:
                    st = os.stat(full)
                    stats[rel] = (int(st.st_mtime_ns), int(st.st_size))
                except OSError:
                    stats[rel] = None
        return stats

    @staticmethod
    def _terminate_process_group(proc: subprocess.Popen[bytes]) -> None:
        """Terminate an entire subprocess group (`start_new_session=True`) promptly without leaving orphans."""
        if proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.terminate()
            except OSError:
                pass
        deadline = time.monotonic() + 0.15
        while proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    proc.kill()
                except OSError:
                    pass
            try:
                proc.wait(timeout=1.0)
            except Exception:
                pass

    def _run_streaming_bash(
        self,
        command: str,
        *,
        env: Mapping[str, str],
        timeout: int,
        on_output: Optional[Callable[[str], Any]] = None,
        abort_event: Optional[threading.Event] = None,
    ) -> tuple[whose_code.Codes, str, str, bool]:
        """Run `bash -lc` in a new session, streaming stdout/stderr chunks and honoring `abort_event` via `os.killpg`."""
        from kvlink.studio.terminals import CommandOver  # here, to keep the import of this module light

        watch = whose_code.Watch(command)
        proc = subprocess.Popen(
            ["bash", "-lc", watch.line],
            cwd=str(self.workspace_root),
            env=dict(env),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
            bufsize=0,
        )
        self._no_bash_now.clear()
        shell = CommandOver(proc.pid)

        def ended() -> bool:
            if proc.poll() is None:
                return False
            shell.shell_ended()
            return True

        stdout_parts: list[str] = []
        stderr_parts: list[str] = []
        out_dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        err_dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        deadline = time.monotonic() + max(1, int(timeout))
        aborted = False

        sel = selectors.DefaultSelector()
        try:
            if proc.stdout is not None:
                os.set_blocking(proc.stdout.fileno(), False)
                sel.register(proc.stdout, selectors.EVENT_READ, data="stdout")
            if proc.stderr is not None:
                os.set_blocking(proc.stderr.fileno(), False)
                sel.register(proc.stderr, selectors.EVENT_READ, data="stderr")

            while True:
                if abort_event is not None and abort_event.is_set():
                    aborted = True
                    self._terminate_process_group(proc)
                    break

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._terminate_process_group(proc)
                    out_tail = out_dec.decode(b"", final=True)
                    err_tail = err_dec.decode(b"", final=True)
                    if out_tail:
                        stdout_parts.append(out_tail)
                    if err_tail:
                        stderr_parts.append(err_tail)
                    raise subprocess.TimeoutExpired(
                        cmd=["bash", "-lc", command],
                        timeout=max(1, int(timeout)),
                        output="".join(stdout_parts),
                        stderr="".join(stderr_parts),
                    )

                keys = sel.get_map()
                if not keys:
                    if ended():
                        break
                    time.sleep(min(0.02, remaining))
                    continue

                wait_s = min(0.05, remaining)
                events = sel.select(timeout=wait_s)
                if not events:
                    if ended() and not sel.get_map():
                        break
                    continue

                for key, _mask in events:
                    stream_obj = key.fileobj
                    stream_kind = key.data
                    fd = stream_obj.fileno()
                    try:
                        raw = os.read(fd, 4096)
                    except BlockingIOError:
                        continue
                    except OSError:
                        raw = b""
                    if not raw:
                        try:
                            sel.unregister(stream_obj)
                        except Exception:
                            pass
                        try:
                            stream_obj.close()
                        except Exception:
                            pass
                        continue
                    dec = out_dec if stream_kind == "stdout" else err_dec
                    chunk = dec.decode(raw, final=False)
                    if chunk:
                        if stream_kind == "stdout":
                            stdout_parts.append(chunk)
                        else:
                            stderr_parts.append(chunk)
                        if on_output is not None:
                            try:
                                on_output(watch.clean(chunk))
                            except Exception:
                                pass
        except BaseException:
            watch.forget()
            raise
        finally:
            proc.poll()
            shell.shell_ended()
            self._over = [*(CommandOver.that_go_on(self._over) if len(self._over) > 50 else self._over), shell]  # each holds a handle
            self._no_bash_now.set()
            for key in list(sel.get_map().values()):
                try:
                    sel.unregister(key.fileobj)
                except Exception:
                    pass
                try:
                    key.fileobj.close()
                except Exception:
                    pass
            sel.close()
            if proc.stdout is not None and not proc.stdout.closed:
                try:
                    proc.stdout.close()
                except Exception:
                    pass
            if proc.stderr is not None and not proc.stderr.closed:
                try:
                    proc.stderr.close()
                except Exception:
                    pass

        out_tail = out_dec.decode(b"", final=True)
        err_tail = err_dec.decode(b"", final=True)
        if out_tail:
            stdout_parts.append(out_tail)
            if on_output is not None:
                try:
                    on_output(out_tail)
                except Exception:
                    pass
        if err_tail:
            stderr_parts.append(err_tail)
            if on_output is not None:
                try:
                    on_output(err_tail)
                except Exception:
                    pass

        if proc.poll() is None:
            try:
                proc.wait(timeout=1.0)
            except Exception:
                self._terminate_process_group(proc)
        exit_code = int(proc.returncode) if proc.returncode is not None else (-15 if aborted else 0)
        out, err = watch.clean("".join(stdout_parts)), watch.clean("".join(stderr_parts))
        return watch.over(exit_code, out, cut_off=aborted), out, err, aborted

    def left_running(self) -> str:
        """One line about what the commands since the last call have started and what still runs, with the way to end it. Empty: nothing."""
        self._no_bash_now.wait(2.0)  # after Ctrl-C the command is just being ended
        over, self._over = self._over, []
        if not over:
            return ""
        from kvlink.studio.terminals import CommandOver

        return CommandOver.one_line(over)

    def bash(
        self,
        command: str,
        *,
        timeout: int = 120,
        on_output: Optional[Callable[[str], Any]] = None,
        abort_event: Optional[threading.Event] = None,
        on_question: Optional[Callable[[dict[str, Any]], str]] = None,
    ) -> dict[str, Any]:
        """Run a workspace shell command with live chunk streaming, cooperative abort (`os.killpg`), and KV auto-refresh.

        `on_question` asks the person and gives back "yes", "all", "no", or "" when nobody has answered. None: nobody is there."""
        if abort_event is not None and abort_event.is_set():
            return {
                "ok": False,
                "tool": "bash",
                "command": command,
                "exit_code": -15,
                "aborted": True,
                "stdout": "",
                "stderr": "",
                "refreshed_files": [],
                "created_files": [],
                "deleted_files": [],
            }

        if self._on_before_bash is not None:
            veto = _extract_veto(self._on_before_bash(command), "bash", {"command": command})
            if veto is not None:
                return veto

        if no := self._not_allowed(command, on_question):
            return {"ok": False, "tool": "bash", "command": command, "error": no}

        # Phase 2.4: Opt-in FootprintMemoizedTestRunner fast-path for standard `pytest` commands
        parsed_pytest: Optional[dict[str, Any]] = None
        if self.enable_pytest_memo and self.pytest_memoizer is not None:
            parsed_pytest = parse_memoizable_pytest_command(command, self.workspace_root)
            if parsed_pytest is not None:
                hit = self.pytest_memoizer.try_lookup(parsed_pytest)
                if hit is not None:
                    stats = self._snapshot_workspace_stats()
                    said, said_too = self._for_the_model(command, str(hit["stdout"]), str(hit["stderr"]), stats, self._hidden_of(stats), on_question)
                    if on_output is not None:
                        if hit.get("stdout"):
                            try:
                                on_output(str(hit["stdout"]))
                            except Exception:
                                pass
                        if hit.get("stderr"):
                            try:
                                on_output(str(hit["stderr"]))
                            except Exception:
                                pass
                    return {
                        "ok": hit["exit_code"] == 0,
                        "tool": "bash",
                        "command": command,
                        "exit_code": hit["exit_code"],
                        "stdout": said,
                        "stderr": said_too,
                        "memoized_pytest_hit": True,
                        "footprint_files": [f for f in hit["footprint_files"] if self.may_refresh(f)],
                        "cache_key": hit["cache_key"],
                        "refreshed_files": [],
                        "created_files": [],
                        "deleted_files": [],
                    }

        before_stats = self._snapshot_workspace_stats()
        # asked now: a file that is gone afterwards can no longer say by its tags that it was hidden
        rules_before = self.rules.what_hides()
        self._hiding = self._hiding or rules_before
        hidden_before = self._hidden_of(before_stats)
        self._output_check.note(hidden_before)
        tracked_before_hashes = {
            rel: _hash_file_bytes(self.workspace_root / rel)
            for rel in self._collect_tracked_rel_paths()
        }

        as_known = [rel for rel in self.known if self._knows_now(rel)]

        env = project_python.surroundings(self.workspace_root)
        for _tk in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            try:
                cur_t = int(env.get(_tk, "8"))
            except ValueError:
                cur_t = 8
            env[_tk] = str(max(1, min(cur_t, 8)))

        memo_run: Optional[dict[str, Any]] = None
        aborted = False
        if parsed_pytest is not None and self.pytest_memoizer is not None:
            memo_run = self.pytest_memoizer.run_and_record(
                parsed_pytest,
                env=env,
                timeout=max(1, int(timeout)),
                allow_store=True,
            )

        if memo_run is not None:
            codes = whose_code.read(command, int(memo_run["exit_code"]), "")
            stdout_txt = str(memo_run["stdout"])
            stderr_txt = str(memo_run["stderr"])
            if on_output is not None:
                if stdout_txt:
                    try:
                        on_output(stdout_txt)
                    except Exception:
                        pass
                if stderr_txt:
                    try:
                        on_output(stderr_txt)
                    except Exception:
                        pass
        else:
            codes, stdout_txt, stderr_txt, aborted = self._run_streaming_bash(
                command,
                env=env,
                timeout=max(1, int(timeout)),
                on_output=on_output,
                abort_event=abort_event,
            )

        for rel in as_known:  # what the model's own command has changed is no surprise to it
            if not self._knows_now(rel):
                self._learn(rel)
        after_stats = self._snapshot_workspace_stats(since=before_stats)
        all_rels = sorted(set(before_stats.keys()) | set(after_stats.keys()))
        refreshed_files: list[str] = []
        created_files: list[str] = []
        deleted_files: list[str] = []
        not_loaded: list[str] = []
        of_servers = self.server_keys()
        for rel in all_rels:
            old_st = before_stats.get(rel)
            new_st = after_stats.get(rel)
            if new_st is None and old_st is None:
                continue
            if old_st is None and before_stats.end is not None and walk_place(rel) > before_stats.end:
                continue  # it may have been there all along
            if new_st is None:
                if rel not in hidden_before and self.may_refresh(rel):  # these lists go to the model
                    deleted_files.append(rel)
                if self._on_file_deleted is not None:
                    self._on_file_deleted(rel)
                continue
            if old_st == new_st:
                # For tracked files, still verify content hash in case mtime granularity hid an in-place edit.
                if rel not in tracked_before_hashes:
                    continue
                if _hash_file_bytes(self.workspace_root / rel) == tracked_before_hashes[rel]:
                    continue
            if not self.may_refresh(rel):
                continue
            fpath = self.workspace_root / rel
            try:
                raw_bytes = fpath.read_bytes()
            except OSError:
                continue
            if b"\x00" in raw_bytes[:4096]:
                continue
            text = raw_bytes.decode("utf-8", errors="replace")
            self._touched_files.add(rel)
            self._with_server_keys.discard(rel)
            if old_st is None and of_servers.out_of(text) != text:
                self._with_server_keys.add(rel)
                if why := self.holds_server_key(rel):
                    not_loaded.append(why)
                    continue
            try:
                (self._on_mount_file if old_st is None else self._on_patch_file)(rel, text)
            except FileNotLoaded as exc:  # what the command printed must not get lost
                not_loaded.append(str(exc))
            (created_files if old_st is None else refreshed_files).append(rel)

        put_there = {rel for rel, st in after_stats.items() if st is not None and before_stats.get(rel) != st and not self.may_refresh(rel)}  # moved into a hidden folder, say
        self._made_by_commands.update(created_files, refreshed_files, put_there)
        hidden = hidden_before | put_there
        if self.rules.what_hides() is not rules_before:  # the person has hidden something while the command ran
            hidden |= self._hidden_of(after_stats)
        stdout_txt, stderr_txt = self._for_the_model(command, stdout_txt, stderr_txt, after_stats, hidden, None if aborted else on_question)

        # Fail-closed soundness: if a memoized pytest command mutated workspace files on disk, evict its cache entry!
        if memo_run is not None and (refreshed_files or created_files or deleted_files):
            if self.pytest_memoizer is not None and parsed_pytest is not None:
                with self.pytest_memoizer._lock:
                    self.pytest_memoizer.runner._last_by_test.pop(parsed_pytest["canonical_key"], None)
                    if memo_run.get("cache_key"):
                        self.pytest_memoizer.runner._by_key.pop(memo_run["cache_key"], None)
                        self.pytest_memoizer._outputs_by_key.pop(memo_run["cache_key"], None)

        res_out: dict[str, Any] = {
            "ok": not aborted and not codes.failed,
            "tool": "bash",
            "command": command,
            **codes.as_result(),
            "aborted": aborted,
            "stdout": stdout_txt,
            "stderr": stderr_txt,
            "refreshed_files": refreshed_files,
            "created_files": created_files,
            "deleted_files": deleted_files,
            **self._mark_in(command),
        }
        if before_stats.end is not None or after_stats.end is not None:
            res_out["not_watched"] = ("This folder has too many files to watch all of them: a new or changed file among those "
                                      "that were not looked at is not noticed.")
        if not_loaded:
            res_out["not_loaded"] = not_loaded
        if memo_run is not None:
            res_out["memoized_pytest_hit"] = False
            res_out["footprint_files"] = [f for f in memo_run.get("footprint_files") or [] if self.may_refresh(f)]
            res_out["cache_key"] = str(memo_run.get("cache_key") or "")
        return res_out

    # Text of hidden files in what a command printed. What was really printed decides (`hidden_output`), as in the Studio.

    @property
    def _output_check(self) -> "HiddenOutput":
        if self._output is None:
            from kvlink.studio.hidden_output import HiddenOutput  # here, to keep the import of this module light

            self._output = HiddenOutput(self.workspace_root)
        return self._output

    def _hidden_of(self, stats: Mapping[str, Any]) -> set[str]:
        with self.rules.one_look():
            return {rel for rel in stats if not self.may_refresh(rel)}

    def _not_allowed(self, command: str, on_question: Optional[Callable[[dict[str, Any]], str]]) -> str:
        """With the setting on "ask": why this command does not run, for the model, or nothing."""
        from kvlink.studio.ordinary_harm import only_looks

        if self._yes_to_all or not self.asks_first() or only_looks(command):
            return ""
        said = on_question({"about": "command", "command": command, "files": [], "text": f"The model wants to run this command:\n{command}"}) if on_question else ""
        self._yes_to_all = said == "all"
        if said in ("yes", "all"):
            return ""
        return "The person did not allow this command. It was not run." if said else (
            "Nobody answered the question whether this command may run. It was not run. That is not a no.")

    def _for_the_model(
        self, command: str, stdout: str, stderr: str, stats: Mapping[str, Any], hidden: set[str], on_question: Optional[Callable[[dict[str, Any]], str]],
    ) -> tuple[str, str]:
        """What a model may read of an output: a search without the lines of hidden files, what git shows without their changes; all else as it is, unless it holds text of one. Then
        the person is asked. A yes holds for these files and this talk."""
        from kvlink.studio.hidden_output import LEFT_OUT, CommandFiles, ends, ends_without, files_shown

        of_servers = self.server_keys()
        stdout, stderr = of_servers.out_of(stdout), of_servers.out_of(stderr)
        self._sizes = {rel: st[1] for rel, st in stats.items() if st is not None}
        hidden = hidden - self.given
        files = CommandFiles(self.workspace_root, self.rules, lambda rel: rel in self.given or self.may_refresh(rel), _BASH_SCAN_SKIP_DIRS, sorted(hidden))
        hidden.update(files.hidden_named(command))  # also where the picture of the folder does not reach
        stdout, _ = self._output_check.without_lines(command, stdout, hidden, (f for _, _, places in files.pieces(command) for f in places))
        stdout = self._output_check.without_changes(stdout, command, files)

        look = self._open_files(hidden)

        def holds(text: str) -> list[str]:
            return self._output_check.shown(text, sorted(hidden), look, command, files)

        shown = holds(f"{stdout}\n{stderr}")
        look.again()
        if shown and (less := ends_without(stdout, stderr, holds)) is not None:
            (stdout, stderr), shown = less, []
        if shown:
            if self._no.issuperset(shown):
                return LEFT_OUT, ""
            some = ", ".join(map(shown_name, shown[:3])) + (f" and {len(shown) - 3} more" if len(shown) > 3 else "")
            text = f"What this command printed holds text of {some}, hidden from models. May the model read it? A yes holds for this talk."
            said = on_question({"about": "output", "command": command, "files": shown, "text": text}) if on_question is not None else ""
            if said not in ("yes", "all"):
                self._no.update(shown if said == "no" else ())
                return LEFT_OUT, ""
            may = {rel for rel in shown if self.may_load(rel, person=True)}
            self.by_yes |= may - self.named
            self.named |= may
            self.just_named |= may
            self.given |= set(shown) - may
            hidden -= {*shown}
        self._hiding = self._hiding or self.rules.what_hides()
        for text in filter(None, (stdout, stderr)):  # the model gets less than this of each
            self._printed.append((ends(text), frozenset(hidden)))
        self.just_shown |= files_shown(command, f"{ends(stdout)}\n{ends(stderr)}", files, self._sizes.keys() - hidden - self.given)
        return stdout, stderr

    def _open_files(self, hidden: Collection[str]) -> Any:
        from kvlink.studio.hidden_output import OpenFiles

        sizes = {rel: size for rel, size in self._sizes.items() if rel not in hidden and rel not in self._made_by_commands}
        written = [rel for rel in self._made_by_commands if rel in self._sizes and rel not in hidden and not self.has_cut(rel)]
        return OpenFiles(self.workspace_root, sizes, lambda rel: self._open_part(rel) if self.has_cut(rel) else None, written)

    def _open_part(self, rel: str) -> str:
        try:
            return self.text_of(rel, self.workspace_root / rel)
        except CutWaits:
            return ""

    def new_answer(self) -> None:
        self._printed, self._hiding, self._yes_to_all, self.just_named, self.just_shown, self._no = [], None, False, set(), set(), set()

    def other_talk(self, given: Iterable[str] = (), by_yes: Iterable[str] = ()) -> None:
        """What the person has let the model read of hidden files holds for one talk. These are the yeses of the one that begins or goes on now."""
        self.named -= self.by_yes
        self.given, self.by_yes = set(given), set(by_yes)

    def printed_and_hidden_now(self) -> set[str]:
        """Files that are hidden since a command of this answer has printed their text."""
        if not self._printed or (now := self.rules.what_hides()) is self._hiding:
            return set()
        hidden = self._hidden_of(self._sizes) - self.given
        look = self._open_files(hidden)
        moved = self._made_by_commands  # by the model itself, into a hidden folder perhaps: nobody has taken anything away from it
        out = {f for text, before in self._printed for f in self._output_check.shown(text, sorted(hidden - before - moved), look)}
        self._hiding = self._hiding if out else now
        return out

    def mcp_discover(
        self,
        query: str,
        *,
        domain: Optional[str] = None,
        top_k: int = 4,
        use_sidecar: Optional[bool] = None,
    ) -> dict[str, Any]:
        """Tier-1 Progressive-Disclosure MCP lookup returning compact `ToolExpertCard`s."""
        if self._mcp_registry is None:
            return {
                "ok": False,
                "tool": "mcp_discover",
                "error": "No MCPToolExpertRegistry configured",
                "cards": [],
            }
        return self._mcp_registry.discover(
            query,
            domain=domain,
            top_k=top_k,
            use_sidecar=use_sidecar,
        )

    def mcp_call(
        self,
        server: str,
        tool: str,
        arguments: Optional[Mapping[str, Any]] = None,
        *,
        max_output_chars: int = 4800,
        timeout: float = 20.0,
        check_gate: bool = True,
    ) -> dict[str, Any]:
        """Tier-2 MCP execution with veto gate (`on_before_tool`), schema validation, clipping & latency telemetry."""
        if self._mcp_registry is None:
            return {
                "ok": False,
                "tool": "mcp_call",
                "server": server,
                "mcp_tool": tool,
                "error": "No MCPToolExpertRegistry configured",
            }
        gate_fn = self._on_before_mcp_call if check_gate else None
        keys = self.server_keys()
        return keys.in_texts(self._mcp_registry.call_tool(
            server,
            tool,
            arguments=arguments,
            gate_fn=gate_fn,
            max_output_chars=max_output_chars,
            timeout=timeout,
            clean=keys.out_of,
        ))

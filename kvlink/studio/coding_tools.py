"""Unified Coding Agent Toolbox routed strictly through StudioKernel (Single State Owner).

Both `LegacyLinearPolicy` and `KVOSPolicy` share this exact toolbox so head-to-head
dogfooding is 100% fair and all writes obey Studio Layer-1 Guardrails, atomic CAS
(`expected_hash`), Undo log, and `OMP_NUM_THREADS=8` / `PYTEST_XDIST_AUTO_NUM_WORKERS=8`.

Key Mythos 5.2 fixes built in from Day 1:
- Process-group isolation (`start_new_session=True` + `os.killpg` on timeout) so
  orphaned child processes cannot keep mutating the workspace after timeout.
- `try/finally` workspace `(mtime_ns, size)` sweep on every `run_command` (even on
  timeout!) detecting modified, newly created, and deleted files, bumping
  `StudioKernel._file_revisions`, and classifying deltas via 3-hash
  `behavioral_digest.classify_file_change`. The model is told where a file that it has was changed (`edit_notes`).
- Head + tail output truncation so pytest failure summaries & tracebacks at the end
  of stdout/stderr are preserved.
"""
from __future__ import annotations

import contextlib
import difflib
import fnmatch
import hashlib
import os
import posixpath
import re
import signal
import stat
import subprocess
import threading
import time
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Collection, Mapping, Optional, Sequence

from kvlink import project_python, whose_code
from kvlink.paths import without_dot_slash
from kvlink.shown_name import name_meant, names_meant, shown_name
from kvlink.studio import agent_shell, kept_texts, printed_lines, take_back
from kvlink.studio.ran_on import grew
from kvlink.studio.terminals import CommandOver
from kvlink.studio.terminals import possible as terminals_possible
from kvlink.studio.agent_runs import NOT_LOOKED_AT, OUTPUT, Run, Texts, whole
from kvlink.studio.cut_note import cut_middle
from kvlink.studio.cuts import CutUnclear
from kvlink.studio.edit_miss import edit_miss
from kvlink.studio.git_reading import git_may_change, git_state
from kvlink.studio.guardrails import AccessDeniedByGuardrail, is_no_file
from kvlink.studio.hidden_output import LEFT_OUT, ends, ends_without
from kvlink.studio.key_texts import MARK_WRITTEN, NOT_SHOWN, KeyTexts, not_keys
from kvlink.studio.line_ends import plain
from kvlink.studio.mcp_connector import stored_keys, without_keys
from kvlink.studio import asked_tests, edit_notes, found_lines, git_source, last_step, ordinary_harm, round_notes, server_keys, stopping, undo_marks
from kvlink.studio.runs_later import WHY
from kvlink.studio.second_try import IN_A_SECOND_TRY, RunLog, _mark
from kvlink.studio.stashes import Stashes
from kvlink.studio.thrown_away import ThrownAway
from kvlink.os_core.behavioral_digest import (
    FileDigest,
    classify_file_change,
    compute_file_digest,
)
from kvlink.os_core.coherency_kernel import extract_changed_ast_signature
from kvlink import git_safe
from kvlink.edits_made import ALREADY, EditsMade, not_to_make
from kvlink.folder_walk import LIST_LIMIT, PICTURE_LIMIT, SEARCH_LIMIT, walk_names, walk_place

_SCAN_SKIP_DIRS = frozenset({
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
LINES = 200  # of a list of files, about 3,000 tokens; what does not fit is folded into folders, and the model can ask for more
_BUILT = frozenset({"target", "dist", "build"})  # of these the only ones that are no store or copy of another program: it is noticed when one goes


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]


FOR_THE_ANSWER = 0.1  # of the time of a run. Measured: 48 closing answers took 3 s in the middle and 9 s at most on a fast server; 90 s of 15 minutes leave room for one ten times slower
NO_TIME = "It was not run: the time for this request is nearly over. Give your answer now: what is done, what is not tested, what is still open."
ENDED_FOR_THE_ANSWER = "Ended by KVDeck: the rest of the time is for your answer. Say what is done, what is not tested, what is still open"
LONGEST_WAIT_S = 1_000_000  # the system takes no longer wait than 24 days
WAIT_S = 60  # for a command without `timeout`; what an agent names holds whatever it is
COMMAND_MAX_CHARS = 4500  # of a command and its output, for the coding agent


def ended_after(seconds: float, named: bool) -> str:
    return f"Ended by KVDeck after {seconds:.0f} s, " + (
        "the time that you gave. If it needs longer, give a larger timeout, in seconds" if named else "because no timeout was given. If it needs longer, give one, in seconds")


def format_head_tail(text: str, *, max_chars: int = 4000, head_ratio: float = 0.35) -> str:
    """Keep both head AND tail so pytest failure summaries & tracebacks are never lost."""
    s = str(text or "")
    if len(s) <= max_chars:
        return s
    head_n = max(256, int(max_chars * head_ratio))
    tail_n = max(256, max_chars - head_n - 80)
    omitted = len(s) - head_n - tail_n
    return f"{s[:head_n]}\n... [{omitted} chars omitted; total={len(s)}] ...\n{s[-tail_n:]}"


def command_for_model(command: str, status: str, stdout: str, stderr: str, *, max_chars: int, plain: bool = False) -> str:
    """A command and its output in `max_chars`, always with the exit line and with the end of both outputs. `plain`: a cut names its lines."""
    cut = (lambda s, n: cut_middle(s, n)) if plain else (lambda s, n: format_head_tail(s, max_chars=n))
    head = f"$ {format_head_tail(command, max_chars=600)}\n{status}"
    room = max_chars - len(head) - len("\nSTDOUT:\n\n\nSTDERR:\n")
    err = cut(stderr, max(room // 3, room - len(stdout)))
    parts = ["STDOUT:\n" + cut(stdout, room - len(err))] if stdout else []
    return head + "\n" + "\n\n".join([*parts, *(["STDERR:\n" + err] if err else [])])


def _number_lines(text: str, start_line: int = 1) -> str:
    lines = text.splitlines()
    return "\n".join(f"{start_line + idx:4d} | {ln}" for idx, ln in enumerate(lines))


def _is_binary_bytes(raw: bytes) -> bool:
    return b"\x00" in raw[:4096]


_EPHEMERAL_SCRATCH_PREFIXES = ("_probe", "_tmp", "_diag", "_scratch", "tmp_", "probe_")


def is_ephemeral_scratch_path(rel_posix: str) -> bool:
    """Detect throwaway scratch/probe scripts that should never be hot-mounted into GPU VRAM."""
    name = Path(str(rel_posix or "")).name.lower()
    if not name:
        return False
    if name.startswith(_EPHEMERAL_SCRATCH_PREFIXES):
        return True
    parts = [p.lower() for p in Path(str(rel_posix or "")).parts]
    return any(p in ("_tmp", "_scratch", ".tmp") for p in parts)


def _expand_glob_braces(pattern: str) -> list[str]:
    """Expand shell-style `{a,b,c}` brace globs and `**/` prefixes for Python `fnmatch`."""
    raw = str(pattern or "").strip()
    if not raw:
        return []
    m = re.search(r"\{([^{}]+)\}", raw)
    if m:
        expanded: list[str] = []
        prefix = raw[: m.start()]
        suffix = raw[m.end() :]
        for alt in m.group(1).split(","):
            expanded.extend(_expand_glob_braces(f"{prefix}{alt.strip()}{suffix}"))
    else:
        expanded = [raw]
    # Ensure `**/*.js` also matches top-level `index.js` under fnmatch!
    out: list[str] = []
    for pat in expanded:
        if pat not in out:
            out.append(pat)
        if pat.startswith("**/"):
            stripped = pat[3:]
            if stripped and stripped not in out:
                out.append(stripped)
    return out


def _build_outline(rel_path: str, content: str, digest: FileDigest) -> str:
    lines = content.splitlines()
    name = shown_name(rel_path)
    real_syms = {
        qn: sd
        for qn, sd in (digest.symbols or {}).items()
        if qn != "<file>" and not str(qn).endswith("::<file>")
    }
    if real_syms:
        syms = [
            f"{qn.split('::', 1)[-1]} (L{sd.lineno}-{sd.end_lineno})"
            for qn, sd in sorted(real_syms.items(), key=lambda kv: (kv[1].lineno, kv[0]))[:24]
        ]
        more = f" (+{len(real_syms) - 24} more)" if len(real_syms) > 24 else ""
        return f"{name} ({len(lines)} lines, {len(real_syms)} symbols): " + ", ".join(syms) + more
    try:
        from kvlink.join_table import extract_file_join_entry

        entry = extract_file_join_entry(rel_path, content)
        if "(data/config)" not in entry:
            idx_sym = entry.find("symbols:")
            if idx_sym >= 0:
                return f"{name} ({len(lines)} lines): {entry[idx_sym:]}"
    except Exception:
        pass
    return f"{name} ({len(lines)} lines, {len(content)} chars)"


def _scrubbed_shell_env(root: Path) -> dict[str, str]:
    """Build deterministic thread-capped env (`OMP=8`, `PYTEST_XDIST_AUTO_NUM_WORKERS=8`)."""
    env: dict[str, str] = {}
    safe_keys = (
        "PATH",
        "HOME",
        "USER",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TERM",
        "TMPDIR",
        "PYTHONPATH",
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
        "PYTHONDONTWRITEBYTECODE",
    )
    ours = project_python.surroundings(root)  # without the Python that KVDeck itself runs in
    for k in safe_keys:
        if k in ours:
            env[k] = ours[k]
    for tk in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "PYTEST_XDIST_AUTO_NUM_WORKERS",
    ):
        try:
            cur = int(os.environ.get(tk, "8"))
        except ValueError:
            cur = 8
        env[tk] = str(max(1, min(cur, 8)))
    env["KVDECK_SHELL_OF"] = str(os.getpid())  # an agent that is started from here is a helper, not the person's own (`started_by.py`)
    return env


MATCHED_FILE_TOOLS = frozenset({"read_file", "list_files", "edit_file", "write_file"})


TAKEN_BACK = "The right for it was taken back."


def _ends_with_us(group: int) -> Optional[subprocess.Popen[bytes]]:
    """A small shell that ends this group of programs when KVDeck has ended, however that ended: then the pipe to it closes. A line tells it
    that it is not needed any more."""
    with contextlib.suppress(OSError):
        return subprocess.Popen(["sh", "-c", 'read -r _ || kill -s KILL -- "-$1"', "sh", str(group)], stdin=subprocess.PIPE,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    return None


OWN_CHANGES = ("write_file", "edit_file", "run_command", take_back.TOOL)


class _Picture(dict):
    """`(mtime_ns, size)` of the files that the model may see, taken before or after a command."""

    end: Optional[list] = None  # where the walk stopped, if the folder was too large for it

    def __init__(self) -> None:
        super().__init__()
        self.hidden: dict[str, tuple[int, int]] = {}
        self.whole: dict[str, tuple[int, ...]] = {}  # of files, also of hidden ones: all that shows a change (`agent_runs.whole`)
        self.other: dict[str, str] = {}  # what is no file of its own: links and where they lead, what lies behind a link, empty folders
        self.source = git_source.NOTHING  # what Git tracks in folders called build, dist or target


class ChangedSince(Exception):
    """A file is not any more what it was when the yes for it was asked for."""

    def __init__(self, rel: str) -> None:
        super().__init__(f"{shown_name(rel)} was changed after the question, so the yes does not hold for it. Nothing was written. Read it again, then ask again.")


ELSEWHERE = "not by you"
# A model has taken a line that the person had just added for something smuggled in, and left it out when it wrote the file anew.
SOMEBODY_ELSE = "The person you work for, or a program of theirs, has changed it while you work. Read it again before you write to it, and keep what they have put in or taken out, unless your task says otherwise."
THE_LOADED_ONE = "The loaded text of it in front of you is the old one."


class CodingToolbox:
    """Shared workspace coding toolbox backed directly by `StudioKernel`."""

    def __init__(
        self,
        kernel: Any,
        *,
        mode: str = "kv_os",
        actor: str = "agent",
        auto_approve_writes: bool = False,
        auto_approve_commands: bool = False,
        interactive_approvals: bool = False,
        defer_brick_refresh: bool = False,
        on_command_chunk: Optional[Any] = None,
        allowed_tools: Optional[frozenset[str]] = None,
        thread_id: str = "",
        view: Optional[Any] = None,
    ) -> None:
        self.kernel = kernel
        self._own_view = view  # of a caller that sees less than the conversation
        self.thread_id = thread_id or kernel.active_thread_id  # the conversation the model works for
        self.mode = "legacy" if str(mode).strip().lower() == "legacy" else "kv_os"
        self.actor = actor
        self.auto_approve_writes = bool(auto_approve_writes)
        self.auto_approve_commands = bool(auto_approve_commands)
        self.interactive_approvals = bool(interactive_approvals)
        self._asked = False  # whether the last question reached anybody
        self.defer_brick_refresh = bool(defer_brick_refresh)
        self.allowed_tools = allowed_tools
        self.on_command_chunk = on_command_chunk
        self.on_live: Optional[Callable[[str], None]] = None  # gets each line of a command while it runs: for the person alone, who sits at a terminal
        self.command_chars = COMMAND_MAX_CHARS  # of a command and its output for the model. The agent's policy sets it
        self.turn_deadline: Optional[float] = None
        self.turn_s = 0.0  # as long as the turn may last
        self.waited_s = 0.0  # for the person, which does not count
        self.workspace_root: Path = Path(kernel.workspace_root).resolve()

        # Per-session read-set hashes & 3-hash FileDigests for CAS + behavioral classification
        self.last_read_hashes: dict[str, str] = {}
        self._knows: dict[str, str] = {}  # the text that the model had last of a file, or made itself, as a hash. "": the file was gone
        self._has_loaded = False  # the loaded files stand in front of this model
        self.step_began = 0  # the last one that can write
        self.looked: tuple[int, Any] = 0, None  # when the last picture after a step was begun, and what KVDeck itself writes since (`ran_on`)
        self._left_running: tuple[list[Any], Optional[_Picture]] = [], None  # terminals of this agent in which something still ran, and the folder as it was then
        self._stood: dict[str, Optional[tuple[int, int]]] = {}  # the files that the model has, as they stood at the last look or when it was told. None: gone
        self.file_digests: dict[str, FileDigest] = {}
        self._broken: set[str] = set()  # files of which the model was told that they do not parse
        self.stale_edit_count: int = 0
        self._edits_made = EditsMade()
        self.asked: Optional[asked_tests.Seen] = None  # the tests that the request of this run names
        self.log: Optional[RunLog] = None  # only while a second try is possible (`second_try`)
        self._running: Optional[subprocess.Popen[str]] = None
        self._stopped = False
        self._end_now = False  # the command that runs has lost its right
        self.run: Optional[Run] = None  # as the person meets it (`agent_runs`)
        # For an agent from outside, and a helper of one (`pilots.Pilots`):
        self.one_write = threading.RLock()
        self.must_stand: dict[str, str] = {}  # file -> the mark of what stood there when its yes was asked for
        self.given: dict[str, set[str]] = {}  # terminal -> the hidden files that the question about its last line named. The person said yes to it
        self.may_show: Optional[Collection[str]] = None  # the hidden files that the yes for this command named. None: it is not looked at
        self.held_back: dict[str, list[str]] = {}  # command -> the hidden files whose text was in its output, which was left out
        self.keys: Optional[KeyTexts] = None  # their texts stay out of what a command printed
        self._texts = Texts(self.workspace_root)
        self._said_yes: set[tuple[str, str]] = set()  # files that run by themselves later (`runs_later`), each with the text that was shown: a yes holds for that
        self.bash_refreshed_files: list[str] = []
        self.command_run_count: int = 0
        self.thrown_away = ThrownAway(kernel)
        self.stashes = Stashes(self.workspace_root, lambda: kernel.agent_runs.several())
        self.mutated_paths_since_last_test: set[str] = set()
        self.read_files: set[str] = set()  # whose text the model got from a tool; it is sent again with every request
        self.last_sources: list[kept_texts.Source] = []  # of what the last call has given
        self.let_read: set[str] = set()  # hidden files whose text a yes of the person has given to this run
        self.printed: set[str] = set()  # the outputs of its commands (`printed_lines`)
        self._typed: set[str] = set()  # files that lines typed into a terminal have named
        self._shown_by_command: set[str] = set()  # files whose text the last command has printed for the model
        self.moved_files: set[str] = set()  # those of them that the agent itself then deleted, moved or gave another chapter

    def tool_specs(self, *, include_kv_tools: bool = False) -> list[dict[str, Any]]:
        """Those that may run here. Legacy hides `kv_*` tools while sharing identical coding tools."""
        specs = self.every_tool(include_kv_tools=include_kv_tools)
        if self.allowed_tools is not None:
            return [spec for spec in specs if spec["name"] in self.allowed_tools]
        return specs

    @staticmethod
    def every_tool(*, include_kv_tools: bool = False) -> list[dict[str, Any]]:
        """Nothing in here may depend on a setting, a run or a project: it stands in front of the agent's stored files, and another word stores them all
        anew (`agent_policy.front_with_tools`)."""
        specs: list[dict[str, Any]] = [
            {
                "name": "list_files",
                "description": "List visible workspace files (optionally filtered by subdir or glob pattern). A large project comes as folders with the number of files in them; name a subdir to go on.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "subdir": {"type": "string"},
                        "pattern": {"type": "string"},
                        "limit": {"type": "integer"},
                    },
                    "required": [],
                },
            },
            {
                "name": "grep_code",
                "description": "Regex search across visible workspace files; returns matching file:line snippets. If there are many, some of every file, the likeliest files first, and where the others are.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string"},
                        "subdir": {"type": "string"},
                        "max_matches": {"type": "integer"},
                    },
                    "required": ["pattern"],
                },
            },
            {
                "name": "mem_search",
                "description": "Find the files that fit a question, error message or report, best first, by its words, names and imports. For an exact piece of text use grep_code.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "top_k": {"type": "integer"},
                        "skip": {"type": "integer", "description": "Leave out the first so many, to get the next ones."},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "read_file",
                "description": "Read a workspace file (optionally bounded by 1-based start_line..end_line).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                        "end_line": {"type": "integer"},
                    },
                    "required": ["path"],
                },
            },
            {
                "name": "edit_file",
                "description": "Replace an exact unique old_text span in a workspace file (atomic CAS + undo).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "old_text": {"type": "string"},
                        "new_text": {"type": "string"},
                    },
                    "required": ["path", "old_text", "new_text"],
                },
            },
            {
                "name": "write_file",
                "description": "Create or overwrite a workspace file atomically through Studio guardrails & undo.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                },
            },
            take_back.SPEC,
            {
                "name": "run_command",
                "description": "Run a workspace shell/test command (thread-capped at 8, auto-rescans mutated files).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"},
                        "timeout": {"type": "integer", "description": f"Seconds until it is ended. {WAIT_S} if left out."},
                    },
                    "required": ["command"],
                },
            },
            *([agent_shell.SPEC] if terminals_possible() else []),
        ]
        if include_kv_tools:
            specs.extend([
                {
                    "name": "kv_w0_pin",
                    "description": "Pin a concise verified fact or constraint into W0 working memory.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "key": {"type": "string"},
                            "value": {"type": "string"},
                            "kind": {"type": "string"},
                        },
                        "required": ["key", "value"],
                    },
                },
                {
                    "name": "kv_w0_unpin",
                    "description": "Remove an outdated or superseded key from W0 working memory.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "key": {"type": "string"},
                        },
                        "required": ["key"],
                    },
                },
                {
                    "name": "kv_offload",
                    "description": "Offload an unused file brick to RAM Warm (0 attention tokens, reloadable).",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            ])
        return specs

    # ------------------------------------------------------------------
    # Workspace snapshot / rescan helpers (Mythos 5.2 bash-blindness fix)
    # ------------------------------------------------------------------

    def _view(self) -> Any:
        return self._own_view or self.kernel.model_view(self.thread_id)

    def _may_see(self, rel_posix: str, view: Optional[Any] = None) -> bool:
        """The one question for listing, searching, reading and writing."""
        return self.kernel.model_may_see(rel_posix, view or self._view())

    def _snapshot_stat(self, max_files: Optional[int] = None, since: Optional[Mapping[str, tuple[int, int]]] = None) -> _Picture:
        """The picture of the folder. `since`: the picture from before, then only what differs is asked about again."""
        root = str(self.workspace_root)
        view = self._view()
        picture, odd = _Picture(), set()
        picture.source = git_source.source_in_built(root)
        if (before := getattr(since, "source", None)) is not None and before.git and picture.source.git:  # what `git rm` or a switch has taken away was source before it
            picture.source = git_source.Source(picture.source.files | before.files, picture.source.folders | before.folders)
        names, more = walk_names(root, _SCAN_SKIP_DIRS, PICTURE_LIMIT if max_files is None else max_files, odd, source=picture.source)
        if more and picture.source.files:  # so many of them that others would not be looked at: then these are not
            picture.source, odd = git_source.NOTHING, set()
            names, more = walk_names(root, _SCAN_SKIP_DIRS, PICTURE_LIMIT if max_files is None else max_files, odd)
        for rel in odd:
            with contextlib.suppress(OSError):
                if (skipped := os.path.basename(rel[:-1])) in _SCAN_SKIP_DIRS and skipped not in _BUILT:
                    continue
                picture.other[rel] = (NOT_LOOKED_AT if skipped in _BUILT else "") if rel.endswith("/") else os.readlink(os.path.join(root, rel))
        if more and names:
            picture.end = walk_place(names[-1])
        if since is not None:
            # Git may have a file there only since now, after `git add`. It can be one of the person that nobody had looked at, so it is no new one: Undo would take it away
            unseen = tuple(n for n, what in getattr(since, "other", {}).items() if what == NOT_LOOKED_AT)
            names = [n for n in names if n in since or n in getattr(since, "hidden", ()) or not n.startswith(unseen)]
            seen = set(names)  # what was there before is looked for, also if the walk does not get there this time
            names += [n for n in (*since, *getattr(since, "hidden", ())) if n not in seen]
            behind = lru_cache(None)(lambda folder: os.path.realpath(folder) != folder)
        hidden_before = getattr(since, "hidden", {})
        with self.kernel.guardrails.one_look():
            for rel in names:
                path = os.path.join(root, rel)
                try:
                    st = os.lstat(path)
                    if stat.S_ISLNK(st.st_mode):
                        picture.other[rel] = os.readlink(path)
                        st = os.stat(path)
                    elif since is not None and rel not in seen and behind(os.path.dirname(path)):
                        picture.other[rel] = ""
                    elif stat.S_ISREG(st.st_mode):
                        picture.whole[rel] = whole(st)
                    elif not stat.S_ISDIR(st.st_mode):
                        picture.other[rel] = ""
                except OSError:
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue
                state = (int(st.st_mtime_ns), int(st.st_size))
                if since is not None and since.get(rel) == state:
                    picture[rel] = state
                elif since is None or hidden_before.get(rel) != state:
                    if self._may_see(rel, view):
                        picture[rel] = state
                    else:
                        picture.hidden[rel] = state
        return picture

    def _text_now(self, rel_posix: str) -> Optional[str]:
        """What the model would read there now. None: there is no such file, or it waits for the person."""
        if is_no_file(self.workspace_root / rel_posix):
            return None
        try:
            return self.kernel.as_model_reads(rel_posix, (self.workspace_root / rel_posix).read_bytes().decode("utf-8", errors="replace"))
        except (OSError, CutUnclear):
            return None

    def _changed_by_others(self, rel_posix: str, text: Optional[str]) -> bool:
        """Whether `text` is another one than the model had last or wrote. Of a file that it never had: no."""
        from kvlink.studio.kernel import _same_version

        return rel_posix in self._knows and not _same_version(self._knows[rel_posix], text)

    def _not_known(self, rel_posix: str, data: Optional[bytes]) -> bool:
        """The same for bytes that KVDeck wrote there."""
        try:
            return data is None or self._changed_by_others(rel_posix, self.kernel.as_model_reads(rel_posix, data.decode("utf-8", errors="replace")))
        except CutUnclear:
            return True

    def knows_what_is_loaded(self) -> None:
        """At the start of a run: the model has the loaded files without reading them with a tool."""
        if self.mode != "kv_os":
            return
        self._has_loaded = True
        self._stood = self._states()
        self._knows.update({f: _sha256_text(text) for f, (whole, text) in self._loaded_texts().items() if whole and text == self._text_now(f)})

    def _loaded_texts(self) -> dict[str, tuple[bool, str]]:
        """The files that the model has in front of it without having opened them: whether that is the whole file, and the text."""
        loaded: dict[str, tuple[bool, str]] = {}
        if not self._has_loaded:
            return loaded
        with self.kernel._lock:
            for b in self.kernel.active_bricks:
                if b.get("kind") == "crate":
                    loaded.update({f: (True, str(text)) for f, text in (b.get("member_contents") or {}).items()})
                elif self.kernel._is_text_of(b, str(b.get("file") or "")):
                    if b.get("kind") != "subdoc" and not b.get("sliced"):
                        loaded[str(b["file"])] = True, str(b.get("content") or "")
                    else:
                        loaded.setdefault(str(b["file"]), (False, re.sub(r"^### BRICK: .*\n", "", str(b.get("content") or ""))))
        return loaded

    def _had(self, rel_posix: str, loaded: Mapping[str, tuple[bool, str]]) -> Optional[str]:
        """The text that the model has of this file, if it is still at hand: as it is loaded, or as it stood before the command."""
        whole, text = loaded.get(rel_posix, (False, ""))
        if rel_posix not in self.last_read_hashes and whole:
            return text
        kept = self._texts.get(rel_posix)
        if kept is None or rel_posix not in self._knows:
            return None
        try:
            text = self.kernel.as_model_reads(rel_posix, kept[0].decode("utf-8", errors="replace"))
        except CutUnclear:
            return None
        return None if self._changed_by_others(rel_posix, text) else text

    def _parses(self, rel_posix: str, before: Optional[str], now: str) -> str:
        """A sentence if this change broke the file, or mended it. Nothing of one that could not be read before either: a template, or for another Python."""
        why = edit_notes.why_not_read(rel_posix, now)
        if not why:
            again = rel_posix in self._broken
            self._broken.discard(rel_posix)
            return " It parses again." if again else ""
        if rel_posix in self._broken:
            return f" It still does not parse: {why}."
        if before is None and not rel_posix.endswith(".py") or before is not None and edit_notes.why_not_read(rel_posix, before):
            return ""
        self._broken.add(rel_posix)
        return f" It {'does not parse' if before is None else 'no longer parses'}: {why}."

    @staticmethod
    def _new_signature(text: str, old: Optional[FileDigest], new: FileDigest) -> Optional[str]:
        """How a function is called now that was called otherwise before. One that is new, or changed only inside, is not meant."""
        was = old.symbols if old is not None else {}
        other = [n for n, d in new.symbols.items() if d.kind in ("function", "method") and n in was and was[n].d_sig != d.d_sig]
        return extract_changed_ast_signature(text, other) if other else None

    @staticmethod
    def _file_changed(rel_posix: str, rev: int, by: str, signature: Optional[str], *more: str) -> str:
        return "\n".join(filter(None, [f"[file_changed {shown_name(rel_posix)} rev {rev} · {by}]", signature, " ".join(filter(None, map(str.strip, more)))])) + "\n"

    def stands_again(self, files: Mapping[str, Optional[bytes]]) -> None:
        """KVDeck itself has exchanged the texts of these files between two tries of the model."""
        self._knows.update({f: "" if data is None else _sha256_text(data.decode("utf-8", errors="replace")) for f, data in files.items()})

    def _read_it_again(self, rel_posix: str) -> dict[str, Any]:
        say = (f"{shown_name(rel_posix)} changed after you last read it, and writing the whole file would delete that change. "
               "Nothing was written. Read the file again, then write it with that change kept.")
        return {"ok": False, "tool": "write_file", "path": rel_posix, "error": say, "mutated_paths": []}

    def _sync_external_mutations(
        self,
        before_snap: Mapping[str, tuple[int, int]],
        after_snap: Mapping[str, tuple[int, int]],
        loaded: Mapping[str, tuple[bool, str]] = {},
        by: str = "run_command",
        leave: Collection[str] = (),
    ) -> dict[str, Any]:
        """Reconcile bash-mutated/created/deleted files into StudioKernel + 3-hash classifier.

        `loaded`: files that the model has in front of it without having opened them (`_loaded_texts`). They get a notice too:
        without one the model takes their old text for the present one.
        """
        changed: list[dict[str, Any]] = []
        of_loaded: list[str] = []  # behind those of files that the model has opened, of which the first three are told whole
        created: list[str] = []
        deleted: list[str] = []
        notices: list[str] = []

        end = getattr(before_snap, "end", None)
        if end is not None or getattr(after_snap, "end", None) is not None:
            notices.append("This folder has too many files to watch all of them: a new or changed file among those that "
                           "were not looked at is not noticed.")
        all_paths = sorted(set(before_snap.keys()) | set(after_snap.keys()))
        for rel_posix in all_paths:
            old_st = before_snap.get(rel_posix)
            new_st = after_snap.get(rel_posix)
            if old_st == new_st or rel_posix in leave:
                continue
            if old_st is None and end is not None and walk_place(rel_posix) > end:
                continue  # it may have been there all along

            if new_st is None and (self.workspace_root / rel_posix).exists():
                continue  # not deleted: it was hidden in the meantime
            self._stood[rel_posix] = new_st  # it is told here
            if new_st is None:
                deleted.append(rel_posix)
                self.file_digests.pop(rel_posix, None)
                self.mutated_paths_since_last_test.add(rel_posix)
                with self.kernel._lock:
                    self.kernel._file_revisions[rel_posix] = self.kernel._file_revisions.get(rel_posix, 1) + 1
                    if not self.defer_brick_refresh:
                        self.kernel.bus_revision += 1
                continue

            full = self.workspace_root / rel_posix
            try:
                with open(full, "rb") as f:
                    raw = f.read(4096)
                    if _is_binary_bytes(raw):
                        continue
                    raw += f.read()
            except OSError:
                continue
            text = raw.decode("utf-8", errors="replace")
            try:
                shown = self.kernel.as_model_reads(rel_posix, text)
            except CutUnclear:
                shown = ""
            new_hash = _sha256_text(shown)

            # Bump StudioKernel revision so human editor CAS never clobbers bash edits!
            with self.kernel._lock:
                new_rev = self.kernel._file_revisions.get(rel_posix, 1) + 1
                self.kernel._file_revisions[rel_posix] = new_rev
                if not self.defer_brick_refresh:
                    self.kernel.bus_revision += 1

            prev_digest = self.file_digests.get(rel_posix)
            only_loaded = rel_posix not in self.last_read_hashes and (rel_posix in loaded or self._has_loaded and rel_posix in self._knows)
            whole, before = loaded.get(rel_posix, (False, ""))
            if prev_digest is None and only_loaded and whole:
                prev_digest = compute_file_digest(rel_posix, before)
            new_digest = compute_file_digest(rel_posix, shown)
            self.file_digests[rel_posix] = new_digest
            self.mutated_paths_since_last_test.add(rel_posix)

            classification = "CREATED" if old_st is None else "BODY_UNKNOWN"
            should_silent = False
            if old_st is None:
                created.append(rel_posix)
            elif prev_digest is not None:
                delta = classify_file_change(prev_digest, new_digest)
                classification = str(delta["classification"])
                should_silent = bool(delta["should_silent_swap"])
            had = self._had(rel_posix, loaded)
            where = edit_notes.changed_lines(had, shown) if had is not None else ""
            if rel_posix in self.last_read_hashes:  # a remark or a blank counts too, for whoever quotes or edits
                should_silent = not self._changed_by_others(rel_posix, shown) or had is not None and not where
            if only_loaded:  # blanks count too, for whoever quotes or edits. A part that still stands in the file is not old
                # With a save or an Undo in KVDeck the loaded text is the new one already. But what a command such as `cat` has shown of it is not
                should_silent = rel_posix not in self.read_files and (shown == before if whole else bool(before.strip()) and before.strip() in shown)
                should_silent = should_silent or rel_posix in self._knows and not self._changed_by_others(rel_posix, shown)

            ast_sig = self._new_signature(shown, prev_digest, new_digest) if not should_silent else None

            # Refresh Studio graph & any already-mounted brick (unless frozen mid-turn until checkpoint!)
            try:
                ent = self.kernel.index_file(rel_posix, text)
                if self.mode == "kv_os" and not self.defer_brick_refresh:
                    self.kernel._refresh_mounted_file_brick(
                        rel_posix,
                        text,
                        promote_hot=False,
                        entity_id=ent["id"],
                    )
            except Exception:
                pass

            changed.append({
                "path": rel_posix,
                "rev": new_rev,
                "hash": new_hash,
                "classification": classification,
                "silent_swap": should_silent,
                "new_signature": ast_sig,
                "was_read": rel_posix in self.last_read_hashes,
            })
            if rel_posix not in self.bash_refreshed_files:
                self.bash_refreshed_files.append(rel_posix)

            # The model has the old text: it is told where the new one differs
            if (only_loaded or rel_posix in self.last_read_hashes) and not should_silent:
                if not only_loaded:
                    self.last_read_hashes[rel_posix] = new_hash
                (of_loaded if only_loaded else notices).append(
                    self._file_changed(
                        rel_posix, new_rev, by, ast_sig,
                        f"Changed lines: {where}." if where else "",
                        self._parses(rel_posix, had, shown) if had is not None or rel_posix in self._broken else "",
                        f"{THE_LOADED_ONE} read_file gives the new one." if only_loaded else SOMEBODY_ELSE if by == ELSEWHERE else "" if where else "What you have of it is from before that.",
                    )
                )

        return {
            "changed": changed,
            "created": created,
            "deleted": deleted,
            "notices": [*notices, *of_loaded],
        }

    def _meanwhile(self, was: Mapping[str, tuple[int, int]], now: Mapping[str, tuple[int, int]], loaded: Mapping[str, tuple[bool, str]]) -> dict[str, Any]:
        """What has changed since a line in a terminal was left running, of the files that the model has. Nobody knows who did it: the person
        may work there too. So it is only told, and does not count as the agent's. What the agent has changed itself since is no news."""
        new = [f for f in {*was, *now} if was.get(f) != now.get(f) != self._stood.get(f) and f in now and (self._changed_by_others(f, self._text_now(f)) or f in loaded and f not in self._knows)]
        return self._sync_external_mutations({f: was[f] for f in new if f in was}, {f: now[f] for f in new}, loaded, by="while a terminal ran")

    def _states(self) -> dict[str, Optional[tuple[int, int]]]:
        """Time and size of each file whose text the model has, loaded or read."""
        return {f: st[:2] if (st := self._state_of(f)) else None for f in {*self._knows, *self._loaded_texts()}}

    def changed_elsewhere(self) -> dict[str, Any]:
        """Before each further request of a run: what others (an editor, Git, a second window, the person with Undo) did since the last look to the files
        that the model has. The disk is right, also in the middle of a run. A text is only read if time or size of its file are new. The deck stays as it is
        until the run ends, so the model is told (`_sync_external_mutations`). What the agent or its commands did is no news."""
        was, now, loaded, view = self._stood, self._states(), self._loaded_texts(), self._view()
        self._stood = now
        new = [f for f, st in now.items() if (f in self._knows if f not in was else st != was[f]) and self._may_see(f, view)]
        changed = [f for f in new if now[f] and (f not in self._knows or self._changed_by_others(f, self._text_now(f)))]
        gone = sorted(f for f in new if now[f] is None and self._knows.get(f) != "" and not (self.workspace_root / f).exists())
        told = self._sync_external_mutations({f: was.get(f) or (0, 0) for f in changed}, {f: now[f] for f in changed}, loaded, by=ELSEWHERE)
        self._knows.update(dict.fromkeys(gone, ""))
        return {**told, "deleted": gone, "notices": [
            *told["notices"], *(f"[file_deleted {shown_name(f)} · not by you]\nIt is not on the disk any more. Its text in front of you is from before.\n" for f in gone)]}

    # ------------------------------------------------------------------
    # Tool Executors
    # ------------------------------------------------------------------

    def _state_of(self, rel_posix: str) -> Optional[tuple[int, int, int]]:
        try:
            st = (self.workspace_root / rel_posix).stat()
        except OSError:
            return None
        return st.st_mtime_ns, st.st_size, st.st_ino

    def execute(self, name: str, args: Mapping[str, Any]) -> dict[str, Any]:
        from kvlink.studio.kernel import PATH_ARGUMENTS, files_read_by

        args = names_meant(args, self.workspace_root, PATH_ARGUMENTS)
        if str(name or "").strip() == "terminal":
            args = agent_shell.as_meant(args)
        before, cuts = {f: self._state_of(f) for f in self.read_files}, kept_texts.known(self.kernel)
        tname = str(name or "").strip()
        rules = self.kernel.printed.rules() if tname in ("run_command", "terminal") else ""
        result = self._execute(name, args)
        read_now = self.kernel.in_the_project(files_read_by(tname, dict(args or {}), result)) | self._shown_by_command
        self._shown_by_command = set()
        self.last_sources = self.sources_of(tname, args, result, read_now, cuts, rules)
        self.read_files |= read_now
        if self.run is not None:
            self.run.read |= read_now
        self.moved_files -= read_now
        changed = {f for f, was in before.items() if was != self._state_of(f)} | self.read_files.intersection(result.get("mutated_paths") or ())
        if changed and tname in OWN_CHANGES:
            view = self._view()
            self.moved_files |= {f for f in changed if not self.kernel.model_may_see(f, view)}
        return result

    def sources_of(self, tool: str, args: Mapping[str, Any], result: Mapping[str, Any], read: Collection[str], cuts: frozenset[str], rules: str = "") -> list[kept_texts.Source]:
        """What a call and its result rest on. `read`: the files whose text it gave, `cuts`, `rules`: those that were known before it. A file that was hidden
        then does not count as one that is hidden later: the person has said yes to it, or nothing of it is there."""
        runs, files = self.kernel.agent_runs, set(read)
        if tool == "terminal":  # what it shows can come from any line typed there before
            self._typed |= runs.named(str(agent_shell.as_meant(args).get("type") or ""))
            files |= self._typed
        elif tool == "run_command":  # also a line that is too short to be known by its text (`files_shown`)
            files |= runs.named(str(args.get("command") or "")) | runs.named_in_output(str(args.get("command") or ""), str(result.get("for_model") or ""))
        files |= set(result.get("named") or ()) if tool == take_back.TOOL else set()
        files, view = frozenset(self.kernel.in_the_project(kept_texts.files_of(args, result, files))), self._view()
        seen = frozenset(f for f in files if f in read or self.kernel.model_may_see(f, view))
        if tool in ("run_command", "terminal") and not result.get("denied"):
            printed = str(result.get("for_model") or result.get("raw_text") or "")
            self.let_read |= {f for f in files - seen if printed_lines.stands_in(self.workspace_root / f, printed.partition("\n")[2])}  # `ls -l .env` names it and shows nothing of it
            if output := self.kernel.printed.note(printed, rules, self.let_read):
                self.printed.add(output)
                seen |= {output}
        return [kept_texts.Source(files, cuts), kept_texts.Source(seen, None)]

    def _execute(self, name: str, args: Mapping[str, Any]) -> dict[str, Any]:
        tname = str(name or "").strip()
        if self.allowed_tools is not None and tname not in self.allowed_tools:
            return {"ok": False, "tool": tname, "denied": True,
                    "error": f"This tool is switched off for this run. {'Only these are there: ' + ', '.join(sorted(self.allowed_tools)) if self.allowed_tools else 'No tool can be used'}."}
        if self.log is not None and tname not in IN_A_SECOND_TRY and not self.log.other_tool(tname):
            return {"ok": False, "tool": tname, "denied": True, "error": "This tool cannot be used in a second try."}
        a = dict(args or {})
        try:
            if tname == "list_files":
                return self.list_files(
                    subdir=str(a.get("subdir") or ""),
                    pattern=str(a.get("pattern") or ""),
                    limit=int(a.get("limit") or LINES),
                )
            if tname == "grep_code":
                return self.grep_code(
                    pattern=str(a.get("pattern") or ""),
                    subdir=str(a.get("subdir") or a.get("path") or a.get("dir") or ""),  # one call in eighteen names the file or folder so
                    max_matches=int(a.get("max_matches") or 0) or None,
                )
            if tname == "read_file":
                return self.read_file(
                    path=str(a.get("path") or ""),
                    start_line=int(a["start_line"]) if a.get("start_line") is not None else None,
                    end_line=int(a["end_line"]) if a.get("end_line") is not None else None,
                )
            if tname == "edit_file":
                return self.edit_file(
                    path=str(a.get("path") or ""),
                    old_text=str(a.get("old_text") or ""),
                    new_text=str(a.get("new_text") or ""),
                )
            if tname == "write_file":
                return self.write_file(
                    path=str(a.get("path") or ""),
                    content=str(a.get("content") or ""),
                )
            if tname == take_back.TOOL:
                return take_back.take_back(self)
            if tname == "terminal":
                return agent_shell.use(self, **{k: a[k] for k in ("type", "key", "terminal", "wait", "close") if a.get(k) is not None})
            if tname == "run_command":
                return self.run_command(
                    command=str(a.get("command") or ""),
                    timeout=int(a.get("timeout") or 0),
                )
            if tname == "kv_w0_pin":
                if self.mode != "kv_os":
                    return {"ok": False, "tool": tname, "error": "kv_w0_pin is unavailable in Legacy Turn-Based mode."}
                return self.kv_w0_pin(
                    key=str(a.get("key") or ""),
                    value=str(a.get("value") or ""),
                    kind=str(a.get("kind") or "fact"),
                )
            if tname == "kv_w0_unpin":
                if self.mode != "kv_os":
                    return {"ok": False, "tool": tname, "error": "kv_w0_unpin is unavailable in Legacy Turn-Based mode."}
                return self.kv_w0_unpin(key=str(a.get("key") or ""))
            if tname == "kv_offload":
                if self.mode != "kv_os":
                    return {"ok": False, "tool": tname, "error": "kv_offload is unavailable in Legacy Turn-Based mode."}
                return self.kv_offload(path=str(a.get("path") or ""))
            # Unified Tool Registry: KV-OS discovery, mem.search, catalog.query, skills, Pi extensions, MCP client, Scouts & Subagents!
            reg = getattr(self.kernel, "tool_registry", None)
            if reg is not None:
                unified = reg.dispatch_unified_tool("mem.search" if tname == "mem_search" else tname, a, actor=self.actor, view=self._view(), box=self)
                if unified is not None:
                    return unified
            return {"ok": False, "tool": tname, "error": f"Unknown tool: {tname!r}"}
        except Exception as exc:
            return {"ok": False, "tool": tname, "error": str(exc)}

    def _folder_meant(self, subdir: str) -> str:
        """"": the whole project. Models also name it `.`, and a folder in it `./src` or by its whole path."""
        name, root = subdir.strip(), str(self.workspace_root)
        name = name[len(root):] if name == root or name.startswith(root + "/") else name
        return "" if (path := posixpath.normpath(name.strip("/") or ".")) == "." else path

    def list_files(self, *, subdir: str = "", pattern: str = "", limit: int = LINES) -> dict[str, Any]:
        """Names of files. If they are more than `limit`, folders with the number of files in them, so that nothing is missing without a word."""
        sub = self._folder_meant(subdir)
        patterns = _expand_glob_braces(pattern)
        root = str(self.workspace_root)
        view = self._view()
        names, too_large = walk_names(root, _SCAN_SKIP_DIRS, LIST_LIMIT, source=git_source.source_in_built(root))
        ignored = self.kernel.left_out_for_models(sub)
        matched: list[str] = []
        for rel in sorted(names):
            if sub and not (rel == sub or rel.startswith(sub + "/")) or git_safe.is_ignored(rel, ignored):
                continue
            if patterns and not any(
                fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(name.rpartition("/")[2], pat)
                for name in {rel, shown_name(rel)} for pat in patterns
            ):
                continue
            if os.path.exists(os.path.join(root, rel)) and self._may_see(rel, view):
                matched.append(rel)
        lines, folded = found_lines.overview(matched, max(1, limit))
        shown = [name for name, count in lines if not count]
        text = "\n".join(f"{shown_name(name)}  ({count:,} files)" if count else shown_name(name) for name, count in lines) or "(no matching files)"
        if folded:
            text = (
                f"{len(matched):,} files match, too many for one list. A folder with a number stands for all files in it; "
                f"list_files with this folder as subdir shows them, and a pattern finds names.\n{text}"
            )
        note = self.kernel.said_of_left_out(ignored, sub, view)
        return {
            "ok": True,
            "tool": "list_files",
            "files": shown,
            "raw_text": text + ("\n[Cut here: this folder is too large to look through all of it, so there may be more files that match.]" if too_large else "")
            + (f"\n{note}" if note else ""),
            "summary": f"Found {len(matched)} file(s)" + (f" in {shown_name(sub)}" if sub else ""),
            "mutated_paths": [],
        }

    def grep_code(self, *, pattern: str, subdir: str = "", max_matches: Optional[int] = None) -> dict[str, Any]:
        """Lines that match, as they stand in their files. All files are looked through; if there are more matches than `max_matches`, every file gets
        some of them, the likeliest files first (`found_lines.spread`), and the text says how many are left out and in which folders. Not said: of
        one file that is named all, else `found_lines.IN_MANY`."""
        if not pattern:
            return {"ok": False, "tool": "grep_code", "error": "pattern is required", "mutated_paths": []}
        try:
            rx = re.compile(pattern)
        except re.error as exc:
            return {"ok": False, "tool": "grep_code", "error": f"Invalid regex: {exc}", "mutated_paths": []}

        sub = self._folder_meant(subdir)
        in_file: dict[str, list[tuple[int, str]]] = {}
        waiting: list[str] = []
        looked = False
        in_whole = found_lines.for_whole_text(pattern)
        view = self._view()
        root = str(self.workspace_root)
        names, too_large = walk_names(root, _SCAN_SKIP_DIRS, SEARCH_LIMIT, source=git_source.source_in_built(root))
        ignored = self.kernel.left_out_for_models(sub)
        of_servers, by_commands = server_keys.of_studio(self.kernel), self.kernel.by_commands()
        for rel in sorted(names):
            if sub and not (rel == sub or rel.startswith(sub + "/")) or git_safe.is_ignored(rel, ignored):
                continue
            full = os.path.join(root, rel)
            if not os.path.isfile(full) or not self._may_see(rel, view):  # a pipe would never end
                continue
            looked = True
            try:
                with open(full, "rb") as f:
                    raw = f.read(4096)
                    if _is_binary_bytes(raw):
                        continue
                    raw += f.read()
            except OSError:
                continue
            text = raw.decode("utf-8", errors="replace")
            if not self.kernel._cuts.empty():  # looked up on disk each time; then no path has to be worked out
                try:
                    text = self.kernel.as_model_reads(rel, text)
                except CutUnclear:
                    waiting.append(rel)
                    continue
            elif self.kernel.may_hold_server_keys(rel, by_commands):
                text = of_servers.out_of(text)
            if in_whole is not None and "\r" not in text and not in_whole.search(text):
                continue
            if found := [(idx, ln) for idx, ln in enumerate(text.splitlines(), start=1) if rx.search(ln)]:
                in_file[rel] = found
        total, named = sum(map(len, in_file.values())), sub if sub in in_file else ""
        hits, left = found_lines.spread(in_file, rx, max(1, max_matches or (total if named else found_lines.IN_MANY)))
        as_text = lambda found: "\n".join(f"{shown_name(rel)}:{idx}:{line}" for rel, idx, line in found)  # noqa: E731
        raw_out = as_text(hits) if hits else f"(0 matches for {pattern!r})"
        cut = found_lines.cut(len(hits), in_file, left, named) if left else ""
        if left and sum(left.values()) < len(cut):  # so few: to show them may take no more room than to say what is missing
            every, _ = found_lines.spread(in_file, rx, total)
            if len(whole := as_text(every)) <= len(raw_out) + len(cut):
                hits, left, raw_out, cut = every, {}, whole, ""
        if sub and not looked:
            raw_out += f"\n(There is no file to search under {shown_name(sub)!r}. Without subdir the whole project is searched.)"
        if too_large:
            raw_out += "\n[Cut here: this folder is too large to search all of it. Name a subdir to search in.]"
        if note := self.kernel.said_of_left_out(ignored, sub, view):
            raw_out += f"\n{note}"
        if waiting:
            raw_out += f"\n(not searched, because the person has to decide about a cut in them: {', '.join(map(shown_name, waiting[:20]))})"
        if cut:  # the last line: that one stays when the room of the server cuts the result once more (`cut_at_line`)
            raw_out += f"\n{cut}"
        return {
            "ok": True,
            "tool": "grep_code",
            "pattern": pattern,
            "match_count": len(hits),
            "files": sorted({rel for rel, _, _ in hits}),
            "raw_text": raw_out,
            "summary": f"grep {pattern!r}: {total} match(es)" + (f", {len(hits)} shown" if left else ""),
            "mutated_paths": [],
        }

    def read_file(
        self,
        *,
        path: str,
        start_line: Optional[int] = None,
        end_line: Optional[int] = None,
    ) -> dict[str, Any]:
        resolved, rel_posix, _mode = self.kernel.guardrails.check_file_access(
            path,
            op="read",
            actor=self.actor,
        )
        if not resolved.is_file() or not self._may_see(rel_posix):
            return {"ok": False, "tool": "read_file", "path": rel_posix, "error": f"File not found: {shown_name(rel_posix)}", "mutated_paths": []}
        raw = resolved.read_bytes()
        if _is_binary_bytes(raw):
            return {"ok": False, "tool": "read_file", "path": rel_posix, "error": f"Binary file not readable as text: {shown_name(rel_posix)}", "mutated_paths": []}
        try:
            content = self.kernel.as_model_reads(rel_posix, raw.decode("utf-8", errors="replace"))
        except CutUnclear:
            return {"ok": False, "tool": "read_file", "path": rel_posix, "error": self.kernel.CUT_WAITS, "mutated_paths": []}
        chash = _sha256_text(content)
        self.last_read_hashes[rel_posix] = self._knows[rel_posix] = chash
        digest = compute_file_digest(rel_posix, content)
        self.file_digests[rel_posix] = digest

        all_lines = content.splitlines()
        lo = max(1, int(start_line)) if start_line is not None else 1
        hi = min(len(all_lines), int(end_line)) if end_line is not None else len(all_lines)
        window_text = "\n".join(all_lines[lo - 1 : hi]) if all_lines else ""
        numbered = _number_lines(window_text, start_line=lo) if window_text else ""
        outline = _build_outline(rel_posix, content, digest)
        return {
            "ok": True,
            "tool": "read_file",
            "path": rel_posix,
            "content": content,
            "window_text": window_text,
            "raw_text": f"### FILE: {shown_name(rel_posix)} (lines {lo}..{hi} of {len(all_lines)}, hash={chash})\n{numbered}",
            "outline": outline,
            "summary": outline,
            "content_hash": chash,
            "total_lines": len(all_lines),
            "start_line": lo,
            "end_line": hi,
            "est_tokens": max(1, len(content) // 4),
            "mutated_paths": [],
        }

    def time_for_commands(self) -> Optional[float]:
        """Seconds that a command may still take. The last part of a run is for the answer: without it a command that hangs would end the run without a word."""
        return None if self.turn_deadline is None else self.turn_deadline - FOR_THE_ANSWER * self.turn_s - time.perf_counter()

    def can_run_more(self) -> bool:
        """Whether another command may still begin in this run. In a second try only those of the first can."""
        left = self.time_for_commands()
        return (left is None or left > 0) and not (self.log is not None and self.log.second)

    def asks_for_commands(self) -> bool:
        return (not self.auto_approve_commands and self.kernel.guardrails.get_webmcp_tier("term.run_command") == "confirm"
                and not (self.run is not None and self.run.auto and self.kernel.agent_runs.is_open(self.run)))

    def _request_approval(self, tool: str, arguments: dict[str, Any], shown: Optional[Mapping[str, Any]] = None) -> bool:
        self._asked = False  # in a second try, and when the time is over, nobody is
        if self.log is not None and self.log.second and tool != "term.run_command":
            return False
        more = {"shown": shown} if shown else {}
        if self.turn_deadline is None:
            self._asked = True
            return self.kernel.request_tool_approval_blocking(tool, arguments, **more)
        asked = time.perf_counter()
        if self.turn_deadline <= asked:
            return False
        self._asked = True
        approved = self.kernel.request_tool_approval_blocking(tool, arguments, **more)  # it waits as long as without a limit: this time does not count
        waited = time.perf_counter() - asked
        self.waited_s += waited
        self.turn_deadline += waited
        return approved

    def _check_write_access(self, path: str, text: str, *, tool_name: str = "write_file") -> tuple[Path, str, bool]:
        """Whether this file may be written. As it comes an agent writes in the project without a question; the person is asked where a rule
        says so (`confirm_write`, `ro`), such as for files that start by themselves later. What a rule hides or forbids stays so.
        `text`: what the question shows of it. The last value: a person allowed this write, so it is made with their rights."""
        # Always run agent-level read check first so denied/hidden paths (.env, .kv_os, .git) stay 100% invisible & blocked!
        resolved, rel_posix, _ = self.kernel.guardrails.check_file_access(path, op="read", actor="agent")
        if resolved.exists() and not self._may_see(rel_posix):
            raise AccessDeniedByGuardrail(rel_posix, "This path is hidden from agents", actor=self.actor, mode="deny")
        by_gate = self.run is not None and self.run.gate is not None  # a helper: each write needs the yes of the agent above, and that is enough
        if by_gate and not self._request_approval(tool_name, {"path": str(path), "text": text}):
            raise AccessDeniedByGuardrail(rel_posix, "The agent that you work for did not allow this", actor=self.actor, mode="deny")
        try:
            resolved, rel_posix, _ = self.kernel.guardrails.check_file_access(
                path,
                op="write",
                actor="human" if self.auto_approve_writes else self.actor,
                approval_granted=self.auto_approve_writes,
            )
            return resolved, rel_posix, self.auto_approve_writes
        except Exception as exc:
            if (
                not self.auto_approve_writes
                and self.interactive_approvals
                and getattr(exc, "mode", "") in ("confirm_write", "ro")
                and hasattr(self.kernel, "request_tool_approval_blocking")
            ):
                approved = by_gate or WHY in str(exc) and (rel_posix, text) in self._said_yes or self._request_approval(tool_name, {"path": str(path), "text": text})
                if approved:
                    self._said_yes.add((rel_posix, text))
                    # The question may have stood for a while: what was hidden or locked meanwhile stays so.
                    resolved, rel_posix, _ = self.kernel.guardrails.check_file_access(path, op="read", actor="agent")
                    if resolved.exists() and not self._may_see(rel_posix):
                        raise AccessDeniedByGuardrail(rel_posix, "This path is hidden from agents", actor=self.actor, mode="deny")
                    self.kernel.guardrails.check_file_access(path, op="write", actor="human", approval_granted=True)
                    return resolved, rel_posix, True
                if not self._asked or stopping.stopped():  # the last: Stop ended the question
                    raise AccessDeniedByGuardrail(rel_posix, "This needs the yes of a person, and nobody can be asked now. It was not written", actor=self.actor, mode="deny") from exc
                said = self.kernel.was_answered(tool_name, {"path": str(path), "text": text})  # else the agent asks for the yes that it did not get
                raise AccessDeniedByGuardrail(rel_posix, "The person said no to this change. It was not made. Do not try it in another way" if said else
                                              "Nobody answered the question whether this may be written. It was not written. That is not a no", actor=self.actor, mode="deny") from exc
            raise

    def _before_write(self) -> Optional[Callable[[str, Optional[bytes], bytes], None]]:
        """The last look before the text of a file is exchanged: nobody else can write it in between here."""
        if not self.must_stand:
            return self.log.will_write if self.log is not None else None

        def look(rel: str, was: Optional[bytes], new: bytes) -> None:
            if (asked := self.must_stand.pop(rel, None)) is not None and asked != _mark(was):
                raise ChangedSince(rel)
            if self.log is not None:
                self.log.will_write(rel, was, new)

        return look

    def edits_not_to_make(self, calls: Sequence[Mapping[str, Any]]) -> dict[int, dict[str, Any]]:
        """The tool calls of one answer, before the first is run -> the results of those edits that are left out (`edits_made.one_version`)."""

        def edit_of(call: Mapping[str, Any]) -> Optional[tuple[str, str, str]]:
            a = call.get("arguments") or {}
            if call.get("name") != "edit_file" or not a.get("old_text"):
                return None
            try:
                path = name_meant(str(a.get("path") or ""), self.workspace_root)
                rel = self.kernel.guardrails.check_file_access(path, op="read", actor="agent")[1]
                return None if not self._may_see(rel) or self.kernel.has_cut(rel) else (rel, str(a["old_text"]), str(a.get("new_text") or ""))  # edits beside a cut are looked at one by one
            except Exception:
                return None  # the edit itself says what is wrong

        def read(rel: str) -> Optional[str]:
            try:
                return (self.workspace_root / rel).read_text(encoding="utf-8", errors="replace")
            except OSError:
                return None

        edits = [edit_of(c) for c in calls]
        return {
            i: {"ok": ok, "tool": "edit_file", "path": edits[i][0], "summary": say, "raw_text": say, "mutated_paths": [], **({} if ok else {"error": say})}
            for i, (ok, say) in not_to_make(edits, read).items()
        }

    def edit_file(self, *, path: str, old_text: str, new_text: str) -> dict[str, Any]:
        resolved, rel_posix, allowed = self._check_write_access(path, f"Instead of:\n{old_text}\n\nThis:\n{new_text}")
        write_actor = "human" if allowed else self.actor
        if not resolved.exists() or not resolved.is_file():
            return {"ok": False, "tool": "edit_file", "path": rel_posix, "error": f"File not found: {shown_name(rel_posix)}", "mutated_paths": []}
        if not old_text:
            return {"ok": False, "tool": "edit_file", "path": rel_posix, "error": "old_text must be non-empty", "mutated_paths": []}

        beside: dict[str, Any] = {}
        if self.kernel.has_cut(rel_posix):
            beside = self.kernel.edit_beside_cuts(rel_posix, old_text, new_text)
            if beside.get("error"):
                return {"ok": False, "tool": "edit_file", "path": rel_posix, "error": beside["error"], "mutated_paths": []}
        cur_content = beside["seen"] if beside else resolved.read_text(encoding="utf-8", errors="replace")
        if self._edits_made.stands(rel_posix, cur_content, old_text, new_text):
            note = ALREADY.format(path=shown_name(rel_posix))
            return {"ok": True, "tool": "edit_file", "path": rel_posix, "summary": note, "raw_text": note, "mutated_paths": []}
        cur_hash = _sha256_text(cur_content)
        shown = self.kernel.without_server_keys(rel_posix, cur_content)  # what the model has of it
        seen_whole = not self._changed_by_others(rel_posix, shown)
        if no := self._loses_a_key(rel_posix, new_text):
            return {"ok": False, "tool": "edit_file", "path": rel_posix, "error": no, "mutated_paths": []}
        count = beside["count"] if beside else cur_content.count(old_text)
        if count == 0:
            self.stale_edit_count += 1
            said = edit_miss(shown, shown_name(rel_posix), old_text, new_text, changed=not seen_whole)
            if shown is not cur_content and old_text in shown:
                said = f"In these lines of {shown_name(rel_posix)} stands a key that you are not shown, so they cannot be found. Leave its line out of old_text."
            if said:
                error = said
            elif seen_whole and rel_posix in self._knows:  # to read it again would show the same text
                error = (f"old_text not found in {shown_name(rel_posix)} (current hash={cur_hash}). The file has not changed since you "
                         "read it, so old_text differs from it: take the lines from that text, or find them with grep_code.")
            else:
                error = f"old_text not found in {shown_name(rel_posix)} (current hash={cur_hash}); re-read the file first."
            return {
                "ok": False,
                "tool": "edit_file",
                "path": rel_posix,
                "stale_edit": True,
                "error": error,
                "mutated_paths": [],
                **({"raw_text": said} if said else {}),  # the model reads the lines as they are, not escaped
            }
        if old_text == new_text:
            said = f"Nothing was changed: old_text and new_text are the same, and {shown_name(rel_posix)} stays as it is."
            return {"ok": False, "tool": "edit_file", "path": rel_posix, "error": said, "raw_text": said, "mutated_paths": []}
        if count > 1:
            return {
                "ok": False,
                "tool": "edit_file",
                "path": rel_posix,
                "error": edit_miss(shown, shown_name(rel_posix), old_text, new_text)
                or f"old_text matched {count} times in {shown_name(rel_posix)}; provide more surrounding lines to make it unique.",
                "mutated_paths": [],
            }

        prev_digest = self.file_digests.get(rel_posix) or compute_file_digest(rel_posix, cur_content)
        updated = beside["updated"] if beside else cur_content.replace(old_text, new_text, 1)
        expected_hash = beside["expected_hash"] if beside else cur_hash
        self.kernel.agent_runs.ran_on.before_write(rel_posix, self.run)
        res = self.kernel.write_file(
            rel_posix,
            updated,
            beside_cuts=bool(beside),
            actor=write_actor,
            approval_granted=allowed,
            auto_mount_hot=(self.mode == "kv_os" and not self.defer_brick_refresh),
            expected_hash=expected_hash,
            defer_brick_refresh=self.defer_brick_refresh,
            before_write=self._before_write(),
        )
        if self.log is not None:
            self.log.wrote("edit_file", {"path": rel_posix, "old_text": old_text, "new_text": new_text}, asked=allowed and not self.auto_approve_writes)
        self._edits_made.add(rel_posix, old_text, new_text)
        self.kernel.written_by_agent(rel_posix, updated)
        cur_content, updated = shown, self.kernel.without_server_keys(rel_posix, updated)
        if beside:  # from here on only what the model may read
            try:
                updated = plain(self.kernel.text_for_model(rel_posix, actor="agent")[0])
            except CutUnclear:
                updated = ""
        new_digest = compute_file_digest(rel_posix, updated)
        delta = classify_file_change(prev_digest, new_digest)
        ast_sig = self._new_signature(updated, prev_digest, new_digest)
        self.file_digests[rel_posix] = new_digest
        self.last_read_hashes[rel_posix] = _sha256_text(updated)
        if seen_whole:  # else the rest of the file is still new to the model
            self._knows[rel_posix] = self.last_read_hashes[rel_posix] if beside or NOT_SHOWN in updated else res["content_hash"]
        self.mutated_paths_since_last_test.add(rel_posix)

        diff_lines = list(
            difflib.unified_diff(
                cur_content.splitlines(),
                updated.splitlines(),
                fromfile=f"a/{shown_name(rel_posix)}",
                tofile=f"b/{shown_name(rel_posix)}",
                lineterm="",
                n=2,
            )
        )
        diff_txt = "\n".join(diff_lines[:60])
        diff_left = f"\n[Cut here: {len(diff_lines) - 60} more lines of the diff are not shown.]" if len(diff_lines) > 60 else ""
        readable = updated or not beside  # else the person has to decide about a cut first
        summary = f"Edited {shown_name(rel_posix)}" + (f" ({edit_notes.counts(diff_lines)}).{self._parses(rel_posix, cur_content, updated)}" if readable else "") + self.mark_in(new_text)
        return {
            "ok": True,
            "tool": "edit_file",
            "path": rel_posix,
            "revision": res.get("revision"),
            "classification": delta["classification"],
            "should_silent_swap": bool(delta["should_silent_swap"]),
            "new_signature": ast_sig,
            "a3_notice": self._file_changed(rel_posix, int(res.get("revision") or 1), "edit_file", ast_sig) if ast_sig else None,
            "diff": diff_txt,
            "raw_text": f"{summary}\n```diff\n{diff_txt}\n```{diff_left}",
            "summary": summary,
            "mutated_paths": [rel_posix],
            "updated_content": updated,
        }

    def _loses_a_key(self, rel_posix: str, new: str) -> str:
        """Why this text may not be written: in it stands our mark where the file has the key of a connected server."""
        if NOT_SHOWN in new:
            with contextlib.suppress(OSError):
                now = (self.workspace_root / rel_posix).read_text(encoding="utf-8", errors="replace")
                if NOT_SHOWN not in now and server_keys.of_studio(self.kernel).out_of(now) != now:
                    return f"In your text stands {NOT_SHOWN} in the place of a key that you were not shown. Writing it would lose the key. Change other places with edit_file."
        return ""

    def mark_in(self, text: str) -> str:
        """What is said when our mark went into a file or a command: there it is no key."""
        return f"\n{MARK_WRITTEN}" if NOT_SHOWN in text and server_keys.of_studio(self.kernel) != server_keys.NONE else ""

    def write_file(self, *, path: str, content: str) -> dict[str, Any]:
        from kvlink.studio.kernel import RevisionConflictError

        with contextlib.suppress(AccessDeniedByGuardrail):  # before anybody is asked for a yes
            named = self.kernel.guardrails.canonicalize_path(path)[1]
            if (text := self._text_now(named)) is not None and self._changed_by_others(named, text) and self._may_see(named):
                return self._read_it_again(named)
        resolved, rel_posix, allowed = self._check_write_access(path, content)
        write_actor = "human" if allowed else self.actor
        if resolved.exists() and self.kernel.has_cut(rel_posix):
            return {"ok": False, "tool": "write_file", "path": rel_posix, "error": self.kernel.CUT_WHOLE, "mutated_paths": []}
        if no := self._loses_a_key(rel_posix, content):
            return {"ok": False, "tool": "write_file", "path": rel_posix, "error": no, "mutated_paths": []}
        text = self._text_now(rel_posix)
        if text is not None and self._changed_by_others(rel_posix, text):
            return self._read_it_again(rel_posix)
        prev_content = None if text is None else plain(text)
        prev_digest = compute_file_digest(rel_posix, prev_content) if prev_content is not None else None
        on_disk = prev_content
        if prev_content is not None and NOT_SHOWN in prev_content:  # the model has it without a key, and KVDeck compares with what stands there
            on_disk = plain(resolved.read_bytes().decode("utf-8", errors="replace"))
        expected_hash = (
            _sha256_text(on_disk)
            if on_disk is not None
            else ""
        )
        self.kernel.agent_runs.ran_on.before_write(rel_posix, self.run)
        try:
            res = self.kernel.write_file(
                rel_posix,
                content,
                actor=write_actor,
                approval_granted=allowed,
                auto_mount_hot=(
                    self.mode == "kv_os"
                    and not self.defer_brick_refresh
                    and not is_ephemeral_scratch_path(rel_posix)
                ),
                expected_hash=expected_hash,
                defer_brick_refresh=self.defer_brick_refresh,
                before_write=self._before_write(),
            )
        except RevisionConflictError:  # in this very moment
            return self._read_it_again(rel_posix)
        if self.log is not None:
            self.log.wrote("write_file", {"path": rel_posix, "content": content}, asked=allowed and not self.auto_approve_writes)
        self.kernel.written_by_agent(rel_posix, content)
        new_digest = compute_file_digest(rel_posix, content)
        classification = "CREATED" if prev_digest is None else classify_file_change(prev_digest, new_digest)["classification"]
        self.file_digests[rel_posix] = new_digest
        self.last_read_hashes[rel_posix] = _sha256_text(content)
        self._knows[rel_posix] = res["content_hash"]
        self.mutated_paths_since_last_test.add(rel_posix)
        lines = len(content.splitlines())
        size = f"new, {lines} lines" if prev_content is None else f"{lines} lines, before that {len(prev_content.splitlines())}"
        summary = f"Wrote {shown_name(rel_posix)} ({size}).{self._parses(rel_posix, prev_content, content)}{self.mark_in(content)}"
        return {
            "ok": True,
            "tool": "write_file",
            "path": rel_posix,
            "revision": res.get("revision"),
            "classification": classification,
            "raw_text": summary,
            "summary": summary,
            "mutated_paths": [rel_posix],
            "updated_content": content,
        }

    def look_before(self, command: str) -> SimpleNamespace:
        """How the project stands before a command, so that Undo knows what it changed."""
        writes = self.kernel.command_begins()
        snap = self._snapshot_stat()
        self.kernel.agent_runs.ran_on.step_begins(self, snap, writes)
        self.stashes.before(command)
        if self.keys is not None:
            self.keys.look()
        loaded = self._loaded_texts()
        was = self._left_running[1]
        meanwhile = self._meanwhile(was, snap, loaded) if was is not None else None
        known = {f for f in self._knows if not self._changed_by_others(f, self._text_now(f))}
        steps = self.kernel.steps_that_stand()
        self._texts.note(snap, self.kernel.agent_runs.ran_on.texts())
        steps.update(logs := self.kernel.agent_runs.ran_on.goes_on_in(self))
        self.step_began = time.time_ns()
        return SimpleNamespace(snap=snap, known=known, loaded=loaded, meanwhile=meanwhile, steps=steps, logs=logs, saved=self.kernel.undo_stack[-1:], writes=writes,
                               git=git_may_change(command, self.workspace_root) and git_state(self.workspace_root), began=self.step_began)

    def picture_after(self, since: Optional[_Picture] = None, used: Sequence[Any] = ()) -> _Picture:
        """The folder now. If something still runs in a terminal of this agent, the next look asks what it has changed since. `used`: just now."""
        still = [t for t in {id(t): t for t in (*self._left_running[0], *used)}.values() if agent_shell.works(t)]  # before the look, or its last change is missed
        self.looked = time.time_ns(), self.kernel.command_begins()
        now = self._snapshot_stat(since=since)
        self._left_running = still, now if still else None
        return now

    def look_after(self, command: str, before: SimpleNamespace, by: str = "run_command", used: Sequence[Any] = ()) -> tuple[Any, dict[str, Any]]:
        after = self.picture_after(before.snap, used)
        in_stash = self.stashes.after(command, still_runs=any(map(agent_shell.works, used)))
        self.kernel.command_ends(before.writes)
        own = {f: w for f, w in before.writes.files.items() if w is not None}  # of KVDeck: the command may have changed it once more after that
        # What stands there as the person saved it, or as Undo left it, is not the command's. `changed_elsewhere` tells the model before its next request
        theirs = {f for f, (data, _) in own.items() if undo_marks.mark_now(self.kernel, f) == undo_marks.mark(data)}
        theirs |= {now for now, was in before.writes.names.items() if was in before.snap and before.snap[was] == after.get(now)}  # the person gave it this name
        with self.kernel.graph.many_files():  # after a merge the graph is written once, not once for each file
            rescan = self._sync_external_mutations(before.snap, after, before.loaded, by, theirs)
        if before.meanwhile:
            rescan.update(meanwhile=before.meanwhile["changed"], notices=[*before.meanwhile["notices"], *rescan["notices"]])
        again = []
        for f in before.known - theirs:  # its own doing. Not what the person did before the command changed the file too, nor what came after the look at the folder
            text, state = self._text_now(f), self._state_of(f)
            if text is not None and ((f in before.snap or f in after) and after.get(f) != (state and state[:2]) or f in own and self._not_known(f, own[f][0])):
                continue
            self._knows[f] = "" if text is None else _sha256_text(text)
            again += [] if text is None else [f]
        with self.kernel.agent_runs.ran_on.notes:
            newer = self.kernel.saved_since(before.saved).union(before.writes.files)
            steps = {f: e for f, e in before.steps.items() if f not in newer and (self.run is None or e.get("run") == self.run.id)
                     and (f not in before.logs or grew(self.workspace_root / f, self._texts.get(f)))}
            self.kernel.agent_runs.note_command(
                command, self._texts, before.snap, after, before.began, steps, newer - own.keys(), self.run, before.git is not False and before.git != git_state(self.workspace_root), own, before.writes.names, before.writes.found)
        if server_keys.of_studio(self.kernel) != server_keys.NONE:  # as the work of a command these go to the model without the keys from here on. Looked at now, for Undo forgets a command
            for f in {*again, *rescan["created"], *(c["path"] for c in rescan["changed"])}:
                if NOT_SHOWN in (text := self._text_now(f) or "") and f in again:
                    self._knows[f] = _sha256_text(text)
        told = [in_stash]
        with contextlib.suppress(OSError, ValueError, subprocess.SubprocessError):  # Git is slow or broken: what the command itself said counts more
            changed = {f for f in {*before.snap, *after} - theirs if before.snap.get(f) != after.get(f)}  # also pictures: `rescan` has only files with text
            told.append(self.thrown_away.after(
                command, self.run, changed.union((c["path"] for c in rescan["changed"]), rescan["deleted"]), lambda name: (self._texts.get(name) or (None,))[0]))
            told.append(self.thrown_away.not_yours(command, self.run))
        rescan["in_stash"] = "\n".join(filter(None, told))
        return after, rescan

    def run_command(self, *, command: str, timeout: int = 0) -> dict[str, Any]:
        """`timeout` 0: none was named."""
        cmd_str = str(command or "").strip()
        named = bool(timeout)
        inner = whose_code.longest_limit(cmd_str)  # `timeout 580 pytest` says too how long it may take
        timeout = timeout or max(WAIT_S, inner + whose_code.OWN_END_S if inner else 0)
        if not cmd_str:
            return {"ok": False, "tool": "run_command", "error": "command is required", "mutated_paths": []}
        again = self.log is not None and self.log.second
        own = again and self.log.own  # the one run that KVDeck makes to compare: the yes of this run covers it
        if again:
            if cmd_str not in self.log.allowed:
                no = self.log.only_these()
                return {"ok": False, "tool": "run_command", "denied": True, "error": no, "raw_text": no, "mutated_paths": []}
            timeout, named = self.log.allowed[cmd_str], True

        self._end_now = False
        covered = False  # by a yes for the whole run
        allowed: Optional[set[str]] = None  # with a yes to just this command: the hidden files that the question named
        # Respect Studio Layer-1 Guardrails webmcp policy for `term.run_command`
        if not self.auto_approve_commands:
            pol = self.kernel.guardrails.get_webmcp_tier("term.run_command")
            if pol == "deny":
                return {"ok": False, "tool": "run_command", "error": "term.run_command denied by Studio guardrails", "mutated_paths": []}
            covered = pol == "confirm" and not own and self.interactive_approvals and not self._stopped and self.kernel.agent_runs.covers(self.run, cmd_str)
            if pol == "confirm" and not own and not covered:
                if self.interactive_approvals and hasattr(self.kernel, "request_tool_approval_blocking"):
                    allowed = self.kernel.agent_runs.hidden_by_name(cmd_str)
                    asked = {"command": cmd_str, "timeout": int(timeout)}
                    approved = self._request_approval("term.run_command", asked)
                    if not approved:
                        return {
                            "ok": False,
                            "tool": "run_command",
                            "approval_required": True,
                            "denied": True,
                            "error": "The agent that you work for did not allow this command." if self.run is not None and self.run.gate is not None else
                            "Human rejected term.run_command in Studio approval queue." if self.kernel.was_answered("term.run_command", asked) else
                            "Nobody answered the question whether term.run_command may run. It was not run. That is not a no.",
                            "mutated_paths": [],
                        }
                else:
                    return {
                        "ok": False,
                        "tool": "run_command",
                        "approval_required": True,
                        "error": "term.run_command requires human approval in Studio guardrails (enable auto_approve_commands or approve in UI).",
                        "mutated_paths": [],
                    }

        if self._end_now:
            return {"ok": False, "tool": "run_command", "denied": True, "error": f"It was not run. {TAKEN_BACK}", "mutated_paths": []}
        before = self.look_before(cmd_str)
        before_snap = before.snap
        env = _scrubbed_shell_env(self.workspace_root)
        t0 = time.perf_counter()
        wait_s = min(max(1, int(timeout)), LONGEST_WAIT_S)
        left = self.time_for_commands()
        if left is not None and left <= 0:
            return {"ok": False, "tool": "run_command", "error": NO_TIME, "mutated_paths": []}
        cut_short = left is not None and left < wait_s
        if left is not None:
            wait_s = min(wait_s, left)
        timed_out = False
        exit_code = -1
        stdout_txt = ""
        stderr_txt = ""
        proc: Optional[subprocess.Popen[str]] = None
        guard: Optional[subprocess.Popen[bytes]] = None
        shell: Optional[CommandOver] = None
        keys, of_servers = stored_keys(), server_keys.of_studio(self.kernel)
        watch = whose_code.Watch(cmd_str)
        try:
            proc = subprocess.Popen(
                ["bash", "-lc", watch.line],
                cwd=str(self.workspace_root),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            self._running = proc
            shell = CommandOver(proc.pid, getattr(self.kernel._doing, "by", ""), self.run)
            ordinary_harm.started(proc.pid)
            guard = _ends_with_us(proc.pid)
            if self._stopped:
                self.stop()
            elif self._end_now:
                self._end_it()
            streamed = callable(self.on_command_chunk)
            try:
                if streamed:
                    import threading as _th
                    live = None if own else self.on_live
                    out_lines: list[str] = []
                    err_lines: list[str] = []

                    def _pump(pipe: Any, acc: list[str]) -> None:
                        if pipe is None:
                            return
                        try:
                            for ln in pipe:
                                acc.append(ln)
                                if live is not None:
                                    live(watch.clean(ln))
                        except Exception:
                            pass

                    t_out = _th.Thread(target=_pump, args=(proc.stdout, out_lines), daemon=True)
                    t_err = _th.Thread(target=_pump, args=(proc.stderr, err_lines), daemon=True)
                    t_out.start()
                    t_err.start()
                    proc.wait(timeout=wait_s)
                    shell.shell_ended()
                    t_out.join(timeout=2.0)
                    t_err.join(timeout=2.0)
                    stdout_txt = "".join(out_lines)
                    stderr_txt = "".join(err_lines)
                    exit_code = int(proc.returncode or 0)
                else:
                    stdout_txt, stderr_txt = proc.communicate(timeout=wait_s)
                    exit_code = int(proc.returncode or 0)
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except OSError:
                    try:
                        proc.kill()
                    except OSError:
                        pass
                if streamed:  # the two threads read on, and nobody else may read beside them
                    t_out.join(timeout=5.0)
                    t_err.join(timeout=5.0)
                    stdout_txt, stderr_txt = "".join(out_lines), "".join(err_lines)
                else:
                    try:
                        stdout_txt, stderr_txt = proc.communicate(timeout=5)  # with what came before
                    except subprocess.TimeoutExpired as exc:  # something that it started lives on and holds the pipes
                        stdout_txt, stderr_txt = (said.decode("utf-8", "replace") if isinstance(said, bytes) else said or "" for said in (exc.stdout, exc.stderr))
                exit_code = 124
        finally:
            self._running = None
            if shell is not None:
                self.kernel.terminals.command_over(shell)
            if guard is not None:
                with contextlib.suppress(OSError, ValueError, subprocess.TimeoutExpired):
                    guard.communicate(b"\n", timeout=5)
            if proc is not None:
                for pipe in (proc.stdout, proc.stderr):
                    try:
                        if pipe is not None:
                            pipe.close()
                    except Exception:
                        pass
            stdout_txt, stderr_txt = watch.clean(stdout_txt), watch.clean(stderr_txt)
            codes = watch.over(exit_code, stdout_txt, cut_off=timed_out or self._stopped or self._end_now)
            exit_code = codes.code
            after_snap, rescan = self.look_after(cmd_str, before)
            if shell is not None:
                self.kernel.agent_runs.ran_on.step_ended(self, cmd_str, after_snap, shell, shell.left_at_once())

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        keys = {*keys, *stored_keys()}
        of_servers = of_servers.and_(server_keys.of_studio(self.kernel))
        stdout_txt, stderr_txt = (of_servers.out_of(without_keys(text, keys)) for text in (stdout_txt, stderr_txt))
        if yes := self.kernel.agent_runs.read_by_yes(self.run):  # asked for only now: the rules can have changed while it ran
            allowed = {*(allowed or ()), *yes}
        checked = covered or allowed is not None or self.may_show is not None
        hides_keys = self.keys is not None and self.keys.on()
        every = {*before_snap.hidden, *after_snap.hidden}.difference(allowed or ())
        hidden = not_keys(every, hides_keys)
        if checked:
            stdout_txt = self.kernel.agent_runs.without_hidden_lines(cmd_str, stdout_txt, hidden.difference(self.may_show or ()))
            stdout_txt = self.kernel.agent_runs.without_changes(cmd_str, stdout_txt, {*(allowed or ()), *(self.may_show or ())})
        printed = f"{stdout_txt}\n{stderr_txt}"
        clean = lambda text: text  # noqa: E731
        if self.keys is not None:
            self.keys.look()
            own = set(rescan["created"]) | {c["path"] for c in rescan["changed"]}
            may_have = None if not covered and self.may_show is None else self.may_show or ()  # a yes to `cat .env` is one to its remarks
            clean = lambda text: self.keys.hide_from_output(text, lambda v: self._texts.shown(v, own), may_have)  # noqa: E731
        whole = stdout_txt, stderr_txt
        stdout_txt, stderr_txt = map(clean, whole)

        def holds(text: str, cleaned: Optional[str] = None) -> list[str]:
            """The hidden files whose text is in it. Of a file that holds keys only what is left when these are taken out counts (`cleaned`)."""
            found = self.kernel.agent_runs.shows_hidden(text, hidden, self._texts, self.run, cmd_str, hides_keys)
            if with_keys := every - hidden - set(self.may_show or ()):
                found = [*found, *self.kernel.agent_runs.shows_hidden(clean(text) if cleaned is None else cleaned, with_keys, self._texts, self.run, keys_out=True)]
            return [n for n in found if n not in (allowed or ())]

        shown = holds(printed, f"{stdout_txt}\n{stderr_txt}") if checked else []
        if shown and self.command_chars == COMMAND_MAX_CHARS and (less := ends_without(*whole, holds)) is not None:
            (stdout_txt, stderr_txt), shown = map(clean, less), []
        through = shown if checked else self.kernel.agent_runs.shows_hidden(printed, hidden, self._texts, self.run, cmd_str, hides_keys)
        if shown:
            if not (set(shown) <= set(self.may_show) if self.may_show is not None else self._request_approval(OUTPUT, {"command": cmd_str, "holds text of": shown})):
                if self.may_show is not None:
                    self.held_back[cmd_str] = shown
                stdout_txt, stderr_txt, through = LEFT_OUT, "", []
        self.let_read |= {*(allowed or ()), *through}
        self._shown_by_command = self.kernel.agent_runs.files_shown(cmd_str, f"{ends(stdout_txt)}\n{ends(stderr_txt)}", set(after_snap))
        if callable(self.on_command_chunk):  # only now: what is left out for the model is no preview either
            for stream_name, text in (("stdout", stdout_txt), ("stderr", stderr_txt)):
                for ln in text.splitlines(keepends=True):
                    with contextlib.suppress(Exception):
                        self.on_command_chunk(stream_name, ln)
        if self._end_now:
            stderr_txt = f"{stderr_txt}\n[{TAKEN_BACK} So the command was ended. What it had changed until then stays.]".lstrip()
        self.kernel.terminals.note(cmd_str, getattr(self.kernel._doing, "by", ""), exit_code, "\n".join(filter(None, (stdout_txt.rstrip("\n"), stderr_txt.rstrip("\n")))), codes.whose, codes.failed)
        self.command_run_count += 1
        said = None if timed_out or self.stashes.left() else round_notes.tests_passed(cmd_str, f"{stdout_txt}\n{stderr_txt}", exit_code, codes.tests)
        if said:
            self.mutated_paths_since_last_test.clear()
        if self.asked is not None:  # here is the whole output: what the model gets of a long one is its two ends
            if round_notes.is_edit(cmd_str, bool(rescan["changed"] or rescan["deleted"])):  # before the tests: `sed -i ... && pytest` tests the new code
                self.asked.changed()
            self.asked.ran(cmd_str, f"{stdout_txt}\n{stderr_txt}", said)
        if self.log is not None:
            self.log.ran(
                cmd_str, int(timeout), f"{stdout_txt}\n{stderr_txt}", exit_code=exit_code if codes.failed else 0, cut_off=timed_out,
                created=rescan["created"], changed=[c["path"] for c in rescan["changed"] if c["path"] not in rescan["created"]] + rescan["deleted"],
                hidden_changed=any(f in before_snap.hidden for f in after_snap.hidden) or any(self._state_of(f) is None for f in before_snap.hidden),
                all_seen=before_snap.end is None and after_snap.end is None, seen=after_snap,
            )

        combined_out = []
        if stdout_txt:
            combined_out.append("STDOUT:\n" + format_head_tail(stdout_txt, max_chars=3200))
        if stderr_txt:
            combined_out.append("STDERR:\n" + format_head_tail(stderr_txt, max_chars=1600))
        if rescan["notices"]:
            combined_out.append("WORKSPACE MUTATION NOTICES:\n" + "\n".join(rescan["notices"]))
        status = f"{codes.shown} elapsed={elapsed_ms:.1f}ms" + ("" if not timed_out else f" [{ENDED_FOR_THE_ANSWER}]" if cut_short else f" [{ended_after(wait_s, named)}]")
        status += self.mark_in(cmd_str)
        status += f"\n[{rescan['in_stash']}]" if rescan["in_stash"] else ""  # beside the exit line, which stays when a long output is cut
        raw_out = (
            f"$ {cmd_str}\n{status}"
            + ("\n" + "\n\n".join(combined_out) if combined_out else "\n(no output)")
        )
        mutated_paths = [c["path"] for c in rescan["changed"]] + list(rescan["deleted"])
        summary = (
            f"cmd {codes.shown} ({elapsed_ms:.0f}ms)"
            + (f" · {len(mutated_paths)} file(s) mutated" if mutated_paths else "")
        )
        return {
            "ok": not codes.failed and not timed_out,
            "tool": "run_command",
            "command": cmd_str,
            **codes.as_result(),
            "timed_out": timed_out,
            "run_was_over": timed_out and cut_short,  # not the command's own time: that for the whole request
            "elapsed_ms": elapsed_ms,
            "stdout": format_head_tail(stdout_txt, max_chars=3200),
            "stderr": format_head_tail(stderr_txt, max_chars=1600),
            "raw_text": raw_out,
            "output_hash": last_step.hash_of([stdout_txt, stderr_txt]),  # of all of it: `raw_text` leaves out the middle of a long output
            "for_model": raw_out if len(raw_out) <= COMMAND_MAX_CHARS and (self.command_chars == COMMAND_MAX_CHARS or len(stdout_txt) <= 3200 and len(stderr_txt) <= 1600)
            else command_for_model(cmd_str, status, stdout_txt, stderr_txt, max_chars=self.command_chars, plain=self.command_chars > COMMAND_MAX_CHARS),
            "summary": summary,
            "mutated_paths": mutated_paths,
            "rescan": rescan,
        }

    def stop(self) -> None:
        """The person pressed Stop: a command that runs ends now, with everything it has started."""
        if self.log is not None and self.log.second:
            self.log.stopped = True
        self._stopped = True
        if self.run is not None:
            self.run.stopped = True
        self._end_it()

    def end_command(self) -> None:
        """The right for the command that runs, or is about to, was taken back. The run itself goes on."""
        self._end_now = True
        self._end_it()

    def _end_it(self) -> None:
        proc = self._running
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)  # it has its own group (`start_new_session`)
            except OSError:
                pass

    def kv_w0_pin(self, *, key: str, value: str, kind: str = "fact") -> dict[str, Any]:
        clean_key = str(key or "").strip()
        clean_val = str(value or "").strip()
        if not clean_key or not clean_val:
            return {"ok": False, "tool": "kv_w0_pin", "error": "key and value are required", "mutated_paths": []}
        sec_map = {
            "fact": "verified_facts",
            "verified_facts": "verified_facts",
            "decision": "verified_facts",
            "decisions_made": "verified_facts",
            "hypothesis": "active_hypotheses",
            "active_hypotheses": "active_hypotheses",
            "open_question": "active_hypotheses",
            "open_questions": "active_hypotheses",
            "call_graph": "call_graph_links",
            "call_graph_links": "call_graph_links",
            "ruled_out": "ruled_out",
            "capsule": "turn_capsules",
            "turn_capsules": "turn_capsules",
        }
        sec = sec_map.get(str(kind or "fact").strip().lower(), "verified_facts")
        ops = [{"op": "add", "section": sec, "id": clean_key, "text": clean_val}]
        if hasattr(self.kernel, "update_working_memory"):
            diff = self.kernel.update_working_memory(ops, actor=self.actor)
        else:
            diff = self.kernel.working_memory.apply_ops(ops)
        snap = diff.get("snapshot") or self.kernel.working_memory.snapshot()
        return {
            "ok": True,
            "tool": "kv_w0_pin",
            "key": clean_key,
            "w0_revision": snap.get("revision", 0),
            "raw_text": f"Pinned W0[{clean_key}] (rev {snap.get('revision', 0)}): {clean_val}",
            "summary": f"W0[{clean_key}] pinned",
            "mutated_paths": [],
        }

    def kv_w0_unpin(self, *, key: str) -> dict[str, Any]:
        clean_key = str(key or "").strip()
        if not clean_key:
            return {"ok": False, "tool": "kv_w0_unpin", "error": "key is required", "mutated_paths": []}
        ops = [{"op": "remove", "id": clean_key}]
        if hasattr(self.kernel, "update_working_memory"):
            diff = self.kernel.update_working_memory(ops, actor=self.actor)
        else:
            diff = self.kernel.working_memory.apply_ops(ops)
        snap = diff.get("snapshot") or self.kernel.working_memory.snapshot()
        removed = diff.get("removed") or []
        return {
            "ok": True,
            "tool": "kv_w0_unpin",
            "key": clean_key,
            "removed": bool(removed),
            "w0_revision": snap.get("revision", 0),
            "raw_text": (
                f"Removed W0[{clean_key}] (rev {snap.get('revision', 0)})."
                if removed
                else f"W0[{clean_key}] was not present (rev {snap.get('revision', 0)})."
            ),
            "summary": f"W0[{clean_key}] unpinned" if removed else f"W0[{clean_key}] not found",
            "mutated_paths": [],
        }

    def kv_offload(self, *, path: str) -> dict[str, Any]:
        rel = without_dot_slash(str(path or "").strip())
        if not rel:
            return {"ok": False, "tool": "kv_offload", "error": "path is required", "mutated_paths": []}
        target_bid = None
        for b in list(self.kernel.active_bricks):
            if b.get("file") == rel or b.get("id") == rel:
                target_bid = b["id"]
                break
        if not target_bid:
            return {"ok": False, "tool": "kv_offload", "path": rel, "error": f"No active brick mounted for {shown_name(rel)}", "mutated_paths": []}
        supports_offload = bool(getattr(self.kernel.adapter, "supports_kv_bricks", False))
        ram_offloaded = False
        if supports_offload and hasattr(self.kernel, "apply_ids"):
            try:
                off_res = self.kernel.apply_ids(
                    action="offload",
                    ids=[target_bid],
                    target="ram",
                    actor=self.actor,
                )
                ram_offloaded = bool(isinstance(off_res, dict) and off_res.get("ok"))
            except Exception:
                ram_offloaded = False
        if not ram_offloaded:
            self.kernel.evict_brick(target_bid, to_vault=True, exact_only=True)  # it may have left already, and `a.pyi` is not `a.py`
        action_label = (
            "offloaded to RAM Warm (0 attention tokens)"
            if ram_offloaded
            else "evicted to Vault (fallback adapter: will re-extract on reload)"
        )
        return {
            "ok": True,
            "tool": "kv_offload",
            "path": rel,
            "brick_id": target_bid,
            "supports_offload": supports_offload,
            "ram_warm": ram_offloaded,
            "residency": "RAM_WARM" if ram_offloaded else "TEXT_ONLY",
            "raw_text": f"Brick {shown_name(rel)} {action_label}.",
            "summary": f"Offloaded {shown_name(rel)}" if ram_offloaded else f"Evicted {shown_name(rel)} to Vault",
            "mutated_paths": [],
        }

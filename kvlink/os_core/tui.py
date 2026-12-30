"""Fast, Snappy Lightweight Interactive TUI (`KVDeckTUI`) for `kvdeck chat`.

Design Goals:
  - **Ultra-fast startup (`< 80 ms` import & boot):** Pure Python stdlib at import time;
    NEVER imports `torch`, `numpy`, or heavy ML stacks. Optionally upgrades to `rich` +
    `prompt_toolkit` lazily if installed in the active environment, AND falls back
    seamlessly to a crisp pure-stdlib ANSI streaming renderer (`0` required third-party deps).
  - **Live Top Status Strip:**
      `KVDeck | MODEL | 3 files loaded, 1 put away | 18% full`, and warnings, tasks and the last check if there are any
  - **Collapsible `<think>` Live Stream:**
      Streams compact dimmed live reasoning token counter / preview while thinking, cleanly
      separating `<think>` from final markdown answer (with `/think` toggle to expand/collapse).
  - **Compact Syntax/Color Diff Preview** on `edit`/`write` tool calls.
  - **Non-Destructive Mid-Turn Steer Queue (`Ctrl-C` during generation):**
      Pauses/interrupts the active turn cleanly without crashing the session, preserves
      `SessionTree` + `.kvcore/`, and lets the user inject a steering correction into the next turn.
  - **Interactive Slash Commands:**
      `/help`, `/soul [preset]`, `/core`, `/wrap`, `/check [path]`, `/canary`,
      `/mcp [list|experts|discover <q>|reload|savings]`, `/tree [id]` (ASCII branch tree + jump/fork),
      `/think`, `/reload`, `/quit`.
"""
from __future__ import annotations

import contextlib
import difflib
import hashlib
import importlib.util
import os
import re
import select
import shutil
import signal
import sys
import textwrap
import threading
import time
import unicodedata
from dataclasses import dataclass
from typing import Any, Callable, Generator, Iterable, Iterator, Mapping, Optional, Sequence, TextIO

from kvlink.shown_name import plain_text, shown_name
from kvlink.typed_text import as_typed

from .session_filters import (
    FILTER_MODES,
    PicoTaskBoard,
    SessionBookmarkStore,
    cycle_filter_mode,
    render_filtered_tree,
)

# Pure-stdlib ANSI color codes (zero external dependencies; strictly inline — NEVER alt-screen!)
ANSI_RESET = "\033[0m"
ANSI_BOLD = "\033[1m"
ANSI_DIM = "\033[2m"
ANSI_RED = "\033[31m"
ANSI_GREEN = "\033[32m"
ANSI_YELLOW = "\033[33m"
ANSI_BLUE = "\033[34m"
ANSI_MAGENTA = "\033[35m"
ANSI_CYAN = "\033[36m"
ANSI_GRAY = "\033[90m"
ANSI_BG_SLATE = "\033[48;5;235m"

# DEC Mode 2026 Synchronized Output (prevents flicker on inline repaints; NEVER alt-screen \x1b[?1049h)
DEC_SYNC_START = "\x1b[?2026h"
DEC_SYNC_END = "\x1b[?2026l"

_ANSI_STRIP_RE = re.compile(r"\x1b\[[?0-9;]*[A-Za-z]")
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


def one_line(text: Any) -> str:
    """A command as it stands behind `[tool] bash:`."""
    return plain_text(text or "").replace("\n", "\\n")


def one_command(command: Any) -> str:
    """Behind `[tool] bash:`: the first line whole, for the person has no other place to read what ran, and how many come behind it."""
    first, *more = str(command or "").strip().split("\n")
    return one_line(first) + (f" ... and {len(more)} more line{'s' * (len(more) > 1)}" if more else "")


SEARCHES = ("grep_code", "list_files", "terminal")  # of Studio's agent: their results say in one line what came of it


def asked_for(tool: str, args: Mapping[str, Any]) -> str:
    """What a tool was called with, as far as it says something to a person."""
    if tool in ("grep_code", "mem_search", "list_files"):
        what, where = args.get("pattern") or args.get("query"), args.get("subdir") or args.get("path") or args.get("dir")
        return " in ".join(one_line(x) for x in (what, where) if x)
    return one_line(args.get("type") or args.get("key") or "") if tool in ("terminal", "kv_w0_pin", "kv_w0_unpin") else ""


def strip_ansi(text: str) -> str:
    """Strip ANSI SGR and DEC private-mode escape sequences from `text`."""
    return _ANSI_STRIP_RE.sub("", str(text or ""))


@contextlib.contextmanager
def synchronized_frame(stdout: TextIO, *, enabled: bool = True) -> Iterator[None]:
    """Wrap an inline viewport repaint in DEC Mode 2026 (`\\x1b[?2026h` ... `\\x1b[?2026l`).

    Guarantees `\\x1b[?2026l` is ALWAYS emitted in `finally:` (and on `SIGINT`) so the
    terminal is never left frozen in synchronized output mode.
    """
    if not enabled:
        yield
        return

    sync_open = False
    prev_sigint: Any = None
    installed_sigint = False

    def _close_sync() -> None:
        nonlocal sync_open
        if sync_open:
            sync_open = False
            try:
                stdout.write(DEC_SYNC_END)
                stdout.flush()
            except Exception:
                pass

    def _sigint_handler(signum: int, frame: Any) -> None:
        _close_sync()
        if callable(prev_sigint):
            prev_sigint(signum, frame)
        elif prev_sigint == signal.SIG_DFL:
            raise KeyboardInterrupt

    if threading.current_thread() is threading.main_thread():
        try:
            prev_sigint = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, _sigint_handler)
            installed_sigint = True
        except Exception:
            installed_sigint = False

    try:
        stdout.write(DEC_SYNC_START)
        stdout.flush()
        sync_open = True
        yield
    finally:
        _close_sync()
        if installed_sigint:
            try:
                signal.signal(signal.SIGINT, prev_sigint)
            except Exception:
                pass


class RenderedBlockCache:
    """Caches rendered inline ANSI lines per finished message or `<think>` block."""

    def __init__(self, *, max_entries: int = 256) -> None:
        self._max_entries = max(16, int(max_entries))
        self._cache: dict[tuple[str, str, bool, bool], tuple[str, ...]] = {}
        self.hits: int = 0
        self.misses: int = 0

    def render(
        self,
        *,
        kind: str,
        raw_text: str,
        ansi: bool,
        show_think: bool,
        renderer: Callable[[str], Sequence[str]],
    ) -> tuple[str, ...]:
        digest = hashlib.sha256(str(raw_text or "").encode("utf-8", errors="replace")).hexdigest()[:16]
        key = (str(kind), digest, bool(ansi), bool(show_think) if kind == "think" else False)
        cached = self._cache.get(key)
        if cached is not None:
            self.hits += 1
            return cached
        self.misses += 1
        lines = tuple(renderer(raw_text))
        if len(self._cache) >= self._max_entries:
            oldest = next(iter(self._cache))
            self._cache.pop(oldest, None)
        self._cache[key] = lines
        return lines

    def invalidate_kind(self, kind: str) -> int:
        keys = [k for k in self._cache if k[0] == kind]
        for k in keys:
            del self._cache[k]
        return len(keys)

    def stats(self) -> dict[str, int]:
        return {"entries": len(self._cache), "hits": self.hits, "misses": self.misses}


def _style(text: str, *codes: str, enabled: bool = True) -> str:
    if not enabled or not codes:
        return text
    return f"{''.join(codes)}{text}{ANSI_RESET}"


def _format_saved_tokens(tokens: int) -> str:
    n = max(0, int(tokens))
    if n >= 1000:
        return f"{n / 1000.0:.1f}k"
    return str(n)


def detect_optional_tui_backends() -> dict[str, bool]:
    """Check lazily whether optional `rich` and `prompt_toolkit` packages are importable."""
    return {
        "rich": importlib.util.find_spec("rich") is not None,
        "prompt_toolkit": importlib.util.find_spec("prompt_toolkit") is not None,
    }


def _est_tokens_fast(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


class ThinkStreamSplitter:
    """Incremental chunk-safe parser separating `<think>...</think>` from final answer content."""

    def __init__(self) -> None:
        self.in_think: bool = False
        self._buf: str = ""

    def feed(self, delta: str) -> list[tuple[str, str]]:
        """Feed a content delta and return typed segments `[('think'|'answer', text), ...]`."""
        if not delta:
            return []
        self._buf += str(delta)
        out: list[tuple[str, str]] = []

        while self._buf:
            tag = _THINK_CLOSE if self.in_think else _THINK_OPEN
            low = self._buf.lower()
            idx = low.find(tag)
            if idx != -1:
                if idx > 0:
                    out.append(("think" if self.in_think else "answer", self._buf[:idx]))
                self._buf = self._buf[idx + len(tag) :]
                self.in_think = not self.in_think
                continue

            # Hold back any suffix that could be a partial prefix of `<think>` or `</think>`
            hold = 0
            max_check = min(len(self._buf), len(tag) - 1)
            for k in range(max_check, 0, -1):
                if low.endswith(tag[:k]):
                    hold = k
                    break

            emit_end = len(self._buf) - hold
            if emit_end > 0:
                out.append(("think" if self.in_think else "answer", self._buf[:emit_end]))
                self._buf = self._buf[emit_end:]
            break

        return out

    def flush(self) -> list[tuple[str, str]]:
        """Flush any buffered partial tag characters at end-of-turn."""
        if not self._buf:
            return []
        rem = self._buf
        self._buf = ""
        return [("think" if self.in_think else "answer", rem)]


def format_status_strip(
    status: Mapping[str, Any],
    *,
    alerts: Sequence[str] = (),
    ansi: bool = True,
    task_status: Optional[str] = None,
) -> str:
    """The line above the prompt: the model, what is loaded and how full it is. Anything else only if there is something to say.

    `alerts`: what the watchdog warns of, in its own words."""
    name = str(status.get("model") or "")
    model = name.rstrip("/").rpartition("/")[2] if name and name != status.get("adapter") else "model unknown"
    loaded, away = int(status.get("mounted_bricks") or 0), int(status.get("ram_warm_bricks") or 0)
    files = f"{loaded} file{'' if loaded == 1 else 's'} loaded" if loaded else "no file loaded"
    fill = float(status.get("context_fill_pct") or 0.0)
    check = str(status.get("last_check_verdict") or "").strip().upper()
    parts = [
        _style("KVDeck", ANSI_BOLD, ANSI_CYAN, enabled=ansi),
        _style(model, ANSI_BOLD, enabled=ansi),
        files + (f", {away} put away" if away else ""),
        str(status["room"]) if "room" in status else _style(f"{fill:.0f}% full" if fill >= 1 or not loaded else "under 1% full", ANSI_GREEN if fill < 60.0 else ANSI_YELLOW if fill < 75.0 else ANSI_RED, enabled=ansi),
    ]
    if check:
        colour = {"PASS": ANSI_GREEN, "WARN": ANSI_YELLOW, "FAIL": ANSI_RED}.get(check, ANSI_GRAY)
        parts.append(_style(f"last check: {check.lower()}", ANSI_BOLD, colour, enabled=ansi))
    if task_status:
        parts.append(_style(str(task_status), ANSI_DIM, ANSI_CYAN, enabled=ansi))
    parts += [_style(line, ANSI_BOLD, ANSI_YELLOW, enabled=ansi) for line in alerts]
    return _style(" | ", ANSI_DIM, enabled=ansi).join(filter(None, parts))


def format_ansi_diff_preview(
    tool: str,
    arguments: Mapping[str, Any],
    result: Mapping[str, Any],
    *,
    color: bool = True,
    max_lines: int = 16,
) -> str:
    """Format a compact ANSI-colored summary + unified diff preview for `edit`/`write` and tool results."""
    tname = str(tool or "")
    ok = bool(result.get("ok", True))

    if result.get("timed_out") and result.get("run_was_over"):
        return _style(f"[stopped] {tname}: it was ended after {float(result.get('elapsed_ms') or 0) / 1000:.0f} s, because the time for this request is nearly over", ANSI_YELLOW, enabled=color)
    if result.get("timed_out"):
        given = f" after {arguments['timeout']} s" if arguments.get("timeout") else ""
        return _style(f"[stopped] {tname}: it took too long and was ended{given}", ANSI_YELLOW, enabled=color)
    if result.get("vetoed"):
        return _style(f"[vetoed] {tname}: {result.get('reasons')}", ANSI_BOLD, ANSI_RED, enabled=color)
    if result.get("aborted"):
        return _style(f"[aborted] {tname}", ANSI_YELLOW, enabled=color)
    if not ok:
        from kvlink import whose_code  # here and not above: its patterns cost the start of the chat 6 ms

        err_detail = result.get("error") or whose_code.shown(result)
        return _style(f"[error] {tname}: {err_detail}", ANSI_RED, enabled=color)

    if tname == "edit":
        path = str(result.get("path") or arguments.get("path") or "")
        if result.get("note"):
            return _style(f"[done] edit {path}: {result['note']}", ANSI_GREEN, enabled=color)
        old_lines = str(arguments.get("old_text") or "").splitlines()
        new_lines = str(arguments.get("new_text") or "").splitlines()
        header = _style(
            f"[done] edit {path} (+{len(new_lines)} -{len(old_lines)} lines)",
            ANSI_BOLD,
            ANSI_GREEN,
            enabled=color,
        )
        diff_lines = list(
            difflib.unified_diff(
                old_lines,
                new_lines,
                fromfile=f"a/{path}",
                tofile=f"b/{path}",
                lineterm="",
                n=2,
            )
        )
        if not diff_lines:
            return header
        rendered: list[str] = [header]
        shown = diff_lines[: max(1, int(max_lines))]
        for ln in shown:
            if ln.startswith(("+++", "---")):
                rendered.append("  " + _style(ln, ANSI_BOLD, ANSI_GRAY, enabled=color))
            elif ln.startswith("@@"):
                rendered.append("  " + _style(ln, ANSI_CYAN, enabled=color))
            elif ln.startswith("+"):
                rendered.append("  " + _style(ln, ANSI_GREEN, enabled=color))
            elif ln.startswith("-"):
                rendered.append("  " + _style(ln, ANSI_RED, enabled=color))
            else:
                rendered.append("  " + _style(ln, ANSI_DIM, enabled=color))
        if len(diff_lines) > len(shown):
            rendered.append(
                "  " + _style(f"... (+{len(diff_lines) - len(shown)} more diff lines)", ANSI_DIM, enabled=color)
            )
        return "\n".join(rendered)

    if tname == "write":
        path = str(result.get("path") or arguments.get("path") or "")
        content_lines = str(arguments.get("content") or "").splitlines()
        n_bytes = int(result.get("bytes") or len(str(arguments.get("content") or "").encode("utf-8")))
        header = _style(
            f"[done] write {path} (+{len(content_lines)} lines, {n_bytes}B)",
            ANSI_BOLD,
            ANSI_GREEN,
            enabled=color,
        )
        if not content_lines:
            return header
        cap = min(len(content_lines), max(1, min(int(max_lines), 8)))
        rendered = [header]
        for ln in content_lines[:cap]:
            rendered.append("  " + _style(f"+{ln}", ANSI_GREEN, enabled=color))
        if len(content_lines) > cap:
            rendered.append(
                "  " + _style(f"... (+{len(content_lines) - cap} more lines)", ANSI_DIM, enabled=color)
            )
        return "\n".join(rendered)

    if tname == "read":
        path = str(result.get("path") or arguments.get("path") or "")
        total = int(result.get("total_lines") or 0)
        first, last = int(result.get("start_line") or 1), int(result.get("end_line") or total)
        part = f"{first} to {last} of " if 0 < last - first + 1 < total else ""
        return _style(f"[done] read {path} ({part}{total} lines)", ANSI_CYAN, enabled=color)

    if tname == "bash":
        from kvlink import whose_code  # here and not above: its patterns cost the start of the chat 6 ms

        return _style(f"[done] bash {whose_code.shown(result)}", ANSI_CYAN, enabled=color)

    if tname == "mcp_discover":
        matched = int(result.get("matched", len(result.get("cards") or ())))
        lat = result.get("latency_ms", 0.0)
        doms = ",".join(result.get("domains_matched") or ()) or "none"
        return _style(
            f"[done] mcp_discover matched={matched} domains=[{doms}] ({lat} ms, 0B T0 growth)",
            ANSI_CYAN,
            enabled=color,
        )

    if tname == "mcp_call":
        qual = str(result.get("qualified_name") or f"{arguments.get('server', '')}.{arguments.get('tool', '')}")
        lat = result.get("latency_ms", 0.0)
        return _style(f"[done] mcp_call {qual} ({lat} ms)", ANSI_GREEN, enabled=color)

    found = one_line(result.get("summary") or "") if tname in (*SEARCHES, "undo_last_answer") else ""
    return _style(f"[done] {tname}{f': {found}' if found else ''}", ANSI_GREEN, enabled=color)


def format_ascii_session_tree(tree_text: str, *, color: bool = True) -> str:
    """Colorize `SessionTree.render_tree()` ASCII branch output for interactive TUI display."""
    if not color:
        return tree_text
    styled_lines: list[str] = []
    for ln in str(tree_text or "").splitlines():
        if ln.startswith("*"):
            styled_lines.append(_style(ln, ANSI_BOLD, ANSI_GREEN, enabled=True))
        elif "@" in ln:
            styled_lines.append(_style(ln, ANSI_CYAN, enabled=True))
        else:
            styled_lines.append(ln)
    return "\n".join(styled_lines)


@dataclass
class TurnRenderState:
    """Per-turn streaming state for collapsible `<think>` separation & telemetry."""

    thinking_chars: int = 0
    thinking_tokens_est: int = 0
    thinking_chunks: list[str] = None  # type: ignore[assignment]
    answer_chunks: list[str] = None  # type: ignore[assignment]
    saw_think: bool = False
    think_banner_closed: bool = False
    last_preview_ts: float = 0.0
    waits: bool = False  # the line for a file that is being read stands there

    def __post_init__(self) -> None:
        if self.thinking_chunks is None:
            self.thinking_chunks = []
        if self.answer_chunks is None:
            self.answer_chunks = []


def _esc_stops(events: Iterable[Mapping[str, Any]], stdin: Any) -> Generator[Mapping[str, Any], None, None]:
    """Passes the events on. Meanwhile Esc does what Ctrl-C does.

    Nobody reads the keyboard while an answer is written, so the terminal itself raises the signal: Esc takes the place of its
    quit key (Ctrl-\\). What is typed besides stays for the next prompt.
    """
    before = None
    with contextlib.suppress(Exception):  # no terminal, Windows, or not the main thread
        import termios

        fd = stdin.fileno()
        saved, quits = termios.tcgetattr(fd), signal.getsignal(signal.SIGQUIT)
        signal.signal(signal.SIGQUIT, signal.default_int_handler)
        before = saved
    if before is None:
        yield from events
        return
    now = termios.tcgetattr(fd)
    now[6][termios.VQUIT] = b"\x1b"
    try:
        termios.tcsetattr(fd, termios.TCSANOW, now)
        yield from events
    finally:
        termios.tcsetattr(fd, termios.TCSANOW, before)
        signal.signal(signal.SIGQUIT, quits if quits is not None else signal.SIG_DFL)


class KVDeckTUI:
    """Lightweight keyboard-first interactive terminal UI for `kvdeck chat`.

    Uses `rich` + `prompt_toolkit` lazily if installed and enabled, falling back cleanly
    to pure-stdlib ANSI streaming when absent (or when `force_stdlib=True`).
    """

    SLASH_COMMANDS: tuple[str, ...] = (
        "/help",
        "/soul",
        "/core",
        "/wrap",
        "/check",
        "/canary",
        "/mcp",
        "/tree",
        "/think",
        "/reload",
        "/quit",
    )

    def __init__(
        self,
        runtime: Any,
        *,
        stdin: Optional[TextIO] = None,
        stdout: Optional[TextIO] = None,
        agent_loop: bool = True,
        max_tokens: int = 262_144,
        ansi: Optional[bool] = None,
        show_think: bool = False,
        force_stdlib: bool = False,
        watchdog: Optional[Any] = None,
        tree_filter_mode: str = "default",
        bookmarks: Optional[SessionBookmarkStore] = None,
        task_board: Optional[PicoTaskBoard] = None,
    ) -> None:
        self.runtime = runtime
        self.stdin: TextIO = stdin if stdin is not None else sys.stdin
        self.stdout: TextIO = stdout if stdout is not None else sys.stdout
        self.agent_loop: bool = bool(agent_loop)
        self.max_tokens: int = int(max_tokens)
        self.show_think: bool = bool(show_think)
        self.watchdog = watchdog
        self.tree_filter_mode: str = (
            tree_filter_mode if tree_filter_mode in FILTER_MODES else FILTER_MODES[0]
        )
        self.bookmarks: SessionBookmarkStore = (
            bookmarks if bookmarks is not None else SessionBookmarkStore()
        )
        self.task_board: PicoTaskBoard = (
            task_board if task_board is not None else PicoTaskBoard()
        )

        # Respect NO_COLOR and non-TTY streams unless explicitly overridden
        if ansi is None:
            no_color = bool(os.environ.get("NO_COLOR"))
            is_tty = bool(getattr(self.stdout, "isatty", lambda: False)())
            self.ansi: bool = (not no_color) and is_tty
        else:
            self.ansi = bool(ansi)

        self._rich_console: Any = None
        self._pt_session: Any = None
        self.backend_mode: str = "stdlib_ansi" if self.ansi else "stdlib_plain"

        if not force_stdlib:
            self._try_init_optional_backends()

        self.last_thinking_text: str = ""
        self.last_answer_text: str = ""
        self._pending_steer_prompt: Optional[str] = None
        self._loader: Optional[tuple[Any, Any]] = None  # unloads and loads local models (`_loads_a_model`)
        self._typed_ahead: list[str] = []  # lines for the next question that were typed when KVDeck had asked something
        if getattr(runtime, "agent_loop", None) is not None:
            runtime.agent_loop.person_answers = True
        self._queued_steer_texts: list[str] = []
        self._queued_follow_up_texts: list[str] = []
        self.input_buffer: str = ""
        self._turn_active: bool = False
        self._last_tool_args: dict[str, Mapping[str, Any]] = {}
        self._remember: Optional[Callable[[str], None]] = None  # keeps a question for the arrow keys
        self._editing = self._pt_session is None and self._with_editing()
        self.block_cache: RenderedBlockCache = RenderedBlockCache()
        self.inline_only: bool = True  # Strictly inline — NEVER alt-screen!

    def _try_init_optional_backends(self) -> None:
        """Lazily attach `rich` / `prompt_toolkit` ONLY if installed & stdout/stdin are real TTYs."""
        avail = detect_optional_tui_backends()
        out_is_tty = bool(getattr(self.stdout, "isatty", lambda: False)())
        in_is_tty = bool(getattr(self.stdin, "isatty", lambda: False)())
        if avail["rich"] and self.ansi and out_is_tty:
            try:
                from rich.console import Console  # type: ignore[import-not-found]

                self._rich_console = Console(file=self.stdout, highlight=False, soft_wrap=True)
                self.backend_mode = "rich"
            except Exception:
                self._rich_console = None
        if avail["prompt_toolkit"] and in_is_tty and self.stdin is sys.stdin:
            try:
                from prompt_toolkit import PromptSession  # type: ignore[import-not-found]
                from prompt_toolkit.completion import WordCompleter  # type: ignore[import-not-found]
                from prompt_toolkit.key_binding import KeyBindings  # type: ignore[import-not-found]

                kb = KeyBindings()

                @kb.add("c-o")
                def _on_ctrl_o(_event: Any) -> None:
                    res = self.cycle_tree_filter()
                    if res.get("output"):
                        self._write(f"\n{res['output']}\n")

                self._pt_session = PromptSession(
                    completer=WordCompleter(self._commands_known(), ignore_case=True),
                    key_bindings=kb,
                )
            except Exception:
                self._pt_session = None

    def _commands_known(self) -> list[str]:
        own = getattr(self.runtime, "help_lines", None)
        return sorted({"/help", *(name.split()[0] for name, _ in own())}) if own else list(self.SLASH_COMMANDS)

    def _write(self, text: str) -> None:
        self.stdout.write(text)
        self.stdout.flush()

    def _write_sync_frame(self, text: str) -> None:
        """Emit an inline viewport repaint wrapped in DEC Mode 2026 when ANSI is enabled."""
        with synchronized_frame(self.stdout, enabled=self.ansi):
            self.stdout.write(text)
            self.stdout.flush()

    def render_finished_block(self, kind: str, raw_text: str) -> tuple[str, ...]:
        """Render and cache inline ANSI lines for a finished `message` or `think` block."""
        def _do_render(txt: str) -> list[str]:
            if kind == "think":
                toks = _est_tokens_fast(txt)
                if not self.show_think:
                    return [
                        _style(
                            f"[thought ~{toks} tok — /think to expand]",
                            ANSI_DIM,
                            ANSI_GRAY,
                            enabled=self.ansi,
                        )
                    ]
                out = [_style("[think]", ANSI_DIM, ANSI_CYAN, enabled=self.ansi)]
                out.extend(
                    _style(ln, ANSI_DIM, ANSI_GRAY, enabled=self.ansi)
                    for ln in str(txt).splitlines()
                )
                out.append(_style("[/think]", ANSI_DIM, ANSI_CYAN, enabled=self.ansi))
                return out
            return str(txt).splitlines() or [""]

        return self.block_cache.render(
            kind=kind,
            raw_text=raw_text,
            ansi=self.ansi,
            show_think=self.show_think,
            renderer=_do_render,
        )

    # ------------------------------------------------------------------
    # Dual-Queue Steering (Enter = Mid-Turn Steer, Alt+Enter = Follow-Up, Esc = Abort & Restore)
    # ------------------------------------------------------------------

    def queue_steer(self, message: str) -> dict[str, Any]:
        """`Enter` during active generation: enqueue mid-turn steering (applied after active tool round)."""
        msg = as_typed(message)
        if not msg:
            return {"ok": False, "queue": "steer", "error": "Steer message must be non-empty"}
        res = self.runtime.steer(msg)
        if res.get("ok"):
            self._queued_steer_texts.append(msg)
        return {"queue": "steer", **res}

    def queue_follow_up(self, message: str) -> dict[str, Any]:
        """`Alt+Enter`: enqueue a post-turn follow-up message (executed after active turn completes)."""
        msg = as_typed(message)
        if not msg:
            return {"ok": False, "queue": "follow_up", "error": "Follow-up message must be non-empty"}
        res = self.runtime.follow_up(msg)
        if res.get("ok"):
            self._queued_follow_up_texts.append(msg)
        return {"queue": "follow_up", **res}

    def handle_escape_abort(self) -> dict[str, Any]:
        """`Escape`: cooperatively abort active turn and restore any queued steer/follow-up text to `input_buffer`."""
        abort_res = self.runtime.abort()
        restored: list[str] = []

        # Drain runtime queues so aborted drafts aren't silently fired on the next turn
        for q_attr in ("_steer_queue", "_follow_up_queue"):
            q_obj = getattr(self.runtime, q_attr, None)
            if q_obj is not None:
                while True:
                    try:
                        item = q_obj.get_nowait()
                        if str(item).strip():
                            restored.append(str(item).strip())
                    except Exception:
                        break

        for local_list in (self._queued_steer_texts, self._queued_follow_up_texts):
            for item in local_list:
                if item and item not in restored:
                    restored.append(item)
            local_list.clear()

        if self._pending_steer_prompt:
            if self._pending_steer_prompt not in restored:
                restored.append(self._pending_steer_prompt)
            self._pending_steer_prompt = None

        if restored:
            joined = "\n".join(restored)
            self.input_buffer = f"{self.input_buffer}\n{joined}".strip() if self.input_buffer else joined

        return {
            "ok": True,
            "aborted": bool(abort_res.get("aborted", True)),
            "restored_count": len(restored),
            "input_buffer": self.input_buffer,
        }

    def cycle_tree_filter(self) -> dict[str, Any]:
        """`Ctrl+O`: cycle `/tree` filter mode (`default|no_tools|user_only|labeled_only|all`) and render."""
        self.tree_filter_mode = cycle_filter_mode(self.tree_filter_mode)
        raw_tree = render_filtered_tree(
            self.runtime.session_tree,
            mode=self.tree_filter_mode,
            bookmarks=self.bookmarks,
        )
        rendered = format_ascii_session_tree(raw_tree, color=self.ansi)
        return {
            "ok": True,
            "action": "ctrl_o",
            "filter_mode": self.tree_filter_mode,
            "output": rendered,
        }

    def label_session_node(
        self,
        label: str,
        *,
        node_id: Optional[str] = None,
        persist_to_tree: bool = True,
    ) -> dict[str, Any]:
        """`Shift+L`: attach a bookmark label to the active (or specified) `SessionTree` node."""
        tree = self.runtime.session_tree
        target_id = str(node_id or getattr(tree, "head_id", "") or "").strip()
        if not target_id:
            return {"ok": False, "action": "shift_l", "error": "No active session node to label"}
        try:
            saved = self.bookmarks.set_label(
                target_id,
                str(label or ""),
                tree=tree if persist_to_tree else None,
            )
        except ValueError as exc:
            return {"ok": False, "action": "shift_l", "error": str(exc)}
        return {
            "ok": True,
            "action": "shift_l",
            "node_id": target_id,
            "label": saved,
            "output": _style(f"[label] {target_id[:8]} -> [{saved}]", ANSI_CYAN, enabled=self.ansi),
        }

    def handle_key_action(self, action: str, text: str = "") -> dict[str, Any]:
        """Dispatch keyboard actions: `enter` (steer), `alt_enter` (follow-up), `escape` (abort+restore), `ctrl_o` (tree filter), `shift_l` (bookmark label)."""
        act = str(action or "").strip().lower()
        if act in ("enter", "steer"):
            return self.queue_steer(text)
        if act in ("alt_enter", "alt+enter", "meta_enter", "follow_up", "followup"):
            return self.queue_follow_up(text)
        if act in ("escape", "esc", "abort"):
            return self.handle_escape_abort()
        if act in ("ctrl_o", "ctrl+o", "c-o", "cycle_tree_filter", "tree_filter"):
            return self.cycle_tree_filter()
        if act in ("shift_l", "shift+l", "s-l", "bookmark", "set_label"):
            return self.label_session_node(text)
        return {"ok": False, "error": f"Unknown key action: {action!r}"}

    def _alerts(self) -> list[str]:
        if self.watchdog is not None:
            with contextlib.suppress(Exception):
                return [str(a.message) for a in self.watchdog.evaluate().alerts]
        return []

    def render_status_strip(self) -> str:
        """Return the formatted live top status strip string (including `PicoTaskBoard` status)."""
        st = self.runtime.status_summary()
        return format_status_strip(
            st,
            alerts=self._alerts(),
            ansi=self.ansi,
            task_status=self.task_board.render_status_line(),
        )

    def _width(self) -> int:
        """For sentences of ours: no wider than people like to read, and broken between words."""
        return min(max(shutil.get_terminal_size((100, 24)).columns - 1, 40), 110)

    def render_help(self) -> str:
        if own := getattr(self.runtime, "help_lines", None):
            lines = [line for name, what in own() for line in textwrap.wrap(what, self._width(), initial_indent=f"  {name:<25} ", subsequent_indent=" " * 28)]
            return "\n".join([_style("Commands", ANSI_BOLD, ANSI_CYAN, enabled=self.ansi), *lines,
                              _style("Ctrl-C stops an answer, and you can say how it should go on.", ANSI_DIM, enabled=self.ansi)])
        from kvlink.studio.adapters import HOW_NAMES_ARE_READ, OTHER_SERVICES  # here, to keep the import of this module light

        lines = [
            _style("Commands", ANSI_BOLD, ANSI_CYAN, enabled=self.ansi),
            _style("Files", ANSI_BOLD, enabled=self.ansi),
            "  /mount FILE               load a file",
            "  /yoink FILE               put a loaded file away; /reload-brick FILE brings it back",
            "  /back [all|list]          bring back the files that left a full card last, or all of them, or show them",
            "  /forget FILE              take a loaded file out for good, with all that was stored behind it",
            "  /notes [FILE]             show the notes of this conversation, or all that were written while FILE was in front of the model",
            "  /bus                      show what is loaded",
            _style("Conversation", ANSI_BOLD, enabled=self.ansi),
            "  /new                      begin a new conversation; loaded files stay",
            "  /talks [move]             show the talks of this folder, or move old ones out of the project",
            "  /tree [ID]                show the conversation as a tree and go to a place in it; /tree fork ID begins a branch there",
            "  /wrap [SUMMARY]           write a summary into the notes and keep a copy of where you are",
            "  /think                    show or hide what the model thinks",
            _style("Model and tools", ANSI_BOLD, enabled=self.ansi),
            "  /model [NUMBER or [SERVICE/]NAME] [--base-url ADDRESS]",
            "  /model unload NUMBER or NAME   (a local model that KVDeck has loaded)",
            "                            show or change the model, and say where questions go",
            "  /check [PATH]             have a file, or all that are loaded, read by a second model (--sidecar URL)",
            "  /canary                   a test of three seconds whether the model answers and calls tools as it should",
            "  /mcp [list|experts|discover WORDS|reload|savings]",
            "                            tools of MCP servers",
            "  /soul [NAME]              show or change the rules for how the model works",
            "  /core [status|save|load FILE]",
            "                            keep or load the rules and notes as one file",
            "  /settings [NAME on|off]   show or change a setting",
            "  /reload                   read extensions, rules, skills and MCP servers again",
            "  /quit                     end",
            f"{HOW_NAMES_ARE_READ}. {OTHER_SERVICES}",
            _style("Ctrl-C stops an answer, and you can say how it should go on.", ANSI_DIM, enabled=self.ansi),
        ]
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Slash Command Dispatch
    # ------------------------------------------------------------------

    def dispatch_slash_command(self, line: str) -> dict[str, Any]:
        """Handle TUI-specific and runtime slash commands cleanly."""
        raw = str(line or "").strip()
        if not raw.startswith("/"):
            return {"ok": False, "error": "Not a slash command"}

        parts = raw[1:].split(None, 1)
        cmd = parts[0].lower() if parts else ""
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in ("quit", "exit"):
            return {"ok": True, "action": "quit", "output": "Goodbye."}

        if cmd == "help":
            return {"ok": True, "command": "help", "output": self.render_help()}

        if cmd == "think":
            if arg.lower() in ("on", "expand", "show", "true", "1"):
                self.show_think = True
            elif arg.lower() in ("off", "collapse", "hide", "false", "0"):
                self.show_think = False
            else:
                self.show_think = not self.show_think
            said = "What the model thinks is shown from now on, beginning with the last answer:" if self.show_think and self.last_thinking_text else (
                "What the model thinks is shown from now on." if self.show_think else "What the model thinks is no longer shown, only how much it was.")
            out_lines = [_style(said, ANSI_BOLD, ANSI_CYAN, enabled=self.ansi)]
            if self.show_think and self.last_thinking_text:
                cached_lines = self.render_finished_block("think", self.last_thinking_text)
                out_lines.extend(cached_lines)
            return {
                "ok": True,
                "command": "think",
                "show_think": self.show_think,
                "output": "\n".join(out_lines),
            }

        if getattr(self.runtime, "own_commands", False):
            return self.runtime.handle_slash_command(raw)

        if cmd == "reload":
            res = self.runtime.handle_slash_command("/reload")
            mcp_res = self.runtime.mcp_experts.reload(connect_live=False)
            sav = mcp_res["token_savings"]
            base_out = str(res.get("output") or "Reloaded")
            combined = (
                f"{base_out}; mcp_servers={mcp_res['server_count']} "
                f"mcp_tools={mcp_res['tool_count']} (saved {sav['saved_tokens']}t)"
            )
            return {**res, "mcp": mcp_res, "output": combined}

        if cmd == "tree":
            if not arg:
                raw_tree = render_filtered_tree(
                    self.runtime.session_tree,
                    mode=self.tree_filter_mode,
                    bookmarks=self.bookmarks,
                )
                return {
                    "ok": True,
                    "command": "tree",
                    "filter_mode": self.tree_filter_mode,
                    "output": format_ascii_session_tree(raw_tree, color=self.ansi),
                }
            sub_parts = arg.split(None, 1)
            sub_cmd = sub_parts[0].lower()
            sub_rest = sub_parts[1].strip() if len(sub_parts) > 1 else ""
            if sub_cmd == "filter":
                if sub_rest and sub_rest in FILTER_MODES:
                    self.tree_filter_mode = sub_rest
                else:
                    self.tree_filter_mode = cycle_filter_mode(self.tree_filter_mode)
                raw_tree = render_filtered_tree(
                    self.runtime.session_tree,
                    mode=self.tree_filter_mode,
                    bookmarks=self.bookmarks,
                )
                return {
                    "ok": True,
                    "command": "tree",
                    "filter_mode": self.tree_filter_mode,
                    "output": format_ascii_session_tree(raw_tree, color=self.ansi),
                }
            if sub_cmd == "label":
                return self.label_session_node(sub_rest)
            res = self.runtime.handle_slash_command(raw)
            if res.get("ok") and res.get("output"):
                res["output"] = format_ascii_session_tree(str(res["output"]), color=self.ansi)
            return res

        return self.runtime.handle_slash_command(raw)

    # ------------------------------------------------------------------
    # Streaming Event Renderer (Collapsible <think> + ANSI Diffs)
    # ------------------------------------------------------------------

    def render_stream_events(
        self,
        events: Sequence[Mapping[str, Any]] | Any,
        *,
        on_interrupt: Optional[Callable[[], Optional[str]]] = None,
    ) -> dict[str, Any]:
        """Consume a runtime/agent-loop event iterator with collapsible `<think>` & ANSI diffs.

        Handles `KeyboardInterrupt` cleanly mid-turn: calls `runtime.abort()`, preserves
        `SessionTree` & `.kvcore/`, and optionally collects a non-destructive steering correction.
        """
        splitter = ThinkStreamSplitter()
        state = TurnRenderState()
        shown = _esc_stops(events, self.stdin)
        interrupted = False
        steered_text: Optional[str] = None
        self._turn_active = True

        def _one_line(text: str, code: str = "") -> str:
            """Over what stands on this line, and never longer than it: a longer one would leave a line behind each time."""
            if not bool(getattr(self.stdout, "isatty", lambda: False)()):
                return text + "\n"
            room = max(shutil.get_terminal_size((100, 24)).columns - 1, 10)
            while sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text) > room:
                text = text[: -max(1, (len(text) - room) // 2)]
            return "\r" + _style(text, ANSI_DIM, ANSI_GRAY, enabled=self.ansi) + ("\x1b[K" if self.ansi else " " * max(0, room - len(text)) + "\r")

        def _begin_round() -> None:
            _close_think_banner_if_needed()
            state.saw_think = state.think_banner_closed = False
            state.thinking_chars = state.thinking_tokens_est = 0
            if state.thinking_chunks:
                state.thinking_chunks.append("\n\n")

        def _emit_think_chunk(chunk: str) -> None:
            if not chunk:
                return
            if not state.saw_think:
                state.saw_think = True
                if self.show_think:
                    self._write(_style("\n[think]\n", ANSI_DIM, ANSI_CYAN, enabled=self.ansi))
            state.thinking_chunks.append(chunk)
            state.thinking_chars += len(chunk)
            state.thinking_tokens_est = max(1, (state.thinking_chars + 3) // 4)

            if self.show_think:
                self._write(_style(chunk, ANSI_DIM, ANSI_GRAY, enabled=self.ansi))
            else:
                now = time.monotonic()
                if state.thinking_chars == len(chunk) or (now - state.last_preview_ts) >= 0.15:
                    state.last_preview_ts = now
                    snippet = " ".join("".join(state.thinking_chunks)[-64:].split())
                    if len(snippet) > 56:
                        snippet = "..." + snippet[-53:]
                    if bool(getattr(self.stdout, "isatty", lambda: False)()):  # a line that is written over has no place in a file
                        self._write(_one_line(f"thinking, about {state.thinking_tokens_est:,} tokens: {snippet}"))

        def _close_think_banner_if_needed() -> None:
            if state.saw_think and not state.think_banner_closed:
                state.think_banner_closed = True
                if self.show_think:
                    self._write(_style("\n[/think]\n", ANSI_DIM, ANSI_CYAN, enabled=self.ansi))
                else:
                    ended = "\n" if bool(getattr(self.stdout, "isatty", lambda: False)()) else ""
                    self._write(_one_line(f"(thought, about {state.thinking_tokens_est:,} tokens; /think shows it)") + ended)

        def _emit_answer_chunk(chunk: str) -> None:
            if not chunk:
                return
            _close_think_banner_if_needed()
            state.answer_chunks.append(chunk)
            self._write(chunk)

        def _finish() -> None:
            for seg_kind, seg_txt in splitter.flush():
                if seg_kind == "think":
                    _emit_think_chunk(seg_txt)
                else:
                    _emit_answer_chunk(seg_txt)
            _close_think_banner_if_needed()
            if state.answer_chunks:
                self._write("\n")
            self.last_thinking_text = "".join(state.thinking_chunks)
            self.last_answer_text = "".join(state.answer_chunks)

        try:
            for ev in shown:
                et = str(ev.get("type") or "")
                if state.waits:  # what stands there has come true
                    state.waits = False
                    self._write(_one_line("") + "\r")
                if et == "round_start":
                    _begin_round()
                elif et in ("think", "thinking", "reasoning"):
                    _emit_think_chunk(str(ev.get("delta") or ev.get("text") or ""))
                elif et == "content":
                    delta = str(ev.get("delta") or "")
                    for seg_kind, seg_txt in splitter.feed(delta):
                        if seg_kind == "think":
                            _emit_think_chunk(seg_txt)
                        else:
                            _emit_answer_chunk(seg_txt)
                elif et == "reads":
                    if bool(getattr(self.stdout, "isatty", lambda: False)()):  # a line that is written over has no place in a file
                        state.waits = True
                        self._write(_one_line(f"the model reads {shown_name(ev.get('file'))} ..."))
                elif et == "tool_call":
                    _close_think_banner_if_needed()
                    tname = str(ev.get("tool") or "")
                    targs = ev.get("arguments") if isinstance(ev.get("arguments"), Mapping) else {}
                    self._last_tool_args[tname] = targs
                    preview = ""
                    if tname == "bash":
                        preview = f": {one_command(targs.get('command'))}"
                    elif tname == "mcp_discover":
                        preview = f": query={targs.get('query')!r}"
                    elif tname == "mcp_call":
                        preview = f": {targs.get('server', '')}.{targs.get('tool', '')}"
                    elif targs.get("path"):
                        preview = f": {shown_name(targs['path'])}"
                    if tname in ("grep_code", "mem_search", "list_files") or not preview:
                        preview = f": {said}" if (said := asked_for(tname, targs)) else ""
                    self._write(_style(f"\n[tool] {tname}{preview}\n", ANSI_BOLD, ANSI_BLUE, enabled=self.ansi))
                elif et == "tool_output":
                    delta = str(ev.get("delta") or "")
                    if delta:
                        self._write(_style(delta, ANSI_DIM, enabled=self.ansi))
                elif et == "question":
                    _close_think_banner_if_needed()
                    try:
                        said = self._ask_person(ev)
                    except KeyboardInterrupt:
                        if "stop" not in ev:
                            raise
                        ev["stop"]()  # the events go on until it has ended, with what was done
                        continue
                    ev["answer"](said)
                elif et == "tool_result":
                    tname = str(ev.get("tool") or "")
                    res = ev.get("result") if isinstance(ev.get("result"), Mapping) else {}
                    summary = format_ansi_diff_preview(
                        tname,
                        self._last_tool_args.get(tname, {}),
                        res,
                        color=self.ansi,
                    )
                    self._write_sync_frame(f"\n{summary}\n")
                elif et == "steer_applied":
                    self._write(
                        _style(f"\n[steer] {ev.get('message', '')}\n", ANSI_BOLD, ANSI_YELLOW, enabled=self.ansi)
                    )
                elif et in ("card_full", "repeated", "last_step", "left_running", "what_happened") or et == "w0_commit" and ev.get("text"):
                    self._write(_style(f"\n{ev.get('short') or ev.get('text', '')}\n", ANSI_DIM, enabled=self.ansi))
                elif et == "follow_up_started":
                    self._write(
                        _style(f"\n[follow-up] {ev.get('message', '')}\n", ANSI_CYAN, enabled=self.ansi)
                    )
                elif et == "watch_veto":
                    self._write(
                        _style(
                            f"\n[WATCH VETO] {ev.get('tool')}: {ev.get('reasons')}\n",
                            ANSI_BOLD,
                            ANSI_RED,
                            enabled=self.ansi,
                        )
                    )
                elif et == "context_wrap_triggered":
                    sha = str((ev.get("wrap") or {}).get("core_sha256") or "")[:12]
                    self._write(_style(f"\n[75% WRAP] core_sha={sha}\n", ANSI_YELLOW, enabled=self.ansi))
                elif et == "aborted" and not hasattr(self.runtime, "after_a_stop"):  # said below
                    self._write(_style(f"\n[paused/aborted] round={ev.get('round')}\n", ANSI_YELLOW, enabled=self.ansi))

            _finish()
        except (OSError, RuntimeError):  # the caller says why; what came until then stays
            _finish()
            raise
        except KeyboardInterrupt:
            interrupted = True
            self.runtime.abort()
            shown.close()  # what was written goes into the conversation before the next question
            self._write(
                _style(
                    f"\n{getattr(self.runtime, 'after_a_stop', '[paused] Active turn interrupted cleanly (SessionTree & .kvcore preserved).')}\n",
                    ANSI_BOLD,
                    ANSI_YELLOW,
                    enabled=self.ansi,
                )
            )
            if line := self.runtime.tools.left_running():
                self._write(_style(f"{line}\n", ANSI_DIM, enabled=self.ansi))
            if self._typed_ahead[:1] in (["/quit"], ["/exit"]):
                steered_text = None  # they want to leave, so nobody asks how it should go on
            elif on_interrupt is not None:
                steered_text = on_interrupt()
            else:
                steered_text = self._prompt_steer_correction()
            if steered_text:
                self._pending_steer_prompt = steered_text
        finally:
            self._turn_active = False

        self.last_thinking_text = "".join(state.thinking_chunks)
        self.last_answer_text = "".join(state.answer_chunks)
        # Prime rendered ANSI block cache for finished message & <think> blocks
        if self.last_thinking_text:
            self.render_finished_block("think", self.last_thinking_text)
        if self.last_answer_text:
            self.render_finished_block("message", self.last_answer_text)
        return {
            "ok": not interrupted,
            "interrupted": interrupted,
            "steered_text": steered_text,
            "thinking_tokens_est": state.thinking_tokens_est,
            "thinking_text": self.last_thinking_text,
            "answer_text": self.last_answer_text,
        }

    def _ask_person(self, question: Mapping[str, Any]) -> str:
        """The person's answer to a question about a command: "yes", "all" (for the commands of this answer), "no", or "" if nobody is there."""
        self._keep_what_was_typed(("y", "yes", "n", "no", "a", "all", "s"))
        self._write(_style(f"\n{question['text']}\n", ANSI_BOLD, ANSI_YELLOW, enabled=self.ansi))
        of_all, whole = question.get("about") == "command", question.get("whole")
        known = {"y": "yes", "yes": "yes", "n": "no", "no": "no", **({"a": "all", "all": "all"} if of_all else {})}
        asks = "y (yes), n (no), a (all commands of this answer)> " if of_all else "y (yes), n (no), s (show all of it)> " if whole else "y (yes) or n (no)> "
        while (line := self._read_line(asks)) is not None:
            if whole and line.strip().lower() == "s":
                self._write(f"{whole}\n")
                continue
            pressed = [known.get(part.strip().lower()) for part in line.split("\n") if part.strip()]
            if pressed and all(pressed):  # a second one so soon after the first is a slip
                return str(pressed[0])
            if line.strip().lower() in ("/quit", "/exit"):  # typed at the question: no, nothing more of this answer, and then the end
                self._typed_ahead.insert(0, line.strip().lower())
                raise KeyboardInterrupt
            if line.strip():  # typed while the answer was written, before the question was there
                self._typed_ahead.append(line)
                self._write("That is kept for your next question. Please answer y or n.\n")
        return ""

    def _loads_a_model(self, line: str) -> Optional[str]:
        """`/model NAME` for a local model that is off, and `/model unload NAME`: the question, and what came of it. Only here, where a person types.
        None: an ordinary change, or nobody who could say yes; then `handle_slash_command` answers."""
        words = line.split()
        unload = len(words) == 3 and words[1].lower() == "unload"
        if words[0].lower() != "/model" or len(words) != 2 + unload:
            return None
        from . import load_in_chat  # here, to keep the import of this module light

        if not load_in_chat.person_types(self.stdin, self.stdout) or (row := self.runtime.to_be_loaded(words[-1], unload)) is None:
            return None
        if self._loader is None and (own := getattr(self.runtime, "own_loader", None)):
            self._loader = own()
        if self._loader is None:
            host = load_in_chat.OfChat(self.runtime)
            self._loader = load_in_chat.Loader(self.runtime.servers, host), host
        said = load_in_chat.ask_and_load(*self._loader, row["id"], unload=unload, ask=self._yes_to_loading, write=self._write)
        return f"{said}{self.runtime._files_in_words() if said.endswith(('seconds.', 'second.', 'answers again.')) else ''}"

    def _keep_what_was_typed(self, but: Iterable[str] = ()) -> None:
        """It came before the question was there, so it is no answer to it. `but`: what is left out, for it was meant as an answer."""
        while self._more_waits(0.0):
            try:
                line = input()
                if line.strip().lower() in but:
                    self._write("What you typed before the question was there does not count.\n")
                elif line.strip():
                    self._typed_ahead.append(line)
            except EOFError:
                break

    def _yes_to_loading(self, beside: str) -> str:
        self._keep_what_was_typed()
        known = {"y": "yes", "yes": "yes", "n": "no", "no": "no", **({"b": "beside"} if beside else {})}
        try:
            while (line := self._read_line(f"y (yes), b ({beside}), n (no)> " if beside else "y (yes) or n (no)> ")) is not None:
                if said := known.get(line.strip().lower()):
                    return said
        except KeyboardInterrupt:
            self._write("\n")
        return ""

    def _prompt_steer_correction(self) -> Optional[str]:
        """Prompt user for a non-destructive steering correction after mid-turn `Ctrl-C`."""
        try:
            line = self._read_line("How should it go on? (Enter alone: not now)> ")
        except (EOFError, KeyboardInterrupt):
            return None
        if line is None:
            return None
        clean = line.strip()
        if clean.startswith("/") and clean.split()[0].lower() in ("/quit", "/exit", *self._commands_known()):
            self._typed_ahead.insert(0, clean)  # a command for the window, not a word for the model
            return None
        return clean or None

    def _read_line(self, prompt_str: str) -> Optional[str]:
        """What the person types until Enter. Text that is pasted comes as a whole, with its line breaks."""
        if self._pt_session is not None:
            try:
                return str(self._pt_session.prompt(prompt_str))
            except EOFError:
                return None
        if self.stdin is sys.stdin:
            lines: list[str] = []
            typed_before = self._more_waits(0.0)  # while an answer was written: each line is a question of its own
            try:
                lines.append(input(self._for_input(prompt_str)))
                while not typed_before and (self._more_waits(0.05) or self._begun_line_waits()):  # nobody types the next line so soon: the rest of a pasted text
                    lines.append(input())
            except EOFError:
                if not lines:
                    return None
            return "\n".join(lines)
        self._write(prompt_str)
        raw = self.stdin.readline()
        if not raw:
            return None
        return raw.rstrip("\r\n")

    def _more_waits(self, seconds: float) -> bool:
        """Whether more has come from the keyboard already. Only GNU readline, in a terminal that takes part, gives a pasted text as a whole;
        the editing library of macOS, and of Python as `uv` installs it, gives it line by line."""
        with contextlib.suppress(Exception):  # no terminal, or Windows, where only sockets can be asked
            return self.stdin.isatty() and bool(select.select([self.stdin], [], [], seconds)[0])
        return False

    def _begun_line_waits(self) -> bool:
        """Whether a line without its end has come: the last one of a pasted text, mostly. A terminal hands such a line on only to whoever reads letter by
        letter, so without this look the text would be sent without it, and the line would be a question of its own."""
        with contextlib.suppress(Exception):  # no terminal, or Windows
            import termios

            fd = self.stdin.fileno()
            saved = termios.tcgetattr(fd)
            now = [*saved[:3], saved[3] & ~termios.ICANON, *saved[4:6], [*saved[6]]]
            now[6][termios.VMIN], now[6][termios.VTIME] = 1, 0
            try:
                termios.tcsetattr(fd, termios.TCSANOW, now)
                return bool(select.select([self.stdin], [], [], 0)[0])
            finally:
                termios.tcsetattr(fd, termios.TCSANOW, saved)
        return False

    def _for_input(self, prompt: str) -> str:
        """With `readline`, `input` has the arrow keys, the earlier questions, and pasted text as one. It must be told which characters of the prompt take no room."""
        if not self._editing:
            return prompt
        return _ANSI_STRIP_RE.sub(lambda m: f"\001{m.group()}\002", prompt)

    def _with_editing(self) -> bool:
        if not (self.stdin is sys.stdin and self.stdin.isatty() and self.stdout is sys.stdout and self.stdout.isatty()):
            return False
        try:
            import readline
        except ImportError:  # Windows
            return False
        readline.set_auto_history(False)  # an answer to "y or n" is no question
        if "libedit" not in (readline.__doc__ or ""):
            readline.parse_and_bind("set enable-bracketed-paste on")
        self._remember = readline.add_history
        return True

    def run_turn(
        self,
        prompt_text: str,
        *,
        on_interrupt: Optional[Callable[[], Optional[str]]] = None,
    ) -> dict[str, Any]:
        """Run one interactive prompt turn (and execute any non-destructive steered retry cleanly)."""
        current_prompt = as_typed(prompt_text)
        last_res: dict[str, Any] = {"ok": True, "interrupted": False}
        while current_prompt:
            self.runtime.reset_abort()
            stream = (
                self.runtime.run_agent_loop(current_prompt, max_tokens=self.max_tokens)
                if self.agent_loop
                else self.runtime.run_turn(current_prompt, max_tokens=self.max_tokens)
            )
            try:
                last_res = self.render_stream_events(stream, on_interrupt=on_interrupt)
            except (OSError, RuntimeError) as exc:
                from .backend_discovery import backend_error_message  # here, to keep the import of this module light

                url = str(getattr(self.runtime.adapter, "base_url", "") or "")
                message = backend_error_message(url, exc)
                if message is None:
                    raise
                self._write("\n" + _style(message + "\n", ANSI_BOLD, ANSI_YELLOW, enabled=self.ansi))
                return {"ok": False, "interrupted": False, "error": message}
            if last_res.get("interrupted") and self._pending_steer_prompt:
                steer_msg = self._pending_steer_prompt
                self._pending_steer_prompt = None
                current_prompt = steer_msg
                continue
            break
        return last_res

    def run_repl(self) -> int:
        """Run the interactive keyboard-first TUI loop until `/quit` or EOF."""
        width = shutil.get_terminal_size((100, 24)).columns
        rule = _style("-" * min(max(width, 40), 110), ANSI_DIM, enabled=self.ansi)
        said = "".join(f"{line}\n" for line in (self.runtime.where_text_goes(), self.runtime.conversation.at_start()) if line)
        own = getattr(self.runtime, "first_lines", None)
        if own:
            said = "".join(f"{textwrap.fill(line, self._width(), subsequent_indent=' ' * (len(line) - len(line.lstrip())))}\n" for line in said.splitlines())
        hints = own() if own else ["Type a question. /mount FILE loads a file, /help shows every command, /quit ends. Ctrl-C stops an answer."]
        self._write_sync_frame(
            f"{self.render_status_strip()}\n{rule}\n{said}"
            + _style(
                "".join(f"{textwrap.fill(line, self._width())}\n" for line in hints),
                ANSI_DIM,
                enabled=self.ansi,
            )
        )

        while True:
            try:
                prompt_label = _style("kvdeck> ", ANSI_BOLD, ANSI_CYAN, enabled=self.ansi)
                raw_line = self._typed_ahead.pop(0) if self._typed_ahead else self._read_line(prompt_label)
            except KeyboardInterrupt:
                self._write("\n" + _style("(Use /quit or Ctrl-D to exit)\n", ANSI_DIM, enabled=self.ansi))
                continue
            if raw_line is None:
                self._write("\n")
                break
            line = raw_line.strip()
            if not line:
                continue
            if self._remember is not None:
                self._remember(raw_line)

            with self.runtime.repairs.working():
                prompt_to_run = as_typed(raw_line)
                if re.match(r"/(?!\S*/)", line):  # `/usr/lib/x.py: error` is a path in a question
                    try:
                        if (said := self._loads_a_model(line)) is not None:
                            self._write_sync_frame(f"{said}\n{self.render_status_strip()}\n")
                            continue
                        if line.split()[0] == "/forget" and line.split()[1:]:
                            self._write("Looking through the notes of all conversations ...\n")
                        res = self.dispatch_slash_command(line)
                    except KeyboardInterrupt:  # the command, and not the chat
                        self._write("\nStopped. What the command had done until then stays.\n")
                        continue
                    if res.get("action") == "quit":
                        self._write(f"{res.get('output', 'Goodbye.')}\n")
                        break
                    if res.get("ok") and res.get("expanded_prompt"):
                        prompt_to_run = str(res["expanded_prompt"])
                    else:
                        out_txt = res.get("output") or res.get("error") or str(res)
                        self._write_sync_frame(f"{out_txt}\n{self.render_status_strip()}\n")
                        continue

                self.run_turn(prompt_to_run)
                self._write_sync_frame(f"{self.render_status_strip()}\n")
        return 0

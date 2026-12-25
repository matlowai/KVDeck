"""Read-only view of the coding agents on this computer: Claude Code, Codex and agy.

Nothing here writes to a harness or sends anything to a session. Files are read from the end and
offsets are kept, so a 50 MB session costs little. There is no timer: a snapshot looks again only
when someone asks for one. When the evidence does not settle something, the state is "unknown".

All text that leaves this module went through clean(): secrets masked, control characters removed.
It is still text written by others. Show it as text, never run it and never put it in a page as HTML.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Iterable, Optional

from kvlink.switches import everywhere

FIRST_READ = 256 * 1024        # how much of a file's end is read the first time
MOST_READ = 16 * 1024 * 1024   # how far back to look when that end holds no message
KEEP_MESSAGES = 40
STALE_S = 30 * 60              # a helper silent for this long is no longer called "working"

# ---------------------------------------------------------------- text

_MASK = "[masked]"
# Repeats that could start anywhere have a bound, so a hostile text cannot make a search slow.
_SECRETS = [
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)", re.S), _MASK),
    (re.compile(r"\b(?:sk|pk|rk)[-_][A-Za-z0-9_-]{16,}"), _MASK),
    (re.compile(r"\b(?:gh[pousr]_|github_pat_|glpat-|hf_|npm_|pypi-|xox[abeoprs]-|xapp-)[A-Za-z0-9_-]{10,}"), _MASK),
    (re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"), _MASK),
    (re.compile(r"\b(?:AIza|ya29\.)[A-Za-z0-9_-]{20,}"), _MASK),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}(?:\.[A-Za-z0-9_-]*)?"), _MASK),
    (re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]{12,}"), r"\1 " + _MASK),
    (re.compile(r"(?i)\b([a-z][a-z0-9+.-]{0,20}://[^\s/:@]{0,200}:)[^\s/@]{1,300}@"), r"\1" + _MASK + "@"),
    (re.compile(r"(?i)(--?(?:password|passwd|token|secret|api-?key)\s+)(?!\[masked\])\S+"), r"\1" + _MASK),
    (re.compile(r"(?i)((?:token(?!s)|secret|passwd|password|passphrase|api[_-]?key|access[_-]?key|private[_-]?key)[\w-]{0,40}"
                r"[\"'\\]{0,4}\s{0,4}[:=]\s{0,4}[\"'\\]{0,4})(?!\[masked\]|bearer|basic)[^\s\"',;\\&]{6,}"), r"\1" + _MASK),
]
# Terminal escapes, control characters, and marks that make text read in a different order than it is stored.
_ANSI = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)?|.)?", re.S)
_CONTROL = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff\ud800-\udfff]")


def clean(text: Any, limit: int = 1200, *, end: bool = False) -> str:
    """Mask secrets, drop control characters, then cut. `end` keeps the end instead of the start."""
    s = text if isinstance(text, str) else "" if text is None else str(text)
    if len(s) > 60000:  # drop the word the cut went through: half a secret may not look like one
        s = s[-60000:].partition(" ")[2] if end else s[:60000].rpartition(" ")[0]
    s = _CONTROL.sub("", _ANSI.sub("", s))
    for pattern, new in _SECRETS if everywhere().on("hide_keys") else ():
        s = pattern.sub(new, s)
    s = s.strip()
    if len(s) <= limit:
        return s
    return "\u2026" + s[-(limit - 1):].lstrip() if end else s[:limit - 1].rstrip() + "\u2026"


def clean_tree(value: Any, limit: int = 4000) -> Any:
    if isinstance(value, dict):
        return {clean(k, 80): clean_tree(v, limit) for k, v in list(value.items())[:60]}
    if isinstance(value, (list, tuple)):
        return [clean_tree(v, limit) for v in list(value)[:200]]
    return clean(value, limit) if isinstance(value, str) else value


def one_line(text: Any, limit: int = 160) -> str:
    return re.sub(r"\s+", " ", clean(text, limit * 2)).strip()[:limit]


# What a harness writes in place of a picture or a long paste. Alone, it says nothing about the session.
_LABEL = re.compile(r"\[?\b(?:image|pasted text|pasted content|attachment|file|screenshot)s?\s*#?\d+(?:\s*\+\d+ lines)?\]?(?:\s*attachments?\b)?", re.I)


def real_words(text: Any, limit: int = 100) -> str:
    """One line without attachment labels and tags; empty when nothing else is left."""
    s = re.sub(r"</?pasted_content[^>]*>", " ", _LABEL.sub(" ", clean(text, 4000)))
    s = one_line(s, limit)
    return s if re.search(r"\w", s) else ""


def iso(when: Optional[float]) -> Optional[str]:
    if not when:
        return None
    return dt.datetime.fromtimestamp(when, dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def epoch(text: Any) -> float:
    """Seconds since 1970, or 0 when the text is no usable time. Copes with nine-digit fractions."""
    if not isinstance(text, str) or text.startswith("0001"):
        return 0.0
    s = re.sub(r"(\.\d{6})\d+", r"\1", text.strip().replace("Z", "+00:00"))
    try:
        d = dt.datetime.fromisoformat(s)
        return (d if d.tzinfo else d.replace(tzinfo=dt.timezone.utc)).timestamp()
    except (ValueError, OverflowError):
        return 0.0


# ---------------------------------------------------------------- is this a question for the operator?

_ASKS = re.compile(
    r"wait(?:ing)? (?:for|on) your\b|\b(?:i'?m|i\u2019m|i am|we're|we are) waiting (?:for|on) you\b|until you (?:answer|say|tell|approve|decide|confirm|pick|choose)"
    r"|(?:when|once|if) you (?:say|give) (?:me )?(?:the )?(?:go|word|yes|ok)|say the word|\byour call\b"
    r"|(?:need|want) your (?:go|ok|yes|answer|decision|approval|call|sign-?off)"
    r"|let me know (?:which|whether|if you(?:'d| would)? (?:want|like|prefer))"
    r"|(?:decisions?|questions?) (?:for|need(?:s|ing)?|from) you\b|tell me (?:which|whether|to (?:start|go))", re.I)
_POLITE = re.compile(r"(?:any|other|more|further) questions\b|anything else\b", re.I)
_NEEDS_APPROVAL = re.compile(r"\b(?:push|publish|delete|deploy|merge|release|spend|buy|pay)\b", re.I)


def asking_part(text: str) -> str:
    """The sentences near the end that ask the operator for something, or ''. A guess, so labelled 'found'."""
    s = re.sub(r"```.*?(?:```|\Z)", " ", text or "", flags=re.S)
    s = re.sub(r"(?m)^[ \t]*[>|].*$", " ", s)                      # quoted lines and tables
    s = re.sub(r"`[^`\n]*`|https?://\S+", "x", s)               # code and links
    s = re.sub(r"[\"\u201c][^\"\u201d\n]{0,300}\?[\"\u201d]", "x", s)  # a question somebody else asked
    out = []
    for sentence in re.split(r"(?<=[.!?])[\s*_)]+|\n+", s[-1500:]):
        if _POLITE.search(sentence):
            continue
        if sentence.rstrip(" *_)").endswith("?") or _ASKS.search(sentence):
            out.append(sentence.strip())
    return " ".join(out)


def _question(agent_id: str, asked: float, text: str, **more: Any) -> dict[str, Any]:
    # The id covers the words, so a changed question is a new question.
    qid = "found-" + hashlib.sha256(f"{agent_id}\0{asked}\0{text}".encode()).hexdigest()[:16]
    q = {"id": qid, "thread_id": None, "agent_id": agent_id, "asked_utc": iso(asked), "text": text, "options": [],
         "recommended": None, "why": "", "blocks": "", "kind": "direction", "evidence": [], "status": "open",
         "answer": None, "source": "found"}
    q.update(more)
    return q


def _tool_questions(agent_id: str, asked: float, tool_input: Any) -> list[dict[str, Any]]:
    """Claude's AskUserQuestion and Codex's request_user_input share one shape, give or take names."""
    out = []
    items = tool_input.get("questions") if isinstance(tool_input, dict) else None
    for item in (items if isinstance(items, list) else [])[:10]:
        if not isinstance(item, dict):
            continue
        text = clean(item.get("question") or item.get("title") or item.get("header"), 3000)
        options, best = [], None
        raw = item.get("options")
        for n, o in enumerate((raw if isinstance(raw, list) else [])[:12], 1):
            label = clean(o.get("label") if isinstance(o, dict) else o, 300)
            options.append({"id": str(n), "label": label, "effect": clean(o.get("description"), 800) if isinstance(o, dict) else ""})
            if best is None and "(recommended)" in label.lower():
                best = str(n)
        if text:
            out.append(_question(agent_id, asked, text, options=options, recommended=best,
                                 kind="approval" if _NEEDS_APPROVAL.search(text) else "direction"))
    return out


# ---------------------------------------------------------------- one session file, read from its end

class Tail:
    """Follows one JSONL file. Only whole lines are used, so a line still being written waits its turn."""

    prefix_skip: tuple[bytes, ...] = ()

    def __init__(self, path: str) -> None:
        self.path = path
        self.ino = self.offset = self.size = self.mtime = 0
        self.reset()

    def reset(self) -> None:
        self.title = self.first_prompt = self.model = self.folder = self.summary = ""
        self.tool = self.last_text = self.shown_text = self.doing = ""  # raw, then the same two cleaned
        self.last = self.human = self.summary_at = 0.0
        self.turn_open: Optional[bool] = None      # None: nothing read tells us
        self.closings: deque[tuple[float, str]] = deque(maxlen=5)   # how turns ended since the operator last spoke
        self.pending: dict[str, tuple[str, Any, float]] = {}        # tool calls without a result
        self.asked: list[tuple[Any, float]] = []                    # Codex questions that wait for a later message
        self.messages: deque[dict[str, Any]] = deque(maxlen=KEEP_MESSAGES)
        self.scripted = self.whole = False
        self.named = ""

    def update(self, st: os.stat_result) -> None:
        if (st.st_ino, st.st_size, st.st_mtime_ns) == (self.ino, self.size, self.mtime):
            return
        window = FIRST_READ
        if st.st_ino != self.ino or st.st_size < self.offset or st.st_size - self.offset > MOST_READ or not self.offset:
            while True:
                self.reset()
                start = max(0, st.st_size - window)
                self.whole = start == 0
                self.offset = self._read(start, st.st_size, skip_first=start > 0)
                if start == 0 or window >= MOST_READ or (self.messages and self.turn_open is not None and self.folder):
                    break
                window *= 4
        else:
            self.offset = self._read(self.offset, st.st_size)
        self.ino, self.size, self.mtime = st.st_ino, st.st_size, st.st_mtime_ns
        self.shown_text, self.doing = clean(self.last_text), one_line(self.tool)

    def _read(self, start: int, stop: int, skip_first: bool = False) -> int:
        with open(self.path, "rb") as fh:
            fh.seek(start)
            data = fh.read(stop - start)
        end = data.rfind(b"\n") + 1
        for n, line in enumerate(data[:end].split(b"\n")):
            if (skip_first and n == 0) or not line or line.startswith(self.prefix_skip or b"\0"):
                continue
            try:
                row = json.loads(line)
                if isinstance(row, dict):
                    self.row(row)
            except (ValueError, TypeError, AttributeError, KeyError, RecursionError):
                continue  # a broken or unfamiliar line costs that line only
        return start + end

    def row(self, r: dict[str, Any]) -> None:
        raise NotImplementedError

    def say(self, role: str, text: str, when: float) -> None:
        self.messages.append((role, text, when))  # cleaned when someone asks to see it

    def person(self, text: str, when: float) -> None:
        """The operator wrote something, so whatever was asked before is no longer open."""
        self.human = max(self.human, when)
        self.closings.clear()
        self.asked.clear()
        self.turn_open = True
        if not self.first_prompt:
            self.first_prompt = real_words(text)
        self.say("operator", text, when)

    def close_turn(self, text: str, when: float) -> None:
        self.turn_open = False
        if text:
            self.closings.append((when, clean(text, 6000, end=True)))


_NOT_TYPED = re.compile(r"\s*<(?:task-notification|system-reminder|local-command|command-|bash-|agent-message|teammate)", re.I)


def _typed(text: str) -> str:
    return re.sub(r"<system-reminder\b.*?(?:</system-reminder>|\Z)", "", text, flags=re.S).strip()


class ClaudeTail(Tail):
    # Request copies and bookkeeping: large, and not part of the conversation.
    prefix_skip = (b'{"type":"api-request', b'{"type":"data-flow', b'{"type":"file-history', b'{"type":"atis')
    helper = False

    def row(self, r: dict[str, Any]) -> None:
        kind = r.get("type")
        if kind == "ai-title":
            self.title = self.title if self.named else one_line(r.get("aiTitle"))
        elif kind == "custom-title":
            self.named = self.title = one_line(r.get("customTitle"))
        if r.get("isSidechain") and not self.helper:
            return
        when = epoch(r.get("timestamp"))
        if r.get("cwd"):
            self.folder = str(r["cwd"])
        if r.get("entrypoint"):
            self.scripted = str(r["entrypoint"]).startswith("sdk")
        if kind == "system":
            if r.get("subtype") == "turn_duration":
                self.turn_open = False
            elif r.get("subtype") == "away_summary":
                self.summary, self.summary_at = clean(str(r.get("content") or "").partition("(turn off recaps")[0], 600), when
        elif kind == "attachment":
            a = r.get("attachment") or {}
            if a.get("type") == "queued_command" and (a.get("origin") or {}).get("kind") == "human" and isinstance(a.get("prompt"), str):
                self.person(_typed(a["prompt"]), when)
        elif kind == "assistant":
            self.last = max(self.last, when)
            m = r.get("message") or {}
            if str(m.get("model") or "").startswith("<") or r.get("isApiErrorMessage"):
                self.turn_open, self.tool = False, "Stopped on an API error"
                return
            self.model = str(m.get("model") or self.model)
            text = ""
            for b in m.get("content") or []:
                if b.get("type") == "text" and b.get("text", "").strip():
                    text = b["text"]
                    self.last_text = text
                    self.say("agent", text, when)
                elif b.get("type") == "tool_use":
                    self.pending[str(b.get("id"))] = (str(b.get("name")), b.get("input"), when)
                    given = b.get("input") if isinstance(b.get("input"), dict) else {}
                    detail = given.get("command") or given.get("file_path")
                    self.tool = given.get("description") or f"{b.get('name')}{': ' + str(detail) if detail else ''}"
            if m.get("stop_reason") in ("end_turn", "stop_sequence", "max_tokens", "refusal"):
                self.close_turn(text, when)
            else:
                self.turn_open = True
        elif kind == "user":
            self.last = max(self.last, when)
            c = (r.get("message") or {}).get("content")
            text = c if isinstance(c, str) else ""
            for b in c if isinstance(c, list) else []:
                if b.get("type") == "tool_result":
                    self.pending.pop(str(b.get("tool_use_id")), None)
                elif b.get("type") == "text":
                    text += b.get("text", "") + "\n"
            if text.startswith("[Request interrupted"):
                self.turn_open = False
                self.pending.clear()
                self.closings.clear()
            elif text.strip():
                origin = (r.get("origin") or {}).get("kind")
                typed = "" if _NOT_TYPED.match(text) else _typed(text)
                if typed and not r.get("isMeta") and not r.get("isCompactSummary") and origin in (None, "human"):
                    self.person(typed, when)
                elif not re.match(r"\s*<(?:local-command|bash-|command-)", text) and not r.get("isCompactSummary"):
                    self.turn_open = True  # a notification or another agent woke it


class HelperTail(ClaudeTail):
    helper = True


class CodexTail(Tail):
    prefix_skip = ()

    def row(self, r: dict[str, Any]) -> None:
        p = r.get("payload") or {}
        kind, sub, when = r.get("type"), p.get("type"), epoch(r.get("timestamp"))
        if kind == "turn_context":
            self.model, self.folder = str(p.get("model") or self.model), str(p.get("cwd") or self.folder)
            return
        if kind not in ("event_msg", "response_item"):
            return
        if sub not in ("thread_settings_applied", "token_count"):
            self.last = max(self.last, when)
        if sub == "task_started":
            self.turn_open = True
        elif sub == "turn_aborted":
            self.turn_open = False
            self.closings.clear()
        elif sub == "task_complete":
            text = str(p.get("last_agent_message") or "")
            if text:
                self.last_text = text
            self.close_turn(text, when)
        elif sub == "user_message":
            self.person(str(p.get("message") or ""), when)
        elif sub == "item_completed":
            item = p.get("item") or {}
            if item.get("type") == "UserMessage":
                self.person("\n".join(str(c.get("text") or "") for c in item.get("content") or [] if isinstance(c, dict)), when)
        elif sub == "message" and p.get("role") == "assistant":
            text = "\n".join(str(c.get("text") or "") for c in p.get("content") or [] if isinstance(c, dict))
            if text.strip():
                self.last_text = text
                self.say("agent", text, when)
        elif sub in ("function_call", "custom_tool_call"):
            name = str(p.get("name"))
            self.tool = name
            if name.startswith("request_user_input"):
                self.asked.append((json.loads(p.get("arguments") or "{}"), when))


class AgyTail(Tail):
    def row(self, r: dict[str, Any]) -> None:
        kind, when = r.get("type"), epoch(r.get("created_at"))
        self.last = max(self.last, when)
        self.folder = self.folder or "?"  # these files do not name the folder; the summary database does
        if kind == "USER_INPUT":
            text = str(r.get("content") or "")
            found = re.search(r"<USER_REQUEST>(.*?)(?:</USER_REQUEST>|\Z)", text, re.S)
            self.person((found.group(1) if found else text).strip(), when)
        elif kind == "SYSTEM_MESSAGE":
            self.turn_open = True
        elif kind == "PLANNER_RESPONSE":
            self.model = str(r.get("model") or self.model)
            text, calls = str(r.get("content") or ""), r.get("tool_calls") or []
            if text.strip():
                self.last_text = text
                self.say("agent", text, when)
            if calls:
                self.turn_open = True
                given = calls[-1].get("args") or {}
                self.tool = str(given.get("toolSummary") or calls[-1].get("name")).strip('"')
            else:
                self.close_turn(text, when)


# ---------------------------------------------------------------- processes

class Proc:
    def __init__(self, pid: int, name: str, start: int, began: float) -> None:
        self.pid, self.name, self.start, self.began = pid, name, start, began
        self.files: list[str] = []
        self.cwd = ""
        self.server = False  # Codex's shared background server, not a terminal


def processes(names: Iterable[str] = ("claude", "codex", "agy")) -> Optional[list[Proc]]:
    """This user's harness processes, or None where /proc does not exist."""
    try:
        boot = next(float(x.split()[1]) for x in open("/proc/stat") if x.startswith("btime"))
        pids = [int(x) for x in os.listdir("/proc") if x.isdigit()]
    except (OSError, StopIteration, ValueError):
        return None
    out, tick, wanted = [], os.sysconf("SC_CLK_TCK"), set(names)
    for pid in pids:
        try:
            with open(f"/proc/{pid}/stat") as fh:
                head, _, rest = fh.read().rpartition(")")
            name, f = head.partition("(")[2], rest.split()
            if name not in wanted or f[0] == "Z":
                continue
            p = Proc(pid, name, int(f[19]), boot + int(f[19]) / tick)
            p.cwd = os.readlink(f"/proc/{pid}/cwd")
            with open(f"/proc/{pid}/cmdline", "rb") as fh:
                p.server = b"app-server" in fh.read(4000)
            if name != "claude":
                for fd in os.listdir(f"/proc/{pid}/fd"):
                    try:
                        p.files.append(os.readlink(f"/proc/{pid}/fd/{fd}"))
                    except OSError:
                        pass
            out.append(p)
        except (OSError, IndexError, ValueError):
            continue  # it ended while we looked, or belongs to someone else
    return out


# ---------------------------------------------------------------- the bridge

_SCRATCH = re.compile(r"^/(?:tmp|var/tmp|dev/shm|private/tmp)(?:/|$)|/\.?scratch(?:pad)?(?:/|$)|/pytest-", re.I)


def _read_db(path: str, query: str) -> list[sqlite3.Row]:
    """Read only. A database in WAL mode without its side files is opened as fixed, so none are created."""
    with open(path, "rb") as fh:
        wal = fh.read(20)[18:20] == b"\x02\x02"
    fixed = "&immutable=1" if wal and not os.path.exists(path + "-shm") else ""
    uri = "file:" + re.sub(r"[?#%]", lambda m: "%%%02x" % ord(m.group()), path) + "?mode=ro" + fixed
    con = sqlite3.connect(uri, uri=True, timeout=0.2)
    try:
        con.row_factory = sqlite3.Row
        return con.execute(query).fetchall()
    finally:
        con.close()


class HarnessBridge:
    def __init__(self, *, claude_dir: Any = None, codex_dir: Any = None, agy_dir: Any = None, agent_log: Any = None,
                 days: Optional[float] = None, process_list: Any = processes) -> None:
        env, home = os.environ, Path.home()
        self.claude = Path(claude_dir or env.get("CLAUDE_CONFIG_DIR") or home / ".claude")
        self.codex = Path(codex_dir or env.get("CODEX_HOME") or home / ".codex")
        self.agy = Path(agy_dir or env.get("KVDECK_DESK_AGY_DIR") or home / ".gemini" / "antigravity-cli")
        log = agent_log or env.get("KVDECK_DESK_AGENT_LOG")
        self.agent_log = Path(log).expanduser() if log else None
        if self.agent_log and self.agent_log.is_dir():
            self.agent_log = self.agent_log / "hail.db"
        try:
            self.days = float(days if days is not None else env.get("KVDECK_DESK_DAYS") or 7)
        except ValueError:
            self.days = 7.0
        self._processes = process_list
        self._tails: dict[str, Tail] = {}
        self._small: dict[str, tuple[Any, Any]] = {}
        self._first: dict[str, str] = {}
        self._procs: list[Proc] = []
        self._shown: dict[str, Tail] = {}
        self._hid_keys = True  # how the texts that are kept were read
        self._agents: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    # -- small helpers

    def _tail(self, kind: type[Tail], path: str) -> Optional[Tail]:
        try:
            st = os.stat(path)
            t = self._tails.get(path) or kind(path)
            t.update(st)
            self._tails[path] = t
            return t
        except OSError:
            return None

    def _cached(self, path: Path, load: Any) -> Any:
        """load(path) again only when the file (or a database's write-ahead log) changed."""
        def mark(p: str) -> Any:
            try:
                st = os.stat(p)
                return st.st_ino, st.st_size, st.st_mtime_ns
            except OSError:
                return None
        key, now = str(path), (mark(str(path)), mark(str(path) + "-wal"))
        if key not in self._small or self._small[key][0] != now:
            self._small[key] = (now, load(path))
        return self._small[key][1]

    def _title(self, t: Tail, folder: str, *names: Any) -> str:
        """The first name that says something, else the folder and the first words the operator wrote there."""
        for name in names:
            name = str(name or "")[:1000]
            if name and real_words(name):
                return one_line(name, 160)
        if t.path and t.path not in self._first:
            first = type(t)(t.path)
            try:
                first._read(0, min(os.stat(t.path).st_size, 2 * FIRST_READ))
            except OSError:
                pass
            self._first[t.path] = first.first_prompt or t.first_prompt
        words, place = self._first.get(t.path) or t.first_prompt, os.path.basename(folder.rstrip("/"))
        return clean(": ".join(x for x in (place, words) if x), 160) or "Untitled session"

    @staticmethod
    def _json(path: Path) -> dict[str, Any]:
        try:
            d = json.loads(path.read_bytes())
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError, RecursionError):
            return {}

    def _agent(self, aid: str, harness: str, sid: str, t: Tail, **more: Any) -> dict[str, Any]:
        a = {"id": aid, "harness": harness, "session_id": sid, "parent_id": None,
             "title": t.title or t.first_prompt or "Untitled session", "folder": clean(t.folder, 400), "state": "unknown",
             "doing": "", "last_text": t.shown_text, "last_utc": iso(t.last), "thread_id": None, "model": clean(t.model, 80)}
        a.update(more)
        return a

    def _questions(self, a: dict[str, Any], t: Tail) -> list[dict[str, Any]]:
        """Open questions of one session. Sets the state to waiting when there are any."""
        out: list[dict[str, Any]] = []
        for name, given, when in t.pending.values():
            if name == "AskUserQuestion":
                out += _tool_questions(a["id"], when, given)
            elif name == "ExitPlanMode":
                plan = clean((given or {}).get("plan") if isinstance(given, dict) else "", 3000)
                out.append(_question(a["id"], when, ("Approve this plan?\n\n" + plan).strip()))
        for given, when in t.asked:
            out += _tool_questions(a["id"], when, given)
        # A closed session's last words are not a question that is still waiting: most were cleared or finished.
        if not out and not t.turn_open and not t.scripted and a["state"] != "ended":
            for when, text in reversed(t.closings):
                asks = asking_part(text)
                if not asks:
                    continue
                shown = clean(text, 1500, end=True)
                more: dict[str, Any] = {"kind": "approval" if _NEEDS_APPROVAL.search(asks) else "direction"}
                if t.summary and t.summary_at >= when:
                    more["why"] = t.summary
                path, part = self._plan(a, t.human)
                if path:
                    more["evidence"] = [{"label": "Plan", "path": clean(path, 400)}]
                    if part:
                        shown += "\n\nFrom the plan:\n" + part
                out.append(_question(a["id"], when, shown, **more))
                break
        if out and a["state"] in ("idle", "working"):
            a["state"] = "waiting"
        if a["state"] == "ended":
            for q in out:
                q["blocks"] = "This session is closed. Open it again to answer."
        return out

    def _plan(self, a: dict[str, Any], since: float) -> tuple[Optional[str], str]:
        """The plan file Claude Code keeps for this session, and the part of it that asks for decisions."""
        if a["harness"] != "claude" or not re.fullmatch(r"[0-9a-f-]{36}", a["session_id"]):
            return None, ""
        try:
            files = [p for p in (self.claude / "plans" / (a["session_id"] + "-drafts")).glob("*.md")
                     if p.is_file() and not p.is_symlink() and p.stat().st_size < 400_000]
            if not files:
                return None, ""
            newest = max(files, key=lambda p: p.stat().st_mtime)
            if newest.stat().st_mtime < since:
                return None, ""  # older than the operator's last message
            text = newest.read_text("utf-8", "replace")
        except OSError:
            return None, ""
        heads = [h for h in re.finditer(r"(?m)^(#{1,6})\s+(.+)$", text)
                 if re.search(r"your call|decision|question|for you\b|from you\b|need you", h.group(2), re.I)]
        if not heads:
            return str(newest), ""
        body = text[heads[-1].start():]
        nxt = re.search(r"(?m)^#{1,%d}\s" % len(heads[-1].group(1)), body[2:])
        return str(newest), clean(body[:nxt.start() + 2] if nxt else body, 3000)

    # -- Claude Code

    def _claude(self, procs: Optional[list[Proc]], now: float, out: list, asks: list, gone: list[str]) -> dict[int, str]:
        root, by_pid = self.claude / "projects", {}
        if not root.is_dir():
            gone.append(f"Claude Code: folder not found ({clean(root, 300)})")
            return by_pid
        # Claude Code keeps one small file per running process, naming its session. A number can be used again by a
        # later process, so the start time must match too. The .key files beside them are never opened.
        live: dict[str, tuple[Proc, dict]] = {}
        loose = [p for p in procs or [] if p.name == "claude"]
        for p in list(loose):
            d = self._json(self.claude / "sessions" / f"{p.pid}.json")
            if d.get("sessionId") and str(d.get("procStart")) == str(p.start):
                live[str(d["sessionId"])] = (p, d)
                by_pid[p.pid] = "claude:" + str(d["sessionId"])
                loose.remove(p)
        if loose:
            gone.append(f"Claude Code: {len(loose)} running process(es) could not be matched to a session")
        old = scratch = old_helpers = 0
        for project in self._dirs(root):
            for e in self._entries(project.path):
                if not e.name.endswith(".jsonl"):
                    continue
                sid = e.name[:-6]
                if not re.fullmatch(r"[\w-]{1,80}", sid):
                    continue
                if sid not in live and self._mtime(e) < now - self.days * 86400:
                    old += 1
                    continue
                t = self._tail(ClaudeTail, e.path)
                if t is None:
                    continue
                if sid not in live and (not t.last or t.last < now - self.days * 86400):
                    old += 1
                    continue
                proc, info = live.get(sid, (None, {}))
                folder = str(info.get("cwd") or t.folder)
                if _SCRATCH.search(folder) and proc is None:
                    scratch += 1
                    continue
                title = self._title(t, folder, t.title, info.get("name") if info.get("nameSource") != "derived" else "")
                a = self._agent("claude:" + sid, "claude", sid, t, folder=clean(folder, 400), title=title)
                if proc:
                    status = info.get("status")
                    a["state"] = {"busy": "working", "idle": "idle", "waiting": "waiting"}.get(
                        str(status), {True: "working", False: "idle"}.get(t.turn_open, "unknown"))
                elif procs is not None and not any(p.cwd == folder and p.began <= t.last for p in loose):
                    a["state"] = "ended"
                a["doing"] = t.doing if a["state"] == "working" else t.summary
                asks += self._questions(a, t)
                out.append(a)
                self._shown[a["id"]] = t
                old_helpers += self._helpers(project.path, sid, a, proc, now, out)
        self._count(gone, "Claude Code", old, scratch, old_helpers)
        return by_pid

    def _helpers(self, project: str, sid: str, parent: dict, proc: Optional[Proc], now: float, out: list) -> int:
        old, base = 0, os.path.join(project, sid, "subagents")
        for e in self._entries(base):
            if not (e.name.startswith("agent-") and e.name.endswith(".jsonl")):
                continue
            if self._mtime(e) < now - 86400:
                old += 1
                continue
            t = self._tail(HelperTail, e.path)
            if t is None or t.last < now - 86400:
                old += 1
                continue
            name = e.name[6:-6]
            meta_path = Path(e.path[:-6] + ".meta.json")
            meta = self._cached(meta_path, self._json)
            try:
                resumed = t.last > meta_path.stat().st_mtime + 5
            except OSError:
                resumed = True
            if t.turn_open is False or (meta.get("finished") and not resumed):
                state = "ended"
            elif proc is None:
                state = "ended" if parent["state"] == "ended" else "unknown"
            elif t.last < proc.began:
                state = "ended"  # it ran in an earlier process
            else:
                state = "working" if now - t.last < STALE_S else "unknown"
            a = self._agent(f"{parent['id']}/{name}", "claude", name, t, parent_id=parent["id"], state=state,
                            title=one_line(meta.get("description")) or t.first_prompt or "Helper",
                            doing=t.doing if state == "working" else "")
            a["model"] = a["model"] or clean(meta.get("model"), 80)
            out.append(a)
            self._shown[a["id"]] = t
        return old

    # -- Codex

    def _codex_head(self, path: Path) -> dict[str, Any]:
        try:
            with open(path, "rb") as fh:
                row = json.loads(fh.readline(2_000_000))
            p = row.get("payload") if row.get("type") == "session_meta" else None
            if not isinstance(p, dict):
                return {}
            return {k: p.get(k) for k in ("id", "cwd", "source", "parent_thread_id")}
        except (OSError, ValueError, AttributeError, RecursionError):
            return {}

    def _codex_titles(self, path: Path) -> dict[str, str]:
        out: dict[str, str] = {}
        try:
            with open(path, "rb") as fh:
                for line in fh:
                    try:
                        d = json.loads(line)
                        name = d.get("thread_name") or d.get("text")
                        sid = d.get("id") or d.get("session_id")
                        if name and (d.get("thread_name") or sid not in out):  # newest name, but first message
                            out[str(sid)] = one_line(name, 100)
                    except (ValueError, AttributeError):
                        continue
        except OSError:
            pass
        return out

    def _codex(self, procs: Optional[list[Proc]], now: float, out: list, asks: list, gone: list[str]) -> None:
        root = self.codex / "sessions"
        if not root.is_dir():
            gone.append(f"Codex: folder not found ({clean(root, 300)})")
            return
        held: set[str] = set()
        loose = []
        for p in procs or []:
            if p.name == "codex":
                mine = [f for f in p.files if "/rollout-" in f and f.endswith(".jsonl")]
                held.update(mine)
                if not mine and not p.server:
                    loose.append(p)
        if loose:
            gone.append(f"Codex: {len(loose)} open terminal(s) hold no session file. They may be windows onto the shared Codex server.")
        names = self._cached(self.codex / "session_index.jsonl", self._codex_titles)
        said = self._cached(self.codex / "history.jsonl", self._codex_titles)
        old = scratch = guards = 0
        real = os.path.realpath(root)
        for folder, _dirs, files in os.walk(real):
            for f in files:
                if not (f.startswith("rollout-") and f.endswith(".jsonl")):
                    continue
                path = os.path.join(folder, f)
                try:
                    recent = os.stat(path).st_mtime >= now - self.days * 86400
                except OSError:
                    continue
                if not recent and path not in held:
                    old += 1
                    continue
                key = "head:" + path  # the first line never changes once written
                if not self._small.get(key, (0, {}))[1]:
                    self._small[key] = (0, self._codex_head(Path(path)))
                head = self._small[key][1]
                source = head.get("source")
                if isinstance(source, dict) and (source.get("subagent") or {}) == {"other": "guardian"}:
                    guards += 1
                    continue
                t = self._tail(CodexTail, path)
                if t is None:
                    continue
                sid = str(head.get("id") or f[:-6][-36:])
                cwd = str(t.folder or head.get("cwd") or "")
                if _SCRATCH.search(cwd) and path not in held:
                    scratch += 1
                    continue
                if path not in held and t.last < now - self.days * 86400:
                    old += 1
                    continue
                t.scripted = source == "exec"
                parent = head.get("parent_thread_id")
                a = self._agent("codex:" + sid, "codex", sid, t, folder=clean(cwd, 400),
                                title=self._title(t, cwd, names.get(sid), said.get(sid)),
                                parent_id="codex:" + str(parent) if parent else None)
                if path in held:
                    a["state"] = {True: "working", False: "idle"}.get(t.turn_open, "unknown")
                elif procs is not None and not any(p.cwd == cwd and p.began <= t.last for p in loose):
                    a["state"] = "ended"
                a["doing"] = t.doing if a["state"] == "working" else ""
                if not parent:
                    asks += self._questions(a, t)
                out.append(a)
                self._shown[a["id"]] = t
        self._count(gone, "Codex", old, scratch, 0)
        if guards:
            gone.append(f"Codex: {guards} automatic approval reviews are not shown")

    # -- agy

    def _agy_rows(self, path: Path) -> Any:
        try:
            return [dict(r) for r in _read_db(str(path), "SELECT conversation_id, title, preview, last_modified_time, workspace_uris, status, "
                    "agent_name, parent_conversation_id, killed, app_data_dir FROM conversation_summaries")]
        except (sqlite3.Error, OSError) as e:
            return f"{type(e).__name__}: {e}"

    def _agy_history(self, path: Path) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        try:
            with open(path, "rb") as fh:
                for line in fh:
                    try:
                        d = json.loads(line)
                        r = out.setdefault(str(d["conversationId"]), {"preview": d.get("display"), "folder": d.get("workspace")})
                        r["at"] = float(d.get("timestamp") or 0) / 1000
                    except (ValueError, KeyError, TypeError, AttributeError):
                        continue
        except OSError:
            pass
        return out

    def _agy(self, procs: Optional[list[Proc]], now: float, out: list, asks: list, gone: list[str]) -> None:
        if not self.agy.is_dir():
            gone.append(f"agy: folder not found ({clean(self.agy, 300)})")
            return
        live: dict[str, Proc] = {}
        loose = []
        for p in procs or []:
            if p.name == "agy":
                # A running agy keeps presence/<conversation>.lock open.
                mine = [m.group(1) for f in p.files for m in [re.search(r"/presence/([0-9a-f-]{36})\.lock$", f)] if m]
                live.update({c: p for c in mine})
                if not mine:
                    loose.append(p)
        if loose:
            gone.append(f"agy: {len(loose)} running process(es) could not be matched to a conversation")
        rows = self._cached(self.agy / "conversation_summaries.db", self._agy_rows)
        said = self._cached(self.agy / "history.jsonl", self._agy_history)
        if isinstance(rows, str):
            gone.append(f"agy: conversation_summaries.db could not be read ({clean(rows, 200)}). Only what history.jsonl names is shown.")
            rows = [{"conversation_id": c, "preview": r["preview"], "at": r["at"], "folder": r["folder"]} for c, r in said.items()]
        old = scratch = old_helpers = unread = 0
        states: dict[str, str] = {}
        rows = sorted(rows, key=lambda r: bool(r.get("parent_conversation_id")))  # parents first
        for r in rows:
            sid, parent = str(r["conversation_id"]), str(r.get("parent_conversation_id") or "")
            if r.get("app_data_dir") not in (None, "", "antigravity-cli") or not re.fullmatch(r"[0-9a-f-]{36}", sid):
                continue
            at = r.get("at") or epoch(r.get("last_modified_time"))
            if sid not in live and at < now - (1 if parent else self.days) * 86400:
                old, old_helpers = old + (not parent), old_helpers + bool(parent)
                continue
            folder = str(r.get("folder") or "")
            uri = re.search(r'"file://([^"]*)"', str(r.get("workspace_uris") or ""))
            folder = uri.group(1) if uri else folder
            if _SCRATCH.search(folder) and sid not in live:
                scratch += 1
                continue
            t = self._tail(AgyTail, str(self.agy / "brain" / sid / ".system_generated" / "logs" / "transcript.jsonl"))
            if t is None:
                t, unread = AgyTail(""), unread + 1  # the conversation exists; its readable copy does not
            running = str(r.get("status") or "").endswith("_RUNNING")
            proc = live.get(sid)
            if proc:
                state = "idle" if t.turn_open is False or str(r.get("status") or "").endswith("_IDLE") else \
                    "working" if t.turn_open else "unknown"
            elif r.get("killed") or procs is None or not parent:
                state = "ended" if procs is not None or r.get("killed") else "unknown"
                if state == "ended" and any(p.cwd == folder and p.began <= at for p in loose):
                    state = "unknown"
            elif parent in live:  # a helper runs inside its parent's process
                fresh = now - max(at, t.last) < STALE_S and at >= live[parent].began
                state = "working" if running and fresh else "unknown" if running else "ended"
            else:
                state = states.get(parent, "ended")
                state = state if state in ("ended", "unknown") else "unknown"
            states[sid] = state
            role = r.get("agent_name") if parent and r.get("agent_name") != "self" else ""
            a = self._agent("agy:" + sid, "agy", sid, t, state=state, folder=clean(folder, 400),
                            parent_id="agy:" + parent if parent else None, last_utc=iso(max(at, t.last)))
            a["title"] = self._title(t, folder, r.get("title"), role, r.get("preview"))
            a["doing"] = t.doing if state == "working" else ""
            if not parent:
                asks += self._questions(a, t)
            out.append(a)
            self._shown[a["id"]] = t
        self._count(gone, "agy", old, scratch, old_helpers)
        if unread:
            gone.append(f"agy: {unread} conversation(s) have no readable transcript; their own store is in a binary form this does not decode")

    # -- the local agents log

    def _log(self, by_pid: dict[int, str], procs: Optional[list[Proc]], out: list, gone: list[str], names: dict[str, str]) -> None:
        if not self.agent_log:
            return
        def load(path: Path) -> Any:
            try:
                return [dict(r) for r in _read_db(str(path), "SELECT name, tool, pid, pid_start, cwd, doing, last_seen, left_at FROM agents "
                        "ORDER BY first_seen")]
            except (sqlite3.Error, OSError) as e:
                return f"{type(e).__name__}: {e}"
        rows = self._cached(self.agent_log, load)
        if isinstance(rows, str):
            gone.append(f"Agents log could not be read ({clean(rows, 200)})")
            return
        starts = {p.pid: p.start for p in procs or []}
        by_id = {a["id"]: a for a in out}
        named: dict[str, str] = {}
        for r in rows:
            same = r["pid"] in starts and starts[r["pid"]] == r["pid_start"]
            a = by_id.get(by_pid.get(r["pid"], "")) if same else None
            if a and (r["left_at"] or a["id"] in named):
                # Helpers run in their session's process and sign in with its number. The first name there is the
                # session's; which helper a later one is, the log does not say.
                if not r["left_at"]:
                    gone.append(f"Agents log: {clean(r['name'], 60)} is a helper inside {named[a['id']]}; the log does not say which one")
            elif a:
                a["title"] = named[a["id"]] = clean(r["name"], 60)
                names[a["title"]] = a["id"]
                if not a["doing"] or (a["state"] != "working" and epoch(r["last_seen"]) > self._shown[a["id"]].summary_at):
                    a["doing"] = one_line(r["doing"], 300)
            elif not r["left_at"] and epoch(r["last_seen"]) > time.time() - self.days * 86400:
                state = "unknown" if same or not r["pid"] or procs is None or os.path.exists(f"/proc/{r['pid']}") else "ended"
                harness = r["tool"] if r["tool"] in ("claude", "codex", "agy") else "other"
                names[clean(r["name"], 60)] = "log:" + clean(r["name"], 60)
                out.append({"id": "log:" + clean(r["name"], 60), "harness": harness, "session_id": None, "parent_id": None,
                            "title": clean(r["name"], 60), "folder": clean(r["cwd"], 400), "state": state,
                            "doing": one_line(r["doing"], 300), "last_text": "", "last_utc": iso(epoch(r["last_seen"])),
                            "thread_id": None, "model": ""})

    # -- shared

    def _count(self, gone: list[str], who: str, old: int, scratch: int, helpers: int) -> None:
        if old:
            gone.append(f"{who}: {old} session(s) older than {self.days:g} days are not shown")
        if helpers:
            gone.append(f"{who}: {helpers} helper(s) quiet for over a day are not shown")
        if scratch:
            gone.append(f"{who}: {scratch} test session(s) in scratch folders are not shown")

    @staticmethod
    def _entries(path: str) -> list[os.DirEntry]:
        try:
            with os.scandir(path) as it:
                return [e for e in it if not e.is_symlink()]
        except OSError:
            return []

    def _dirs(self, path: Any) -> list[os.DirEntry]:
        return [e for e in self._entries(str(path)) if e.is_dir(follow_symlinks=False)]

    @staticmethod
    def _mtime(e: os.DirEntry) -> float:
        try:
            return e.stat(follow_symlinks=False).st_mtime
        except OSError:
            return 0.0

    def snapshot(self) -> dict[str, Any]:
        """{observed_utc, agents, questions, omissions, names}; names maps an agents-log name to an agent id. One harness failing never hides the others."""
        with self._lock:
            now, agents, asks, gone = time.time(), [], [], []
            self._shown = {}
            if (hides := everywhere().on("hide_keys")) != self._hid_keys:
                self._hid_keys = hides
                for kept in (self._tails, self._small, self._first):
                    kept.clear()
            procs = self._processes()
            if procs is None:
                gone.append("This system does not list processes the way Linux does, so whether a session is running is unknown")
            self._procs = procs or []
            by_pid: dict[int, str] = {}
            names: dict[str, str] = {}
            for name, read in (("Claude Code", self._claude), ("Codex", self._codex), ("agy", self._agy)):
                try:
                    by_pid.update(read(procs, now, agents, asks, gone) or {})
                except Exception as e:  # a new harness version may change its files
                    gone.append(f"{name}: could not be read completely ({type(e).__name__})")
            try:
                self._log(by_pid, procs, agents, gone, names)
            except Exception as e:
                gone.append(f"Agents log could not be read completely ({type(e).__name__})")
            keep = {t.path for t in self._shown.values()}
            self._tails = {p: t for p, t in self._tails.items() if p in keep or now - t.last < self.days * 86400}
            order = {"waiting": 0, "working": 1, "idle": 2, "unknown": 3, "ended": 4}
            agents.sort(key=lambda a: a["last_utc"] or "", reverse=True)
            agents.sort(key=lambda a: order[a["state"]])
            asks.sort(key=lambda q: q["asked_utc"] or "", reverse=True)
            self._agents = {a["id"]: a for a in agents}
            return {"observed_utc": iso(now), "agents": agents, "questions": asks, "omissions": gone, "names": names}

    def agent(self, agent_id: str) -> Optional[dict[str, Any]]:
        """The last messages of one session. Only ids from a snapshot work, so no request can name a file."""
        if agent_id not in self._agents:
            self.snapshot()
        with self._lock:
            a, t = self._agents.get(agent_id), self._shown.get(agent_id)
            if a is None:
                return None
            if t is None or not t.path:
                return {"agent": a, "messages": [], "cut": False}
            t = self._tail(type(t), t.path) or t
            return {"agent": a, "messages": [{"role": w, "text": clean(x, 4000), "utc": iso(at)} for w, x, at in t.messages], "cut": not t.whole or len(t.messages) == KEEP_MESSAGES}

    def watch(self) -> tuple[dict[str, str], list[int]]:
        """What tells of a change after the last snapshot: folders with a pattern for file names, and process ids."""
        sessions, out = r".*\.jsonl", {}
        projects = self.claude / "projects"
        out[str(projects)] = "(?!)"  # only new folders matter
        out.update({e.path: sessions for e in self._dirs(projects)})
        out[str(self.claude / "sessions")] = r"\d+\.json"
        out[str(self.agy)] = r"conversation_summaries\.db(-wal)?"
        out[str(self.agy / "presence")] = r".*\.lock"
        if self.agent_log:
            out[str(self.agent_log.parent)] = re.escape(self.agent_log.name) + "(-wal)?"
        with self._lock:
            paths, pids = [t.path for t in self._shown.values() if t.path], [p.pid for p in self._procs]
        for path in paths:
            folder = os.path.dirname(path)
            out[folder] = sessions
            if folder.startswith(str(projects)) and os.path.isdir(path[:-6]):  # helpers, now or later
                out[path[:-6]] = "(?!)"
        day = str(self.codex / "sessions")  # sessions/2026/12/22: follow the newest year, month and day
        for _ in range(4):
            out[day] = sessions
            inner = sorted(e.path for e in self._dirs(day))
            if not inner:
                break
            day = inner[-1]
        return out, pids

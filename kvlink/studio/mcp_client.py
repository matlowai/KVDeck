"""The MCP servers that the person has connected: programs (stdio) and addresses (streamable HTTP), JSON-RPC 2.0, standard library only.

A connected program runs with the person's rights from its start on; the decision is to connect it. Whether a call of a model asks first is
decided in `connected_tools.py`; what the person has chosen for a server and its tools is kept here.

One thread reads what a program says and gives each answer to the call that waits for it. So calls run side by side, one that is never answered
holds up no other, and an answer that comes too late is dropped. No lock is held while anything waits.
"""
from __future__ import annotations

import contextlib
import copy
import http.client
import json
import os
import queue
import re
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence

from kvlink import __version__
from kvlink.paths import owner_only
from kvlink.studio import stopping
from kvlink.studio.named_sets import alone
from kvlink.studio.part_ids import mark_of

MCP_CLIENT_PROTOCOL_VERSION = "2025-03-26"
_SERVER_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
_VALID_TRANSPORTS = frozenset({"stdio", "http"})
FIRST = "first"  # what the server marks as reading runs, any other tool asks until the person says "from now on"
# What the person can choose for a server or a tool: that, ask each time, run, off. The last three are the words of older files.
_VALID_POLICIES = frozenset({FIRST, "confirm", "auto", "deny"})
SCREEN = ("DISPLAY", "WAYLAND_DISPLAY", "XAUTHORITY", "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS")  # else a server cannot open a window, such as a browser
WORDS_KEPT = 4096  # bytes of what a program wrote last on stderr: the end of an error in Python or node fits
ENDS_S = 2.0  # so long a program may take to put its things away before it is ended hard
LOOKS_EACH_S = 1.0  # behind a wrapper that has ended, so often it is looked whether its server still runs: a crash is known soon, and a look costs nothing
TOLD_EACH_S = 1.0  # while a server starts, its last words go to the page at most so often: a download writes many


class NotRunning(RuntimeError):
    """There is nobody who could answer. The call never reached the server."""


class NoAnswer(RuntimeError):
    """The call was sent and no answer came. Nobody knows whether it was done."""


class SaidNo(RuntimeError):
    """The server answered with an error."""


class GatewaySaidNo(SaidNo):
    """Something between us and the server gave up waiting for it (502, 504). Nobody knows whether the call was done."""


def _scrubbed_mcp_env(root: Path, extra_env: Optional[Mapping[str, str]] = None) -> dict[str, str]:
    """The surroundings of the agent's commands, the person's screen, and what the person has set for this server."""
    from kvlink.studio.coding_tools import _scrubbed_shell_env

    env = {**_scrubbed_shell_env(root), **{name: os.environ[name] for name in SCREEN if name in os.environ}}
    for k, v in (extra_env or {}).items():
        ks = str(k or "").strip()
        if ks and not ks.startswith(("LD_", "DYLD_")):
            env[ks] = str(v)
    return env


def _http_no(exc: urllib.error.HTTPError) -> SaidNo:
    return (GatewaySaidNo if exc.code in (502, 504) else SaidNo)(f"MCP HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:300]}")


def _result_of(msg: Mapping[str, Any]) -> dict[str, Any]:
    if err := msg.get("error"):
        raise SaidNo(f"MCP error {err.get('code')}: {err.get('message')}" if isinstance(err, Mapping) else f"MCP error: {err}")
    result = msg.get("result")
    return dict(result) if isinstance(result, Mapping) else {}


class _Connection:
    """What both kinds share."""

    def __init__(self) -> None:
        self.ended = threading.Event()
        self._lock = threading.Lock()
        self._req_id = 0

    def _next_id(self) -> int:
        with self._lock:
            self._req_id += 1
            return self._req_id

    def request(self, method: str, params: Optional[dict[str, Any]] = None, *, timeout: Optional[float] = None, meanwhile: Optional[Callable[[], None]] = None) -> dict[str, Any]:
        raise NotImplementedError

    def notify(self, method: str, params: Optional[dict[str, Any]] = None) -> None:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    def last_words(self) -> str:
        return ""

    def is_alive(self) -> bool:
        return not self.ended.is_set()

    def greet(self, timeout: Optional[float], meanwhile: Optional[Callable[[], None]] = None) -> dict[str, Any]:
        info = self.request("initialize", {
            "protocolVersion": MCP_CLIENT_PROTOCOL_VERSION, "capabilities": {}, "clientInfo": {"name": "kvlink-studio", "version": __version__},
        }, timeout=timeout, meanwhile=meanwhile)
        self.notify("notifications/initialized", {})
        return info

    def tools(self, timeout: Optional[float]) -> list[Mapping[str, Any]]:
        """All pages of the list."""
        found: list[Mapping[str, Any]] = []
        cursor, seen = None, set()
        while True:
            page = self.request("tools/list", {"cursor": cursor} if cursor else {}, timeout=timeout)
            found += [t for t in page.get("tools") or () if isinstance(t, Mapping) and t.get("name")]
            cursor = page.get("nextCursor")
            if not cursor or str(cursor) in seen:  # the second: a server that goes in a circle
                return found
            seen.add(str(cursor))

    def _given_up(self, rid: int, why: str) -> None:
        self.notify("notifications/cancelled", {"requestId": rid, "reason": why})


class _Waiting:
    def __init__(self) -> None:
        self.ready = threading.Event()
        self.msg: Optional[Mapping[str, Any]] = None
        self.ended = False


class _StdioMCPConnection(_Connection):
    """A program that is spoken to over its input and output, one message a line."""

    def __init__(self, command: Sequence[str], *, cwd: Path, env: Mapping[str, str], on_end: Callable[[], None] = lambda: None) -> None:
        from kvlink.studio.coding_tools import _ends_with_us

        super().__init__()
        command = [str(x) for x in command if str(x).strip()]
        if not command:
            raise ValueError("stdio MCP server requires non-empty command list")
        self._waiting: dict[int, _Waiting] = {}
        self._to_write: queue.SimpleQueue[Optional[dict[str, Any]]] = queue.SimpleQueue()
        self._words = b""
        self._on_end = on_end
        self._over = False  # it and all that it had started are gone
        self._proc = subprocess.Popen(command, cwd=str(cwd), env=dict(env), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        self._guard = _ends_with_us(self._proc.pid)  # also when KVDeck is killed
        self._hears = threading.Thread(target=self._read_words, name="mcp-stderr", daemon=True)
        self._reads = threading.Thread(target=self._read, name="mcp-read", daemon=True)
        for thread in (self._hears, self._reads, threading.Thread(target=self._write, name="mcp-write", daemon=True), threading.Thread(target=self._watch, name="mcp-watch", daemon=True)):
            thread.start()

    # --- its threads. Each closes its own pipe: closing one in which another thread reads would wait for that thread ---

    def _write(self) -> None:
        """A program that does not read its input would hold up whoever writes to it, so nobody else does."""
        with contextlib.suppress(OSError, ValueError), self._proc.stdin as pipe:
            while (msg := self._to_write.get()) is not None:
                pipe.write((json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8", "replace"))
                pipe.flush()

    def _read_words(self) -> None:
        with contextlib.suppress(OSError, ValueError), self._proc.stderr as pipe:
            while piece := pipe.read1(65536):
                self._words = (self._words + piece)[-WORDS_KEPT:]

    def _read(self) -> None:
        with contextlib.suppress(OSError, ValueError), self._proc.stdout as pipe:
            for line in pipe:
                try:
                    said = json.loads(line)
                except ValueError:
                    continue  # some print a greeting there
                for msg in said if isinstance(said, list) else [said]:
                    if isinstance(msg, Mapping):
                        self._sort(msg)
        self._let_go()

    def _watch(self) -> None:
        """Its output can stay open behind it: what it has started in a session of its own (`adb start-server`) holds it. So its programs are looked at too."""
        self._proc.wait()
        while not self._over and self._some_left():  # a wrapper can end at once while its server goes on. Nothing tells the end of a program that is not our own child, so this asks
            time.sleep(LOOKS_EACH_S)
        self._over = True  # from now on its number can belong to somebody else
        self._reads.join(1.0)  # an answer can still be on its way. Not without a limit, as in `last_words`
        self._let_go()

    def _let_go(self) -> None:
        """It has ended: whoever waits for an answer hears so, and nobody asks it any more."""
        with self._lock:
            if self.ended.is_set():
                return
            self.ended.set()
            left, self._waiting = list(self._waiting.values()), {}
        for waiting in left:
            waiting.ended = True
            waiting.ready.set()
        self._to_write.put(None)
        self._on_end()

    def _sort(self, msg: Mapping[str, Any]) -> None:
        rid = msg.get("id")
        if msg.get("method"):
            if rid is not None:  # it asks us something. Without an answer both would wait
                self._to_write.put({"jsonrpc": "2.0", "id": rid, **(
                    {"result": {}} if msg["method"] == "ping" else {"error": {"code": -32601, "message": f"KVDeck does not support {msg['method']}"}})})
            return
        with self._lock:
            waiting = self._waiting.pop(rid, None) if isinstance(rid, int) else None
        if waiting is not None:
            waiting.msg = msg
            waiting.ready.set()

    # --- what others call ---

    def last_words(self) -> str:
        """The end of what it wrote on stderr, and how it ended if it has."""
        if self.ended.is_set():
            self._hears.join(1.0)  # they may still be on their way. Something that it started can hold the pipe open, so not without a limit
            with contextlib.suppress(subprocess.TimeoutExpired):
                self._proc.wait(1.0)
        said = self._words.decode("utf-8", "replace").strip()
        how = "" if not self.ended.is_set() else f"It has ended (exit code {self._proc.returncode})." if self._proc.returncode is not None else "It has closed its output."
        return "\n".join(filter(None, [how, said]))

    def request(self, method: str, params: Optional[dict[str, Any]] = None, *, timeout: Optional[float] = None, meanwhile: Optional[Callable[[], None]] = None) -> dict[str, Any]:
        """`timeout` None: until it answers, ends, or the person presses Stop. `meanwhile` is called about each second while it waits."""
        rid, waiting = self._next_id(), _Waiting()
        with self._lock:
            if self.ended.is_set():
                raise NotRunning("It is not running.")
            self._waiting[rid] = waiting
        self._to_write.put({"jsonrpc": "2.0", "id": rid, "method": method, **({} if params is None else {"params": params})})
        until = None if timeout is None else time.monotonic() + timeout
        try:
            while waiting.msg is None and not waiting.ended:
                left = 3600.0 if until is None else until - time.monotonic()
                if left <= 0:
                    self._given_up(rid, "It took too long.")
                    raise TimeoutError(f"no answer to {method}")
                stopping.wait(waiting.ready, min(left, TOLD_EACH_S) if meanwhile else left)
                if waiting.msg is None and stopping.stopped():
                    self._given_up(rid, "The person stopped it.")
                    raise stopping.Stopped
                if meanwhile:
                    meanwhile()
        finally:
            with self._lock:
                self._waiting.pop(rid, None)
        if waiting.msg is None:
            raise NoAnswer(self.last_words())
        return _result_of(waiting.msg)

    def notify(self, method: str, params: Optional[dict[str, Any]] = None) -> None:
        self._to_write.put({"jsonrpc": "2.0", "method": method, **({} if params is None else {"params": params})})

    def _some_left(self) -> bool:
        if self._proc.poll() is None:
            return True
        if not hasattr(os, "killpg"):  # Windows has no groups of programs: there only the program itself counts
            return False
        try:
            os.killpg(self._proc.pid, 0)
        except OSError:
            return False
        return True

    def close(self) -> None:
        """End it with everything that it has started: behind `npx` or `sh` the server is another program."""
        for sign in ("SIGTERM", "SIGKILL"):
            if self._over:  # its number can belong to somebody else by now
                break
            with contextlib.suppress(OSError):
                if hasattr(os, "killpg"):
                    os.killpg(self._proc.pid, getattr(signal, sign))
                else:
                    self._proc.kill()
            until = time.monotonic() + ENDS_S
            while there := self._some_left():
                if time.monotonic() > until:
                    break
                time.sleep(0.02)
            if not there:
                break
        with self._lock:
            self._over, guard, self._guard = True, self._guard, None
        if guard is not None:
            with contextlib.suppress(OSError, ValueError, subprocess.TimeoutExpired):
                guard.communicate(b"\n", timeout=5)
        self._let_go()


class _HttpMCPConnection(_Connection):
    """An address (streamable HTTP). Each request is a connection of its own, which Stop cuts."""

    def __init__(self, url: str, *, headers: Optional[Mapping[str, str]] = None) -> None:
        super().__init__()
        parsed = urllib.parse.urlparse(str(url or "").strip())
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"Invalid MCP HTTP URL: {url!r}")
        self.url = parsed.geturl()
        self.headers = {str(k): str(v) for k, v in (headers or {}).items() if str(k).strip()}
        self.session_id: Optional[str] = None

    def _post(self, msg: Mapping[str, Any]) -> urllib.request.Request:
        return urllib.request.Request(self.url, data=json.dumps(msg, ensure_ascii=False).encode("utf-8", "replace"), method="POST", headers={
            "Content-Type": "application/json", "Accept": "application/json, text/event-stream", **self.headers,
            **({"Mcp-Session-Id": self.session_id} if self.session_id else {}),
        })

    def request(self, method: str, params: Optional[dict[str, Any]] = None, *, timeout: Optional[float] = None, meanwhile: Optional[Callable[[], None]] = None) -> dict[str, Any]:
        had = self.session_id
        try:
            return self._ask(method, params, timeout)
        except urllib.error.HTTPError as exc:
            if exc.code != 404 or not had or method == "initialize":
                raise _http_no(exc) from exc
        # The server does not know this session any more, so it has not run the call. A new one, and the same call in it
        self.session_id = None
        self.greet(timeout)
        try:
            return self._ask(method, params, timeout)
        except urllib.error.HTTPError as exc:
            raise _http_no(exc) from exc

    def _ask(self, method: str, params: Optional[dict[str, Any]], timeout: Optional[float]) -> dict[str, Any]:
        rid, until = self._next_id(), None if timeout is None else time.monotonic() + timeout
        try:
            with stopping.urlopen(self._post({"jsonrpc": "2.0", "id": rid, "method": method, **({} if params is None else {"params": params})}), timeout) as resp:
                self.session_id = (resp.headers.get("Mcp-Session-Id") or "").strip() or self.session_id
                for msg in self._messages(resp, until):
                    if msg.get("id") == rid and not msg.get("method"):
                        return _result_of(msg)
        except urllib.error.HTTPError:
            raise
        except (OSError, ValueError, http.client.HTTPException) as exc:
            if stopping.stopped():
                self._given_up(rid, "The person stopped it.")
                raise stopping.Stopped from exc
            if isinstance(exc, TimeoutError) or isinstance(getattr(exc, "reason", None), TimeoutError):
                self._given_up(rid, "It took too long.")
                raise TimeoutError(f"no answer to {method}") from exc
            if isinstance(exc, urllib.error.URLError):
                raise NotRunning(f"{self.url} cannot be reached: {exc.reason}") from exc
            raise NoAnswer(f"The connection broke off: {exc}") from exc
        if stopping.stopped():  # a connection that was cut can look like one that has ended
            self._given_up(rid, "The person stopped it.")
            raise stopping.Stopped
        raise NoAnswer("Its reply holds no answer.")

    def _given_up(self, rid: int, why: str) -> None:
        threading.Thread(target=super()._given_up, args=(rid, why), daemon=True).start()  # Stop does not wait for a server that hangs

    @staticmethod
    def _messages(resp: Any, until: Optional[float]) -> Iterator[Mapping[str, Any]]:
        """Those of a reply in JSON, or of a stream of events as they come: a server may leave that open behind the answer."""
        if "text/event-stream" not in (resp.headers.get("Content-Type") or ""):
            texts: Iterator[bytes] = iter([resp.read()])
        else:
            texts = (line[5:] if line.startswith(b"data:") else b"" for line in resp)  # each line is a look at the clock: signs of life (`: ping`) can come for ever
        for text in texts:
            if until is not None and time.monotonic() > until:
                raise TimeoutError
            if text.strip():
                said = json.loads(text)
                yield from (m for m in (said if isinstance(said, list) else [said]) if isinstance(m, Mapping))

    def notify(self, method: str, params: Optional[dict[str, Any]] = None) -> None:
        try:
            with urllib.request.urlopen(self._post({"jsonrpc": "2.0", "method": method, **({} if params is None else {"params": params})}), timeout=5.0):  # nothing depends on it
                pass
        except Exception:
            pass

    def close(self) -> None:
        self.ended.set()


def _size(data: Any) -> str:
    n = len(str(data or "")) * 3 // 4  # base64 has four letters for three bytes
    return f"{n / 1000:.0f} kB" if n >= 1000 else f"{n} bytes"


def text_of(result: Mapping[str, Any]) -> str:
    """What a tool gave back, as text for a model. A picture or a sound only by its kind and size: its letters say nothing to a model and fill its room."""
    out = []
    for block in result.get("content") if isinstance(result.get("content"), list) else ():
        if not isinstance(block, Mapping):
            continue
        kind, what = block.get("type"), block.get("mimeType") or "kind not named"
        if kind == "text":
            out.append(str(block.get("text") or ""))
        elif kind in ("image", "audio"):
            out.append(f"[A {'picture' if kind == 'image' else 'sound'}, {what}, {_size(block.get('data'))}. You cannot {'see' if kind == 'image' else 'hear'} it.]")
        elif kind == "resource" and isinstance(there := block.get("resource"), Mapping):
            out.append(str(there["text"]) if there.get("text") is not None else f"[A file, {there.get('mimeType') or 'kind not named'}, {_size(there.get('blob'))}: {there.get('uri')}. You cannot read it.]")
        elif kind == "resource_link":
            out.append(f"[{block.get('name') or 'A file'}: {block.get('uri')}]")
        else:
            out.append(f"[Something of the kind {kind!r}, which KVDeck cannot show.]")
    if not out and result.get("structuredContent") is not None:
        out = [json.dumps(result["structuredContent"], ensure_ascii=False)]
    return "\n".join(out).strip() or "(The tool gave nothing back.)"


def _how_long(seconds: float) -> str:
    return f"{seconds / 60:g} minutes" if seconds >= 120 else f"{seconds:.0f} seconds"


class StudioMCPClientManager:
    """The connected servers: what the person has set for them, whether they run, and their tools.

    A server is `off`, `starting`, `on`, `dead` (it ended by itself; the next call starts it once more) or `failed` (it did not come up)."""

    def __init__(
        self,
        *,
        config_path: Path,
        workspace_root: Path,
        guardrails: Any = None,
        auto_persist: bool = True,
        longest_s: Callable[[], Optional[float]] = lambda: None,
        changed: Callable[[str], None] = lambda server_id: None,
    ) -> None:
        """`longest_s`: the longest time for a call, None without a limit. `changed`: hears of a server that comes up, ends or says something while it starts."""
        self.config_path = Path(config_path)
        self.workspace_root = Path(workspace_root)
        self.guardrails = guardrails
        self.auto_persist = bool(auto_persist)
        self.longest_s = longest_s
        self._changed = changed
        self._lock = threading.RLock()
        self._closed = False
        self._servers: dict[str, dict[str, Any]] = self._load() or {}
        self._conns: dict[str, _Connection] = {}
        self._tools_by_server: dict[str, list[dict[str, Any]]] = {}
        self._status: dict[str, dict[str, Any]] = {}  # of those that are not off
        self._up: dict[str, threading.Event] = {}  # set when the last start of a server is over, well or not

    # --- the file: which servers there are and what the person has chosen for them ---

    def _load(self) -> Optional[dict[str, dict[str, Any]]]:
        """The servers in the file. None: there is none, or it cannot be read."""
        try:
            raw = json.loads(self.config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        items = raw.get("servers") if isinstance(raw, dict) else None
        return {str(i["id"]).strip().lower(): dict(i) for i in items if isinstance(i, dict) and i.get("id")} if isinstance(items, list) else None

    def _alter(self, sid: str, alter: Callable[[Optional[dict[str, Any]]], Optional[dict[str, Any]]]) -> None:
        """Changes the entry of this server only. Another KVDeck on the same folder can have written the others since, so the file is read anew."""
        with self._lock:
            if not self.auto_persist:
                self._put(sid, alter(copy.deepcopy(self._servers.get(sid))))
                return
            with contextlib.suppress(OSError):
                self.config_path.parent.mkdir(parents=True, exist_ok=True)
            with contextlib.ExitStack() as stack:
                with contextlib.suppress(OSError):  # a folder that cannot be written: it holds until KVDeck ends
                    stack.enter_context(alone(self.config_path))
                if (there := self._load()) is not None:  # one that runs here and was removed there stays known here until it is off, and is not written again
                    self._servers = {**{s: c for s, c in self._servers.items() if s in self._conns}, **there}
                self._put(sid, alter(copy.deepcopy(self._servers.get(sid))))
                kept = [c for s, c in self._servers.items() if there is None or s in there or s == sid]
                tmp = self.config_path.with_suffix(f".{os.getpid()}.tmp")
                try:
                    owner_only(tmp)  # headers can hold keys
                    tmp.write_text(json.dumps({"version": 1, "servers": kept}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                    os.replace(tmp, self.config_path)
                except OSError:
                    with contextlib.suppress(OSError):
                        tmp.unlink(missing_ok=True)

    def _put(self, sid: str, entry: Optional[dict[str, Any]]) -> None:
        if entry is None:
            self._servers.pop(sid, None)
        else:
            self._servers[sid] = entry

    def entries(self) -> list[dict[str, Any]]:
        """How the servers are reached, with their keys, for `server_keys`. Never for a page or a model."""
        with self._lock:
            return [{k: s.get(k) for k in ("headers", "env", "url", "command")} for s in self._servers.values()]

    def _known(self, server_id: str) -> str:
        sid = str(server_id or "").strip().lower()
        with self._lock:
            if sid not in self._servers:
                raise KeyError(f"Unknown MCP server: {sid}")
        return sid

    def add_server(
        self,
        *,
        name: str,
        transport: str = "stdio",
        command: Optional[Sequence[str]] = None,
        url: str = "",
        headers: Optional[Mapping[str, str]] = None,
        env: Optional[Mapping[str, str]] = None,
        default_policy: str = FIRST,
        server_id: Optional[str] = None,
        enabled: bool = True,
        project_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """`enabled`: it starts with KVDeck."""
        clean_name = str(name or "").strip()[:80]
        if not clean_name:
            raise ValueError("MCP server name is required")
        tr = str(transport or "stdio").strip().lower()
        if tr not in _VALID_TRANSPORTS:
            raise ValueError(f"transport must be 'stdio' or 'http' (got {transport!r})")
        pol = str(default_policy or FIRST).strip().lower()
        if pol not in _VALID_POLICIES:
            pol = "confirm"
        sid = str(server_id or re.sub(r"[^a-z0-9_-]+", "_", clean_name.lower()).strip("_") or f"mcp_{uuid.uuid4().hex[:6]}")[:48]
        if not _SERVER_ID_RE.match(sid):
            sid = f"mcp_{uuid.uuid4().hex[:6]}"
        if not server_id:  # `My Server` and `My.Server`, or two long names that begin alike: the second does not take the place of the first
            with self._lock:
                there = str((self._servers.get(sid) or {}).get("name") or clean_name)
            if there.lower() != clean_name.lower():
                sid = f"{sid[:35]}_{mark_of(clean_name.lower())}"
        cmd_list = [str(x) for x in (command or []) if str(x).strip()]
        url_str = str(url or "").strip()
        if tr == "stdio" and not cmd_list:
            raise ValueError("stdio MCP server requires a command")
        if tr == "http":
            parsed = urllib.parse.urlparse(url_str)
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                raise ValueError("http MCP server requires a valid http(s) URL")
        cfg = {
            "id": sid,
            "name": clean_name,
            "transport": tr,
            "command": cmd_list,
            "url": url_str,
            "headers": {str(k): str(v) for k, v in (headers or {}).items() if str(k).strip()},
            "env": {str(k): str(v) for k, v in (env or {}).items() if str(k).strip()},
            "default_policy": pol,
            "tool_policies": {},
            "enabled": bool(enabled),
            "project_id": project_id,
            "created_at": round(time.time(), 3),
        }
        self._alter(sid, lambda _: cfg)
        return self._public_server(sid)

    def remove_server(self, server_id: str) -> dict[str, Any]:
        sid = self._known(server_id)
        self.disconnect_server(sid)
        self._alter(sid, lambda _: None)
        return {"ok": True, "removed": sid}

    def set_tool_policy(self, server_id: str, tool_name: str, policy: str, *, asked: str = "") -> dict[str, Any]:
        """The person's choice for one tool, or without a name for all tools of the server; one that was switched off stays off then.
        An empty `policy`: the tool follows its server again. `asked`: it is the answer to a question about this tool, not a choice on the card. Then
        the others that ask each time go on doing so: the question did not show them."""
        sid, tool, pol = self._known(server_id), str(tool_name or ""), str(policy or "").strip().lower()
        if pol not in _VALID_POLICIES and (pol or not tool):
            raise ValueError(f"Invalid policy: {policy!r}")

        def alter(entry: Optional[dict[str, Any]]) -> dict[str, Any]:
            entry = entry or {}
            own = {t: p for t, p in (entry.get("tool_policies") or {}).items() if t != tool and (tool or p == "deny" or asked and p == "confirm" and t != asked)}
            return {**entry, "tool_policies": {**own, **({tool: pol} if tool and pol else {})}, **({} if tool else {"default_policy": pol})}

        self._alter(sid, alter)
        return self._public_server(sid)

    def set_at_start(self, server_id: str, on: bool) -> dict[str, Any]:
        """Whether it starts with KVDeck."""
        sid = self._known(server_id)
        self._alter(sid, lambda entry: {**(entry or {}), "enabled": bool(on)})
        return self._public_server(sid)

    # --- may a tool run? ---

    def choice(self, server_id: str, tool_name: str) -> str:
        """What the person has chosen for this tool, else for its server. A server that is off is off with all its tools."""
        srv = self._servers.get(server_id) or {}
        of_server = str(srv.get("default_policy") or "confirm").strip().lower()
        of_server = of_server if of_server in _VALID_POLICIES else "confirm"
        own = str((srv.get("tool_policies") or {}).get(tool_name) or "").lower()
        return own if own in _VALID_POLICIES and of_server != "deny" else of_server

    def rule(self, server_id: str, tool_name: str) -> str:
        """What the rules file says about it, which counts before the person's choice here: "deny", "confirm" or nothing."""
        return self.guardrails.get_mcp_rule(server_id, tool_name) if self.guardrails is not None else ""

    def effective_tool_policy(self, server_id: str, tool_name: str) -> str:
        """`auto`: it runs, `confirm`: the person is asked, `deny`: it is off."""
        sid, tool = str(server_id or "").strip().lower(), str(tool_name or "").strip()
        rule, choice = self.rule(sid, tool), self.choice(sid, tool)
        if "deny" in (rule, choice):
            return "deny"
        if choice == FIRST:
            choice = "auto" if any(t["raw_name"] == tool and t["reads"] for t in self._tools_by_server.get(sid) or ()) else "confirm"
        return rule or choice

    # --- starting and ending ---

    def connect_at_start(self) -> None:
        """Without waiting: the first question does not wait for a download either."""
        with self._lock:
            wanted = [sid for sid, s in self._servers.items() if s.get("enabled", True) and not s.get("left_off")]
        for sid in wanted:
            self._start(sid)

    def connect_server(self, server_id: str, *, wait_s: Optional[float] = None) -> dict[str, Any]:
        """The person wants it on. `wait_s`: so long this waits for it, None: until it is up or has failed. The start itself has no limit:
        the first one of `npx` or `docker` may download for minutes."""
        sid = self._known(server_id)
        if self._servers[sid].get("left_off"):
            self._alter(sid, lambda entry: {k: v for k, v in (entry or {}).items() if k != "left_off"})
        self._start(sid).wait(wait_s)
        return self._public_server(sid)

    def disconnect_server(self, server_id: str, *, by_person: bool = False) -> dict[str, Any]:
        """`by_person`: then it does not come back with the next start of KVDeck either, until the person connects it."""
        sid = str(server_id or "").strip().lower()
        if by_person and sid in self._servers:
            self._alter(sid, lambda entry: {**(entry or {}), "left_off": True})
        with self._lock:
            conn = self._conns.pop(sid, None)
            up = self._up.pop(sid, None)  # a start that is just under way sees by this that nobody wants it any more
            self._tools_by_server.pop(sid, None)
            self._status.pop(sid, None)
        if up is not None:
            up.set()  # and nobody waits for it any more
        if conn is not None:
            conn.close()
        self._changed(sid)
        return {"ok": True, "server_id": sid, "connected": False}

    def close_all(self) -> None:
        """All at the same time: one that does not want to end holds up no other."""
        with self._lock:
            ending = [threading.Thread(target=self.disconnect_server, args=(sid,), daemon=True) for sid in {*self._conns, *self._up}]
        for thread in ending:
            thread.start()
        for thread in ending:
            thread.join()

    def close(self) -> None:
        with self._lock:
            self._closed = True
        self.close_all()

    def _start(self, sid: str, only_dead: bool = False) -> threading.Event:
        """A later start takes the place of an earlier one and ends its program. `only_dead`: not if somebody else has begun one."""
        up = threading.Event()
        with self._lock:
            if only_dead and (self._status.get(sid) or {}).get("state") != "dead":
                return self._up.get(sid) or up
            old, before = self._conns.pop(sid, None), self._up.get(sid)
            self._up[sid], self._status[sid] = up, {"state": "starting"}
            self._tools_by_server.pop(sid, None)
        if before is not None:
            before.set()  # whoever waits for that one looks again
        if old is not None:
            old.close()
        with self._lock:  # a program is started and noted in one go, so none is there that nobody knows
            srv = self._servers.get(sid)
            if self._closed or srv is None or self._up.get(sid) is not up:
                up.set()
                return up
            try:
                conn: Optional[_Connection] = self._open(sid, srv)
                self._conns[sid] = conn
            except (OSError, ValueError) as exc:
                conn, self._status[sid] = None, {"state": "failed", "error": str(exc)}
        self._changed(sid)
        if conn is None:
            up.set()
        else:
            threading.Thread(target=self._greet, args=(sid, conn, up), name="mcp-start", daemon=True).start()
        return up

    def _open(self, sid: str, srv: Mapping[str, Any]) -> _Connection:
        if srv.get("transport") == "http":
            return _HttpMCPConnection(str(srv.get("url") or ""), headers=srv.get("headers"))
        ref: list[_Connection] = []
        conn = _StdioMCPConnection(srv.get("command") or [], cwd=self.workspace_root, env=_scrubbed_mcp_env(self.workspace_root, srv.get("env")), on_end=lambda: self._ended(sid, ref))
        ref.append(conn)
        return conn

    def _greet(self, sid: str, conn: _Connection, up: threading.Event) -> None:
        told = [""]

        def meanwhile() -> None:
            if (words := conn.last_words()) != told[0]:
                told[0] = words
                self._changed(sid)

        limit = self.longest_s() if isinstance(conn, _HttpMCPConnection) else None  # an address downloads nothing first, so it has the time of a call
        tools: list[dict[str, Any]] = []
        try:
            info = conn.greet(limit, meanwhile)
            tools = [self._tool(sid, t) for t in conn.tools(limit)]
            status = {"state": "on", "server_info": info.get("serverInfo")}
        except TimeoutError:
            status = {"state": "failed", "error": f"It gave no answer within {_how_long(limit or 0)}."}
        except Exception as exc:
            status = {"state": "failed", "error": str(exc) or "It did not come up."}
        if status["state"] == "failed":
            conn.close()
        with self._lock:
            if mine := self._conns.get(sid) is conn:
                if status["state"] == "failed":
                    self._conns.pop(sid)
                elif conn.ended.is_set():
                    status = {**status, "state": "dead"}
                self._status[sid], self._tools_by_server[sid] = status, tools
        if status["state"] == "dead":
            self._ended(sid, [conn])
        up.set()
        if mine:
            self._changed(sid)

    def _ended(self, sid: str, ref: Sequence[_Connection]) -> None:
        """Its output has ended. While it starts, whoever greets it notices."""
        with self._lock:
            conn = self._conns.get(sid)
            if not ref or conn is not ref[0] or self._status[sid]["state"] == "starting":
                return
            self._status[sid]["state"] = "dead"  # its tools stay known: the next call starts it
        words = conn.last_words()
        conn.close()  # what it had started can still be there
        with self._lock:
            if self._conns.get(sid) is conn:
                self._status[sid]["error"] = words
        self._changed(sid)

    def _tool(self, sid: str, t: Mapping[str, Any]) -> dict[str, Any]:
        name, marks = str(t["name"]).strip(), t.get("annotations")
        return {
            "server_id": sid,
            "server_name": self.name(sid),
            "raw_name": name,
            "qualified_name": f"mcp.{sid}.{name}",
            "description": str(t.get("description") or "").strip(),
            "input_schema": copy.deepcopy(dict(t.get("inputSchema") or {"type": "object", "properties": {}})),
            "reads": isinstance(marks, Mapping) and marks.get("readOnlyHint") is True,
        }

    # --- a call ---

    def name(self, server_id: str) -> str:
        return str((self._servers.get(server_id) or {}).get("name") or server_id)

    def is_starting(self, server_id: str) -> bool:
        return (self._status.get(server_id) or {}).get("state") == "starting"

    def why_not(self, server_id: str, timeout: Optional[float] = None) -> str:
        """Before anybody is asked: why no tool of this server can run now, or nothing. One that has ended is started once more, one that starts is waited for."""
        sid = str(server_id or "").strip().lower()
        if self._closed or sid not in self._servers:
            return f"There is no connected server {sid!r}."
        limit = self.longest_s() if timeout is None else timeout
        if (self._status.get(sid) or {}).get("state") == "dead":
            self._start(sid, only_dead=True)
        until = None if limit is None else time.monotonic() + limit
        while self.is_starting(sid) and (up := self._up.get(sid)) is not None and not up.is_set() and (left := 3600.0 if until is None else until - time.monotonic()) > 0:
            stopping.wait(up, left)  # a later start can take its place: then this waits for that one
            if stopping.stopped():
                raise stopping.Stopped
        now = dict(self._status.get(sid) or {})
        if now.get("state") == "on":
            return ""
        if now.get("state") == "starting":
            return f"{self.name(sid)} is still starting, so nothing was run."
        why = f" {now['error']}" if now.get("error") else ""
        return f"{self.name(sid)} is not running, so nothing was run.{why}" if now else f"{self.name(sid)} is not connected, so nothing was run. The person can connect it in KVDeck."

    def call_tool(self, server_id: str, tool_name: str, arguments: Optional[Mapping[str, Any]] = None, *, timeout: Optional[float] = None) -> dict[str, Any]:
        """Runs it, without a question. It is sent once: a call whose end is not known is never repeated here."""
        sid, tool = str(server_id or "").strip().lower(), str(tool_name or "").strip()
        out: dict[str, Any] = {"ok": False, "tool": f"mcp.{sid}.{tool}", "server_id": sid, "mutated_paths": []}
        if self.effective_tool_policy(sid, tool) == "deny":
            return {**out, "denied": True, "error": f"{tool} of {self.name(sid)} is switched off."}
        with self._lock:
            conn = self._conns.get(sid)
            reads = any(t["raw_name"] == tool and t["reads"] for t in self._tools_by_server.get(sid) or ())
        if conn is None or not conn.is_alive():
            return {**out, "error": f"{self.name(sid)} is not running, so nothing was run."}
        limit, t0 = self.longest_s() if timeout is None else timeout, time.perf_counter()
        unknown = "" if reads else f" It is not known whether {tool} was done. Look before you call it again."
        try:
            result = conn.request("tools/call", {"name": tool, "arguments": dict(arguments or {})}, timeout=limit)
        except stopping.Stopped:
            raise
        except TimeoutError:
            out.update(error=f"{self.name(sid)} gave no answer within {_how_long(limit or 0)}.{unknown}", timed_out=True)
        except NotRunning as exc:
            out["error"] = f"{self.name(sid)} is not running, so nothing was run. {exc}"
        except NoAnswer as exc:
            out["error"] = f"{self.name(sid)} ended before it answered.{unknown}\n{exc}".rstrip()
        except SaidNo as exc:
            said = f"{exc}{unknown if isinstance(exc, GatewaySaidNo) else ''}"
            out.update(error=said, raw_text=said, summary=said[:200])
        else:
            text = text_of(result)
            out.update(ok=not result.get("isError"), raw_text=text, summary=text[:200], **({"error": text} if result.get("isError") else {}))
        return {**out, "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2)}

    # --- for the page and the registry ---

    def list_all_tools(self) -> list[dict[str, Any]]:
        with self._lock:
            tools = copy.deepcopy([t for its in self._tools_by_server.values() for t in its])
        return [{**t, "policy": self.effective_tool_policy(t["server_id"], t["raw_name"])} for t in tools]

    def _without_keys(self, srv: Mapping[str, Any]) -> Callable[[Any], Any]:
        """For the card: agents that use the page read it too, and whoever looks at the screen."""
        from kvlink.studio import server_keys

        if self.guardrails is None or not self.guardrails.switches.on("hide_secret_files"):
            return lambda said: said
        return server_keys.of_servers([srv]).in_texts

    def _public_server(self, sid: str) -> dict[str, Any]:
        with self._lock:
            srv = copy.deepcopy(self._servers.get(sid) or {})
            status, conn = dict(self._status.get(sid) or {"state": "off"}), self._conns.get(sid)
            tools = copy.deepcopy(self._tools_by_server.get(sid) or [])
        own, clean = srv.get("tool_policies") or {}, self._without_keys(srv)
        for t in tools:
            t.update(policy=self.effective_tool_policy(sid, t["raw_name"]), choice=own.get(t["raw_name"]) or "", rule=self.rule(sid, t["raw_name"]))
        return {
            "id": sid,
            "name": srv.get("name", sid),
            "transport": srv.get("transport", "stdio"),
            "command": clean(srv.get("command") or []),
            "url": clean(srv.get("url") or ""),
            "header_keys": list((srv.get("headers") or {}).keys()),  # never what stands in them
            "default_policy": srv.get("default_policy", "confirm"),
            "enabled": bool(srv.get("enabled", True)),
            "left_off": bool(srv.get("left_off")),
            "project_id": srv.get("project_id"),
            "state": status["state"],
            "connected": status["state"] == "on",
            "error": clean(status.get("error")),
            "says": clean(conn.last_words()) if conn is not None and status["state"] == "starting" else "",
            "tool_count": len(tools),
            "tools": tools,
            "server_info": status.get("server_info"),
        }

    def list_servers(self) -> list[dict[str, Any]]:
        with self._lock:
            sids = list(self._servers.keys())
        return [self._public_server(sid) for sid in sids]

"""Pure-Stdlib External MCP Client Manager (Stdio + Streamable HTTP JSON-RPC 2.0).

Allows KVLink Studio's unified agent loop to connect to external MCP servers
(stdio subprocesses or Streamable HTTP JSON-RPC endpoints), discover their tools
progressively (compact directory in T0; full schemas hydrated to T3 on demand),
and gate every invocation strictly through Studio Layer-1 Guardrails (`mcp_policy`)
and Shell-Chrome approvals (`#approval-chrome`).
"""
from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from kvlink import __version__
from kvlink.studio.cut_note import cut_at_line
from kvlink.studio.part_ids import mark_of

MCP_CLIENT_PROTOCOL_VERSION = "2025-03-26"
_SERVER_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
_VALID_TRANSPORTS = frozenset({"stdio", "http"})
_VALID_POLICIES = frozenset({"auto", "confirm", "deny"})
_POLICY_RANK = {"auto": 0, "confirm": 1, "deny": 2}


def _tighter_policy(a: str, b: str) -> str:
    ca = a if a in _POLICY_RANK else "confirm"
    cb = b if b in _POLICY_RANK else "confirm"
    return ca if _POLICY_RANK[ca] >= _POLICY_RANK[cb] else cb


def _scrubbed_mcp_env(extra_env: Optional[Mapping[str, str]] = None) -> dict[str, str]:
    base = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", ""),
        "LANG": os.environ.get("LANG", "C.UTF-8"),
        "OMP_NUM_THREADS": "8",
        "OPENBLAS_NUM_THREADS": "8",
        "MKL_NUM_THREADS": "8",
    }
    for k, v in (extra_env or {}).items():
        ks = str(k or "").strip()
        if ks and not ks.startswith(("LD_", "DYLD_")):
            base[ks] = str(v)
    return base


class _StdioMCPConnection:
    """Line-delimited JSON-RPC 2.0 MCP client over stdio subprocess."""

    def __init__(self, command: Sequence[str], *, cwd: Path, env: Mapping[str, str]) -> None:
        self.command = [str(x) for x in command if str(x).strip()]
        if not self.command:
            raise ValueError("stdio MCP server requires non-empty command list")
        self.cwd = cwd
        self.env = dict(env)
        self._lock = threading.RLock()
        self._req_id = 0
        self._proc = subprocess.Popen(
            self.command,
            cwd=str(self.cwd),
            env=self.env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            start_new_session=True,
        )

    def is_alive(self) -> bool:
        return self._proc.poll() is None

    def request(self, method: str, params: Optional[dict[str, Any]] = None, *, timeout: float = 15.0) -> dict[str, Any]:
        with self._lock:
            if not self.is_alive() or self._proc.stdin is None or self._proc.stdout is None:
                raise RuntimeError("MCP stdio subprocess is not running")
            self._req_id += 1
            rid = self._req_id
            payload: dict[str, Any] = {"jsonrpc": "2.0", "id": rid, "method": method}
            if params is not None:
                payload["params"] = params
            self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()

            result_box: dict[str, Any] = {}
            err_box: list[BaseException] = []

            def _reader() -> None:
                try:
                    assert self._proc.stdout is not None
                    while True:
                        line = self._proc.stdout.readline()
                        if not line:
                            err_box.append(RuntimeError("MCP stdio EOF"))
                            return
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            msg = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(msg, dict) and msg.get("id") == rid:
                            result_box["msg"] = msg
                            return
                except BaseException as exc:  # pragma: no cover
                    err_box.append(exc)

            t = threading.Thread(target=_reader, daemon=True)
            t.start()
            t.join(timeout=max(0.5, float(timeout)))
            if t.is_alive():
                raise TimeoutError(f"MCP stdio request '{method}' timed out after {timeout}s")
            if err_box:
                raise err_box[0]
            msg = result_box.get("msg") or {}
            if "error" in msg and msg["error"]:
                err = msg["error"]
                raise RuntimeError(f"MCP error {err.get('code')}: {err.get('message')}")
            return dict(msg.get("result") or {})

    def notify(self, method: str, params: Optional[dict[str, Any]] = None) -> None:
        with self._lock:
            if not self.is_alive() or self._proc.stdin is None:
                return
            payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
            if params is not None:
                payload["params"] = params
            try:
                self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
                self._proc.stdin.flush()
            except OSError:
                pass

    def close(self) -> None:
        with self._lock:
            try:
                if self._proc.poll() is None:
                    self._proc.terminate()
                    try:
                        self._proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        self._proc.kill()
            except Exception:
                pass
            for pipe in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                try:
                    if pipe is not None:
                        pipe.close()
                except Exception:
                    pass


class _HttpMCPConnection:
    """Streamable HTTP JSON-RPC 2.0 MCP client (pure urllib)."""

    def __init__(self, url: str, *, headers: Optional[Mapping[str, str]] = None) -> None:
        parsed = urllib.parse.urlparse(str(url or "").strip())
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"Invalid MCP HTTP URL: {url!r}")
        self.url = parsed.geturl()
        self.headers = {str(k): str(v) for k, v in (headers or {}).items() if str(k).strip()}
        self.session_id: Optional[str] = None
        self._lock = threading.RLock()
        self._req_id = 0

    def is_alive(self) -> bool:
        return True

    def request(self, method: str, params: Optional[dict[str, Any]] = None, *, timeout: float = 15.0) -> dict[str, Any]:
        with self._lock:
            self._req_id += 1
            rid = self._req_id
            payload: dict[str, Any] = {"jsonrpc": "2.0", "id": rid, "method": method}
            if params is not None:
                payload["params"] = params
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            hdrs = {
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
                **self.headers,
            }
            if self.session_id:
                hdrs["Mcp-Session-Id"] = self.session_id
            req = urllib.request.Request(self.url, data=raw, headers=hdrs, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=max(1.0, float(timeout))) as resp:
                    sid = resp.headers.get("Mcp-Session-Id")
                    if sid:
                        self.session_id = sid.strip()
                    body = resp.read().decode("utf-8", errors="replace").strip()
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:300]
                raise RuntimeError(f"MCP HTTP {exc.code}: {detail}") from exc
            except urllib.error.URLError as exc:
                raise RuntimeError(f"MCP HTTP unreachable: {exc.reason}") from exc

            # Handle JSON or simple SSE `data: {...}` Streamable HTTP replies
            msg: dict[str, Any] = {}
            if body.startswith("{"):
                msg = json.loads(body)
            else:
                for line in body.splitlines():
                    if line.startswith("data:"):
                        chunk = line[5:].strip()
                        if chunk.startswith("{"):
                            cand = json.loads(chunk)
                            if isinstance(cand, dict) and (cand.get("id") == rid or "result" in cand or "error" in cand):
                                msg = cand
            if "error" in msg and msg["error"]:
                err = msg["error"]
                raise RuntimeError(f"MCP error {err.get('code')}: {err.get('message')}")
            return dict(msg.get("result") or {})

    def notify(self, method: str, params: Optional[dict[str, Any]] = None) -> None:
        try:
            payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
            if params is not None:
                payload["params"] = params
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            hdrs = {"Content-Type": "application/json", **self.headers}
            if self.session_id:
                hdrs["Mcp-Session-Id"] = self.session_id
            req = urllib.request.Request(self.url, data=raw, headers=hdrs, method="POST")
            with urllib.request.urlopen(req, timeout=5.0):
                pass
        except Exception:
            pass

    def close(self) -> None:
        self.session_id = None


class StudioMCPClientManager:
    """Manages external MCP server configs, live connections, tool catalogs, and guardrail policy."""

    def __init__(
        self,
        *,
        config_path: Path,
        workspace_root: Path,
        guardrails: Any = None,
        auto_persist: bool = True,
    ) -> None:
        self.config_path = Path(config_path)
        self.workspace_root = Path(workspace_root)
        self.guardrails = guardrails
        self.auto_persist = bool(auto_persist)
        self._lock = threading.RLock()
        self._servers: dict[str, dict[str, Any]] = {}
        self._conns: dict[str, _StdioMCPConnection | _HttpMCPConnection] = {}
        self._tools_by_server: dict[str, list[dict[str, Any]]] = {}
        self._status_by_server: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.config_path.exists():
            return
        try:
            raw = json.loads(self.config_path.read_text(encoding="utf-8"))
            items = raw.get("servers") if isinstance(raw, dict) else []
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict) and item.get("id"):
                        sid = str(item["id"]).strip().lower()
                        self._servers[sid] = dict(item)
                        self._status_by_server.setdefault(sid, {"connected": False, "error": None, "tool_count": 0})
        except Exception:
            pass

    def _save(self) -> None:
        if not self.auto_persist:
            return
        try:
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.config_path.with_suffix(".json.tmp")
            payload = {"version": 1, "servers": list(self._servers.values())}
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(tmp, self.config_path)
        except OSError:
            pass

    def effective_tool_policy(self, server_id: str, tool_name: str) -> str:
        """Merge Studio Layer-1 Guardrails `mcp_policy` (tighten-only floor) with server/tool policy."""
        sid = str(server_id or "").strip().lower()
        tname = str(tool_name or "").strip()
        srv = self._servers.get(sid) or {}
        srv_pol = str(srv.get("default_policy") or "confirm").strip().lower()
        if srv_pol not in _VALID_POLICIES:
            srv_pol = "confirm"
        per_tool = (srv.get("tool_policies") or {}).get(tname)
        eff = _tighter_policy(srv_pol, str(per_tool).lower()) if per_tool in _VALID_POLICIES else srv_pol

        # Enforce guardrails.py mcp_policy floor (never weaker than user floor!)
        if self.guardrails is not None:
            try:
                pol = getattr(self.guardrails, "_policy", {}) or {}
                flr = getattr(self.guardrails, "_floor", {}) or {}
                for src in (flr, pol):
                    mp = src.get("mcp_policy") if isinstance(src, Mapping) else None
                    if not isinstance(mp, Mapping):
                        continue
                    allowed_auto = set(str(x) for x in (mp.get("allowed_auto_tools") or []))
                    denied = set(str(x) for x in (mp.get("deny_tools") or []))
                    if tname in denied or f"mcp.{sid}.{tname}" in denied:
                        return "deny"
                    default_mode = str(mp.get("default_tool_mode") or "confirm").strip().lower()
                    if tname not in allowed_auto and f"mcp.{sid}.{tname}" not in allowed_auto:
                        eff = _tighter_policy(eff, default_mode)
            except Exception:
                eff = _tighter_policy(eff, "confirm")
        return eff

    def add_server(
        self,
        *,
        name: str,
        transport: str = "stdio",
        command: Optional[Sequence[str]] = None,
        url: str = "",
        headers: Optional[Mapping[str, str]] = None,
        env: Optional[Mapping[str, str]] = None,
        default_policy: str = "confirm",
        server_id: Optional[str] = None,
        enabled: bool = True,
        project_id: Optional[str] = None,
    ) -> dict[str, Any]:
        clean_name = str(name or "").strip()[:80]
        if not clean_name:
            raise ValueError("MCP server name is required")
        tr = str(transport or "stdio").strip().lower()
        if tr not in _VALID_TRANSPORTS:
            raise ValueError(f"transport must be 'stdio' or 'http' (got {transport!r})")
        pol = str(default_policy or "confirm").strip().lower()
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
        with self._lock:
            self._servers[sid] = cfg
            self._status_by_server.setdefault(sid, {"connected": False, "error": None, "tool_count": 0})
            self._save()
        return self._public_server(sid)

    def remove_server(self, server_id: str) -> dict[str, Any]:
        sid = str(server_id or "").strip().lower()
        self.disconnect_server(sid)
        with self._lock:
            existed = self._servers.pop(sid, None)
            self._tools_by_server.pop(sid, None)
            self._status_by_server.pop(sid, None)
            self._save()
        if not existed:
            raise KeyError(f"Unknown MCP server: {sid}")
        return {"ok": True, "removed": sid}

    def set_tool_policy(self, server_id: str, tool_name: str, policy: str) -> dict[str, Any]:
        sid = str(server_id or "").strip().lower()
        pol = str(policy or "confirm").strip().lower()
        if pol not in _VALID_POLICIES:
            raise ValueError(f"Invalid policy: {policy!r}")
        with self._lock:
            srv = self._servers.get(sid)
            if not srv:
                raise KeyError(f"Unknown MCP server: {sid}")
            srv.setdefault("tool_policies", {})[str(tool_name)] = pol
            self._save()
        return self._public_server(sid)

    def connect_server(self, server_id: str, *, timeout: float = 15.0) -> dict[str, Any]:
        sid = str(server_id or "").strip().lower()
        with self._lock:
            srv = copy.deepcopy(self._servers.get(sid))
        if not srv:
            raise KeyError(f"Unknown MCP server: {sid}")
        self.disconnect_server(sid)
        try:
            conn: _StdioMCPConnection | _HttpMCPConnection
            if srv["transport"] == "stdio":
                conn = _StdioMCPConnection(
                    srv["command"],
                    cwd=self.workspace_root,
                    env=_scrubbed_mcp_env(srv.get("env")),
                )
            else:
                conn = _HttpMCPConnection(srv["url"], headers=srv.get("headers"))

            init_res = conn.request(
                "initialize",
                {
                    "protocolVersion": MCP_CLIENT_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "kvlink-studio", "version": __version__},
                },
                timeout=timeout,
            )
            conn.notify("notifications/initialized", {})
            tools_res = conn.request("tools/list", {}, timeout=timeout)
            raw_tools = tools_res.get("tools") if isinstance(tools_res, dict) else []
            parsed_tools: list[dict[str, Any]] = []
            for t in raw_tools or []:
                if not isinstance(t, Mapping) or not t.get("name"):
                    continue
                tname = str(t["name"]).strip()
                parsed_tools.append({
                    "server_id": sid,
                    "server_name": srv["name"],
                    "raw_name": tname,
                    "qualified_name": f"mcp.{sid}.{tname}",
                    "description": str(t.get("description") or "").strip(),
                    "input_schema": copy.deepcopy(dict(t.get("inputSchema") or {"type": "object", "properties": {}})),
                    "policy": self.effective_tool_policy(sid, tname),
                })
            with self._lock:
                self._conns[sid] = conn
                self._tools_by_server[sid] = parsed_tools
                self._status_by_server[sid] = {
                    "connected": True,
                    "error": None,
                    "tool_count": len(parsed_tools),
                    "server_info": init_res.get("serverInfo") if isinstance(init_res, dict) else None,
                    "connected_at": round(time.time(), 3),
                }
            return self._public_server(sid)
        except Exception as exc:
            with self._lock:
                self._status_by_server[sid] = {
                    "connected": False,
                    "error": str(exc),
                    "tool_count": 0,
                }
            return self._public_server(sid)

    def disconnect_server(self, server_id: str) -> dict[str, Any]:
        sid = str(server_id or "").strip().lower()
        with self._lock:
            conn = self._conns.pop(sid, None)
            self._tools_by_server.pop(sid, None)
            if sid in self._status_by_server:
                self._status_by_server[sid] = {"connected": False, "error": None, "tool_count": 0}
        if conn is not None:
            conn.close()
        return {"ok": True, "server_id": sid, "connected": False}

    def close_all(self) -> None:
        with self._lock:
            sids = list(self._conns.keys())
        for sid in sids:
            self.disconnect_server(sid)

    def call_tool(
        self,
        server_id: str,
        tool_name: str,
        arguments: Optional[Mapping[str, Any]] = None,
        *,
        timeout: float = 20.0,
    ) -> dict[str, Any]:
        sid = str(server_id or "").strip().lower()
        tname = str(tool_name or "").strip()
        policy = self.effective_tool_policy(sid, tname)
        if policy == "deny":
            return {
                "ok": False,
                "tool": f"mcp.{sid}.{tname}",
                "denied": True,
                "error": f"MCP tool mcp.{sid}.{tname} denied by Studio guardrails",
            }
        with self._lock:
            conn = self._conns.get(sid)
        if conn is None or not conn.is_alive():
            return {
                "ok": False,
                "tool": f"mcp.{sid}.{tname}",
                "error": f"MCP server '{sid}' is not connected",
            }
        t0 = time.perf_counter()
        try:
            res = conn.request(
                "tools/call",
                {"name": tname, "arguments": dict(arguments or {})},
                timeout=timeout,
            )
            dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            # Extract readable text from MCP content array
            blocks = res.get("content") if isinstance(res, dict) else None
            texts: list[str] = []
            if isinstance(blocks, list):
                for blk in blocks:
                    if isinstance(blk, Mapping) and blk.get("type") == "text":
                        texts.append(str(blk.get("text") or ""))
                    elif isinstance(blk, Mapping):
                        texts.append(json.dumps(blk, ensure_ascii=False))
            raw_text = "\n".join(texts).strip() if texts else json.dumps(res, ensure_ascii=False)
            is_err = bool(isinstance(res, dict) and res.get("isError"))
            return {
                "ok": not is_err,
                "tool": f"mcp.{sid}.{tname}",
                "server_id": sid,
                "duration_ms": dur_ms,
                "raw_text": cut_at_line(raw_text, 16_000, of="this result"),
                "summary": raw_text[:200],
                "result": res,
                "mutated_paths": [],
            }
        except Exception as exc:
            return {
                "ok": False,
                "tool": f"mcp.{sid}.{tname}",
                "server_id": sid,
                "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "error": str(exc),
                "mutated_paths": [],
            }

    def list_all_tools(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        with self._lock:
            for sid, tools in self._tools_by_server.items():
                for t in tools:
                    item = copy.deepcopy(t)
                    item["policy"] = self.effective_tool_policy(sid, t["raw_name"])
                    out.append(item)
        return out

    def _public_server(self, sid: str) -> dict[str, Any]:
        with self._lock:
            srv = copy.deepcopy(self._servers.get(sid) or {})
            st = copy.deepcopy(self._status_by_server.get(sid) or {"connected": False, "error": None, "tool_count": 0})
            tools = copy.deepcopy(self._tools_by_server.get(sid) or [])
        for t in tools:
            t["policy"] = self.effective_tool_policy(sid, t["raw_name"])
        # Never leak secret header values back to UI
        safe_headers = {k: "***" for k in (srv.get("headers") or {}).keys()}
        return {
            "id": sid,
            "name": srv.get("name", sid),
            "transport": srv.get("transport", "stdio"),
            "command": srv.get("command") or [],
            "url": srv.get("url") or "",
            "header_keys": list(safe_headers.keys()),
            "default_policy": srv.get("default_policy", "confirm"),
            "enabled": bool(srv.get("enabled", True)),
            "project_id": srv.get("project_id"),
            "connected": bool(st.get("connected")),
            "error": st.get("error"),
            "tool_count": len(tools),
            "tools": tools,
            "server_info": st.get("server_info"),
        }

    def list_servers(self) -> list[dict[str, Any]]:
        with self._lock:
            sids = list(self._servers.keys())
        return [self._public_server(sid) for sid in sids]

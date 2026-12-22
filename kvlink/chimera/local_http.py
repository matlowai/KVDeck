"""One kept-open JSON connection to a service on this network.

The voice service answers in two small writes. With the usual settings our side waits about
40 ms before confirming the first one, so every call costs 40 ms extra. Confirming at once
(TCP_QUICKACK, Linux only) removes that wait.
"""
from __future__ import annotations

import http.client
import json
import socket
import threading
import urllib.parse
from typing import Any, Mapping, Optional


class LocalJsonClient:
    """POST JSON over one reused connection. Safe to share between threads; calls take turns."""

    def __init__(self, url: str, *, timeout_s: float = 5.0) -> None:
        u = urllib.parse.urlsplit(str(url))
        if u.scheme != "http" or not u.hostname:
            raise ValueError(f"LocalJsonClient needs a plain http URL, got {url!r}")
        self.url = str(url)
        self._addr = (u.hostname, u.port or 80)
        self._path = (u.path or "/") + (f"?{u.query}" if u.query else "")
        self._timeout_s = float(timeout_s)
        self._lock = threading.Lock()
        self._sock: Optional[socket.socket] = None

    @staticmethod
    def _hurry(sock: socket.socket) -> None:
        if hasattr(socket, "TCP_QUICKACK"):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_QUICKACK, 1)

    def _open(self) -> socket.socket:
        sock = socket.create_connection(self._addr, timeout=self._timeout_s)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return sock

    def close(self) -> None:
        with self._lock:
            self._drop()

    def _drop(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None

    def post(self, body: Mapping[str, Any]) -> Any:
        """Return the parsed reply. Raises OSError or ValueError."""
        status, reply = self.exchange(body)
        if status != 200:
            raise ValueError(f"HTTP {status} from {self.url}: {str(reply)[:200]}")
        return reply

    def exchange(self, body: Mapping[str, Any]) -> tuple[int, Any]:
        """Return (HTTP status, parsed reply). Never sends a request twice unless the kept-open
        connection had already been closed by the other side before any reply."""
        data = json.dumps(body).encode("utf-8")
        head = (
            f"POST {self._path} HTTP/1.1\r\nHost: {self._addr[0]}:{self._addr[1]}\r\n"
            f"Content-Type: application/json\r\nAccept: application/json\r\nContent-Length: {len(data)}\r\n\r\n"
        ).encode("ascii")
        with self._lock:
            while True:
                reused = self._sock is not None
                try:
                    if self._sock is None:
                        self._sock = self._open()
                    self._hurry(self._sock)
                    self._sock.sendall(head + data)
                    self._hurry(self._sock)
                    resp = http.client.HTTPResponse(self._sock, method="POST")
                    resp.begin()
                    self._hurry(self._sock)
                    raw = resp.read()
                    if resp.will_close:
                        self._drop()
                    text = raw.decode("utf-8", errors="replace")
                    try:
                        return resp.status, json.loads(text or "{}")
                    except ValueError:
                        if resp.status == 200:
                            raise
                        return resp.status, {"ok": False, "error": text}
                except (http.client.RemoteDisconnected, ConnectionResetError, BrokenPipeError):
                    self._drop()
                    if not reused:
                        raise
                except (OSError, http.client.HTTPException):
                    self._drop()
                    raise

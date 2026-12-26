"""Many agents knock at the same moment. With Python's own line of 5 the system lets the others try again after a second."""
from __future__ import annotations

import ast
import socket
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import kvlink
from kvlink.chimera.chimerad import _ChimeraHTTPServer
from kvlink.studio.server import StudioHTTPServer
from kvlink.web_server import WebServer


def test_forty_can_wait_before_the_first_is_taken() -> None:
    server, callers = WebServer(("127.0.0.1", 0), BaseHTTPRequestHandler), []
    try:
        for _ in range(40):  # nobody takes them: this is the moment in which they all knock
            callers.append(socket.create_connection(server.server_address, timeout=20))
    finally:
        [c.close() for c in callers]
        server.server_close()
    assert len(callers) == 40


def test_every_web_server_of_kvdeck_has_this_line() -> None:
    assert issubclass(StudioHTTPServer, WebServer) and issubclass(_ChimeraHTTPServer, WebServer)
    root = Path(kvlink.__file__).parent
    own = [
        f"{p.relative_to(root)}:{n.lineno}"
        for p in root.rglob("*.py") if p.name != "web_server.py"
        for n in ast.walk(ast.parse(p.read_text(encoding="utf-8")))
        if isinstance(n, (ast.Name, ast.Attribute, ast.alias)) and (getattr(n, "id", "") or getattr(n, "attr", "") or getattr(n, "name", "")) in ("ThreadingHTTPServer", "HTTPServer")
    ]
    assert not own, "these start from Python's server, with a line of 5"

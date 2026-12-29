"""The web server that every part of KVDeck starts from."""
from __future__ import annotations

import socket
from http.server import ThreadingHTTPServer
from typing import Any


class WebServer(ThreadingHTTPServer):
    """Python lets 5 connections wait to be taken. When eight agents ask at the same moment the system turns some away without a word, and
    each of these tries again after a whole second. A connection that waits costs nothing, so there may be many; the system has its own
    upper limit (`net.core.somaxconn`)."""

    request_queue_size = 1024

    def __init__(self, server_address: tuple[str, int], *args: Any, **kwargs: Any) -> None:
        if ":" in server_address[0]:  # an IPv6 number such as ::1. Python opens a line for IPv4 unless it is told
            self.address_family = socket.AF_INET6
        super().__init__(server_address, *args, **kwargs)

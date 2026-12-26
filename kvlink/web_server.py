"""The web server that every part of KVDeck starts from."""
from __future__ import annotations

from http.server import ThreadingHTTPServer


class WebServer(ThreadingHTTPServer):
    """Python lets 5 connections wait to be taken. When eight agents ask at the same moment the system turns some away without a word, and
    each of these tries again after a whole second. A connection that waits costs nothing, so there may be many; the system has its own
    upper limit (`net.core.somaxconn`)."""

    request_queue_size = 1024

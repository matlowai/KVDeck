"""What a person reads who opens the page under a name or a port that KVDeck does not answer to, as from a phone.

Only words: whether a request is let in is decided in `Guardrails.verify_host_header`. The option is given ready to copy only for a name that can
belong to the person's own network. For any other name it is not: a strange web page can lead its own name to this computer, and this text would then
ask for just that name to be let in.
"""
from __future__ import annotations

import html
import ipaddress
import re
import urllib.parse

_OWN = re.compile(r"[a-z0-9_-]+|[a-z0-9_.-]+\.(?:local|lan|home|internal|ts\.net|home\.arpa)")


def of_their_own(host: str) -> bool:
    """An address in a home, office or Tailscale network, a name without a dot, or one of the endings for such networks."""
    try:
        at = ipaddress.ip_address(host)
    except ValueError:
        return len(host) <= 253 and bool(_OWN.fullmatch(host))  # so long a name in DNS can be
    return at.is_private or at.is_link_local or at in ipaddress.ip_network("100.64.0.0/10") if at.version == 4 else at.is_private or at.is_link_local


def page(host_header: str, port: int) -> str:
    """The page as HTML. `port`: the one on which KVDeck runs."""
    try:
        asked = urllib.parse.urlsplit(f"http://{host_header}")
        host, at = (asked.hostname or "").lower(), asked.port
    except ValueError:
        host, at = "", None
    shown = html.escape(host_header[:200])
    if host in ("127.0.0.1", "localhost", "::1") and at not in (None, port):
        head = "KVDeck runs on another port"
        body = (f"<p>You opened <code>{shown}</code>, but KVDeck runs on port {port}. Open <code>http://127.0.0.1:{port}</code>.</p>"
                f"<p>Through a tunnel, use the same port on both sides: <code>ssh -L {port}:127.0.0.1:{port} YOUR-COMPUTER</code></p>")
    else:
        head = "KVDeck does not answer under this address yet"
        how = (f"<p>Is this your own computer? Then start KVDeck again with this option added:</p><pre>--allow-host {html.escape(host)}</pre>" if host and of_their_own(host) else
               f"<p>Only if <code>{shown}</code> is a name of your own computer: start KVDeck again and add <code>--allow-host</code> with that name. "
               "If you came here by a link, close this page.</p>")
        body = (f"<p>You opened <code>{shown}</code>.</p>{how}<p>Everybody who can open that address can then use KVDeck as you, with your files. "
                "It asks for this so that a strange web page cannot reach your KVDeck through a name of its own.</p>")
    return ('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>' + head + "</title>"
            "<style>body{font:17px/1.5 system-ui,sans-serif;max-width:34em;margin:12vh auto;padding:0 20px;background:#131316;color:#e8e8ea}code,pre{background:#26262b;border-radius:6px;padding:2px 6px;"
            "overflow-wrap:anywhere;white-space:pre-wrap}pre{padding:12px}</style>"
            f"<h1 style=\"font-size:1.4em\">{head}</h1>{body}</html>")

"""The page opened under a name that KVDeck does not answer to: a person reads what to do, and nothing more is let in than before."""
from __future__ import annotations

import http.client
import socket
import threading
import urllib.request
from pathlib import Path
from typing import Any, Iterator

import pytest

from kvlink.studio import other_name
from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.server import address, create_server, started_text


@pytest.fixture
def port(tmp_path: Path) -> Iterator[int]:
    (tmp_path / "ws").mkdir()
    srv = create_server(port=0, workspace=tmp_path / "ws", state_dir=tmp_path / "state", adapter_override=OpenAIFallbackAdapter(base_url="http://127.0.0.1:9"), catalog_path=tmp_path / "c.db")
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv.server_address[1]
    srv.shutdown()
    srv.kernel.close()
    srv.server_close()


def ask(port: int, host: str, accept: str = "text/html,*/*", method: str = "GET", path: str = "/v2/") -> tuple[int, str, str]:
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    c.request(method, path, headers={"Host": host, "Accept": accept})
    r = c.getresponse()
    return r.status, r.getheader("Content-Type") or "", r.read().decode()


def test_a_browser_gets_words_and_a_program_what_it_got_before(port: int) -> None:
    code, kind, said = ask(port, f"192.168.1.5:{port}")
    assert code == 403 and "text/html" in kind and "<pre>--allow-host 192.168.1.5</pre>" in said and "human" not in said.lower()
    assert ask(port, f"192.168.1.5:{port}", "application/json")[1:] == ("application/json; charset=utf-8", f'{{"error": "Disallowed Host header: 192.168.1.5:{port}", "code": "INVALID_HOST_HEADER"}}')
    for path in ("/", "/api/studio/state", "/v2/app.js"):
        assert ask(port, "evil.example", path=path)[0] == 403
    assert ask(port, "evil.example", method="POST", path="/api/studio/chat")[0] == 403
    code, _, said = ask(port, "localhost:1")
    assert code == 403 and f"ssh -L {port}:127.0.0.1:{port}" in said and "allow-host" not in said


@pytest.mark.parametrize("host, own", [
    ("192.168.1.5", True), ("10.0.0.2", True), ("100.64.1.2", True), ("169.254.3.4", True), ("fd7a::1", True), ("my-pc", True), ("my-pc.local", True), ("box.tail1.ts.net", True),
    ("8.8.8.8", False), ("2001:4860:4860::8888", False), ("evil.example", False), ("local.evil.com", False), ("x.local.evil.com", False), ("evil.com.", False), ("", False),
])
def test_only_a_name_of_the_own_network_comes_ready_to_copy(host: str, own: bool) -> None:
    assert other_name.of_their_own(host) is own
    said = other_name.page(f"[{host}]:8770" if ":" in host else f"{host}:8770", 8770)
    assert ("<pre>--allow-host" in said) is own and ("If you came here by a link, close this page." in said) is not own


def test_what_stands_in_the_header_is_only_text() -> None:
    for bad in ("<script>alert(1)</script>", 'a"><img src=x>', "[::1", "a:b:c", "x" * 5000):
        said = other_name.page(bad, 8770)
        assert "<script" not in said and "<img" not in said and len(said) < 4000


def test_the_start_says_it_for_a_network_address() -> None:
    how = "/p", "http://127.0.0.1:8010", {"live": False}
    assert "--allow-host" in started_text("http://0.0.0.0:8770", *how) and "--allow-host" not in started_text("http://0.0.0.0:8770", *how, allowed=("my-pc",))
    assert "--allow-host" in started_text(address("2001:db8::1", 8770), *how)
    for host in ("127.0.0.1", "127.0.0.2", "localhost", "::1"):  # nobody else can open these
        assert "--allow-host" not in started_text(address(host, 8770), *how), host


def test_kvdeck_runs_under_an_ipv6_number_too(tmp_path: Path) -> None:
    try:
        socket.create_server(("::1", 0), family=socket.AF_INET6).close()
    except OSError:
        pytest.skip("this computer has no IPv6")
    (tmp_path / "ws").mkdir()
    srv = create_server(host="::1", port=0, workspace=tmp_path / "ws", state_dir=tmp_path / "state", adapter_override=OpenAIFallbackAdapter(base_url="http://127.0.0.1:9"), catalog_path=tmp_path / "c.db")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with urllib.request.urlopen(f"{address('::1', srv.server_address[1])}/v2/", timeout=20) as page:
            assert page.status == 200 and b"<html" in page.read()
    finally:
        srv.shutdown()
        srv.kernel.close()
        srv.server_close()

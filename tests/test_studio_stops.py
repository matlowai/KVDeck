"""Studio ends when it is asked to, also while a browser page is connected."""

import base64
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def studio(tmp_path, before=""):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    run = f"from kvlink.studio import server\n{before}\nserver.main()"
    args = ["--port", str(port), "--workspace", str(tmp_path), "--backend", "http://127.0.0.1:9", "--adapter", "openai"]
    p = subprocess.Popen([sys.executable, "-c", run, *args, "--chimera-mode", "loopback_echo"], cwd=ROOT, stdout=subprocess.DEVNULL)
    try:
        for _ in range(200):
            try:
                page = urllib.request.urlopen(f"http://127.0.0.1:{port}/v2/", timeout=5).read().decode()
                break
            except OSError:
                time.sleep(0.05)
        yield p, port, re.search(r'HUMAN_TOKEN__ = "([^"]+)"', page).group(1)
    finally:
        p.kill()
        p.wait()


def opened(port, path, headers=""):
    s = socket.create_connection(("127.0.0.1", port), 5)
    s.sendall(f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{headers}\r\n".encode())
    assert s.recv(12) in (b"HTTP/1.1 200", b"HTTP/1.1 101")
    return s


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_it_ends_while_a_page_holds_its_event_and_voice_streams(tmp_path, sig):
    stuck = "from concurrent.futures import ThreadPoolExecutor; import time; ThreadPoolExecutor(1).submit(time.sleep, 30)"  # a slow model call
    with studio(tmp_path, stuck) as (p, port, token):
        key = base64.b64encode(bytes(16)).decode()
        upgrade = f"Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: {key}\r\n"
        with opened(port, f"/api/studio/events?token={token}"), opened(port, f"/ws/studio/chimera/direct_audio?token={token}", upgrade):
            p.send_signal(sig)
            assert p.wait(3) == 0


def test_a_second_signal_ends_it_at_once(tmp_path):
    with studio(tmp_path, "import time; server.StudioKernel.close = lambda self: time.sleep(30)") as (p, _port, _token):
        p.send_signal(signal.SIGTERM)
        time.sleep(1)
        assert p.poll() is None
        p.send_signal(signal.SIGTERM)
        assert p.wait(2) == 128 + signal.SIGTERM

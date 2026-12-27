"""What `kvlink-studio` prints where it was started: what a person can use, and no line for each request of the page."""
from __future__ import annotations

import os
import re
import socket
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("all_requests", [False, True])
def test_no_server_is_said_and_only_failed_requests_are_listed(tmp_path: Path, all_requests: bool) -> None:
    with socket.socket() as a, socket.socket() as b:
        a.bind(("127.0.0.1", 0))
        b.bind(("127.0.0.1", 0))
        port, nobody = a.getsockname()[1], f"http://127.0.0.1:{b.getsockname()[1]}"
    (tmp_path / "ws").mkdir()
    env = {**os.environ, "HOME": str(tmp_path), "PYTHONPATH": os.pathsep.join([str(ROOT), *sys.path]), "KVDECK_LOG_REQUESTS": "1" if all_requests else ""}
    start = "from kvlink.studio.server import main; main()"
    p = subprocess.Popen([sys.executable, "-c", start, "--workspace", str(tmp_path / "ws"), "--backend", nobody, "--port", str(port)],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    try:
        assert p.stdout is not None
        seen = ""
        while "KVDeck Studio running" not in seen:
            line = p.stdout.readline()
            assert line, seen
            seen += line
        said = ""
        while "nobody will answer" not in said:  # address, project and server stand in front of it, one a line
            line = p.stdout.readline()
            assert line, seen
            seen, said = seen + line, line
        assert f"http://127.0.0.1:{port}/v2/" in seen and nobody in said
        urllib.request.urlopen(f"http://127.0.0.1:{port}/api/studio/state", timeout=60).read()
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/studio/no-such-thing", timeout=60)
    finally:
        p.terminate()
        rest = p.communicate(timeout=60)[0]
    assert "/api/studio/no-such-thing" in rest and ("/api/studio/state" in rest) == all_requests
    named = re.findall(r'"([A-Z][^"]+)"', said)
    assert named and all(f"# {name}\n" in (ROOT / "README.md").read_text(encoding="utf-8") for name in named)

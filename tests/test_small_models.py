"""A model that holds fewer than 65,536 tokens, as most people's cards allow, can be asked. A small limit of our own still cannot."""
from __future__ import annotations

import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from kvlink.os_core.boot_canary import run_boot_canary
from kvlink.os_core.cli import main
from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.kernel import StudioKernel


class LikeVLLM(BaseHTTPRequestHandler):
    """Names its size, and refuses a request that does not fit, in vLLM's words."""

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        size = {"max_model_len": self.server.window} if self.server.says_size else {}
        self._json(200, {"data": [{"id": "small", **size}]}) if self.path.startswith("/v1/models") else self._json(404, {})

    def do_POST(self):
        asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = len(json.dumps(asked["messages"])) // 4
        self.server.asked.append(asked["max_tokens"])
        if prompt + asked["max_tokens"] > self.server.window:
            return self._json(400, {"message": f"'max_tokens' or 'max_completion_tokens' is too large: {asked['max_tokens']}. This model's maximum context length "
                                    f"is {self.server.window} tokens and your request has {prompt} input tokens ({prompt} tokens from the input messages)."})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for delta, why in (({"content": "HELLO"}, None), ({}, "stop")):
            self.wfile.write(f"data: {json.dumps({'choices': [{'index': 0, 'delta': delta, 'finish_reason': why}]})}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


@pytest.fixture
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), LikeVLLM)
    srv.asked, srv.says_size = [], True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    srv.url = f"http://127.0.0.1:{srv.server_port}"
    yield srv
    srv.shutdown()
    srv.server_close()


def ask(srv, **more):
    a = OpenAIFallbackAdapter(base_url=srv.url)
    return "".join(e.get("delta") or "" for e in a.stream_completion("small", [{"role": "user", "content": "hello"}], **more) if e.get("type") == "content")


@pytest.mark.parametrize("says_size", [True, False])
@pytest.mark.parametrize("window", [8192, 32768, 40960, 65536])
def test_a_small_model_answers(server, window, says_size):
    server.window, server.says_size = window, says_size
    assert ask(server) == "HELLO"
    assert window * 0.8 < server.asked[-1] <= window  # all the room there is, not a small guess


def test_a_small_limit_of_our_own_is_still_lifted(server):
    server.window = 262144
    assert ask(server, max_tokens=2048) == "HELLO"
    assert server.asked == [65536]


def test_the_check_at_the_start_lets_a_small_model_in_and_says_its_size(server):
    server.window = 32768
    report = run_boot_canary(server.url)
    assert report.ok and report.status == "WARN" and report.effective_max_tokens == 32768 - 1024
    assert "32,768 tokens" in next(c.detail for c in report.checks if c.name == "output_policy")
    assert not run_boot_canary(server.url, max_tokens=4096).ok


def test_an_address_outside_is_refused_with_the_way_out(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    out = io.StringIO()
    assert main(["chat", "--workspace", str(tmp_path), "--backend", "https://models.example.com"], stdout=out) == 2
    assert "--allow-remote" in out.getvalue() and "Canary failed" not in out.getvalue()


@pytest.mark.parametrize("window, line", [(32768, "This model holds 32,768 tokens in all. Question, files and answer share them."), (262144, "")])
def test_studio_and_the_chat_say_the_size_in_one_line(server, window, line, tmp_path, monkeypatch):
    server.window = window
    (tmp_path / "ws").mkdir()
    k = StudioKernel(tmp_path / "ws", adapter=OpenAIFallbackAdapter(base_url=server.url), state_dir=tmp_path / "state")
    try:
        assert k.get_state()["modelNote"] == line
    finally:
        k.close()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr("sys.stdin", io.StringIO("/quit\n"))
    out = io.StringIO()
    main(["chat", "--workspace", str(tmp_path / "ws"), "--backend", server.url], stdout=out)
    assert ("tokens in all" in out.getvalue()) == bool(line) and line in out.getvalue()


def test_a_large_model_gets_at_least_65536_for_its_answer(server):
    server.window = 131072
    assert ask(server) == "HELLO" and server.asked[-1] >= 65536

"""A server without memory bricks (`--adapter openai`): what reaches it.

Real kernel, pretended server on this computer. No GPU.
"""
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from kvlink.os_core import cli
from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel

STANDARD = {"model", "messages", "max_tokens", "temperature", "top_p", "presence_penalty", "stream", "tools", "tool_choice"}
RULE = "ANSWER-LIKE-A-PIRATE"


class Server(ThreadingHTTPServer):
    refuses = staticmethod(lambda body: False)

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.asked: list[dict] = []  # every request, the refused ones too
        self.calls: list[dict] = []  # tool calls to answer with, one per request
        self.url = f"http://127.0.0.1:{self.server_address[1]}"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:
        pass

    def reply(self, code: int, body: str) -> None:
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body.encode())

    def do_GET(self) -> None:
        self.reply(200, '{"data": [{"id": "pretend"}]}') if self.path == "/v1/models" else self.reply(404, "")

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.asked.append(body)
        if self.server.refuses(body):
            return self.reply(400, '{"error": {"message": "refused"}}')
        delta = {"content": "ok"}
        if self.server.calls and body.get("tools"):
            delta = {"tool_calls": [{"index": 0, "id": "c1", "function": self.server.calls.pop(0)}]}
        self.reply(200, f"data: {json.dumps({'choices': [{'delta': delta, 'finish_reason': 'stop'}]})}\n\ndata: [DONE]\n\n")


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    made = Server()
    threading.Thread(target=made.serve_forever, daemon=True).start()
    yield made
    made.shutdown()
    made.server_close()


def workspace(root: Path, count: int, lines: int) -> list[str]:
    root.mkdir()
    for i in range(count):
        (root / f"f{i}.py").write_text(f"def f{i}():\n    return 'BODY-{i}'\n" + "x = 1  # filler\n" * lines)
    return [f"f{i}.py" for i in range(count)]


def studio(tmp_path: Path, server: Server, count: int = 3, lines: int = 80) -> StudioKernel:
    ws = tmp_path / "ws"
    names = workspace(ws, count, lines)
    guard = GuardrailsEngine(ws, audit_path=tmp_path / "audit.jsonl", floor_path=tmp_path / "none.json")
    k = StudioKernel(ws, adapter=OpenAIFallbackAdapter(base_url=server.url), state_dir=tmp_path / "state", guardrails=guard)
    for name in names:
        k.mount_file(name)
    return k


def chat(k: StudioKernel, tools: bool) -> None:
    for question in ("first", "second"):
        events = list(k.stream_chat(question, enable_tools=tools, system_prompt_override=RULE))
        assert not [e for name, e in events if name == "error"], events


def agent(k: StudioKernel) -> None:
    for question in ("first", "second"):
        list(k.run_coding_agent_turn(question, max_rounds=3))


def check(body: dict, count: int, times: int = 1) -> None:
    roles = [m["role"] for m in body["messages"]]
    assert roles.count("system") <= 1 and "system" not in roles[1:], roles
    text = json.dumps(body["messages"])
    assert [text.count(f"BODY-{i}") for i in range(count)] == [times] * count


# A file under 900 characters goes along as text, a longer one as a brick; each takes another way into the request.
@pytest.mark.parametrize("count,lines", [(0, 0), (1, 2), (1, 80), (3, 2), (3, 80)])
@pytest.mark.parametrize("ask", [lambda k: chat(k, False), lambda k: chat(k, True), agent], ids=["chat", "chat-tools", "agent"])
def test_each_file_once_and_one_system_message_first(tmp_path, server, count, lines, ask) -> None:
    server.calls = [{"name": "list_files", "arguments": "{}"}]  # the agent gets a second round
    k = studio(tmp_path, server, count, lines)
    ask(k)
    assert len(server.asked) >= 2
    for body in server.asked:
        check(body, count)
        assert "loop_breaker_mode" not in body
    if ask is not agent:
        assert all(RULE in b["messages"][0]["content"] for b in server.asked)
    k.close()


@pytest.mark.parametrize("mode", ["off", "monitor", "nudge"])
def test_a_server_that_knows_other_loop_words_answers(tmp_path, server, mode) -> None:
    server.refuses = lambda body: body.get("loop_breaker_mode", "off") not in ("off", "soft_nudge", "nudge_close_think")
    k = studio(tmp_path, server, 1)
    k.set_loop_breaker_mode(mode)
    chat(k, False)
    agent(k)
    assert server.asked and not [b for b in server.asked if "loop_breaker_mode" in b]
    k.close()


def test_a_server_that_takes_only_standard_fields_answers(tmp_path, server) -> None:
    server.refuses = lambda body: bool(set(body) - STANDARD)
    k = studio(tmp_path, server, 1)
    chat(k, False)
    agent(k)  # sends `dpo_scale` as well
    answered = [b for b in server.asked if not server.refuses(b)]
    assert len(answered) >= 4 and len(server.asked) == 2 * len(answered)
    k.close()


def test_hidden_and_cut_text_stays_at_home(tmp_path, server) -> None:
    k = studio(tmp_path, server)
    text = (k.workspace_root / "f1.py").read_text()
    start = text.index("BODY-1")
    assert k.cut_from_editor("f1.py", start, start + 6, "BODY-1")["ok"]
    k.update_guardrails_policy({**k.guardrails.get_policy(), "locked_paths": ["f2.py"]},
                               headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")
    chat(k, True)
    agent(k)
    assert server.asked
    for body in server.asked:
        sent = json.dumps(body["messages"])
        assert sent.count("BODY-0") == 1 and "BODY-1" not in sent and "BODY-2" not in sent
    k.close()


@pytest.mark.parametrize("start", [["chat"], []], ids=["kvdeck-chat", "kvdeck"])
def test_the_terminal_sends_an_attached_file_once(tmp_path, server, monkeypatch, start) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    workspace(tmp_path / "ws", 1, 80)
    argv = [*start, "--adapter", "openai", "--backend", server.url, "--workspace", str(tmp_path / "ws"), "--no-session", "-p", "@f0.py", "why"]
    assert cli.main(argv, stdin=io.StringIO(""), stdout=io.StringIO()) == 0
    for body in server.asked:
        check(body, 1)
        assert "loop_breaker_mode" not in body
    assert server.asked


def test_several_system_messages_become_one_that_comes_first() -> None:
    mixed = [{"role": "user", "content": "a"}, {"role": "system", "content": "S1"}, {"role": "system", "content": "S2"}]
    sent = OpenAIFallbackAdapter().build_completion_payload("m", mixed)["messages"]
    assert sent == [{"role": "system", "content": "S1\n\nS2"}, {"role": "user", "content": "a"}]

"""An answer that the server broke off is not taken for a whole one: the text stays, one sentence says why, no tool call runs.

A small server on this computer ends its answers in the ways that real servers do. No network, no key, no GPU.
"""
from __future__ import annotations

import io
import json
import socket
import threading
from pathlib import Path
from typing import Any, Iterator

import pytest

from kvlink.os_core import cli
from kvlink.os_core.backend_bridge import consult_oracle
from kvlink.os_core.runtime import KVOSRuntime
from kvlink.os_core.tui import KVDeckTUI
from kvlink.os_core.watcher import ConstitutionalWatcher
from kvlink.studio.adapters import AnthropicAdapter, HeliosAdapter, OpenAIFallbackAdapter
from kvlink.studio.agent_policy import CodingAgentRunner
from kvlink.studio.cloud_providers import CloudProviderManager
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.llama_adapter import LlamaCppAdapter


def data(**event: Any) -> str:
    return f"data: {json.dumps(event)}\n\n"


def piece(finish: Any = None, **delta: Any) -> str:
    return data(choices=[{"index": 0, "delta": delta, "finish_reason": finish}])


def call(name: str, **args: Any) -> str:
    return piece(tool_calls=[{"index": 0, "id": "c1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}])


HALF, END, DONE = piece(content="HALF"), piece("stop"), "data: [DONE]\n\n"
USAGE = data(choices=[], usage={"prompt_tokens": 5, "completion_tokens": 3})
FULL = data(error={"type": "server_error", "code": "capacity_exhausted", "param": None, "message": "running requests are waiting for KV pages"})
CUT = "<cut>"  # the connection ends without the last piece of the transfer

BROKEN = {
    "Flare is full": (HALF + FULL, "it has no room at the moment (running requests are waiting for KV pages)"),
    "a fault, then [DONE] (vLLM, Ollama)": (HALF + data(error={"message": "Internal error.", "code": 500}) + DONE, "broke off: Internal error. What"),
    "llama.cpp until 2025": (HALF + 'error: {"code":500,"message":"slot gone"}\n\n', "slot gone"),
    "an old form of vLLM": (HALF + data(object="error", message="boom") + DONE, "boom"),
    "named by its event": (HALF + 'event: error\ndata: {"message": "crashed"}\n\n', "crashed"),
    "a reason that is none": (HALF + piece("abort") + DONE, "no reason given"),
    "OpenRouter": (HALF + data(error={"code": 502, "message": "Provider disconnected"}, choices=[{"index": 0, "delta": {"content": ""}, "finish_reason": "error"}]) + DONE, "Provider disconnected"),
    "the connection": (HALF + CUT, "the connection was lost"),
    "the connection, inside a line": (HALF + 'data: {"choices":[{"del' + CUT, "the connection was lost"),
    "no end at all": (HALF, "the answer has no end"),
}
WHOLE = {
    "everything": HALF + END + USAGE + DONE,
    "no [DONE] (llama.cpp until autumn 2024)": HALF + END,
    "no reason (Ollama)": HALF + DONE,
    "only the count of tokens": HALF + USAGE,
    "the count with the last piece": HALF + data(choices=[{"index": 0, "delta": {}}], usage={"completion_tokens": 3}),
    "the answer was already whole": HALF + END + CUT,
    "a fault after the end": HALF + END + FULL,
}


class Server:
    """Says `replies` one after the other and keeps what it was asked."""

    def __init__(self) -> None:
        self.replies: list[str] = []
        self.asked: list[dict[str, Any]] = []
        self._socket = socket.create_server(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{self._socket.getsockname()[1]}"
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while True:
            try:
                connection = self._socket.accept()[0]
            except OSError:
                return
            with connection, connection.makefile("rb") as f:
                first, length = f.readline(), 0
                while (line := f.readline().lower()) not in (b"\r\n", b""):
                    if line.startswith(b"content-length:"):
                        length = int(line.split(b":")[1])
                body = f.read(length)
                if b"/chat/completions" not in first:
                    text = json.dumps({"data": [{"id": "m", "max_model_len": 1_048_576}]}).encode()
                    connection.sendall(b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: %d\r\n\r\n" % len(text) + text)
                    continue
                self.asked.append(json.loads(body))
                reply = self.replies.pop(0)
                text = reply.removesuffix(CUT).encode()
                connection.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n")
                connection.sendall(b"%x\r\n" % len(text) + text + b"\r\n" + (b"" if reply.endswith(CUT) else b"0\r\n\r\n"))

    def close(self) -> None:
        """Not before its thread has ended: else that may come to `accept` with the number of a socket that belongs to the next test by then."""
        self._socket.shutdown(socket.SHUT_RDWR)
        self._thread.join()
        self._socket.close()


@pytest.fixture()
def server() -> Iterator[Server]:
    s = Server()
    yield s
    s.close()


# --- what the adapters say ---


@pytest.mark.parametrize("kind", [OpenAIFallbackAdapter, HeliosAdapter, LlamaCppAdapter])
@pytest.mark.parametrize("how", [*BROKEN, *WHOLE])
def test_which_answers_are_whole(server: Server, kind: Any, how: str) -> None:
    reply, why = BROKEN.get(how) or (WHOLE[how], "")
    server.replies = [reply]
    got: list[dict[str, Any]] = []
    said = ""
    try:
        for event in kind(base_url=server.url).stream_completion(model_id="m", messages=[{"role": "user", "content": "x"}]):
            got.append(event)
    except RuntimeError as exc:
        said = str(exc)
    assert "".join(e["delta"] for e in got if e["type"] == "content") == "HALF"
    if why:
        assert said.startswith(f"The server at {server.url} broke off: ") and why in said and said.endswith("is not the whole answer.")
        assert got[-1]["type"] != "done"
    else:
        assert not said and got[-1]["type"] == "done"


def test_nothing_came(server: Server) -> None:
    """A fault is told, also before any text. An answer without anything in it stays what it was: nothing says that it is broken."""
    ask = lambda: list(OpenAIFallbackAdapter(base_url=server.url).stream_completion("m", [{"role": "user", "content": "x"}]))  # noqa: E731
    server.replies = [FULL, "", piece(reasoning_content="Hm")]
    with pytest.raises(RuntimeError, match="no room at the moment .*The answer had not begun yet"):
        ask()
    assert ask()[-1]["type"] == "done"
    with pytest.raises(RuntimeError, match="has no end. The answer had not begun yet"):
        ask()


def test_the_key_is_not_in_the_sentence(server: Server) -> None:
    server.replies = [HALF + data(error={"message": "key MY-OWN-KEY-1 has no credit"})]
    with pytest.raises(RuntimeError) as e:
        list(OpenAIFallbackAdapter(base_url=server.url, api_key="MY-OWN-KEY-1").stream_completion("m", [{"role": "user", "content": "x"}]))
    assert "MY-OWN-KEY-1" not in str(e.value) and "has no credit" in str(e.value)


# --- the terminal ---

RUN = piece(content="I write. ") + call("bash", command="echo x > ran.txt")
CLOSED = "What it had written until then is not the whole answer."


@pytest.fixture()
def terminal(server: Server, tmp_path: Path) -> Iterator[KVOSRuntime]:
    rt = KVOSRuntime(tmp_path, OpenAIFallbackAdapter(base_url=server.url), offline=True, enable_time_machine=False)
    yield rt
    rt.close()


@pytest.mark.parametrize("loop", [True, False])
@pytest.mark.parametrize("end", [FULL, CUT, ""])
def test_the_terminal(terminal: KVOSRuntime, server: Server, tmp_path: Path, loop: bool, end: str) -> None:
    server.replies, out = [RUN + end], io.StringIO()
    assert cli.run_one_shot(terminal, "Hi", agent_loop=loop, stdout=out, stderr=out) == 2
    assert out.getvalue().startswith("I write.") and out.getvalue().count(CLOSED) == 1
    assert len(server.asked) == 1 and not (tmp_path / "ran.txt").exists()
    kept = terminal.session_tree.nodes[terminal.session_tree.head_id]
    assert kept.assistant_text.startswith("I write.") and kept.assistant_text.endswith(CLOSED)


def test_the_terminal_after_a_tool_has_run(terminal: KVOSRuntime, server: Server, tmp_path: Path) -> None:
    server.replies, out = [RUN + piece("tool_calls") + DONE, HALF + FULL], io.StringIO()
    assert cli.run_one_shot(terminal, "Hi", mode="json", stdout=out, stderr=out) == 2
    events = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [e["ok"] for e in events if e["type"] == "loop_done"] == [False] and events[-1]["type"] == "error" and CLOSED in events[-1]["error"]
    kept = terminal.session_tree.nodes[terminal.session_tree.head_id]
    assert len(server.asked) == 2 and (tmp_path / "ran.txt").exists() and [t["tool"] for t in kept.tool_events] == ["bash"]


def test_the_window_shows_all_that_came(terminal: KVOSRuntime, server: Server) -> None:
    server.replies, out = [piece(content="a <th") + FULL, HALF + END], io.StringIO()
    tui = KVDeckTUI(terminal, stdin=io.StringIO(""), stdout=out, ansi=False)
    res = tui.run_turn("Hi")
    assert not res["ok"] and "a <th\n" in out.getvalue() and out.getvalue().count(CLOSED) == 1 and tui.last_answer_text == "a <th"
    assert tui.run_turn("Hi")["ok"]


def test_half_a_memory_note_is_not_kept(terminal: KVOSRuntime, server: Server) -> None:
    server.replies = [piece(content='<kv_commit>{"upsert": [{"key": "a", "value": "b"}], "resolve": []}</kv_commit>') + CUT]
    before = terminal.compactor.render_w0_markdown()
    cli.run_one_shot(terminal, "Hi", stdout=io.StringIO(), stderr=io.StringIO())
    assert terminal.compactor.render_w0_markdown() == before


def test_the_oracle(server: Server) -> None:
    server.replies = [HALF + FULL]
    res = consult_oracle("why?", oracle_adapter=OpenAIFallbackAdapter(base_url=server.url))
    assert not res["ok"] and res["answer"] == "HALF" and CLOSED in res["error"]


def test_claudes_half_answer_is_kept_as_well(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [{"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "HALF"}}, {"type": "error", "error": {"message": "Overloaded"}}]
    adapter = AnthropicAdapter(base_url="http://127.0.0.1:1", api_key="k")
    monkeypatch.setattr("kvlink.studio.adapters.open_here", lambda req, timeout: io.BytesIO("".join(data(**r) for r in rows).encode()))
    rt = KVOSRuntime(tmp_path, adapter, offline=True, enable_time_machine=False)
    try:
        assert cli.run_one_shot(rt, "Hi", stdout=io.StringIO(), stderr=io.StringIO()) == 2
        assert rt.session_tree.nodes[rt.session_tree.head_id].assistant_text.startswith("HALF\n\n")
    finally:
        rt.close()


# --- Studio ---


@pytest.fixture()
def studio(server: Server, tmp_path: Path) -> Iterator[StudioKernel]:
    (tmp_path / "ws").mkdir()
    (tmp_path / "ws" / "words.py").write_text("A = 1\n")
    k = StudioKernel(workspace_root=tmp_path / "ws", adapter=OpenAIFallbackAdapter(base_url=server.url), state_dir=tmp_path / "state")
    yield k
    k.time_machine.close()


def test_studios_chat(studio: StudioKernel, server: Server) -> None:
    server.replies = [HALF + call("fs.list", path=".") + FULL, piece(content="whole") + END + DONE]
    events = list(studio.stream_chat("Hi", context_mode="legacy"))
    done, shown = events[-1][1], "".join(p["delta"] for name, p in events if name == "content")
    assert not done["ok"] and shown.startswith("HALF\n\nThe server at ") and shown.count(CLOSED) == 1
    assert done["turn"]["assistant"] == shown and done["persisted"] and done["receipt"]["broke_off"] in shown
    assert len(server.asked) == 1 and not [n for n, _ in events if n in ("tool_call", "error")]
    assert list(studio.stream_chat("Go on", context_mode="legacy"))[-1][1]["ok"]  # the next question knows of it
    assert CLOSED in json.dumps(server.asked[1]["messages"])


@pytest.mark.parametrize("text", ['<tool_call>{"name": "fs.list", "arguments": {"path": "."}}</tool_call>', '<tool_call>{"name": "fs.li'])
def test_a_call_written_as_text_does_not_run(studio: StudioKernel, server: Server, text: str) -> None:
    server.replies = [piece(content=f"HALF {text}") + CUT]
    events = list(studio.stream_chat("Hi", context_mode="legacy"))
    assert not events[-1][1]["ok"] and not [n for n, _ in events if n == "tool_call"] and len(server.asked) == 1


EDIT = {"path": "words.py", "old_text": "A = 1", "new_text": "A = 2"}


@pytest.mark.parametrize("mode", ["kv_os", "legacy"])
@pytest.mark.parametrize("end", [FULL, CUT])
def test_a_coding_run(studio: StudioKernel, server: Server, tmp_path: Path, mode: str, end: str) -> None:
    server.replies = [piece(content="I edit.") + call("edit_file", **EDIT) + end]
    events = list(CodingAgentRunner(studio, mode=mode, model_id="m", auto_approve_writes=True).run("Set A to 2"))
    done = events[-1][1]
    assert not done["ok"] and done["failure_reason"] == "broke_off" and not done["max_rounds_reached"] and done["tool_events"] == []
    assert done["final_text"].startswith("I edit.\n\nThe server at ") and done["final_text"].endswith(CLOSED)
    assert "".join(p["delta"] for n, p in events if n == "token") == done["final_text"]  # the person reads it
    assert len(server.asked) == 1 and (tmp_path / "ws" / "words.py").read_text() == "A = 1\n"


def test_what_ran_before_is_not_run_again(studio: StudioKernel, server: Server, tmp_path: Path) -> None:
    server.replies = [call("edit_file", **EDIT) + piece("tool_calls") + DONE, HALF + FULL]
    done = list(CodingAgentRunner(studio, mode="legacy", model_id="m", auto_approve_writes=True).run("Set A to 2"))[-1][1]
    assert not done["ok"] and [t["tool"] for t in done["tool_events"]] == ["edit_file"] and len(server.asked) == 2
    assert (tmp_path / "ws" / "words.py").read_text() == "A = 2\n"


def test_the_arena(studio: StudioKernel, server: Server) -> None:
    server.replies = [HALF + FULL] * 2
    events = list(studio.arena.stream_turn("Hi", execution_mode="sequential"))
    for lane in ("sprawl", "kvos"):
        mine = [(name, e) for name, e in events if e.get("lane") == lane]
        assert [e["ok"] for name, e in mine if name == "done"] == [False], lane
        assert CLOSED in "".join(e["delta"] for name, e in mine if name == "content"), lane


def test_several_views_at_once(studio: StudioKernel, server: Server) -> None:
    server.replies = [HALF + FULL]
    lane = studio.run_swarm_fanout("Hi", [{"id": "one", "brick_ids": []}])["lanes"][0]
    assert not lane["ok"] and lane["assistant"] == "HALF" and CLOSED in lane["error"]


@pytest.mark.parametrize("answer, text", [
    ({"choices": [{"message": {"content": "HALF"}, "finish_reason": "error"}], "error": {"message": "boom"}}, "HALF"),
    ({"error": {"message": "boom"}}, ""),
])
def test_studios_route_to_other_services(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answer: dict[str, Any], text: str) -> None:
    monkeypatch.setattr("kvlink.studio.cloud_providers.open_here", lambda req, timeout: io.BytesIO(json.dumps(answer).encode()))
    m = CloudProviderManager(config_dir=tmp_path, store_mode="file")
    m.update_config({"enable_cloud_models": True, "provider": "openai_compat", "api_key": "KEY-MINE"})
    ask = lambda: m.execute_cloud_chat(provider="openai_compat", model="x", messages=[{"role": "user", "content": "Hi"}])  # noqa: E731
    if text:
        res = ask()
        assert res["broke_off"] and res["content"] == text and "OpenAI broke off: boom" in res["notice"]
    else:
        with pytest.raises(RuntimeError, match="OpenAI broke off: boom"):
            ask()


def test_half_a_verdict_of_the_watcher_allows_nothing(server: Server) -> None:
    verdict = piece(content='{"pass": true, "violations": []}')
    for end, passed in ((END + DONE, True), (CUT, False)):
        server.replies = [verdict + end] * 9
        watcher = ConstitutionalWatcher(OpenAIFallbackAdapter(base_url=server.url), mode="enforce")
        report = watcher.audit_action("write", {"path": "a.py", "content": "x"}, t0_handle=None, t0_text="", workspace_handles=[])
        assert report.passed is passed

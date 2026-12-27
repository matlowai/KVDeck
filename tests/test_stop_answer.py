"""Stop: the answer ends, its request ends at the model server, what was written stays, and the next question works.

A small server on this computer speaks as each kind of service does, slowly or not at all. No network, no key, no GPU.
"""
from __future__ import annotations

import http.client
import json
import os
import random
import re
import select
import shutil
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import pytest

from kvlink.studio import stopping
from kvlink.studio.adapters import AnthropicAdapter, GeminiAdapter, HeliosAdapter, OpenAIFallbackAdapter
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.llama_adapter import LlamaCppAdapter
from kvlink.studio.server import create_server

ROOT = Path(__file__).resolve().parents[1]
HERE, BEFORE = "[The person stopped this answer here.]", "[The person stopped this answer before its first word.]"
HOLD = ("hold",)
SERVICES: dict[str, Callable[[str], Any]] = {
    "flare": lambda url: HeliosAdapter(base_url=url),
    "llama.cpp": lambda url: LlamaCppAdapter(base_url=url),
    "openai": lambda url: OpenAIFallbackAdapter(base_url=url, api_key="k"),
    "claude": lambda url: AnthropicAdapter(base_url=url, api_key="k"),
    "gemini": lambda url: GeminiAdapter(base_url=url, api_key="k"),
}


def sse(event: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(event)}\n\n".encode()


def as_openai(step: tuple[Any, ...]) -> list[dict[str, Any]]:
    kind, *rest = step
    if kind == "call":
        fn = {"name": rest[0], "arguments": json.dumps(rest[1])}
        return [{"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "c1", "type": "function", "function": fn}]}}]}]
    if kind == "end":
        return [{"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 5, "completion_tokens": 3}}]
    return [{"choices": [{"index": 0, "delta": {"reasoning_content" if kind == "think" else "content": rest[0]}}]}]


def as_claude(step: tuple[Any, ...]) -> list[dict[str, Any]]:
    kind, *rest = step
    if kind == "end":
        return [{"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 3}}, {"type": "message_stop"}]
    if kind == "call":
        return [
            {"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "t1", "name": rest[0], "input": {}}},
            {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": json.dumps(rest[1])}},
            {"type": "content_block_stop", "index": 1},
        ]
    delta = {"type": "thinking_delta", "thinking": rest[0]} if kind == "think" else {"type": "text_delta", "text": rest[0]}
    return [{"type": "content_block_delta", "index": 0, "delta": delta}]


def as_gemini(step: tuple[Any, ...]) -> list[dict[str, Any]]:
    kind, *rest = step
    if kind == "end":
        return [{"candidates": [{"content": {"parts": [{"text": ""}]}, "finishReason": "STOP"}], "usageMetadata": {"candidatesTokenCount": 3}}]
    part = {"functionCall": {"name": rest[0], "args": rest[1]}} if kind == "call" else {"text": rest[0], **({"thought": True} if kind == "think" else {})}
    return [{"candidates": [{"content": {"role": "model", "parts": [part]}}]}]


class Model:
    """Takes one of `scripts` for each question. `gone` is set when the other side ends a request before its end."""

    def __init__(self) -> None:
        self.scripts: list[list[tuple[Any, ...]]] = []
        self.asked: list[dict[str, Any]] = []
        self.raw: list[Any] = []
        self.pace = 0.0
        self.open = 0
        self.holding, self.gone = threading.Event(), threading.Event()
        model = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_: Any) -> None:
                pass

            def do_GET(self) -> None:
                self.say({"ok": True, "status": "ok", "data": [{"id": "m", "max_model_len": 1_048_576}], "models": [{"name": "models/m"}]})

            def say(self, answer: dict[str, Any], code: int = 200) -> None:
                text = json.dumps(answer).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(text)))
                self.end_headers()
                self.wfile.write(text)

            def left(self, seconds: float) -> bool:
                return bool(select.select([self.connection], [], [], seconds)[0]) and not self.connection.recv(1)

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
                form = as_claude if "/messages" in self.path else as_gemini if "GenerateContent" in self.path else as_openai if "/chat/completions" in self.path else None
                if form is None or "count" in self.path:
                    return self.say({"error": "no such route"}, 404)
                if self.left(0):  # sent before the stop, read after it: whoever asked has gone, the script is not for them
                    return
                model.asked.append(body)
                model.raw.append((self.path, sorted(self.headers.items()), json.dumps(body)))
                model.open += 1
                try:
                    self.answer(form, model.scripts.pop(0) if model.scripts else [("text", "whole"), ("end",)])
                except OSError:
                    model.gone.set()
                finally:
                    model.open -= 1

            def answer(self, form: Any, steps: list[tuple[Any, ...]]) -> None:
                begun = False
                for step in steps:
                    if step == HOLD:
                        model.holding.set()
                        if self.left(20):
                            model.gone.set()
                        return
                    if not begun:
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.end_headers()
                        begun = True
                    if self.left(model.pace):
                        model.gone.set()
                        return
                    for event in form(step):
                        self.wfile.write(sse(event))
                    self.wfile.flush()
                if form is as_openai:
                    self.wfile.write(b"data: [DONE]\n\n")

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.http.server_port}"
        threading.Thread(target=self.http.serve_forever, args=(0.02,), daemon=True).start()


class Question:
    """A question that the page has sent, and what it has read of the answer so far."""

    def __init__(self, studio: "Studio", path: str, body: dict[str, Any]) -> None:
        self.connection, self.events = http.client.HTTPConnection(studio.address, timeout=30), []
        self.connection.request("POST", path, json.dumps(body), studio.headers)
        self.reply = self.connection.getresponse()
        self.id = self.reply.headers.get("X-KVDeck-Answer")
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self) -> None:
        name = ""
        for line in self.reply:
            if line.startswith(b"event:"):
                name = line[6:].strip().decode()
            elif line.startswith(b"data:"):
                self.events.append((name, json.loads(line[5:])))

    def end(self, seconds: float = 15.0) -> dict[str, Any]:
        self.thread.join(seconds)
        assert not self.thread.is_alive(), "the answer does not end"
        return self.events[-1][1]

    def text(self) -> str:
        return "".join(p["delta"] for n, p in self.events if n == "content")


class Studio:
    def __init__(self, folder: Path, adapter: Any) -> None:
        (folder / "ws").mkdir(parents=True)
        (folder / "ws" / "words.py").write_text("A = 1\n")
        self.workspace = folder / "ws"
        self.http = create_server(port=0, workspace=folder / "ws", state_dir=folder / "state", adapter_override=adapter)
        self.kernel = self.http.kernel
        self.address = f"127.0.0.1:{self.http.server_port}"
        self.headers = {"Content-Type": "application/json", "X-Studio-Human-Token": self.kernel.guardrails.human_token, "Host": self.address}
        threading.Thread(target=self.http.serve_forever, args=(0.02,), daemon=True).start()

    def post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        connection = http.client.HTTPConnection(self.address, timeout=30)
        connection.request("POST", path, json.dumps(body), self.headers)
        out = json.loads(connection.getresponse().read())
        connection.close()
        return out

    def ask(self, message: str, thread: str = "t", **more: Any) -> Question:
        return Question(self, "/api/studio/chat", {"message": message, "thread_id": thread, "context_mode": "legacy", **more})

    def stop(self, question: Question) -> dict[str, Any]:
        return self.post("/api/studio/chat/stop", {"answer_id": question.id})

    def turns(self, thread: str = "t") -> list[dict[str, Any]]:
        return self.kernel.threads[thread]["turns"]


@pytest.fixture()
def model() -> Iterator[Model]:
    m = Model()
    yield m
    m.http.shutdown()
    m.http.server_close()


@pytest.fixture()
def studios(tmp_path: Path) -> Iterator[Callable[[Any], Studio]]:
    made: list[Studio] = []

    def make(adapter: Any) -> Studio:
        made.append(Studio(tmp_path / f"s{len(made)}", adapter))
        return made[-1]

    yield make
    for s in made:
        s.http.shutdown()
        s.http.server_close()
        s.kernel.time_machine.close()


@pytest.fixture()
def studio(studios: Callable[[Any], Studio], model: Model) -> Studio:
    return studios(OpenAIFallbackAdapter(base_url=model.url))


def until(so: Callable[[], Any], seconds: float = 10.0) -> None:
    end = time.monotonic() + seconds
    while not so():
        assert time.monotonic() < end, "it does not come"
        time.sleep(0.01)


def in_words(asked: dict[str, Any]) -> list[tuple[str, str]]:
    """Who said what in a request, in any service's form. Fails on an empty part and on a tool call."""
    out = []
    for m in asked.get("messages") or asked.get("contents"):
        if m["role"] == "system":
            continue
        parts = m.get("parts") or m["content"]
        text = parts if isinstance(parts, str) else "".join(p["text"] for p in parts)
        assert text.strip() and not m.get("tool_calls")
        out.append(("user" if m["role"] == "user" else "model", text))
    return out


# --- every kind of service, every moment of waiting ---

@pytest.mark.parametrize("service", SERVICES)
@pytest.mark.parametrize("before", [[], [("think", "hm ")], [("think", "hm "), ("text", "One. Two.")]], ids=["first word", "thinking", "writing"])
def test_the_request_ends_and_the_next_one_works(studios: Any, model: Model, service: str, before: list[Any]) -> None:
    s = studios(SERVICES[service](model.url))
    model.scripts = [[*before, HOLD]]
    text = "One. Two." if len(before) == 2 else ""
    q = s.ask("First?")
    assert model.holding.wait(10)
    until(lambda: q.text() == text and (not before or "think" in [n for n, _ in q.events]))
    t0 = time.monotonic()
    assert s.stop(q) == {"ok": True, "running": False}
    done = q.end()
    assert time.monotonic() - t0 < 2.5 and model.gone.wait(2) and not model.open  # its room at the server is free
    assert not done["ok"] and done["persisted"] and q.text() == text and not [n for n, _ in q.events if n == "error"]
    turn, = s.turns()
    assert (turn["user"], turn["assistant"], turn["receipt"]["stopped"]) == ("First?", text, {"files": []})
    assert s.ask("Second?").end()["ok"]
    assert in_words(model.asked[1]) == [("user", "First?"), ("model", f"{text}\n\n{HERE}" if text else BEFORE), ("user", "Second?")]


def test_the_other_way_of_memory(studio: Studio, model: Model) -> None:
    model.scripts = [[("text", "One."), HOLD]]
    q = studio.ask("First?", context_mode="kv_os")
    until(lambda: q.text() == "One.")
    assert studio.stop(q)["ok"] and not q.end()["ok"]
    assert studio.ask("Second?", context_mode="kv_os").end()["ok"]
    assert f"User: First?\nAssistant: One.\n\n{HERE}" in in_words(model.asked[1])[-1][1]


def test_twice_and_too_late(studio: Studio, model: Model) -> None:
    model.scripts = [[("text", "One."), HOLD]]
    q = studio.ask("First?")
    assert model.holding.wait(10)
    assert [studio.stop(q), studio.stop(q)] == [{"ok": True, "running": False}] * 2
    q.end()
    model.scripts, model.pace = [[("text", "a")] * 10 + [("end",)]], 0.03
    later = studio.ask("Second?")
    assert studio.stop(q) == {"ok": True, "running": False}  # an old Stop does not hit the next answer
    assert later.end()["ok"] and later.text() == "a" * 10 and "stopped" not in studio.turns()[1]["receipt"]


def test_only_the_person_may_stop(studio: Studio, model: Model) -> None:
    model.scripts = [[HOLD]]
    q = studio.ask("First?")
    token = studio.headers.pop("X-Studio-Human-Token")
    assert model.holding.wait(10) and "error" in studio.stop(q)
    studio.headers["X-Studio-Human-Token"] = token
    assert studio.stop(q)["ok"]


def test_the_page_is_closed_right_after(studio: Studio, model: Model) -> None:
    model.scripts = [[("text", "One."), HOLD]]
    q = studio.ask("First?")
    assert model.holding.wait(10)
    until(lambda: q.text() == "One.")
    q.reply.fp.raw._sock.shutdown(2)
    studio.stop(q)
    assert studio.turns()[0]["assistant"] == "One."
    again = StudioKernel(workspace_root=studio.workspace, adapter=OpenAIFallbackAdapter(base_url=model.url), state_dir=studio.workspace.parent / "state")
    assert again.threads["t"]["turns"][0]["receipt"]["stopped"] == {"files": []}  # also after a restart
    again.time_machine.close()


def test_incognito_keeps_nothing(studio: Studio, model: Model) -> None:
    model.scripts = [[("text", "One."), HOLD]]
    q = studio.ask("First?", ephemeral=True)
    assert model.holding.wait(10) and studio.stop(q)["ok"]
    done = q.end()
    assert not done["persisted"] and "stopped" in done["receipt"] and "t" not in studio.kernel.threads


# --- tools ---

def test_stops_at_every_point_of_an_answer_with_tools(studios: Any, model: Model) -> None:
    rounds = [
        [("think", "hm "), ("text", "Look. "), ("text", "Now. "), ("call", "read_workspace_file", {"path": "words.py"}), ("end",)],
        [("think", "so "), ("text", "It is "), ("text", "one."), ("end",)],
    ]
    as_text = [("text", '<tool_call>{"name": "read_workspace'), ("text", '_file", "arguments": {"path": "words.py"}}</tool_call>')]  # what llama.cpp gets
    whole, seen, rng = "Look. Now. \n\nIt is one.", {"stopped": 0, "whole": 0, "empty": 0, "second": 0}, random.Random(24)
    begun = time.monotonic()
    for service, adapter in SERVICES.items():
        s = studios(adapter(model.url))
        script = [[*rounds[0][:3], *as_text, ("end",)], rounds[1]] if service == "llama.cpp" else rounds
        model.pace = 0.0
        s.ask("Warm up", thread="w").end()
        model.scripts, model.pace = [list(r) for r in script], 0.004
        t0 = time.monotonic()
        assert s.ask("How long", thread="w").end()["ok"]
        takes = time.monotonic() - t0
        for n in range(44):
            thread, model.scripts, asked = f"t{n}", [list(r) for r in script], len(model.asked)
            q = s.ask("First?", thread=thread)
            time.sleep(rng.random() * takes * 1.1)
            assert s.stop(q) == {"ok": True, "running": False}
            done = q.end()
            time.sleep(0.05)  # a request that left just before Stop reaches the model's list a moment later
            sent, events = len(model.asked) - asked, len(q.events)
            turn, = s.turns(thread)
            stopped = "stopped" in turn["receipt"]
            assert done["ok"] is not stopped and not [e for e in q.events if e[0] == "error"]
            if stopped:
                assert whole.startswith(turn["assistant"]) and turn["assistant"].strip() == q.text().strip()
            else:
                assert q.text() == whole
            model.scripts = []
            assert s.ask("Second?", thread=thread).end()["ok"]
            assert len(model.asked) == asked + sent + 1 and len(q.events) == events  # nothing went on behind it
            words = in_words(model.asked[-1])
            assert [w for w, _ in words] == ["user", "model", "user"] and words[2][1] == "Second?"
            assert words[1][1].endswith((HERE, BEFORE)) is stopped
            seen["stopped" if stopped else "whole"] += 1
            seen["empty"] += stopped and not turn["assistant"]
            seen["second"] += stopped and sent == 2
        assert not s.kernel.answers._running and not s.kernel.perf.active_streams and not s.kernel._asking
    assert seen["stopped"] + seen["whole"] == 220 and min(seen.values()) >= 5, (seen, time.monotonic() - begun)


def test_an_open_question_is_answered_with_no(studio: Studio, model: Model, monkeypatch: pytest.MonkeyPatch) -> None:
    ran = []
    monkeypatch.setattr(studio.kernel, "_execute_core_tool", lambda name, *a, **k: ran.append(name) or {"ok": True, "result": {}})
    monkeypatch.setattr(studio.kernel.guardrails, "get_webmcp_tier", lambda name: "confirm")
    model.scripts = [[("text", "May I?"), ("call", "book.add_margin_comment", {"path": "words.py", "text": "x"}), ("end",)]]
    q = studio.ask("First?")
    until(lambda: studio.kernel.pending_approvals)
    (name, asked), = studio.kernel.pending_approvals.items()
    assert studio.stop(q) == {"ok": True, "running": False} and "stopped" in q.end()["receipt"]
    late = studio.post("/api/studio/approvals/resolve", {"approval_id": name, "call_id": asked["call_id"], "args_sha256": asked["args_sha256"], "approved": True})
    assert not late.get("ok") and not ran and len(model.asked) == 1
    assert not studio.kernel.get_state()["pendingApprovals"] and studio.turns()[0]["assistant"] == "May I?"


def test_a_program_outside_is_left_behind() -> None:
    answers, go = stopping.Answers(), threading.Event()
    with answers.begin("t") as answer:
        assert stopping.leave_behind(lambda: 3) == 3
        with pytest.raises(KeyError):
            stopping.leave_behind(lambda: {}["x"])
        threading.Timer(0.1, answer.stop).start()
        t0 = time.monotonic()
        with pytest.raises(stopping.Stopped):
            stopping.leave_behind(lambda: go.wait(20))
        assert time.monotonic() - t0 < 2
    go.set()


def test_a_step_that_cannot_be_interrupted(studio: Studio, model: Model, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stopping, "WAIT_S", 0.2)
    go, begun = threading.Event(), threading.Event()
    monkeypatch.setattr(studio.kernel, "_execute_core_tool", lambda *a, **k: begun.set() or go.wait(20) and {"ok": True, "result": {}})
    model.scripts = [[("text", "Look."), ("call", "list_workspace_files", {}), ("end",)]]
    q = studio.ask("First?")
    until(begun.is_set)  # not only told: before it has begun, Stop ends the answer without it
    assert studio.stop(q) == {"ok": True, "running": True}
    threading.Timer(0.3, go.set).start()
    assert studio.ask("Second?").end()["ok"]  # waits until the first is in the conversation
    assert [t["user"] for t in studio.turns()] == ["First?", "Second?"] and in_words(model.asked[-1])[1] == ("model", f"Look.\n\n{HERE}")


def test_files_are_compiled_one_by_one(studio: Studio, model: Model, monkeypatch: pytest.MonkeyPatch) -> None:
    """The file that is being compiled gets done, the next one does not begin, and the question is not sent."""
    k, begun, go, compiled = studio.kernel, threading.Event(), threading.Event(), []
    for n in range(3):
        (studio.workspace / f"f{n}.py").write_text("x = 1\n" * 400)
        k.mount_file(f"f{n}.py", tier="T1", actor="human")
    real = k.adapter.extract_brick

    def slow(*a: Any, **kw: Any) -> Any:
        compiled.append(1)
        begun.set()
        go.wait(20)
        return real(*a, **kw)

    k._last_sync_fast_key = None
    monkeypatch.setattr(k.adapter, "extract_brick", slow)
    q = studio.ask("First?", context_mode="kv_os")
    assert begun.wait(10)
    threading.Timer(0.2, go.set).start()
    assert studio.stop(q) == {"ok": True, "running": False}
    assert "stopped" in q.end()["receipt"] and len(compiled) == 1 and not model.asked
    assert studio.ask("Second?", context_mode="kv_os").end()["ok"] and BEFORE in in_words(model.asked[0])[-1][1]


# --- the coding agent ---

def run_agent(s: Studio, message: str, **more: Any) -> Question:
    return Question(s, "/api/studio/agent/run", {"message": message, "context_mode": "legacy", "auto_approve_writes": True, "auto_approve_commands": True, **more})


def test_the_coding_agents_command_ends_with_all_it_started(studio: Studio, model: Model) -> None:
    pids = studio.workspace / "pids"
    command = f"sleep 60 & echo $! > {pids}.new; echo $$ >> {pids}.new; mv {pids}.new {pids}; wait"
    edit = {"path": "words.py", "old_text": "A = 1", "new_text": "A = 2"}
    model.scripts = [[("call", "edit_file", edit), ("end",)], [("text", "I try it."), ("call", "run_command", {"command": command}), ("end",)]]
    q = run_agent(studio, "First?")
    until(pids.exists)
    t0 = time.monotonic()
    assert studio.post("/api/studio/agent/abort", {})["ok"]
    done = q.end()
    assert time.monotonic() - t0 < 5 and done["aborted"] and len(model.asked) == 2
    for pid in map(int, pids.read_text().split()):
        state = Path(f"/proc/{pid}/stat")
        assert not state.exists() or state.read_text().rsplit(")", 1)[1].split()[0] == "Z"
    turn = studio.turns(done["thread_id"])[0]
    assert "words.py" in turn["receipt"]["stopped"]["files"] and (studio.workspace / "words.py").read_text() == "A = 2\n"
    assert run_agent(studio, "Second?", thread_id=done["thread_id"]).end()["ok"]
    assert "What it had changed in files stays.]" in json.dumps(model.asked[-1])


@pytest.mark.parametrize("before", [[], [("text", "I will ")]], ids=["first word", "writing"])
def test_the_coding_agent_is_waiting(studio: Studio, model: Model, before: list[Any]) -> None:
    model.scripts = [[*before, HOLD]]
    q = run_agent(studio, "First?")
    assert model.holding.wait(10)
    if before:  # the model has sent it, KVDeck still has to read it
        until(lambda: "I will" in json.dumps(q.events[1:]))
    assert studio.post("/api/studio/agent/amend", {"new_request": "Rather B"})["ok"]
    assert studio.post("/api/studio/agent/followup", {"message": "Then C"})["ok"]
    t0 = time.monotonic()
    assert studio.post("/api/studio/agent/abort", {})["ok"]
    done = q.end()
    assert time.monotonic() - t0 < 2.5 and model.gone.wait(2) and done["aborted"]
    assert studio.turns(done["thread_id"])[0]["assistant"] == ("I will" if before else "")
    waited = ["Rather B", "Then C"]  # nothing that the person typed disappears
    assert done["not_read"] == waited == studio.turns(done["thread_id"])[0]["receipt"]["stopped"]["not_read"]


def test_the_coding_agent_asks(studio: Studio, model: Model) -> None:
    studio.kernel.update_studio_config({"agent_commands": "ask"})
    model.scripts = [[("call", "run_command", {"command": "touch made"}), ("end",)]]
    q = run_agent(studio, "First?", auto_approve_commands=False, interactive_approvals=True)
    until(lambda: studio.kernel.pending_approvals)
    t0 = time.monotonic()
    assert studio.kernel.pending_approvals and studio.post("/api/studio/agent/abort", {})["ok"]
    assert q.end()["aborted"] and time.monotonic() - t0 < 5 and not (studio.workspace / "made").exists()


# --- the route to services with a key of their own ---

def test_studios_route_to_other_services(studio: Studio, model: Model, monkeypatch: pytest.MonkeyPatch) -> None:
    cloud = studio.http.cloud_manager
    monkeypatch.setattr(type(cloud), "enable_cloud_models", True)
    monkeypatch.setattr(cloud.secret_store, "get_secret", lambda pid: ("k", "env"))
    monkeypatch.setattr(cloud, "openrouter_chat_url", f"{model.url}/api/v1/chat/completions")
    cloud._settings["providers"]["openrouter"].update(base_url="", default_model="m")
    model.scripts = [[HOLD]]
    q = studio.ask("First?", cloud_provider="openrouter")
    assert model.holding.wait(10) and studio.stop(q) == {"ok": True, "running": False}
    done = q.end()
    assert not done["ok"] and "stopped" in done["receipt"] and model.gone.wait(2)
    assert studio.turns()[0]["user"] == "First?" and stopping.as_told(studio.turns())[0]["assistant"] == BEFORE


# --- nothing changes for others ---

@pytest.mark.parametrize("service", SERVICES)
def test_the_request_is_the_same_byte_for_byte(model: Model, service: str) -> None:
    def ask() -> Any:
        list(SERVICES[service](model.url).stream_completion(model_id="m", messages=[{"role": "user", "content": "Hi"}], max_tokens=262144))
        path, headers, body = model.raw.pop()
        return path, headers, re.sub(r', "kvlink_agent_id": "kvdeck-[0-9a-f]{12}"', "", body)  # every answer has its own name

    plain = ask()
    with stopping.Answers().begin("t"):
        assert ask() == plain


# --- the page ---

PAGE = """
import { createStopper, stoppedLine, escIsTaken } from "%s";
import assert from "node:assert";
const tick = (ms = 0) => new Promise((r) => setTimeout(r, ms));
const doc = { querySelectorAll: () => [], getElementById: () => null };
let told = [], reply = async () => ({ ok: true, running: false }), changes = 0, quiet = 0, speaking = false;
const s = createStopper({ doc, stopOnServer: (id) => (told.push(id), reply()), onChange: () => changes++, silence: () => quiet++, isSpeaking: () => speaking });
const key = (more = {}) => { let used = false; s.onKey({ key: "Escape", preventDefault: () => (used = true), ...more }, more.taken); return used; };

assert(!key()); // nothing runs
let run = s.begin(); run.named("a1");
for (const no of [{ isComposing: true }, { keyCode: 229 }, { defaultPrevented: true }, { taken: true }, { key: "Enter" }]) assert(!key(no));
assert(key()); s.stop(); s.stop();
await tick(); run.end(); await tick();
assert.deepEqual(told, ["a1"]); // once, however often it is pressed
assert(!run.signal.aborted && !run.note());

run = s.begin(); run.named("a2"); reply = async () => ({ ok: true, running: true });
await s.stop();
assert(run.signal.aborted && run.kept() && run.note().includes("still ending")); run.end();

run = s.begin(); run.named("a3"); reply = async () => { throw new Error("no"); };
await s.stop();
assert(run.signal.aborted && !run.kept() && run.note().includes("may still be writing")); run.end();

run = s.begin(); run.named("a4"); reply = () => new Promise(() => {}); // no reply at all
const t0 = Date.now(); await s.stop();
assert(run.signal.aborted && run.note() && Date.now() - t0 < 6000); run.end();

assert(!s.ending()); run = s.begin(); run.named("a5"); assert(!s.ending()); s.stop(); // what is sent now waits and is the next question
let next = false; s.ending().then(() => (next = true)); await tick(); assert(!next); run.end(); await tick(); assert(next && !s.ending());

speaking = true; assert(key()); assert.equal(quiet, 1); // the sound ends, also when nothing is being written

assert.equal(stoppedLine({ content: "x", receipt: {} }), "");
assert.equal(stoppedLine({ content: "x", receipt: { stopped: { files: [] } } }), "Stopped");
assert.equal(stoppedLine({ content: "", receipt: { stopped: { files: ["a"] } } }), "Stopped before the first word · 1 changed file stays changed");
assert.equal(stoppedLine({ content: "x", receipt: { stopped: { files: ["a"], ended: true, done: "Until then it had changed a." } } }), "KVDeck was closed while this was being written. Until then it had changed a.");

const page = (el, open = []) => ({ activeElement: el, body: { classList: { contains: () => false } }, querySelectorAll: () => open });
assert(!escIsTaken(page(null)) && !escIsTaken(page({ id: "chat-input", tagName: "TEXTAREA" })));
assert(escIsTaken(page({ id: "other", tagName: "TEXTAREA" })) && escIsTaken(page({ id: "", tagName: "DIV", isContentEditable: true })));
assert(escIsTaken(page(null, [{ getClientRects: () => [1] }])) && !escIsTaken(page(null, [{ getClientRects: () => [] }])));
console.log("fine");
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not here")
def test_the_page() -> None:
    code = PAGE % (ROOT / "studio_v2" / "modules" / "stop_answer.js").as_uri()
    done = subprocess.run(["node", "--input-type=module", "-e", code], capture_output=True, text=True, timeout=30)
    assert done.stdout == "fine\n", done.stderr[-2000:]


def test_the_switch_of_the_page_sends_the_question_to_the_coding_agent(studio: Studio, model: Model) -> None:
    """With the page's own client: what the agent writes comes as an ordinary answer, Stop knows it by its name, and nothing else is asked."""
    page = r"""
      const [client, address, token] = process.argv.slice(1), real = globalThis.fetch, urls = [];
      globalThis.window = { __STUDIO_HUMAN_TOKEN__: token };
      globalThis.fetch = (url, how) => (urls.push(url), real(`http://${address}${url}`, how));
      const { api, requestJson } = await import(client);
      const events = [], named = [];
      const ask = (message, codingAgent, onEvent) => api.streamChat({ message, contextMode: "legacy", codingAgent }, { onNamed: (id) => named.push(id), onEvent });
      await ask("Edit it", true, (name, said) => events.push([name, said]));
      const done = events.at(-1)[1];
      const shown = { content: events.filter(([n]) => n === "content").map(([, p]) => p.delta).join(""), steps: events.filter(([n]) => n === "step").map(([, p]) => p.text) };
      let stopped;
      await ask("And now?", true, (name, said) => {
        if (name === "content") requestJson("/api/studio/chat/stop", { method: "POST", body: { answer_id: named.at(-1) } });
        if (name === "done") stopped = said.turn.receipt.stopped;
      });
      await ask("Only a question", false, () => {});
      console.log(JSON.stringify({ urls: urls.filter((u) => !u.includes("stop")), named, shown, turn: [done.turn.content, done.turn.thread_id, Boolean(done.turn.id)], stopped, others: [...new Set(events.map(([n]) => n))] }));"""
    edit = {"path": "words.py", "old_text": "A = 1", "new_text": "A = 2"}
    model.scripts = [[("text", "I look."), ("call", "edit_file", edit), ("end",)], [("text", "Done."), ("end",)], [("text", "Well"), HOLD]]
    client = (Path(__file__).resolve().parents[1] / "studio_v2/modules/api_client.js").as_uri()
    ran = subprocess.run(["node", "--input-type=module", "-e", page, client, studio.address, studio.headers["X-Studio-Human-Token"]], capture_output=True, text=True, timeout=60)
    assert ran.returncode == 0, ran.stderr[-1500:]
    out = json.loads(ran.stdout)
    assert out["urls"] == ["/api/studio/agent/run"] * 2 + ["/api/studio/chat"] and all(n.startswith("ans_") for n in out["named"])
    assert "Done." in out["shown"]["content"] and out["shown"]["steps"] == ["edit_file · words.py"] and set(out["others"]) <= {"content", "think", "step", "files", "card_full", "done"}
    kept = studio.turns(out["turn"][1])
    assert (studio.workspace / "words.py").read_text() == "A = 2\n" and out["turn"][0] == kept[0]["assistant"] and out["turn"][2]
    assert out["stopped"] == kept[1]["receipt"]["stopped"] and kept[1]["assistant"] == "Well"

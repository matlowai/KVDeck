"""While nobody waits, the server reads up to the end of the conversation, with what the model thought before. Then the next question reads only what is new.

No network, no GPU: the real kernel and the real clients against a pretended server on this computer. It thinks, keeps its reading at the places that
it is told (or, as vLLM does, all of it) and counts what it has to read anew."""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from kvlink import kept_start
from kvlink.studio import adapters, brick_fronts as bf, read_ahead, thought_sums, thoughts
from kvlink.studio.adapters import AnthropicAdapter, HeliosAdapter, OpenAIFallbackAdapter, OpenRouterAdapter
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import AGENT_FRONT, STUDIO_SYS_PROMPT, StudioKernel
from kvlink.studio.read_ahead import ENDS

from test_hidden_from_models import page, rule
from test_on_save import until
from test_os_brick_fronts import Engine
from test_read_ahead import ROOM

LONG = "".join(f"Case {i}: the value {i * 7919 % 10007} is taken from table {i * 31 % 977}.\n" for i in range(150))  # about 3,000 tokens
CHAT, AGENT = STUDIO_SYS_PROMPT, AGENT_FRONT
PIECES: set[str] = set()  # the last messages of requests that were cut on purpose


class Thinks(Engine):
    """`script`: (what it thinks, what it says or a list of calls) for each question of a person. A question of KVDeck itself has nothing of it."""

    def __init__(self, kind: str) -> None:
        super().__init__()
        self.kind = kind  # who the list of models says it is
        self.kept: set[Any] = set()  # the beginnings that it has read
        self.gate = threading.Event()  # shut: it does not come to the first word of what is read ahead
        self.gate.set()
        self.slow = 0.0  # seconds for a sum-up
        self.anew: list[int] = []  # for each question of a person: tokens that it had to read
        self.slots: Any = None  # what llama.cpp's `/slots` says: called for each look
        self.counted = (0, 0)  # of the last request: its tokens, and those that were there

    def post(self, path: str, body: dict, timeout: float = 0) -> tuple[int, dict]:
        return super().post(path, body, timeout) if path != "/v1/kv/extract" or "body_text" in body else (400, {"error": "no text"})

    def reads(self, body: dict) -> int:
        behind = tuple(body.get("kvlink_brick_ids") or ())
        ids = self.ids(json.dumps(body["messages"][:-1]) * (not behind) + str(body["messages"][-1]["content"]))
        places = [*(body.get("message_boundaries") or ()), len(ids)] if self.kind == "flare" else range(1, len(ids) + 1)
        beginnings = {p: hash((behind, tuple(ids[:p]))) for p in places}
        there = max((p for p in range(1, len(ids) + 1) if hash((behind, tuple(ids[:p]))) in self.kept), default=0)
        self.kept |= set(beginnings.values())
        self.counted = len(ids), there
        return len(ids) - there


def ahead(body: dict) -> bool:
    return str(body["messages"][-1]["content"]).endswith(ENDS) or a_piece(body)


def a_piece(body: dict) -> bool:
    """Only the beginning, for a server with one place: it does not come as far as the question."""
    return str(body["messages"][-1]["content"]) in PIECES


def sums_up(body: dict) -> bool:
    return str(body["messages"][0]["content"]).startswith(thought_sums.ORDER[:40])


def text(body: dict) -> str:
    return "\n".join(str(m["content"]) for m in body["messages"])


@pytest.fixture()
def start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., Any]]:
    monkeypatch.setattr("kvlink.host_memory.room_above_floor", lambda need: True)
    monkeypatch.setattr(bf, "REPAIR_SECONDS", 0.05)
    monkeypatch.setattr(bf, "IDLE_SECONDS", 0.2)
    monkeypatch.setattr(bf, "OLD_LINES_SECONDS", 0.1)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    cut = adapters._beginning

    def beginning(messages: list[dict[str, Any]], letters: int) -> Any:
        if (first := cut(messages, letters)) is not None:
            PIECES.add(first[-1]["content"])
        return first

    PIECES.clear()
    monkeypatch.setattr(adapters, "_beginning", beginning)
    ws = tmp_path / "ws"
    ws.mkdir()
    for name in ("one.md", "two.md", "three.md"):
        (ws / name).write_text(page(name))
    servers, kernels = [], []

    def begin(kind: str = "flare", *script: Any, how: str = "full", chat: bool = True) -> Any:
        engine = Thinks(kind)

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                pass

            def answer(self, code: int, obj: dict) -> None:
                raw = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path == "/v1/models":
                    who = {"flare": {"core_parameters": {"steering_scale": 0.0}}} if kind == "flare" else {"owned_by": kind}
                    return self.answer(200, {"data": [{"id": "qwen4", "max_model_len": 262_144, **who}]})
                if self.path == "/v1/kv/bricks" and kind == "flare":
                    return self.answer(200, {"bricks": [{"brick_id": h, "tier": "vram", "vram_bytes": 1, "n_tokens": 1, "n_pages": 1} for h in engine.held]})
                if self.path == "/slots" and engine.slots is not None:
                    return self.answer(200, engine.slots())
                return self.answer(404, {"error": "unknown"})

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                if self.path != "/v1/chat/completions":
                    return self.answer(*engine.post(self.path, body))
                engine.requests.append((self.path, body))
                engine.chats.append(body)
                if why := engine.refusal(body):
                    engine.refused.append(why)
                    return self.answer(409, {"error": why})
                engine.joined = [engine.held[i] for i in body.get("kvlink_brick_ids") or []]
                thinks, says = ("", "Decided: the option goes first.") if sums_up(body) else ("Hm.", "Done.")
                anew = engine.reads(body)
                if sums_up(body):
                    time.sleep(engine.slow)
                if ahead(body):
                    engine.gate.wait(10)
                elif not sums_up(body):
                    engine.anew.append(anew)
                    thinks, says = engine.script.pop(0) if engine.script else ("Hm.", "Done.")
                calls = [] if isinstance(says, str) else says
                deltas = [{thinking: thinks}] * bool(thinks) + [{"content": says} if not calls else {"tool_calls": [
                    {"index": i, "id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}} for i, (n, a) in enumerate(calls)]}]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                try:
                    for d, end in (*((d, None) for d in deltas), ({}, "tool_calls" if calls else "stop")):
                        self.wfile.write(f"data: {json.dumps({'choices': [{'index': 0, 'delta': d, 'finish_reason': end}]})}\n\n".encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                except OSError:
                    pass  # closed at the first word

        thinking = "reasoning" if kind == "library" else "reasoning_content"
        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, args=(0.01,), daemon=True).start()
        servers.append(srv)
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        k: Any = StudioKernel(ws, adapter=HeliosAdapter(url) if kind == "flare" else OpenAIFallbackAdapter(url, default_model="qwen4"), state_dir=tmp_path / f"state{len(kernels)}",
                              guardrails=GuardrailsEngine(ws, audit_path=tmp_path / "a.jsonl", floor_path=tmp_path / "none.json"))
        kernels.append(k)
        k.engine, k.said = engine, dict(ROOM)
        if kind == "flare":
            monkeypatch.setattr(k.adapter, "metrics", lambda: dict(k.said))
        k.update_studio_config({"keep_thinking": how})
        if chat:  # so the person uses the chat, too
            asks(k)
            k.create_thread(title="New")
            rests(k)
            engine.chats.clear()
            engine.anew.clear()
        k.mount_file("one.md")
        engine.script = list(script)
        return k

    yield begin
    for k in kernels:
        k.engine.gate.set()
        k.close()
    for srv in servers:
        srv.shutdown()
        srv.server_close()


def works(k: Any, question: str = "Go on.") -> list[dict]:
    """The requests of one run of the agent."""
    n = len(k.engine.chats)
    out = list(k.run_coding_agent_turn(question, auto_approve_writes=True, auto_approve_commands=True, context_mode="kv_os"))
    assert out[-1][0] == "done" and not [p for e, p in out if e == "error"]
    return [c for c in k.engine.chats[n:] if not ahead(c) and not sums_up(c)]


def asks(k: Any, question: str = "What else?") -> dict:
    """The first request of one question in the chat."""
    n = len(k.engine.chats)
    out = list(k.stream_chat(question, context_mode="kv_os"))
    assert out[-1][0] == "done" and out[-1][1]["ok"], out[-1]
    return next(c for c in k.engine.chats[n:] if not ahead(c) and not sums_up(c))


def read(k: Any, who: str = "") -> list[dict]:
    """The first request of each reading ahead, for the agent or for the chat."""
    out = [c for c in k.engine.chats if text(c).endswith(ENDS[0])]
    return [c for c in out if who == "" or ("CODING AGENT" in text(c) or "coding agent" in text(c)[:400]) == (who == "agent")]


def rests(k: Any) -> None:
    """Nothing is stored or read any more."""
    assert until(lambda: not k._to_store and not k.in_the_way() and not k.read_ahead.later)
    n, end = -1, time.monotonic() + 10
    while n != len(k.engine.requests):
        assert time.monotonic() < end, "the server is asked again and again"
        n = len(k.engine.requests)
        time.sleep(0.4)


def stored_for(k: Any, front: str) -> list[str]:
    return [b["body_text"] for b in k.engine.extracts if b.get("chat_prefix_system") == front]


READ_TWO = [("read_file", {"path": "two.md"})]
EVERY = pytest.mark.parametrize("kind", ["flare", "vllm", "sglang", "llamacpp"])


# --- what it is for


@EVERY
def test_the_next_request_to_the_agent_reads_only_what_is_new(start: Any, kind: str) -> None:
    k = start(kind, (LONG, READ_TWO), ("Now I know.", "It is so."))
    works(k, "What is in two.md?")
    rests(k)
    k.engine.anew.clear()
    [asked] = works(k, "Sure?")
    assert LONG[:200] in text(asked) and "Case 149:" in text(asked)
    after = text(asked).split("Case 149:")[1]
    assert k.engine.anew[0] < len(k.engine.ids(after)) + 60  # what stands behind the thinking, and one line


@EVERY
def test_the_first_question_in_the_chat_reads_only_what_is_new(start: Any, kind: str) -> None:
    k = start(kind, (LONG, READ_TWO), ("Now I know.", "It is so."))
    works(k, "What is in two.md?")
    rests(k)
    k.engine.anew.clear()
    stored = len(k.engine.extracts)
    asked = asks(k, "In one sentence?")
    assert "Case 149:" in text(asked) and k.engine.anew[0] < 40 and len(k.engine.extracts) == stored  # its files are there too
    [was] = read(k, "chat")
    assert text(asked).startswith(text(was).removesuffix(ENDS[0]))
    for key in ("kvlink_brick_ids", "kvlink_compose_mode", "kvlink_tail_only", "message_boundaries", "model", "tools"):
        assert was.get(key) == asked.get(key), key


def test_a_question_that_comes_at_once_finds_the_place_of_the_last_one(start: Any) -> None:
    """The same files, and nothing was read ahead: what the last request of the agent brought along is not read once more."""
    k = start("flare", (LONG, "It is so."), ("Hm.", "Yes."), ("Hm.", "Yes, really."))
    k.read_ahead.go = lambda: None
    works(k, "How is it?")
    works(k, "Sure?")
    k.engine.anew.clear()
    [asked] = works(k, "Really?")
    assert "Case 149:" in text(asked) and k.engine.anew[0] < 200 < len(k.engine.ids(LONG))


def test_after_an_answer_of_the_chat_too(start: Any) -> None:
    k = start("flare", (LONG, "It is so."), ("Hm.", "Yes."))
    asks(k, "How is it?")
    rests(k)
    assert len(read(k, "chat")) == 1 and not read(k, "agent")
    k.engine.anew.clear()
    asks(k, "Sure?")
    assert k.engine.anew[0] < 40


# --- when it is worth it


def test_less_thinking_is_left_to_the_question(start: Any) -> None:
    k = start("flare", (LONG[:1_500], READ_TWO), ("Hm.", "It is so."))
    works(k, "What is in two.md?")
    rests(k)
    assert not read(k, "chat") and all("Case 1:" not in text(c) for c in read(k))
    assert all(len(c.get("message_boundaries") or [1]) == 1 for c in works(k, "Sure?"))


def test_a_short_answer_after_a_long_one_costs_nothing_more(start: Any) -> None:
    k = start("flare", (LONG, "It is so."), ("Hm.", "Yes."))
    works(k, "How is it?")
    rests(k)
    n = len(read(k))
    assert n == 2
    works(k, "Sure?")
    rests(k)
    assert len(read(k)) == n
    k.engine.anew.clear()
    works(k, "Really?")
    asks(k, "And?")
    assert max(k.engine.anew) < 200


def test_nothing_for_a_chat_that_nobody_uses(start: Any) -> None:
    k = start("flare", (LONG, READ_TWO), ("Hm.", "It is so."), chat=False)
    works(k, "What is in two.md?")
    rests(k)
    assert read(k, "agent") and not read(k, "chat") and not any("two.md-TEXT" in t for t in stored_for(k, CHAT))


def test_nothing_for_a_helper_of_another_program_and_no_chat_from_a_terminal(start: Any) -> None:
    k = start("flare", (LONG, READ_TWO), ("Hm.", "It is so."), (LONG, "Yes."))
    list(k.run_coding_agent_turn("What is in two.md?", context_mode="kv_os", gate=lambda tool, call: True))
    rests(k)
    assert not any("Case 1:" in text(c) for c in read(k))
    k.read_ahead.agent_only = True
    works(k, "Sure?")
    rests(k)
    assert any("Case 1:" in text(c) for c in read(k, "agent")) and not read(k, "chat")


@pytest.mark.parametrize("kind", ["flare", "vllm"])
def test_off_is_as_before(start: Any, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    monkeypatch.setattr(kept_start, "WORTH_KEEPING", 1)  # the project is small

    def sent(how: str, takes: bool) -> list[dict]:
        k = start(kind, (LONG, READ_TWO), ("Hm.", "It is so."), (LONG, "Yes."), how=how)
        k.adapter.takes_thinking = lambda model: takes
        works(k, "What is in two.md?")
        rests(k)
        asks(k, "Sure?")
        rests(k)
        works(k, "Really?")
        rests(k)
        return [{key: v for key, v in c.items() if key != "kvlink_agent_id"} for c in k.engine.chats]

    off = sent("off", True)
    assert off == sent("full", False) and "Case 1:" not in json.dumps(off)
    assert [ahead(c) for c in off].count(True) == (4 if kind == "flare" else 0)  # after each run the rules and the table, with both ends


# --- nobody waits for it, and nothing leaves for it


@pytest.mark.parametrize("who", ["agent", "chat"])
@pytest.mark.parametrize("kind", ["flare", "vllm"])
def test_a_question_ends_it_at_once(start: Any, kind: str, who: str) -> None:
    k = start(kind, (LONG, READ_TWO), ("Hm.", "It is so."))
    k.engine.gate.clear()
    works(k, "What is in two.md?")
    assert until(lambda: read(k))
    line, began = k.read_ahead._line, time.monotonic()
    works(k, "Sure?") if who == "agent" else asks(k, "Sure?")
    assert time.monotonic() - began < 5 and line.stopped and until(lambda: k.read_ahead._line is not line, 2)
    assert not [c for c in k.engine.chats if text(c).endswith(ENDS[1])] and len(read(k)) == 1


def test_a_question_while_the_files_are_stored_for_the_chat(start: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    k = start("flare", (LONG, [("read_file", {"path": "two.md"}), ("read_file", {"path": "three.md"})]), ("Hm.", "It is so."))
    old, inside, go_on, n = k.engine.post, threading.Event(), threading.Event(), len(stored_for(k, CHAT))

    def post(path: str, body: dict, timeout: float = 0) -> Any:
        if path == "/v1/kv/extract" and body.get("chat_prefix_system") == CHAT:
            inside.set()
            go_on.wait(10)
        return old(path, body)

    monkeypatch.setattr(k.engine, "post", post)
    works(k, "What is in them?")
    assert inside.wait(5)
    began = time.monotonic()
    works(k, "Sure?")
    assert time.monotonic() - began < 5
    go_on.set()
    k.read_ahead.stop()
    assert until(lambda: k.read_ahead._line is None) and len(stored_for(k, CHAT)) <= n + 1  # the file that it was at, and no other one


def test_what_is_stored_by_then_is_not_stored_again(start: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    k = start("flare", (LONG, [("read_file", {"path": "two.md"}), ("read_file", {"path": "three.md"})]), ("Hm.", "It is so."))
    old, inside, go_on = k.engine.post, threading.Event(), threading.Event()

    def post(path: str, body: dict, timeout: float = 0) -> Any:
        if path == "/v1/kv/extract" and body.get("chat_prefix_system") == CHAT and "three.md-TEXT" in body.get("body_text", ""):
            inside.set()
            go_on.wait(10)
        return old(path, body)

    monkeypatch.setattr(k.engine, "post", post)
    works(k, "What is in them?")
    assert inside.wait(5)
    stop = k.read_ahead.stop

    def stops() -> None:  # and it is over before the question looks what is there
        stop()
        go_on.set()
        assert until(lambda: k.read_ahead._line is None)

    monkeypatch.setattr(k.read_ahead, "stop", stops)
    asks(k, "Sure?")
    assert [sum(f"### FILE: {name}" in t for t in stored_for(k, CHAT)) for name in ("two.md", "three.md")] == [1, 1]


def test_only_when_the_server_answers_nobody(start: Any) -> None:
    k = start("flare", (LONG, READ_TWO), ("Hm.", "It is so."))
    k.said = {**ROOM, "flare_active_requests": 1}  # another program's agent works there
    works(k, "What is in two.md?")
    time.sleep(1)
    assert not read(k) and k.read_ahead.later
    k.said = dict(ROOM)
    rests(k)
    assert read(k, "agent") and read(k, "chat")


def test_the_server_needs_a_moment_to_see_that_a_connection_was_closed(start: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    k = start("flare", (LONG, READ_TWO), ("Hm.", "It is so."))
    old = k.engine.reads

    def reads(body: dict) -> int:
        if ahead(body):
            k.said = {**ROOM, "flare_active_requests": 1}
            threading.Timer(0.5, lambda: setattr(k, "said", dict(ROOM))).start()
        return old(body)

    monkeypatch.setattr(k.engine, "reads", reads)
    works(k, "What is in two.md?")
    rests(k)
    assert len(read(k, "agent")) == len(read(k, "chat")) == 1


def test_no_file_leaves_a_full_card_for_it(start: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    k = start("flare", (LONG, READ_TWO), ("Hm.", "It is so."))
    gone: list[Any] = []
    old, drop = k.read_ahead.go, k.adapter.drop_now

    def go() -> None:
        k.kept.for_all = lambda room: room.free - 1  # one page is free beside what the next answer needs
        k.adapter.drop_now = lambda *a, **kw: gone.append(a) or drop(*a, **kw)
        old()

    monkeypatch.setattr(k.read_ahead, "go", go)
    works(k, "What is in two.md?")
    rests(k)
    assert not any("two.md-TEXT" in t for t in stored_for(k, CHAT)) and not gone and read(k, "agent") and not read(k, "chat")
    assert k.stores_for_agent() and {b["file"] for b in k.active_bricks if b.get("file")} == {"one.md", "two.md"}


def test_the_server_refuses_a_file_for_the_chat(start: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    k = start("flare", (LONG, READ_TWO), ("Hm.", "It is so."))
    old = k.engine.post
    monkeypatch.setattr(k.engine, "post", lambda path, body, timeout=0: (503, {"error": "no pages"}) if path == "/v1/kv/extract" and body.get("chat_prefix_system") == CHAT else old(path, body))
    works(k, "What is in two.md?")
    until(lambda: not k.read_ahead.later, 20)
    rests(k)
    assert not read(k, "chat") and k.stores_for_agent() and not k._not_stored() and works(k, "Sure?")
    assert {b["file"] for b in k.active_bricks if b.get("file")} == {"one.md", "two.md"}


def test_what_is_stored_afterwards_is_for_the_agent_again(start: Any) -> None:
    k = start("flare", (LONG, READ_TWO), ("Hm.", "It is so."))
    works(k, "What is in two.md?")
    rests(k)
    assert read(k, "chat") and k.stores_for_agent()
    had, n = len(stored_for(k, CHAT)), len(stored_for(k, AGENT))
    works(k, "Sure?")
    assert (len(stored_for(k, CHAT)), len(stored_for(k, AGENT))) == (had, n)  # and nothing is stored twice


def test_nothing_is_left_when_studio_ends(start: Any) -> None:
    k = start("flare", (LONG, READ_TWO), ("Hm.", "It is so."))
    k.engine.gate.clear()
    works(k, "What is in two.md?")
    assert until(lambda: read(k))
    line = k.read_ahead._line
    k.close()
    assert line.stopped and until(lambda: k.read_ahead._line is None, 2)


# --- its place in the order


def test_files_behind_an_old_line_come_first(start: Any) -> None:
    k = start("flare")
    for name in ("two.md", "three.md"):
        k.mount_file(name)
    k.store_when_quiet()
    rests(k)
    first = (k.workspace_root / "one.md").read_text().splitlines()[2]
    k.engine.script = [(LONG, [("edit_file", {"path": "one.md", "old_text": first, "new_text": "Another line."})]), ("Hm.", "Changed.")]
    works(k, "Change one.md.")
    assert until(lambda: read(k), 20)
    rests(k)
    assert not k._behind_old_lines()
    [was] = read(k, "agent")
    [asked] = works(k, "Sure?")
    assert was["kvlink_brick_ids"] == asked["kvlink_brick_ids"]


def test_a_sum_up_comes_first(start: Any) -> None:
    k = start("flare", (LONG, READ_TWO), (LONG.replace("Case", "Row"), "It is so."), how="what_matters")
    k.engine.slow = 0.7
    works(k, "What is in two.md?")
    rests(k)
    assert [c for c in k.engine.chats if sums_up(c)] and not any("Case 149:" in text(c) or "Row 149:" in text(c) for c in read(k))
    assert not read(k, "chat")  # so little is left of it that it is not worth it


# --- what must not go out


@pytest.mark.parametrize("how", ["hide", "cut", "forget"])
@pytest.mark.parametrize("kind", ["flare", "vllm"])
def test_what_is_closed_before_it_goes_out(start: Any, monkeypatch: pytest.MonkeyPatch, kind: str, how: str) -> None:
    said = "two.md-TEXT"
    k = start(kind, ("Hm.", READ_TWO), (f"{said}\n{LONG}", "It is so."), (LONG, "Yes."))
    works(k, "What is in two.md?")
    rests(k)
    assert said in "".join(map(text, read(k)))  # there is something to lose
    k.engine.chats.clear()
    old = k.read_ahead.go

    def go() -> None:
        monkeypatch.setattr(k.read_ahead, "go", old)
        brick = next(b for b in k.active_bricks if b.get("file") == "two.md")
        if how == "hide":
            rule(k, deny_paths=["two.md"])
        elif how == "forget":
            k.forget_brick(brick["id"])
        else:
            at = (k.workspace_root / "two.md").read_text().index(said)
            assert k.cut_from_editor("two.md", at, at + len(said), said)["ok"]
        old()

    monkeypatch.setattr(k.read_ahead, "go", go)
    works(k, "Sure?")
    until(lambda: read(k), 5)
    rests(k)
    late = [c for c in k.engine.chats if ahead(c)]
    assert not any(said in text(c) for c in late)
    assert not any(said in "".join(map(str, k.engine.held.get(i, ()))) for c in late for i in c.get("kvlink_brick_ids") or ())


@pytest.mark.parametrize("kind", ["flare", "vllm"])
def test_hidden_between_the_two_requests(start: Any, kind: str) -> None:
    k = start(kind, ("Hm.", READ_TWO), (LONG, "It is so."))
    k.engine.gate.clear()
    works(k, "What is in two.md?")
    assert until(lambda: read(k))
    n = len(k.engine.chats)
    rule(k, deny_paths=["two.md"])
    k.engine.gate.set()
    rests(k)
    assert not any("Case 1:" in text(c) for c in k.engine.chats[n:])


def test_another_model_does_not_get_it(start: Any) -> None:
    k = start("vllm", (LONG, READ_TWO), ("Hm.", "It is so."))
    k.engine.gate.clear()
    works(k, "What is in two.md?")
    assert until(lambda: read(k))
    other = start("vllm", chat=False)
    k.adapter = other.adapter  # while the first one is read
    k.engine.gate.set()
    rests(k)
    assert not any("Case 1:" in text(c) for c in other.engine.chats)


# --- which servers


def test_a_server_that_keeps_one_text_reads_for_the_one_that_asked_last(start: Any) -> None:
    k = start("library", (LONG, READ_TWO), ("Hm.", "It is so."), (LONG, "Yes."))
    works(k, "What is in two.md?")
    rests(k)
    assert len(read(k, "agent")) == 1 and not read(k, "chat")
    asks(k, "Sure?")
    rests(k)
    assert len(read(k, "agent")) == 1 and len(read(k, "chat")) == 1


def test_an_unknown_server_and_a_paid_one_are_sent_nothing(start: Any) -> None:
    k = start("somebody", (LONG, READ_TWO), ("Hm.", "It is so."))
    works(k, "What is in two.md?")
    rests(k)
    assert not [c for c in k.engine.chats if ahead(c)]
    for adapter in (OpenRouterAdapter("https://openrouter.ai/api", api_key="key", default_model="a/b"), AnthropicAdapter(api_key="key", default_model="claude"), OpenAIFallbackAdapter("https://api.example.com/v1")):
        assert not read_ahead.costs_nothing(adapter)
    k = start("vllm", (LONG, READ_TWO), ("Hm.", "It is so."))
    works(k, "What is in two.md?")
    k.read_ahead.stop()
    k.adapter.base_url, own = "https://gpu.example.com", k.adapter.base_url
    assert not read_ahead.costs_nothing(k.adapter)
    k.read_ahead.answered(k.active_thread_id)
    assert not k.read_ahead.later
    k.adapter.base_url = own
    k.read_ahead.answered(k.active_thread_id)
    assert k.read_ahead.later


def test_an_error_in_it_is_no_end_and_no_circle(start: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    k, tries = start("flare", (LONG, READ_TWO), ("Hm.", "It is so.")), []

    def breaks(*a: Any) -> Any:
        tries.append(1)
        raise RuntimeError("no")

    monkeypatch.setattr(read_ahead, "next_in_chat", breaks)
    works(k, "What is in two.md?")
    rests(k)
    assert len(tries) == 1 and k.stores_for_agent() and works(k, "Sure?")

"""The second reader: when the thinking goes round in circles over bricks, the same question goes out again as plain text.

Read from the requests that a pretended model server gets. It streams, and it notices when Studio hangs up.
"""
from __future__ import annotations

import json
import re
import select
import shutil
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from kvlink.studio import second_reader as sr
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.config_registry import RuntimeConfigStore
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import CallerView, StudioKernel
from test_brick_fronts import PageServer
from test_os_brick_fronts import source

CIRCLE = "Wait, let me re-read the file. "
ROOM = {"flare_free_request_slots": 7, "flare_pending_requests": 0, "flare_free_kv_pages": 50_000, "flare_kv_page_tokens": 64}
NAMES = ["alpha.py", "beta.py", "gamma.py"]
QUESTION = "What is hidden_size in beta.py?"
END = {"usage": {"prompt_tokens": 4321, "completion_tokens": 77}}


class Server(PageServer):
    """`first` and `second` are what it answers with bricks and without: functions that give (kind, text) and may wait."""

    def __init__(self) -> None:
        super().__init__()
        self.room: dict[str, int] = dict(ROOM)
        self.raw: list[bytes] = []
        self.gets: list[str] = []
        self.chats: list[dict] = []
        self.left: list[str] = []  # whose request was ended by Studio
        self.active: set[str] = set()
        self.first: Callable[[], Iterator[Any]] = self.circles
        self.second: Callable[[], Iterator[Any]] = lambda: iter([("reasoning_content", "Read it. "), ("content", "It is "), ("content", "17."), "end"])

    def circles(self) -> Iterator[Any]:
        for _ in range(20_000):
            yield "reasoning_content", CIRCLE
            if _ > 60:
                time.sleep(0.002)
        yield "content", "never"

    def bricks_of(self, chat: dict) -> bool:
        return bool(chat.get("kvlink_brick_ids"))


@pytest.fixture
def server() -> Iterator[Server]:
    engine = Server()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            pass

        def answer(self, code: int, raw: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            engine.gets.append(self.path)
            if self.path == "/metrics":
                return self.answer(200, "".join(f"{k} {v}\n" for k, v in engine.room.items()).encode())
            if self.path == "/v1/models":
                return self.answer(200, json.dumps({"data": [{"id": "qwen4", "flare": {"core_parameters": {"steering_scale": 0.0}}}]}).encode())
            return self.answer(404, b"{}")

        def gone(self) -> bool:
            return bool(select.select([self.connection], [], [], 0)[0]) and not self.connection.recv(1, socket.MSG_PEEK)

        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            body = json.loads(raw or b"{}")
            engine.raw.append(raw)
            if self.path != "/v1/chat/completions":
                code, out = engine.post(self.path, body)
                return self.answer(code, json.dumps(out).encode())
            engine.chats.append(body)
            who = "first" if engine.bricks_of(body) else "second"
            engine.active.add(who)
            try:
                script = getattr(engine, who)()
                if isinstance(script, int):
                    return self.answer(script, b'{"error": "awaiting GPU retirement"}')
                self.send_response(200)
                self.end_headers()
                for step in script:
                    while isinstance(step, threading.Event) and not step.wait(0.005):
                        if self.gone():
                            raise BrokenPipeError
                    if isinstance(step, threading.Event):
                        continue
                    if self.gone():
                        raise BrokenPipeError
                    ev: dict = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], **END}
                    if step == "cut":
                        ev["choices"][0]["finish_reason"] = "length"
                    elif step != "end":
                        ev = {"choices": [{"index": 0, "delta": {step[0]: step[1]}}]}
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                engine.left.append(who)
            finally:
                engine.active.discard(who)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, args=(0.01,), daemon=True).start()
    engine.url = f"http://127.0.0.1:{srv.server_address[1]}"
    yield engine
    srv.shutdown()
    srv.server_close()


@pytest.fixture
def k(tmp_path: Path, server: Server) -> Iterator[StudioKernel]:
    ws = tmp_path / "ws"
    ws.mkdir()
    for n, name in enumerate(NAMES):
        (ws / name).write_text(source(name, 10 * n + 7))
    adapter = HeliosAdapter(base_url=server.url)
    adapter.health()
    guard = GuardrailsEngine(ws, audit_path=tmp_path / "audit.jsonl", floor_path=tmp_path / "none.json")
    kernel = StudioKernel(ws, adapter=adapter, state_dir=tmp_path / "state", guardrails=guard)
    for name in NAMES:
        kernel.mount_file(name)
    kernel.update_studio_config({"second_reader": "on"})
    server.raw.clear()
    server.gets.clear()
    yield kernel
    kernel.close()


def until(true: Callable[[], Any]) -> None:
    end = time.monotonic() + 10
    while not true():
        assert time.monotonic() < end, "waited too long"
        time.sleep(0.005)


def ask(k: StudioKernel, during: Callable[[str, dict], None] = lambda *_: None, **options: Any) -> list[tuple[str, dict]]:
    out = []
    for name, payload in k.stream_chat(QUESTION, **{"enable_tools": False, "context_mode": "kv_os", **options}):
        out.append((name, payload))
        during(name, payload)
    return out


def shown(events: list[tuple[str, dict]], kind: str = "content") -> str:
    return "".join(p["delta"] for e, p in events if e == kind)


def receipt(events: list[tuple[str, dict]]) -> dict:
    return events[-1][1]["receipt"]


READERS: list[sr.SecondReader] = []


@pytest.fixture(autouse=True)
def readers(monkeypatch: pytest.MonkeyPatch) -> None:
    READERS.clear()
    real = sr.SecondReader.__init__
    monkeypatch.setattr(sr.SecondReader, "__init__", lambda self, ask: (READERS.append(self), real(self, ask))[1])


def begins_after(gate: threading.Event | None = None) -> Callable[[], Iterator[Any]]:
    """Goes round in circles, and answers after all: at the gate, or when the second reader has come to its end or never came."""
    def script() -> Iterator[Any]:
        yield from [("reasoning_content", CIRCLE)] * 60
        if gate:
            yield gate
        else:
            end = time.monotonic() + 0.4
            while not READERS and time.monotonic() < end:
                time.sleep(0.005)
            until(lambda: all(getattr(r, "state", "running") != "running" for r in READERS))
        yield "content", "First says 17."
        yield "end"
    return script


# --- who is shown ---


def test_the_second_reader_is_first(k: StudioKernel, server: Server) -> None:
    events = ask(k)
    assert shown(events) == "It is 17." and CIRCLE in shown(events, "think")
    assert {e for e, _ in events} == {"mount", "ttft", "think", "content", "done"}  # nothing new for a page to handle
    until(lambda: server.left == ["first"] and not server.active)  # its place on the server is free again
    note = receipt(events)["second_reader"]
    assert (note["shown"], note["why"], note["note"]) == ("second", "re-reading", "Answered from a direct read of your files.")
    assert note["second"]["state"] == "answered" and note["second"]["tokens"] == 77 and note["second"]["prompt_tokens"] == 4321
    assert note["first"]["tokens"] >= note["at_token"] >= 10 and note["first"]["seconds"] >= 0 and note["second"]["seconds"] >= 0
    (turn,) = k.threads[k.active_thread_id]["turns"]  # one question, one turn
    assert turn["assistant"] == "It is 17." and turn["receipt"]["second_reader"] == note
    frame = k.time_machine.get_turn_frame(turn["id"])
    assert frame["thinking_text"] == "Read it. " and frame["receipt"]["second_reader"] == note
    assert CIRCLE.strip() not in json.dumps([frame, k.threads], default=str)  # the text of the other one is kept nowhere


def test_the_first_is_first(k: StudioKernel, server: Server) -> None:
    server.first = begins_after(gate := threading.Event())
    server.second = lambda: iter([("reasoning_content", "Hm"), gate, threading.Event()])  # never answers
    threading.Thread(target=lambda: (until(lambda: "second" in server.active), gate.set()), daemon=True).start()
    events = ask(k)
    assert shown(events) == "First says 17."
    until(lambda: server.left == ["second"] and not server.active)
    note = receipt(events)["second_reader"]
    assert note["shown"] == "first" and note["second"]["state"] == "ended" and "note" not in note and note["first"]["tokens"] == 77
    (turn,) = k.threads[k.active_thread_id]["turns"]
    assert CIRCLE in k.time_machine.get_turn_frame(turn["id"])["thinking_text"]


def test_it_is_ended_while_the_server_still_reads(k: StudioKernel, server: Server) -> None:
    """Before the first byte of its answer. Reading a large deck takes the server many seconds."""
    def first() -> Iterator[Any]:
        yield from [("reasoning_content", CIRCLE)] * 60
        until(lambda: "second" in server.active)
        yield "content", "First says "
        until(lambda: server.left == ["second"])  # at once, not when the whole answer is there
        yield "content", "17."
        yield "end"

    server.first, server.second = first, lambda: iter([threading.Event()])
    t = time.monotonic()
    assert shown(ask(k)) == "First says 17." and time.monotonic() - t < 5


def test_an_answer_that_has_begun_stays(k: StudioKernel, server: Server) -> None:
    second_may, first_may, ready = threading.Event(), threading.Event(), []

    def first() -> Iterator[Any]:
        yield from [("reasoning_content", CIRCLE)] * 60
        yield second_may  # asked by now
        yield "content", "First "
        yield first_may
        yield "content", "says 17."
        yield "end"

    def second() -> Iterator[Any]:
        second_may.set()
        yield "content", "Too "
        yield first_may
        yield "content", "late."
        yield "end"

    server.first, server.second = first, second
    events = ask(k, lambda e, p: (ready.append(1), first_may.set()) if e == "content" else None)
    assert shown(events) == "First says 17." and receipt(events)["second_reader"]["shown"] == "first" and ready


def test_a_second_reader_that_ends_in_the_same_moment_is_too_late(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sr.SecondReader, "end", lambda self: setattr(self, "state", "answered"))
    first = ({"type": t, "delta": d} for t, d in [*[("think", CIRCLE)] * 60, ("content", "First "), ("content", "says 17.")])

    def ask_directly(line: Any) -> Iterator[Any]:
        yield {"type": "think", "delta": time.sleep(0.5)}

    assert "".join(e["delta"] for e in sr.race(first, ask_directly, {}) if e["type"] == "content") == "First says 17."


def test_circles_in_the_answer_start_nothing(k: StudioKernel, server: Server) -> None:
    server.first = lambda: iter([("reasoning_content", "Short. "), *[("content", CIRCLE)] * 200, "end"])
    assert "second_reader" not in receipt(ask(k)) and len(server.chats) == 1


@pytest.mark.parametrize("asked", [False, True])
def test_stop_ends_both(k: StudioKernel, server: Server, asked: bool) -> None:
    server.second = lambda: iter([threading.Event()])
    k.get_session("s", create=True)

    def stop(name: str, payload: dict) -> None:
        if name == "think" and (("second" in server.active) == asked):
            k.cancel_session("s")

    events = ask(k, stop, session_id="s")
    assert events[-1][1]["cancelled"] and shown(events) == ""
    until(lambda: not server.active and sorted(server.left) == (["first", "second"] if asked else ["first"]))
    until(lambda: k._second_reading.acquire(blocking=False))


# --- when it does not start, and when it fails ---


@pytest.mark.parametrize("change", [
    {"flare_free_request_slots": 0}, {"flare_pending_requests": 1}, {"flare_free_kv_pages": 100},
    {"flare_free_request_slots": None}, {"flare_pending_requests": None}, {"flare_free_kv_pages": None}, {"flare_kv_page_tokens": None},
])
def test_not_when_the_server_is_full_or_does_not_say(k: StudioKernel, server: Server, change: dict) -> None:
    server.room = {n: v for n, v in {**ROOM, **change}.items() if v is not None}
    server.first = begins_after()
    events = ask(k)
    assert shown(events) == "First says 17." and len(server.chats) == 1
    note = receipt(events)["second_reader"]
    assert server.gets.count("/metrics") >= 1 and note["shown"] == "first" and note["second"]["state"] == "no free place"


def test_not_while_another_one_reads(k: StudioKernel, server: Server) -> None:
    server.first = begins_after()
    with k._second_reading:
        assert shown(ask(k)) == "First says 17." and len(server.chats) == 1


@pytest.mark.parametrize("second", {
    "busy": lambda: 503, "refused": lambda: 400, "nothing": lambda: iter(["end"]), "cut off": lambda: iter([("content", "It is"), "cut"]),
    "broken off": lambda: iter([("content", "It is")]), "only thinking": lambda: iter([("reasoning_content", "Hm"), "end"]),
    "a tool": lambda: iter([("tool_calls", [{"index": 0, "function": {"name": "file.read", "arguments": "{}"}}]), "end"]),
    "a tool in its text": lambda: iter([("content", '<tool_call>{"name": "file.read", "arguments": {}}</tool_call>'), "end"]),
}.items(), ids=lambda x: x[0])
def test_nobody_hears_of_a_second_read_that_fails(k: StudioKernel, server: Server, second: Any) -> None:
    server.second = second[1]

    def first() -> Iterator[Any]:
        yield from [("reasoning_content", CIRCLE)] * 60
        until(lambda: READERS and READERS[0].state != "running")
        yield from [("reasoning_content", "On. ")] * 60
        yield "content", "First says 17."
        yield "end"

    server.first = first
    events = ask(k, enable_tools=True)
    assert shown(events) == "First says 17." and {e for e, _ in events} == {"mount", "ttft", "think", "content", "done"}
    assert len(server.chats) == 2 and receipt(events)["second_reader"]["second"]["state"] in ("failed", "no answer")


def test_long_honest_thinking_starts_nothing(k: StudioKernel, server: Server) -> None:
    server.first = lambda: iter([*[("reasoning_content", f"Step {i} follows from the one before. ") for i in range(4_000)], ("content", "17"), "end"])
    events = ask(k)
    assert "second_reader" not in receipt(events) and len(server.chats) == 1 and "/metrics" not in server.gets[-1:]


def test_not_in_the_round_after_a_tool(k: StudioKernel, server: Server) -> None:
    rounds = iter([lambda: iter([("content", '<tool_call>{"name": "mem.search", "arguments": {"query": "hidden_size"}}</tool_call>'), "end"]), begins_after()])
    server.first = lambda: next(rounds)()
    events = ask(k, enable_tools=True)
    assert "First says 17." in shown(events) and len(server.chats) == 2 and all(server.bricks_of(c) for c in server.chats)


def test_not_without_files_or_in_a_comparison(k: StudioKernel, server: Server) -> None:
    server.first = begins_after()
    ask(k, lane_id="left")
    server.first = server.second = begins_after()
    ask(k, context_mode="legacy")
    for b in [b for b in k.active_bricks if b["tier"] != "T0"]:
        k.evict_brick(b["id"])
    ask(k)
    assert len(server.chats) == 3


# --- what is in the second request ---


def test_it_is_the_same_question_with_the_files_as_text(k: StudioKernel, server: Server) -> None:
    ask(k, system_prompt_override="Speak like a pirate.")
    first, second = server.chats
    joined = {"kvlink_brick_ids", "kvlink_compose_mode", "kvlink_tail_only", "messages"}
    assert joined <= first.keys() and not (joined - {"messages"}) & second.keys()
    assert first["kvlink_agent_id"] != second["kvlink_agent_id"]  # each answer has its own name at the server
    own = {*joined, "kvlink_agent_id"}
    assert {n: v for n, v in first.items() if n not in own} == {n: v for n, v in second.items() if n not in own}
    assert second["max_tokens"] == 262_144
    system, user = second["messages"]
    bricks = [server.held[i] for i in first["kvlink_brick_ids"]]
    assert len(first["messages"]) == 1 and user["content"].count("Speak like a pirate.") == 1  # own instructions, with the question
    assert bricks[0][1].startswith(f"<system>\n{system['content']}\n<user>\n")
    texts, at = user["content"], 0
    for _, text in bricks:  # every brick, word for word and in its order, then what the first request ended with
        body = re.sub(r"\n#(?: x)+\s*$", "", text.split("\n<user>\n")[-1]).strip()  # without what fills the last page
        at = texts.index(body, at) + len(body)
    assert texts.endswith(first["messages"][-1]["content"]) and texts.index(first["messages"][-1]["content"]) >= at


def cut(k: StudioKernel, word: str) -> None:
    text = (k.workspace_root / "beta.py").read_text()
    at = text.index(word)
    assert k.cut_from_editor("beta.py", at, at + len(word), word)["ok"]


def lock(k: StudioKernel) -> None:
    policy = {**k.guardrails.get_policy(), "locked_paths": ["beta.py"]}
    k.update_guardrails_policy(policy, headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")


HIDE = {
    "cut": lambda k: cut(k, 'option_77 = "beta 77"'),
    "locked": lock,
    "forgotten": lambda k: k.forget_brick(next(b["id"] for b in k.active_bricks if b.get("file") == "beta.py")),
}


@pytest.mark.parametrize("hide", HIDE)
def test_what_is_hidden_is_not_in_it(k: StudioKernel, server: Server, hide: str) -> None:
    HIDE[hide](k)
    ask(k)
    assert len(server.chats) == 2 and 'option_77 = "alpha 77"' in json.dumps(server.chats[1]).replace("\\", "")
    assert 'option_77 = "beta 77"' not in json.dumps(server.chats[1]).replace("\\", "")


@pytest.mark.parametrize("hide", HIDE)
def test_what_is_hidden_after_the_question_stops_it(k: StudioKernel, server: Server, hide: str) -> None:
    hidden = threading.Event()

    def first() -> Iterator[Any]:
        yield "reasoning_content", "Let me see. "
        yield hidden
        yield from begins_after()()

    server.first = first
    events = ask(k, lambda e, p: (HIDE[hide](k), hidden.set()) if e == "think" and not hidden.is_set() else None)
    assert shown(events) == "First says 17." and len(server.chats) == 1
    assert receipt(events)["second_reader"]["second"]["state"] == "failed"


def test_the_view_of_the_question_holds_for_it(tmp_path: Path, k: StudioKernel, server: Server) -> None:
    for name, chapter, word in (("early.md", 1, "THE-START"), ("late.md", 5, "THE-ENDING")):
        (k.workspace_root / name).write_text(f"---\nchapter: {chapter}\n---\n{word}\n" + f"{word.title()} is long. " * 80)
        k.mount_file(name)
    ask(k, view=CallerView(principal="agent", view_id="a", horizon_rank=2))
    assert len(server.chats) == 2 and "THE-START" in json.dumps(server.chats[1])
    assert "THE-ENDING" not in json.dumps(server.chats) + json.dumps([server.held[i] for i in server.chats[0]["kvlink_brick_ids"]])


# --- the setting ---


def test_off_sends_what_was_sent_before(k: StudioKernel, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    ask(k)
    on = list(server.raw), server.chats[0]
    assert len(server.chats) == 2
    k.create_thread(title="new")
    server.first = begins_after()
    server.raw.clear(), server.chats.clear(), server.gets.clear()
    k.update_studio_config({"second_reader": "off"})
    monkeypatch.setattr(sr, "race", None)  # not even looked at
    monkeypatch.setattr(HeliosAdapter, "has_room_for", None)
    events = ask(k)
    (now,), before = server.chats, on[1]
    assert now.pop("kvlink_agent_id") != before.pop("kvlink_agent_id")
    assert now == before and list(now) == list(before) and len(server.raw) == 1
    assert "second_reader" not in receipt(events) and shown(events) == "First says 17."


def test_off_by_default_and_kept_for_the_workspace(tmp_path: Path) -> None:
    store = RuntimeConfigStore(tmp_path / "c.json")
    assert store.get("second_reader") == "off"
    store.update({"second_reader": "on"})
    assert RuntimeConfigStore(tmp_path / "c.json").get("second_reader") == "on"
    assert RuntimeConfigStore(tmp_path / "other.json").get("second_reader") == "off"
    with pytest.raises(ValueError):
        store.update({"second_reader": "perhaps"})


def test_both_pages_show_the_setting(tmp_path: Path) -> None:
    store = RuntimeConfigStore(tmp_path / "c.json")
    (tmp_path / "snap.json").write_text(json.dumps(store.snapshot()))
    script = """
      import { readFileSync } from "node:fs";
      const [v1, v2, snap] = process.argv.slice(1);
      const config = JSON.parse(readFileSync(snap));
      const of = (key) => config.schema.find((f) => f.key === key);
      const { renderKeystoneAndComposePanelHtml } = await import(v1);
      const out = { v1: renderKeystoneAndComposePanelHtml(config.values, {}, of("compose_mode"), of("second_reader")), sent: [] };
      const heard = {};
      const row = () => { const s = { addEventListener: (_, f) => (s.change = f), focus() {} }; return { hidden: true, innerHTML: "", select: s, querySelector: () => s }; };
      const rows = { "#set-compose-mode-row": row(), "#set-second-reader-row": row() };
      const host = { innerHTML: "", querySelector: (q) => rows[q] || null };
      globalThis.document = {
        getElementById: (id) => (id === "settings-pane-memory" ? host : null), querySelector: () => null, querySelectorAll: () => [],
        createElement: () => ({ classList: { add() {}, remove() {} }, setAttribute() {}, append() {}, appendChild() {}, remove() {}, style: {} }),
        body: { appendChild() {}, append() {} },
      };
      globalThis.fetch = async (path, init = {}) => {
        if (init.method === "POST") { out.sent.push(JSON.parse(init.body)); Object.assign(config.values, JSON.parse(init.body)); }
        return { ok: true, status: 200, headers: { get: () => null }, text: async () => JSON.stringify(config) };
      };
      const { createSettingsModalController } = await import(v2);
      createSettingsModalController({ state: {} }).open("memory");
      await new Promise((r) => setTimeout(r, 30));
      const reader = rows["#set-second-reader-row"];
      out.v2 = reader.innerHTML; out.hidden = reader.hidden;
      await reader.select.change({ target: { value: "on" } });
      out.after = reader.innerHTML;
      console.log(JSON.stringify(out));
    """
    root = Path(__file__).resolve().parents[1]
    urls = [(root / p).as_uri() for p in ("studio/config_reflection_ui.js", "studio_v2/modules/settings_modal.js")]
    run = subprocess.run([shutil.which("node") or "node", "--input-type=module", "-e", script, *urls, str(tmp_path / "snap.json")], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    out = json.loads(run.stdout.splitlines()[-1])
    for html in (out["v1"], out["v2"]):
        assert "Second reader" in html and "going round in circles" in html.replace("keeps going", "going")
        assert '<option value="off" selected>' in html and '<option value="on"' in html
    assert not out["hidden"] and out["sent"] == [{"second_reader": "on"}] and '<option value="on" selected>' in out["after"]


def test_both_pages_say_where_the_answer_came_from() -> None:
    root = Path(__file__).resolve().parents[1]
    for page in ("studio/shell.js", "studio_v2/app.js"):
        text = (root / page).read_text()
        assert "second_reader?.note" in text and sr.NOTE not in text  # the words come with the answer


# --- the sign ---


def fires(pieces: Any) -> tuple[str, int]:
    sign = sr.Sign()
    for p in pieces:
        if why := sign.feed(p):
            return why, sign.tokens
    return "", sign.tokens


def spaced(times: int, gap: int) -> Iterator[str]:
    for i in range(times):
        yield from ("the pro", "mpt sh", "ows it. ")  # a phrase in three pieces
        yield from (f"n{i * gap + j} " for j in range(gap - 3))


def test_ten_phrases_within_two_thousand_tokens() -> None:
    for before in range(25):  # wherever a phrase is cut in two
        assert fires([*["a "] * before, *spaced(10, 200), *["b "] * 60])[0] == "re-reading"
    assert fires(spaced(9, 200))[0] == ""
    assert fires(spaced(60, 240))[0] == ""  # ten of them take 2,160 tokens
    assert fires([*spaced(9, 200), *(f"x{i} " for i in range(3_000)), *spaced(9, 200)])[0] == ""


@pytest.mark.parametrize("piece,yes", [("x ", True), ("Hmm. ", True), ("a line of the filler, " * 3, True), ("0123456789" * 9 + "\n", False)])
def test_a_text_without_end(piece: str, yes: bool) -> None:
    text = "Now. " + piece * (4_000 // len(piece))
    why, at = fires(text[i:i + 4] for i in range(0, len(text), 4))
    assert why == ("repeats" if yes else "") and (not yes or 150 <= at <= 300)
    assert fires([piece] * (500 // len(piece)) + [f"w{i} " for i in range(500)])[0] == ""


def test_the_sign_costs_next_to_nothing() -> None:
    t = time.process_time()
    fires(f"w{i} " for i in range(100_000))
    assert time.process_time() - t < 5  # 50 microseconds a token; about 1 was measured

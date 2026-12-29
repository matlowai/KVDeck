"""Changing the local model, in Studio and in `kvdeck chat`: what is said is true, and what was stored on a server leaves it with us.

Imitated servers on this computer that speak like Flare, like our llama.cpp server and like one that takes text only. No model, no card.
"""
from __future__ import annotations

import io
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from kvlink.os_core.backend_discovery import model_at_home
from kvlink.os_core.cli import main as kvdeck
from kvlink.os_core.runtime import KVOSRuntime
from kvlink.studio import servers
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.llama_adapter import LlamaCppAdapter
from test_os_brick_fronts import NAMES, Engine, source

QWEN, INKLING, MUSE = "WARMIND-Qwen4-35B-A3B-DUO", "Inkling-2-Mini", "maker/Muse-Glimmer"


class Home:
    """One model server. `kind`: flare, llama (our llama.cpp server) or text."""

    def __init__(self, kind: str, *models: str, port: int = 0) -> None:
        self.kind, self.models, self.started, self.engine = kind, list(models), "1", Engine()
        home, engine = self, self.engine

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_: Any) -> None:
                pass

            def say(self, code: int, answer: dict[str, Any]) -> None:
                raw = json.dumps(answer).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path == "/v1/models":
                    named = ["kvlink-resident", "kvlink-ecs"] if home.kind == "llama" else home.models
                    more = {"flare": {"owned_by": "flare", "flare": {"core_parameters": {}}}, "llama": {"owned_by": "kvlink"}}.get(home.kind, {})
                    return self.say(200, {"data": [{"id": m, "max_model_len": 262_144, **more} for m in named]})
                if self.path == "/metrics" and home.kind == "flare":  # a card with room
                    raw = b"flare_total_kv_pages 200000\nflare_free_kv_pages 190000\nflare_kv_page_tokens 64\nflare_active_requests 0\nflare_pending_requests 0\n"
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return None
                if self.path == "/health" and home.kind == "llama":
                    return self.say(200, {"ok": True, "backend": "llama_cpp", "model": home.models[0], "started": home.started})
                if self.path == "/v1/kv/bricks" and home.kind != "text":
                    return self.say(200, {"ok": True, "bricks": [
                        {"brick_id": h, "tier": "ram" if h in engine.parked else "vram", "vram_bytes": 1, "ram_bytes": 1, "n_tokens": 1, "n_pages": 1,
                         "state_stripped": h in engine.stripped} for h in engine.held]})
                self.say(404, {"error": "unknown"})

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                if self.path != "/v1/chat/completions":
                    if home.kind == "text":
                        return self.say(404, {"error": "unknown"})
                    if home.kind == "llama" and "text" in body:
                        body = {**body, "body_text": body["text"], "chat_prefix_system": body.get("chat_prefix_system") or ""}
                    code, answer = engine.post(self.path, body)
                    return self.say(code, {"ok": code == 200, **answer})
                engine.chats.append(body)
                if why := engine.refusal(body):
                    engine.refused.append(why)
                    return self.say(404 if home.kind == "llama" else 409, {"error": why})
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for delta, end in (({"content": f"I am {home.models[0]}."}, None), ({}, "stop")):
                    self.wfile.write(f"data: {json.dumps({'choices': [{'index': 0, 'delta': delta, 'finish_reason': end}]})}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()

    def end(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def home(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., Home]]:
    monkeypatch.setattr("kvlink.host_memory.room_above_floor", lambda need: True)
    monkeypatch.setattr("kvlink.studio.hardware.LOCAL_BACKEND_PROBES", ())
    begun: list[Home] = []

    def begin(kind: str, *models: str) -> Home:
        begun.append(Home(kind, *models))
        return begun[-1]

    yield begin
    for h in begun:
        h.end()


@pytest.fixture
def nobody() -> Iterator[str]:
    """An address of this computer at which nothing answers. The port is taken, so that no other program gets it meanwhile."""
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        yield f"http://127.0.0.1:{taken.getsockname()[1]}"


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    for n, name in enumerate(NAMES):
        (root / name).write_text(source(name, 10 * n + 7))
    return root


@pytest.fixture
def studio(ws: Path) -> Iterator[Callable[..., StudioKernel]]:
    begun: list[StudioKernel] = []

    def begin(at: Home) -> StudioKernel:
        adapter: Any = LlamaCppAdapter(base_url=at.url) if at.kind == "llama" else HeliosAdapter(base_url=at.url)
        adapter.health()
        state = ws.parent / "state"
        begun.append(StudioKernel(ws, adapter=adapter, guardrails=GuardrailsEngine(ws, audit_path=state / "a.jsonl"), state_dir=state))
        for name in NAMES:
            begun[-1].mount_file(name)
        return begun[-1]

    yield begin
    for k in begun:
        k.close()


def ask(k: StudioKernel) -> str:
    return "".join(d.get("delta", "") for kind, d in k.stream_chat([{"role": "user", "content": "What is hidden_size?"}]) if kind == "content")


def to(k: StudioKernel, at: Home, **more: Any) -> dict[str, Any]:
    return k.select_backend({"adapter": {"flare": "helios", "llama": "llama_cpp"}.get(at.kind, "openai"), "backend_url": at.url, **more})


def chat(ws: Path, at: Home, *lines: str, args: tuple[str, ...] = ()) -> tuple[int, str]:
    out = io.StringIO()
    typed = "\n".join([*lines, "/quit"]) + "\n"
    with pytest.MonkeyPatch.context() as m:
        if "-p" not in args:  # `/model NAME --base-url ADDRESS` is a command of the older window; the newer one is in test_load_in_the_terminal.py
            m.setenv("KVDECK_CHAT_AGENT", "old")
        code = kvdeck(["chat", "--workspace", str(ws), "--backend", at.url, "--no-canary", "--no-tui", *args], stdin=io.StringIO(typed), stdout=out)
    return code, out.getvalue()


MOUNT = [f"/mount {n}" for n in NAMES]
QUESTION = "What is hidden_size?"


# --- Studio ---


def test_what_another_studio_has_loaded_stays_on_the_server_that_one_leaves(home: Any, studio: Any) -> None:
    a, b = home("flare", QWEN), home("flare", INKLING)
    one, two = studio(a), studio(a)
    used = set(two._active_helios_ids.values())
    assert used and used == set(one._active_helios_ids.values())
    to(one, b)
    assert used <= a.engine.held.keys()
    two.close()
    one.close()
    assert not a.engine.held and not b.engine.held


def test_what_was_parked_in_the_servers_memory_leaves_it_too(home: Any, studio: Any) -> None:
    a, b = home("flare", QWEN), home("flare", INKLING)
    k = studio(a)
    first = next(x["id"] for x in k.active_bricks if x.get("file") == NAMES[0])
    assert k.apply_ids(ids=[first], action="offload", target="ram")["ok"] and a.engine.parked
    to(k, b)
    assert not a.engine.held and not k._in_memory


def test_a_server_that_is_off_does_not_take_the_place_of_one_that_answers(home: Any, studio: Any, nobody: str) -> None:
    a = home("flare", QWEN)
    k = studio(a)
    with pytest.raises(ValueError, match="No model server answers at .* Nothing was changed"):
        k.select_backend({"adapter": "helios", "backend_url": nobody, "model_id": INKLING})
    assert ask(k) == f"I am {QWEN}." and len(a.engine.held) == 4


def test_the_model_that_runs_there_is_named_and_not_the_one_of_the_settings_file(home: Any, studio: Any) -> None:
    k = studio(home("flare", QWEN))
    assert to(k, home("flare", INKLING), model_id="Something-else")["model_id"] == INKLING


def test_the_length_of_an_answer_that_the_person_has_set_stays(home: Any, studio: Any) -> None:
    k = studio(home("flare", QWEN))
    k.default_max_tokens = 100_000
    assert to(k, home("flare", INKLING))["max_tokens"] == k.default_max_tokens == 100_000
    assert to(k, home("flare", QWEN), max_tokens=120_000)["max_tokens"] == 120_000


def test_a_llama_cpp_server_that_was_started_anew_gets_the_files_again(home: Any, studio: Any) -> None:
    a = home("llama", "same.gguf")
    k = studio(a)
    assert ask(k) == "I am same.gguf." and len(a.engine.held) == 4
    a.started = "2"  # the same address, started anew: it holds nothing
    a.engine.held.clear()
    assert ask(k) == "I am same.gguf." and len(a.engine.held) == 4 and not a.engine.refused


def test_other_weights_under_the_same_name_at_the_same_address_use_nothing_of_the_old_ones(home: Any, studio: Any) -> None:
    a = home("flare", QWEN)
    k = studio(a)
    ask(k)
    a.engine.held.clear()  # the process has ended, and another one stands at the address
    a.engine.extracts.clear()
    assert ask(k) == f"I am {QWEN}." and len(a.engine.extracts) == 4 and not a.engine.refused


def test_our_llama_cpp_server_is_not_taken_for_flare(home: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    a, b = home("llama", "qwen.gguf"), home("flare", INKLING)
    monkeypatch.setattr(servers, "ports_here", lambda: [a.port, b.port])
    known = servers.Known()
    known.look()
    assert [(s["adapter"], s["model_id"]) for s in known.rows()[0]] == [("llama_cpp", "qwen.gguf"), ("helios", INKLING)]


# --- the terminal ---


def test_a_name_that_the_server_does_not_have_changes_nothing(home: Any, ws: Path) -> None:
    a = home("flare", QWEN)
    _, out = chat(ws, a, "/model Inkling-2-Mini", QUESTION)
    assert f"does not have {INKLING}. It has: {QWEN}. Nothing was changed" in out
    assert "Switched" not in out and f"| {INKLING} |" not in out and f"I am {QWEN}." in out


def test_a_part_of_the_name_is_enough(home: Any, ws: Path) -> None:
    a = home("text", "qwen4:latest", "gemma4:12b", "gemma4:4b")
    _, out = chat(ws, a, "/model gemma4:4b", QUESTION, "/model qwen4", QUESTION, "/model gemma4", args=("--model", "gemma4:12b"))
    assert [c["model"] for c in a.engine.chats] == ["gemma4:4b", "qwen4:latest"]
    assert "gemma4 fits several: 2 (gemma4:12b, " in out


@pytest.mark.parametrize("word", ["", "helios/"])
def test_another_server_stores_the_files_and_the_old_one_is_left_empty(home: Any, ws: Path, word: str) -> None:
    a, b = home("flare", QWEN), home("flare", INKLING)
    _, out = chat(ws, a, *MOUNT, QUESTION, f"/model {word}{INKLING} --base-url {b.url}", QUESTION)
    assert f"I am {INKLING}." in out
    assert not a.engine.held and not b.engine.held
    assert len(b.engine.extracts) == 4 and len(b.engine.chats[-1]["kvlink_brick_ids"]) == 4


@pytest.mark.parametrize("other", ["terminal", "studio"])
@pytest.mark.parametrize("who", ["terminal", "studio"])
def test_the_files_of_the_other_one_stay_whoever_changes(home: Any, ws: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, who: str, other: str) -> None:
    """Two KVDecks of one person on one project at one server. `who` goes to another server."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    a, b = home("flare", QWEN), home("flare", INKLING)

    def begin(kind: str) -> Any:
        adapter = HeliosAdapter(base_url=a.url)
        adapter.health()
        one: Any = KVOSRuntime(ws, adapter, offline=True) if kind == "terminal" else StudioKernel(ws, adapter=adapter)
        for name in NAMES:
            one.handle_slash_command(f"/mount {name}") if kind == "terminal" else one.mount_file(name)
        list(one.run_turn(QUESTION)) if kind == "terminal" else ask(one)
        return one

    def has(one: Any) -> set[str]:
        return set(one._active_engine_ids() if isinstance(one, KVOSRuntime) else one._active_helios_ids.values())

    leaves, stays = begin(who), begin(other)
    try:
        used = has(stays)
        assert len(used) == 4 and used <= a.engine.held.keys()
        if who == other:
            assert used == has(leaves)  # the same names, so one could take them from the other
        if who == "terminal":
            assert leaves.handle_slash_command(f"/model {INKLING} --base-url {b.url}")["ok"]
        else:
            to(leaves, b)
        assert set(a.engine.held) == used
    finally:
        stays.close()
        leaves.close()
    assert not a.engine.held and not b.engine.held


def test_a_server_for_text_is_asked_for_no_stored_files(home: Any, ws: Path) -> None:
    a, b = home("flare", QWEN), home("text", MUSE)
    _, out = chat(ws, a, *MOUNT, QUESTION, f"/model {MUSE} --base-url {b.url}", QUESTION)
    assert f"I am {MUSE}." in out and not a.engine.held
    last = b.engine.chats[-1]  # the files stay loaded: the model has their names and reads them, as when the chat was started at this server
    assert "kvlink_brick_ids" not in last and all(n in last["messages"][-1]["content"] for n in NAMES)


def test_a_server_that_does_not_answer_is_no_reason_to_refuse_a_name(home: Any, ws: Path, nobody: str) -> None:
    _, out = chat(ws, home("flare", QWEN), f"/model {MUSE} --base-url {nobody}")
    assert f"Questions now go to {nobody}" in out


@pytest.mark.parametrize("kind", ["flare", "text"])
def test_the_start_with_a_model_that_is_not_there(home: Any, ws: Path, kind: str, capsys: Any) -> None:
    a = home(kind, QWEN)
    assert chat(ws, a, args=("-p", "--model", INKLING, QUESTION))[0] == 2
    assert f"does not have {INKLING}. It has: {QWEN}. Nothing was asked." in capsys.readouterr().err and not a.engine.chats
    assert chat(ws, a, args=("-p", "--model", "qwen4", QUESTION)) == (0, f"I am {QWEN}.\n")


def test_names_of_a_server(home: Any, nobody: str) -> None:
    a = home("text", "maker/Model-A", "openai/gpt-oss-20b", "b:latest")
    for meant, name in (("", "maker/Model-A"), ("model-a", "maker/Model-A"), ("openai/gpt-oss-20b", "openai/gpt-oss-20b"), ("B", "b:latest"), ("o", ""), ("x", "")):
        assert model_at_home(a.url, meant).name == name, meant
    assert not model_at_home(nobody).answers

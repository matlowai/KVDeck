"""What `kvdeck chat` and `kvdeckd` compile a file behind, read from the calls that a pretended model server gets.

Two files compiled behind the same text claim the same place, and the model can answer from the wrong one. So a file goes
behind the files that are already loaded, as in the studio, an edited file keeps its front, and nothing that changes the
order of the files leaves two of them with the same front.
"""
from __future__ import annotations

import io
import json
import random
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from kvlink.os_core.what_happened import NOTHING
from kvlink.os_core import KVDeckDaemon, KVOSRuntime
from kvlink.os_core.cli import main
from kvlink.studio import brick_fronts as bf
from kvlink.studio.adapters import HeliosAdapter, OpenAIFallbackAdapter
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from test_brick_fronts import PageServer

A, B, C = NAMES = ["alpha.py", "beta.py", "gamma.py"]
CHAIN = {A: [], B: [A], C: [A, B]}
TITLE = re.compile(r"^#+ FILE: (.+)$", re.M)


def source(name: str, size: int = 7) -> str:
    """Files of one kind: the same setting names with other values. So long that the studio does not send them as plain text."""
    word = name.split(".")[0]
    more = "".join(f'    option_{i} = "{word} {i}"\n' for i in range(120))
    return f'class Config:\n    name = "{word}"\n    hidden_size = {size}\n    num_heads = {size + 1}\n    vocab_size = {size + 2}\n{more}'


class Engine(PageServer):
    """Records what it is asked, keeps parked bricks, and refuses what the real server refuses."""

    def __init__(self, tokenizer: bool = True) -> None:
        super().__init__(tokenizer)
        self.extracts: list[dict] = []
        self.requests: list[tuple[str, dict]] = []
        self.chats: list[dict] = []
        self.joined: list[tuple[str | None, str]] = []  # (front, text) of the bricks in the last question; the chat drops them at its end
        self.refused: list[str] = []
        self.context = 10**9  # tokens that fit
        self.parked: set[str] = set()
        self.stripped: set[str] = set()
        self.reloads = 0
        self.script: list[list[tuple[str, dict]] | None] = []

    def post(self, path: str, body: dict, timeout: float = 0) -> tuple[int, dict]:
        ids = body.get("brick_ids") or []
        self.requests.append((path, body))
        if path == "/v1/kv/extract":
            if (n := len(self.ids((body.get("primer_text") or "") + body["body_text"]))) > self.context:
                return 400, {"error": f"prompt of {n} tokens exceeds this server's context of {self.context} tokens"}
            self.extracts.append(body)
            self.parked.discard(body["brick_id"])
            self.stripped.discard(body["brick_id"])
        elif path == "/v1/kv/offload":
            self.parked |= set(ids)
            if body.get("strip_state"):
                self.stripped |= set(ids)
        elif path == "/v1/kv/reload":
            if missing := set(ids) - self.held.keys():
                return 404, {"error": f"unknown bricks {missing}"}
            self.reloads += 1
            self.parked -= set(ids)
        return super().post(path, body)

    def refusal(self, body: dict) -> str:
        ids = body.get("kvlink_brick_ids") or []
        if bad := [i for i in ids if i not in self.held or i in self.parked]:
            return f"not in memory: {bad}"
        if ids and ids[-1] in self.stripped and body.get("kvlink_compose_mode") == "naive_last":
            return "has stripped STATE_ROWS and cannot be mounted as the tail under naive_last"
        return ""

    def fronts(self, handles: list[str] | None = None) -> dict[str, list[str]]:
        """Joined file -> the files whose text it was compiled behind. Without handles: as the last question joined them."""
        rows = self.joined if handles is None else [self.held[i] for i in handles]
        return {TITLE.findall(text)[0]: TITLE.findall(front or "") for front, text in rows if TITLE.findall(text)}


@pytest.fixture
def serve(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., tuple[Engine, str]]]:
    monkeypatch.setattr("kvlink.host_memory.room_above_floor", lambda need: True)  # whatever this computer has free
    servers = []

    def start(tokenizer: bool = True) -> tuple[Engine, str]:
        engine = Engine(tokenizer)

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
                    return self.answer(200, {"data": [{"id": "qwen4", "flare": {"core_parameters": {"steering_scale": 0.0}}}]})
                if self.path == "/v1/kv/bricks":
                    return self.answer(200, {"bricks": [
                        {"brick_id": h, "tier": "ram" if h in engine.parked else "vram", "vram_bytes": 1, "state_stripped": h in engine.stripped,
                         "n_tokens": 1, "n_pages": 1} for h in engine.held
                    ]})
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
                calls = engine.script.pop(0) if engine.script else None
                delta: dict = {"content": "Done."}
                if calls:
                    delta = {"tool_calls": [
                        {"index": i, "id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
                        for i, (n, a) in enumerate(calls)
                    ]}
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for d, end in ((delta, None), ({}, "tool_calls" if calls else "stop")):
                    self.wfile.write(f"data: {json.dumps({'choices': [{'index': 0, 'delta': d, 'finish_reason': end}]})}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, args=(0.01,), daemon=True).start()
        servers.append(srv)
        return engine, f"http://127.0.0.1:{srv.server_address[1]}"

    yield start
    for srv in servers:
        srv.shutdown()
        srv.server_close()


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path))  # rules in the folders above are read up to here, and not those of this computer
    root = tmp_path / "ws"
    root.mkdir()
    for n, name in enumerate(NAMES):
        (root / name).write_text(source(name, 10 * n + 7))
    return root


@pytest.fixture
def runtime(ws: Path, serve: Any) -> Iterator[Any]:
    engine, url = serve()
    rt = KVOSRuntime(ws, HeliosAdapter(base_url=url), offline=True)
    rt.engine = engine
    yield rt
    rt.close()


def ask(rt: KVOSRuntime) -> list[dict]:
    return list(rt.run_turn("What is hidden_size in each file?"))


def chat(ws: Path, url: str, *args: str, typed: str = "") -> str:
    out = io.StringIO()
    code = main(["chat", "--workspace", str(ws), "--backend", url, "--sidecar", url, "--no-canary", *args], stdin=io.StringIO(typed), stdout=out)
    assert code == 0, out.getvalue()
    return out.getvalue()


def typed(ws: Path, url: str, *lines: str) -> str:
    return chat(ws, url, "--no-tui", typed="\n".join([*lines, "What is hidden_size?", "/quit"]) + "\n")


# --- every way in ---


def way_attached(ws: Path, url: str, engine: Engine) -> None:
    chat(ws, url, "-p", *[f"@{n}" for n in NAMES], "What is hidden_size?")


def way_mount(ws: Path, url: str, engine: Engine) -> None:
    typed(ws, url, *[f"/mount {n}" for n in NAMES])


def way_model_reads(ws: Path, url: str, engine: Engine) -> None:
    engine.script = [[("read", {"path": n}) for n in NAMES], None]
    typed(ws, url)


def way_kvos(ws: Path, url: str, engine: Engine) -> None:
    subprocess.run(
        [sys.executable, "-m", "kvlink.os_core", "chat", "--workspace", str(ws), "--backend", url, "--sidecar", url, "--no-canary", "--no-tui"],
        input="".join(f"/mount {n}\n" for n in NAMES) + "What is hidden_size?\n/quit\n",
        text=True, check=True, capture_output=True, timeout=120, cwd=Path(__file__).resolve().parents[1],
    )


def way_studio(ws: Path, url: str, engine: Engine) -> None:
    adapter = HeliosAdapter(base_url=url)
    adapter.health()
    state = ws.parent / "studio"
    k = StudioKernel(ws, adapter=adapter, guardrails=GuardrailsEngine(ws, audit_path=state / "a.jsonl"), state_dir=state)
    for n in NAMES:
        k.mount_file(n)
    for _ in k.stream_chat([{"role": "user", "content": "What is hidden_size?"}]):
        pass
    k.close()


@pytest.mark.parametrize("way", [way_attached, way_mount, way_model_reads, way_kvos, way_studio])
def test_each_file_stands_behind_the_files_loaded_before_it(ws: Path, serve: Any, way: Any) -> None:
    engine, url = serve()
    way(ws, url, engine)
    assert engine.fronts() == CHAIN
    # word for word the bricks before it, so that the server has read all of the front already
    texts = [text.split("<user>\n", 1)[-1] for _, text in engine.joined]
    assert [front for front, _ in engine.joined[1:]] == ["".join(texts[:i]) for i in range(1, 4)]


def test_ast_mount(ws: Path, serve: Any) -> None:
    engine, url = serve()
    out = typed(ws, url, "/ast-mount hidden_size num_heads vocab_size --budget 60000")
    fronts = list(engine.fronts().values())
    assert len(fronts) == 3, out
    assert sorted(map(len, fronts)) == [0, 1, 2]


@pytest.fixture
def daemon(runtime: Any) -> Any:
    return KVDeckDaemon(runtime, port=0, backend_url=runtime.adapter.base_url)


def held(rt: Any) -> dict[str, list[str]]:
    return rt.engine.fronts(rt._active_engine_ids())


@pytest.mark.parametrize("how", ["mount", "read"])
def test_daemon(daemon: Any, runtime: Any, how: str) -> None:
    if how == "mount":
        assert daemon.handle_mount({"paths": NAMES})["ok"]
    else:
        for n in NAMES:
            assert daemon.handle_tool_before({"tool_name": "read", "input": {"path": n}})["mounted"]
    assert held(runtime) == CHAIN


def test_daemon_over_http(daemon: Any, runtime: Any) -> None:
    daemon.start()
    try:
        ask_for = urllib.request.Request(daemon.url + "/v1/kvdeck/mount", json.dumps({"paths": NAMES}).encode(), {"Content-Type": "application/json"})
        assert json.load(urllib.request.urlopen(ask_for, timeout=30))["ok"]
        assert held(runtime) == CHAIN
    finally:
        daemon.stop()


@pytest.mark.parametrize("tool", ["edit", "bash"])
def test_daemon_sees_an_edit(daemon: Any, runtime: Any, ws: Path, tool: str) -> None:
    daemon.handle_mount({"paths": NAMES})
    (ws / B).write_text(source(B, 99))
    res = daemon.handle_tool_after({"tool_name": tool, "input": {"path": B, "command": "sed"}, "ok": True})
    assert res["ok"] and "= 99" in runtime.engine.extracts[-1]["body_text"]
    assert held(runtime) == CHAIN


def test_daemon_beams_back(daemon: Any, runtime: Any, ws: Path) -> None:
    daemon.handle_mount({"paths": NAMES[:2]})
    daemon.handle_beam_save({"label": "two"})
    daemon.handle_mount({"paths": [C]})
    for n in (A, B):
        runtime.yoink_brick(n, keep_in_ram=False)
    assert daemon.handle_beam_restore({"pattern": "two", "reason": "test"})["ok"]
    assert set(held(runtime)) >= {A, B}
    check(runtime)


# --- an edit ---


def test_an_edit_keeps_the_front(runtime: Any) -> None:
    for n in NAMES:
        runtime.handle_slash_command(f"/mount {n}")
    for size in (55, 66):  # the second time, the brick of gamma.py was made with a text of beta.py that is gone
        for n in (B, C):
            runtime.tools.write(n, source(n, size))
            assert f"= {size}" in runtime.engine.extracts[-1]["body_text"]
        assert f"= {size}" in runtime.engine.extracts[-1]["primer_text"]
    ask(runtime)
    assert runtime.engine.fronts() == CHAIN
    assert len(runtime.engine.held) == 4  # the older versions are gone from the server


def test_an_old_version_leaves_the_server_when_the_file_is_read_again(runtime: Any, ws: Path) -> None:
    runtime.tools.read(A)
    (ws / A).write_text(source(A, 99))
    runtime.tools.read(A)
    assert len(runtime.engine.held) == 2


def test_text_that_was_taken_away_is_not_sent_again(runtime: Any, ws: Path) -> None:
    (ws / A).write_text(source(A) + "secret = 1\n")
    clean = runtime.bookmark_session("clean").node_id
    for n in NAMES:
        runtime.tools.read(n)
    runtime.bookmark_session("other")
    sent = len(runtime.engine.extracts)
    runtime.tools.write(A, source(A))
    runtime.tools.write(B, source(B, 55))
    runtime.tools.bash(f"rm {A}")
    runtime.tools.write(C, source(C, 55))
    assert held(runtime) == {B: [A], C: [B]}
    runtime.switch_session(clean)
    runtime.tools.read(B)
    assert held(runtime) == {B: []}
    assert not any("secret" in str(e) for e in runtime.engine.extracts[sent:])


def test_an_edit_after_a_new_slot_0_stands_behind_that_one(runtime: Any) -> None:
    for n in NAMES:
        runtime.tools.read(n)
    runtime.ensure_t0_anchor(force_text="Another opening.\n")
    runtime.tools.write(B, source(B, 55))
    assert runtime.engine.extracts[-1]["primer_text"].startswith(runtime._t0_text) and held(runtime) == CHAIN


def test_an_edit_by_the_model_keeps_the_front(ws: Path, serve: Any) -> None:
    engine, url = serve()
    engine.script = [[("read", {"path": n}) for n in NAMES], [("edit", {"path": B, "old_text": "hidden_size = 17", "new_text": "hidden_size = 99"})], None]
    typed(ws, url)
    assert "= 99" in (ws / B).read_text()
    assert engine.fronts() == CHAIN
    assert "= 99" in engine.joined[2][1]


def test_an_edit_that_another_branch_must_not_see_keeps_the_front(runtime: Any) -> None:
    for n in NAMES:
        runtime.tools.read(n)
    runtime.bookmark_session("before")
    assert runtime.patch_file_text(B, source(B, 99))["cow_preserved"]
    assert held(runtime) == CHAIN
    runtime.switch_session("before")
    assert held(runtime) == CHAIN and "= 17" in runtime.engine.held[runtime._handles[B]][1]


def test_a_file_is_not_compiled_behind_old_slices_of_itself(runtime: Any) -> None:
    runtime.mount_file_text(f"{A}::Config", "class Config: old")
    runtime.patch_file_text(A, source(A, 99))
    assert held(runtime) == {A: []}


# --- what changes the order without a new text ---


def test_a_file_that_comes_back_beside_one_with_the_same_front(ws: Path, serve: Any) -> None:
    engine, url = serve()
    out = typed(ws, url, f"/mount {A}", f"/yoink {A}", f"/mount {B}", f"/reload-brick {A}")
    assert engine.fronts() == {B: [], A: [B]}
    assert len(engine.extracts) == 4  # slot 0, a, b, and a once more
    assert f"Loaded {A} again" in out


def test_moving_and_reloading_alone_compiles_nothing(runtime: Any) -> None:
    for n in NAMES:
        runtime.tools.read(n)
    n = len(runtime.engine.extracts)
    for name in (A, B, A):
        runtime.yoink_brick(name)
        assert "recompiled" not in runtime.reload_brick(name)
    runtime.tools.read(B)  # reading it again
    runtime.yoink_brick(C)
    runtime.tools.read(C)  # parked, and asked for by reading
    assert len(runtime.engine.extracts) == n
    ask(runtime)
    assert runtime.engine.fronts() == CHAIN
    check(runtime)


def test_two_files_never_stand_behind_each_other(runtime: Any) -> None:
    for n in (A, B):
        runtime.tools.read(n)
    runtime.yoink_brick(A, keep_in_ram=False)
    runtime.tools.read(C)
    runtime.tools.read(A)  # beta.py holds the text of alpha.py, gamma.py that of beta.py
    assert held(runtime) == {B: [A], C: [B], A: []}


def test_a_file_from_another_branch_does_not_close_a_circle(runtime: Any) -> None:
    for n in (B, A):
        runtime.tools.read(n)
    runtime.yoink_brick(B, keep_in_ram=False)
    runtime.bookmark_session("alpha alone")  # its brick holds the text of beta.py
    runtime.yoink_brick(A)
    for n in (A, B):
        runtime.tools.read(n)
    assert held(runtime) == {A: [], B: [A]}
    runtime.bookmark_session("both")
    runtime.switch_session("alpha alone")
    runtime.reload_brick(B)
    assert held(runtime) == {A: [B], B: []}


def test_a_switch_does_not_compile_behind_files_of_the_branch_it_leaves(runtime: Any) -> None:
    for n in (A, B):
        runtime.tools.read(n)
    two = runtime.bookmark_session("two").node_id
    for n in (A, B):
        runtime.yoink_brick(n)
    runtime.tools.read(C)
    for h in list(runtime._ram_handles):  # as after a new start of the server
        runtime._evict_exact_handle_safe(h)
        runtime._ram_handles.discard(h)
        runtime._handle_to_logical.pop(h)
    runtime._handles = {C: runtime._handles[C]}
    runtime.switch_session(two)
    assert held(runtime) == {A: [], B: [A]}


def test_an_edit_in_another_branch_is_seen_after_the_switch_back(daemon: Any, runtime: Any) -> None:
    runtime.tools.read(A)
    m = runtime.bookmark_session("m").node_id
    runtime.tools.write(A, source(A, 99))
    runtime.bookmark_session("n")
    runtime.switch_session(m)
    assert "= 99" not in runtime.engine.held[runtime._handles[A]][1]
    daemon.handle_tool_after({"tool_name": "bash", "input": {"command": "ls"}})
    assert "= 99" in runtime.engine.held[runtime._handles[A]][1]


def test_a_switch_compiles_a_lost_file_behind_those_of_its_branch(runtime: Any) -> None:
    for n in (A, B):
        runtime.tools.read(n)
    runtime.bookmark_session("two")
    lost = runtime._handles[B]
    runtime.yoink_brick(A)
    runtime.yoink_brick(B)
    runtime.tools.read(C)
    runtime.engine.held.pop(lost)
    runtime.adapter.evict_exact_handle(lost)
    runtime._ram_handles.discard(lost)
    runtime.switch_session("two")
    assert held(runtime) == {A: [], B: [A]}
    check(runtime)


def test_a_fork_from_an_older_node(runtime: Any) -> None:
    runtime.tools.read(A)
    old = runtime.bookmark_session("one").node_id
    runtime.yoink_brick(A)
    runtime.tools.read(B)
    runtime.bookmark_session("other")
    runtime.fork_session(old)
    runtime.reload_brick(B)
    assert held(runtime) == {A: [], B: [A]}
    runtime.switch_session("other")
    assert held(runtime) == {B: []}


def check(rt: Any) -> None:
    ids = rt._active_engine_ids()
    assert not rt.engine.refusal({"kvlink_brick_ids": ids, "kvlink_compose_mode": rt._sync_bus_view()["compose_mode"]})
    fronts = [rt.engine.held[i][0] for i in ids[1:]]
    assert len(set(fronts)) == len(fronts)
    names = held(rt)
    assert not [(a, b) for a in names for b in names if a in names[b] and b in names[a]]


@pytest.mark.parametrize("seed", range(12))
def test_any_row_of_steps_leaves_every_file_with_a_front_of_its_own(tmp_path: Path, monkeypatch: Any, seed: int) -> None:
    rnd, engine, adapter = random.Random(seed), Engine(), HeliosAdapter(base_url="http://127.0.0.1:9")
    monkeypatch.setattr(adapter, "_post", engine.post)
    files = [f"f{i}.py" for i in range(5)]
    for f in files:
        (tmp_path / f).write_text(source(f))
    rt: Any = KVOSRuntime(tmp_path, adapter, offline=True, enable_time_machine=False)
    rt.engine, marks = engine, []
    for step in range(80):
        f = rnd.choice(files)
        do = rnd.choice(["read", "read", "write", "park", "drop", "reload", "reload", "mark", "switch", "fork", "gc"])
        if do == "read":
            rt.tools.read(f)
        elif do == "write":
            rt.tools.write(f, source(f, rnd.randrange(3)))
        elif do in ("park", "drop") and f in rt._mounted:
            rt.yoink_brick(f, keep_in_ram=do == "park")
        elif do == "reload" and f in rt._handles:
            rt.reload_brick(f)
        elif do == "mark":
            marks.append(rt.bookmark_session(f"m{step}").node_id)
        elif do in ("switch", "fork") and marks:
            (rt.switch_session if do == "switch" else rt.fork_session)(rnd.choice(marks))
        elif do == "gc":
            rt.garbage_collect()
        check(rt)
    rt.close()


# --- a file that does not fit behind the loaded ones ---

FULL = f"{C} is not loaded: the loaded files fill the model's context. Take one out with /yoink FILE, then load it again."


@pytest.fixture
def small(ws: Path, serve: Any) -> tuple[Engine, str]:
    """A server on which each of the three files fits, and two of them, but not all three."""
    engine, url = serve()
    rt = KVOSRuntime(ws, HeliosAdapter(base_url=url), offline=True)
    for n in (A, B):
        rt.tools.read(n)
    last = engine.extracts[-1]
    engine.context = len(engine.ids(last["primer_text"] + last["body_text"])) + 200
    rt.close()
    engine.extracts.clear()
    return engine, url


def test_mounting_too_much_leaves_the_chat_alive(ws: Path, small: Any) -> None:
    engine, url = small
    out = typed(ws, url, *[f"/mount {n}" for n in NAMES])
    assert FULL in out and engine.fronts() == {A: [], B: [A]} and not engine.refused
    out = typed(ws, url, *[f"/mount {n}" for n in NAMES], f"/yoink {A}", f"/mount {C}")
    assert FULL in out and engine.fronts() == {B: [A], C: [B]}
    out = typed(ws, url, "/ast-mount hidden_size num_heads vocab_size --budget 60000")
    assert "is not loaded: the loaded files fill" in out and engine.fronts() and not engine.refused


def test_attaching_too_much_leaves_the_chat_alive(ws: Path, small: Any, capsys: Any) -> None:
    engine, url = small
    chat(ws, url, "-p", *[f"@{n}" for n in NAMES], "What is hidden_size?")
    assert capsys.readouterr().err.replace(NOTHING, "").strip() == FULL
    assert engine.fronts() == {A: [], B: [A]} and "hidden_size = 27" in engine.chats[-1]["messages"][-1]["content"]


def test_a_model_that_reads_and_writes_too_much_is_told(ws: Path, small: Any) -> None:
    engine, url = small
    engine.script = [
        [("read", {"path": n}) for n in NAMES], [("edit", {"path": B, "old_text": "hidden_size = 17", "new_text": "x = 1\n" * 900})],
        [("bash", {"command": f"echo printed; cat {A} {A} {A} > big.py"})], None,
    ]
    typed(ws, url)
    seen = [c["messages"][-1]["content"] for c in engine.chats]
    assert FULL in seen[1] and "hidden_size = 27" in seen[1]  # the text of the file came with the line
    assert f"The file is written, but {B} is not loaded" in seen[2] and "x = 1" in (ws / B).read_text()
    assert "printed" in seen[3] and "big.py is not loaded" in seen[3]
    assert engine.fronts() == {A: []} and not engine.refused


def test_a_file_that_is_too_long_by_itself(runtime: Any) -> None:
    runtime.ensure_t0_anchor()
    runtime.engine.context = 600
    assert runtime.handle_slash_command(f"/mount {A}") == {"ok": False, "error": f"{A} is not loaded: it is too long for the model's context."}


def test_the_daemon_answers_when_a_file_does_not_fit(ws: Path, small: Any) -> None:
    engine, url = small
    rt: Any = KVOSRuntime(ws, HeliosAdapter(base_url=url), offline=True)
    rt.engine, daemon = engine, KVDeckDaemon(rt, port=0, backend_url=url).start()

    def call(what: str, **body: Any) -> tuple[int, dict]:
        req = urllib.request.Request(f"{daemon.url}/v1/kvdeck/{what}", json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            return e.code, json.load(e)

    try:
        code, res = call("mount", paths=NAMES)
        assert (code, res["error"], res["mounted_now"]) == (400, FULL, [A, B])
        code, res = call("tool_before", tool_name="read", input={"path": C})
        assert (code, res["ok"], res["mounted"], res["not_loaded"]) == (200, True, False, FULL)
        assert held(rt) == {A: [], B: [A]}
        for tool, path in (("edit", B), ("bash", A)):
            (ws / path).write_text(source(path) + "x = 1\n" * 1500)
            code, res = call("tool_after", tool_name=tool, input={"path": path, "command": "ls"})
            assert code == 200 and f"{path} is not loaded" in res["declarative_notice"]
        assert held(rt) == {}
        check(rt)
    finally:
        daemon.stop()


def test_a_switch_without_room_or_server_leaves_all_in_order(runtime: Any, daemon: Any) -> None:
    for n in (A, B):
        runtime.tools.read(n)
    two, lost = runtime.bookmark_session("two").node_id, runtime._handles[B]
    runtime.tools.write(A, source(A, 99))
    runtime.yoink_brick(B)
    runtime.adapter.evict_exact_handle(lost)
    runtime._ram_handles.discard(lost)
    runtime.engine.context = 3000  # room for one of them: a version that was edited away is compiled again too
    res = runtime.handle_slash_command(f"/switch {two}")
    assert res["ok"] and f"{B} is not loaded" in res["output"]
    runtime.engine.context = 10**9
    assert held(runtime) == {A: []}
    check(runtime)
    daemon.handle_tool_before({"tool_name": "read", "input": {"path": A}})  # the checksum is that of the brick in use
    assert "= 99" in runtime.engine.held[runtime._handles[A]][1]


# --- a brick that was parked without its state ---


@pytest.mark.parametrize("back", [f"/reload-brick {A}", f"/mount {A}"])
def test_a_parked_file_that_comes_back_alone_is_not_refused(ws: Path, serve: Any, back: str, monkeypatch: Any) -> None:
    engine, url = serve()
    monkeypatch.setattr("kvlink.host_memory.room_above_floor", lambda need: False)  # so they leave without their states
    typed(ws, url, f"/mount {A}", f"/mount {B}", f"/yoink {A}", f"/yoink {B}", back)
    assert engine.stripped and engine.chats and not engine.refused
    assert engine.chats[-1]["kvlink_brick_ids"][-1] not in engine.stripped and engine.chats[-1]["kvlink_compose_mode"] == "naive_last"


def test_the_mode_the_user_has_set_stays(ws: Path, serve: Any) -> None:
    _, url = serve()
    rt = KVOSRuntime(ws, HeliosAdapter(base_url=url), offline=True, compose_mode="naive_last")
    for n in (A, B):
        rt.tools.read(n)
    for n in (A, B):
        rt.yoink_brick(n)
    assert rt.reload_brick(A)["mount"]["compose_mode"] == "naive_last"
    rt.close()


# --- rules of the watcher, and servers of another kind ---


def test_rules_stand_behind_the_rules_before_them(ws: Path, serve: Any) -> None:
    engine, url = serve()
    rules = ws / "rules"
    rules.mkdir()
    (rules / "one.md").write_text("# One\nNever touch one.")
    rt = KVOSRuntime(ws, HeliosAdapter(base_url=url), offline=True, watch_mode="advisory", rules_dir=rules)
    rt.ensure_t0_anchor()
    compiled = lambda: rt.watcher.compile_rules(t0_text=rt._t0_text, system_prompt=rt.system_prompt)["compiled_now"]  # noqa: E731
    assert compiled() == list(rt.watcher.rules)
    made = engine.extracts[1:]
    assert [e["primer_text"] for e in made] == [rt._t0_text + "".join(e["body_text"] for e in made[:i]) for i in range(len(made))]
    assert compiled() == []
    (rules / "two.md").write_text("# Two\nNever touch two.")
    assert compiled() == ["custom_two"]
    rt.close()


def test_all_bricks_and_fronts_fill_whole_pages(runtime: Any) -> None:
    for n in NAMES:
        runtime.tools.read(n)
    runtime.tools.write(B, source(B, 1234))
    assert runtime.engine.fill and not any(runtime.engine.fill)


def test_a_server_that_cannot_count_tokens(ws: Path, serve: Any) -> None:
    engine, url = serve(tokenizer=False)
    typed(ws, url, *[f"/mount {n}" for n in NAMES])
    assert engine.fronts() == CHAIN
    assert not any("# x" in e["body_text"] for e in engine.extracts)
    assert engine.asked == 1


def test_a_text_server_gets_no_bricks(ws: Path, serve: Any) -> None:
    engine, url = serve()
    typed_lines = [f"/mount {A}", f"/yoink {A}", f"/mount {B}", f"/reload-brick {A}", "What is hidden_size?", "/quit"]
    chat(ws, url, "--no-tui", "--tier", "text_api", typed="\n".join(typed_lines) + "\n")
    assert {path for path, _ in engine.requests} <= {"/v1/chat/completions", "/v1/kv/offload", "/v1/kv/reload"}
    assert len(engine.chats) == 1 and not engine.chats[0].get("kvlink_brick_ids")


def test_a_text_server_is_not_told_that_something_was_compiled(ws: Path) -> None:
    rt = KVOSRuntime(ws, OpenAIFallbackAdapter(base_url="http://127.0.0.1:9", default_model="m"), offline=True)
    for line in (f"/mount {A}", f"/yoink {A}", f"/mount {B}"):
        rt.handle_slash_command(line)
    assert rt.handle_slash_command(f"/reload-brick {A}")["output"] == f"{A} is back"
    rt.close()


# --- repairs while the person reads or types ---


def much_alike(name: str, rev: int = 0) -> str:
    """Settings files with 40 of 100 lines in common, and one line that only this version has."""
    word = name.split(".")[0]
    return "\n".join([f"{word}_only_r{rev} = 1", *(f"{word}_{i} = {i}" for i in range(60)), *(f"mode_{i} = {i}" for i in range(40))]) + "\n"


@pytest.fixture
def alike(runtime: Any, ws: Path) -> Any:
    for n in NAMES:
        (ws / n).write_text(much_alike(n))
    return runtime


def repair_all(rt: Any) -> int:
    n = 0
    while rt.repairs.step() == bf.REPAIR_SECONDS:
        assert (n := n + 1) < 50
        check(rt)
    return n


def in_fronts(rt: Any) -> str:
    return "".join(rt.engine.held[i][0] or "" for i in rt._active_engine_ids())


def strangers(rt: Any) -> list[tuple[str, str]]:
    names = held(rt)
    return [(a, b) for a in names for b in names if a < b and a not in names[b] and b not in names[a]]


def test_a_deleted_line_leaves_the_files_compiled_later(alike: Any) -> None:
    for n in NAMES:
        alike.tools.read(n)
    alike.tools.write(A, much_alike(A, 1))
    assert "alpha_only_r0" in in_fronts(alike)
    assert repair_all(alike) == 2 and repair_all(alike) == 0
    assert "alpha_only_r0" not in in_fronts(alike) and "alpha_only_r1" in in_fronts(alike)
    assert held(alike) == CHAIN and len(alike.engine.held) == 4  # the replaced bricks are gone from the server


def test_look_alikes_that_never_met_read_each_other(alike: Any, ws: Path) -> None:
    (ws / B).write_text(source(B))
    (ws / "delta.py").write_text(source("delta.py", 3))
    for n in (B, A):
        alike.tools.read(n)
    alike.yoink_brick(A)
    for n in ("delta.py", C):
        alike.tools.read(n)
    alike.yoink_brick("delta.py")
    alike.reload_brick(A)  # every file in its front is loaded, but neither it nor gamma.py has read the other
    assert strangers(alike) == [(A, C)]
    assert repair_all(alike) == 1 and strangers(alike) == [] and held(alike)[A] == [B, C]
    ask(alike)
    assert not alike.engine.refused


def test_a_file_that_leaves_takes_no_wording_along(alike: Any) -> None:
    for n in (A, B):
        alike.tools.read(n)
    alike.yoink_brick(A)
    assert repair_all(alike) == 1 and held(alike) == {B: []}
    alike.reload_brick(A)
    check(alike)
    assert repair_all(alike) == 0 and held(alike) == {B: [], A: [B]}


def test_files_that_have_little_in_common_cost_nothing(runtime: Any) -> None:
    for n in (A, B):
        runtime.tools.read(n)
    runtime.yoink_brick(A)
    runtime.yoink_brick(B)
    runtime.tools.read(C)
    runtime.reload_brick(B)
    assert strangers(runtime) and repair_all(runtime) == 0


def test_the_switches_of_the_studio_count_here_too(alike: Any, monkeypatch: Any) -> None:
    monkeypatch.setattr(bf, "REPAIR_SHARED", False)
    test_files_that_have_little_in_common_cost_nothing(alike)


def test_a_branch_keeps_the_brick_it_was_saved_with(alike: Any) -> None:
    for n in (A, B):
        alike.tools.read(n)
    alike.tools.write(A, much_alike(A, 1))
    two, was = alike.bookmark_session("two").node_id, alike._handles[B]
    assert repair_all(alike) == 1 and alike._handles[B] != was and was in alike.engine.parked
    alike.switch_session(two)
    check(alike)
    assert alike._handles[B] == was


def test_no_repair_reads_a_hidden_file(alike: Any, ws: Path) -> None:
    for n in NAMES:
        alike.tools.read(n)
    alike.tools.write(B, much_alike(B, 1))  # gamma.py has to be compiled again
    (ws / ".kvstudio").mkdir(exist_ok=True)
    (ws / ".kvstudio/guardrails.json").write_text(json.dumps({"rules": [{"pattern": A, "mode": "deny"}]}))
    sent = len(alike.engine.extracts)
    repair_all(alike)
    assert len(alike.engine.extracts) > sent and not any("alpha_" in str(e) for e in alike.engine.extracts[sent:])
    # alpha.py itself stays in the chat until it is touched. So beta.py keeps its front: a new one would be that of alpha.py.
    assert held(alike) == {A: [], B: [A], C: [B]}


def test_a_repair_that_is_refused_leaves_the_brick_in_use(alike: Any) -> None:
    for n in (A, B):
        alike.tools.read(n)
    alike.tools.write(A, much_alike(A, 1))
    alike._pending_notices.clear()
    was, alike.engine.context = dict(alike._handles), 100
    assert [alike.repairs.step() for _ in range(5)] == [bf.IDLE_SECONDS] * 3 + [None] * 2
    assert alike._handles == was and alike._mounted == [A, B] and not alike._pending_notices
    alike.engine.context = 10**9
    with alike.repairs.working():
        pass
    assert repair_all(alike) == 1


def test_no_file_leaves_a_full_card_for_a_repair(alike: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """When nobody asks. The server is asked once, then the next line of the person starts it again."""
    from kvlink.studio.adapters import ServerBusyError

    for n in (A, B, C):
        alike.tools.read(n)
    alike.tools.write(A, much_alike(A, 1))
    was, mounted, asked = dict(alike._handles), list(alike._mounted), []

    def full(*a: Any, **kw: Any) -> Any:
        asked.append(1)
        raise ServerBusyError()

    with monkeypatch.context() as m:
        m.setattr(alike.adapter, "extract_brick", full)
        assert alike.repairs.step() is None
    assert len(asked) == 1 and alike._handles == was and alike._mounted == mounted and not alike.room.aside()
    assert repair_all(alike) == 2


def test_files_that_come_and_go_rest(alike: Any) -> None:
    alike.tools.read(A)
    alike.tools.read(B)
    alike.repairs._repairs[B] = [time.monotonic()] * bf.MAX_REPAIRS
    alike.yoink_brick(A)  # it shares wording with beta.py
    alike.tools.read(C)
    assert repair_all(alike) <= 1 and B in alike._mounted and held(alike)[B] == [A]
    assert bf.REPAIR_WINDOW - 60 < alike.repairs.step() <= bf.REPAIR_WINDOW


class Typist:
    """Types the next line when `ready` says so, as a person who waits for nothing but reads for a while."""

    def __init__(self, *lines: tuple[str, Callable[[], bool]]) -> None:
        self.lines = list(lines)

    def isatty(self) -> bool:
        return True

    def readline(self, *a: Any) -> str:
        if not self.lines:
            return ""
        line, ready = self.lines.pop(0)
        end = time.monotonic() + 20
        while not ready():
            assert time.monotonic() < end, f"nothing happened before {line}"
            time.sleep(0.01)
        return line + "\n"


@pytest.mark.parametrize("how", ["typed", "rpc"])
def test_the_chat_repairs_while_the_person_reads(ws: Path, serve: Any, monkeypatch: Any, how: str) -> None:
    engine, url = serve()
    monkeypatch.setattr(bf, "REPAIR_SECONDS", 0.05)
    for n in NAMES:
        (ws / n).write_text(much_alike(n))
    now, repaired = lambda: True, lambda: len(engine.extracts) == 5  # slot 0, three files, and beta.py once more  # noqa: E731
    lines = [(f"/mount {A}", now), (f"/mount {B}", now), (f"/yoink {A}", now), (f"/yoink {B}", now), (f"/mount {C}", now), (f"/reload-brick {B}", now)]
    if how == "typed":
        typist, args = Typist(*lines, ("What is mode_3?", repaired), ("/quit", now)), ["--no-tui"]
    else:
        rpc = [(json.dumps({"type": "slash", "command": line}), ready) for line, ready in lines]
        ask_it = (json.dumps({"type": "prompt", "message": "What is mode_3?"}), repaired)
        typist, args = Typist(*rpc, ask_it, ("", lambda: bool(engine.chats))), ["--mode", "rpc"]
    out = io.StringIO()
    assert main(["chat", "--workspace", str(ws), "--backend", url, "--sidecar", url, "--no-canary", *args], stdin=typist, stdout=out) == 0  # type: ignore[arg-type]
    assert engine.fronts() == {C: [], B: [C]} and not engine.refused, out.getvalue()


def test_nothing_is_repaired_while_work_is_done(alike: Any, monkeypatch: Any) -> None:
    monkeypatch.setattr(bf, "REPAIR_SECONDS", 0.01)
    monkeypatch.setattr(bf, "OLD_LINES_SECONDS", 0.01)
    with alike.repairs.working():
        with alike.repairs.working():
            for n in NAMES:
                alike.tools.read(n)
            alike.tools.write(A, much_alike(A, 1))
        sent = len(alike.engine.extracts)
        alike.repairs._when_idle()  # a timer that went off just before the work began
        time.sleep(0.2)
        assert len(alike.engine.extracts) == sent
    end, left = time.monotonic() + 20, True
    while left:
        assert time.monotonic() < end
        time.sleep(0.01)
        with alike.repairs._lock:
            left = "alpha_only_r0" in in_fronts(alike)
    alike.close()
    assert alike.repairs._timer is None


def test_a_text_server_has_nothing_to_repair(ws: Path) -> None:
    rt = KVOSRuntime(ws, OpenAIFallbackAdapter(base_url="http://127.0.0.1:9", default_model="m"), offline=True)
    for n in NAMES:
        rt.tools.read(n)
    rt.tools.write(A, much_alike(A, 1))
    assert rt.repairs.step() is None
    rt.close()


@pytest.mark.parametrize("seed", range(12))
def test_any_row_of_steps_ends_repaired(tmp_path: Path, monkeypatch: Any, seed: int) -> None:
    """After the repairs no two alike files are strangers, no deleted line is left in a front, and the work ends."""
    monkeypatch.setattr(bf, "MAX_REPAIRS", 10**6)
    rnd, engine, adapter = random.Random(seed), Engine(), HeliosAdapter(base_url="http://127.0.0.1:9")
    monkeypatch.setattr(adapter, "_post", engine.post)
    files = [f"f{i}.py" for i in range(5)]
    for f in files:
        (tmp_path / f).write_text(much_alike(f))
    rt: Any = KVOSRuntime(tmp_path, adapter, offline=True, enable_time_machine=False)
    rt.engine, marks = engine, []
    for step in range(60):
        f = rnd.choice(files)
        do = rnd.choice(["read", "read", "write", "write", "park", "drop", "reload", "reload", "mark", "switch", "gc"])
        if do == "read":
            rt.tools.read(f)
        elif do == "write":
            rt.tools.write(f, much_alike(f, step))
        elif do in ("park", "drop") and f in rt._mounted:
            rt.yoink_brick(f, keep_in_ram=do == "park")
        elif do == "reload" and f in rt._handles:
            rt.reload_brick(f)
        elif do == "mark":
            marks.append(rt.bookmark_session(f"m{step}").node_id)
        elif do == "switch" and marks:
            rt.switch_session(rnd.choice(marks))
        elif do == "gc":
            rt.garbage_collect()
        check(rt)
        if rnd.random() < 0.5:
            before = {n: engine.held[rt._handles[n]][1] for n in rt._mounted}
            repair_all(rt)
            assert {n: engine.held[rt._handles[n]][1] for n in rt._mounted} == before and strangers(rt) == [], (seed, step)
            present = "".join(before.values())
            old = [m for m in re.findall(r"(f\d)_only_r(\d+)", in_fronts(rt)) if f"{m[0]}.py" in before and f"{m[0]}_only_r{m[1]} =" not in present]
            assert old == [], (seed, step)
    rt.close()

"""The page shows no number that is old or made up, and a full disk is said in words.

Real Studio server, pretended model server on this computer. No GPU.
"""
from __future__ import annotations

import errno
import json
import os
import subprocess
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from kvlink.studio import server as studio_server
from kvlink.studio.pipeline_topology import build_pipeline_topology

ROOT = Path(__file__).resolve().parents[1]


class Model(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:
        pass

    def reply(self, code: int, body: str) -> None:
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body.encode())

    def do_GET(self) -> None:
        row = {"id": "pretend", **self.server.row}
        self.reply(200, json.dumps({"data": [row]})) if self.path == "/v1/models" else self.reply(404, "")

    def do_POST(self) -> None:
        self.server.asked.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        self.reply(200, 'data: {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}\n\ndata: [DONE]\n\n')


def serve(server) -> None:
    threading.Thread(target=server.serve_forever, daemon=True).start()


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    made = ThreadingHTTPServer(("127.0.0.1", 0), Model)
    made.row, made.asked = {"max_model_len": 131072}, []
    serve(made)
    yield made
    made.shutdown()
    made.server_close()


@pytest.fixture
def studio(tmp_path: Path, model, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.py").write_text("def a():\n    return 1\n" + "x = 1  # filler\n" * 200)
    srv = studio_server.create_server(
        port=0, workspace=ws, backend=f"http://127.0.0.1:{model.server_address[1]}", adapter_type="openai",
        state_dir=tmp_path / "state", audit_path=tmp_path / "audit.jsonl", floor_path=tmp_path / "none.json",
        default_max_tokens=120000,
    )
    serve(srv)
    yield srv
    srv.shutdown()
    srv.kernel.close()
    srv.server_close()


def call(srv, path: str, body: dict | None = None) -> tuple[int, str]:
    request = urllib.request.Request(
        f"http://127.0.0.1:{srv.server_address[1]}{path}",
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "X-Studio-Human-Token": srv.kernel.guardrails.human_token},
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as answer:
            return answer.status, answer.read().decode()
    except urllib.error.HTTPError as refused:
        return refused.code, refused.read().decode()


def test_the_window_and_the_longest_answer_are_the_real_ones(studio, model) -> None:
    brain = build_pipeline_topology(studio.kernel, studio.chimera)["brain"]["active"]
    assert (brain["context_window"], brain["max_tokens"]) == (131072, 120000)


def test_no_window_is_made_up(studio, model) -> None:
    model.row = {}
    studio.kernel.adapter._max_model_len = None
    brain = build_pipeline_topology(studio.kernel, studio.chimera)["brain"]["active"]
    assert brain["context_window"] is None


def test_a_question_without_a_limit_gets_the_one_studio_was_started_with(studio, model) -> None:
    status, _ = call(studio, "/api/studio/chat", {"message": "hello", "enable_tools": False})
    assert status == 200 and model.asked[-1]["max_tokens"] == 120000


def test_the_card_of_a_file_changed_elsewhere_is_not_old(studio) -> None:
    studio.kernel.mount_file("a.py")

    def tokens() -> int:
        state = json.loads(call(studio, "/api/studio/state")[1])
        return next(b["tokens"] for b in state["activeBricks"] if b.get("file") == "a.py")

    before = tokens()
    (studio.kernel.workspace_root / "a.py").write_text("def a():\n    return 2\n")
    assert tokens() < before


def full(path: str) -> OSError:
    return OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), path)


class Disk:
    def __init__(self, blocks: int, slots: int) -> None:
        self.f_bavail, self.f_favail, self.f_files = blocks, slots, 1000


@pytest.mark.parametrize("disk,why", [(Disk(0, 500), "the disk is full"), (Disk(10_000, 0), "no free file slots")])
def test_a_full_disk_is_one_plain_sentence(tmp_path, monkeypatch, disk, why) -> None:
    monkeypatch.setattr(os, "statvfs", lambda _: disk)
    said = studio_server.say_full_disk(str(full(str(tmp_path / "notes.md.kvstudio.12.ab.tmp"))), tmp_path)
    assert why in said and "Could not write notes.md because" in said and "still works" in said
    assert "Errno" not in said and str(tmp_path) not in said
    assert studio_server.say_full_disk("something else", tmp_path) == "something else"


@pytest.mark.parametrize("path,body", [("/api/studio/kv/mount", {"path": "a.py"}), ("/api/studio/chat", {"message": "hi"})])
def test_a_route_that_meets_a_full_disk_says_so(studio, monkeypatch, path, body) -> None:
    def refuse(*args, **kwargs):
        raise full("/somewhere/state.json")

    monkeypatch.setattr(studio.kernel, "mount_file", refuse)
    monkeypatch.setattr(studio.kernel, "stream_chat", refuse)
    _, answer = call(studio, path, body)
    assert "Could not write state.json because" in answer and "Errno" not in answer


def run_node(script: str) -> dict:
    proc = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, cwd=ROOT, timeout=30)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_the_page_names_no_limit_of_its_own() -> None:
    sent = run_node("""
        let body;
        globalThis.fetch = async (url, o) => { if (o?.method === "POST") body = JSON.parse(o.body); return new Response(""); };
        const { api } = await import("./studio_v2/modules/api_client.js");
        await api.streamChat({ message: "hi" }).catch(() => {});
        console.log(JSON.stringify(body));
    """)
    assert sent["message"] == "hi" and "max_tokens" not in sent


def test_an_old_reading_of_a_card_is_marked_so_that_its_numbers_are_not_shown() -> None:
    html = run_node("""
        import { fleet } from "./studio_v2/modules/cockpit_console.js";
        const at = (utc) => fleet({ fleet_health: { observed_utc: utc, host_ram: { available_gib: 40 }, gpus: [{ id: "0", util_pct: 87, observed_utc: utc }] } });
        console.log(JSON.stringify({ old: at("2020-01-01T00:00:00Z"), now: at(new Date().toISOString()) }));
    """)
    assert "cp-gpu cp-aging is-old" in html["old"] and "No current reading" in html["old"]
    assert "is-old" not in html["now"]
    css = (ROOT / "studio_v2/styles/cockpit.css").read_text()
    assert ".cp-aging.is-old .cp-now { display:none; }" in css


def test_the_file_menu_closes_when_a_question_goes_and_ruler_labels_fit_a_phone() -> None:
    app = (ROOT / "studio_v2/app.js").read_text()
    sending = app[app.index("async function streamAssistantReply("):]
    assert '$("plus-popover")?.classList.add("is-hidden")' in sending[: sending.index("await api.streamChat(")]
    phone = (ROOT / "studio_v2/styles/phone.css").read_text()
    assert ".addr-ruler-track .addr-ruler-seg { min-height: 0; }" in phone  # one class loses to the rule for buttons

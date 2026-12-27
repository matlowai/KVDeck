"""The model servers in the menu: from the person's settings file and from this computer. A new Studio knows and asks nobody else."""
from __future__ import annotations

import json
import re
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator

import pytest

from kvlink.studio import servers, sidecar_pipeline
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.pipeline_topology import build_pipeline_topology
from test_stop_answer import Studio, studios  # noqa: F401



class Lists(BaseHTTPRequestHandler):
    def log_message(self, *_: Any) -> None:
        pass

    def do_GET(self) -> None:
        self.server.asked.append(self.path)  # type: ignore[attr-defined]
        found = self.path == "/v1/models"
        body = json.dumps({"object": "list", "data": [{"id": "org/found-here", "max_model_len": 4096}]} if found else {}).encode()
        self.send_response(200 if found else 404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture()
def here() -> Iterator[Any]:
    s = ThreadingHTTPServer(("127.0.0.1", 0), Lists)
    s.asked = []  # type: ignore[attr-defined]
    threading.Thread(target=s.serve_forever, args=(0.02,), daemon=True).start()
    yield s
    s.shutdown()
    s.server_close()


@pytest.fixture()
def file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(servers, "settings_file", lambda: tmp_path / "servers.json")
    monkeypatch.setattr(servers, "ports_here", lambda: [])
    monkeypatch.delenv("KVDECK_SIDECAR_URL", raising=False)
    return tmp_path / "servers.json"


class Off:
    name, base_url, default_model = "openai", "http://127.0.0.1:9", ""

    def health(self, *a: Any, **k: Any) -> dict[str, Any]:
        return {"live": False}

    def __getattr__(self, name: str) -> Any:
        raise AttributeError(name)


def menu(s: Studio) -> list[dict[str, Any]]:
    return build_pipeline_topology(s.kernel, None, boot_backbone=s.kernel._boot_backbone)["brain"]["available_backbones"]


@pytest.fixture()
def studio(studios: Any, file: Path) -> Studio:  # noqa: F811
    from kvlink.studio.adapters import OpenAIFallbackAdapter

    return studios(OpenAIFallbackAdapter(base_url="http://127.0.0.1:9"))


@pytest.fixture()
def of_earlier_tests() -> set[threading.Thread]:
    """Threads that run before this test has a Studio: an earlier test's may still be asking its own server."""
    return set(threading.enumerate()) - {threading.current_thread()}


def test_a_new_studio_shows_and_asks_only_the_named_server(
    of_earlier_tests: set[threading.Thread], studio: Studio, monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: set[tuple[Any, ...]] = set()
    real = socket.create_connection

    def connect(at: Any, *a: Any, **k: Any) -> Any:
        if threading.current_thread() not in of_earlier_tests:
            asked.add(tuple(at[:2]))
        return real(at, *a, **k)

    monkeypatch.setattr(socket, "create_connection", connect)
    assert [b["backend_url"] for b in menu(studio)] == ["http://127.0.0.1:9"]
    assert studio.post("/api/studio/backend/probe", {})["ok"]
    assert studio.post("/api/studio/memory/sleep_consolidate", {"distill_to_soul": True})["distillation"]["applied"] is False
    assert "skipped" in studio.http.sidecar_orchestrator.run_stage("pre_turn", [{"role": "user", "content": "x"}])
    own = ("127.0.0.1", studio.http.server_address[1])
    assert {a for a in asked if a != own} <= {("127.0.0.1", 9)}


def test_the_settings_file(studio: Studio, file: Path) -> None:
    file.write_text(json.dumps({"servers": [
        {"name": "Big card", "address": "http://192.168.1.20:8000/", "model": "org/a"}, {"address": "http://192.168.1.20:8001", "id": "second"},
        {"name": "Same model, other machine", "address": "http://192.168.1.21:8000", "model": "org/a"},
        {"address": "https://example.com", "model": "x"}, {"address": "http://127.0.0.1:1", "adapter": "nobody"},
    ]}))
    found = {b["id"]: b for b in menu(studio)}
    assert [b["label"] for b in list(found.values())[1:]] == ["Big card (192.168.1.20:8000)", "192.168.1.20:8001", "Same model, other machine (192.168.1.21:8000)"]
    assert "second" in found and all(b["adapter"] == "openai" for b in list(found.values())[1:])
    trouble = build_pipeline_topology(studio.kernel, None)["brain"]["servers_trouble"]
    assert "server 4: " in trouble and "example.com" in trouble and "server 5: adapter 'nobody'" in trouble
    file.write_text("{")
    assert "cannot be read" in build_pipeline_topology(studio.kernel, None)["brain"]["servers_trouble"]


def test_servers_of_this_computer_are_found_when_somebody_looks(studio: Studio, here: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    port = here.server_address[1]
    monkeypatch.setattr(servers, "ports_here", lambda: [port, 9])
    menu(studio)
    assert here.asked == []
    res = studio.post("/api/studio/backend/probe", {"here": True})
    assert res["probes"] == {f"http://127.0.0.1:{port}": {"live": True}}
    found = res["topology"]["brain"]["available_backbones"][-1]
    assert (found["label"], found["context_window"]) == (f"found-here (127.0.0.1:{port})", 4096)
    chosen = studio.post("/api/studio/backend/select", {"backbone_id": found["id"]})
    assert chosen["ok"] and chosen["model_id"] == "org/found-here" and studio.kernel.adapter.base_url == f"http://127.0.0.1:{port}"


def test_a_server_without_a_named_model_is_asked_when_it_is_chosen(studio: Studio, file: Path, here: Any) -> None:
    file.write_text(json.dumps({"servers": [{"id": "a", "address": f"http://127.0.0.1:{here.server_address[1]}"}, {"id": "b", "address": "http://127.0.0.1:9"}]}))
    assert studio.post("/api/studio/backend/select", {"backbone_id": "a"})["model_id"] == "org/found-here"
    assert "No model server answers at http://127.0.0.1:9. " in studio.post("/api/studio/backend/select", {"backbone_id": "b"})["error"]


def test_the_sidecar(file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert sidecar_pipeline.named_sidecar() == {}
    file.write_text(json.dumps({"sidecar": {"address": "http://192.168.1.20:8001"}}))
    assert sidecar_pipeline.named_sidecar() == {"default_sidecar_url": "http://192.168.1.20:8001/v1/chat/completions", "default_model": "default"}
    orch = sidecar_pipeline.SidecarOrchestrator(**sidecar_pipeline.named_sidecar())
    assert {t["sidecar_url"] for t in orch.get_config()["tasks"]} == {"http://192.168.1.20:8001/v1/chat/completions"}
    monkeypatch.setenv("KVDECK_SIDECAR_URL", "http://127.0.0.1:7")
    assert sidecar_pipeline.named_sidecar()["default_sidecar_url"] == "http://127.0.0.1:7/v1/chat/completions"
    monkeypatch.setenv("KVDECK_SIDECAR_URL", "off")
    assert sidecar_pipeline.named_sidecar() == {}


def test_the_terminals_auto_sidecar_follows_the_file(file: Path, here: Any) -> None:
    from kvlink.os_core.backend_discovery import discover_sidecar

    file.write_text(json.dumps({"sidecar": f"http://127.0.0.1:{here.server_address[1]}/v1/chat/completions"}))
    assert discover_sidecar("auto", env={}, candidate_urls=()).models == ("org/found-here",)
    file.unlink()
    assert discover_sidecar("auto", env={}, candidate_urls=()) is None

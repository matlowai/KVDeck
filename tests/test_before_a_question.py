"""Before a question of the coding agent KVDeck asks the model server only what the question needs, and the same thing once.

No network, no GPU: the real kernel and the real client against a pretended server on this computer."""
from __future__ import annotations

import io
import threading
import urllib.request
from pathlib import Path
from typing import Any, Iterator

import pytest

from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.card_pages import STORED_TEXT
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel

from test_hidden_from_models import page
from test_os_brick_fronts import serve  # noqa: F401


@pytest.fixture()
def k(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, serve: Any) -> Iterator[StudioKernel]:  # noqa: F811
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    ws = tmp_path / "ws"
    ws.mkdir()
    for name in ("one.md", "two.md"):
        (ws / name).write_text(page(name))
    engine, url = serve()
    made = StudioKernel(ws, adapter=HeliosAdapter(url), state_dir=tmp_path / "state",
                        guardrails=GuardrailsEngine(ws, audit_path=tmp_path / "a.jsonl", floor_path=tmp_path / "none.json"))
    made.engine = engine  # type: ignore[attr-defined]
    made.mount_file("one.md")
    yield made
    made.close()


def test_a_question_does_not_wait_for_the_picture_of_the_card(k, monkeypatch) -> None:
    asked, old = [], k.adapter.vram_map
    monkeypatch.setattr(k.adapter, "vram_map", lambda: asked.append(threading.current_thread()) or old())
    k.engine.script = [[("read_file", {"path": "two.md"})]]
    out = list(k.run_coding_agent_turn("First?", auto_approve_writes=True, context_mode="kv_os"))
    assert out[-1][0] == "done" and threading.current_thread() not in asked  # the quiet time afterwards may make it
    out = list(k.stream_chat("How are you?", enable_tools=False, context_mode="kv_os"))
    assert next(p for e, p in out if e == "mount")["vram_map"]  # the page's chat shows it, also with the join of the agent


def test_the_list_of_stored_files_is_asked_for_once(k, monkeypatch) -> None:
    asked, old, real = [], k.adapter.list_engine_bricks, urllib.request.urlopen
    numbers = b"flare_total_kv_pages 1000\nflare_free_kv_pages 900\nflare_kv_page_tokens 64\n"
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, *a, **kw: io.BytesIO(numbers) if str(req).endswith("/metrics") else real(req, *a, **kw))
    monkeypatch.setattr(k.adapter, "list_engine_bricks", lambda: asked.append(1) or old())
    said = k.adapter.health()
    assert said["live"] and said["gpu_metrics"][STORED_TEXT] > 0 and len(asked) == 1  # the numbers count the stored files, from the same list
    assert k.adapter.metrics()[STORED_TEXT] > 0 and len(asked) == 2  # later it is asked again

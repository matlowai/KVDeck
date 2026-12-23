"""Every kind of event is looked through before a listener that is not the person gets it."""
from __future__ import annotations

import json
import threading
import time
import urllib.request
from pathlib import Path

import pytest

from kvlink.studio.kernel import StudioKernel
from kvlink.studio.server import create_server

from test_hidden_from_models import by_tag, k, rule  # noqa: F401

WORDS = "Please look at secret_plan.md, it says that the ash falls."


@pytest.mark.parametrize("kind", [
    "kv_reload", "timeline_span_start", "timeline_span_end", "agent_amendment_queued", "agent_followup_queued",
    "memory_diff", "webmcp_dispatch", "state_sync", "a_kind_of_tomorrow",
])
def test_no_kind_names_a_hidden_file(k: StudioKernel, kind: str) -> None:
    for name in ("ash.md", "secret_plan.md"):
        (k.workspace_root / name).write_text("The ash grows.\n" * 20)
        k.mount_file(name)
    (k.workspace_root / ".kvstudio").mkdir(exist_ok=True)
    k.guardrails.policy_path.write_text(json.dumps({**k.guardrails.get_policy(), "locked_paths": ["secret_plan.md"]}))
    payload = {
        "brick_id": "ent_secret_plan_md", "path": "secret_plan.md", "file": "file:secret_plan.md", "label": WORDS, "message": WORDS, "new_request": WORDS,
        "paths": ["ash.md", "secret_plan.md"], "span": {"label": WORDS, "args": {"path": "secret_plan.md"}, "ms": 5}, "arguments": {"path": "secret_plan.md"},
        "events": [{"path": "secret_plan.md"}], "long": "x" * 5000, "odd": "a\x00b", "seen": "ash.md", "seen_id": "ent_ash_md", "ms": 1.5, "status": "ok",
    }
    before = json.dumps(payload)
    out = k.event_for_agents(kind, payload)
    text = json.dumps(out)
    assert "secret_plan" not in text and "ash falls" not in text and "xxx" not in text
    assert out["paths"] == ["ash.md"] and (out["seen"], out["seen_id"], out["ms"], out["status"]) == ("ash.md", "ent_ash_md", 1.5, "ok")
    assert out["span"] == {"ms": 5} and json.dumps(payload) == before  # the journal keeps the whole


def test_the_name_of_a_page_tool_stays(k: StudioKernel) -> None:
    payload = {"call_id": "c1", "name": "graph.focus", "arguments": {"path": "x"}}
    assert k.event_for_agents("webmcp_dispatch", payload) == {"call_id": "c1", "name": "graph.focus", "arguments": {}}
    assert k.event_for_agents("state_sync", {"name": "graph.focus"}) == {"name": "[redacted]"}


def test_the_stream_of_an_agent_goes_on(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    for name in ("ash.md", "birch.md", "secret_plan.md"):
        (ws / name).write_text("The ash grows.\n" * 20)
    srv = create_server(port=0, workspace=ws, backend="http://127.0.0.1:9", state_dir=tmp_path / "state", floor_path=tmp_path / "floor.json")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    live: list[str] = []

    def listen() -> None:
        try:
            for line in urllib.request.urlopen(f"http://127.0.0.1:{srv.server_address[1]}/api/studio/events", timeout=20):
                live.append(line.decode())
        except OSError:
            pass

    threading.Thread(target=listen, daemon=True).start()
    k, end = srv.kernel, time.monotonic() + 10
    try:
        while "event: connected\n" not in live and time.monotonic() < end:
            time.sleep(0.02)
        k.mount_file("ash.md")  # each names a brick that the graph knows
        k.mount_file("birch.md")
        k.evict_brick("ent_birch_md")
        k.mount_file("secret_plan.md")
        while "ent_secret_plan_md" not in "".join(live) and time.monotonic() < end:  # not hidden yet
            time.sleep(0.02)
        mark, cursor = len("".join(live)), k.event_journal.latest_cursor
        (ws / ".kvstudio").mkdir(exist_ok=True)
        k.guardrails.policy_path.write_text(json.dumps({**k.guardrails.get_policy(), "locked_paths": ["secret_plan.md"]}))
        k.write_file("secret_plan.md", "new\n")
        k.evict_brick("ent_secret_plan_md")
        k.emit("state_sync", {"reason": "last"})
        while '"last"' not in "".join(live) and time.monotonic() < end:
            time.sleep(0.02)
        text = "".join(live)
        assert '"last"' in text and '"brick_id": "ent_ash_md"' in text and "event: kv_evict" in text
        later = text[mark:]
        assert "event: file_saved" in later and "event: kv_evict" in later and "secret_plan" not in later
        with urllib.request.urlopen(f"http://127.0.0.1:{srv.server_address[1]}/api/studio/events/replay?after_cursor=0") as f:
            old = f.read().decode()
        assert "ent_ash_md" in old and "secret_plan" not in old  # asked now, also about what was before
        assert "secret_plan" in json.dumps(k.event_journal.replay_after(cursor, principal="human"))
    finally:
        srv.shutdown()
        srv.server_close()
        k.close()

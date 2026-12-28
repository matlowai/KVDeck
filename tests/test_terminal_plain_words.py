"""`kvdeck chat`: one plain message in front of the stored files, and around them no word that a model cannot know.

The old message explained VRAM and RAM and which table tells them apart. It is gone, so what the model needs has to stand where it is used.
The real chat against a pretended server. No GPU.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from kvlink.front_message import FRONT_MESSAGE
from kvlink.os_core import KVOSRuntime
from kvlink.studio.adapters import HeliosAdapter
from test_os_brick_fronts import A, B, C, serve, ws  # noqa: F401

HOUSE = re.compile(r"\bT[0-4]\b|\bL3\b|\bW0\b|VRAM|RAM_WARM|\bKV\b|KV-OS|KV_NATIVE|\bDMA\b|AST-CoW|\bbricks?\b|\bslot 0\b|manifold|anchor|prefill|Law #", re.I)


@pytest.fixture
def start(ws: Path, serve: Any, tmp_path: Path, monkeypatch: Any) -> Any:  # noqa: F811
    monkeypatch.setenv("HOME", str(tmp_path))  # the search for AGENTS.md goes up to the home folder, and the tests may lie in a real one
    made = []

    def new(**more: Any) -> Any:
        engine, url = serve()
        rt: Any = KVOSRuntime(ws, HeliosAdapter(base_url=url), offline=True, enable_time_machine=False, **more)
        rt.engine = engine
        made.append(rt)
        return rt

    yield new
    for rt in made:
        rt.close()


def ask(rt: Any) -> str:
    """All that the model reads for a question besides the files."""
    list(rt.run_agent_loop("What is in them?"))
    return "\n".join(str(m["content"]) for m in rt.engine.chats[-1]["messages"])


def test_in_front_of_the_files(start: Any) -> None:
    rt = start()
    for name in (A, B):
        rt.handle_slash_command(f"/mount {name}")
    ask(rt)
    assert rt.engine.extracts and {e["chat_prefix_system"] for e in rt.engine.extracts} == {FRONT_MESSAGE}
    names = rt._t0_text
    assert names.startswith("# NAMES OF THE FILES IN THE PROJECT ") and f"- {C}\n" in names and "Names only. The live memory table near the end says" in names
    assert "### THE SAME NAMES AGAIN" in names, "a small project: the server needs a longer text here"
    assert not HOUSE.search(names), HOUSE.search(names)


def test_behind_the_files(start: Any) -> None:
    rt = start()
    for name in (A, B):
        rt.handle_slash_command(f"/mount {name}")
    said = ask(rt)
    assert said.startswith(f"### LIVE MEMORY TABLE: WHAT IS LOADED NOW\nIN FRONT OF YOU: {A}, {B}\n") and "PUT AWAY" not in said
    rt.yoink_brick(A)
    said = ask(rt)
    assert f"IN FRONT OF YOU: {B}\nPUT AWAY (not in front of you; read one and it is there at once): {A}\n" in said
    assert rt.agent_loop.dispatch_tool("read", {"path": A})["ok"] and A in rt._mounted, "and that is true"
    tools = said[said.index("### TOOLS"):]
    assert "Use them when you need a file that is not in front of you, and to change files or run commands." in tools
    assert all(f"- `{name}(" in tools for name in ("read", "write", "edit", "bash")) and "<kv_commit>{" in tools
    assert not HOUSE.search(said.split("### CONVERSATION SO FAR")[-1]), HOUSE.search(said)


def test_what_is_only_offered_on_request(start: Any) -> None:
    rt = start(expose_kv_tools=True)
    rt.has_oracle = lambda: True
    tools = {t["name"]: t["description"] for t in rt.agent_loop.list_tools()}
    assert {"consult_oracle", "mem.search", "ast.mount", "kv.yoink", "kv.reload", "kv.update_memory", "kv.commit_turn"} <= tools.keys()
    assert not [d for d in tools.values() if HOUSE.search(d)]


def test_a_server_without_stored_files_does_not_hear_that_a_file_is_in_front_of_it(start: Any) -> None:
    rt = start(tier="text_api")
    rt.handle_slash_command(f"/mount {A}")
    said = ask(rt)
    assert FRONT_MESSAGE in said and "IN FRONT OF YOU" not in said
    assert f"LOADED (read one to see its text, unless it stands further below): {A}\n" in said
    assert (Path(rt.workspace_root) / A).read_text() not in said, "else the line is wrong"

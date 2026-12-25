"""The other direction of `test_what_was_made_behind_it`: only what the person has hidden or cut out leaves the lines and answers that go
to a model. And a file that was hidden under a name that it got later is still that file."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from kvlink.os_core.told import lines_to_tell
from kvlink.os_core.tools import CutWaits, FileNotLoaded
from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import CallerView, StudioKernel
from test_cuts import no_graphics_card  # noqa: F401
from test_os_cuts import home  # noqa: F401
from test_stop_answer import Model
from test_what_was_made_behind_it import WORD, Text, ask, hide, joined, read, show, start, ws  # noqa: F401

SAID = "It was so."


def last(rt: Any) -> str:
    return str(rt.adapter.asked[-1])


@pytest.mark.parametrize("why", [
    RuntimeError("POST /v1/kv/extract gave 500: out of pages"),
    RuntimeError("no answer from http://127.0.0.1:9/v1/kv/extract"),
    RuntimeError("prompt of 9 tokens exceeds this server's context of 8 tokens"),
    OSError(13, "Permission denied", "/usr/share/.env"),
    "cut",
])
def test_why_a_file_is_not_loaded(ws: Path, start: Any, why: Any) -> None:  # noqa: F811
    rt = start(ws, Text())
    lines = [str(CutWaits(n, "a passage was cut out of it") if why == "cut" else FileNotLoaded(n, why, alone=True)) for n in ("zz_help.py", "zz_open.py")]
    assert lines_to_tell(rt, lines) == lines
    hide(ws, "zz_open.py")
    assert lines_to_tell(rt, lines) == lines[:1]


def test_what_happened_to_a_file_on_disk(ws: Path, start: Any) -> None:  # noqa: F811
    rt = start(ws, Text())
    read(rt, "zz_open.py", "zz_help.py", "zz_third.py")
    ask(rt)
    (ws / "zz_help.py").unlink()
    (ws / "zz_third.py").rename(ws / "zz_fourth.py")
    ask(rt)
    assert "[file_gone zz_help.py]" in last(rt) and "[file_renamed zz_third.py] Its name is zz_fourth.py now." in last(rt)


def test_the_name_of_a_usual_secret_in_a_note(ws: Path, start: Any) -> None:  # noqa: F811
    """`.env` is on KVDeck's own list. Its name is no secret, and the person has hidden nothing."""
    rt = start(ws, Text())
    assert rt.agent_loop.dispatch_tool("kv.update_memory", {"ops": [{"op": "add", "text": "the_note: the key belongs in .env, ../shared/a.md says so"}]})["ok"]
    rt.set_l3_concept_map("# Map\n- the_lesson: never commit .env\n- about zz_open.py")
    ask(rt)
    assert "the_note" in last(rt) and "the_lesson" in last(rt)
    hide(ws, "zz_open.py")
    ask(rt)
    assert "the_note" in last(rt) and "the_lesson" in last(rt) and "zz_open" not in last(rt)


@pytest.mark.parametrize("put_out", [False, True])
def test_a_hidden_file_that_the_person_gave_to_the_talk(ws: Path, start: Any, put_out: bool) -> None:  # noqa: F811
    """With /mount, on purpose. That holds after a restart too, until the person hides it anew."""
    hide(ws, "zz_open.py")
    rt = start(ws, Text())
    rt.adapter.says = SAID
    assert rt.handle_slash_command("/mount zz_open.py")["ok"]
    ask(rt)
    if put_out:
        rt.yoink_brick("zz_open.py", keep_in_ram=False)
    ask(rt)
    for n in (2, 3):
        rt.close()
        rt = start(ws, Text())
        rt.adapter.says = SAID
        ask(rt)
        assert last(rt).count(SAID) == n
    show(rt, ws)
    ask(rt)
    hide(ws, "zz_open.py")
    ask(rt)
    assert SAID not in last(rt)


@pytest.mark.parametrize("anew", [False, True])
@pytest.mark.parametrize("how", ["loaded", "put out before", "into a hidden folder", "twice"])
def test_first_renamed_then_hidden(ws: Path, start: Any, how: str, anew: bool) -> None:  # noqa: F811
    """Old answers, notes and lines know the first name only."""
    (ws / "vault").mkdir()
    rt = start(ws, Text())
    rt.adapter.says = f"It has {WORD}."
    read(rt, "zz_open.py")
    assert rt.agent_loop.dispatch_tool("edit", {"path": "zz_open.py", "old_text": f"{WORD}()", "new_text": f"{WORD}(secret_arg=5)"})["ok"]
    assert rt.agent_loop.dispatch_tool("kv.update_memory", {"ops": [{"op": "add", "text": "the_note"}]})["ok"]
    ask(rt)
    if how == "put out before":
        rt.yoink_brick("zz_open.py", keep_in_ram=False)
    ask(rt)
    assert WORD in last(rt) and "the_note" in last(rt)
    new = "vault/plan.py" if how == "into a hidden folder" else "delta.py"
    (ws / "zz_open.py").rename(ws / new)
    if how == "twice":
        ask(rt)
        (ws / new).rename(ws / "gamma.py")
        new = "gamma.py"
    if anew:
        ask(rt)
        rt.close()
        rt = start(ws, Text())
    hide(ws, new.partition("/")[0])
    rt.adapter.says = "All right."
    for _ in range(2):
        ask(rt)
        assert WORD not in last(rt) and "secret_arg" not in last(rt) and "the_note" not in last(rt)
    show(rt, ws)
    ask(rt)
    assert f"It has {WORD}." in last(rt)


@pytest.mark.parametrize("asked", [False, True])
@pytest.mark.parametrize("loaded", [False, True])
def test_a_bookmark_from_before_the_new_name(ws: Path, start: Any, asked: bool, loaded: bool) -> None:  # noqa: F811
    """It has the text of then, on the server. `loaded`: the person hides the file only after the switch."""
    rt = start(ws)
    read(rt, "zz_open.py", "zz_help.py")
    ask(rt)
    node = rt.bookmark_session("one").node_id
    rt.yoink_brick("zz_help.py")
    (ws / "zz_open.py").rename(ws / "delta.py")
    if asked:
        ask(rt)
    if loaded:
        assert "zz_open.py" in rt.switch_session(node)["mounted_bricks"]
        ask(rt)
        assert WORD in joined(rt)
    hide(ws, "delta.py")
    if not loaded:
        [line] = rt.switch_session(node)["not_loaded"]
        assert "zz_open.py is not loaded" in line
    ask(rt)
    assert WORD not in joined(rt) and "zz_help.py" in rt._mounted
    show(rt, ws)
    assert rt.switch_session(node)["ok"] and "zz_open.py" in rt._mounted


def test_notes_for_the_coding_agent_and_in_the_state(tmp_path: Path) -> None:
    """The coding agent got the notes of the board as the person sees them, and so did an agent that reads the state, with old answers."""
    root, server = tmp_path / "p", Model()
    root.mkdir()
    (root / "ash.py").write_text("def of_ash(): return 1\n")
    (root / "cedar.py").write_text("def of_cedar(): return 1\n")
    k = StudioKernel(root, adapter=OpenAIFallbackAdapter(base_url=server.url, api_key="k"), state_dir=tmp_path / "s",
                     guardrails=GuardrailsEngine(root, audit_path=tmp_path / "s/a.jsonl", floor_path=tmp_path / "none.json"))

    def hidden(*names: str) -> None:
        k.update_guardrails_policy({**k.guardrails.get_policy(), "locked_paths": list(names)}, headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")

    def for_an_agent() -> str:
        server.asked.clear()
        list(k.run_coding_agent_turn(message="Well?"))
        assert server.asked
        return json.dumps(server.asked) + json.dumps(k.get_state(view=CallerView(principal="agent", view_id="agent")))

    try:
        k.mount_file("cedar.py")
        server.scripts = [[("text", "Only of_cedar."), ("end",)]]
        list(k.stream_chat("Well?", enable_tools=False, context_mode="kv_os"))
        k.update_working_memory([{"op": "add", "text": "first_note of_cedar"}, {"op": "add", "text": "second_note of_cedar"}])
        k.update_working_memory([{"op": "add", "text": "third_note of the person"}], actor="human")
        k.update_working_memory([{"op": "remove", "id": k.working_memory.snapshot()["pinned_items"][1]["id"]}], actor="human")
        k.evict_brick(next(b["id"] for b in k.active_bricks if b.get("file") == "cedar.py"))
        assert "first_note" in for_an_agent()
        hidden("cedar.py")
        now = for_an_agent()
        assert "of_cedar" not in now and "third_note" in now and "Well?" in now
        assert "first_note" in json.dumps(k.get_state()) and "Only of_cedar." in json.dumps(k.get_state())  # the person has it all
        hidden()
        assert "first_note" in for_an_agent()
    finally:
        k.close()
        server.http.shutdown()
        server.http.server_close()

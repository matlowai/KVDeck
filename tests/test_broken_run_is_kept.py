"""An error of KVDeck itself ends an answer or a run of the coding agent: what was said and done stays in the conversation, with the error.

CPU only, the real kernel and agent loop, with a pretended server.
"""
from __future__ import annotations

import pytest

from test_agent_one_file import k, load  # noqa: F401  (k is a fixture)

WHY = "Studio bus changed while extracting the Helios plan"


def fails(*_a, **_k):
    raise RuntimeError(WHY)


def turns(k) -> list[dict]:
    return k.threads[k.active_thread_id]["turns"]


def test_a_run_that_wrote_files_is_kept(k, monkeypatch) -> None:
    k.adapter.steps = [("write_file", {"path": "new.py", "content": "x = 1\n"}), fails]
    with pytest.raises(RuntimeError, match="bus changed"):
        list(k.run_coding_agent_turn("write new.py", auto_approve_writes=True))
    (turn,) = turns(k)
    assert turn["user"] == "write new.py" and WHY in turn["assistant"] and "new.py" in turn["assistant"] and "go on" in turn["assistant"]
    assert turn["receipt"]["broke_off"] == WHY and len(turn["receipt"]["tool_events"]) == 1 and (k.workspace_root / "new.py").read_text() == "x = 1\n"
    assert not k._active_coding_runners
    k.adapter.sent, k.adapter.steps = [], []
    list(k.run_coding_agent_turn("go on", auto_approve_writes=True))
    assert "write new.py" in str(k.adapter.sent[0]) and len(turns(k)) == 2  # it knows what was asked and done


def test_a_run_that_fails_at_once_is_kept_too(k) -> None:
    k.adapter.steps = [fails]
    with pytest.raises(RuntimeError):
        list(k.run_coding_agent_turn("look"))
    assert WHY in turns(k)[0]["assistant"] and "changed no file" in turns(k)[0]["assistant"]


def test_an_answer_of_the_chat_is_kept_from_the_first_tool_on(k) -> None:
    load(k, a=1_000)
    k.adapter.steps = [("mem.search", {"query": "river"}), fails]
    with pytest.raises(RuntimeError):
        list(k.stream_chat("where?"))
    (turn,) = turns(k)
    assert WHY in turn["assistant"] and turn["receipt"]["tool_calls"][0]["name"] == "mem.search"
    k.adapter.steps = [fails]
    with pytest.raises(RuntimeError):
        list(k.stream_chat("before anything was said"))
    assert len(turns(k)) == 1  # nothing was said or done: as before


def test_an_incognito_answer_leaves_nothing(k) -> None:
    k.adapter.steps = [("list_workspace_files", {}), fails]
    with pytest.raises(RuntimeError):
        list(k.stream_chat("where?", ephemeral=True))
    assert not turns(k)

"""What a model notes in one conversation is not in front of it in another one, and is there again when that conversation is opened."""
from __future__ import annotations

from pathlib import Path

import pytest

from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel

NOTE = "SECRET-NOTE the ferry leaves at noon"


@pytest.fixture()
def k(tmp_path: Path) -> StudioKernel:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "tea.md").write_text("# Tea room\n\n" + "The kettle is by the window. " * 60, encoding="utf-8")
    st = tmp_path / "state"
    return StudioKernel(ws, adapter=OpenAIFallbackAdapter(base_url="http://127.0.0.1:9"), guardrails=GuardrailsEngine(ws, audit_path=st / "a.jsonl"), state_dir=st)


def notes_in(k: StudioKernel) -> list[str]:
    return [b["content"] for b in k.active_bricks if b.get("tier") == "W0"]


def sent(k: StudioKernel, question: str = "When does the ferry leave?") -> str:
    return str(k.compose_chat_context(question)["messages"])


@pytest.mark.parametrize("write", [
    lambda k: k.commit_turn(turn_index=1, turn_summary="looked", keep_facts=[NOTE]),
    lambda k: k.update_working_memory([{"op": "add", "section": "verified_facts", "text": NOTE}]),
])
def test_a_note_does_not_follow_into_a_new_conversation(k, write):
    k.mount_file("tea.md")
    first = k.active_thread_id
    write(k)
    assert NOTE in sent(k)
    second = k.create_thread()["id"]
    assert notes_in(k) == [] and NOTE not in sent(k)
    assert [b["file"] for b in k.active_bricks if b.get("file")] == ["tea.md"]  # the files stay loaded
    k.select_thread(first)
    assert len(notes_in(k)) == 1 and NOTE in sent(k)
    k.select_thread(second)
    assert notes_in(k) == [] and NOTE not in sent(k)


def test_a_conversation_that_is_not_opened_changes_nothing(k):
    k.commit_turn(turn_index=1, turn_summary="looked", keep_facts=[NOTE])
    k.create_thread(select=False)
    assert NOTE in sent(k)

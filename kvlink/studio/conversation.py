"""How a model reads a conversation: its questions and answers, whole. Studio's chat and `kvdeck chat` share this."""
from __future__ import annotations

from typing import Any, Mapping, Sequence


def in_words(turns: Sequence[Mapping[str, Any]]) -> str:
    """For one message, behind stored files."""
    return "\n\n".join(f"User: {t['user']}\n{_thought(t)}Assistant: {t['assistant']}" for t in turns)


def _thought(turn: Mapping[str, Any]) -> str:
    """What the model thought before this answer, if it goes along (`thoughts.with_thinking`)."""
    return f"[What you, the assistant, thought before this answer. It is not in the answer, and the person may not have read it:\n{turn['thought']}\nEnd of your thinking.]\n" if turn.get("thought") else ""


def as_messages(turns: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """For a server that takes messages."""
    said = ((role, str(t.get(role) or ""), t) for t in turns for role in ("user", "assistant"))
    return [{"role": role, "content": text, **({"reasoning_content": str(t["thought"])} if role == "assistant" and t.get("thought") else {})} for role, text, t in said if text]

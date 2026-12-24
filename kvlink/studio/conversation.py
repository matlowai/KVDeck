"""How a model reads a conversation: its questions and answers, whole. Studio's chat and `kvdeck chat` share this."""
from __future__ import annotations

from typing import Any, Mapping, Sequence


def in_words(turns: Sequence[Mapping[str, Any]]) -> str:
    """For one message, behind stored files."""
    return "\n\n".join(f"User: {t['user']}\nAssistant: {t['assistant']}" for t in turns)


def as_messages(turns: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """For a server that takes messages."""
    said = ((role, str(t.get(role) or "")) for t in turns for role in ("user", "assistant"))
    return [{"role": role, "content": text} for role, text in said if text]

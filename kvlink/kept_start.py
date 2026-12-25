"""Where a request stops being the same as the one before it.

A model server keeps its reading only at the end of a message. Behind stored files KVDeck sends its list of files, the
conversation and the question as one message, so nothing of it was found again for the next question. These places tell the
server where to keep its reading too. The text that is sent does not change.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

WORTH_KEEPING = 1000
"""So many tokens have to stand before the last place. The server reads up to each place by itself: with eight people at once
that made a first question 0.3 to 0.4 seconds later, and reading 500 tokens again takes 0.03 to 0.05."""


def last_line(text: str, end: Optional[int] = None) -> Optional[int]:
    """Where the last line that is not blank begins in `text[:end]`: whatever follows there, the words before it are read alike."""
    end = len(text) if end is None else end
    while (at := text.rfind("\n", 0, end) + 1) > 0:
        if at < end and not text[at].isspace():
            return at
        end = at - 1
    return None


def usable(text: str, places: Sequence[Optional[int]]) -> list[int]:
    """The places of `places` where a line begins that is not blank, each once, in their order in the text."""
    return sorted({p for p in places if p and p < len(text) and text[p - 1] == "\n" and not text[p].isspace()})


def one_message(messages: Sequence[Mapping[str, Any]]) -> Optional[str]:
    """The text behind stored files if it is a single message. With more, the server keeps the end of each by itself."""
    said = [m for m in messages if m.get("role") != "system"]
    text = said[0].get("content") if len(said) == 1 and said[0].get("role") == "user" else None
    return text if isinstance(text, str) else None

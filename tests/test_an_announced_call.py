"""An answer that only says "let me search" is no answer. Both texts were written by Qwen4 35B on December 25, 2026, and ended the answer there."""
from __future__ import annotations

import pytest

from kvlink import written_calls

from test_hidden_from_models import k  # noqa: F401  (a fixture)

REAL = [
    "I'll dig for the actual size limits \u2014 both for images added to the canvas and anything collab-specific. Let me search the codebase.",
    "I need to find the font-size control with four buttons \u2014 let me look at the property panel.",
]


@pytest.mark.parametrize("text", REAL)
def test_it_is_noticed(text: str) -> None:
    assert written_calls.only_said(text)


@pytest.mark.parametrize("text", [
    "4 MiB.", "It is 4 MiB. Let me know if you want to see the code.", "The person has to search first, and I will say why: the list is long.",
    "Let me look at it this way: the limit is 4 MiB for each picture.", "word " * 80 + "Let me search the codebase.",
])
def test_an_answer_is_left_alone(text: str) -> None:
    assert not written_calls.only_said(text)


def test_the_model_is_asked_once_to_do_it(k) -> None:
    k.adapter.answers = [REAL[0], "It is 4 MiB."]
    events = list(k.stream_chat("How big?"))
    assert next(p for e, p in events if e == "tool_parse_error")["will_retry"]
    assert "It is 4 MiB." in "".join(p["delta"] for e, p in events if e == "content")
    k.adapter.answers = [REAL[0], REAL[1], "never asked for"]
    said = "".join(p["delta"] for e, p in k.stream_chat("How big?") if e == "content")
    assert REAL[1] in said and "never" not in said and "malformed" not in said


def test_a_call_whose_mark_has_another_word_in_it_runs() -> None:
    w = written_calls.WrittenCalls({"mem.search"}.__contains__)
    text = '<tool_call code="mem.search">\n{"name": "mem.search", "arguments": {"query": "a"}}\n\n\n<tool_call code="mem.search">\n{"name": "mem.search", "arguments": {"query": "b"}}\n'
    shown = "".join(w.feed(c) for c in text) + w.flush()
    assert [c["arguments"]["query"] for c in w.calls] == ["a", "b"] and not w.errors and not shown.strip()

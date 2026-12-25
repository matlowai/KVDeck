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


OWN_FORMS = [
    "I'll ground this in the collab idle reporting code.\n\n<read_workspace_file>\n<path>excalidraw-app/collab/Collab.tsx</path>\n</read_workspace_file>",
    '<multitool_use parallel_calls>\n<multitool_call><tool_name>mem.search</tool_name><parameter name="query">size</parameter></multitool_call>\n</multitool_use>',
    '<tool_use>\n{"name":"read_workspace_file","arguments":{"path":"packages/element/src/resizeElements.ts","start_line":180,"end_line":320}}\n</tool_use>',
    'I\'ll look up where the colour-picker top picks are actually defined — that\'s not in the mounted set.\n\n<tool_call mem.search>{"query":"COLOR_PALETTE top picks customizable elementBackground elementStroke colors.ts","scope":"workspace","top_k":25,"hops":1}\n\n<tool_call catalog.query>{"plan":{"bricks":{"where":{"name_contains":"color"},"limit":30}}}',
]


@pytest.mark.parametrize("text", OWN_FORMS)
def test_a_call_in_a_form_of_its_own_is_asked_for_again(k, text: str) -> None:
    k.adapter.answers = [text, "It is 4 MiB."]
    events = list(k.stream_chat("How big?"))
    assert next(p for e, p in events if e == "tool_parse_error") == {"round": 1, "errors": [written_calls.OWN_FORM], "will_retry": True}
    assert "It is 4 MiB." in "".join(p["delta"] for e, p in events if e == "content")


@pytest.mark.parametrize("text", [
    "```xml\n<read_workspace_file>\n<path>a</path>\n</read_workspace_file>\n```", "It uses `<mem.search>`.", "<read_workspace_file> is how one would write it.", "<div>\n<b>4 MiB</b>\n</div>",
    'A call looks like this:\n```\n<tool_use>\n{"name":"mem.search","arguments":{}}\n</tool_use>\n```', '<tool_use>\n{"name":"no_such_tool","arguments":{}}\n</tool_use>',
    'The server wants\n\n<config>\n{"name":"mem.search"}\n</config>', '<tool_use> {"name":"mem.search"} is what the other program writes.',
])
def test_other_marks_are_an_answer(text: str) -> None:
    assert not written_calls.ends_in_a_call(text, {"mem.search", "read_workspace_file"}.__contains__)

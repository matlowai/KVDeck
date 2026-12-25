"""An answer that only says "let me search" is no answer. Both texts were written by Qwen4 35B on December 25, 2026, and ended the answer there."""
from __future__ import annotations

import json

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
    '[{"name": "mem.search", "arguments": {"query": "fileTooBig", "top_k": 6}}, {"name": "mem.search", "arguments": {"query": "sizeExceeded", "top_k": 6}}]',
    '<tool name="read_workspace_file"><path>a.ts</path></tool>',
    "\n".join('[mem.search {"query": "a", "hops": 1}]' for _ in range(6)),
]
MADE_UP = [  # the second is what the model wrote, shortened: 15 of the 18 constants in it do not stand in the file
    'I\'ll confirm where the snap happens.\n\n[read_workspace_file {"path": "a.ts"}]\n\n[{"type": "tool_reference", "note": "tool call emitted"}]',
    'Let me confirm two more things.\n\n[read_workspace_file {"path": "a.ts"}]\n\n[{"type": "text", "text": "### FILE: a.ts\\nexport const LOADING_MESSAGE_TIMEOUT = 20000;"}]',
    'Let me look.\n\n[mem.search {"query": "a", "top_k": 10}]\n\n[read_workspace_file {"path": "a.ts"}]\n\nResults:\n\n1. a.ts, lines 1 to 9: LOADING_MESSAGE_TIMEOUT = 20000\n\nSo the limit is 20 seconds for every image.',
    '<read_workspace_file><path>a.ts</path></read_workspace_file>\n<tool_response>LOADING_MESSAGE_TIMEOUT = 20000</tool_response>',
]
TOOLS = {"mem.search", "read_workspace_file"}.__contains__


def read(text: str, own_forms: str = "ask", step: int = 1) -> tuple[str, list[str]]:
    w = written_calls.WrittenCalls(TOOLS, None, own_forms)
    shown = "".join(w.feed(text[i : i + step]) for i in range(0, len(text), step)) + w.flush()
    return shown, w.errors


def said(events: list) -> str:
    return "".join(p["delta"] for e, p in events if e == "content")


@pytest.mark.parametrize("text", OWN_FORMS)
def test_a_call_in_a_form_of_its_own_is_asked_for_again_and_not_shown(k, text: str) -> None:
    k.adapter.answers = [text, "It is 4 MiB."]
    events = list(k.stream_chat("How big?"))
    assert next(p for e, p in events if e == "tool_parse_error") == {"round": 1, "errors": [written_calls.OWN_FORM], "will_retry": True}
    words = text.partition("\n\n")[0] if text[0] == "I" else ""
    assert said(events).split() == [*words.split(), *"It is 4 MiB.".split()]  # what was meant for the person stays


@pytest.mark.parametrize("text", MADE_UP)
def test_a_result_that_the_model_wrote_itself_is_not_shown_and_not_kept(k, text: str) -> None:
    k.adapter.answers = [text, "It is 4 MiB."]
    events = list(k.stream_chat("How big?"))
    assert next(p for e, p in events if e == "tool_parse_error")["errors"] == [written_calls.MADE_UP]
    assert said(events).endswith("It is 4 MiB.") and "LOADING" not in said(events) and "tool_reference" not in said(events)
    told = json.dumps(k.adapter.asked[-1])
    assert "nothing was run and nothing was read" in told and "LOADING" not in told and "tool_reference" not in told
    turn = k.threads[k.active_thread_id]["turns"][-1]
    assert "LOADING" not in json.dumps(turn, default=str) and "tool_reference" not in json.dumps(turn, default=str)
    assert not (events[-1][1].get("tool_calls") or [])


def test_it_is_asked_for_once_and_then_the_text_stands(k) -> None:
    k.adapter.answers = [OWN_FORMS[0], OWN_FORMS[2], "never asked for"]
    events = list(k.stream_chat("How big?"))
    assert "resizeElements.ts" in said(events) and "never" not in said(events) and "malformed" not in said(events)


def test_a_made_up_result_does_not_stand_the_second_time_either(k) -> None:
    k.adapter.answers = [OWN_FORMS[0], MADE_UP[1], "never asked for"]
    events = list(k.stream_chat("How big?"))
    assert "LOADING" not in said(events) and "never" not in said(events) and written_calls.NOT_SHOWN in said(events)


@pytest.mark.parametrize("text", [
    "```xml\n<read_workspace_file>\n<path>a</path>\n</read_workspace_file>\n```", "It uses `<mem.search>`.", "<read_workspace_file> is how one would write it.", "<div>\n<b>4 MiB</b>\n</div>",
    'A call looks like this:\n```\n<tool_use>\n{"name":"mem.search","arguments":{}}\n</tool_use>\n```', '<tool_use>\n{"name":"no_such_tool","arguments":{}}\n</tool_use>',
    'The server wants\n\n<config>\n{"name":"mem.search"}\n</config>', '<tool_use> {"name":"mem.search"} is what the other program writes.',
])
def test_other_marks_are_an_answer(text: str) -> None:
    for step in (1, 7, len(text)):
        assert read(text, step=step) == (text, [])


@pytest.mark.parametrize("text", [
    'Put this into the file:\n\n{"tools": ["read_workspace_file", "mem.search"], "timeout": 30}', "The two are:\n\n[read_workspace_file, mem.search]", "See\n\n[mem.search](docs/tools.md)",
    "<div>\n<code>mem.search</code>\n</div>", "{mem.search: true}", '{\n "name": "mem.search",\n "version": "1.0"\n}', "<mem.search> is a tool.\n\nResults:\n\nnone\n", "| a | b |\n|---|---|\n| [x](y) | <br> |\n\n[1] one\n[2] two", "{\n}\n\n  <", "[", "  ", "",
])
def test_text_with_brackets_passes_unchanged(text: str) -> None:
    for step in (1, 7, len(text) or 1):
        assert read(text, step=step) == (text, []) == (read(text, "once_more", step)[0], [])


def test_only_what_begins_as_a_call_waits() -> None:
    w = written_calls.WrittenCalls(TOOLS, None, "ask")
    assert w.feed("It is 4 MiB.\n\nThe rest") == "It is 4 MiB.\n\nThe rest"
    assert w.feed("\n\n[mem.search {}]") == "\n\n"
    assert "one two three four five" in w.feed(" one two three four five" + " and so on" * 30)  # a sentence after all



# `kvdeck chat`: with stored files a server leaves its own list of tools out, and the model writes its calls as on the page.


@pytest.fixture
def terminal(tmp_path):
    from kvlink.os_core import KVOSRuntime
    from test_pi_killer_unification import _MockKVNativeAdapter

    (tmp_path / "a.ts").write_text("export const LIMIT = 4;\n", encoding="utf-8")
    made = []

    def start(*replies: str):
        ends = {"type": "done", "completion_tokens": 5, "finish_reason": "stop", "cutoff": False}
        rt = KVOSRuntime(tmp_path, _MockKVNativeAdapter(canned_events=[[*({"type": "content", "delta": c} for c in r), dict(ends)] for r in replies]))
        made.append(rt)
        return rt

    yield start
    for rt in made:
        rt.close()


OWN = 'I look it up.\n\n[read {"path": "a.ts"}]'
WITH_A_RESULT = 'Let me look.\n\n[read {"path": "a.ts"}]\n\nResults:\n\n1. a.ts: LOADING_MESSAGE_TIMEOUT = 20000\n\nSo it is 20 seconds.'


def heard(res: dict) -> str:
    return "".join(e.get("delta") or "" for e in res["events"] if e["type"] == "content")


@pytest.mark.parametrize("text", [OWN, WITH_A_RESULT])
def test_the_terminal_asks_once_too_and_shows_no_markup(terminal, text: str) -> None:
    res = terminal(text, "It is 4.").agent_loop.run_to_completion("How big is LIMIT?")
    assert [e["type"] for e in res["events"]].count("parse_error_r4") == 1 and res["rounds"] == 2
    assert heard(res).endswith("It is 4.") and "[read" not in heard(res) and "LOADING" not in heard(res)
    assert "LOADING" not in json.dumps(res, default=str)


def test_the_second_time_the_text_stands_in_the_terminal_but_no_made_up_result(terminal) -> None:
    res = terminal(OWN, OWN, "never asked for").agent_loop.run_to_completion("How big is LIMIT?")
    assert res["rounds"] == 2 and heard(res).count("[read") == 1 and "never" not in heard(res)
    res = terminal(OWN, WITH_A_RESULT, "never asked for").agent_loop.run_to_completion("How big is LIMIT?")
    assert res["rounds"] == 2 and heard(res).endswith(written_calls.NOT_SHOWN) and "LOADING" not in json.dumps(res, default=str)


def test_an_ordinary_answer_of_the_terminal_is_as_before(terminal) -> None:
    text = "It is 4.\n\n- [a](a.ts)\n- `read` was not needed\n\n[1] a.ts"
    res = terminal(text).agent_loop.run_to_completion("How big is LIMIT?")
    assert heard(res) == text and res["rounds"] == 1

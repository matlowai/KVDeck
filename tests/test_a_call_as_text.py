"""A reply that holds its tool call as text has done nothing. If the run has done nothing yet, KVDeck drops it and sends the same request once more:
told of its mistake, the model wrote text again. The replies are real ones of Qwen4, shortened. No model, no network."""
from __future__ import annotations

import json
import re
from typing import Any

import pytest

from kvlink import written_calls
from kvlink.studio.agent_policy import CodingAgentRunner

from test_quoted_calls_from_the_server import program  # noqa: F401  (a fixture)
from test_calls_that_the_server_vouches_for import MEANT, _asks, pieces, signed, sse
from test_quoted_calls_from_the_server import answers, call, say, stream

TOOLS = ["run_command", "read_file", "edit_file", "write_file", "grep_code", "list_files", "mem_search", "undo_last_answer", "terminal"]
ONLY = (  # the whole reply, December 29, 2026: nobody asked, and the person got it as the answer
    '<invoke name="edit_file">\n<parameter name="path">utils_extra.go</parameter>\n<parameter name="old_text">return 0</parameter>\n<parameter name="new_text">return 7</parameter>\n</invoke>\n\n'
    'Magnetic\n<invoke name="read_file">\n<parameter name="path">utils_extra.go</parameter>\n</invoke>')
AS_CODE = '<ctrl93>grep_code(pattern="_LABEL", max_matches=40)'  # December 30, 2026: the whole answer to a question about three values
BAD = [
    ONLY, *MEANT, AS_CODE, 'grep_code(pattern="a(b", path=\'x "y"\')\nread_file("notes.md")\n',
    'I\'ll start by looking at the tests.\n\n${"name": "run_command", "parameters": {"command": "ls", "timeout": 60}}\n\nActually, let me look first.',
    'I\'ll start by running the failing tests.\n\n\u27e6tool_call\u27e6run_command{"command":"pwd; ls","timeout":60}\u27e7tool_call',
    "I'll start by running the failing tests.\n\n</tool_call>",
    "I'll start by running the failing tests.\n\nrun_command\n\nCommand: `python -m pytest -q`\n\nThe result:\n\n3 failed",
    "I'll start by running the failing tests.\n\n\u25b6 run_command\n\n**command:**\n```\npython -m pytest -q\n```",
    "I'll start by running the failing tests.\n\n<br>\n\n**Tool Call: `run_command`**\n```json\n{\n  \"command\": \"pytest -q\"\n}\n```\n\n**Tool Result: `run_command`**\n```\n3 failed\n```",
    "I'll run them now, then look at the code of the tests.\n\n${\"command\":\"pytest -q\", \"timeout\": 300}\n\nSo they fail.",
    "I'll add a test and run them all.\n\n[tool_use: edit_file] {\"path\": \"a.py\", \"old_text\": \"x\"}",
]
GOOD = [
    "The two parsers share `_split`. `run_command` is not needed for that.", "Done. I ran `grep_code` over the project:\n\n- a.py\n- b.py", "To call it, write:\n\n```xml\n<invoke name=\"run_command\">\n</invoke>\n```",
    "I want to be sure what you mean, before I change it:\n\n1. `x` is `None`\n2. `x` is empty", "I'll answer from the file in front of me.\n\n## Where it is used\n\nNowhere.",
    "`<tool_call>` marks a call in the log.", "- read_file: reads a file\n- run_command: runs a command", "The function has a parameter = 3, and List<function> is a type.", "if (a <b) { terminal = 1 }",
    "read_file(path)", 'open_it("a.md")', 'read_file(path="a.md") gives the whole text.', 'It is this line:\n\ngrep_code(pattern="x")', "<div>read_file</div>", "read_file(path=", "run_command() is called first.", "grep_code",
    "I'll keep it short.\n\n## Terminal\n\nRun `npm start`.", "I'll list them:\n\n- `run_command`\n- `read_file`", "Sure, I'll put it here:\n\n{\"name\": \"demo\", \"version\": 1}\n\nSave it as package.json.",
]


@pytest.mark.parametrize("text", BAD)
def test_it_is_noticed(text: str) -> None:
    assert written_calls.wrote_a_call(text, TOOLS, "Make the tests pass.")
    for asked in ("How does run_command work?", "Show me what a tool call of yours looks like.", "Why do you write <invoke in your text?"):
        assert not written_calls.wrote_a_call(text, TOOLS, asked)


@pytest.mark.parametrize("text", GOOD)
def test_an_answer_is_none(text: str) -> None:
    assert not written_calls.wrote_a_call(text, TOOLS, "What does it do?") and not written_calls.only_calls(text, set(TOOLS).__contains__)
    held = written_calls.HeldBack(TOOLS)
    assert "".join(held.feed(c) for c in text) + held.rest() == text


@pytest.mark.parametrize("size", [1, 3, 1000])
@pytest.mark.parametrize("text", [ONLY, AS_CODE, AS_CODE[8:], MEANT[0], BAD[-1], BAD[-2]])
def test_it_is_not_shown_before_it_is_clear(text: str, size: int) -> None:
    held = written_calls.HeldBack(TOOLS)
    shown = "".join(held.feed(text[i : i + size]) for i in range(0, len(text), size))
    assert "<inv" not in shown and "run_command" not in shown and "grep" not in shown and text.startswith(shown) and shown + held.rest() == text
    assert shown.strip("\n \u25b6") == ("" if text in (ONLY, AS_CODE, AS_CODE[8:]) else text.split("\n\n")[0])


def test_code_and_ordinary_words_come_at_once() -> None:
    held = written_calls.HeldBack(TOOLS)
    assert held.feed("I'll look:\n```\n<invoke name=") == "I'll look:\n```\n<invoke name=" and held.feed('"a">\n```\nread') == '"a">\n```\n' and held.feed("ing it") == "reading it"
    held = written_calls.HeldBack(TOOLS)
    assert held.feed("The manual says:\n") and held.feed("<invoke name=") == "<invoke name=", "it explains something, so what comes in it is a quotation"


@pytest.fixture()
def this(program: Any, monkeypatch: Any) -> Any:  # noqa: F811
    monkeypatch.setattr(CodingAgentRunner, "_costs_nothing", lambda self: True)  # the pretended server has no address in this house
    return program("agent, flare")


def said(events: list[Any]) -> str:
    return "".join(p["delta"] for n, p in events if n == "token")


@pytest.mark.parametrize("text", [ONLY, AS_CODE, MEANT[0]])
def test_the_same_request_goes_out_again_and_the_text_is_not_shown(this: Any, text: str) -> None:
    asked, ran, _, kept, events = _asks(this, signed(pieces(text)), signed(stream(["", call("touch real_one")])), signed(pieces("Done.")))
    assert (asked, ran, kept) == (3, ["run_command"], "Done.") and "<invoke" not in said(events)
    first, second = (re.sub(r'"kvdeck-\w+"', "", json.dumps(sent)) for sent in this.sent[:2])  # each request has a name of its own
    assert first == second and "seed" not in this.sent[1], "nothing is told to the model of its slip, and no seed is sent"
    assert events[-1][1]["asked_anew"] == text and [p["errors"] for n, p in events if n == "tool_parse_error"] == [[written_calls.ANEW]]


def test_only_once_and_then_it_is_asked_as_before(this: Any) -> None:
    asked, ran, _, kept, events = _asks(this, *[signed(pieces(ONLY))] * 3, say("never asked for"))
    assert (asked, ran) == (3, []) and "Nothing was run for your last reply" in str(this.sent[2]["messages"]) and "Nothing was run" not in str(this.sent[1]["messages"])
    assert "<invoke" in said(events) and "<invoke" in kept and not (this.ws / "utils_extra.go").exists()


def test_a_form_that_is_asked_about_only_after_the_second_time(this: Any) -> None:
    text = 'I will reproduce it first.\n\n{"name": "run_command", "input": {"command": "pytest -q"}}'
    asked, ran, _, kept, _ = _asks(this, *[signed(pieces(text))] * 2, signed(stream(["", call("touch real_one")])), signed(pieces("Done.")))
    assert (asked, ran) == (4, ["run_command"]) and "Nothing was run for your last reply" in str(this.sent[2]["messages"]) and kept.endswith("Done.")


@pytest.mark.parametrize("ONLY", [ONLY, AS_CODE])
def test_later_in_a_run_only_a_reply_that_is_nothing_else(this: Any, ONLY: str) -> None:
    asked, ran, _, kept, _ = _asks(this, signed(stream(["", call("touch real_one")])), signed(pieces(ONLY)), signed(pieces("Done.")))
    assert (asked, kept) == (3, "Done.") and this.sent[1]["messages"] == this.sent[2]["messages"]


NOTHING = [{"reasoning_content": "Then 1001 of them, and nothing is converted.\n"}]


def test_nothing_but_thoughts_is_no_answer(this: Any) -> None:
    asked, ran, _, kept, events = _asks(this, signed(stream(["", call("touch real_one")])), signed(sse(*NOTHING)), signed(stream(["", call("touch another")])), signed(sse(*NOTHING)), signed(pieces("Done.")))
    assert (asked, ran, kept) == (5, ["run_command"] * 2, "Done.") and "There is no answer yet" in str(this.sent[2]["messages"][-1]) and events[-1][1]["ok"]
    assert [p["errors"] for n, p in events if n == "tool_parse_error"] == [[written_calls.EMPTY]] * 2


def test_nothing_three_times_in_a_row_ends_the_run(this: Any) -> None:
    asked, ran, _, kept, events = _asks(this, *[signed(sse(*NOTHING))] * 3, say("never asked for"))
    assert (asked, ran, kept) == (3, [], "") and events[-1][0] == "done" and not events[-1][1]["ok"]


def test_a_server_that_says_nothing_at_all_is_not_asked_again(this: Any) -> None:
    asked, _, _, kept, events = _asks(this, signed(sse({"content": ""})), say("never asked for"))
    assert (asked, kept) == (1, "") and not [p for n, p in events if n == "tool_parse_error"]


def test_later_in_a_run_a_quotation_is_an_answer(this: Any) -> None:
    asked, _, _, kept, _ = _asks(this, signed(stream(["", call("touch real_one")])), signed(pieces("The log says:\n\n" + ONLY + "\n\nThat was all that it had written.")), say("never asked for"))
    assert asked == 2 and kept.endswith("That was all that it had written.")


def test_a_question_about_the_tools_is_answered_once(this: Any) -> None:
    text = "It is called like this:\n\n" + ONLY + "\n\nThen the file is changed."
    sent = answers(this.adapter, [this.told(signed(pieces(text))), say("never asked for")], this.patch)
    events = list(CodingAgentRunner(this.runs, mode="kv_os", model_id="m").run("How do you use edit_file?"))
    assert len(sent) == 1 and events[-1][1]["final_text"] == text and said(events) == text


def test_stop_in_between_sends_nothing_more(this: Any) -> None:
    sent = answers(this.adapter, [this.told(signed(pieces(ONLY))), say("never asked for")], this.patch)
    runner = CodingAgentRunner(this.runs, mode="kv_os", model_id="m")
    events = []
    for n, p in runner.run("Make the tests pass."):
        events.append((n, p))
        if n == "tool_parse_error":
            runner.abort()
    assert len(sent) == 1 and events[-1][0] == "done" and events[-1][1]["aborted"] and not events[-1][1]["ok"]


@pytest.mark.parametrize("address, free", [
    ("http://127.0.0.1:8080", True), ("http://192.168.1.5:8000/v1", True), ("http://100.70.1.2:8000", True), ("http://box:8000", True), ("https://api.openai.com/v1", False), ("https://openrouter.ai/api/v1", False),
])
def test_a_paid_service_gets_a_word_and_no_second_request(program: Any, address: str, free: bool) -> None:  # noqa: F811
    this = program("agent, flare")
    this.adapter.base_url = address
    assert CodingAgentRunner(this.runs, mode="kv_os", model_id="m")._costs_nothing() is free


SEARCH = ('<invoke name="grep_code">\n<parameter name="pattern">RELEASE_LABEL|PALETTE_LABEL</parameter>\n<parameter name="max_matches">20</parameter>\n</invoke>\n'
          "</function>\n</tool_call>")  # December 30, 2026: the whole answer, and nobody asked for the call again because the request ended with "Change nothing."
A_COMMAND = '<invoke name="run_command">\n<parameter name="command">make install</parameter>\n</invoke>'
AN_EDIT = '<invoke name="edit_file">\n<parameter name="path">a.py</parameter>\n<parameter name="old_text">a</parameter>\n<parameter name="new_text">b</parameter>\n</invoke>'


@pytest.mark.parametrize("asked", ["Give the value of each and the file. Change nothing.", "Which file sets the port? Don't edit anything.", "Look for the port without changing or running anything"])
def test_change_nothing_does_not_speak_of_a_search(asked: str) -> None:
    known = {"grep_code", "read_file", "run_command", "edit_file"}.__contains__
    assert written_calls.no_answer_yet(SEARCH, known, asked) and written_calls.no_answer_yet(AS_CODE, known, asked)
    for call in (A_COMMAND, AN_EDIT, f"{SEARCH}\n{A_COMMAND}"):
        assert not written_calls.no_answer_yet(call, known, asked) and written_calls.no_answer_yet(call, known, "Repair the port")


@pytest.mark.parametrize("asked", ["Only tell me what you would do. Change nothing.", "What would you look at first? Do not run anything.", "What are your next steps? Change nothing."])
def test_who_only_wants_to_be_told_is_not_asked_again(asked: str) -> None:
    assert not written_calls.no_answer_yet(SEARCH, {"grep_code"}.__contains__, asked)

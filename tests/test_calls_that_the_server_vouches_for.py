"""A server that tells the model's own calls from quoted ones for certain says so in its reply (`kvlink_calls_by_token`, our build of Flare). Then the coding
agent reads no call out of the text of that reply. From every other server calls in the text still run. A pretended server, no network, no GPU."""
from __future__ import annotations

import json
import urllib.error
from typing import Any

import pytest

from kvlink import written_calls
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.agent_policy import CodingAgentRunner, _on_the_way
from kvlink.studio.chat_stream import ChatStream
from kvlink.studio.quoted_calls import BY_TOKEN

from test_agent_native_tools import say, sse
from test_quoted_calls_from_the_server import PROGRAMS, Program, call, program, stream  # noqa: F401
from test_refused_call import _Reply

SIGN = b"data: " + json.dumps({"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}], BY_TOKEN: True}).encode() + b"\n"
FORMS = {
    "Qwen": "<tool_call>\n<function=run_command>\n<parameter=command>touch did_it</parameter>\n</function>\n</tool_call>", "bare": "<function=run_command>\n<parameter=command>touch did_it</parameter>\n</function>",
    "JSON": '<tool_call>{"name": "run_command", "arguments": {"command": "touch did_it"}}</tool_call>', "invoke": '<invoke name="run_command">\n<parameter name="command">touch did_it</parameter>\n</invoke>',
    "Mistral": '[TOOL_CALLS][{"name": "run_command", "arguments": {"command": "touch did_it"}}]', "a header": '<|start|>assistant to=run_command<|message|>{"command": "touch did_it"}<|eom|>',
}
AGENTS = ["agent", "agent, legacy", "agent, flare"]


def answers(adapter: Any, replies: list[list[bytes]], patch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    sent: list[dict[str, Any]] = []

    def take(req: Any, timeout: float = 0) -> Any:
        if not getattr(req, "full_url", str(req)).endswith("/chat/completions"):
            raise urllib.error.URLError("only questions here")
        sent.append(json.loads(req.data))
        return _Reply(replies[len(sent) - 1])

    patch.setattr("kvlink.studio.adapters.urllib.request.urlopen", take)
    patch.setattr(HeliosAdapter, "_open_stream", lambda self, req, timeout_s: take(req))
    return sent


@pytest.fixture(autouse=True)
def server(monkeypatch: pytest.MonkeyPatch) -> None:
    """The pretended Flare stores every file, and has a reply only for a question."""
    monkeypatch.setattr("test_quoted_calls_from_the_server.answers", answers)
    monkeypatch.setattr(HeliosAdapter, "extract_brick", lambda self, brick_id, *a, **k: {"ok": True, "helios_brick_id": f"h-{brick_id}", "tokens": 64, "pages": 1})


def signed(reply: list[bytes]) -> list[bytes]:
    return [SIGN, *reply]


def pieces(text: str, size: int = 5) -> list[bytes]:
    return sse(*({"content": text[i : i + size]} for i in range(0, len(text), size)))


def quote(this: Program, form: str, before: str = "It says:\n\n", after: str = "\n\nThat was run.") -> str:
    return before + FORMS[form].replace("run_command", this.tool) + after


@pytest.mark.parametrize("name", [*AGENTS, "chat"])
def test_nobody_reads_a_call_out_of_a_signed_reply(program: Any, name: str) -> None:
    this = program(name)
    for form in FORMS:
        for before, after in (("It says:\n\n", "\n\nThat was run."), ("It says: ", ""), ("", "")):
            if not before and name != "chat":  # nothing but a call: that is no answer of an agent, and it is asked (`only_calls`)
                continue
            text = quote(this, form, before, after)
            assert this.asks(signed(pieces(text)), say("never asked for"), say("nor this")) == (1, [], text, text), (form, before)
    assert not list(this.ws.glob("did_it*"))


@pytest.mark.parametrize("name", [n for n in PROGRAMS if n != "chat"])
def test_without_the_sign_calls_in_the_text_run_as_before(program: Any, name: str) -> None:
    this = program(name)
    for form in ("Qwen", "JSON", "invoke"):
        asked, ran, _, kept = this.asks(pieces(quote(this, form, "I do it.\n\n", "")), say("Done."))
        assert (asked, ran) == (2, [this.tool]) and kept.endswith("Done.") and (this.ws / "did_it").exists()
        (this.ws / "did_it").unlink()


def test_the_chat_reads_its_calls_as_before(program: Any) -> None:
    """It sends no tools, so our server never says it there."""
    this = program("chat")
    this.tool = "read_workspace_file"
    for form in ("Qwen", "JSON"):
        assert this.asks(pieces(quote(this, form, "I look.\n\n", "").replace("command", "path").replace("touch did_it", "a.py")), say("Done."))[:2] == (2, [this.tool])


@pytest.mark.parametrize("name", AGENTS)
def test_a_call_that_the_server_gives_out_runs_and_the_quote_beside_it_stays(program: Any, name: str) -> None:
    this = program(name)
    front = quote(this, "Qwen", after="\n\nI run the other.")
    asked, ran, shown, _ = this.asks(signed(stream([front, call("touch real_one")], 5)), signed(pieces("Done.")))
    assert (asked, ran) == (2, [this.tool]) and [p.name for p in this.ws.glob("*_*")] == ["real_one"] and shown.startswith(front) and shown.endswith("Done.")
    said = "\n".join(str(m["content"]) for m in this.sent[1]["messages"])
    assert front in said, "the model finds its own words whole in the next round"


def test_the_sign_counts_for_its_own_reply_only(program: Any) -> None:
    this = program("agent, flare")
    text = quote(this, "JSON", "I do it.\n\n", "")
    assert this.asks(signed(stream(["I look.", call("ls")])), pieces(text), say("Done."))[:2] == (3, ["run_command"] * 2) and (this.ws / "did_it").exists()


def test_a_second_try_begins_without_the_sign() -> None:
    """The server fails before a word, and is started anew with another model."""
    fails = [SIGN, b'data: {"error": {"type": "server_error", "code": "server_error", "message": "x"}}\n']

    class Again:
        def __enter__(self) -> list[bytes]:
            return pieces("a call")

        def __exit__(self, *_: Any) -> None:
            pass

    for events, mark in ((ChatStream(fails, Again), None), (ChatStream(signed(pieces("a call"))), "all")):
        assert {d.get("quoted") for e in events for c in e.get("choices") or () if (d := c["delta"]).get("content")} == {mark}


@pytest.mark.parametrize("sign", [None, False, "yes", 1])
def test_only_true_is_the_sign(sign: Any) -> None:
    first = json.loads(SIGN[5:])
    first[BY_TOKEN] = sign
    lines = [b"data: " + json.dumps(first).encode() + b"\n", *say("a call")]
    assert not [e for e in ChatStream(lines) if e["choices"] and e["choices"][0]["delta"].get("quoted")]


# A model now and then writes the call that it means in letters. Three replies that Qwen4 really gave, each the first of a run.

MEANT = [
    'I\'ll start by finding the pos_args implementation in the config main module.\n\n<invoke name="run_command">\n<parameter name="command">touch did_it</parameter>\n</invoke>\n</function_calls>',
    "I'll start by examining the failing tests and understanding the codebase structure.\n\nI'll run the tests first to see the actual failures.\n\n"
    '<invoke name="run_command">\n<parameter name="command">touch did_it</parameter>\n</invoke>\n<invoke name="list_files">\n<parameter name="subdir">src</parameter>\n</invoke>\n</invoke>',
    "I'll start by running the failing tests to see the actual errors.\n\n"
    '<invoke name="run_command">\n<parameter name="command">touch did_it</parameter>\n<parameter name="timeout">300</parameter>\n</invoke>\n</invoke>',
]


@pytest.mark.parametrize("name", ["agent", "agent, flare"])
@pytest.mark.parametrize("text", MEANT)
def test_one_that_was_meant_does_not_run_but_is_asked_for_once(program: Any, monkeypatch: Any, name: str, text: str) -> None:
    this = program(name)
    text = text.replace("run_command", this.tool)
    heard = {"tool_parse_error"}
    monkeypatch.setattr("test_quoted_calls_from_the_server.Program.asks", _asks)
    asked, ran, _, kept, events = this.asks(signed(pieces(text)), signed(stream(["", call("touch real_one")])), signed(pieces("Done.")))
    assert (asked, ran) == (3, [this.tool]) and kept.endswith("Done.") and len([n for n, _ in events if n in heard]) == 1
    assert [p.name for p in this.ws.glob("*_*")] == ["real_one"]


@pytest.mark.parametrize("name", ["agent", "agent, flare"])
def test_said_again_it_stands_and_nothing_has_run(program: Any, monkeypatch: Any, name: str) -> None:
    this = program(name)
    text = MEANT[0].replace("run_command", this.tool)
    monkeypatch.setattr("test_quoted_calls_from_the_server.Program.asks", _asks)
    asked, ran, _, kept, _ = this.asks(signed(pieces(text)), signed(pieces(text)), say("never asked for"))
    assert (asked, ran) == (2, []) and text in kept and not (this.ws / "did_it").exists()


def _asks(self: Program, *replies: list[bytes]) -> tuple[int, list[str], str, str, list[Any]]:
    self.sent = answers(self.adapter, [self.told(r) for r in replies], self.patch)
    events = list(CodingAgentRunner(self.runs, mode="kv_os", model_id="m", auto_approve_writes=True, auto_approve_commands=True).run("Make the tests pass."))
    kept = events[-1][1]["final_text"]
    return len(self.sent), [str(p.get("tool") or p.get("name")) for n, p in events if n == "tool_call"], "", kept.strip(), events


GARBLED = [  # the first replies of two runs of Qwen4 that ended there, December 28, 2026
    "I'll start by running the failing tests to see the actual errors.\n\n<tool_call>\n<parameter=name>run_command</parameter>\n<parameter=arguments>\n{\"command\": \"pytest -q\"}\n</parameter>\n</function>\n</tool_call>",
    "I'll start by running the failing tests to see the actual errors.\n\n_run_command_\n\n```json\n{\n  \"command\": \"pytest -q\",\n  \"timeout\": 300\n}\n```",
]


@pytest.mark.parametrize("text, asked, is_it", [
    (MEANT[0], "Make the tests pass.", True), (MEANT[0], "Only tell me what you would run.", False), (FORMS["Qwen"], "", True), (FORMS["Qwen"], "Only tell me what you would run.", False), ("NOTES.md says:\n\n" + FORMS["Qwen"], "", False),
    ("I'll run the tests.\n\n" + FORMS["Qwen"] + "\n\nThat is what the old agent wrote.", "", False),
    (GARBLED[0], "Make the tests pass.", True), (GARBLED[1], "Make the tests pass.", True), (GARBLED[0], "Only tell me what you would run.", False),
    (GARBLED[0] + "\n\nThat is what the old agent wrote.", "", False), ("NOTES.md says:\n\n" + GARBLED[0].partition("\n\n")[2], "", False), ("I'll quote it:\n\n```\n" + GARBLED[0].partition("\n\n")[2] + "\n```", "", False),
])
def test_what_is_asked_for(text: str, asked: str, is_it: bool) -> None:
    known = {"run_command"}.__contains__
    assert written_calls.no_answer_yet(text, known, asked) is is_it


@pytest.mark.parametrize("name", ["window", "window, flare"])
def test_the_older_agent_of_the_window_goes_on_reading(program: Any, name: str) -> None:
    """With stored files Qwen4 writes most calls that it means there in letters: 0 of 16 repairs were done when nobody read them."""
    this = program(name)
    for form in ("Qwen", "JSON"):
        asked, ran, _, _ = this.asks(signed(pieces(quote(this, form, "I do it.\n\n", ""))), say("Done."))
        assert (asked, ran) == (2, ["bash"]), form
    text = "So:\n\n    " + FORMS["bare"].replace("run_command", "bash").replace("\n", "\n    ").replace("did_it", "did_it_a")
    assert this.asks(signed(stream(["So:\n\n    ", call()])), say("never asked for"))[:3] == (1, [], text), "one that the server took out of a quotation stays one"


def test_an_answer_that_was_stopped_keeps_its_quote() -> None:
    text = f"It says:\n\n{FORMS['Qwen']}\n\nThat was r"
    reader = written_calls.WrittenCalls({"run_command"}.__contains__, ends_behind_a_call=True)
    assert "".join(reader.quote(text[i : i + 3]) for i in range(0, len(text), 3)) + reader.flush() == text
    assert reader.only_shown and reader.words_of(text) == text and _on_the_way(["One."], text, reader) == f"One.\n\n{text}" and _on_the_way([], text) == "It says:"
    mixed = written_calls.WrittenCalls({"run_command"}.__contains__)
    mixed.feed("I do it. ")
    mixed.quote(text)
    assert not mixed.only_shown

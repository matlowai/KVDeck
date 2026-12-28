"""Tool calls that a model writes into its answer as text: how they are read, and what the chat does with those that cannot be.

`fixtures/calls_written_by_qwen4.json` holds calls as the real model wrote them in Studio's chat, in the pieces they came in; the sentences
around them are ours. The chat had asked for JSON in <tool_call> tags. No network, no GPU.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest

from kvlink import written_calls
from kvlink.os_core import agent_loop, cli
from kvlink.os_core.runtime import KVOSRuntime
from kvlink.studio import last_step
from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.agent_policy import parse_coding_tool_calls
from kvlink.studio.kernel import StudioKernel
from kvlink.written_calls import WrittenCalls, read_reply

REAL = json.loads((Path(__file__).parent / "fixtures" / "calls_written_by_qwen4.json").read_text(encoding="utf-8"))
QWEN = "<tool_call>\n<function={}>\n<parameter={}>\n{}\n</parameter>\n</function>\n</tool_call>"
RAW = ("<tool_call", "tool_call>", "<function", "<parameter", "</")
READ = ("read_file", {"path": "a.py"})


def read(text: str, size: int = 0, known: Any = ("read_file", "read_workspace_file").__contains__, **how: Any) -> tuple[list[tuple[str, dict]], int, str]:
    reader = WrittenCalls(known, **how)
    pieces = [text[i : i + size] for i in range(0, len(text), size)] if size else [text]
    shown = "".join(map(reader.feed, pieces)) + reader.flush()
    return [(c["name"], c["arguments"]) for c in reader.calls], len(reader.errors), shown


@pytest.mark.parametrize("name", REAL)
def test_real_answers(name: str) -> None:
    names = {c[0] for c in REAL[name]["calls"]}
    reader = WrittenCalls(names.__contains__)
    shown = "".join(map(reader.feed, REAL[name]["pieces"])) + reader.flush()
    assert [[c["name"], c["arguments"]] for c in reader.calls] == REAL[name]["calls"] and reader.calls and not reader.errors
    assert not any(mark in shown for mark in RAW)
    whole = "".join(REAL[name]["pieces"])
    for size in (0, 1, 2, 3, 7, 40):
        assert read(whole, size, known=names.__contains__) == ([tuple(c) for c in REAL[name]["calls"]], 0, shown)
    specs = [{"name": n} for n in names]
    assert parse_coding_tool_calls(whole, specs) == (reader.calls, []) and agent_loop.parse_tool_calls(whole, specs=specs) == reader.calls


@pytest.mark.parametrize("text", [
    '{"name": "read_file", "parameters": {"path": "a.py"}}',
    '<|python_tag|>{"name": "read_file", "parameters": {"path": "a.py"}}<|eom|>',
    '<function=read_file>{"path": "a.py"}</function>',
    "<function=read_file>\n<parameter=path>\na.py\n</parameter>\n</function>",
    "<function=read_file>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>",
    '[TOOL_CALLS][{"name": "read_file", "arguments": {"path": "a.py"}}]',
    '[TOOL_CALLS]read_file[ARGS]{"path": "a.py"}',
    "<tool_call>read_file\n<arg_key>path</arg_key>\n<arg_value>a.py</arg_value>\n</tool_call>",
    '<minimax:tool_call>\n<invoke name="read_file">\n<parameter name="path">a.py</parameter>\n</invoke>\n</minimax:tool_call>',
    '<|start|>assistant to=read_file<|message|><atem:function_calls><atem:invoke name="read_file"><atem:parameter name="path">a.py</atem:parameter></atem:invoke></atem:function_calls>',
    '<tool_call>{"name": "read_file", "arguments": "{\\"path\\": \\"a.py\\"}"}</tool_call>',
    '<tool_call>[{"name": "read_file", "arguments": {"path": "a.py"}}]</tool_call>',
    '[tool_call]\n{"name": "read_file", "arguments": {"path": "a.py"}}\n</tool_call>',
    '<tool_call name="read_file">\n{"path": "a.py"}\n</tool_call>',
    '<tool_call name="read_file"><parameter name="path">a.py</parameter></tool_call>',
])
def test_the_forms_of_other_models(text: str) -> None:
    for size in (0, 1, 3, 11):
        assert read(text, size) == ([READ], 0, ""), size


def test_a_name_in_the_tag_itself() -> None:
    """The real model wrote this form in `kvdeck chat` once in some hundred calls, and it stood there as text."""
    two = '<tool_call name="read_file">\n{"path": "a.py"}\n</tool_call>\n' * 2
    for size in (0, 1, 2, 5, 40):
        assert read("One look first.\n" + two, size)[:2] == ([READ, READ], 0), size
        assert read('<tool_call name="now"></tool_call>', size) == ([("now", {})], 0, "")
        text = 'A call begins with `<tool_call name="read_file">` and ends with its closing tag.'
        assert read(text, size) == ([], 0, text), size
        text = 'Write <tool_call name="read_file"> and then the values.'
        assert read(text, size) == ([], 0, text), size
        calls, errors, _ = read('<tool_call name="read_file">\n{"path": "a.', size)
        assert (calls, errors) == ([], 1), size


def test_values_keep_line_breaks_and_brackets_and_get_their_type() -> None:
    page = 'if a < b and "</parameter>" in s:\n    return "<b>&lt;</b>"\n' + QWEN.format("q", "z", "1") + "\nend"
    text = (
        "Now both.\n<tool_call>\n<function=write_file>\n<parameter=content>\n" + page + "\n</parameter>\n<parameter=lines>\n40\n</parameter>\n"
        "<parameter=dry_run>\nTrue\n</parameter>\n<parameter=share>\n0.5\n</parameter>\n<parameter=title>\n2026\n</parameter>\n</function>\n</tool_call>"
    )
    kinds = {"content": "string", "lines": "integer", "dry_run": "boolean", "share": "number", "title": "string"}
    for size in (0, 1, 5):
        calls, errors, shown = read(text, size, wants=lambda tool, key: kinds[key])
        assert (calls, errors, shown) == ([("write_file", {"content": page, "lines": 40, "dry_run": True, "share": 0.5, "title": "2026"})], 0, "Now both.\n")
    # Without a declaration, only what cannot be meant as text is not a string.
    assert read(QWEN.format("t", "k", "false"))[0] == [("t", {"k": False})] and read(QWEN.format("t", "k", "007"))[0] == [("t", {"k": "007"})]


@pytest.mark.parametrize("text", [
    "It looks like this:\n```\n" + QWEN.format("read_file", "path", "a.py") + "\n```\nand KVDeck runs it.",
    "a `b\n`c` d\n``` x",
    "Write `<tool_call>{\"name\": \"read_file\", \"arguments\": {}}</tool_call>` or `<function=read_file>`.",
    "The file holds:\n```python\nSAMPLE = '''" + QWEN.format("read_file", "path", "a.py") + "'''\n```\nNothing else.",
    "Qwen begins with <function=read_file> and Mistral with [tool_calls].",
    '{"name": "Ada", "arguments": 3}',
    "for a[t] < b[T] and <b>x</b>, see [this](that) <",
])
def test_what_is_only_spoken_of_stays_text(text: str) -> None:
    for size in (0, 1, 2, 9):
        assert read(text, size) == ([], 0, text), size


@pytest.mark.parametrize("text", [
    "<tool_call>\n<function=write_file>\n<parameter=content>\nhalf of a fi",
    '<tool_call>{"name": "read_file", "arguments": {"path": "a',
    '<tool_call>{"name": "read_file", "arguments": {"path": }}</tool_call>',
    '<tool_call>{"path": "a.py"}</tool_call>',
    "<tool_call>\n<function=read_file>\na.py\n</function>\n</tool_call>",
    "<|tool_calls_section_begin|>read_file:0{}",
    "<tool_call>",
])
def test_an_unreadable_call_is_neither_run_nor_shown(text: str) -> None:
    for size in (0, 1, 4):
        assert read("I look. " + text, size) == ([], 1, "I look. "), size


CALL = '<tool_call>{"name": "read_file", "arguments": {"path": "a.py"}}</tool_call>'
XML = QWEN.format("read_file", "path", "a.py")


@pytest.mark.parametrize("text, times", [
    (f"`{CALL}`", 1), (f"```\n{XML}\n```", 1), (f"```xml\n{CALL}\n{CALL}\n```\n", 2), (f"`{CALL}`\n\n`{CALL}`", 2), (f"{CALL}\n`{CALL}`", 2),
    ('```json\n{"name": "read_file", "arguments": {"path": "a.py"}}\n```', 1), (f"`{CALL}", 1),
])
def test_a_call_between_backticks_that_ends_the_answer_is_a_call(text: str, times: int) -> None:
    for before in ("", "`a` is not `b`. I look.\n\n", "As in\n```python\nx = 1\n```\n"):
        for size in (0, 1, 2, 5, 23):
            calls, errors, shown = read(before + text, size)
            assert (calls, errors, shown.strip()) == ([READ] * times, 0, before.strip()), size


@pytest.mark.parametrize("text", [
    f"`{CALL}`\nis how it looks.",
    f"First:\n```\n{XML}\n```\n`{CALL}`\nThen you wait.",
    f"The form is `{CALL}`",
    f"`{CALL.replace('read_file', 'run_command')}`",
    f"```\nx\n`{CALL}`\n```",
    "```\n" + QWEN.format("some_tool", "path", "a.py") + "\n```",
    "`<tool_call>{...}</tool_call>`",
])
def test_an_example_between_backticks_stays_text(text: str) -> None:
    for size in (0, 1, 3, 17):
        assert read(text, size) == ([], 0, text), size


def test_half_a_call_between_backticks_is_not_shown() -> None:
    assert read("I look.\n`" + CALL[:40], 3) == ([], 1, "I look.\n")


@pytest.mark.parametrize("inside", ["<parameter=path>\na\n</parameter>\n<parameter=path>\nb\n</parameter>", "<parameter=>\na\n</parameter>"])
def test_a_doubled_or_nameless_parameter_never_runs(inside: str) -> None:
    for size in (0, 1, 6):
        assert read(f"Now.<tool_call>\n<function=read_file>\n{inside}\n</function>\n</tool_call>", size) == ([], 1, "Now.")


class Model(OpenAIFallbackAdapter):
    """Gives its answers one after the other: a text, its pieces, or (thinking, text)."""

    def __init__(self, *answers: Any, **done: Any) -> None:
        super().__init__(base_url="http://127.0.0.1:1", default_model="m")
        self.answers, self.done, self.asked = list(answers), done, []

    def health(self) -> dict[str, Any]:
        return {"live": True, "model_id": "m"}

    def stream_completion(self, model_id, messages, checkpoint_id=None, tail_only=False, max_tokens=262144, **_):
        self.asked.append(str(messages[-1]["content"]))
        answer = self.answers.pop(0)
        thinking, answer = answer if isinstance(answer, tuple) else ("", answer)
        if thinking:
            yield {"type": "think", "delta": thinking, "tokens": 1}
        for piece in [answer] if isinstance(answer, str) else answer:
            yield {"type": "content", "delta": piece}
        yield {"type": "done", "completion_tokens": 9, "finish_reason": "stop", **self.done}


@pytest.fixture
def ask(tmp_path):
    (tmp_path / "ws" / "typer").mkdir(parents=True)
    (tmp_path / "ws" / "typer" / "main.py").write_text('RELEASE_LABEL = "basalt-nectar-428"\n', encoding="utf-8")
    kernels = []

    def run(model: Model, **how: Any):
        kernel = StudioKernel(workspace_root=tmp_path / "ws", adapter=model, state_dir=tmp_path / f"state{len(kernels)}")
        kernels.append(kernel)
        events = list(kernel.stream_chat("What is RELEASE_LABEL in typer/main.py?", thread_id="t", **how))
        shown = "".join(p["delta"] for n, p in events if n == "content")
        turn = kernel.threads["t"]["turns"][-1]
        assert not any(mark in shown + turn["assistant"] for mark in RAW)
        return shown, events, turn

    yield run
    for kernel in kernels:
        kernel.time_machine.close()


def test_the_chat_runs_the_real_call(ask) -> None:
    model = Model(REAL["one call"]["pieces"], QWEN.format("read_workspace_file", "path", "typer/main.py"), "basalt-nectar-428")
    shown, events, turn = ask(model)
    assert shown == "basalt-nectar-428" and [p["ok"] for n, p in events if n == "tool_result"] == [True, True]
    assert [c["name"] for c in turn["receipt"]["tool_calls"]] == ["list_workspace_files", "read_workspace_file"] and "unreadable_calls" not in turn["receipt"]


def test_the_chat_runs_calls_between_backticks(ask) -> None:
    shown, events, _ = ask(Model(REAL["two in backticks"]["pieces"], "NOT FOUND"))
    assert [p["name"] for n, p in events if n == "tool_call"] == ["list_workspace_files", "read_workspace_file"]
    assert shown.endswith("\n\nNOT FOUND") and "`" not in shown


def test_the_model_is_told_and_tries_again(ask) -> None:
    model = Model("I look.<tool_call>\n<function=read_workspace_file>\n<parameter=path>\ntyp", QWEN.format("read_workspace_file", "path", "typer/main.py"), "It is 428.")
    shown, events, turn = ask(model)
    assert shown == "I look.\n\nIt is 428." and turn["receipt"]["unreadable_calls"] == 1
    assert written_calls.BROKEN_OFF in model.asked[1] and written_calls.FORM in model.asked[1]
    assert [(p["errors"], p["will_retry"]) for n, p in events if n == "tool_parse_error"] == [([written_calls.BROKEN_OFF], True)]


def test_a_good_call_beside_a_bad_one_runs(ask) -> None:
    model = Model(QWEN.format("read_workspace_file", "path", "typer/main.py") + '<tool_call>{"path": "x"}</tool_call>', "It is 428.")
    shown, events, turn = ask(model)
    assert shown == "It is 428." and "1 more tool call(s) of that reply could not be read" in model.asked[1] and turn["receipt"]["unreadable_calls"] == 1


def test_three_bad_calls_in_a_row_end_with_an_answer_without_tools(ask) -> None:
    bad = '<tool_call>{"name": "read_workspace_file", "arguments": {"path": }}</tool_call>'
    model = Model(bad, bad, bad, "I could not look.")
    shown, _, turn = ask(model)
    assert shown == "I could not look." and turn["receipt"]["last_step"] == last_step.UNREADABLE and turn["receipt"]["unreadable_calls"] == 3
    assert "AVAILABLE STUDIO TOOLS" in model.asked[2] and "AVAILABLE STUDIO TOOLS" not in model.asked[3]


def test_a_call_in_the_thinking_with_nothing_behind_it(ask) -> None:
    model = Model(("I need it. " + QWEN.format("read_workspace_file", "path", "typer/main.py"), ""), "It is 428.")
    shown, _, turn = ask(model)
    assert shown == "It is 428." and written_calls.IN_THINKING in model.asked[1] and turn["receipt"]["unreadable_calls"] == 1
    # Thinking about a call and then answering is nothing to repair.
    model = Model(("I could write " + QWEN.format("read_workspace_file", "path", "x"), "It is 428."))
    assert ask(model)[0] == "It is 428." and len(model.asked) == 1


def test_an_answer_cut_off_by_its_limit_is_not_asked_again(ask) -> None:
    model = Model("I look.<tool_call>\n<function=read_workspace_file>\n<parameter=path>\ntyp", cutoff=True)
    shown, _, _ = ask(model)
    assert shown == f"I look.\n\n{written_calls.NOT_SHOWN}" and len(model.asked) == 1


def test_with_tools_off_no_markup_is_shown_either(ask) -> None:
    model = Model(REAL["one call"]["pieces"])
    assert ask(model, enable_tools=False)[0] == written_calls.TOOLS_OFF and len(model.asked) == 1


def test_the_chat_says_that_reading_needs_no_question(ask) -> None:
    model = Model("ok")
    ask(model)
    assert "A request is also the permission to read what it needs" in model.asked[0] and "A search finds whole words only" in model.asked[0]


def test_the_terminal_runs_it_too_and_shows_no_markup(tmp_path) -> None:
    (tmp_path / "ws").mkdir()
    (tmp_path / "ws" / "n.md").write_text("The code is CODE7.\n", encoding="utf-8")
    model = Model(["I look.", *QWEN.format("read", "path", "n.md")], '<tool_call>{"name": "read", "arguments": {"path": "n.md"}}</tool_call>', "It is CODE7.")
    rt = KVOSRuntime(tmp_path / "ws", model, offline=True, enable_time_machine=False, state_dir=tmp_path / "state")
    out = io.StringIO()
    try:
        cli.run_one_shot(rt, "Which code?", stdout=out, stderr=out)
    finally:
        rt.close()
    assert "I look." in out.getvalue() and "It is CODE7." in out.getvalue() and "CODE7" in model.asked[1] and len(model.asked) == 3
    assert not any(mark in out.getvalue() for mark in RAW)


def test_the_terminal_asks_again_for_a_call_with_name_and_fields_mixed_up(tmp_path) -> None:
    (tmp_path / "ws").mkdir()
    (tmp_path / "ws" / "n.md").write_text("The code is CODE7.\n", encoding="utf-8")
    mixed = '<tool_call>\n<function=read(path*: "n.md", mount_to_kv: boolean*: false)\n</parameter>\n</function>\n</tool_call>'
    model = Model(mixed, '<tool_call>{"name": "read", "arguments": {"path": "n.md"}}</tool_call>', "It is CODE7.")
    rt = KVOSRuntime(tmp_path / "ws", model, offline=True, enable_time_machine=False, state_dir=tmp_path / "state")
    out = io.StringIO()
    try:
        cli.run_one_shot(rt, "Which code?", stdout=out, stderr=out)
    finally:
        rt.close()
    assert len(model.asked) == 3 and "mixed up in its tag" in model.asked[1] and "CODE7" in model.asked[2]
    assert "It is CODE7." in out.getvalue() and not any(mark in out.getvalue() for mark in RAW)


def test_other_kinds_of_calls_are_told_apart() -> None:
    assert written_calls.holds_a_call(REAL["one call"]["pieces"][0] + "".join(REAL["one call"]["pieces"][1:]))
    assert not written_calls.holds_a_call("Use `<tool_call>` for that.")
    assert read_reply("a <tool_call>")[1] == [written_calls.BROKEN_OFF]

"""Calls that a model meant, with a slip in their form. All of these were written by Qwen4 35B in December 2026."""
from __future__ import annotations

import pytest

from kvlink.written_calls import WrittenCalls

TOOLS = ("mem.search", "read_workspace_file", "edit_file")
EDIT = "<tool_call>\n<function=edit_file>\n<parameter=path>\na.js\n</parameter>\n<parameter=new_text>\ny = `${2}`;\n</parameter>\n</function>\n</tool_call>"

SLIPS = {
    "as python": ('<tool_call>\nread_workspace_file(path="a (1).ts")\n\n<tool_call>\nmem.search(query="X", hops=1)\n', [("read_workspace_file", {"path": "a (1).ts"}), ("mem.search", {"query": "X", "hops": 1})]),
    "the bracket on the next line": ('<tool_call\n>{"name": "mem.search", "arguments": {"query": "p"}}', [("mem.search", {"query": "p"})]),
    "no bracket": ('<tool_call {"name": "mem.search", "arguments": {"query": "p"}}', [("mem.search", {"query": "p"})]),
    "two forms in one": ('<tool_call>\n<function=mem.search {"query": "C", "top_k": 15}\n</parameter>\n', [("mem.search", {"query": "C", "top_k": 15})]),
    "behind a code block left open": ("```js\nfoo();\n\n" + EDIT, [("edit_file", {"path": "a.js", "new_text": "y = `${2}`;"})]),
}


def read(text: str, step: int) -> tuple[str, list, list]:
    w = WrittenCalls(TOOLS.__contains__)
    shown = "".join(w.feed(text[i : i + step]) for i in range(0, len(text), step)) + w.flush()
    return shown, [(c["name"], c["arguments"]) for c in w.calls], w.errors


@pytest.mark.parametrize("step", [1, 7, 10_000])
@pytest.mark.parametrize("slip", SLIPS)
def test_it_is_run_and_not_shown(slip: str, step: int) -> None:
    text, want = SLIPS[slip]
    shown, calls, errors = read("Now I look.\n\n" + text, step)
    assert calls == want and errors == [] and "tool_call" not in shown and "function" not in shown and shown.startswith("Now I look.")


@pytest.mark.parametrize("step", [1, 10_000])
@pytest.mark.parametrize("text", [
    "```\n" + EDIT + "\n```\nThat is how it looks.", "Write `<tool_call {\"name\": \"mem.search\"}` for it.", "The mark <tool_call opens a call.",
    "```xml\n<tool_call>\nnobody(x=1)\n", "<tool_call>nobody(x=1) is how it is written",
])
def test_what_is_only_shown_does_not_run(text: str, step: int) -> None:
    assert read(text, step) == (text, [], [])


def test_arguments_that_are_no_plain_values_do_not_run() -> None:
    shown, calls, errors = read('<tool_call>mem.search(query=open("x"))', 5)
    assert calls == [] and errors


MIXED = '<tool_call>\n<function=read_workspace_file(path*: "docs/a.md", start_line: integer*: 3)\n</parameter>\n</function>\n</tool_call>'


@pytest.mark.parametrize("step", [1, 7, 10_000])
def test_a_name_and_fields_mixed_up_in_the_tag_are_told_to_the_model(step: int) -> None:
    """`kvdeck chat`, December 28, 2026: it was shown as the answer, and the model was not asked again."""
    shown, calls, errors = read("Now I look.\n\n" + MIXED, step)
    assert shown.strip() == "Now I look." and not calls and errors == ["the name and the fields are mixed up in its tag"]
    unknown = MIXED.replace("read_workspace_file", "nobody")
    assert read(unknown, step)[1:] == ([], []) and "nobody" in read(unknown, step)[0]

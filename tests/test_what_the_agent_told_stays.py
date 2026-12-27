"""A run of the coding agent that is stopped, or that an error ends, keeps what it had told on its way, and its steps. CPU only."""
from __future__ import annotations

import contextlib
import urllib.error

import pytest

from test_page_first_round import needs_node, node
from test_undo_of_a_run import call, kernel, text  # noqa: F401

LOOK, EDIT = call("read_file", path="src/a.py"), call("edit_file", path="src/a.py", old_text="A = 1", new_text="A = 2")


def ends(k, how: str, *answers: str) -> dict:
    stream, k.adapter.answers = k.adapter.stream_completion, [*answers, "and then I"]
    tid = k.active_thread_id

    def answer(*a, **kw):
        last = len(k.adapter.answers) == 1
        if last and how == "an error":
            raise ValueError("no room")
        for event in stream(*a, **kw):
            yield event
            if last:
                k._active_coding_runners[tid].abort()

    k.adapter.stream_completion = answer
    with contextlib.suppress(ValueError):  # whoever asked hears of the error too
        list(k.run_coding_agent_turn(message="Change it", auto_approve_writes=True, auto_approve_commands=True))
    return k.threads[tid]["turns"][-1]


@pytest.mark.parametrize("how, end", [("a stop", "and then I"), ("an error", "(An error ended this run: no room. The files that it had changed stay as they are: src/a.py.")])
def test_its_words_stay(kernel, how: str, end: str) -> None:  # noqa: F811
    turn = ends(kernel, how, f"First I look.\n{LOOK}", f"Now I know. I change it.\n{EDIT}")
    assert text(kernel, "a") == "A = 2\n"
    assert turn["assistant"].startswith(f"First I look.\n\nNow I know. I change it.\n\n{end}") and "tool_call" not in turn["assistant"]
    assert [e["tool"] for e in turn["receipt"]["tool_events"]] == ["read_file", "edit_file"]


def test_a_server_that_is_gone_is_named_in_words(kernel, monkeypatch) -> None:  # noqa: F811
    """Seen on December 26, 2026: "An error ended this run: <urlopen error [Errno 111] Connection refused>"."""
    kernel.adapter.base_url = "http://127.0.0.1:8010"

    def gone(*a, **k):
        raise urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))

    monkeypatch.setattr(kernel.adapter, "stream_completion", gone)
    with contextlib.suppress(urllib.error.URLError):
        list(kernel.run_coding_agent_turn(message="Change it", auto_approve_writes=True, auto_approve_commands=True))
    said = kernel.threads[kernel.active_thread_id]["turns"][-1]["assistant"]
    assert "the model server at http://127.0.0.1:8010 could not be reached (Connection refused)" in said and "urlopen" not in said


def test_words_do_not_stand_there_twice(kernel) -> None:  # noqa: F811
    """Stopped before the first word of the next round: what it said last is not said again."""
    from kvlink.studio.agent_policy import _on_the_way

    assert _on_the_way(["One.", "Two."], f"Two.\n{LOOK}") == "One.\n\nTwo." and _on_the_way([], "") == "" and _on_the_way(["One."], "") == "One."


def test_a_whole_answer_is_the_answer_alone(kernel) -> None:  # noqa: F811
    kernel.adapter.answers = [f"First I look.\n{LOOK}", "It is 1."]
    list(kernel.run_coding_agent_turn(message="What is A?", auto_approve_writes=True, auto_approve_commands=True))
    assert kernel.threads[kernel.active_thread_id]["turns"][-1]["assistant"] == "It is 1."


@needs_node
def test_the_steps_are_there_after_the_page_was_opened_again() -> None:
    got = node(r"""
      const { stepsHtml, stepWords } = await import("./studio_v2/modules/live_answer.js");
      const { agentEvent } = await import("./studio_v2/modules/api_client.js");
      const events = [{ tool: "read_file", arguments: { path: "a.py" } }, { tool: "run_command", arguments: { command: "ls" } }, { tool: "list_files" }];
      const li = (t) => [...stepsHtml(t, String).matchAll(/<summary>(.*?)<|<li>(.*?)</g)].map((m) => m[1] || m[2]);
      console.log(JSON.stringify([li({ receipt: { coding_agent: true, tool_events: events } }), li({ steps: ["x"], receipt: { coding_agent: true, tool_events: events } }),
        li({ receipt: { tool_events: events } }), li({}), li({ streaming: true, steps: ["y"], receipt: { coding_agent: true, tool_events: events } }), agentEvent("tool_call", events[0].arguments && { tool: "read_file", arguments: { path: "a.py" } })]));""")
    assert got == [["3 steps", "read_file · a.py", "run_command · ls", "list_files"], ["1 step", "x"], [], [], ["Step 1: y", "y"], [["step", {"text": "read_file · a.py"}]]]

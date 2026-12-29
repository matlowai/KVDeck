"""What the person wants now is the last thing that the coding agent reads. Earlier requests stand in front of it: behind it, the goal of the last one now and then
won over a correction ("call it X instead"). A pretended model."""
from __future__ import annotations

from typing import Any

from kvlink.studio.agent_policy import CodingAgentRunner

from test_cut_while_an_answer_is_made import call, studio  # noqa: F401

EARLIER = [{"user": "Add OLD-NAME", "assistant": "OLD-ANSWER"}, {"user": "And a test", "assistant": "TESTED"}]


def opening(runner: CodingAgentRunner) -> str:
    return str(runner.policy.compose().messages[1]["content"])


def begun(k: Any) -> CodingAgentRunner:
    runner = CodingAgentRunner(k, mode="kv_os", auto_approve_writes=True, auto_approve_commands=True)
    runner.policy.start_request("Call it NEW-NAME instead", EARLIER)
    return runner


def test_the_request_of_now_stands_behind_the_earlier_ones(studio: Any) -> None:  # noqa: F811
    text = opening(begun(studio()))
    assert text.count("OLD-NAME") == 1 and [text.index(w) for w in ("OLD-NAME", "OLD-ANSWER", "And a test", "NEW-NAME")] == sorted(text.index(w) for w in ("OLD-NAME", "OLD-ANSWER", "And a test", "NEW-NAME"))
    assert text.endswith("### ACTIVE USER REQUEST\nCall it NEW-NAME instead")


def test_also_when_the_message_is_written_again_in_the_middle(studio: Any) -> None:  # noqa: F811
    runner = begun(studio())
    first = opening(runner)
    read = call("read_file", path="memo.md")
    runner.policy.record_assistant_turn("I look.", [read])
    runner.policy.record_tool_outcome(read, runner.toolbox.execute("read_file", {"path": "memo.md"}), sources=runner.toolbox.last_sources)
    assert opening(runner) == first  # nothing before the talk moves
    runner.policy._opening_user_text = None
    again = opening(runner)
    assert again.count("OLD-NAME") == 1 and again.index("OLD-ANSWER") < again.index("### ACTIVE USER REQUEST\nCall it NEW-NAME")


def test_a_first_request_says_nothing_of_earlier_ones(studio: Any) -> None:  # noqa: F811
    runner = CodingAgentRunner(studio(), mode="kv_os")
    runner.policy.start_request("Look")
    assert "PRIOR CONTEXT" not in opening(runner) and "RECENT STEPS" not in opening(runner)

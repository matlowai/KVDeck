"""A command of the agent changes a file: the notice stands once, behind that command, and nothing that was sent changes later.

CPU only, with a pretended model."""
from __future__ import annotations

import re
from typing import Any

import pytest

from kvlink.studio import agent_policy as ap

from test_cuts import no_graphics_card  # noqa: F401
from test_mailbox import LIST, READ, begins_with, go, k, says  # noqa: F401
from test_second_try import call, edit, model

NOTE = "[file_changed calc.py rev "


def sed(what: str, more: str = "", file: str = "calc.py") -> dict[str, Any]:
    return call("run_command", command=f"sed -i '{what}' {file}{more}")


def notes(request: list[dict], of: str = NOTE) -> list[tuple[int, int]]:
    """(message, how often) of the notices of a file in a request."""
    return [(i, n) for i, m in enumerate(request) if (n := str(m.get("content") or "").count(of))]


def test_it_stands_once_where_it_was_said_and_never_moves(k) -> None:
    k.mount_file("calc.py")
    sent = model(k, READ, sed("s/a, b/a, b, c/"), LIST, READ, LIST, "Done.")
    go(k)
    assert len(sent) == 6 and all(begins_with(b, a) for a, b in zip(sent, sent[1:]))  # the server reads only what is new
    (at, times), = notes(sent[2])
    assert at == len(sent[2]) - 1 and sent[2][at]["name"] == "run_command" and times == 1
    assert all(notes(r) == [(at, 1)] for r in sent[2:])


def test_another_change_is_another_notice_at_the_newest_message(k) -> None:
    sent = model(k, READ, sed("s/a, b/a, b, c/"), LIST, sed("s/a, b, c/a, b, d/"), LIST, "Done.")
    go(k)
    first, second = notes(sent[-1])
    assert first == notes(sent[2])[0] and second == (len(sent[4]) - 1, 1) and all(begins_with(b, a) for a, b in zip(sent, sent[1:]))
    rev = [int(re.search(re.escape(NOTE) + r"(\d+)", sent[-1][i]["content"])[1]) for i in (first[0], second[0])]
    assert rev[1] == rev[0] + 1


def test_commands_that_change_nothing_say_nothing(k) -> None:
    sent = model(k, READ, sed("s/a, b/a, b, c/"), *[call("run_command", command=f"echo {i}") for i in range(12)], "Done.")
    go(k)
    assert sum(n for _, n in notes(sent[-1])) == 1


def test_a_message_of_the_person_in_between(k) -> None:
    sent = model(k, READ, says(k, "And B", then=sed("s/a, b/a, b, c/")), says(k, "And C"), LIST, "Done.")
    go(k)
    (at, times), = notes(sent[-1])
    assert times == 1 and sent[-1][at]["role"] == "tool" and "And B" in sent[2][-1]["content"] and "And C" in sent[3][-1]["content"]
    assert at == len(sent[2]) - 2 and all(begins_with(b, a) for a, b in zip(sent, sent[1:]))


@pytest.mark.parametrize("lines", [1, 4_000])
def test_every_changed_file_is_named_also_behind_a_long_output(k, lines: int) -> None:
    names = [f"m{i}.py" for i in range(7)]
    for n in names:
        (k.workspace_root / n).write_text("def f(a):\n    return a\n" * 1)
    change = call("run_command", command=f"sed -i 's/f(a)/f(a, b)/' m?.py; seq {lines}")
    sent = model(k, *[call("read_file", path=n) for n in names], change, LIST, "Done.")
    go(k)
    said = sent[-1][notes(sent[-1], "[file_changed m0.py rev ")[0][0]]["content"]
    assert all(notes(sent[-1], f"[file_changed {n} rev ") == [(len(sent[8]) - 1, 1)] for n in names), said[-2_000:]


def test_undo_in_the_middle_changes_nothing_that_was_sent(k) -> None:
    def undo() -> Any:
        assert k.undo_event()["ok"]
        return LIST
    sent = model(k, READ, sed("s/a, b/a, b, c/"), edit("return a - b", "return a * b"), undo, READ, "Done.")
    go(k)
    # Undo stores the first file: from there on the server has something else in front, and the opening message is written for that.
    talk = [[m for m in s if m["role"] != "system"][1:] for s in sent]
    assert all(begins_with(b, a) for a, b in zip(talk, talk[1:])) and [n for _, n in notes(sent[-1])] == [1, 1]
    assert notes(sent[4])[1][0] == len(sent[4]) - 1  # the second: what the person took back, the agent did not
    assert "return a - b" in sent[-1][-1]["content"]


def test_the_next_task_begins_without_the_notices_of_the_last(k) -> None:
    model(k, READ, sed("s/a, b/a, b, c/"), "Done.")
    _, done = go(k)
    sent = model(k, READ, LIST, "Yes.")
    go(k, thread_id=done["thread_id"], task="And now?")
    assert not notes(sent[-1]) and "a, b, c" in str(sent[1])


def folded(k: Any, *steps: tuple[dict, dict], hide: bool = False) -> tuple[Any, list[dict]]:
    policy = ap.CodingAgentRunner(k).policy
    policy.start_request("x")
    policy.compose()
    for call_, result in steps:
        cid, = policy.record_assistant_turn("", [call_])
        policy.record_tool_outcome(call_, result, tool_call_id=cid)
    if hide:
        k.update_guardrails_policy({**k.guardrails.get_policy(), "locked_paths": ["calc.py"]}, headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")
    policy.fold_talk()
    return policy, policy.compose().messages


OUT = {"ok": True, "raw_text": "x" * 3_000, "summary": "ran"}
SAID = f"{NOTE}2 · run_command]\ndef add(a, b, c)\nEarlier quotes are from rev 1.\n"
CHANGE = {"name": "run_command", "arguments": {"command": "sed"}}, {**OUT, "rescan": {"changed": [{"path": "calc.py"}], "notices": [SAID]}}
SMALL = {"name": "grep_code", "arguments": {"pattern": "add"}}, {"ok": True, "raw_text": "calc.py:1: def add(a, b):"}
PLAIN = {"name": "run_command", "arguments": {"command": "true"}}, OUT


def test_folded_away_it_is_said_again_once_and_stays_there(k) -> None:
    """A short old quote may outlive the notice."""
    policy, messages = folded(k, SMALL, CHANGE, *[PLAIN] * 5)
    assert "def add(a, b):" in str(messages) and not notes(messages)
    (at, times), = notes(messages, "[file_changed calc.py")
    assert at == len(messages) - 1 and times == 1 and messages[at]["role"] == "tool"
    cid, = policy.record_assistant_turn("", [PLAIN[0]])
    policy.record_tool_outcome(*PLAIN, tool_call_id=cid)
    after = policy.compose().messages
    assert begins_with(after, messages) and notes(after, "[file_changed calc.py") == [(at, 1)]
    policy.fold_talk()
    assert [n for _, n in notes(policy.compose().messages, "[file_changed calc.py")] == [1]


def test_after_a_fold_it_is_not_put_into_the_words_of_the_person(k) -> None:
    policy, _ = folded(k, SMALL)
    cid, = policy.record_assistant_turn("", [CHANGE[0]])
    policy.record_tool_outcome(*CHANGE, tool_call_id=cid)
    for _ in range(5):
        cid, = policy.record_assistant_turn("", [PLAIN[0]])
        policy.record_tool_outcome(*PLAIN, tool_call_id=cid)
    policy.record_message("And B")
    policy.fold_talk()
    messages = policy.compose().messages
    assert messages[-1]["content"] == "And B" and notes(messages, "[file_changed calc.py") == [(len(messages) - 2, 1)]


def test_after_a_fold_a_notice_that_stands_is_not_said_again(k) -> None:
    _, messages = folded(k, *[PLAIN] * 5, CHANGE)
    assert [n for _, n in notes(messages, "[file_changed calc.py")] == [1]


def test_after_a_fold_a_file_that_was_read_again_is_not_named(k) -> None:
    text = (k.workspace_root / "calc.py").read_text()
    read = {"name": "read_file", "arguments": {"path": "calc.py"}}, {"ok": True, "path": "calc.py", "content": text, "raw_text": text}
    _, messages = folded(k, CHANGE, read, *[PLAIN] * 5)
    assert not notes(messages, "[file_changed calc.py")


def test_after_a_fold_a_hidden_file_is_not_named(k) -> None:
    _, messages = folded(k, CHANGE, *[PLAIN] * 5, hide=True)
    assert not notes(messages, "[file_changed calc.py")

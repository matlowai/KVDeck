"""The chat and the coding agent share one message in front of the stored files: each file is stored once, and what is said to the
agent stands behind the files, in its own requests only. The real kernel and client against a pretended server. No GPU.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import pytest

from kvlink.studio.agent_policy import CodingAgentRunner
from kvlink.studio.kernel import STUDIO_SYS_PROMPT, StudioKernel

import test_on_save as t

ORDERS = ("You are an autonomous coding agent", "immediately emit your first", "<tools>\n{", '"name": "edit_file"', '"name": "run_command"', "<function={function-name}>")


@pytest.fixture()
def k(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[StudioKernel]:
    kernel = t.make(tmp_path, monkeypatch, on=False)
    server, sent, stored = kernel.server, [], []  # type: ignore[attr-defined]
    post, answer = server.post, server.answer

    def keeps(path: str, body: dict, timeout: float = 0) -> tuple[int, dict]:
        if path == "/v1/kv/extract":
            stored.append(body)
        return post(path, body, timeout)

    def hears(*a: Any, messages: Any = None, brick_ids: Any = None, tools: Any = None, tail_only: Any = None, **kw: Any) -> Any:
        sent.append({"messages": messages if messages is not None else a[1], "bricks": brick_ids, "tools": tools, "tail_only": tail_only})
        return answer(*a, messages=messages, brick_ids=brick_ids, tools=tools, tail_only=tail_only, **kw)

    monkeypatch.setattr(kernel.adapter, "_post", keeps)
    monkeypatch.setattr(kernel.adapter, "stream_completion", hears)
    kernel.sent, kernel.stored = sent, stored  # type: ignore[attr-defined]
    yield kernel
    server.gate.set()
    kernel.close()


def agent(k: StudioKernel, *steps: tuple[str, dict]) -> list[dict]:
    k.server.steps = [*steps]  # type: ignore[attr-defined]
    k.sent.clear()  # type: ignore[attr-defined]
    out = list(k.run_coding_agent_turn("Look at ash.py.", auto_approve_writes=True, context_mode="kv_os"))
    assert not [p for e, p in out if e == "error"], out[-3:]
    return list(k.sent)  # type: ignore[attr-defined]


def said(request: dict, *roles: str) -> str:
    return "\n".join(str(m.get("content") or "") for m in request["messages"] if m["role"] in roles)


def test_a_change_between_chat_and_agent_stores_nothing_again(k: StudioKernel) -> None:
    joined = list(k.server.joined[-1])  # type: ignore[attr-defined]
    for request in agent(k, ("grep_code", {"pattern": "LIMIT"})):
        assert request["bricks"] == joined and request["tail_only"]
    t.ask(k)
    assert k.sent[-1]["bricks"] == joined  # type: ignore[attr-defined]
    agent(k)
    assert k.stored == []  # type: ignore[attr-defined]


def test_after_the_agent_the_chat_hears_nothing_of_its_orders(k: StudioKernel) -> None:
    before = k._build_tools_prompt_block()
    agent(k, ("write_file", {"path": "ash.py", "content": t.text("ash", 7)}))
    t.save(k, "birch", 8)
    t.ask(k)
    assert k.stored and {b["chat_prefix_system"] for b in k.stored} == {STUDIO_SYS_PROMPT}  # type: ignore[attr-defined]
    heard = said(k.sent[-1], "system", "user", "assistant")  # type: ignore[attr-defined]
    assert not [w for w in ORDERS if w in heard]
    assert k._build_tools_prompt_block() == before and "read_file(" not in before.replace("_workspace_file(", "")


def test_the_agent_is_told_once_behind_the_files_and_before_the_task(k: StudioKernel) -> None:
    requests = agent(k, ("grep_code", {"pattern": "LIMIT"}), ("list_files", {}))
    assert len(requests) == 3
    first = [next(m["content"] for m in r["messages"] if m["role"] == "user") for r in requests]
    assert first[0] == first[1] == first[2]  # the server finds it again at every step
    assert first[0].startswith("### CODING AGENT TOOL PROTOCOL")
    for word in ORDERS:
        assert first[0].count(word) == 1 and first[0].index(word) < first[0].index("### ACTIVE USER REQUEST"), word
    names = {tool["function"]["name"] for tool in requests[0]["tools"]}
    assert all(f'"name": "{n}"' in first[0] for n in names) and "edit_file" in names  # a tool that is only declared is not seen


def test_without_stored_files_it_is_told_in_the_usual_place(k: StudioKernel) -> None:
    policy = CodingAgentRunner(k, mode="kv_os").policy
    policy.start_request("Look at ash.py.")
    k.adapter.supports_brick_ids = False  # type: ignore[attr-defined]
    k.adapter.extract_brick = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("no"))  # type: ignore[method-assign]
    request = policy.compose()
    assert not request.tail_only and not request.brick_ids
    assert "autonomous coding agent" in request.messages[0]["content"] and request.messages[0]["role"] == "system"
    assert "autonomous coding agent" not in request.messages[1]["content"]  # not twice


def test_the_first_files_stored_in_the_middle_of_a_run_bring_the_orders_along(k: StudioKernel) -> None:
    policy = CodingAgentRunner(k, mode="kv_os").policy
    policy.start_request("Look at ash.py.")
    real, k.adapter.extract_brick = k.adapter.extract_brick, lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("no"))  # type: ignore[method-assign]
    k.adapter.supports_brick_ids = False  # type: ignore[attr-defined]
    assert not policy.compose().tail_only
    policy.record_assistant_turn("", [{"id": "c1", "name": "list_files", "arguments": {}}])
    k.adapter.supports_brick_ids, k.adapter.extract_brick = True, real  # type: ignore[method-assign]
    request = policy.compose()
    assert request.tail_only and all(w in request.messages[1]["content"] for w in ORDERS)


def test_a_comparison_has_a_front_of_its_own_and_leaves_the_chat_alone(k: StudioKernel) -> None:
    joined = list(k.server.joined[-1])  # type: ignore[attr-defined]
    runner = CodingAgentRunner(k, mode="kv_os", trial_id="first")
    runner.policy.start_request("Look at ash.py.")
    request = runner.policy.compose()
    fronts = {b["chat_prefix_system"] for b in k.stored}  # type: ignore[attr-defined]
    assert len(fronts) == 1 and next(iter(fronts)).startswith("Comparison session first. ") and STUDIO_SYS_PROMPT in next(iter(fronts))
    assert "Comparison session first." in request.messages[1]["content"]
    t.ask(k)
    assert k.sent[-1]["bricks"] == joined != request.brick_ids  # type: ignore[attr-defined]


def test_the_terminal_chat_has_one_message_for_everything() -> None:
    """`kvdeck chat` has one loop for questions and work, and its list of tools stands behind the files. It never had the fault."""
    import inspect

    from kvlink.os_core.runtime import KVOSRuntime

    front = inspect.signature(KVOSRuntime.__init__).parameters["system_prompt"].default
    assert "<tools>" not in front and "tool call" not in front and "first" not in front

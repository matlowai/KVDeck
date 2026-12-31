"""The chat has its own message in front of the stored files, the coding agent the same one with its tools (test_two_fronts.py). What else is said
to the agent stands behind the files, in its own requests only. The real kernel and client against a pretended server. No GPU.
"""
from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import pytest

from kvlink.studio.agent_policy import CodingAgentRunner
from kvlink.studio.kernel import AGENT_FRONT, STUDIO_SYS_PROMPT, StudioKernel

import test_on_save as t

ORDERS = ("You are an autonomous coding agent", "immediately emit your first")
TOOLS = ("<tools>\n{", '"name": "edit_file"', '"name": "run_command"', "<function={function-name}>")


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


def test_a_change_between_chat_and_agent_stores_a_file_once_for_each(k: StudioKernel) -> None:
    joined = list(k.server.joined[-1])  # type: ignore[attr-defined]
    its_own = [r["bricks"] for r in agent(k, ("grep_code", {"pattern": "LIMIT"})) if r["tail_only"]]
    assert len(its_own) == 2 and its_own[0] == its_own[1] and not set(joined) & set(its_own[0])
    assert {b["chat_prefix_system"] for b in k.stored} == {AGENT_FRONT} and len(k.stored) == len(joined)  # type: ignore[attr-defined]
    k.stored.clear()  # type: ignore[attr-defined]
    t.ask(k)
    assert k.sent[-1]["bricks"] == joined  # type: ignore[attr-defined]
    agent(k)
    assert k.stored == []  # type: ignore[attr-defined]  # not even the list of names


def test_after_the_agent_the_chat_hears_nothing_of_its_orders(k: StudioKernel) -> None:
    before = k._build_tools_prompt_block()
    agent(k, ("write_file", {"path": "ash.py", "content": t.text("ash", 7)}))
    t.save(k, "birch", 8)
    k.stored.clear()  # type: ignore[attr-defined]
    t.ask(k)
    assert k.stored and {b["chat_prefix_system"] for b in k.stored} == {STUDIO_SYS_PROMPT}  # type: ignore[attr-defined]
    heard = said(k.sent[-1], "system", "user", "assistant")  # type: ignore[attr-defined]
    assert not [w for w in (*ORDERS, *TOOLS) if w in heard]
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
    assert all(AGENT_FRONT.count(w) == 1 and w not in first[0] for w in TOOLS)  # they stand in front of the files, once
    assert all(f'"name": "{n}"' in AGENT_FRONT for n in names) and "edit_file" in names  # a tool that is only declared is not seen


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


HOUSE = re.compile(r"\bT[0-3]\b|&mut|&T\b|virtual.memory|KVB2|KV-GRAPHRAG|\bKV bus\b|Hot Dock", re.I)


def test_the_message_says_who_and_where_and_nothing_else() -> None:
    """With a warning about what is not in the files one model thought more than twice as long before an open answer, and no more
    answers were right. Another text here stores all files once more for everybody: measure first."""
    assert not HOUSE.search(STUDIO_SYS_PROMPT) and len(STUDIO_SYS_PROMPT) < 200
    assert "files below" in STUDIO_SYS_PROMPT and "code" not in STUDIO_SYS_PROMPT  # not everybody writes code
    assert not re.search(r"\bnever\b|\bnot\b|make up|fabricate", STUDIO_SYS_PROMPT)


def test_no_word_of_the_house_is_left_without_its_explanation(k: StudioKernel) -> None:
    """What T1 meant stood in the old message only."""
    t.ask(k)
    chat = k.sent[-1]  # type: ignore[attr-defined]
    k.evict_brick("birch.py")
    requests = [chat, *agent(k, ("write_file", {"path": "ash.py", "content": t.text("ash", 7)}), ("read_file", {"path": "ash.py"}), ("read_file", {"path": "cedar.py"}), ("run_command", {"command": "true"}))]
    table = said(chat, "user")
    assert "### LIVE MEMORY TABLE: WHAT IS LOADED NOW\nIN FRONT OF YOU: " in table and "ash.py, " in table and " tokens)" in table
    k.cockpit_actions = SimpleNamespace(registry=SimpleNamespace(has_a_list=lambda: True))  # type: ignore[attr-defined]  # a project with a work list
    tools = k._build_tools_prompt_block()
    assert "cockpit.mount_l0_brick" in tools
    for text in (tools, *(said(r, "system", "user", "assistant", "tool") for r in requests)):
        lines = [ln for ln in text.splitlines() if HOUSE.search(ln)]
        assert not [ln for ln in lines if "cockpit.mount_l0_brick" not in ln], lines[:3]
        assert all("T1 = among the files, T2 = last" in ln for ln in lines)


def test_the_agents_texts_hold_none_of_them_either() -> None:
    """Some are only sent now and then: a group of files, the outputs of commands after a new start."""
    import ast

    from kvlink.studio import agent_policy

    tree = ast.parse(Path(agent_policy.__file__).read_text(encoding="utf-8"))
    said_nowhere = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr)}  # what describes the code
    texts = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in said_nowhere]
    assert not [w for w in texts if HOUSE.search(w) and not re.fullmatch(r"T[0-4]|W0", w)]


def test_the_terminal_chat_has_the_same_message() -> None:
    """`kvdeck chat` has one loop for questions and work, and its list of tools stands behind the files."""
    import inspect

    from kvlink.os_core.runtime import KVOSRuntime

    assert inspect.signature(KVOSRuntime.__init__).parameters["system_prompt"].default == STUDIO_SYS_PROMPT

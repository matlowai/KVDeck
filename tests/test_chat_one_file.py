"""With one loaded file the chat's request begins as with two: slot 0 opens the message and holds Studio's system text.

CPU only, the real kernel, with a pretended server that keeps the text and the front of every brick. `reads` puts together what
the model would read, by the rule of the real server: the system text and the opening of the message stand before the front, so
they are part of a brick only when it has no front; and behind bricks a system message is left out.
"""
from __future__ import annotations

import pytest

from kvlink.studio.kernel import STUDIO_SYS_PROMPT

from test_agent_one_file import Server, ask as ask_agent, k, load  # noqa: F401  (k is a fixture)

OPEN = "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n"
OWN = "Answer in Dutch, in one line."


def reads(k, sent: dict) -> str:
    messages = list(sent["messages"])
    if not sent["bricks"]:
        return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    while messages[0]["role"] == "system":
        messages.pop(0)
    bricks = [("" if k.adapter.made[i][0] else OPEN.format(k.adapter.stored[i]["system_prompt"])) + k.adapter.made[i][1] for i in sent["bricks"]]
    return "".join(bricks) + messages[0]["content"]


def ask(k, question: str = "What is it?", **options) -> dict:
    k.adapter.sent = []
    events = list(k.stream_chat(question, **{"enable_tools": False, **options}))
    assert not [p for e, p in events if e == "error"]
    return k.adapter.sent[-1]


def begins_well(k, sent: dict) -> bool:
    text = reads(k, sent)
    return text.startswith(OPEN.format(STUDIO_SYS_PROMPT)) and text.count("<|im_start|>") == 2


def loaded(k) -> dict[str, str]:
    return {b["file"]: b["id"] for b in k.active_bricks if b.get("file")}


@pytest.mark.parametrize("sizes", [{"a": 1_000}, {"a": 20}, {"a": 60_000}, {"a": 1_000, "b": 1_000}, {"a": 20, "b": 20}], ids=str)
def test_the_model_reads_the_system_text_and_every_file_once(k, sizes) -> None:
    load(k, **sizes)
    sent = ask(k)
    assert len(sent["bricks"]) == (1 if sizes == {"a": 20, "b": 20} else 1 + len(sizes))  # a short text is a brick only when it is alone
    assert begins_well(k, sent)
    assert [reads(k, sent).count(f"END-{stem}.py") for stem in sizes] == [1] * len(sizes)


@pytest.mark.parametrize("beside", [0, 1, 3])
def test_one_file_costs_one_brick_more_and_only_once(k, beside) -> None:
    for i in range(beside):
        (k.workspace_root / f"n{i}.py").write_text(f"def beside_{i}(): pass\n")
    load(k, a=1_000)
    first = ask(k)
    assert len(first["bricks"]) == 2
    front, _ = k.adapter.made[first["bricks"][1]]
    assert front == k.adapter.made[first["bricks"][0]][1]  # the file stands behind the very text that is in slot 0
    assert ("beside_0" in front) == bool(beside)
    k.adapter.compiled.clear()
    assert ask(k, "And now?")["bricks"] == first["bricks"] and k.adapter.compiled == []


@pytest.mark.parametrize("alone", [True, False])
def test_a_second_file_compiles_only_itself_and_brings_the_map(k, alone) -> None:
    if not alone:
        (k.workspace_root / "b.py").write_text("later = 1\n")
    load(k, a=1_000)
    one = ask(k)["bricks"]
    k.adapter.compiled.clear()
    load(k, b=1_000)
    sent = ask(k)
    assert sent["bricks"][1] == one[1] and sent["bricks"][2] not in one
    assert ("t0_repo_anchor" in k.adapter.compiled) == alone and loaded(k)["a.py"] not in k.adapter.compiled
    names = k.adapter.made[sent["bricks"][0]][1]
    assert "WORKSPACE NAMES" in names and "## a.py" in names and "## b.py" in names


def test_back_to_one_file_and_to_none(k) -> None:
    load(k, a=1_000, b=1_000)
    two = ask(k)["bricks"]
    k.evict_brick(loaded(k)["b.py"])
    assert ask(k)["bricks"] == two[:2]
    k.evict_brick(loaded(k)["a.py"])
    sent = ask(k)
    assert sent["bricks"] == [] and k.active_bricks == [] and "END-a.py" not in reads(k, sent)


def test_the_persons_own_instructions_reach_the_model_once(k) -> None:
    assert reads(k, ask(k, system_prompt_override=OWN)).count(OWN) == 1
    load(k, a=1_000)
    plain, own = ask(k, ephemeral=True), ask(k, ephemeral=True, system_prompt_override=OWN)
    assert begins_well(k, own) and reads(k, own).count(OWN) == 1 and OWN not in reads(k, plain)
    assert [m["role"] for m in own["messages"]] == ["user"] and own["messages"][0]["content"].endswith(plain["messages"][0]["content"])
    assert "Soul" not in reads(k, plain) and "01_soul" in reads(k, ask(k, soul_preset="strict_systems_engineer"))


def test_with_two_files_they_reach_the_model_too(k) -> None:
    load(k, a=1_000, b=1_000)
    plain, own = ask(k, ephemeral=True), ask(k, ephemeral=True, system_prompt_override=OWN)
    assert reads(k, own).count(OWN) == 1 and OWN not in reads(k, plain) and [m["role"] for m in own["messages"]] == ["user"]


def test_a_tool_result_alone_has_slot_0_too(k) -> None:
    (k.workspace_root / "a.py").write_text("answer = 41\n" * 200)
    k.adapter.steps = [("read_workspace_file", {"path": "a.py"})]
    sent = ask(k, enable_tools=True)
    assert len(k.adapter.sent) == 2 and k.adapter.sent[0]["bricks"] == [] and "answer = 41" in reads(k, sent)
    assert begins_well(k, sent)


def test_working_notes_alone_have_slot_0_too(k) -> None:
    k.update_working_memory([{"op": "add", "section": "verified_facts", "text": "the river is wide"}])
    sent = ask(k)
    assert begins_well(k, sent) and "the river is wide" in reads(k, sent)


def test_a_server_that_refuses_slot_0_still_gets_the_file(k) -> None:
    load(k, a=1_000)
    k.adapter.refuse = ("t0_repo_anchor",)
    sent = ask(k)
    assert reads(k, sent).count("END-a.py") == 1 and len(sent["bricks"]) == 1
    k.adapter.refuse = ()
    assert begins_well(k, ask(k))


def test_a_server_without_bricks_gets_no_slot_0(k, monkeypatch) -> None:
    monkeypatch.setattr(Server, "supports_kv_bricks", False)
    load(k, a=1_000)
    sent = ask(k, system_prompt_override=OWN)
    assert [b["tier"] for b in k.active_bricks if b["tier"] == "T0"] == []
    assert sent["messages"][0] == {"role": "system", "content": OWN}


def test_a_hidden_neighbour_is_not_named(k) -> None:
    load(k, a=1_000)
    (k.workspace_root / "secret.py").write_text("def hush(): pass\n")
    ask(k)
    k.update_guardrails_policy(
        {**k.guardrails.get_policy(), "locked_paths": ["secret.py"]}, headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human",
    )
    sent = ask(k)
    assert begins_well(k, sent) and "secret" not in reads(k, sent) and "hush" not in reads(k, sent)


def test_chat_and_agent_in_turn(k) -> None:
    load(k, a=1_000)
    assert begins_well(k, ask(k))
    ask_agent(k)  # asserts that the agent has its own system text and the tools in slot 0
    sent = ask(k)
    assert len(sent["bricks"]) == 2 and reads(k, sent).startswith("<|im_start|>system\n") and reads(k, sent).count("END-a.py") == 1

"""Two things a model server did in a real trial, replayed: it failed before the first word, and it swapped a message in.

The bytes of the failed answer and the reply to the message are the server's own. No network, no GPU.
"""
from __future__ import annotations

import json
from typing import Any

import pytest

from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.cloud_models import BrokeOff

from test_agent_native_tools import _Reply, say

FAILED = [b'data: {"error":{"type":"server_error","message":"model worker closed without a terminal completion","param":null,"code":"server_error"}}\n', b"\n"]
SWAPPED = {"results": [
    {"agent_id": "MINE", "status": "hotswapped", "paused_at_consumed_tokens": 2849, "paused_at_generated_tokens": 180, "new_checkpoint_id": "kvlink-cp-66700",
     "new_consumed_tokens": 2849, "injected_tokens": 5, "excised_pages": 0, "shared_pages_reused": 44, "allocated_pages": 0, "hotswap_ms": 79.532291}], "total_ms": 79.564189}


def part(**delta: Any) -> bytes:
    return b"data: " + json.dumps({"choices": [{"index": 0, "delta": delta, "finish_reason": None}]}).encode() + b"\n"


def ask(replies: list[list[bytes]], monkeypatch: pytest.MonkeyPatch) -> tuple[HeliosAdapter, list[dict[str, Any]], Any]:
    ad, sent, left = HeliosAdapter(base_url="http://127.0.0.1:9"), [], list(replies)

    def take(req: Any, timeout_s: float) -> _Reply:
        sent.append(json.loads(req.data))
        return _Reply(left.pop(0))

    monkeypatch.setattr(ad, "_open_stream", take)
    return ad, sent, ad.stream_completion("m", [{"role": "user", "content": "hi"}])


def test_an_answer_that_failed_before_its_first_word_is_asked_once_more(monkeypatch: pytest.MonkeyPatch) -> None:
    _, sent, events = ask([FAILED, say("Four.")], monkeypatch)
    assert "".join(e["delta"] for e in events if e["type"] == "content") == "Four."
    assert len(sent) == 2 and sent[0] == sent[1]


@pytest.mark.parametrize("first, asked", [
    ([part(reasoning_content="Let me"), *FAILED], 1),  # the person has read something: it is said
    ([part(content="It is"), *FAILED], 1),
    (FAILED, 2),  # and again: it is said
    ([FAILED[0].replace(b'"code":"server_error"', b'"code":"capacity_exhausted"')], 1),
])
def test_every_other_failure_is_told(first: list[bytes], asked: int, monkeypatch: pytest.MonkeyPatch) -> None:
    _, sent, events = ask([first, FAILED], monkeypatch)
    with pytest.raises(BrokeOff, match="broke off"):
        list(events)
    assert len(sent) == asked


@pytest.fixture()
def studio(tmp_path, monkeypatch):
    from kvlink.studio.kernel import CallerView, StudioKernel

    (tmp_path / "ws").mkdir()
    k = StudioKernel(tmp_path / "ws", adapter=HeliosAdapter(base_url="http://127.0.0.1:9"), state_dir=tmp_path / "state")
    sent: list[dict[str, Any]] = []

    def steer(slots: list[dict[str, Any]]) -> tuple[int, dict[str, Any]]:
        monkeypatch.setattr(k.adapter, "_get_json", lambda path, timeout=0: (200, {"active": slots}))
        monkeypatch.setattr(k.adapter, "_post", lambda path, body, timeout=0: (sent.append(body), (200, SWAPPED))[1])
        token = k.get_sigkv_active(view=CallerView(principal="human", view_id="human"))["confirm_token"]
        return k.sigkv_hotswap({"confirm_token": token, "all": True, "inject_text": "Set it in the north."})

    yield k, steer, sent
    k.time_machine.close()


def slot(name: str, generated: int, thinking: bool = True) -> dict[str, Any]:
    return {"agent_id": name, "slot": 0, "phase": "Decode", "generated_tokens": generated, "thinking_open": thinking}


def test_a_message_reaches_only_the_answers_of_this_studio(studio) -> None:
    k, steer, sent = studio
    with k.adapter._running("MINE"):
        code, said = steer([slot("slot-0", 0), slot("MINE", 180), slot("slot-5", 144), slot("slot-6", 20, thinking=False)])
    assert code == 200 and said["ok"], said  # the server's own word for "done" is not taken for a failure
    assert [(b["agent_ids"], b["all"]) for b in sent] == [(["MINE"], False)]


def test_an_answer_that_has_not_begun_is_left_alone(studio) -> None:
    k, steer, sent = studio
    with k.adapter._running("MINE"):
        assert steer([slot("MINE", 0), slot("slot-1", 50)])[0] == 409
    code, said = steer([slot("slot-1", 50)])
    assert code == 409 and "No answer is running" in said["error"] and sent == []


def test_the_name_goes_with_the_question_and_ends_with_the_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    ad, sent, events = ask([say("Four.")], monkeypatch)
    next(events)
    assert ad.own_answers() == {sent[0]["kvlink_agent_id"]}
    list(events)
    assert ad.own_answers() == set()


@pytest.mark.parametrize("inside, why", [
    ("<parameter=path>\na.py\n</parameter>\n<parameter=path>\nb.py\n</parameter>", "written twice"),
    ("<parameter=>\na.py\n</parameter>", "no name"),
])
def test_a_call_with_a_doubled_or_nameless_parameter_never_runs(inside: str, why: str) -> None:
    from kvlink.studio.agent_policy import parse_coding_tool_calls

    calls, errors = parse_coding_tool_calls(f"I read.\n<tool_call>\n<function=read_file>\n{inside}\n</function>\n</tool_call>")
    assert calls == [] and len(errors) == 1 and why in errors[0]
    # the same words inside a value are a value
    text = "<parameter=>\n"
    calls, errors = parse_coding_tool_calls(f"<tool_call>\n<function=write_file>\n<parameter=content>\n{text}</parameter>\n</function>\n</tool_call>")
    assert errors == [] and calls[0]["arguments"] == {"content": "<parameter=>"}

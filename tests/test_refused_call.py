"""The server refuses a tool call that the model wrote badly: the run goes on, nothing of the call runs, and other errors stay errors.

The stream is one that Flare really sent (a parameter twice), replayed through the real adapters. No network, no GPU.
"""
from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from kvlink.os_core.runtime import KVOSRuntime
from kvlink.studio.adapters import HeliosAdapter, OpenAIFallbackAdapter
from kvlink.studio.agent_policy import CodingAgentRunner
from kvlink.studio.kernel import StudioKernel

from test_agent_native_tools import _Reply, native, say

TWICE = "tool parameter names must be nonempty and unique"
EDIT = {"path": "words.py", "old_text": "A = 1", "new_text": "A = 2"}


def broken(said: str = TWICE, *deltas: dict[str, Any], code: str = "server_error", kind: str = "server_error") -> list[bytes]:
    """An answer that ends with an error event: no reason for the end, no usage, no [DONE]."""
    rows: list[dict[str, Any]] = [{"choices": [{"index": 0, "delta": d, "finish_reason": None, "token_ids": [27]}], "usage": None} for d in ({"role": "assistant", "content": ""}, *deltas, {})]
    rows.append({"error": {"type": kind, "message": said, "param": None, "code": code}})
    return [b"data: " + json.dumps(r).encode() + b"\n" for r in rows]


HALF = {"tool_calls": [{"index": 0, "id": "c1", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps(EDIT)}}]}


def answers(adapter: Any, replies: list[list[bytes]], monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    sent: list[dict[str, Any]] = []
    left = list(replies)

    def take(req: Any, timeout: float = 0) -> _Reply:
        sent.append(json.loads(req.data))
        return _Reply(left.pop(0))

    monkeypatch.setattr("kvlink.studio.adapters.urllib.request.urlopen", take)
    monkeypatch.setattr(HeliosAdapter, "_open_stream", lambda self, req, timeout_s: take(req))
    return sent


@pytest.fixture(params=["kv_os", "legacy"])
def studio(request, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / "ws").mkdir()
    words = tmp_path / "ws" / "words.py"
    words.write_text("A = 1\n")
    k = StudioKernel(workspace_root=tmp_path / "ws", adapter=OpenAIFallbackAdapter(base_url="http://unused.invalid", default_model="m", max_model_len=1_048_576),
                     state_dir=tmp_path / "state")

    def run(replies: list[list[bytes]], **how: Any):
        sent = answers(k.adapter, replies, monkeypatch)
        events = list(CodingAgentRunner(k, mode=request.param, model_id="m", auto_approve_writes=True, **how).run("Set A to 2 in words.py"))
        return events[-1][1], sent, events

    yield run, words
    k.time_machine.close()


def test_the_run_goes_on(studio) -> None:
    run, words = studio
    done, sent, events = run([broken(TWICE, {"content": "I look first."}), native("edit_file", EDIT), say("A is now 2.")])
    assert done["ok"] and done["failure_reason"] == "" and words.read_text() == "A = 2\n" and done["final_text"] == "A is now 2."
    told = str(sent[1]["messages"][-1]["content"])
    assert sent[1]["messages"][-1]["role"] == "user" and TWICE in told and "nothing in that reply ran" in told and len(told) < 300
    assert "I look first." in json.dumps(sent[1]["messages"])  # what it wrote before stays
    assert [d["will_retry"] for e, d in events if e == "tool_parse_error"] == [True]


def test_nothing_of_the_broken_reply_runs(studio) -> None:
    """Also not a call that was whole before the broken one."""
    run, words = studio
    done, _, events = run([broken("incomplete emitted tool call", HALF), say("I leave it.")])
    assert done["ok"] and words.read_text() == "A = 1\n" and not [e for e, _ in events if e == "tool_call"] and done["tool_events"] == []


def test_the_third_in_a_row_ends_it(studio) -> None:
    run, words = studio
    done, sent, events = run([broken(), broken(), broken(TWICE, {"content": "Now again."})])
    assert len(sent) == 3 and not done["ok"] and done["failure_reason"] == "refused_tool_call" and not done["max_rounds_reached"]
    assert done["final_text"].startswith("Now again.\n\nI stopped before finishing") and "three times in a row" in done["final_text"]
    assert [d["will_retry"] for e, d in events if e == "tool_parse_error"] == [True, True, False]


def test_a_good_call_between_them_counts_anew(studio) -> None:
    run, _ = studio
    look = native("read_file", {"path": "words.py"})
    done, _, _ = run([broken(), broken(), look, broken(), broken(), native("edit_file", EDIT), say("Done.")])
    assert done["ok"]


def test_no_rounds_left(studio) -> None:
    run, _ = studio
    done, _, _ = run([broken()], max_rounds=1)
    assert not done["ok"] and "could not read. That call" in done["final_text"]


@pytest.mark.parametrize("error", [
    {"said": "admission capacity exhausted", "code": "capacity_exhausted"},
    {"said": TWICE, "code": "execution_capacity_exceeded"},
    {"said": TWICE, "kind": "invalid_request_error", "code": "invalid_request"},
    {"said": "tool parsing is not configured"},
    {"said": f"worker failed: {TWICE}"},
    {"said": "output presentation is finished"},
])
def test_other_errors_are_not_the_models(studio, error: dict[str, str]) -> None:
    run, _ = studio
    done, sent, events = run([broken(**error)])
    assert len(sent) == 1 and not done["ok"] and not [e for e, _ in events if e == "tool_parse_error"]


def test_a_refusal_before_the_stream_is_an_error(studio, monkeypatch) -> None:
    """The same words with a status of their own are no answer of a model."""
    run, _ = studio

    def no(lines: Any) -> Any:
        raise urllib.error.HTTPError("http://unused.invalid", 500, TWICE, {}, io.BytesIO(b""))  # type: ignore[arg-type]

    monkeypatch.setattr(__name__ + "._Reply", no)
    with pytest.raises(urllib.error.HTTPError):
        run([broken()])


@pytest.mark.parametrize("new", [
    lambda: HeliosAdapter(base_url="http://unused.invalid"),
    lambda: OpenAIFallbackAdapter(base_url="http://unused.invalid", default_model="m", max_model_len=1_048_576),
])
def test_what_the_adapter_says(new, monkeypatch) -> None:
    adapter = new()
    answers(adapter, [broken(TWICE, HALF), native("read_file", {"path": "a"})], monkeypatch)
    ask = lambda: list(adapter.stream_completion(model_id="m", messages=[{"role": "user", "content": "x"}]))  # noqa: E731
    one, two = ask(), ask()
    assert one[-1]["refused_call"] == TWICE and not [e for e in one if e["type"] == "tool_calls"]
    assert "refused_call" not in two[-1] and [e for e in two if e["type"] == "tool_calls"]


@pytest.mark.parametrize("said, whose", [
    ("tool call exceeds the 1 MiB parser bound", True), ("tool call name exceeds 1 MiB limit", True), ("tool call arguments exceed 1 MiB limit", True),
    ("tool arguments exceed the 8 MiB response bound", True), ("DeepSeek tool call exceeds the 1 MiB buffer bound", True),
    ("tool arguments are not valid JSON: EOF while parsing\nan object", True), ("ATEM parameter names must be nonempty and unique", True),
    ("invalid tool parameter type declaration", False), ("cannot mix worker-decoded protocol pieces with token decoding", False), ("", False),
])
def test_whose_mistake_it_is(said: str, whose: bool) -> None:
    from kvlink.refused_call import refused_call

    assert bool(refused_call({"error": {"type": "server_error", "code": "server_error", "message": said}})) is whose
    assert refused_call({"error": said}) is None


# --- the terminal ---


@pytest.fixture()
def terminal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / "words.py").write_text("A = 1\n")
    rt: Any = KVOSRuntime(tmp_path, OpenAIFallbackAdapter(base_url="http://unused.invalid", default_model="m", max_model_len=1_048_576), offline=True, enable_time_machine=False)

    def run(replies: list[list[bytes]], **how: Any):
        sent = answers(rt.adapter, replies, monkeypatch)
        return rt.agent_loop.run_to_completion("Set A to 2 in words.py", **how), sent

    yield run, tmp_path / "words.py"
    rt.close()


CHANGE = native("edit", EDIT)


def test_the_terminal_goes_on(terminal) -> None:
    run, words = terminal
    done, sent = run([broken(TWICE, {"content": "I look first."}, HALF), CHANGE, say("A is now 2.")])
    assert done["ok"] and done["final_text"] == "A is now 2." and words.read_text() == "A = 2\n"
    told = json.dumps(sent[1]["messages"])
    assert TWICE in told and "I look first." in told and "nothing in that reply ran" in told


def test_the_terminal_stops_at_the_third(terminal) -> None:
    run, words = terminal
    done, sent = run([broken(TWICE, HALF)] * 3)
    assert len(sent) == 3 and not done["ok"] and not done["max_rounds_reached"] and words.read_text() == "A = 1\n"
    assert "three times in a row" in done["final_text"]
    assert done["final_text"] in "".join(e.get("delta", "") for e in done["events"] if e["type"] == "content")  # the person reads it

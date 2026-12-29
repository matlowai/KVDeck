"""After an answer of the coding agent the server reads the beginning of the next question, once, and a question ends it.

No network, no GPU: the real kernel and the real client against a pretended server on this computer."""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Iterator

import pytest

from kvlink import kept_start
from kvlink.studio import brick_fronts as bf
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.read_ahead import ENDS
from kvlink.studio.second_reader import SecondReader

from test_hidden_from_models import page, rule
from test_on_save import until
from test_os_brick_fronts import serve  # noqa: F401

ROOM = {"flare_total_kv_pages": 100_000, "flare_free_kv_pages": 90_000, "flare_kv_page_tokens": 64, "flare_active_requests": 0, "flare_pending_requests": 0,
        "flare_free_request_slots": 8}


@pytest.fixture()
def k(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, serve: Any) -> Iterator[StudioKernel]:  # noqa: F811
    monkeypatch.setattr(kept_start, "WORTH_KEEPING", 1)  # the projects here are small
    monkeypatch.setattr(bf, "REPAIR_SECONDS", 0.05)
    monkeypatch.setattr(bf, "IDLE_SECONDS", 0.2)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    ws = tmp_path / "ws"
    ws.mkdir()
    for name in ("one.md", "two.md", "three.md"):
        (ws / name).write_text(page(name))
    engine, url = serve()
    made = StudioKernel(ws, adapter=HeliosAdapter(url), state_dir=tmp_path / "state",
                        guardrails=GuardrailsEngine(ws, audit_path=tmp_path / "a.jsonl", floor_path=tmp_path / "none.json"))
    made.engine, made.said = engine, dict(ROOM)  # type: ignore[attr-defined]
    monkeypatch.setattr(made.adapter, "metrics", lambda: dict(made.said))  # type: ignore[attr-defined]
    engine.gate = threading.Event()
    engine.gate.set()
    old = engine.refusal

    def refusal(body: dict) -> str:
        if ahead(body):
            engine.gate.wait(10)
        return old(body)

    monkeypatch.setattr(engine, "refusal", refusal)
    made.mount_file("one.md")
    yield made
    engine.gate.set()
    made.close()


def ahead(body: dict) -> bool:
    return body["messages"][-1]["content"].endswith(ENDS)


def run(k: StudioKernel, text: str, *calls: tuple[str, dict]) -> list[dict]:
    """The requests of one run of the agent."""
    n = len(k.engine.chats)
    k.engine.script = [[c] for c in calls]
    out = list(k.run_coding_agent_turn(text, auto_approve_writes=True, auto_approve_commands=True, context_mode="kv_os"))
    assert out[-1][0] == "done" and not [p for e, p in out if e == "error"]
    return [c for c in k.engine.chats[n:] if not ahead(c)]


def reads(k: StudioKernel) -> list[dict]:
    """The first request of each reading. The second one, with the other end, is looked at in one test."""
    return [c for c in k.engine.chats if c["messages"][-1]["content"].endswith(ENDS[0])]


def rests(k: StudioKernel) -> None:
    """The storing after the last answer is over, and nothing more comes."""
    assert until(lambda: not k._to_store and not k.in_the_way())
    n, end = -1, time.monotonic() + 10
    while n != len(k.engine.requests):
        assert time.monotonic() < end, "the server is asked again and again"
        n = len(k.engine.requests)
        time.sleep(0.4)  # longer than the quiet time of this file


READ_TWO = ("read_file", {"path": "two.md"})


def test_the_next_question_begins_with_what_was_read(k) -> None:
    run(k, "What is in two.md?", READ_TWO)
    assert until(lambda: reads(k))
    rests(k)
    (read,), (asked, *_) = reads(k), run(k, "And in short?")
    text, (place,) = asked["messages"][-1]["content"], asked["message_boundaries"]
    same = read["messages"][-1]["content"].removesuffix(ENDS[0])
    assert text.startswith(same) and len(k.engine.ids(same)) == place == read["message_boundaries"][0] and "two.md" in same
    for key in ("kvlink_brick_ids", "kvlink_compose_mode", "kvlink_tail_only", "tools", "model", "max_tokens", "force_boundary_snapshots"):
        assert read.get(key) == asked.get(key), key
    assert len(read["kvlink_brick_ids"]) == 3 and "What is in two.md?" not in same  # the map of names and two files. Nothing of the talk goes along


def test_a_second_request_uses_the_place_once(k) -> None:
    """Else a server full of kept places lets go of this one first."""
    run(k, "First?", READ_TWO)
    rests(k)
    first, second = [c for c in k.engine.chats if ahead(c)]
    one, two = (c["messages"][-1]["content"] for c in (first, second))
    assert one.removesuffix(ENDS[0]) == two.removesuffix(ENDS[1]) and one != two and k.engine.ids(ENDS[0]) != k.engine.ids(ENDS[1])
    assert {**first, "messages": 0, "kvlink_agent_id": 0} == {**second, "messages": 0, "kvlink_agent_id": 0}


def test_once_for_an_answer(k) -> None:
    run(k, "First?")
    rests(k)
    assert len(reads(k)) == 1
    run(k, "Second?")
    run(k, "Third?", READ_TWO)
    rests(k)
    assert len(reads(k)) in (2, 3) and "two.md" in reads(k)[-1]["messages"][-1]["content"]  # the third may come before anything is read for it


@pytest.mark.parametrize("said", [{"flare_pending_requests": 1}, {"flare_free_request_slots": 0}, {"flare_free_kv_pages": 20}, None])
def test_not_when_somebody_waits_or_the_card_is_full(k, monkeypatch, said) -> None:
    old = k.read_ahead.go

    def go() -> None:  # the storing waits by itself for such a server, so it becomes one when the files are stored
        k.said = {**ROOM, **said} if said else {}  # {}: a server that does not say how much room it has is left alone
        old()
        k.said = dict(ROOM)

    monkeypatch.setattr(k.read_ahead, "go", go)
    run(k, "First?", READ_TWO)
    rests(k)
    assert not reads(k)  # and it does not come later either


def test_a_question_ends_it_at_once(k) -> None:
    k.engine.gate.clear()
    run(k, "First?", READ_TWO)
    assert until(lambda: reads(k))
    line = k.read_ahead._reads
    assert isinstance(line, SecondReader) and line.state == "running"
    began = time.monotonic()
    assert run(k, "Second?")  # answered although the server still holds the other
    assert time.monotonic() - began < 5 and until(lambda: line.state == "ended", 2)
    assert not [c for c in k.engine.chats if c["messages"][-1]["content"].endswith(ENDS[1])]  # its second request does not go out any more


def test_a_question_that_comes_while_it_is_put_together(k, monkeypatch) -> None:
    from kvlink.studio.agent_policy import CodingAgentRunner

    inside, go_on, old = threading.Event(), threading.Event(), CodingAgentRunner.next_question

    def slow(self: Any) -> Any:
        begins = old(self)
        inside.set()
        assert go_on.wait(10)
        return begins

    monkeypatch.setattr(CodingAgentRunner, "next_question", slow)
    run(k, "First?")
    assert inside.wait(5)
    k.read_ahead.stop()  # what a question does first
    go_on.set()
    rests(k)
    assert not reads(k)


def test_the_page_s_chat_ends_it_too(k) -> None:
    k.engine.gate.clear()
    run(k, "First?")
    assert until(lambda: reads(k))
    line = k.read_ahead._reads
    list(k.stream_chat("How are you?", enable_tools=False, context_mode="kv_os"))
    assert until(lambda: line.state == "ended", 2)


def test_a_file_that_changes_afterwards_is_not_answered_from_its_old_text(k) -> None:
    run(k, "First?", READ_TWO)
    rests(k)
    old = reads(k)[-1]["kvlink_brick_ids"]
    (k.workspace_root / "two.md").write_text(page("two.md").replace("two.md-TEXT", "two.md-NEWER"))
    asked = run(k, "Second?")[0]
    text = "".join(t for _, t in k.engine.joined) + asked["messages"][-1]["content"]
    assert asked["kvlink_brick_ids"] != old and "two.md-NEWER" in text and "two.md-TEXT" not in text


def test_a_file_that_is_hidden_does_not_go_along(k, monkeypatch) -> None:
    old = k.read_ahead.go

    def go() -> None:
        rule(k, deny_paths=["two.md"])  # after it was stored, and before anything is read ahead
        old()

    monkeypatch.setattr(k.read_ahead, "go", go)
    assert "two.md" in str(run(k, "First?", READ_TWO))
    rests(k)
    assert reads(k)
    for read in reads(k):
        stored = [k.engine.held.get(i) for i in read["kvlink_brick_ids"]]
        assert "two.md" not in read["messages"][-1]["content"] and not any("two.md-TEXT" in t for _, t in filter(None, stored))


def test_an_error_in_it_changes_nothing_else(k, monkeypatch) -> None:
    from kvlink.studio.agent_policy import CodingAgentRunner

    seen: list[Any] = []

    def breaks(self: Any) -> Any:
        if not seen:
            k.store_when_quiet()  # another run has ended meanwhile
        seen.append(k._to_store)
        raise RuntimeError("no")

    monkeypatch.setattr(CodingAgentRunner, "next_question", breaks)
    run(k, "First?", READ_TWO)
    assert until(lambda: seen) and seen[0] is not None
    rests(k)  # what that one has to store is stored, and nothing waits any more
    assert not reads(k) and run(k, "Second?")


def test_the_quiet_time_goes_on_meanwhile(k, monkeypatch) -> None:
    from kvlink.studio.agent_policy import CodingAgentRunner

    idle, old = [], CodingAgentRunner.next_question
    monkeypatch.setattr(CodingAgentRunner, "next_question", lambda self: idle.append(k._doing.idle) or old(self))
    run(k, "First?", READ_TWO)
    rests(k)
    assert idle == [True] and reads(k)


def test_nothing_is_left_when_studio_ends(k) -> None:
    k.engine.gate.clear()
    run(k, "First?")
    assert until(lambda: reads(k))
    line = k.read_ahead._reads
    k.close()  # the server still holds it: closing has to cut it
    assert until(lambda: line.state == "ended", 2)
    k.engine.gate.set()


def test_nothing_is_stored_for_it_in_a_conversation_with_a_limit(k, monkeypatch) -> None:
    """Joining for its view stores files anew. The question does that, and `make_room` looks before it."""
    stored, old = [], k.read_ahead.go

    def go() -> None:
        n = len(k.engine.extracts)
        old()
        stored.append(len(k.engine.extracts) - n)

    monkeypatch.setattr(k.read_ahead, "go", go)
    k.create_thread(title="B", horizon_rank=1)
    run(k, "First?", READ_TWO)
    rests(k)
    assert stored == [0] and not reads(k)

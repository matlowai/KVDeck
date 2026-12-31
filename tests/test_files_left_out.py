"""Nothing that counts as loaded is cut or left out of the coding agent's request in silence, and what the task needs goes first.

CPU only, the real kernel and agent loop, with a pretended server that keeps the text of every brick.
"""
from __future__ import annotations

import re

import pytest

from kvlink.studio import agent_policy as ap
from kvlink.studio import brick_fronts as bf
from kvlink.studio import full_card

from test_agent_one_file import Server, ask, body, k, load, names  # noqa: F401  k is the fixture
from test_brick_fronts import HOUSE


def run(k, task: str = "repair it", *steps) -> list[tuple[str, dict]]:
    k.adapter.steps, k.adapter.sent = list(steps), []
    events = list(k.run_coding_agent_turn(task, auto_approve_writes=True))
    assert not [p for e, p in events if e == "error"]
    return events


def opening(k, nth: int = 0) -> str:
    return next(m["content"] for m in k.adapter.sent[nth]["messages"] if m["role"] == "user")


def line(text: str, start: str) -> str:
    return next((row for row in text.split("\n") if row.startswith(start)), "")


def loaded(k) -> set[str]:
    return {f for b in k.active_bricks for f in ([b["file"]] if b.get("file") else b.get("members") or [])}


def there(k, name: str, nth: int = 0) -> bool:
    """The whole file is in this request, as a brick or as text."""
    sent = k.adapter.sent[nth]
    everything = "\n".join([*(m["content"] for m in sent["messages"]), *(k.adapter.stored[i]["body_text"] for i in sent["bricks"])])
    return f"MARK-{name}" in everything and f"END-{name}" in everything


def test_every_file_that_the_agent_put_aside_is_named(k) -> None:
    load(k, **{f"f{i:02d}": 5_000 for i in range(40)})
    for _ in range(4):
        run(k)
        aside = {f"f{i:02d}.py" for i in range(40)} - loaded(k)
    run(k)
    assert len(aside) == 32
    said = line(opening(k), "PUT ASIDE")
    assert all(n in said for n in aside) and "you cannot see these files now; read_file shows one again" in said


def test_a_file_whose_brick_is_lost_meanwhile_is_still_named(k) -> None:
    load(k, **{f"f{i:02d}": 5_000 for i in range(14)})
    run(k)
    gone = {f"f{i:02d}.py" for i in range(14)} - loaded(k)
    k._note_lost([])  # the server has deleted them from the computer's memory
    run(k)
    assert gone and all(n in line(opening(k), "PUT ASIDE") for n in gone)


def test_groups_that_leave_are_named_file_by_file_and_none_gets_lost(k) -> None:
    every = {f"g{i:02d}.py" for i in range(48)}
    load(k, **{f"g{i:02d}": 2_400 for i in range(48)})  # in one folder: groups only
    for _ in range(3):
        run(k)
        assert loaded(k) | {b.get("file") for b in k.vault_bricks.values()} >= every
        said = opening(k)
        assert all(there(k, n) or n in said for n in every)
    assert any(b.get("aside") for b in k.vault_bricks.values()) and not any(b.get("kind") == "crate" for b in k.vault_bricks.values())


def test_a_file_that_the_task_names_stays_and_comes_back(k) -> None:
    load(k, **{f"f{i:02d}": 5_000 for i in range(20)})
    run(k, "repair f00.py")  # the longest unused one, so the first to leave
    assert there(k, "f00.py") and "f00.py" in loaded(k)
    assert "f01.py" not in loaded(k)
    run(k, "repair f01.py")
    assert there(k, "f01.py") and "f01.py" not in line(opening(k), "PUT ASIDE")


def test_reading_one_that_was_put_aside_does_not_change_the_bricks_in_the_middle(k) -> None:
    load(k, **{f"f{i:02d}": 5_000 for i in range(20)})
    run(k)
    assert "f00.py" not in loaded(k)
    run(k, "look", ("read_file", {"path": "f00.py"}), ("list_files", {}))
    assert len({tuple(s["bricks"]) for s in k.adapter.sent}) == 1 and "f00.py" in loaded(k)  # loaded again when the run ends


def small_room(k, task: str, room: int = 12_000, high: int = 120_000) -> ap.KVOSPolicy:
    """`room`: characters for files that go as text. `high`: from so many tokens on the talk is folded."""
    policy = ap.KVOSPolicy(k, ap.CodingAgentRunner(k).policy.tool_specs)
    policy.compact_high_water, policy.n_ctx = high, policy.output_floor + high + room // 4
    policy._freeze_h_bus_mid_turn = True
    policy.start_request(task)
    return policy


def test_the_named_file_gets_its_room_first(k, monkeypatch) -> None:
    load(k, a=2_000, b=2_000, c=2_000)
    monkeypatch.setattr(k, "sync_kv", lambda **kw: {})  # nothing is joined, so all go as text
    text = small_room(k, "repair c.py").compose().messages[1]["content"]
    assert "END-c.py" in text and "a.py (" in text and "only the beginning" in text and "b.py" in line(text, "NOT_SHOWN")
    text = small_room(k, "repair it").compose().messages[1]["content"]
    assert "END-a.py" in text and "c.py" in line(text, "NOT_SHOWN")  # as before


def test_a_file_that_is_not_shown_is_not_called_mounted(k, monkeypatch) -> None:
    load(k, a=2_900, b=5_000)
    monkeypatch.setattr(k, "sync_kv", lambda **kw: {})
    policy = small_room(k, "look")
    assert "b.py" in line(policy.compose().messages[1]["content"], "NOT_SHOWN")
    brick = next(b for b in k.active_bricks if b.get("file") == "b.py")
    brick["residency"] = "VRAM_ACTIVE"  # as it is while a file waits for a new compile
    text = brick["content"]
    for i in range(3):
        policy.record_tool_outcome(
            {"name": "read_file", "arguments": {"path": "b.py"}}, {"ok": True, "path": "b.py", "content": text, "raw_text": text}, tool_call_id=f"c{i}",
        )
    said = [m["content"] for m in policy.session_tail]
    assert not any("ALREADY MOUNTED" in s for s in said) and all("MARK-b.py" in s for s in said)


def test_the_person_gets_one_line(k) -> None:
    load(k, **{f"f{i:02d}": 5_000 for i in range(20)})
    told = [p["honest_label"] for e, p in run(k, "look", ("list_files", {}), ("list_files", {})) if e == "context_relief" and p["action"] == "left_out"]
    assert told == ["f00.py, f01.py, f02.py and 1 more are not, or not whole, in front of the agent. It knows their names and can read them."]


def test_a_deck_that_fits_is_not_touched(k) -> None:
    load(k, a=5_000, b=5_000, c=5_000)
    events = run(k, "repair a.py", ("read_file", {"path": "a.py"}))
    assert not [p for e, p in events if e == "context_relief" and p["action"] == "left_out"]
    assert "PUT ASIDE" not in opening(k) and not any(b.get("aside") for b in k.vault_bricks.values())


@pytest.fixture
def waiting(k, monkeypatch):
    """Eight files that wait for a new compile, because a line that all have has changed in the first."""
    monkeypatch.setattr(bf, "REPAIR_SECONDS", 600.0)
    house = "NOTE = '" + HOUSE + "'\n"
    with k.defer_kv_sync():
        for i in range(9):
            (k.workspace_root / f"w{i}.py").write_text(house + body(f"w{i}.py", 2_600))
            k.mount_file(f"w{i}.py")
    small_room(k, "look", 30_000).compose()
    k.write_file("w0.py", (k.workspace_root / "w0.py").read_text().replace(HOUSE, "Another house. " * 14), actor="human")
    assert len(k._front_waiting) >= 5
    monkeypatch.setattr(k, "_active_coding_runners", 1)
    return len(k._front_waiting)


def test_as_many_waiting_files_are_compiled_as_are_needed(k, waiting) -> None:
    text = small_room(k, "look", 30_000).compose().messages[1]["content"]
    assert not line(text, "NOT_SHOWN") and "only the beginning" not in text
    assert 0 < len(k._front_waiting) < waiting  # not all: the rest fits as text


def test_none_is_compiled_when_the_deck_is_too_big_anyway(k, waiting) -> None:
    text = small_room(k, "look", 30_000, high=30_000).compose().messages[1]["content"]
    assert len(k._front_waiting) == waiting and line(text, "NOT_SHOWN")


def test_many_names_and_the_words_for_one() -> None:
    assert full_card.put_aside_line([f"n{i}.py" for i in range(120)]).count(".py") == 120
    assert re.search(r"n5\.py; .*; and 5 more$", full_card.put_aside_line([f"n{i}.py" for i in range(205)]))
    assert full_card.left_out_text(["a.py"]).endswith("a.py is not, or not whole, in front of the agent. It knows its name and can read it.")

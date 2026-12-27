"""A note is taken whatever the model has called its text, and a call that notes nothing says so. The forms are those of recorded calls of
real models: 96 of 159 notes had their text under another name than `text`, and were dropped while the call said ok."""
from __future__ import annotations

import io
import json
from typing import Any

import pytest

from kvlink.forgotten_notes import name_of_talk
from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.working_memory import WorkingMemoryBoard

from test_forgotten_for_both_programs import both, brick  # noqa: F401
from test_notes_of_a_forgotten_file import one_state  # noqa: F401
from test_os_brick_fronts import serve  # noqa: F401

CAT = "The cat is named Sorrel"


def texts(board: WorkingMemoryBoard, section: str = "verified_facts") -> list[str]:
    return [it["text"] for it in board.snapshot()["sections"][section]]


@pytest.mark.parametrize("op", [
    {"op": "add", "section": "verified_facts", "text": CAT},
    {"op": "add", "section": "verified_facts", "content": CAT, "tags": ["user"], "confidence": 1.0},
    {"action": "add", "board": "verified_facts", "content": CAT, "provenance": "user"},
    {"op": "add", "bucket": "verified_facts", "fact": CAT, "source": "user"},
    {"op": "add", "board": "verified_facts", "item": CAT},
    {"op": "add", "board": "verified_facts", "items": [{"fact": CAT, "source": "user message"}]},
    {"op": "add", "section": "verified_facts", "items": [{"id": "cat", "kind": "user", "text": CAT}]},
])
def test_the_text_has_many_names(op: dict[str, Any]) -> None:
    board = WorkingMemoryBoard()
    assert board.apply_ops([op])["ok"] and texts(board) == [CAT]


def test_key_and_value_are_one_note() -> None:
    board = WorkingMemoryBoard()
    board.apply_ops([{"op": "add", "field": "ruled_out", "key": "cat_name", "value": "Sorrel", "note": "said by the user"}])
    assert texts(board, "ruled_out") == ["cat_name: Sorrel"]


def test_what_could_not_be_noted_is_said() -> None:
    board = WorkingMemoryBoard()
    res = board.apply_ops([{"op": "add", "section": "verified_facts", "why": CAT}, {"op": "remove", "id": "f9"}, {"op": "pin", "id": "f1"}])
    assert not res["ok"] and res["revision"] == 0 and "Nothing was noted: op 1 (add) has no text; op 2 (remove): there is no note with the id 'f9'; op 3: there is no op 'pin'" in res["error"]
    assert '"text": "..."' in res["error"]  # how it is written right
    res = board.apply_ops([{"op": "add", "content": CAT}, {"op": "add", "why": "x"}])
    assert res["ok"] and res["not_done"] == ["op 2 (add) has no text"] and texts(board) == [CAT]
    assert not board.apply_ops([])["ok"] and "no op came" in board.apply_ops([])["error"]


def test_a_fact_that_is_no_list_is_one_note_and_not_one_for_each_letter() -> None:
    board = WorkingMemoryBoard()
    board.commit_turn_capsule(turn_index=1, turn_summary="done", keep_facts=CAT, ruled_out=[{"content": "a dog"}])  # type: ignore[arg-type]
    assert texts(board) == [CAT] and texts(board, "ruled_out") == ["a dog"]
    assert "turn_summary is empty" in board.commit_turn_capsule(turn_index=2, turn_summary="")["error"]


@pytest.mark.parametrize("where", ["studio", "chat", "agent"])
def test_the_model_reads_what_became_of_its_call(both: Any, where: str) -> None:  # noqa: F811
    """`content` is taken; a call that brings nothing comes back as an error with the right form."""
    ws, studio, chat, engine = both
    good, bad = {"ops": [{"op": "add", "section": "verified_facts", "content": CAT}]}, {"ops": [{"op": "add", "why": CAT}]}
    if where == "chat":
        engine.script = [[("kv.update_memory", good)], [("kv.update_memory", bad)], None]
        chat("Which cat?\n/notes\n")
        said = json.dumps(engine.chats[-1])
        assert "Nothing was noted: op 1 (add) has no text" in said and f"] {CAT}" in json.dumps(engine.chats[1])
        return
    k = studio()
    if where == "agent":
        call = lambda args: k.tool_registry.dispatch_unified_tool("kv.update_memory", args)  # noqa: E731
    else:
        call = lambda args: k.dispatch_tool_call("kv.update_memory", args)  # noqa: E731
    assert call(good)["ok"] and CAT in k.working_memory.render_markdown()
    res = call(bad)
    assert not res["ok"] and "Nothing was noted: op 1 (add) has no text" in res["error"]


def test_a_wish_that_cannot_be_read_is_named(both: Any) -> None:  # noqa: F811
    _, studio, _, _ = both
    res = studio().dispatch_tool_call("kv.commit_turn", {"turn_summary": "done", "brick_ops": [{"op": "retain", "brick_id": "a"}]})
    assert res["ok"] and "brick_ops was passed over" in res["result"]["not_done"][0]


@pytest.mark.parametrize("name", ["path", "dir", "subdir"])
def test_a_search_in_one_file_looks_only_there(both: Any, name: str) -> None:  # noqa: F811
    """102 of 1,856 recorded searches named the file as `path`, and got lines of the whole project."""
    _, studio, _, _ = both
    found = CodingToolbox(studio()).execute("grep_code", {"pattern": "grows", name: "a.txt"})
    assert found["files"] == ["a.txt"]


@pytest.mark.parametrize(("title", "first", "shown"), [
    ("Main Workbench", "", "New chat"), ("New Chat", " Which\nriver? ", "Which river?"), ("Rivers", "Which?", "Rivers"), ("", "x" * 60, "x" * 47 + "…"),
])
def test_a_conversation_is_called_as_on_the_page(title: str, first: str, shown: str) -> None:
    assert name_of_talk(title, first) == shown


def test_the_list_after_forget_calls_it_so_too(both: Any) -> None:  # noqa: F811
    ws, studio, chat, engine = both
    k = studio()
    k.mount_file("a.txt")
    k.mount_file("s.txt")
    k.dispatch_tool_call("kv.update_memory", {"ops": [{"op": "add", "text": "They like tea"}]})
    where = [n["where"] for n in k.forget_brick(brick(k, "s.txt"))["notes"]["stay"]]
    assert where == ["Studio: New chat"]
    k.mount_file("s.txt")
    list(k.stream_chat("Which river is it?"))
    k.close()
    shown, _ = chat("/mount s.txt\n/forget s.txt\n/notes s.txt\n")
    assert "- They like tea  (Studio: Which river is it?)" in shown and "Main Workbench" not in shown


def test_a_note_of_the_person_is_there_after_a_restart_without_an_answer(tmp_path) -> None:
    """Every change of it: written, changed, taken off. The first KVDeck is not closed, as when the computer loses its power."""
    from kvlink.studio.kernel import StudioKernel

    (tmp_path / "ws").mkdir()
    (tmp_path / "ws" / "a.py").write_text("x = 1\n")
    start = lambda: StudioKernel(workspace_root=tmp_path / "ws", state_dir=tmp_path / "state")  # noqa: E731
    kernels = [start()]
    try:
        note = kernels[0].update_working_memory([{"op": "add", "section": "verified_facts", "text": CAT}], actor="human")["added"][0]
        kernels.append(start())
        assert texts(kernels[1].working_memory) == [CAT]
        kernels[1].update_working_memory([{"op": "update", "id": note["id"], "text": "The cat is named Pip"}], actor="human")
        kernels.append(start())
        assert texts(kernels[2].working_memory) == ["The cat is named Pip"]
        kernels[2].update_working_memory([{"op": "remove", "id": note["id"]}], actor="human")
        kernels.append(start())
        assert texts(kernels[3].working_memory) == []
    finally:
        for kernel in kernels:
            kernel.close()

"""A save in the editor is over when the file is on the disk. The model server gets the new text behind it, and no question gets the old one.

CPU only. The real kernel and the real client against a pretended server that can hold a compile back."""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Iterator

import pytest

from kvlink.studio import brick_fronts as bf
from kvlink.studio.kernel import RevisionConflictError, StudioKernel

from test_answer_before_storing import change, done, in_a_thread, in_front, keep_texts, notices
from test_on_save import ask, limits, make, text, until

REST = 0.15  # seconds without a save before the storing begins; short, so that the test is


@pytest.fixture()
def k(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[StudioKernel]:
    monkeypatch.setattr(bf, "REPAIR_SECONDS", REST)
    monkeypatch.setattr(bf, "IDLE_SECONDS", 0.2)
    kernel = make(tmp_path, monkeypatch, on=False)
    keep_texts(kernel, monkeypatch)
    ask(kernel)
    kernel.server.bodies.clear()  # type: ignore[attr-defined]
    kernel.server.inside.clear()  # type: ignore[attr-defined]
    yield kernel
    kernel.server.gate.set()  # type: ignore[attr-defined]
    kernel.close()


def save(k: StudioKernel, n: int, name: str = "birch", **more: Any) -> dict[str, Any]:
    """As the page does it."""
    return k.write_file(f"{name}.py", text(name, n), **{"preserve_slot": True, "store_later": True, "own": True, **more})


def test_a_save_does_not_wait_for_the_model_server(k) -> None:
    k.server.gate.clear()
    for n in (41, 42):  # the second one comes while the first is being stored
        t, out = in_a_thread(lambda: [save(k, n)])
        t.join(3)
        assert out and out[0]["ok"] and text("birch", n) == (k.workspace_root / "birch.py").read_text()
        assert until(lambda: k.server.inside.is_set())
    k.server.gate.set()
    assert until(lambda: done(k)) and limits(k)[-1] == "42" and len(limits(k)) == 2
    ask(k)
    assert "42" in in_front(k) and "41" not in in_front(k) and len(limits(k)) == 2  # the question stored nothing
    assert notices(k) == []


def test_several_saves_in_a_row_are_stored_once(k) -> None:
    for n in (41, 42, 43):
        save(k, n)
    assert {b["residency"] for b in k.active_bricks if b.get("file")} == {"VRAM_ACTIVE"}  # else the page says that files go along as text
    assert limits(k) == [] and until(lambda: done(k)) and limits(k) == ["43"]


@pytest.mark.parametrize("storing", [False, True])
def test_a_question_meanwhile_gets_the_new_text(k, storing: bool) -> None:
    k.server.gate.clear()
    save(k, 41)
    if storing:  # else it comes before the storing has begun
        assert until(lambda: k.server.inside.is_set())
        save(k, 42)
    asked = len(k.server.joined)
    t, out = in_a_thread(ask, k)
    assert until(lambda: k._asking)
    time.sleep(2 * REST)
    assert len(k.server.joined) == asked
    k.server.gate.set()
    t.join(10)
    assert out[-1][0] == "done" and [n for n in in_front(k) if n != "10"] == ["42" if storing else "41"]


def test_a_question_in_the_middle_of_a_save_leaves_no_old_text_for_the_next(k, monkeypatch: pytest.MonkeyPatch) -> None:
    """The question has looked at the files, then the save comes. For a moment the file is on the disk and its brick still has the old text. A question
    that joins the brick then may answer from that, but the next one may not."""
    index, pages, anchor = k.index_file, k._whole_pages, k._ensure_t0_anchor_if_needed
    written, read, threads, me = threading.Event(), threading.Event(), [], threading.current_thread()

    def begins(*a: Any, **kw: Any) -> Any:  # right before the question reads the deck
        out = anchor(*a, **kw)
        if threading.current_thread() is me and k._asking and not threads:
            threads.append(in_a_thread(lambda: [save(k, 42)])[0])
            assert written.wait(5)
        return out

    def index_file(rel: str, *a: Any, **kw: Any) -> Any:  # on the disk, not in the brick
        written.set()
        assert read.wait(5)
        return index(rel, *a, **kw)

    def whole_pages(body: str, *a: Any) -> str:
        if threading.current_thread() is me and "BIRCH_LIMIT = 10" in body and written.is_set() and not read.is_set():
            read.set()  # the question has the old text in its hand, and now the save goes on
            threads[0].join(5)
        return pages(body, *a)

    monkeypatch.setattr(k, "_ensure_t0_anchor_if_needed", begins)
    monkeypatch.setattr(k, "index_file", index_file)
    monkeypatch.setattr(k, "_whole_pages", whole_pages)
    monkeypatch.setattr(bf, "REPAIR_SECONDS", 60)
    k.bus_revision += 1  # so the question joins the deck anew
    ask(k)
    assert threads and read.is_set()
    ask(k)
    assert "42" in in_front(k)


def test_undo_right_after_a_save(k) -> None:
    save(k, 41)
    assert k.undo_event()["ok"] and (k.workspace_root / "birch.py").read_text() == text("birch", 10)
    ask(k)
    assert [b["content"] for b in k.active_bricks if b.get("file") == "birch.py"] == [text("birch", 10)]
    assert "41" not in in_front(k) and len(k.server.joined[-1]) == 4 and until(lambda: done(k)) and "41" not in limits(k)


@pytest.mark.parametrize("how", ["a save", "a run of the agent"])
def test_undo_does_not_wait_for_the_model_server(k, how: str) -> None:
    if how == "a save":
        save(k, 41)
    else:
        k.server.steps = [("write_file", {"path": "birch.py", "content": text("birch", 41)})]
        list(k.run_coding_agent_turn("Go.", auto_approve_writes=True, auto_approve_commands=True, context_mode="kv_os"))
    assert until(lambda: done(k)) and "41" in limits(k)
    k.server.gate.clear()  # nothing gets stored now
    try:
        undo, out = in_a_thread(lambda: [k.undo_event() if how == "a save" else k.agent_runs.undo(next(e["run"] for e in reversed(k.undo_stack) if e.get("run")))])
        undo.join(5)
        assert out and out[0]["ok"] and (k.workspace_root / "birch.py").read_text() == text("birch", 10)
    finally:
        k.server.gate.set()
    ask(k)
    assert "41" not in in_front(k) and "10" in in_front(k)


def test_a_conflict_is_told_and_stores_nothing(k) -> None:
    known = k.read_file("birch.py")["content_hash"]
    (k.workspace_root / "birch.py").write_text(text("birch", 7))
    with pytest.raises(RevisionConflictError):
        save(k, 41, expected_hash=known)
    assert not k._to_store and limits(k) == [] and (k.workspace_root / "birch.py").read_text() == text("birch", 7)


def test_the_same_text_saved_again_is_no_step_and_is_not_stored(k) -> None:
    save(k, 41)
    assert until(lambda: done(k)) and limits(k) == ["41"]
    steps = len(k.undo_stack)
    assert save(k, 41)["ok"] and len(k.undo_stack) == steps and not k._to_store
    (k.workspace_root / "birch.py").write_text(text("birch", 7))  # another program, and nobody has looked yet
    assert save(k, 7)["ok"] and until(lambda: done(k)) and limits(k) == ["41", "7"]


def test_who_does_not_ask_for_it_waits_as_before(k) -> None:
    out = save(k, 41, store_later=False)
    assert limits(k) == ["41"] and out["mid_bus_receipt"]["file"] == "birch.py" and not k._to_store


def test_a_save_while_the_agent_works_is_in_its_next_step(k) -> None:
    list(k.run_coding_agent_turn("Look.", context_mode="kv_os"))  # the agent's first question stores the files behind its tools
    assert until(lambda: done(k)) and limits(k) == ["10", "10", "10"]
    k.server.bodies.clear()
    k.server.steps = [change(k, 42, "ash.py"), ("list_files", {})]
    steps = 0
    for event, _ in k.run_coding_agent_turn("Go.", auto_approve_writes=True, auto_approve_commands=True, context_mode="kv_os"):
        if event == "tool_result":
            steps += 1
            if steps == 1:
                save(k, 41)
            else:
                assert "41" in in_front(k)
    assert steps == 2 and until(lambda: done(k)) and sorted(limits(k)) == ["41", "42"]  # each once


@pytest.mark.parametrize("how", ["on", "all"])
def test_with_saved_files_stored_at_once_nothing_is_stored_twice(k, how: str) -> None:
    """The watcher of saved files hears of this save too."""
    k.update_studio_config({"compile_on_save": how})
    time.sleep(2 * REST)
    save(k, 41)
    assert until(lambda: done(k) and not k.on_save.waits)
    time.sleep(2 * REST)
    ask(k)
    assert limits(k) == ["41"]

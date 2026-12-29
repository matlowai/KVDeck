"""Found by a reader on December 29, 2026: quick saves and Undo during a question, a save beside a command, and words that only sound like taking back."""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from kvlink import written_calls
from kvlink.studio import coding_tools
from kvlink.studio.kernel import StudioKernel

from test_answer_before_storing import done, in_a_thread, in_front, keep_texts
from test_on_save import ask, make, text, until
from test_undo_of_a_run import call, kernel, run  # noqa: F401

A = "src/a.py"


@pytest.fixture()
def k(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[StudioKernel]:
    made = make(tmp_path, monkeypatch, on=False)
    keep_texts(made, monkeypatch)
    ask(made)
    yield made
    made.server.gate.set()  # type: ignore[attr-defined]
    made.close()


def agent(k: StudioKernel, *steps: tuple[str, dict]) -> list[Any]:
    k.server.steps = [*steps]  # type: ignore[attr-defined]
    return list(k.run_coding_agent_turn("Go.", auto_approve_writes=True, auto_approve_commands=True, context_mode="kv_os"))


@pytest.mark.parametrize("who", ["chat", "agent"])
@pytest.mark.parametrize("what", ["undo", "save"])
def test_a_question_outlives_many_quick_saves(k, monkeypatch, who: str, what: str) -> None:
    for n in range(41, 48):
        k.write_file("birch.py", text("birch", n), preserve_slot=True, own=True, store_later=True)
    real = k.adapter._post
    monkeypatch.setattr(k.adapter, "_post", lambda path, *a, **kw: (time.sleep(0.5) if path == "/v1/kv/extract" else 0, real(path, *a, **kw))[1])
    k.write_file("birch.py", text("birch", 99), preserve_slot=True, own=True, store_later=True)
    out: list[Any] = []

    def question() -> None:
        try:
            out.append(ask(k) if who == "chat" else agent(k))
        except Exception as e:
            out.append(e)

    t = threading.Thread(target=question)
    t.start()
    time.sleep(0.2)
    for i in range(7):
        k.undo_event() if what == "undo" else k.write_file("birch.py", text("birch", 200 + i), preserve_slot=True, own=True, store_later=True)
        time.sleep(0.35)
    t.join(20)
    assert isinstance(out[0], list), out
    ask(k)
    assert (k.workspace_root / "birch.py").read_text().split("\n")[0].split()[-1] in in_front(k)


@pytest.mark.parametrize("new", [("write_file", {"path": "dove.py", "content": text("dove", 5)}), ("run_command", {"command": "cp ash.py dove.py"})])
def test_undo_of_a_run_that_made_a_file_does_not_wait_either(k, new: tuple[str, dict]) -> None:
    agent(k, ("write_file", {"path": "birch.py", "content": text("birch", 41)}), new)
    assert until(lambda: done(k)) and any(b.get("file") == "dove.py" for b in k.active_bricks)
    k.server.gate.clear()
    undo, out = in_a_thread(lambda: [k.agent_runs.undo(k.agent_runs._newest())])
    undo.join(4)
    over = not undo.is_alive()
    k.server.gate.set()
    assert over and out[0]["ok"] and not (k.workspace_root / "dove.py").exists() and not any(b.get("file") == "dove.py" for b in k.active_bricks)
    ask(k)
    assert "41" not in in_front(k) and "5" not in in_front(k) and until(lambda: done(k))


@pytest.mark.parametrize("who", ["question", "quiet time"])
def test_a_save_between_the_reading_and_the_taking_over(k, monkeypatch, who: str) -> None:
    (k.workspace_root / "ash.py").write_text(text("ash", 41))  # another editor
    read, did = k.guardrails.safe_read_text, []

    def slow(name: str, *a: Any, **kw: Any) -> Any:
        out = read(name, *a, **kw)
        if str(name) == "ash.py" and not did:
            did.append(True)
            in_a_thread(lambda: [k.write_file("ash.py", text("ash", 99), preserve_slot=True, own=True, store_later=True)])[0].join(5)
        return out

    monkeypatch.setattr(k.guardrails, "safe_read_text", slow)
    ask(k) if who == "question" else k.read_saved_files({"ash.py"})
    assert did and "= 99" in next(b for b in k.active_bricks if b.get("file") == "ash.py")["content"] and "41" not in in_front(k)


def beside(kernel: StudioKernel, tmp_path: Path, first: str, then: str, person: Callable[[], Any], *more: str) -> tuple[list[Any], str]:  # noqa: F811
    """`person` does something while a command waits, and `then` is what the command does after that. The events and the last request."""
    began, go, events, asked, stream = tmp_path / "began", tmp_path / "go", [], [], kernel.adapter.stream_completion
    kernel.adapter.stream_completion = lambda *a, **kw: (asked.append(repr((a, kw))), stream(*a, **kw))[1]
    command = call("run_command", command=f"touch {began}; until [ -e {go} ]; do sleep 0.05; done; {then}")
    other = threading.Thread(target=lambda: events.extend(run(kernel, first, command, *more)))
    other.start()
    try:
        assert until(began.exists, 30)
        person()
    finally:
        go.touch()
        other.join(60)
    return events, asked[-1]


def test_the_person_and_then_the_command_changed_it(kernel, tmp_path) -> None:  # noqa: F811
    beside(kernel, tmp_path, call("read_file", path=A), f"echo '# formatted' >> {A}", lambda: kernel.write_file(A, "A = 1\nMINE = 1\n"), call("write_file", path=A, content="A = 9\n"))
    assert "MINE = 1" in (kernel.workspace_root / A).read_text()


def test_a_save_right_after_the_command(kernel, monkeypatch) -> None:  # noqa: F811
    """KVDeck still looks at what the command changed: 3 seconds after one that changed 400 files."""
    sync = coding_tools.CodingToolbox._sync_external_mutations

    def slow(self: Any, *a: Any, **kw: Any) -> Any:
        out = sync(self, *a, **kw)
        if "run_command" in a:
            kernel.write_file(A, "A = 1\nMINE = 1\n")
        return out

    monkeypatch.setattr(coding_tools.CodingToolbox, "_sync_external_mutations", slow)
    run(kernel, call("read_file", path=A), call("run_command", command="echo 'C = 3' > src/c.py"), call("write_file", path=A, content="A = 9\n"))
    assert "MINE = 1" in (kernel.workspace_root / A).read_text()


def test_undo_of_a_file_that_the_model_has_from_cat(kernel, tmp_path) -> None:  # noqa: F811
    (kernel.workspace_root / A).write_text("A = 1\n" + "".join(f"value_{i} = {i}  # the river grows by the hills\n" for i in range(12)))
    run(kernel, call("edit_file", path=A, old_text="A = 1", new_text="A = 2"))
    step = next(e for e in reversed(kernel.undo_stack) if e["revert"].get("wrote"))
    _, last = beside(kernel, tmp_path, call("run_command", command=f"cat {A}"), "true", lambda: kernel.undo_event(step["id"]))
    assert "A = 2" in last and "not by you" in last


@pytest.mark.parametrize("words", [
    "Let me take a step back and look at the whole design.", "I will undo it only if you tell me which of the two answers you mean.", "I'll undo nothing for now."])
def test_words_that_take_nothing_back(words: str) -> None:
    assert not written_calls.says_it_takes_back(words, "What do you think?")

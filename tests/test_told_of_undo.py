"""After Undo on the page the model hears that its change is not there any more, whichever way the person went. The model is played."""
from __future__ import annotations

import json
from typing import Any

import pytest

from kvlink.studio import stopping
from kvlink.studio.kernel import StudioKernel

from test_undo_of_a_run import Says, call, kernel, run, text  # noqa: F401

WHOLE, PART = "taken back what this answer changed in: ", "taken back a part of what this answer changed in: "


def edit(n: str, was: int, now: int) -> str:
    return call("edit_file", path=f"src/{n}.py", old_text=f"{n.upper()} = {was}", new_text=f"{n.upper()} = {now}")


def said(k: StudioKernel) -> str:
    return json.dumps([t["assistant"] for thread in k.threads.values() for t in stopping.as_told(thread["turns"])])


def its_run(k: StudioKernel) -> str:
    return next(str(e["run"]) for e in reversed(k.undo_stack) if e.get("run"))


def test_all_of_an_answer_and_brought_back(kernel: Any) -> None:  # noqa: F811
    run(kernel, call("read_file", path="src/a.py"), call("read_file", path="src/b.py"), edit("a", 1, 2), edit("b", 1, 2))
    assert "taken back" not in said(kernel)
    assert kernel.agent_runs.undo(its_run(kernel))["ok"] and text(kernel, "a") == "A = 1\n"
    assert WHOLE + "src/a.py, src/b.py." in said(kernel)
    assert kernel.agent_runs.again(its_run(kernel))["ok"] and text(kernel, "a") == "A = 2\n"
    assert "taken back" not in said(kernel)


def test_the_next_question_carries_it(kernel: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    run(kernel, call("read_file", path="src/a.py"), edit("a", 1, 2))
    kernel.agent_runs.undo(its_run(kernel))
    asked: list[str] = []
    monkeypatch.setattr(kernel.adapter, "stream_completion", lambda *a, **kw: (asked.append(json.dumps([a, kw], default=str)), iter([{"type": "content", "delta": "ok"}, {"type": "done", "finish_reason": "stop"}]))[1])
    list(kernel.run_coding_agent_turn(message="Is it done?", thread_id=next(iter(t for t, v in kernel.threads.items() if v["turns"]))))
    assert asked and WHOLE + "src/a.py." in asked[0]


def test_one_file_of_two(kernel: Any) -> None:  # noqa: F811
    run(kernel, call("read_file", path="src/a.py"), call("read_file", path="src/b.py"), edit("a", 1, 2), edit("b", 1, 2))
    assert kernel.agent_runs.undo_files(["src/b.py"])["ok"] and text(kernel, "a") == "A = 2\n"
    assert WHOLE + "src/b.py." in said(kernel) and "src/a.py" not in said(kernel)
    assert kernel.agent_runs.undo(its_run(kernel))["ok"]
    assert WHOLE + "src/a.py, src/b.py." in said(kernel)


def test_step_by_step(kernel: Any) -> None:  # noqa: F811
    run(kernel, call("read_file", path="src/a.py"), edit("a", 1, 2), edit("a", 2, 3))
    assert kernel.undo_event()["ok"] and text(kernel, "a") == "A = 2\n"
    assert PART + "src/a.py." in said(kernel) and WHOLE not in said(kernel)
    assert kernel.undo_event()["ok"] and text(kernel, "a") == "A = 1\n"
    assert WHOLE + "src/a.py." in said(kernel) and PART not in said(kernel)


def test_two_answers_on_one_file(kernel: Any) -> None:  # noqa: F811
    """Undo of the file takes back both, so both say it. Undo of the second leaves the first as it is."""
    run(kernel, call("read_file", path="src/a.py"), edit("a", 1, 2))
    run(kernel, call("read_file", path="src/a.py"), edit("a", 2, 3))
    assert kernel.agent_runs.undo(its_run(kernel))["ok"] and said(kernel).count(WHOLE) == 1
    assert kernel.agent_runs.again(its_run(kernel))["ok"] and said(kernel).count(WHOLE) == 0
    assert kernel.agent_runs.undo_files(["src/a.py"])["ok"] and text(kernel, "a") == "A = 1\n" and said(kernel).count(WHOLE) == 2


def test_what_the_agent_takes_back_itself_is_not_the_persons(kernel: Any) -> None:  # noqa: F811
    run(kernel, call("read_file", path="src/a.py"), edit("a", 1, 2))
    kernel._doing.by = "agent"
    try:
        assert kernel.undo_event(actor="agent")["ok"]
    finally:
        kernel._doing.by = ""
    assert "The person has taken back" not in said(kernel)


def test_taken_back_while_the_answer_was_written(kernel: Any) -> None:  # noqa: F811
    """There is no answer yet that could carry it. A file that the agent has changed again after that is not named."""
    told = kernel.agent_runs.told
    kernel.undo_stack.extend([
        {"id": "x", "label": "", "ts": 1.0, "run": "r", "kind": "file_write", "reverted": True, "revert": {"files": [], "wrote": {"src/a.py": "m", "src/b.py": "m"}}},
        {"id": "y", "label": "", "ts": 2.0, "run": "r", "kind": "file_write", "reverted": False, "revert": {"files": [], "wrote": {"src/b.py": "n"}}}])
    told.back("r", ["src/a.py", "src/b.py"])
    assert told.of_new("r") == {"run": "r", "taken_back": ["src/a.py"]} and told.of_new("r") == {"run": "r"} and told.of_new(None) == {}
    kernel.undo_stack.clear()


def test_after_a_restart(kernel: Any) -> None:  # noqa: F811
    run(kernel, call("read_file", path="src/a.py"), edit("a", 1, 2), edit("a", 2, 3))
    kernel.undo_event()
    state = kernel.state_dir
    kernel.close()
    k = StudioKernel(kernel.workspace_root, adapter=Says(), state_dir=state)
    try:
        assert PART + "src/a.py." in said(k)
        assert k.agent_runs.undo(its_run(k))["ok"] and WHOLE + "src/a.py." in said(k)
    finally:
        k.close()


def test_a_hidden_file_is_not_named(kernel: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    run(kernel, call("read_file", path="src/a.py"), edit("a", 1, 2))
    monkeypatch.setattr(kernel, "model_may_see", lambda f, *a, **kw: f != "src/a.py")
    assert kernel.agent_runs.undo(its_run(kernel))["ok"] and "taken back" not in said(kernel)

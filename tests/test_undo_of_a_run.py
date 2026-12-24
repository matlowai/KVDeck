"""One press of Undo after an agent's run takes back one edit, not the loading of a file that the agent did on its way."""
from __future__ import annotations

import json

import pytest

from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.kernel import StudioKernel


def call(name, **a):
    return "<tool_call>" + json.dumps({"name": name, "arguments": a}) + "</tool_call>"


class Says(OpenAIFallbackAdapter):
    def __init__(self, *answers):
        super().__init__(base_url="http://127.0.0.1:9")
        self.answers = list(answers)

    def health(self, *a, **k):
        return {"live": True, "reachable": True, "ok": True, "model_id": "m"}

    def stream_completion(self, *a, **k):
        yield {"type": "content", "delta": self.answers.pop(0) if self.answers else "done"}
        yield {"type": "done", "finish_reason": "stop"}


@pytest.fixture
def kernel(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    ws = tmp_path / "ws"
    (ws / "src").mkdir(parents=True)
    for n in "abc":
        (ws / "src" / f"{n}.py").write_text(f"{n.upper()} = 1\n")
    k = StudioKernel(ws, adapter=Says(), state_dir=tmp_path / "state")
    yield k
    k.close()


def run(k, *answers):
    k.adapter.answers = [*answers, "done"]
    return list(k.run_coding_agent_turn(message="Change it", auto_approve_writes=True, auto_approve_commands=True))


def text(k, n):
    return (k.workspace_root / "src" / f"{n}.py").read_text()


def test_two_edits_take_two_presses(kernel):
    run(kernel, call("read_file", path="src/a.py"), call("read_file", path="src/b.py"),
        call("edit_file", path="src/a.py", old_text="A = 1", new_text="A = 2"), call("edit_file", path="src/b.py", old_text="B = 1", new_text="B = 2"))
    assert text(kernel, "a") == "A = 2\n" and text(kernel, "b") == "B = 2\n"
    assert kernel.undo_event()["ok"] and text(kernel, "b") == "B = 1\n" and text(kernel, "a") == "A = 2\n"
    assert kernel.undo_event()["ok"] and text(kernel, "a") == "A = 1\n"


def test_what_the_person_loaded_is_still_a_step_of_its_own(kernel):
    kernel.mount_file("src/c.py")
    run(kernel, call("edit_file", path="src/a.py", old_text="A = 1", new_text="A = 2"))
    kernel.mount_file("src/b.py")
    loaded = lambda: {b.get("file") for b in kernel.active_bricks}  # noqa: E731
    assert "b.py" in kernel.undo_event()["label"] and "src/b.py" not in loaded() and text(kernel, "a") == "A = 2\n"
    assert kernel.undo_event()["ok"] and text(kernel, "a") == "A = 1\n" and "src/c.py" in loaded()
    res = kernel.undo_event()
    assert res["ok"] and "src/c.py" not in loaded()
    assert not kernel.undo_event()["ok"]


def test_a_text_that_came_later_stays_and_is_named(kernel):
    run(kernel, call("read_file", path="src/a.py"), call("edit_file", path="src/a.py", old_text="A = 1", new_text="A = 2"))
    (kernel.workspace_root / "src/a.py").write_text("MINE\n")
    said = [kernel.undo_event() for _ in range(3)]
    assert text(kernel, "a") == "MINE\n"
    assert any(r.get("code") == "CHANGED_SINCE" and "a.py" in r["error"] for r in said)

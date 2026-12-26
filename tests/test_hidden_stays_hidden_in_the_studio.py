"""Two ways on which a hidden file came to a model of the studio under another name: a lock written by hand, and Undo."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterator

import pytest

from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.guardrails import GuardrailsEngine, goes_by_name
from kvlink.studio.hidden_marks import born
from kvlink.studio.kernel import CallerView, StudioKernel
from test_cuts import no_graphics_card  # noqa: F401
from test_os_cuts import home  # noqa: F401
from test_stop_answer import Model

WORD = "zebra_word"
OLD = f"def {WORD}(): return 1\n" + "# a line of the plan\n" * 20


def call(name: str, **args: Any) -> str:
    return "<tool_call>" + json.dumps({"name": name, "arguments": args}) + "</tool_call>"


class Studio:
    def __init__(self, base: Path) -> None:
        self.root, self.state, self.server = base / "ws", base / "s", Model()
        (self.root / ".kvstudio").mkdir(parents=True)
        (self.root / "vault").mkdir()
        (self.root / "vault/a.py").write_text(OLD)
        (self.root / "beta.py").write_text(OLD)
        (self.root / "open.py").write_text("def open_word(): return 11111\n")
        time.sleep(0.1)
        self.by_hand()
        self.k = StudioKernel(self.root, adapter=OpenAIFallbackAdapter(base_url=self.server.url, api_key="k"), state_dir=self.state,
                              guardrails=GuardrailsEngine(self.root, audit_path=self.state / "a.jsonl", floor_path=base / "none.json"))
        self.k.list_files(actor="human", include_hashes=False)  # the page is open

    def by_hand(self, *names: str) -> None:
        (self.root / ".kvstudio/guardrails.json").write_text(json.dumps({"version": 1, "default_file_mode": "rw", "locked_paths": list(names)}))

    def hide(self, *names: str) -> None:
        g = self.k.guardrails
        self.k.update_guardrails_policy({**g.get_policy(), "locked_paths": list(names)}, headers={"X-Studio-Human-Token": g.human_token}, actor="human")

    def agent(self, *calls: str) -> str:
        self.server.asked.clear()
        self.server.scripts = [[("text", t), ("end",)] for t in (*calls, "All right.")]
        list(self.k.run_coding_agent_turn(message="Well?", auto_approve_writes=True, auto_approve_commands=True))
        return json.dumps(self.server.asked)


@pytest.fixture
def s(tmp_path: Path) -> Iterator[Studio]:
    one = Studio(tmp_path)
    if not born(str(one.root / "beta.py"), (one.root / "beta.py").stat()):
        pytest.skip("this file system does not say when a file was made")
    yield one
    one.k.close()
    one.server.http.shutdown()
    one.server.http.server_close()


@pytest.mark.parametrize("who", ["agent", "a tool from outside"])
@pytest.mark.parametrize("old, new", [("beta.py", "delta.py"), ("vault", "ideas")])
def test_locked_by_hand_and_renamed_before_the_next_question(s: Studio, who: str, old: str, new: str) -> None:
    s.by_hand(old)
    (s.root / old).rename(s.root / new)
    name = new if new.endswith(".py") else f"{new}/a.py"
    if who == "agent":
        now = s.agent(call("read_file", path=name), call("read_file", path="open.py"))
        assert "11111" in now
    else:
        now = json.dumps(s.k.dispatch_tool_call("read_workspace_file", {"path": name}, actor="agent", view=CallerView(principal="agent", view_id="agent")), default=str)
    assert WORD not in now
    s.k.list_files(actor="human", include_hashes=False)
    assert [n["text"] for n in s.k.guardrails.followed_notices()] == [f"{new} stays hidden from models. It was {old}. {goes_by_name([new])}"]


def test_the_same_without_a_page(s: Studio) -> None:
    """An MCP server with a kernel of its own: nobody has ever asked it for the list of all files."""
    def read(name: str) -> str:
        return json.dumps(k.dispatch_tool_call("read_workspace_file", {"path": name}, actor="agent", view=CallerView(principal="agent", view_id="agent")), default=str)

    state = s.root.parent / "s2"
    k = StudioKernel(s.root, adapter=OpenAIFallbackAdapter(base_url=s.server.url, api_key="k"), state_dir=state,
                     guardrails=GuardrailsEngine(s.root, audit_path=state / "a.jsonl", floor_path=state / "none.json"))
    try:
        assert "11111" in read("open.py")
        s.by_hand("beta.py")
        (s.root / "beta.py").rename(s.root / "delta.py")
        assert WORD not in read("delta.py") and "11111" in read("open.py")
    finally:
        k.close()


def test_a_name_that_fits_no_file_is_looked_for_once(s: Studio, monkeypatch: pytest.MonkeyPatch) -> None:
    s.by_hand("nothing.py")
    listed, real = [], s.k.list_files
    monkeypatch.setattr(s.k, "list_files", lambda *a, **more: (listed.append(more.get("actor")), real(*a, **more))[1])
    for _ in range(3):
        s.k._locks_go_along()
    assert listed == ["human"]


@pytest.mark.parametrize("how", ["all at once", "step by step"])
def test_undo_gives_a_hidden_file_its_first_name_back(s: Studio, how: str) -> None:
    """The agent moved and changed it. What stood there before is a text that the lock has never seen."""
    s.agent(call("run_command", command="mv beta.py delta.py"), call("edit_file", path="delta.py", old_text="return 1", new_text="return 2222"))
    assert "2222" in (s.root / "delta.py").read_text()
    s.hide("delta.py")
    if how == "all at once":
        run = next(e["run"] for e in s.k.undo_stack if e.get("run"))
        assert s.k.agent_runs.undo(run)["ok"]
    else:
        while not (s.root / "beta.py").exists():
            assert s.k.undo_event()["ok"]
    assert (s.root / "beta.py").read_text() == OLD and WORD not in s.agent(call("read_file", path="beta.py"))
    assert "Show it" in str(s.k.guardrails.followed_notices())
    if how == "all at once":
        assert s.k.agent_runs.again(run)["ok"] and WORD not in s.agent(call("read_file", path="delta.py"))


@pytest.mark.parametrize("who", ["agent", "chat"])
def test_a_file_that_only_a_tool_has_read_is_renamed_then_hidden(s: Studio, who: str) -> None:
    """Nobody had loaded it, so nothing knew it again under its new name: the answer, and in the chat its whole text, went on being sent."""
    def chat(*script: str) -> str:
        s.server.asked.clear()
        s.server.scripts = [[("text", t), ("end",)] for t in (*script, "All right.")]
        list(s.k.stream_chat("Well?", enable_tools=True, context_mode="kv_os"))
        return json.dumps(s.server.asked)

    if who == "agent":
        s.agent(call("read_file", path="beta.py"), f"It has {WORD}.")
    else:
        chat(call("read_workspace_file", path="beta.py"), f"It has {WORD}.")
    first = s.k.active_thread_id
    s.k.fork_thread()
    assert WORD in chat()
    (s.root / "beta.py").rename(s.root / "delta.py")
    s.k.list_files(actor="human", include_hashes=False)
    s.hide("delta.py")
    for thread in (s.k.active_thread_id, first):
        s.k.select_thread(thread)
        assert WORD not in chat() and WORD not in s.agent()
    s.hide()
    assert WORD in chat()

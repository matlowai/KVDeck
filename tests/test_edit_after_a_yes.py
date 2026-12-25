"""An agent may write to a file that needs a yes once the person has said yes, and only then. A command that did not run says why."""
from __future__ import annotations

from pathlib import Path

import pytest

from kvlink.studio.agent_policy import KVOSPolicy
from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.guardrails import AccessDeniedByGuardrail
from kvlink.studio.kernel import StudioKernel
from test_renamed_files import lock, make

ASKED = ["calc.py", "migrations/one.py"]  # read-only for agents by a rule of the person, and one that always asks


@pytest.fixture
def k(tmp_path: Path):
    ws = tmp_path / "ws"
    for rel in (*ASKED, "src/free.py"):
        (ws / rel).parent.mkdir(parents=True, exist_ok=True)
        (ws / rel).write_text("a = 1\n")
    (ws / ".kvstudio").mkdir()
    (ws / ".kvstudio/guardrails.json").write_text('{"default_file_mode": "ro", "rules": [{"pattern": "src/**", "mode": "rw"}, {"pattern": "migrations/**", "mode": "confirm_write"}]}')
    kernel = make(ws, tmp_path / "state")
    yield kernel
    kernel.close()


def person(k: StudioKernel, answer, asked: list) -> CodingToolbox:
    def ask(tool, arguments, **_):
        asked.append(arguments["path"] if "path" in arguments else tool)
        return answer() if callable(answer) else answer

    k.request_tool_approval_blocking = ask
    return CodingToolbox(k, mode="kv_os", interactive_approvals=True)


@pytest.mark.parametrize("rel", ASKED)
def test_a_yes_is_enough(k: StudioKernel, rel: str) -> None:
    asked: list = []
    tools, path = person(k, True, asked), k.workspace_root / rel
    assert tools.edit_file(path=rel, old_text="a = 1", new_text="a = 2")["ok"] and path.read_text() == "a = 2\n"
    assert tools.write_file(path=rel, content="a = 3\n")["ok"] and path.read_text() == "a = 3\n"
    assert asked == [rel, rel]  # each write is asked for by itself
    k.undo_event()
    assert path.read_text() == "a = 2\n"


def test_a_yes_makes_a_new_file(k: StudioKernel) -> None:
    assert person(k, True, []).write_file(path="new/file.py", content="b = 1\n")["ok"]
    assert (k.workspace_root / "new/file.py").read_text() == "b = 1\n"


@pytest.mark.parametrize("rel", ASKED)
def test_without_a_yes_nothing_is_written(k: StudioKernel, rel: str) -> None:
    for tools in (person(k, False, []), CodingToolbox(k, mode="kv_os")):
        for call in (lambda: tools.edit_file(path=rel, old_text="a = 1", new_text="a = 2"), lambda: tools.write_file(path=rel, content="")):
            with pytest.raises(AccessDeniedByGuardrail):
                call()
    assert (k.workspace_root / rel).read_text() == "a = 1\n"


def test_a_yes_does_not_open_other_files(k: StudioKernel) -> None:
    asked: list = []
    tools = person(k, lambda: len(asked) == 1, asked)
    assert tools.edit_file(path=ASKED[0], old_text="a = 1", new_text="a = 2")["ok"]
    with pytest.raises(AccessDeniedByGuardrail):
        tools.edit_file(path=ASKED[1], old_text="a = 1", new_text="a = 2")
    assert tools.edit_file(path="src/free.py", old_text="a = 1", new_text="a = 2")["ok"] and asked == ASKED


@pytest.mark.parametrize("rel", [".env", ".git/config", ".kvstudio/policy.json"])
def test_what_is_closed_is_not_asked_about(k: StudioKernel, rel: str) -> None:
    asked: list = []
    with pytest.raises(AccessDeniedByGuardrail):
        person(k, True, asked).write_file(path=rel, content="x")
    assert asked == [] and not (k.workspace_root / ".env").exists()


def test_hidden_while_the_question_stands(k: StudioKernel) -> None:
    def hide_then_yes() -> bool:
        lock(k, locked_paths=["calc.py"])
        return True

    with pytest.raises(AccessDeniedByGuardrail):
        person(k, hide_then_yes, []).edit_file(path="calc.py", old_text="a = 1", new_text="a = 2")
    assert (k.workspace_root / "calc.py").read_text() == "a = 1\n"


def test_the_model_hears_why_a_command_did_not_run(k: StudioKernel) -> None:
    policy = KVOSPolicy(k, [])
    policy.start_request("Run the tests")
    call = {"name": "run_command", "arguments": {"command": "echo hello"}}
    for tools in (person(k, False, []), CodingToolbox(k, mode="kv_os")):
        out = tools.run_command(command="echo hello")
        assert not out["ok"] and out["error"]
        policy.record_tool_outcome(call, out, tool_call_id="c1")
        assert out["error"] in str(policy.session_tail[-1]["content"])

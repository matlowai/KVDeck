"""A command of an agent names a folder that this person may not enter, such as /root. KVDeck looks at the folders of a command before and after it runs, and must not end over that."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

import pytest

from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.hidden_output import CommandFiles
from kvlink.studio.kernel import StudioKernel

COMMANDS = ["cd {0}/in 2>/dev/null || cd .; cat a.py", "cat a.py {0}/in/b.py", "cd {0}/in; cat a.py", "ls {0}/in a.py; cat a.py", "grep -rn x {0}/in; cat a.py", "cat a.py > {0}/in/c.py; cat a.py"]


@pytest.fixture(params=["outside", "in the project"])
def places(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[tuple[Path, Path]]:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.py").write_text("x = 1\n")
    closed = (tmp_path if request.param == "outside" else ws) / "closed"
    (closed / "in").mkdir(parents=True)
    closed.chmod(0)
    if os.access(closed, os.X_OK):
        closed.chmod(0o700)
        pytest.skip("this account may enter every folder")
    yield ws, closed
    closed.chmod(0o700)


@pytest.mark.parametrize("command", COMMANDS)
def test_looking_at_its_folders_is_no_fault(places: tuple[Path, Path], tmp_path: Path, command: str) -> None:
    ws, closed = places
    files = CommandFiles(ws, GuardrailsEngine(ws, audit_path=tmp_path / "a.jsonl"), lambda rel: True, ())
    line = command.format(closed)
    assert any("a.py" in (found or ()) for part, _, folders in files.pieces(line) for _, _, found in files.named(part, folders))
    assert files.hidden_named(line, False) is not None


@pytest.mark.parametrize("command", COMMANDS)
def test_the_command_runs_and_the_agent_gets_its_output(places: tuple[Path, Path], command: str) -> None:
    ws, closed = places
    box = CodingToolbox(StudioKernel(workspace_root=ws), mode="kv_os", auto_approve_commands=True)
    assert "x = 1" in box.run_command(command=command.format(closed))["raw_text"]

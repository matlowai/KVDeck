"""A command of an agent has a pattern such as `/**/tree.py` in it. KVDeck looks up which files of the project a command names, and must not walk the whole computer for that."""
from __future__ import annotations

import glob
from pathlib import Path
from typing import Any

import pytest

from kvlink.studio.hidden_output import CommandFiles
from kvlink.studio.guardrails import GuardrailsEngine


@pytest.fixture()
def files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> CommandFiles:
    ws = tmp_path / "ws"
    (ws / "src").mkdir(parents=True)
    (ws / "src/a.py").write_text("x = 1\n")
    real = glob.iglob

    def only_here(name: str, *, root_dir: Any, recursive: bool = False) -> Any:
        assert "**" not in name or (Path(root_dir) / name.split("*")[0]).resolve().is_relative_to(ws.resolve()), f"walks {name}"
        return real(name, root_dir=root_dir, recursive=recursive)

    monkeypatch.setattr(glob, "iglob", only_here)
    return CommandFiles(ws, GuardrailsEngine(ws, audit_path=tmp_path / "a.jsonl"), lambda rel: True, ())


@pytest.mark.parametrize("command", ["ls /**/lark/tree.py", "python -c \"import glob; glob.glob('/**/a.py', recursive=True)\"", "cat ../**/a.py", "cat src/../../**/a.py"])
def test_it_counts_as_too_many_and_is_not_looked_up(files: CommandFiles, command: str) -> None:
    assert None in [found for _, _, found in files.named(command)]


def test_in_the_project_it_is_looked_up_as_before(files: CommandFiles) -> None:
    for command, folders in (("cat **/a.py", ["."]), (f"cat {files.root}/**/a.py", ["."]), ("cat ../**/a.py", ["src"])):
        assert ["src/a.py"] in [found for _, _, found in files.named(command, folders)], command

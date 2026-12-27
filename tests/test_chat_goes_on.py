"""`kvdeck chat -c` goes on with the notes of the conversation and names its files, and /new begins without its notes. Pretended models here."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from kvlink.os_core.runtime import KVOSRuntime

from test_limits_terminal import Model

NOTED = 'Yes. <kv_commit>{"upsert": [{"key": "port", "value": "8123"}], "resolve": []}</kv_commit>'


@pytest.fixture()
def begins(tmp_path: Path) -> Any:
    ws, made = tmp_path / "ws", []
    ws.mkdir()
    for name in ("a.py", "b.py", "c.py"):
        (ws / name).write_text(f"NAME = '{name}'\n")

    def begin(**how: Any) -> KVOSRuntime:
        made.append(KVOSRuntime(ws, Model([NOTED, "Fine."]), offline=True, enable_time_machine=False, state_dir=tmp_path / "state", **how))
        return made[-1]

    yield ws, begin
    for rt in made:
        rt.close()


def first_talk(begin: Any) -> Path:
    rt = begin(new_conversation=True)
    for name in ("a.py", "b.py", "c.py"):
        rt.handle_slash_command(f"/mount {name}")
    list(rt.run_agent_loop("Which port?"))
    assert "8123" in rt.notes_to_tell()
    return rt.session_tree.path


def test_its_notes_are_there_and_its_files_are_named(begins: Any) -> None:
    ws, begin = begins
    path = first_talk(begin)
    assert begin(session_path=path).goes_on_from() == "Loaded at its last answer, and not now: a.py, b.py, c.py. /mount FILE loads one again."
    (ws / "b.py").unlink()
    rt = begin(session_path=path)
    assert rt.goes_on_from() == "Loaded at its last answer, and not now: a.py, c.py. /mount FILE loads one again." and "8123" in rt.notes_to_tell()


def test_a_hidden_file_is_not_named_nor_what_was_noted_from_it(begins: Any) -> None:
    ws, begin = begins
    path = first_talk(begin)
    (ws / ".kvstudio").mkdir(exist_ok=True)
    (ws / ".kvstudio" / "guardrails.json").write_text('{"version": 1, "default_file_mode": "rw", "locked_paths": ["c.py"]}')
    rt = begin(session_path=path)
    if rt.tools.may_load("c.py"):
        pytest.fail("the rule does not hide the file")
    assert "c.py" not in rt.goes_on_from() and "8123" not in rt.notes_to_tell()


def test_new_leaves_the_notes_with_their_conversation(begins: Any) -> None:
    _, begin = begins
    rt = begin(session_path=first_talk(begin))
    rt.goes_on_from()
    old = rt.session_tree.head_id
    rt.handle_slash_command("/new")
    assert "8123" not in rt.notes_to_tell()
    rt.handle_slash_command(f"/switch {old}")
    assert "8123" in rt.notes_to_tell()

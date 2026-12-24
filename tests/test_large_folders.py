"""A folder with thousands of files: every file is found and searched, and no command makes up a change.

CPU only. The real kernel and both sets of tools.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import kvlink.os_core.tools as os_tools
import kvlink.studio.coding_tools as coding_tools
from kvlink.os_core.tools import WorkspaceKVTools
from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.kernel import StudioKernel

from test_cuts import k, no_graphics_card, on_disk, studio  # noqa: F401

LAST = "many/2599.txt"


def fill(root: Path, n: int = 2600) -> None:
    (root / "many").mkdir()
    for i in range(n):
        (root / "many" / f"{i:04d}.txt").write_text(f"file {i}\n")


@pytest.fixture()
def box(k: StudioKernel) -> CodingToolbox:
    fill(k.workspace_root)
    on_disk(k, "needle\n", "many/zz.sql")
    on_disk(k, "needle hidden_word\n", "many/.env")
    return CodingToolbox(k, mode="kv_os", auto_approve_writes=True, auto_approve_commands=True)


def os_box(root: Path, gone: list) -> WorkspaceKVTools:
    return WorkspaceKVTools(root, on_mount_file=lambda *a: None, on_patch_file=lambda *a: None, on_file_deleted=gone.append)


# one new file early in the order, one file changed at its end, one hidden file changed
CHANGE = "mkdir -p 0 && echo new > 0/new.txt && echo changed >> many/2599.txt && echo more >> many/.env"


def test_a_late_file_is_listed_and_searched(box: CodingToolbox) -> None:
    assert box.execute("list_files", {"pattern": "*.sql"})["files"] == ["many/zz.sql"]
    found = box.execute("grep_code", {"pattern": "needle"})
    assert found["files"] == ["many/zz.sql"] and found["raw_text"] == "many/zz.sql:1: needle"
    assert box.execute("list_files", {"pattern": "*env*"})["files"] == []


def test_a_command_of_a_coding_run(box: CodingToolbox) -> None:
    res = box.execute("run_command", {"command": CHANGE})
    assert res["rescan"]["deleted"] == [] and res["rescan"]["created"] == ["0/new.txt"]
    assert sorted(c["path"] for c in res["rescan"]["changed"]) == ["0/new.txt", LAST]
    assert ".env" not in json.dumps(res["rescan"])
    res = box.execute("run_command", {"command": "rm many/2599.txt many/.env"})
    assert res["rescan"]["deleted"] == [LAST] and res["mutated_paths"] == [LAST]


def test_a_command_of_the_terminal_tools(box: CodingToolbox) -> None:
    gone: list = []
    tools = os_box(box.workspace_root, gone)
    res = tools.bash(CHANGE)
    assert res["deleted_files"] == [] and gone == [] and res["created_files"] == ["0/new.txt"]
    assert res["refreshed_files"] == [LAST] and "not_watched" not in res
    res = tools.bash("rm many/2599.txt many/.env")
    assert res["deleted_files"] == [LAST] and sorted(gone) == ["many/.env", LAST]


@pytest.fixture()
def small(k: StudioKernel, box: CodingToolbox, monkeypatch: pytest.MonkeyPatch) -> CodingToolbox:
    """As `box`, with limits that the folder is larger than."""
    for name in ("LIST_LIMIT", "SEARCH_LIMIT", "PICTURE_LIMIT"):
        monkeypatch.setattr(coding_tools, name, 100)
    monkeypatch.setattr(os_tools, "PICTURE_LIMIT", 100)
    return box


def test_past_the_last_limit_it_is_said(small: CodingToolbox) -> None:
    listed = small.execute("list_files", {"pattern": "*.sql"})["raw_text"]
    assert listed.startswith("(no matching files)\n[Cut here: this folder is too large")
    assert "this folder is too large to search all of it" in small.execute("grep_code", {"pattern": "needle"})["raw_text"]


def test_past_the_last_limit_nothing_is_made_up(small: CodingToolbox) -> None:
    """A new file early in the order pushes the hundredth out; a deleted one pulls the next one in."""
    res = small.execute("run_command", {"command": "mkdir 0 && echo new > 0/new.txt"})
    assert res["rescan"]["deleted"] == [] and res["rescan"]["created"] == ["0/new.txt"]
    assert "too many files to watch all of them" in res["raw_text"] and ".env" not in res["raw_text"]
    res = small.execute("run_command", {"command": "rm 0/new.txt many/0001.txt"})
    assert res["rescan"]["deleted"] == ["0/new.txt", "many/0001.txt"] and res["rescan"]["created"] == []

    gone: list = []
    tools = os_box(small.workspace_root, gone)
    res = tools.bash("mkdir -p 0 && echo new > 0/new.txt")
    assert res["deleted_files"] == [] and gone == [] and res["created_files"] == ["0/new.txt"]
    assert "too many files to watch" in res["not_watched"]
    res = tools.bash("rm 0/new.txt many/0002.txt")
    assert res["deleted_files"] == ["0/new.txt", "many/0002.txt"] and res["created_files"] == []


def test_past_the_last_limit_a_change_to_a_file_that_was_seen_is_noticed(small: CodingToolbox) -> None:
    last = list(small._snapshot_stat())[-1]  # the new file pushes it past the limit
    res = small.execute("run_command", {"command": f"mkdir 0 && echo new > 0/new.txt && echo changed >> {last}"})
    assert [c["path"] for c in res["rescan"]["changed"]] == ["0/new.txt", last]
    tools = os_box(small.workspace_root, [])
    last = list(tools._snapshot_workspace_stats())[-1]
    res = tools.bash(f"mkdir 00 && echo new > 00/new.txt && echo changed >> {last}")
    assert res["refreshed_files"] == [last] and res["deleted_files"] == []


def test_a_file_hidden_by_its_tag_is_not_named_when_it_goes(k: StudioKernel, box: CodingToolbox) -> None:
    k.guardrails.kvstudio_dir.mkdir(exist_ok=True)
    k.guardrails.policy_path.write_text(json.dumps({"deny_tags": ["private"]}))
    on_disk(k, "---\ntags: [private]\n---\nneedle\n", "many/diary.md")
    assert box.execute("list_files", {"pattern": "*.md", "subdir": "many"})["files"] == []
    gone: list = []
    tools = os_box(box.workspace_root, gone)
    tools._rules = k.guardrails
    assert not tools.may_load("many/diary.md")
    res = tools.bash("rm many/diary.md")
    assert res["deleted_files"] == [] and gone == ["many/diary.md"]  # the program is told, the model is not

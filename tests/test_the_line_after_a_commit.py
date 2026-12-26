""""The agent changed ... Undo all of it" goes away when its changes are committed, or when the branch does not have them. With real Git."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from test_agent_writes import k, sh  # noqa: F401
from test_auto_mode import played

pytestmark = pytest.mark.skipif(not shutil.which("git"), reason="Git is not installed")
BASE = "".join(f"line {i}\n" for i in range(40))


def git(root: Path, *args: str) -> str:
    got = subprocess.run(["git", "-c", "user.name=a", "-c", "user.email=a@b.invalid", *args], cwd=root, capture_output=True, text=True)
    return got.stdout + got.stderr


@pytest.fixture
def root(k: Any) -> Path:  # noqa: F811
    at = k.workspace_root
    for f in ("a.txt", "b.txt"):
        (at / f).write_text(BASE)
    git(at, "init", "-q", "-b", "main")
    git(at, "add", "-A")
    git(at, "commit", "-qm", "one")
    git(at, "checkout", "-qb", "work")
    (at / "mine.txt").write_text("not in Git\n")
    k.list_files(actor="human")
    return at


def line(k: Any) -> list[str]:  # noqa: F811
    return [n["text"] for n in k.get_state()["notice_buttons"]]


RUN = "sed -i 's/line 5$/agent 5/' a.txt; sed -i 's/line 9$/agent 9/' b.txt; echo made > new.txt"
SAID = ["The agent changed a.txt, b.txt and made new.txt."]


def test_a_commit_a_change_of_the_branch_and_a_merge(k: Any, root: Path) -> None:  # noqa: F811
    played(k, sh(RUN), "Done.")
    assert line(k) == SAID
    git(root, "add", "-A")
    assert line(k) == SAID  # not committed yet
    git(root, "commit", "-qm", "two")
    assert line(k) == []
    git(root, "checkout", "-q", "main")
    assert line(k) == []
    (root / "a.txt").write_text(BASE.replace("line 5\n", "main 5\n"))
    git(root, "commit", "-qam", "three")
    git(root, "checkout", "-q", "work")
    assert line(k) == [] and "CONFLICT" in git(root, "merge", "main") and line(k) == []
    git(root, "checkout", "--ours", "a.txt")
    git(root, "commit", "-qam", "merged")
    assert line(k) == []
    git(root, "reset", "-q", "--soft", "main")  # it is not in the commit that is checked out now
    (root / "b.txt").touch()
    git(root, "status")  # writes the index
    assert line(k) == SAID
    assert any(e.get("run") and not e["reverted"] for e in k.undo_stack)


@pytest.mark.parametrize("left", ["b.txt", "new.txt"])
def test_what_is_not_committed_keeps_the_line(k: Any, root: Path, left: str) -> None:  # noqa: F811
    played(k, sh(RUN), "Done.")
    git(root, "add", *{"a.txt", "b.txt", "new.txt"} - {left})
    git(root, "commit", "-qm", "two")
    assert line(k) == SAID
    (root / "mine.txt").write_text("the person goes on\n")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "three")
    assert line(k) == []


def test_a_file_that_git_never_had(k: Any, root: Path) -> None:  # noqa: F811
    played(k, sh("rm mine.txt; sed -i 's/line 5$/agent 5/' a.txt"), "Done.")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "two")
    assert line(k) == ["The agent changed a.txt and deleted mine.txt."]
    played(k, sh("rm b.txt"), "Done.")
    git(root, "commit", "-qam", "three")
    assert line(k) == []


def test_a_commit_that_the_agent_made_itself(k: Any, root: Path) -> None:  # noqa: F811
    played(k, sh(RUN + "; git add -A; git -c user.name=a -c user.email=a@b.invalid commit -qm agent"), "Done.")
    assert line(k) and line(k)[0].startswith(SAID[0])  # nobody has looked at it yet
    run = next(e["run"] for e in reversed(k.undo_stack) if e.get("run"))
    assert k.agent_runs.undo(run)["ok"] and (root / "a.txt").read_text() == BASE


def test_a_run_of_an_earlier_version(k: Any, root: Path) -> None:  # noqa: F811
    """Which commit was checked out at its end is not known. The line goes when nothing of the run is there any more."""
    played(k, sh(RUN), "Done.")
    for e in k.undo_stack:
        e.pop("head", None)
    git(root, "add", "-A")
    git(root, "commit", "-qm", "two")
    assert line(k) == SAID
    git(root, "checkout", "-q", "main")
    assert line(k) == []

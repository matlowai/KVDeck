"""What a third reading of the files by hand found (Dec 29, 2026): the step after a stop and after a restart, and what KVDeck leaves beside a file. CPU only."""
from __future__ import annotations

import contextlib
import os
import signal
import threading
import zlib
from pathlib import Path
from typing import Any, Callable

import pytest

from kvlink.studio import by_hand, undo_marks
from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.kernel import StudioKernel

from test_by_hand_and_a_stop import replace
from test_undo_loses_nothing import Model


@pytest.fixture
def start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., StudioKernel]:
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "ws").mkdir()

    def one(**files: str) -> StudioKernel:
        for name, text in files.items():
            (tmp_path / "ws" / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / "ws" / name).write_text(text)
        return StudioKernel(tmp_path / "ws", adapter=Model(), state_dir=tmp_path / "state")

    return one


def killed(start: Callable[..., StudioKernel], act: Callable[[StudioKernel], Any], at: Any, name: str, after: int) -> None:
    """In a process of its own: do it, and be killed when `at.name` has been called so many times."""
    if (pid := os.fork()) == 0:
        with contextlib.suppress(BaseException):
            k, real, n = start(), getattr(at, name), 0

            def counted(*args: Any, **how: Any) -> Any:
                nonlocal n
                out = real(*args, **how) if after else None
                n += 1
                if n >= after:
                    os.kill(os.getpid(), signal.SIGKILL)
                return out

            setattr(at, name, counted)
            act(k)
        os._exit(1)
    assert os.WIFSIGNALED(os.waitpid(pid, 0)[1])


def locked(k: StudioKernel, *names: str) -> None:
    k.guardrails.update_policy({**k.guardrails.get_policy(), "locked_paths": list(names)}, {"X-Studio-Human-Token": k.guardrails.human_token, "Host": "127.0.0.1"})


def test_a_file_that_its_new_name_hid_is_open_again_also_after_a_restart(start: Any) -> None:
    k = start(**{"a.txt": "a\n"})
    locked(k, "vault")
    by_hand.rename(k, "a.txt", "vault/a.txt")
    k.close()
    k = start()
    assert k.undo_stack[-1]["revert"]["dark"] == ["vault/a.txt"]
    assert "Models can see it again" in k.undo_event()["label"] and k.model_may_see("a.txt")
    k.close()


@pytest.mark.parametrize("what", ["link", "folder"])
def test_a_link_or_an_empty_folder_that_its_new_name_hid_is_open_again(start: Any, what: str) -> None:
    k = start(**{"a/one.txt": "a\n"})
    os.symlink("a", k.workspace_root / "x") if what == "link" else (k.workspace_root / "x").mkdir()
    by_hand.rename(k, "x", ".env")
    assert k.undo_event()["ok"]
    k.close()
    k = start()
    assert "x" not in k.guardrails.get_policy()["locked_paths"] and k.model_may_see("a/one.txt")
    k.close()


@pytest.mark.parametrize("act", ["delete", "replace"])
@pytest.mark.parametrize("which", ["done", "not done"])
def test_a_file_written_after_the_stop_does_not_keep_undo_from_the_others(start: Any, act: str, which: str) -> None:
    k = start(**{f"d/{i}.txt": f"Anna {i}\n" for i in range(6)})
    k.close()
    killed(start, replace if act == "replace" else lambda k: by_hand.delete(k, "d"), StudioKernel, "_put_file", 3)
    root = k.workspace_root
    done = [i for i in range(6) if not (root / f"d/{i}.txt").exists() or "Berta" in (root / f"d/{i}.txt").read_text()]
    assert len(done) == 3
    one = done[0] if which == "done" else min({*range(6)} - {*done})
    (root / f"d/{one}.txt").write_text("later\n")
    k = start()
    assert f"Not taken back: d/{one}.txt" in k.undo_event()["label"]
    assert {i: (root / f"d/{i}.txt").read_text() for i in range(6)} == {i: "later\n" if i == one else f"Anna {i}\n" for i in range(6)}
    assert [k.shelf.text(x["sha"]) for x in k.shelf.all() if x["path"] == f"d/{one}.txt"] == [f"Anna {one}\n".encode()]
    k.close()


def test_a_new_file_with_the_name_that_was_wanted_is_not_the_renamed_one(start: Any) -> None:
    k = start(**{"a.txt": "one\n", ".env": "KEY\n"})
    k.write_file("a.txt", "two\n")
    k.close()
    killed(start, lambda k: by_hand.rename(k, "a.txt", "b.txt"), undo_marks, "new_name", 0)
    k.workspace_root.joinpath("b.txt").write_text("another\n")
    killed(start, lambda k: by_hand.rename(k, ".env", "notes.txt"), undo_marks, "new_name", 0)
    k.workspace_root.joinpath("notes.txt").write_text("open\n")
    k = start()
    assert [e["label"] for e in k.undo_stack] == ["Saved a.txt"] and k.undo_event()["ok"] and (k.workspace_root / "a.txt").read_text() == "one\n"
    assert k.model_may_see("notes.txt") and not k.model_may_see(".env")
    k.close()


@pytest.mark.parametrize("stop", [True, False])
def test_a_start_looks_into_each_folder_once(start: Any, monkeypatch: pytest.MonkeyPatch, stop: bool) -> None:
    k = start(**{f"d/{i}.txt": f"{i}\n" for i in range(60)})
    if stop:
        k.close()
        killed(start, lambda k: by_hand.delete(k, "d"), StudioKernel, "_put_file", 30)
    else:
        by_hand.delete(k, "d")
        assert k.undo_event()["ok"]
        k.close()
    looks, real = [], Path.glob
    monkeypatch.setattr(Path, "glob", lambda self, *a, **how: (looks.append(self), real(self, *a, **how))[1])
    k = start()
    assert looks.count(k.workspace_root / "d") <= 1
    k.close()


def test_a_deletion_that_failed_leaves_the_older_steps_on_the_disk(start: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    large = "".join(map(chr, range(33, 126))) * 9
    k = start(**{"old.txt": "one\n", "d/b.txt": large})
    k.write_file("old.txt", "two\n")
    monkeypatch.setattr(k.undo_kept, "room", lambda: len(zlib.compress(large.encode(), 1)) + 5)
    with monkeypatch.context() as m, pytest.raises(by_hand.No):
        m.setattr(k, "_put_files", lambda *a, **how: (_ for _ in ()).throw(OSError(5, "Input/output error")))
        by_hand.delete(k, "d")
    k.close()
    k = start()
    assert [e["label"] for e in k.undo_stack] == ["Saved old.txt"]
    k.close()


def test_what_lies_beside_a_hidden_file_is_hidden_too(start: Any) -> None:
    k = start(**{"server.key": "KEY\n", "vault/v.md": "v\n", "a.txt": "a\n"})
    locked(k, "vault/v.md")
    for name, seen in (("server.key", False), ("vault/v.md", False), ("a.txt", True)):
        beside = k._beside(k.workspace_root / name)
        beside.write_text("x\n")
        assert k.model_may_see(beside.relative_to(k.workspace_root).as_posix()) is seen
    k.close()


def test_a_new_file_under_the_old_name_is_nothing_that_the_command_did(start: Any, tmp_path: Path) -> None:
    k = start(**{"a.txt": "one\n"})
    run = k.agent_runs.begin("t")
    box = CodingToolbox(k, auto_approve_writes=True, auto_approve_commands=True)
    box.run = run
    began, go = tmp_path / "began", tmp_path / "go"

    def command() -> None:
        with k.steps_of_an_agent(run):
            box.execute("run_command", {"command": f"touch {began}; until [ -e {go} ]; do sleep 0.02; done", "timeout": 30})

    (one := threading.Thread(target=command)).start()
    while not began.exists():
        threading.Event().wait(0.01)
    by_hand.rename(k, "a.txt", "b.txt")
    k.write_file("a.txt", "new\n")
    go.touch()
    one.join()
    assert not run.not_back and not k.shelf.all()
    k.agent_runs.end(run)
    k.close()

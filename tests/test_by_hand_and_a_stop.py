"""KVDeck is killed at any line while the person renames, deletes or replaces, or while Undo takes that back. After the next start nothing is lost, and Undo
brings back everything as it was before. CPU only."""
from __future__ import annotations

import contextlib
import os
import shutil
import signal
import stat
import sys
from pathlib import Path

import pytest

from kvlink.studio import agent_runs, by_hand, guardrails, kernel as kernel_file, text_search, undo_kept, undo_marks, undo_shelf
from kvlink.studio.kernel import StudioKernel

from test_undo_loses_nothing import Model, PLACES, _key

FILES = [m.__file__ for m in (agent_runs, by_hand, guardrails, kernel_file, undo_kept, undo_marks, undo_shelf)]
MORE = {n for n, f in vars(by_hand).items() if callable(f) and getattr(f, "__module__", "") == by_hand.__name__} | {
    "_push_undo", "new_name", "_rename", "renamed_in", "keep_hidden", "not_kept_hidden", "undo_event", "noted", "_goes_along", "_unload", "_unloaded"}


def look(root: Path) -> dict[str, tuple]:
    out: dict[str, tuple] = {}
    for at, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if not d.startswith(".kv")]
        for n in (*dirs, *names):
            p = Path(at) / n
            out[p.relative_to(root).as_posix()] = ("link", os.readlink(p)) if p.is_symlink() else ("folder",) if p.is_dir() else (p.read_bytes(), stat.S_IMODE(p.stat().st_mode))
    return out


def replace(k: StudioKernel) -> dict:
    found = text_search.search(k, k.resolve_view(None, actor="human"), query="Anna", put="Berta")["files"]
    return by_hand.replace(k, {"query": "Anna", "put": "Berta", "files": [{"path": f["path"], "mark": f["mark"], "hits": len(f["hits"])} for f in found]})


ACTS = {"rename": lambda k: by_hand.rename(k, "a", "new/b"), "delete": lambda k: by_hand.delete(k, "a"), "replace": replace}


def killed_at(root: Path, state: Path, line: int, act) -> bool:
    """In a process of its own: do it, and be killed at this line. False: it was over before."""
    pid = os.fork()
    if pid == 0:
        with contextlib.suppress(BaseException):
            k, count = StudioKernel(root, adapter=Model(), state_dir=state), 0

            def inside(frame, event, arg):
                nonlocal count
                if event == "line":
                    count += 1
                    if count == line:
                        os.kill(os.getpid(), signal.SIGKILL)
                return inside

            sys.settrace(lambda frame, event, arg: inside if frame.f_code.co_name in PLACES | MORE and frame.f_code.co_filename in FILES else None)
            assert act(k)["ok"]
            sys.settrace(None)
            os._exit(0)
        os._exit(1)
    how = os.waitpid(pid, 0)[1]
    assert not os.WIFEXITED(how) or os.WEXITSTATUS(how) == 0
    return os.WIFSIGNALED(how)


@pytest.mark.parametrize("undo", [False, True])
@pytest.mark.parametrize("act", ACTS)
def test_killed_at_each_line(tmp_path, monkeypatch, act: str, undo: bool) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    first, state = tmp_path / "first" / "ws", tmp_path / "first" / "state"
    (first / "a/deep").mkdir(parents=True)
    (first / "a/void").mkdir()
    for name, text, mode in (("a/one.txt", "Anna one\n", 0o644), ("a/key.txt", "Anna key\n", 0o600), ("a/deep/run.sh", "Anna run\n", 0o755), ("b.txt", "Anna b\n", 0o644)):
        (first / name).write_text(text)
        (first / name).chmod(mode)
    os.symlink("one.txt", first / "a/link")
    before = look(first)
    k = StudioKernel(first, adapter=Model(), state_dir=state)
    k.write_file("a/one.txt", "Anna saved\n")
    saved = look(first)
    if undo:
        ACTS[act](k)
    k.close()
    every, line, killed = int(os.environ.get("UNDO_KILLS", 23)), 1, 0
    while True:
        here = tmp_path / str(line)
        shutil.copytree(tmp_path / "first", here, symlinks=True)
        root = here / "ws"
        for f in list((here / "state").rglob(f"*{_key(first)}*")):  # their names come from where the project lies
            f.rename(f.with_name(f.name.replace(_key(first), _key(root))))
        shutil.rmtree(here / "state/projects")  # it says that they belong to the first one
        stopped = killed_at(root, here / "state", line, (lambda k: k.undo_event()) if undo else ACTS[act])
        k = StudioKernel(root, adapter=Model(), state_dir=here / "state")
        try:
            assert not list(root.rglob("*.tmp")), line
            said = []
            for _ in range(5):
                now = look(root)
                if now == before:
                    break
                said.append((now == saved, k.undo_event()))
                assert said[-1][1]["ok"], (line, said, now)
            assert look(root) == before, (line, said)
            assert len(said) <= 2 and not any("begun" in e["revert"] for e in k.undo_stack), (line, said)
        finally:
            k.close()
            shutil.rmtree(here)
        if not stopped:
            break
        killed, line = killed + 1, line + every
    assert killed > 100 / every


def test_a_damaged_step_does_not_keep_kvdeck_from_starting(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "ws").mkdir()
    (tmp_path / "ws/a.txt").write_text("a\n")
    k = StudioKernel(tmp_path / "ws", adapter=Model(), state_dir=tmp_path / "state")
    k._push_undo("file_move", "Renamed", {"begun": "there"})
    k._push_undo("multi_file_commit", "Deleted", {"begun": "back", "files": [{"path": "a.txt", "previous_bytes": b"a\n"}], "wrote": {"b.txt": ""}})
    k.close()
    k = StudioKernel(tmp_path / "ws", adapter=Model(), state_dir=tmp_path / "state")
    assert (k.workspace_root / "a.txt").read_text() == "a\n"
    k.close()


@pytest.mark.parametrize("undo", [False, True])
def test_a_hidden_file_is_hidden_wherever_it_stops(tmp_path, monkeypatch, undo: bool) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    every, line, killed = int(os.environ.get("UNDO_KILLS", 23)), 1, 0
    while True:
        root, state = tmp_path / str(line) / "ws", tmp_path / str(line) / "state"
        root.mkdir(parents=True)
        (root / "id_rsa").write_text("KEY=abcdef\n")
        if undo:
            k = StudioKernel(root, adapter=Model(), state_dir=state)
            by_hand.rename(k, "id_rsa", "plain.txt")
            k.close()
        stopped = killed_at(root, state, line, (lambda k: k.undo_event()) if undo else (lambda k: by_hand.rename(k, "id_rsa", "plain.txt")))
        k = StudioKernel(root, adapter=Model(), state_dir=state)
        try:
            for _ in range(2):
                here = [n for n in ("id_rsa", "plain.txt") if (root / n).exists()]
                assert len(here) == 1 and not k.model_may_see(here[0]), (line, here)
                if here == ["id_rsa"]:
                    break
                assert k.undo_event()["ok"], line
            assert here == ["id_rsa"] and "plain.txt" not in k.guardrails.get_policy()["locked_paths"], line
        finally:
            k.close()
            shutil.rmtree(tmp_path / str(line))
        if not stopped:
            break
        killed, line = killed + 1, line + every
    assert killed > 100 / every

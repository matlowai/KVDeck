"""`/beam-back` in Pi never takes away a file that was there at `/beam-save`, and nothing that it takes out or overwrites is lost."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from kvlink.os_core import KVDeckDaemon, KVOSRuntime
from kvlink.os_core import pattern_buffer
from kvlink.studio.adapters import OpenAIFallbackAdapter


@pytest.fixture(autouse=True)
def home(tmp_path: Path, monkeypatch: Any) -> Path:
    (tmp_path / "home").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    return tmp_path / "home"


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    (root / "sub").mkdir(parents=True)
    for name in ("seen.py", "old.py", "sub/deep.py"):
        (root / name).write_text(f"name = '{name}'\n")
    return root


@pytest.fixture
def start(ws: Path) -> Iterator[Callable[..., KVDeckDaemon]]:
    made: list[Any] = []

    def new(**options: Any) -> KVDeckDaemon:
        rt = KVOSRuntime(ws, OpenAIFallbackAdapter(base_url="http://127.0.0.1:9", default_model="m"), offline=True, enable_time_machine=False)
        made.append(rt)
        d = KVDeckDaemon(rt, port=0, backend_url="http://127.0.0.1:9", **options)
        d.handle_tool_before({"tool_name": "read", "input": {"path": "seen.py"}})  # so the snapshot holds the text of this file only
        return d

    yield new
    for rt in made:
        rt.close()


def pi_writes(d: KVDeckDaemon, name: str, text: str = "by pi\n") -> None:
    path = d.runtime.workspace_root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    d.handle_tool_after({"tool_name": "edit", "input": {"path": name}})


def aside(res: dict) -> Path:
    return Path(res["note"].split("overwrote is in ")[1].removesuffix("."))


def big(ws: Path, name: str = "old.py") -> str:
    """A file that is too large to be kept in memory at the save."""
    text = "x = 1\n" * 60_000
    (ws / name).write_text(text)
    return text


def git(ws: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=ws, check=True, capture_output=True)


@pytest.mark.parametrize("name", ["old.py", "sub/deep.py"])
def test_an_old_file_that_the_save_did_not_hold_gets_its_text_back(ws: Path, start: Any, name: str) -> None:
    d, before = start(), (ws / name).read_bytes()
    (ws / name).chmod(0o755)
    d.handle_beam_save({"label": "one"})
    pi_writes(d, name)
    res = d.handle_beam_restore({"pattern": "one"})
    assert res["restored_files"] == [name] and not res["removed_files"] and not res["left_files"]
    assert (ws / name).read_bytes() == before and (ws / name).stat().st_mode & 0o777 == 0o755
    assert (aside(res) / name).read_text() == "by pi\n"


def test_an_old_file_whose_text_nobody_knows_stays_as_it_is(ws: Path, start: Any) -> None:
    big(ws)
    d = start()
    d.handle_beam_save({"label": "one"})
    pi_writes(d, "old.py")
    res = d.handle_beam_restore({"pattern": "one"})
    assert (ws / "old.py").read_text() == "by pi\n"
    assert res["ok"] and res["left_files"] == ["old.py"] and not res["removed_files"]
    assert res["note"] == "Changed after the save and not put back, because the old text is not known or the file cannot be written: old.py."


@pytest.mark.parametrize("state", ["clean", "staged", "changed", "told not to look", "in a folder of the repository", "in a folder, changed"])
def test_the_old_text_from_git(ws: Path, start: Any, state: str) -> None:
    text = big(ws)
    git(ws.parent if state.startswith("in a") else ws, "init", "-q")
    git(ws, "add", ".")
    git(ws, "commit", "-qm", "one")
    if state not in ("clean", "in a folder of the repository"):
        text = "y = 2\n" * 60_000 + "z\n" * (state == "staged")  # in the others the size stays the same
        if state == "told not to look":
            git(ws, "update-index", "--assume-unchanged", "old.py")
        (ws / "old.py").write_text(text)
    if state == "staged":
        git(ws, "add", ".")
    d = start()
    d.handle_beam_save({"label": "one"})
    pi_writes(d, "old.py")
    git(ws, "add", "-A")  # what Git knows later does not count
    res = d.handle_beam_restore({"pattern": "one"})
    if state in ("changed", "told not to look", "in a folder, changed"):
        assert res["left_files"] == ["old.py"] and (ws / "old.py").read_text() == "by pi\n"
    else:
        assert res["restored_files"] == ["old.py"] and (ws / "old.py").read_text() == text


def test_git_keeps_another_form_of_the_file(ws: Path, start: Any) -> None:
    git(ws, "init", "-q")
    (ws / ".gitattributes").write_text("*.py text eol=crlf\n")
    (ws / "old.py").write_bytes(b"x = 1\r\n" * 60_000)
    git(ws, "add", ".")
    git(ws, "commit", "-qm", "one")
    d = start()
    d.handle_beam_save({"label": "one"})
    pi_writes(d, "old.py")
    assert d.handle_beam_restore({"pattern": "one"})["left_files"] == ["old.py"]


@pytest.mark.parametrize("paths", [None, ["seen.py", "new.py"]])
def test_a_new_file_goes_but_can_be_had_again(ws: Path, start: Any, paths: Any) -> None:
    d = start()
    d.handle_beam_save({"label": "one", **({"paths": paths} if paths else {})})  # named at the save, it is known not to exist
    pi_writes(d, "new.py")
    pi_writes(d, "fresh/new.py", "also new\n")
    res = d.handle_beam_restore({"pattern": "one"})
    assert sorted(res["removed_files"]) == ["fresh/new.py", "new.py"] and not (ws / "new.py").exists()
    assert (aside(res) / "new.py").read_text() == "by pi\n" and (aside(res) / "fresh/new.py").read_text() == "also new\n"
    assert aside(res).is_relative_to(d.runtime.talk_place.folder) and aside(res).stat().st_mode & 0o077 == 0


def test_a_new_file_stays_if_it_cannot_be_kept(ws: Path, start: Any, monkeypatch: Any) -> None:
    d = start()
    d.handle_beam_save({"label": "one"})
    pi_writes(d, "new.py")
    pi_writes(d, "seen.py")
    monkeypatch.setattr(pattern_buffer.Aside, "keep", lambda *a, **k: (_ for _ in ()).throw(OSError("no room")))
    res = d.handle_beam_restore({"pattern": "one"})
    assert (ws / "new.py").exists() and (ws / "seen.py").read_text() == "by pi\n"
    assert sorted(res["left_files"]) == ["new.py", "seen.py"] and not res["removed_files"]


def test_made_saved_edited_beamed_back(ws: Path, start: Any) -> None:
    d = start()
    pi_writes(d, "new.py", "first\n")
    d.handle_beam_save({"label": "one"})
    pi_writes(d, "new.py", "second\n")
    res = d.handle_beam_restore({"pattern": "one"})
    assert (ws / "new.py").read_text() == "first\n" and (aside(res) / "new.py").read_text() == "second\n"


def test_work_of_the_person_that_is_overwritten_can_be_had_again(ws: Path, start: Any) -> None:
    d = start()
    d.handle_beam_save({"label": "one"})
    (ws / "seen.py").write_text("an hour of work\n")
    res = d.handle_beam_restore({"pattern": "one"})
    assert (ws / "seen.py").read_text() == "name = 'seen.py'\n" and (aside(res) / "seen.py").read_text() == "an hour of work\n"


def test_nothing_changed_nothing_said(ws: Path, start: Any) -> None:
    big(ws)
    d = start()
    d.handle_beam_save({"label": "one"})
    d.handle_tool_after({"tool_name": "edit", "input": {"path": "old.py"}})
    res = d.handle_beam_restore({"pattern": "one"})
    assert res["note"] == "" and res["unchanged_files"] == ["seen.py", "old.py"] and not (d.runtime.talk_place.folder / "beam_back").exists()


def test_a_new_link_to_an_old_file(ws: Path, start: Any) -> None:
    big(ws)
    d = start()
    d.handle_beam_save({"label": "one"})
    (ws / "link.py").symlink_to(ws / "old.py")
    pi_writes(d, "link.py")
    res = d.handle_beam_restore({"pattern": "one", "extra_paths": ["link.py"]})
    assert (ws / "old.py").read_text() == "by pi\n" and res["left_files"] == ["old.py"] and not res["removed_files"]


def test_a_file_that_became_a_link(ws: Path, start: Any, tmp_path: Path) -> None:
    (tmp_path / "outside.py").write_text("outside\n")
    for target in (ws / "old.py", tmp_path / "outside.py"):
        d, was = start(), target.read_text()
        d.handle_beam_save({"label": "one"})
        (ws / "seen.py").unlink()
        (ws / "seen.py").symlink_to(target)
        res = d.handle_beam_restore({"pattern": "one"})
        assert target.read_text() == was  # it is the link that goes, not what it leads to
        assert not (ws / "seen.py").is_symlink() and (ws / "seen.py").read_text() == "name = 'seen.py'\n"
        assert os.readlink(aside(res) / "seen.py") == str(target)


def test_a_folder_that_became_a_link(ws: Path, start: Any, tmp_path: Path) -> None:
    d = start()
    d.handle_beam_save({"label": "one", "paths": ["sub/deep.py", "sub/none.py"]})
    (ws / "sub").rename(tmp_path / "elsewhere")
    (tmp_path / "elsewhere/deep.py").write_text("other\n")
    (tmp_path / "elsewhere/none.py").write_text("other\n")
    (ws / "sub").symlink_to(tmp_path / "elsewhere")
    res = d.handle_beam_restore({"pattern": "one"})
    assert (tmp_path / "elsewhere/deep.py").read_text() == "other\n" and (tmp_path / "elsewhere/none.py").exists()
    assert res["ok"] and res["left_files"] == ["sub/deep.py"]


def test_a_folder_where_a_file_was_does_not_stop_the_rest(ws: Path, start: Any) -> None:
    d = start()
    d.handle_tool_before({"tool_name": "read", "input": {"path": "old.py"}})
    d.handle_beam_save({"label": "one"})
    (ws / "old.py").unlink()
    (ws / "old.py").mkdir()
    (ws / "old.py/mine.txt").write_text("mine")
    (ws / "seen.py").write_text("x\n")
    res = d.handle_beam_restore({"pattern": "one"})
    assert res["ok"] and res["left_files"] == ["old.py"] and res["restored_files"] == ["seen.py"] and (ws / "old.py/mine.txt").exists()


def test_an_old_snapshot(ws: Path, start: Any) -> None:
    d = start()
    d.handle_beam_save({"label": "one"})
    d.pattern_buffer._patterns[-1].before = None  # made before the names were kept
    pi_writes(d, "old.py")
    pi_writes(d, "new.py")
    res = d.handle_beam_restore({"pattern": "one"})
    assert sorted(res["left_files"]) == ["new.py", "old.py"] and (ws / "old.py").exists() and (ws / "new.py").exists()


def test_what_is_not_known_for_certain_counts_as_old(ws: Path, start: Any, monkeypatch: Any) -> None:
    (ws / "node_modules").mkdir()
    (ws / "shut").mkdir()
    d = start()
    (ws / "shut").chmod(0)
    d.handle_beam_save({"label": "one"})
    (ws / "shut").chmod(0o755)
    monkeypatch.setattr(pattern_buffer, "MOST_FILES", 1)
    names = ["node_modules/a.js", "OLD.py"] + (["shut/a.py"] if os.geteuid() else [])
    for name in names:
        pi_writes(d, name)
    assert sorted(d.handle_beam_restore({"pattern": "one"})["left_files"]) == sorted(names)
    d.handle_beam_save({"label": "two"})  # more files than are listed
    pi_writes(d, "new.py")
    assert d.handle_beam_restore({"pattern": "two"})["left_files"] == ["new.py"]


def test_a_daemon_without_a_session_keeps_the_files_where_they_outlive_it(ws: Path, start: Any, home: Path, tmp_path: Path) -> None:
    import tempfile

    d = start(ephemeral_dir=tempfile.TemporaryDirectory(dir=tmp_path))
    d.handle_beam_save({"label": "one"})
    pi_writes(d, "new.py")
    res = d.handle_beam_restore({"pattern": "one"})
    d.stop()
    assert aside(res).is_relative_to(home) and (aside(res) / "new.py").read_text() == "by pi\n"


# --- other places that write files of the project ---


def test_agents_in_folders_of_their_own_do_not_take_away_what_the_person_wrote(ws: Path, home: Path) -> None:
    from kvlink.os_core.pi_agent_orchestrator import PiKVOSv3Orchestrator

    git(ws, "init", "-q")
    (ws / "old.py").write_text("mine = 0\n")
    o = PiKVOSv3Orchestrator(ws, initial_sources={"old.py": "a = 1\n", "seen.py": "s = 1\n"}, mutable_paths={"old.py", "seen.py"})
    folder = o._aside.folder
    assert folder is not None and folder.is_relative_to(home) and (folder / "old.py").read_text() == "mine = 0\n"
    (ws / "seen.py").write_text("s = 1\nmine = 1\n")
    (ws / "old.py").write_text("a = 1\nmine = 2\n")
    for ok in (False, True):
        o.spawn_agent(f"one{ok}", mounted_paths={"old.py"})
        o.stage_dirty_edit(f"one{ok}", "old.py", f"a = 2  # {ok}\n")

        def check(ok: bool = ok) -> None:
            assert ok
        res = o.promote_and_broadcast(f"one{ok}", tests={f"t{ok}": check})
        assert bool(res["ok"]) == ok
        assert (ws / "seen.py").read_text() == "s = 1\nmine = 1\n"  # no agent edited it
        assert (folder / "old.py").read_text() == "mine = 0\n" and (folder / "old.py.2").read_text() == "a = 1\nmine = 2\n"
    assert (ws / "old.py").read_text() == "a = 2  # True\n"


def test_a_full_disk_does_not_empty_the_file(ws: Path, start: Any, monkeypatch: Any) -> None:
    d, real, before = start(), Path.write_bytes, (ws / "old.py").read_bytes()

    def full(self: Path, data: bytes) -> int:
        if b"new" in data:
            real(self, data[:2])
            raise OSError(28, "No space left on device")
        return real(self, data)
    monkeypatch.setattr(Path, "write_bytes", full)
    with pytest.raises(OSError):
        d.runtime.tools.write("old.py", "new text\n")
    assert (ws / "old.py").read_bytes() == before


def test_mounting_a_file_that_does_not_exist_is_one_line(ws: Path, start: Any) -> None:
    rt = start().runtime
    assert rt.handle_slash_command("/mount nope.py") == {"ok": False, "error": "Workspace file not found: nope.py"}

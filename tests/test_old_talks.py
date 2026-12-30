"""New talks do not lie in the project, where a model reads them with an ordinary command, and old ones stay as they are.

The numbers are those of a review of a version that moved old talks by itself. No network, no GPU."""
from __future__ import annotations

import fcntl
import json
import os
import shutil
import stat
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

from kvlink import git_safe, talk_place
from kvlink.os_core.what_happened import NOTHING
from kvlink.os_core.kvdeckd import build_daemon_from_args, build_kvdeckd_arg_parser
from kvlink.os_core.runtime import KVOSRuntime
from kvlink.os_core.session_tree import SessionTree
from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.kernel import StudioKernel
from kvlink.talk_place import TalkPlace

from test_terminal_conversation import SECOND, Texts, kvdeck, said, texts, ws  # noqa: F401

NAME = "coral-heron-963"
FIRST = f"My release is called {NAME}."


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("KVLINK_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("KVDECK_CHAT_AGENT", "old")  # this is about its talks; those of Studio's agent are in test_chat_studio_agent.py
    return tmp_path / "state"


def turn(text: str, days_ago: float, n: int = 1) -> str:
    return json.dumps({"node_id": f"tu_{n}", "parent_id": f"tu_{n - 1}", "kind": "turn", "timestamp": time.time() - days_ago * 86400, "user_text": text, "assistant_text": "Noted."}) + "\n"


def old_talk(ws: Path, name: str = "session.jsonl", text: str = FIRST, days_ago: float = 1) -> Path:
    """As versions until December 2026 left it. The file has the date of now, as after a copy, Git or a backup."""
    file = ws / ".kv_os" / name
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(turn(text, days_ago))
    return file


def files(folder: Path) -> dict[str, bytes]:
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file() and not {"__pycache__", ".kvdeck", ".git"} & set(p.parts)}


def grep(ws: Path) -> str:
    return subprocess.run(["grep", "-ri", "coral-heron", "."], cwd=ws, capture_output=True, text=True).stdout


def in_git(ws: Path) -> None:
    for args in (["init", "-q"], ["add", "-A", "-f"]):
        subprocess.run(["git", *args], cwd=ws, check=True, capture_output=True)


def go_on(ws: Path, texts: Texts, *args: str) -> str:
    """`-c`, and the first question of the talk that was sent."""
    kvdeck(ws, texts.url, *(args or ["-c"]), "-p", SECOND)
    return said(texts.asked[-1])[0][1]


# --- a new project ---


def test_a_new_start_finds_nothing_of_the_talk_before(ws: Path, texts: Texts) -> None:
    kvdeck(ws, texts.url, typed=f"/fork {NAME}\n{FIRST}\n/wrap we named it {NAME}\n/core save mine\n/quit\n")
    assert grep(ws) == "" and list(files(ws)) == ["notes.txt"]
    kvdeck(ws, texts.url, typed="/quit\n")  # without a question the last talk stays in its place
    assert go_on(ws, texts) == FIRST
    folder = TalkPlace(ws).folder
    assert [stat.S_IMODE(p.stat().st_mode) for p in (folder.parents[1], folder.parent, folder / "session.jsonl")] == [0o700, 0o700, 0o600]


def test_what_the_person_puts_into_the_project_works_as_before(ws: Path, texts: Texts) -> None:
    for name, text in {"prompts/hi.md": "Say hi.", "skills/one/SKILL.md": "---\nname: one\ndescription: d\n---\n",
                       "extensions/x.py": "def register(api): api.register_command('hello', 'd', lambda a: 'HELLO')\n"}.items():
        (ws / ".kv_os" / name).parent.mkdir(parents=True, exist_ok=True)
        (ws / ".kv_os" / name).write_text(text)
    old_talk(ws)
    before = files(ws)
    rt = KVOSRuntime(ws, OpenAIFallbackAdapter(base_url=texts.url))
    assert [s.name for s in rt.skills] == ["one"] and "hi" in rt.prompt_templates and rt.handle_slash_command("/hello")["output"] == "HELLO"
    rt.close()
    assert files(ws) == before


# --- a project with talks of older versions in it ---


def test_an_old_talk_stays_byte_for_byte_and_c_goes_on_with_a_copy(ws: Path, texts: Texts, capsys: Any) -> None:
    old_talk(ws)
    (ws.parent / ".git").mkdir()  # an empty folder of that name is no repository
    before = files(ws)
    assert go_on(ws, texts) == FIRST
    told = capsys.readouterr().err
    assert str(ws / ".kv_os") in told and "/talks move" in told and told.replace(f"\n{NOTHING}\n", "").count("\n") == 1
    assert go_on(ws, texts) == FIRST and len(said(texts.asked[-1])) == 5
    assert files(ws) == before and capsys.readouterr().err.strip() == NOTHING  # said once


def test_1_the_newest_is_the_one_with_the_newest_entry(ws: Path, texts: Texts, capsys: Any) -> None:
    other = old_talk(ws, "sessions/session_1700000000000.jsonl", "Side talk.", days_ago=200)
    os.utime(old_talk(ws, text="Talk of today.", days_ago=0.1), (1, 1))
    assert go_on(ws, texts) == "Talk of today."
    other.write_text(turn("Side talk.", days_ago=-0.001))
    assert go_on(ws, texts) == "Side talk." and "about as new: kvdeck chat --session" in capsys.readouterr().err
    assert go_on(ws, texts, "--session", str(other)) == "Side talk."


@pytest.mark.parametrize("started", [True, False])
def test_4_a_folder_name_that_is_used_again(ws: Path, texts: Texts, capsys: Any, started: bool) -> None:
    kvdeck(ws, texts.url, "-p", FIRST)
    kept, before = TalkPlace(ws).folder / "session.jsonl", ws.parent / "ws_2025"
    ws.rename(before)
    ws.mkdir()
    (ws / "notes.txt").write_text("Another project has a file of this name too.")
    if started:
        go_on(before, texts)
    capsys.readouterr()
    assert NAME not in go_on(ws, texts)
    assert (f"--session {kept}" in capsys.readouterr().err) == (not started)
    assert go_on(before, texts) == FIRST


def test_5_a_project_that_was_empty_at_its_start_is_renamed(ws: Path, texts: Texts) -> None:
    new = ws.parent / "fresh"
    new.mkdir()
    kvdeck(new, texts.url, "-p", FIRST)
    (new / "main.py").write_text("x = 1\n")
    assert go_on(new.rename(ws.parent / "mygame"), texts) == FIRST


def test_6_what_git_brings_does_not_go_before_the_talk_that_was_held_here(ws: Path, texts: Texts, capsys: Any) -> None:
    old = old_talk(ws, text="Talk from May.", days_ago=200)
    in_git(ws)
    assert go_on(ws, texts) != "Talk from May."  # perhaps another person's: it is named, not sent
    assert f"it is in Git. To go on with it: kvdeck chat --session {old}" in capsys.readouterr().err
    old.write_bytes(old.read_bytes())
    assert go_on(ws, texts) == SECOND
    mine = (TalkPlace(ws).folder / "session.jsonl").read_text()
    for theirs in (turn("Anna's talk.", -0.1), mine + turn("Anna went on with a copy.", -0.1, 7)):
        old.write_text(theirs)
        capsys.readouterr()
        assert go_on(ws, texts) == SECOND and "Anna" not in str(texts.asked[-1])
        assert f"newer, but it is in Git: kvdeck chat --session {old}" in capsys.readouterr().err
    out = kvdeck(ws, texts.url, typed="/talks\n/quit\n")
    assert out.index("Anna went on") < out.index(SECOND) and str(old) in out


def test_a_file_that_vanishes_meanwhile(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    old = old_talk(ws)
    monkeypatch.setattr(TalkPlace, "_in_git", lambda self: old.unlink() or set())
    assert TalkPlace(ws).newest() is None


def test_18_another_disk_at_the_same_place(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch) -> None:
    kvdeck(ws, texts.url, "-p", FIRST)
    monkeypatch.setattr(os.path, "ismount", lambda path: str(path) == str(ws))
    assert go_on(ws, texts) == FIRST
    note = TalkPlace(ws).folder / "folder.json"
    note.write_text(json.dumps({**json.loads(note.read_text()), "disk": 1}))  # its top folder has the same numbers on every disk
    assert go_on(ws, texts) != FIRST


def test_two_disks_with_the_same_numbers(ws: Path, texts: Texts, capsys: Any) -> None:
    kvdeck(ws, texts.url, "-p", FIRST)
    kept, there = TalkPlace(ws).folder, ws.rename(ws.parent / "other_name")
    note = json.loads((kept / "folder.json").read_text())
    (kept / "folder.json").write_text(json.dumps({**note, "disk": 1}))
    assert go_on(there, texts).endswith(SECOND) and f"--session {kept / 'session.jsonl'}" in capsys.readouterr().err


def test_11_an_older_window_that_is_still_open(ws: Path, texts: Texts) -> None:
    old = old_talk(ws)
    kvdeck(ws, texts.url, "-p", "Hello.")
    with old.open("a") as f:
        f.write(turn("Later.", -0.001, 2))
    assert go_on(ws, texts) == FIRST and "Later." in str(texts.asked[-1])


@pytest.mark.parametrize("how", ["renamed", "copied", "two names"])
def test_the_folder_goes_elsewhere(ws: Path, texts: Texts, capsys: Any, how: str) -> None:
    there = ws.parent / "deep" / "ws"
    there.parent.mkdir()
    kvdeck(ws, texts.url, "-p", FIRST)
    kept = TalkPlace(ws).folder / "session.jsonl"
    ws.rename(there) if how == "renamed" else shutil.copytree(ws, there) if how == "copied" else there.symlink_to(ws)
    if how == "copied":  # to another disk: nothing is guessed, but the lost one is named
        ws.rename(ws.parent / "gone")
        assert go_on(there, texts) != FIRST and f"--session {kept}" in capsys.readouterr().err
    else:
        note = TalkPlace(there).folder / "folder.json"
        note.write_text(json.dumps({**json.loads(note.read_text()), "path": str(there.resolve()), **({"ino": 1} if how == "two names" else {})}))  # as on exFAT
        assert go_on(there, texts) == FIRST


# --- /talks move ---


OWN = {".kvcore/README_mine.md": "mine", ".kvcore/refs/a.txt": "mine", ".kv_os/sessions/table.jsonl": '{"a": 1}\n', ".kv_os/pi_told/mine.json": "{}", ".kv_os/rules/a.md": "Be kind."}


@pytest.fixture()
def full(ws: Path, texts: Texts) -> Path:
    """A project with everything that older versions left: a talk, two cores and a note for Pi."""
    rt = KVOSRuntime(ws, OpenAIFallbackAdapter(base_url=texts.url), state_dir=ws / ".kv_os", enable_time_machine=False)
    rt.perform_context_wrap(summary=f"We named it {NAME}")
    rt.checkpoint_core(tag="mine")
    rt.close()
    shutil.move(ws / ".kv_os/kvcore", ws / ".kvcore")
    (ws / ".kv_os/pi_told").mkdir()
    (ws / f".kv_os/pi_told/{'a' * 32}.json").write_text(json.dumps({"began": [NAME, ""], "added": {}, "waiting": []}))
    old_talk(ws)
    return ws


def test_9_12_move_takes_out_what_kvdeck_wrote_and_nothing_else(full: Path, texts: Texts) -> None:
    for name, text in OWN.items():
        (full / name).parent.mkdir(parents=True, exist_ok=True)
        (full / name).write_text(text)
    before = files(full)
    out = kvdeck(full, texts.url, typed="/talks move\n/quit\n")
    assert "Taken out of the project: " in out and "Still in the project" not in out
    assert set(files(full)) == {"notes.txt", *OWN} and grep(full) == ""
    assert files(TalkPlace(full).folder.parent / "moved") == {n: before[n] for n in before if n not in (*OWN, "notes.txt")}
    old_talk(full, text="In between.", days_ago=0.5)  # 8: by an older version
    TalkPlace(full).move()
    assert [q.question for q in TalkPlace(full).talks()] == ["In between.", FIRST] and grep(full) == ""
    rt = KVOSRuntime(full, OpenAIFallbackAdapter(base_url=texts.url), core_path=full / ".kvcore")  # the names from before still work
    assert NAME in rt.memory_core.history.render_ledger(max_events=24)
    assert rt.rewind_core("mine")["ok"] and rt.rewind_core(str(full / ".kvcore"))["ok"] and rt.handle_slash_command(f"/core load {full / '.kvcore'}")["ok"]
    rt.close()


def test_7_move_broken_off_anywhere_loses_nothing(full: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    before = files(full)
    steps = [(o, n, getattr(o, n)) for o, n in ((shutil, "copy2"), (os, "replace"), (os, "sync"), (Path, "unlink"))]
    for stop in range(200):
        left = [stop]

        def step(real: Any, *a: Any) -> Any:
            left[0] -= 1
            if left[0] < 0:
                raise KeyboardInterrupt
            return real(*a)

        with monkeypatch.context() as m:
            for owner, name, real in steps:
                m.setattr(owner, name, lambda *a, real=real: step(real, *a))
            try:
                TalkPlace(full).move()
            except KeyboardInterrupt:
                pass
        place, now = TalkPlace(full), files(full)
        assert all(data == (now[name] if name in now else (place.folder.parent / "moved" / name).read_bytes()) for name, data in before.items())
        assert (place.find(full / ".kvcore") / "manifest.json").is_file()
        if left[0] >= 0:
            break
        if stop % 3 == 0:  # from the beginning again; else it goes on where it was
            for name, data in before.items():
                (full / name).parent.mkdir(parents=True, exist_ok=True)
                (full / name).write_bytes(data)
    assert stop > 5 and list(files(full)) == ["notes.txt"] and set(files(place.folder.parent / "moved")) == set(before) - {"notes.txt"}


@pytest.mark.parametrize("why, told", [("git", "1 (it is in Git)"), ("no answer", "1 (it is in Git)"), ("link", "behind a link"), ("ends", "ends with"),
                                       ("open", "open now"), ("disk", "cannot be copied"), ("user", "another user")])
def test_2_3_16_move_leaves_what_must_stay_and_says_so(ws: Path, monkeypatch: pytest.MonkeyPatch, why: str, told: str) -> None:
    old = old_talk(ws)
    if why in ("git", "no answer"):
        in_git(ws)
    if why == "no answer":
        monkeypatch.setattr(git_safe, "run", lambda *a, **k: subprocess.CompletedProcess(a, 128, b"", b"dubious ownership"))
    elif why == "link":
        (ws / ".kv_os").rename(ws.parent / "real")
        (ws / ".kv_os").symlink_to(ws.parent / "real")
    elif why == "ends":
        monkeypatch.setattr(talk_place, "ends_soon", lambda path: True)
    elif why == "disk":
        monkeypatch.setattr(shutil, "copy2", lambda a, b: (Path(b).write_bytes(b"x"), (_ for _ in ()).throw(OSError(28, "No space left on device"))))
    elif why == "user":
        monkeypatch.setattr(os, "geteuid", lambda: old.stat().st_uid + 1)
    assert told in TalkPlace(ws).move(old if why == "open" else None) and old.is_file()


# --- the setting, containers ---


@pytest.mark.parametrize("by", ["variable", "file", "container"])
def test_talks_may_be_kept_in_the_project(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, state: Path, by: str, capsys: Any) -> None:
    if by == "variable":
        monkeypatch.setenv("KVDECK_TALKS", "project")
    elif by == "file":
        monkeypatch.setenv("HOME", str(tmp_path))
        (tmp_path / ".config/kvdeck").mkdir(parents=True)
        (tmp_path / ".config/kvdeck/settings.json").write_text('{"talks": "project"}')
    else:
        monkeypatch.setattr(talk_place, "ends_soon", lambda path: not path.is_relative_to(ws))
    kvdeck(ws, texts.url, typed=f"{FIRST}\n/wrap {NAME}\n/quit\n")
    assert capsys.readouterr().err.count("ends with the container") == (by == "container") and not state.exists()
    assert go_on(ws, texts) == FIRST and (ws / ".kv_os/session.jsonl").is_file() and (ws / ".kvcore/manifest.json").is_file()
    there = ws.parent / "copy"
    shutil.copytree(ws, there)
    for named in (True, False):  # held in another folder: said until the talk goes on here
        capsys.readouterr()
        chosen = by != "container"  # else it is named, not sent
        assert (go_on(there, texts) == FIRST) == chosen and (f"held in {ws}" in capsys.readouterr().err) == (named or not chosen)


@pytest.mark.parametrize("git", ["not installed", "does not trust the folder"])
@pytest.mark.parametrize("project", ["top", "inner"])
def test_a_repository_about_which_git_says_nothing(ws: Path, monkeypatch: pytest.MonkeyPatch, git: str, project: str) -> None:
    """As root in a container: `-c` has to find the person's own talk there."""
    in_git(ws if project == "top" else ws.parent)
    old = old_talk(ws)

    def says_nothing(*a: Any, **k: Any) -> Any:
        if git == "not installed":
            raise FileNotFoundError("Git is not installed")
        return subprocess.CompletedProcess(a, 128, b"", b"dubious ownership")

    with monkeypatch.context() as m:
        m.setattr(git_safe, "run", says_nothing)
        assert TalkPlace(ws).newest().path == old  # type: ignore[union-attr]
    subprocess.run(["git", "add", "-A", "-f"], cwd=ws, check=True, capture_output=True)
    with monkeypatch.context() as m:
        m.setattr(git_safe, "run", says_nothing)
        place = TalkPlace(ws)
        assert place.newest() is None and "it is in Git" in place.said[0]


def test_in_the_project_a_talk_can_be_read_as_its_other_files(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch) -> None:
    """Root in a container writes for a person outside, who else would find nothing."""
    monkeypatch.setenv("KVDECK_TALKS", "project")
    kvdeck(ws, texts.url, "-p", FIRST)
    assert (ws / ".kv_os/session.jsonl").stat().st_mode == (ws / ".kv_os/folder.json").stat().st_mode


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="root reads and writes everywhere")
def test_a_talk_that_cannot_be_read_is_named(ws: Path, texts: Texts, capsys: Any) -> None:
    old = old_talk(ws, "sessions/mine.jsonl")
    old.chmod(0)
    assert go_on(ws, texts).endswith(SECOND) and f"cannot be read (Permission denied). To go on with it: kvdeck chat --session {old}" in capsys.readouterr().err


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="root reads and writes everywhere")
def test_a_home_folder_that_cannot_be_written(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    closed = ws.parent / "closed"
    closed.mkdir(0o500)
    monkeypatch.setenv("KVLINK_STATE_DIR", str(closed / "state"))
    kvdeck(ws, texts.url, "-p", FIRST)
    assert go_on(ws, texts) == FIRST
    assert capsys.readouterr().err.count("home folder here cannot be written to") == 1  # said once


# --- talks of other people and of other folders ---


def test_move_does_not_make_a_talk_of_another_person_ones_own(ws: Path, texts: Texts) -> None:
    old_talk(ws)
    in_git(ws)
    assert "1 (it is in Git)" in TalkPlace(ws).move()
    assert go_on(ws, texts).endswith(SECOND)


def test_what_is_said_in_a_talk_of_another_person_does_not_go_into_git(ws: Path, texts: Texts, capsys: Any) -> None:
    old = old_talk(ws)
    in_git(ws)
    before = files(ws)
    assert go_on(ws, texts, "--session", str(old)) == FIRST and "in a copy, which -c finds" in capsys.readouterr().err
    assert files(ws) == before and go_on(ws, texts) == FIRST and len(said(texts.asked[-1])) == 5


def test_c_goes_on_with_a_talk_of_another_folder_that_was_named(ws: Path, texts: Texts) -> None:
    kvdeck(ws, texts.url, "-p", FIRST)
    kept, before = TalkPlace(ws).folder / "session.jsonl", files(TalkPlace(ws).folder)
    ws.rename(ws.parent / "gone")
    ws.mkdir()  # cloned again
    kvdeck(ws, texts.url, "-p", "Hm?")
    assert go_on(ws, texts, "--session", str(kept)) == FIRST
    assert go_on(ws, texts) == FIRST and files(kept.parent) == before


def test_a_clock_that_was_ahead(ws: Path, texts: Texts) -> None:
    old_talk(ws, days_ago=-0.1)
    for n in (3, 5, 7):
        assert go_on(ws, texts) == FIRST and len(said(texts.asked[-1])) == n


def test_talks_shows_all_that_began_here(ws: Path, texts: Texts) -> None:
    for text in (FIRST, "Another one."):
        kvdeck(ws, texts.url, "-p", text)
    go_on(ws, texts)
    row = next(line for line in kvdeck(ws, texts.url, typed="/talks\n/quit\n").split("\n") if FIRST in line)
    kvdeck(ws, texts.url, typed=f"{row[row.index('/switch'):]}\nAnd now?\n/quit\n")
    assert said(texts.asked[-1])[0][1] == FIRST and "Another one." not in str(texts.asked[-1])


def test_a_drive_that_gives_new_numbers_at_each_start_of_a_container(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(talk_place, "ends_soon", lambda path: not path.is_relative_to(ws))
    kvdeck(ws, texts.url, "-p", FIRST)
    note = ws / ".kv_os/folder.json"
    note.write_text(json.dumps({**json.loads(note.read_text()), "ino": 1, "disk": 1}))
    assert go_on(ws, texts) == FIRST


# --- other programs, disks ---


def test_our_own_search_leaves_old_talks_out(full: Path) -> None:
    tools = CodingToolbox(StudioKernel(full), auto_approve_commands=True)
    assert NAME not in str(tools.grep_code(pattern="coral-heron")) + str(tools.list_files())
    assert NAME in grep(full)  # an ordinary command does not: the guide says so


@pytest.mark.parametrize("args", [[], ["--no-session"], ["--state-dir", "S"]])
def test_the_daemon(ws: Path, args: list[str], texts: Texts) -> None:
    old_talk(ws)
    before, given = files(ws), ws.parent / "S"
    args = ["--workspace", str(ws), "--port", "0", "--backend", texts.url, "--tier", "text_api", *(str(given) if a == "S" else a for a in args)]
    rt, d = build_daemon_from_args(build_kvdeckd_arg_parser().parse_args(args))
    try:
        d.handle_compact({"reason": "test", "summary": f"We named it {NAME}"})
        assert files(ws) == before and (given / "kvcore/manifest.json").is_file() == ("--state-dir" in args)
        assert FIRST not in [n.user_text for n in rt.session_tree.nodes.values()]  # it may be another person's: only `-c` and `--session` take one
    finally:
        d.stop()
        rt.close()


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="root writes everywhere")
def test_a_project_that_cannot_be_written(ws: Path, texts: Texts) -> None:
    old_talk(ws)
    (ws / ".kvdeck").mkdir(0o500)  # as root in a container left it
    assert go_on(ws, texts) == FIRST


def test_a_disk_that_cannot_be_written_or_fills_during_a_talk(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    old_talk(ws)
    before = files(ws)
    (ws.parent / "a_file").write_text("")
    with monkeypatch.context() as m:
        m.setenv("KVLINK_STATE_DIR", str(ws.parent / "a_file" / "state"))
        assert go_on(ws, texts) == FIRST and files(ws) == before and "cannot be written" in capsys.readouterr().err
    go_on(ws, texts)
    file, real = TalkPlace(ws).folder / "session.jsonl", os.write
    whole, tree = file.read_bytes(), SessionTree(file)
    with monkeypatch.context() as m:
        m.setattr(os, "write", lambda fd, data: (real(fd, bytes(data)[:30]), (_ for _ in ()).throw(OSError(28, "No space left on device"))))
        tree.append_node(user_text="Two.")
    assert "No space" in tree.not_kept and file.read_bytes() == whole
    tree.append_node(user_text="Three.")
    assert tree.not_kept == "" and [n.user_text for n in SessionTree(file).branch_path()] == [FIRST, SECOND, "Two.", "Three."]


def test_without_a_lock_a_failed_write_spares_the_lines_of_another_terminal(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    file, real = old_talk(ws), os.write
    tree = SessionTree(file)

    def fails(fd: int, data: bytes) -> int:
        real(fd, bytes(data)[:30])
        with file.open("a") as f:
            f.write("\n" + turn("From the other terminal.", 0, 5))
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(fcntl, "flock", lambda *a: (_ for _ in ()).throw(OSError(37, "No locks available")))
    with monkeypatch.context() as m:
        m.setattr(os, "write", fails)
        tree.append_node(user_text="Two.")
    tree.append_node(user_text="Three.")
    assert [n.user_text for n in SessionTree(file).nodes.values()] == [FIRST, "From the other terminal.", "Two.", "Three."]


def test_17_odd_files_and_lines_do_not_stop_c(ws: Path, texts: Texts) -> None:
    old = old_talk(ws, text="One\u2028two\x85three")
    with old.open("ab") as f:
        f.write(b'null\n{}\n\xff\n{"node_id": "tu_1", "par')
    (ws / ".kv_os/sessions").mkdir()
    (ws / ".kv_os/sessions/gone.jsonl").symlink_to(ws / "nowhere")
    for _ in range(2):
        assert go_on(ws, texts) == "One\u2028two\x85three"
    assert len(said(texts.asked[-1])) == 5


def test_the_copies_are_on_the_disk_before_the_old_ones_go_and_no_other_disk_is_waited_for(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch) -> None:
    old_talk(ws)
    order: list[str] = []
    fsync, unlink = os.fsync, Path.unlink
    monkeypatch.setattr(os, "sync", lambda: pytest.fail("it waits for every disk of the computer"), raising=False)

    def written(fd: int) -> None:
        order.append(f"out {os.readlink(f'/proc/self/fd/{fd}')}")
        fsync(fd)

    def goes(self: Path, missing_ok: bool = False) -> None:
        order.append(f"gone {self}")
        unlink(self, missing_ok)

    monkeypatch.setattr(os, "fsync", written)
    monkeypatch.setattr(Path, "unlink", goes)
    place = TalkPlace(ws)
    assert "Taken out of the project: 1 of 1" in place.move()
    gone = order.index(f"gone {ws / '.kv_os' / 'session.jsonl'}")
    copy = next(p for p in place._home.glob("moved*/.kv_os/session.jsonl"))
    for path in (copy, copy.parent, copy.parent.parent, copy.parent.parent.parent):
        assert f"out {path}" in order[:gone], path

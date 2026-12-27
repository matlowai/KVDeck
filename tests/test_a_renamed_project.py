"""A project folder that was renamed keeps what Studio and `kvdeck chat` have kept for it. Real kernels, a pretended model."""
from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from kvlink import known_folder
from kvlink.os_core import cli
from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.cuts import list_for_chat, project_name
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.kernel import StudioKernel

from test_terminal_conversation import Texts, texts  # noqa: F401

SECRET = "the price is 4711"


@pytest.fixture()
def opened(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[Path], StudioKernel]]:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for name in ("KVDECK_CHAT_AGENT", "KVDECK_TALKS", "KVLINK_STATE_DIR", "XDG_STATE_HOME", "XDG_CONFIG_HOME"):
        monkeypatch.delenv(name, raising=False)
    them: list[StudioKernel] = []

    def go(folder: Path) -> StudioKernel:
        for k in them:
            k.close()
        them[:] = [StudioKernel(folder, adapter=OpenAIFallbackAdapter(base_url="http://127.0.0.1:9"), guardrails=GuardrailsEngine(folder))]
        return them[0]

    yield go
    for k in them:
        k.close()


def project(folder: Path, name: str = "a.py") -> Path:
    folder.mkdir()
    (folder / name).write_text(f"x = 1\n# {SECRET}\ny = 2\n")
    return folder


def used(k: StudioKernel) -> str:
    """A conversation, a loaded file that can be taken back, a setting, a switch, and a passage that is cut out."""
    tid = str(k.create_thread(title="About the shop")["id"])
    k.mount_file("a.py")
    k.config_store.update({"agent_commands": "ask"})
    k.guardrails.switches.set("hide_keys", False)
    return tid


def has_it(k: StudioKernel, tid: str) -> tuple[bool, bool, bool, bool]:
    return tid in k.threads, any("a.py" in e["label"] for e in k.undo_stack), k.config_store.get("agent_commands") == "ask", k.guardrails.switches.look("hide_keys") == (False, "project")


def test_studio_finds_everything_after_a_rename(tmp_path: Path, opened: Callable[[Path], StudioKernel]) -> None:
    was = project(tmp_path / "shop")
    tid = used(opened(was))
    now = was.rename(tmp_path / "store")
    assert has_it(opened(now), tid) == (True, True, True, True)
    again = now.rename(tmp_path / "warehouse")
    assert has_it(opened(again), tid) == (True, True, True, True)


def test_a_new_folder_of_the_old_name_begins_empty(tmp_path: Path, opened: Callable[[Path], StudioKernel]) -> None:
    """Also if it is opened before the renamed one. And a copy is a project of its own."""
    was = project(tmp_path / "shop")
    tid = used(opened(was))
    now = was.rename(tmp_path / "store")
    new = project(tmp_path / "shop", "other.py")
    assert has_it(opened(new), tid)[:3] == (False, False, False)
    assert has_it(opened(now), tid)[:3] == (True, True, True)
    copy = Path(shutil.copytree(now, tmp_path / "copy"))
    assert has_it(opened(copy), tid)[:3] == (False, False, False)


def test_the_same_path_from_a_backup_keeps_it(tmp_path: Path, opened: Callable[[Path], StudioKernel]) -> None:
    was = project(tmp_path / "shop")
    tid = used(opened(was))
    shutil.copytree(was, tmp_path / "backup")
    was.rename(tmp_path / "gone")
    shutil.rmtree(tmp_path / "gone")
    (tmp_path / "backup").rename(was)
    assert has_it(opened(was), tid) == (True, True, True, True)


def test_a_cut_passage_stays_out_after_a_rename(tmp_path: Path, opened: Callable[[Path], StudioKernel]) -> None:
    was = project(tmp_path / "shop")
    k = opened(was)
    k.mount_file("a.py")
    text = (was / "a.py").read_text()
    at = text.index(SECRET)
    assert k.cut_from_editor("a.py", at, at + len(SECRET), SECRET)["ok"]
    now = was.rename(tmp_path / "store")
    k = opened(now)
    assert SECRET not in k.mount_file("a.py")["brick"]["content"]
    assert len(list_for_chat(now, k.guardrails.audit_path).ids()) == 1  # and in the window's older agent


def test_a_state_from_before_the_notes_is_found_by_that_of_the_graph(tmp_path: Path, opened: Callable[[Path], StudioKernel]) -> None:
    """Older versions wrote down whose the graph is, and kept the rest by the path."""
    was = project(tmp_path / "shop")
    k = opened(was)
    tid = used(k)
    state = k.state_dir
    k.close()
    note = json.loads(next((state / "projects").glob("*.json")).read_text())
    shutil.rmtree(state / "projects")
    folder = state / "graph" / known_folder.of_the_path(was)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "folder.json").write_text(json.dumps(note))
    now = was.rename(tmp_path / "store")
    assert has_it(opened(now), tid)[:3] == (True, True, True)


def test_c_goes_on_after_a_rename(tmp_path: Path, opened: Any, texts: Texts, capsys: pytest.CaptureFixture[str]) -> None:  # noqa: F811
    def ask(folder: Path, *words: str) -> int:
        return cli.main(["chat", "--workspace", str(folder), "--backend", texts.url, "-p", *words], stdin=io.StringIO(""), stdout=io.StringIO())

    texts.says = ["FROM-BEFORE", "Second."]
    was = project(tmp_path / "shop")
    assert ask(was, "One") == 0
    assert ask(was.rename(tmp_path / "store"), "-c", "Two") == 0 and "FROM-BEFORE" in json.dumps(texts.asked[1])
    assert "does not find it" not in capsys.readouterr().err


def test_without_a_note_the_name_is_that_of_older_versions(tmp_path: Path) -> None:
    folder = project(tmp_path / "shop")
    assert project_name(folder, tmp_path / "state") == project_name(folder) and not (tmp_path / "state").exists()


def test_of_many_projects_only_those_that_fit_are_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state, read = tmp_path / "state", []
    for i in range(5):
        known_folder.claim(project(tmp_path / f"p{i}"), state)
    was, real = tmp_path / "p3", known_folder._note
    monkeypatch.setattr(known_folder, "_note", lambda file: (read.append(file), real(file))[1])
    now = was.rename(tmp_path / "other")
    assert known_folder.name_of(now, state) == known_folder.of_the_path(was) and len(read) == 1
    known_folder.claim(now, state)
    assert len(list((state / "projects").iterdir())) == 5


def test_the_older_agent_takes_the_settings_along(tmp_path: Path, opened: Any, texts: Texts, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """Where nothing is kept for a project, nothing is written down either."""
    def ask(folder: Path) -> int:
        return cli.main(["chat", "--workspace", str(folder), "--backend", texts.url, "-p", "Go"], stdin=io.StringIO(""), stdout=io.StringIO())

    was = project(tmp_path / "shop")
    k = opened(was)
    used(k)
    state, notes = k.state_dir, k.state_dir / "projects"
    k.close()
    monkeypatch.setenv("KVDECK_CHAT_AGENT", "old")
    now = was.rename(tmp_path / "store")
    assert ask(now) == 0 and known_folder.name_of(now, state) == known_folder.of_the_path(was)
    assert GuardrailsEngine(now).switches.look("hide_keys") == (False, "project") and len(list(notes.iterdir())) == 1
    assert ask(project(tmp_path / "other")) == 0 and len(list(notes.iterdir())) == 1


# --- what a fresh reader found ---


def held(k: StudioKernel) -> str:
    """A conversation and a cut."""
    tid = str(k.create_thread(title="Private")["id"])
    name = next(p.name for p in k.workspace_root.glob("*.py"))
    k.mount_file(name)
    text = (k.workspace_root / name).read_text()
    assert k.cut_from_editor(name, text.index(SECRET), text.index(SECRET) + len(SECRET), SECRET)["ok"]
    return tid


def there(k: StudioKernel, tid: str) -> tuple[bool, bool]:
    name = next(p.name for p in k.workspace_root.glob("*.py"))
    return tid in k.threads, SECRET in k.mount_file(name)["brick"]["content"]


@pytest.fixture(params=["birth", "no birth"])
def disk(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    """Some disks do not tell when a folder was made."""
    if request.param == "no birth":
        monkeypatch.setattr(known_folder, "born", lambda *_: 0)
    return str(request.param)


def saved_by_replacing(folder: Path) -> None:
    for file in list(folder.glob("*.py")):
        (new := folder / "new.tmp").write_text(file.read_text() + "z = 3\n")
        new.replace(file)


@pytest.mark.parametrize("what", ["its only file renamed", "saved, folder renamed", "begun empty, folder renamed"])
def test_it_is_the_same_folder_whatever_happens_in_it(tmp_path: Path, opened: Callable[[Path], StudioKernel], disk: str, what: str) -> None:
    folder = tmp_path / "shop"
    if what.startswith("begun"):
        folder.mkdir()
        k = opened(folder)
        (folder / "a.py").write_text(f"# {SECRET}\n")
    else:
        k = opened(project(folder))
    tid = held(k)
    k.close()
    if what.startswith("its"):
        (folder / "a.py").rename(folder / "b.py")
    else:
        saved_by_replacing(folder)
        folder = folder.rename(tmp_path / "store")
    assert there(opened(folder), tid) == (True, False)


@pytest.mark.parametrize("said", ["", "{\"path\": \"/x", "[]"])
def test_a_note_that_broke_off(tmp_path: Path, opened: Callable[[Path], StudioKernel], said: str) -> None:
    folder = project(tmp_path / "shop")
    k = opened(folder)
    tid = held(k)
    k.close()
    next((k.state_dir / "projects").glob("*.json")).write_text(said)
    assert there(opened(folder), tid) == (True, False)


def test_a_new_project_with_the_same_names_beside_the_renamed_one(tmp_path: Path, opened: Callable[[Path], StudioKernel], disk: str) -> None:
    was = project(tmp_path / "shop")
    tid = held(opened(was))
    opened(was).close()
    now = was.rename(tmp_path / "shop-old")
    new = project(tmp_path / "shop")
    assert tid not in opened(new).threads
    assert there(opened(now), tid) == (True, False)


def test_a_folder_that_comes_back_from_elsewhere_keeps_its_cuts(tmp_path: Path, opened: Callable[[Path], StudioKernel]) -> None:
    """It was not beside the new one, so that one looked like a backup and got the conversations. What is hidden stays hidden in both."""
    was = project(tmp_path / "shop")
    tid = held(opened(was))
    (tmp_path / "attic").mkdir()
    opened(was).close()
    now = was.rename(tmp_path / "attic" / "shop")
    assert there(opened(project(tmp_path / "shop")), tid) == (True, False)
    assert there(opened(now), tid) == (False, False)
    assert there(opened(now), tid) == (False, False)


def test_an_empty_folder_tells_nothing(tmp_path: Path, opened: Callable[[Path], StudioKernel]) -> None:
    was = tmp_path / "shop"
    was.mkdir()
    k = opened(was)
    tid = str(k.create_thread(title="Private")["id"])
    k.close()
    was.rename(tmp_path / "gone")
    shutil.rmtree(tmp_path / "gone")
    assert tid not in opened(project(tmp_path / "shop")).threads


def test_the_number_of_a_folder_that_is_gone_is_used_again(tmp_path: Path) -> None:
    folder = known_folder.KnownFolder(project(tmp_path / "shop"))
    note = {**folder._whose(), "path": str(tmp_path / "another")}
    assert folder._is_mine(note) and (not note["born"] or not folder._is_mine({**note, "born": note["born"] - 1}))


def test_settings_stay_with_their_project(tmp_path: Path, opened: Callable[[Path], StudioKernel]) -> None:
    a, b = project(tmp_path / "a"), project(tmp_path / "b")
    opened(a).guardrails.switches.set("hide_secret_files", False)
    opened(b).guardrails.switches.set("hide_secret_files", True)
    a.rename(tmp_path / "t")
    b.rename(a)
    (tmp_path / "t").rename(b)
    assert opened(a).guardrails.switches.look("hide_secret_files") == (True, "project")
    assert opened(b).guardrails.switches.look("hide_secret_files") == (False, "project")
    b.rename(tmp_path / "c")
    assert opened(project(tmp_path / "b")).guardrails.switches.look("hide_secret_files") == (True, "default")


def test_settings_of_older_versions_are_found_and_go_along(tmp_path: Path, opened: Callable[[Path], StudioKernel]) -> None:
    folder = project(tmp_path / "shop")
    k = opened(folder)
    path = k.guardrails.switches.path
    path.write_text(json.dumps({"projects": {str(folder): {"switches": {"hide_keys": False}}}}))
    assert k.guardrails.switches.look("hide_keys") == (False, "project")
    now = folder.rename(tmp_path / "store")
    k = opened(now)
    assert k.guardrails.switches.look("hide_keys") == (False, "project")
    k.guardrails.switches.set("hide_keys", None)
    assert k.guardrails.switches.look("hide_keys") == (True, "default") and list(json.loads(path.read_text())["projects"]) == [k.state_name]


def test_what_was_forgotten_is_known_after_a_backup_was_put_back(tmp_path: Path, opened: Callable[[Path], StudioKernel]) -> None:
    folder = project(tmp_path / "shop")
    k = opened(folder)
    k.forget_brick(k.mount_file("a.py")["brick"]["id"])
    k.close()
    shutil.copytree(folder, tmp_path / "backup")
    shutil.rmtree(folder)
    (tmp_path / "backup").rename(folder)
    assert "a.py" in opened(folder).forgotten_since.talks(anew=True).forgotten()


def test_many_programs_start_at_once_on_a_renamed_folder(tmp_path: Path) -> None:
    state = tmp_path / "state"
    was = project(tmp_path / "shop")
    name = known_folder.name_of(was, state)
    known_folder.claim(was, state)
    for i in range(6):
        was = was.rename(tmp_path / f"store{i}")
        code = f"from pathlib import Path; from kvlink import known_folder as f; a = Path({str(was)!r}), Path({str(state)!r}); print(f.name_of(*a)); f.claim(*a)"
        them = [subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True, env={**os.environ, "PYTHONPATH": str(Path(cli.__file__).parents[2])}) for _ in range(8)]
        assert {p.communicate()[0].strip() for p in them} == {name}
    assert len(list((state / "projects").glob("*.json"))) == 1

"""Folders called build, dist or target: what Git has in them is source, and Undo knows what a command did to it. All else there is nobody's business."""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from kvlink.studio.coding_tools import CodingToolbox
from test_second_try import studio


@pytest.fixture
def k(tmp_path: Path) -> Any:
    made = studio(tmp_path, {})
    root = made.workspace_root
    for name, text in {"src/build/a.py": "A = 1\n", "src/build/in/b.py": "B = 1\n", "dist/c.js": "c\n", ".gitignore": "*.o\n.kv*\n"}.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    subprocess.run("git init -q; git add -A; git -c user.name=R -c user.email=r@example.org commit -qm x", shell=True, cwd=root, check=True)
    (root / "dist/mine.js").write_text("of the person, not in Git yet\n")
    (root / "dist/out.o").write_text("made by a compiler\n")
    yield made
    made.close()


def ran(k: Any, *commands: str) -> tuple[list[str], str]:
    box = CodingToolbox(k, auto_approve_commands=True, auto_approve_writes=True)
    box.run = k.agent_runs.begin("t")
    seen: set[str] = set()
    with k.steps_of_an_agent(box.run):
        for command in commands:
            seen |= set(box.execute("run_command", {"command": command}).get("mutated_paths") or ())
    k.agent_runs.end(box.run)
    return sorted(seen), box.run.id


def files(k: Any) -> dict[str, str]:
    return {p.relative_to(k.workspace_root).as_posix(): p.read_text() for d in ("src", "dist") for p in (k.workspace_root / d).rglob("*") if p.is_file()}


@pytest.mark.parametrize("commands, seen", [
    (["echo B=2 >> src/build/a.py"], ["src/build/a.py"]),
    (["echo B=2 >> src/build/in/b.py", "rm dist/c.js"], ["dist/c.js", "src/build/in/b.py"]),
    (["git rm -q src/build/in/b.py"], ["src/build/in/b.py"]),
    (["git rm -q --cached src/build/a.py", "echo B=2 >> src/build/a.py"], None),
    (["rm -r src/build"], ["src/build/a.py", "src/build/in/b.py"]),
])
def test_what_git_has_there_comes_back(k: Any, commands: list[str], seen: Any) -> None:
    before = files(k)
    named, run = ran(k, *commands)
    if seen is not None:
        assert named == seen and k.agent_runs.undo(run)["ok"]
        assert files(k) == before
    else:  # Git does not have it any more when it is changed
        k.agent_runs.undo(run)
        assert {f: t for f, t in files(k).items() if f != "src/build/a.py"} == {f: t for f, t in before.items() if f != "src/build/a.py"}


@pytest.mark.parametrize("commands", [
    ["git add dist/mine.js"], ["git add -A"], ["git add -f dist/out.o"], ["git add -A", "echo x >> dist/c.js"], ["git add -A && echo x >> dist/mine.js"],
    ["git add -A && git -c user.name=R -c user.email=r@example.org commit -qm y"], ["git stash -qu", "git stash pop -q"],
])
def test_a_file_of_the_person_there_is_never_taken_for_a_new_one(k: Any, commands: list[str]) -> None:
    before = files(k)
    named, run = ran(k, *commands)
    assert commands[0].startswith("git stash") or set(named) <= {"dist/c.js"}
    k.agent_runs.undo(run)
    after = files(k)
    assert after.keys() >= before.keys() and after["dist/mine.js"].startswith("of the person") and after["dist/out.o"] == before["dist/out.o"]


def test_a_new_one_is_new_if_all_was_looked_at(k: Any) -> None:
    before = files(k)
    named, run = ran(k, "echo n > src/build/new.py; git add -A")
    assert named == ["src/build/new.py"] and k.agent_runs.undo(run)["ok"] and files(k) == before


def test_what_a_compiler_makes_there_is_not_shown(k: Any) -> None:
    assert ran(k, "echo new > dist/new.o; echo other > dist/out.o")[0] == []


def test_a_file_can_have_such_a_name(k: Any) -> None:
    """A script called build is no folder with output: it is listed, commands run beside it, and Undo knows it."""
    root = k.workspace_root
    for name in ("target", "src/tools/dist"):
        (root / name).parent.mkdir(exist_ok=True)
        (root / name).write_text("#!/bin/sh\n")
    assert ran(k, "echo hi")[0] == []
    named, run = ran(k, "echo x >> target; echo x >> src/tools/dist; git add -A")
    assert named == ["src/tools/dist", "target"] and k.agent_runs.undo(run)["ok"]
    assert (root / "target").read_text() == (root / "src/tools/dist").read_text() == "#!/bin/sh\n"
    assert {"target", "src/tools/dist"} <= {*CodingToolbox(k).execute("list_files", {})["raw_text"].split("\n")}


@pytest.mark.parametrize("folder", ["node_modules/p", ".venv/lib/pip"])
def test_a_folder_of_other_programs_is_not_looked_at_because_git_has_a_dist_in_it(k: Any, folder: str) -> None:
    mine = k.workspace_root / folder / "mine.js"
    (mine.parent / "build").mkdir(parents=True)
    (mine.parent / "build/x.js").write_text("x\n")
    mine.write_text("of the person\n")
    named, run = ran(k, f"git add -Af && echo x >> {folder}/mine.js")
    k.agent_runs.undo(run)
    assert named == [] and mine.read_text().startswith("of the person")


def test_the_search_does_not_look_into_other_programs_either(k: Any) -> None:
    root = k.workspace_root
    for name in ("node_modules/p/dist/x.js", "node_modules/p/lib.js", "dist/c.js", "src/open.js"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("function zebra_crossing() { return 1 }\n")
    subprocess.run("git add -Af", shell=True, cwd=root, check=True)
    found = str(k.mem_search_query("zebra_crossing", top_k=20))
    assert "src/open.js" in found and "dist/c.js" in found and "node_modules" not in found


def test_so_many_there_that_others_would_not_be_looked_at(k: Any, monkeypatch: Any) -> None:
    monkeypatch.setattr("kvlink.studio.coding_tools.PICTURE_LIMIT", 20)
    for n in range(20):
        (k.workspace_root / f"dist/{n}.js").write_text("x\n")
    (k.workspace_root / "src/a.py").write_text("a\n")
    subprocess.run("git add -A", shell=True, cwd=k.workspace_root, check=True)
    named, run = ran(k, "rm src/a.py")
    assert named == ["src/a.py"] and k.agent_runs.undo(run)["ok"] and (k.workspace_root / "src/a.py").exists()


def test_a_key_that_a_build_wrote_there_does_not_stand_open(k: Any) -> None:
    from kvlink.studio.agent_runs import Texts

    for name in ("dist/c.js", "src/open.js"):
        (k.workspace_root / name).write_text(f'var k = "key-of-{name[:3]}-123456"\n')
    texts = Texts(k.workspace_root)
    texts.note(CodingToolbox(k)._snapshot_stat())
    assert texts.get("dist/c.js") and not texts.shown("key-of-dis-123456", ()) and texts.shown("key-of-src-123456", ())

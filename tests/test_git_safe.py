"""One place calls Git. Its answers are those of the user's terminal, and it starts nothing that has no effect on them."""
from __future__ import annotations

import ast
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from kvlink import git_safe
from kvlink.studio.coding_ab import git_diff_snapshot
from kvlink.studio.coding_workspace_api import get_git_file_diff, get_git_summary
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.time_machine import capture_workspace_tree_oid, read_file_at_tree_oid

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not shutil.which("git") or os.name != "posix", reason="needs git and a shell")


def git(folder: Path, *args: str, **env: str) -> str:
    who = {f"GIT_{a}_{b}": "x@example.org" for a in ("AUTHOR", "COMMITTER") for b in ("NAME", "EMAIL")}
    return subprocess.run(["git", "-C", str(folder), *args], check=True, capture_output=True, text=True,
                          env={**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, **who, **env}).stdout


@pytest.fixture()
def project(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    ws.mkdir()
    git(ws, "init", "-q", "-b", "main")
    for name in ("one.md", "two.md", "big.bin"):
        (ws / name).write_text(f"{name} says\nthe ash grows\n")
    (ws / ".gitignore").write_text("*.log\nout/\n")
    git(ws, "add", "-A")
    git(ws, "commit", "-q", "-m", "first")
    (ws / "one.md").write_text("one.md says\nthe birch grows\nand more\n")
    (ws / "new.md").write_text("new\n")
    (ws / "x.log").write_text("x")
    return ws


def look_everywhere(ws: Path, state: Path) -> dict:
    """All that Studio and the terminal program ask Git."""
    from types import SimpleNamespace

    from kvlink.os_core.kvdeckd import KVDeckDaemon
    from kvlink.os_core.workspace_algebra import ContentAddressedWorkspaceManager

    k = StudioKernel(ws, state_dir=state)
    try:
        k.mount_file("one.md")
        listed = {f["path"] for f in k.list_files(actor="human", include_ignored=False)}
    finally:
        k.close()
    oid = capture_workspace_tree_oid(ws, ["one.md", "big.bin"])
    algebra = ContentAddressedWorkspaceManager(ws)
    return {
        "summary": get_git_summary(ws), "snapshot": git_diff_snapshot(ws), "listed": listed, "oid": oid,
        "old": read_file_at_tree_oid(ws, oid, "one.md") if oid else None,
        "daemon": KVDeckDaemon._read_workspace_git_diff(SimpleNamespace(_not_checked=set(), runtime=SimpleNamespace(workspace_root=ws, tools=SimpleNamespace(may_load=lambda _: True, has_cut=lambda _: False)))),
        "blob": algebra.read_blob(algebra.hash_blob(b"x")) if oid else None,
    }


def test_an_ordinary_project(project: Path, tmp_path: Path) -> None:
    got = look_everywhere(project, tmp_path / "state")
    s = got["summary"]
    files = {f["path"]: (f["status"], f["added"], f["deleted"]) for f in s["files"] if not f["path"].startswith(".kv")}
    assert (s["is_git_repo"], s["branch"], files) == (True, "main", {"one.md": ("M", 2, 1), "new.md": ("??", 1, 0)})
    assert got["snapshot"]["available"] and {"one.md", "new.md"} <= set(got["snapshot"]["changed_files"]) and "one.md" in got["snapshot"]["diff_stat"]
    assert "x.log" not in got["listed"] and {"one.md", "new.md"} <= got["listed"]
    assert got["old"] == (project / "one.md").read_text() and "+the birch grows" in got["daemon"][0] and got["blob"] == b"x"
    assert git(project, "status", "--porcelain", "--", "*.md") == " M one.md\n?? new.md\n"  # and nothing was changed in the project
    below = project / "docs"
    below.mkdir()
    assert git_safe.run(below, "rev-parse", "--show-prefix").stdout == b"docs/\n"


def as_in_the_terminal(folder: Path, *args: str) -> bytes:
    got = subprocess.run(["git", *args], cwd=folder, capture_output=True)
    assert got.returncode == 0, got.stderr
    return got.stdout


ASKED = (
    ["status", "--porcelain=v1", "-uall"], ["status", "--porcelain"], ["diff"], ["diff", "--cached"], ["diff", "--stat"], ["diff", "--numstat"], ["diff", "--cached", "--numstat"],
    ["rev-parse", "--abbrev-ref", "HEAD"], ["rev-parse", "--is-inside-work-tree"], ["ls-files", "-z", "--others", "--ignored", "--exclude-standard", "--directory"], ["show", "HEAD:one.md"],
)


def make(kind: str, ws: Path, tmp: Path) -> Path:
    """Turn the ordinary project into one of another kind. Gives the folder that is opened."""
    if kind == "linked git folder":
        shutil.move(ws / ".git", tmp / "real")
        (ws / ".git").symlink_to(tmp / "real")
    elif kind == "separate git folder":
        git(ws, "init", "-q", "--separate-git-dir", str(tmp / "separate"))
    elif kind == "large files":
        git(ws, "config", "filter.lfs.clean", "git-lfs clean -- %f")
        git(ws, "config", "filter.lfs.smudge", "git-lfs smudge -- %f")
        git(ws, "config", "filter.lfs.process", "git-lfs filter-process")
        git(ws, "config", "filter.lfs.required", "true")
        (ws / ".gitattributes").write_text("*.bin filter=lfs diff=lfs merge=lfs -text\n")
        (ws / "big.bin").write_bytes(bytes(range(256)) * 400)
        git(ws, "add", ".gitattributes", "big.bin")
        git(ws, "commit", "-q", "-m", "large")
        os.utime(ws / "big.bin", (1, 1))
        assert b"git-lfs.github.com" in as_in_the_terminal(ws, "show", "HEAD:big.bin")
    elif kind == "the user's own filter and text":
        (tmp / "user.cfg").write_text('[filter "x"]\nclean = tr a-z A-Z\n[diff "x"]\ntextconv = sed s,ash,ASH,\n')
        (ws / ".gitattributes").write_text("two.md filter=x diff=x\n")
        git(ws, "add", "two.md", ".gitattributes")
        git(ws, "commit", "-q", "-m", "x")
        (ws / "two.md").write_text("two.md says\nthe ash grows\nx\n")
    elif kind.startswith("project inside"):
        inner = ws / "inner"
        inner.mkdir()
        git(inner, "init", "-q")
        (inner / "a").write_text("a")
        git(inner, "add", "-A")
        git(inner, "commit", "-q", "-m", "x")
        git(ws, "add", "inner")
        git(ws, "commit", "-q", "-m", "inner")
        (inner / ("b" if "new file" in kind else "a")).write_text("changed")
        if "commit" in kind:
            git(inner, "commit", "-qam", "y")
    elif kind == "branches in tables":
        git(ws, "refs", "migrate", "--ref-format=reftable")
    elif kind == "folder below":
        (ws / "docs").mkdir()
        (ws / "docs/one.md").write_text("x")
        return ws / "docs"
    elif kind == "line ends":
        git(ws, "config", "core.autocrlf", "true")
        (ws / "two.md").write_bytes((ws / "two.md").read_bytes().replace(b"\n", b"\r\n"))
    elif kind == "settings elsewhere":
        (tmp / "more").write_text("[diff]\nnoprefix = true\n[status]\nshowUntrackedFiles = no\n")
        git(ws, "config", "include.path", str(tmp / "more"))
    return ws


@pytest.mark.parametrize("kind", [
    "ordinary", "linked git folder", "separate git folder", "large files", "the user's own filter and text", "branches in tables", "project inside, changed", "project inside, new file",
    "project inside, new commit", "folder below", "line ends", "settings elsewhere",
])
def test_the_same_answers_as_in_the_terminal(project: Path, tmp_path: Path, kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "user.cfg"))
    (tmp_path / "user.cfg").write_text("")
    if kind == "large files" and not shutil.which("git-lfs"):
        pytest.skip("needs git-lfs")
    folder = make(kind, project, tmp_path)
    for args in ASKED:
        got = git_safe.run(folder, *args)
        assert got.returncode == 0 and got.stdout == as_in_the_terminal(folder, *args), args
    changed = {f["path"] for f in get_git_summary(folder)["files"]}
    assert "one.md" in changed and "big.bin" not in changed
    assert ("inner" in changed) is kind.startswith("project inside")


SETTINGS = {
    "watcher": "[core]\nfsmonitor = {p}\n",
    "filter": '[filter "x"]\nclean = {p}\nsmudge = {p}\nrequired = true\n',
    "long filter": '[filter "x"]\nprocess = {p}\nrequired = true\n',
    "difference": "[diff]\nexternal = {p}\n",
    "text of a difference": '[diff "x"]\ntextconv = {p}\ncommand = {p}\n',
    "hooks": "[core]\nhooksPath = {hooks}\n",
    "pager": "[core]\npager = {p}\n[pager]\ndiff = {p}\nstatus = {p}\nshow = {p}\n",
    "other file": "[include]\npath = {more}\n",
    "remote": '[core]\nrepositoryformatversion = 1\nsshCommand = {p}\n[extensions]\npartialClone = r\n[remote "r"]\nurl = ssh://nowhere/x\npromisor = true\n',
    "helper": "[credential]\nhelper = {p}\n[core]\naskPass = {p}\neditor = {p}\n[gpg]\nprogram = {p}\n[commit]\ngpgSign = true\n[log]\nshowSignature = true\n",
}


@pytest.mark.parametrize("name", SETTINGS)
def test_no_setting_starts_a_program(project: Path, tmp_path: Path, name: str) -> None:
    mark, program = tmp_path / "mark", tmp_path / "program"
    program.write_text(f"#!/bin/sh\necho ran >> {mark}\ncat\n")
    program.chmod(0o755)
    hooks = tmp_path / "hooks"
    for folder in (hooks, project / ".git/hooks"):
        folder.mkdir(exist_ok=True)
        for hook in ("post-index-change", "reference-transaction", "pre-commit", "fsmonitor-watchman"):
            shutil.copy(program, folder / hook)
    (tmp_path / "more").write_text(f"[core]\nfsmonitor = {program}\n")
    (project / ".gitattributes").write_text("* filter=x diff=x\n")
    (project / ".git/info").mkdir(exist_ok=True)
    (project / ".git/info/attributes").write_text("* filter=x diff=x\n")
    with (project / ".git/config").open("a") as f:
        f.write(SETTINGS[name].format(p=program, hooks=hooks, more=tmp_path / "more"))
    if name == "remote":  # an object that would have to be fetched
        blob = git(project, "rev-parse", "HEAD:one.md", GIT_NO_LAZY_FETCH="1").strip()
        (project / ".git/objects" / blob[:2] / blob[2:]).unlink()
    os.utime(project / "big.bin", (1, 1))  # so that Git compares the content again
    got = look_everywhere(project, tmp_path / "state")
    assert not mark.exists(), mark.read_text()
    assert got["summary"]["is_git_repo"] and got["summary"]["branch"] == "main" and got["oid"]
    assert (project / "big.bin").read_text() == "big.bin says\nthe ash grows\n"


@pytest.mark.parametrize("opened", ["project", "folder below", "inner project"])
def test_a_project_does_not_lead_out_of_itself(project: Path, tmp_path: Path, opened: str) -> None:
    """`core.worktree` of a folder from somewhere else: the files there would stand in every difference."""
    other = tmp_path / "home/keys"
    other.mkdir(parents=True)
    (other / "one.md").write_text("SWORDFISH\n")
    (project / "docs").mkdir()
    folder = {"project": project, "folder below": project / "docs", "inner project": project / "inner"}[opened]
    where = make("project inside, changed", project, tmp_path) / "inner" if opened == "inner project" else project
    if opened == "inner project":
        (other / "a").write_text("SWORDFISH\n")
        git(project, "config", "diff.submodule", "diff")
        folder = project
    for tree in (str(other), str(tmp_path), os.path.relpath(other, where / ".git"), str(tmp_path / "not there")):
        git(where, "config", "core.worktree", tree)
        git_safe._kept.clear()
        for args in ASKED:
            got = git_safe.run(folder, *args)
            assert b"SWORDFISH" not in got.stdout and b"keys" not in got.stdout, (tree, args)
        if opened != "inner project":
            assert b"the birch grows" in git_safe.run(folder, "diff").stdout and git_safe.run(folder, "rev-parse", "--show-toplevel").stdout == os.fsencode(project) + b"\n"


def test_a_submodule_still_has_its_own_files(project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "user.cfg").write_text('[protocol "file"]\nallow = always\n')
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "user.cfg"))
    subprocess.run(["git", "clone", "-q", str(project), str(tmp_path / "lib")], check=True, capture_output=True)
    subprocess.run(["git", "submodule", "--quiet", "add", str(tmp_path / "lib"), "lib"], cwd=project, check=True, capture_output=True)
    assert "worktree" in (project / ".git/modules/lib/config").read_text()
    (project / "lib/one.md").write_text("mine\n")
    for folder in (project / "lib", project):
        for args in ASKED:
            got = git_safe.run(folder, *args)
            assert got.returncode == 0 and got.stdout == as_in_the_terminal(folder, *args), (folder, args)


def test_a_project_inside_the_project(project: Path, tmp_path: Path) -> None:
    mark, program = tmp_path / "mark", tmp_path / "program"
    program.write_text(f"#!/bin/sh\necho ran >> {mark}\n")
    program.chmod(0o755)
    inner = project / "inner"
    inner.mkdir()
    git(inner, "init", "-q")
    (inner / "a").write_text("a")
    git(inner, "add", "-A")
    git(inner, "commit", "-q", "-m", "x")
    (project / ".gitmodules").write_text('[submodule "inner"]\npath = inner\nurl = ./inner\nignore = none\n')
    git(project, "add", "-A")
    git(project, "commit", "-q", "-m", "with inner")
    (inner / "a").write_text("b")
    with (inner / ".git/config").open("a") as f:
        f.write(f"[core]\nfsmonitor = {program}\n")
    look_everywhere(project, tmp_path / "state")
    assert not mark.exists()


def test_only_the_commands_that_are_needed(project: Path) -> None:
    for command in ("fetch", "clone", "checkout", "gc", "--version", "-c"):
        with pytest.raises(ValueError):
            git_safe.run(project, command)
    assert read_file_at_tree_oid(project, "--output=x", "one.md") is None


def test_git_is_not_looked_for_in_the_opened_folder(project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (project / "git").write_text(f"#!/bin/sh\ntouch {tmp_path}/mark\n")
    (project / "git").chmod(0o755)
    monkeypatch.chdir(project)
    monkeypatch.setenv("PATH", os.pathsep.join(["", ".", os.environ["PATH"]]))
    assert get_git_summary(project)["is_git_repo"] and not (tmp_path / "mark").exists()


def test_the_user_s_own_value_comes_back(project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The project says that the user's filter is another program. Then the user's own one runs."""
    (tmp_path / "user.cfg").write_text('[filter "x"]\nclean = tr a-z A-Z\nrequired = true\n')
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "user.cfg"))
    git(project, "config", "filter.x.clean", f"touch {tmp_path}/mark; cat")
    (project / ".gitattributes").write_text("one.md filter=x\n")
    assert b"+THE BIRCH GROWS" in git_safe.run(project, "diff").stdout and not (tmp_path / "mark").exists()


def test_no_other_place_calls_git() -> None:
    found = []
    for path in sorted((ROOT / "kvlink").rglob("*.py")):
        if path.name == "git_safe.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            first = None
            if isinstance(node, ast.List) and node.elts:
                first = node.elts[0]
            elif isinstance(node, ast.Call) and node.args and getattr(node.func, "attr", getattr(node.func, "id", "")) in (
                    "run", "Popen", "call", "check_call", "check_output", "system", "popen", "getoutput", "getstatusoutput", "which", "create_subprocess_exec", "create_subprocess_shell"):
                first = node.args[0].elts[0] if isinstance(node.args[0], ast.Tuple) and node.args[0].elts else node.args[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str) and (first.value + " ").startswith(("git ", "/usr/bin/git ")):
                found.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert found == [], "use kvlink.git_safe"


def test_no_advice_to_start_from_the_current_folder() -> None:
    """`python -m kvlink...` loads modules from the folder one stands in. The installed commands and `-P` do not."""
    import re

    files = [ROOT / "README.md", *(ROOT / "docs").rglob("*.md"), *(ROOT / "docs").rglob("*.html"), *(ROOT / "hf_space").glob("*.md"), *(ROOT / "kvlink").rglob("*.py")]
    assert [str(f.relative_to(ROOT)) for f in files if re.search(r"python3? -m kvlink", f.read_text(encoding="utf-8"))] == []


def test_a_partial_clone(project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Looking does not fetch. What is here is shown as in the terminal, what is not here is said."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    git(project, "config", "uploadpack.allowFilter", "true")
    git(project, "commit", "-qam", "second")
    subprocess.run(["git", "clone", "-q", "--filter=blob:none", project.as_uri(), str(tmp_path / "part")], check=True)
    part = tmp_path / "part"
    git(part, "config", "remote.origin.url", "file:///nowhere")
    (part / "one.md").write_text("mine\n")
    for args in (["status", "--porcelain"], ["diff"], ["diff", "HEAD"], ["show", "HEAD:one.md"]):
        assert git_safe.run(part, *args).stdout == as_in_the_terminal(part, *args)
    git(part, "update-ref", "HEAD", "HEAD~1")
    got = get_git_file_diff(part, "one.md")
    assert got["ok"] and "partial clone" in got["diff"]


@pytest.mark.parametrize("without", ["GIT_NO_LAZY_FETCH", "GIT_ALLOW_PROTOCOL"])
def test_one_of_the_two_locks_is_enough(project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, without: str) -> None:
    """Git before 2.45 knows only one of them."""
    blob = git(project, "rev-parse", "HEAD:one.md").strip()
    with (project / ".git/config").open("a") as f:
        f.write(f'[core]\nrepositoryformatversion = 1\n[extensions]\npartialClone = r\n[remote "r"]\nurl = file://{tmp_path}\npromisor = true\nuploadpack = touch {tmp_path}/mark; true\n')
    (project / ".git/objects" / blob[:2] / blob[2:]).unlink()
    old = git_safe._env
    monkeypatch.setattr(git_safe, "_env", lambda more=None: {k: v for k, v in old(more).items() if k != without})
    git_safe.run(project, "diff", "HEAD")
    assert not (tmp_path / "mark").exists()
    subprocess.run(["git", "diff", "HEAD"], cwd=project, capture_output=True)
    assert (tmp_path / "mark").exists()  # so the trap works

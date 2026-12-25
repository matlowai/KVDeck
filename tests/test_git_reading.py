"""Which commands with git in them only read. A second try writes a person's files back, so whatever is not certain is no reading."""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from kvlink.studio.git_reading import git_may_change

from test_cuts import no_graphics_card, studio  # noqa: F401
from test_second_try import FIRST, MINUS, RIGHT, calc, edit, k, model, run, turn  # noqa: F401

READS = [
    # two runs of a real model ended without a second try because of the first two
    'python -m pytest tests/x.py::test_y -q 2>&1 | grep -E "Error|error|FAILED" | head -5; git -C . stash list >/dev/null 2>&1 && git status --short 2>/dev/null | head',
    "ls && git -C . log --oneline -3 2>/dev/null | head",
    'cd /workspace 2>/dev/null || cd $(git rev-parse --show-toplevel 2>/dev/null || echo .); python -m pytest "tests/x.py::test_y" -x -q 2>&1 | tail -40',
    "git log --oneline -8 -- a/b.py; git log --oneline -5 -- tests/t.py",
    "git status", "git status --porcelain=v1 -uno", "git --no-pager diff --stat HEAD~1 -- calc.py", "git diff --cached", "git diff -U10 HEAD calc.py | cat",
    "git show HEAD:calc.py | sed -n 1,40p", "git show --stat --format='%h %s' HEAD", "git log -n 5 -p -S'def add' -- src/*.py", "git blame -L 10,20 -w calc.py",
    'git grep -n "def add" -- "*.py"', "git ls-files | wc -l", "git ls-files -mo --exclude-standard", "git rev-parse --abbrev-ref HEAD", "git merge-base main HEAD",
    "git cat-file -p HEAD:calc.py", "git branch --show-current", "git branch -avv", "git remote -v", "git --version", "git rev-list --count HEAD",
    'echo "--- git status ---"; git status --short', "# what does git stash hold\ngit diff", "PYTHONPATH=. pytest -q; git diff --stat", "git log \\\n  --oneline -3",
    'echo "$(git log -1 --format=%s)"', "set -e; git status", "cat .git/HEAD", "pytest tests/git/test_git.py", "ls .github && cat .gitignore",
    "rm -f notes; ls", "grep -rn \"it's\" . `echo x`",  # no git in them: not judged here, however strange
]
CHANGES = [
    "git stash", "git stash && pytest; git stash pop", "git stash show -p | git apply -R", "git checkout -- calc.py", "git commit -m x", "git add .", "git restore .",
    "git reset --hard", "git branch new", "git branch -D old", "git branch -v new", "git tag v1", "git remote add o u", "git config user.name x", "git fetch", "git st", "git gc",
    # options that write, or start a program
    "git diff --output=x", "git log --output x", "git diff --outp=x", "git show --stat --output=calc.py", "git log --author -- --output=x", "git diff --ext-diff", "git show --textconv HEAD",
    "git grep -O pat", "git grep -nO pat", "git grep -LOless pat", "git grep --open-files-in-pager=sh pat", "git log --show-signature", "git log --format=%G?", "git log --format='%+GK'",
    "git cat-file --textconv HEAD:a", "git cat-file --filters HEAD:a", "git -c diff.external=sh diff", "git -c alias.log='!sh x' log", "git -p log", "git --paginate log",
    "git --exec-path=. status", "git --config-env=core.pager=X log", "git --git-dir=x status",
    # somewhere else in the line
    "git status && git stash", "git status; git stash", "git status | git stash", "git status\ngit stash", "git status || git stash", "git status & git stash",
    "echo $(git stash)", 'echo "$(git stash)"', "echo `git stash`", "(git stash)", "{ git stash; }", "if git stash; then ls; fi", "! git stash", "time git stash",
    "bash -c 'git stash'", 'sh -c "git status; git stash"', "bash <<< 'git stash'", "bash <<E\ngit stash\nE", "echo git stash | sh", "echo 'git stash' > x; sh x",
    "eval git stash", "xargs git add < x", "find . -exec git add {} +", "env git stash", "sudo git stash", "timeout 5 git stash", "/usr/bin/git stash", "git.exe stash", "GIT stash",
    "python -c \"import subprocess; subprocess.run(['git', 'stash'])\"", "python -c 'import git; git.Repo().git.stash()'", 'bash -c "$(echo git stash)"',
    # what stands there is not what runs
    "g\\it stash", "g''it stash", "\"git\" stash", "git \\\n stash", "git $X", "git status $X", "git ${X} status", "git diff $(cat x)", "git diff *", "git diff {--output=x,y}", "git -C s* log",
    "git log --stat{,=x}", 'git branch "2">/dev/null', "git() { sh x; }; git status", "alias git=sh; git status", "PATH=.:$PATH; git status", "export PATH=.; git status",
    "export GIT_EXTERNAL_DIFF=x; git diff", "GIT_EXTERNAL_DIFF=x git diff", "env GIT_PAGER=x git log", ". ./env; git status", "source env; git status", "read PATH < x; git status",
    "printf -v PATH x; git status", "$(git rev-parse --git-dir)/hooks/pre-commit",
    # a file is written
    "git diff > x.patch", "git show HEAD:calc.py > calc.py", "git diff >> x", "git diff &> x", "git diff 2> x", "git diff >| x",
    "git status 'open quote",
]


@pytest.mark.parametrize("command", READS)
def test_reading(command: str, tmp_path: Path) -> None:
    assert not git_may_change(command, tmp_path)


@pytest.mark.parametrize("command", CHANGES)
def test_all_else_is_not_reading(command: str, tmp_path: Path) -> None:
    assert git_may_change(command, tmp_path)


def test_shell_scripts_of_the_project(tmp_path: Path) -> None:
    (tmp_path / "a.sh").write_text("set -euo pipefail\ncd \"$(git rev-parse --show-toplevel)\"\npytest -q\n")
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "check").write_text("#!/usr/bin/env bash\ngit stash\npytest\ngit stash pop\n")
    (tmp_path / "tool.py").write_text("# git stash\n")
    assert not git_may_change("bash a.sh", tmp_path) and not git_may_change("python tool.py", tmp_path) and not git_may_change("cat bin/check", tmp_path)
    assert git_may_change("./bin/check -v", tmp_path) and git_may_change("ls; bash -x 'bin/check' | tail", tmp_path) and git_may_change(f"sh {tmp_path}/bin/check", tmp_path)


@pytest.mark.skipif(shutil.which("git") is None or os.name != "posix", reason="needs git and a shell")
def test_with_the_real_git_nothing_changes(tmp_path: Path) -> None:
    home, ws = tmp_path / "home", tmp_path / "ws"
    home.mkdir(), (ws / "src").mkdir(parents=True)  # type: ignore[func-returns-value]
    env = {"PATH": os.environ["PATH"], "HOME": str(home), "GIT_CONFIG_NOSYSTEM": "1"}
    sh = lambda c: subprocess.run(["bash", "-c", c], cwd=ws, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60)  # noqa: E731
    (ws / "calc.py").write_text("def add(a, b):\n    return a - b\n" * 20)
    (ws / "src" / "a.py").write_text("x = 1\n")
    # Without `maintenance.auto false` a commit starts git's own housekeeping in the background, and its lock file can come in between.
    made = sh("git init -q -b main . && git config maintenance.auto false && git config user.name n && git config user.email e@example.invalid && git add . && git commit -qm one && echo y >> src/a.py && git commit -qam two && echo z >> calc.py")
    assert made.returncode == 0, made.stderr

    def state() -> dict[str, str]:
        out = {str(p.relative_to(ws)): hashlib.sha256(p.read_bytes()).hexdigest() for p in ws.rglob("*") if p.is_file() and p.name != "index"}
        return {**out, "staged": sh("git ls-files --stage").stdout}

    before, ran = state(), 0
    for command in READS:
        if command.startswith(("git ", "echo", "ls &&")):
            ran += sh(command).returncode == 0
    assert state() == before and ran >= 20


@pytest.mark.parametrize("command, second", [("git status --short; git log --oneline -1 | cat", True), ("git status; git stash list; git stash -q", False)])
def test_in_a_run(k, command: str, second: bool) -> None:  # noqa: F811
    model(k, run(command), *FIRST, edit(MINUS, RIGHT), run(), "Now it adds.")
    _, done = turn(k)
    said = done["second_try"]
    assert (said["kept"] == "second" and RIGHT in calc(k)) if second else ("had git in it" in said["line"] and RIGHT not in calc(k))

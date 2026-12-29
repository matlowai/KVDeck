"""An agent writes in the whole project without asking, and what it did can be taken back. What stays closed, and what is still asked about."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from kvlink.studio.guardrails import AccessDeniedByGuardrail, GuardrailsEngine
from kvlink.studio.kernel import StudioKernel
from test_second_try import call, model, studio, turn

FIVE = [{"pattern": f"{d}/**", "mode": "rw"} for d in ("src", "kvlink", "studio", "tests", "chapters")]
OLD_FILE = {"version": 1, "default_file_mode": "ro", "rules": [*FIVE, {"pattern": "docs/**", "mode": "ro"}, {"pattern": "migrations/**", "mode": "confirm_write"}]}


def engine(root: Path, rules=None) -> GuardrailsEngine:
    if rules is not None:
        (root / ".kvstudio").mkdir(exist_ok=True)
        (root / ".kvstudio/guardrails.json").write_text(json.dumps(rules))
    return GuardrailsEngine(root, floor_path=root / "none.json", audit_path=root.parent / "state/audit.jsonl", human_token="t")


def mode(g: GuardrailsEngine, name: str) -> str:
    try:
        g.check_file_access(name, op="write", actor="agent")
        return "rw"
    except AccessDeniedByGuardrail as e:
        return e.mode


ORDINARY = ["app.py", "templates/i.html", "README.md", "docs/use.md", "cmd/run/run.go", "go.mod", "package.json", "lib/a.js", "Cargo.toml", "scenes/one.md",
            "Makefile", "conftest.py", ".gitignore", ".github/ISSUE_TEMPLATE.md", "shop/migrations/0001_initial.py", "new/folder/x.txt", ".env.example"]
CLOSED = [".env", "a/.env.local", "server.pem", "x/secrets/k.txt", ".npmrc", ".ssh/config", "id_rsa", ".git/hooks/pre-commit", ".git/config", ".kvstudio/guardrails.json", ".kv_os/x"]
LATER = [".vscode/tasks.json", "web/.vscode/settings.json", ".VSCode/tasks.json", ".idea/x.xml", ".husky/pre-commit", ".github/workflows/ci.yml", ".gitlab-ci.yml",
         ".pre-commit-config.yaml", ".claude/settings.json", ".mcp.json", ".cursor/rules", "a.code-workspace", "Jenkinsfile", ".bashrc", ".devcontainer/devcontainer.json"]


def test_the_whole_project_and_what_stays(tmp_path):
    root = tmp_path / "p"
    root.mkdir()
    g = engine(root)
    assert {f: mode(g, f) for f in ORDINARY} == dict.fromkeys(ORDINARY, "rw")
    assert {f: mode(g, f) for f in CLOSED} == dict.fromkeys(CLOSED, "deny")
    assert {f: mode(g, f) for f in (*LATER, "migrations/1.sql")} == dict.fromkeys([*LATER, "migrations/1.sql"], "confirm_write")
    (tmp_path / "out").mkdir()
    (root / "way").symlink_to(tmp_path / "out")
    (root / "conf").symlink_to(".vscode")
    assert mode(g, "way/x.txt") == mode(g, "../x.txt") == "deny" and mode(g, "conf/tasks.json") == "confirm_write"


def test_a_project_cannot_open_the_files_that_run_later(tmp_path):
    g = engine(tmp_path, {"version": 2, "default_file_mode": "rw", "rules": [{"pattern": ".vscode/**", "mode": "rw"}]})
    assert mode(g, ".vscode/tasks.json") == "confirm_write"


def test_what_the_person_chose_stays_and_the_old_default_goes(tmp_path):
    def modes(rules, *names):
        g = engine(tmp_path, rules)
        return [mode(g, n) for n in names], g

    assert modes(OLD_FILE, "app.py", "docs/a.md", "src/a.py", "migrations/1.sql")[0] == ["rw", "rw", "rw", "confirm_write"]
    assert "shipped" in engine(tmp_path).get_summary()["agent_writes"]
    own = {**OLD_FILE, "locked_paths": ["plan.md"], "rules": [*OLD_FILE["rules"], {"pattern": "lib/**", "mode": "ro"}, {"pattern": "x/**", "mode": "deny"}]}
    assert modes(own, "app.py", "lib/a.py", "x/a", "plan.md")[0] == ["rw", "ro", "deny", "deny"]
    assert modes({**OLD_FILE, "version": 2}, "app.py", "src/a.py")[0] == ["ro", "rw"]  # saved after the change, so chosen
    assert modes({"default_file_mode": "ro", "rules": []}, "app.py")[0] == ["ro"]  # written by hand
    assert modes({"rules": [{"pattern": "lib/**", "mode": "rw"}]}, "app.py", "lib/a.py")[0] == ["ro", "rw"]
    assert modes({"rules": [{"pattern": "lib/**", "mode": "ro"}]}, "app.py", "lib/a.py")[0] == ["rw", "ro"]
    g = modes(OLD_FILE, "app.py")[1]
    g.update_policy({**g.get_policy(), "default_file_mode": "ro"}, {"X-Studio-Human-Token": "t", "Host": "127.0.0.1"})
    assert mode(g, "app.py") == mode(engine(tmp_path), "app.py") == "ro"


def test_an_old_file_that_comes_with_a_branch(tmp_path):
    g = engine(tmp_path)
    assert mode(g, "app.py") == "rw"
    engine(tmp_path, {**OLD_FILE, "rules": [*OLD_FILE["rules"], {"pattern": "x/**", "mode": "deny"}]})
    assert mode(g, "app.py") == "rw" and mode(g, "x/a") == "deny"


def test_all_that_a_person_has_is_no_project(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    assert mode(engine(tmp_path), "notes.txt") == "ro"


# --- a run, and Undo ---


@pytest.fixture
def k(tmp_path):
    k = studio(tmp_path, {"app.py": "x = 1\n", "old.py": "old = 1\n", "run.sh": "#!/bin/sh\necho hi\n", "pic.bin": "ab"})
    os.chmod(k.workspace_root / "run.sh", 0o755)
    (k.workspace_root / "pic.bin").write_bytes(b"\0\1\2")
    yield k
    k.close()


def sh(command: str) -> str:
    return call("run_command", command=command)


def files(k) -> dict:
    root = k.workspace_root
    return {p.relative_to(root).as_posix(): (p.read_bytes(), p.stat().st_mode & 0o777) for p in root.rglob("*") if p.is_file() and ".kv" not in str(p.relative_to(root))}


def edit(path, old, new):
    return call("edit_file", path=path, old_text=old, new_text=new)


def go(k, *answers, asked=None, yes=True):
    """A run as the page starts it, with a person who answers. `asked` gets the questions."""
    model(k, *answers, "Done.")
    asked = [] if asked is None else asked
    ask = k.request_tool_approval_blocking
    k.request_tool_approval_blocking = lambda tool, a, **kw: asked.append(a.get("path") or a.get("command")) or yes
    try:
        return turn(k, auto_approve_writes=False, auto_approve_commands=False, interactive_approvals=True)[1]
    finally:
        k.request_tool_approval_blocking = ask


def line(k) -> dict:
    return next((n for n in k.notice_buttons() if "/changes/" in n["call"]), {})


def test_one_undo_takes_back_edits_new_files_moves_and_deletes(k):
    k.update_studio_config({"agent_commands": "ask"})
    was, asked = files(k), []
    go(k, edit("app.py", "x = 1", "x = 2"), call("write_file", path="lib/new.py", content="n = 1\n"), edit("run.sh", "hi", "ho"),
       sh("rm old.py pic.bin && mv run.sh go.sh && sed -i s/2/3/ app.py && echo made > made.txt"), edit("app.py", "x = 3", "x = 4"), asked=asked)
    assert len(asked) == 1 and (k.workspace_root / "go.sh").stat().st_mode & 0o777 == 0o755  # the one command
    now, told = files(k), line(k)
    assert told["button"] == "Undo all of it" and all(w in told["text"] for w in ("app.py", "lib/new.py", "old.py"))
    run = told["call"].split("run=")[1]
    assert k.agent_runs.undo(run)["ok"] and files(k) == was
    assert not k.get_state().get("awayFiles") and not any(e["kind"] == "kv_evict" and not e.get("run") for e in k.undo_stack)
    assert line(k)["button"] == "Bring it back" and k.agent_runs.again(run)["ok"] and files(k) == now
    k.agent_runs.seen(run)
    assert line(k) == {}
    while k.undo_event()["ok"]:
        pass
    assert files(k) == was  # and step by step


def test_undo_leaves_what_the_person_wrote(k):
    go(k, edit("app.py", "x = 1", "x = 2"), edit("old.py", "old = 1", "old = 2"))
    (k.workspace_root / "app.py").write_text("mine\n")
    res = k.agent_runs.undo(line(k)["call"].split("run=")[1])
    assert res["ok"] and "app.py changed since" in res["text"]
    assert (k.workspace_root / "app.py").read_text() == "mine\n" and (k.workspace_root / "old.py").read_text() == "old = 1\n"


def test_a_long_run_can_be_taken_back_whole(k):
    was = files(k)
    go(k, *(call("write_file", path=f"n{i}.txt", content="x\n") for i in range(90)))
    assert k.agent_runs.undo(line(k)["call"].split("run=")[1])["ok"] and files(k) == was


def test_what_cannot_be_taken_back_is_named(k):
    (k.workspace_root / ".env").write_text("KEY=abcdefgh1234\n")
    go(k, sh("echo KEY=2 > .env"))
    assert "Undo cannot take back .env" in line(k)["text"]


def test_a_run_that_changes_nothing_says_nothing(k):
    go(k, sh("ls"))
    assert line(k) == {}


def test_files_that_run_later_are_asked_about_for_each_text(k):
    asked = []
    go(k, *(call("write_file", path=".github/workflows/ci.yml", content=f"a: {i}\n") for i in (1, 1, 2)), call("write_file", path="x.md", content="x\n"), asked=asked)
    assert asked == [".github/workflows/ci.yml"] * 2
    asked.clear()
    go(k, call("write_file", path=".vscode/tasks.json", content="{}\n"), asked=asked, yes=False)
    assert asked == [".vscode/tasks.json"] and not (k.workspace_root / ".vscode").exists()


def test_the_agent_hears_that_the_person_said_no(k, monkeypatch: pytest.MonkeyPatch) -> None:
    """It read "requires explicit human approval" and asked the person for the yes that it had just been refused."""
    write = call("write_file", path=".vscode/tasks.json", content="{}\n")
    said = str(go(k, write, yes=False))
    assert "The person said no to this change" in said and "requires explicit human approval" not in said
    monkeypatch.setattr(k, "was_answered", lambda *a: False)
    said = str(go(k, write, yes=False))
    assert "That is not a no" in said and "The person said no" not in said



def test_a_run_can_be_taken_back_after_a_restart(k, tmp_path):
    was = files(k)
    go(k, edit("app.py", "x = 1", "x = 2"), call("write_file", path="lib/new.py", content="n = 1\n"), sh("rm old.py; mv run.sh go.sh"))
    told = line(k)
    k.close()
    again = StudioKernel(k.workspace_root, adapter=k.adapter, state_dir=k.state_dir, guardrails=k.guardrails)
    try:
        assert line(again) == told and again.agent_runs.undo(told["call"].split("run=")[1])["ok"] and files(again) == was
    finally:
        again.close()

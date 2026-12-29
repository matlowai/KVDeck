"""What an independent reader found in "the agent writes without asking", Undo of a run and "Yes for this run". One part for each finding."""
from __future__ import annotations

import os
import subprocess
import time

import pytest

from kvlink.studio import agent_runs, undo_kept
from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.runs_later import hooks_folder, runs_later
from test_agent_writes import call, edit, files, go, k, line, sh  # noqa: F401
from test_small_models import LikeVLLM, ask, server  # noqa: F401
from test_yes_for_run import played


def put(k, name, text):
    p = k.workspace_root / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def undo(k):
    n = line(k)
    return n["text"], k.agent_runs.undo(n["call"].split("run=")[1])


def rules(k, **change):
    k.update_guardrails_policy({**k.guardrails.get_policy(), **change}, headers={"X-Studio-Human-Token": k.guardrails.human_token}, actor="human")


def git(k, *more):
    subprocess.run(" && ".join(["git init -q .", "git config user.name a", "git config user.email a@b", "git add -A", "git commit -qm one", *more]), shell=True, cwd=k.workspace_root, check=True)


# 1 and 2: only what the run made or changed, and no only copy (random orders: test_undo_spares_files.py)


@pytest.mark.parametrize("command", ["ln -s AGENTS.md CLAUDE.md", "rm CLAUDE.md; ln -s AGENTS.md CLAUDE.md", "mkdir pub; ln -s ../AGENTS.md pub/x.md", "git merge -q two"])
@pytest.mark.parametrize("one_step", [False, True])
def test_undo_does_not_write_through_a_link(k, command, one_step):
    put(k, "AGENTS.md", "rules of mine\n")
    if not command.startswith("ln"):
        put(k, "CLAUDE.md", "older\n")
    git(k, "git checkout -qb two && ln -sf AGENTS.md CLAUDE.md && git add -A && git commit -qm two && git checkout -q -")
    go(k, sh(command))
    text = line(k)["text"]
    assert "CLAUDE.md" in text or "pub/x.md" in text
    k.undo_event() if one_step or "undo" not in line(k)["call"] else undo(k)
    assert (k.workspace_root / "AGENTS.md").read_text() == "rules of mine\n"


def test_a_link_that_the_person_puts_there_later(k):
    go(k, edit("app.py", "x = 1", "x = 2"))
    (k.workspace_root / "app.py").rename(k.workspace_root / "real.py")
    (k.workspace_root / "app.py").symlink_to("real.py")
    assert not undo(k)[1]["ok"] and not k.undo_event()["ok"] and (k.workspace_root / "real.py").read_text() == "x = 2\n"


@pytest.mark.parametrize("command", ["mv .env config.txt", "cp .env config.txt; rm .env", "mv .env app.py", "gzip -c .env > e.gz; rm .env", "mv ../mine.csv data.csv", "mv ../mine.csv app.py", "mv build/x.js x.js"])
@pytest.mark.parametrize("restart", [False, True])
def test_the_only_copy_stays_and_is_named(k, command, restart):
    put(k, ".env", "KEY=abcdefgh1234\n")
    put(k, "build/x.js", "built\n")
    put(k, "../mine.csv", "my numbers\n")
    for f in ("../mine.csv", "build/x.js"):
        os.utime(k.workspace_root / f, (1e9, 1e9))
    made = command.split(";")[0].split()[-1]
    go(k, edit("old.py", "old = 1", "old = 2"), sh(command))
    now = (k.workspace_root / made).read_bytes()
    if restart:
        k.close()
        k = StudioKernel(k.workspace_root, adapter=k.adapter, state_dir=k.state_dir, guardrails=k.guardrails)
    try:
        text, res = undo(k)
        assert made in text and res["ok"] and (k.workspace_root / made).read_bytes() == now and (k.workspace_root / "old.py").read_text() == "old = 1\n"
    finally:
        k.close()


def test_a_copy_from_an_earlier_command_stays_too(k):
    put(k, ".env", "KEY=abcdefgh1234\n")
    go(k, sh("cp .env copy.txt"), sh("echo hi > made.txt"), sh("rm .env"))
    while k.undo_event()["ok"]:
        pass
    assert "KEY" in (k.workspace_root / "copy.txt").read_text()


def test_the_place_of_a_moved_file_was_taken(k):
    go(k, sh("mv app.py main.py"), sh("gzip old.py"))
    put(k, "app.py", "another\n")
    _, res = undo(k)
    assert (k.workspace_root / "main.py").read_text() == "x = 1\n" and "main.py" in res.get("error", "") + str(res.get("stays"))


def test_capitals_where_the_system_does_not_tell_them_apart(k, monkeypatch):
    """There `app.py` is still found after `mv app.py App.py`, and it is the same file."""
    from kvlink.studio import coding_tools

    real = os.lstat

    def found(p, **kw):
        try:
            return real(p, **kw)
        except FileNotFoundError:
            return real(str(p).replace("app.py", "App.py"), **kw)

    monkeypatch.setattr(coding_tools.os, "lstat", found)
    go(k, sh("mv app.py App.py"))
    monkeypatch.undo()
    n = line(k)
    assert "App.py" in n["text"] and (n["button"] == "OK" or undo(k)) and (k.workspace_root / "App.py").exists()


@pytest.mark.parametrize("restart", [False, True])
def test_a_link_to_itself(k, restart):
    go(k, edit("old.py", "old = 1", "old = 2"), sh("rm run.sh; ln -s $PWD/run.sh run.sh"), sh("ls"))
    if restart:
        k.close()
        k = StudioKernel(k.workspace_root, adapter=k.adapter, state_dir=k.state_dir, guardrails=k.guardrails)
    try:
        text, res = undo(k)
        assert "run.sh" in text and res["ok"] and (k.workspace_root / "old.py").read_text() == "old = 1\n" and (k.workspace_root / "run.sh").is_symlink()
    finally:
        k.close()


def test_a_pipe_does_not_stop_studio(k):
    go(k, call("write_file", path="q", content="x\n"), sh("rm q; mkfifo q"), sh("ls"), call("write_file", path="q", content="y\n"))
    assert not undo(k)[1]["ok"] and (k.workspace_root / "q").is_fifo()
    k.agent_runs.seen(k.undo_stack[-1]["run"])
    go(k, sh("mkfifo p; echo a > b.txt"))
    assert "Undo cannot take back p" in line(k)["text"] and undo(k)[1]["ok"] and not (k.workspace_root / "b.txt").exists()


# 3: the line stays until another run changes files


def test_a_question_does_not_take_the_line_away(k):
    was = files(k)
    go(k, edit("app.py", "x = 1", "x = 2"))
    first = line(k)
    go(k, sh("ls"))
    assert first and line(k) == first
    undo(k)
    go(k)
    assert line(k)["button"] == "Bring it back" and files(k) == was
    go(k, edit("old.py", "old = 1", "old = 2"))
    assert len(k.agent_runs.notices()) == 1 and "old.py" in line(k)["text"]


def test_two_runs_at_once_have_a_line_each(k):
    a, b = k.agent_runs.begin("A"), k.agent_runs.begin("B")
    for run, name in ((a, "one.txt"), (b, "two.txt")):
        with k.steps_of_an_agent(run):
            k.write_file(name, "n\n", actor="agent")
    k.agent_runs.end(a)
    k.agent_runs.end(b)
    assert [n["text"] for n in k.agent_runs.notices()] == ["The agent made two.txt.", "The agent made one.txt."]
    assert k.agent_runs.undo(a.id)["ok"] and (k.workspace_root / "two.txt").exists() and not (k.workspace_root / "one.txt").exists()


# 4: ordinary output is no secret, a secret is

ENV = "# Database settings\nNODE_ENV=development\nDB_HOST=localhost\nAPP_URL=http://localhost:3000\nDB_NAME=shop_v2_dev\nDB_PASS=sunshineandrain\nAPI_KEY=abcdefgh1234\n"


@pytest.mark.parametrize("command, asks", [
    ("echo development mode on http://localhost:3000", False), ("cat .env.example", False), ("echo using shop_v2_dev", False),
    ("echo sunshine'and'rain", True), ("echo abcd'efgh'1234", True), ("python3 -c \"print(open('.e'+'nv').read())\"", True)])
def test_what_counts_as_text_of_a_hidden_file(k, command, asks):
    put(k, ".env", ENV)
    put(k, ".env.example", "# Database settings\nDB_PASS=\n")
    put(k, "compose.yml", "db: shop_v2_dev\n")
    who, *_ = played(k, sh("touch l"), sh(command))
    assert [a["tool_name"] for a in who.asked[1:]] == ["term.read_output"] * asks


def test_a_file_that_the_run_wrote_does_not_make_a_secret_public(k):
    put(k, ".env", ENV)
    who, *_ = played(k, sh("touch l"), sh("python3 -c \"open('copy.txt','w').write(open('.e'+'nv').read())\""), sh("cat copy.txt"))
    assert who.asked[-1]["tool_name"] == "term.read_output"


# 5 and 8: how much a model takes


def test_the_size_of_the_model_that_is_asked(server, monkeypatch):  # noqa: F811
    server.window = 262144
    listed = [{"id": "tiny", "max_model_len": 8192}, {"id": "small", "max_model_len": 262144}, {"id": "lora", "parent": "small"}]
    monkeypatch.setattr(LikeVLLM, "do_GET", lambda s: s._json(200, {"data": listed}))
    ask(server)
    assert server.asked[-1] > 200_000
    a = OpenAIFallbackAdapter(base_url=server.url, default_model="small")
    assert (a.health()["model_id"], a.health()["max_model_len"]) == ("small", 262144)
    assert (a._resolve_max_model_len("tiny"), a._resolve_max_model_len("lora"), a._resolve_max_model_len("other")) == (8192, 262144, None)


@pytest.mark.parametrize("says_size", [True, False])
def test_a_long_question_on_a_small_model_gets_the_room(server, says_size):  # noqa: F811
    server.window, server.says_size = 32768, says_size
    a = OpenAIFallbackAdapter(base_url=server.url)
    list(a.stream_completion("small", [{"role": "user", "content": "word " * 14000}]))
    assert server.asked[-1] > 0.9 * (32768 - 17510)


# 6: a file that was hidden since, and one whose text did not fit


def test_after_a_restart_only_the_hidden_file_is_left_out(k):
    go(k, sh("sed -i s/1/2/ app.py old.py"))
    rules(k, locked_paths=["old.py"])
    k.close()
    a = StudioKernel(k.workspace_root, adapter=k.adapter, state_dir=k.state_dir, guardrails=k.guardrails)
    try:
        text, res = undo(a)
        assert "Undo cannot take back old.py" in text and res["stays"] == ["old.py"]
        assert (a.workspace_root / "app.py").read_text() == "x = 1\n" and (a.workspace_root / "old.py").read_text() == "old = 2\n"
    finally:
        a.close()


def test_a_copy_of_the_text_that_was_hidden_stays(k):
    go(k, sh("cat app.py old.py > both.txt"), edit("old.py", "old = 1", "old = 2"))
    rules(k, locked_paths=["old.py"])
    k.close()
    a = StudioKernel(k.workspace_root, adapter=k.adapter, state_dir=k.state_dir, guardrails=k.guardrails)
    try:
        while a.undo_event()["ok"] or a._next_undo(None)[0]:
            pass
        assert "old = 1" in (a.workspace_root / "both.txt").read_text()
    finally:
        a.close()


def test_after_a_restart_a_long_run_is_whole(k):
    was = files(k)
    go(k, *(call("write_file", path=f"n{i}.txt", content="x\n") for i in range(90)))
    k.close()
    a = StudioKernel(k.workspace_root, adapter=k.adapter, state_dir=k.state_dir, guardrails=k.guardrails)
    try:
        assert undo(a)[1]["ok"] and files(a) == was
    finally:
        a.close()


def test_a_step_that_did_not_fit_on_the_disk_is_named(k, monkeypatch):
    for f in ("app.py", "old.py"):
        put(k, f, os.urandom(4000).hex() + "\n")
    now = (k.workspace_root / "app.py").read_text()
    monkeypatch.setattr(undo_kept.shutil, "disk_usage", lambda p: type("U", (), {"free": 500_000})())
    go(k, call("write_file", path="app.py", content="1\n"), sh("echo 2 > app.py"), call("write_file", path="old.py", content="1\n"))
    k.close()
    a = StudioKernel(k.workspace_root, adapter=k.adapter, state_dir=k.state_dir, guardrails=k.guardrails)
    try:
        text, res = undo(a)
        assert "app.py" in text and "app.py" in res["stays"] and (a.workspace_root / "app.py").read_text() == "2\n" and now
    finally:
        a.close()


# 7: large files


def test_a_large_file_is_read_once_and_not_held(k, monkeypatch):
    from kvlink.studio import undo_marks

    read = []
    real = undo_marks.hashlib.file_digest
    monkeypatch.setattr(undo_marks.hashlib, "file_digest", lambda f, how: read.append(f.name) or real(f, how))
    go(k, sh("head -c 30000000 /dev/zero > model.bin"), lambda: time.sleep(0.2) or sh("ls"), lambda: read.clear() or sh("ls"), sh("ls"))
    assert read == [] and all(len(d or b"") < 1000 for e in k.undo_stack for d in k._files_before(e).values())
    monkeypatch.setattr(agent_runs, "_room", lambda: 10_000_000)
    assert "model.bin is too large" in undo(k)[1]["error"] and (k.workspace_root / "model.bin").exists()


# 9, 10, 12 and the decision about what others see


def asked(k, command):
    who, *_ = played(k, sh("touch l"), sh(command), say=lambda a: {"approved": a["arguments"].get("command") != command, "for_run": True})
    return who.asked[1]["why"] if len(who.asked) > 1 else ""


@pytest.mark.parametrize("command, why", [
    ("sed -n 1,5p .github/workflows/ci.yml", ""), ("awk 1 .github/workflows/ci.yml | head", ""), ("git commit -m 'load .env; and more' -m \"x .env\"", ""), ("echo '.env' >> .gitignore", ""),
    ("grep -rn foo . --exclude=.env", ""), ("test -f .env && echo there", ""), ("git stash push", ""), ("gh release view v1", ""), ("echo git push", ""), ("git log --oneline | cat", ""),
    ("curl -s http://127.0.0.1:9/", ""), ("git clean -nd", ""), ("git clean -fd", "deletes .env"),
    ("sed -i s/a/b/ .github/workflows/ci.yml", "agents have to ask"), ("sed -ni p .github/workflows/ci.yml", "agents have to ask"), ("sed -n 'w .github/workflows/ci.yml' app.py", "agents have to ask"),
    ("awk '{print > \".github/workflows/ci.yml\"}' app.py", "agents have to ask"), ("echo .env | xargs cat", "hidden"), ("echo $(cat .env)", "hidden"), ("grep x --exclude=a .env", "hidden"),
    ("git commit -m \"$(cat .env)\"", "hidden"), ("git clean -fdx", "deletes .env"), ("rm -rf api", "takes away api/.env"), ("mv api b", "takes away api/.env"), ("find api -delete", "takes away"),
    ("git push origin main", "to others"), ("cd . && git -C . push", "to others"), ("npm publish", "to others"), ("python3 -m twine upload dist/*", "to others"), ("gh release create v1", "to others")])
def test_what_a_yes_for_the_run_covers(k, command, why):
    put(k, ".github/workflows/ci.yml", "on: push\n")
    put(k, ".env", "KEY=abcdefgh1234\n")
    put(k, "api/.env", "KEY=abcdefgh1234\n")
    put(k, "api/a.py", "a\n")
    said = asked(k, command)
    assert why in said if why else said == ""


def test_a_person_who_chose_to_be_asked(k):
    rules(k, default_file_mode="ro")
    assert [asked(k, c) for c in ("npm test", "make check", "cat app.py")] == [""] * 3
    assert all("agents have to ask" in asked(k, c) for c in ("cp app.py b.py", "touch app.py", "ls > list"))


# 13 and 15: named, or taken back


@pytest.mark.parametrize("command, named", [
    ("rm folderlink", "folderlink"), ("rm -r empty", "empty/"), ("git commit -q --amend -m other", "what git itself keeps"), ("sed -i /tags/d t.md", "t.md"), ("rm -r build", "build/")])
def test_what_undo_does_not_reach_is_named(k, command, named):
    put(k, "t.md", "---\ntags: [secret]\n---\nThe gardener did it.\n")
    put(k, "d/x", "x")
    (k.workspace_root / "folderlink").symlink_to("d")
    (k.workspace_root / "empty").mkdir()
    git(k)
    put(k, "build/x", "x")  # not in Git: nobody has looked at it
    go(k, sh(command))
    assert f"Undo cannot take back {named}" in line(k)["text"]
    go(k, sh("git status"))
    assert named in line(k)["text"]


@pytest.mark.parametrize("edits", [0, 2])
def test_rights_are_taken_back(k, edits):
    was = files(k)
    go(k, *(call("write_file", path="app.py", content=f"{i}\n") for i in range(edits)), sh("chmod +x app.py"))
    assert line(k)["text"] == "The agent changed app.py." and undo(k)[1]["ok"] and files(k) == was


@pytest.mark.parametrize("mine", [False, True])
def test_a_file_became_a_folder(k, mine):
    was = files(k)
    go(k, edit("app.py", "x = 1", "x = 2"), sh("rm old.py; mkdir -p old.py/a; echo a > old.py/a/b.txt"))
    if mine:
        put(k, "old.py/mine.txt", "mine\n")
    _, res = undo(k)
    assert res["ok"] and (k.workspace_root / "app.py").read_text() == "x = 1\n"
    assert files(k) == was if not mine else "old.py" in res["stays"] and (k.workspace_root / "old.py/a/b.txt").exists()


# 18 and the list of files that run by themselves


def test_the_question_shows_what_is_to_be_written(k):
    who, *_ = played(k, call("write_file", path=".vscode/tasks.json", content="{\"run\": 1}\n"), edit(".vscode/tasks.json", "1", "2"))
    assert who.asked[0]["arguments"] == {"path": ".vscode/tasks.json", "text": "{\"run\": 1}\n"}
    assert [a["arguments"]["text"] for a in who.asked[1:]] == ["Instead of:\n1\n\nThis:\n2"]  # another text is another question


def test_the_list():
    later = [".opencode/plugins/a.js", "opencode.json", ".kiro/hooks/a.json", ".roo/mcp.json", ".devin/hooks.v1.json", "appveyor.yml", ".tekton/a.yaml", ".semaphore/semaphore.yml", ".zlogout", ".claude/settings.json",
             ".claude/hooks/a.md.sh", ".github/workflows/a.md"]
    free = [".claude/commands/a.md", ".cursor/rules/a.mdc", ".Gemini/A.MD", ".opencode/agents/a.md", ".kiro/steering/a.md", ".roo/rules/a.md", "opencode.py"]
    assert [f for f in later if not runs_later([f])] == [] and [f for f in free if runs_later([f])] == []


def test_the_folder_of_hooks_that_git_is_told(k, monkeypatch):
    git(k, "git config core.hooksPath tools/hooks")
    asked = []
    go(k, call("write_file", path="tools/hooks/pre-commit", content="#!/bin/sh\n"), call("write_file", path="tools/a.sh", content="x\n"), asked=asked)
    assert asked == ["tools/hooks/pre-commit"]
    root = k.workspace_root
    for text, folder in (("[core]\n\thooksPath = \"a b\" ; mine\n", "a b"), ("[core]\n\thooksPath = /etc\n", None), ("[core]\n\thooksPath = .\n", None), ("[other]\n\thooksPath = x\n", None)):
        (root / ".git/config").write_text(text)
        assert hooks_folder(root) == folder
    (root / ".git").rename(root / "../repo")
    (root / ".git").write_text("gitdir: ../repo\n")
    (root / "../repo/config").write_text("[core]\n\thookspath = h\n")
    assert hooks_folder(root) == "h" and hooks_folder(root.parent) is None


# more of 1 and 2, found by the random orders


def test_a_file_from_outside_that_was_copied_before_it_was_moved(k):
    put(k, "../mine.csv", "my numbers\n")
    os.utime(k.workspace_root / "../mine.csv", (1e9, 1e9))
    go(k, sh("cp ../mine.csv one.csv"), sh("mv ../mine.csv two.csv"), sh("echo a > a.txt"), sh("mv a.txt b.txt"))
    _, res = undo(k)
    assert res["ok"] and (k.workspace_root / "two.csv").read_text() == "my numbers\n" and not (k.workspace_root / "b.txt").exists()


def test_the_person_goes_on_with_a_changed_file(k):
    """What the agent made before it changed the file may hold the old text. What it made later cannot."""
    go(k, sh("tar cf early.tar app.py"), edit("app.py", "x = 1", "x = 2"), edit("old.py", "old = 1", "old = 2"))
    put(k, "app.py", "mine\n")
    _, res = undo(k)
    assert res["stays"] == ["app.py", "early.tar"] and (k.workspace_root / "early.tar").exists() and (k.workspace_root / "old.py").read_text() == "old = 1\n"
    go(k, edit("old.py", "old = 1", "old = 3"), sh("echo a > late.txt"))
    put(k, "old.py", "mine too\n")
    _, res = undo(k)
    assert res["stays"] == ["old.py"] and not (k.workspace_root / "late.txt").exists()


def test_an_old_file_is_copied_over_one_of_the_project(k):
    put(k, "../mine.csv", "my numbers\n")
    os.utime(k.workspace_root / "../mine.csv", (1e9, 1e9))
    go(k, sh("cat app.py old.py > both.txt"), sh("cp -p ../mine.csv app.py"))
    assert "app.py" in line(k)["text"] and "both.txt" in line(k)["text"]


def test_a_hidden_file_is_exchanged_for_one_of_the_same_size_and_time(k):
    put(k, ".env", "KEY=1\n")
    put(k, "a.txt", "KEY=2\n")
    for f in (".env", "a.txt"):
        os.utime(k.workspace_root / f, (1e9, 1e9))
    go(k, sh("cp .env copy.txt"), sh("mv a.txt .env"))
    text, res = undo(k)
    assert ".env" in text and (k.workspace_root / "copy.txt").read_text() == "KEY=1\n" and (k.workspace_root / "a.txt").exists()

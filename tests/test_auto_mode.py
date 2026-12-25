"""KVDeck's coding agent runs its commands without a question for each (`agent_commands`: auto), and asks about the few that do harm which Undo does not reach.

The commands with harm in them are only read here, never run. A pretended model; no network, no key, no GPU.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import pytest

from kvlink.studio import ordinary_harm
from kvlink.studio.coding_tools import CodingToolbox
from kvlink.studio.ordinary_harm import harm, only_looks, without_texts
from test_agent_writes import k, sh  # noqa: F401
from test_second_try import model, turn
from test_yes_for_run import played as with_a_person


def played(k, *answers, **how):  # noqa: F811
    return with_a_person(k, *answers, mode=None, **how)


HARM = [
    "rm -rf $DIR/*", 'rm -rf "$X"/build', "rm -rf ${OUT}/", "X=; rm -rf $X/*", "rm -rf ~", "rm -rf ~/Documents", "rm -rf ../other", "rm -rf .", "rm -rf ./*", "rm -rf *",
    "cd .. && rm -rf x", "cd ~/other; rm a", "rm /tmp/*", "find / -name x -delete", "bash -c 'rm -rf ~/x'", "echo $(rm -rf ~/x)", "bash <<'E'\nrm -rf ~/x\nE", "for f in a; do rm -rf ~/x; done",
    "sudo apt install x", "cd src && sudo rm x", "if true; then sudo ls; fi", "timeout 5 sudo ls", "apt-get install -y x", "pip install flask", "pip3 install -r requirements.txt",
    "python3 -m pip install x", "npm install -g x", "npm i --global x",
    "echo x >> ~/.bashrc", "echo x > /etc/hosts", "cp a ~/bin/a", "mv a ../a", "tee ~/x", "chmod -R 777 /usr", "ln -s a ~/b", "sed -i s/a/b/ ~/.bashrc", "curl -o ~/x https://a.example", "tar xf a.tgz -C ~/x",
    "git clone https://a.example/b ~/b", "rsync -a src/ ~/backup/", "touch ~/x", "mkdir -p ~/.config/x",
    "kill 1", "kill -9 1", "pkill -f pytest", "kill $(lsof -ti:3000)", "lsof -ti:3000 | xargs kill -9", "crontab x", "systemctl restart nginx", "reboot", "git stash drop", "git stash clear",
]
ORDINARY = [
    # what a model did that made a small game with this page
    "pwd; ls -la", "which chromium", "python3 -c 'open(\"/tmp/game.js\", \"w\").write(\"a => b > /c\")'", "node --check /tmp/game.js", "cp index.html /tmp/test_render.html",
    "google-chrome --headless=new --no-sandbox --screenshot=/tmp/shot.png file:///home/a/shop/index.html",
    "cat > index.html <<'EOF'\n<div>/home</div>\n<script>if (a > /b) sudo rm -rf ~ </script>\nEOF", "cat > a.txt << EOF\nrm -rf /\nEOF\nls", "python3 - <<'E'\nif a > /x: pass\nE",
    # and other days
    "rm -rf dist", "rm -rf node_modules && npm i", "D=build; rm -rf $D/x", "T=$(mktemp -d); cp a $T/a; rm -rf $T/x", "rm -rf /tmp/mine", "rm $f", "for f in *.o; do rm $f; done", "cd src && rm a.txt",
    "(cd /tmp && rm -rf x) && rm -rf dist", "npm test 2>&1 | tail -5", "cd / ; ls 2>&1 | tail -5", "cd /etc && ls >&-", "npm test > /dev/null 2>&1", "echo hi >&2", "sleep 5 & kill $!", "sleep 9 &\nkill %1", "pkill -f surely_nothing_runs_with_this_name",
    ". .venv/bin/activate && pip install x", ".venv/bin/pip install x", "python3 -m venv .venv && .venv/bin/python -m pip install x", "pip list", "npm install left-pad", "docker compose up -d",
    "git reset --hard", "git checkout .", "git clean -fd", "git stash; git stash pop", "git commit -m 'sudo rm -rf ~'", "echo 'rm -rf /'", "node -e 'x => /re/'", "curl -s https://a.example | python3 -m json.tool",
    "mkdir -p src/a && touch src/a/b", "sed -i 's/a/b/' x.py", "cp ~/a.txt .", "cat ~/.bashrc", "ls -la /etc", "curl -sO https://a.example/b", "awk '$1 > 5' x", "tar xzf a.tgz", "wget -qO- http://localhost:3000",
]


@pytest.fixture(autouse=True)
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", "/home/somebody")  # a folder that is not a temporary one, and is not there
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)


@pytest.mark.parametrize("command", HARM)
def test_harm_is_seen(command: str) -> None:
    assert harm(command, Path("/home/somebody/shop"))


@pytest.mark.parametrize("command", ORDINARY)
def test_ordinary_work_is_not_harm(command: str) -> None:
    assert harm(command, Path("/home/somebody/shop")) == ""


def test_the_run_that_made_a_game_asks_nothing(k) -> None:  # noqa: F811
    assert [c for c in ORDINARY[:9] if k.agent_runs.asks_anyway(c)] == []


def test_the_agent_may_end_what_it_has_started() -> None:
    env = {**os.environ, "KVDECK_SHELL_OF": str(os.getpid())}
    own, other = subprocess.Popen(["sleep", "30"], env=env), subprocess.Popen(["sleep", "30"], env={**env, "KVDECK_SHELL_OF": "1"})
    try:
        time.sleep(0.3)
        assert harm(f"kill {own.pid}", Path("/home/somebody/shop")) == "" and "did not start" in harm(f"kill {other.pid}", Path("/home/somebody/shop"))
    finally:
        own.kill()
        other.kill()
        own.wait()
        other.wait()


def children(pid: int) -> list[int]:
    return [int(p.name) for p in Path("/proc").glob("[0-9]*") if (s := ordinary_harm._stat(int(p.name))) and s[0] == pid]


def until(what) -> None:
    end = time.monotonic() + 10
    while not what():
        assert time.monotonic() < end, "it does not come"
        time.sleep(0.02)


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="only Linux tells it")
def test_and_what_that_has_started_itself() -> None:
    """As with a browser: its helpers have an environment without our mark."""
    env = {**os.environ, "KVDECK_SHELL_OF": str(os.getpid())}
    first = subprocess.Popen(["bash", "-c", "env -i sleep 30 & env -i setsid sleep 30 & wait"], env=env, start_new_session=True)
    alone = subprocess.Popen(["env", "-i", "sleep", "30"], start_new_session=True)
    root, below = Path("/home/somebody/shop"), []
    try:
        until(lambda: len(children(first.pid)) == 2)
        time.sleep(0.2)
        below = children(first.pid)
        assert [harm(f"kill {pid}", root) for pid in below] == ["", ""] and harm(f"kill {alone.pid}", root)
    finally:
        for pid in (*below, first.pid, alone.pid):
            os.kill(pid, 9)
        first.wait()
        alone.wait()


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="only Linux tells it")
def test_also_when_the_one_above_has_ended(k) -> None:  # noqa: F811
    box = CodingToolbox(k, mode="legacy", auto_approve_commands=True)
    box.run_command(command="env -i sleep 31 > /dev/null 2>&1 & echo $! > pid.txt")
    pid = (k.workspace_root / "pid.txt").read_text().strip()
    session = ordinary_harm._stat(int(pid))[2]
    try:
        assert b"KVDECK" not in Path(f"/proc/{pid}/environ").read_bytes() and ordinary_harm._stat(session) is None
        assert k.agent_runs.asks_anyway(f"kill {pid}") == ""
        ordinary_harm._started.pop(session)
        assert "did not start" in k.agent_runs.asks_anyway(f"kill {pid}")
    finally:
        os.kill(int(pid), 9)


@pytest.mark.parametrize("command", [
    "pwd; ls -la", "which chromium google-chrome 2>/dev/null", "cat a.txt | head -5", "git status --short", "git diff HEAD~1", "git log --oneline -5 | cat", "find . -name '*.js'", "node --version",
    "grep -rn 'a > b' src", "ls && git branch", "command -v node", "sed -n '1,40p' a", "wc -l src/*.js"])
def test_what_only_looks(command: str) -> None:
    assert only_looks(command)


@pytest.mark.parametrize("command", [
    "ls > a", "rm x", "find . -delete", "git branch -D x", "git push", "echo $(rm x)", "cat a | sh", "node a.js", "sort -o a a", "git checkout x", "sed -i s/a/b/ x", "git tag v1", "env", "ls; touch a",
    "command rm x", "git diff --output=x", "sed -n 'w x' a", "", "ls 'a", "xargs ls"])
def test_and_what_may_do_more(command: str) -> None:
    assert not only_looks(command)


def test_the_text_of_a_file_is_no_command(k) -> None:  # noqa: F811
    page = "cat > page.html <<'EOF'\n<a href='.env'>git push</a>\nEOF"
    assert "git push" not in without_texts(page) and k.agent_runs.asks_anyway(page) == ""
    assert k.agent_runs.asks_anyway("bash <<'EOF'\ngit push\nEOF") and k.agent_runs.asks_anyway("cat <<'EOF' | bash\ngit push\nEOF")
    assert k.agent_runs.asks_anyway("cat > a <<EOF\n$(git push)\nEOF")


@pytest.mark.parametrize("command, asks", [("rm -r \\\n/home/somebody/other", True), ("r\\\nm -rf ~", True), ("rm -rf \\\n  ~", True), ("rm -rf dist \\\n  build", False), ("ls \\\n -la", False)])
def test_a_command_over_two_lines(command: str, asks: bool) -> None:
    assert bool(harm(command, Path("/home/somebody/shop"))) == asks


@pytest.mark.parametrize("text", ["a " * 50_000, "'" + "x(" * 3000, "$(" * 3000, "cat <<A\n" * 500, '"' * 5000, "((" * 3000])
def test_a_strange_line_takes_no_time(text: str) -> None:
    began = time.process_time()  # its own work: on a busy computer the clock on the wall says little
    harm(text, Path("/home/somebody/shop"))
    only_looks(text)
    without_texts(text)
    assert time.process_time() - began < 2


# ------------------------------------------------------------------ in a run


def test_auto_is_how_it_comes(k) -> None:  # noqa: F811
    seen = []
    who, sent, _ = played(k, sh("pwd; ls -la"), sh("echo a > made.txt"), lambda: seen.append(k.get_state()["yesForRun"]) or sh("which sh"))
    assert who.asked == [] and (k.workspace_root / "made.txt").read_text() == "a\n"
    assert seen == [[]]  # no line about a yes that the person has not given


def test_auto_asks_about_harm_and_says_why(k) -> None:  # noqa: F811
    who, sent, _ = played(k, sh("echo one"), sh("git push origin main"), sh("echo two"), say=lambda a: {"approved": False})
    assert who.commands() == ["git push origin main"]
    assert who.asked[0]["why"] == "It sends work to others, and Undo does not reach that." and who.asked[0]["auto"] and "run_id" not in who.asked[0]


def test_ask_asks_about_each_that_does_something(k) -> None:  # noqa: F811
    k.update_studio_config({"agent_commands": "ask"})
    who, *_ = played(k, sh("pwd; ls -la"), sh("git status"), sh("echo a > made.txt"), sh("cat .env"), say=lambda a: {"approved": False})
    assert who.commands() == ["echo a > made.txt", "cat .env"] and who.asked[0]["run_id"]


def test_the_second_try_needs_no_yes_for_the_test_either(k) -> None:  # noqa: F811
    box = CodingToolbox(k, mode="legacy", interactive_approvals=True)
    box.run = k.agent_runs.begin("t")
    assert box.asks_for_commands()
    k.agent_runs.begin_with_yes(box.run)
    assert not box.asks_for_commands()
    k.agent_runs.end(box.run)


def test_the_setting_counts_at_once(k) -> None:  # noqa: F811
    who, *_ = played(k, sh("echo a"), lambda: k.update_studio_config({"agent_commands": "ask"}) and sh("echo b > c"), say=lambda a: {"approved": True})
    assert who.commands() == ["echo b > c"]


def test_stop_ends_it(k) -> None:  # noqa: F811
    def stop():
        k.abort_coding_agent()
        return sh("touch after")
    played(k, sh("echo a"), stop)
    assert not (k.workspace_root / "after").exists()


def test_a_look_does_not_show_hidden_text(k) -> None:  # noqa: F811
    k.update_studio_config({"agent_commands": "ask"})
    (k.workspace_root / ".env").write_text("API_KEY=abcdefgh1234\n")
    who, sent, _ = played(k, sh("grep -rh abcdefgh ."), say=lambda a: {"approved": False})
    assert who.asked[0]["tool_name"] == "term.read_output" and "abcdefgh1234" not in sent
    who, sent, _ = played(k, sh("grep -r abcdefgh ."), say=lambda a: {"approved": False})  # here each line says which file it is from
    assert who.asked == [] and "abcdefgh1234" not in sent and "1 line of files that are hidden from models is left out here." in sent


def test_undo_covers_what_auto_does_not_ask_about(k) -> None:  # noqa: F811
    root = k.workspace_root
    (root / ".gitignore").write_text(".kvstudio\n")  # else `git clean` would take that away, and asks
    subprocess.run("git init -q . && git add -A && git -c user.name=a -c user.email=a@b.invalid commit -qm one", shell=True, cwd=root, check=True)
    name = next(f for f in ("app.py", "README.md") if (root / f).exists())
    for command in ("git reset --hard", "git checkout .", "git clean -fdq && rm -rf new"):
        (root / name).write_text("not committed\n")
        (root / "new").mkdir(exist_ok=True)
        (root / "new/own.txt").write_text("only here\n")
        k.list_files(actor="human")
        who, *_ = played(k, sh(command))
        assert who.asked == [], [a.get("why") for a in who.asked]
        assert ((root / name).read_text() != "not committed\n" or not (root / "new/own.txt").exists())
        run = next(e["run"] for e in reversed(k.undo_stack) if e.get("run"))
        assert k.agent_runs.undo(run)["ok"]
        assert (root / name).read_text() == "not committed\n" and (root / "new/own.txt").read_text() == "only here\n", command


def test_without_a_page_nobody_is_asked_and_nothing_runs(k) -> None:  # noqa: F811
    model(k, sh("echo a > made"), "Done.")
    turn(k, auto_approve_writes=False, auto_approve_commands=False, interactive_approvals=False)
    assert not (k.workspace_root / "made").exists()


def test_no_tool_of_an_agent_changes_it(k) -> None:  # noqa: F811
    from kvlink.studio import pilot_actions

    assert "agent_commands" not in json.dumps(pilot_actions.ACTIONS, default=str)
    assert not any("agent_commands" in json.dumps(p) for p in __import__("kvlink.studio.config_registry", fromlist=["x"]).CONFIG_PRESETS.values())

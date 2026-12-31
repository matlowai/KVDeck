"""An agent in a terminal: the same questions as for its commands, from the folder and with the variables of that shell, and what it may read. CPU only.

Lines that delete name only places in the test's own project or places that do not exist, so nothing is lost if one is let through by mistake."""
from __future__ import annotations

import threading

import pytest

from kvlink.studio import agent_shell, terminals
from kvlink.studio.coding_tools import CodingToolbox
from test_terminals import out, plain_shell, until  # noqa: F401
from test_undo_of_a_run import call, kernel, run, text  # noqa: F401

pytestmark = pytest.mark.skipif(not terminals.possible(), reason="no pty on this system")


@pytest.fixture
def agent(kernel, monkeypatch):  # noqa: F811
    """KVDeck's own agent in auto mode. `asked`: the questions that came, `agent.says`: the person's answer."""
    box = CodingToolbox(kernel, mode="kv_os", interactive_approvals=True)
    box.run = kernel.agent_runs.begin("t")
    kernel.agent_runs.begin_with_yes(box.run)
    box.asked, box.says = [], True

    def ask(tool, arguments, **_):
        box.asked.append((tool, arguments))
        return box.says

    monkeypatch.setattr(kernel, "request_tool_approval_blocking", ask)
    with kernel.steps_of_an_agent(box.run):
        yield box
    kernel.agent_runs.end(box.run)


def use(agent, **how):
    how.setdefault("wait", 600)  # it comes back as soon as the shell is through; a slow machine may take its time
    return agent.execute("terminal", how)


def test_a_line_and_what_it_prints(agent, kernel):  # noqa: F811
    got = use(agent, type="echo $((40+2)); echo [$KVDECK_SHELL_OF]")
    assert got["ok"] and got["state"] == "prompt" and "\n42\n" in got["raw_text"] and "[]" not in got["raw_text"] and not agent.asked
    assert "\n42\n" not in use(agent)["raw_text"]
    t = kernel.terminals.all()[0]
    assert (t.by, t.typed_by) == ("KVDeck", "KVDeck") and len(kernel.terminals.all()) == 1


def test_git_starts_no_pager_of_the_project_there(agent, kernel):  # noqa: F811
    """`core.pager` can stand in the settings of a folder from an archive, and the usual pager waits for a key that nobody presses."""
    got = use(agent, type="git init -q r && cd r && git config core.pager 'touch ran.txt; cat' && git config pager.log 'touch ran.txt; cat' && git -c user.name=a -c user.email=a@a.example "
                          "commit -q --allow-empty -m first && git log && echo there")
    assert got["ok"] and got["state"] == "prompt" and "first" in got["raw_text"] and not (kernel.workspace_root / "r/ran.txt").exists()


def test_a_server_goes_on_and_is_ended_with_a_key(agent, kernel):  # noqa: F811
    said = use(agent, type="echo up; sleep 1000", wait=1)["raw_text"]
    until(lambda: kernel.terminals.all()[0].runs() == "sleep 1000", "it does not run")
    got = use(agent, wait=1)
    assert got["state"] == "busy" and "`sleep 1000` still runs" in got["raw_text"] and "\nup" in said + got["raw_text"]
    assert use(agent, type="echo two")["terminal"] == "Terminal 2"  # the first one is taken
    got = use(agent, terminal="Terminal 1", key="ctrl+c")
    assert got["state"] == "prompt" and not agent.asked
    assert "No program runs" in use(agent, terminal="Terminal 1", key="up")["error"]


def test_the_folder_of_the_shell_counts(agent, kernel):  # noqa: F811
    use(agent, type="cd /usr")
    agent.says = False
    got = use(agent, type="rm kvdeck-no-such-file")
    assert not got["ok"] and agent.asked[-1][0] == "term.run_command" and agent.asked[-1][1]["command"] == "cd /usr && rm kvdeck-no-such-file"
    use(agent, type=f"cd {kernel.workspace_root}")
    agent.asked.clear()
    assert use(agent, type="rm src/c.py")["ok"] and not agent.asked  # in the project Undo reaches it


def test_a_variable_of_an_earlier_line_and_a_line_in_two_halves(agent):
    outside = "/opt/kvdeck-no-such-folder"
    use(agent, type=f"X={outside}")
    agent.says = False
    assert not use(agent, type="rm -r $X")["ok"] and agent.asked
    agent.asked.clear()
    got = use(agent, type="rm -r \\")
    assert "rest of the line" in got["raw_text"] and not agent.asked
    assert not use(agent, type=outside, terminal=got["terminal"])["ok"] and agent.asked


def test_an_alias_is_judged_by_what_it_does(agent):
    agent.says = False
    assert use(agent, type="alias l='ls -la'")["ok"] and not agent.asked
    assert not use(agent, type="alias x='rm -r /opt/kvdeck-no-such-folder'")["ok"] and agent.asked


def test_if_the_shell_has_moved_after_the_yes_it_is_judged_anew(agent, kernel, monkeypatch, tmp_path):  # noqa: F811
    use(agent, type="cd src")
    t, answers = kernel.terminals.all()[0], iter([True, False])

    def ask(tool, arguments, **_):
        agent.asked.append(arguments["command"])
        kernel.terminals.typed(t.id, f"cd {tmp_path}\r")
        until(lambda: agent_shell.folder_of(t) == str(tmp_path), "it does not move")
        until(lambda: agent_shell._prompt_stands(t, None) and not t.runs(), "it is not through")
        return next(answers)

    monkeypatch.setattr(kernel, "request_tool_approval_blocking", ask)
    assert not use(agent, type="git push origin main")["ok"] and ["cd src &&" in c for c in agent.asked] == [True, False]


def test_the_terminal_of_the_person_asks_once(agent, kernel):  # noqa: F811
    mine = kernel.terminals.open()
    agent.says = False
    assert "did not allow" in use(agent, type="echo x", terminal="Terminal 1")["error"]
    agent.says = True
    agent.asked.clear()
    assert use(agent, type="echo one", terminal="terminal 1")["ok"] and use(agent, type="echo two", terminal="Terminal 1")["ok"]
    assert [tool for tool, _ in agent.asked] == ["term.use_terminal"]
    agent.says = False
    assert not use(agent, type="claude --help", terminal="Terminal 1")["ok"]  # there it would count as started by the person
    kernel.terminals.typed(mine.id, "git com")
    assert "person is typing" in use(agent, type="echo x", terminal="Terminal 1")["error"]
    assert not use(agent, close=True, terminal="Terminal 1")["ok"] and kernel.terminals.all()


def test_old_lines_passwords_and_control_signs(agent, kernel):  # noqa: F811
    assert "control signs" in use(agent, type="ls\x1b[A")["error"] and "control signs" in use(agent, type="ls s\t")["error"]
    use(agent, type="echo a")
    assert all("nobody has read" in use(agent, type=line)["error"] for line in ("echo !!", "^a^b"))
    inner = use(agent, type="bash --norc", wait=1)["terminal"]  # a shell in the shell
    until(lambda: kernel.terminals.all()[0].runs().startswith("bash"), "it does not run")
    assert "nobody has read" in use(agent, type="echo !!", terminal=inner)["error"]
    assert use(agent, key="ctrl+d", terminal=inner)["ok"]
    got = use(agent, type="read -s -p 'Password: ' p")
    assert got["state"] == "password"
    assert "Leave that to the person" in use(agent, type="hunter2", terminal=got["terminal"])["error"] and "Leave that to the person" in use(agent, key="y", terminal=got["terminal"])["error"]


def test_hidden_text_is_left_out_without_a_question(agent, kernel):  # noqa: F811
    (kernel.workspace_root / ".env").write_text("DB_PASSWORD=correct-horse-battery\n")
    (kernel.workspace_root / "show.sh").write_text("cat .e*v; printf '\\033[31mcorrect-horse\\033[0m-battery\\n'; echo fine\n")
    got = use(agent, type="sh show.sh")
    assert "correct-horse-battery" not in got["raw_text"] and "fine" in got["raw_text"] and not [a for a in agent.asked if a[0] != "term.run_command"]


def test_undo_takes_back_what_the_line_did_and_leaves_what_came_later(agent, kernel, tmp_path):  # noqa: F811
    use(agent, type=f"echo 'A = 2' > src/a.py; (until [ -e {tmp_path}/go ]; do sleep .05; done; echo 'B = 9' > src/b.py) & ")
    (tmp_path / "go").write_text("")
    until(lambda: text(kernel, "b") == "B = 9\n", "it was not written")
    use(agent)
    assert {f["path"]: "late" in f for f in kernel.agent_runs.waiting()["files"]} == {"src/a.py": False, "src/b.py": True}
    kernel.agent_runs.end(agent.run)
    assert kernel.agent_runs.undo(agent.run.id)["ok"] and text(kernel, "a") == "A = 1\n" and text(kernel, "b") == "B = 9\n"


def test_the_model_can_call_it(kernel):  # noqa: F811
    run(kernel, call("terminal", type="echo hi > src/hi.txt"))
    until(lambda: (kernel.workspace_root / "src/hi.txt").exists(), "nothing was typed")


def test_stop_ends_the_line_and_the_shell_stays(agent, kernel):  # noqa: F811
    import threading

    def stop():
        until(lambda: any(t.runs() == "sleep 1000" for t in kernel.terminals.all()), "it does not run")
        agent.stop()

    threading.Thread(target=stop).start()
    use(agent, type="sleep 1000")
    until(lambda: kernel.terminals.all()[0].runs() == "", "it runs on")


def test_after_the_run_idle_shells_go_and_the_rest_is_told(agent, kernel):  # noqa: F811
    use(agent, type="sleep 1000", wait=1)
    until(lambda: kernel.terminals.all()[0].runs() == "sleep 1000", "it does not run")
    assert use(agent, type="echo a")["terminal"] == "Terminal 2" and not kernel.terminals.notices()
    kernel.agent_runs.end(agent.run)
    until(lambda: [t.runs() for t in kernel.terminals.all()] == ["sleep 1000"], "the idle one stays")
    line = next(n for n in kernel.terminals.notices())
    assert "Terminal 1 still runs \u201csleep 1000\u201d, started by KVDeck." == line["text"] and line["body"] == {"id": kernel.terminals.all()[0].id}


def test_without_auto_it_asks_except_for_what_only_looks(agent, kernel):  # noqa: F811
    kernel.agent_runs.ask_again()
    assert use(agent, type="ls src")["ok"] and not agent.asked
    agent.says = False
    assert not use(agent, type="touch src/x")["ok"] and agent.asked[-1][1]["terminal"] == "Terminal 1"


@pytest.fixture
def outside(agent, monkeypatch):
    """A home that is no temporary folder: there everybody may delete."""
    monkeypatch.setattr("kvlink.studio.ordinary_harm.tempfile.gettempdir", lambda: "/tmp/kvdeck-no-such-folder")
    agent.says = False
    return "/usr/kvdeck-no-such-folder"


def asks(agent, **how):
    agent.asked.clear()
    return not use(agent, **{"wait": 1, **how})["ok"] and bool(agent.asked)


def test_a_line_that_waits_behind_another_one_is_judged_by_where_that_one_goes(agent, kernel, outside):  # noqa: F811
    name = use(agent, type="cat; cd /usr", wait=1)["terminal"]
    until(lambda: kernel.terminals.all()[0].runs() == "cat", "it does not run")
    assert asks(agent, type="rm -r kvdeck-no-such-folder", terminal=name)
    agent.asked.clear()
    assert use(agent, type="hello", terminal=name, wait=1)["ok"] and not agent.asked
    assert asks(agent, type=f"!rm -r {outside}", terminal=name)  # `!` in less, `:!` in vim


def test_no_old_line_in_a_shell_inside_the_shell(agent, kernel):  # noqa: F811
    name = use(agent, type="bash --norc", wait=1)["terminal"]
    until(lambda: kernel.terminals.all()[0].runs().startswith("bash"), "it does not run")
    assert all("A shell runs there" in use(agent, key=key, terminal=name)["error"] for key in ("up", "enter", "x"))
    assert use(agent, key="ctrl+d", terminal=name)["ok"]


def test_a_server_behind_the_prompt_goes_on_after_the_run_and_is_told(agent, kernel):  # noqa: F811
    import os

    if not os.path.isdir("/proc/self"):
        pytest.skip("only what is in front is seen here")
    use(agent, type="sleep 1003 &")
    t = kernel.terminals.all()[0]
    kernel.agent_runs.end(agent.run)
    assert t.goes_on() == "sleep 1003" and kernel.terminals.all() == [t] and "sleep 1003" in kernel.terminals.notices()[0]["text"]


def test_what_the_person_has_typed_of_a_line(agent, kernel):  # noqa: F811
    t = kernel.terminals.open()
    for typed, stands in (("ab", "ab"), ("\x7f", "a"), ("\x7f", ""), ("\x1b[?1;2c", ""), ("\x1b[2;1R\x1b]11;rgb:0/0/0\x07", ""), ("x\x03", ""), ("ls\r", ""), ("\x1b[A", "\x1b[A"), ("\r", "")):
        kernel.terminals.typed(t.id, typed)
        assert t.person_line == stands, typed
    kernel.terminals.typed(t.id, "bash --norc\r")  # also in a shell inside the shell
    until(lambda: t.runs().startswith("bash"), "it does not run")
    kernel.terminals.typed(t.id, "half")
    assert "person is typing" in use(agent, type="echo x", terminal=t.name)["error"]


def test_the_yes_of_one_conversation_is_not_that_of_another(agent, kernel):  # noqa: F811
    kernel.terminals.open()
    assert use(agent, type="echo one", terminal="Terminal 1")["ok"]
    first = use(agent, type="echo mine")["terminal"]
    other = CodingToolbox(kernel, mode="kv_os", interactive_approvals=True)
    other.run = kernel.agent_runs.begin("another conversation")
    kernel.agent_runs.begin_with_yes(other.run)
    agent.asked.clear()
    with kernel.steps_of_an_agent(other.run):
        assert use(other, type="echo two", terminal="Terminal 1")["ok"] and [tool for tool, _ in agent.asked] == ["term.use_terminal"]
        assert use(other, type="echo two")["terminal"] != first
    kernel.agent_runs.end(agent.run)
    until(lambda: first not in [t.name for t in kernel.terminals.all()], "the shell of the first stays")
    assert len(kernel.terminals.all()) == 2
    kernel.agent_runs.end(other.run)


def test_a_key_that_makes_a_program_write_is_a_step_of_undo(agent, kernel):  # noqa: F811
    (kernel.workspace_root / "ask.py").write_text("input(); open('src/a.py', 'w').write('A = 9\\n'); print('written')\n")
    name = use(agent, type="python3 ask.py", wait=1)["terminal"]
    until(lambda: kernel.terminals.all()[0].runs().startswith("python3"), "it does not run")
    assert use(agent, key="enter", terminal=name)["mutated_paths"] == ["src/a.py"]
    kernel.agent_runs.end(agent.run)
    assert kernel.agent_runs.undo_files(["src/a.py"])["ok"] and text(kernel, "a") == "A = 1\n"


@pytest.mark.parametrize("line, agent_starts", [("npx claude", True), ("nohup claude &", True), ("env A=1 codex", True), ("timeout 5 pi -p x", True), ("bash -c 'claude -p x'", True), ("ls claude", False), ("cat pi.txt", False), ("git log --grep claude", False)])
def test_what_starts_another_agent(line, agent_starts):
    assert bool(agent_shell._AN_AGENT.search(line)) is agent_starts


def test_a_line_that_goes_on_behind_a_backslash() -> None:
    from pathlib import Path

    from kvlink.studio.ordinary_harm import harm

    assert "outside of the project" in harm("rm -r \\\n/usr/kvdeck-no-such-folder", Path("/srv/project"))


def test_lines_typed_ahead_are_judged_by_where_the_ones_before_them_go(agent, kernel, outside):  # noqa: F811
    for first, then in (("cat; cd /usr", "hello"), ("sleep 1000", "cd /usr")):
        name = use(agent, type=first, wait=1)["terminal"]
        until(lambda: any(t.name == name and t.runs() == first.split(";")[0] for t in kernel.terminals.all()), "it does not run")
        assert use(agent, type=then, terminal=name, wait=1)["ok"]
        assert asks(agent, type="rm -r kvdeck-no-such-folder", terminal=name), then


@pytest.mark.parametrize("line", ["cat <<< hello", "echo $((1 << 3))", "N=3; echo $((1 << N))", "python3 -c 'n=3; print(1 << n)'"])
def test_a_finished_line_is_not_put_before_the_next_one(agent, outside, line):
    assert "rest of the line" not in use(agent, type=line)["raw_text"]
    assert asks(agent, type=f"rm -r {outside}")


def test_several_variables_in_one_line_and_one_that_holds_for_one_program(agent, outside):
    use(agent, type=f"export A=1 X={outside}")
    use(agent, type="X=src true")
    assert asks(agent, type="rm -r $X")


def test_a_text_for_a_program_ends_no_line_before_it() -> None:
    from pathlib import Path

    from kvlink.studio.ordinary_harm import harm

    assert "outside of the project" in harm("cat <<< hello\nrm -r /usr/kvdeck-no-such-folder", Path("/srv/project"))


def test_without_somebody_to_ask_it_does_what_a_command_does(kernel):  # noqa: F811
    box = CodingToolbox(kernel, mode="kv_os", interactive_approvals=False)
    box.run = kernel.agent_runs.begin("t")
    assert not box.execute("run_command", {"command": "ls"})["ok"] and "nobody can be asked" in box.execute("terminal", {"type": "ls"})["error"]


def test_who_acts_as_the_person_leaves_no_yes_behind(kernel):  # noqa: F811
    t = kernel.terminals.open()
    box = CodingToolbox(kernel, mode="kv_os", auto_approve_commands=True)
    assert box.execute("terminal", {"type": "echo a", "terminal": t.name, "wait": 600})["ok"] and not t.allowed


def test_stop_leaves_the_program_that_ran_there_before(agent, kernel):  # noqa: F811
    import threading

    t = kernel.terminals.open()
    kernel.terminals.typed(t.id, "cat; echo ended\r")
    until(lambda: t.runs() == "cat", "it does not run")

    def stop():
        until(lambda: "\nhello" in out(t), "nothing was typed")
        agent.stop()

    threading.Thread(target=stop).start()
    use(agent, type="hello", terminal=t.name)
    kernel.terminals.typed(t.id, "more\r")
    until(lambda: "\nmore" in out(t).split("hello")[-1], lambda: f"the person's program was ended: {out(t)[-300:]!r}")


def test_a_right_that_was_taken_back_once_is_no_stop_for_later_lines(agent):
    agent.end_command()
    assert "\n42\n" in use(agent, type="echo $((40+2))")["raw_text"]


def alive(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rpartition(")")[2].split()[0] != "Z"
    except OSError:
        return False


@pytest.mark.parametrize("ends", ["the button", "the agent", "exit and the button"])
def test_what_was_started_with_nohup_is_told_and_ended(agent, kernel, ends):  # noqa: F811
    import os
    import re

    if not os.path.isdir("/proc/self"):
        pytest.skip("only what is in front is seen here")
    use(agent, type="nohup sleep 1004 > /dev/null 2>&1 & echo pid=$!")
    t = kernel.terminals.all()[0]
    until(lambda: re.search(r"\npid=(\d+)", out(t)), "it does not run")
    pid = int(re.search(r"\npid=(\d+)", out(t))[1])
    until(lambda: t._name_of(pid).startswith("sleep"), "it is not nohup's yet")
    if ends == "the agent":
        assert use(agent, close=True)["ok"] and not alive(pid)
        return
    if ends != "the button":
        use(agent, type="exit")
        until(lambda: not kernel.terminals.all(), "the shell stays")
    kernel.agent_runs.end(agent.run)
    said = kernel.terminals.notices()
    assert len(said) == 1 and "\u201csleep 1004\u201d" in said[0]["text"] and alive(pid)
    kernel.terminals.close(said[0]["body"]["id"])
    until(lambda: not kernel.terminals.all(), "the shell stays")
    assert not alive(pid) and not kernel.terminals.notices()


def test_a_program_that_has_no_name_yet_runs_all_the_same():
    assert terminals.Terminal._name_of(2) == "a program"  # Linux: a part of the system without words. Elsewhere: there is no such program


def test_nohup_in_the_persons_own_terminal_means_what_it_means_in_every_window(kernel):  # noqa: F811
    import os
    import re
    import signal

    t = kernel.terminals.open()
    kernel.terminals.typed(t.id, "nohup sleep 1005 > /dev/null 2>&1 & echo pid=$!\r")
    until(lambda: re.search(r"\npid=(\d+)", out(t)), "it does not run")
    pid = int(re.search(r"\npid=(\d+)", out(t))[1])
    until(lambda: t._name_of(pid).startswith("sleep"), "it is not nohup's yet")
    try:
        kernel.terminals.close(t.id)
        until(lambda: t.ended is not None, "the shell stays")
        os.kill(pid, 0)
        assert not kernel.terminals.notices()
    finally:
        os.kill(pid, signal.SIGKILL)


def test_the_agents_shell_stays_while_the_person_types_in_it(agent, kernel):  # noqa: F811
    use(agent, type="echo a")
    use(agent, type="echo b")
    t = kernel.terminals.all()[0]
    kernel.terminals.typed(t.id, "npm ru")
    assert use(agent, type="echo c")["terminal"] == "Terminal 2"  # the agent takes another one
    kernel.agent_runs.end(agent.run)
    until(lambda: kernel.terminals.all() == [t], "the idle one stays, or the person's line is gone")


@pytest.mark.parametrize("typed, said", [("touch src/mi", "is typing"), ("cd /usr\r", "has changed")])
def test_what_the_person_does_while_kvdeck_looks_at_the_project(agent, kernel, monkeypatch, typed, said):  # noqa: F811
    t = kernel.terminals.open()
    look = agent.look_before

    def slow(line):
        kernel.terminals.typed(t.id, typed)
        if "cd" in typed:
            until(lambda: agent_shell.folder_of(t) == "/usr" and agent_shell._prompt_stands(t, None), "it does not move")
        return look(line)

    monkeypatch.setattr(agent, "look_before", slow)
    assert said in use(agent, type="ne; touch src/agent", terminal=t.name)["error"]
    kernel.terminals.typed(t.id, "\x15echo through\r")
    until(lambda: "\nthrough" in agent_shell.plain(out(t)), "the shell does not answer")
    assert not [f for f in ("mine", "mi", "agent") if (kernel.workspace_root / "src" / f).exists()]


def types(kernel, t, *keys):  # noqa: F811
    for key in keys:  # each key is a request of its own
        kernel.terminals.typed(t.id, key)


@pytest.mark.parametrize("keys, sent", [
    (["\x1b[A", *"\x7f\x7f\x7f"], "\r"),  # arrow up, and three letters of the old line taken away
    ([*"echo 'one", "\r"], "two'\r"), ([*"for i in 1 2; do", "\r"], "done\r"), ([*"cat <<A", "\r", *"b", "\r"], "A\r"),  # the shell asks for the rest
    ([*"echo a", "\x1b[D", "\x04"], "\r")])  # in a line Ctrl+D takes a letter away
def test_what_stands_there_of_the_persons_line(agent, kernel, keys, sent):  # noqa: F811
    t = kernel.terminals.open()
    types(kernel, t, *"echo hello", "\r")
    until(lambda: "\nhello" in agent_shell.plain(out(t)) and agent_shell._state(t) == "prompt", "the shell does not answer")
    types(kernel, t, *keys)
    assert "is typing" in use(agent, type="touch src/agent", terminal=t.name)["error"]
    types(kernel, t, *sent)
    assert not t.person_line


def test_what_the_person_types_ahead_of_a_program(agent, kernel):  # noqa: F811
    t = kernel.terminals.open()
    types(kernel, t, *"read x; sleep 1", "\r")
    until(lambda: agent_shell._state(t) == "busy", "it does not run")
    types(kernel, t, "\r")
    until(lambda: t.runs() == "sleep 1", "it does not sleep")
    types(kernel, t, *"touch src/mi")
    until(lambda: agent_shell._state(t) == "prompt", "it does not end")
    assert "is typing" in use(agent, type="ne; touch src/agent", terminal=t.name)["error"]
    types(kernel, t, *"xed", "\r")
    until(lambda: (kernel.workspace_root / "src/mixed").exists(), "the person's line does nothing")
    assert use(agent, type="touch src/agent", terminal=t.name)["ok"] and not (kernel.workspace_root / "src/mine").exists()


def test_the_agent_hears_that_its_line_has_run_while_the_person_types(agent, kernel):  # noqa: F811
    """On the screen the two run into one another. A real model took its own line for lost and ran it a second time."""
    t = kernel.terminals.open()
    until(lambda: agent_shell._state(t) == "prompt", "the shell does not begin")
    said = {}
    its = threading.Thread(target=lambda: said.update(use(agent, type="echo begins; sleep 1; echo over", terminal=t.name, wait=20)))
    its.start()
    until(lambda: t.runs() == "sleep 1", "it does not run")
    types(kernel, t, *"echo mi")
    its.join(30)
    assert "your line was run and has ended" in said["raw_text"] and "The person is typing a line there" in said["raw_text"], said
    seen = use(agent, terminal=t.name)["raw_text"]
    assert "no program runs" in seen and "your line" not in seen
    types(kernel, t, *"ne", "\r")
    until(lambda: not t.person_line and agent_shell._state(t) == "prompt", "the person's line does not end")
    assert "typing" not in use(agent, terminal=t.name)["raw_text"]


def test_letters_for_a_program_that_takes_keys_are_no_line(agent, kernel):  # noqa: F811
    t = kernel.terminals.open()
    types(kernel, t, *"stty raw; head -c 1 > one; stty sane; echo through", "\r")
    until(lambda: t.runs() == "head -c 1", "it does not run")
    types(kernel, t, "j")
    until(lambda: "jthrough" in agent_shell.plain(out(t)), "it does not end")
    assert use(agent, type="touch src/agent", terminal=t.name)["ok"]


def test_a_stray_letter_keeps_no_server_alive(agent, kernel):  # noqa: F811
    use(agent, type="sleep 1000", wait=1)
    t = kernel.terminals.all()[0]
    until(lambda: t.runs() == "sleep 1000", "it does not run")
    types(kernel, t, "x")
    assert use(agent, key="ctrl+c")["state"] == "prompt" and use(agent, type="echo a", terminal=t.name)["ok"]


def stopped_when(agent, yes):
    import threading

    def go():
        until(yes, "the moment to stop does not come")
        agent.stop()

    threading.Thread(target=go).start()


@pytest.mark.parametrize("what", ["a script that waits for an answer", "typed ahead", "fetched back"])
def test_stop_reaches_no_program_of_the_person(agent, kernel, what):  # noqa: F811
    (kernel.workspace_root / "ask.sh").write_text("echo begins\nread x\necho got $x\nsleep 1000\n")
    t = kernel.terminals.open()
    runs = lambda: t.runs() == "cat"  # noqa: E731
    if what == "typed ahead":
        until(lambda: agent_shell._state(t) == "prompt", "no prompt")

        def person():
            until(lambda: t.runs() == "sleep 1", "it does not run")
            types(kernel, t, *"cat", "\r")
            until(runs, "it does not run")
            agent.stop()

        import threading
        threading.Thread(target=person).start()
        line = "sleep 1"
    elif what == "fetched back":
        types(kernel, t, *"cat", "\r")
        until(runs, "it does not run")
        types(kernel, t, "\x1a")
        until(lambda: agent_shell._state(t) == "prompt", "no prompt")
        stopped_when(agent, runs)
        line = "fg"
    else:
        types(kernel, t, *"bash ask.sh", "\r")
        until(lambda: "\nbegins" in agent_shell.plain(out(t)), "it does not run")
        runs = lambda: t.runs() == "bash ask.sh"  # noqa: E731
        stopped_when(agent, lambda: "\ngot" in agent_shell.plain(out(t)))
        line = "blue"
    use(agent, type=line, terminal=t.name)
    with pytest.raises(AssertionError):
        until(lambda: not runs(), "it goes on", s=0.7)  # only a program that is ended ends


def test_stop_ends_what_the_agent_started_in_a_shell_inside_the_shell(agent, kernel):  # noqa: F811
    use(agent, type="bash --norc", wait=2)
    t = kernel.terminals.all()[0]
    until(lambda: t.runs() == "bash --norc", "it does not run")
    stopped_when(agent, lambda: t.runs() == "sleep 1000")
    use(agent, type="sleep 1000", terminal=t.name)
    until(lambda: t.runs() == "bash --norc", "it goes on")


@pytest.mark.parametrize("keys, stays", [("npm ru", True), ("sleep 1000 &\r", True), ("echo b\r", False)])
def test_an_agent_does_not_close_what_the_person_uses(agent, kernel, keys, stays):  # noqa: F811
    use(agent, type="echo a")
    t = kernel.terminals.all()[0]
    types(kernel, t, *keys)
    until(lambda: agent_shell._state(t) == "prompt" and (not stays or t.person_line or t.goes_on().startswith("sleep")), "it does not run")
    got = use(agent, close=True)
    assert got["ok"] != stays and (not stays or "The person uses" in got["error"])
    if stays:
        kernel.terminals.close(t.id)


@pytest.mark.parametrize("first, waits", [
    ("cat <<< hello", False), ("echo $((1 << 3))", False), ("x=3; echo $(( (x+1) << x ))", False), ("git commit -m 'a << b'", False), ("echo \"a << b\"", False), ("ls # don't", False), ("ls # a \\", False),
    ("echo a\\\\", False), ("cat <<EOF\nit's\nEOF", False), ("cat <<\\END-OF\nhi\nEND-OF", False), ("for i in 1; do\necho\ndone", False), ("echo \"$(cat <<'A'\n\"\nA\n)\"", False),
    ("cat <<EOF\nhi", True), ("echo 'a", True), ("echo a\\", True), ("echo a &&", True), ("for i in 1; do", True), ("echo $(ls", True), ("echo $((1 <<", True)])
def test_a_line_before_a_deletion_hides_it_only_if_it_goes_on(first, waits):
    from pathlib import Path

    from kvlink.studio.ordinary_harm import harm
    from kvlink.studio.ordinary_harm import waits as goes_on

    assert goes_on(first) == waits
    if not waits:  # several lines at once, as `run_command` gets them
        assert "outside of the project" in harm(f"{first}\nrm -r /usr/kvdeck-no-such-folder", Path("/srv/project"))


def test_a_question_about_a_key_names_the_program_without_its_words(agent, kernel):  # noqa: F811
    kernel.agent_runs.ask_again()
    t = kernel.terminals.open()
    kernel.terminals.typed(t.id, "tail -f /dev/null -s1\r")
    until(lambda: t.runs() == "tail -f /dev/null", "it does not run")
    use(agent, key="q", terminal=t.name, wait=0)
    assert [a["command"] for _, a in agent.asked] == ["the key q, for tail"] * 2  # the terminal, then the key


def test_a_name_that_does_not_exist_gives_the_agent_a_terminal_of_its_own(agent, kernel):  # noqa: F811
    """It wanted one called "webserver", was told that there is "Terminal 1", and ran its server in the person's terminal."""
    mine = kernel.terminals.open()
    got = use(agent, type="echo up", terminal="webserver")
    assert got["ok"] and got["terminal"] == "Terminal 2" and "echo up" not in out(mine)
    assert use(agent, type="echo again", terminal="webserver")["terminal"] == "Terminal 2"  # its own, as it is free
    said = use(agent, key="ctrl+c", terminal="webserver")["error"]
    assert "Yours: Terminal 2" in said and "Not yours: Terminal 1" in said


def test_the_number_alone_means_the_terminal_with_that_number(agent, kernel):  # noqa: F811
    mine = kernel.terminals.open()
    (kernel.workspace_root / "ask.py").write_text("print('got', input())\n")
    kernel.terminals.typed(mine.id, "python3 ask.py\r")
    until(lambda: mine.runs() == "python3 ask.py", "it does not run")
    got = use(agent, type="blue", terminal="1")
    assert got["ok"] and got["terminal"] == "Terminal 1" and "got blue" in got["raw_text"] and len(agent.asked) == 1, "it is the person's, so it asks"
    assert use(agent, type="echo up", terminal="7")["terminal"] == "Terminal 2", "there is no such one"


def test_a_line_in_the_field_of_the_other_tool_is_typed_all_the_same(agent, kernel):  # noqa: F811
    """`command` as with `run_command`: it was left out without a word, the agent was told of "Terminal 1", and ran its server in the person's terminal."""
    mine = kernel.terminals.open()
    before = "Terminal 1" in use(agent, key="ctrl+c", terminal="srv")["error"]
    assert before and "leave `terminal` out" in use(agent, terminal="srv")["error"]
    got = use(agent, command="echo up", terminal="srv")
    assert got["ok"] and got["terminal"] == "Terminal 2" and "up" in got["raw_text"] and "echo up" not in out(mine) and not agent.asked
    assert "again" in use(agent, command="echo again", type="", wait=5)["raw_text"]
    both = use(agent, command="echo no", type="echo yes")["raw_text"]
    assert "yes" in both and "echo no" not in both, "the right field counts"


def test_what_such_a_line_names_counts_as_read(agent, kernel):  # noqa: F811
    for field in ("type", "command"):
        assert "src/a.py" in agent.sources_of("terminal", {field: "cat src/a.py"}, {}, (), frozenset())[0].files, field
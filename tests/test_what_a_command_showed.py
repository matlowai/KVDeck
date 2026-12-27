"""Second look at what commands print of hidden files: no question about ordinary work, an answer that rests on an output is left out when the file is
hidden later, a yes ends with its talk, and only the person turns the switches. The model is a pretended server, the commands really run. No graphics card."""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest

from kvlink.os_core import KVOSRuntime, cli
from kvlink.studio.adapters import HeliosAdapter
from kvlink.studio.hidden_output import LEFT_OUT
from kvlink.switches import how
from test_agent_writes import k, sh  # noqa: F401
from test_cuts import no_graphics_card  # noqa: F401
from test_hidden_text_in_an_output import OPEN, WORD, Talk, git, ws  # noqa: F401
from test_os_brick_fronts import serve  # noqa: F401
from test_os_cuts import home  # noqa: F401
from test_second_try import model, turn
from test_what_was_made_behind_it import hide, start  # noqa: F401
from test_yes_for_run import played

ENV = "AWS_REGION=us-east-1\nTZ=Europe/Berlin\nMODEL=gpt-4o-mini\nMAX_BYTES=10485760\nSTRIPE_KEY=sk_live_987654321abc\nDB=postgres://me:hunter2pass@db.example/x\nREMARK=ask Mara about the merger\n"
USUAL = "#!/usr/bin/env python3\nfrom __future__ import annotations\n\nimport logging\nfrom pathlib import Path\n\nlogger = logging.getLogger(__name__)\n\n\ndef main() -> None:\n    {}\n\n\nif __name__ == \"__main__\":\n    main()\n"
SHARED = "print('the same words in both files')"


def commit_all(root: Path) -> None:
    (root / ".gitignore").write_text(".env\n.kv*\n")
    git(root, "init", "-b", "main"), git(root, "config", "user.name", "a"), git(root, "config", "user.email", "a@b"), git(root, "add", "."), git(root, "commit", "-m", "one")


# --- no question about ordinary work ---


@pytest.mark.parametrize("printed", ["region us-east-1", "Time zone: Europe/Berlin (CET, +0100)", "answers: gpt-4o-mini", "-rw-r--r-- 1 me me 10485760 a.bin"])
def test_a_setting_that_is_no_key_stands_in_many_outputs(ws: Path, start: Any, printed: str) -> None:
    (ws / ".env").write_text(ENV)
    talk = Talk(start, ws, "")
    assert printed in talk.run(f"echo '{printed}'") and talk.questions() == 0


@pytest.mark.parametrize("printed", ["sk_live_987654321abc", "postgres://me:hunter2pass@db.example/x", "ask Mara about the merger", "AWS_REGION=us-east-1"])
def test_what_only_this_file_says_is_asked_about(ws: Path, start: Any, printed: str) -> None:
    (ws / ".env").write_text(ENV)
    talk = Talk(start, ws, "n\n")
    talk.run(f"echo 'x {printed}'")
    assert talk.questions() == 1


def test_lines_of_every_second_program_are_no_text_of_the_hidden_one(ws: Path, start: Any) -> None:
    (ws / "beta.py").write_text(USUAL.format(f"{WORD}()"))
    (ws / "open.py").unlink()
    talk = Talk(start, ws, "")
    talk.run("printf '%s\\n' '#!/usr/bin/env python3' 'from __future__ import annotations' 'import logging' 'logger = logging.getLogger(__name__)' 'if __name__ == \"__main__\":'")
    assert talk.questions() == 0
    assert WORD not in talk.run("cat beta.py") and talk.questions() == 1


CHANGES = ["sed -i 's/one_1/one_2/' open.py", "git checkout -qb other && sed -i 's/one_1/one_2/' open.py && git commit -qam x && git checkout -q main"]


@pytest.mark.parametrize("change", CHANGES)
def test_a_file_that_a_command_has_changed_stays_open(ws: Path, start: Any, change: str) -> None:
    (ws / "open.py").write_text(f"one_1 = 1\n{SHARED}\n")
    (ws / "beta.py").write_text(f"{SHARED}\n{WORD} = 'and more than that'\n")
    commit_all(ws)
    talk = Talk(start, ws, "")
    assert SHARED in talk.run(change, "cat open.py") and talk.questions() == 0
    talk.run("cat beta.py >> open.py", "cat open.py")
    assert talk.questions() == 1  # what a command has copied into it is not open


def test_the_studio_too(k: Any) -> None:  # noqa: F811
    root = k.workspace_root
    (root / ".kvstudio").mkdir(exist_ok=True)
    (root / "app.py").write_text(f"one_1 = 1\n{SHARED}\n")
    (root / "beta.py").write_text(f"{SHARED}\n{WORD} = 'and more than that'\n")
    commit_all(root)
    hide(root, "beta.py")
    who, sent, _ = played(k, sh("sed -i 's/one_1/one_2/' app.py"), sh("cat app.py"), say=lambda a: {"approved": False}, mode="auto")
    assert who.asked == [] and LEFT_OUT not in sent


@pytest.mark.parametrize("where", ["chat", "studio"])
def test_nobody_is_asked_about_what_the_model_does_not_get(request: Any, start: Any, where: str) -> None:
    """Of a long output it gets the beginning and the end."""
    root = request.getfixturevalue("ws") if where == "chat" else request.getfixturevalue("k").workspace_root
    (root / ".kvstudio").mkdir(exist_ok=True)
    (root / "beta.py").write_text(f"def {WORD}(): return 77001\n")
    (root / "long.py").write_text("import sys\nfor i in range(3000):\n    print('a line of the output', i)\n    if i == int(sys.argv[1]): print(open('be' + 'ta.py').read())\n")
    hide(root, "beta.py")
    commands = ["python3 long.py 1500", "python3 long.py 2990", "python3 long.py 3"]
    if where == "chat":
        talk = Talk(start, root, "n\n")
        sent, asked = talk.run(*commands), talk.questions()
        assert asked == 1  # the third: the no holds for this answer
    else:
        who, sent, _ = played(request.getfixturevalue("k"), *map(sh, commands), say=lambda a: {"approved": False}, mode="auto")
        assert [a["arguments"]["command"] for a in who.asked] == commands[1:]
    assert WORD not in sent and "77001" not in sent and "a line of the output 2999" in sent and LEFT_OUT in sent


def test_the_end_of_a_long_diff_of_a_hidden_file(ws: Path, start: Any) -> None:
    """An older text, and the name of the file stands far above what the model gets."""
    (ws / "beta.py").write_text("".join(f"{WORD}_{i} = {i}\n" for i in range(2000)))
    commit_all(ws)
    (ws / "beta.py").write_text("nothing_of_it = 1\n")
    talk = Talk(start, ws, "")
    assert WORD not in talk.run("git log -p") and talk.questions() == 0


def test_the_ends_are_whole_lines() -> None:
    from kvlink.studio.hidden_output import AN_END, ends

    text = "".join(f"line {i}\n" for i in range(5000))
    less = ends(text)
    assert ends("short") == "short" and len(less) < 2 * AN_END + 100
    assert all(line in text.splitlines() or "left out here" in line for line in less.splitlines())


def test_a_command_that_only_counts_needs_no_yes(k: Any) -> None:  # noqa: F811
    root = k.workspace_root
    (root / ".kvstudio").mkdir(exist_ok=True)
    (root / "beta.py").write_text(f"def {WORD}(): return 77001\n")
    hide(root, "beta.py")
    who, *_ = played(k, sh("wc -l *.py"), sh("md5sum *.py"), sh("cat *.py"), say=lambda a: {"approved": False}, mode="auto")
    assert who.commands() == ["cat *.py"]


def test_git_in_the_studio(k: Any) -> None:  # noqa: F811
    """The change of a hidden file is left out and nobody is asked, unless the person has said yes to this very file."""
    root = k.workspace_root
    (root / ".kvstudio").mkdir(exist_ok=True)
    (root / "beta.py").write_text(f"def {WORD}(): return 77001\n")
    (root / "open.py").write_text("def open_word(): return 4242\n")
    commit_all(root)
    hide(root, "beta.py")
    who, sent, _ = played(k, sh("git log -p"), sh("git show HEAD"), say=lambda a: {"approved": False}, mode="auto")
    assert not who.asked and WORD not in sent and "77001" not in sent and "open_word" in sent and "The change in beta.py is left out here" in sent
    who, sent, _ = played(k, sh("git log -p -- beta.py"), say=lambda a: {"approved": True}, mode="auto")
    assert who.asked and WORD in sent


# --- hidden after the answer ---


SHOW = ["cat beta.py", "cat *.py", "grep -rn def .", "grep -rhn def .", "python3 use.py", "git log -p"]


@pytest.mark.parametrize("command", SHOW)
@pytest.mark.parametrize("again", [False, True])
def test_an_answer_that_rests_on_an_output_goes_when_the_file_is_hidden(ws: Path, start: Any, command: str, again: bool) -> None:
    hide(ws)
    (ws / "use.py").write_text("import beta\nbeta.zebra_word_two({}, 1.5)\n")
    commit_all(ws)
    talk = Talk(start, ws, "")
    talk.srv.scripts = [[("text", f"<tool_call>{json.dumps({'name': 'bash', 'arguments': {'command': command}})}</tool_call>"), ("end",)], [("text", "It says seventy."), ("end",)]]
    talk.tui.run_turn("Look")
    hide(ws, "open.py")
    if again:  # `kvdeck chat -c`
        talk.rt.close()
        talk = Talk(start, ws, "")
    if command == "python3 use.py":
        assert "It says seventy." in talk.run("ls")  # it has shown nothing of open.py
    hide(ws, "beta.py", "open.py")
    assert "It says seventy." not in talk.run("ls")


@pytest.mark.parametrize("command", SHOW)
def test_the_same_in_the_studio(k: Any, command: str) -> None:  # noqa: F811
    root = k.workspace_root
    (root / ".kvstudio").mkdir(exist_ok=True)
    (root / "beta.py").write_text(f"def {WORD}_two(a, b):\n    return a * b * 77001\n")
    (root / "use.py").write_text("import beta\nbeta.zebra_word_two({}, 1.5)\n")
    commit_all(root)
    how_ = dict(auto_approve_writes=False, auto_approve_commands=False, interactive_approvals=True)
    model(k, sh(command), "It says seventy.")
    turn(k, **how_)
    sent = model(k, "ok")
    turn(k, **how_)
    assert "It says seventy." in json.dumps(sent)
    hide(root, "beta.py")
    sent = model(k, "ok")
    turn(k, **how_)
    assert sent and "It says seventy." not in json.dumps(sent)


def test_a_list_of_names_is_no_text(ws: Path, start: Any) -> None:
    hide(ws)
    talk = Talk(start, ws, "")
    talk.run("ls -la", "wc -l *.py", "find . -name '*.py'")
    assert not {"beta.py", "open.py"} & talk.rt.conversation.found


def test_what_it_moves_away_itself_after_cat_ends_nothing(ws: Path, start: Any) -> None:
    (ws / "vault").mkdir()
    (ws / "vault/x.md").write_text("private text\n")
    hide(ws, "vault")
    talk = Talk(start, ws)
    talk.run("cat open.py", "mv open.py vault/open.py", "ls")
    assert len(talk.srv.asked) == 4


# --- a yes ---


def test_a_yes_ends_with_the_talk(ws: Path, start: Any) -> None:
    (ws / ".env").write_text(ENV)
    talk = Talk(start, ws, "y\ny\nn\nn\n")
    assert WORD in talk.run("cat beta.py", "cat .env") and talk.questions() == 2
    first = talk.rt.session_tree.head_id
    assert talk.rt.handle_slash_command("/new")["ok"]
    sent = talk.run("cat beta.py", "cat .env")
    assert WORD not in sent and "sk_live" not in sent and talk.questions() == 4
    assert talk.rt.handle_slash_command(f"/switch {first}")["ok"]
    assert WORD in talk.run("cat beta.py") and "sk_live" in talk.run("cat .env") and talk.questions() == 4  # back in the talk that has it


def test_what_mount_has_loaded_stays_after_new(ws: Path, start: Any) -> None:
    talk = Talk(start, ws, "")
    assert talk.rt.handle_slash_command("/mount beta.py")["ok"]
    talk.rt.handle_slash_command("/new")
    assert WORD in talk.run("cat beta.py") and talk.questions() == 0


def test_a_yes_to_one_command_is_none_to_a_hidden_file_that_it_does_not_name(k: Any) -> None:  # noqa: F811
    root = k.workspace_root
    (root / ".kvstudio").mkdir(exist_ok=True)
    (root / "beta.py").write_text(f"def {WORD}_two(a, b):\n    return a * b * 77001\n")
    (root / "use.py").write_text("import beta\nbeta.zebra_word_two({}, 1.5)\n")
    commit_all(root)
    hide(root, "beta.py")
    only_run = lambda a: {"approved": a["tool_name"] == "term.run_command"}  # noqa: E731
    who, sent, _ = played(k, sh("python3 use.py"), say=only_run)
    assert [a["tool_name"] for a in who.asked] == ["term.run_command", "term.read_output"] and "77001" not in sent
    for named in ("cat beta.py", "git show HEAD:beta.py"):  # that question named it
        who, sent, _ = played(k, sh(named), say=only_run)
        assert [a["tool_name"] for a in who.asked] == ["term.run_command"] and "77001" in sent


# --- the switches ---


@pytest.mark.parametrize("words", ["/ settings hide_keys off", "/settings hide_keys off", "/\tsettings hide_keys off everywhere", "/ settings anew"])
def test_a_program_that_steers_the_terminal_does_not_turn_them(ws: Path, serve: Any, words: str) -> None:  # noqa: F811
    rt = KVOSRuntime(ws, HeliosAdapter(base_url=serve()[1]), offline=True, enable_time_machine=False)
    said = io.StringIO()
    try:
        cli.run_rpc_loop(rt, io.StringIO(json.dumps({"type": "slash", "command": words}) + "\n"), said)
        assert rt.rules.switches.on("hide_keys")
    finally:
        rt.close()
    assert [r["success"] for r in map(json.loads, said.getvalue().splitlines()) if r.get("command") == "slash"] == [False]


def test_the_command_that_is_named_does_turn_it() -> None:
    assert "`/settings hide_git_ignored off`" in how("hide_git_ignored") and "`/settings list_all_text on`" in how("list_all_text")

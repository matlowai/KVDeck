"""What a command prints of a file that is hidden from models, in `kvdeck chat` and for the coding agent of the Studio. What was really printed
decides: a search loses the lines of the hidden file, for all else the person is asked, and nobody is asked about ordinary work.
And: a file that is hidden while an answer is made ends that answer.

The model is a pretended server that notes what it is sent, the commands really run. No graphics card."""
from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from kvlink.os_core.tui import KVDeckTUI
from kvlink.studio.adapters import OpenAIFallbackAdapter
from kvlink.studio.config_registry import RuntimeConfigStore, workspace_config_path
from kvlink.studio.hidden_output import LEFT_OUT, HiddenOutput, OpenFiles
from test_agent_writes import k, sh  # noqa: F401
from test_cuts import no_graphics_card  # noqa: F401
from test_os_cuts import home  # noqa: F401
from test_stop_answer import Model
from test_what_was_made_behind_it import hide, start  # noqa: F401
from test_yes_for_run import played

WORD = "zebra_word"
BODY = f"def {WORD}(): return 1\n\n\ndef {WORD}_two(a, b):\n    return a * b * 77001\n"
OPEN = "def open_word(z):\n    return z * 4242\n"
MENTIONS = "are hidden from models"
LINE = "Nothing was sent: of the files whose text is in this request, 1 was hidden from models meanwhile. Ask again."


def git(ws: Path, *args: str) -> None:
    """At a fixed time. A commit's hash comes from its time too, and once on GitHub (December 28, 2026) one had the number in it that must not be seen."""
    when = {"GIT_AUTHOR_DATE": "2026-01-01T12:00:00+0000", "GIT_COMMITTER_DATE": "2026-01-01T12:00:00+0000"}
    subprocess.run(["git", "-c", "user.name=a", "-c", "user.email=a@b", *args], cwd=ws, check=True, capture_output=True, env={**os.environ, **when})


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    (root / ".kvstudio").mkdir(parents=True)
    hide(root, "beta.py")
    (root / "beta.py").write_text(BODY)
    (root / "open.py").write_text(OPEN)
    time.sleep(0.05)
    return root


class Talk:
    """`kvdeck chat` with a server. `says`: what the person types when asked. None: nobody is there (`-p`)."""

    def __init__(self, start: Any, ws: Path, says: Any = None) -> None:
        self.srv, self.out = Model(), io.StringIO()
        self.rt = start(ws, OpenAIFallbackAdapter(base_url=self.srv.url, api_key="k"))
        self.tui = None if says is None else KVDeckTUI(self.rt, stdin=io.StringIO(says), stdout=self.out, ansi=False, force_stdlib=True)

    def run(self, *commands: Any) -> str:
        """The model runs these, one in each round, and then answers. Gives back all that it was sent."""
        def step(c: Any) -> list[Any]:
            call = c if isinstance(c, dict) else {"name": "bash", "arguments": {"command": c}}
            return [("text", f"<tool_call>{json.dumps(call)}</tool_call>"), ("end",)]

        n = len(self.srv.asked)
        self.srv.scripts = [*map(step, commands), [("text", "All done."), ("end",)]]
        if self.tui is None:
            self.events = list(self.rt.agent_loop.run("Look"))
        else:
            self.tui.run_turn("Look")
        return json.dumps(self.srv.asked[n:], ensure_ascii=False)

    def questions(self) -> int:
        return self.out.getvalue().count("May the model read it?")


SHOWS = ["cat beta.py", "cat *.py", "head -5 beta.py", "python3 -c \"print(open('beta.py').read())\"", "python3 show.py", "cat beta.py; rm beta.py", "git show HEAD:beta.py", "sed -n 1,3p be*.py"]


@pytest.mark.parametrize("command", SHOWS)
def test_the_text_of_a_hidden_file_does_not_reach_the_model(ws: Path, start: Any, command: str) -> None:
    (ws / "show.py").write_text("import glob\nfor f in glob.glob('b*.py'): print('>', open(f).read())\n")
    git(ws, "init", "-b", "main"), git(ws, "add", "."), git(ws, "commit", "-m", "one")
    sent = Talk(start, ws).run(command)
    assert WORD not in sent and "77001" not in sent and LEFT_OUT in sent


@pytest.mark.parametrize("command", [
    "grep -rn def .", "grep -r def .", "grep -rn def *.py", "git grep -n def", "git grep def main", "grep -rn -A1 def .", "grep -r -B1 -A1 def", "grep -rn --color=always def .", "cd sub && grep -rn def ..",
    "grep -rn def $PWD", "grep -rn def . | sort | head -50", "grep -rno 'def [a-z_]*' .", "find . -name '*.py' | xargs grep -n def", "rg -n def", "rg def ."])
@pytest.mark.parametrize("person", [False, True])
def test_a_search_loses_the_lines_of_the_hidden_file_and_nobody_is_asked(ws: Path, start: Any, command: str, person: bool) -> None:
    if command.startswith("rg") and not shutil.which("rg"):
        pytest.skip("rg is not here")
    (ws / "sub").mkdir()
    (ws / "sub/c.py").write_text("def third(): pass\n")
    git(ws, "init", "-b", "main"), git(ws, "add", "."), git(ws, "commit", "-m", "one")
    talk = Talk(start, ws, "" if person else None)
    sent = talk.run(command)
    assert WORD not in sent and "77001" not in sent and LEFT_OUT not in sent and talk.questions() == 0
    assert "open_word" in sent and MENTIONS in sent


@pytest.mark.parametrize("command", ["git log -p", "git log -p --format=%s", "git show", "git diff HEAD~1", "git log -p --word-diff", "git diff HEAD~1 && cat open.py", "cd sub && git diff HEAD~1", "git diff"])
@pytest.mark.parametrize("person", [False, True])
def test_what_git_shows_loses_the_change_of_the_hidden_file_and_nobody_is_asked(ws: Path, start: Any, command: str, person: bool) -> None:
    (ws / "sub").mkdir()
    (ws / "sub/z.py").write_text("last = 1\n")
    git(ws, "init", "-b", "main"), git(ws, "add", "."), git(ws, "commit", "-m", "the first title")
    for name, text in (("beta.py", BODY.replace("77001", "77002")), ("open.py", OPEN.replace("4242", "4343")), ("sub/z.py", "last = 2\n")):
        (ws / name).write_text(text)
    if command != "git diff":
        git(ws, "commit", "-am", "the second title")
    talk = Talk(start, ws, "" if person else None)
    sent = talk.run(command)
    assert WORD not in sent and "7700" not in sent and LEFT_OUT not in sent and talk.questions() == 0
    assert "[The change in beta.py is left out here: the file is hidden from models.]" in sent and "4343" in sent and "last = " in sent
    assert "log" not in command or "the first title" in sent


def test_the_rest_of_a_search_stays_byte_for_byte(ws: Path) -> None:
    text = f"./open.py:1:def open_word(z):\n./beta.py:1:def {WORD}(): return 1\n./beta.py:4:def {WORD}_two(a, b):\n./beta.py: 3 errors\n--\n./n.md:7:  beta.py:9: is a name\n"
    look = HiddenOutput(ws)
    assert look.without_lines("grep -rn x .", text, {"beta.py"}) == (
        "./open.py:1:def open_word(z):\n./beta.py: 3 errors\n--\n./n.md:7:  beta.py:9: is a name\n[2 lines of files that are hidden from models are left out here.]\n", 2)
    assert look.without_lines("python -m mypy .", text, {"beta.py"}) == (text, 0)
    other = "a.py:1:x\r\n\x0bb.py-2-y\nno end"
    assert look.without_lines("grep -rn x .", other, {"beta.py"}) == (other, 0)


ORDINARY = ["grep -rn 4242 .", "cat open.py", "ls -R", "git status", "ls; echo beta.py", "wc -l *.py", "python3 -c 'print(\"=\" * 60)'", "cat twin.py", "ls sub/*", "grep -rl def ."]


@pytest.mark.parametrize("command", ORDINARY)
def test_ordinary_work_asks_nothing_and_changes_no_byte(ws: Path, start: Any, command: str) -> None:
    """The hidden file shares its header with an open one, has a rule of signs, and names a file."""
    head = "# Copyright of all who wrote this, see LICENSE\n"
    (ws / "sub").mkdir()
    (ws / "sub/a_long_name_of_a_file.txt").write_text("1\n")
    (ws / "beta.py").write_text(f"{head}{'=' * 40}\nsub/a_long_name_of_a_file.txt\n{BODY}")
    (ws / "twin.py").write_text(f"{head}def twin(): return 5\n")
    talk = Talk(start, ws, "")
    really = subprocess.run(["bash", "-lc", command], cwd=ws, capture_output=True, text=True)
    got = talk.rt.tools.bash(command)
    assert (got["stdout"], got["stderr"]) == (really.stdout, really.stderr)
    talk.run(command)
    assert talk.questions() == 0


@pytest.mark.parametrize("by", ["a lock", "a rule that /mount does not get round"])
def test_one_question_and_a_yes_holds_for_the_talk(ws: Path, start: Any, by: str) -> None:
    if by != "a lock":
        (ws / ".kvstudio/guardrails.json").write_text(json.dumps({"version": 1, "default_file_mode": "rw", "rules": [{"pattern": "beta.py", "mode": "deny"}]}))
    talk = Talk(start, ws, "y\n")
    assert WORD in talk.run("cat beta.py", "cat *.py")
    assert talk.questions() == 1 and "beta.py, hidden from models" in talk.out.getvalue()
    assert WORD in talk.run("head -3 beta.py") and talk.questions() == 1
    assert WORD in talk.run("grep -rn def .")  # and nothing is left out of a search any more
    talk.rt.close()
    again = Talk(start, ws, "")
    assert WORD in again.run("cat beta.py") and again.questions() == 0  # `kvdeck chat -c`: the same talk


def test_a_yes_is_for_the_files_in_the_question(ws: Path, start: Any) -> None:
    (ws / "gamma.py").write_text("def giraffe_word(): return 2\n")
    hide(ws, "beta.py", "gamma.py")
    talk = Talk(start, ws, "y\nn\n")
    sent = talk.run("cat beta.py", "cat gamma.py")
    assert WORD in sent and "giraffe" not in sent and talk.questions() == 2


def test_the_yes_for_a_file_with_keys(ws: Path, start: Any) -> None:
    """/mount does not load it, and a yes to its text does not either: only what the command printed goes along."""
    (ws / ".env").write_text("STRIPE_KEY=sk_live_987654321abc\n")
    talk = Talk(start, ws, "y\n")
    assert "sk_live_987654321abc" in talk.run("cat .env", "cat .env") and talk.questions() == 1
    assert not talk.rt.agent_loop.dispatch_tool("read", {"path": ".env"})["ok"]
    talk.rt.close()
    again = Talk(start, ws)
    assert "sk_live_987654321abc" in again.run("cat .env")  # the same talk
    again.rt.close()
    new = Talk(start, ws)
    new.rt.conversation.anew = True
    assert "sk_live_987654321abc" not in new.run("cat .env")


@pytest.mark.parametrize("says", ["n\n", ""])
def test_no_or_nobody(ws: Path, start: Any, says: str) -> None:
    talk = Talk(start, ws, says)
    sent = talk.run("cat beta.py")
    assert WORD not in sent and LEFT_OUT in sent and talk.questions() == 1


def test_what_was_typed_before_the_question_is_no_answer_to_it(ws: Path, start: Any) -> None:
    talk = Talk(start, ws, "yes please, and then the tests\nn\n")
    assert WORD not in talk.run("cat beta.py")
    assert talk.tui is not None and talk.tui._typed_ahead == ["yes please, and then the tests"]


def test_stop_at_the_question(ws: Path, start: Any) -> None:
    talk = Talk(start, ws, "")
    assert talk.tui is not None

    def esc(_: str) -> str:
        raise KeyboardInterrupt

    talk.tui._read_line = esc  # type: ignore[method-assign]
    assert WORD not in talk.run("cat beta.py") and len(talk.srv.asked) == 1
    talk.tui._read_line = lambda _: "n"  # type: ignore[method-assign]
    talk.run("cat beta.py")
    assert "All done." in talk.out.getvalue() and WORD not in json.dumps(talk.srv.asked)


def test_a_large_hidden_file_that_the_command_names(ws: Path, start: Any, monkeypatch: Any) -> None:
    monkeypatch.setattr("kvlink.studio.hidden_output.HIDDEN_ROOM", 20)
    assert WORD not in Talk(start, ws).run("head -3 beta.py", "grep -rn def .")


def ask_first(ws: Path, mode: str) -> None:
    RuntimeConfigStore(workspace_config_path(ws)).update({"agent_commands": mode})


def test_the_setting_of_the_studio_holds_here_too(ws: Path, start: Any) -> None:
    ask_first(ws, "ask")
    talk = Talk(start, ws, "n\ny\na\n")
    talk.run("ls", "touch one", "touch two", "touch three", "touch four")
    assert [(ws / n).exists() for n in ("one", "two", "three", "four")] == [False, True, True, True]
    assert talk.out.getvalue().count("The model wants to run this command") == 3
    ask_first(ws, "auto")  # Studio changes it while the chat runs
    talk.run("touch five")
    assert (ws / "five").exists() and talk.out.getvalue().count("The model wants to run this command") == 3
    ask_first(ws, "ask")
    sent = Talk(start, ws).run("touch six", "ls")
    assert not (ws / "six").exists() and "That is not a no." in sent


# --- hidden while an answer is made ---


def test_a_file_hidden_meanwhile_ends_the_answer(ws: Path, start: Any) -> None:
    hide(ws)
    talk = Talk(start, ws)
    stream, asked = talk.rt.adapter.stream_completion, []

    def and_then_hidden(*a: Any, **kw: Any) -> Any:
        asked.append(1)
        yield from stream(*a, **kw)
        if len(asked) == 2:
            hide(ws, "beta.py")

    talk.rt.adapter.stream_completion = and_then_hidden
    read = lambda name: {"name": "read", "arguments": {"path": name}}  # noqa: E731
    sent = talk.run(read("beta.py"), read("open.py"), read("open.py"))
    assert WORD in sent and len(talk.srv.asked) == 2  # the third request would have had it again
    assert "".join(e.get("delta", "") for e in talk.events if e["type"] == "content").count(LINE) == 1
    assert [e for e in talk.events if e["type"] == "loop_done"][0]["ok"] is False
    assert WORD not in talk.run("ls")


@pytest.mark.parametrize("command", ["cat beta.py", "python3 -c \"print('>', open('beta.py').read())\""])
def test_also_what_a_command_had_printed(ws: Path, start: Any, command: str) -> None:
    hide(ws)
    talk = Talk(start, ws)
    stream, asked = talk.rt.adapter.stream_completion, []

    def and_then_hidden(*a: Any, **kw: Any) -> Any:
        asked.append(1)
        yield from stream(*a, **kw)
        if len(asked) == 2:
            hide(ws, "beta.py")

    talk.rt.adapter.stream_completion = and_then_hidden
    talk.run(command, "ls", "ls")
    assert len(talk.srv.asked) == 2


def test_hidden_while_the_command_runs(ws: Path, start: Any) -> None:
    hide(ws)
    talk = Talk(start, ws)

    def person() -> None:
        while not (ws / "begun").exists():
            time.sleep(0.02)
        hide(ws, "beta.py")
        (ws / "go_on").write_text("")

    (one := threading.Thread(target=person)).start()
    sent = talk.run("cat beta.py; touch begun; while [ ! -e go_on ]; do sleep 0.05; done")
    one.join()
    assert WORD not in sent and LEFT_OUT in sent


def test_another_file_hidden_meanwhile_ends_nothing(ws: Path, start: Any) -> None:
    hide(ws)
    talk = Talk(start, ws)
    stream = talk.rt.adapter.stream_completion

    def and_then_hidden(*a: Any, **kw: Any) -> Any:
        yield from stream(*a, **kw)
        hide(ws, "beta.py")

    talk.rt.adapter.stream_completion = and_then_hidden
    talk.run("cat open.py", {"name": "read", "arguments": {"path": "open.py"}}, "ls")
    assert len(talk.srv.asked) == 4


def test_what_the_model_does_itself_ends_nothing(ws: Path, start: Any) -> None:
    """It moves a file that it has read into a hidden folder, and it writes a tag that hides a file."""
    (ws / "vault").mkdir()
    (ws / "vault/x.md").write_text("private text\n")
    (ws / ".kvstudio/guardrails.json").write_text(json.dumps({"version": 1, "default_file_mode": "rw", "rules": [], "locked_paths": ["vault"], "deny_tags": ["mine"]}))
    talk = Talk(start, ws)
    talk.run({"name": "read", "arguments": {"path": "open.py"}}, "mv open.py vault/open.py", {"name": "write", "arguments": {"path": "n.md", "content": "---\ntags: [mine]\n---\nnote\n"}}, "ls")
    assert len(talk.srv.asked) == 5


# --- the coding agent of the Studio: the same code ---


def test_the_studios_agent_searches_without_a_question(k: Any) -> None:  # noqa: F811
    (k.workspace_root / "beta.py").write_text(BODY)
    (k.workspace_root / "open.py").write_text(OPEN)
    (k.workspace_root / "show.py").write_text("import glob\nfor f in glob.glob('b*.py'): print('>', open(f).read())\n")
    (k.workspace_root / ".kvstudio").mkdir(exist_ok=True)
    hide(k.workspace_root, "beta.py")
    who, sent, _ = played(k, sh("grep -rn def ."), say=lambda a: {"approved": False}, mode="auto")
    assert who.asked == [] and WORD not in sent and "open_word" in sent and MENTIONS in sent
    who, sent, _ = played(k, sh("python3 show.py"), say=lambda a: {"approved": False}, mode="auto")
    assert [a["tool_name"] for a in who.asked] == ["term.read_output"] and WORD not in sent and LEFT_OUT in sent


# --- speed ---


def test_it_is_not_felt(tmp_path: Path) -> None:
    """5 MB of output and 20,000 files; the hidden file has 4,000 lines like those in the output. Without blocks: 13 s."""
    for i in range(200):
        (tmp_path / f"d{i}").mkdir()
        for j in range(100):
            (tmp_path / f"d{i}/f{j}.py").write_text(f"def name_{i}_{j}(value, other):\n    return value + other * {i * j}\n")
    (tmp_path / "beta.py").write_text("".join(f"def hidden_{i}(value, other):  # and more words here\n    return value + other - {i + 900000}\n" for i in range(2000)))
    names = {str(p.relative_to(tmp_path)): p.stat().st_size for p in tmp_path.rglob("*.py")}
    lines = [f"./d{i % 200}/f{i % 100}.py:{i}:def name_{i % 200}_{i % 100}(value, other):  # words and more of them, {i}\n" for i in range(62_000)]
    look, text = HiddenOutput(tmp_path), "".join(lines)
    assert len(text) > 5_000_000 and len(names) > 20_000
    began = time.perf_counter()
    kept, out = look.without_lines("grep -rn def .", text, {"beta.py"})
    assert out == 0 and kept == text and look.shown(kept, ["beta.py"], OpenFiles(tmp_path, names)) == []
    took = time.perf_counter() - began
    print(f"nothing hidden in it: {took:.2f} s")
    began = time.perf_counter()
    assert look.shown(text + "x def hidden_7(value, other):  # and more words here\n", ["beta.py"], OpenFiles(tmp_path, {n: s for n, s in names.items() if n != "beta.py"})) == ["beta.py"]
    print(f"with a line of it: {time.perf_counter() - began:.2f} s")
    assert took < 2

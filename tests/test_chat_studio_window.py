"""The window of `kvdeck chat` with Studio's agent behind it . Real kernel and tools, a pretended model."""
from __future__ import annotations

import io
import json
import os
import pty
import re
import select
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import pytest

from kvlink.os_core import cli
from kvlink.studio.config_registry import RuntimeConfigStore, workspace_config_path

from test_chat_studio_agent import CODE, KEY, REPAIR, ask, call, page, ws  # noqa: F401
from test_terminal_conversation import Texts, texts  # noqa: F401


def window(ws: Path, server: Any, *lines: str, more: tuple[str, ...] = ()) -> str:  # noqa: F811
    out = io.StringIO()
    typed = io.StringIO("".join(f"{line}\n" for line in (*lines, "/quit")))
    assert cli.main(["chat", "--workspace", str(ws), "--backend", server.url, "--no-tui", *more], stdin=typed, stdout=out) == 0
    return out.getvalue()


def commands_ask(ws: Path) -> None:  # noqa: F811
    RuntimeConfigStore(workspace_config_path(ws)).update({"agent_commands": "ask"})


def test_one_conversation_with_studios_agent(ws: Path, texts: Texts) -> None:  # noqa: F811
    texts.says = [REPAIR, "Now it adds.", "THE-SECOND"]
    said = window(ws, texts, "Repair add", "And now?")
    assert (ws / "calc.py").read_text() == CODE.replace("a - b", "a + b")
    assert "Now it adds." in said and "THE-SECOND" in said and "What was really done: 1 file changed (calc.py)" in said
    assert "Now it adds." in json.dumps(texts.asked[2]["messages"]) and "grep_code" in json.dumps(texts.asked[0]["tools"])
    k = page(ws, texts)
    try:
        assert [len(t["turns"]) for t in k.threads.values() if t["turns"]] == [2] and any(e.get("run") for e in k.undo_stack)
    finally:
        k.close()


def test_c_goes_on_from_the_window_and_into_it(ws: Path, texts: Texts) -> None:  # noqa: F811
    texts.says = ["FROM-THE-WINDOW", "FROM-A-QUESTION", "Third."]
    window(ws, texts, "/mount calc.py", "One")
    assert ask(ws, texts, "-c", "Two")[0] == 0 and "FROM-THE-WINDOW" in json.dumps(texts.asked[1])
    said = window(ws, texts, "/bus", "Three", more=("-c",))
    assert "FROM-A-QUESTION" in json.dumps(texts.asked[2]) and "calc.py" in said and "return a - b" in json.dumps(texts.asked[2])


@pytest.mark.parametrize("said, runs", [(["y", "y"], [True, True]), (["n", "y"], [False, True]), (["a"], [True, True]), ([], [False, False])])
def test_commands_are_asked_about_by_the_setting(ws: Path, texts: Texts, said: list[str], runs: list[bool]) -> None:  # noqa: F811
    """"a" holds for this answer alone. Whoever closes the window at a question has not said yes."""
    commands_ask(ws)
    texts.says = [call("run_command", command="touch one.txt"), call("run_command", command="touch two.txt"), "Done.",
                  call("run_command", command="touch three.txt"), "Done."]
    out = io.StringIO()
    typed = "".join(f"{line}\n" for line in ("Go", *said, *(["Again", "n", "/quit"] if said else [])))
    assert cli.main(["chat", "--workspace", str(ws), "--backend", texts.url, "--no-tui"], stdin=io.StringIO(typed), stdout=out) == 0
    assert [(ws / f).exists() for f in ("one.txt", "two.txt")] == runs and not (ws / "three.txt").exists()
    assert "May this command run?\n  touch one.txt" in out.getvalue()


def test_with_the_usual_setting_only_what_may_do_harm_is_asked(ws: Path, texts: Texts) -> None:  # noqa: F811
    texts.says = [call("run_command", command="touch one.txt"), call("run_command", command="sudo -n touch two.txt"), "Done."]
    said = window(ws, texts, "Go", "n")
    assert (ws / "one.txt").exists() and not (ws / "two.txt").exists() and said.count("May this command run?") == 1 and "[error] bash: you said no" in said


def test_a_file_that_starts_by_itself_later_is_asked_about(ws: Path, texts: Texts) -> None:  # noqa: F811
    task = call("write_file", path=".vscode/tasks.json", content='{"tasks": []}\n')
    texts.says = [task, "No.", task, "Yes."]
    said = window(ws, texts, "Write it", "n", "/bus")
    assert not (ws / ".vscode").exists() and 'May .vscode/tasks.json be written?\nIt would be:\n  {"tasks": []}' in said
    window(ws, texts, "Write it", "y")
    assert (ws / ".vscode" / "tasks.json").exists()


def test_an_edit_that_a_rule_asks_about(ws: Path, texts: Texts) -> None:  # noqa: F811
    (ws / ".kvstudio").mkdir()
    (ws / ".kvstudio" / "guardrails.json").write_text(json.dumps({"rules": [{"pattern": "calc.py", "mode": "confirm_write"}]}))
    texts.says = [call("read_file", path="calc.py"), REPAIR, "No.", call("read_file", path="calc.py"), REPAIR, "Yes."]
    said = window(ws, texts, "Repair", "n", "/bus")
    assert (ws / "calc.py").read_text() == CODE and "May calc.py be written?" in said, said
    window(ws, texts, "Repair", "y")
    assert (ws / "calc.py").read_text() != CODE


def test_a_question_shows_what_would_move_the_cursor(ws: Path, texts: Texts) -> None:  # noqa: F811
    commands_ask(ws)
    texts.says = [call("run_command", command="touch bad.txt #\x1b[2K\rls"), "Done."]
    said = window(ws, texts, "Go", "n")
    asked = said[said.index("May this command run?"):]
    assert "touch bad.txt #\\x1b[2K\\rls" in asked and "\x1b" not in asked


def test_a_hidden_file_stays_hidden(ws: Path, texts: Texts) -> None:  # noqa: F811
    texts.says = [call("run_command", command="cat calc.py .env"), "Done."]
    said = window(ws, texts, "/mount .env", "Show me the settings", "n")
    assert "is not loaded" in said and KEY not in json.dumps(texts.asked)


def test_mount_forget_undo_and_new(ws: Path, texts: Texts) -> None:  # noqa: F811
    texts.says = [REPAIR, "Repaired.", "Fresh."]
    said = window(ws, texts, "/mount calc.py", "/bus", "/mount not.py", "/forget calc.py", "/bus", "Repair", "/undo", "/new", "Hello", "/soul", "/help", "/tree", "/reload", "/settings")
    assert "Loaded calc.py." in said and "Workspace file not found: not.py" in said and "calc.py is forgotten." in said and "No file is loaded." in said
    assert (ws / "calc.py").read_text() == CODE and "Taken back: " in said and "Repaired." not in json.dumps(texts.asked[-1])
    assert "has no souls" in said and "nothing to load again" in said and "is not in this window yet" not in said and "/undo" in said and "hide_keys" in said


def test_forget_says_what_is_the_matter_with_a_hidden_file(ws: Path, texts: Texts) -> None:  # noqa: F811
    (ws / ".env").write_text("KEY=1\n")
    (ws / "open.py").write_text("a = 1\n")
    said = window(ws, texts, "/forget .env", "/forget open.py", "/forget not.py")
    assert ".env is hidden from models and not loaded." in said and "/new begins one without it" in said
    assert "open.py is not loaded. /files shows what is." in said and "not.py is not loaded. /files shows what is." in said


def test_the_line_names_the_time_that_was_over(ws: Path, texts: Texts) -> None:  # noqa: F811
    RuntimeConfigStore(workspace_config_path(ws)).update({"agent_minutes": 0.05})
    texts.says = [call("run_command", command="sleep 30", timeout=60), "Done."]
    said = window(ws, texts, "Go")
    assert "because the time for this request is nearly over" in said and "after 60 s" not in said


def test_a_server_that_goes_away_does_not_end_the_window(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    from kvlink.studio.kernel import StudioKernel

    real, asked = StudioKernel.run_coding_agent_turn, []

    def once(self: Any, *a: Any, **k: Any) -> Any:
        asked.append(1)
        if len(asked) == 1:
            raise ConnectionRefusedError(111, "Connection refused")
        return real(self, *a, **k)

    monkeypatch.setattr(StudioKernel, "run_coding_agent_turn", once)
    texts.says = ["Here again."]
    said = window(ws, texts, "Go", "Go on")
    assert "Here again." in said and "Traceback" not in said


@pytest.mark.parametrize("error, words", [(RuntimeError("Cannot validate the Helios brick registry"), "did not answer when it was asked which files"),
                                          (KeyError("odd"), "KVDeck broke off: KeyError: 'odd' (test_chat_studio_window.py, line")])
def test_an_error_in_the_middle_does_not_end_the_window(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch, error: Exception, words: str) -> None:  # noqa: F811
    from kvlink.studio.agent_policy import KVOSPolicy

    real, asked = KVOSPolicy.compose, []

    def second(self: Any) -> Any:
        asked.append(1)
        if len(asked) == 2:
            raise error
        return real(self)

    monkeypatch.setattr(KVOSPolicy, "compose", second)
    texts.says = [REPAIR, "Here again."]
    said = window(ws, texts, "Repair add", "Go on")
    assert words in said and "Here again." in said and "What was really done: 1 file changed (calc.py)" in said and "Repair add" in json.dumps(texts.asked[-1])


class Terminal:
    """A real one, with the program in it."""

    def __init__(self, ws: Path, server: Any, term: str = "dumb") -> None:  # noqa: F811
        self.fd, there = pty.openpty()
        self.said = ""
        self.p = subprocess.Popen(
            [sys.executable, "-m", "kvlink.os_core.cli", "chat", "--workspace", str(ws), "--backend", server.url, "--no-tui"], stdin=there, stdout=there, stderr=there,
            env={**os.environ, "PYTHONPATH": str(Path(cli.__file__).parents[2]), "TERM": term}, start_new_session=True,
            preexec_fn=lambda: signal.signal(signal.SIGINT, signal.default_int_handler))
        os.close(there)

    def until(self, there: Callable[[], bool], seconds: float = 90) -> None:
        end = time.monotonic() + seconds
        while not there():
            assert time.monotonic() < end, self.said[-3000:]
            if select.select([self.fd], [], [], 0.05)[0]:
                try:
                    self.said += os.read(self.fd, 65536).decode("utf-8", "replace")
                except OSError:
                    return

    def keys(self, what: bytes) -> None:
        os.write(self.fd, what)

    def types(self, line: str) -> None:
        os.write(self.fd, f"{line}\n".encode())


@pytest.mark.parametrize("word", ["/quit", " /EXIT "])
def test_quit_at_a_question_is_a_no_and_the_end(ws: Path, texts: Texts, word: str) -> None:  # noqa: F811
    commands_ask(ws)
    texts.says = [call("run_command", command="touch one.txt"), "NOT-ASKED-FOR"]
    said = window(ws, texts, "Go", word, "One more question")
    assert not (ws / "one.txt").exists() and len(texts.asked) == 1 and said.count("y (yes)") == 1
    assert "How should it go on?" not in said and "kept for your next question" not in said and "Traceback" not in said


@pytest.mark.parametrize("at", ["a question", "a command"])
def test_ctrl_c_ends_the_answer_and_not_the_window(ws: Path, texts: Texts, at: str) -> None:  # noqa: F811
    if at == "a question":
        commands_ask(ws)
    waits = f"sleep 78.{os.getpid()}"
    texts.says = [REPAIR, call("run_command", command=f"touch begun; {waits}"), "THE-NEXT-ANSWER"]
    t = Terminal(ws, texts)
    try:
        t.until(lambda: "kvdeck>" in t.said)
        t.types("Repair add")
        t.until(lambda: "May this command run?" in t.said and "y (yes)" in t.said if at == "a question" else (ws / "begun").exists())
        time.sleep(0.3)
        t.p.send_signal(signal.SIGINT)
        t.until(lambda: "How should it go on?" in t.said)
        assert "What was really done: 1 file changed (calc.py)" in t.said and "What was done until then stays" in t.said and "Traceback" not in t.said
        assert (ws / "begun").exists() == (at == "a command") and subprocess.run(["pgrep", "-f", waits], capture_output=True).returncode == 1
        t.types("Go on differently")
        t.until(lambda: "THE-NEXT-ANSWER" in t.said)
        t.types("/quit")
        assert t.p.wait(30) == 0
    finally:
        t.p.kill()
        t.p.wait()
        os.close(t.fd)
    assert "Repair add" in json.dumps(texts.asked[-1]["messages"])


def test_what_was_typed_before_the_question_is_no_answer(ws: Path, texts: Texts) -> None:  # noqa: F811
    commands_ask(ws)
    texts.says = [REPAIR, call("run_command", command="ls; sleep 2"), call("run_command", command="touch two.txt"), "Done."]
    t = Terminal(ws, texts)
    try:
        t.until(lambda: "kvdeck>" in t.said)
        t.types("Go")
        t.until(lambda: t.said.count("y (yes)") == 1)
        t.types("y")
        time.sleep(0.5)  # the command runs, and the next question is not there yet
        t.types("y")
        t.until(lambda: t.said.count("y (yes)") == 2 or "Done." in t.said)
        time.sleep(0.5)
        assert "does not count" in t.said and "Done." not in t.said and not (ws / "two.txt").exists()
        t.types("n")
        t.until(lambda: "Done." in t.said)
        assert not (ws / "two.txt").exists()
    finally:
        t.p.kill()
        t.p.wait()
        os.close(t.fd)


def test_a_long_edit_shows_both_parts_and_all_of_it_by_a_key(ws: Path, texts: Texts) -> None:  # noqa: F811
    old = "".join(f"line {i}\n" for i in range(45))
    (ws / "long.py").write_text(old)
    (ws / ".kvstudio").mkdir()
    (ws / ".kvstudio" / "guardrails.json").write_text(json.dumps({"rules": [{"pattern": "long.py", "mode": "confirm_write"}]}))
    texts.says = [call("read_file", path="long.py"), call("edit_file", path="long.py", old_text=old, new_text="THE-NEW-TEXT\n"), "No."]
    said = window(ws, texts, "Go", "s", "n")
    first, _, then = said[said.index("May long.py be written?"):].partition("s (show all of it)> ")
    assert "THE-NEW-TEXT" in first and "... and 25 more lines" in first and "line 44" not in first and "line 44" in then and (ws / "long.py").read_text() == old


def test_a_file_loaded_after_it_was_forgotten_comes_back_with_c(ws: Path, texts: Texts) -> None:  # noqa: F811
    window(ws, texts, "/mount calc.py", "/forget calc.py", "/mount calc.py", "One")
    window(ws, texts, "Two", more=("-c",))
    assert all("return a - b" in json.dumps(q) for q in texts.asked) and len(texts.asked) == 2


def test_a_second_window_says_so(ws: Path, texts: Texts, capsys: pytest.CaptureFixture[str]) -> None:  # noqa: F811
    window(ws, texts, "/bus")
    assert "a second time" not in capsys.readouterr().err
    k = page(ws, texts)
    try:
        window(ws, texts, "/bus")
        assert "a second time" in capsys.readouterr().err
    finally:
        k.close()


def test_undo_takes_back_the_whole_answer_and_redo_brings_it_back(ws: Path, texts: Texts) -> None:  # noqa: F811
    (ws / "b.py").write_text("x = 1\n")
    texts.says = [REPAIR, call("read_file", path="b.py"), call("edit_file", path="b.py", old_text="x = 1", new_text="x = 2"), call("run_command", command="echo a > made.txt"), "First done.",
                  call("write_file", path="b.py", content="x = 3\n"), "Second done."]
    told = window(ws, texts, "One", "Two", "/undo")
    assert (ws / "b.py").read_text() == "x = 2\n" and "Taken back: b.py." in told
    told = window(ws, texts, "/undo", "/redo", more=("-c",))  # also after a restart
    assert (ws / "b.py").read_text() == "x = 2\n" and (ws / "calc.py").read_text() == CODE.replace("a - b", "a + b") and (ws / "made.txt").exists() and "Brought back: b.py, calc.py, made.txt." in told
    told = window(ws, texts, "/undo", "/redo now", "/undo", "/redo", "/redo", more=("-c",))
    assert "There is nothing to bring back." in told and "made.txt" in told
    window(ws, texts, "/undo", more=("-c",))
    assert (ws / "b.py").read_text() == "x = 1\n" and (ws / "calc.py").read_text() == CODE and not (ws / "made.txt").exists()


def test_undo_goes_past_an_answer_that_cannot_be_taken_back(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    from kvlink.os_core.studio_window import StudioWindow

    real = StudioWindow._do_undo

    def later(self: Any, arg: str) -> str:
        if arg == "late":
            (ws / "calc.py").write_text("mine\n")
        return real(self, "")

    monkeypatch.setattr(StudioWindow, "_do_undo", later)
    texts.says = [call("write_file", path="new.txt", content="n\n"), "Made.", REPAIR, "Repaired."]
    said = window(ws, texts, "One", "Two", "/undo late", "/undo")
    assert "calc.py changed since, so it stays as it is. /undo again goes to the step before." in said and "Taken back: new.txt." in said
    assert (ws / "calc.py").read_text() == "mine\n" and not (ws / "new.txt").exists()


def test_the_model_hears_what_was_taken_back(ws: Path, texts: Texts) -> None:  # noqa: F811
    texts.says = [REPAIR, "Repaired.", "A.", "B.", "C."]
    window(ws, texts, "Repair add", "/undo", "What stands there?", "/redo", "And now?")
    heard = ["The person has taken back what this answer changed in: calc.py." in json.dumps(q) for q in texts.asked]
    assert heard == [False, False, True, False]
    window(ws, texts, "/undo", "Still?", more=("-c",))
    assert "taken back what this answer changed in: calc.py" in json.dumps(texts.asked[-1])


def test_the_first_screen_says_which_conversation_and_which_model(ws: Path, texts: Texts) -> None:  # noqa: F811
    first = window(ws, texts, "What does add do?\x1b[2K")
    assert "goes on" not in first and "| m |" in first and "model unknown" not in first
    again = window(ws, texts, "/model", more=("-c",))
    assert "This conversation goes on: 1 question so far, the last: What does add do?" in again and "\x1b" not in again and re.search(r"> \d+  m  \(http", again)
    assert "/talks shows the earlier ones" in window(ws, texts)


def test_a_command_that_nobody_has_is_not_said_to_be_elsewhere(ws: Path, texts: Texts) -> None:  # noqa: F811
    (ws / "sub").mkdir()
    said = window(ws, texts, "/clear", "/watch", "/mount sub")
    assert "Unknown command: /clear." in said and "/watch is not in this window yet" in said and "sub is a folder." in said


def test_whether_commands_are_asked_about_can_be_set_here(ws: Path, texts: Texts) -> None:  # noqa: F811
    texts.says = [call("run_command", command="touch one.txt"), "Done.", call("run_command", command="touch two.txt"), "Done."]
    said = window(ws, texts, "/settings", "/settings commands ask", "Go", "n", "/settings commands auto", "Again", "/settings commands never")
    assert "commands: auto." in said and "commands: ask." in said and not (ws / "one.txt").exists() and (ws / "two.txt").exists() and "Say /settings commands ask or" in said


def test_reading_ahead_can_be_switched_off_here(ws: Path, texts: Texts) -> None:  # noqa: F811
    said = window(ws, texts, "/settings", "/settings read_ahead off", "/settings read_ahead sometimes", "/help")
    assert "read_ahead: on. After an answer" in said and "read_ahead: off." in said and "Say /settings read_ahead on or" in said and "/settings read_ahead on|off" in said
    assert RuntimeConfigStore(workspace_config_path(ws)).get("read_ahead") == "off"


def test_a_search_says_for_what_and_a_command_stands_whole(ws: Path, texts: Texts) -> None:  # noqa: F811
    long = f"echo {'a' * 200}"
    texts.says = [call("grep_code", pattern="def add", subdir="calc.py"), call("run_command", command=f"{long}\necho two"), call("read_file", path="calc.py", start_line=1, end_line=1),
                  call("run_command", command="python3 - <<'EOF'\nprint(1)\nEOF"), call("run_command", command="sleep 9", timeout=1), "Done."]
    said = window(ws, texts, "Go")
    assert "[tool] grep_code: def add in calc.py\n" in said and "[done] grep_code: grep 'def add': 1 match(es)" in said
    assert f"[tool] bash: {long} ... and 1 more line\n" in said and "[done] read calc.py (1 to 1 of 2 lines)" in said and "[stopped] bash: it took too long and was ended after 1 s" in said
    assert "exit=124" not in said


@pytest.mark.parametrize("sign", [signal.SIGHUP, signal.SIGTERM])
def test_a_closed_terminal_ends_the_answer_as_ctrl_c_does(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch, sign: int) -> None:  # noqa: F811
    monkeypatch.setenv("KVLINK_STATE_DIR", str(ws.parent / "state"))  # the same for the program and for this test (conftest)
    waits = f"sleep 79.{os.getpid()}"
    texts.says = [REPAIR, call("run_command", command=f"touch begun; {waits}"), "Going on."]
    t = Terminal(ws, texts)
    try:
        t.until(lambda: "kvdeck>" in t.said)
        t.types("Repair add")
        t.until((ws / "begun").exists)
        t.p.send_signal(sign)
        assert t.p.wait(30) == 0 and subprocess.run(["pgrep", "-f", waits], capture_output=True).returncode == 1
    finally:
        t.p.kill()
        t.p.wait()
        os.close(t.fd)
    said = window(ws, texts, "What did I ask?", more=("-c",))
    assert "the last: Repair add" in said and "Repair add" in json.dumps(texts.asked[-1]) and "stopped this answer" in json.dumps(texts.asked[-1])


def test_ctrl_c_at_a_question_is_no_no(ws: Path, texts: Texts) -> None:  # noqa: F811
    commands_ask(ws)
    texts.says = ["First I look. " + call("grep_code", pattern="add"), "Then I run it. " + call("run_command", command="touch one.txt")]
    t = Terminal(ws, texts)
    try:
        t.until(lambda: "kvdeck>" in t.said)
        t.types("Go")
        t.until(lambda: "y (yes)" in t.said)
        time.sleep(0.3)
        t.p.send_signal(signal.SIGINT)
        t.until(lambda: "How should it go on?" in t.said)
        assert "you stopped, so it was not run" in t.said and "you said no" not in t.said
        assert t.said.count("First I look.") == t.said.count("Then I run it.") == 1  # not a second time at the end
    finally:
        t.p.kill()
        t.p.wait()
        os.close(t.fd)


def test_a_pasted_text_without_a_last_line_end_is_one_question(ws: Path, texts: Texts) -> None:  # noqa: F811
    t = Terminal(ws, texts)
    try:
        t.until(lambda: "kvdeck>" in t.said)
        time.sleep(0.3)
        os.write(t.fd, b"What is wrong?\nline two\nthe last line")
        time.sleep(1.5)
        assert not texts.asked  # it waits for Enter
        os.write(t.fd, b"\n")
        t.until(lambda: "Noted." in t.said)
        t.types("/quit")
        assert t.p.wait(30) == 0
    finally:
        t.p.kill()
        t.p.wait()
        os.close(t.fd)
    assert len(texts.asked) == 1 and "What is wrong?\\nline two\\nthe last line" in json.dumps(texts.asked[0])


def test_what_the_agent_left_running_in_a_terminal_is_said(ws: Path, texts: Texts, capsys: pytest.CaptureFixture[str]) -> None:  # noqa: F811
    """There is no panel with its terminals here, and they end with the window."""
    waits = f"sleep 76.{os.getpid()}"
    texts.says = [call("terminal", type=f"echo from-the-terminal; {waits}", wait=1), "It runs.", "Still."]
    said = window(ws, texts, "Start it", "And now?")
    assert said.count("Still running in a terminal of the agent: ") == 1 and "from-the-terminal\n" in said and f"[tool] terminal: echo from-the-terminal; {waits}" in said
    assert said.index("Goodbye.") < said.index("Ended with this window: ") and waits in said[said.index("Ended with"):]
    texts.says = [call("terminal", type=waits, wait=1), "It runs."]
    assert ask(ws, texts, "Start it")[0] == 0 and "It ends now, with this question." in capsys.readouterr().err


def test_the_arrow_key_brings_the_last_question_back(ws: Path, texts: Texts) -> None:  # noqa: F811
    texts.says = ["ANSWER-ONE", "ANSWER-TWO"]
    t = Terminal(ws, texts, term="xterm")
    try:
        t.until(lambda: "kvdeck>" in t.said)
        t.types("What is first?")
        t.until(lambda: "ANSWER-ONE" in t.said and t.said.count("kvdeck>") > 1)
        time.sleep(0.5)
        t.keys(b"\x1b[A")
        time.sleep(0.5)
        t.keys(b"\x1b[D\x1b[D\x1b[D\x1b[Dvery \r")  # four to the left, and a word put in
        t.until(lambda: "ANSWER-TWO" in t.said)
    finally:
        t.p.kill()
        t.p.wait()
        os.close(t.fd)
    assert "What is fivery rst?" in json.dumps(texts.asked[1])


def test_a_server_that_is_away_is_said_to_be_away(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    from kvlink.os_core.studio_window import StudioWindow

    def away(self: Any, _: str) -> str:
        texts.server.shutdown()
        texts.server.server_close()
        return "Away."

    monkeypatch.setattr(StudioWindow, "_do_new", away)
    texts.says = [""]
    said = window(ws, texts, "Go", "/model", "/new", "/model")
    assert "has given no answer, not a word" in said and "only thought" not in said
    before, after = said.split("Away.")
    assert re.search(r"> \d+  m  \(http", before) and "does not answer now" not in before and "does not answer now" in after and "answers now" not in after.replace("(> answers now)", "")


def test_after_a_no_to_a_change_the_window_speaks_of_the_no_and_not_of_a_rule(ws: Path, texts: Texts) -> None:  # noqa: F811
    texts.says = [call("write_file", path=".vscode/settings.json", content="{}\n"), "Done."]
    said = window(ws, texts, "Go", "n")
    assert "write: you said no, so it was not changed" in said and "KVDeck keeps this file" not in said and not (ws / ".vscode/settings.json").exists()


def test_errors_are_said_to_the_person_in_one_line(ws: Path, texts: Texts) -> None:  # noqa: F811
    texts.says = [call("read_file", path=".env"), call("edit_file", path="calc.py", old_text="    return a -  b", new_text="x"), "Done."]
    said = window(ws, texts, "Go")
    assert "[error] read: KVDeck keeps this file from the agent" in said and "Layer 1" not in said
    assert "[error] edit: edit_file changed nothing" in said and "Did you mean this" not in said and "Did you mean this" in json.dumps(texts.asked[-1])


@pytest.mark.parametrize("command, said", [("python3 - <<'EOF'\nprint(1)\nEOF", "python3 - <<'EOF' ..."), ('python3 -c "\nprint(1)\n"', 'python3 -c " ...'), ("cd a\npytest -q", "pytest -q")])
def test_the_last_command_is_not_called_by_the_end_of_its_text(command: str, said: str) -> None:
    from kvlink.os_core.what_happened import WhatHappened

    done = WhatHappened()
    done.takes({"type": "tool_result", "tool": "bash", "result": {"command": command, "exit_code": 0}})
    assert f"`{said}` ended with exit code 0" in done.line()

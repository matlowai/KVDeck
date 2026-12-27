"""The window of `kvdeck chat` with Studio's agent behind it (`KVDECK_CHAT_AGENT=studio`). Real kernel and tools, a pretended model."""
from __future__ import annotations

import io
import json
import os
import pty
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


@pytest.fixture(autouse=True)
def studios(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    monkeypatch.setenv("KVDECK_CHAT_AGENT", "studio")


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


def test_without_the_switch_it_is_the_older_agent(ws: Path, texts: Texts, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    monkeypatch.delenv("KVDECK_CHAT_AGENT")
    window(ws, texts, "Go")
    assert "grep_code" not in json.dumps(texts.asked)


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
    assert said.count("is not in this window yet") == 3 and "/undo" in said and "hide_keys" in said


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


class Terminal:
    """A real one, with the program in it."""

    def __init__(self, ws: Path, server: Any) -> None:  # noqa: F811
        self.fd, there = pty.openpty()
        self.said = ""
        self.p = subprocess.Popen(
            [sys.executable, "-m", "kvlink.os_core.cli", "chat", "--workspace", str(ws), "--backend", server.url, "--no-tui"], stdin=there, stdout=there, stderr=there,
            env={**os.environ, "PYTHONPATH": str(Path(cli.__file__).parents[2]), "TERM": "dumb"}, start_new_session=True,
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

    def types(self, line: str) -> None:
        os.write(self.fd, f"{line}\n".encode())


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
        t.until(lambda: "steer (blank" in t.said)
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

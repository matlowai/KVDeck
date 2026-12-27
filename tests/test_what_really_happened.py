"""At the end of an answer of `kvdeck chat` KVDeck itself says what was really done. Pretended models here."""
from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest

from kvlink.os_core import cli
from kvlink.os_core.runtime import KVOSRuntime
from kvlink.os_core.tui import KVDeckTUI
from kvlink.os_core.what_happened import NOTHING, WhatHappened
from kvlink.written_calls import only_said

from test_limits_terminal import Model, call, notes, run  # noqa: F401
from test_terminal_conversation import texts, ws, Texts  # noqa: F401

def test_an_announcement_with_a_block_behind_it() -> None:
    assert only_said("Let me grep the source.\n\n<br>\n\n```bash\ngrep -rn help src\n```\n\n<br>") and not only_said("Use this:\n```bash\nls\n```")


# What was really done


def told(events: list[dict[str, Any]]) -> str:
    kinds = [e["type"] for e in events]
    assert kinds.count("what_happened") == 1 and kinds.index("what_happened") == kinds.index("loop_done") - 1
    return str(next(e["text"] for e in events if e["type"] == "what_happened"))


def test_files_and_commands(notes: Path) -> None:  # noqa: F811
    _, events = run(notes, [
        call("write", path="new.py", content="x = 1\n"), call("edit", path="note00.txt", old_text="CODE00X", new_text="CODE"),
        call("bash", command="echo a > made.txt; echo b > gone.txt"), call("bash", command="rm gone.txt note01.txt; exit 3"), "All tests pass.",
    ])
    assert told(events) == (
        "What was really done: 1 file changed (note00.txt), 2 files new (made.txt, new.py), 1 file deleted (note01.txt); "
        "2 commands run, 1 of them with an error; the last: `rm gone.txt note01.txt; exit 3` ended with exit code 3."
    )


def test_nothing_at_all(notes: Path) -> None:  # noqa: F811
    assert told(run(notes, ["Repaired. The full suite passes."])[1]) == NOTHING


def test_only_read_and_an_edit_that_failed(notes: Path) -> None:  # noqa: F811
    _, events = run(notes, [call("read", path="note00.txt"), call("edit", path="note00.txt", old_text="not there", new_text="y"), "Changed."])
    assert told(events) == "What was really done: no file changed; no command was run."


@pytest.mark.parametrize(("command", "end"), [
    ("pytest -q 2>&1 | tail -3", "`pytest -q 2>&1 | tail -3` ended with exit code 0 (that of its last part)."),
    ("grep 'a|b' x", "`grep 'a|b' x` ended with exit code 0."), ("a | b; c", "`a | b; c` ended with exit code 0."), ("a || b", "`a || b` ended with exit code 0."),
])
def test_whose_exit_code_it_is(command: str, end: str) -> None:
    did = WhatHappened()
    did.takes({"type": "tool_result", "tool": "bash", "result": {"command": command, "exit_code": 0}})
    assert did.line().endswith(f"1 command run: {end}")


def test_a_script_reads_it_on_standard_error(ws: Path, texts: Texts, capsys: pytest.CaptureFixture[str]) -> None:  # noqa: F811
    texts.says = ["Repaired. The full suite passes."]
    out = io.StringIO()
    assert cli.main(["--workspace", str(ws), "--backend", texts.url, "-p", "Repair it"], stdin=io.StringIO(), stdout=out) == 0
    assert out.getvalue() == "Repaired. The full suite passes.\n" and NOTHING in capsys.readouterr().err


@pytest.mark.parametrize("ansi", [False, True])
def test_in_the_window_a_plain_question_carries_three_words(notes: Path, ansi: bool) -> None:  # noqa: F811
    rt = KVOSRuntime(notes, Model(["It is long.", call("read", path="note00.txt"), "It is short."]), offline=True, enable_time_machine=False, no_session=True)
    out = io.StringIO()
    try:
        KVDeckTUI(rt, stdin=io.StringIO("Is it long?\nLook again.\n/quit\n"), stdout=out, ansi=ansi).run_repl()
    finally:
        rt.close()
    first, _, second = out.getvalue().partition("No file was read or changed, and no command was run.")
    assert "It is long." in first and "What was really done: no file changed; no command was run." in second and NOTHING not in first + second


def test_it_is_said_too_when_the_server_goes_away(notes: Path) -> None:  # noqa: F811
    class Gone(Model):
        def stream_completion(self, *a: Any, **kw: Any) -> Any:
            if self.asked:
                raise RuntimeError("the server is gone")
            yield from super().stream_completion(*a, **kw)

    rt, seen = KVOSRuntime(notes, Gone([call("bash", command="echo a > made.txt")]), offline=True, enable_time_machine=False, no_session=True), []
    try:
        with pytest.raises(RuntimeError):
            for ev in rt.run_agent_loop("Make it"):
                seen.append(ev)
    finally:
        rt.close()
    assert "1 file new (made.txt); 1 command run" in seen[-1]["text"]

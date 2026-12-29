"""What a person reads first in `kvdeck chat`: the line above the prompt, the help and the answer to `/mount`."""
from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any

import pytest

from kvlink.os_core.cli import main
from kvlink.os_core.session_filters import PicoTaskBoard
from kvlink.os_core.tui import KVDeckTUI, format_status_strip

from test_os_brick_fronts import A, B, serve, ws  # noqa: F401
from test_terminal_plain_words import HOUSE, start  # noqa: F401

MORE = re.compile(r"LCARS|\bsoul:|chk:|\borph\b|MCP Experts|\bctx\b|<think>|\bDAG\b|\.kvcore|Ritual|Sensor|yoinked|compiled", re.I)


def window(rt: Any, *lines: str) -> str:
    out = io.StringIO()
    KVDeckTUI(rt, stdin=io.StringIO("\n".join([*lines, "/quit"]) + "\n"), stdout=out, ansi=False).run_repl()
    return out.getvalue()


def test_no_house_words(start: Any) -> None:  # noqa: F811
    seen = window(start(), "/help", f"/mount {A}", f"/mount {B}", f"/yoink {A}", "/bus", f"/reload-brick {A}")
    for line in seen.splitlines():
        found = {m.group().lower() for word in (HOUSE, MORE) for m in word.finditer(line)}
        assert not found or "/reload-brick" in line and found == {"brick"}, (line, found)
    assert "no file loaded | 0% full" in seen and "2 files loaded | " in seen and "1 file loaded, 1 put away | " in seen
    assert f"Put {A} away. /reload-brick {A} brings it back" in seen and f"{A} is back" in seen
    assert re.search(rf"Loaded:\n  {B}  [\d,]+ tokens\nPut away:\n  {A}  [\d,]+ tokens\n", seen)
    for command in ("/mount", "/yoink", "/back", "/forget", "/new", "/talks", "/model", "/quit"):
        assert f"  {command}" in seen


def test_without_a_server_the_window_says_so_and_stays(ws: Path, tmp_path: Path, monkeypatch: Any, capsys: Any) -> None:  # noqa: F811
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("KVDECK_CHAT_AGENT", "old")  # /yoink is a command of the older window
    out, where = io.StringIO(), ["--workspace", str(ws), "--backend", "http://127.0.0.1:9", "--offline"]
    assert main([*where, "--no-tui"], stdin=io.StringIO(f"/mount {A}\n/yoink {A}\nHello?\n/quit\n"), stdout=out) == 0
    seen = out.getvalue()
    assert seen.count("Tried http://127.0.0.1:9 and no model server answered.") == 2 and f"{A} is not loaded" in seen and seen.rstrip().endswith("Goodbye.")
    out = io.StringIO()
    assert main([*where, "-p", f"@{A}", "Why?"], stdin=io.StringIO(), stdout=out) == 2
    assert "and no model server answered." in out.getvalue() + capsys.readouterr().err


def test_what_is_loaded_for_a_person_and_for_a_program(start: Any) -> None:  # noqa: F811
    rt = start()
    assert rt.handle_slash_command("/bus")["output"] == "No file is loaded. /mount FILE loads one."
    rt.handle_slash_command(f"/mount {A}")
    assert rt.handle_slash_command("/bus")["manifest"]["mounted_bricks"] == [A]


@pytest.mark.parametrize("tier", ["kv_native", "text_api"])
def test_the_answer_to_mount_says_what_is_true(start: Any, tier: str) -> None:  # noqa: F811
    rt = start(tier=tier)
    said = rt.handle_slash_command(f"/mount {A}")["output"]
    assert said.startswith(f"Loaded {A} (") and ("It is stored on the model server." in said) == bool(rt.engine.extracts) == (tier == "kv_native")
    assert ("cannot store files" in said) == (tier == "text_api")


def test_the_line_above_the_prompt() -> None:
    status = {"model": "/models/Some-Model-7B/", "mounted_bricks": 3, "ram_warm_bricks": 1, "context_fill_pct": 17.6}
    assert format_status_strip(status, ansi=False) == "KVDeck | Some-Model-7B | 3 files loaded, 1 put away | 18% full"
    assert format_status_strip({}, ansi=False) == "KVDeck | model unknown | no file loaded | 0% full"
    assert "| model unknown |" in format_status_strip({"model": "helios", "adapter": "helios"}, ansi=False)
    assert format_status_strip({**status, "context_fill_pct": 0.1}, ansi=False).endswith("| under 1% full")
    more = format_status_strip({**status, "last_check_verdict": "FAIL"}, alerts=["Little memory left"], ansi=False, task_status="tasks: 1 running")
    assert more.endswith("18% full | last check: fail | tasks: 1 running | Little memory left")
    assert PicoTaskBoard().render_status_line() == ""

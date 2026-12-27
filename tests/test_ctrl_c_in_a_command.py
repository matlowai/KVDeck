"""Ctrl+C while a command of `kvdeck chat` works ends that command. The chat goes on."""
from __future__ import annotations

import contextlib
import io
from types import SimpleNamespace
from typing import Any

import pytest

from kvlink.os_core.tui import KVDeckTUI


def test_it_stops_the_command_and_not_the_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime: Any = SimpleNamespace(repairs=SimpleNamespace(working=contextlib.nullcontext), where_text_goes=lambda: "", conversation=SimpleNamespace(at_start=lambda: ""))
    out = io.StringIO()
    tui = KVDeckTUI(runtime, stdin=io.StringIO(), stdout=out, ansi=False)
    lines, asked = iter(["/mount a.py", "And now?", None]), []

    def pressed(line: str) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr(tui, "_read_line", lambda *_: next(lines))
    monkeypatch.setattr(tui, "render_status_strip", lambda: "")
    monkeypatch.setattr(tui, "dispatch_slash_command", pressed)
    monkeypatch.setattr(tui, "run_turn", asked.append)
    assert tui.run_repl() == 0
    assert asked == ["And now?"] and "Stopped. What the command had done until then stays." in out.getvalue()

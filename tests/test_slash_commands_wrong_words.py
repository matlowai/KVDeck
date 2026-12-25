"""Every slash command of the terminal chat, called with nothing and with wrong words: one line, and the chat goes on. No network, no GPU."""
from __future__ import annotations

import inspect
import io
import re
from pathlib import Path

import pytest

from kvlink.os_core.runtime import KVOSRuntime
from kvlink.os_core.tui import KVDeckTUI
from kvlink.studio.adapters import OpenAIFallbackAdapter

COMMANDS = sorted({*re.findall(r'cmd == "([\w-]+)"', inspect.getsource(KVOSRuntime._slash_command) + inspect.getsource(KVDeckTUI.dispatch_slash_command)), "", "nosuchcommand"})
WRONG = ["", "nonsense.py", "tu_zzz", "two words", ".", "sub", "picture.png", "--budget x", "x --budget x", "-1", '"open', "../../etc/passwd", "fork nope", "load nope", "load .", "x" * 300]


def typed(ws: Path, *lines: str) -> str:
    out = io.StringIO()
    rt = KVOSRuntime(ws, OpenAIFallbackAdapter(base_url="http://127.0.0.1:9"), enable_time_machine=False)  # no server is there
    try:
        KVDeckTUI(rt, stdin=io.StringIO("".join(f"{line}\n" for line in (*lines, "/quit"))), stdout=out, ansi=False).run_repl()
    finally:
        rt.close()
    return out.getvalue()


@pytest.fixture()
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("KVLINK_STATE_DIR", str(tmp_path / "state"))
    (tmp_path / "ws" / "sub").mkdir(parents=True)
    (tmp_path / "ws" / "a.py").write_text("x = 1\n")
    (tmp_path / "ws" / "picture.png").write_bytes(b"\x89PNG\0\0")
    return tmp_path / "ws"


@pytest.mark.parametrize("command", COMMANDS)
def test_a_wrong_word_does_not_end_the_chat(ws: Path, command: str) -> None:
    assert "Goodbye." in typed(ws, *(f"/{command} {word}" for word in WRONG))


def test_the_line_says_what_is_wrong(ws: Path) -> None:
    out = typed(ws, "/mount a.py", "/yoink b.py", "/yoink", "/reload-brick b.py", "/reload-brick", "/mount picture.png", "/ast-mount x --budget much", "/")
    for line in ("b.py is not loaded. Loaded: a.py.", "Usage: /yoink <file>", "/mount b.py loads it", "Usage: /reload-brick <file>", "binary file: picture.png", "[--budget N]", "Core commands:"):
        assert line in out

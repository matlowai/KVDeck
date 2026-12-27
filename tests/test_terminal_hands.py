"""What hands do in the window of `kvdeck chat`: paste, arrow keys, stopping, and waiting while the model thinks. In a real terminal."""
from __future__ import annotations

import os
import re
import select
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterator

import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="needs a terminal of Unix")
pty = pytest.importorskip("pty")

WINDOW = """
import sys, time
from kvlink.os_core.runtime import KVOSRuntime
from kvlink.os_core.tui import KVDeckTUI
from test_limits_studio import Model

asked = []

class Says(Model):
    def stream_completion(self, *a, **kw):
        q = str(kw["messages"][-1]["content"]).rpartition("### USER REQUEST\\n")[2]
        asked.append(q)
        if q == "Think.":
            for word in ["wonder "] * 40 + ["and so it is"]:
                yield {"type": "think", "delta": word}
                time.sleep(0.02)
        for i in range(400 if q == "Count." else 1):
            yield {"type": "content", "delta": f"word{i} "}
            time.sleep(0.05)
        yield {"type": "content", "delta": f"<answer {len(asked)}>"}

rt = KVOSRuntime(sys.argv[1], Says(["x"]), offline=True, enable_time_machine=False, no_session=True)
KVDeckTUI(rt, ansi=False, force_stdlib=True).run_repl()
print("ASKED", asked)
"""


class Terminal:
    def __init__(self, folder: Path) -> None:
        import fcntl
        import signal
        import struct
        import termios

        here = Path(__file__).resolve().parent
        self.ours, theirs = pty.openpty()
        fcntl.ioctl(theirs, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 46, 0, 0))
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(here.parent), str(here), *sys.path]), "TERM": "xterm", "INPUTRC": "/dev/null"}
        for name in ("COLUMNS", "LINES"):
            env.pop(name, None)
        def begin() -> None:
            fcntl.ioctl(0, termios.TIOCSCTTY, 0)
            signal.signal(signal.SIGINT, signal.SIG_DFL)  # a runner in the background passes on that it is ignored

        self.p = subprocess.Popen([sys.executable, "-c", WINDOW, str(folder)], stdin=theirs, stdout=theirs, stderr=theirs, env=env, start_new_session=True, preexec_fn=begin)
        os.close(theirs)
        self.seen = ""

    def until(self, what: str) -> str:
        """Reads until `what` is there, and gives back what came before it."""
        end = time.monotonic() + 60  # only a program that hangs waits so long
        while what not in self.seen:
            assert select.select([self.ours], [], [], max(0.0, end - time.monotonic()))[0], self.seen
            try:
                self.seen += os.read(self.ours, 4096).decode(errors="replace")
            except OSError:
                break
        assert what in self.seen, self.seen
        before, _, self.seen = self.seen.partition(what)
        return before

    def types(self, keys: str) -> None:
        os.write(self.ours, keys.encode())

    def asked(self) -> str:
        self.until("kvdeck> ")
        self.types("/quit\r")
        self.until("ASKED ")
        return self.until("]\r\n")


@pytest.fixture()
def window(tmp_path: Path) -> Iterator[Terminal]:
    t = Terminal(tmp_path)
    t.until("kvdeck> ")
    yield t
    t.p.kill()
    t.p.wait()
    os.close(t.ours)


@pytest.mark.parametrize("marked", [True, False], ids=["the terminal marks it", "it does not"])
def test_pasted_lines_are_one_question(window: Terminal, marked: bool) -> None:
    import readline

    if marked and "libedit" in (readline.__doc__ or ""):
        pytest.skip("this Python's editing library does not ask the terminal for the marks")
    text = "Why?\nfor i in x:\n    print(i)"
    window.types(f"\x1b[200~{text}\x1b[201~" if marked else text)
    window.types("\r")
    window.until("<answer 1>")
    assert window.asked() == r"['Why?\nfor i in x:\n    print(i)'"


def test_arrow_keys_change_a_line_and_bring_back_a_question(window: Terminal) -> None:
    window.types("nay\x1b[D\x1b[Dw\r")  # two to the left
    window.until("<answer 1>")
    window.until("kvdeck> ")
    window.types("\x1b[A?\r")
    window.until("<answer 2>")
    assert window.asked() == "['nway', 'nway?'"


def test_a_path_in_front_is_a_question(window: Terminal) -> None:
    window.types("/usr/lib/x.py:3: error, why?\r")
    window.until("<answer 1>")
    assert window.asked() == "['/usr/lib/x.py:3: error, why?'"


def test_what_is_typed_after_a_stop_is_asked_once(window: Terminal) -> None:
    window.types("Count.\r")
    window.until("word2 ")
    window.types("\x03")
    window.until("Enter alone: not now)> ")
    window.types("shorter\r")
    window.until("<answer 2>")
    assert window.asked() == "['Count.', 'shorter'"


def test_thinking_is_a_line_that_is_written_over(window: Terminal) -> None:
    window.types("Think.\r")
    shown = window.until("<answer 1>")
    lines = [x.rstrip() for x in re.split(r"[\r\n]+", shown)]
    assert any(re.match(r"thinking, about \d+ tokens: .*wonder", x) for x in lines), shown
    assert any(x.startswith("(thought, about ") for x in lines) and "word0" in shown
    assert max(map(len, lines)) < 46 or not [x for x in lines if x.startswith("thinking") and len(x) >= 46], lines  # else each would leave a line behind

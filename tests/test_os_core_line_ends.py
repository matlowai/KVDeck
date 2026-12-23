"""The terminal program's three writers change the lines they were asked to change, and no byte of the others."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from kvlink.os_core.tools import WorkspaceKVTools, compute_line_hash

FILES = {  # before, and with "two" changed to "2"
    "windows": (b"one\r\ntwo\r\nthree\r\n", b"one\r\n2\r\nthree\r\n"),
    "mixed": (b"one\ntwo\r\nthree\n", b"one\n2\r\nthree\n"),
    "old mac": (b"one\rtwo\rthree\r", b"one\r2\rthree\r"),
    "no end": (b"one\r\ntwo\r\nthree", b"one\r\n2\r\nthree"),
    "mark": (b"\xef\xbb\xbfone\r\ntwo\r\nthree\r\n", b"\xef\xbb\xbfone\r\n2\r\nthree\r\n"),
    "not utf-8": (b"on\xe9\ntwo\nthr\xff\n", b"on\xe9\n2\nthr\xff\n"),
    "plain": (b"one\ntwo\nthree\n", b"one\n2\nthree\n"),
    "form feed": (b"one\n\x0ctwo\nthree\x0cfour\n", b"one\n\x0c2\nthree\x0cfour\n"),
    "line sign": ("one\ntwo\nth\u2028ree\n".encode(), "one\n2\nth\u2028ree\n".encode()),
}


@pytest.fixture()
def tools(tmp_path: Path) -> tuple[WorkspaceKVTools, dict[str, str]]:
    brick: dict[str, str] = {}
    keep = lambda rel, text: brick.update({rel: text}) or {}  # noqa: E731
    return WorkspaceKVTools(tmp_path, on_mount_file=keep, on_patch_file=keep), brick


def anchor(shown: str, line: int) -> str:
    return f"{line}:{compute_line_hash(shown.splitlines()[line - 1])}"


@pytest.mark.parametrize("name", FILES)
@pytest.mark.parametrize("how", ["write", "edit", "hashline"])
def test_only_the_asked_line(tools: tuple[WorkspaceKVTools, dict[str, str]], tmp_path: Path, how: str, name: str) -> None:
    t, brick = tools
    old, new = FILES[name]
    f = tmp_path / "a.txt"
    f.write_bytes(old)
    shown = f.read_text(encoding="utf-8", errors="replace")  # as models see it: one kind of line end
    if how == "write":
        res = t.write("a.txt", shown.replace("two", "2"))
        assert res["bytes"] == len(new)
    elif how == "edit":
        t.edit("a.txt", "two", "2")
    else:
        line = next(i for i, text in enumerate(shown.splitlines(), 1) if text == "two")
        t.edit("a.txt", hashline_edits=[{"anchor": anchor(shown, line), "new_text": "2"}])
    assert f.read_bytes() == new
    assert brick["a.txt"] == new.decode("utf-8", errors="replace")  # the brick has what the file has


@pytest.mark.parametrize("sent", ["one\r\ntwo", "one\ntwo", "one\rtwo"])
def test_the_text_of_an_edit_may_have_any_line_end(tools: tuple[WorkspaceKVTools, dict[str, str]], tmp_path: Path, sent: str) -> None:
    f = tmp_path / "a.txt"
    f.write_bytes(b"one\r\ntwo\r\nthree\r\n")
    tools[0].edit("a.txt", sent, sent + "\r\nmore")
    assert f.read_bytes() == b"one\r\ntwo\r\nmore\r\nthree\r\n"


@pytest.mark.parametrize("old, line, edit, new", [
    (b"a\r\nb\r\nc\r\n", 2, {"new_text": "x\ny\nz"}, b"a\r\nx\r\ny\r\nz\r\nc\r\n"),
    (b"a\r\nb\r\nc\r\n", 2, {"delete": True}, b"a\r\nc\r\n"),
    (b"a\r\nb", 2, {"delete": True}, b"a"),
    (b"a\r\nb\r\n", 2, {"delete": True}, b"a\r\n"),
    (b"a\r\nb", 2, {"new_text": "x\ny"}, b"a\r\nx\r\ny"),
    (b"a\nb\x0cc\nd\n", 2, {"new_text": "x"}, b"a\nx\x0cc\nd\n"),
    (b"a\n", 1, {"delete": True}, b""),
    (b"a\nb\n", 1, {"new_text": ""}, b"\nb\n"),
])
def test_hashline_with_more_and_fewer_lines(tools: tuple[WorkspaceKVTools, dict[str, str]], tmp_path: Path, old: bytes, line: int, edit: dict, new: bytes) -> None:
    f = tmp_path / "a.txt"
    f.write_bytes(old)
    tools[0].edit("a.txt", hashline_edits=[{"anchor": anchor(f.read_text(), line), **edit}])
    assert f.read_bytes() == new


def test_a_new_file_and_a_refusal(tools: tuple[WorkspaceKVTools, dict[str, str]], tmp_path: Path) -> None:
    t, _ = tools
    t.write("sub/new.txt", "a\nb\n")
    assert (tmp_path / "sub/new.txt").read_text() == "a\nb\n"
    f = tmp_path / "a.txt"
    f.write_bytes(b"a\r\nb\r\n")
    t._on_before_edit = lambda *a: {"allowed": False, "reason": "no"}
    t._on_before_write = lambda *a: {"allowed": False, "reason": "no"}
    assert not t.edit("a.txt", "a", "x")["ok"] and not t.write("a.txt", "x")["ok"] and f.read_bytes() == b"a\r\nb\r\n"


def test_the_terminal_program_starts_without_studio() -> None:
    code = "import sys, kvlink.os_core.tools; print([m for m in sys.modules if m.startswith('kvlink.studio')])"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
    assert out.stdout.strip() == "[]", out.stderr

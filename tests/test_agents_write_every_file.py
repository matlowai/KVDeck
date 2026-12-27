"""Agents write empty files and change several lines at once in files with the line ends of Windows. A real Studio and connector, no model."""
from __future__ import annotations

import pytest

from test_pilot_rights import choose
from test_pilots import world  # noqa: F401


@pytest.mark.parametrize("right", ["session", "me"])
def test_empty_files_and_the_line_ends_of_windows(world, right) -> None:  # noqa: F811
    srv = world.studio()
    f = world.project / "win.txt"
    f.write_bytes(b"one\r\ntwo\r\nthree\r\n")
    c = world.client()
    c.tool("list")
    choose(srv, right)
    assert c.tool("write", path="pkg/__init__.py", text="")[0] and (world.project / "pkg" / "__init__.py").read_bytes() == b""
    assert c.tool("edit", path="win.txt", old="one\ntwo", new="1\n1b\n2")[0] and f.read_bytes() == b"1\r\n1b\r\n2\r\nthree\r\n"
    assert c.tool("edit", path="win.txt", old="three", new="3\n4")[0] and f.read_bytes() == b"1\r\n1b\r\n2\r\n3\r\n4\r\n"
    ok, why, _ = c.tool("edit", path="win.txt", old="3\n5", new="x")
    assert not ok and "nowhere" in why
    if right == "me":  # the person may write in a file that a tag hides from models, and so may who acts as them
        (h := world.project / "h.md").write_bytes(b"---\r\ntags: [private]\r\n---\r\n3\r\n4\r\n")
        ok, why, _ = c.tool("edit", path="h.md", old="3\n4", new="5\n6")
        assert ok and h.read_bytes() == b"---\r\ntags: [private]\r\n---\r\n5\r\n6\r\n", why


def test_an_edit_that_changes_nothing_asks_nobody(world) -> None:  # noqa: F811
    srv = world.studio()
    ok, why, _ = world.client().tool("edit", path="a.md", old="# Ash", new="# Ash")
    assert not ok and "nothing would change" in why and not srv.kernel.pending_approvals

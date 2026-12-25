"""A connected agent (`kvdeck mcp`) in a terminal: the three choices beside its name, and the person's own terminal. Real Studio, connector and shells. CPU only."""
from __future__ import annotations

import pytest

from kvlink.studio import terminals
from test_pilot_rights import choose, press, quick, shown, waiting  # noqa: F401
from test_pilots import hide, until, world  # noqa: F401
from test_terminals import plain_shell  # noqa: F401

pytestmark = pytest.mark.skipif(not terminals.possible(), reason="no pty on this system")


def test_each_line_asks_with_what_it_does_and_where(world, quick) -> None:  # noqa: F811
    srv = world.studio()
    c = world.client()
    first = c.tool("terminal", type="cd docs", wait=False)[2]
    q = waiting(srv)[0]["asks"]
    assert "use a terminal" in q["title"] and q["body"] == "cd docs" and not srv.kernel.terminals.all()  # nothing is opened before the yes
    press(srv, waiting(srv)[0], True)
    assert c.tool("result", id=first["id"])[0]
    second = c.tool("terminal", type="touch here.txt", wait=False)[2]
    q = waiting(srv)[0]
    assert "Terminal 1" in q["asks"]["title"] and q["asks"]["body"] == "cd docs && touch here.txt"
    press(srv, q, True)
    assert c.tool("result", id=second["id"])[0] and (world.project / "docs/here.txt").exists()
    assert c.tool("terminal")[0] and c.tool("terminal", close=True)[0] and not waiting(srv)  # to read and to end its own does not ask
    assert not c.tool("terminal", type="touch no", wait=False)[2].get("x") and waiting(srv)
    press(srv, waiting(srv)[0], False)
    assert not (world.project / "no").exists()


def test_a_yes_holds_only_for_the_folder_that_stood_in_the_question(world, quick) -> None:  # noqa: F811
    srv = world.studio()
    c = world.client()
    choose(srv, "session")
    assert c.tool("terminal", type="echo a")[0]
    choose(srv, "asks")
    asked = c.tool("terminal", type="touch moved.txt", wait=False)[2]
    t = srv.kernel.terminals.all()[0]
    srv.kernel.terminals.typed(t.id, "cd docs\r")
    from kvlink.studio.agent_shell import folder_of
    until(lambda: folder_of(t).endswith("/docs"))
    press(srv, waiting(srv)[0], True)
    ok, text, _ = c.tool("result", id=asked["id"])
    assert not ok and "it stands in another folder, after the question" in text and "so nothing was done" in str(shown(srv)) and not (world.project / "docs/moved.txt").exists()


def test_the_yes_for_the_session_covers_what_it_covers_for_commands(world, quick) -> None:  # noqa: F811
    srv = world.studio()
    c = world.client()
    choose(srv, "session")
    assert c.tool("terminal", type="echo b > b.txt")[0] and not waiting(srv)
    c.tool("terminal", type="cd /usr")
    asked = c.tool("terminal", type="rm kvdeck-no-such-file", wait=False)[2]
    assert "outside of the project" in waiting(srv)[0]["asks"]["note"]
    press(srv, waiting(srv)[0], False)
    assert not c.tool("result", id=asked["id"])[0]


def test_the_terminal_of_the_person_and_of_another_agent(world, quick) -> None:  # noqa: F811
    srv = world.studio()
    c, other = world.client(), world.client(name="codex")
    srv.kernel.terminals.open()
    choose(srv, "session")
    asked = c.tool("terminal", terminal="Terminal 1", wait=False)[2]  # reading too: logins and more can stand there
    q = waiting(srv)[0]
    assert "yours, with your logins" in q["asks"]["note"]
    press(srv, q, True)
    assert c.tool("result", id=asked["id"])[0]
    assert c.tool("terminal", terminal="Terminal 1", type="echo mine")[0] and not waiting(srv)  # once for each terminal
    other.tool("terminal", terminal="Terminal 1", wait=False)
    assert waiting(srv)  # the yes was for the first agent
    press(srv, waiting(srv)[0], False)
    assert c.tool("terminal", type="echo own")[2]["terminal"] == "Terminal 2"
    c.close()
    until(lambda: [t.name for t in srv.kernel.terminals.all()] == ["Terminal 1"])  # its idle shell goes with it


def test_hidden_lines_and_an_agent_that_acts_as_the_person(world, quick) -> None:  # noqa: F811
    srv = world.studio()
    (world.project / "plan.txt").write_text("the treasure lies below the third oak\n")
    hide(srv.kernel, "plan.txt")
    (world.project / "show.sh").write_text("cat pl*n.txt\necho end\n")
    c = world.client()
    choose(srv, "session")
    text = c.tool("terminal", type="sh show.sh")[1]  # a line that names the file asks, as a command does
    assert "third oak" not in text and "hidden from models" in text and "end" in text
    choose(srv, "me")
    srv.kernel.terminals.open()
    ok, text, _ = c.tool("terminal", type="cat plan.txt", terminal="Terminal 2")
    assert ok and "third oak" in text and not waiting(srv)


def test_a_right_taken_back_ends_the_line(world, quick) -> None:  # noqa: F811
    srv = world.studio()
    c = world.client()
    choose(srv, "session")
    rid = c.start("tools/call", {"name": "terminal", "arguments": {"type": "sleep 1000", "seconds": 60}})
    until(lambda: any(t.runs() for t in srv.kernel.terminals.all()))
    choose(srv, "asks")
    c.get(rid)
    until(lambda: not any(t.runs() for t in srv.kernel.terminals.all()))


def test_a_yes_for_the_persons_terminal_ends_with_the_right(world, quick) -> None:  # noqa: F811
    srv = world.studio()
    c = world.client()
    t = srv.kernel.terminals.open()
    choose(srv, "me")
    assert c.tool("terminal", terminal=t.name)[0] and not waiting(srv)
    choose(srv, "asks")  # nobody has ever said yes to this terminal
    asked = c.tool("terminal", terminal=t.name, wait=False)[2]
    press(srv, waiting(srv)[0], True)
    assert c.tool("result", id=asked["id"])[0] and c.tool("terminal", terminal=t.name)[0] and not waiting(srv)
    choose(srv, "session")
    choose(srv, "asks")  # taken back
    c.tool("terminal", terminal=t.name, wait=False)
    assert waiting(srv)


def test_a_late_yes_for_a_key_is_not_for_the_program_that_came_after(world, quick) -> None:  # noqa: F811
    srv = world.studio()
    c = world.client()
    choose(srv, "session")
    c.tool("terminal", type="cat > one.txt", seconds=1)
    t = srv.kernel.terminals.all()[0]
    until(lambda: t.runs() == "cat")
    choose(srv, "asks")
    asked = c.tool("terminal", terminal=t.name, key="y", wait=False)[2]
    first = t.in_front()
    srv.kernel.terminals.typed(t.id, "\x03")
    until(lambda: not t.runs())
    srv.kernel.terminals.typed(t.id, "cat > two.txt\r")
    until(lambda: t.runs() == "cat" and t.in_front() != first)
    press(srv, waiting(srv)[0], True)
    ok, text, _ = c.tool("result", id=asked["id"])
    assert not ok and "another program runs in the terminal now" in text


def test_a_yes_for_a_line_holds_when_the_program_before_it_has_ended(world, quick) -> None:  # noqa: F811
    srv = world.studio()
    c = world.client()
    choose(srv, "session")
    c.tool("terminal", type="cat", seconds=1)
    t = srv.kernel.terminals.all()[0]
    until(lambda: t.runs() == "cat")
    choose(srv, "asks")
    asked = c.tool("terminal", terminal=t.name, type="echo $((40+2))", wait=False)[2]
    srv.kernel.terminals.typed(t.id, "\x04")
    until(lambda: not t.runs())
    press(srv, waiting(srv)[0], True)
    ok, text, _ = c.tool("result", id=asked["id"])
    assert ok and "\n42\n" in text

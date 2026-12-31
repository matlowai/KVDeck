"""What a command of an agent has started and that goes on after it: told at the end of the run and after Stop, ended with one press, and nothing else is ever hit. CPU only."""
from __future__ import annotations

import contextlib
import io
import os
import re
import signal
import subprocess
import threading
import time
from pathlib import Path

import pytest

from kvlink.os_core import cli
from kvlink.os_core.runtime import KVOSRuntime
from kvlink.os_core.tui import KVDeckTUI
from kvlink.studio import terminals
from kvlink.studio.coding_tools import CodingToolbox
from test_agent_in_the_terminal import alive
from test_pi_killer_unification import _MockKVNativeAdapter
from test_pilot_rights import choose, shown
from test_pilots import http_call, until as soon, world  # noqa: F401
from test_terminals import until
from test_undo_of_a_run import call, kernel, run  # noqa: F401

pytestmark = pytest.mark.skipif(not os.path.isdir("/proc/self"), reason="only Linux says what a command has left")


@pytest.fixture(autouse=True)
def nothing_stays(tmp_path):
    """Whatever a test has started writes its number into *.pid."""
    yield
    for f in tmp_path.rglob("*.pid"):
        for pid in map(int, f.read_text().split()):
            with contextlib.suppress(OSError):  # it may end by itself at any moment
                if alive(pid) and Path(f"/proc/{pid}/cwd").resolve(strict=True).is_relative_to(tmp_path.resolve()):
                    os.kill(pid, signal.SIGKILL)


def server(n: int, more: str = "") -> str:
    """As a model writes it. It has a child, so that ending it has to end both."""
    return f"nohup sh -c 'sleep {n} & echo $! > child.pid; wait' > /dev/null 2>&1 & echo $! > it.pid; {more}"


def pids(folder) -> list[int]:
    return [int((folder / f"{n}.pid").read_text()) for n in ("it", "child")]


def lines(k) -> list[dict]:
    return [b for b in k.notice_buttons() if b["call"] == "/api/studio/terminals/close"]


def looked(k) -> None:
    until(lambda: not k.terminals._just_over, "nobody has looked")


def test_a_server_of_a_command_is_told_after_the_run_and_ended_with_the_button(kernel):  # noqa: F811
    run(kernel, call("run_command", command=server(2001)))
    until(lambda: lines(kernel), "no line")
    line, = lines(kernel)
    assert re.fullmatch(r"A command of \d\d:\d\d still runs \u201csh -c sleep 2001 .*\u201d, started by KVDeck\.", line["text"]) and line["button"] == "End it" and line["quiet"]
    both = pids(kernel.workspace_root)
    assert all(map(alive, both))
    kernel.terminals.close(line["body"]["id"])
    assert not any(map(alive, both)) and not lines(kernel)


def test_after_stop_the_line_is_there_at_once(kernel):  # noqa: F811
    """The run of Dec 25: the first command starts a program, the second one waits, Stop ends only the second."""
    box = CodingToolbox(kernel, mode="kv_os", auto_approve_commands=True)
    box.run = kernel.agent_runs.begin("t")
    assert box.execute("run_command", {"command": server(2002)})["ok"]
    looked(kernel)
    assert not lines(kernel)  # it works on, and may need its server
    waits = threading.Thread(target=box.execute, args=("run_command", {"command": "touch waits; sleep 2003"}))
    waits.start()
    until((kernel.workspace_root / "waits").exists, "the second does not run")
    box.stop()
    waits.join(60)
    assert not waits.is_alive() and "sleep 2002" in lines(kernel)[0]["text"]  # although the model server has not let go of the run yet
    looked(kernel)
    assert len(lines(kernel)) == 1 and all(map(alive, pids(kernel.workspace_root)))
    kernel.agent_runs.end(box.run)
    kernel.terminals.close(lines(kernel)[0]["body"]["id"])
    assert not any(map(alive, pids(kernel.workspace_root)))


def test_no_line_for_what_ends_by_itself_and_none_for_nothing(kernel, monkeypatch):  # noqa: F811
    said = []
    real = kernel.emit
    monkeypatch.setattr(kernel, "emit", lambda kind, what=None, *a, **k: (said.append(what), real(kind, what, *a, **k))[1])
    run(kernel, call("run_command", command="(sleep 0.2; echo x > late) & echo hello"), call("run_command", command="nohup sleep 0.1 > /dev/null 2>&1 &"), call("run_command", command="true"))
    looked(kernel)
    assert (kernel.workspace_root / "late").exists() and not lines(kernel) and not kernel.terminals._left
    assert not [w for w in said if w and w.get("reason") == "left_running"]


def test_what_has_left_its_session_is_not_named_and_not_ended(kernel):  # noqa: F811
    run(kernel, call("run_command", command=server(2004, "setsid sleep 2005 > /dev/null 2>&1 & echo $! > away.pid")))
    until(lambda: lines(kernel), "no line")
    away = int((kernel.workspace_root / "away.pid").read_text())
    assert "2005" not in lines(kernel)[0]["text"]
    kernel.terminals.close(lines(kernel)[0]["body"]["id"])
    assert alive(away) and not any(map(alive, pids(kernel.workspace_root)))


def test_a_group_of_its_own_is_found_too(kernel):  # noqa: F811
    run(kernel, call("run_command", command="timeout 2006 sleep 2006 > /dev/null 2>&1 & echo $! > it.pid"))
    until(lambda: lines(kernel), "no line")
    kernel.terminals.close(lines(kernel)[0]["body"]["id"])
    assert not alive(int((kernel.workspace_root / "it.pid").read_text()))


@pytest.fixture
def stranger(tmp_path):
    """A program of somebody else, with a child, whose session has the number that a command of ours once had."""
    p = subprocess.Popen(["sh", "-c", "sleep 2007 & echo $! > child.pid; echo $$ > it.pid; wait"], cwd=tmp_path, start_new_session=True)
    until(lambda: (tmp_path / "it.pid").exists() and (tmp_path / "it.pid").read_text(), "it does not run")
    yield p, int((tmp_path / "child.pid").read_text())
    os.killpg(p.pid, signal.SIGKILL)
    p.wait()


def ours(pid: int, over: int) -> terminals.CommandOver:
    """A command whose shell had this number and ended at `over`. The handle of that shell stands for nothing any more."""
    one = terminals.CommandOver(pid)
    gone = subprocess.Popen(["true"], start_new_session=True)
    one._handle = os.pidfd_open(gone.pid) if hasattr(os, "pidfd_open") else -1
    gone.wait()
    one.over = over
    return one


def test_a_number_that_was_given_out_again_is_never_hit(kernel, stranger):  # noqa: F811
    p, child = stranger
    began = terminals.programs()[p.pid].start
    assert ours(p.pid, terminals.moment()).behind()  # only the time tells them apart
    old = ours(p.pid, began - 1)
    kernel.terminals._left[old.id] = old
    kernel.terminals.close(old.id)
    assert old.behind() == {} and not lines(kernel) and p.poll() is None and alive(child)
    old._known = {child: terminals.programs()[child]._replace(start=began - 5)}  # it was given out again between the look and the signal
    old._tell(child, signal.SIGKILL)
    time.sleep(0.1)
    assert alive(child)


def test_a_script_that_starts_a_server_late_and_ends(kernel):  # noqa: F811
    run(kernel, call("run_command", command="nohup sh -c 'sleep 1.5; sleep 2008 & echo $! > it.pid' > /dev/null 2>&1 &"))
    until(lambda: lines(kernel), "no line")
    if not next(iter(kernel.terminals._left.values()))._is_the_same():
        pytest.skip("this Linux cannot say it (before 6.9)")
    it = kernel.workspace_root / "it.pid"
    until(lambda: it.exists() and it.read_text(), "it does not start")  # nobody has looked meanwhile
    time.sleep(0.3)
    line, = lines(kernel)
    assert "sleep 2008" in line["text"]
    kernel.terminals.close(line["body"]["id"])
    assert not alive(int(it.read_text()))


def test_where_nobody_can_know_nothing_is_said(kernel, monkeypatch):  # noqa: F811
    monkeypatch.setattr(terminals, "programs", dict)
    run(kernel, call("run_command", command=server(2009)))
    looked(kernel)
    assert not lines(kernel) and all(map(alive, pids(kernel.workspace_root)))


def test_a_command_of_a_connected_agent_and_the_button_of_the_page(world):  # noqa: F811
    srv = world.studio()
    c = world.client()
    choose(srv, "me")
    assert c.tool("run_command", command=server(2010))[0]

    def its():
        return [b for b in shown(srv)["notice_buttons"] if b["call"] == "/api/studio/terminals/close" and "sleep 2010" in b["text"]]

    soon(its)
    assert its()[0]["text"].endswith("started by Claude Code.") and all(map(alive, pids(world.project)))
    code, said = http_call(srv, "PUT", its()[0]["call"], its()[0]["body"], X_Studio_Human_Token=srv.kernel.guardrails.human_token, Origin=f"http://127.0.0.1:{srv.server_address[1]}")
    assert code == 200, said
    assert not any(map(alive, pids(world.project))) and not its()


# ---------------------------------------------------------------- kvdeck chat


def chat(folder, *commands):
    folder.mkdir(exist_ok=True)
    replies = [*(call("bash", command=c) for c in commands), "Done."]
    return KVOSRuntime(folder, _MockKVNativeAdapter(canned_events=[[{"type": "content", "delta": r}, {"type": "done", "finish_reason": "stop"}] for r in replies]))


def test_the_chat_says_it_in_one_line_with_the_command_that_ends_it(tmp_path):
    ws, out = tmp_path / "ws", io.StringIO()
    rt = chat(ws, server(2011))
    assert cli.run_one_shot(rt, "Start it", stdout=out, stderr=out) == 0
    said = [ln for ln in out.getvalue().splitlines() if "still running" in ln]
    assert len(said) == 1 and "sleep 2011" in said[0] and all(map(alive, pids(ws)))
    subprocess.run(["bash", "-c", said[0].partition("To end it: ")[2]], check=True)
    until(lambda: not any(map(alive, pids(ws))), "it goes on")
    rt.close()


def test_the_chat_says_nothing_if_nothing_is_left_and_nothing_twice(tmp_path):
    rt = chat(tmp_path / "ws", "true", "(sleep 0.2) > /dev/null 2>&1 &")
    assert not [e for e in rt.run_agent_loop("Do it") if e["type"] == "left_running"]
    assert rt.tools.left_running() == "" and rt.tools._over == []
    rt.close()


def test_ctrl_c_in_the_chat(tmp_path):
    """The first command has left a server. The second one is stopped, and has left something with a group of its own."""
    ws, out = tmp_path / "ws", io.StringIO()
    rt = chat(ws, server(2012), "timeout 2013 sleep 2013 > /dev/null 2>&1 & echo $! > other.pid; touch waits; sleep 2014")
    tui = KVDeckTUI(rt, stdin=io.StringIO(""), stdout=out, force_stdlib=True)

    def pressed(events):
        for ev in events:
            yield ev
            if ev["type"] == "tool_call" and "waits" in ev["arguments"]["command"]:
                threading.Thread(target=lambda: (until((ws / "waits").exists), os.kill(os.getpid(), signal.SIGINT))).start()

    before = signal.signal(signal.SIGINT, signal.default_int_handler)  # a test run in the background is started without one
    try:
        res = tui.render_stream_events(pressed(rt.run_agent_loop("Start it")), on_interrupt=lambda: None)
    finally:
        signal.signal(signal.SIGINT, before)
    said = [ln for ln in out.getvalue().splitlines() if "still running" in ln]
    assert res["interrupted"] and len(said) == 1 and "sleep 2012" in said[0] and "timeout 2013" in said[0] and "2014" not in said[0]
    subprocess.run(["bash", "-c", re.sub(r"\x1b\[\d*m", "", said[0]).partition("To end it: ")[2]], check=True)
    until(lambda: not any(map(alive, [*pids(ws), int((ws / "other.pid").read_text())])), "it goes on")
    rt.close()

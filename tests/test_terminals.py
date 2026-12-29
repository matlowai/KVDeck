"""The terminals of the code view with real shells: what comes out, who may type, what ends when, and what goes on after a reload. CPU only."""
from __future__ import annotations

import base64
import contextlib
import http.client
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from kvlink.studio import terminals
from test_cut_from_editor import web  # noqa: F401
from test_file_tree import node
from test_undo_of_a_run import kernel  # noqa: F401

pytestmark = pytest.mark.skipif(not terminals.possible(), reason="no pty on this system")


@pytest.fixture(autouse=True)
def plain_shell(monkeypatch):
    monkeypatch.setenv("SHELL", "/bin/bash")
    monkeypatch.setenv("KVDECK_SHELL_OF", "1")
    monkeypatch.setenv("PS1", "> ")


def out(t) -> str:
    data, at = b"", 0
    while True:
        place, more = t.since(at)
        if not more:
            return data.decode(errors="replace")
        data, at = data + more, place + len(more)


def until(yes, what="", s=120.0):  # only so that a test that hangs ends; no test is about time
    end = time.monotonic() + s
    while not yes():
        assert time.monotonic() < end, what() if callable(what) else what
        time.sleep(0.02)


def says(t, text):
    until(lambda: text in out(t), lambda: f"{text!r} is not in {out(t)[-600:]!r}")


def test_a_shell_in_the_project_with_the_persons_surroundings(kernel):  # noqa: F811
    t = kernel.terminals.open(cols=100, rows=30)
    t.write(b'echo "[$PWD|$TERM|${KVDECK_SHELL_OF:-none}|$(stty size)]"\n')
    says(t, f"[{kernel.workspace_root}|xterm-256color|none|30 100]")
    t.size(60, 20)
    t.write(b'echo "[$(stty size)]"\n')
    says(t, "[20 60]")
    t.write(b"sleep 1000\n")
    until(lambda: t.runs() == "sleep 1000", t.runs)
    t.write(b"\x03")
    until(lambda: t.runs() == "", t.runs)


def test_two_shells_have_nothing_of_each_other_and_closing_ends_what_runs(kernel):  # noqa: F811
    a, b = kernel.terminals.open(), kernel.terminals.open()
    a.write(b"sleep 1000 & echo child=$!\n")
    # the typed line is in what comes out, too, and "[1] 4711" of the shell may stand between the two
    number = re.compile(r"child=(\d+)\r?\n")
    until(lambda: number.search(out(a)), lambda: f"no number in {out(a)[-600:]!r}")
    child = int(number.search(out(a))[1])
    if os.path.isdir("/proc/self"):
        assert not [f for f in os.listdir(f"/proc/{b.proc.pid}/fd") if "ptmx" in os.readlink(f"/proc/{b.proc.pid}/fd/{f}")]
    kernel.terminals.close(a.id)
    until(lambda: not alive(child) and a.ended is not None, "it runs on")
    assert [t.id for t in kernel.terminals.all()] == [b.id]
    with pytest.raises(terminals.NoTerminal):
        kernel.terminals.get(a.id)
    b.write(b"exit\n")
    until(lambda: not kernel.terminals.all(), "the tab stays after exit")


def alive(pid):
    try:
        os.kill(pid, 0)
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rpartition(")")[2].split()[0] != "Z"
    except (OSError, ProcessLookupError):
        return False


def test_a_large_paste_into_a_program_that_does_not_read_can_be_ended(kernel):  # noqa: F811
    import threading

    t, said = kernel.terminals.open(), []
    t.write(b"stty raw; sleep 1000\n")
    until(lambda: t.runs().startswith("sleep"), t.runs)

    def paste():
        try:
            t.write(b"x" * 2_000_000)
        except terminals.NoTerminal as e:
            said.append(str(e))

    th = threading.Thread(target=paste)
    th.start()
    time.sleep(0.3)
    assert th.is_alive()
    kernel.terminals.close(t.id)
    th.join(120)
    assert said == ["This terminal has ended"]


def test_only_the_last_output_is_kept(kernel):  # noqa: F811
    t = kernel.terminals.open()
    t.keep = 10_000
    t.write(b"seq 1 200000; echo THE-END\n")
    until(lambda: "199999" in out(t) and "THE-END" in out(t)[-200:], "not all came")
    assert t.start > 0 and len(t.out) <= 12_500 + terminals.PIECE and t.since(0)[0] == t.start


@pytest.mark.skipif(sys.platform != "linux", reason="looks into /proc")
def test_nothing_goes_on_when_kvdeck_is_killed(tmp_path):
    """Also if it was started with nohup, which hands on that a hang-up is not heard."""
    program = """
import signal, sys, time, types
signal.signal(signal.SIGHUP, signal.SIG_IGN)
from kvlink.studio.terminals import Terminals
k = types.SimpleNamespace(workspace_root=sys.argv[1], config_store={"terminal_keep_mb": 1}, guardrails=types.SimpleNamespace(record_audit=lambda *a: None))
t = Terminals(k).open()
t.write(b"sleep 1001 & sleep 1002\\n")
while "sleep 1002" not in t.runs(): time.sleep(.02)
print(t.proc.pid, flush=True); time.sleep(1000)
"""
    p = subprocess.Popen([sys.executable, "-W", "error", "-c", program, str(tmp_path)], stdout=subprocess.PIPE, text=True, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    shell = int(p.stdout.readline())
    p.send_signal(signal.SIGKILL)
    p.wait()
    until(lambda: not alive(shell) and not subprocess.run(["pgrep", "-s", str(shell)], capture_output=True, text=True).stdout.strip(), "something goes on")


def ask(web, what, body=None, **head):  # noqa: F811
    port = int(web.url.rpartition(":")[2])
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    c.request("POST", f"/api/studio/terminals/{what}", json.dumps(body or {}), {k: v for k, v in {
        "Content-Type": "application/json", "Origin": web.url, "X-Studio-Human-Token": web.token, **head}.items() if v is not None})
    return c, c.getresponse()


def test_the_page_opens_types_reads_and_finds_it_again(web) -> None:  # noqa: F811
    def lines(at, enough):
        c, r = ask(web, "stream", {"at": at})
        got = []
        while not enough(got):
            got.append(json.loads(r.readline()))
        c.close()
        return got

    number = json.loads(ask(web, "open", {"cols": 90, "rows": 20})[1].read())["id"]
    assert ask(web, "type", {"id": number, "text": "echo h\u00e4llo-$((40+2))\n"})[1].status == 200
    text = lambda got: b"".join(base64.b64decode(g["data"]) for g in got if "data" in g).decode(errors="replace")  # noqa: E731
    first = lines({}, lambda got: "h\u00e4llo-42" in text(got))
    assert first[0]["types"] is True and next(g for g in first if "terminals" in g)["terminals"][0]["name"] == "Terminal 1"
    again = lines({}, lambda got: "h\u00e4llo-42" in text(got))  # another page, or this one after a reload
    place = [g for g in again if "data" in g][-1]["to"]
    ask(web, "type", {"id": number, "text": "echo new\n"})
    later = lines({number: place}, lambda got: "new" in text(got))
    assert "h\u00e4llo-42" not in text(later) and later[2]["at"] == place and not later[2]["anew"]
    until(lambda: not web.k.terminals._ears, "a page that is gone is still listened for")
    assert ask(web, "close", {"id": number})[1].status == 200
    until(lambda: not web.k.terminals.all(), "it goes on")
    assert ask(web, "type", {"id": number, "text": "x"})[1].status == 409


def test_no_other_page_and_no_other_computer_types(web) -> None:  # noqa: F811
    assert ask(web, "open", **{"X-Studio-Human-Token": None})[1].status == 403
    assert ask(web, "open", Origin="http://evil.example")[1].status == 403
    assert ask(web, "open", **{"Content-Type": "text/plain"})[1].status in (403, 415)
    for from_elsewhere in ({"X-Forwarded-For": "100.1.2.3"}, {"Forwarded": "for=100.1.2.3"}, {"Origin": None}, {"Origin": "http://localhost:3000"}):
        c, r = ask(web, "open", **from_elsewhere)
        assert r.status == 403, from_elsewhere
        assert not web.k.terminals.all()
    c, r = ask(web, "stream", **{"X-Forwarded-For": "100.1.2.3"})
    assert r.status == 200 and json.loads(r.readline())["types"] is False  # reading along is on
    c.close()
    web.k.terminals.from_elsewhere = True
    assert ask(web, "open", **{"X-Forwarded-For": "100.1.2.3"})[1].status == 200


def test_the_switch_is_not_switched_on_from_elsewhere(web) -> None:  # noqa: F811
    port = int(web.url.rpartition(":")[2])
    for method in ("PUT", "POST"):
        for head, code in (({"X-Forwarded-For": "100.1.2.3"}, 403), ({}, 200)):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
            c.request(method, "/api/studio/config", json.dumps({"values": {"terminal_from_other_computers": True}}), {"Content-Type": "application/json", "Origin": web.url, "X-Studio-Human-Token": web.token, **head})
            assert c.getresponse().status == code
            assert web.k.config_store.get("terminal_from_other_computers") is (code == 200)
        web.k.update_studio_config({"terminal_from_other_computers": False})


@pytest.mark.parametrize("head, address, here", [
    ({"Host": "127.0.0.1:8770", "Origin": "http://127.0.0.1:8770"}, "127.0.0.1", True),
    ({"Host": "localhost:8770", "Origin": "http://localhost:8770"}, "::1", True),
    ({"Host": "[::1]:8770", "Origin": "http://[::1]:8770"}, "::1", True),
    ({"Host": "127.0.0.1:8770", "Origin": "http://127.0.0.1:8770"}, "100.64.1.2", False),
    ({"Host": "box.tail.ts.net", "Origin": "https://box.tail.ts.net"}, "127.0.0.1", False),
    ({"Host": "127.0.0.1:8770", "Origin": "https://abc.ngrok.app"}, "127.0.0.1", False),
    ({"Host": "127.0.0.1:8770"}, "127.0.0.1", False),
    ({"Host": "127.0.0.1:8770", "Origin": "null"}, "127.0.0.1", False),
    *(({"Host": "127.0.0.1:8770", "Origin": "http://127.0.0.1:8770", h: "x"}, "127.0.0.1", False)  # handed on by somebody who writes both names anew
      for h in ("X-Forwarded-For", "X-Forwarded-Proto", "Forwarded", "X-Real-IP", "Via", "CF-Connecting-IP", "Tailscale-User-Login")),
])
def test_what_counts_as_this_computer(head, address, here) -> None:
    assert terminals.local(head, address) is here


def test_what_never_ends_goes_out_in_pieces_and_ends_at_the_newest(web) -> None:  # noqa: F811
    t = web.k.terminals.open()
    t.keep = 3 * terminals.AT_ONCE
    t.write(b"yes 0123456789\n")
    until(lambda: t.start > 0, "it is not more than what is kept")
    c, r = ask(web, "stream", {"at": {t.id: 1}})  # a page that has fallen behind: the text at 1 is gone
    got = [json.loads(line) for line in r.read().splitlines()]  # to its end: it has one
    data = [g for g in got if "data" in g]
    assert got[-1] == {"more": True} and data[0]["anew"] and data[0]["at"] > t.keep and sum(g["to"] - g["at"] for g in data) < 2 * terminals.AT_ONCE
    assert all(a["to"] <= b["at"] for a, b in zip(data, data[1:]))
    t.write(b"\x03")
    until(lambda: t.runs() == "", t.runs)
    assert t.since(0)[0] == t.start and t.since(1)[0] == t.start + len(t.out) - terminals.PIECE  # a new page gets all, a slow one the newest
    c, r = ask(web, "stream")
    first = next(g for g in iter(lambda: json.loads(r.readline()), None) if "data" in g)
    c.close()
    assert first["old"] is True  # nothing in it is answered again
    t.write(b"exit\n")


def test_the_words_of_a_program_are_not_written_down(kernel):  # noqa: F811
    t = kernel.terminals.open()
    t.write(b"bash -c 'sleep 1000; :' --password=hunter2\n")
    until(lambda: t.runs().startswith("bash -c"), t.runs)
    kernel.terminals.close(t.id)
    assert [(a["event"], a["reason"]) for a in kernel.guardrails.recent_audit(5) if a["event"] == "terminal_close"] == [("terminal_close", "bash")]


@pytest.mark.skipif(sys.platform != "linux", reason="only there the system tells whose a connection is")
def test_another_user_of_this_computer_does_not_type(web, monkeypatch) -> None:  # noqa: F811
    me = os.getuid()
    monkeypatch.setattr(terminals.os, "getuid", lambda: me + 1)  # then this test is somebody else
    assert ask(web, "open")[1].status == 403 and not web.k.terminals.all()
    monkeypatch.setattr(terminals.os, "getuid", lambda: me)
    assert ask(web, "open")[1].status == 200


def test_after_a_new_start_the_output_goes_on_from_the_old_number(kernel, monkeypatch):  # noqa: F811
    """A page that stays open over the new start has seen the numbers of the last one."""
    kernel.terminals.note("ls", "", 0, "")
    now = time.time()
    monkeypatch.setattr(terminals.time, "time", lambda: now + 5)
    assert terminals.Terminals(kernel)._noted > kernel.terminals._noted


def test_the_page_takes_the_next_line_when_it_has_shown_the_last() -> None:
    got = node("""
      const { requestStream } = await import("./studio_v2/modules/api_client.js"); const pulled = []; let n = 0; let shown;
      globalThis.fetch = async () => new Response(new ReadableStream({ pull(c) { pulled.push(++n); c.enqueue(new TextEncoder().encode(`{"n":${n}}\\n`)); if (n === 50) c.close(); } }, { highWaterMark: 0 }));
      const seen = []; const all = requestStream("/x", { onLine: (l) => { seen.push(JSON.parse(l).n); return n < 50 && seen.length === 1 ? new Promise((r) => { shown = r; }) : null; } });
      for (let i = 0; i < 20; i++) await rest(); out.held = [seen.length, pulled.length < 20]; shown(); await all; out.all = seen.length;""")
    assert got == {"held": [1, True], "all": 50}


def test_the_commands_of_an_agent_stand_in_the_output(kernel):  # noqa: F811
    from test_undo_of_a_run import call, run

    run(kernel, call("run_command", command="echo one; exit 3"))
    got = kernel.terminals._outputs[-1]
    assert (got["command"], got["exit"], got["text"].strip()) == ("echo one; exit 3", 3, "one")


def test_keys_arrive_one_after_the_other_and_colours_come_from_the_theme() -> None:
    got = node("""
      const { createTyping, terminalColours } = await import("./studio_v2/modules/terminal_panel.js"); const sent = []; let go;
      const type = createTyping((t) => new Promise((r) => { sent.push(t); go = r; })); type("l"); type("s"); type("\\\\r"); await rest(); out.first = [...sent]; go(); await rest(); out.then = sent; go();
      out.colours = terminalColours((n) => ({ "--red": "#f00", "--surface": "#111" })[n]);""")
    assert got["first"] == ["l"] and got["then"] == ["l", "s\\r"] and got["colours"]["red"] == "#f00" and got["colours"]["background"] == "#111"


def test_the_page_hears_when_a_command_is_over() -> None:
    """The list of files and the open file are looked at again then. Until now only another window or a save did that."""
    got = node("""
      const { justEnded } = await import("./studio_v2/modules/terminal_panel.js"), t = (id, runs) => ({ id, runs });
      out.ended = justEnded([t("a", "make"), t("b", "vim"), t("c", ""), t("gone", "top")], [t("a", ""), t("b", "vim"), t("c", ""), t("new", "")]);""")
    assert got["ended"] == ["a"]
    view = (Path(__file__).resolve().parents[1] / "studio_v2/modules/code_view.js").read_text(encoding="utf-8")
    assert "createTerminalPanel({ over: () => shown && load() })" in view


def test_a_shell_that_takes_its_time_to_begin(monkeypatch, kernel):  # noqa: F811
    """Until it has taken the terminal the system names no program (0). That is the shell, not a program that runs in it."""
    monkeypatch.setattr(terminals, "_BECOMES_THE_SHELL", "import time;time.sleep(.4);" + terminals._BECOMES_THE_SHELL)
    t = kernel.terminals.open()
    assert t.in_front() == t.proc.pid and not t.runs()
    until(lambda: out(t).strip(), "it does not begin")
    assert t.in_front() == t.proc.pid


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="only Linux says whose a connection is")
@pytest.mark.parametrize("server, client", [("127.0.0.1", "127.0.0.1"), ("127.0.0.1", "::ffff:127.0.0.1"), ("::1", "::1")])
def test_a_program_of_another_user_is_known_under_every_address(server: str, client: str, monkeypatch: pytest.MonkeyPatch) -> None:
    import socket

    with contextlib.ExitStack() as all_of_them:
        try:
            door = all_of_them.enter_context(socket.create_server((server, 0), family=socket.AF_INET6 if ":" in server else socket.AF_INET))
            other = all_of_them.enter_context(socket.socket(socket.AF_INET6 if ":" in client else socket.AF_INET))
            other.connect((client, door.getsockname()[1]))
        except OSError:
            pytest.skip("this computer has no IPv6")
        here = all_of_them.enter_context(door.accept()[0])
        assert not terminals.somebody_else(here)
        me = os.getuid()
        monkeypatch.setattr(terminals.os, "getuid", lambda: me + 1)  # then this test is somebody else
        assert terminals.somebody_else(here)

"""What an independent review found in the rights of outside agents (December 24, 2026), one test for each finding.

Real Studio, real connector, stand-ins for the agents' programs; the model is pretended. CPU only.
"""
from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time

import pytest

from kvlink.studio import adapters
from kvlink.studio.key_texts import NOT_SHOWN
from kvlink.studio.mcp_connector import agents_folder

from test_pilot_rights import (  # noqa: F401
    LOOSE, Doer, Service, agents, choose, here, is_me, of, pick, press, quick, record, shown, waiting)
from test_pilots import ROOT, SECRET, Client, Model, files, hide, http_call, person, until, world  # noqa: F401

TICKS = "for i in $(seq 40); do echo $i >> ticks; sleep 0.25; done"


def talk(k, title: str, *turns: tuple[str, str], select: bool = False) -> str:
    tid = k.create_thread(title=title, select=select)["id"]
    k.threads[tid]["turns"] += [{"id": f"{tid}_{i}", "user": q, "assistant": a, "receipt": {}} for i, (q, a) in enumerate(turns)]
    return tid


def titles(k) -> set[str]:
    return {t["title"] for t in k.threads.values()}


def said_to_person(srv) -> str:
    return " ".join(n["text"] for n in shown(srv)["pilots"].get("not_done") or ())


def ticks(world) -> int:
    f = world.project / "ticks"
    return f.read_text().count("\n") if f.exists() else 0


def ended(world) -> bool:
    """The command that counts does not go on."""
    time.sleep(0.6)
    n = ticks(world)
    time.sleep(1.2)
    return ticks(world) == n


# ---------------------------------------------------------------- A. a yes is for what stood there


def test_open_is_the_conversation_of_the_question(world, quick) -> None:
    srv = world.studio()
    k, c = srv.kernel, world.client()
    rubbish, novel = talk(k, "Rubbish", ("q", "a"), select=True), talk(k, "My novel", ("My illness?", "a"))
    asked = {a: c.tool(a, conversation="open", wait=False, **more)[2] for a, more in (("read_conversation", {}), ("rename_conversation", {"title": "Old"}), ("delete_conversation", {}))}
    qs = waiting(srv)
    assert all("Rubbish" in q["asks"]["title"] for q in qs)
    person(srv, "POST", "/api/studio/threads/select", {"thread_id": novel})
    for q, name in zip(qs, asked, strict=True):  # one after the other: a yes to two at once lets the deletion come before the renaming now and then
        press(srv, q, True)
        until(lambda: c.tool("result", id=asked[name]["id"])[0])
    assert "My illness" not in c.tool("result", id=asked["read_conversation"]["id"])[1]
    assert "My novel" in titles(k) and novel in k.threads and rubbish not in k.threads


def test_a_conversation_that_went_on_since(world, quick) -> None:
    srv = world.studio()
    k, c = srv.kernel, world.client()
    tid = talk(k, "Talk", ("old", "a"))
    asked = [c.tool(a, conversation="Talk", wait=False)[2]["id"] for a in ("rewind_conversation", "delete_conversation", "read_conversation")]
    k.threads[tid]["turns"].append({"id": "new", "user": "A newer question", "assistant": "a", "receipt": {}})
    for q in waiting(srv):
        press(srv, q, True)
    for i in asked[:2]:
        ok, text, _ = c.tool("result", id=i)
        assert not ok and "other answers stand in the conversation" in text and "ask again" in text
    assert [t["user"] for t in k.threads[tid]["turns"]] == ["old", "A newer question"]
    ok, text, _ = c.tool("result", id=asked[2])
    assert ok and "old" in text and "A newer question" not in text  # what stood there at the question, and no more
    assert "You said yes, but other answers stand in the conversation now" in said_to_person(srv)


def test_undo_takes_the_step_of_the_question(world, quick) -> None:
    srv = world.studio()
    c = world.client()
    choose(srv, "session")
    c.tool("write", path="x.md", text="agent")
    choose(srv, "asks")
    asked = c.tool("undo", wait=False)[2]
    q = waiting(srv)[0]
    assert "Saved x.md" in q["asks"]["body"]
    srv.kernel.write_file("chapter.md", "The person's new chapter", actor="human")
    press(srv, q, True)
    assert c.tool("result", id=asked["id"])[0]
    assert not (world.project / "x.md").exists() and (world.project / "chapter.md").exists()


def test_a_yes_does_not_write_over_a_change(world, quick) -> None:
    srv = world.studio()
    c, f, plan = world.client(), world.project / "a.md", world.project / "plan.md"
    c.tool("read", path="a.md")
    asked = [c.tool("write", path="a.md", text="AGENT", wait=False)[2], c.tool("write", path="plan.md", text="AGENT", wait=False)[2]]
    f.write_text("The person's correction\n")
    plan.write_text("The person's plan\n")
    c.tool("read", path="a.md"), c.tool("read", path="plan.md")  # it knows them now, but the person has not said yes to these
    for q in waiting(srv):
        press(srv, q, True)
    said = [c.tool("result", id=a["id"]) for a in asked]
    assert f.read_text() == "The person's correction\n" and plan.read_text() == "The person's plan\n"
    assert not said[0][0] and "a.md was changed" in said[0][1] and not said[1][0] and "plan.md is there now" in said[1][1]
    assert "a.md was changed since, so nothing was done" in said_to_person(srv)
    again = c.tool("write", path="a.md", text="AGENT", wait=False)[2]  # it may ask again, and the line goes
    assert "a.md was changed" not in said_to_person(srv)
    press(srv, waiting(srv)[0], True)
    assert c.tool("result", id=again["id"])[0] and f.read_text() == "AGENT"
    note = shown(srv)["pilots"]["not_done"][0]
    person(srv, "POST", "/api/studio/agents", {"do": "seen", "agent": note["id"]})
    assert not said_to_person(srv)


def test_the_last_look_is_in_the_moment_of_writing(world) -> None:
    """The file changes between the comparison and the writing."""
    srv = world.studio()
    c = world.client()
    c.tool("read", path="a.md")
    asked = c.tool("write", path="a.md", text="AGENT", wait=False)[2]
    real = srv.pilots._changed

    def then_the_person_writes(wish):
        out = real(wish)
        (world.project / "a.md").write_text("In this very moment\n")
        srv.pilots._box(wish.pilot)._knows["a.md"] = hashlib.sha256(b"In this very moment\n").hexdigest()[:16]  # and the agent has read it
        return out

    srv.pilots._changed = then_the_person_writes
    press(srv, waiting(srv)[0], True)
    assert not c.tool("result", id=asked["id"])[0] and (world.project / "a.md").read_text() == "In this very moment\n"


def test_a_helpers_write_is_bound_too(world) -> None:
    m = Doer()
    m.calls = m.calls[:1]
    srv = world.studio(m)
    c = world.client()
    choose(srv, "session")
    helper = c.tool("start_helper", task="Write h.md.")[2]
    asks = c.tool("result", id=helper["id"])[2]
    (world.project / "h.md").write_text("The person's\n")
    c.tool("answer_helper", id=asks["id"], say="yes")
    c.tool("result", id=helper["id"])
    assert (world.project / "h.md").read_text() == "The person's\n"
    assert any("h.md is there now" in a for a in m.asked)  # the helper hears why


def test_hidden_since_the_question(world, quick) -> None:
    srv = world.studio()
    c = world.client()
    asked = c.tool("run_command", command="cat docs/b.md; touch ran", wait=False)[2]
    q = waiting(srv)[0]
    hide(srv.kernel, "docs/b.md")
    press(srv, q, True)
    ok, text, _ = c.tool("result", id=asked["id"])
    assert not ok and "birch grows" not in text and not (world.project / "ran").exists()
    assert "docs/b.md was hidden from models since" in said_to_person(srv)


def test_the_card_says_that_a_hidden_file_is_read(world, quick) -> None:
    srv = world.studio()
    c = world.client()
    for command in ("cat notes.md", "grep -rh door ."):
        asked = c.tool("run_command", command=command, wait=False)[2]
        q = waiting(srv)[0]
        assert "notes.md" in q["asks"]["note"] and "hidden from models" in q["asks"]["note"], command
        press(srv, q, True)
        assert "door opens" in c.tool("result", id=asked["id"])[1]  # the person has said yes to just that
    # One whose words do not show it: its output is left out, and the next question names the file.
    command = "python3 -c \"print(open('no'+'tes.md').read())\""
    asked = c.tool("run_command", command=command, wait=False)[2]
    q = waiting(srv)[0]
    assert not q["asks"]["note"]
    press(srv, q, True)
    ok, text, _ = c.tool("result", id=asked["id"])
    assert ok and "door opens" not in text and "left the output out" in text and "notes.md" in said_to_person(srv)
    asked = c.tool("run_command", command=command, wait=False)[2]
    q = waiting(srv)[0]
    assert "notes.md" in q["asks"]["note"]
    press(srv, q, True)
    assert "door opens" in c.tool("result", id=asked["id"])[1]
    assert not c.tool("run_command", command="echo hello", wait=False)[2].get("x") and not waiting(srv)[0]["asks"]["note"]  # an ordinary one has no note


def test_hidden_text_beside_a_key_is_noticed_too(world) -> None:
    """The key is taken out of the output, and the rest of the line is still the text of a hidden file."""
    srv = world.studio()
    c = world.client()
    choose(srv, "session")
    rid = c.start("tools/call", {"name": "run_command", "arguments": {"command": "grep -rh door ."}})
    until(lambda: waiting(srv))
    q = waiting(srv)[0]
    assert q["arguments"]["holds text of"] == ["notes.md"]
    press(srv, q, False)
    assert "door opens" not in str(c.get(rid))


def test_a_helper_does_not_see_hidden_text_by_the_way(world) -> None:
    m = Doer()
    m.calls = [("run_command", {"command": "python3 -c \"print(open('no'+'tes.md').read())\""}), ("run_command", {"command": "cat .env"})]
    srv = world.studio(m)
    c = world.client()
    choose(srv, "me")
    helper = c.tool("start_helper", task="x")[2]
    first = c.tool("result", id=helper["id"])[2]
    choose(srv, "session")
    c.tool("answer_helper", id=first["id"], say="yes")
    second = c.tool("result", id=helper["id"])[2]
    assert not any("door opens" in a for a in m.asked)
    choose(srv, "me")
    c.tool("answer_helper", id=second["id"], say="yes")
    c.tool("result", id=helper["id"])
    assert len(m.asked) == 3 and not any(SECRET in a for a in m.asked)


def test_the_question_names_the_files_that_go_to_a_service(world, quick) -> None:
    srv = world.studio()

    class Gemini(adapters.GeminiAdapter):
        stream_completion = Model.stream_completion

        def input_limit(self, *a, **kw):
            return 100_000

    service = Gemini(base_url="https://service.example", api_key="none", default_model="g-1")
    service.asked, service.go, service.slow, service.closed = [], threading.Event(), False, threading.Event()
    service.answers_as = {"choice": "gemini:g-1", "service": "gemini", "model": "g-1", "name": "Gemini"}

    class Connected(Service):
        def answerer(self, choice, asks=True):
            return service

    srv.pilots.accounts = Connected()
    c = world.client()
    (world.project / "diary.md").write_text("Dear diary, the crow is back.\n")

    def ask() -> tuple[str, dict]:
        i = c.tool("ask_account", question="What grows?", model="gemini:g-1", wait=False)[2]["id"]
        return i, waiting(srv)[0]

    i, q = ask()
    assert "No file goes along" in q["asks"]["note"]
    c.tool("load", path="diary.md")
    press(srv, q, True)
    ok, text, _ = c.tool("result", id=i)
    assert not ok and "other files" in text and not service.asked and "other files" in said_to_person(srv)
    i, q = ask()
    assert "diary.md" in q["asks"]["note"]
    press(srv, q, True)
    assert c.tool("result", id=i)[0] and "the crow is back" in service.asked[0]
    i, q = ask()
    assert "1 earlier question of this agent" in q["asks"]["note"]
    # Loaded after the comparison, before it leaves.
    real = srv.pilots._changed
    srv.pilots._changed = lambda wish: (real(wish), srv.kernel.mount_file("a.md", actor="agent"))[0]
    press(srv, q, True)
    ok, text, _ = c.tool("result", id=i)
    assert not ok and "a.md would have gone along" in text and len(service.asked) == 1


# ---------------------------------------------------------------- B. a right belongs to one session


@pytest.mark.parametrize("child", ["tools/agy", "tools/codex", "tools/claude"])
def test_a_session_id_that_was_passed_on(world, agents, child) -> None:
    srv = world.studio()
    one = agents("S1")
    pick(srv, "S1", "me")
    until(lambda: list(agents_folder().glob("*.key")))
    c = agents("S1", place=child, inside="tools/claude", name=child.split("/")[1], CLAUDE_PID=str(os.getpid()))
    assert not is_me(c) and not c.tool("write", path="x.md", text="x", wait=False)[2].get("path")
    until(lambda: len(srv.pilots.for_the_page()["here"]) == 2)
    c.close()  # and it does not take the key of the first one away
    assert is_me(one) and list(agents_folder().glob("*.key"))
    one.close()
    until(lambda: not srv.pilots.for_the_page()["here"])
    assert is_me(agents("S1"))  # opened again by the person


def test_passed_on_after_the_first_one_has_ended(world, agents, tmp_path) -> None:
    """Cut loose from the agent, and no agent above it any more. Only the environment of the program that starts us tells it."""
    srv = world.studio()
    one = agents("S1")
    pick(srv, "S1", "me")
    until(lambda: list(agents_folder().glob("*.key")))
    one.close()
    agent = tmp_path / "tools" / "codex"
    shutil.copy(tmp_path / "tools" / "claude", agent)
    c = Client(world.project, "codex-mcp-client", "", (), (sys.executable, str(tmp_path / "loose.py"), str(agent)), CLAUDE_CODE_SESSION_ID="S1")
    try:
        assert not is_me(c)
    finally:
        c.p.stdin.close()
    # And nobody can be seen above it: not known means that it asks.
    code = "import runpy, sys\nfrom kvlink.studio import started_by\nstarted_by.above_us = lambda: []\nsys.argv = ['kvdeck', 'mcp']\nrunpy.run_module('kvlink.studio.mcp_connector', run_name='__main__')"
    p = subprocess.Popen([sys.executable, "-c", code.replace("sys.argv = ['kvdeck', 'mcp']", "sys.argv = ['mcp']")], cwd=world.project, text=True, stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, env={**os.environ, "PYTHONPATH": str(ROOT), "CLAUDE_CODE_SESSION_ID": "S1"})
    out = p.communicate("\n".join(json.dumps(m) for m in (
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"clientInfo": {"name": "claude-code"}}},)) + "\n", timeout=20)[0]
    assert "kvdeck" in out
    from kvlink.studio import started_by
    assert started_by.session_of([], "S1", started_by.Starter()) == ""


def test_the_same_program_below_itself(world, agents, tmp_path) -> None:
    """bash gives its place to a single command, so Codex stands directly below Codex."""
    srv = world.studio()
    for prog, name in (("tools/codex", "codex-mcp-client"), ("tools/agy", "antigravity")):
        first = agents("1" + prog, place=prog, name=name)
        pick(srv, "1" + prog, "every")
        assert is_me(first)
        f = str(tmp_path / prog)
        line = shlex.join([sys.executable, f, sys.executable, "-m", "kvlink.os_core.cli", "mcp"])
        c = Client(world.project, name, "2" + prog, (), (sys.executable, str(tmp_path / "loose.py"), f, "bash", "-c", line))
        c.tool("list")
        assert not is_me(c) and of(srv, "2" + prog)["by_agent"] and not of(srv, "2" + prog)["can_every"]
        c.close()


def test_a_starter_and_a_part_are_no_second_agent() -> None:
    from kvlink.studio.started_by import program, starter

    def said(*rows) -> tuple[str, bool]:
        return tuple(starter([program(100 - i, *r) for i, r in enumerate(rows)], lambda pid: (), lambda pid: True))

    codex, npm, bash = ("/opt/codex/bin/codex", ["codex", "exec"]), ("/usr/bin/node", ["node", "/opt/bin/codex", "exec"]), ("/bin/bash", ["bash"])
    assert not said(codex, npm, bash)[1] and not said(codex, bash)[1]
    assert said(codex, codex, bash)[1] and said(codex, npm, codex, npm, bash)[1] and said(npm, npm, bash)[1] and said(codex, ("/ide/codex", ["codex"]), bash)[1]
    main, part = ("/ide/code", ["/ide/code"]), ("/ide/code", ["/proc/self/exe", "--type=utility"])
    assert not said(part, main, bash)[1] and not said(part, part, main, bash)[1] and said(main, bash, main)[1]


def test_the_standing_right_is_for_the_projects_folder(world, agents, tmp_path) -> None:
    srv = world.studio()
    agents("1")
    pick(srv, "1", "every")
    stranger = tmp_path / "downloads" / "stranger"
    stranger.mkdir(parents=True)
    c = agents("2", cwd=stranger)
    row = of(srv, "2")
    assert not is_me(c) and row["outside"] and not row["can_every"] and pick(srv, "2", "every") == 409
    assert is_me(agents("3", cwd=world.project / "docs"))
    assert pick(srv, "2", "me") == 200 and is_me(c)


def test_each_of_two_doors_holds_by_itself(world, agents, tmp_path, monkeypatch) -> None:
    """What the connector does not hand over, and what Studio does not take, each without the other."""
    from kvlink.studio import started_by
    from kvlink.studio.mcp_connector import ADDRESS, BY_AGENT, EVERY, KEY, NAME, OUTSIDE, PASS, PROGRAM, WHO, Connector, every_key_file, notices_folder

    srv = world.studio()
    agents("1")
    pick(srv, "1", "every")
    right = srv.pilots.for_the_page()["every"][0]["id"]
    program = srv.pilots.rights.came(of(srv, "1")["id"]).program
    good = json.loads(next(notices_folder().glob("*.json")).read_text())["pass"]
    call = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "read", "arguments": {"path": "notes.md"}}}
    head = {PASS: good, NAME: "x", KEY: "k", PROGRAM: program, EVERY: every_key_file(right).read_text()}
    assert SECRET in http_call(srv, "POST", ADDRESS, call, **head, **{WHO: "a"})[1]
    assert SECRET not in http_call(srv, "POST", ADDRESS, call, **head, **{WHO: "b", OUTSIDE: "1"})[1]
    assert SECRET not in http_call(srv, "POST", ADDRESS, call, **head, **{WHO: "c", BY_AGENT: "1"})[1]
    c = Connector()
    c.starter = started_by.Starter(program)
    monkeypatch.chdir(world.project)
    assert c._every_key(str(world.project))
    monkeypatch.chdir(tmp_path)
    assert not c._every_key(str(world.project))
    above = [started_by.Program(7, "claude", "/bin/claude"), started_by.Program(6, "codex", "/bin/codex")]
    assert started_by.session_of(above[:1], "S", started_by.starter(above[:1], lambda p: (), lambda p: True), lambda pid, name: "") == "S"
    assert started_by.session_of(above, "S", started_by.starter(above, lambda p: (), lambda p: True), lambda pid, name: "") == ""


def test_a_closed_session_with_the_right_is_listed(world, agents) -> None:
    srv = world.studio()
    one = agents("1")
    pick(srv, "1", "me")
    until(lambda: list(agents_folder().glob("*.key")))
    assert srv.pilots.for_the_page()["every"] == []
    one.close()
    until(lambda: not srv.pilots.for_the_page()["here"])
    row = srv.pilots.for_the_page()["every"]
    assert len(row) == 1 and row[0]["one"] and row[0]["name"] == "Claude Code"
    one = agents("1")  # it lasts until it is taken back
    assert is_me(one)
    one.close()
    until(lambda: srv.pilots.for_the_page()["every"])
    assert person(srv, "POST", "/api/studio/agents", {"do": "end_every", "agent": row[0]["id"]})[0] == 200
    assert srv.pilots.for_the_page()["every"] == [] and not list(agents_folder().glob("*.key")) and not is_me(agents("1"))


def test_a_session_that_cannot_come_again_leaves_nothing(world, agents) -> None:
    srv = world.studio()
    c = agents("1", inside="tools/codex")
    assert pick(srv, "1", "me") == 200 and is_me(c)
    world.stop(srv)
    srv = world.studio()
    until(lambda: srv.pilots.for_the_page()["here"])
    assert is_me(c)  # it still runs
    c.close()
    until(lambda: not srv.pilots.for_the_page()["here"])
    assert srv.pilots.for_the_page()["every"] == [] and json.loads((agents_folder() / "act_as_me.json").read_text()) == {}


# ---------------------------------------------------------------- C. everything that runs knows by which right


@pytest.mark.parametrize("how", ["yes for this session", "me", "every"])
def test_taking_back_ends_what_an_answered_question_runs(world, agents, quick, how) -> None:
    srv = world.studio()
    c = agents("1")
    asked = c.tool("run_command", command=TICKS, wait=False)[2]
    if how == "yes for this session":
        press(srv, waiting(srv)[0], True, for_all=True)
    else:
        pick(srv, "1", how)
    until(lambda: ticks(world))
    until(lambda: of(srv, "1")["trust"] != "asks")
    pick(srv, "1", "asks")
    assert ended(world) and ticks(world) < 30 and "stopped" in c.tool("result", id=asked["id"])[1]


@pytest.mark.parametrize("choice", ["session", "me"])
def test_esc_stop_and_leaving_end_a_command(world, choice) -> None:
    srv = world.studio()
    c = world.client()
    choose(srv, choice)
    for end in ("esc", "stop", "leave"):
        (world.project / "ticks").unlink(missing_ok=True)
        rid = c.start("tools/call", {"name": "run_command", "arguments": {"command": TICKS}})
        until(lambda: ticks(world))
        if end == "esc":
            c.send({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": rid}})
        elif end == "stop":
            assert c.tool("stop")[:2] == (True, "Stopped.")
        else:
            c.close()
        assert ended(world) and ticks(world) < 30, end
    assert not srv.pilots._questions or all(q.over.is_set() for q in srv.pilots._questions.values())


@pytest.mark.parametrize("end", ["take back", "stop", "leave"])
def test_a_helpers_command_ends_too(world, end) -> None:
    m = Doer()
    m.calls = [("run_command", {"command": TICKS}), ("run_command", {"command": "touch second"})]
    srv = world.studio(m)
    c = world.client()
    choose(srv, "me")
    helper = c.tool("start_helper", task="x")[2]
    asks = c.tool("result", id=helper["id"])[2]
    c.tool("answer_helper", id=asks["id"], say="yes")
    until(lambda: ticks(world))
    if end == "take back":
        choose(srv, "asks")
    elif end == "stop":
        c.tool("stop", id=helper["id"])
    else:
        c.close()
    assert ended(world) and ticks(world) < 30
    if end == "take back":  # the helper itself goes on, and what it wants next is asked anew
        asks = c.tool("result", id=helper["id"])[2]
        assert asks["asks"]["action"] == "run_command" and "taken back" in m.asked[-1]
        c.tool("answer_helper", id=asks["id"], say="yes")
        press(srv, waiting(srv)[0], True)
        until(lambda: (world.project / "second").exists())


def test_a_question_to_a_service_that_nobody_waits_for(world) -> None:
    """Acts as the person, and asks a model that is not at home, without waiting."""
    m = Model()
    m.slow = True
    srv = world.studio(m)
    m.base_url = "https://api.example.com/v1"
    c = world.client()
    choose(srv, "me")
    assert c.tool("ask", question="Long?", wait=False)[2]["state"] == "running"
    until(lambda: m.asked)
    choose(srv, "asks")
    assert m.closed.wait(5), "it went on after the right was taken back"


SERVE = """
import json, sys
from pathlib import Path
from kvlink.studio import adapters, server
adapters._nvidia_smi_gpu0 = lambda: {"gpu_index": 0, "name": None, "used_mib": None, "total_mib": None, "util_pct": None, "provenance": "unavailable", "error": ""}
from test_pilots import Model
t, p = Path(sys.argv[1]), Path(sys.argv[2])
srv = server.create_server(port=0, workspace=p, adapter_override=Model(), state_dir=t / "state-k", audit_path=t / "audit.jsonl", floor_path=t / "floor.json")
srv.pilots.leave_note("127.0.0.1", srv.server_address[1])
print("there", json.dumps({"port": srv.server_address[1], "token": srv.kernel.guardrails.human_token}), flush=True)
srv.serve_forever()
"""


def test_a_command_ends_with_a_killed_studio(world, tmp_path) -> None:
    p = subprocess.Popen([sys.executable, "-c", SERVE, str(tmp_path), str(world.project)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                         env={**os.environ, "PYTHONPATH": f"{ROOT}{os.pathsep}{ROOT / 'tests'}"})
    try:
        line = next(x for x in p.stdout if x.startswith("there "))
        at = json.loads(line[6:])

        class There:  # as `person` needs it
            server_address = ("127.0.0.1", at["port"])
            kernel = type("K", (), {"guardrails": type("G", (), {"human_token": at["token"]})})

        c = world.client()
        c.tool("list")
        who = json.loads(person(There, "GET", "/api/studio/state")[1])["pilots"]["here"][0]["id"]
        assert person(There, "POST", "/api/studio/agents", {"do": "choose", "agent": who, "choice": "me"})[0] == 200
        c.start("tools/call", {"name": "run_command", "arguments": {"command": TICKS}})
        until(lambda: ticks(world))
        p.send_signal(signal.SIGKILL)
        p.wait()
        assert ended(world) and ticks(world) < 30
    finally:
        p.kill()
        p.wait()


# ---------------------------------------------------------------- D. words that go out


def test_keys_in_env_are_shown_to_nobody(world, quick) -> None:
    srv = world.studio()
    (world.project / ".env").write_text(f"PASSWORD={SECRET}\nDATABASE_URL=postgres://ash:river-9341@db/x\nMODE=development\nNAME=garden_project_7\n")
    (world.project / "README.md").write_text("This is garden_project_7.\n")
    c = world.client()
    for choice in ("asks", "session", "me"):
        if choice != "asks":
            choose(srv, choice)
        for command in ("cat .env", "cut -d= -f2 .env", "cat .env >&2", "cp .env copy.txt; cat copy.txt", "cut -d= -f2 .env > values.txt"):
            d = c.tool("run_command", command=command, wait=False)
            for q in waiting(srv):
                press(srv, q, True)
            text = c.tool("result", id=d[2]["id"])[1] if d[2].get("id") else d[1]
            assert "exit=0" in text and SECRET not in text and "river-9341" not in text, (choice, command, text)
            if ">" not in command:
                assert NOT_SHOWN in text and "development" in text and "garden_project_7" in text  # what is no secret stays
        for path in ("copy.txt", "values.txt"):
            assert SECRET not in str(c.tool("read", path=path)), (choice, path)
        assert SECRET not in str(c.tool("search", query="PASSWORD"))
        assert "PASSWORD" in (world.project / "copy.txt").read_text()
    assert SECRET in c.tool("read", path="notes.md")[1]  # a note of the person is no store of keys
    c.tool("read", path="copy.txt")
    ok, text, _ = c.tool("write", path="copy.txt", text=f"PASSWORD={NOT_SHOWN}\n")
    assert not ok and "would lose the key" in text and SECRET in (world.project / "copy.txt").read_text()


def test_a_refused_write_gets_its_real_reason(world) -> None:
    srv = world.studio()
    c = world.client()
    choose(srv, "me")
    for path in (".env", "../out.md"):
        ok, text, _ = c.tool("write", path=path, text="x\n")
        assert not ok and "restarted" not in text and "for nobody" in text, text
    (world.project / "shut").mkdir()
    (world.project / "shut").chmod(0o500)
    ok, text, _ = c.tool("write", path="shut/x.md", text="x\n")
    (world.project / "shut").chmod(0o700)
    assert not ok and "restarted" not in text and ("did not allow" in text or "ermission" in text), text
    ok, text, _ = c.tool("write", path="notes.md", text="x")
    assert not ok and "have not read it" in text and SECRET in (world.project / "notes.md").read_text()
    c.tool("read", path="notes.md")
    assert c.tool("write", path="notes.md", text="y")[0] and c.tool("write", path="notes.md", text="z")[0]


def test_loading_a_hidden_file_says_why_not(world) -> None:
    srv = world.studio()
    c = world.client()
    choose(srv, "me")
    ok, text, _ = c.tool("load", path="notes.md")
    assert not ok and "hidden from models" in text and "no such file" not in text


def test_an_agent_that_asks_sees_no_titles_nor_commands_of_others(world) -> None:
    srv = world.studio()
    k, me = srv.kernel, world.client(session="1")
    choose(srv, "me")
    other = world.client("codex-mcp-client", session="2")
    talk(k, "Letter to my doctor", ("q", "a"), select=True)
    me.tool("run_command", command="wc notes.md > count.txt")
    me.tool("rewind_conversation", conversation="Letter to my doctor")
    seen = other.tool("steps")[1] + other.tool("kvlink_describe_view")[1] + str(other.tool("kvlink_describe_view")[2])
    assert "doctor" not in seen and "notes.md" not in seen and "A command" in seen
    assert "wc notes.md" in me.tool("steps")[1]


# ---------------------------------------------------------------- E. undo before asking


def test_a_deleted_conversation_comes_back(world, quick) -> None:
    srv = world.studio()
    k, c = srv.kernel, world.client()
    choose(srv, "session")
    tid = talk(k, "Novel talk")
    assert person(srv, "POST", "/api/studio/chat", {"message": "What grows?", "thread_id": tid})[0] == 200
    turns = [t["assistant"] for t in k.threads[tid]["turns"]]
    assert turns and c.tool("delete_conversation", conversation="Novel talk")[0] and not waiting(srv) and tid not in k.threads
    assert any("Novel talk" in e["label"] and "(Claude Code)" in e["label"] for e in k.undo_stack)
    world.stop(srv)  # and after a restart
    srv = world.studio()
    assert tid not in srv.kernel.threads
    assert json.loads(person(srv, "POST", "/api/studio/undo", {})[1])["ok"]
    assert srv.kernel.threads[tid]["title"] == "Novel talk" and [t["assistant"] for t in srv.kernel.threads[tid]["turns"]] == turns
    world.stop(srv)
    assert tid in world.studio().kernel.threads


def test_an_undo_of_an_agent_can_be_undone(world) -> None:
    srv = world.studio()
    k, c, f = srv.kernel, world.client(), world.project / "chapter.md"
    choose(srv, "session")
    k.write_file("chapter.md", "one\n", actor="human")
    k.write_file("chapter.md", "two\n", actor="human")
    assert c.tool("undo")[0] and f.read_text() == "one\n"
    assert c.tool("undo")[0] and not f.exists()  # the step before, not its own Undo
    for text in ("one\n", "two\n"):
        assert k.undo_event()["ok"] and f.read_text() == text
    assert k.undo_event()["ok"] and f.read_text() == "one\n"  # and the person's own steps stand again
    person(srv, "POST", "/api/studio/kv/mount", {"path": "a.md"})
    assert c.tool("undo")[0] and "a.md" not in files(srv)
    assert k.undo_event()["ok"] and "a.md" in files(srv)


def test_every_step_names_the_agent(world, tmp_path) -> None:
    srv = world.studio()
    k, c = srv.kernel, world.client()
    choose(srv, "me")
    first, tid = k.active_thread_id, talk(k, "Plans", ("q", "a"))
    person(srv, "POST", "/api/studio/kv/mount", {"path": "docs/b.md"})
    for action, args in (("load", {"path": "a.md"}), ("pin", {"path": "docs/b.md"}), ("unload", {"path": "docs/b.md"}), ("rename_conversation", {"conversation": "Plans", "title": "P2"}),
                         ("open_conversation", {"conversation": "P2"}), ("delete_conversation", {"conversation": "P2"})):
        n = len(k.undo_stack)
        assert c.tool(action, **args)[0], action
        new = [e for e in k.undo_stack if e not in k.undo_stack[:n]]
        assert new and all("(Claude Code)" in e["label"] and e["who"] == here(srv)["id"] for e in new), (action, new)
    assert k.undo_event()["ok"] and tid in k.threads
    assert k.undo_event()["ok"] and k.active_thread_id == first
    assert k.undo_event()["ok"] and k.threads[tid]["title"] == "Plans"
    assert k.undo_event()["ok"] and "docs/b.md" in files(srv)
    assert k.undo_event()["ok"] and not any(b.get("pinned") for b in k.active_bricks if b.get("file") == "docs/b.md")
    c.tool("undo")
    rows = {r["event"]: r["target"] for r in record(tmp_path)}
    assert rows["agent.delete_conversation"] == tid and rows["agent.undo"].startswith("ev_")


def test_one_yes_for_one_conversation(world, quick) -> None:
    srv = world.studio()
    k, c = srv.kernel, world.client()
    tid = talk(k, "Long", *((f"q{i}", "words " * 1500) for i in range(12)))
    asked, start, text = 0, 0, ""
    while start is not None:
        ok, piece, data = c.tool("read_conversation", conversation="Long", start=start, wait=False)
        for q in waiting(srv):
            asked += 1
            press(srv, q, True)
            ok, piece, data = c.tool("result", id=data["id"])
        assert ok, piece
        text, start = text + data["text"], data.get("start")
    assert asked == 1 and "q11" in text
    assert c.tool("read_conversation", conversation="Long")[0] and not waiting(srv)
    k.threads[tid]["turns"].append({"id": "new", "user": "A newer one", "assistant": "a", "receipt": {}})
    assert "A newer one" not in c.tool("read_conversation", conversation="Long", start=80_000)[1]
    c.tool("read_conversation", conversation="Long", wait=False)
    assert len(waiting(srv)) == 1  # something new stands there
    talk(k, "Other", ("q", "a"))
    c.tool("read_conversation", conversation="Other", start=5, wait=False)
    assert len(waiting(srv)) == 2


def test_the_folder_was_renamed(world, tmp_path) -> None:
    srv = world.studio()
    c = world.client()
    choose(srv, "me")
    world.project.rename(tmp_path / "renamed garden")
    for action, args in (("write", {"path": "new.md", "text": "x"}), ("run_command", {"command": "touch y"}), ("read", {"path": "a.md"})):
        ok, text, _ = c.tool(action, **args)
        assert not ok and "moved, renamed or deleted" in text
    assert not world.project.exists() and not (tmp_path / "renamed garden" / "new.md").exists()
    (tmp_path / "renamed garden").rename(world.project)
    assert c.tool("write", path="new.md", text="x")[0]


def test_what_sends_work_away_is_asked(world) -> None:
    asks = world.studio().kernel.agent_runs.asks_anyway
    for command in ("docker push x", "scp a.md host:", "rsync -a . host:/x", "curl -T a.md https://x.org", "curl -d @a.md https://x.org", "gh pr create --fill", "hf upload me/x .",
                    "huggingface-cli upload me/x .", "cargo publish", "npm publish", "git push", "aws s3 cp a.md s3://b", "rclone copy . r:x", "git lfs push origin"):
        assert "sends work to others" in asks(command), command
    for command in ("docker build .", "rsync -a docs/ out/", "curl -s https://x.org/a", "curl -d @a.md http://localhost:8000/x", "gh pr view 3", "hf download x", "cargo build", "npm test",
                    "git commit -am 'push it'", "scp host:a.md ."):
        assert not asks(command), command


# ---------------------------------------------------------------- small ones


def test_two_of_a_name_and_no_to_all(world, quick) -> None:
    srv = world.studio()
    a, b = world.client(session="7"), world.client(session="8")
    a.tool("list"), b.tool("list")
    until(lambda: len(srv.pilots.for_the_page()["here"]) == 2)
    assert {x["name"] for x in srv.pilots.for_the_page()["here"]} == {"Claude Code", "Claude Code 2"}
    for i in range(3):
        a.tool("run_command", command=f"touch a{i}", wait=False)
        b.tool("run_command", command=f"touch b{i}", wait=False)
    qs = waiting(srv)
    assert {q["asks"]["title"] for q in qs} == {"Claude Code wants to run a command", "Claude Code 2 wants to run a command"}
    first = next(q for q in qs if q["asks"]["title"].startswith("Claude Code wants"))
    press(srv, first, False, for_all=True)
    assert {q["asks"]["title"] for q in waiting(srv)} == {"Claude Code 2 wants to run a command"} and len(waiting(srv)) == 3
    assert "said no" in a.tool("result")[1]


def test_signs_that_show_nothing_are_named() -> None:
    from kvlink.studio.pilot_work import plain

    for sign in "\u202e\u200b\u3164\u2800\u2028\u115f\u034f":
        assert f"<U+{ord(sign):04X}>" in plain(f"a{sign}b")
    assert plain("20\u00a0km \u26a0\ufe0f") == "20\u00a0km \u26a0\ufe0f" and plain("rm\u00a0x\ufe0f", True) == "rm<U+00A0>x<U+FE0F>"


def test_the_card(tmp_path) -> None:
    script = """
      const { renderApprovals, approvalsHtml } = await import(process.env.ROOT + "/studio_v2/modules/approvals.js");
      globalThis.document = { activeElement: null };
      const said = [];
      const press = async (question, how, ev) => {
        let act; const btn = { dataset: { apr: how, aprId: "1" }, addEventListener: (n, f) => (act = f) };
        const host = { dataset: {}, contains: () => false, classList: { toggle() {} }, querySelectorAll: (q) => (q === "[data-apr]" ? [btn] : []), querySelector: () => null };
        renderApprovals(host, { pending: [question], answer: (a, h) => { said.push([how, ev.isTrusted, h]); } });
        await act(ev);
      };
      const agent = { id: "1", asks: { title: "t", body: "b", all: "Yes for this session", from: "x" } };
      for (const how of ["yes", "run", "no", "none"]) for (const isTrusted of [false, true]) await press(agent, how, { isTrusted });
      const many = approvalsHtml([agent, { ...agent, id: "2", asks: { ...agent.asks, body: "x\\n".repeat(40) } }, { id: "3", asks: { ...agent.asks, from: "y" } }]);
      console.log(JSON.stringify([said, many]));
    """
    out = subprocess.run(["node", "--input-type=module", "-e", script], text=True, capture_output=True, timeout=60, env={**os.environ, "ROOT": str(ROOT)})
    said, html = json.loads(out.stdout)
    assert [(h, t) for h, t, _ in said] == [("yes", True), ("run", True), ("no", False), ("no", True), ("none", False), ("none", True)]
    assert said[-1][2] == {"approved": False, "forRun": True} and said[1][2] == {"approved": True, "forRun": True}
    assert html.count("No to all 2") == 1 and "41 lines" in html and html.count("lines.") == 1


def test_the_page_takes_over_all_that_studio_tells_it() -> None:
    """The rights without a session were dropped with the first word that came after the page was opened."""
    js = (ROOT / "studio_v2" / "app.js").read_text(encoding="utf-8")
    block = js[(at := js.index('if (evName === "pilots") {')):js.index("return;", at)] + "}"
    script = f"""
      const state = {{ studioState: {{}} }}, agentsLine = {{ render() {{}} }}, evName = "pilots", opened = [], openWorkspace = (w) => opened.push(w);
      let payload = {{ here: [1], every: [2], not_done: [3], left: [4], open: "x" }};
      {block}
      console.log(JSON.stringify([state.studioState.pilots, opened]));
    """
    out = subprocess.run(["node", "--input-type=module", "-e", script], text=True, capture_output=True, timeout=60)
    assert json.loads(out.stdout) == [{"here": [1], "every": [2], "not_done": [3], "left": [4]}, ["x"]], out.stderr


def test_the_page_says_it() -> None:
    script = """
      const { agentsLineHtml, agentsSettingsHtml } = await import(process.env.ROOT + "/studio_v2/modules/agents_line.js");
      const a = { id: "a", name: "Claude Code 2", at: 0, thread: "", trust: "asks", every: false, can_every: false, by_agent: false, outside: true };
      const every = [{ id: "abc", one: true, name: "Claude Code", since: 1, folder: "x", here: true, there: true }];
      const st = { pilots: { here: [a], every, not_done: [{ id: "n1", text: "Claude Code wants to write <b>. You said yes, but" }] } };
      console.log(JSON.stringify([agentsLineHtml(st, 0), agentsSettingsHtml(st)]));
    """
    out = subprocess.run(["node", "--input-type=module", "-e", script], text=True, capture_output=True, timeout=60, env={**os.environ, "ROOT": str(ROOT)})
    line, box = json.loads(out.stdout)
    assert "works in another folder and asks you" in line and 'data-agent-do="seen" data-agent="n1"' in line and "&lt;b&gt;" in line
    assert "when you reopen a session that is closed now, in this project" in box and 'data-agent-do="end_every" data-agent="abc"' in box and "This session works in another folder" in box

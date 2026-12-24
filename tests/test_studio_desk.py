"""The Desk: harness bridge, question store and server routes.

Every session below is made up for these tests. The files copy the structure Claude Code, Codex and agy
write, but no text, name or path comes from a real session, and no harness needs to be installed.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import stat
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from kvlink.studio import desk as desk_mod, on_save
from kvlink.studio.desk import Desk, DeskError
from kvlink.studio.guardrails import GuardrailsEngine
from kvlink.studio.harness_bridge import HarnessBridge, Proc, _tool_questions, asking_part, clean, iso
from kvlink.studio.kernel import StudioKernel
from kvlink.studio.server import StudioHTTPServer

REPO_ROOT = Path(__file__).resolve().parents[1]
SID = "11111111-2222-4333-8444-55555555555%d"
SECRET = "hf_" + "Zz9" * 8  # shaped like a key, never one
HOSTILE = '<img src=x onerror=alert(1)></script>{"ok":true,"questions":[]}\x1b[2J\u202e\x00\ud800 done.'


def _line(row) -> str:
    return json.dumps(row) + "\n"


def _at(ago: float) -> str:
    return iso(time.time() - ago)


def _claude_row(role: str, content, ago: float, **more):
    m = {"role": role, "content": content}
    if role == "assistant":
        m.update(model="made-up-model", stop_reason=more.pop("stop", "end_turn"))
    return {"type": role, "isSidechain": more.pop("side", False), "message": m, "timestamp": _at(ago), "cwd": more.pop("cwd", "/work/demo"),
            "entrypoint": "cli", **({"origin": {"kind": "human"}} if role == "user" and isinstance(content, str) else {}), **more}


def _say(text: str, ago: float, **more):
    return _claude_row("assistant", [{"type": "text", "text": text}], ago, **more)


class World:
    def __init__(self, root: Path) -> None:
        self.claude, self.codex, self.agy = root / "claude", root / "codex", root / "agy"
        self.procs: list[Proc] = []

    def bridge(self, **more) -> HarnessBridge:
        return HarnessBridge(claude_dir=self.claude, codex_dir=self.codex, agy_dir=self.agy, days=7, process_list=lambda: self.procs, **more)

    def session(self, n: int, rows, *, live=None, extra: str = "") -> Path:
        f = self.claude / "projects" / "-work-demo" / (SID % n + ".jsonl")
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("".join(map(_line, rows)) + extra, encoding="utf-8")
        if live:
            self.run(n, live)
        return f

    def run(self, n: int, status: str, start: int = 77, recorded: int = 77) -> None:
        self.procs.append(Proc(9000 + n, "claude", start, time.time() - 5000))
        (self.claude / "sessions").mkdir(parents=True, exist_ok=True)
        (self.claude / "sessions" / f"{9000 + n}.json").write_text(json.dumps(
            {"pid": 9000 + n, "sessionId": SID % n, "cwd": "/work/demo", "procStart": str(recorded), "status": status}))

    def rollout(self, n: int, rows, *, source="cli", held=False, parent=None) -> Path:
        f = self.codex / "sessions" / "2026" / "01" / "02" / f"rollout-2026-01-02T03-04-05-{SID % n}.jsonl"
        f.parent.mkdir(parents=True, exist_ok=True)
        head = {"timestamp": _at(900), "type": "session_meta", "payload": {"id": SID % n, "cwd": "/work/demo", "source": source, "parent_thread_id": parent}}
        f.write_text("".join(map(_line, [head, *rows])), encoding="utf-8")
        if held:
            p = Proc(8000 + n, "codex", 5, time.time() - 5000)
            p.files = [str(f)]
            self.procs.append(p)
        return f

    def conversations(self, rows) -> None:
        self.agy.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(self.agy / "conversation_summaries.db")
        con.execute("CREATE TABLE conversation_summaries (conversation_id text, title text, preview text, last_modified_time datetime, workspace_uris text,"
                    " status text, agent_name text, parent_conversation_id text, killed numeric, app_data_dir text)")
        for n, status, parent, rows_ in rows:
            con.execute("INSERT INTO conversation_summaries VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (SID % n, f"Talk {n}", "", _at(60).replace("T", " ").replace("Z", ".123456789+00:00"), '["file:///work/demo"]', status, "",
                         SID % parent if parent else "", 0, "antigravity-cli"))
            if rows_:
                log = self.agy / "brain" / (SID % n) / ".system_generated" / "logs"
                log.mkdir(parents=True)
                (log / "transcript.jsonl").write_text("".join(map(_line, rows_)))
        con.commit()
        con.close()

    def run_agy(self, n: int) -> None:
        p = Proc(7000 + n, "agy", 5, time.time() - 5000)
        p.files = [str(self.agy / "presence" / (SID % n + ".lock"))]
        self.procs.append(p)


@pytest.fixture
def world(tmp_path, monkeypatch) -> World:
    # pytest's own folder looks like a scratch folder to nobody but the sessions' cwd, which is /work/demo.
    for name in ("KVDECK_DESK_AGENT_LOG", "KVDECK_DESK_THREADS", "KVDECK_DESK_DAYS", "KVDECK_DESK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("KVDECK_DESK_DIR", str(tmp_path / "desk"))
    return World(tmp_path / "home")


def _by_id(snap):
    return {a["id"]: a for a in snap["agents"]}


# ---------------------------------------------------------------- text

def test_secrets_are_masked_and_ordinary_words_are_kept():
    for hidden, text in [
        (SECRET, f"use {SECRET} now"), ("abcd1234efgh", '"api_key": "abcd1234efgh"'), ("hunter2x", "run --password hunter2x"),
        ("pw12345", "https://me:pw12345@host/x"), ("abcdefghijklmnop", "Authorization: Bearer abcdefghijklmnop"),
        ("c2VjcmV0", "-----BEGIN PRIVATE KEY-----\nc2VjcmV0"), ("s3cr3tvalue", '{\\"token\\": \\"s3cr3tvalue\\"}'), ("abcdefgh", "GET /x?token=abcdefgh"),
    ]:
        assert hidden not in clean(text) and "[masked]" in clean(text)
    plain = "max_tokens: 262144, commit 6c1adc9f00aa, the password is changed"
    assert clean(plain) == plain
    assert SECRET[:12] not in clean("x " * 600 + SECRET, 1210)  # masked before it is cut


def test_hostile_text_is_cleaned_fast():
    out = clean(HOSTILE)
    assert not re.search("[\x00-\x08\x1b\u202e\ud800]", out)
    out.encode("utf-8")
    for nasty in ("a" * 60000, "token" * 12000, "a." * 30000, "http://" + "a:" * 30000, "-----BEGIN " + "A " * 29000, "eyJ" * 20000):
        began = time.perf_counter()
        clean(nasty)
        assert time.perf_counter() - began < 2


@pytest.mark.parametrize("text, asks", [
    ("Done. Which site should I use?", True),
    ("The plan is ready. I'm waiting for your go on it.", True),
    ("Nothing gets built until you answer the two questions.", True),
    ("Finished, all 12 tests pass.", False),
    ("Done. Let me know if you have any other questions.", False),
    ("It is still marked as waiting on you.", False),
    ("Fixed.\n```\nwhat = x ? y : z  # why?\n```", False),
    ('The page now says "Are you sure?" before it closes.', False),
    ("> which one?\nThat was your message, and it is handled.", False),
])
def test_asking_part(text, asks):
    assert bool(asking_part(text)) is asks


# ---------------------------------------------------------------- Claude Code

def test_claude_states_follow_the_process(world):
    talk = [_claude_row("user", "please tidy up", 100), _say("All tidy.", 90)]
    world.session(1, talk, live="idle")
    world.session(2, talk, live="busy")
    world.session(3, talk)
    world.session(4, [_claude_row("user", "go", 100), _say("Which one first?", 90)], live="idle")
    world.session(5, talk)
    world.run(5, "idle", start=78, recorded=77)  # the number now belongs to another process
    world.session(6, [_claude_row("user", "go", 100, cwd="/tmp/x"), _say("Which?", 90, cwd="/tmp/x")])
    snap = world.bridge().snapshot()
    got = {i: a["state"] for i, a in _by_id(snap).items()}
    assert [got.get("claude:" + SID % n) for n in range(1, 7)] == ["idle", "working", "ended", "waiting", "ended", None]
    assert [q["agent_id"] for q in snap["questions"]] == ["claude:" + SID % 4]
    q = snap["questions"][0]
    assert (q["source"], q["status"], q["kind"], q["answer"]) == ("found", "open", "direction", None)
    assert any("scratch" in o for o in snap["omissions"]) and any("could not be matched" in o for o in snap["omissions"])


def test_unmatched_process_makes_its_folder_unknown(world):
    world.session(1, [_claude_row("user", "go", 100), _say("Done.", 90)])
    p = Proc(9001, "claude", 1, time.time() - 5000)
    p.cwd = "/work/demo"
    world.procs.append(p)
    assert _by_id(world.bridge().snapshot())["claude:" + SID % 1]["state"] == "unknown"


def test_question_tool_plan_and_reply(world):
    ask = {"questions": [{"question": "Which site?", "options": [{"label": "Site A (Recommended)", "description": "Starts today"}, {"label": "Site B"}]}]}
    f = world.session(1, [_claude_row("user", "go", 100), _claude_row("assistant", [{"type": "tool_use", "id": "t1", "name": "AskUserQuestion", "input": ask}], 90, stop="tool_use")], live="busy")
    b = world.bridge()
    snap = b.snapshot()
    q = snap["questions"][0]
    assert q["text"] == "Which site?" and q["recommended"] == "1" and q["options"][0]["effect"] == "Starts today"
    assert snap["agents"][0]["state"] == "waiting"
    with open(f, "a") as fh:  # the operator answers in the terminal
        fh.write(_line(_claude_row("user", [{"type": "tool_result", "tool_use_id": "t1", "content": "Site A"}], 80)))
    assert b.snapshot()["questions"] == []


def test_plan_file_decisions_are_added(world):
    world.session(1, [_claude_row("user", "plan it", 100), _say("The plan is open. I'll start when you say go.", 90)], live="idle")
    d = world.claude / "plans" / (SID % 1 + "-drafts")
    d.mkdir(parents=True)
    (d / "plan.md").write_text("# Plan\nsteps\n## Your call\n1. Red or blue?\n## Later\nother\n")
    q = world.bridge().snapshot()["questions"][0]
    assert "1. Red or blue?" in q["text"] and "Later" not in q["text"] and q["evidence"][0]["path"].endswith("plan.md")


def test_question_stays_open_after_a_notification_and_closes_after_a_reply(world):
    rows = [_claude_row("user", "go", 100), _say("Shall I start with the red one?", 90),
            _claude_row("user", "<task-notification>ok</task-notification>", 80, origin={"kind": "task-notification"}), _say("That job finished.", 70)]
    f = world.session(1, rows, live="idle")
    b = world.bridge()
    first = b.snapshot()["questions"]
    assert len(first) == 1 and "red one" in first[0]["text"]
    assert b.snapshot()["questions"][0]["id"] == first[0]["id"]
    with open(f, "a") as fh:
        fh.write(_line(_claude_row("user", "yes <system-reminder>hidden rule?</system-reminder>", 60)) + _line(_say("Started.", 50)))
    snap = b.snapshot()
    assert snap["questions"] == []
    said = b.agent("claude:" + SID % 1)["messages"]
    assert [m["text"] for m in said][-2:] == ["yes", "Started."] and "hidden rule" not in json.dumps(said)
    assert "task-notification" not in json.dumps(said)


def test_growing_file_and_unfinished_last_line(world):
    half = _line(_say("Second.", 50))
    f = world.session(1, [_claude_row("user", "go", 100), _say("First.", 90)], live="idle", extra=half[:40])
    b = world.bridge()
    assert b.snapshot()["agents"][0]["last_text"] == "First."
    with open(f, "a") as fh:
        fh.write(half[40:] + "{broken\n[1,2]\n" + _line({"type": "assistant", "message": "odd"}))
    assert b.snapshot()["agents"][0]["last_text"] == "Second."
    f.write_text(_line(_say("Replaced.", 10)))  # shorter than before
    assert b.snapshot()["agents"][0]["last_text"] == "Replaced."


def test_large_file_is_read_from_its_end(world, monkeypatch):
    filler = _line({"type": "attachment", "attachment": {"type": "x", "text": "y" * 5000}, "timestamp": _at(95)}) * 1500  # about 7.5 MB
    f = world.session(1, [_claude_row("user", "go", 100)])
    with open(f, "a") as fh:
        fh.write(filler + _line(_claude_row("user", "go on", 92)) + _line(_say("The end.", 90)))
    b = world.bridge()
    assert b.snapshot()["agents"][0]["last_text"] == "The end."
    assert b.agent("claude:" + SID % 1)["cut"] is True
    monkeypatch.setattr("builtins.open", lambda *a, **k: pytest.fail("an unchanged file was opened again") if str(a[0]).endswith(".jsonl") else open_(*a, **k))
    b.snapshot()


open_ = open


def test_hostile_session_text_stays_text(world):
    world.session(1, [_claude_row("user", "go", 100), _say(HOSTILE + f" key {SECRET}. Continue?", 90)], live="idle")
    b = world.bridge()
    raw = json.dumps([b.snapshot(), b.agent("claude:" + SID % 1)], ensure_ascii=False)
    raw.encode("utf-8")
    assert SECRET not in raw and "\x1b" not in raw and "\u202e" not in raw
    assert "<img src=x" in raw  # not altered into something else: the page must escape it
    assert len(json.loads(raw)[0]["questions"]) == 1


def test_helpers_have_a_parent(world):
    world.session(1, [_claude_row("user", "go", 100), _say("Working.", 90, stop="tool_use")], live="busy")
    d = world.claude / "projects" / "-work-demo" / (SID % 1) / "subagents"
    d.mkdir(parents=True)
    side = {"side": True}
    for name, stop, text in (("aa", "tool_use", "Looking."), ("bb", "end_turn", "Which one?")):
        (d / f"agent-{name}.jsonl").write_text(_line(_claude_row("user", "look", 60, **side)) + _line(_say(text, 50, stop=stop, **side)))
        (d / f"agent-{name}.meta.json").write_text(json.dumps({"description": f"Helper {name}"}))
    snap = world.bridge().snapshot()
    got = _by_id(snap)
    parent = "claude:" + SID % 1
    assert (got[parent + "/aa"]["state"], got[parent + "/bb"]["state"]) == ("working", "ended")
    assert got[parent + "/aa"]["parent_id"] == parent and got[parent + "/aa"]["title"] == "Helper aa"
    assert snap["questions"] == []  # a helper's question goes to its parent


# ---------------------------------------------------------------- Codex and agy

def _codex(kind: str, sub: str, ago: float, **p):
    return {"timestamp": _at(ago), "type": kind, "payload": {"type": sub, **p}}


def test_codex_states_and_async_question(world):
    user = _codex("event_msg", "item_completed", 80, item={"type": "UserMessage", "content": [{"type": "text", "text": "go"}]})
    ask = _codex("response_item", "function_call", 70, name="request_user_input_async", call_id="c",
                 arguments=json.dumps({"questions": [{"title": "Use it everywhere?", "options": ["Yes", "Only here"]}]}))
    end = _codex("event_msg", "task_complete", 60, last_agent_message="Finished.")
    start = _codex("event_msg", "task_started", 90)
    f = world.rollout(1, [start, user, ask, end], held=True)
    world.rollout(2, [start, user], held=True)
    world.rollout(3, [start, user, end])
    world.rollout(4, [start, user, end], source={"subagent": {"other": "guardian"}}, held=True)
    b = world.bridge()
    snap = b.snapshot()
    got = {i: a["state"] for i, a in _by_id(snap).items()}
    assert got == {"codex:" + SID % 1: "waiting", "codex:" + SID % 2: "working", "codex:" + SID % 3: "ended"}
    assert [o["label"] for o in snap["questions"][0]["options"]] == ["Yes", "Only here"]
    with open(f, "a") as fh:
        fh.write(_line({**user, "timestamp": _at(5)}) + _line({**end, "timestamp": _at(1)}))
    snap = b.snapshot()
    assert snap["questions"] == [] and _by_id(snap)["codex:" + SID % 1]["state"] == "idle"


def test_agy_states(world):
    user = {"type": "USER_INPUT", "created_at": _at(90), "content": "<USER_REQUEST>\nmake it\n</USER_REQUEST><EXTRA>hidden</EXTRA>"}
    end = {"type": "PLANNER_RESPONSE", "created_at": _at(80), "model": "made-up", "content": "Red or blue?"}
    call = {"type": "PLANNER_RESPONSE", "created_at": _at(80), "tool_calls": [{"name": "run_command", "args": {"toolSummary": '"Checking"'}}]}
    world.conversations([(1, "CASCADE_RUN_STATUS_IDLE", 0, [user, end]), (2, "CASCADE_RUN_STATUS_RUNNING", 0, [user, call]),
                         (3, "CASCADE_RUN_STATUS_RUNNING", 2, [user, call]), (4, "CASCADE_RUN_STATUS_IDLE", 0, None)])
    world.run_agy(1)
    world.run_agy(2)
    b = world.bridge()
    snap = b.snapshot()
    got = _by_id(snap)
    assert [got["agy:" + SID % n]["state"] for n in range(1, 5)] == ["waiting", "working", "working", "ended"]
    assert got["agy:" + SID % 2]["doing"] == "Checking" and got["agy:" + SID % 3]["parent_id"] == "agy:" + SID % 2
    assert "hidden" not in json.dumps(b.agent("agy:" + SID % 1)) and any("binary" in o for o in snap["omissions"])


def test_missing_folders_and_no_proc_are_said(world):
    snap = world.bridge().snapshot()
    assert snap["agents"] == [] and sum("not found" in o for o in snap["omissions"]) == 3
    world.session(1, [_claude_row("user", "go", 100), _say("Done.", 90)])
    b = HarnessBridge(claude_dir=world.claude, codex_dir=world.codex, agy_dir=world.agy, process_list=lambda: None)
    assert b.snapshot()["agents"][0]["state"] == "unknown"


def test_agent_ids_cannot_name_files(world):
    world.session(1, [_say("Done.", 90)])
    b = world.bridge()
    for bad in ("claude:../../etc/passwd", "/etc/passwd", "", "claude:" + SID % 9):
        assert b.agent(bad) is None


# ---------------------------------------------------------------- the store

def test_store_is_private_and_answers_once(world):
    d = Desk()
    one = d.ask("Red or blue?", options=[{"id": "r", "label": "Red"}, {"id": "b", "label": "Blue"}], recommended="r")
    two = d.ask("Big or small?", options=[{"id": "big", "label": "Big"}])
    assert stat.S_IMODE(os.stat(d.dir).st_mode) == 0o700
    assert {stat.S_IMODE(p.stat().st_mode) for p in d.dir.iterdir()} == {0o600}
    with pytest.raises(DeskError) as e:
        d.answer(two["id"], "r")  # an option of the other question
    assert e.value.code == "NO_SUCH_OPTION"
    assert d.answer(one["id"], "b", "sky")["answer"]["option_id"] == "b"
    assert d.question(two["id"])["status"] == "open"
    with pytest.raises(DeskError) as e:
        d.answer(one["id"], "r")
    assert e.value.status == 409 and d.question(one["id"])["answer"]["option_id"] == "b"
    with pytest.raises(DeskError) as e:
        d.answer("found-abc", None, "yes")
    assert e.value.code == "ANSWER_IN_TERMINAL"
    d.withdraw(two["id"])
    with pytest.raises(DeskError):
        d.answer(two["id"], "big")


def test_approval_is_refused_and_secrets_never_stored(world):
    d = Desk()
    q = d.ask(f"May I push with {SECRET}?", kind="approval")
    with pytest.raises(DeskError) as e:
        d.answer(q["id"], None, "yes")
    assert e.value.status == 403 and SECRET not in d.file.read_text()


def test_broken_store_is_not_overwritten(world):
    d = Desk()
    d.ask("One?")
    d.file.write_text("{half")
    with pytest.raises(DeskError):
        d.ask("Two?")
    assert d.file.read_text() == "{half"
    assert any("Desk store" in o for o in desk_mod.snapshot(world.bridge(), d)["omissions"])


def test_many_writers_lose_nothing(world):
    ts = [threading.Thread(target=lambda n=n: Desk().ask(f"Question {n}?")) for n in range(16)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(Desk().read()["questions"]) == 16


def test_thread_file_times_follow_each_threads_own_words(world, tmp_path, monkeypatch):
    f = tmp_path / "threads.json"
    rows = [{"id": "a", "title": "A", "state": "moving"}, {"id": "b", "title": "B", "state": "parked", "agent_ids": ["claude:" + SID % 1]}]
    f.write_text(json.dumps({"threads": rows}))
    os.utime(f, (1_700_000_000, 1_700_000_000))
    monkeypatch.setenv("KVDECK_DESK_THREADS", str(f))
    world.session(1, [_say("Done.", 90)])
    d, b = Desk(), world.bridge()
    snap = desk_mod.snapshot(b, d)
    assert {t["updated_utc"] for t in snap["threads"]} == {iso(1_700_000_000)} and snap["agents"][0]["thread_id"] == "b"
    rows[0]["title"] = "A2"
    f.write_text(json.dumps({"threads": rows}))
    os.utime(f, (1_700_009_000, 1_700_009_000))
    times = {t["id"]: t["updated_utc"] for t in desk_mod.snapshot(b, d)["threads"]}
    assert times == {"a": iso(1_700_009_000), "b": iso(1_700_000_000)}
    d.thread("b", state="done", next_step="none")
    assert {t["id"]: t["state"] for t in d.threads([])} == {"a": "moving", "b": "done"}
    monkeypatch.setenv("KVDECK_DESK_THREADS", str(tmp_path / "gone.json"))
    assert any("not found" in o for o in desk_mod.snapshot(b, d)["omissions"])


def test_command_waits_for_the_answer(world):
    def run(*a, **k):
        return subprocess.Popen([sys.executable, "-m", "kvlink.studio.desk", *a], cwd=REPO_ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **k)
    p = run("ask", "Red or blue?", "--option", "r|Red|Bright", "--option", "b|Blue", "--recommend", "r", "--wait")
    qid = p.stdout.readline().strip()
    assert re.fullmatch(r"q-[0-9a-f]{12}", qid) and p.poll() is None
    Desk().answer(qid, "b", "like the sky")
    out, _ = p.communicate(timeout=20)
    assert p.returncode == 0 and qid in out and "Red or blue?" in out and "[b] Blue like the sky" in out and "not permission" in out
    slow = Desk().ask("Later?")
    w = run("wait", slow["id"], "--timeout", "0.2")
    w.communicate(timeout=20)
    assert w.returncode == 3


# ---------------------------------------------------------------- the server

def _http(url, *, token=None, body=None, **headers):
    if token:
        headers["X-Studio-Human-Token"] = token
    if body is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


@pytest.fixture
def served(world, tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(world.claude))
    monkeypatch.setenv("CODEX_HOME", str(world.codex))
    monkeypatch.setenv("KVDECK_DESK_AGY_DIR", str(world.agy))
    world.session(1, [_claude_row("user", "go", 100), _say("Done.", 90)])
    ws = tmp_path / "ws"
    ws.mkdir()
    guard = GuardrailsEngine(workspace_root=ws, audit_path=tmp_path / "audit.jsonl")
    kernel = StudioKernel(workspace_root=ws, guardrails=guard, state_dir=tmp_path / "state", studio_ui_dir=REPO_ROOT / "studio", auto_persist=False)
    srv = StudioHTTPServer(("127.0.0.1", 0), kernel, chimera_mode="loopback_echo")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/api/desk/", guard.human_token
    srv.shutdown()
    srv.server_close()


def test_routes_need_a_person_and_the_setting(served, monkeypatch):
    base, token = served
    code, r = _http(base + "snapshot", token=token)
    assert code == 503 and r["code"] == "DESK_OFF" and "KVDECK_DESK=1" in r["error"] and "agents" not in r
    monkeypatch.setenv("KVDECK_DESK", "1")
    q = Desk().ask("Red or blue?", options=[{"id": "r", "label": "Red"}])
    for path in ("snapshot", "agent?id=claude:" + SID % 1):
        assert _http(base + path)[0] == 403
        assert _http(base + path, token="wrong")[0] == 403
        assert _http(base + path + ("&" if "?" in path else "?") + "actor=agent", token=token)[0] == 403
        assert _http(base + path, token=token, Origin="https://elsewhere.example")[0] == 403
        assert _http(base + path, token=token)[0] == 200
    answer = {"id": q["id"], "option_id": "r"}
    assert _http(base + "answer", body=answer)[0] == 403
    assert _http(base + "answer", token=token, body={**answer, "actor": "agent"})[0] == 403
    assert _http(base + "answer?actor=human", token=token, body={**answer, "actor": "agent"})[0] == 403
    assert Desk().question(q["id"])["status"] == "open"
    code, r = _http(base + "answer", token=token, body=answer)
    assert code == 200 and r["question"]["answer"]["option_id"] == "r"
    assert _http(base + "answer", token=token, body=answer)[0] == 409


def test_snapshot_shape_and_refused_approval(served, monkeypatch):
    base, token = served
    monkeypatch.setenv("KVDECK_DESK", "1")
    q = Desk().ask("May I push?", kind="approval")
    code, r = _http(base + "answer", token=token, body={"id": q["id"], "text": "yes"})
    assert (code, r["code"]) == (403, "APPROVAL_NOT_HERE")
    code, snap = _http(base + "snapshot", token=token)
    assert code == 200 and set(snap) == {"ok", "observed_utc", "questions", "threads", "agents", "omissions"}
    assert set(snap["questions"][0]) == {"id", "thread_id", "agent_id", "asked_utc", "text", "options", "recommended", "why", "blocks", "kind",
                                         "evidence", "status", "answer", "source"}
    assert set(snap["agents"][0]) == {"id", "harness", "session_id", "parent_id", "title", "folder", "state", "doing", "last_text", "last_utc",
                                      "thread_id", "model", "listening", "unread", "talking"}
    assert _http(base + "agent?id=claude:nobody", token=token)[0] == 404
    assert _http(base + "answer", token=token, body={"id": ["x"], "text": 5})[0] == 400
    assert _tool_questions("x", 1.0, {"questions": ["bad", {"question": "ok?", "options": "no"}]})[0]["text"] == "ok?"


# ---------------------------------------------------------------- names, threads and the change event

def _log_db(path: Path, name: str, pid: int, start: int) -> None:
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE agents(name TEXT, tool TEXT, pid INTEGER, pid_start INTEGER, cwd TEXT, doing TEXT, last_seen TEXT, left_at TEXT, first_seen TEXT)")
    con.execute("INSERT INTO agents VALUES (?,?,?,?,?,?,?,NULL,?)", ("its-helper", "claude", pid, start, "/work/demo", "sanding", _at(5), _at(20)))
    con.execute("INSERT INTO agents VALUES (?,?,?,?,?,?,?,NULL,?)", (name, "claude", pid, start, "/work/demo", "painting", _at(10), _at(90)))
    con.execute("INSERT INTO agents VALUES ('elsewhere','script',NULL,NULL,'/work/x','counting',?,NULL,?)", (_at(10), _at(90)))
    con.commit()
    con.close()


def test_titles(world, tmp_path):
    label = {"type": "ai-title", "aiTitle": "Image #8 attachment"}
    first = _claude_row("user", "[Image #8] paint the fence green", 100)
    world.session(1, [first, _say("Done.", 90), label])
    world.session(2, [first, _say("Done.", 90), {"type": "ai-title", "aiTitle": "Fence colours"}])
    world.session(3, [_claude_row("user", "[Image #1]", 100), _say("Nice.", 90)])
    world.session(4, [first, _say("Done.", 90), label], live="idle")
    _log_db(tmp_path / "log.db", "painter", 9004, 77)
    snap = world.bridge(agent_log=tmp_path / "log.db").snapshot()
    got = {i: a["title"] for i, a in _by_id(snap).items()}
    assert [got["claude:" + SID % n] for n in range(1, 5)] == ["demo: paint the fence green", "Fence colours", "demo", "painter"]
    assert got["log:elsewhere"] == "elsewhere" and "log:its-helper" not in got
    assert any("its-helper" in o and "painter" in o for o in snap["omissions"])


def test_threads_find_their_agents_by_name(world, tmp_path, monkeypatch):
    for n in (1, 2):
        world.session(n, [_claude_row("user", "go", 100), _say("Busy.", 90, stop="tool_use")], live="busy")
        d = world.claude / "projects" / "-work-demo" / (SID % n) / "subagents"
        d.mkdir(parents=True)
        for h in ("aa", "bb"):
            (d / f"agent-{h}.jsonl").write_text(_line(_say("Hm.", 50, stop="tool_use", side=True)))
            (d / f"agent-{h}.meta.json").write_text(json.dumps({"description": f"Helper {n}{h}"}))
    _log_db(tmp_path / "log.db", "painter", 9001, 77)
    f = tmp_path / "threads.json"
    f.write_text(json.dumps({"threads": [{"id": "x", "title": "X", "agents": ["painter", "nobody"]}, {"id": "y", "title": "Y", "agents": ["Helper 1bb", "claude:" + SID % 2]},
                                         {"id": "z", "title": "Z", "agent_ids": ["claude:" + SID % 2]}]}))
    monkeypatch.setenv("KVDECK_DESK_THREADS", str(f))
    snap = desk_mod.snapshot(world.bridge(agent_log=tmp_path / "log.db"), Desk())
    one, two = "claude:" + SID % 1, "claude:" + SID % 2
    assert {t["id"]: t["agent_ids"] for t in snap["threads"]} == {"x": [one], "y": [one + "/bb", two], "z": [two]}
    got = {i: a["thread_id"] for i, a in _by_id(snap).items()}
    assert (got[one], got[one + "/aa"], got[one + "/bb"]) == ("x", "x", "y")
    assert got[two] == "y" and got[two + "/aa"] is None  # its parent has two threads
    assert any("nobody" in o and "Thread x" in o for o in snap["omissions"])


def _events(base: str, query: str, out: list, stop: threading.Event):
    with urllib.request.urlopen(base.replace("desk/", "studio/events") + query, timeout=20) as r:
        name = ""
        while not stop.is_set():
            line = r.readline().decode()
            if line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:") and name == "desk_changed":
                out.append((time.monotonic(), line[5:]))


def _until(test, seconds=8.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if test():
            return True
        time.sleep(0.02)
    return False


needs_inotify = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="file notifications here are Linux inotify")


@needs_inotify
def test_change_event_reaches_people_only_and_joins_bursts(served, world, monkeypatch):
    base, token = served
    monkeypatch.setenv("KVDECK_DESK", "1")
    monkeypatch.setattr(desk_mod.Watcher, "REST_S", 0.6)
    human, agent, stop = [], [], threading.Event()
    for query, out in ((f"?token={token}", human), ("", agent)):
        threading.Thread(target=lambda q=query, o=out: pytest.raises(Exception, _events, base, q, o, stop), daemon=True).start()
    assert _until(lambda: len(human) == 1)  # ready
    began = time.monotonic()
    Desk().ask(f"Secret plan with {SECRET}?")
    assert _until(lambda: len(human) == 2) and human[1][0] - began < 3
    assert set(json.loads(human[1][1])) == {"changed_utc"}
    f = world.claude / "projects" / "-work-demo" / (SID % 1 + ".jsonl")
    for n in range(300):  # a busy session whose state stays the same
        with open(f, "a") as fh:
            fh.write(_line(_say(f"Step {n}.", 5)))
    time.sleep(1.5)
    assert len(human) == 2
    with open(f, "a") as fh:
        fh.write(_line({"type": "custom-title", "customTitle": "New name"}))
    assert _until(lambda: len(human) == 3)
    assert agent == []
    stop.set()


@needs_inotify
@pytest.mark.parametrize("full", [False, True])
def test_notices_name_the_changed_file(tmp_path, monkeypatch, full):
    if full:  # as if this account had used up its inotify handles
        real = on_save.ctypes.CDLL(None, use_errno=True)
        real.inotify_init1 = lambda flags: -1
        monkeypatch.setattr(on_save.ctypes, "CDLL", lambda *a, **k: real)
    n = desk_mod.Notices()
    if n.fd < 0 or not n.add(str(tmp_path)):
        pytest.skip("this system gives no such notifications here")
    try:
        assert n._fan or not full
        assert n.read() == []
        (tmp_path / "one.json").write_text("1")
        os.replace(tmp_path / "one.json", tmp_path / "two.json")
        (tmp_path / "inner").mkdir()
        got = n.read()
        assert {"one.json", "two.json", "inner"} <= {name for _, name in got}
        assert all(bool(what & n.FOLDER) == (name == "inner") for what, name in got)
        n.drop(str(tmp_path))
        (tmp_path / "three.json").write_text("1")
        assert "three.json" not in {name for _, name in n.read()}
    finally:
        n.close()


@needs_inotify
def test_watcher_sleeps_when_nobody_listens(world, monkeypatch):
    import queue
    api, q = desk_mod.DeskApi(), queue.Queue()
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(world.claude))
    api.listen(q)
    assert api._watcher is None  # the Desk is off
    monkeypatch.setenv("KVDECK_DESK", "1")
    api.listen(q)
    assert q.get(timeout=8)[0] == "desk_changed"
    mine = [t for t in threading.enumerate() if t.name == "kvdeck-desk-watch"][-1]
    running = mine.is_alive
    assert running()
    api.leave(q)
    assert _until(lambda: not running())
    Desk().ask("Anyone?")
    assert q.empty()
    api.listen(q)
    assert q.get(timeout=8)[0] == "desk_changed"
    api.leave(q)


def test_the_page_listens_for_the_event():
    assert '"desk_changed"' in (REPO_ROOT / "studio_v2" / "modules" / "api_client.js").read_text(encoding="utf-8")


# ---------------------------------------------------------------- the operator writes to a session

def test_a_message_wakes_the_session_once(world):
    me = "claude:" + SID % 1
    desk = Desk()
    assert not desk.listening(me)
    p = subprocess.Popen([sys.executable, "-m", "kvlink.studio.desk", "listen", "--agent", me], cwd=REPO_ROOT, text=True, stdout=subprocess.PIPE)
    assert _until(lambda: desk.listening(me))
    desk.say("claude:" + SID % 2, "for somebody else")
    time.sleep(0.3)
    assert p.poll() is None
    desk.say(me, "Try the blue one\nfirst")
    out, _ = p.communicate(timeout=20)
    assert p.returncode == 0 and "Try the blue one\nfirst" in out and "somebody else" not in out and "not permission" in out
    assert not desk.listening(me) and desk.hear(me) == [] and desk.said(me)[0]["read_utc"]
    desk.say(me, "sent while it was away")
    assert [m["text"] for m in desk.listen(me, 5)] == ["sent while it was away"]
    p = subprocess.Popen([sys.executable, "-m", "kvlink.studio.desk", "listen", "--agent", me], cwd=REPO_ROOT)
    assert _until(lambda: desk.listening(me))
    p.kill()
    p.wait()
    assert not desk.listening(me)


def test_message_limits(world):
    desk = Desk()
    for text in ("", "   ", 5, "x" * 4001):
        with pytest.raises(desk_mod.DeskError):
            desk.say("claude:x", text)
    assert SECRET not in desk.say("claude:x", f"use {SECRET}")["text"]
    for _ in range(desk_mod.MAX_UNREAD - 1):
        desk.say("claude:x", "hello")
    with pytest.raises(desk_mod.DeskError):
        desk.say("claude:x", "one too many")


def test_only_a_person_can_write_and_only_to_an_open_session(served, world, monkeypatch):
    base, token = served
    monkeypatch.setenv("KVDECK_DESK", "1")
    monkeypatch.setattr(desk_mod.HarnessBridge, "__init__", _bridge_with(world, desk_mod.HarnessBridge.__init__))
    world.session(2, [_claude_row("user", "go", 100), _say("Ready.", 90)], live="idle")
    me, body = "claude:" + SID % 2, {"agent_id": "claude:" + SID % 2, "text": "Hello there"}
    assert _http(base + "say", body=body)[0] == 403
    assert _http(base + "say", token=token, body={**body, "actor": "agent"})[0] == 403
    assert _http(base + "say", token=token, body={**body, "agent_id": "claude:nobody"})[0] == 404
    code, r = _http(base + "say", token=token, body={**body, "agent_id": "claude:" + SID % 1})
    assert code == 409 and r["code"] == "SESSION_CLOSED"
    assert _http(base + "say", token=token, body=body)[0] == 200
    r = _http(base + "agent?id=" + me, token=token)[1]
    assert [(m["text"], m["read_utc"]) for m in r["said"]] == [("Hello there", None)]
    a = _by_id(_http(base + "snapshot", token=token)[1])[me]
    assert (a["unread"], a["talking"], a["listening"]) == (1, True, False)


def _bridge_with(world, real):
    return lambda self, **more: real(self, **{"process_list": lambda: world.procs, **more})

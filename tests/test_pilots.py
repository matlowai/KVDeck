"""An agent uses the running Studio: a real stdio client, the real connector in a process of its own, a real Studio, a pretended model.

CPU only.
"""
from __future__ import annotations

import contextlib
import http.client
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

import kvlink
from kvlink.studio import adapters, pilot_actions, pilots, server
from kvlink.studio.mcp_connector import ADDRESS, NAME, PASS, WHO, notices_folder
from kvlink.studio.pilot_actions import PERSON, Party, may
from kvlink.studio.started_by import MARKS

from test_brick_fronts import FrontAdapter

ROOT = Path(kvlink.__file__).resolve().parents[1]
SECRET = "HUNTER-TWO"
LONG = "".join(f"line {i} of a long file\n" for i in range(9000))


class Model(FrontAdapter):
    supports_kv_bricks = False

    def __init__(self) -> None:
        super().__init__()
        self.asked, self.go, self.slow, self.closed = [], threading.Event(), False, threading.Event()

    def health(self, *a, **kw):
        return {"live": True, "reachable": True, "online": True, "ok": True, "model_id": "small-one"}

    def stream_completion(self, *a, **kw):
        self.asked.append(json.dumps(kw.get("messages"), ensure_ascii=False))
        yield {"type": "think", "delta": "hm", "tokens": 1}
        yield {"type": "content", "delta": "The ash "}
        try:
            while self.slow and not self.go.wait(0.05):
                yield {"type": "think", "delta": ".", "tokens": 1}
            yield {"type": "content", "delta": f"grows. {len(self.asked)}"}
            yield {"type": "done", "finish_reason": "stop"}
        finally:
            self.closed.set()


class Client:
    """Speaks MCP as an agent does: one JSON object a line."""

    def __init__(self, cwd: Path, name: str = "claude-code", session: str = "", args: tuple = (), by: tuple = (), **marks: str) -> None:
        """`by`: the programs that start the connector, `marks`: what stands in their environment."""
        env = {**{k: v for k, v in os.environ.items() if k not in (*MARKS, "CLAUDE_CODE_SESSION_ID")}, "PYTHONPATH": str(ROOT),
               "SESSION_TO_SET" if by else "CLAUDE_CODE_SESSION_ID": session, **marks}  # an agent sets it itself for what it starts
        self.p = subprocess.Popen([*by, sys.executable, "-m", "kvlink.os_core.cli", "mcp", *args], cwd=cwd, env=env, text=True,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.lines: queue.Queue = queue.Queue()
        self.others: list[dict] = []
        threading.Thread(target=lambda: [self.lines.put(json.loads(x)) for x in self.p.stdout], daemon=True).start()
        self.n = 0
        self.hello = self.ask("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": name, "version": "1"}})
        self.send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def send(self, message: dict) -> None:
        self.p.stdin.write(json.dumps(message) + "\n")
        self.p.stdin.flush()

    def start(self, method: str, params: dict) -> int:
        self.n += 1
        self.send({"jsonrpc": "2.0", "id": self.n, "method": method, "params": params})
        return self.n

    def get(self, rid: int, timeout: float = 20) -> dict:
        end = time.monotonic() + timeout
        for o in self.others:
            if o.get("id") == rid:
                self.others.remove(o)
                return o
        while True:
            m = self.lines.get(timeout=max(0.01, end - time.monotonic()))
            if m.get("id") == rid:
                return m
            self.others.append(m)

    def ask(self, method: str, params: dict) -> dict:
        return self.get(self.start(method, params))

    def tool(self, tool: str, **arguments) -> tuple[bool, str, dict]:
        r = self.ask("tools/call", {"name": tool, "arguments": arguments})["result"]
        return not r["isError"], r["content"][0]["text"], r.get("structuredContent") or {}

    def close(self) -> None:
        self.p.stdin.close()
        self.p.wait(10)


def until(what, seconds: float = 10) -> None:
    end = time.monotonic() + seconds
    while not what():
        assert time.monotonic() < end, "it did not happen"
        time.sleep(0.02)


@pytest.fixture()
def world(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(adapters, "_nvidia_smi_gpu0", lambda: {
        "gpu_index": 0, "name": None, "used_mib": None, "total_mib": None, "util_pct": None, "provenance": "unavailable", "error": ""})
    made: list = []

    class World:
        project = tmp_path / "ash garden"

        def studio(self, model=None, project: Path | None = None):
            p = project or self.project
            srv = server.create_server(port=0, workspace=p, adapter_override=model or Model(), state_dir=tmp_path / f"state-{p.name}",
                                       audit_path=tmp_path / "audit.jsonl", floor_path=tmp_path / "floor.json")
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            srv.pilots.leave_note("127.0.0.1", srv.server_address[1])
            made.append(srv)
            return srv

        def client(self, *a, cwd: Path | None = None, **kw) -> Client:
            c = Client(cwd or self.project, *a, **kw)
            made.append(c)
            return c

        def stop(self, srv) -> None:
            srv.shutdown()
            srv.kernel.close()
            srv.server_close()
            made.remove(srv)

    w = World()
    (w.project / "docs").mkdir(parents=True)
    (w.project / "a.md").write_text("# Ash\n\nThe ash grows by the river.\n" * 40)
    (w.project / "docs" / "b.md").write_text("# Birch\n\nThe birch grows on the hill.\n" * 40)
    (w.project / "long.md").write_text(LONG)
    (w.project / ".env").write_text(f"PASSWORD={SECRET}\n")
    (w.project / "notes.md").write_text(f"---\ntags: [private]\n---\nThe door opens with {SECRET}.\n")
    yield w
    for x in reversed(made):
        if isinstance(x, Client):
            with contextlib.suppress(OSError):
                x.p.stdin.close()  # the connector ends with it, also if it is not our own child
            x.p.kill()
        else:
            x.shutdown()
            x.kernel.close()
            x.server_close()


def http_call(srv, method: str, path: str, body=None, **headers):
    c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=20)
    c.request(method, path, None if body is None else json.dumps(body), {"Content-Type": "application/json", **{k.replace("_", "-"): v for k, v in headers.items()}})
    r = c.getresponse()
    return r.status, r.read().decode("utf-8", "replace")


def person(srv, method: str, path: str, body=None):
    return http_call(srv, method, path, body, X_Studio_Human_Token=srv.kernel.guardrails.human_token)


def hide(k, name: str) -> None:
    k.update_guardrails_policy({"rules": [{"pattern": name, "mode": "deny"}]}, headers={
        "X-Studio-Human-Token": k.guardrails.human_token, "Content-Type": "application/json", "Host": "127.0.0.1"}, actor="human")
    assert not k.model_may_see(name)


def files(srv) -> list[str]:
    return [b["file"] for b in srv.kernel.active_bricks if b.get("file")]


# ---------------------------------------------------------------- the protocol and the connector


def test_protocol_notifications_and_versions(world) -> None:
    c = world.client()
    assert c.hello["result"]["protocolVersion"] == "2025-06-18"
    assert [t["name"] for t in c.ask("tools/list", {})["result"]["tools"]] == [a["name"] for a in pilot_actions.ACTIONS]
    c.send({"jsonrpc": "2.0", "method": "notifications/something", "params": {}})
    c.send({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 99}})
    assert c.ask("ping", {})["result"] == {}
    assert c.ask("nonsense", {})["error"]["code"] == -32601
    assert not c.others, "a notification was answered"
    new = {"_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28", "io.modelcontextprotocol/clientInfo": {"name": "codex-mcp-client"}}}
    found = c.ask("server/discover", new)["result"]
    assert found["supportedVersions"] == ["2026-07-28"] and found["resultType"] == "complete" and "ttlMs" in found
    assert c.ask("tools/list", {"_meta": {"io.modelcontextprotocol/protocolVersion": "2031-01-01"}})["error"]["code"] == -32022
    c.p.stdin.write("this is no JSON\n")
    c.p.stdin.flush()
    assert c.ask("ping", {})["result"] == {}


def test_not_running_then_started(world) -> None:
    c = world.client()
    ok, text, _ = c.tool("list")
    assert not ok and "KVDeck is not running" in text and "kvlink-studio --workspace" in text
    world.studio()
    ok, text, _ = c.tool("list")
    assert ok and "Nothing is loaded" in text and world.project.name in text


def test_restart_in_between_and_in_the_middle(world) -> None:
    srv = world.studio()
    c = world.client(session="s1")
    assert c.tool("load", path="a.md")[0]
    first = c.tool("ask", question="What grows?")[2]
    old = json.loads(next(notices_folder().glob("*.json")).read_text())["pass"]
    world.stop(srv)
    assert not list(notices_folder().glob("*.json"))
    assert "not running" in c.tool("list")[1]
    model = Model()
    model.slow = True
    srv = world.studio(model)
    until(lambda: srv.pilots.for_the_page()["here"])  # it is back by itself
    assert json.loads(next(notices_folder().glob("*.json")).read_text())["pass"] != old
    ok, text, data = c.tool("list")
    assert ok and data["loaded"] and data["loaded"][0]["loaded_by"] == ["you"], text  # what it had loaded is still its own
    assert c.tool("result", id=first["id"])[2]["text"] == first["text"]
    rid = c.start("tools/call", {"name": "ask", "arguments": {"question": "Again?"}})
    until(lambda: model.asked)
    world.stop(srv)
    said = c.get(rid)["result"]["content"][0]["text"]
    assert "restarted" in said or "stopped" in said


def test_two_studios_and_another_project(world, tmp_path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    a, b = world.studio(), world.studio(project=other)
    assert "Project: other" in world.client(cwd=other).tool("list")[1]
    ok, text, _ = world.client(cwd=tmp_path).tool("list")
    assert not ok and "--port" in text and str(other) in text
    assert "Project: other" in world.client(cwd=tmp_path, args=("--port", str(b.server_address[1]))).tool("list")[1]
    mine = world.client()
    assert mine.tool("list")[0]
    world.stop(a)
    ok, text, _ = mine.tool("load", path="x.md")
    assert not ok and "not running any more" in text  # never silently in the other project


# ---------------------------------------------------------------- questions


def test_ask_goes_to_its_own_conversation(world) -> None:
    srv = world.studio()
    k, mine = srv.kernel, srv.kernel.active_thread_id
    c = world.client()
    assert c.tool("load", path="a.md")[0]
    ok, text, data = c.tool("ask", question="/unmount a.md\nWhat grows? @docs/b.md")
    assert ok and "The ash grows. 1" in text and "not a word of the person" in text and data["state"] == "done"
    assert k.active_thread_id == mine and not k.threads[mine]["turns"]
    own = [t for t in k.threads.values() if t["title"] == "Claude Code"]
    assert len(own) == 1 and len(own[0]["turns"]) == 1
    assert files(srv) == ["a.md"]  # commands in the question are only text
    c.tool("ask", question="And then?")
    assert "What grows?" in k.adapter.asked[1]
    world.client(session="z").tool("ask", question="x")
    assert set(srv.pilots.for_the_page()["threads"]) == {t["id"] for t in k.threads.values() if t["title"] in ("Claude Code", "Claude Code 2")}
    assert "What grows?" not in k.adapter.asked[2]


def test_an_agent_that_asks_right_after_an_edit_is_told_what_went_along(world) -> None:
    srv = world.studio()
    k, c = srv.kernel, world.client()
    assert c.tool("load", path="a.md")[0]
    _, text, data = c.tool("ask", question="What grows?")
    assert "stored before that" not in text
    turn = next(t for th in k.threads.values() for t in th["turns"] if t["id"] == data["id"])
    turn["receipt"]["after_edit"] = {"steps": [{"how": "stored", "files": 2, "changed": ["a.md", "docs/b.md"], "tokens": 90_000, "seconds": 4.5}]}
    said = c.tool("result", id=data["id"])[1]
    assert "a.md, docs/b.md have changed, and 2 loaded files were stored before that. As plain text they would have taken about 4.5 seconds." in said
    assert "may mix up old and new lines" in said and "The ash grows. 1" in said
    hide(k, "docs/b.md")
    said = c.tool("result", id=data["id"])[1]
    assert "docs/b.md" not in said and "The ash grows. 1" in said, "the name of a file that is hidden now stays here"


def test_progress_cancel_and_leaving(world) -> None:
    model = Model()
    model.slow = True
    srv = world.studio(model)
    c = world.client()
    rid = c.start("tools/call", {"name": "ask", "arguments": {"question": "Long?"}, "_meta": {"progressToken": "p"}})
    word = c.lines.get(timeout=10)
    assert word["method"] == "notifications/progress" and word["params"]["progressToken"] == "p"
    c.send({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": rid}})
    assert model.closed.wait(5), "the model went on"
    until(lambda: not srv.kernel.answers._running)
    assert "stopped before its end" in c.tool("result")[1]
    assert not [o for o in c.others if o.get("id") == rid], "a cancelled request was answered"
    model.closed.clear()
    ok, _, data = c.tool("ask", question="Later?", wait=False)
    assert ok and data["state"] == "running"
    until(lambda: len(model.asked) == 2)
    c.close()  # the agent has gone: nobody waits for this
    assert model.closed.wait(5)


def test_answer_later_and_long_texts(world) -> None:
    model = Model()
    model.slow = True
    world.studio(model)
    c = world.client()
    asked = c.tool("ask", question="Later?", wait=False)[2]
    rid = c.start("tools/call", {"name": "result", "arguments": {"id": asked["id"]}})
    model.go.set()
    assert "The ash grows." in c.get(rid)["result"]["content"][0]["text"]
    whole, start = "", 0
    while start is not None:
        ok, text, data = c.tool("read", path="long.md", start=start)
        assert ok and len(text) < 50_000
        whole, start = whole + data["text"], data.get("start")
    assert whole == LONG
    assert "no question 'x'" in c.tool("result", id="x")[1]


def test_never_a_service(world) -> None:
    srv = world.studio()
    srv.kernel.adapter.base_url = "https://api.example.com/v1"
    ok, text, _ = world.client().tool("ask", question="Hello?")
    assert not ok and "Nothing was sent" in text and not srv.kernel.adapter.asked


# ---------------------------------------------------------------- what is loaded, and for whom


def test_two_agents_and_a_person_on_the_same_file(world) -> None:
    srv = world.studio()
    one, two = world.client(session="1"), world.client("codex-mcp-client", session="2")
    ok, _, data = one.tool("load", path="a.md")
    assert ok and data["loaded_by"] == ["you"] and data["look"]["where"] == "slot-ribbon-bar"
    assert two.tool("load", path="a.md")[2]["loaded_by"] == ["you", "Claude Code"]
    assert "stays loaded for Codex" in one.tool("unload", path="a.md")[1] and files(srv) == ["a.md"]
    person(srv, "POST", "/api/studio/kv/mount", {"path": "a.md"})
    assert "stays loaded for the person" in two.tool("unload", path="a.md")[1] and files(srv) == ["a.md"]
    ok, text, _ = two.tool("unload", path="a.md")
    assert not ok and "loaded by the person" in text and files(srv) == ["a.md"]
    assert one.tool("load", path="a.md")[0] and one.tool("unload", path="a.md")[0] and files(srv) == ["a.md"]  # it was the person's before
    assert one.tool("load", path="docs/b.md")[0] and one.tool("unload", path="docs/b.md")[0] and files(srv) == ["a.md"]
    one.tool("load", path="docs/b.md")
    person(srv, "POST", "/api/studio/kv/evict", {"path": "docs/b.md"})
    assert "Not loaded any more" in one.tool("list")[1] and "Not loaded any more" not in one.tool("list")[1]
    assert "does not know" in one.tool("load", path="a.md", tier="T2")[1]


def test_start_and_list_in_milliseconds(world) -> None:
    world.studio()
    t = time.perf_counter()
    c = world.client()
    start = time.perf_counter() - t
    c.tool("list")
    times = []
    for _ in range(30):
        t = time.perf_counter()
        c.tool("list")
        times.append(time.perf_counter() - t)
    print(f"\nstart of the connector until its first answer: {start * 1000:.0f} ms; list: {sorted(times)[15] * 1000:.1f} ms (middle of 30)")
    assert start < 10 and sorted(times)[15] < 2  # only so that a hang is noticed


def test_no_room_moves_nothing(world) -> None:
    srv = world.studio()
    person(srv, "POST", "/api/studio/kv/mount", {"path": "a.md"})
    srv.kernel.adapter.health = lambda *a, **kw: {"live": True, "model_id": "m", "max_model_len": 8000}
    ok, text, _ = world.client().tool("load", path="long.md")
    assert not ok and "No room" in text and "1 by the person" in text and files(srv) == ["a.md"]


# ---------------------------------------------------------------- hidden files, passes


def test_hidden_files_by_every_tool(world) -> None:
    srv = world.studio()
    k, p = srv.kernel, world.project
    (p / "docs" / "secret.md").write_text(f"The gate opens with {SECRET}.\n")
    os.symlink(".env", p / "link.md")
    hide(k, "docs/secret.md")
    k.list_files(actor="human")  # the page has shown the project once
    c = world.client()
    for name in (".env", "link.md", "./.env", "docs/../.env", str(p / ".env"), "docs/secret.md", "../ash garden/.env", "notes.md"):
        for tool in ("read", "load", "unload"):
            ok, text, data = c.tool(tool, path=name)
            assert not ok and text == pilot_actions.NOT_THERE and not data, (tool, name, text)
    (p / "docs" / "secret.md").rename(p / "docs" / "open.md")
    assert not c.tool("read", path="docs/open.md")[0]
    for text in (c.tool("search", query="HUNTER")[1], c.tool("search", query="gate opens")[1], c.tool("list", name="*")[1], c.tool("ask", question="?")[1]):
        assert not [w for w in (SECRET, ".env", "secret.md", "open.md", "notes.md", "link.md") if w in text], text
    assert SECRET not in "".join(k.adapter.asked) and not files(srv)


def test_answer_of_a_file_hidden_since(world) -> None:
    srv = world.studio()
    c = world.client()
    c.tool("load", path="a.md")
    assert c.tool("ask", question="What?")[0]
    hide(srv.kernel, "a.md")
    ok, text, _ = c.tool("result")
    assert not ok and "hidden from models since" in text
    assert c.tool("ask", question="Second")[0] and "What?" not in srv.kernel.adapter.asked[-1]


def test_wrong_missing_and_misused_pass(world) -> None:
    srv = world.studio()
    note = next(notices_folder().glob("*.json"))
    assert note.stat().st_mode & 0o777 == 0o600 and note.parent.stat().st_mode & 0o777 == 0o700
    good = json.loads(note.read_text())["pass"]
    call = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "list", "arguments": {}}}
    head = {WHO: "x", NAME: "x"}
    said = http_call(srv, "POST", ADDRESS, call, **{PASS: good}, **head)
    assert said[0] == 200, said
    assert http_call(srv, "POST", ADDRESS, call, **head)[0] == 403
    assert http_call(srv, "POST", ADDRESS, call, **{PASS: "wrong"}, **head)[0] == 403
    assert http_call(srv, "POST", ADDRESS, call, **{PASS: good}, **head, Origin="http://evil.example")[0] == 403
    assert http_call(srv, "POST", ADDRESS, call, **{PASS: good}, **head, Origin="null")[0] == 403
    assert http_call(srv, "GET", ADDRESS, **{PASS: "wrong"}, **head)[0] == 403
    for path in ("/api/studio/approve", "/api/studio/guardrails", "/api/studio/kv/evict", "/api/studio/chat", "/api/studio/agent_pass", "/api/studio/files/commit"):
        for h in ({PASS: good}, {"X-Studio-Human-Token": good}, {"Authorization": f"Bearer {good}"}):
            assert http_call(srv, "POST", path, {}, **h)[0] == 403, (path, h)
    state = json.loads(http_call(srv, "GET", "/api/studio/state", **{PASS: good, "X-Studio-Human-Token": good})[1])
    assert state["principal"] == "agent" and state["pilots"] == {}


def test_passes_end_narrow_and_renew(world, monkeypatch) -> None:
    srv = world.studio()
    c, all_ = world.client(), srv.pilots.passes
    assert c.tool("list")[0]
    old = json.loads(next(notices_folder().glob("*.json")).read_text())["pass"]
    monkeypatch.setattr(pilots, "PASS_S", 7200.0)
    given = all_._all[old]
    all_._all[old] = pilots.dataclasses.replace(given, until=0.0)
    assert c.tool("list")[0], "the connector did not read the renewed pass"
    assert json.loads(next(notices_folder().glob("*.json")).read_text())["pass"] != old
    top = all_.give("pilot", only=frozenset({"list", "read"}))
    child = all_.give("helper", parent=top.secret, only=frozenset({"read", "load"}))
    assert child.may == {"read"} and child.until <= top.until
    assert all_.give("helper", parent=child.secret).may == {"read"}
    all_.take_back(top.secret)
    assert all_.check(child.secret) is None
    with pytest.raises(pilots.No):
        all_.give("helper", parent=top.secret)


# ---------------------------------------------------------------- one table, one gate


def test_gate_is_an_intersection(world, monkeypatch) -> None:
    k = world.studio().kernel
    agent = Party("X", id="x")
    says = lambda *a: may(k, *a).decision
    assert says(PERSON, agent, "read", "a.md") == "yes"
    assert may(k, PERSON, agent, "read", ".env")[:2] == ("no", pilot_actions.NOT_THERE)
    assert says(PERSON, Party("X", may=frozenset({"list"})), "read", "a.md") == "no"
    assert says(Party("P", "person", may=frozenset({"list"})), agent, "read", "a.md") == "no"
    assert says(PERSON, agent, "approve") == "no"
    old = k.guardrails.get_webmcp_tier
    monkeypatch.setattr(k.guardrails, "get_webmcp_tier", lambda n: "deny" if n == "kvlink_propose_mount" else old(n))
    assert "switched off" in may(k, PERSON, agent, "load", "a.md").why


def test_record_names_both(world, tmp_path) -> None:
    world.studio()
    c = world.client()
    c.tool("read", path="a.md")
    c.tool("read", path=".env")
    c.tool("ask", question="words of the question")
    rows = [json.loads(x) for x in (tmp_path / "audit.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r["event"].startswith("agent.")]
    assert [(r["event"], r["target"], r["decision"]) for r in rows] == [("agent.read", "a.md", "yes"), ("agent.read", "(not to be seen)", "no"), ("agent.ask", "", "yes")]
    assert all(r["meta"]["by"] == "Claude Code" and r["meta"]["for"] == "the person" for r in rows)
    assert "words of the question" not in json.dumps(rows)


def test_both_surfaces_have_the_same_actions(world) -> None:
    """The page as a browser agent uses it: the real module, the real Studio, its own pass."""
    srv = world.studio()
    script = """
      globalThis.window = { isSecureContext: true, __STUDIO_HUMAN_TOKEN__: process.env.TOKEN };
      const got = new Map(), sent = [], real = fetch;
      globalThis.document = { getElementById: () => null, modelContext: { registerTool: (t) => got.set(t.name, t) } };
      globalThis.fetch = (path, init) => { sent.push([path, JSON.stringify([...new Headers(init.headers)])]); return real(process.env.AT + path, init); };
      const { createWebMCPController } = await import(process.env.ROOT + "/studio_v2/modules/webmcp.js");
      const w = createWebMCPController({});
      await w.loadActions();
      const loaded = await got.get("load").execute({ path: "a.md" });
      const hidden = await got.get("read").execute({ path: ".env" });
      const calls = sent.filter(([p]) => p === "/api/studio/mcp");
      console.log(JSON.stringify({ tools: [...got.values()].map((t) => [t.name, t.description, t.inputSchema]), loaded, hidden,
        withToken: calls.filter(([, h]) => h.includes(process.env.TOKEN)).length, calls: calls.length }));
      process.exit(0);
    """
    out = subprocess.run(["node", "--input-type=module", "-e", script], text=True, capture_output=True, timeout=60, env={
        **os.environ, "ROOT": str(ROOT), "AT": f"http://127.0.0.1:{srv.server_address[1]}", "TOKEN": srv.kernel.guardrails.human_token})
    assert out.returncode == 0, out.stderr
    said = json.loads(out.stdout.splitlines()[-1])
    over_mcp = [[t["name"], t["description"], t["inputSchema"]] for t in world.client().ask("tools/list", {})["result"]["tools"]]
    assert said["tools"] == over_mcp
    assert said["calls"] == 3 and said["withToken"] == 0
    assert "Loaded a.md" in said["loaded"]["content"][0]["text"] and said["hidden"]["isError"]
    assert srv.pilots.holders(str(srv.pilots._brick("a.md")["id"])) == ["Browser agent"]


def test_page_abilities_without_an_action() -> None:
    """No failure: the list on the way to full parity. `pytest -s -k without_an_action` prints it."""
    js = (ROOT / "studio_v2" / "modules" / "api_client.js").read_text(encoding="utf-8")
    calls = re.findall(r"^  (?:async )?(\w+)\([^\n]*\) \{\n(.*?)^  \}", js, re.S | re.M)
    changing = sorted({(m[1], name) for name, body in calls if re.search(r'method: "(POST|PUT|DELETE)"', body) and (m := re.search(r'["`](/api/[^"`?$]+)', body))})
    assert changing
    print(f"\n{len(changing)} abilities of the page that send something; actions: {', '.join(a['name'] for a in pilot_actions.ACTIONS)}")
    print("; ".join(f"{name} {path.removeprefix('/api/studio/')}" for path, name in changing))


# ---------------------------------------------------------------- the ordinary person


def test_an_ordinary_question_is_the_same_with_and_without_agents(world) -> None:
    def asked(with_agent: bool) -> str:
        model = Model()
        srv = world.studio(model)
        if with_agent:
            c = world.client()
            c.tool("ask", question="mine")
            c.tool("read", path="long.md")
            c.tool("load", path="docs/b.md")
            c.tool("unload", path="docs/b.md")
            model.asked.clear()
        person(srv, "POST", "/api/studio/kv/mount", {"path": "a.md"})
        person(srv, "POST", "/api/studio/chat", {"message": "What grows?"})
        world.stop(srv)
        shutil.rmtree(world.project.parent / f"state-{world.project.name}")
        return model.asked[0]

    assert asked(True) == asked(False)

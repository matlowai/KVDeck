"""An agent in the browser uses the tools of the open workspace with its own rights, not with the person's. The real module of the page in Node, a real Studio."""
from __future__ import annotations

import json
import os
import subprocess
import threading

from kvlink.studio.pilot_actions import ACTIONS
from test_pilot_rights import press, waiting
from test_pilots import ROOT, hide, until, world  # noqa: F401

SCRIPT = """
  globalThis.window = { isSecureContext: true, __STUDIO_HUMAN_TOKEN__: process.env.TOKEN };
  const real = fetch, ran = [];
  globalThis.document = { getElementById: () => null };
  globalThis.fetch = (path, init) => real(process.env.AT + path, init);
  const { createWebMCPController } = await import(process.env.ROOT + "/studio_v2/modules/webmcp.js");
  const w = createWebMCPController({});
  const schema = { type: "object", properties: {} };
  const add = { "ui.open_file": "read_ui", "book.reorder_scenes": "write_ui", "ui.saves": "write_ui", "strange.look": "read_ui" };
  w.setSkinTools(Object.entries(add).map(([name, risk]) => ({ name, risk, skinId: "x", inputSchema: schema, handler: async (a, by) => { ran.push(by); return { ok: true }; } })));
  const { createInterface } = await import("node:readline");
  console.log("ready");
  for await (const line of createInterface({ input: process.stdin })) {
    const { tool, args } = JSON.parse(line);
    ran.length = 0;
    const r = await w.getAllToolDescriptors().find((t) => t.name === tool).execute(args);
    console.log(JSON.stringify({ text: r.content[0].text, bad: Boolean(r.isError), ran }));
  }
"""


class Browser:
    def __init__(self, srv) -> None:
        self.p = subprocess.Popen(["node", "--input-type=module", "-e", SCRIPT], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env={
            **os.environ, "ROOT": str(ROOT), "AT": f"http://127.0.0.1:{srv.server_address[1]}", "TOKEN": srv.kernel.guardrails.human_token})
        assert self.p.stdout.readline().strip() == "ready"

    def use(self, tool: str, **args) -> dict:
        self.p.stdin.write(json.dumps({"tool": tool, "args": args}) + "\n")
        self.p.stdin.flush()
        return json.loads(self.p.stdout.readline())

    def asks(self, srv, yes: bool, for_all: bool, tool: str, **args) -> dict:
        got: list = []
        t = threading.Thread(target=lambda: got.append(self.use(tool, **args)))
        t.start()
        until(lambda: waiting(srv))
        assert f"Browser agent wants to use {tool}" in waiting(srv)[0]["asks"]["title"]
        press(srv, waiting(srv)[0], yes, for_all)
        t.join(10)
        return got[0]


def test_a_hidden_file_is_not_opened_and_not_confirmed(world) -> None:  # noqa: F811
    srv = world.studio()
    b = Browser(srv)
    assert b.use("ui.open_file", path="docs/b.md") == {"text": '{"ok":true}', "bad": False, "ran": ["Browser agent"]}
    assert b.use("ui.open_file", path="docs/b.md", text="A long remark. " * 40)["ran"], "longer than a name of a file can be"
    hide(srv.kernel, "docs/b.md")
    for path in ("docs/b.md", ".env", "nope.md", "docs/../.env"):
        assert b.use("ui.open_file", path=path) == {"text": "There is no such file in the project.", "bad": True, "ran": []}, path
    assert b.use("strange.look", some={"of": ["docs/b.md"]})["text"] == "There is no such file in the project.", "whatever the argument is called"
    assert not waiting(srv)
    b.p.kill()


def test_what_changes_or_is_not_known_asks(world) -> None:  # noqa: F811
    srv = world.studio()
    b = Browser(srv)
    no = b.asks(srv, False, False, "book.reorder_scenes")
    assert no["bad"] and not no["ran"] and "said no" in no["text"]
    assert b.asks(srv, True, False, "strange.look")["ran"], "a tool of somebody else's workspace, whatever it says of itself"
    assert b.asks(srv, True, True, "ui.saves")["ran"]
    assert b.use("book.reorder_scenes")["ran"] and not waiting(srv), "yes for this session"
    b.p.kill()


def test_the_connector_has_no_tools_of_a_workspace(world) -> None:  # noqa: F811
    srv = world.studio()
    srv.kernel.webmcp_tools["book.open_scene"] = {"name": "book.open_scene", "description": "", "inputSchema": {}, "risk": "read_ui"}
    c = world.client()
    assert [t["name"] for t in c.ask("tools/list", {})["result"]["tools"]] == [a["name"] for a in ACTIONS]
    assert not c.tool("book.open_scene", path="a.md")[0] and "error" in c.ask("kvdeck/may_use", {"name": "ui.open_file"})

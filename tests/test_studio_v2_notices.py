"""What Studio has to tell the person arrives at the page, stays until it is closed or over, and reaches no model and no skin."""
from __future__ import annotations

import http.server
import json
import shutil
import subprocess
import threading
import time
from pathlib import Path

import pytest

import kvlink
from kvlink.studio import mcp_bridge, mcp_client, server
from kvlink.studio.kernel import CallerView, StudioKernel

from test_hidden_from_models import by_tag, k, rule  # noqa: F401
from test_rules_and_rights import write_rules

ROOT = Path(__file__).resolve().parents[1]

PROGRAM = r"""
const make = () => ({
  style: {}, kids: [], setAttribute() {}, append(...c) { this.kids.push(...c); }, prepend(...c) { this.kids.unshift(...c); }, replaceChildren(...c) { this.kids = c; },
  remove() { body.kids = body.kids.filter((x) => x !== this); }, contains(x) { return x === this || this.kids.some((c) => c.contains(x)); }, focus() { doc.activeElement = this; },
  get children() { return this.kids; }, get firstChild() { return this.kids[0]; }, get lastChild() { return this.kids.at(-1); },
});
const body = make(), input = make();
const doc = { body, activeElement: body, createElement: make, getElementById: (id) => id === "chat-input" ? input : body.kids.find((x) => x.id === id) };
const { createNotices } = await import(process.env.MODULE);
const n = createNotices(doc), seen = () => (doc.getElementById("studio-notices")?.kids || []).map((r) => r.kids[0].textContent);
const close = (i) => doc.getElementById("studio-notices").kids[i].kids[1].onclick();
const out = [];
const log = () => out.push(seen());
n.setStanding(["damaged"]); log();
n.add("a tag"); n.add("a tag"); n.add(""); log();
n.setStanding(["damaged"]); log();
close(0); log();
n.setStanding(["damaged"]); log();
n.setStanding([]); n.setStanding(["damaged"]); log();
n.setStanding(undefined); log();
close(0); log();
n.add("a tag"); log();
for (let i = 0; i < 9; i++) n.add(`x${i}`);
log();
const on = () => doc.activeElement === input ? "input" : (doc.getElementById("studio-notices")?.kids || []).find((r) => r.contains(doc.activeElement))?.kids[0].textContent || "elsewhere";
const button = (i) => doc.getElementById("studio-notices").kids[i].kids[1];
const where = [on()];
button(1).focus(); where.push(on());
n.setStanding(["first"]); where.push(on());  // it moved down and keeps the keyboard
button(2).onclick(); where.push(on());
for (let i = 0; i < 5; i++) button(seen().indexOf(on())).onclick();
where.push(on());
n.add("not yet", "b1"); n.add("other", "b2"); n.add("done", "b1"); log();
const words = (b) => { const x = createNotices(doc); x.setStanding([], [{ text: "t", ...b }]); return doc.getElementById("studio-notices").kids[0].kids.slice(1).map((e) => e.textContent); };
const said = [words({ button: "Show them", close_button: "All right" }), words({ close_button: "All right" }), words({ button: "Show it" })];
console.log(JSON.stringify([out, where, said]));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_the_list_of_notices() -> None:
    got = subprocess.run(["node", "--input-type=module", "-e", PROGRAM], capture_output=True, text=True, timeout=30,
                         env={"PATH": "/usr/bin:/bin:/usr/local/bin:" + str(Path(shutil.which("node")).parent), "MODULE": (ROOT / "studio_v2/modules/notices.js").as_uri()})
    assert got.returncode == 0, got.stderr
    texts, keyboard, said = json.loads(got.stdout)
    assert said == [["All right", "Show them"], ["All right"], ["Close", "Show it"]]
    assert keyboard == ["elsewhere", "x5", "x5", "x6", "input"]
    assert texts == [
        ["damaged"], ["damaged", "a tag"], ["damaged", "a tag"],
        ["a tag"], ["a tag"],  # closed: the same state does not bring it back
        ["damaged", "a tag"],  # it was over and is there again
        ["a tag"], [], ["a tag"], ["x4", "x5", "x6", "x7", "x8"], ["other", "done"],
    ]


def test_the_page_listens_and_skins_do_not() -> None:
    app, client = (ROOT / "studio_v2/app.js").read_text(), (ROOT / "studio_v2/modules/api_client.js").read_text()
    assert '"notice",' in client.split("const knownEvents")[1].split("]")[0]
    handler = app.split("onEvent(evName, payload) {")[-1]
    assert handler.index('evName === "notice"') < handler.index("skinHost?.dispatchSseEvent")
    assert app.count("state.studioState = takeNotices(st);") == 2 and "state.studioState = st;" not in app and "delete studioState.notices" in app


def test_what_holds_is_in_the_state_of_the_person_only(k: StudioKernel) -> None:
    assert k.get_state()["notices"] == []
    k.state_dir_notice = "others may look"  # said at the start, not on every page
    write_rules(k, "{")
    k._told_not_forgotten.add("x")
    k._not_forgotten["h"], k._forgotten_titles["x"] = "x", "one.md"
    texts = k.get_state()["notices"]
    assert len(texts) == 2 and "cannot be read" in texts[0] and "one.md" in texts[1]
    assert k.get_state(actor="agent")["notices"] == [] and k.get_state(view=CallerView(principal="agent", view_id="a"))["notices"] == []
    assert k.get_state(view=CallerView(principal="human", view_id="h", horizon_rank=2))["notices"] == []


def test_a_notice_is_not_replayed_to_agents(k: StudioKernel) -> None:
    (k.workspace_root / "plan.md").write_text("---\ntags: a;private\n---\nx")
    assert "plan.md" in k.mount_file("plan.md")["notice"]  # on the page the notice stands alone
    kinds = {who: [e.get("legacy_type") for e in k.event_journal.replay_after(0, principal=who)["events"]] for who in ("human", "agent")}
    assert "notice" in kinds["human"] and "notice" not in kinds["agent"]


class Pretended(http.server.BaseHTTPRequestHandler):
    bricks, code, pause = False, 0, 0.0

    def do_GET(self) -> None:
        time.sleep(self.pause)
        body = {"/v1/models": {"data": [{"id": "m", "owned_by": "someone"}]}, "/health": {"status": "ok"}}.get(self.path)
        if self.bricks and self.path == "/v1/kv/status":
            body = {"ok": True}
        data = json.dumps(body or {"error": "no"}).encode()
        self.send_response(self.code or (200 if body else 404))
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        try:
            self.wfile.write(data)
        except OSError:  # it was not waited for
            pass

    def log_message(self, *a: object) -> None:
        pass


@pytest.mark.parametrize("server_is, adapter", [
    ({}, "openai"), ({"bricks": True}, "helios"),
    ({"pause": 0.3}, "openai"), ({"bricks": True, "pause": 0.6}, "helios"), ({"pause": 5.0}, "helios"),
    ({"code": 401}, "helios"), ({"code": 404}, "helios"), ({"code": 500}, "helios"),
])
def test_studio_asks_the_server_what_it_can(capsys: pytest.CaptureFixture, server_is: dict, adapter: str) -> None:
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), type("P", (Pretended,), server_is))
    httpd.daemon_threads, httpd.block_on_close = True, False
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        began = time.monotonic()
        assert server.adapter_for(f"http://127.0.0.1:{httpd.server_port}") == adapter
        assert time.monotonic() - began < 4
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert ("--adapter helios" in capsys.readouterr().out) is (adapter == "openai")
    assert server.adapter_for("http://127.0.0.1:9") == "helios"  # it may still be starting


def test_one_version_number() -> None:
    for module in (mcp_bridge, mcp_client):
        assert module.__version__ == kvlink.__version__ and '"version": "0.' not in Path(module.__file__).read_text()

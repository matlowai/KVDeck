"""The page at / (README's address) goes on after Studio was started again, as the one at /v2/ does."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.test_studio_v2_multidoor import _raw_get, _start_server

ROOT = Path(__file__).resolve().parents[1]

PROGRAM = r"""
const bars = [], streams = [];
globalThis.document = {
  querySelector: () => ({ content: "aaaa" }), getElementById: () => null, body: { append: (b) => bars.push(b) },
  createElement: () => ({ style: {}, setAttribute() {}, append() {} }),
};
globalThis.window = globalThis;
window.__STUDIO_HUMAN_TOKEN__ = "old";
globalThis.EventSource = class { constructor(url) { this.url = url; this.on = {}; streams.push(this); } addEventListener(n, f) { this.on[n] = f; } close() { this.closed = true; } };
const server = { token: "new", build: "aaaa" };
let log = [];
window.fetch = async (url, init = {}) => {
  log.push(`${init.method || "GET"} ${url} ${init.headers?.["X-Studio-Human-Token"] || "-"}`);
  if (url === "/v2/") return new Response(`<meta name="kvdeck-build" content="${server.build}"><script>window.__STUDIO_HUMAN_TOKEN__ = "${server.token}";</script>`);
  if (url === "/api/studio/files/commit") return new Response(JSON.stringify({ error: "locked", code: "GUARDRAIL_DENIED" }), { status: 403 });
  if (init.headers["X-Studio-Human-Token"] !== server.token)
    return new Response(JSON.stringify({ code: "HUMAN_AUTH_OR_CSRF_FAILED", error: "Missing or invalid X-Studio-Human-Token" }), { status: 403 });
  return new Response(JSON.stringify({ ok: true, mode: init.body }), { status: 200 });
};
const sdk = (await import(process.env.SDK)).createStudioSDK();
const out = {};
const run = async (fn) => { log = []; let error = ""; await fn().catch((e) => { error = e.message; }); return { error, log: [...log] }; };
out.save = await run(() => sdk.files.write("a.md", "typed"));
out.again = await run(() => sdk.files.write("a.md", "more"));
out.locked = await run(() => sdk.files.commit([]));
sdk.connectEvents();
streams[0].on.open();
server.token = "third";
streams[0].on.open();
await new Promise((r) => setTimeout(r, 20));
out.streams = streams.map((s) => [s.url, Boolean(s.closed)]);
server.token = "fourth"; server.build = "bbbb";
out.other_project = await run(() => sdk.files.write("a.md", "typed"));
out.bars = bars.length;
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_the_first_page_gets_the_new_token_and_sends_once_more(tmp_path):
    code = (ROOT / "studio/studio-sdk.js").read_text(encoding="utf-8")
    code = re.sub(r'"/v2/modules/(\w+\.js)"', lambda m: json.dumps((ROOT / "studio_v2/modules" / m[1]).as_uri()), code)
    (tmp_path / "sdk.mjs").write_text(code, encoding="utf-8")
    (tmp_path / "run.mjs").write_text(PROGRAM, encoding="utf-8")
    p = subprocess.run([shutil.which("node"), str(tmp_path / "run.mjs")], capture_output=True, text=True, timeout=60, env={"PATH": "/usr/bin:/bin", "SDK": str(tmp_path / "sdk.mjs")})
    assert p.returncode == 0, p.stderr[-2000:]
    out = json.loads(p.stdout.strip().splitlines()[-1])
    assert out["save"]["error"] == "" and [x.split()[-1] for x in out["save"]["log"]] == ["old", "-", "new"]
    assert len(out["again"]["log"]) == 1  # an ordinary day: no request more than before
    assert out["locked"]["error"] == "locked" and len(out["locked"]["log"]) == 1  # a real no stays one
    assert out["streams"] == [["/api/studio/events?token=new", True], ["/api/studio/events?token=third", False]]
    # Another project on the same address: nothing is sent there, the page says that it has to be loaded again.
    assert out["other_project"]["error"] and sum("PUT" in x for x in out["other_project"]["log"]) == 1 and out["bars"] == 1


def test_both_pages_name_the_same_build(tmp_path):
    started = _start_server(tmp_path)
    srv = started[0] if isinstance(started, tuple) else started
    try:
        port = srv.server_address[1]
        found = [re.search(r'name="kvdeck-build" content="([0-9a-f]+)"', str(_raw_get(port, p))) for p in ("/", "/v2/")]
        assert found[0] and found[1] and found[0][1] == found[1][1]
    finally:
        srv.shutdown()
        srv.server_close()

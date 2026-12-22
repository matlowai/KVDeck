"""An open page recovers after a server restart: new token once, resend once, real refusals stay refused."""
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests.test_studio_v2_multidoor import _http_json, _raw_get, _start_server

ROOT = Path(__file__).resolve().parents[1]

PROGRAM = r"""
const tags = [], bars = [];
const element = () => ({ style: {}, setAttribute() {}, append(...c) { this.children = c; } });
globalThis.document = {
  visibilityState: "visible", addEventListener() {}, removeEventListener() {},
  querySelector: () => ({ content: "aaaa" }), createElement: element,
  getElementById: (id) => bars.find((b) => b.id === id), body: { append: (b) => bars.push(b) },
};
globalThis.window = { __STUDIO_HUMAN_TOKEN__: "t1" };
class Stream {
  constructor(url) { this.url = url; this.readyState = 1; this.on = {}; tags.push(this); }
  addEventListener(n, f) { this.on[n] = f; }
  emit(n, d) { this.on[n]({ data: JSON.stringify(d) }); }
  close() { this.readyState = 2; }
}
globalThis.EventSource = Stream;

const server = { token: "t1", build: "aaaa", down: false, refuse: null };
let log = [];
const json = (status, body) => new Response(JSON.stringify(body), { status });
const door = () => json(403, { code: "HUMAN_AUTH_OR_CSRF_FAILED", error: "Missing or invalid X-Studio-Human-Token" });
globalThis.fetch = async (url, init = {}) => {
  log.push(`${init.method || "GET"} ${url}`);
  if (url === "/v2/") {
    if (server.down) throw new TypeError("down");
    return new Response(`<meta name="kvdeck-build" content="${server.build}"><script>window.__STUDIO_HUMAN_TOKEN__ = "${server.token}";</script>`);
  }
  if (server.refuse) return json(403, server.refuse);
  if (init.headers["X-Studio-Human-Token"] !== server.token) {
    return (init.method || "GET") === "GET" ? json(403, { code: "HUMAN_PRINCIPAL_REQUIRED", error: "Human principal required" }) : door();
  }
  return json(200, { ok: true });
};

const { api, requestJson, getHumanToken } = await import(process.env.CLIENT);
const run = async (fn) => {
  log = [];
  let ok = true, error = "";
  await fn().catch((e) => { ok = false; error = e.message; });
  return { ok, error, log };
};
const post = () => requestJson("/w", { method: "POST", body: {} });
const out = {};

server.token = "t2";
out.stale_write = await run(post);
server.token = "t3";
out.many = await run(() => Promise.all([post(), requestJson("/a"), requestJson("/b")]));
server.refuse = { code: "HUMAN_PRINCIPAL_REQUIRED", error: "Human principal required" };
out.real_read = await run(() => requestJson("/r?actor=agent"));
server.token = "t4";
server.refuse = { code: "HUMAN_PRINCIPAL_REQUIRED", error: "raised by the operation itself" };
out.write_after_door = await run(post);
server.refuse = { code: "GUARDRAIL_DENIED", error: "locked" };
out.guardrail = await run(() => requestJson("/f"));
server.refuse = null;
server.down = true;
out.down = await run(() => requestJson("/a"));
server.down = false;
out.back = await run(() => requestJson("/a"));

const events = [];
const sub = api.subscribeEvents({ afterCursor: 50, onEvent: (n) => events.push(n) });
server.token = "t5";
log = [];
tags[0].emit("connected", { principal: "agent" });
await new Promise((r) => setTimeout(r, 20));
out.stream = { log, urls: tags.map((t) => t.url), old_closed: tags[0].readyState === 2, events };
sub.close();

server.token = "t6";
server.build = "bbbb";
out.new_code = await run(post);
out.after_new_code = await run(post);
out.notices = bars.length;
out.notice_text = bars[0]?.children?.map((c) => c.textContent);
out.token_kept = getHumanToken();
out.on_window = "__STUDIO_HUMAN_TOKEN__" in globalThis.window;
console.log(JSON.stringify(out));
"""


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class TestPageRecovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        env = dict(os.environ, CLIENT=(ROOT / "studio_v2" / "modules" / "api_client.js").as_uri())
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", PROGRAM], env=env, capture_output=True, text=True, timeout=30
        )
        assert proc.returncode == 0, proc.stderr
        cls.out = json.loads(proc.stdout)

    def test_stale_write_gets_the_new_token_and_is_sent_once_more(self):
        self.assertTrue(self.out["stale_write"]["ok"])
        self.assertEqual(self.out["stale_write"]["log"], ["POST /w", "GET /v2/", "POST /w"])

    def test_requests_refused_together_share_one_refresh(self):
        self.assertTrue(self.out["many"]["ok"])
        self.assertEqual(self.out["many"]["log"].count("GET /v2/"), 1)

    def test_real_refusals_are_not_resent(self):
        for name in ("real_read", "write_after_door", "guardrail"):
            log = self.out[name]["log"]
            self.assertFalse(self.out[name]["ok"], name)
            self.assertEqual(len([x for x in log if x != "GET /v2/"]), 1, name)
        self.assertEqual(self.out["guardrail"]["log"], ["GET /f"])
        self.assertEqual(self.out["write_after_door"]["log"], ["POST /w"])

    def test_server_down_then_back(self):
        self.assertFalse(self.out["down"]["ok"])
        self.assertTrue(self.out["back"]["ok"])

    def test_stream_opened_with_an_old_token_is_reopened_from_the_start(self):
        stream = self.out["stream"]
        self.assertTrue(stream["old_closed"])
        self.assertIn("after_cursor=50", stream["urls"][0])
        self.assertEqual(stream["urls"][1:], ["/api/studio/events?token=t5"])
        self.assertIn("state_sync", stream["events"])

    def test_new_code_asks_for_a_reload_instead_of_resending(self):
        self.assertEqual(self.out["new_code"]["log"], ["POST /w", "GET /v2/"])
        self.assertIn("Reload", self.out["new_code"]["error"])
        self.assertEqual(self.out["after_new_code"]["log"], ["POST /w"])
        self.assertEqual(self.out["notices"], 1)
        self.assertEqual(self.out["notice_text"][1], "Reload")
        self.assertEqual(self.out["token_kept"], "t5")
        self.assertFalse(self.out["on_window"])


class TestServerContract(unittest.TestCase):
    def test_wrong_token_is_refused_before_a_write_runs(self):
        with tempfile.TemporaryDirectory() as td:
            srv, port, token = _start_server(Path(td))
            try:
                before = _http_json(port, "GET", "/api/studio/state", token=token)[1].get("threads")
                for method, path in (("POST", "/api/studio/threads"), ("PUT", "/api/studio/file")):
                    status, body = _http_json(port, method, path, body={"path": "x", "content": "x"}, token="old")
                    self.assertEqual(status, 403)
                    self.assertEqual(body["code"], "HUMAN_AUTH_OR_CSRF_FAILED")
                    self.assertIn("X-Studio-Human-Token", body["error"])
                    self.assertNotIn(token, json.dumps(body))
                self.assertEqual(_http_json(port, "GET", "/api/studio/state", token=token)[1].get("threads"), before)
                self.assertFalse((Path(td) / "ws" / "x").exists())
            finally:
                srv.shutdown()
                srv.server_close()

    def test_page_stamp_follows_the_workspace_not_the_token(self):
        stamps = []
        with tempfile.TemporaryDirectory() as td:
            for name in ("one", "one", "two"):
                (Path(td) / name).mkdir(exist_ok=True)
                srv, port, token = _start_server(Path(td) / name)
                try:
                    _, headers, body = _raw_get(port, "/v2/")
                finally:
                    srv.shutdown()
                    srv.server_close()
                self.assertNotIn("access-control-allow-origin", headers)
                stamps.append(re.search(rb'name="kvdeck-build" content="([0-9a-f]+)"', body).group(1))
        self.assertEqual(stamps[0], stamps[1])
        self.assertNotEqual(stamps[0], stamps[2])


if __name__ == "__main__":
    unittest.main()

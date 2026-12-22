"""The Desk page: what it shows, in which order, and what it must never do. All text here is made up."""
import json
import os
import shutil
import subprocess
import unittest
from pathlib import Path

MODULES = Path(__file__).resolve().parents[1] / "studio_v2" / "modules"
PROGRAM = r"""
import { join } from "node:path";
import { pathToFileURL } from "node:url";
const V = await import(pathToFileURL(join(process.env.MODULES, "desk_view.js")));
const D = await import(pathToFileURL(join(process.env.MODULES, "desk.js")));
const NOW = Date.parse("2030-01-10T12:00:00Z"), at = (h) => new Date(NOW - h * 3600e3).toISOString();
const evil = `"><img src=x onerror=alert(1)><script>alert(1)</script>' onclick='x\u202e`;
const q = (id, more = {}) => ({ id, thread_id: "t1", agent_id: "a1", asked_utc: at(1), text: `Question ${id}?`, options: [{ id: "x", label: "Option X", effect: "Leads to X" }, { id: "y", label: "Option Y", effect: "Leads to Y" }],
  recommended: "y", why: "Y is quicker", blocks: "The garden", kind: "direction", evidence: [], status: "open", answer: null, source: "asked", ...more });
const t = (id, more = {}) => ({ id, title: `Thread ${id}`, goal: "", state: "moving", last_result: "", next_step: "", reason: "", updated_utc: at(1), agent_ids: [], queue_ids: [], evidence: [], ...more });
const a = (id, more = {}) => ({ id, harness: "claude", session_id: id, parent_id: null, title: `Agent ${id}`, folder: "/made/up", state: "working", doing: "", last_text: "", last_utc: at(1), thread_id: null, model: "", ...more });
const snap = (more = {}) => ({ ok: true, observed_utc: at(0), questions: [], threads: [], agents: [], omissions: [], ...more });
const ui = (more = {}) => ({ now: NOW, drafts: new Map(), receipts: new Map(), errors: new Map(), busy: new Set(), open: new Set(["ended", "parked", "answered"]), filter: {}, ...more });
const out = {};

// Hostile text in every field, in every part of the page.
const bad = Object.fromEntries(["id", "title", "goal", "state", "last_result", "next_step", "reason", "harness", "folder", "doing", "last_text", "model", "session_id", "text", "why", "blocks", "recommended", "asked_utc", "last_utc", "updated_utc"].map((k) => [k, evil]));
const link = { label: evil, path: "javascript:alert(1)" };
const hostile = snap({
  questions: [q(evil, { ...bad, thread_id: evil, agent_id: evil, options: [{ id: evil, label: evil, effect: evil }], evidence: [link, { label: evil, path: `https://example.com/${evil}` }] })],
  threads: [t(evil, { ...bad, evidence: [link], queue_ids: [evil] })], agents: [a(evil, { ...bad }), a("kid", { ...bad, id: "kid", parent_id: evil })] });
const typed = evil.replace("\u202e", "");
const hostileUi = ui({ depth: 2, drafts: new Map([[evil, { option: evil, text: `</textarea>${typed}`, question: evil }], ["gone", { text: typed, question: evil }]]), errors: new Map([[evil, evil]]),
  receipts: new Map([["r", { question: evil, text: typed, at: evil, option: { label: evil, effect: evil } }]]), detail: { id: evil, status: "ready", data: { messages: [{ role: evil, text: evil, utc: evil }] } } });
const pages = [V.needsHtml, V.threadsHtml, V.agentsHtml].map((f) => f(hostile, hostileUi))
  .concat(["thread", "agent", "question"].map((type) => V.panelHtml({ type, id: evil }, hostile, hostileUi)));
// Quoted attribute values are inert, so take them out. A raw quote inside one would leave its rest in the tag.
const bare = pages.map((h) => h.replace(/="[^"]*"/g, ""));
out.unsafe = bare.filter((h) => h.includes("\u202e") || (h.match(/<[^>]*>/g) || []).some((tag) => /^<(img|script)|[\s'"]on\w+|['"]/i.test(tag))).length
  + pages.filter((h) => /href="(?!https?:)/i.test(h)).length;
out.shown = pages.every((h) => h.includes("&lt;img src=x"));

// Order.
out.questions = V.openQuestions([q("new"), q("found_old", { source: "found", asked_utc: at(90) }), q("found_new", { source: "found" }), q("old", { asked_utc: at(9) }), q("closed", { status: "answered" })]).map((x) => x.id);
const threads = [t("fresh", { updated_utc: at(0.5) }), t("moving"), t("waits", { state: "waiting" }), t("cold", { updated_utc: at(25) }), t("colder", { state: "waiting", updated_utc: at(80) }),
  t("edge", { updated_utc: at(24) }), t("undated", { updated_utc: null }), t("parked", { state: "parked", updated_utc: at(900), reason: "No paper" }), t("done", { state: "done" })];
const sorted = V.sortThreads(threads, NOW);
out.threads = [sorted.active, sorted.parked, sorted.done].map((l) => l.map((x) => x.id));
out.summary = V.summary(snap({ questions: [q("1"), q("2"), q("3", { source: "found" })], threads }), NOW);
out.parked_reason = V.threadsHtml(snap({ threads }), ui()).includes("No paper");
const agents = [a("top"), a("kid", { parent_id: "top" }), a("grandkid", { parent_id: "kid", harness: "codex" }), a("orphan", { parent_id: "missing" }), a("loop1", { parent_id: "loop2" }), a("loop2", { parent_id: "loop1" }),
  a("over", { state: "ended" }), a("over_kid", { parent_id: "over", last_utc: at(3) }), a("top_done", { state: "ended", parent_id: "top" })];
const row = (r) => `${r.agent.id}:${r.depth}${r.context ? ":context" : ""}`;
const tree = V.agentTree(agents);
out.tree = tree.live.map(row).sort();
out.kid_after_parent = tree.live.map((r) => r.agent.id).join().includes("top,kid,grandkid");
out.ended = tree.ended.map(row).sort();
out.filtered = V.agentTree(agents, { harness: "codex" }).live.map(row);

// Writing to a session.
const talk = (x, more) => V.panelHtml({ type: "agent", id: x.id }, snap({ agents: [x, a("boss")] }), ui(more));
out.talk = { open: talk(a("s", { listening: true })).includes("wakes up when you send"), away: talk(a("s")).includes("waits until it looks"), ended: talk(a("s", { state: "ended" })).includes("desk-talk"),
  helper: talk(a("s", { parent_id: "boss" })).includes("desk-talk"), evil: talk(a("s"), { drafts: new Map([["say:s", { text: `</textarea>${typed}` }]]) }).includes("<img"),
  not_a_lost_answer: V.needsHtml(snap(), ui({ drafts: new Map([["say:s", { text: "half a message" }]]) })).includes("half a message"),
  header: V.listeningHtml(snap({ agents: [a("s", { listening: true, title: evil }), a("quiet")] })).match(/<button/g).length,
  read: talk(a("s"), { detail: { id: "s", status: "ready", data: { messages: [{ role: "agent", text: "older", utc: at(3) }, { role: "agent", text: "newest", utc: at(1) }], said: [{ text: "from me", sent_utc: at(2), read_utc: at(2) }] } } }).match(/newest|from me|\bolder|, read/g).join() };

// What can be answered.
const card = (x, more) => V.questionCard(x, snap({ agents: [a("a1", { folder: "/made/up/garden" })], threads: [t("t1")] }), ui(more));
const controls = (h) => (h.match(/data-(pick|draft|send)=/g) || []).length;
out.normal = [controls(card(q("1"))), card(q("1")).split("Recommended").length - 1, card(q("1")).includes("Y is quicker")];
out.approval = [controls(card(q("1", { kind: "approval" }))), card(q("1", { kind: "approval" })).includes("Answer in the terminal: Claude, “Agent a1”, folder garden")];
out.found = [controls(card(q("1", { source: "found" }))), card(q("1", { source: "found" })).includes("Seen in the terminal, may be incomplete")];
out.unknown_kind = controls(card(q("1", { kind: "surprise" })));
out.asked_part = V.askedPart("Long story.\n\n## Plan\nMore.\n\n**Shall we** start?\n\nThe rest can wait.");
out.route = ["#desk", "#desk/agent/claude%3Aab%2Fc", "#desk/agent/%E0%A4%A", "#desk/other/1", "#chat", ""].map(V.parseHash);
out.round_trip = V.parseHash(V.makeHash({ type: "agent", id: evil })).id === evil;

// The page itself, on a small stand-in for the browser.
function part(name) {
  return { dataset: { desk: name }, innerHTML: "", textContent: "", hidden: false, writes: 0, focus() {}, contains: () => false, setAttribute() {}, handlers: {},
    addEventListener(type, fn) { this.handlers[type] = fn; }, querySelectorAll: () => [], querySelector: () => null };
}
globalThis.document = { visibilityState: "visible", activeElement: null, body: {}, handlers: {}, addEventListener(type, fn) { this.handlers[type] = fn; } };
globalThis.window = { addEventListener() {} };
globalThis.location = { pathname: "/v2/", search: "", hash: "#desk" };
globalThis.history = { state: null, pushState(s, _, url) { this.state = s; location.hash = url.slice(url.indexOf("#")); }, replaceState() {} };
function page(answers) {
  const names = ["main", "title", "summary", "checked", "listening", "notice", "needs", "threads", "agents", "shade", "panel", "say"].map(part);
  const box = {}, calls = [], root = { ...part("root"), querySelectorAll: (s) => (s === "[data-desk]" ? names : []) };
  const store = { getItem: (k) => box[k] ?? null, setItem: (k, v) => { box[k] = v; } };
  const request = async (path, init) => { calls.push([path, init?.body]); return answers(path, init); };
  const desk = D.createDeskController({ root, request, store, now: () => NOW });
  desk.wire();
  const get = (n) => names.find((x) => x.dataset.desk === n);
  const click = (data) => root.handlers.click({ target: { closest: () => ({ dataset: data }) } });
  const type = (id, value) => root.handlers.input({ target: { value, dataset: { draft: id } } });
  return { desk, get, click, type, calls, store };
}
let live = snap({ questions: [q("1"), q("2", { kind: "approval" })], threads: [t("t1")], agents: [a("a1")] });
let refuse = false;
const p = page(async (path, init) => {
  if (!init) return live;
  if (refuse) throw Object.assign(new Error("Closed"), { status: 409, payload: { error: "This question is already withdrawn" } });
  return { ok: true, question: { answer: { option_id: "x", text: "but [masked]" } } };
});
await p.desk.show();
p.type("1", "half a thought");
await p.click({ pick: "x", id: "1" });
live = snap({ ...live, questions: [q("1", { blocks: "Something else" }), q("2", { kind: "approval" })] });
await p.desk.refresh();
out.draft_kept = [p.get("needs").innerHTML.includes(">\nhalf a thought</textarea>"), p.get("needs").innerHTML.includes("Something else"), /data-pick="x"[^>]*aria-pressed="true"/.test(p.get("needs").innerHTML)];
out.draft_after_reload = [...D.loadDrafts(p.store)][0][1].text;
live = snap({ ...live, questions: [q("1", { text: "Another question?" })] });
await p.desk.refresh();
out.changed_warning = p.get("needs").innerHTML.includes("The question changed after you started writing");
refuse = true;
await p.click({ send: "1" });
out.refused = [p.get("needs").innerHTML.includes("already withdrawn"), p.get("needs").innerHTML.includes("half a thought</textarea>")];
live = snap({ questions: [] });
await p.desk.refresh();
out.closed_keeps_words = p.get("needs").innerHTML.includes("Your unsent words are kept here") && p.get("needs").innerHTML.includes("half a thought");
live = snap({ questions: [q("1"), q("2", { kind: "approval" })] });
refuse = false;
await p.desk.refresh();
await p.click({ send: "1" });
out.sent = p.calls.filter((c) => c[1]).at(-1)[1];
out.receipt = ["Option X", "Leads to X", "but [masked]", "direction, not permission"].every((s) => p.get("needs").innerHTML.includes(s));
out.draft_cleared = D.loadDrafts(p.store).size;
const before = p.calls.length;
p.type("2", "yes, publish");
await p.click({ send: "2" });
out.approval_never_sent = p.calls.length === before;

const empty = page(async () => snap());
await empty.desk.show();
out.empty = [empty.get("summary").textContent, empty.get("needs").innerHTML.includes("Nothing needs you right now"), empty.get("agents").innerHTML.includes("No sessions were found")];
const off = page(async () => { throw Object.assign(new Error("x"), { status: 503, payload: { code: "DESK_OFF", error: "Start KVDeck with the Desk on." } }); });
await off.desk.show();
out.off = [off.get("summary").textContent, off.get("notice").innerHTML.includes("Start KVDeck with the Desk on."), off.get("needs").innerHTML];
let broken = false;
const flaky = page(async () => { if (broken) throw new Error("No connection"); return snap({ questions: [q("1")], omissions: ["Codex: not found", { source: "agy", reason: "unreadable" }] }); });
await flaky.desk.show();
out.omissions = ["Codex: not found", "agy: unreadable"].every((s) => flaky.get("notice").innerHTML.includes(s));
broken = true;
await flaky.desk.refresh();
out.old_data_stays = flaky.get("needs").innerHTML.includes("Question 1?") && flaky.get("notice").innerHTML.includes("may be out of date");
flaky.desk.hide();
const quiet = flaky.calls.length;
await document.handlers.visibilitychange();
await flaky.desk.refresh();
out.hidden_page_reads_nothing = flaky.calls.length === quiet;
console.log(JSON.stringify(out));
process.exit(0);
"""


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class DeskPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        done = subprocess.run(["node", "--input-type=module", "-e", PROGRAM], env={**os.environ, "MODULES": str(MODULES)}, capture_output=True, text=True, timeout=30)
        if done.returncode:
            raise AssertionError(done.stderr[-1500:])
        cls.r = json.loads(done.stdout)

    def test_hostile_text_is_shown_as_text(self):
        self.assertEqual(self.r["unsafe"], 0)
        self.assertTrue(self.r["shown"])

    def test_order(self):
        self.assertEqual(self.r["questions"], ["old", "new", "found_new", "found_old"])
        self.assertEqual(self.r["threads"], [["colder", "cold", "waits", "fresh", "moving", "edge", "undated"], ["parked"], ["done"]])
        self.assertEqual(self.r["summary"], "2 questions for you, 1 more seen in terminals, 4 threads moving, 1 waiting, 2 going cold.")
        self.assertTrue(self.r["parked_reason"])

    def test_agents_and_helpers(self):
        self.assertEqual(self.r["tree"], ["grandkid:2", "kid:1", "loop1:0", "loop2:1", "orphan:0", "over:0:context", "over_kid:1", "top:0"])
        self.assertTrue(self.r["kid_after_parent"])
        self.assertEqual(self.r["ended"], ["over:0", "top:0:context", "top_done:1"])
        self.assertEqual(self.r["filtered"], ["top:0:context", "kid:1:context", "grandkid:2"])

    def test_only_direction_asked_here_can_be_answered(self):
        self.assertEqual(self.r["normal"], [4, 1, True])
        self.assertEqual(self.r["approval"], [0, True])
        self.assertEqual(self.r["found"], [0, True])
        self.assertEqual(self.r["unknown_kind"], 0)
        self.assertTrue(self.r["approval_never_sent"])

    def test_writing_to_a_session(self):
        self.assertEqual(self.r["talk"], {"open": True, "away": True, "ended": False, "helper": False, "evil": False, "not_a_lost_answer": False, "header": 1, "read": "newest,, read,from me,older"})

    def test_draft_survives(self):
        self.assertEqual(self.r["draft_kept"], [True, True, True])
        self.assertEqual(self.r["draft_after_reload"], "half a thought")
        self.assertEqual(self.r["refused"], [True, True])
        self.assertTrue(self.r["changed_warning"] and self.r["closed_keeps_words"])

    def test_answer_shows_what_was_sent(self):
        self.assertEqual(self.r["sent"], {"id": "1", "option_id": "x", "text": "half a thought"})
        self.assertTrue(self.r["receipt"])
        self.assertEqual(self.r["draft_cleared"], 0)

    def test_empty_off_and_broken(self):
        self.assertEqual(self.r["empty"], ["No questions for you, 0 threads moving.", True, True])
        self.assertEqual(self.r["off"], ["The Desk is turned off", True, ""])
        self.assertTrue(self.r["omissions"] and self.r["old_data_stays"] and self.r["hidden_page_reads_nothing"])

    def test_links_and_long_messages(self):
        self.assertEqual([x and x["type"] for x in self.r["route"]], ["", "agent", "", "", None, None])
        self.assertEqual(self.r["route"][1]["id"], "claude:ab/c")
        self.assertTrue(self.r["round_trip"])
        self.assertEqual(self.r["asked_part"], "Shall we start?\n\nThe rest can wait.")


if __name__ == "__main__":
    unittest.main()

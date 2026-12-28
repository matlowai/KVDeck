// The row on the Settings page for the longest time of a run: shown empty for "none", saved as a whole number. Run by test_no_clock_for_the_agent.py.
import assert from "node:assert/strict";
const root = process.argv[2];
const made = {};
const el = (id) => {
  if (made[id]) return made[id];
  const inner = {};
  return (made[id] = {
    id, innerHTML: "", value: "", hidden: true, dataset: {}, style: {}, on: {},
    classList: { toggle() {}, add() {}, remove() {}, contains: () => false },
    addEventListener(name, f) { this.on[name] = f; },
    querySelector: (s) => (s.startsWith("#") ? el(s.slice(1)) : (inner[s] ??= el(`${id} ${s}`))),
    querySelectorAll: () => [], setAttribute() {}, append() {}, appendChild() {}, remove() {}, focus() {}, showModal() {}, close() {},
  });
};
globalThis.window = { addEventListener() {}, location: { href: "" }, matchMedia: () => ({ matches: false, addEventListener() {} }) };
globalThis.document = { getElementById: el, addEventListener() {}, createElement: () => el(`made${Math.random()}`), querySelectorAll: () => [], querySelector: () => null, body: el("body"), documentElement: el("html") };
globalThis.localStorage = { getItem: () => null, setItem() {} };
const sent = [];
let minutes = 0;
const config = () => ({
  values: { agent_minutes: minutes },
  schema: [{ key: "agent_minutes", type: "int", label: "Longest time", description: "none", min: 0, unit: "minutes" }],
});
globalThis.fetch = async (url, how = {}) => {
  if (how.method === "POST") { sent.push(JSON.parse(how.body)); minutes = sent.at(-1).agent_minutes; }
  return { ok: true, status: 200, headers: { get: () => "application/json" }, json: async () => config(), text: async () => JSON.stringify(config()) };
};
const { createSettingsModalController } = await import(`${root}/studio_v2/modules/settings_modal.js`);
const page = createSettingsModalController({ state: { chatTurns: [] } });
page.open("general");
await new Promise((r) => setTimeout(r, 50));
const row = el("set-agent-minutes-row"), field = el("set-agent-minutes-row input");
assert.equal(row.hidden, false);
assert.match(row.innerHTML, /type="number"/);
assert.match(row.innerHTML, /value=""/); // 0 is shown as an empty field
for (const [typed, saved] of [["20", 20], ["", 0]]) {
  await field.on.change({ target: { value: typed } });
  assert.deepEqual(sent.at(-1), { agent_minutes: saved });
  assert.match(row.innerHTML, new RegExp(`value="${saved || ""}"`));
}

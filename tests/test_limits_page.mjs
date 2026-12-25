// Lists of the page that ended without a word. Run by test_limits_page.py.
import assert from "node:assert/strict";
const root = process.argv[2];
const elements = {};
const el = (id) => (elements[id] ??= { innerHTML: "", value: "", dataset: {}, classList: { toggle() {}, add() {}, remove() {}, contains: () => false }, addEventListener() {}, querySelector: () => null, querySelectorAll: () => [], setAttribute() {}, append() {}, appendChild() {} });
globalThis.window = { addEventListener() {}, location: { href: "" } };
globalThis.document = { getElementById: el, addEventListener() {}, createElement: () => ({ style: {}, classList: { add() {} }, setAttribute() {}, append() {}, appendChild() {}, remove() {} }), querySelectorAll: () => [], querySelector: () => null, body: el("body") };
globalThis.localStorage = { getItem: () => null, setItem() {} };
const files = Array.from({ length: 1000 }, (_, i) => ({ path: `src/f${String(i).padStart(4, "0")}.py` }));
let asked = null;
globalThis.fetch = async (url, how = {}) => {
  if (String(url).includes("reflection")) asked = String(how.body || "");
  const body = String(url).includes("files") ? { files } : { ok: true };
  return { ok: true, status: 200, headers: { get: () => "application/json" }, json: async () => body, text: async () => JSON.stringify(body) };
};
const check = {
  async files() {
    const { createWorkspaceFilesDrawer } = await import(`${root}/studio_v2/modules/workspace_files.js`);
    const drawer = createWorkspaceFilesDrawer({});
    await drawer.sync(true);
    const html = el("workspace-files-list").innerHTML;
    assert.equal(html.split("data-ws-open-file").length - 1, 1000); // all of them; with a screen only the rows in sight are drawn (test_file_tree.py)
  },
  async challenge() {
    const { createChallengeDrawerController } = await import(`${root}/studio_v2/modules/challenge_drawer.js`);
    const state = { chatTurns: [] };
    const drawer = createChallengeDrawerController({ state, showToast() {} });
    delete elements["challenge-decision-input"];
    drawer.openForTurn({ content: "word ".repeat(1000) + "THE END IS WRONG" });
    await new Promise((r) => setTimeout(r, 50));
    assert.ok(asked && asked.includes("THE END IS WRONG"), `sent ${asked?.length} characters`);
  },
};
await check[process.argv[3]]();

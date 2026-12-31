/**
 * What agents changed in the files, and what is new since the last commit: the list, and one file with before and after. The same parts
 * stand beside the conversation (agent_files.js) and in the code view (code_view.js).
 */
import { requestJson } from "./api_client.js";
import { escapeHtml, showToast } from "./utils.js";

const AT = "/api/studio/agent/changes";
const CODEMIRROR = "../vendor/codemirror.js";

/** The one list of the page. `on(fn)`: called when it is another one. */
export function createChanges({ call = requestJson, say = showToast } = {}) {
  let now = { files: [], read: [], works: false };
  let git = { files: [], branch: "" };
  const listeners = [];
  const tell = () => listeners.forEach((fn) => fn());
  async function decide(what, files) {
    try {
      // What perhaps the person did goes only as it was shown (`late`, with the mark of its text)
      const late = Object.fromEntries(now.files.filter((f) => f.late && files.includes(f.path)).map((f) => [f.path, f.mark]));
      const res = await call(`${AT}/${what}`, { method: "PUT", body: { files, ...(what === "undo" && Object.keys(late).length ? { late } : {}) } });
      if (res.text) say(res.text);
    } catch (err) {
      say(err.message, true);
    }
    await load();
  }
  async function load() {
    const [mine, commit] = await Promise.all([call(AT).catch(() => null), call("/api/studio/git/summary").catch(() => null)]);
    if (mine?.files) now = mine;
    if (commit?.files) git = commit;
    tell();
  }
  return {
    load, tell,
    on: (fn) => listeners.push(fn),
    files: () => now.files,
    count: () => now.files.filter((f) => !f.aside).length, // without what a command made and Git ignores
    first: () => (now.files.find((f) => !f.command) || now.files[0])?.path, // what was edited, before what a command wrote
    read: () => now.read,
    works: () => now.works,
    git: () => git.files,
    branch: () => git.branch || "",
    row: (path) => now.files.find((f) => f.path === path),
    keep: (paths) => decide("keep", paths),
    undo: (paths) => decide("undo", paths),
    texts: (path, from) => call(from === "git" ? `/api/studio/git/before?path=${encodeURIComponent(path)}` : `${AT}/file?path=${encodeURIComponent(path)}`),
  };
}

/** The one that all parts of the page share. */
export const changes = createChanges();

const button = (what, path, words, sign, off = "") =>
  `<button type="button" class="change-btn" data-${what}="${escapeHtml(path)}" title="${escapeHtml(off || words)}" aria-label="${escapeHtml(`${words}: ${path}`)}"${off ? " disabled" : ""}>${sign}</button>`;

/** Why this file cannot be taken back now, or "". */
export const heldBack = (row, works) => (works ? "The agent is still at work. Stop it first" : row.held ? `${row.held} Open it in the editor` : "");

function rowHtml(row, from, chosen, works) {
  const name = row.path.split("/").pop();
  const dir = row.path.slice(0, -name.length - 1);
  const what = [row.clash ? "conflict" : row.was ? `was ${row.was}` : row.gone ? "deleted" : row.new ? "new" : "", row.late ? "or by you" : ""].filter(Boolean).join(", ");
  const counts = `<span class="diff-add">+${row.added}</span> <span class="diff-del">-${row.removed}</span>`;
  return `<div class="change-row${chosen === `${from} ${row.path}` ? " is-active" : ""}">
    <button type="button" class="change-open" data-change="${escapeHtml(row.path)}" data-from="${from}" title="${escapeHtml(row.path)}"${chosen === `${from} ${row.path}` ? ' aria-current="true"' : ""}>
      <span class="change-name">${escapeHtml(name)} <span class="code-tab-from">${escapeHtml(dir)}</span></span>${what ? `<span class="change-what">${escapeHtml(what)}</span>` : ""}<span class="change-counts">${counts}</span></button>
    ${from === "agent" ? button("undo", row.path, row.late ? `Undo it. ${row.late}` : "Undo what the agent did here", "↶", heldBack(row, works)) + button("keep", row.path, "Keep it", "✓") : ""}</div>`;
}

/**
 * What was edited stands first. What a command wrote, a build for example, can be hundreds of files: it stands below, folded while there is
 * anything else to look at, and open if the file in sight is one of them.
 */
function rowsHtml(all, from, chosen, works, command) {
  const [rows, aside] = [all.filter((f) => !f.aside), all.filter((f) => f.aside)];
  if (aside.length) {
    const open = !rows.length || aside.some((f) => chosen === `${from} ${f.path}`);
    return `${rows.length ? rowsHtml(rows, from, chosen, works, command) : ""}<details class="change-read" data-fold="${from} aside"${open ? " open" : ""}><summary>Made by a command, and Git ignores them (${aside.length})</summary>${aside.map((f) => rowHtml(f, from, chosen, works)).join("")}</details>`;
  }
  const [own, made] = [rows.filter((f) => !command.has(f.path)), rows.filter((f) => command.has(f.path))];
  const html = (some) => some.map((f) => rowHtml(f, from, chosen, works)).join("");
  if (!own.length || !made.length) return html(rows);
  const open = made.some((f) => chosen === `${from} ${f.path}`);
  return `${html(own)}<details class="change-read" data-fold="${from} command"${open ? " open" : ""}><summary>Written by a command (${made.length})</summary>${html(made)}</details>`;
}

/** `chosen`: "agent src/a.js" or "git src/a.js". `git`: also what is new since the last commit. */
export function changesHtml(list, chosen = "", { git = false } = {}) {
  const files = list.files();
  const works = list.works();
  const back = files.filter((f) => !f.held && !f.late);
  const command = new Set(files.filter((f) => f.command).map((f) => f.path));
  const all = files.length ? `<button type="button" class="change-all" data-undo-all${works || !back.length ? " disabled" : ""}>Undo all</button><button type="button" class="change-all" data-keep-all>Keep all</button>` : "";
  const parts = [`<div class="change-head"><span>By the agent${list.count() ? ` (${list.count()})` : ""}</span>${all}</div>`,
    files.length ? rowsHtml(files, "agent", chosen, works, command) : '<div class="change-none">Nothing waits for you. What an agent changes stands here until you keep it or take it back.</div>'];
  if (list.read().length) {
    parts.push(`<details class="change-read" data-fold="read"><summary>Read by the agent (${list.read().length})</summary>${list.read()
      .map((p) => `<button type="button" class="change-open" data-look="${escapeHtml(p)}" title="${escapeHtml(p)}"><span class="change-name">${escapeHtml(p)}</span></button>`).join("")}</details>`);
  }
  if (git && list.git().length) {
    parts.push(`<div class="change-head"><span>Since the last commit (${list.git().length})</span></div>`,
      rowsHtml(list.git().map((f) => ({ path: f.path, added: f.added, removed: f.deleted, new: /A|\?/.test(f.status), gone: /D/.test(f.status), clash: /U|AA|DD/.test(f.status) })), "git", chosen, false, command));
  }
  return parts.join("");
}

/** Draws the list anew. What the person has opened or folded stays so. */
export function drawList(host, html) {
  const folds = () => [...(host.querySelectorAll?.("details[data-fold]") || [])];
  const open = new Set(folds().filter((d) => d.open).map((d) => d.dataset.fold));
  host.innerHTML = html;
  for (const d of folds()) if (open.has(d.dataset.fold)) d.open = true;
}

/** The buttons of the list and of the pane with one file. `choose(path, from)`, `look(path)`. */
export function wireChanges(host, list, { choose, look, edit = () => {} }) {
  host.addEventListener("click", (ev) => {
    const el = ev.target.closest("button");
    if (!el || el.disabled) return;
    const d = el.dataset;
    if ("change" in d) choose(d.change, d.from);
    else if ("look" in d) look(d.look);
    else if ("keep" in d) list.keep([d.keep]);
    else if ("undo" in d) list.undo([d.undo]);
    else if ("keepAll" in d) list.keep(list.files().map((f) => f.path));
    else if ("undoAll" in d) list.undo(list.files().filter((f) => !f.held && !f.late).map((f) => f.path)); // `late`: the person may have done it, so only with a press of its own
    else if ("edit" in d) edit(d.edit);
  });
}

/** One file with before and after, at its first change. */
export function createDiffPane(host, list) {
  let view = null;
  let shown = "";
  let turn = 0;
  let line = () => 1; // where the person is: at the first change, or where they have pressed or gone with F7 since
  const lines = (text) => (text ?? "").replace(/\r\n?/g, "\n");

  function clear(words = "") {
    turn++;
    view?.destroy();
    view = null;
    shown = "";
    host.innerHTML = words ? `<div class="change-none">${escapeHtml(words)}</div>` : "";
  }

  async function show(path, from = "agent", { always = false } = {}) {
    const row = from === "agent" ? list.row(path) : null;
    const mine = ++turn;
    const [texts, cm, { look }] = await Promise.all([list.texts(path, from), import(CODEMIRROR), import("./code_box_look.js")]).catch((err) => [{ error: err.message }, null, {}]);
    if (mine !== turn) return;
    if (!cm) return clear(texts.error);
    const key = JSON.stringify([path, from, texts.before, texts.now, row?.held, list.works()]);
    if (key === shown && !always) return; // nothing is new: the place where the person reads stays
    view?.destroy();
    view = null;
    shown = key;
    const off = row ? heldBack(row, list.works()) : "";
    host.innerHTML = `<div class="split-pane-toolbar"><span class="mono muted-xs change-path" title="${escapeHtml(path)}">${escapeHtml(path)}</span><span class="change-tools">
      ${row ? `<button type="button" class="btn btn-secondary btn-xs" data-undo="${escapeHtml(path)}" title="${escapeHtml(off || row.late || "Take back what the agent did to this file")}"${off ? " disabled" : ""}>Undo</button>
      <button type="button" class="btn btn-secondary btn-xs" data-keep="${escapeHtml(path)}">Keep</button>` : ""}
      ${texts.now === null ? "" : `<button type="button" class="btn btn-secondary btn-xs" data-edit="${escapeHtml(path)}">Open in the editor</button>`}</span></div><div class="change-text"></div>`;
    const place = host.querySelector(".change-text");
    if (texts.before === null && texts.now === null) {
      place.innerHTML = '<div class="change-none">This file is no text, so it cannot be compared here.</div>';
      return;
    }
    const found = cm.LanguageDescription.matchFilename(cm.languages, path.split("/").pop());
    const language = found ? await found.load().catch(() => []) : [];
    if (mine !== turn) return;
    const [before, now] = [lines(texts.before), lines(texts.now)];
    const common = [...look(cm), cm.lineNumbers(), cm.EditorView.lineWrapping, cm.highlightSpecialChars(), cm.EditorState.readOnly.of(true), language, cm.keymap.of([{ key: "F7", run: cm.goToNextChunk, shift: cm.goToPreviousChunk }]),
      cm.EditorView.contentAttributes.of({ "aria-label": `${path}, before and after. F7 goes to the next change` })];
    const collapseUnchanged = { margin: 3, minSize: 6 };
    if (texts.before === null || texts.now === null) {
      const one = new cm.EditorView({ parent: place, state: cm.EditorState.create({ doc: texts.now === null ? before : now, extensions: common }) });
      view = one; // new or deleted: there is nothing to compare it with
      line = () => one.state.doc.lineAt(one.state.selection.main.head).number;
      return;
    }
    if (place.clientWidth > 1000) {
      view = new cm.MergeView({ parent: place, a: { doc: before, extensions: common }, b: { doc: now, extensions: common }, collapseUnchanged });
    } else {
      view = new cm.EditorView({ parent: place, state: cm.EditorState.create({ doc: now, extensions: [...common, cm.unifiedMergeView({ original: before, mergeControls: false, collapseUnchanged })] }) });
    }
    const b = view.b || view;
    const first = cm.getChunks(b.state)?.chunks[0];
    const at = Math.min(first?.fromB ?? 0, b.state.doc.length);
    line = () => b.state.doc.lineAt(b.state.selection.main.head).number;
    b.dispatch({ selection: { anchor: at }, effects: cm.EditorView.scrollIntoView(at, { y: "center" }) });
  }
  return { show, clear, line: () => line() };
}

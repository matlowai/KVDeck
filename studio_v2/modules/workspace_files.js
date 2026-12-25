/**
 * The files beside the code view: a tree, with signs for what the model has in its memory, what is not saved, what is new, what is hidden.
 */
import { api } from "./api_client.js";
import { above, buildTree, countAbove, openAtFirst, rowsOf } from "./file_tree.js";
import { escapeHtml } from "./utils.js";

export function resolveWorkspaceFileTierLabel(file) {
  const tier = file?.kv_tier ? String(file.kv_tier).trim() : "";
  if (tier) return tier;
  return file?.mounted ? "Mounted" : "—";
}

/** Why a file list is empty: still loading, failed, or really empty. `status` is loading | error | ready. */
export function workspaceFilesEmptyText(status = "ready") {
  if (status === "loading") return "Loading workspace files…";
  if (status === "error") return "Could not load workspace files";
  return "No workspace files";
}

/** `<option>` list for a workspace file picker. */
export function workspaceFileOptionsHtml(files, status = "ready") {
  if (!files?.length) return `<option value="">${workspaceFilesEmptyText(status)}</option>`;
  return files
    .map((f) => {
      const p = escapeHtml(typeof f === "string" ? f : f.path);
      return `<option value="${p}">${p}</option>`;
    })
    .join("");
}

const mark = (cls, words, text = "") => `<span class="${cls}" role="img" aria-label="${escapeHtml(words)}" title="${escapeHtml(words)}">${escapeHtml(text)}</span>`;

/** One row. `is`: {active, focused, unsaved, changed, tier} of a file, {loaded, unsaved, changed} counts of a folder. */
export function rowHtml(row, i, is = {}) {
  const path = escapeHtml(row.path);
  const indent = `style="--depth:${row.depth}"`;
  if (row.kind === "why") return `<div class="ws-file-why" ${indent}>${escapeHtml(row.text)}</div>`;
  const common = `id="ws-row-${i}" role="treeitem" aria-level="${row.depth + 1}" ${indent}`;
  if (row.kind === "folder") {
    const loaded = is.loaded ? mark("ws-file-count", `${is.loaded} of ${row.count} files are in the model's memory`, is.loaded) : "";
    return `<div class="ws-file-item is-folder${is.focused ? " is-focused" : ""}${row.unread ? " is-quiet" : ""}" ${common} aria-expanded="${row.open}" data-ws-folder="${path}" title="${row.unread ? `${path}: left out of searches, and no model gets it by itself` : path}"><span class="ws-file-arrow">›</span><span class="ws-file-name">${escapeHtml(row.name)}</span>${
      is.unsaved && !row.open ? mark("ws-file-dot is-unsaved", "Not saved yet") : ""}${is.changed && !row.open ? mark("ws-file-new", "Changed files in it", "•") : ""}${loaded}</div>`;
  }
  const signs = [
    row.hidden ? `<span class="ws-file-hidden" title="${escapeHtml(row.hidden)}">hidden</span>` : "",
    is.unsaved ? mark("ws-file-dot is-unsaved", "Not saved yet") : "",
    is.changed ? mark(`ws-file-new is-${is.changed.sign}`, is.changed.words, is.changed.sign) : "",
  ].join("");
  const load = row.quiet || row.hidden ? "" : is.tier
    ? `<button type="button" class="ws-file-load is-loaded" tabindex="-1" data-ws-unload="${path}" title="The model has this file in its memory${is.tier === "Mounted" ? "" : ` (${escapeHtml(is.tier)})`}. Press to take it out." aria-label="Take ${path} out of the model's memory"><span class="ws-file-dot" data-kv-tier="${escapeHtml(is.tier)}"></span></button>`
    : `<button type="button" class="ws-file-load" tabindex="-1" data-ws-load="${path}" title="Load into the model's memory" aria-label="Load ${path} into the model's memory">+</button>`;
  return `<div class="ws-file-item${is.active ? " is-active" : ""}${is.focused ? " is-focused" : ""}${row.quiet ? " is-quiet" : ""}" ${common} aria-selected="${Boolean(is.active)}" data-ws-open-file="${path}" title="${path}"><span class="ws-file-name">${escapeHtml(row.name)}</span>${signs}${load}</div>`;
}

/**
 * @param onOpenFile  (path, {stay}): show it. `stay`: the keys stay in the tree
 * @param onKeep      (path): it was pressed twice, so it is more than a look
 * @param onLoad      (path, on): into the model's memory, or out of it
 */
export function createWorkspaceFilesDrawer({ onOpenFile, onKeep = () => {}, onLoad = async () => {}, store = globalThis.localStorage } = {}) {
  const $ = (id) => document.getElementById(id);
  let files = [];
  let rest = [];
  let inside = new Map(); // folders that are not looked into, and what is in them, as far as the person opened them
  let tree = buildTree();
  let status = "loading";
  let project = "";
  let open = null; // folders; null: nobody has opened or closed one here yet
  let filter = "";
  let active = "";
  let focus = 0;
  let rows = [];
  let unsaved = []; // files with text that was typed and not saved
  let changed = new Map(); // path -> {sign, words}
  let tiers = null; // path -> tier of its brick, as soon as the state has told it
  const counts = { loaded: new Map(), unsaved: new Map(), changed: new Map() };
  const KEY = () => `kvdeck_v2_open_folders:${project}`;

  function remember() {
    try { store?.setItem(KEY(), JSON.stringify([...open])); } catch { /* a page without storage forgets it with the reload */ }
  }
  function recall() {
    try {
      const kept = JSON.parse(store?.getItem(KEY()) || "null");
      return Array.isArray(kept) ? new Set(kept) : null;
    } catch {
      return null;
    }
  }
  const tierOf = (f) => (tiers ? tiers.get(f.path) || "" : f.kv_tier || (f.mounted ? "Mounted" : ""));
  const rowHeight = () => parseFloat(globalThis.getComputedStyle?.($("workspace-files-list"))?.getPropertyValue("--row")) || 24;

  function count() {
    const there = new Set(files.map((f) => f.path));
    tree = buildTree([...unsaved.filter((p) => !there.has(p)).map((path) => ({ path })), ...files], rest, inside);
    counts.loaded = countAbove(files.filter(tierOf).map((f) => f.path));
    counts.unsaved = countAbove(unsaved);
    counts.changed = countAbove(changed.keys());
  }

  /** The rows anew. `draw` alone is enough when only the place on the screen is another one. */
  function render() {
    const list = $("workspace-files-list");
    if (!list) return;
    if (open === null && files.length) open = openAtFirst(tree, list.clientHeight ? Math.floor(list.clientHeight / rowHeight()) : Infinity);
    rows = rowsOf(tree, open || new Set(), filter);
    focus = Math.max(0, Math.min(focus, rows.length - 1));
    draw();
  }

  function draw() {
    const list = $("workspace-files-list");
    if (!list) return;
    if (!rows.length) {
      list.innerHTML = `<div class="muted-xs" style="padding:10px;">${filter ? "No matching files." : workspaceFilesEmptyText(status)}</div>`;
      return;
    }
    const high = rowHeight();
    const seen = list.clientHeight || Infinity; // a page without a screen draws all
    const top = Math.max(0, Math.min(list.scrollTop || 0, rows.length * high - seen)); // the list may have become shorter
    const first = Math.max(0, Math.floor(top / high) - 10);
    const last = Math.min(rows.length, Math.ceil((top + seen) / high) + 10);
    const html = rows.slice(first, last).map((row, n) => rowHtml(row, first + n, row.kind === "folder"
      ? { focused: first + n === focus, loaded: counts.loaded.get(row.path), unsaved: counts.unsaved.get(row.path), changed: counts.changed.get(row.path) }
      : { focused: first + n === focus, active: row.path === active, unsaved: unsaved.includes(row.path), changed: changed.get(row.path), tier: tierOf(row) })).join("");
    list.innerHTML = `<div class="ws-rows" role="none" style="height:${rows.length * high}px"><div role="none" style="transform:translateY(${first * high}px)">${html}</div></div>`;
    list.setAttribute?.("aria-activedescendant", `ws-row-${focus}`);
  }

  function goTo(i) {
    const list = $("workspace-files-list");
    let to = Math.max(0, Math.min(i, rows.length - 1));
    if (rows[to]?.kind === "why") to = Math.max(0, Math.min(to + (to > focus ? 1 : -1), rows.length - 1));
    focus = to;
    const high = rowHeight();
    if (focus * high < list.scrollTop) list.scrollTop = focus * high;
    else if ((focus + 1) * high > list.scrollTop + list.clientHeight) list.scrollTop = (focus + 1) * high - list.clientHeight;
    draw();
  }

  async function toggle(row, on = !row.open) {
    open ||= new Set();
    if (on) open.add(row.path);
    else open.delete(row.path);
    remember();
    render();
    if (on && row.unread) await lookInto(row.path);
  }
  async function lookInto(folder) {
    const names = await api.namesIn(folder).then((r) => r.names, () => []);
    inside.set(folder, names);
    count();
    render();
  }
  function everyFolder(on) {
    open = new Set();
    if (on) (function walk(at) { for (const f of at.folders.values()) if (!f.unread) { open.add(f.path); walk(f); } })(tree);
    remember();
    render();
  }

  /** This file is the one in the editor: its folders open, and its row comes into sight. */
  function show(path) {
    if (!path) return;
    active = path;
    if (!filter && open) {
      const missing = above(path).filter((f) => !open.has(f));
      missing.forEach((f) => open.add(f));
      if (missing.length) remember();
    }
    render();
    const at = rows.findIndex((r) => r.path === path && r.kind === "file");
    if (at >= 0 && $("workspace-files-list")?.clientHeight) goTo(at);
  }

  async function sync(showForIde) {
    const drawer = $("workspace-files-drawer");
    const toggleBtn = $("btn-workspace-files-toggle");
    if (toggleBtn) toggleBtn.classList.toggle("is-hidden", !showForIde);
    if (!drawer) return;
    drawer.classList.toggle("is-hidden", !showForIde); // on a phone it covers the stage: the list first, then the file
    if (!showForIde) return;
    if (!files.length) {
      status = "loading";
      render();
    }
    await load();
  }

  async function load() {
    try {
      const res = await api.listFiles("", { rest: true });
      files = Array.isArray(res?.files) ? res.files : [];
      rest = Array.isArray(res?.rest) ? res.rest : [];
      if (project !== (res?.root || "")) [project, open, inside] = [res?.root || "", null, new Map()];
      open ??= recall();
      for (const name of rest) if (name.endsWith("/") && open?.has(name.slice(0, -1)) && !inside.has(name.slice(0, -1))) lookInto(name.slice(0, -1));
      status = "ready";
    } catch {
      [files, rest, status] = [[], [], "error"];
    }
    count();
    render();
  }

  async function press(row, { stay = false } = {}) {
    if (!row || row.kind === "why") return;
    if (row.kind === "folder") return toggle(row);
    active = row.path;
    draw();
    onOpenFile?.(row.path, { stay });
  }

  let typed = { text: "", at: 0 };
  function onKey(ev) {
    if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
    const row = rows[focus];
    const folder = row?.kind === "folder";
    if (ev.key === "ArrowDown") goTo(focus + 1);
    else if (ev.key === "ArrowUp") goTo(focus - 1);
    else if (ev.key === "Home") goTo(0);
    else if (ev.key === "End") goTo(rows.length - 1);
    else if (ev.key === "ArrowRight") folder && !row.open ? toggle(row, true) : goTo(focus + 1);
    else if (ev.key === "ArrowLeft") {
      if (folder && row.open && !filter) toggle(row, false);
      else {
        let up = focus;
        while (up > 0 && rows[up].depth >= row.depth) up--;
        goTo(up);
      }
    } else if (ev.key === "Enter" || ev.key === " ") press(row, { stay: ev.key === " " });
    else if (ev.key.length === 1) { // the first letters of a name
      typed = { text: (Date.now() - typed.at < 1000 ? typed.text : "") + ev.key.toLowerCase(), at: Date.now() };
      const start = typed.text.length > 1 ? focus : focus + 1;
      const found = [...rows.slice(start), ...rows.slice(0, start)].find((r) => r.name?.toLowerCase().startsWith(typed.text));
      if (found) goTo(rows.indexOf(found));
    } else return;
    ev.preventDefault();
  }

  function wire() {
    const list = $("workspace-files-list");
    $("btn-workspace-files-toggle")?.addEventListener("click", () => $("workspace-files-drawer")?.classList.toggle("is-hidden"));
    $("workspace-files-filter")?.addEventListener("input", (ev) => {
      filter = ev.target.value.trim();
      if (list) list.scrollTop = 0;
      focus = 0;
      render();
    });
    $("workspace-files-filter")?.addEventListener("keydown", (ev) => {
      if (ev.key === "ArrowDown") { ev.preventDefault(); list?.focus(); }
      if (ev.key === "Enter") press(rows.find((r) => r.kind === "file"));
      if (ev.key === "Escape" && filter) { ev.preventDefault(); ev.target.value = filter = ""; active ? show(active) : render(); }
    });
    $("btn-files-open-all")?.addEventListener("click", () => everyFolder(true));
    $("btn-files-close-all")?.addEventListener("click", () => everyFolder(false));
    list?.addEventListener("scroll", draw);
    list?.addEventListener("keydown", onKey);
    list?.addEventListener("mousedown", (ev) => { // "dblclick" does not come when the rows are drawn anew between the two
      const path = ev.detail === 2 && !ev.target.closest("button") && ev.target.closest("[data-ws-open-file]")?.dataset.wsOpenFile;
      if (path) onKeep(path);
    });
    list?.addEventListener("click", async (ev) => {
      const put = ev.target.closest("[data-ws-load], [data-ws-unload]");
      if (put) {
        ev.stopPropagation();
        put.disabled = true;
        return onLoad(put.dataset.wsLoad || put.dataset.wsUnload, "wsLoad" in put.dataset);
      }
      const el = ev.target.closest(".ws-file-item");
      if (!el) return;
      focus = Number(el.id.slice(7));
      await press(rows[focus]);
    });
  }

  return {
    sync, load, wire, render, show,
    project: () => project,
    setUnsaved(paths) {
      unsaved = paths;
      count();
      render();
    },
    /** path -> {sign: "M" | "A" | "D", words} */
    setChanged(now) {
      changed = now;
      count();
      render();
    },
    /** The bricks that are loaded now. */
    setLoaded(bricks) {
      const now = new Map((bricks || []).filter((b) => b.file).map((b) => [b.file, b.tier || "T1"]));
      if (tiers && now.size === tiers.size && [...now].every(([p, t]) => tiers.get(p) === t)) return;
      tiers = now;
      count();
      render();
    },
  };
}

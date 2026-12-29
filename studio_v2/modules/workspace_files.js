/**
 * The files beside the code view: a tree, with signs for what the model has in its memory, what is not saved, what is new, what is hidden.
 */
import { api } from "./api_client.js";
import { above, buildTree, countAbove, openAtFirst, rowsOf } from "./file_tree.js";
import { bringIntoSight, drawRows, rowHeight } from "./rows_in_sight.js";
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

const more = (path) => `<button type="button" class="ws-file-load ws-file-more" tabindex="-1" data-ws-more title="Rename, delete, new file" aria-label="What to do with ${path}">⋯</button>`;

/** One row. `is`: {active, focused, unsaved, changed, tier} of a file, {loaded, unsaved, changed} counts of a folder. */
export function rowHtml(row, i, is = {}) {
  const path = escapeHtml(row.path);
  const indent = `style="--depth:${row.depth}"`;
  if (row.kind === "why") return `<div class="ws-file-why" ${indent}>${escapeHtml(row.text)}</div>`;
  const common = `id="ws-row-${i}" role="treeitem" draggable="true" aria-level="${row.depth + 1}" ${indent}`;
  if (row.kind === "folder") {
    const loaded = is.loaded ? mark("ws-file-count", `${is.loaded} of ${row.count} files are in the model's memory`, is.loaded) : "";
    return `<div class="ws-file-item is-folder${is.focused ? " is-focused" : ""}${row.unread ? " is-quiet" : ""}" ${common} aria-expanded="${row.open}" data-ws-folder="${path}" title="${row.unread ? `${path}: left out of searches, and no model gets it by itself` : path}"><span class="ws-file-arrow">›</span><span class="ws-file-name">${escapeHtml(row.name)}</span>${
      is.unsaved && !row.open ? mark("ws-file-dot is-unsaved", "Not saved yet") : ""}${is.changed && !row.open ? mark("ws-file-new", "Changed files in it", "•") : ""}${loaded}${more(path)}</div>`;
  }
  const signs = [
    row.hidden ? `<span class="ws-file-hidden" title="${escapeHtml(row.hidden)}">hidden</span>` : "",
    is.unsaved ? mark("ws-file-dot is-unsaved", "Not saved yet") : "",
    is.changed ? mark(`ws-file-new is-${is.changed.sign}`, is.changed.words, is.changed.sign) : "",
  ].join("");
  const load = row.quiet || row.hidden ? "" : is.tier
    ? `<button type="button" class="ws-file-load is-loaded" tabindex="-1" data-ws-unload="${path}" title="The model has this file in its memory${is.tier === "Mounted" ? "" : ` (${escapeHtml(is.tier)})`}. Press to take it out." aria-label="Take ${path} out of the model's memory"><span class="ws-file-dot" data-kv-tier="${escapeHtml(is.tier)}"></span></button>`
    : `<button type="button" class="ws-file-load" tabindex="-1" data-ws-load="${path}" title="Load into the model's memory" aria-label="Load ${path} into the model's memory">+</button>`;
  return `<div class="ws-file-item${is.active ? " is-active" : ""}${is.focused ? " is-focused" : ""}${row.quiet ? " is-quiet" : ""}" ${common} aria-selected="${Boolean(is.active)}" data-ws-open-file="${path}" title="${path}"><span class="ws-file-name">${escapeHtml(row.name)}</span>${signs}${more(path)}${load}</div>`;
}

/**
 * @param onOpenFile  (path, {stay}): show it. `stay`: the keys stay in the tree
 * @param onKeep      (path): it was pressed twice, so it is more than a look
 * @param onLoad      (path, on): into the model's memory, or out of it
 * @param hand        what the person does to files (files_by_hand.js)
 */
export function createWorkspaceFilesDrawer({ onOpenFile, onKeep = () => {}, onLoad = async () => {}, hand = null, store = globalThis.localStorage } = {}) {
  const $ = (id) => document.getElementById(id);
  let files = [];
  let rest = [];
  let empty = [];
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

  function count() {
    const there = new Set(files.map((f) => f.path));
    tree = buildTree([...unsaved.filter((p) => !there.has(p)).map((path) => ({ path })), ...files], rest, inside, empty);
    counts.loaded = countAbove(files.filter(tierOf).map((f) => f.path));
    counts.unsaved = countAbove(unsaved);
    counts.changed = countAbove(changed.keys());
  }

  /** The rows anew. `draw` alone is enough when only the place on the screen is another one. */
  function render() {
    const list = $("workspace-files-list");
    if (!list) return;
    if (open === null && files.length) open = openAtFirst(tree, list.clientHeight ? Math.floor(list.clientHeight / rowHeight(list)) : Infinity);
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
    drawRows(list, rows.length, (i) => {
      const row = rows[i];
      const { path } = row;
      return rowHtml(row, i, row.kind === "folder"
        ? { focused: i === focus, loaded: counts.loaded.get(path), unsaved: counts.unsaved.get(path), changed: counts.changed.get(path) }
        : { focused: i === focus, active: path === active, unsaved: unsaved.includes(path), changed: changed.get(path), tier: tierOf(row) });
    });
    list.setAttribute?.("aria-activedescendant", `ws-row-${focus}`);
  }

  function goTo(i) {
    const list = $("workspace-files-list");
    let to = Math.max(0, Math.min(i, rows.length - 1));
    if (rows[to]?.kind === "why") to = Math.max(0, Math.min(to + (to > focus ? 1 : -1), rows.length - 1));
    focus = to;
    bringIntoSight(list, focus);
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

  /** The folders above it open, and its row comes into sight. */
  function reveal(path) {
    if (!filter && open) {
      const missing = above(path).filter((f) => !open.has(f));
      missing.forEach((f) => open.add(f));
      if (missing.length) remember();
    }
    render();
    const at = rows.findIndex((r) => r.path === path && r.kind !== "why");
    if (at >= 0 && $("workspace-files-list")?.clientHeight) goTo(at);
  }

  /** This file is the one in the editor. */
  function show(path) {
    if (!path) return;
    active = path;
    reveal(path);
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
      empty = Array.isArray(res?.empty) ? res.empty : [];
      if (project !== (res?.root || "")) [project, open, inside] = [res?.root || "", null, new Map()];
      open ??= recall();
      for (const name of rest) if (name.endsWith("/") && open?.has(name.slice(0, -1)) && !inside.has(name.slice(0, -1))) lookInto(name.slice(0, -1));
      status = "ready";
    } catch {
      [files, rest, empty, status] = [[], [], [], "error"];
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

  /** The menu for this row, beside it: for the keyboard and the button on it. */
  function menuAt(i, by = null) {
    const at = (by || document.getElementById(`ws-row-${i}`) || $("workspace-files-list")).getBoundingClientRect();
    hand?.openMenu(rows[i]?.kind === "why" ? null : rows[i], { x: by ? at.left : at.left + 24, y: at.bottom }, $("workspace-files-list"));
  }

  /** Dragging a row onto a folder, or onto a file in it. */
  function wireDrag(list) {
    let row = null;
    let over = null;
    const target = (ev) => {
      const el = ev.target.closest?.(".ws-file-item");
      const to = el ? rows[Number(el.id.slice(7))] : null;
      return { el, folder: !to ? "" : to.kind === "folder" ? to.path : to.path.split("/").slice(0, -1).join("/") };
    };
    const light = (el) => {
      over?.classList.remove("is-over");
      over = el;
      el?.classList.add("is-over");
    };
    list.addEventListener("dragstart", (ev) => {
      row = rows[Number(ev.target.closest?.(".ws-file-item")?.id.slice(7))] || null;
      ev.dataTransfer.setData("application/x-kvdeck-file", "1"); // Firefox drags nothing without a word. No other place takes this one
      ev.dataTransfer.effectAllowed = "move";
    });
    list.addEventListener("dragover", (ev) => {
      if (!row) return;
      ev.preventDefault();
      ev.dataTransfer.dropEffect = "move";
      const { el } = target(ev);
      if (el !== over) light(el);
    });
    list.addEventListener("dragleave", (ev) => { if (!list.contains(ev.relatedTarget)) light(null); });
    list.addEventListener("drop", (ev) => {
      if (!row) return;
      ev.preventDefault();
      const dragged = row;
      row = null;
      light(null);
      hand?.move(dragged, target(ev).folder);
    });
    list.addEventListener("dragend", () => { row = null; light(null); });
  }

  let typed = { text: "", at: 0 };
  function onKey(ev) {
    const row = rows[focus];
    const own = row && row.kind !== "why" ? row : null;
    const act = !hand ? null
      : (ev.ctrlKey || ev.metaKey) && !ev.shiftKey && ev.key.toLowerCase() === "z" ? () => hand.back()
        : ev.key === "ContextMenu" || ev.shiftKey && ev.key === "F10" ? () => menuAt(focus)
          : own && ev.key === "F2" ? () => hand.rename(own)
            : own && (ev.key === "Delete" || ev.metaKey && ev.key === "Backspace") ? () => hand.remove(own) : null;
    if (act) {
      ev.preventDefault();
      ev.stopPropagation?.();
      return void act();
    }
    if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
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
    const folderNow = () => { // beside the file that is chosen in the tree, as in VS Code
      const row = rows[focus];
      return !row || !$("workspace-files-list")?.contains(document.activeElement) && row.path !== active ? "" : row.kind === "folder" ? row.path : row.path.split("/").slice(0, -1).join("/");
    };
    let folder = "";
    for (const [id, isFolder] of [["btn-files-new", false], ["btn-folders-new", true]]) {
      $(id)?.addEventListener("mousedown", () => { folder = folderNow(); }); // the press takes the keys away from the tree
      $(id)?.addEventListener("click", () => { hand?.make(folder, isFolder); folder = ""; });
    }
    if (list && hand) wireDrag(list);
    list?.addEventListener("contextmenu", (ev) => {
      if (!hand) return;
      ev.preventDefault();
      const el = ev.target.closest(".ws-file-item");
      if (el) {
        focus = Number(el.id.slice(7));
        draw();
      }
      hand.openMenu(el ? rows[focus] : null, { x: ev.clientX, y: ev.clientY }, list);
    });
    for (const does of ["wheel", "touchmove"]) list?.addEventListener(does, () => hand?.closeMenu(), { passive: true }); // not "scroll": a list that still rolls out sends it after the tap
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
      const dots = ev.target.closest("[data-ws-more]");
      if (dots) {
        ev.stopPropagation();
        return menuAt(focus, dots);
      }
      await press(rows[focus]);
    });
  }

  return {
    sync, load, wire, render, show, reveal,
    /** Files have other names now: `to(path)` says which. */
    renamed(to) {
      active = to(active);
      if (!open) return;
      open = new Set([...open].map(to));
      remember();
    },
    /** Read again what is in the folders that the person opened although nobody looks into them. */
    async again() {
      await load();
      await Promise.all([...inside.keys()].map(lookInto));
    },
    project: () => project,
    /** All files that can be opened, also those that are no text by their ending. */
    paths: () => [...files.map((f) => f.path), ...rest.filter((r) => !r.endsWith("/"))],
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

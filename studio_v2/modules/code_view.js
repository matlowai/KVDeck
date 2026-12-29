/**
 * What stands around the editor in version 2: the tree of files, the tabs, the menu "Lab", the branch in the status line. The editor itself
 * is the skin `code_ide` (skin_host.js).
 */
import { ask } from "./ask.js";
import { changes, changesHtml, createDiffPane, drawList, wireChanges } from "./changes.js";
import { createEditorTabs } from "./editor_tabs.js";
import { createFilesByHand, nameForBoth, nameNow } from "./files_by_hand.js";
import { createMemoryList, partName } from "./memory_list.js";
import { isPhone } from "./phone.js";
import { api, requestJson } from "./api_client.js";
import { createSearchPane } from "./search_pane.js";
import { createTerminalPanel } from "./terminal_panel.js";
import { escapeHtml, showToast } from "./utils.js";
import { createWorkspaceFilesDrawer } from "./workspace_files.js";

const FILES_CHANGED = /^(files_|undo:|again:|kept_changes|pilot_wrote|agent_run_|coding_agent_turn_done|second_try|kept_by_undo)/;
const GIT = { M: "Changed since the last commit", A: "New since the last commit", D: "Deleted since the last commit", U: "New, Git does not know it yet" };
const NAMES = { diff_tools: "Unsaved lines and tool texts" };

/** What Git says of each changed file, for the tree. */
export function gitSigns(summary) {
  return new Map((summary?.files || []).map((f) => {
    const sign = f.status === "??" ? "U" : /D/.test(f.status) ? "D" : /A/.test(f.status) ? "A" : "M";
    return [f.path, { sign, words: GIT[sign] }];
  }));
}

/** `openTab(id)`: a view of the skin. */
export function createCodeView({ sdk, emitLocal, openTab }) {
  const $ = (id) => document.getElementById(id);
  let shown = false;
  let soon = 0;
  let views = [];
  let unsaved = [];
  let diff = null; // the pane with one file, before and after
  let compared = ["", "agent"]; // the file in it, and since when
  let box = null; // the editor (code_box.js)
  let marked = { path: "" }; // the file in it, and the text before that its marks compare with

  const terminal = createTerminalPanel({ over: () => shown && load() });
  const openFile = (path, { stay } = {}) => emitLocal("open_file", { path, stay: stay || isPhone() }); // on a phone the keyboard waits for a tap in the text
  /** `what()` changes what the model has loaded. */
  async function reload(what, failed) {
    try {
      await what();
    } catch (err) {
      showToast(`${failed}: ${err.message}`, true);
    }
    await sdk.refreshState();
    files.render();
  }
  /** Files got other names, here or by another program: tabs, unsaved text and places go along. Told twice, the second time says nothing. */
  function renamed(names) {
    for (const { from, to } of names) {
      const { now, free } = nameForBoth(nameNow(from, to), unsaved, [...files.paths(), ...tabs.paths()]);
      for (const [was, name] of free) showToast(`Another file is called ${was} now. Your text for the one that is gone is not saved, and stands under ${name}.`);
      emitLocal("files_renamed", { to: now });
      tabs.renamed(now);
      files.renamed(now);
      marked = { path: now(marked.path) };
      compared = [now(compared[0]), compared[1]];
      for (const place of [...behind, ...ahead]) place.path = now(place.path);
    }
    markNews();
  }
  const hand = createFilesByHand({
    renamed,
    changed: () => Promise.all([files.again(), changes.load(), search.again()]),
    settled() {
      const wait = [];
      emitLocal("saves_settled", wait);
      return Promise.all(wait);
    },
    /** A tab with unsaved text stays, and says whether its file is there. */
    gone(path, back) {
      const now = nameNow(path, "");
      if (!back) for (const p of tabs.paths().filter((t) => now(t) !== t)) if (!unsaved.includes(p)) tabs.close(p);
      if (unsaved.includes(marked.path) && now(marked.path) !== marked.path) emitLocal("open_file", { path: marked.path, stay: true });
    },
    reveal(path, { open }) {
      files.reveal(path);
      if (open) {
        tabs.keep(path);
        openFile(path);
        uncover();
      } else $("workspace-files-list")?.focus();
    },
    unsaved: () => unsaved,
  });
  const files = createWorkspaceFilesDrawer({
    hand,
    onOpenFile: openFile,
    onKeep: (path) => tabs.keep(path),
    onLoad: (path, on) => (on ? reload(() => sdk.kv.mountFile(path, "T1"), "Not loaded") : reload(() => sdk.kv.evict(sdk.getState()?.activeBricks?.find((b) => b.file === path)?.id), "Not taken out")),
  });
  const memoryActs = {
    onOpenFile: openFile,
    onTakeOut: (id) => reload(() => sdk.kv.evict(id), "Not taken out"),
    onKeep: (id, on) => reload(() => sdk.kv.pin(id, on), "Not changed"),
    onBack: (id) => reload(() => sdk.kv.mountEntity(id, "T1"), "Not loaded"),
    onMore(id) {
      const st = sdk.getState();
      const loaded = st?.activeBricks?.find((b) => b.id === id);
      const brick = loaded || st?.vaultBricks?.find((b) => b.id === id);
      const name = [brick?.file || id, partName(brick)].filter(Boolean).join(", ");
      import("/forget_file.js").then((m) => m.openFileActions({
        id, name, takeOut: loaded && ((i) => sdk.kv.evict(i)), forget: api.forgetBrick, say: showToast, changed: () => reload(() => {}, ""),
      })).catch((err) => showToast(err.message, true));
    },
  };
  const memory = createMemoryList(memoryActs);

  const tabs = createEditorTabs({
    host: () => $("workspace-stage-tabs"),
    show({ path, view }) {
      if (view === "changes") return compare(...compared);
      if (view) return look(view);
      uncover();
      if (path) return emitLocal("open_file", { path, stay: isPhone() });
      emitLocal("close_file", {});
      openTab("editor");
    },
    moved(tab) {
      $("workspace-review")?.classList.toggle("is-hidden", tab?.view !== "changes");
      $("workspace-skin-host")?.classList.toggle("is-hidden", tab?.view === "changes");
    },
    async leave(path) {
      const answer = await ask(`Save ${path.split("/").pop()} before it closes?`, [["Save", "save"], ["Don't save", "drop"], ["Cancel", null]]);
      if (answer === "save") return new Promise((done) => emitLocal("save_file", { path, done }));
      if (answer === "drop") emitLocal("close_file", { path });
      return answer === "drop";
    },
  });

  const search = createSearchPane({
    hand,
    unsaved: () => unsaved,
    onOpen(path, { stay, ...place }) {
      emitLocal("open_file", { path, ...place, stay: stay || isPhone() });
      if (!stay) uncover();
    },
  });
  /** The sheet of the pane at the left: "files" or "search". */
  function sheet(name) {
    $("workspace-files-drawer")?.classList.remove("is-hidden");
    for (const id of ["files", "changes", "search"]) {
      $(`side-${id}`)?.classList.toggle("is-hidden", id !== name);
      $(`btn-side-${id}`)?.setAttribute("aria-selected", String(id === name));
    }
    if (name === "files") files.render();
    else if (name === "search") search.draw();
    else changes.load();
  }

  /** One file with before and after, in the place of the editor. */
  function compare(path, from) {
    if (!path) return;
    compared = [path, from];
    uncover();
    tabs.view("changes", `${path.split("/").pop()}: changes`);
    diff.show(path, from);
    drawChanges();
  }
  /** Marks beside the lines that are new since the last commit, or where there is none since the agent began. */
  async function markNews() {
    const { path } = marked;
    if (!path || !box) return;
    let [from, words] = ["git", "the last commit"];
    let { before } = await changes.texts(path, from).catch(() => ({ before: null }));
    if (before === null && changes.row(path)) {
      [from, words] = ["agent", "the agent began"];
      ({ before } = await changes.texts(path, from).catch(() => ({ before: null })));
    }
    if (path !== marked.path || marked.before === before && marked.from === from) return;
    marked = { path, before, from };
    box.setBefore(path, before, words);
  }
  function drawChanges() {
    const n = changes.count();
    if ($("btn-side-changes")) $("btn-side-changes").textContent = n ? `Changes (${n})` : "Changes";
    if ($("changes-list")) drawList($("changes-list"), changesHtml(changes, tabs.active()?.view === "changes" ? `${compared[1]} ${compared[0]}` : "", { git: true }));
  }
  changes.on(() => {
    markNews();
    files.setChanged(new Map([...gitSigns({ files: changes.git() }), ...changes.files().map((f) => [f.path, { sign: "✦", words: "Changed by the agent, and you have not looked at it yet" }])]));
    const branch = $("ide-status-branch");
    if (branch) [branch.hidden, branch.textContent] = [!changes.branch(), changes.branch()];
    const there = (compared[1] === "agent" ? changes.files() : changes.git()).some((f) => f.path === compared[0]);
    if (tabs.active()?.view !== "changes") {
      if (!there) tabs.close("/view/changes");
    } else {
      if (there) diff.show(...compared);
      else if (changes.files().length) return compare(changes.first(), "agent"); // this one is decided, so the next
      else tabs.close("/view/changes");
    }
    drawChanges();
  });
  /** `name`: all places with this name. Else what is marked. */
  function startSearch(name, replace) {
    const marked = name || String(window.getSelection?.() || "");
    sheet("search");
    search.start(marked.includes("\n") ? "" : marked.trim(), { whole: Boolean(name), replace });
  }

  sdk.ui.onLocal("unsaved_files", ({ paths }) => {
    unsaved = paths;
    files.setUnsaved(paths);
    search.draw();
    if (shown) tabs.unsaved(paths);
  });
  sdk.ui.onLocal("file_shown", ({ path, was, again }) => {
    files.show(path);
    if (!again) tabs.file(path, was); // else only its text is another one, and the person may be looking at the preview
    marked = { path };
    markNews();
  });
  sdk.subscribe((st) => {
    files.setLoaded(st?.activeBricks);
    memory.set(st?.activeBricks, st?.adapter?.max_model_len, st?.vaultBricks);
  });
  for (const event of ["state_sync", "file_saved"]) {
    sdk.onEvent(event, (ev) => {
      if (ev?.reason === "agent_terminal") terminal.news(ev);
      if (ev?.reason === "files_renamed" && ev.renamed) renamed(ev.renamed);
      if (event === "state_sync" && !FILES_CHANGED.test(String(ev?.reason))) return;
      clearTimeout(soon);
      soon = setTimeout(() => (shown ? load() : changes.load()), 400); // an agent writes several files in a row: once after them, not once for each
    });
  }

  async function load() {
    emitLocal("files_changed", {});
    await Promise.all([files.load(), changes.load(), search.again()]);
  }

  // ---- to where something begins, and back again ----
  let palette = null; // the list of Ctrl+P
  const [behind, ahead] = [[], []]; // places from which the person has jumped
  const askFor = (more) => requestJson("/api/studio/files/defined", { method: "POST", body: { path: box.here().path, text: box.view.state.doc.toString(), ...more } }).then((got) => got.places);
  function jump(place) {
    behind.push(box.here());
    ahead.length = 0;
    emitLocal("open_file", place);
  }
  /** Alt+Left and Alt+Right. */
  function step(from, to) {
    const place = from.pop();
    if (!place) return;
    to.push(box.here());
    emitLocal("open_file", { ...place, length: 0 });
  }
  async function go(what) {
    const { path, line, name, owner } = box.here();
    if (!name) return;
    if (what === "used") return startSearch(name);
    try {
      const places = await askFor({ name, owner, line });
      const at = places[0];
      if (!at) showToast(`No place found where ${name} begins. Shift+F12 shows all places with this name.`);
      else if (at.path === path && at.line === line) startSearch(name); // it begins here, so: where is it used?
      else if (places.length === 1 || at.path === path) jump(at);
      else palette.pick(places.map((p) => ({ label: p.text, category: `${p.path}:${p.line}`, action: () => jump(p) })), `${places.length} places where ${name} begins`);
    } catch (err) {
      showToast(err.message, true);
    }
  }
  /** What begins in the open file, for Ctrl+Shift+O. */
  async function symbols() {
    const { path } = box?.here() || {};
    if (!path) return [];
    return (await askFor({})).map(({ name, line }) => ({ label: name, category: `Line ${line}`, action: () => jump({ path, line }) }));
  }

  /** On a phone the list of files covers the editor. */
  function uncover() {
    if (isPhone()) $("workspace-files-drawer")?.classList.add("is-hidden");
  }
  function look(id) {
    uncover();
    openTab(id);
  }
  function menu(on = $("workspace-lab-menu")?.classList.contains("is-hidden")) {
    $("workspace-lab-menu")?.classList.toggle("is-hidden", !on);
    $("btn-workspace-lab")?.setAttribute("aria-expanded", String(Boolean(on)));
    if (on) $("workspace-lab-menu")?.querySelector("button")?.focus();
  }

  const inSight = () => shown && $("door-workspace")?.classList.contains("is-active");
  function onKey(ev) {
    if (!inSight() || ev.target.closest?.(".xterm")) return; // these keys belong to the shell
    const ctrl = (ev.ctrlKey || ev.metaKey) && !ev.altKey;
    const key = ev.key.toLowerCase();
    if (ctrl && ev.shiftKey && key === "f") startSearch();
    else if (ctrl && ev.shiftKey && key === "h") startSearch("", true);
    else if (ctrl && ev.shiftKey && key === "o") palette?.open("symbols");
    else if (ctrl && ev.shiftKey && key === "e") {
      sheet("files");
      $("workspace-files-list")?.focus();
    } else if (ctrl && ev.shiftKey && key === "g") sheet("changes");
    else if (ctrl && !ev.shiftKey && key === "s" && box?.here().path && !ev.target.closest?.(".cm-content")) // the text has its own key
      emitLocal("save_file", { path: box.here().path, done: () => {} }); // from the search row, the tree or the chat too, and not the browser's own window for it
    else if (ctrl && !ev.shiftKey && key === "b") $("workspace-files-drawer")?.classList.toggle("is-hidden");
    else if (!ev.altKey || ev.ctrlKey || ev.metaKey || ev.shiftKey) return;
    else if (ev.key.toLowerCase() === "w") tabs.active() && tabs.close(tabs.active().key);
    else if (ev.key === "ArrowLeft" || ev.key === "ArrowRight") ev.key === "ArrowLeft" ? step(behind, ahead) : step(ahead, behind);
    else if (ev.key === "PageDown" || ev.key === "PageUp") tabs.step(ev.key === "PageDown" ? 1 : -1);
    else if (/^[1-9]$/.test(ev.key)) tabs.nth(Number(ev.key) - 1);
    else return;
    ev.preventDefault();
    ev.stopPropagation();
  }

  function wire() {
    files.wire();
    tabs.wire();
    search.wire();
    terminal.wire();
    memory.wire();
    diff = createDiffPane($("workspace-review"), changes);
    const edit = (path, place = {}) => emitLocal("open_file", { path, ...place });
    const hands = { choose: compare, look: (path) => edit(path, { stay: true }), edit: (path) => edit(path, { line: diff.line() }) };
    for (const id of ["changes-list", "workspace-review"]) if ($(id)) wireChanges($(id), changes, hands);
    for (const id of ["files", "changes", "search"]) $(`btn-side-${id}`)?.addEventListener("click", () => (id === "search" ? startSearch() : sheet(id)));
    $("btn-workspace-preview")?.addEventListener("click", () => look("preview"));
    $("btn-workspace-lab")?.addEventListener("click", () => menu());
    $("workspace-lab-menu")?.addEventListener("click", (ev) => {
      const id = ev.target.closest("[data-lab]")?.dataset.lab;
      menu(false);
      if (id) look(id);
    });
    $("workspace-lab-menu")?.addEventListener("keydown", (ev) => {
      const all = [...$("workspace-lab-menu").children];
      const step = { ArrowDown: 1, ArrowUp: -1 }[ev.key];
      if (step) all[(all.indexOf(ev.target) + step + all.length) % all.length].focus();
      else if (ev.key === "Escape") { menu(false); $("btn-workspace-lab").focus(); }
      else return;
      ev.preventDefault();
      ev.stopPropagation();
    });
    document.addEventListener("click", (ev) => !ev.target.closest?.("#workspace-lab-menu, #btn-workspace-lab") && menu(false));
    document.addEventListener("mousedown", (ev) => !hand.menuOpen(ev.target) && hand.closeMenu());
    window.addEventListener("keydown", onKey, true); // before the editor, which writes "∑" for Alt+W on some keyboards
    window.addEventListener("focus", () => shown && load()); // another program may have changed files meanwhile
    window.addEventListener("beforeunload", (ev) => unsaved.length && ev.preventDefault());
  }

  return {
    memoryActs,
    /** The editor is made here, so that its marks can be drawn and pressed. */
    async box(create, field, told) {
      box = await create(field, { ...told, look: (path) => compare(path, marked.from), go });
      return box;
    },
    load, wire, startSearch, sheet, terminal, symbols,
    usePalette: (it) => { palette = it; },
    /** For Ctrl+P: {paths, lately}. */
    async files() {
      if (!files.paths().length) await files.load();
      return { paths: files.paths(), lately: tabs.lately() };
    },
    /** The views of the skin: the editor is for the files, the others stand in the menu "Lab" and have a tab while they are open. */
    showViews(all, activeId) {
      views = all;
      const lab = $("workspace-lab-menu");
      if (lab) lab.innerHTML = views.filter((v) => !["editor", "preview"].includes(v.id))
        .map((v) => `<button type="button" class="flyout-item" role="menuitem" data-lab="${escapeHtml(v.id)}">${escapeHtml(NAMES[v.id] || v.label)}</button>`).join("");
      const now = views.find((v) => v.id === activeId);
      if (now && now.id !== "editor") tabs.view(now.id, NAMES[now.id] || now.label);
      else tabs.render();
    },
    async sync(on) {
      shown = on;
      $("workspace-more-views")?.classList.toggle("is-hidden", !on);
      menu(false);
      await files.sync(on);
      terminal.sync();
      if (!on) return;
      tabs.unsaved(unsaved);
      const last = tabs.recall(files.project());
      if (last && !tabs.active()?.view) emitLocal("open_file", { path: last, stay: true });
      await changes.load();
    },
  };
}

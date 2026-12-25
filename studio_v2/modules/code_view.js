/**
 * What stands around the editor in version 2: the tree of files, the tabs, the menu "Lab", the branch in the status line. The editor itself
 * is the skin `code_ide` (skin_host.js).
 */
import { api } from "./api_client.js";
import { ask } from "./ask.js";
import { createEditorTabs } from "./editor_tabs.js";
import { isPhone } from "./phone.js";
import { createSearchPane } from "./search_pane.js";
import { escapeHtml, showToast } from "./utils.js";
import { createWorkspaceFilesDrawer } from "./workspace_files.js";

const FILES_CHANGED = /^(files_|undo:|pilot_wrote|agent_run_|coding_agent_turn_done|second_try|kept_by_undo)/;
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

  const files = createWorkspaceFilesDrawer({
    onOpenFile: (path, { stay } = {}) => emitLocal("open_file", { path, stay: stay || isPhone() }), // on a phone the keyboard waits for a tap in the text
    onKeep: (path) => tabs.keep(path),
    async onLoad(path, on) {
      try {
        if (on) await sdk.kv.mountFile(path, "T1");
        else await sdk.kv.evict(sdk.getState()?.activeBricks?.find((b) => b.file === path)?.id);
      } catch (err) {
        showToast(`${on ? "Not loaded" : "Not taken out"}: ${err.message}`, true);
      }
      await sdk.refreshState();
      files.render();
    },
  });

  const tabs = createEditorTabs({
    host: () => $("workspace-stage-tabs"),
    show({ path, view }) {
      if (view) return look(view);
      uncover();
      if (path) return emitLocal("open_file", { path, stay: isPhone() });
      emitLocal("close_file", {});
      openTab("editor");
    },
    async leave(path) {
      const answer = await ask(`Save ${path.split("/").pop()} before it closes?`, [["Save", "save"], ["Don't save", "drop"], ["Cancel", null]]);
      if (answer === "save") return new Promise((done) => emitLocal("save_file", { path, done }));
      if (answer === "drop") emitLocal("close_file", { path });
      return answer === "drop";
    },
  });

  const search = createSearchPane({
    onOpen(path, { stay, ...place }) {
      emitLocal("open_file", { path, ...place, stay: stay || isPhone() });
      if (!stay) uncover();
    },
  });
  /** The sheet of the pane at the left: "files" or "search". */
  function sheet(name) {
    $("workspace-files-drawer")?.classList.remove("is-hidden");
    for (const id of ["files", "search"]) {
      $(`side-${id}`)?.classList.toggle("is-hidden", id !== name);
      $(`btn-side-${id}`)?.setAttribute("aria-selected", String(id === name));
    }
    if (name === "files") files.render();
    else search.draw();
  }
  function startSearch() {
    const marked = String(window.getSelection?.() || "");
    sheet("search");
    search.start(marked.includes("\n") ? "" : marked.trim());
  }

  sdk.ui.onLocal("unsaved_files", ({ paths }) => {
    unsaved = paths;
    files.setUnsaved(paths);
    if (shown) tabs.unsaved(paths);
  });
  sdk.ui.onLocal("file_shown", ({ path, was }) => {
    files.show(path);
    tabs.file(path, was);
  });
  sdk.subscribe((st) => files.setLoaded(st?.activeBricks));
  for (const event of ["state_sync", "file_saved"]) {
    sdk.onEvent(event, (ev) => {
      if (!shown || (event === "state_sync" && !FILES_CHANGED.test(String(ev?.reason)))) return;
      clearTimeout(soon);
      soon = setTimeout(load, 400); // an agent writes several files in a row: once after them, not once for each
    });
  }

  async function git() {
    const summary = await api.getGitSummary().catch(() => null);
    files.setChanged(gitSigns(summary));
    const branch = $("ide-status-branch");
    if (!branch) return;
    branch.hidden = !summary?.branch;
    branch.textContent = summary?.branch || "";
  }
  async function load() {
    emitLocal("files_changed", {});
    await Promise.all([files.load(), git(), search.again()]);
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
    if (!inSight()) return;
    const ctrl = (ev.ctrlKey || ev.metaKey) && !ev.altKey;
    const key = ev.key.toLowerCase();
    if (ctrl && ev.shiftKey && key === "f") startSearch();
    else if (ctrl && ev.shiftKey && key === "e") {
      sheet("files");
      $("workspace-files-list")?.focus();
    } else if (ctrl && !ev.shiftKey && key === "b") $("workspace-files-drawer")?.classList.toggle("is-hidden");
    else if (!ev.altKey || ev.ctrlKey || ev.metaKey || ev.shiftKey) return;
    else if (ev.key.toLowerCase() === "w") tabs.active() && tabs.close(tabs.active().key);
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
    for (const id of ["files", "search"]) $(`btn-side-${id}`)?.addEventListener("click", () => (id === "search" ? startSearch() : sheet(id)));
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
    window.addEventListener("keydown", onKey, true); // before the editor, which writes "∑" for Alt+W on some keyboards
    window.addEventListener("focus", () => shown && load()); // another program may have changed files meanwhile
    window.addEventListener("beforeunload", (ev) => unsaved.length && ev.preventDefault());
  }

  return {
    load, wire, startSearch, sheet,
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
      if (!on) return;
      tabs.unsaved(unsaved);
      const last = tabs.recall(files.project());
      if (last && !tabs.active()?.view) emitLocal("open_file", { path: last, stay: true });
      await git();
    },
  };
}

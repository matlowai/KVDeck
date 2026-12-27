/**
 * KVDeck Studio v2 — Wave E.1 Dual-Layout Controller & Multi-Project Rail
 *
 * Manages:
 *   - Top-level `Knowledge Work` ("knowledge") vs `Software Engineering` ("engineering") layout modes
 *   - `Conversation Width` ("narrow" | "default" | "wide" | "fill")
 *   - `Conversation Steps` ("default" | "verbose")
 *   - Multi-Project / Multi-Folder grouped left rail (`Pinned`, collapsible `Projects`,
 *     relative timestamps & `+` per folder, `Automations` drawer, `Plugins` shortcut)
 */
import { escapeHtml, showToast } from "./utils.js";

export const LAYOUT_MODE_KEY = "kvdeck_v2_layout_mode";
export const CHAT_WIDTH_KEY = "kvdeck_v2_chat_width";
export const CHAT_STEPS_KEY = "kvdeck_v2_chat_steps";
export const COLLAPSED_PROJECTS_KEY = "kvdeck_v2_collapsed_projects";
export const PINNED_THREADS_KEY = "kvdeck_v2_pinned_threads";
export const ARCHIVED_THREADS_KEY = "kvdeck_v2_archived_threads";

export const VALID_LAYOUT_MODES = new Set(["knowledge", "engineering"]);
export const VALID_CHAT_WIDTHS = new Set(["narrow", "default", "wide", "fill"]);
export const VALID_CHAT_STEPS = new Set(["default", "verbose"]);

export function normalizeLayoutMode(mode) {
  const m = String(mode || "").trim().toLowerCase();
  if (m === "code" || m === "coding" || m === "engineering") return "engineering";
  return VALID_LAYOUT_MODES.has(m) ? m : "knowledge";
}

export function normalizeChatWidth(width) {
  const w = String(width || "").trim().toLowerCase();
  return VALID_CHAT_WIDTHS.has(w) ? w : "default";
}

export function normalizeChatSteps(steps) {
  const s = String(steps || "").trim().toLowerCase();
  return VALID_CHAT_STEPS.has(s) ? s : "default";
}

export function formatRelativeTime(ts, nowMs = Date.now()) {
  if (ts === null || ts === undefined || ts === "") return "";
  let ms = Number(ts);
  if (!Number.isFinite(ms)) {
    ms = Date.parse(String(ts));
  } else if (ms < 1e12) {
    ms *= 1000;
  }
  if (!Number.isFinite(ms) || ms <= 0) return "";
  const diffSec = Math.max(0, Math.floor((nowMs - ms) / 1000));
  if (diffSec < 60) return "now";
  if (diffSec < 3600) return `${Math.floor(diffSec / 60)}m`;
  if (diffSec < 86400) return `${Math.floor(diffSec / 3600)}h`;
  if (diffSec < 86400 * 30) return `${Math.floor(diffSec / 86400)}d`;
  return `${Math.floor(diffSec / (86400 * 30))}mo`;
}

const NO_PROJECT = "code_default"; // the server's name for "none chosen"
const UNNAMED = new Set(["", "New Chat", "Main Workbench"]);

/** A conversation that nobody has named is called after its first question. */
export function talkName(raw) {
  const name = String(raw.title || raw.name || "").trim();
  const first = String(raw.turns?.[0]?.user || "").replace(/\s+/g, " ").trim();
  if (!UNNAMED.has(name)) return name;
  return first ? (first.length > 48 ? `${first.slice(0, 47).trimEnd()}…` : first) : "New chat";
}

/**
 * Pure helper: group threads into `pinned` and collapsible `projects` folders.
 */
export function groupThreadsByProject(
  threads = [],
  {
    defaultProject = "Workspace",
    pinnedIds = [],
    archivedIds = [],
    nowMs = Date.now(),
  } = {},
) {
  const pinSet = new Set(pinnedIds || []);
  const archSet = new Set(archivedIds || []);
  const pinned = [];
  const byProject = new Map();

  const ensureFolder = (name) => {
    const key = String(name || defaultProject || "Workspace").trim() || "Workspace";
    if (!byProject.has(key)) {
      byProject.set(key, { id: key.toLowerCase().replace(/[^a-z0-9_-]+/g, "_"), name: key, threads: [] });
    }
    return byProject.get(key);
  };

  // Always ensure the active workspace project folder exists
  ensureFolder(defaultProject);

  for (const raw of threads || []) {
    if (!raw || !raw.id) continue;
    if (raw.archived || archSet.has(raw.id)) continue;
    const isPinned = Boolean(raw.pinned || pinSet.has(raw.id));
    const given = String(raw.project || raw.project_id || raw.folder || raw.lens_id || "").trim();
    const projectName = given && given !== NO_PROJECT ? given : defaultProject;
    const item = {
      id: String(raw.id),
      title: talkName(raw),
      project: projectName,
      pinned: isPinned,
      relTime: formatRelativeTime(raw.updated_at || raw.updatedAt || raw.created_at || raw.ts, nowMs),
      turnCount: Number(raw.turn_count ?? raw.turns?.length ?? 0),
    };
    if (isPinned) {
      pinned.push(item);
    }
    ensureFolder(projectName).threads.push(item);
  }

  return {
    pinned,
    projects: Array.from(byProject.values()),
  };
}

function readJsonSet(key) {
  try {
    if (typeof localStorage === "undefined") return new Set();
    const raw = localStorage.getItem(key);
    const arr = raw ? JSON.parse(raw) : [];
    return new Set(Array.isArray(arr) ? arr.map(String) : []);
  } catch {
    return new Set();
  }
}

function writeJsonSet(key, setObj) {
  try {
    if (typeof localStorage !== "undefined") {
      localStorage.setItem(key, JSON.stringify(Array.from(setObj)));
    }
  } catch {
    // ignore storage errors
  }
}

export function getSavedLayoutPrefs() {
  let layoutMode = "knowledge";
  let chatWidth = "default";
  let chatSteps = "default";
  try {
    if (typeof localStorage !== "undefined") {
      layoutMode = normalizeLayoutMode(localStorage.getItem(LAYOUT_MODE_KEY) || "knowledge");
      chatWidth = normalizeChatWidth(localStorage.getItem(CHAT_WIDTH_KEY) || "default");
      chatSteps = normalizeChatSteps(localStorage.getItem(CHAT_STEPS_KEY) || "default");
    }
  } catch {
    // ignore
  }
  return { layoutMode, chatWidth, chatSteps };
}

/** Where tools stand in "Knowledge": in a menu, not in sight, but none is missing. In "Engineering" they are at their place in the page. */
const IN_A_MENU = { "composer-hairline-strip": "tools-in-plus", "rail-quick-links": "links-in-more" };
/** Pages that a conversation does not need. In "Knowledge" they are in "More" too, but in the front row while something waits there. */
const IN_MORE = { "nav-desk": "desk-badge", "nav-memory": "", "nav-compare": "", "nav-mission-control": "mission-control-inbox-badge" };
export function placeTools(mode, doc = globalThis.document) {
  const waits = (badge) => Boolean(badge) && doc?.getElementById?.(badge)?.classList?.contains("is-hidden") === false;
  const pages = Object.entries(IN_MORE).map(([name, badge]) => [name, "pages-in-more", waits(badge)]);
  for (const [name, menu, stays] of [...Object.entries(IN_A_MENU), ...pages]) {
    const tools = doc?.getElementById?.(name);
    const there = doc?.getElementById?.(menu);
    if (!tools || !there) continue;
    if (!tools.ownPlace) {
      tools.ownPlace = doc.createComment(name);
      tools.before(tools.ownPlace);
    }
    if (mode === "engineering" || stays) tools.ownPlace.after(tools);
    else there.append(tools);
  }
}

export function applyLayoutPrefs({ layoutMode, chatWidth, chatSteps } = {}) {
  const mode = normalizeLayoutMode(layoutMode);
  const width = normalizeChatWidth(chatWidth);
  const steps = normalizeChatSteps(chatSteps);
  if (typeof document !== "undefined" && document.body) {
    document.body.setAttribute("data-layout", mode);
    document.body.setAttribute("data-chat-width", width);
    document.body.setAttribute("data-chat-steps", steps);
    placeTools(mode);
  }
  try {
    if (typeof localStorage !== "undefined") {
      localStorage.setItem(LAYOUT_MODE_KEY, mode);
      localStorage.setItem(CHAT_WIDTH_KEY, width);
      localStorage.setItem(CHAT_STEPS_KEY, steps);
    }
  } catch {
    // ignore
  }
  return { layoutMode: mode, chatWidth: width, chatSteps: steps };
}

export function createLayoutModesController({
  state,
  onLayoutChanged = () => {},
  onSelectThread = () => {},
  onNewChatInProject = () => {},
  onOpenPlugins = () => {},
  onRunShySleep = () => {},
} = {}) {
  const $ = (id) => document.getElementById(id);
  const collapsedProjects = readJsonSet(COLLAPSED_PROJECTS_KEY);
  const localPinned = readJsonSet(PINNED_THREADS_KEY);
  const localArchived = readJsonSet(ARCHIVED_THREADS_KEY);

  function syncModeButtons() {
    const isEng = state.layoutMode === "engineering";
    $("btn-layout-knowledge")?.classList.toggle("is-active", !isEng);
    $("btn-layout-engineering")?.classList.toggle("is-active", isEng);
    $("btn-layout-knowledge")?.setAttribute("aria-pressed", String(!isEng));
    $("btn-layout-engineering")?.setAttribute("aria-pressed", String(isEng));
  }

  function setLayoutMode(mode, { silent = false } = {}) {
    const applied = applyLayoutPrefs({
      layoutMode: mode,
      chatWidth: state.chatWidth || "default",
      chatSteps: state.chatSteps || "default",
    });
    state.layoutMode = applied.layoutMode;
    syncModeButtons();
    onLayoutChanged(applied);
    if (!silent) {
      showToast(applied.layoutMode === "engineering" ? "Laid out for work on code." : "Laid out for conversation.");
    }
    return applied.layoutMode;
  }

  function setChatWidth(width) {
    const applied = applyLayoutPrefs({
      layoutMode: state.layoutMode || "knowledge",
      chatWidth: width,
      chatSteps: state.chatSteps || "default",
    });
    state.chatWidth = applied.chatWidth;
    onLayoutChanged(applied);
    return applied.chatWidth;
  }

  function setChatSteps(steps) {
    const applied = applyLayoutPrefs({
      layoutMode: state.layoutMode || "knowledge",
      chatWidth: state.chatWidth || "default",
      chatSteps: steps,
    });
    state.chatSteps = applied.chatSteps;
    onLayoutChanged(applied);
    return applied.chatSteps;
  }

  function toggleLocalPin(threadId, forceVal = null) {
    if (!threadId) return false;
    const next = forceVal === null ? !localPinned.has(threadId) : Boolean(forceVal);
    if (next) localPinned.add(threadId);
    else localPinned.delete(threadId);
    writeJsonSet(PINNED_THREADS_KEY, localPinned);
    renderProjectRail();
    return next;
  }

  function toggleLocalArchive(threadId, forceVal = true) {
    if (!threadId) return false;
    if (forceVal) localArchived.add(threadId);
    else localArchived.delete(threadId);
    writeJsonSet(ARCHIVED_THREADS_KEY, localArchived);
    renderProjectRail();
    return forceVal;
  }

  function isThreadPinned(threadId) {
    const t = (state.studioState?.threads || []).find((x) => x.id === threadId);
    return Boolean(t?.pinned || localPinned.has(threadId));
  }

  function isThreadArchived(threadId) {
    const t = (state.studioState?.threads || []).find((x) => x.id === threadId);
    return Boolean(t?.archived || localArchived.has(threadId));
  }

  function renderProjectRail() {
    const pinnedHost = $("sidebar-pinned-threads");
    const projectsHost = $("sidebar-projects-tree");
    const defaultProj =
      state.overview?.workspace?.name ||
      state.studioState?.workspaceName ||
      "KVLink";
    const threads = state.studioState?.threads || [];
    const activeTid = state.studioState?.activeThreadId || null;
    const grouped = groupThreadsByProject(threads, {
      defaultProject: defaultProj,
      pinnedIds: Array.from(localPinned),
      archivedIds: Array.from(localArchived),
    });

    if (pinnedHost) {
      const wrap = $("sidebar-pinned-section");
      if (wrap) wrap.classList.toggle("is-hidden", grouped.pinned.length === 0);
      pinnedHost.innerHTML = grouped.pinned
        .map((t) => {
          const active = t.id === activeTid ? " is-active" : "";
          return `
            <button type="button" class="rail-row${active}" data-rail-thread="${escapeHtml(t.id)}" title="${escapeHtml(t.title)}">
              <span class="rail-pin-dot" aria-hidden="true">★</span>
              <span class="rail-row-label">${escapeHtml(t.title)}</span>
              ${t.relTime ? `<span class="rail-time">${escapeHtml(t.relTime)}</span>` : ""}
            </button>`;
        })
        .join("");
    }

    if (projectsHost) {
      projectsHost.innerHTML = grouped.projects
        .map((proj) => {
          const collapsed = collapsedProjects.has(proj.id);
          const rowsHtml = proj.threads.length
            ? proj.threads
                .map((t) => {
                  const active = t.id === activeTid ? " is-active" : "";
                  return `
                    <button type="button" class="rail-row rail-project-thread${active}" data-rail-thread="${escapeHtml(t.id)}" title="${escapeHtml(t.title)}">
                      <span class="rail-row-label">${escapeHtml(t.title)}</span>
                      ${t.relTime ? `<span class="rail-time">${escapeHtml(t.relTime)}</span>` : ""}
                    </button>`;
                })
                .join("")
            : `<div class="muted-xs" style="padding:3px 10px 4px 20px;">No threads yet</div>`;

          return `
            <div class="rail-project-group${collapsed ? " is-collapsed" : ""}" data-project-group="${escapeHtml(proj.id)}">
              <div class="rail-project-head">
                <button type="button" class="rail-project-toggle" data-toggle-project="${escapeHtml(proj.id)}" aria-expanded="${String(!collapsed)}">
                  <span class="rail-caret">${collapsed ? "▸" : "▾"}</span>
                  <span class="rail-project-name">${escapeHtml(proj.name)}</span>
                </button>
                <button type="button" class="rail-project-add" data-add-project-chat="${escapeHtml(proj.name)}" title="New chat in ${escapeHtml(proj.name)}" aria-label="New chat in ${escapeHtml(proj.name)}">+</button>
              </div>
              <div class="rail-project-body${collapsed ? " is-hidden" : ""}">
                ${rowsHtml}
              </div>
            </div>`;
        })
        .join("");
    }
  }

  function toggleAutomationsDrawer(forceOpen = null) {
    const drawer = $("automations-drawer");
    if (!drawer) return;
    const isCurrentlyOpen = drawer.classList.contains("is-open") && !drawer.classList.contains("is-hidden");
    const open = forceOpen === null ? !isCurrentlyOpen : Boolean(forceOpen);
    drawer.classList.toggle("is-hidden", !open);
    drawer.classList.toggle("is-open", open);
    drawer.setAttribute("aria-hidden", String(!open));
    if (open) renderAutomationsDrawer();
  }

  function renderAutomationsDrawer() {
    const body = $("automations-drawer-body");
    if (!body) return;
    const tasks = state.overview?.background_tasks?.items || [];
    body.innerHTML = `
      <div class="subcard">
        <div class="subcard-title"><span>Scheduled &amp; Local Automations</span><span class="pill pill-emerald">Local-First</span></div>
        <div class="setting-row">
          <div>
            <div class="setting-row-title">SHY Sleep Consolidation</div>
            <div class="setting-row-desc">Decays cold T2/T3 bricks and compacts episodic facts cleanly.</div>
          </div>
          <button type="button" id="btn-auto-run-shy" class="btn btn-secondary btn-xs">Run Now</button>
        </div>
        <div class="setting-row" style="margin-top:8px;">
          <div>
            <div class="setting-row-title">Active Background Jobs (${tasks.length})</div>
            <div class="setting-row-desc">${tasks.length ? tasks.map((t) => escapeHtml(t.label)).join(", ") : "No background automations currently running."}</div>
          </div>
          <span class="pill pill-mono">${tasks.length}</span>
        </div>
      </div>`;
    body.querySelector("#btn-auto-run-shy")?.addEventListener("click", () => onRunShySleep());
  }

  function wire() {
    const saved = getSavedLayoutPrefs();
    state.layoutMode = saved.layoutMode;
    state.chatWidth = saved.chatWidth;
    state.chatSteps = saved.chatSteps;
    applyLayoutPrefs(saved);
    syncModeButtons();

    $("btn-layout-knowledge")?.addEventListener("click", () => setLayoutMode("knowledge"));
    $("btn-layout-engineering")?.addEventListener("click", () => setLayoutMode("engineering"));
    $("rail-quick-links")?.addEventListener("click", () => $("sidebar-more-flyout")?.classList.add("is-hidden"));
    $("btn-rail-automations")?.addEventListener("click", () => toggleAutomationsDrawer());
    $("btn-automations-close")?.addEventListener("click", () => toggleAutomationsDrawer(false));
    $("btn-rail-plugins")?.addEventListener("click", () => onOpenPlugins());

    const handleRailClick = (ev) => {
      const toggleBtn = ev.target.closest("[data-toggle-project]");
      if (toggleBtn) {
        const pid = toggleBtn.dataset.toggleProject;
        if (collapsedProjects.has(pid)) collapsedProjects.delete(pid);
        else collapsedProjects.add(pid);
        writeJsonSet(COLLAPSED_PROJECTS_KEY, collapsedProjects);
        renderProjectRail();
        return;
      }
      const addBtn = ev.target.closest("[data-add-project-chat]");
      if (addBtn) {
        onNewChatInProject(addBtn.dataset.addProjectChat);
        return;
      }
      const thrBtn = ev.target.closest("[data-rail-thread]");
      if (thrBtn) {
        onSelectThread(thrBtn.dataset.railThread);
      }
    };
    $("sidebar-projects-tree")?.addEventListener("click", handleRailClick);
    $("sidebar-pinned-threads")?.addEventListener("click", handleRailClick);
  }

  return {
    wire,
    setLayoutMode,
    setChatWidth,
    setChatSteps,
    toggleLocalPin,
    toggleLocalArchive,
    isThreadPinned,
    isThreadArchived,
    renderProjectRail,
    toggleAutomationsDrawer,
  };
}

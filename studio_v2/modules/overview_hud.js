/**
 * KVDeck Studio v2 — Wave E.1 Floating Overview HUD (Ctrl+Alt+O) & Inline Pre-Composer Diff/Task Bar
 */
import { api } from "./api_client.js";
import { escapeHtml } from "./utils.js";

/** Pure helper: format git summary badge string (`+A -D`). */
export function formatDiffSummaryBadge(git = null) {
  const ins = Number(git?.insertions || 0);
  const del = Number(git?.deletions || 0);
  const files = Number(git?.files_changed || 0);
  return {
    filesChanged: files,
    insertions: ins,
    deletions: del,
    text: `+${ins} -${del}`,
    summary: files === 1 ? "1 file changed" : `${files} files changed`,
  };
}

/** Pure helper: derive Overview Mission-Control Card tiles from `/api/studio/overview`. */
export function buildOverviewCardsModel(overview = null) {
  const git = formatDiffSummaryBadge(overview?.git);
  const ws = overview?.workspace || {};
  const plugins = overview?.plugins || {};
  const subagents = overview?.subagents || {};
  const tasks = overview?.background_tasks || {};
  const logs = overview?.terminal?.recent_logs || [];
  return {
    review: {
      title: "Review",
      badge: git.text,
      sub: git.summary,
      filesChanged: git.filesChanged,
      insertions: git.insertions,
      deletions: git.deletions,
    },
    files: {
      title: "Files",
      count: Number(ws.file_count || 0),
      sub: `${Number(ws.active_bricks || 0)} loaded${ws.idle_work ? ` · ${ws.idle_work}` : ""}`,
    },
    terminal: {
      title: "Terminal",
      count: logs.length,
      sub: logs.length ? `${logs.length} recent log entries` : "Idle log stream",
    },
    plugins: {
      title: "Plugins",
      count: Number(plugins.count || 0),
      sub: `${Number(plugins.webmcp_count || 0)} of the page · ${Number(plugins.mcp_servers_count || 0)} MCP servers`,
    },
    subagents: {
      title: "Subagents",
      count: Number(subagents.count || 0),
      activeCount: Number(subagents.active_count || 0),
      items: Array.isArray(subagents.items) ? subagents.items : [],
    },
    backgroundTasks: {
      title: "Background Tasks",
      count: Number(tasks.count || 0),
      runningCount: Number(tasks.running_count || 0),
      items: Array.isArray(tasks.items) ? tasks.items : [],
    },
  };
}

/** Pure helper: compute quiet Inline Pre-Composer Diff & Task Bar state. */
export function buildPreComposerBarState(overview = null, { layoutMode = "knowledge" } = {}) {
  const git = formatDiffSummaryBadge(overview?.git);
  const running = Number(overview?.background_tasks?.running_count || 0);
  const isEng = layoutMode === "engineering";
  const files = git.filesChanged > 0;
  const show = Boolean(isEng && (files || running > 0));
  return {
    show,
    files,
    filesText: git.summary,
    diffBadge: git.text,
    insertions: git.insertions,
    deletions: git.deletions,
    runningTasks: running,
    tasksText: running === 1 ? "1 task running" : `${running} tasks running`,
  };
}

export function createOverviewHudController({
  state,
  onOpenReview = () => {},
  onOpenFiles = () => {},
  onOpenTasks = () => {},
  onOpenPlugins = () => {},
  onOverviewUpdated = () => {},
} = {}) {
  const $ = (id) => document.getElementById(id);
  let open = false;
  let refreshing = false;
  let again = false; // asked for once more while it was being read: the files may have changed since

  function renderPreComposerBar() {
    const bar = $("pre-composer-diff-bar");
    if (!bar) return;
    const model = buildPreComposerBarState(state.overview, { layoutMode: state.layoutMode || "knowledge" });
    bar.classList.toggle("is-hidden", !model.show);
    if (!model.show) return;
    bar.innerHTML = `
      <div class="pre-bar-left">
        ${model.files ? `<span class="pre-bar-files" title="Since the last commit">${escapeHtml(model.filesText)}</span>
        <span class="diff-add">+${model.insertions}</span>
        <span class="diff-del">-${model.deletions}</span>
        <button type="button" class="btn btn-ghost btn-xs" data-pre-act="review">Review</button>` : ""}
      </div>
      <div class="pre-bar-right">
        ${model.runningTasks > 0 ? `<button type="button" class="pre-bar-tasks-btn" data-pre-act="tasks" title="Tasks and events of KVDeck">
          <span class="status-dot dot-live"></span>
          <span>${escapeHtml(model.tasksText)}</span>
        </button>` : ""}
        <button type="button" class="btn btn-ghost btn-xs" data-pre-act="overview" title="Overview (Ctrl+Alt+O)">Overview</button>
      </div>
    `;
  }

  function renderHudCard() {
    const card = $("overview-hud-card");
    if (!card) return;
    card.classList.toggle("is-hidden", !open);
    card.setAttribute("aria-hidden", String(!open));
    if (!open) return;

    const m = buildOverviewCardsModel(state.overview);
    const branch = state.overview?.git?.branch ? ` · ${state.overview.git.branch}` : "";
    const subList = m.subagents.items.length
      ? m.subagents.items
          .slice(0, 6)
          .map(
            (s) =>
              `<div class="ov-list-row"><span>${escapeHtml(s.name)}</span><span class="pill pill-mono">${escapeHtml(s.status)}</span></div>`,
          )
          .join("")
      : `<div class="muted-xs">No active subagents</div>`;

    const taskList = m.backgroundTasks.items.length
      ? m.backgroundTasks.items
          .slice(0, 6)
          .map(
            (t) =>
              `<div class="ov-list-row"><span>${escapeHtml(t.label)}</span><span class="pill pill-mono">${escapeHtml(t.status)}</span></div>`,
          )
          .join("")
      : `<div class="muted-xs">No background tasks running</div>`;

    card.innerHTML = `
      <div class="ov-head">
        <div>
          <div class="ov-title">Overview</div>
          <div class="muted-xs mono">${escapeHtml((state.overview?.workspace?.name || "workspace") + branch)}</div>
        </div>
        <div class="popover-row">
          <button type="button" class="btn btn-ghost btn-xs" data-ov-act="refresh">Refresh</button>
          <button type="button" class="btn btn-ghost btn-xs" data-ov-act="close">Close</button>
        </div>
      </div>

      <div class="ov-tile-grid">
        <button type="button" class="ov-tile" data-ov-act="review">
          <div class="ov-tile-label">Review</div>
          <div class="ov-tile-val mono"><span class="diff-add">+${m.review.insertions}</span> <span class="diff-del">-${m.review.deletions}</span></div>
          <div class="muted-xs">${escapeHtml(m.review.sub)}</div>
        </button>
        <button type="button" class="ov-tile" data-ov-act="files">
          <div class="ov-tile-label">Files</div>
          <div class="ov-tile-val mono">${m.files.count}</div>
          <div class="muted-xs">${escapeHtml(m.files.sub)}</div>
        </button>
        <button type="button" class="ov-tile" data-ov-act="tasks">
          <div class="ov-tile-label">Tasks</div>
          <div class="ov-tile-val mono">${m.terminal.count}</div>
          <div class="muted-xs">${escapeHtml(m.terminal.sub)}</div>
        </button>
        <button type="button" class="ov-tile" data-ov-act="plugins">
          <div class="ov-tile-label">Plugins</div>
          <div class="ov-tile-val mono">${m.plugins.count}</div>
          <div class="muted-xs">${escapeHtml(m.plugins.sub)}</div>
        </button>
      </div>

      <div class="ov-section">
        <div class="ov-section-head"><span>Subagents</span><span class="pill pill-mono">${m.subagents.count}</span></div>
        <div class="ov-list">${subList}</div>
      </div>

      <div class="ov-section">
        <div class="ov-section-head"><span>Background Tasks</span><span class="pill pill-mono">${m.backgroundTasks.count}</span></div>
        <div class="ov-list">${taskList}</div>
      </div>
    `;
  }

  async function refresh() {
    if (refreshing) {
      again = true;
      return state.overview;
    }
    refreshing = true;
    try {
      let snap;
      do {
        again = false;
        snap = await api.getOverview();
      } while (again);
      state.overview = snap;
      renderPreComposerBar();
      if (open) renderHudCard();
      onOverviewUpdated(snap);
      return snap;
    } catch {
      return state.overview;
    } finally {
      refreshing = false;
    }
  }

  function toggle(forceOpen = null) {
    open = forceOpen === null ? !open : Boolean(forceOpen);
    renderHudCard();
    if (open) refresh().catch(() => {});
    return open;
  }

  function wire() {
    $("btn-chat-overview")?.addEventListener("click", (ev) => {
      ev.stopPropagation();
      toggle();
    });

    $("pre-composer-diff-bar")?.addEventListener("click", (ev) => {
      const btn = ev.target.closest("[data-pre-act]");
      if (!btn) return;
      const act = btn.dataset.preAct;
      if (act === "review") onOpenReview();
      else if (act === "tasks") onOpenTasks();
      else if (act === "overview") toggle(true);
    });

    $("overview-hud-card")?.addEventListener("click", (ev) => {
      const btn = ev.target.closest("[data-ov-act]");
      if (!btn) return;
      const act = btn.dataset.ovAct;
      if (act === "close") toggle(false);
      else if (act === "refresh") refresh().catch(() => {});
      else if (act === "review") {
        toggle(false);
        onOpenReview();
      } else if (act === "files") {
        toggle(false);
        onOpenFiles();
      } else if (act === "tasks") {
        toggle(false);
        onOpenTasks();
      } else if (act === "plugins") {
        toggle(false);
        onOpenPlugins();
      }
    });

    document.addEventListener("click", (ev) => {
      if (open && !ev.target.closest("#overview-hud-card") && !ev.target.closest("#btn-chat-overview")) {
        toggle(false);
      }
    });

    window.addEventListener("keydown", (ev) => {
      if ((ev.ctrlKey || ev.metaKey) && ev.altKey && ev.key.toLowerCase() === "o") {
        ev.preventDefault();
        toggle();
      } else if (ev.key === "Escape" && open) {
        toggle(false);
      }
    });
  }

  return { wire, refresh, toggle, renderPreComposerBar, renderHudCard, isOpen: () => open };
}

/**
 * KVDeck Studio v2 — Wave E.1 Drag-Resizable Multi-Tab Right Split Pane
 *
 * Tabs supported alongside Chat:
 *   - `review`: Git Diff Review (per-file +A -D list + syntax-colored unified diff viewer)
 *   - `file`: Open Workspace File / Code viewer (line numbers, Copy, Mount to T1)
 *   - `preview`: Safe Embedded Loopback URL Preview (127.0.0.1 / localhost) & Media Viewer
 *   - `terminal`: Live Studio Event, Background Task & Audit Log stream
 * Includes `Maximize Pane (Ctrl+Shift+M)` and `Toggle Side Panel` controls.
 */
import { api } from "./api_client.js";
import { escapeHtml, showToast } from "./utils.js";

const LOOPBACK_HOSTS = new Set(["127.0.0.1", "localhost", "[::1]", "::1"]);
const IMAGE_EXT_RE = /\.(png|jpe?g|gif|webp|svg|bmp|ico)(\?.*)?$/i;
const VIDEO_EXT_RE = /\.(mp4|webm|ogg)(\?.*)?$/i;

/** Pure helper: validate safe loopback-only preview URLs (blocks external SSRF/exfil URLs). */
export function validateLocalPreviewUrl(rawUrl) {
  const txt = String(rawUrl || "").trim();
  if (!txt) return { ok: false, error: "Enter a local loopback URL (e.g. http://127.0.0.1:8770)" };
  let parsed;
  try {
    parsed = new URL(txt);
  } catch {
    return { ok: false, error: "Invalid URL syntax" };
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    return { ok: false, error: "Only http:// or https:// loopback previews are allowed" };
  }
  const host = String(parsed.hostname || "").toLowerCase();
  if (!LOOPBACK_HOSTS.has(host)) {
    return { ok: false, error: `Blocked non-loopback preview host '${host}' (localhost/127.0.0.1 only)` };
  }
  let mediaKind = "iframe";
  if (IMAGE_EXT_RE.test(parsed.pathname)) mediaKind = "image";
  else if (VIDEO_EXT_RE.test(parsed.pathname)) mediaKind = "video";
  return { ok: true, url: parsed.toString(), host, mediaKind };
}

/** Pure helper: render syntax-colored unified diff HTML safely. */
export function renderUnifiedDiffHtml(diffText = "") {
  const raw = String(diffText || "");
  if (!raw.trim()) {
    return `<div class="muted-xs" style="padding:12px;">No diff changes for this file.</div>`;
  }
  const lines = raw.split(/\r?\n/);
  return `<div class="diff-viewer mono">${lines
    .map((ln) => {
      let cls = "diff-ln";
      if (ln.startsWith("+++") || ln.startsWith("---")) cls += " diff-hdr";
      else if (ln.startsWith("@@")) cls += " diff-hunk";
      else if (ln.startsWith("+")) cls += " diff-line-add";
      else if (ln.startsWith("-")) cls += " diff-line-del";
      return `<div class="${cls}">${escapeHtml(ln || " ")}</div>`;
    })
    .join("")}</div>`;
}

/** Pure tab store for unit testing & controller use. */
export function createSplitTabStore() {
  let tabs = [];
  let activeId = null;
  let open = false;
  let maximized = false;
  let widthPx = 480;
  const getState = () => ({ tabs: tabs.map((t) => ({ ...t })), activeId, open, maximized, widthPx });
  const openTab = (tab) => {
    const id = String(tab.id);
    const existing = tabs.find((t) => t.id === id);
    if (existing) Object.assign(existing, tab);
    else tabs.push({ id, kind: tab.kind || "file", title: tab.title || id, meta: tab.meta || {} });
    activeId = id;
    open = true;
    return getState();
  };
  const closeTab = (id) => {
    tabs = tabs.filter((t) => t.id !== id);
    if (activeId === id) activeId = tabs.length ? tabs[tabs.length - 1].id : null;
    if (!tabs.length) { open = false; maximized = false; }
    return getState();
  };
  const selectTab = (id) => {
    if (tabs.some((t) => t.id === id)) { activeId = id; open = true; }
    return getState();
  };
  const toggleOpen = (v = null) => {
    open = v === null ? !open : Boolean(v);
    if (!open) maximized = false;
    return getState();
  };
  const toggleMaximized = (v = null) => {
    if (!open) open = true;
    maximized = v === null ? !maximized : Boolean(v);
    return getState();
  };
  const setWidth = (px) => { widthPx = Math.max(300, Math.min(960, Number(px) || 480)); return widthPx; };
  return { openTab, closeTab, selectTab, toggleOpen, toggleMaximized, setWidth, getState };
}

export function createRightSplitStageController({ state, onMountFile = async () => {}, timeline } = {}) {
  const $ = (id) => document.getElementById(id);
  const store = createSplitTabStore();
  let gitSummary = null;
  let selectedDiffPath = "";
  let selectedDiffData = null;
  const fileCache = new Map();
  let previewUrl = typeof window !== "undefined" ? `${window.location.origin}/v2/` : "http://127.0.0.1:8770/v2/";
  let previewError = "";

  function syncSplitLayoutClasses() {
    const st = store.getState();
    const wrap = $("chat-workspace-split");
    const pane = $("right-split-pane");
    const resizer = $("right-split-resizer");
    if (wrap) {
      wrap.classList.toggle("is-split-open", st.open);
      wrap.classList.toggle("is-split-maximized", st.open && st.maximized);
    }
    if (pane) {
      pane.classList.toggle("is-hidden", !st.open);
      pane.setAttribute("aria-hidden", String(!st.open));
      if (st.open && !st.maximized) pane.style.width = `${st.widthPx}px`;
      else pane.style.width = "";
    }
    if (resizer) resizer.classList.toggle("is-hidden", !st.open || st.maximized);
    $("btn-chat-toggle-split")?.classList.toggle("is-active", st.open);
    $("btn-split-maximize")?.classList.toggle("is-active", st.maximized);
    $("btn-split-maximize")?.setAttribute("aria-pressed", String(st.maximized));
  }

  function renderTabsBar() {
    const host = $("right-split-tabs");
    if (!host) return;
    const st = store.getState();
    host.innerHTML = st.tabs
      .map(
        (t) => `
        <div class="split-tab${t.id === st.activeId ? " is-active" : ""}" data-split-tab="${escapeHtml(t.id)}">
          <button type="button" class="split-tab-btn" data-select-split-tab="${escapeHtml(t.id)}">${escapeHtml(t.title)}</button>
          <button type="button" class="split-tab-close" data-close-split-tab="${escapeHtml(t.id)}" aria-label="Close tab">×</button>
        </div>`,
      )
      .join("");
  }

  function renderActiveBody(frameId) {
    const body = $("right-split-body");
    if (!body) return;
    const st = store.getState();
    const active = st.tabs.find((t) => t.id === st.activeId);
    if (st.open && active?.kind === "timeline" && state.activeDoor === "chat") {
      return timeline?.()?.show(body, frameId);
    }
    timeline?.()?.close(body);
    if (active?.kind === "timeline") return;
    if (!active) {
      body.innerHTML = `<div class="muted-xs" style="padding:16px;">Open a File, Git Review, Local Preview, or Terminal tab.</div>`;
      return;
    }

    if (active.kind === "view") return active.meta.show(body); // it draws and listens itself
    if (active.kind === "review") {
      const files = gitSummary?.files || [];
      const listHtml = files.length
        ? files
            .map(
              (f) => `
              <button type="button" class="review-file-row${f.path === selectedDiffPath ? " is-active" : ""}" data-review-file="${escapeHtml(f.path)}">
                <span class="pill pill-mono">${escapeHtml(f.status)}</span>
                <span class="review-file-path mono">${escapeHtml(f.path)}</span>
                <span class="mono"><span class="diff-add">+${f.added}</span> <span class="diff-del">-${f.deleted}</span></span>
              </button>`,
            )
            .join("")
        : `<div class="muted-xs" style="padding:8px;">${gitSummary?.is_git_repo === false ? "Workspace is not a git repository." : "Working tree clean — 0 modified files."}</div>`;
      const diffHtml = selectedDiffData
        ? renderUnifiedDiffHtml(selectedDiffData.diff)
        : `<div class="muted-xs" style="padding:12px;">Select a file above to view its unified diff.</div>`;
      body.innerHTML = `
        <div class="split-pane-toolbar">
          <span class="mono muted-xs">${escapeHtml(gitSummary?.branch || "git")} · ${files.length} changed (<span class="diff-add">+${gitSummary?.insertions || 0}</span> <span class="diff-del">-${gitSummary?.deletions || 0}</span>)</span>
          <button type="button" class="btn btn-ghost btn-xs" data-split-act="refresh_review">Refresh</button>
        </div>
        <div class="review-file-list">${listHtml}</div>
        <div class="review-diff-host">${diffHtml}</div>`;
      return;
    }

    if (active.kind === "file") {
      const fpath = active.meta?.path || "";
      const cached = fileCache.get(fpath);
      const content = cached?.content ?? "Loading file…";
      const lines = String(content).split(/\r?\n/);
      const codeHtml = lines
        .map((ln, idx) => `<div class="code-ln"><span class="code-ln-num">${idx + 1}</span><span>${escapeHtml(ln || " ")}</span></div>`)
        .join("");
      body.innerHTML = `
        <div class="split-pane-toolbar">
          <span class="mono muted-xs">${escapeHtml(fpath)}</span>
          <div class="popover-row">
            <button type="button" class="btn btn-ghost btn-xs" data-split-act="copy_file" data-file-path="${escapeHtml(fpath)}">Copy</button>
            <button type="button" class="btn btn-secondary btn-xs" data-split-act="mount_file" data-file-path="${escapeHtml(fpath)}">Mount T1</button>
          </div>
        </div>
        <div class="code-viewer mono">${codeHtml}</div>`;
      return;
    }

    if (active.kind === "preview") {
      const check = validateLocalPreviewUrl(previewUrl);
      let stageHtml = "";
      if (!check.ok || previewError) {
        stageHtml = `<div class="preview-error muted-xs">${escapeHtml(previewError || check.error)}</div>`;
      } else if (check.mediaKind === "image") {
        stageHtml = `<div class="preview-media-wrap"><img src="${escapeHtml(check.url)}" alt="Local media preview" class="preview-media-img" /></div>`;
      } else if (check.mediaKind === "video") {
        stageHtml = `<div class="preview-media-wrap"><video src="${escapeHtml(check.url)}" controls class="preview-media-img"></video></div>`;
      } else {
        stageHtml = `<iframe class="preview-iframe" src="${escapeHtml(check.url)}" title="Local URL Preview" sandbox="allow-scripts allow-same-origin allow-forms"></iframe>`;
      }
      body.innerHTML = `
        <form id="split-preview-form" class="split-preview-bar">
          <input id="split-preview-url" class="input input-sm mono" value="${escapeHtml(previewUrl)}" placeholder="http://127.0.0.1:8770" aria-label="Local preview URL" />
          <button type="submit" class="btn btn-secondary btn-xs">Load</button>
        </form>
        <div class="preview-quick-row">
          <button type="button" class="chip-btn" data-preview-preset="http://127.0.0.1:8770/v2/">:8770 Studio</button>
          <span class="muted-xs">Loopback 127.0.0.1 / localhost only</span>
        </div>
        ${stageHtml}`;
      return;
    }

    if (active.kind === "terminal") {
      const logs = state.overview?.terminal?.recent_logs || [];
      const events = (state.events || []).slice(-20).reverse();
      const tasks = state.overview?.background_tasks?.items || [];
      body.innerHTML = `
        <div class="split-pane-toolbar">
          <span class="mono muted-xs">Terminal &amp; Background Tasks (${tasks.length} jobs)</span>
        </div>
        <div class="terminal-log-box mono">
          ${tasks.map((t) => `<div class="term-row">[task:${escapeHtml(t.status)}] ${escapeHtml(t.label)}</div>`).join("")}
          ${logs.map((l) => `<div class="term-row">[${escapeHtml(l.kind)}] ${escapeHtml(l.message)}</div>`).join("")}
          ${events.map((e) => `<div class="term-row">[ev c${e.cursor ?? 0}] ${escapeHtml(e.kind || e.legacy_type || "event")}</div>`).join("")}
          ${!tasks.length && !logs.length && !events.length ? `<div class="muted-xs">No background logs recorded yet.</div>` : ""}
        </div>`;
    }
  }

  function render(frameId) {
    syncSplitLayoutClasses();
    renderTabsBar();
    renderActiveBody(frameId);
  }

  function openTimeline(frameId) {
    store.openTab({ id: "timeline", kind: "timeline", title: "Timeline" });
    render(frameId);
  }

  function resumeTimeline() {
    if (store.getState().activeId === "timeline") render();
  }

  async function openReviewTab() {
    store.openTab({ id: "review", kind: "review", title: "Review" });
    render();
    try {
      gitSummary = await api.getGitSummary();
      if (gitSummary.files?.length) {
        selectedDiffPath = gitSummary.files.some((f) => f.path === selectedDiffPath)
          ? selectedDiffPath
          : gitSummary.files[0].path;
        selectedDiffData = await api.getGitDiff(selectedDiffPath);
      } else {
        selectedDiffPath = "";
        selectedDiffData = null;
      }
      render();
    } catch (err) {
      showToast(`Git review failed: ${err.message}`, true);
    }
  }

  async function openFileTab(relPath) {
    if (!relPath) return;
    const shortName = String(relPath).split("/").pop() || relPath;
    store.openTab({ id: `file:${relPath}`, kind: "file", title: shortName, meta: { path: relPath } });
    render();
    try {
      const data = await api.readFile(relPath);
      fileCache.set(relPath, data);
      render();
    } catch (err) {
      fileCache.set(relPath, { content: `[Unable to read ${relPath}: ${err.message}]` });
      render();
    }
  }

  /** A tab of another module: `tab.meta.show(host)` fills it. */
  const openView = (tab) => { store.openTab(tab); render(); };
  const closeView = (id) => { store.closeTab(id); render(); };

  function openPreviewTab(url = null) {
    if (url) previewUrl = url;
    previewError = "";
    store.openTab({ id: "preview", kind: "preview", title: "Preview" });
    render();
  }

  function openTerminalTab() {
    store.openTab({ id: "terminal", kind: "terminal", title: "Terminal" });
    render();
  }

  function togglePane(forceOpen = null) {
    const st = store.getState();
    if (!st.open && !st.tabs.length && forceOpen !== false) {
      openReviewTab();
      return true;
    }
    store.toggleOpen(forceOpen);
    render();
    return store.getState().open;
  }

  function toggleMaximize(forceVal = null) {
    const st = store.getState();
    if (!st.tabs.length) {
      openReviewTab();
    }
    store.toggleMaximized(forceVal);
    render();
    return store.getState().maximized;
  }

  function wireDragResizer() {
    const handle = $("right-split-resizer");
    if (!handle) return;
    let dragging = false;
    handle.addEventListener("mousedown", (ev) => {
      ev.preventDefault();
      dragging = true;
      document.body.classList.add("is-resizing-split");
    });
    window.addEventListener("mousemove", (ev) => {
      if (!dragging) return;
      const w = Math.max(300, Math.min(960, window.innerWidth - ev.clientX));
      store.setWidth(w);
      const pane = $("right-split-pane");
      if (pane) pane.style.width = `${w}px`;
    });
    window.addEventListener("mouseup", () => {
      if (!dragging) return;
      dragging = false;
      document.body.classList.remove("is-resizing-split");
    });
  }

  function wire() {
    wireDragResizer();

    $("btn-chat-toggle-split")?.addEventListener("click", () => togglePane());
    $("btn-split-maximize")?.addEventListener("click", () => toggleMaximize());
    $("btn-split-close")?.addEventListener("click", () => togglePane(false));
    $("btn-split-timeline")?.addEventListener("click", () => openTimeline());
    $("btn-split-new-review")?.addEventListener("click", () => openReviewTab());
    $("btn-split-new-preview")?.addEventListener("click", () => openPreviewTab());
    $("btn-split-new-terminal")?.addEventListener("click", () => openTerminalTab());

    $("right-split-tabs")?.addEventListener("click", (ev) => {
      const closeBtn = ev.target.closest("[data-close-split-tab]");
      if (closeBtn) {
        store.closeTab(closeBtn.dataset.closeSplitTab);
        render();
        return;
      }
      const selBtn = ev.target.closest("[data-select-split-tab]");
      if (selBtn) {
        store.selectTab(selBtn.dataset.selectSplitTab);
        render();
      }
    });

    $("right-split-body")?.addEventListener("click", async (ev) => {
      const revBtn = ev.target.closest("[data-review-file]");
      if (revBtn) {
        selectedDiffPath = revBtn.dataset.reviewFile;
        try {
          selectedDiffData = await api.getGitDiff(selectedDiffPath);
        } catch (err) {
          selectedDiffData = { diff: `[Diff error: ${err.message}]` };
        }
        render();
        return;
      }
      const presetBtn = ev.target.closest("[data-preview-preset]");
      if (presetBtn) {
        previewUrl = presetBtn.dataset.previewPreset;
        previewError = "";
        render();
        return;
      }
      const actBtn = ev.target.closest("[data-split-act]");
      if (!actBtn) return;
      const act = actBtn.dataset.splitAct;
      if (act === "refresh_review") {
        await openReviewTab();
      } else if (act === "copy_file") {
        const txt = fileCache.get(actBtn.dataset.filePath)?.content || "";
        navigator.clipboard?.writeText(txt).then(() => showToast("Copied file contents")).catch(() => {});
      } else if (act === "mount_file") {
        await onMountFile(actBtn.dataset.filePath);
      }
    });

    $("right-split-body")?.addEventListener("submit", (ev) => {
      if (ev.target.id !== "split-preview-form") return;
      ev.preventDefault();
      const raw = $("split-preview-url")?.value || "";
      const check = validateLocalPreviewUrl(raw);
      if (!check.ok) {
        previewError = check.error;
        showToast(check.error, true);
      } else {
        previewUrl = check.url;
        previewError = "";
      }
      render();
    });

    window.addEventListener("keydown", (ev) => {
      if ((ev.ctrlKey || ev.metaKey) && ev.shiftKey && ev.key.toLowerCase() === "m") {
        ev.preventDefault();
        toggleMaximize();
      }
    });
  }

  return {
    wire, render, openTimeline, resumeTimeline,
    openReviewTab, openView, closeView, openFileTab, openPreviewTab, openTerminalTab,
    togglePane, toggleMaximize,
    getState: () => store.getState(),
  };
}

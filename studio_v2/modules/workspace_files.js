/**
 * KVDeck Studio v2 — Collapsible Workspace Files Drawer (for Code IDE stage)
 */
import { api } from "./api_client.js";
import { escapeHtml } from "./utils.js";

export function resolveWorkspaceFileTierLabel(file) {
  const tier = file?.kv_tier ? String(file.kv_tier).trim() : "";
  if (tier) return tier;
  return file?.mounted ? "Mounted" : "—";
}

export function createWorkspaceFilesDrawer({ onOpenFile } = {}) {
  const $ = (id) => document.getElementById(id);
  let filesCache = [];
  let activeFilePath = null;

  function render(filterText = "") {
    const listEl = $("workspace-files-list");
    if (!listEl) return;
    const needle = String(filterText || "").trim().toLowerCase();
    const items = filesCache.filter((f) => {
      const p = String(f.path || f || "");
      return !needle || p.toLowerCase().includes(needle);
    });
    if (!items.length) {
      listEl.innerHTML = `<div class="muted-xs" style="padding:10px;">No matching files.</div>`;
      return;
    }
    listEl.innerHTML = items
      .slice(0, 250)
      .map((f) => {
        const p = String(f.path || f || "");
        const activeCls = p === activeFilePath ? " is-active" : "";
        const tier = f?.kv_tier ? String(f.kv_tier).trim() : "";
        const badgeLabel = resolveWorkspaceFileTierLabel(f);
        const dot = tier || f?.mounted
          ? `<span class="ws-file-dot" data-kv-tier="${escapeHtml(badgeLabel)}" title="${tier ? `Mounted in KV (${escapeHtml(tier)})` : "Mounted in KV"}"></span>`
          : "";
        return `<button type="button" class="ws-file-item${activeCls}" data-ws-open-file="${escapeHtml(p)}" title="${escapeHtml(p)}"><span class="ws-file-name">${escapeHtml(p)}</span>${dot}</button>`;
      })
      .join("");
  }

  async function sync(showForIde) {
    const drawer = $("workspace-files-drawer");
    const toggleBtn = $("btn-workspace-files-toggle");
    if (toggleBtn) toggleBtn.classList.toggle("is-hidden", !showForIde);
    if (!drawer) return;
    const narrow = typeof window !== "undefined" && window.innerWidth <= 768;
    drawer.classList.toggle("is-hidden", !showForIde || narrow);
    if (!showForIde) return;
    try {
      const res = await api.listFiles();
      filesCache = Array.isArray(res?.files) ? res.files : [];
    } catch {
      filesCache = [];
    }
    render($("workspace-files-filter")?.value || "");
  }

  function wire() {
    $("btn-workspace-files-toggle")?.addEventListener("click", () => {
      $("workspace-files-drawer")?.classList.toggle("is-hidden");
    });
    $("workspace-files-filter")?.addEventListener("input", (ev) => {
      render(ev.target.value);
    });
    $("workspace-files-list")?.addEventListener("click", (ev) => {
      const btn = ev.target.closest("[data-ws-open-file]");
      if (!btn) return;
      const path = btn.dataset.wsOpenFile;
      if (!path) return;
      activeFilePath = path;
      render($("workspace-files-filter")?.value || "");
      onOpenFile?.(path);
    });
  }

  return { sync, wire, render };
}

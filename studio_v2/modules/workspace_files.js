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

const FILES_SHOWN = 250; // the page stays quick; the list says how many more there are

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

/** A small sign at a file that is hidden from models. Why, if it is not simply named in a rule, stands below: a finger cannot hover. */
export function hiddenSignHtml(why) {
  if (!why) return "";
  const more = why === "Hidden from models." ? "" : `<span class="ws-file-why">${escapeHtml(why)}</span>`;
  return `<span class="ws-file-hidden" title="${escapeHtml(why)}">hidden</span>${more}`;
}

export function createWorkspaceFilesDrawer({ onOpenFile } = {}) {
  const $ = (id) => document.getElementById(id);
  let filesCache = [];
  let filesStatus = "loading";
  let activeFilePath = null;
  let unsaved = []; // files with text that was typed and not saved

  function render(filterText = "") {
    const listEl = $("workspace-files-list");
    if (!listEl) return;
    const needle = String(filterText || "").trim().toLowerCase();
    const there = new Set(filesCache.map((f) => String(f.path || f || "")));
    const items = [...unsaved.filter((p) => !there.has(p)), ...filesCache].filter((f) => {
      const p = String(f.path || f || "");
      return !needle || p.toLowerCase().includes(needle);
    });
    if (!items.length) {
      const why = there.size ? "No matching files." : workspaceFilesEmptyText(filesStatus);
      listEl.innerHTML = `<div class="muted-xs" style="padding:10px;">${why}</div>`;
      return;
    }
    const more = items.length - FILES_SHOWN;
    listEl.innerHTML = items
      .slice(0, FILES_SHOWN)
      .map((f) => {
        const p = String(f.path || f || "");
        const activeCls = p === activeFilePath ? " is-active" : "";
        const tier = f?.kv_tier ? String(f.kv_tier).trim() : "";
        const badgeLabel = resolveWorkspaceFileTierLabel(f);
        const dot = tier || f?.mounted
          ? `<span class="ws-file-dot" data-kv-tier="${escapeHtml(badgeLabel)}" title="${tier ? `Mounted in KV (${escapeHtml(tier)})` : "Mounted in KV"}"></span>`
          : "";
        const mark = unsaved.includes(p) ? `<span class="ws-file-dot is-unsaved" role="img" aria-label="Not saved yet" title="Not saved yet"></span>` : "";
        return `<button type="button" class="ws-file-item${activeCls}" data-ws-open-file="${escapeHtml(p)}" title="${escapeHtml(p)}"><span class="ws-file-name">${escapeHtml(p)}</span>${mark}${dot}${hiddenSignHtml(f?.hidden)}</button>`;
      })
      .join("") + (more > 0 ? `<div class="muted-xs" style="padding:10px;">${more} more ${more === 1 ? "file" : "files"}. Type a part of the name above to find ${more === 1 ? "it" : "them"}.</div>` : "");
  }

  async function sync(showForIde) {
    const drawer = $("workspace-files-drawer");
    const toggleBtn = $("btn-workspace-files-toggle");
    if (toggleBtn) toggleBtn.classList.toggle("is-hidden", !showForIde);
    if (!drawer) return;
    drawer.classList.toggle("is-hidden", !showForIde); // on a phone it covers the stage: the list first, then the file
    if (!showForIde) return;
    if (!filesCache.length) {
      filesStatus = "loading";
      render();
    }
    await load();
  }

  async function load() {
    try {
      const res = await api.listFiles();
      filesCache = Array.isArray(res?.files) ? res.files : [];
      filesStatus = "ready";
    } catch {
      filesCache = [];
      filesStatus = "error";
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

  function setUnsaved(paths) {
    unsaved = paths;
    render($("workspace-files-filter")?.value || "");
  }

  return { sync, load, wire, render, setUnsaved };
}

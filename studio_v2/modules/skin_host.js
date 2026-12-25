/**
 * KVDeck Studio v2 — SKIN_CONTRACT.md Lazy Workspace Host
 *
 * Mounts BOTH trusted `runtime: "module"` built-in skins (`chronicler`, `code_ide`)
 * AND strict `sandbox="allow-scripts" referrerpolicy="no-referrer"` `runtime: "iframe"` skins
 * (`chronicler_craft`, `graph_explorer`, workspace `.kvstudio/skins/*`) over MessageChannel JSON-RPC,
 * plus the lazy 0%-idle-GPU Spatial Lens 3D iframe (`about:blank` on close).
 */
import { createTimelineHost, createTimelineSession } from "./timeline_surface.js";
import { api } from "./api_client.js";
import { buildIframeSandboxAttrs, mountSandboxedIframeSkin } from "./skin_iframe_bridge.js";
import {
  IFRAME_RESERVED_WEBMCP_NAMESPACES,
  createSkinSdkShim,
  resolveSkinTrustMode,
  sanitizeStateForIframe,
  validateIframeToolRegistration,
} from "./skin_sdk_shim.js";
import { escapeHtml, showToast } from "./utils.js";
import { createWorkspaceFilesDrawer } from "./workspace_files.js";

export {
  IFRAME_RESERVED_WEBMCP_NAMESPACES,
  buildIframeSandboxAttrs,
  resolveSkinTrustMode,
  sanitizeStateForIframe,
  validateIframeToolRegistration,
};

export const SPATIAL_LENS_DEFAULT_PATH = "/tools/spatial_lens/index.html";

const BUILTIN_FALLBACKS = {
  code_ide: {
    id: "code_ide",
    name: "Code IDE Workbench",
    base_url: "/skins/code_ide",
    entry: "skin.js",
    styles: "styles.css",
    trust_mode: "module",
    webmcp_namespaces: ["ui", "kv"],
    slots: {
      workbench_tabs: [
        { id: "editor", label: "Editor" },
        { id: "timeline", label: "Timeline" },
        { id: "coding_ab", label: "Coding A/B" },
        { id: "swarm", label: "Swarm" },
        { id: "arena", label: "Arena" },
        { id: "preview", label: "Preview" },
        { id: "diff_tools", label: "Diff & T3" },
        { id: "kv_inspector", label: "KV Inspector" },
      ],
    },
  },
  chronicler: {
    id: "chronicler",
    name: "Chronicler Manuscript",
    base_url: "/skins/chronicler",
    entry: "skin.js",
    styles: "styles.css",
    trust_mode: "module",
    webmcp_namespace: "book",
    slots: {
      workbench_tabs: [
        { id: "binder", label: "Prose" },
        { id: "corkboard", label: "Cards" },
        { id: "outliner", label: "Table" },
        { id: "lore", label: "Lore & Shield" },
      ],
    },
  },
  chronicler_craft: {
    id: "chronicler_craft",
    name: "Chronicler Craft",
    base_url: "/skins/chronicler_craft",
    iframe_entry: "index.html",
    trust_mode: "iframe",
    runtime: "iframe",
    webmcp_namespace: "craft",
    slots: {
      workbench_tabs: [
        { id: "focus", label: "Linguistic Focus" },
        { id: "radar", label: "Concordance & Radar" },
        { id: "targets", label: "Targets & Pacer" },
      ],
    },
  },
  graph_explorer: {
    id: "graph_explorer",
    name: "Knowledge Graph",
    base_url: "/skins/graph_explorer",
    iframe_entry: "index.html",
    trust_mode: "iframe",
    runtime: "iframe",
    webmcp_namespace: "graph",
    slots: {
      workbench_tabs: [
        { id: "canvas", label: "Graph Canvas" },
        { id: "matrix", label: "Edges & Hubs" },
      ],
    },
  },
};

/**
 * Pure helper: lazy 0%-idle-GPU iframe state for Spatial Lens 3D Bus.
 * Strictly resets to `about:blank` when closed so GPU stays at 0% idle.
 */
export function buildSpatialLensFrameState(isOpen, srcPath = SPATIAL_LENS_DEFAULT_PATH) {
  if (Boolean(isOpen)) {
    return {
      mounted: true,
      src: String(srcPath || SPATIAL_LENS_DEFAULT_PATH),
      idleGpuPct: null,
      statusText: "3D Bus (spatial_lens) active",
    };
  }
  return {
    mounted: false,
    src: "about:blank",
    idleGpuPct: 0,
    statusText: "Idle · 0% GPU (lazy iframe unloaded)",
  };
}

export function resolveSkinStylesheetHref(manifest) {
  if (!manifest || manifest.styles === false) return null;
  const baseUrl = String(manifest.base_url || `/skins/${manifest.id}`).replace(/\/$/, "");
  const stylesFile = String(manifest.styles || "styles.css").replace(/^\//, "");
  return stylesFile ? `${baseUrl}/${stylesFile}` : null;
}

/** The editor with colours comes only when a view with a text to edit opens. Without it the plain field goes on. */
async function codeBox(field, told) {
  try {
    return await (await import("./code_box.js")).createCodeBox(field, told);
  } catch (err) {
    showToast(`The editor with colours could not be loaded (${err.message}). The plain one works as well.`, true);
    return null;
  }
}

export function createSkinHostController({
  state,
  onRefreshLight,
  onCloseToChat,
  onReplay,
  onWebMCPToolsChanged,
  onToggleChatDrawer,
} = {}) {
  const $ = (id) => document.getElementById(id);

  let discoveredSkins = [];
  let activeWorkspaceId = null;
  let activeManifest = null;
  let activeTabId = null;
  let activePrimaryHandle = null;
  let activeCompanionHandle = null;
  let activeSkinCssLink = null;
  let activeSpatialIframe = null;
  let showingCraftCompanion = false;

  const getCurrentTheme = () =>
    state?.theme || (typeof document !== "undefined" ? document.documentElement.dataset.theme : "") || "obsidian-dark";

  const { sdk, notifyState, dispatchSseEvent, emitLocal } = createSkinSdkShim({
    state,
    onRefreshState: async () => { await onRefreshLight?.(); return state.studioState; },
    onToast: (msg) => showToast(msg),
    onOpenTab: (tabId) => selectWorkspaceTab(tabId),
    onWebMCPToolsChanged: (tools) => onWebMCPToolsChanged?.(tools),
  });
  const timeline = createTimelineHost(sdk, onReplay);

  async function refreshSkinsManifests() {
    try {
      const res = await api.listSkins();
      discoveredSkins = Array.isArray(res?.skins) ? res.skins : [];
    } catch {
      discoveredSkins = [];
    }
    return discoveredSkins;
  }

  function findSkinManifest(skinId) {
    return discoveredSkins.find((s) => s.id === skinId) || BUILTIN_FALLBACKS[skinId] || null;
  }

  async function mountModuleSkin(manifest, hostEl, initTabId) {
    const baseUrl = String(manifest.base_url || `/skins/${manifest.id}`).replace(/\/$/, "");
    const entry = String(manifest.entry || "skin.js").replace(/^\//, "");
    if (activeSkinCssLink) {
      activeSkinCssLink.remove();
      activeSkinCssLink = null;
    }
    const stylesHref = resolveSkinStylesheetHref(manifest);
    if (stylesHref) {
      const link = document.createElement("link");
      link.rel = "stylesheet";
      link.href = stylesHref;
      link.dataset.v2SkinCss = manifest.id;
      const cssReady = new Promise((resolve) => {
        const timer = setTimeout(resolve, 1200);
        link.onload = () => { clearTimeout(timer); resolve(); };
        link.onerror = () => { clearTimeout(timer); resolve(); };
      });
      document.head.appendChild(link);
      activeSkinCssLink = link;
      await cssReady;
    }
    hostEl.innerHTML = "";
    hostEl.dataset.skin = manifest.id;
    const mod = await import(`${baseUrl}/${entry}`);
    if (typeof mod.mount !== "function") {
      throw new Error(`Skin '${manifest.id}' does not export mount(sdk, container, ctx)`);
    }
    const session = manifest.id === "code_ide" ? createTimelineSession(sdk, onReplay) : null;
    const handle = await mod.mount(session?.sdk || sdk, hostEl, { manifest, activeTabId: initTabId, codeBox });
    const dawHost = hostEl.querySelector("#ide-timeline-daw-host");
    if (session && dawHost) session.attach(dawHost);
    await sdk.webmcp.flushTools(manifest.id);
    return {
      skinId: manifest.id,
      trustMode: "module",
      unmount() {
        try { session?.destroy(); handle?.unmount?.(); } catch { /* ignore */ }
        sdk.webmcp.clearSkinTools(manifest.id);
        if (activeSkinCssLink) { activeSkinCssLink.remove(); activeSkinCssLink = null; }
        hostEl.innerHTML = "";
        delete hostEl.dataset.skin;
      },
    };
  }

  function unmountCompanion() {
    if (activeCompanionHandle) {
      activeCompanionHandle.unmount();
      activeCompanionHandle = null;
    }
    showingCraftCompanion = false;
    const compHost = $("workspace-companion-host");
    const primaryHost = $("workspace-skin-host");
    if (compHost) {
      compHost.innerHTML = "";
      compHost.classList.add("is-hidden");
    }
    if (primaryHost) primaryHost.classList.remove("is-hidden");
  }

  const workspaceFilesDrawer = createWorkspaceFilesDrawer({
    onOpenFile: (path) => emitLocal("open_file", { path }),
  });
  sdk.ui.onLocal("unsaved_files", ({ paths }) => workspaceFilesDrawer.setUnsaved(paths));

  function unmountWorkspace() {
    unmountCompanion();
    workspaceFilesDrawer.sync(false);
    if (activePrimaryHandle) {
      activePrimaryHandle.unmount();
      activePrimaryHandle = null;
    }
    if (activeSpatialIframe) {
      const off = buildSpatialLensFrameState(false);
      activeSpatialIframe.setAttribute("src", off.src);
      activeSpatialIframe.remove();
      activeSpatialIframe = null;
    }
    const hostEl = $("workspace-skin-host");
    if (hostEl) hostEl.innerHTML = "";
    const switcher = $("workspace-stage-switcher");
    if (switcher) switcher.value = "";
    activeWorkspaceId = null;
    activeManifest = null;
    activeTabId = null;
  }

  function renderWorkspaceTopbar() {
    const titleEl = $("workspace-stage-title");
    const tabsEl = $("workspace-stage-tabs");
    const switcher = $("workspace-stage-switcher");
    if (switcher && activeWorkspaceId) {
      if (![...switcher.options].some((o) => o.value === activeWorkspaceId)) {
        const opt = document.createElement("option");
        opt.value = activeWorkspaceId;
        opt.textContent = activeManifest?.name || activeWorkspaceId;
        switcher.appendChild(opt);
      }
      switcher.value = activeWorkspaceId;
    }
    if (titleEl) {
      titleEl.textContent =
        activeWorkspaceId === "spatial_lens"
          ? "Spatial Lens 3D Bus"
          : activeManifest?.name || activeWorkspaceId || "Workspace";
    }
    if (!tabsEl) return;
    if (activeWorkspaceId === "spatial_lens") {
      tabsEl.innerHTML = `<span class="pill pill-emerald mono">Spatial Lens</span>`;
      return;
    }
    const rawTabs = activeManifest?.slots?.workbench_tabs || activeManifest?.tabs || [];
    const tabs = [...rawTabs];
    if (activeWorkspaceId === "chronicler" && !tabs.some((t) => t.id === "craft_companion")) {
      tabs.push({ id: "craft_companion", label: "Craft" });
    }
    tabsEl.innerHTML = tabs
      .map((t) => {
        const isAct = showingCraftCompanion ? t.id === "craft_companion" : t.id === activeTabId;
        return `<button type="button" class="ws-tab${isAct ? " is-active" : ""}" data-ws-tab="${escapeHtml(t.id)}">${escapeHtml(t.label || t.id)}</button>`;
      })
      .join("");
  }

  async function selectWorkspaceTab(tabId) {
    if (!activeWorkspaceId || activeWorkspaceId === "spatial_lens") return;
    if (activeWorkspaceId === "chronicler" && tabId === "craft_companion") {
      showingCraftCompanion = true;
      $("workspace-skin-host")?.classList.add("is-hidden");
      const compHost = $("workspace-companion-host");
      if (compHost) {
        compHost.classList.remove("is-hidden");
        if (!activeCompanionHandle) {
          const craftManifest = findSkinManifest("chronicler_craft");
          if (craftManifest) {
            activeCompanionHandle = mountSandboxedIframeSkin({
              manifest: craftManifest,
              hostEl: compHost,
              initTabId: "focus",
              sdk,
              state,
              emitLocal,
              showToast,
              getCurrentTheme,
              onSwitchToIde: () => mountWorkspace("code_ide").catch(() => {}),
            });
          }
        }
      }
      renderWorkspaceTopbar();
      return;
    }
    if (showingCraftCompanion) unmountCompanion();
    activeTabId = tabId;
    emitLocal("tab_changed", { tabId });
    renderWorkspaceTopbar();
  }

  async function mountWorkspace(workspaceId, { tabId = null } = {}) {
    if (!discoveredSkins.length) await refreshSkinsManifests();
    unmountWorkspace();
    activeWorkspaceId = workspaceId;

    const hostEl = $("workspace-skin-host");
    if (!hostEl) {
      activeWorkspaceId = null;
      return { ok: false, error: "workspace-skin-host missing" };
    }

    if (workspaceId === "spatial_lens") {
      const frameState = buildSpatialLensFrameState(true, SPATIAL_LENS_DEFAULT_PATH);
      const iframe = document.createElement("iframe");
      iframe.id = "v2-spatial-lens-iframe";
      iframe.className = "v2-skin-iframe";
      iframe.setAttribute("referrerpolicy", "no-referrer");
      iframe.setAttribute("title", "Spatial Lens 3D KV Bus");
      iframe.src = frameState.src;
      hostEl.innerHTML = "";
      hostEl.appendChild(iframe);
      activeSpatialIframe = iframe;
      renderWorkspaceTopbar();
      return { ok: true, workspaceId, trustMode: "iframe", frameState };
    }

    const manifest = findSkinManifest(workspaceId);
    if (!manifest) {
      activeWorkspaceId = null;
      hostEl.innerHTML = `<div class="muted-xs" style="padding:24px;">Workspace skin '${escapeHtml(workspaceId)}' not found.</div>`;
      return { ok: false, error: `Unknown workspace: ${workspaceId}` };
    }
    activeManifest = manifest;
    const tabs = manifest.slots?.workbench_tabs || manifest.tabs || [];
    activeTabId = tabId || tabs[0]?.id || null;
    const trustMode = resolveSkinTrustMode(manifest);
    renderWorkspaceTopbar();

    try {
      activePrimaryHandle =
        trustMode === "iframe"
          ? mountSandboxedIframeSkin({
              manifest,
              hostEl,
              initTabId: activeTabId,
              sdk,
              state,
              emitLocal,
              showToast,
              getCurrentTheme,
              onSwitchToIde: () => mountWorkspace("code_ide").catch(() => {}),
            })
          : await mountModuleSkin(manifest, hostEl, activeTabId);
      api.activateSkin(manifest.id).catch(() => {});
      await workspaceFilesDrawer.sync(manifest.id === "code_ide");
      return { ok: true, workspaceId: manifest.id, trustMode };
    } catch (err) {
      activeWorkspaceId = null;
      activeManifest = null;
      activeTabId = null;
      hostEl.innerHTML = `<div class="muted-xs" style="padding:24px;">Failed to mount ${escapeHtml(manifest.name || manifest.id)}: ${escapeHtml(err.message)}</div>`;
      showToast(`Workspace mount failed: ${err.message}`, true);
      return { ok: false, error: err.message };
    }
  }

  function broadcastTheme(themeId) {
    emitLocal("theme_changed", { theme: themeId });
    activePrimaryHandle?.postTheme?.(themeId);
    activeCompanionHandle?.postTheme?.(themeId);
  }

  function wire() {
    $("workspace-stage-switcher")?.addEventListener("change", (ev) => {
      const switcher = ev.target;
      const nextId = switcher?.value;
      if (!nextId || nextId === activeWorkspaceId) return;
      const prevId = activeWorkspaceId;
      Promise.resolve(mountWorkspace(nextId)).then(
        (res) => { if (!res?.ok && switcher) switcher.value = prevId || ""; },
        () => { if (switcher) switcher.value = prevId || ""; },
      );
    });
    $("workspace-stage-tabs")?.addEventListener("click", (ev) => {
      const btn = ev.target.closest("[data-ws-tab]");
      if (btn) selectWorkspaceTab(btn.dataset.wsTab);
    });
    $("btn-workspace-close")?.addEventListener("click", () => { unmountWorkspace(); onCloseToChat?.(); });
    $("btn-workspace-chat-drawer")?.addEventListener("click", () => onToggleChatDrawer?.());
    workspaceFilesDrawer.wire();
  }

  return {
    timeline, mountWorkspace, unmountWorkspace, selectWorkspaceTab, broadcastTheme,
    refreshSkinsManifests, notifyState, dispatchSseEvent,
    getActiveWorkspaceId: () => activeWorkspaceId,
    loadFiles: () => workspaceFilesDrawer.load(),
    openFile: (path) => emitLocal("open_file", { path }),
    getDiscoveredSkins: () => [...discoveredSkins],
    getRegisteredSkinTools: () => sdk.webmcp.listTools(),
    wire,
  };
}

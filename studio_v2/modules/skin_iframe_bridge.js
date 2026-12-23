/**
 * KVDeck Studio v2 — Sandboxed Iframe MessageChannel JSON-RPC Bridge (SKIN_CONTRACT.md)
 */
import { requestJson } from "./api_client.js";
import { outsideSkin } from "./outside_skin.js";
import {
  sanitizeStateForIframe,
  validateIframeToolRegistration,
} from "./skin_sdk_shim.js";

export function buildIframeSandboxAttrs() {
  return {
    sandbox: "allow-scripts",
    referrerpolicy: "no-referrer",
  };
}

export function mountSandboxedIframeSkin({
  manifest,
  hostEl,
  initTabId,
  sdk,
  state,
  emitLocal,
  showToast,
  getCurrentTheme,
  onSwitchToIde,
}) {
  const baseUrl = String(manifest.base_url || `/skins/${manifest.id}`).replace(/\/$/, "");
  const entry = String(manifest.iframe_entry || "index.html").replace(/^\//, "");
  const iframe = document.createElement("iframe");
  const attrs = buildIframeSandboxAttrs();
  iframe.className = "v2-skin-iframe";
  iframe.setAttribute("sandbox", attrs.sandbox);
  iframe.setAttribute("referrerpolicy", attrs.referrerpolicy);
  iframe.setAttribute("title", `${manifest.name || manifest.id} Workspace`);
  const initTheme = getCurrentTheme ? getCurrentTheme() : "obsidian-dark";
  iframe.src = `${baseUrl}/${entry}${entry.includes("?") ? "&" : "?"}theme=${encodeURIComponent(initTheme)}`;

  const channel = new MessageChannel();
  const port = channel.port1;
  const pendingWebMCP = new Map();
  let portTransferred = false;
  let unmounted = false;
  let currentTab = initTabId || null;

  const postToIframe = (msg) => {
    if (unmounted) return;
    try {
      port.postMessage(msg);
    } catch {
      // ignore closed port
    }
  };

  // Only what is served from Studio's own folder is ours.
  const outside = baseUrl.startsWith("/skins/")
    ? null
    : outsideSkin(requestJson, (st) => postToIframe({ type: "state_changed", state: sanitizeStateForIframe(st) }));

  const SAFE_RPC = {
    "files.list": (params = {}) =>
      requestJson(`/api/studio/files?prefix=${encodeURIComponent(String(params.prefix || ""))}&actor=agent`),
    "files.read": (params = {}) => {
      const p = String(params.path || "").trim();
      if (!p) throw new Error("files.read requires path");
      return requestJson(`/api/studio/file?path=${encodeURIComponent(p)}&actor=agent`);
    },
    "graph.get": () => requestJson("/api/studio/graph?actor=agent"),
    "catalog.query": (params = {}) => sdk.catalog.query(params),
    "kv.mountFile": async (params = {}) => {
      const p = String(params.path || "").trim();
      if (!p) throw new Error("kv.mountFile requires path");
      const res = await sdk.kv.mountFile(p, params.tier === "T2" ? "T2" : "T1");
      sdk.refreshState().catch(() => {});
      return res;
    },
    "kv.evict": async (params = {}) => {
      const bid = String(params.brickId || params.brick_id || "").trim();
      if (!bid) throw new Error("kv.evict requires brickId");
      const res = await sdk.kv.evict(bid);
      sdk.refreshState().catch(() => {});
      return res;
    },
    "ui.openFile": async (params = {}) => {
      const p = String(params.path || "").trim();
      if (!p) throw new Error("ui.openFile requires path");
      emitLocal("open_file", { path: p, switchToIde: Boolean(params.switchToIde) });
      if (params.switchToIde) onSwitchToIde?.();
      return { ok: true, path: p };
    },
    "ui.toast": async (params = {}) => {
      if (params.message) showToast(String(params.message));
      return { ok: true };
    },
    "webmcp.registerTool": async (params = {}) => {
      const tool = params.tool && typeof params.tool === "object" ? params.tool : params;
      const check = validateIframeToolRegistration(manifest, tool);
      if (!check.ok) throw new Error(check.error);
      sdk.webmcp.registerTool(
        {
          name: check.name,
          description: String(tool.description || ""),
          inputSchema: tool.inputSchema || { type: "object", properties: {} },
          risk: String(tool.risk || "read_ui"),
          handler: (args) =>
            new Promise((resolve, reject) => {
              if (unmounted) return reject(new Error("Iframe skin unmounted"));
              const reqId = `if_${Math.random().toString(36).slice(2, 10)}`;
              const timer = setTimeout(() => {
                pendingWebMCP.delete(reqId);
                reject(new Error(`Iframe WebMCP tool '${check.name}' timed out`));
              }, 10000);
              pendingWebMCP.set(reqId, { resolve, reject, timer });
              postToIframe({ type: "webmcp_invoke", reqId, name: check.name, arguments: args || {} });
            }),
        },
        manifest.id,
      );
      const flushed = await sdk.webmcp.flushTools(manifest.id);
      return { ok: true, name: check.name, flushed };
    },
    ...outside?.rpc,
  };

  port.onmessage = async (ev) => {
    if (unmounted) return;
    const msg = ev.data || {};
    if (msg.type === "webmcp_result" && msg.reqId) {
      const pending = pendingWebMCP.get(msg.reqId);
      if (pending) {
        clearTimeout(pending.timer);
        pendingWebMCP.delete(msg.reqId);
        if (msg.ok) pending.resolve(msg.result);
        else pending.reject(new Error(msg.error || "Iframe tool failed"));
      }
      return;
    }
    const isRpc =
      msg.type === "rpc_request" ||
      (typeof msg.method === "string" && msg.id !== undefined && msg.type !== "webmcp_result");
    if (!isRpc) return;
    const fn = Object.prototype.hasOwnProperty.call(SAFE_RPC, msg.method) ? SAFE_RPC[msg.method] : null;
    if (!fn) {
      postToIframe({ type: "rpc_response", id: msg.id, ok: false, error: `Denied RPC method: ${msg.method}` });
      return;
    }
    try {
      const result = await fn(msg.params || {});
      postToIframe({ type: "rpc_response", id: msg.id, ok: true, result });
    } catch (err) {
      postToIframe({ type: "rpc_response", id: msg.id, ok: false, error: String(err?.message || err) });
    }
  };
  port.start();

  const unsubState = sdk.subscribe((st) => {
    if (!portTransferred) return;
    if (outside) outside.stateChanged();
    else postToIframe({ type: "state_changed", state: sanitizeStateForIframe(st) });
  });
  const unsubTheme = sdk.ui.onLocal("theme_changed", ({ theme }) => {
    if (portTransferred) postToIframe({ type: "theme_changed", theme: theme || getCurrentTheme() });
  });
  const unsubTab = sdk.ui.onLocal("tab_changed", ({ tabId }) => {
    currentTab = tabId || currentTab;
    if (portTransferred) postToIframe({ type: "tab_changed", tabId: currentTab });
  });

  iframe.addEventListener("load", async () => {
    if (unmounted || portTransferred) return;
    portTransferred = true;
    const firstState = outside ? await outside.readState().catch(() => ({})) : state.studioState;
    if (unmounted) return;
    const safeManifest = {
      id: manifest.id,
      name: manifest.name,
      version: manifest.version || "0.1.0",
      webmcp_namespace: manifest.webmcp_namespace || "",
      slots: manifest.slots || {},
    };
    try {
      iframe.contentWindow?.postMessage(
        {
          type: "kvlink:studio:init",
          manifest: safeManifest,
          theme: getCurrentTheme(),
          activeTabId: currentTab,
          state: sanitizeStateForIframe(firstState),
        },
        "*",
        [channel.port2],
      );
    } catch {
      // ignore sandbox origin error
    }
  });

  hostEl.innerHTML = "";
  hostEl.appendChild(iframe);

  return {
    skinId: manifest.id,
    trustMode: "iframe",
    postTheme(theme) {
      if (portTransferred) postToIframe({ type: "theme_changed", theme });
    },
    unmount() {
      if (unmounted) return;
      unmounted = true;
      for (const p of pendingWebMCP.values()) {
        clearTimeout(p.timer);
        p.reject(new Error("Iframe skin unmounted"));
      }
      pendingWebMCP.clear();
      unsubState();
      unsubTheme();
      unsubTab();
      sdk.webmcp.clearSkinTools(manifest.id);
      port.onmessage = null;
      try {
        port.close();
      } catch {
        // ignore
      }
      iframe.src = "about:blank";
      iframe.remove();
    },
  };
}

/**
 * KVLink Studio Reactive SDK (`window.KVStudio`)
 *
 * Provides:
 *  - Closure-isolated `X-Studio-Human-Token` authentication (deleted from `window` at boot)
 *  - Reactive SSE-backed state store (`getState`, `subscribe`, `onEvent`)
 *  - Typed kernel actions (`files`, `kv`, `lenses`, `graph`, `guardrails`, `chat`, `events`)
 *  - Two-way WebMCP tool registration & SSE dispatch execution (`sdk.webmcp`)
 *  - Sandboxed `<iframe sandbox="allow-scripts">` microfrontend MessageChannel RPC bridge
 */

const _humanToken = typeof window !== "undefined" ? (window.__STUDIO_HUMAN_TOKEN__ || "") : "";
if (typeof window !== "undefined" && "__STUDIO_HUMAN_TOKEN__" in window) {
  try {
    delete window.__STUDIO_HUMAN_TOKEN__;
  } catch {
    window.__STUDIO_HUMAN_TOKEN__ = "";
  }
}

async function apiFetch(url, { method = "GET", body = undefined, privileged = false } = {}) {
  const headers = {};
  if (method !== "GET" || privileged) {
    headers["Content-Type"] = "application/json";
    if (_humanToken) {
      headers["X-Studio-Human-Token"] = _humanToken;
    }
  }
  const resp = await fetch(url, {
    method,
    headers,
    body: body !== undefined ? JSON.stringify(body) : undefined,
    credentials: "same-origin",
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    const err = new Error(data.error || `HTTP ${resp.status}`);
    err.status = resp.status;
    err.payload = data;
    throw err;
  }
  return data;
}

export function createStudioSDK() {
  let state = null;
  let activeSkinId = "code_ide";
  const stateListeners = new Set();
  const sseListeners = new Map();
  const localListeners = new Map();
  const webmcpHandlers = new Map(); // name -> { spec, handler, skinId }
  let evtSource = null;

  function notifyState() {
    for (const fn of stateListeners) {
      try {
        fn(state);
      } catch (err) {
        console.error("[KVStudio SDK] listener error:", err);
      }
    }
  }

  function emitSseEvent(type, payload) {
    const set = sseListeners.get(type);
    if (set) {
      for (const fn of set) {
        try {
          fn(payload);
        } catch (err) {
          console.error(`[KVStudio SDK] SSE listener(${type}) error:`, err);
        }
      }
    }
  }

  function emitLocal(name, detail) {
    const set = localListeners.get(name);
    if (set) {
      for (const fn of set) {
        try {
          fn(detail);
        } catch (err) {
          console.error(`[KVStudio SDK] local event(${name}) error:`, err);
        }
      }
    }
  }

  async function refreshState() {
    state = await apiFetch("/api/studio/state");
    activeSkinId = state.skinId || activeSkinId;
    notifyState();
    return state;
  }

  async function handleWebMCPDispatch(payload) {
    const { call_id, name, arguments: args } = payload || {};
    const entry = webmcpHandlers.get(name);
    if (!entry) {
      await apiFetch("/api/studio/webmcp/result", {
        method: "POST",
        body: { call_id, ok: false, error: `No client handler registered for '${name}'` },
      });
      return;
    }
    try {
      const result = await entry.handler(args || {});
      emitLocal("webmcp_executed", { call_id, name, arguments: args, result });
      await apiFetch("/api/studio/webmcp/result", {
        method: "POST",
        body: { call_id, ok: true, result },
      });
    } catch (err) {
      await apiFetch("/api/studio/webmcp/result", {
        method: "POST",
        body: { call_id, ok: false, error: String(err?.message || err) },
      });
    }
  }

  function connectEvents() {
    if (evtSource) return;
    evtSource = new EventSource("/api/studio/events");
    const watched = [
      "connected",
      "state_sync",
      "kv_mount",
      "kv_evict",
      "file_saved",
      "webmcp_dispatch",
      "webmcp_tools_updated",
      "approval_required",
      "approval_resolved",
      "audit_alert",
      "undo_event",
      "ttl_evicted",
      "perf_sample",
    ];
    for (const evName of watched) {
      evtSource.addEventListener(evName, (ev) => {
        let data = {};
        try {
          data = JSON.parse(ev.data || "{}");
        } catch {
          data = {};
        }
        emitSseEvent(evName, data);
        if (evName === "webmcp_dispatch") {
          handleWebMCPDispatch(data);
        } else if (
          evName === "state_sync" ||
          evName === "kv_mount" ||
          evName === "kv_evict" ||
          evName === "file_saved" ||
          evName === "approval_required" ||
          evName === "approval_resolved" ||
          evName === "ttl_evicted"
        ) {
          refreshState().catch(() => {});
        }
      });
    }
  }

  const sdk = {
    getState: () => state,
    refreshState,
    connectEvents,

    subscribe(listener) {
      stateListeners.add(listener);
      if (state) listener(state);
      return () => stateListeners.delete(listener);
    },

    onEvent(type, listener) {
      if (!sseListeners.has(type)) sseListeners.set(type, new Set());
      sseListeners.get(type).add(listener);
      return () => sseListeners.get(type)?.delete(listener);
    },

    ui: {
      openTab(tabId) {
        emitLocal("open_tab", { tabId });
      },
      emitLocal,
      onLocal(name, listener) {
        if (!localListeners.has(name)) localListeners.set(name, new Set());
        localListeners.get(name).add(listener);
        return () => localListeners.get(name)?.delete(listener);
      },
    },

    files: {
      list: (prefix = "") => apiFetch(`/api/studio/files?prefix=${encodeURIComponent(prefix)}`),
      read: (path) => apiFetch(`/api/studio/file?path=${encodeURIComponent(path)}`),
      write: (path, content, opts = {}) =>
        apiFetch("/api/studio/file", {
          method: "PUT",
          body: {
            path,
            content,
            auto_mount_hot: opts.autoMountHot !== false,
            expected_revision: opts.expectedRevision ?? null,
          },
        }),
    },

    kv: {
      sync: () => apiFetch("/api/studio/kv/sync", { method: "POST", body: {} }),
      mountFile: (path, tier = "T1", insertIndex = null) =>
        apiFetch("/api/studio/kv/mount", {
          method: "POST",
          body: { path, tier, insert_index: insertIndex },
        }),
      mountEntity: (entityId, tier = null) =>
        apiFetch("/api/studio/kv/mount", {
          method: "POST",
          body: { entity_id: entityId, tier },
        }),
      promoteHot: (pathOrId, isPath = true) =>
        apiFetch("/api/studio/kv/mount", {
          method: "POST",
          body: isPath ? { path: pathOrId, tier: "T2" } : { entity_id: pathOrId, tier: "T2" },
        }),
      evict: (brickId) =>
        apiFetch("/api/studio/kv/evict", { method: "POST", body: { brick_id: brickId } }),
      exciseRange: (brickId, startChar, endChar, expectedRevision = null) =>
        apiFetch("/api/studio/kv/excise", {
          method: "POST",
          body: {
            brick_id: brickId,
            start_char: startChar,
            end_char: endChar,
            expected_revision: expectedRevision,
          },
        }),
      pin: (brickId, pinned = true) =>
        apiFetch("/api/studio/kv/pin", { method: "POST", body: { brick_id: brickId, pinned } }),
      applyIds: ({ action, ids, tier = "T1", sliceKey = null, target = null, immutable = true }) =>
        apiFetch("/api/studio/kv/apply_ids", {
          method: "POST",
          body: {
            action,
            ids,
            tier,
            slice_key: sliceKey,
            target,
            immutable,
          },
        }),
      mountSubdoc: ({ path, sliceKey = null, startChar = null, endChar = null, tier = "T1" }) =>
        apiFetch("/api/studio/kv/mount_subdoc", {
          method: "POST",
          body: {
            path,
            slice_key: sliceKey,
            start_char: startChar,
            end_char: endChar,
            tier,
          },
        }),
      vramMap: () => apiFetch("/api/studio/kv/vram_map"),
    },

    catalog: {
      query: ({ plan = null, kql = null, refresh = true } = {}) =>
        apiFetch("/api/studio/catalog/query", {
          method: "POST",
          body: { plan, kql, refresh },
        }),
      coverage: () => apiFetch("/api/studio/catalog/coverage"),
    },

    runtime: {
      updateParams: ({ dpo_scale }) =>
        apiFetch("/api/studio/runtime_params", {
          method: "PUT",
          body: { dpo_scale },
        }),
    },

    perf: {
      get: () => apiFetch("/api/studio/perf"),
      clear: () => apiFetch("/api/studio/perf/clear", { method: "POST", body: {} }),
    },

    lenses: {
      list: () => apiFetch("/api/studio/lenses"),
      activate: (lensId) =>
        apiFetch("/api/studio/lenses", { method: "POST", body: { action: "activate", lens_id: lensId } }),
      save: (lensSpec) =>
        apiFetch("/api/studio/lenses", { method: "POST", body: { action: "save", lens: lensSpec } }),
    },

    graph: {
      get: () => apiFetch("/api/studio/graph"),
      upsertEntity: (entity) =>
        apiFetch("/api/studio/graph", { method: "POST", body: { action: "upsert_entity", entity } }),
      addEdge: (from, to, rel, order = null) =>
        apiFetch("/api/studio/graph", { method: "POST", body: { action: "add_edge", from, to, rel, order } }),
      reorder: (parentId, orderedChildIds, rel = "contains") =>
        apiFetch("/api/studio/graph/reorder", {
          method: "POST",
          body: { parent_id: parentId, ordered_child_ids: orderedChildIds, rel },
        }),
    },

    guardrails: {
      get: () => apiFetch("/api/studio/guardrails"),
      update: (policy) => apiFetch("/api/studio/guardrails", { method: "PUT", body: { policy } }),
    },

    skins: {
      list: () => apiFetch("/api/studio/skins"),
      switchTo: (skinId) => apiFetch("/api/studio/skin", { method: "POST", body: { skin_id: skinId } }),
    },

    events: {
      undo: (eventId = null) => apiFetch("/api/studio/undo", { method: "POST", body: { event_id: eventId } }),
      resolveApproval: (approvalId, callId, argsSha256, approved) =>
        apiFetch("/api/studio/approval", {
          method: "POST",
          body: { approval_id: approvalId, call_id: callId, args_sha256: argsSha256, approved: Boolean(approved) },
        }),
    },

    chat: {
      fork: (threadId = null, title = null) =>
        apiFetch("/api/studio/threads/fork", { method: "POST", body: { thread_id: threadId, title } }),
      selectThread: (threadId) =>
        apiFetch("/api/studio/threads/select", { method: "POST", body: { thread_id: threadId } }),
      pageOut: (turnId, saveEpisode = false, threadId = null) =>
        apiFetch("/api/studio/threads/page_out", {
          method: "POST",
          body: { turn_id: turnId, save_episode: saveEpisode, thread_id: threadId },
        }),

      async send(message, handlers = {}, opts = {}) {
        const resp = await fetch("/api/studio/chat", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            ...(_humanToken ? { "X-Studio-Human-Token": _humanToken } : {}),
          },
          body: JSON.stringify({
            message,
            thread_id: opts.threadId || state?.activeThreadId || null,
            enable_tools: opts.enableTools !== false,
            max_tokens: Math.max(65536, Number(opts.maxTokens || 65536)),
          }),
          credentials: "same-origin",
        });
        if (!resp.ok || !resp.body) {
          throw new Error(`Chat HTTP ${resp.status}`);
        }
        const reader = resp.body.getReader();
        const dec = new TextDecoder();
        let buf = "";
        let curEvent = "message";

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buf += dec.decode(value, { stream: true });
          const lines = buf.split("\n");
          buf = lines.pop() || "";
          for (const rawLine of lines) {
            const line = rawLine.trimEnd();
            if (!line) {
              curEvent = "message";
              continue;
            }
            if (line.startsWith("event:")) {
              curEvent = line.slice(6).trim();
            } else if (line.startsWith("data:")) {
              let data = {};
              try {
                data = JSON.parse(line.slice(5).trim());
              } catch {
                data = {};
              }
              if (handlers[curEvent]) handlers[curEvent](data);
              if (handlers.onEvent) handlers.onEvent(curEvent, data);
            }
          }
        }
        await refreshState().catch(() => {});
      },
    },

    webmcp: {
      registerTool(spec, skinId = null) {
        if (!spec || !spec.name || typeof spec.handler !== "function") {
          throw new Error("registerTool requires { name, description, inputSchema, handler }");
        }
        webmcpHandlers.set(spec.name, {
          skinId: skinId || activeSkinId,
          spec: {
            name: spec.name,
            description: spec.description || "",
            inputSchema: spec.inputSchema || { type: "object", properties: {} },
            risk: spec.risk || "ui",
          },
          handler: spec.handler,
        });
      },

      clearSkinTools(skinId) {
        for (const [name, entry] of webmcpHandlers.entries()) {
          if (entry.skinId === skinId) {
            webmcpHandlers.delete(name);
          }
        }
      },

      async flushTools(skinId = null) {
        const sid = skinId || activeSkinId;
        const tools = [];
        for (const entry of webmcpHandlers.values()) {
          if (entry.skinId === sid) tools.push(entry.spec);
        }
        return apiFetch("/api/studio/webmcp/tools", {
          method: "POST",
          body: { skin_id: sid, tools },
        });
      },
    },

    /**
     * Sandboxed Microfrontend Host Bridge (`isolation: "iframe"` or untrusted external skin).
     * Never exposes X-Studio-Human-Token or privileged guardrails/approval APIs to iframe skins.
     */
    iframeHost: {
      mountSandboxedSkin(containerEl, entryUrl, manifest) {
        const iframe = document.createElement("iframe");
        iframe.className = "iframe-skin-frame";
        iframe.setAttribute("sandbox", "allow-scripts");
        iframe.src = entryUrl;

        const channel = new MessageChannel();
        const port = channel.port1;
        const iframeTools = new Set();

        const SAFE_RPC = {
          "state.get": async () => state,
          "files.list": async ({ prefix }) => sdk.files.list(prefix || ""),
          "files.read": async ({ path }) => sdk.files.read(path),
          "files.write": async ({ path, content, opts }) => sdk.files.write(path, content, opts || {}),
          "kv.mountFile": async ({ path, tier }) => sdk.kv.mountFile(path, tier || "T1"),
          "kv.evict": async ({ brickId }) => sdk.kv.evict(brickId),
          "kv.exciseRange": async ({ brickId, startChar, endChar }) => sdk.kv.exciseRange(brickId, startChar, endChar),
          "kv.vramMap": async () => sdk.kv.vramMap(),
          "webmcp.registerTool": async ({ tool }) => {
            iframeTools.add(tool.name);
            sdk.webmcp.registerTool(
              {
                ...tool,
                handler: (args) =>
                  new Promise((resolve, reject) => {
                    const reqId = `if_${Math.random().toString(36).slice(2, 10)}`;
                    const onReply = (ev) => {
                      if (ev.data?.type === "webmcp_result" && ev.data.reqId === reqId) {
                        port.removeEventListener("message", onReply);
                        if (ev.data.ok) resolve(ev.data.result);
                        else reject(new Error(ev.data.error || "iframe tool failed"));
                      }
                    };
                    port.addEventListener("message", onReply);
                    port.postMessage({ type: "webmcp_invoke", reqId, name: tool.name, arguments: args });
                  }),
              },
              manifest.id
            );
            await sdk.webmcp.flushTools(manifest.id);
            return { ok: true };
          },
        };

        port.onmessage = async (ev) => {
          const msg = ev.data || {};
          if (msg.type !== "rpc_request") return;
          const fn = SAFE_RPC[msg.method];
          if (!fn) {
            port.postMessage({ type: "rpc_response", id: msg.id, ok: false, error: `Denied RPC: ${msg.method}` });
            return;
          }
          try {
            const res = await fn(msg.params || {});
            port.postMessage({ type: "rpc_response", id: msg.id, ok: true, result: res });
          } catch (err) {
            port.postMessage({ type: "rpc_response", id: msg.id, ok: false, error: String(err?.message || err) });
          }
        };
        port.start();

        const unsub = sdk.subscribe((st) => {
          port.postMessage({ type: "state_update", state: st });
        });

        iframe.addEventListener("load", () => {
          iframe.contentWindow?.postMessage({ type: "kvstudio_init", skinId: manifest.id }, "*", [channel.port2]);
        });

        containerEl.innerHTML = "";
        containerEl.appendChild(iframe);

        return {
          unmount() {
            unsub();
            sdk.webmcp.clearSkinTools(manifest.id);
            port.close();
            iframe.remove();
          },
        };
      },
    },
  };

  if (typeof window !== "undefined") {
    window.KVStudio = sdk;
  }
  return sdk;
}

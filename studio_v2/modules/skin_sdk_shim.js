/**
 * KVDeck Studio v2 — SKIN_CONTRACT.md v1-Compatible SDK Shim & Sandbox Security Guards
 *
 * Routes all API calls through `api_client.js` (closure-isolated X-Studio-Human-Token).
 * Third-party / iframe skins NEVER receive the human token, audit logs, or guardrail internals.
 */
import { requestJson } from "./api_client.js";
import {
  serializeAbCloneDirB,
  serializeAbRun,
  serializeAbSaveNote,
  serializeAbSteer,
  serializeApplyIds,
  serializeArenaIndexSnapshot,
  serializeArenaReset,
  serializeArenaStreamRace,
  serializeArenaStreamTurn,
  serializeCreateThread,
  serializeGraphReorder,
  serializeLensActivate,
  serializeLensSave,
  serializeMemSearch,
  serializeMountSubdoc,
  serializePinnedLibraryPin,
  serializeSwarmPromote,
  streamPostSse,
} from "./sdk_serializers.js";

export const IFRAME_RESERVED_WEBMCP_NAMESPACES = new Set([
  "ui",
  "kv",
  "studio",
  "fs",
  "kernel",
  "guardrails",
  "catalog",
]);

/**
 * Resolve effective trust mode per SKIN_CONTRACT.md:
 * workspace `.kvstudio/skins/*` (`/ext_skins/*`) are ALWAYS forced to `"iframe"`.
 */
export function resolveSkinTrustMode(manifest = {}) {
  const baseUrl = String(manifest?.base_url || "");
  if (
    manifest?.source === "workspace" ||
    baseUrl.startsWith("/ext_skins/") ||
    String(manifest?.path || "").includes(".kvstudio/skins")
  ) {
    return "iframe";
  }
  const declared = String(manifest?.trust_mode || manifest?.runtime || manifest?.isolation || "module").toLowerCase();
  return declared === "iframe" ? "iframe" : "module";
}

/**
 * Strip host-only / sensitive fields before sharing read-only state across a sandboxed iframe MessageChannel.
 */
export function sanitizeStateForIframe(st) {
  if (!st || typeof st !== "object") return null;
  const adapter =
    st.adapter && typeof st.adapter === "object"
      ? {
          live: Boolean(st.adapter.live),
          adapter: String(st.adapter.adapter || ""),
          model_id: st.adapter.model_id ?? null,
        }
      : { live: false, adapter: "", model_id: null };
  return {
    activeBricks: Array.isArray(st.activeBricks) ? st.activeBricks : [],
    vaultBricks: Array.isArray(st.vaultBricks) ? st.vaultBricks : [],
    lenses: Array.isArray(st.lenses) ? st.lenses : [],
    activeLens: st.activeLens || null,
    busRevision: st.busRevision ?? 1,
    skinId: String(st.skinId || ""),
    perfSummary: st.perfSummary || null,
    adapter,
  };
}

/**
 * Strictly enforce SKIN_CONTRACT.md WebMCP namespace isolation for sandboxed iframe skins.
 */
export function validateIframeToolRegistration(manifest = {}, tool = {}) {
  const name = String(tool?.name || "").trim();
  if (!name || !name.includes(".")) {
    return { ok: false, error: `Invalid WebMCP tool name '${name}' (must be namespaced)` };
  }
  const ns = name.split(".", 1)[0];
  if (IFRAME_RESERVED_WEBMCP_NAMESPACES.has(ns)) {
    return { ok: false, error: `Reserved namespace '${ns}.*' cannot be registered by iframe skins` };
  }
  const primary = String(manifest?.webmcp_namespace || "").trim();
  const list = Array.isArray(manifest?.webmcp_namespaces)
    ? manifest.webmcp_namespaces.map((x) => String(x || "").trim()).filter(Boolean)
    : [];
  const allowed = primary && !list.includes(primary) ? [primary, ...list] : list;
  if (!allowed.length || !allowed.includes(ns)) {
    return {
      ok: false,
      error: `Tool '${name}' outside declared webmcp_namespace (${allowed.join(", ") || "none"})`,
    };
  }
  return { ok: true, name, namespace: ns };
}

export function createSkinSdkShim({
  state,
  onRefreshState = async () => state.studioState,
  onToast = () => {},
  onOpenTab = () => {},
  onWebMCPToolsChanged = () => {},
} = {}) {
  const stateListeners = new Set();
  const sseListeners = new Map();
  const localListeners = new Map();
  const webmcpHandlers = new Map();

  function emitLocal(name, detail) {
    if (name === "toast" && detail?.message) onToast(detail.message);
    if (name === "open_tab" && detail?.tabId) onOpenTab(detail.tabId);
    const set = localListeners.get(name);
    if (!set) return;
    for (const fn of set) {
      try {
        fn(detail);
      } catch {
        // isolate listener error
      }
    }
  }

  function notifyState(nextState = state.studioState) {
    for (const fn of stateListeners) {
      try {
        fn(nextState);
      } catch {
        // isolate listener error
      }
    }
  }

  function dispatchSseEvent(type, payload) {
    const set = sseListeners.get(type);
    if (set) {
      for (const fn of set) {
        try {
          fn(payload);
        } catch {
          // isolate listener error
        }
      }
    }
    if (type === "webmcp_dispatch") {
      handleWebMCPDispatch(payload).catch(() => {});
    }
  }

  async function handleWebMCPDispatch(payload) {
    const { call_id, name, arguments: args } = payload || {};
    const entry = webmcpHandlers.get(name);
    if (!entry) {
      await requestJson("/api/studio/webmcp/result", {
        method: "POST",
        body: { call_id, ok: false, error: `No client handler registered for '${name}'` },
      }).catch(() => {});
      return;
    }
    try {
      const result = await entry.handler(args || {});
      emitLocal("webmcp_executed", { call_id, name, arguments: args, result });
      await requestJson("/api/studio/webmcp/result", {
        method: "POST",
        body: { call_id, ok: true, result },
      });
    } catch (err) {
      await requestJson("/api/studio/webmcp/result", {
        method: "POST",
        body: { call_id, ok: false, error: String(err?.message || err) },
      }).catch(() => {});
    }
  }

  const sdk = {
    getState: () => state.studioState,
    async refreshState() {
      const fresh = await onRefreshState();
      notifyState(fresh || state.studioState);
      return fresh || state.studioState;
    },
    subscribe(fn) {
      stateListeners.add(fn);
      if (state.studioState) fn(state.studioState);
      return () => stateListeners.delete(fn);
    },
    onEvent(type, fn) {
      if (!sseListeners.has(type)) sseListeners.set(type, new Set());
      sseListeners.get(type).add(fn);
      return () => sseListeners.get(type)?.delete(fn);
    },
    ui: {
      openTab: (tabId) => emitLocal("open_tab", { tabId }),
      emitLocal,
      onLocal(name, fn) {
        if (!localListeners.has(name)) localListeners.set(name, new Set());
        localListeners.get(name).add(fn);
        return () => localListeners.get(name)?.delete(fn);
      },
    },
    files: {
      list: (prefix = "") => requestJson(`/api/studio/files?prefix=${encodeURIComponent(prefix)}`),
      read: (path) => requestJson(`/api/studio/file?path=${encodeURIComponent(path)}`),
      write: (path, content, opts = {}) =>
        requestJson("/api/studio/file", {
          method: "PUT",
          body: {
            path,
            content,
            auto_mount_hot: opts.autoMountHot !== false,
            expected_revision: opts.expectedRevision ?? null,
            expected_hash: opts.expectedHash ?? null,
            preserve_slot: opts.preserveSlot !== undefined ? opts.preserveSlot : null,
          },
        }),
      commit: (edits, opts = {}) =>
        requestJson("/api/studio/files/commit", {
          method: "POST",
          body: { edits, auto_mount_hot: Boolean(opts.autoMountHot) },
        }),
      split: ({ path, splitOffset, newPath = null, newTitle = null, expectedHash = null } = {}) =>
        requestJson("/api/studio/files/split", {
          method: "POST",
          body: {
            path,
            split_offset: splitOffset,
            new_path: newPath,
            new_title: newTitle,
            expected_hash: expectedHash,
          },
        }),
    },
    checks: {
      list: () => requestJson("/api/studio/checks"),
      run: () => requestJson("/api/studio/checks/run", { method: "POST", body: {} }),
      answer: (mark, answer, text = "") => requestJson("/api/studio/checks/answer", { method: "POST", body: { mark, answer, text } }),
    },

    comments: {
      list: (path = null, opts = {}) => {
        const p = new URLSearchParams();
        if (path) p.set("path", path);
        if (opts.includeResolved === false) p.set("include_resolved", "0");
        return requestJson(`/api/studio/comments${p.toString() ? `?${p}` : ""}`);
      },
      add: ({ path, text, startLine = null, endLine = null, quote = "", category = "author", author = null } = {}) =>
        requestJson("/api/studio/comments", {
          method: "POST",
          body: { path, text, start_line: startLine, end_line: endLine, quote, category, author },
        }),
      resolve: (commentId, { resolved = true, delete: del = false, path = null } = {}) =>
        requestJson("/api/studio/comments/resolve", {
          method: "POST",
          body: { comment_id: commentId, resolved: Boolean(resolved), delete: Boolean(del), path },
        }),
    },
    kv: {
      sync: () => requestJson("/api/studio/kv/sync", { method: "POST", body: {} }),
      mountFile: (path, tier = "T1", insertIndex = null) =>
        requestJson("/api/studio/kv/mount", { method: "POST", body: { path, tier, insert_index: insertIndex } }),
      mountEntity: (entityId, tier = null) =>
        requestJson("/api/studio/kv/mount", { method: "POST", body: { entity_id: entityId, tier } }),
      promoteHot: (pathOrId, isPath = true) =>
        requestJson("/api/studio/kv/mount", {
          method: "POST",
          body: isPath ? { path: pathOrId, tier: "T2" } : { entity_id: pathOrId, tier: "T2" },
        }),
      evict: (brickId) => requestJson("/api/studio/kv/evict", { method: "POST", body: { brick_id: brickId } }),
      // An editor shows the file, not the brick, which may have gaps: so send path, places and the marked text.
      exciseMarked: (path, { value, selectionStart: s, selectionEnd: e }) =>
        requestJson("/api/studio/kv/excise", { method: "POST", body: { path, start_char: s, end_char: e, unit: "utf16", text: value.slice(s, e) } }),
      exciseRange: (brickId, startChar, endChar, expectedRevision = null, seenHash = null) =>
        requestJson("/api/studio/kv/excise", {
          method: "POST",
          body: { brick_id: brickId, start_char: startChar, end_char: endChar, expected_revision: expectedRevision, seen_hash: seenHash },
        }),
      pin: (brickId, pinned = true) =>
        requestJson("/api/studio/kv/pin", { method: "POST", body: { brick_id: brickId, pinned } }),
      applyIds: (opts) => requestJson("/api/studio/kv/apply_ids", { method: "POST", body: serializeApplyIds(opts) }),
      mountSubdoc: (opts) => requestJson("/api/studio/kv/mount_subdoc", { method: "POST", body: serializeMountSubdoc(opts) }),
      pinnedLibraries: {
        list: () => requestJson("/api/studio/kv/pinned_libraries"),
        pin: (opts = {}) => requestJson("/api/studio/kv/pinned_libraries", { method: "POST", body: serializePinnedLibraryPin(opts) }),
        remove: (packId) => requestJson(`/api/studio/kv/pinned_libraries/${encodeURIComponent(packId)}`, { method: "DELETE" }),
        mount: (packId) => requestJson(`/api/studio/kv/pinned_libraries/${encodeURIComponent(packId)}/mount`, { method: "POST", body: {} }),
      },
    },
    lenses: {
      list: () => requestJson("/api/studio/lenses"),
      save: (lens) => requestJson("/api/studio/lenses", { method: "POST", body: serializeLensSave(lens) }),
      activate: (lensId) => requestJson("/api/studio/lenses", { method: "POST", body: serializeLensActivate(lensId) }),
    },
    graph: {
      get: () => requestJson("/api/studio/graph"),
      upsertEntity: (entity) => requestJson("/api/studio/graph", { method: "POST", body: { action: "upsert_entity", entity } }),
      addEdge: (from, to, rel, order = null) => requestJson("/api/studio/graph", { method: "POST", body: { action: "add_edge", from, to, rel, order } }),
      reorder: (parentId, orderedChildIds, rel = "contains") =>
        requestJson("/api/studio/graph/reorder", { method: "POST", body: serializeGraphReorder(parentId, orderedChildIds, rel) }),
    },
    guardrails: {
      get: () => requestJson("/api/studio/guardrails"),
      update: (policy) => requestJson("/api/studio/guardrails", { method: "PUT", body: { policy } }),
    },
    catalog: {
      coverage: () => requestJson("/api/studio/catalog/coverage"),
      query: (opts = {}) => requestJson("/api/studio/catalog/query", { method: "POST", body: opts }),
    },
    mem: {
      staged: () => requestJson("/api/studio/mem/staged"),
      search: (opts = {}) => requestJson("/api/studio/mem/search", { method: "POST", body: serializeMemSearch(opts) }),
      stage: (opts = {}) => requestJson("/api/studio/mem/stage", { method: "POST", body: opts }),
      promote: (opts = {}) => requestJson("/api/studio/mem/promote", { method: "POST", body: opts }),
      dismiss: (path) => {
        const rel = typeof path === "object" && path !== null ? path.path : path;
        return requestJson(`/api/studio/mem/staged/${encodeURIComponent(String(rel ?? ""))}`, { method: "DELETE" });
      },
    },
    memory: {
      update: (ops = []) => requestJson("/api/studio/memory/update", { method: "POST", body: { ops } }),
    },
    chat: {
      createThread: (opts = {}) => requestJson("/api/studio/threads", { method: "POST", body: serializeCreateThread(opts) }),
      fork: (threadId = null, title = null, { turnIndex = null, harnessOverrides = null } = {}) =>
        requestJson("/api/studio/threads/fork", {
          method: "POST",
          body: { thread_id: threadId, title, turn_index: turnIndex, harness_overrides: harnessOverrides },
        }),
    },
    perf: { get: () => requestJson("/api/studio/perf") },
    sigkv: {
      active: () => requestJson("/api/studio/sigkv/active"),
      hotswap: (payload = {}) => requestJson("/api/studio/sigkv/hotswap", { method: "POST", body: payload }),
    },
    // Trusted built-in skins only. The iframe RPC allowlist remains separate.
    snapshots: {
      list: () => requestJson("/api/studio/snapshots"),
      diff: (a, b = "current") =>
        requestJson(`/api/studio/snapshots/diff?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}`),
    },
    router: { stats: () => requestJson("/api/studio/router/stats") },
    reflection: { modes: () => requestJson("/api/studio/reflection/modes") },
    core: { listPresets: () => requestJson("/api/studio/core/list_presets") },
    chimera: { telemetry: () => requestJson("/api/studio/chimera/telemetry") },
    timeline: {
      get: (threadId = null) => requestJson(`/api/studio/timeline${threadId ? `?thread_id=${encodeURIComponent(threadId)}` : ""}`),
      inspectFrame: (frameId) => requestJson(`/api/studio/turn_frame?frame_id=${encodeURIComponent(frameId)}`),
      simulateLoad: ({ nAgents = 10, nTransient = 40, threadId = null } = {}) =>
        requestJson("/api/studio/timeline/simulate_load", { method: "POST", body: { n_agents: nAgents, n_transient: nTransient, thread_id: threadId } }),
      importKvfr: ({ path = "", jsonl = "" } = {}) => requestJson("/api/studio/timeline/import_kvfr", { method: "POST", body: { path, jsonl } }),
    },
    scouts: {
      runBlindspot: ({ task = "", scoutPaths = [], query = "", threadId = null } = {}) =>
        requestJson("/api/studio/scout/run", { method: "POST", body: { task, scout_paths: scoutPaths, query, thread_id: threadId } }),
    },
    swarm: {
      plan: ({ preset = "full_plus_trim", customLanes = null, custom_lanes = null } = {}) =>
        requestJson("/api/studio/swarm/plan", { method: "POST", body: { preset, custom_lanes: custom_lanes ?? customLanes } }),
      fanout: ({ prompt, lanes, maxTokens = 262144, max_tokens = null, preset = "custom" } = {}) =>
        requestJson("/api/studio/swarm/fanout", {
          method: "POST",
          body: { prompt, lanes, max_tokens: Math.max(65536, Number(max_tokens || maxTokens || 262144)), preset },
        }),
      promote: (opts = {}) => requestJson("/api/studio/swarm/promote", { method: "POST", body: serializeSwarmPromote(opts) }),
    },
    arena: {
      state: () => requestJson("/api/studio/arena/state"),
      reset: (opts = {}) => requestJson("/api/studio/arena/reset", { method: "POST", body: serializeArenaReset(opts) }),
      indexSnapshot: (opts = {}) => requestJson("/api/studio/arena/index_snapshot", { method: "POST", body: serializeArenaIndexSnapshot(opts) }),
      grade: ({ cmd = null, cwd = null, timeoutS = 45, timeout_s = null } = {}) =>
        requestJson("/api/studio/arena/grade", { method: "POST", body: { cmd, cwd, timeout_s: timeout_s ?? timeoutS } }),
      loadTrace: (rid) => requestJson(`/api/studio/arena/traces/${encodeURIComponent(rid)}`),
      streamTurn: (opts, handlers) => streamPostSse("/api/studio/arena/turn", serializeArenaStreamTurn(opts), handlers),
      streamRace: (opts, handlers) => streamPostSse("/api/studio/arena/race", serializeArenaStreamRace(opts), handlers),
    },
    ab: {
      status: () => requestJson("/api/studio/ab/status"),
      diff: () => requestJson("/api/studio/ab/diff"),
      exportMarkdown: () => requestJson("/api/studio/ab/export"),
      configure: (opts = {}) => requestJson("/api/studio/ab/configure", { method: "POST", body: opts }),
      cloneDirB: (labelOrObj = "pi_sandbox") => requestJson("/api/studio/ab/clone-dir-b", { method: "POST", body: serializeAbCloneDirB(labelOrObj) }),
      steer: (laneOrObj, message) => requestJson("/api/studio/ab/steer", { method: "POST", body: serializeAbSteer(laneOrObj, message) }),
      saveNote: (opts = {}) => requestJson("/api/studio/ab/note", { method: "POST", body: serializeAbSaveNote(opts) }),
      run: (opts = {}, handlers = {}) => streamPostSse("/api/studio/ab/run", serializeAbRun(opts), handlers),
    },
    kb: {
      search: (q, topK = 6) =>
        requestJson(`/api/studio/kb/search?q=${encodeURIComponent(q)}&top_k=${encodeURIComponent(topK)}`),
      webmcpGuide: () => requestJson("/api/studio/kb/webmcp_guide"),
      pinBrick: () => requestJson("/api/studio/kb/pin_brick", { method: "POST", body: {} }),
    },
    webmcp: {
      registerTool(spec, skinId = "active") {
        if (!spec || !spec.name || typeof spec.handler !== "function") return;
        webmcpHandlers.set(spec.name, { spec, handler: spec.handler, skinId });
        onWebMCPToolsChanged(sdk.webmcp.listTools());
      },
      clearSkinTools(skinId) {
        let removed = false;
        for (const [k, v] of webmcpHandlers.entries()) {
          if (v.skinId === skinId) {
            webmcpHandlers.delete(k);
            removed = true;
          }
        }
        if (removed) onWebMCPToolsChanged(sdk.webmcp.listTools());
      },
      async flushTools(skinId) {
        const tools = [];
        for (const v of webmcpHandlers.values()) {
          if (v.skinId !== skinId) continue;
          tools.push({
            name: v.spec.name,
            description: String(v.spec.description || ""),
            inputSchema: v.spec.inputSchema || { type: "object", properties: {} },
            risk: String(v.spec.risk || "read_ui"),
          });
        }
        try {
          return await requestJson("/api/studio/webmcp/tools", {
            method: "POST",
            body: { skin_id: skinId, tools },
          });
        } catch {
          return { ok: false, registered: tools.length };
        }
      },
      listTools() {
        return [...webmcpHandlers.values()].map((v) => ({
          name: v.spec.name,
          description: v.spec.description || "",
          inputSchema: v.spec.inputSchema || { type: "object", properties: {} },
          risk: v.spec.risk || "read_ui",
          skinId: v.skinId,
          handler: v.handler,
        }));
      },
    },
  };

  return { sdk, notifyState, dispatchSseEvent, emitLocal };
}

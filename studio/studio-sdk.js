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

let _humanToken = typeof window !== "undefined" ? (window.__STUDIO_HUMAN_TOKEN__ || "") : "";
if (typeof window !== "undefined" && "__STUDIO_HUMAN_TOKEN__" in window) {
  try {
    delete window.__STUDIO_HUMAN_TOKEN__;
  } catch {
    window.__STUDIO_HUMAN_TOKEN__ = "";
  }
}

// After a restart the server knows a new token. The page gets it and sends once more, as Studio v2 does.
let _session = null;
const _onRenewed = [];
async function renewSession(sent) {
  try {
    if (!_session) {
      const { createSessionRecovery } = await import("/v2/modules/session_recovery.js");
      _session ||= createSessionRecovery({ getToken: () => _humanToken, setToken: (token) => { _humanToken = token; _onRenewed.forEach((fn) => fn()); } });
    }
    return await _session.renew(sent);
  } catch {
    return false; // the server is down; the next request tries again
  }
}

async function authFetch(url, init = {}) {
  const send = () =>
    fetch(url, { ...init, headers: { ...init.headers, ...(_humanToken ? { "X-Studio-Human-Token": _humanToken } : {}) } });
  const sent = _humanToken;
  const resp = await send();
  if (resp.status !== 403 || !sent) return resp;
  const why = await resp.clone().json().catch(() => null);
  // The token is looked at before anything is done, so only this refusal is sent again; a read may be sent again anyway.
  const old = why?.code === "HUMAN_AUTH_OR_CSRF_FAILED" && String(why.error).includes("X-Studio-Human-Token");
  const read = (init.method || "GET").toUpperCase() === "GET" && why?.code === "HUMAN_PRINCIPAL_REQUIRED";
  return (old || read) && (await renewSession(sent)) ? send() : resp;
}

async function apiFetch(url, { method = "GET", body = undefined, privileged = false } = {}) {
  const headers = {};
  if (method !== "GET" || privileged) {
    headers["Content-Type"] = "application/json";
  }
  const resp = await authFetch(url, {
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

/** For the tools that `webmcp_bridge.js` offers to an agent in the browser. */
export const agentPass = (tab) => apiFetch("/api/studio/agent_pass", { method: "POST", body: { tab } });

/** For the page itself, not for skins (`kept_by_undo.js`, `forget_file.js`): the list can name files that are hidden from models, and
 *  what is forgotten does not come back. */
export const keptCalls = {
  call: (url, body) => apiFetch(url, body ? { method: "PUT", body } : {}),
  fetchText: async (url) => {
    const resp = await authFetch(url, { credentials: "same-origin" });
    if (!resp.ok) throw new Error((await resp.json().catch(() => ({}))).error || `HTTP ${resp.status}`);
    return resp.arrayBuffer();
  },
  forget: (id) => apiFetch("/api/studio/kv/forget", { method: "POST", body: { brick_id: id } }),
};

const IFRAME_RESERVED_WEBMCP_NAMESPACES = new Set([
  "ui",
  "kv",
  "studio",
  "fs",
  "kernel",
  "guardrails",
  "catalog",
]);

/**
 * Strip host-only / sensitive fields (audit logs, guardrail internals, approvals, tokens)
 * before sharing read-only workspace views across a sandboxed iframe MessageChannel.
 */
export function sanitizeStateForIframe(st) {
  if (!st || typeof st !== "object") return null;
  const adapter = st.adapter && typeof st.adapter === "object"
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
      const result = await entry.handler(args || {}, "The model");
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
    const sseUrl = _humanToken
      ? `/api/studio/events?token=${encodeURIComponent(_humanToken)}`
      : "/api/studio/events";
    evtSource = new EventSource(sseUrl);
    // The stream comes back by itself after a restart, but with the old token, and then hears only what an agent may hear.
    let opened = false;
    evtSource.addEventListener("open", () => {
      if (opened) renewSession(_humanToken);
      opened = true;
    });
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
      "loop_telemetry",
      "memory_diff",
      "sigkv_hotswap",
      "swarm_lane_tick",
      "kv_offload",
      "card_full",
      "timeline_span_start",
      "timeline_span_end",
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

  _onRenewed.push(() => {
    if (!evtSource) return;
    evtSource.close();
    evtSource = null;
    connectEvents();
    refreshState().catch(() => {});
  });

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
      lastStep: (path) => apiFetch(`/api/studio/undo?path=${encodeURIComponent(path)}`).then((r) => r.step),
      takeBack: (eventId) => apiFetch("/api/studio/undo", { method: "POST", body: { event_id: eventId } }),
      read: (path) => apiFetch(`/api/studio/file?path=${encodeURIComponent(path)}&own=1`),
      write: (path, content, opts = {}) =>
        apiFetch("/api/studio/file", {
          method: "PUT",
          body: {
            path,
            content,
            own: true,
            auto_mount_hot: opts.autoMountHot !== false,
            expected_revision: opts.expectedRevision ?? null,
            expected_hash: opts.expectedHash ?? null,
            preserve_slot: opts.preserveSlot !== undefined ? opts.preserveSlot : null,
          },
        }),
      commit: (edits, opts = {}) =>
        apiFetch("/api/studio/files/commit", {
          method: "POST",
          body: {
            edits,
            auto_mount_hot: Boolean(opts.autoMountHot),
          },
        }),
      split: ({ path, splitOffset, newPath = null, newTitle = null, expectedHash = null } = {}) =>
        apiFetch("/api/studio/files/split", {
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
      list: () => apiFetch("/api/studio/checks"),
      run: () => apiFetch("/api/studio/checks/run", { method: "POST", body: {} }),
      answer: (mark, answer, text = "") => apiFetch("/api/studio/checks/answer", { method: "POST", body: { mark, answer, text } }),
    },

    comments: {
      list: (path = null, opts = {}) => {
        const params = new URLSearchParams();
        if (path) params.set("path", path);
        if (opts.includeResolved === false) params.set("include_resolved", "0");
        const q = params.toString();
        return apiFetch(q ? `/api/studio/comments?${q}` : "/api/studio/comments");
      },
      add: ({ path, text, startLine = null, endLine = null, quote = "", category = "author", author = null } = {}) =>
        apiFetch("/api/studio/comments", {
          method: "POST",
          body: {
            path,
            text,
            start_line: startLine,
            end_line: endLine,
            quote,
            category,
            author,
          },
        }),
      resolve: (commentId, { resolved = true, delete: del = false, path = null } = {}) =>
        apiFetch("/api/studio/comments/resolve", {
          method: "POST",
          body: {
            comment_id: commentId,
            resolved: Boolean(resolved),
            delete: Boolean(del),
            path,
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
      // An editor shows the file, not the brick, which may have gaps: so send path, places and the marked text.
      exciseMarked: (path, { value, selectionStart: s, selectionEnd: e }) =>
        apiFetch("/api/studio/kv/excise", { method: "POST", body: { path, start_char: s, end_char: e, unit: "utf16", text: value.slice(s, e) } }),
      exciseRange: (brickId, startChar, endChar, expectedRevision = null, seenHash = null) =>
        apiFetch("/api/studio/kv/excise", {
          method: "POST",
          body: {
            brick_id: brickId,
            start_char: startChar,
            end_char: endChar,
            expected_revision: expectedRevision,
            seen_hash: seenHash,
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
      primers: () => apiFetch("/api/studio/kv/primers"),
      healthLint: (limit = 50) =>
        apiFetch(`/api/studio/kv/health_lint?limit=${encodeURIComponent(String(limit || 50))}`),
      pinnedLibraries: {
        list: () => apiFetch("/api/studio/kv/pinned_libraries"),
        pin: ({ name, paths, note = "", kvType = "q8_0", primerId = "auto", kvb3Path = null, confirmOneTimeWrite = true }) =>
          apiFetch("/api/studio/kv/pinned_libraries", {
            method: "POST",
            body: {
              name,
              paths,
              note,
              kv_type: kvType,
              primer_id: primerId,
              kvb3_path: kvb3Path,
              confirm_one_time_write: Boolean(confirmOneTimeWrite),
            },
          }),
        remove: (packId) =>
          apiFetch(`/api/studio/kv/pinned_libraries/${encodeURIComponent(packId)}`, {
            method: "DELETE",
          }),
        mount: (packId) =>
          apiFetch(`/api/studio/kv/pinned_libraries/${encodeURIComponent(packId)}/mount`, {
            method: "POST",
            body: {},
          }),
      },
    },

    catalog: {
      query: ({ plan = null, kql = null, refresh = true } = {}) =>
        apiFetch("/api/studio/catalog/query", {
          method: "POST",
          body: { plan, kql, refresh },
        }),
      coverage: () => apiFetch("/api/studio/catalog/coverage"),
    },

    mem: {
      search: ({ query = "", scope = "all", hops = 1, topK = 10, seedEntities = null, actor = null, horizonRank = null } = {}) => {
        const body = {
          query,
          scope,
          hops,
          top_k: topK,
          seed_entities: seedEntities,
        };
        if (actor !== null && actor !== undefined) body.actor = actor;
        if (horizonRank !== null && horizonRank !== undefined) body.horizon_rank = horizonRank;
        return apiFetch("/api/studio/mem/search", {
          method: "POST",
          body,
        });
      },
      staged: () => apiFetch("/api/studio/mem/staged"),
      stage: ({ path, reason = "", score = null, symbols = null, scope = "workspace" } = {}) =>
        apiFetch("/api/studio/mem/stage", {
          method: "POST",
          body: {
            path,
            reason,
            score,
            symbols,
            scope,
          },
        }),
      promote: ({ path, tier = "T1" } = {}) =>
        apiFetch("/api/studio/mem/promote", {
          method: "POST",
          body: { path, tier },
        }),
      dismiss: (path) =>
        apiFetch(`/api/studio/mem/staged/${encodeURIComponent(path)}`, {
          method: "DELETE",
        }),
    },

    memory: {
      update: (ops = []) =>
        apiFetch("/api/studio/memory/update", {
          method: "POST",
          body: { ops },
        }),
    },

    arena: {
      state: () => apiFetch("/api/studio/arena/state"),
      traces: () => apiFetch("/api/studio/arena/traces"),
      loadTrace: (runId) => apiFetch(`/api/studio/arena/traces/${encodeURIComponent(runId)}`),
      reset: ({ scenario = null, autonomousKvOs = null } = {}) =>
        apiFetch("/api/studio/arena/reset", {
          method: "POST",
          body: { scenario, autonomous_kv_os: autonomousKvOs },
        }),
      indexSnapshot: ({ maxFiles = 36, paths = null } = {}) =>
        apiFetch("/api/studio/arena/index_snapshot", {
          method: "POST",
          body: { max_files: maxFiles, paths },
        }),
      grade: ({ cmd = null, cwd = null, timeoutS = 45 } = {}) =>
        apiFetch("/api/studio/arena/grade", {
          method: "POST",
          body: { cmd, cwd, timeout_s: timeoutS },
        }),
      streamTurn: async (
        {
          message = "",
          mountFiles = null,
          offloadIds = null,
          reloadIds = null,
          evictIds = null,
          autonomousKvOs = null,
          maxTokens = 65536,
        } = {},
        handlers = {}
      ) => {
        const hdrs = { "Content-Type": "application/json" };
        if (_humanToken) {
          hdrs["X-Studio-Human-Token"] = _humanToken;
        }
        const resp = await authFetch("/api/studio/arena/turn", {
          method: "POST",
          headers: hdrs,
          body: JSON.stringify({
            message,
            mount_files: mountFiles,
            offload_ids: offloadIds,
            reload_ids: reloadIds,
            evict_ids: evictIds,
            autonomous_kv_os: autonomousKvOs,
            max_tokens: Math.max(65536, Number(maxTokens || 65536)),
          }),
        });
        if (!resp.ok || !resp.body) {
          let errTxt = `HTTP ${resp.status}`;
          try {
            const j = await resp.json();
            if (j?.error) errTxt = j.error;
          } catch (_) {}
          throw new Error(errTxt);
        }
        const reader = resp.body.getReader();
        const dec = new TextDecoder("utf-8");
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
            if (line.startsWith("event:")) {
              curEvent = line.slice(6).trim();
            } else if (line.startsWith("data:")) {
              const payloadStr = line.slice(5).trim();
              try {
                const payload = JSON.parse(payloadStr);
                if (typeof handlers.onEvent === "function") handlers.onEvent(curEvent, payload);
                if (typeof handlers[curEvent] === "function") handlers[curEvent](payload);
              } catch (_) {}
            } else if (!line) {
              curEvent = "message";
            }
          }
        }
      },
      streamRace: async (
        {
          turns = null,
          scenario = null,
          autonomousKvOs = null,
          maxTokens = 65536,
          resetBefore = true,
        } = {},
        handlers = {}
      ) => {
        const hdrs = { "Content-Type": "application/json" };
        if (_humanToken) {
          hdrs["X-Studio-Human-Token"] = _humanToken;
        }
        const resp = await authFetch("/api/studio/arena/race", {
          method: "POST",
          headers: hdrs,
          body: JSON.stringify({
            turns,
            scenario,
            autonomous_kv_os: autonomousKvOs,
            max_tokens: Math.max(65536, Number(maxTokens || 65536)),
            reset_before: Boolean(resetBefore),
          }),
        });
        if (!resp.ok || !resp.body) {
          let errTxt = `HTTP ${resp.status}`;
          try {
            const j = await resp.json();
            if (j?.error) errTxt = j.error;
          } catch (_) {}
          throw new Error(errTxt);
        }
        const reader = resp.body.getReader();
        const dec = new TextDecoder("utf-8");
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
            if (line.startsWith("event:")) {
              curEvent = line.slice(6).trim();
            } else if (line.startsWith("data:")) {
              const payloadStr = line.slice(5).trim();
              try {
                const payload = JSON.parse(payloadStr);
                if (typeof handlers.onEvent === "function") handlers.onEvent(curEvent, payload);
                if (typeof handlers[curEvent] === "function") handlers[curEvent](payload);
              } catch (_) {}
            } else if (!line) {
              curEvent = "message";
            }
          }
        }
      },
    },

    runtime: {
      updateParams: (params = {}) => {
        const body = {};
        if (params.dpo_scale !== undefined) body.dpo_scale = params.dpo_scale;
        if (params.loop_detector_profile !== undefined) {
          body.loop_detector_profile = params.loop_detector_profile;
        }
        if (params.loop_breaker_mode !== undefined) {
          body.loop_breaker_mode = params.loop_breaker_mode;
        }
        if (params.context_mode !== undefined) {
          body.context_mode = params.context_mode;
        }
        return apiFetch("/api/studio/runtime_params", {
          method: "PUT",
          body,
        });
      },
      setLoopBreakerMode: (mode) =>
        apiFetch("/api/studio/loop-breaker", {
          method: "POST",
          body: { mode },
        }),
    },

    /** What models get to see (`kvlink/switches.py`). */
    switches: (_path, opts) => apiFetch("/api/studio/switches", opts),

    config: {
      get: (answerWith = "") => apiFetch(answerWith ? `/api/studio/config?answer_with=${encodeURIComponent(answerWith)}` : "/api/studio/config"),
      update: (values = {}) =>
        apiFetch("/api/studio/config", {
          method: "POST",
          body: { values },
        }),
      applyPreset: (presetId) =>
        apiFetch("/api/studio/config/preset", {
          method: "POST",
          body: { preset_id: presetId },
        }),
    },

    core: {
      listPresets: () => apiFetch("/api/studio/core/list_presets"),
      switchPreset: (presetId, { applyOverrides = true } = {}) =>
        apiFetch("/api/studio/core/switch", {
          method: "POST",
          body: {
            preset_id: presetId,
            apply_overrides: Boolean(applyOverrides),
          },
        }),
      save: ({ coreId = null, tag = null, soulPreset = null, saveDir = null } = {}) =>
        apiFetch("/api/studio/core/save", {
          method: "POST",
          body: {
            core_id: coreId,
            tag,
            soul_preset: soulPreset,
            save_dir: saveDir,
          },
        }),
      load: ({ bundleDir, applyOverrides = true } = {}) =>
        apiFetch("/api/studio/core/load", {
          method: "POST",
          body: {
            bundle_dir: bundleDir,
            apply_overrides: Boolean(applyOverrides),
          },
        }),
      fork: ({
        srcBundleDir = null,
        newCoreId,
        soulPresetOverride = null,
        saveDir = null,
        tag = null,
        attach = false,
      } = {}) =>
        apiFetch("/api/studio/core/fork", {
          method: "POST",
          body: {
            src_bundle_dir: srcBundleDir,
            new_core_id: newCoreId,
            soul_preset_override: soulPresetOverride,
            save_dir: saveDir,
            tag,
            attach: Boolean(attach),
          },
        }),
      diff: ({ bundleDirA = null, bundleDirB = null, compareActive = false } = {}) =>
        apiFetch("/api/studio/core/diff", {
          method: "POST",
          body: {
            bundle_dir_a: bundleDirA,
            bundle_dir_b: bundleDirB,
            compare_active: Boolean(compareActive),
          },
        }),
      getLayers: (layer = null) =>
        apiFetch(
          layer
            ? `/api/studio/core/layers?layer=${encodeURIComponent(String(layer))}`
            : "/api/studio/core/layers"
        ),
      updateLayer: (layer, { action = "update", data = null, persist = false, tag = null, saveDir = null, ...rest } = {}) =>
        apiFetch("/api/studio/core/layers", {
          method: "POST",
          body: {
            layer,
            action,
            data: data && typeof data === "object" ? data : rest,
            persist: Boolean(persist),
            tag,
            save_dir: saveDir,
          },
        }),
    },

    router: {
      preview: ({ query = "", maxK = null, shelfPrefix = null, allowCluster = true } = {}) => {
        const params = new URLSearchParams();
        params.set("q", String(query || ""));
        if (maxK !== null && maxK !== undefined) params.set("max_k", String(maxK));
        if (shelfPrefix) params.set("shelf_prefix", String(shelfPrefix));
        params.set("allow_cluster", allowCluster ? "1" : "0");
        return apiFetch(`/api/studio/router/preview?${params.toString()}`);
      },
      stats: () => apiFetch("/api/studio/router/stats"),
    },

    reflection: {
      modes: () => apiFetch("/api/studio/reflection/modes"),
      checkpoint: ({ activeTokens = null, nCtx = null, threadId = null, modePack = null } = {}) => {
        const params = new URLSearchParams();
        if (activeTokens !== null && activeTokens !== undefined) params.set("active_tokens", String(activeTokens));
        if (nCtx !== null && nCtx !== undefined) params.set("n_ctx", String(nCtx));
        if (threadId) params.set("thread_id", String(threadId));
        if (modePack) params.set("mode_pack", String(modePack));
        const q = params.toString();
        return apiFetch(q ? `/api/studio/reflection/checkpoint?${q}` : "/api/studio/reflection/checkpoint");
      },
      challenge: ({
        decision = "",
        evidence = "",
        contextSummary = "",
        modePack = null,
        customModes = null,
        waveSize = 8,
        metadata = null,
      } = {}) =>
        apiFetch("/api/studio/reflection/challenge", {
          method: "POST",
          body: {
            decision,
            evidence,
            context_summary: contextSummary,
            mode_pack: modePack,
            custom_modes: customModes,
            wave_size: waveSize,
            metadata,
          },
        }),
      microChallenge: (payload = {}) =>
        apiFetch("/api/studio/reflection/micro_challenge", {
          method: "POST",
          body: payload,
        }),
      runSession: (payload = {}) =>
        apiFetch("/api/studio/reflection/session", {
          method: "POST",
          body: payload,
        }),
      drift: ({ includeSamples = true, limit = 20 } = {}) => {
        const params = new URLSearchParams();
        params.set("include_samples", includeSamples ? "1" : "0");
        params.set("limit", String(limit || 20));
        return apiFetch(`/api/studio/reflection/drift?${params.toString()}`);
      },
      recordDriftSample: (payload = {}) =>
        apiFetch("/api/studio/reflection/drift/sample", {
          method: "POST",
          body: payload,
        }),
    },

    agent: {
      setContextMode: (contextMode, { threadId = null } = {}) =>
        apiFetch("/api/studio/context-mode", {
          method: "POST",
          body: { context_mode: contextMode, thread_id: threadId },
        }),
      amend: (threadId, newRequest, note = "") =>
        apiFetch("/api/studio/agent/amend", {
          method: "POST",
          body: { thread_id: threadId, new_request: newRequest, note },
        }),
      run: async (
        message,
        handlers = {},
        {
          contextMode = null,
          threadId = null,
          maxRounds = null,
          timeoutS = null,
          maxTokens = 69632,
          nCtx,
          compactHighWater,
          compactScope,
          autoApproveWrites = false,
          autoApproveCommands = false,
          interactiveApprovals = false,
        } = {}
      ) => {
        const hdrs = { "Content-Type": "application/json" };
        if (_humanToken) hdrs["X-Studio-Human-Token"] = _humanToken;
        const resp = await authFetch("/api/studio/agent/run", {
          method: "POST",
          headers: hdrs,
          body: JSON.stringify({
            message,
            context_mode: contextMode,
            thread_id: threadId,
            max_rounds: maxRounds,
            timeout_s: timeoutS,
            max_tokens: Math.max(65536, Number(maxTokens || 69632)),
            n_ctx: nCtx,
            compact_high_water: compactHighWater,
            compact_scope: compactScope,
            auto_approve_writes: Boolean(autoApproveWrites),
            auto_approve_commands: Boolean(autoApproveCommands),
            interactive_approvals: Boolean(interactiveApprovals),
          }),
        });
        if (!resp.ok || !resp.body) {
          let errTxt = `HTTP ${resp.status}`;
          try {
            const j = await resp.json();
            if (j?.error) errTxt = j.error;
          } catch (_) {}
          throw new Error(errTxt);
        }
        const reader = resp.body.getReader();
        const dec = new TextDecoder("utf-8");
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
            if (line.startsWith("event:")) {
              curEvent = line.slice(6).trim();
            } else if (line.startsWith("data:")) {
              try {
                const payload = JSON.parse(line.slice(5).trim());
                if (typeof handlers.onEvent === "function") handlers.onEvent(curEvent, payload);
                if (typeof handlers[curEvent] === "function") handlers[curEvent](payload);
              } catch (_) {}
            } else if (!line) {
              curEvent = "message";
            }
          }
        }
      },
    },

    ab: {
      status: () => apiFetch("/api/studio/ab/status"),
      configure: (cfg = {}) =>
        apiFetch("/api/studio/ab/configure", {
          method: "POST",
          body: cfg,
        }),
      cloneDirB: (label = "pi_sandbox") =>
        apiFetch("/api/studio/ab/clone-dir-b", {
          method: "POST",
          body: { label },
        }),
      steer: (lane, message) =>
        apiFetch("/api/studio/ab/steer", {
          method: "POST",
          body: { lane, message },
        }),
      saveNote: ({ turnIdx, winner = "", tags = [], whyBetter = "", harnessIdea = "" }) =>
        apiFetch("/api/studio/ab/note", {
          method: "POST",
          body: {
            turn_idx: Number(turnIdx),
            winner,
            tags,
            why_better: whyBetter,
            harness_idea: harnessIdea,
          },
        }),
      diff: () => apiFetch("/api/studio/ab/diff"),
      exportMarkdown: () => apiFetch("/api/studio/ab/export"),
      run: async (
        {
          prompt,
          target = "both",
          executionMode = null,
          maxRounds = null,
          timeoutS = null,
          maxTokens = 65536,
        } = {},
        handlers = {}
      ) => {
        const hdrs = { "Content-Type": "application/json" };
        if (_humanToken) hdrs["X-Studio-Human-Token"] = _humanToken;
        const resp = await authFetch("/api/studio/ab/run", {
          method: "POST",
          headers: hdrs,
          body: JSON.stringify({
            prompt,
            target,
            execution_mode: executionMode,
            max_rounds: maxRounds,
            timeout_s: timeoutS,
            max_tokens: Math.max(65536, Number(maxTokens || 65536)),
          }),
        });
        if (!resp.ok || !resp.body) {
          let errTxt = `HTTP ${resp.status}`;
          try {
            const j = await resp.json();
            if (j?.error) errTxt = j.error;
          } catch (_) {}
          throw new Error(errTxt);
        }
        const reader = resp.body.getReader();
        const dec = new TextDecoder("utf-8");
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
            if (line.startsWith("event:")) {
              curEvent = line.slice(6).trim();
            } else if (line.startsWith("data:")) {
              try {
                const payload = JSON.parse(line.slice(5).trim());
                if (typeof handlers.onEvent === "function") handlers.onEvent(curEvent, payload);
                if (typeof handlers[curEvent] === "function") handlers[curEvent](payload);
              } catch (_) {}
            } else if (!line) {
              curEvent = "message";
            }
          }
        }
      },
    },

    swarm: {
      plan: ({ preset = "full_plus_trim", customLanes = null } = {}) =>
        apiFetch("/api/studio/swarm/plan", {
          method: "POST",
          body: { preset, custom_lanes: customLanes },
        }),
      fanout: ({ prompt, lanes, maxTokens = 65536, preset = "custom" }) =>
        apiFetch("/api/studio/swarm/fanout", {
          method: "POST",
          body: {
            prompt,
            lanes,
            max_tokens: Math.max(65536, Number(maxTokens || 65536)),
            preset,
          },
        }),
      promote: ({ runId, laneId, forkThread = false }) =>
        apiFetch("/api/studio/swarm/promote", {
          method: "POST",
          body: {
            run_id: runId,
            lane_id: laneId,
            fork_thread: Boolean(forkThread),
          },
        }),
    },

    perf: {
      get: () => apiFetch("/api/studio/perf"),
      clear: () => apiFetch("/api/studio/perf/clear", { method: "POST", body: {} }),
    },

    sigkv: {
      active: () => apiFetch("/api/studio/sigkv/active"),
      hotswap: (payload = {}) =>
        apiFetch("/api/studio/sigkv/hotswap", {
          method: "POST",
          body: payload,
        }),
    },

    lenses: {
      list: () => apiFetch("/api/studio/lenses"),
      activate: (lensId) =>
        apiFetch("/api/studio/lenses", { method: "POST", body: { action: "activate", lens_id: lensId } }),
      save: (lensSpec) =>
        apiFetch("/api/studio/lenses", { method: "POST", body: { action: "save", lens: lensSpec } }),
    },

    snapshots: {
      list: () => apiFetch("/api/studio/snapshots"),
      save: (name = "", note = "") =>
        apiFetch("/api/studio/snapshots", { method: "POST", body: { name, note } }),
      restore: (snapshotId) =>
        apiFetch("/api/studio/snapshots/restore", { method: "POST", body: { snapshot_id: snapshotId } }),
      remove: (snapshotId) =>
        apiFetch(`/api/studio/snapshots/${encodeURIComponent(snapshotId)}`, { method: "DELETE" }),
      diff: (a, b = "current") =>
        apiFetch(`/api/studio/snapshots/diff?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}`),
    },

    tutorials: {
      targets: () => apiFetch("/api/studio/tutorials/targets"),
      stage: (scene) =>
        apiFetch("/api/studio/tutorials/stage", { method: "POST", body: { scene } }),
      askHelper: (question, { tutorialContext = null, useLlm = true } = {}) =>
        apiFetch("/api/studio/tutorials/helper", {
          method: "POST",
          body: {
            question,
            tutorial_context: tutorialContext,
            use_llm: Boolean(useLlm),
          },
        }),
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
      call: (address) => apiFetch(address, { method: "PUT", body: {} }), // of a line in `notice_buttons`
      bringBack: (files) => apiFetch("/api/studio/kv/bring_back", { method: "POST", body: { files } }), // that left a full card
      undo: (eventId = null) => apiFetch("/api/studio/undo", { method: "POST", body: { event_id: eventId } }),
      askAgain: (runId, reading = false) => apiFetch("/api/studio/agent/ask_again", { method: "POST", body: { run_id: runId, reading } }), // the end of "Yes for this run", or only of the yes to read
      resolveApproval: (approvalId, callId, argsSha256, approved, forRun = false, keep = "") =>
        apiFetch("/api/studio/approval", {
          method: "POST",
          body: { approval_id: approvalId, call_id: callId, args_sha256: argsSha256, approved: Boolean(approved), ...(forRun ? { for_run: true } : {}), ...(keep ? { keep } : {}) },
        }),
    },

    timeline: {
      get: (threadId = null) =>
        apiFetch(`/api/studio/timeline${threadId ? `?thread_id=${encodeURIComponent(threadId)}` : ""}`),
      inspectFrame: (frameId) =>
        apiFetch(`/api/studio/turn_frame?frame_id=${encodeURIComponent(frameId)}`),
      simulateLoad: ({ nAgents = 10, nTransient = 40, threadId = null } = {}) =>
        apiFetch("/api/studio/timeline/simulate_load", {
          method: "POST",
          body: { n_agents: nAgents, n_transient: nTransient, thread_id: threadId },
        }),
      importKvfr: ({ path = "", jsonl = "" } = {}) =>
        apiFetch("/api/studio/timeline/import_kvfr", {
          method: "POST",
          body: { path, jsonl },
        }),
    },

    scouts: {
      runBlindspot: ({ task = "", scoutPaths = [], query = "", threadId = null } = {}) =>
        apiFetch("/api/studio/scout/run", {
          method: "POST",
          body: { task, scout_paths: scoutPaths, query, thread_id: threadId },
        }),
      runSubagent: ({ role = "Codebase Scout", task = "", paths = [], readOnly = true, threadId = null } = {}) =>
        apiFetch("/api/studio/subagent/run", {
          method: "POST",
          body: { role, task, paths, read_only: Boolean(readOnly), thread_id: threadId },
        }),
    },

    agentControl: {
      abort: (threadId = null) =>
        apiFetch("/api/studio/agent/abort", { method: "POST", body: { thread_id: threadId } }),
      followUp: (message, threadId = null) =>
        apiFetch("/api/studio/agent/followup", { method: "POST", body: { message, thread_id: threadId } }),
    },

    tools: {
      getRegistry: () => apiFetch("/api/studio/tools/registry"),
      search: (query, limit = 12) =>
        apiFetch("/api/studio/tools/search", { method: "POST", body: { query, limit } }),
      describe: (names, mountT3 = true) =>
        apiFetch("/api/studio/tools/describe", { method: "POST", body: { names, mount_t3: Boolean(mountT3) } }),
    },

    skills: {
      list: () => apiFetch("/api/studio/skills"),
      load: (name, tier = "T3") =>
        apiFetch("/api/studio/skills/load", { method: "POST", body: { name, tier } }),
      reloadExtensions: () => apiFetch("/api/studio/extensions/reload", { method: "POST", body: {} }),
    },

    mcpClient: {
      listServers: () => apiFetch("/api/studio/mcp/servers"),
      addServer: (cfg) => apiFetch("/api/studio/mcp/servers", { method: "POST", body: cfg }),
      connect: (serverId) =>
        apiFetch("/api/studio/mcp/servers/connect", { method: "POST", body: { server_id: serverId } }),
      disconnect: (serverId) =>
        apiFetch("/api/studio/mcp/servers/disconnect", { method: "POST", body: { server_id: serverId } }),
      remove: (serverId) =>
        apiFetch("/api/studio/mcp/servers/remove", { method: "POST", body: { server_id: serverId } }),
      atStart: (serverId, on) => apiFetch("/api/studio/mcp/servers/at_start", { method: "POST", body: { server_id: serverId, on } }),
      setPolicy: (serverId, toolName, policy) =>
        apiFetch("/api/studio/mcp/servers/policy", {
          method: "POST",
          body: { server_id: serverId, tool_name: toolName, policy },
        }),
    },

    chat: {
      createThread: ({ title = null, projectId = null, pinned = false, horizonRank = null, stripSummaries = null, select = true } = {}) =>
        apiFetch("/api/studio/threads", {
          method: "POST",
          body: {
            title,
            project_id: projectId,
            pinned: Boolean(pinned),
            horizon_rank: horizonRank,
            strip_summaries: stripSummaries,
            select: Boolean(select),
          },
        }),
      fork: (threadId = null, title = null, { turnIndex = null, harnessOverrides = null } = {}) =>
        apiFetch("/api/studio/threads/fork", {
          method: "POST",
          body: {
            thread_id: threadId,
            title,
            turn_index: turnIndex,
            harness_overrides: harnessOverrides,
          },
        }),
      renameThread: (threadId, title) =>
        apiFetch("/api/studio/threads/rename", { method: "POST", body: { thread_id: threadId, title } }),
      selectThread: (threadId, { restoreContext = true } = {}) =>
        apiFetch("/api/studio/threads/select", {
          method: "POST",
          body: { thread_id: threadId, restore_context: Boolean(restoreContext) },
        }),
      pinThread: (threadId, pinned = true) =>
        apiFetch("/api/studio/threads/pin", { method: "POST", body: { thread_id: threadId, pinned: Boolean(pinned) } }),
      moveThread: (threadId, projectId = null) =>
        apiFetch("/api/studio/threads/move", { method: "POST", body: { thread_id: threadId, project_id: projectId } }),
      deleteThread: (threadId) =>
        apiFetch("/api/studio/threads/delete", { method: "POST", body: { thread_id: threadId } }),
      rewindThread: (threadId, turnIndex, { restoreContext = true } = {}) =>
        apiFetch("/api/studio/threads/rewind", {
          method: "POST",
          body: { thread_id: threadId, turn_index: Number(turnIndex || 0), restore_context: Boolean(restoreContext) },
        }),
      pageOut: (turnId, saveEpisode = false, threadId = null) =>
        apiFetch("/api/studio/threads/page_out", {
          method: "POST",
          body: { turn_id: turnId, save_episode: saveEpisode, thread_id: threadId },
        }),

      stop: (answerId) => apiFetch("/api/studio/chat/stop", { method: "POST", body: { answer_id: answerId } }),

      async look(body, handlers) {
        const { streamPostSse } = await import("/v2/modules/sdk_serializers.js");
        await streamPostSse("/api/studio/chat/look_again", body, handlers, authFetch);
      },

      async send(message, handlers = {}, opts = {}) {
        const reqModel = typeof opts.model === "string" ? opts.model.trim() : "";
        const payload = {
          message,
          thread_id: opts.threadId || state?.activeThreadId || null,
          enable_tools: opts.enableTools !== false,
          max_tokens: Math.max(65536, Number(opts.maxTokens || 262144)),
        };
        if (reqModel && reqModel.toLowerCase() !== "auto") {
          payload.model = reqModel;
        }
        const resp = await authFetch("/api/studio/chat", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            ...(_humanToken ? { "X-Studio-Human-Token": _humanToken } : {}),
          },
          body: JSON.stringify(payload),
          credentials: "same-origin",
        });
        handlers.named?.(resp.headers.get("X-KVDeck-Answer"));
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
     * Sandboxed Microfrontend Host Bridge (`runtime: "iframe"` / `trust_mode: "iframe"` or external workspace skin).
     * Never exposes X-Studio-Human-Token, raw guardrails/audit logs, or privileged approval APIs to iframe skins.
     */
    iframeHost: {
      sanitizeStateForIframe,

      mountSandboxedSkin(hostEl, entryUrl, skinManifest, opts = {}) {
        const manifest = skinManifest || {};
        const tabs = manifest.slots?.workbench_tabs || manifest.tabs || [];
        let currentTabId = opts.activeTabId || tabs[0]?.id || "main";
        const getCurrentTheme = () =>
          (typeof document !== "undefined" && document.documentElement?.dataset?.theme) || "sage-light";

        const rawNs = manifest.webmcp_namespaces || manifest.webmcp_namespace;
        const allowedNamespaces = Array.isArray(rawNs)
          ? rawNs.map((x) => String(x || "").trim()).filter(Boolean)
          : typeof rawNs === "string" && rawNs.trim()
            ? [rawNs.trim()]
            : [];
        const primaryNamespace =
          typeof manifest.webmcp_namespace === "string" && manifest.webmcp_namespace.trim()
            ? manifest.webmcp_namespace.trim()
            : allowedNamespaces[0] || "";

        const safeManifest = {
          id: String(manifest.id || ""),
          name: String(manifest.name || ""),
          version: String(manifest.version || ""),
          runtime: "iframe",
          webmcp_namespace: primaryNamespace,
          tabs,
        };

        const iframe = document.createElement("iframe");
        iframe.className = "skin-iframe iframe-skin-frame";
        iframe.title = `${safeManifest.name || safeManifest.id || "Studio"} sandboxed skin`;
        iframe.setAttribute("sandbox", "allow-scripts");
        iframe.setAttribute("referrerpolicy", "no-referrer");
        iframe.style.width = "100%";
        iframe.style.height = "100%";
        iframe.style.border = "0";
        iframe.style.display = "block";
        iframe.src = entryUrl;

        const channel = new MessageChannel();
        const port = channel.port1;
        const pendingWebMCP = new Map(); // reqId -> { resolve, reject, timer }
        let unmounted = false;
        let portTransferred = false;

        const postToIframe = (payload) => {
          if (unmounted) return;
          try {
            port.postMessage(payload);
          } catch {
            // Port closed during teardown
          }
        };

        // Only what is served from Studio's own folder is ours. A skin from the project folder gets what an agent gets.
        const outside = String(entryUrl).startsWith("/skins/")
          ? null
          : import("/v2/modules/outside_skin.js").then((m) =>
              m.outsideSkin(apiFetch, (st) => postToIframe({ type: "state_changed", state: sanitizeStateForIframe(st) }))
            );
        outside?.catch(() => {});

        const SAFE_RPC = {
          "files.list": async (params = {}) => {
            const prefix = String(params.prefix || "");
            return apiFetch(`/api/studio/files?prefix=${encodeURIComponent(prefix)}&actor=agent`);
          },
          "files.read": async (params = {}) => {
            const path = String(params.path || "");
            if (!path) throw new Error("files.read requires path");
            return apiFetch(`/api/studio/file?path=${encodeURIComponent(path)}&actor=agent`);
          },
          "graph.get": async () => apiFetch("/api/studio/graph?actor=agent"),
          "catalog.query": async (params = {}) =>
            sdk.catalog.query({
              plan: params.plan ?? null,
              kql: params.kql ?? null,
              refresh: params.refresh !== false,
            }),
          "kv.mountFile": async (params = {}) => {
            const path = String(params.path || "").trim();
            if (!path) throw new Error("kv.mountFile requires path");
            const tier = params.tier === "T2" ? "T2" : "T1";
            const res = await sdk.kv.mountFile(path, tier);
            refreshState().catch(() => {});
            return res;
          },
          "kv.evict": async (params = {}) => {
            const brickId = String(params.brickId || params.brick_id || "").trim();
            if (!brickId) throw new Error("kv.evict requires brickId");
            const res = await sdk.kv.evict(brickId);
            refreshState().catch(() => {});
            return res;
          },
          "ui.openFile": async (params = {}) => {
            const path = String(params.path || "").trim();
            if (!path) throw new Error("ui.openFile requires path");
            emitLocal("open_file", {
              path,
              switchToIde: Boolean(params.switchToIde),
            });
            return { ok: true, path };
          },
          "ui.toast": async (params = {}) => {
            const message = String(params.message || "").trim();
            if (message) emitLocal("toast", { message });
            return { ok: true };
          },
          "webmcp.registerTool": async (params = {}) => {
            const tool = params.tool && typeof params.tool === "object" ? params.tool : params;
            const name = String(tool?.name || "").trim();
            if (!name || !name.includes(".")) {
              throw new Error(`Invalid WebMCP tool name '${name}' (must be namespaced)`);
            }
            const ns = name.split(".", 1)[0];
            if (IFRAME_RESERVED_WEBMCP_NAMESPACES.has(ns)) {
              throw new Error(`Reserved namespace '${ns}.*' cannot be registered by iframe skins`);
            }
            if (primaryNamespace && !name.startsWith(`${primaryNamespace}.`) && !allowedNamespaces.includes(ns)) {
              throw new Error(
                `Tool '${name}' must start with declared webmcp_namespace '${primaryNamespace}.'`
              );
            }
            if (!allowedNamespaces.length || !allowedNamespaces.includes(ns)) {
              throw new Error(
                `Tool '${name}' outside skin's declared webmcp_namespace (${allowedNamespaces.join(", ") || "none"})`
              );
            }

            sdk.webmcp.registerTool(
              {
                name,
                description: String(tool.description || ""),
                inputSchema: tool.inputSchema || { type: "object", properties: {} },
                risk: String(tool.risk || "read_ui"),
                handler: (args) =>
                  new Promise((resolve, reject) => {
                    if (unmounted) {
                      reject(new Error("Iframe skin unmounted"));
                      return;
                    }
                    const reqId = `if_${Math.random().toString(36).slice(2, 10)}`;
                    const timer = setTimeout(() => {
                      pendingWebMCP.delete(reqId);
                      reject(new Error(`Iframe WebMCP tool '${name}' timed out`));
                    }, 10000);
                    pendingWebMCP.set(reqId, { resolve, reject, timer });
                    postToIframe({ type: "webmcp_invoke", reqId, name, arguments: args || {} });
                  }),
              },
              manifest.id
            );
            const flushed = await sdk.webmcp.flushTools(manifest.id);
            return { ok: true, name, flushed };
          },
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
              else pending.reject(new Error(msg.error || "Iframe tool execution failed"));
            }
            return;
          }

          const isRpc =
            msg.type === "rpc_request" ||
            (typeof msg.method === "string" && msg.id !== undefined && msg.type !== "webmcp_result");
          if (!isRpc) return;

          const fn = Object.prototype.hasOwnProperty.call(SAFE_RPC, msg.method) ? SAFE_RPC[msg.method] : null;
          if (!fn) {
            postToIframe({
              type: "rpc_response",
              id: msg.id,
              ok: false,
              error: `Denied RPC method: ${String(msg.method || "")}`,
            });
            return;
          }
          try {
            const asAgent = outside && (await outside).rpc[msg.method];
            const result = await (asAgent || fn)(msg.params || {});
            postToIframe({ type: "rpc_response", id: msg.id, ok: true, result });
          } catch (err) {
            postToIframe({
              type: "rpc_response",
              id: msg.id,
              ok: false,
              error: String(err?.message || err),
            });
          }
        };
        port.start();

        const unsubState = sdk.subscribe((st) => {
          if (!portTransferred) return;
          if (outside) outside.then((o) => o.stateChanged()).catch(() => {});
          else postToIframe({ type: "state_changed", state: sanitizeStateForIframe(st) });
        });
        const unsubTheme = sdk.ui.onLocal("theme_changed", ({ theme }) => {
          if (!portTransferred) return;
          postToIframe({ type: "theme_changed", theme: theme || getCurrentTheme() });
        });
        const unsubA11y = sdk.ui.onLocal("a11y_changed", ({ prefs }) => {
          if (!portTransferred) return;
          postToIframe({ type: "a11y_changed", prefs: prefs || {} });
        });
        const unsubTab = sdk.ui.onLocal("tab_changed", ({ tabId }) => {
          currentTabId = tabId || currentTabId;
          if (!portTransferred) return;
          postToIframe({ type: "tab_changed", tabId: currentTabId });
        });
        const unsubOpen = sdk.ui.onLocal("open_file", ({ path }) => {
          if (!portTransferred || !path) return;
          const tell = (p) => p && postToIframe({ type: "open_file", path: p });
          if (outside) outside.then((o) => o.visiblePath(path)).then(tell, () => {});
          else tell(path);
        });

        iframe.addEventListener("load", async () => {
          if (unmounted || portTransferred) return;
          portTransferred = true;
          const firstState = outside ? await outside.then((o) => o.readState()).catch(() => ({})) : state;
          const opened = opts.activeFilePath || null;
          const firstFile = outside ? await outside.then((o) => o.visiblePath(opened)).catch(() => null) : opened;
          if (unmounted) return;
          let initA11y = {};
          try {
            initA11y = JSON.parse(localStorage.getItem("kvlink-studio-a11y") || "{}") || {};
          } catch (_) {}
          try {
            iframe.contentWindow?.postMessage(
              {
                type: "kvlink:studio:init",
                manifest: safeManifest,
                theme: getCurrentTheme(),
                a11y: initA11y,
                activeTabId: currentTabId,
                activeFilePath: firstFile,
                state: sanitizeStateForIframe(firstState),
              },
              "*",
              [channel.port2]
            );
          } catch (err) {
            console.error("[KVStudio SDK] iframe init handshake failed:", err);
          }
        });

        hostEl.innerHTML = "";
        hostEl.appendChild(iframe);

        return {
          unmount() {
            if (unmounted) return;
            unmounted = true;
            for (const pending of pendingWebMCP.values()) {
              clearTimeout(pending.timer);
              pending.reject(new Error("Iframe skin unmounted"));
            }
            pendingWebMCP.clear();
            unsubState();
            unsubTheme();
            unsubA11y();
            unsubTab();
            unsubOpen();
            sdk.webmcp.clearSkinTools(manifest.id);
            port.onmessage = null;
            try {
              port.close();
            } catch {
              // ignore
            }
            iframe.remove();
          },
        };
      },
    },

    hardware: {
      async probe({ probePorts = true } = {}) {
        return apiFetch(`/api/studio/hardware/probe?ports=${probePorts ? "1" : "0"}`);
      },
      async reconfigureAdapter({ adapterType, baseUrl, defaultModel = null, maxTokens = 65536, apiKey = "" }) {
        const res = await apiFetch("/api/studio/adapter/reconfigure", {
          method: "POST",
          body: {
            adapter_type: adapterType,
            base_url: baseUrl,
            default_model: defaultModel,
            max_tokens: Math.max(65536, Number(maxTokens || 65536)),
            api_key: apiKey,
          },
        });
        await refreshState().catch(() => {});
        return res;
      },
      async installProposal({ tierId = null, repoId = null, filename = null, expectedSha256 = null } = {}) {
        return apiFetch("/api/studio/hardware/install_proposal", {
          method: "POST",
          body: {
            tier_id: tierId,
            repo_id: repoId,
            filename,
            expected_sha256: expectedSha256,
          },
        });
      },
    },

    kb: {
      search: (q, topK = 6) =>
        apiFetch(`/api/studio/kb/search?q=${encodeURIComponent(String(q || ""))}&top_k=${encodeURIComponent(String(topK || 6))}`),
      doc: (slug = "") =>
        apiFetch(slug ? `/api/studio/kb/doc?slug=${encodeURIComponent(slug)}` : "/api/studio/kb/doc"),
      webmcpGuide: () => apiFetch("/api/studio/kb/webmcp_guide"),
      instructionStack: () => apiFetch("/api/studio/kb/instruction_stack"),
      pinBrick: () => apiFetch("/api/studio/kb/pin_brick", { method: "POST", body: {} }),
    },

    mcp: {
      rpc: (method, params = {}, { mode = "kb", id = 1 } = {}) =>
        apiFetch(`/api/studio/mcp?mode=${encodeURIComponent(mode)}`, {
          method: "POST",
          body: { jsonrpc: "2.0", id, method, params },
        }),
    },

    chimera: {
      status: () => apiFetch("/api/studio/chimera/status"),
      getConfig: () => apiFetch("/api/studio/chimera/config"),
      organs: () => apiFetch("/api/studio/chimera/organs"),
      selectOrgan: (payload = {}) =>
        apiFetch("/api/studio/chimera/organs/select", {
          method: "POST",
          body: payload,
        }),
      telemetry: () => apiFetch("/api/studio/chimera/telemetry"),
      turn: (payload = {}) =>
        apiFetch("/api/studio/chimera/turn", {
          method: "POST",
          body: payload,
        }),
      bargeIn: (payload = {}) =>
        apiFetch("/api/studio/chimera/barge_in", {
          method: "POST",
          body: payload,
        }),
      updateConfig: (payload = {}) =>
        apiFetch("/api/studio/chimera/config", {
          method: "POST",
          body: payload,
        }),
      mintVoicePack: (payload = {}) =>
        apiFetch("/api/studio/chimera/voice_pack", {
          method: "POST",
          body: payload,
        }),
      resolveWsUrl: (rawUrl = "") => {
        const cleaned = String(rawUrl || "").trim();
        const appendToken = (urlStr) => {
          if (!_humanToken || /[?&]token=/.test(urlStr)) return urlStr;
          const sep = urlStr.includes("?") ? "&" : "?";
          return `${urlStr}${sep}token=${encodeURIComponent(_humanToken)}`;
        };
        if (cleaned.startsWith("/")) {
          const base =
            typeof window !== "undefined" && window.location?.host
              ? `${window.location.protocol === "https:" ? "wss:" : "ws:"}//${window.location.host}${cleaned}`
              : `ws://127.0.0.1:8770${cleaned}`;
          return appendToken(base);
        }
        if (cleaned) {
          if (typeof window !== "undefined" && window.location?.host && cleaned.includes(`//${window.location.host}/`)) {
            return appendToken(cleaned);
          }
          return cleaned;
        }
        if (typeof window !== "undefined" && window.location?.host) {
          const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
          return appendToken(`${proto}//${window.location.host}/ws/studio/chimera/direct_audio`);
        }
        return appendToken("ws://127.0.0.1:8770/ws/studio/chimera/direct_audio");
      },
    },
  };

  if (typeof window !== "undefined") {
    window.KVStudio = sdk;
  }
  return sdk;
}

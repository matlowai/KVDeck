/**
 * KVDeck Studio v2 — Closure-Isolated Portable Headless API Client
 *
 * Captures `window.__STUDIO_HUMAN_TOKEN__` into a private module closure on init
 * and deletes it from `window` so third-party skins/scripts cannot inspect it.
 */

import { stepWords } from "./live_answer.js";
import { RELOAD_TEXT, createSessionRecovery } from "./session_recovery.js";

/** What the coding agent sends, as the events of an ordinary answer. `step`: what it does now. */
export function agentEvent(name, payload) {
  if (name === "token") return [["content", payload]];
  if (name === "reasoning") return [["think", payload]];
  if (name === "tool_call") return [["step", { text: stepWords(payload.tool, payload.arguments) }]];
  if (name === "tool_result" && payload.mutated_paths?.length) return [["files", { paths: payload.mutated_paths }]];
  if (name === "context_relief" && payload.action === "repeated") return [["step", { text: payload.text }]];
  if (name === "context_relief" && payload.action === "in_circles") return [["circle", { text: payload.honest_label }]];
  if (name === "context_relief") return ["card_full", "left_out", "after_edit", "changed_elsewhere"].includes(payload.action) ? [["card_full", { text: payload.honest_label }]] : [];
  if (name === "timeout") return [["card_full", { text: `The coding agent stopped here: ${Math.round(payload.timeout_s / 6) / 10} minutes are the limit that is set for one request. Say "go on" and it goes on.` }]];
  if (name === "done" && payload.turn_id) return [["done", { ...payload, turn: { id: payload.turn_id, thread_id: payload.thread_id, content: payload.final_text, receipt: payload } }]];
  return name === "error" || name === "done" ? [[name, payload]] : [];
}

export const DEFAULT_MAX_TOKENS = 262144;
export const MIN_THINKING_MAX_TOKENS = 65536;

let _capturedHumanToken = "";

export function captureHumanToken() {
  if (typeof window !== "undefined" && typeof window.__STUDIO_HUMAN_TOKEN__ === "string") {
    const raw = window.__STUDIO_HUMAN_TOKEN__;
    if (raw) {
      _capturedHumanToken = raw;
    }
    try {
      delete window.__STUDIO_HUMAN_TOKEN__;
    } catch {
      window.__STUDIO_HUMAN_TOKEN__ = undefined;
    }
  }
  return _capturedHumanToken;
}

// Immediately capture and scrub token from `window` at module load time
captureHumanToken();

export function getHumanToken() {
  if (!_capturedHumanToken) {
    captureHumanToken();
  }
  return _capturedHumanToken;
}

export function buildHeaders(hasJsonBody = false) {
  const headers = {};
  const token = getHumanToken();
  if (token) {
    headers["X-Studio-Human-Token"] = token;
  }
  if (hasJsonBody) {
    headers["Content-Type"] = "application/json";
  }
  return headers;
}

const session = createSessionRecovery({
  getToken: getHumanToken,
  setToken: (token) => {
    _capturedHumanToken = token;
  },
});

/** For callers that learn of a restart some other way, such as a closed voice socket. */
export function renewSession(sent = getHumanToken()) {
  return session.renew(sent);
}

async function tokenRefused(resp, isRead) {
  if (resp.status !== 403) return false;
  const body = await resp.clone().json().catch(() => null);
  // The server checks the token before a write does anything, so only that refusal is safe to resend.
  if (body?.code === "HUMAN_AUTH_OR_CSRF_FAILED" && String(body.error).includes("X-Studio-Human-Token")) return true;
  // A read's refusal does not say why. renewSession() tells: a real refusal leaves the token unchanged.
  return isRead && body?.code === "HUMAN_PRINCIPAL_REQUIRED";
}

/** fetch() with the human token; after a server restart it gets the new one and resends once. */
export async function authFetch(url, init = {}) {
  const send = (token) =>
    fetch(url, { ...init, headers: { ...init.headers, ...(token ? { "X-Studio-Human-Token": token } : {}) } });
  const isRead = (init.method || "GET").toUpperCase() === "GET";
  const sent = getHumanToken();
  const resp = await send(sent);
  if (!(await tokenRefused(resp, isRead))) return resp;
  if (await session.renew(sent)) {
    const again = await send(getHumanToken());
    if (!isRead && (await tokenRefused(again, isRead))) session.showReloadNotice();
    return again;
  }
  if (session.isDead()) {
    return new Response(JSON.stringify({ error: RELOAD_TEXT, code: "STUDIO_RELOAD_REQUIRED" }), { status: 403 });
  }
  return resp;
}

export async function requestJson(path, { method = "GET", body = undefined, signal = undefined } = {}) {
  const hasBody = body !== undefined;
  const resp = await authFetch(path, {
    method,
    headers: buildHeaders(hasBody),
    body: hasBody ? JSON.stringify(body) : undefined,
    cache: "no-store",
    signal,
  });
  const text = await resp.text();
  let parsed = {};
  if (text.trim()) {
    try {
      parsed = JSON.parse(text);
    } catch {
      parsed = { raw: text };
    }
  }
  if (!resp.ok) {
    const msg = parsed?.error || `HTTP ${resp.status} on ${method} ${path}`;
    const err = new Error(msg);
    err.status = resp.status;
    err.payload = parsed;
    throw err;
  }
  return parsed;
}

/** POST, and `onLine(text)` for each line of the answer as it comes, until it ends or `signal` ends it. The next line waits until `onLine` is
 *  done with this one, and so does the server: else what comes faster than the page can show it fills the memory. */
export async function requestStream(path, { body = {}, signal, onLine }) {
  const resp = await authFetch(path, { method: "POST", headers: buildHeaders(true), body: JSON.stringify(body), cache: "no-store", signal });
  if (!resp.ok) {
    const said = await resp.json().catch(() => ({}));
    throw Object.assign(new Error(said.error || `HTTP ${resp.status}`), { status: resp.status });
  }
  const reader = resp.body.pipeThrough(new TextDecoderStream()).getReader();
  let rest = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;
    const lines = (rest + value).split("\n");
    rest = lines.pop();
    for (const line of lines) if (line) await onLine(line);
  }
}

export const api = {
  getCapabilities() {
    return requestJson("/api/studio/capabilities");
  },

  getState() {
    return requestJson("/api/studio/state");
  },

  getPipelineTopology() {
    return requestJson("/api/studio/pipeline/topology");
  },

  selectBackend(payload) {
    return requestJson("/api/studio/backend/select", { method: "POST", body: payload });
  },

  swapBackbone(payload) {
    return requestJson("/api/studio/pipeline/swap_backbone", { method: "POST", body: payload });
  },

  /** Unload one model, load another (load_model.js). */
  localModel(payload = {}) {
    return requestJson("/api/studio/local_model", { method: "POST", body: payload });
  },

  swapEar(payload) {
    return requestJson("/api/studio/pipeline/swap_ear", { method: "POST", body: payload });
  },

  probeBackends(payload = {}) {
    return requestJson("/api/studio/backend/probe", { method: "POST", body: payload });
  },

  selectChimeraPipeline(payload) {
    return requestJson("/api/studio/chimera/pipeline/select", { method: "POST", body: payload });
  },

  updateSteerSpeechLora(payload) {
    return requestJson("/api/studio/chimera/lora", { method: "POST", body: payload });
  },

  getEffectiveConfig({ sessionId = null, maxTokens = null, contextMode = null, promptTokens = 0 } = {}) {
    const params = new URLSearchParams();
    if (sessionId) params.set("session_id", String(sessionId));
    if (maxTokens !== null && maxTokens !== undefined) params.set("max_tokens", String(maxTokens));
    if (contextMode) params.set("context_mode", String(contextMode));
    if (promptTokens > 0) params.set("prompt_tokens", String(promptTokens));
    const q = params.toString();
    return requestJson(`/api/studio/config/effective${q ? `?${q}` : ""}`);
  },

  replayEvents({ afterCursor = 0, sessionId = null, limit = 128 } = {}) {
    const params = new URLSearchParams({
      after_cursor: String(Math.max(0, Number(afterCursor) || 0)),
      limit: String(Math.max(1, Math.min(512, Number(limit) || 128))),
    });
    if (sessionId) params.set("session_id", String(sessionId));
    return requestJson(`/api/studio/events/replay?${params.toString()}`);
  },

  getCanonicalCoreLayers() {
    return requestJson("/api/studio/core/layers?format=canonical");
  },

  editCoreLayer(payload) {
    return requestJson("/api/studio/core/layers", { method: "PUT", body: payload });
  },

  saveCoreBundle(payload = {}) {
    return requestJson("/api/studio/core/save", { method: "POST", body: payload });
  },

  listCorePresets() {
    return requestJson("/api/studio/core/list_presets");
  },

  swapWorkspaceSoul(payload) {
    return requestJson("/api/studio/workspace/soul", { method: "POST", body: payload });
  },

  runSleepConsolidate(payload = {}) {
    return requestJson("/api/studio/memory/sleep_consolidate", { method: "POST", body: payload });
  },

  /** Git-ignored files are left out unless asked for; they can still be mounted by path. */
  listFiles(prefix = "", { includeHashes = false, includeIgnored = false, limit = null, rest = false } = {}) {
    const qs = new URLSearchParams();
    if (prefix) qs.set("prefix", prefix);
    if (!includeHashes) qs.set("include_hashes", "0");
    if (!includeIgnored) qs.set("include_ignored", "0");
    if (limit != null && Number(limit) > 0) qs.set("limit", String(Number(limit)));
    if (rest) qs.set("rest", "1"); // also the names of what is no text or not looked into
    const q = qs.toString();
    return requestJson(`/api/studio/files${q ? `?${q}` : ""}`);
  },

  /** What lies in a folder that the list does not look into (node_modules, what Git ignores): one level. */
  namesIn(folder) {
    return requestJson(`/api/studio/files/folder?path=${encodeURIComponent(folder)}`);
  },

  mountFile(path, tier = "T1") {
    return requestJson("/api/studio/kv/mount", { method: "POST", body: { path, tier } });
  },

  /** For good: the person's own act, refused to agents. */
  forgetBrick(brickId) {
    return requestJson("/api/studio/kv/forget", { method: "POST", body: { brick_id: brickId } });
  },
  evictBrick(brickId) {
    return requestJson("/api/studio/kv/evict", { method: "POST", body: { brick_id: brickId } });
  },

  pinBrick(brickId, pinned = true) {
    return requestJson("/api/studio/kv/pin", { method: "POST", body: { brick_id: brickId, pinned } });
  },

  syncKv() {
    return requestJson("/api/studio/kv/sync", { method: "POST", body: {} });
  },

  runMatchedCompare({
    message,
    mountFiles = [],
    maxTokens = DEFAULT_MAX_TOKENS,
    executionMode = "sequential",
    counterbalance = false,
  }) {
    const effectiveMax = Math.max(MIN_THINKING_MAX_TOKENS, Number(maxTokens) || DEFAULT_MAX_TOKENS);
    return requestJson("/api/studio/compare/run", {
      method: "POST",
      body: {
        message,
        mount_files: mountFiles.length ? mountFiles : undefined,
        max_tokens: effectiveMax,
        execution_mode: executionMode,
        counterbalance: Boolean(counterbalance),
      },
    });
  },

  recordCompareVote(payload) {
    return requestJson("/api/studio/compare/vote", { method: "POST", body: payload });
  },

  getCompareElo() {
    return requestJson("/api/studio/compare/elo");
  },

  getChimeraStatus() {
    return requestJson("/api/studio/chimera/status");
  },

  bargeInChimera(reason = "studio_v2_barge_in") {
    return requestJson("/api/studio/chimera/barge_in", { method: "POST", body: { reason } });
  },

  saveVoiceTake(take) {
    return requestJson("/api/studio/chimera/voice_take", { method: "POST", body: take });
  },

  testChimeraMouth(text = "KVDeck voice output and echo cancellation are online.") {
    return requestJson("/api/studio/chimera/test_mouth", { method: "POST", body: { text } });
  },

  // Wave C — Skins, WebMCP, Companion KB & Seam Packs
  listSkins() {
    return requestJson("/api/studio/skins");
  },

  activateSkin(skinId) {
    return requestJson("/api/studio/skin", { method: "POST", body: { skin_id: skinId } });
  },

  kbSearch(query, topK = 6) {
    return requestJson(
      `/api/studio/kb/search?q=${encodeURIComponent(String(query || ""))}&top_k=${encodeURIComponent(String(topK || 6))}`,
    );
  },

  kbPinBrick() {
    return requestJson("/api/studio/kb/pin_brick", { method: "POST", body: {} });
  },

  kbWebMCPGuide() {
    return requestJson("/api/studio/kb/webmcp_guide");
  },

  getSkills() {
    return requestJson("/api/studio/skills");
  },

  getToolsRegistry() {
    return requestJson("/api/studio/tools/registry");
  },

  getMcpServers() {
    return requestJson("/api/studio/mcp/servers");
  },

  getGuardrails() {
    return requestJson("/api/studio/guardrails");
  },

  showHiddenFiles(paths) {
    return requestJson("/api/studio/guardrails/show_it", { method: "PUT", body: { paths } });
  },

  updateGuardrails(policy) {
    return requestJson("/api/studio/guardrails", { method: "PUT", body: policy });
  },

  // Mission Control Plugin Seam (`kvdeck.mission_control.v1`)
  getMissionControlSnapshot(providerId = null) {
    const q = providerId ? `?provider=${encodeURIComponent(String(providerId))}` : "";
    return requestJson(`/api/mission_control/snapshot${q}`);
  },

  resolveMissionControlInbox({ decisionId, choice, rationale = "", providerId = null } = {}) {
    const body = {
      decision_id_or_node_id: String(decisionId || ""),
      choice: String(choice || ""),
      rationale: String(rationale || ""),
    };
    if (providerId) body.provider_id = String(providerId);
    return requestJson("/api/mission_control/inbox/resolve", { method: "POST", body });
  },

  getMissionControlL0Brick(providerId = null) {
    const q = providerId ? `?provider=${encodeURIComponent(String(providerId))}` : "";
    return requestJson(`/api/mission_control/l0_brick${q}`);
  },

  agentPass(tab) {
    return requestJson("/api/studio/agent_pass", { method: "POST", body: { tab } });
  },
  /** What the person presses beside an agent: `choose` what it may do, `unload` or `keep` its files, `ask_me` instead of the agent. */
  aboutAgent(body) {
    return requestJson("/api/studio/agents", { method: "POST", body });
  },
  async asAgent(pass, who, body) {
    // Not `requestJson`: that one sends the person's token along.
    const resp = await fetch("/api/studio/mcp", {
      method: "POST", headers: { "Content-Type": "application/json", "X-KVDeck-Pass": pass, "X-KVDeck-Agent": who }, body: JSON.stringify(body), cache: "no-store",
    });
    const said = await resp.json().catch(() => ({}));
    if (!resp.ok) throw Object.assign(new Error(said.error || `HTTP ${resp.status}`), { status: resp.status });
    return said;
  },
  registerWebMCPTools(skinId, tools) {
    return requestJson("/api/studio/webmcp/tools", { method: "POST", body: { skin_id: skinId, tools } });
  },

  sendWebMCPResult(payload) {
    return requestJson("/api/studio/webmcp/result", { method: "POST", body: payload });
  },

  // Wave B — Undo, Approvals, Watchdog, Tutorials, Catalog & Lenses
  undoLast(eventId = null) {
    return requestJson("/api/studio/undo", { method: "POST", body: eventId ? { event_id: eventId } : {} });
  },

  /** Files that had to leave a full card. */
  mountFiles(files) {
    return requestJson("/api/studio/kv/mount_files", { method: "POST", body: { files } });
  },

  bringBack(files) {
    return requestJson("/api/studio/kv/bring_back", { method: "POST", body: { files } });
  },

  askAgain(runId, reading = false) {
    return requestJson("/api/studio/agent/ask_again", { method: "POST", body: { run_id: runId, reading } });
  },

  resolveApproval({ approvalId, callId = null, argsSha256 = null, approved = false, forRun = false, keep = "" } = {}) {
    return requestJson("/api/studio/approval", {
      method: "POST",
      body: {
        approval_id: String(approvalId || ""),
        call_id: callId,
        args_sha256: argsSha256,
        approved: Boolean(approved),
        ...(forRun ? { for_run: true } : {}),
        ...(keep ? { keep } : {}),
      },
    });
  },

  getWatchdogStatus() {
    return requestJson("/api/studio/watchdog/status");
  },

  stageTutorialScene(scene) {
    return requestJson("/api/studio/tutorials/stage", { method: "POST", body: { scene } });
  },

  askTutorialHelper(question, { tutorialContext = null, useLlm = false } = {}) {
    return requestJson("/api/studio/tutorials/helper", {
      method: "POST",
      body: { question, tutorial_context: tutorialContext, use_llm: Boolean(useLlm) },
    });
  },

  queryCatalog(kql) {
    return requestJson("/api/studio/catalog/query", { method: "POST", body: { kql } });
  },

  listLenses() {
    return requestJson("/api/studio/lenses");
  },

  activateLens(lensId) {
    return requestJson("/api/studio/lenses", { method: "POST", body: { action: "activate", lens_id: lensId } });
  },

  // Wave D — SIGKV, Challenge, Swipes/Snapshots, Scout, Wizard, Sensors & VRAM Map
  getSigkvActive() {
    return requestJson("/api/studio/sigkv/active");
  },

  sigkvHotswap(payload) {
    return requestJson("/api/studio/sigkv/hotswap", { method: "POST", body: payload });
  },

  runReflectionChallenge(payload) {
    return requestJson("/api/studio/reflection/challenge", { method: "POST", body: payload });
  },

  getHealthLint() {
    return requestJson("/api/studio/kv/health_lint");
  },

  getReflectionDrift() {
    return requestJson("/api/studio/reflection/drift");
  },

  checkLifecycleReset({ currentTokens = null, windowTokens = null, fillThreshold = null } = {}) {
    const params = new URLSearchParams();
    if (currentTokens !== null && currentTokens !== undefined) params.set("current_tokens", String(currentTokens));
    if (windowTokens !== null && windowTokens !== undefined) params.set("window_tokens", String(windowTokens));
    if (fillThreshold !== null && fillThreshold !== undefined) params.set("fill_threshold", String(fillThreshold));
    const q = params.toString();
    return requestJson(`/api/studio/lifecycle/check_reset${q ? `?${q}` : ""}`);
  },

  forkThread(payload = {}) {
    return requestJson("/api/studio/threads/fork", { method: "POST", body: payload });
  },

  rewindThread(payload = {}) {
    return requestJson("/api/studio/threads/rewind", { method: "POST", body: payload });
  },

  pageOutThread(payload = {}) {
    return requestJson("/api/studio/threads/page_out", { method: "POST", body: payload });
  },

  commitSnapshot(payload) {
    return requestJson("/api/studio/snapshots/commit", { method: "POST", body: payload });
  },

  rollbackSnapshot(payload) {
    return requestJson("/api/studio/snapshots/rollback", { method: "POST", body: payload });
  },

  lockSnapshot(payload) {
    return requestJson("/api/studio/snapshots/lock", { method: "POST", body: payload });
  },

  runScout(payload = {}) {
    return requestJson("/api/studio/scout/run", { method: "POST", body: payload });
  },

  compileKvCoreWizard(payload) {
    return requestJson("/api/studio/wizard/compile_kvcore", { method: "POST", body: payload });
  },

  getVramMap() {
    return requestJson("/api/studio/kv/vram_map");
  },

  getTimeline() {
    return requestJson("/api/studio/timeline");
  },

  // Wave E.1 — Coding Workspace Read-Only Git, Overview, Customizations & Thread Actions
  getGitSummary() {
    return requestJson("/api/studio/git/summary");
  },

  getGitDiff(path) {
    return requestJson(`/api/studio/git/diff?path=${encodeURIComponent(String(path || ""))}`);
  },

  getOverview() {
    return requestJson("/api/studio/overview");
  },

  getProjectCustomizations() {
    return requestJson("/api/studio/projects/customizations");
  },

  readFile(path) {
    return requestJson(`/api/studio/file?path=${encodeURIComponent(String(path || ""))}`);
  },

  writeFile(path, content, { autoMountHot = true } = {}) {
    return requestJson("/api/studio/file", {
      method: "PUT",
      body: { path: String(path || ""), content: String(content || ""), auto_mount_hot: Boolean(autoMountHot) },
    });
  },

  renameThread(threadId, title) {
    return requestJson("/api/studio/threads/rename", {
      method: "POST",
      body: { thread_id: threadId, title },
    });
  },

  pinThread(threadId, pinned = true) {
    return requestJson("/api/studio/threads/pin", {
      method: "POST",
      body: { thread_id: threadId, pinned: Boolean(pinned) },
    });
  },

  deleteThread(threadId) {
    return requestJson("/api/studio/threads/delete", {
      method: "POST",
      body: { thread_id: threadId },
    });
  },

  createThread(projectId = null) {
    return requestJson("/api/studio/threads", { method: "POST", body: { project_id: projectId, select: true } });
  },

  selectThread(threadId) {
    return requestJson("/api/studio/threads/select", {
      method: "POST",
      body: { thread_id: threadId },
    });
  },

  // Wave E.2 — Opt-In Cloud Providers, OpenRouter OAuth PKCE & Live Model Browser
  getCloudProviders() {
    return requestJson("/api/studio/cloud/providers");
  },

  /** The same, after each connected service was asked for its models if the kept list is old. */
  getCloudModels() {
    return requestJson("/api/studio/cloud/models");
  },

  updateCloudProviders(payload) {
    return requestJson("/api/studio/cloud/providers", {
      method: "POST",
      body: payload,
    });
  },

  disconnectCloudProvider(providerId) {
    return requestJson(`/api/studio/cloud/providers/${encodeURIComponent(String(providerId || ""))}`, {
      method: "DELETE",
    });
  },

  startOpenRouterPkce() {
    return requestJson("/api/studio/auth/openrouter/start", {
      method: "POST",
      body: {},
    });
  },

  getOpenRouterModels({ freeOnly = false, sort = "newest", query = "", refresh = false } = {}) {
    const params = new URLSearchParams();
    params.set("free_only", freeOnly ? "1" : "0");
    params.set("sort", String(sort || "newest"));
    if (query) params.set("q", String(query));
    if (refresh) params.set("refresh", "1");
    return requestJson(`/api/studio/cloud/openrouter/models?${params.toString()}`);
  },

  async streamChat(
    {
      message,
      threadId = null,
      sessionId = null,
      contextMode = "kv_os",
      maxTokens = null, // unset: the server uses the limit it was started with
      enableTools = false,
      allowNativeBricks = false,
      model = null,
      modelOverride = null,
      soulPreset = null,
      systemPromptOverride = null,
      backendUrlOverride = null,
      laneId = null,
      ephemeral = false,
      incognito = false,
      codingAgent = false,
      cloudProvider = null,
      answerWith = "",
    },
    handlers = {},
  ) {
    const isIncognito = Boolean(ephemeral || incognito);
    const body = {
      message,
      thread_id: threadId,
      context_mode: contextMode,
      enable_tools: Boolean(enableTools),
      allow_native_bricks: Boolean(allowNativeBricks),
    };
    if (isIncognito) {
      body.ephemeral = true;
      body.incognito = true;
    }
    if (maxTokens) body.max_tokens = Math.max(MIN_THINKING_MAX_TOKENS, Number(maxTokens));
    if (codingAgent) body.interactive_approvals = true; // it asks before a command that the rules do not allow by themselves
    if (cloudProvider) body.cloud_provider = cloudProvider;
    if (answerWith) body.answer_with = answerWith;
    if (sessionId) body.session_id = sessionId;
    if (model) body.model = model;
    if (modelOverride) body.model_override = modelOverride;
    if (soulPreset) body.soul_preset = soulPreset;
    if (systemPromptOverride) body.system_prompt_override = systemPromptOverride;
    if (backendUrlOverride) body.backend_url_override = backendUrlOverride;
    if (laneId) body.lane_id = laneId;

    const resp = await authFetch(codingAgent ? "/api/studio/agent/run" : "/api/studio/chat", {
      method: "POST",
      headers: buildHeaders(true),
      body: JSON.stringify(body),
      cache: "no-store",
      signal: handlers.signal,
    });
    handlers.onNamed?.(resp.headers?.get("X-KVDeck-Answer"));

    if (!resp.ok || !resp.body) {
      const txt = await resp.text().catch(() => "");
      throw new Error(txt || `Chat request failed with HTTP ${resp.status}`);
    }

    await this.readAnswer(resp, handlers, codingAgent);
  },

  /** A running answer from its beginning: the page was loaded again, or another one has asked. False: it has ended. */
  async followAnswer(id, handlers = {}, codingAgent = false) {
    const resp = await authFetch(`/api/studio/answers/follow?id=${encodeURIComponent(id)}`, { headers: buildHeaders(false), cache: "no-store", signal: handlers.signal });
    if (resp.status === 404) return false;
    if (!resp.ok || !resp.body) throw new Error(`HTTP ${resp.status} while reading the running answer`);
    await this.readAnswer(resp, handlers, codingAgent);
    return true;
  },

  /** Its events, until the last one. An error if the line is cut before that. */
  async readAnswer(resp, handlers, codingAgent) {
    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let last = false;

    const dispatchBlock = (block) => {
      const lines = block.split(/\r?\n/);
      let eventName = "message";
      const dataLines = [];
      for (const ln of lines) {
        if (!ln || ln.startsWith(":")) continue;
        if (ln.startsWith("event:")) {
          eventName = ln.slice(6).trim();
        } else if (ln.startsWith("data:")) {
          dataLines.push(ln.slice(5).trimStart());
        }
      }
      if (!dataLines.length) return;
      let payload = {};
      try {
        payload = JSON.parse(dataLines.join("\n"));
      } catch {
        payload = { raw: dataLines.join("\n") };
      }
      if (eventName === "done") last = true;
      handlers.onHeard?.(eventName);
      for (const [name, said] of codingAgent ? agentEvent(eventName, payload) : [[eventName, payload]]) handlers.onEvent?.(name, said);
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let sepIdx;
      while ((sepIdx = buffer.indexOf("\n\n")) !== -1) {
        const block = buffer.slice(0, sepIdx);
        buffer = buffer.slice(sepIdx + 2);
        dispatchBlock(block);
      }
    }
    if (buffer.trim()) {
      dispatchBlock(buffer);
    }
    if (!last) throw new TypeError("network error: the line was cut before the end of the answer");
  },

  subscribeEvents({ afterCursor = 0, sessionId = null, onEvent = () => {}, onStatus = () => {} } = {}) {
    let es = null;
    let sent = "";
    let broken = false;
    let closed = false;
    let lastCursor = afterCursor;

    const handleRaw = (evName, rawEv) => {
      let data = {};
      try {
        data = JSON.parse(rawEv.data || "{}");
      } catch {
        data = {};
      }
      if (typeof data.cursor === "number") lastCursor = data.cursor;
      // The stream is not refused for an old token, it is opened with less access.
      if (evName === "connected" && sent && data.principal && data.principal !== "human") {
        session.renew(sent).then(() => {
          if (session.isDead()) es.close();
        });
      }
      onEvent(evName, data, rawEv.lastEventId || null);
    };

    const knownEvents = [
      "connected",
      "state_sync",
      "notice",
      "soul_swapped",
      "kv_mount",
      "kv_evict",
      "file_saved",
      "memory_diff",
      "webmcp_dispatch",
      "webmcp_tools_updated",
      "audit_alert",
      "approval_required",
      "approval_resolved",
      "undo_event",
      "ttl_evicted",
      "perf_sample",
      "sigkv_hotswap",
      "swarm_lane_tick",
      "kv_offload",
      "card_full",
      "pilots",
      "timeline_span_start",
      "timeline_span_end",
      "loop_telemetry",
      "desk_changed",
      "done",
      "state.resync_required",
    ];
    const open = (cursor) => {
      const params = new URLSearchParams();
      sent = getHumanToken();
      if (sent) params.set("token", sent);
      if (cursor > 0) params.set("after_cursor", String(cursor));
      if (sessionId) params.set("session_id", String(sessionId));
      es = new EventSource(`/api/studio/events${params.toString() ? `?${params.toString()}` : ""}`);
      es.onopen = () => {
        broken = false;
        onStatus("open");
      };
      es.onerror = () => {
        broken = true;
        onStatus("error");
      };
      for (const evName of knownEvents) {
        es.addEventListener(evName, (ev) => handleRaw(evName, ev));
      }
      es.onmessage = (ev) => handleRaw("message", ev);
    };

    // A new token means a new server: its cursors start over, and the page must read its state again.
    const stopListening = session.onRenewed(() => {
      es.close();
      lastCursor = 0;
      open(0);
      onEvent("state_sync", {}, null);
    });

    // Some browsers stop retrying a stream; coming back to the tab checks it.
    const wake = async () => {
      if (!broken || globalThis.document?.visibilityState !== "visible") return;
      if (await session.renew(sent)) return;
      if (!closed && !session.isDead() && es.readyState === 2) open(lastCursor);
    };
    globalThis.document?.addEventListener?.("visibilitychange", wake);

    open(afterCursor);
    return {
      close() {
        closed = true;
        stopListening();
        globalThis.document?.removeEventListener?.("visibilitychange", wake);
        es.close();
      },
      get readyState() {
        return es.readyState;
      },
    };
  },
};

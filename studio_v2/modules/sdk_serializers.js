/**
 * KVDeck Studio v2 — Canonical V1->V2 Snake-Case Request Serializers
 *
 * Pure payload builders matching `studio/studio-sdk.js` and `kvlink/studio/server.py`
 * so shared skins (Chronicler, Code IDE, Arena, Coding A/B, Swarm) never silently
 * drop horizon restrictions, project IDs, or lane parameters.
 */

import { authFetch, buildHeaders } from "./api_client.js";

/** `handlers` may have `signal`, and `onNamed` for the name of the answer (Stop). `send`: for a page with a session of its own. */
export async function streamPostSse(url, body, handlers, send = authFetch) {
  const resp = await send(url, {
    method: "POST",
    headers: buildHeaders(true),
    body: JSON.stringify(body || {}),
    cache: "no-store",
    signal: handlers?.signal,
  });
  handlers?.onNamed?.(resp.headers?.get("X-KVDeck-Answer"));
  if (!resp.ok || !resp.body) {
    const txt = await resp.text().catch(() => "");
    throw new Error(txt || `SSE HTTP ${resp.status} on ${url}`);
  }
  const dispatch = (evName, parsed) => {
    if (typeof handlers === "function") {
      handlers(evName, parsed);
    } else if (handlers && typeof handlers === "object") {
      if (typeof handlers.onEvent === "function") handlers.onEvent(evName, parsed);
      if (typeof handlers[evName] === "function") handlers[evName](parsed);
    }
  };
  const reader = resp.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buf = "";
  const emitBlock = (block) => {
    let evName = "message";
    const data = [];
    for (const ln of block.split(/\r?\n/)) {
      if (ln.startsWith("event:")) evName = ln.slice(6).trim();
      else if (ln.startsWith("data:")) data.push(ln.slice(5).trimStart());
    }
    if (!data.length) return;
    let parsed = {};
    try {
      parsed = JSON.parse(data.join("\n"));
    } catch {
      parsed = { raw: data.join("\n") };
    }
    dispatch(evName, parsed);
  };
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let idx;
    while ((idx = buf.indexOf("\n\n")) !== -1) {
      emitBlock(buf.slice(0, idx));
      buf = buf.slice(idx + 2);
    }
  }
  if (buf.trim()) emitBlock(buf);
}

export function serializeCreateThread(opts = {}) {
  const projectId = opts.project_id !== undefined ? opts.project_id : (opts.projectId ?? null);
  const horizonRank = opts.horizon_rank !== undefined ? opts.horizon_rank : (opts.horizonRank ?? null);
  const stripSummaries = opts.strip_summaries !== undefined ? opts.strip_summaries : (opts.stripSummaries ?? null);
  return {
    title: opts.title ?? null,
    project_id: projectId,
    pinned: Boolean(opts.pinned),
    horizon_rank: horizonRank,
    strip_summaries: stripSummaries,
    select: opts.select !== undefined ? Boolean(opts.select) : true,
  };
}

export function serializeMemSearch(opts = {}) {
  const body = {
    query: opts.query ?? "",
    scope: opts.scope ?? "all",
    hops: opts.hops ?? 1,
    top_k: opts.top_k !== undefined ? opts.top_k : (opts.topK ?? 10),
    seed_entities: opts.seed_entities !== undefined ? opts.seed_entities : (opts.seedEntities ?? null),
  };
  if (opts.actor !== null && opts.actor !== undefined) body.actor = opts.actor;
  const horizonRank = opts.horizon_rank !== undefined ? opts.horizon_rank : opts.horizonRank;
  if (horizonRank !== null && horizonRank !== undefined) body.horizon_rank = horizonRank;
  return body;
}

export function serializeLensActivate(lensId) {
  return { action: "activate", lens_id: lensId };
}

export function serializeLensSave(lens) {
  return { action: "save", lens };
}

export function serializeGraphReorder(parentId, orderedChildIds, rel = "contains") {
  return {
    parent_id: parentId,
    ordered_child_ids: Array.isArray(orderedChildIds) ? orderedChildIds : [],
    rel: rel || "contains",
  };
}

export function serializeSwarmPromote(opts = {}) {
  return {
    run_id: opts.run_id !== undefined ? opts.run_id : (opts.runId ?? ""),
    lane_id: opts.lane_id !== undefined ? opts.lane_id : (opts.laneId ?? ""),
    fork_thread: Boolean(opts.fork_thread !== undefined ? opts.fork_thread : opts.forkThread),
  };
}

export function serializeAbSteer(laneOrObj, message) {
  if (laneOrObj && typeof laneOrObj === "object") {
    return {
      lane: String(laneOrObj.lane ?? ""),
      message: String(laneOrObj.message ?? ""),
    };
  }
  return {
    lane: String(laneOrObj ?? ""),
    message: String(message ?? ""),
  };
}

export function serializeAbCloneDirB(labelOrObj = "pi_sandbox") {
  if (labelOrObj && typeof labelOrObj === "object") {
    return { label: String(labelOrObj.label || "pi_sandbox") };
  }
  return { label: String(labelOrObj || "pi_sandbox") };
}

export function serializeAbSaveNote(opts = {}) {
  const rawTurnIdx = opts.turn_idx !== undefined ? opts.turn_idx : opts.turnIdx;
  return {
    turn_idx: Number(rawTurnIdx ?? 0),
    winner: opts.winner ?? "",
    tags: Array.isArray(opts.tags) ? opts.tags : [],
    why_better: opts.why_better !== undefined ? opts.why_better : (opts.whyBetter ?? ""),
    harness_idea: opts.harness_idea !== undefined ? opts.harness_idea : (opts.harnessIdea ?? ""),
  };
}

function normalizeMaxTokens(raw, fallback = 262144) {
  if (raw === undefined || raw === null || raw === "") return fallback;
  const parsed = Number(raw);
  return Number.isFinite(parsed) ? Math.max(65536, Math.trunc(parsed)) : fallback;
}

export function serializeAbRun(opts = {}) {
  const maxTokens = opts.max_tokens !== undefined ? opts.max_tokens : opts.maxTokens;
  return {
    prompt: opts.prompt ?? "",
    target: opts.target ?? "both",
    execution_mode: opts.execution_mode !== undefined ? opts.execution_mode : (opts.executionMode ?? null),
    max_rounds: opts.max_rounds !== undefined ? opts.max_rounds : (opts.maxRounds ?? null),
    timeout_s: opts.timeout_s !== undefined ? opts.timeout_s : (opts.timeoutS ?? null),
    max_tokens: normalizeMaxTokens(maxTokens),
  };
}

export function serializeArenaIndexSnapshot(opts = {}) {
  return {
    max_files: opts.max_files !== undefined ? opts.max_files : (opts.maxFiles ?? 36),
    paths: opts.paths ?? null,
  };
}

export function serializeArenaReset(opts = {}) {
  return {
    scenario: opts.scenario ?? null,
    autonomous_kv_os:
      opts.autonomous_kv_os !== undefined ? opts.autonomous_kv_os : (opts.autonomousKvOs ?? null),
  };
}

export function serializeArenaStreamTurn(opts = {}) {
  const maxTokens = opts.max_tokens !== undefined ? opts.max_tokens : opts.maxTokens;
  return {
    message: opts.message ?? "",
    mount_files: opts.mount_files !== undefined ? opts.mount_files : (opts.mountFiles ?? null),
    offload_ids: opts.offload_ids !== undefined ? opts.offload_ids : (opts.offloadIds ?? null),
    reload_ids: opts.reload_ids !== undefined ? opts.reload_ids : (opts.reloadIds ?? null),
    evict_ids: opts.evict_ids !== undefined ? opts.evict_ids : (opts.evictIds ?? null),
    autonomous_kv_os:
      opts.autonomous_kv_os !== undefined ? opts.autonomous_kv_os : (opts.autonomousKvOs ?? null),
    max_tokens: normalizeMaxTokens(maxTokens),
  };
}

export function serializeArenaStreamRace(opts = {}) {
  const maxTokens = opts.max_tokens !== undefined ? opts.max_tokens : opts.maxTokens;
  return {
    turns: opts.turns ?? null,
    scenario: opts.scenario ?? null,
    autonomous_kv_os:
      opts.autonomous_kv_os !== undefined ? opts.autonomous_kv_os : (opts.autonomousKvOs ?? null),
    max_tokens: normalizeMaxTokens(maxTokens),
    reset_before: Boolean(opts.reset_before !== undefined ? opts.reset_before : (opts.resetBefore ?? true)),
  };
}

export function serializePinnedLibraryPin(opts = {}) {
  return {
    name: opts.name,
    paths: opts.paths,
    note: opts.note ?? "",
    kv_type: opts.kv_type !== undefined ? opts.kv_type : (opts.kvType ?? "q8_0"),
    primer_id: opts.primer_id !== undefined ? opts.primer_id : (opts.primerId ?? "auto"),
    kvb3_path: opts.kvb3_path !== undefined ? opts.kvb3_path : (opts.kvb3Path ?? null),
    confirm_one_time_write: Boolean(
      opts.confirm_one_time_write !== undefined
        ? opts.confirm_one_time_write
        : (opts.confirmOneTimeWrite ?? true),
    ),
  };
}

export function serializeMountSubdoc(opts = {}) {
  return {
    path: opts.path,
    slice_key: opts.slice_key !== undefined ? opts.slice_key : (opts.sliceKey ?? null),
    start_char: opts.start_char !== undefined ? opts.start_char : (opts.startChar ?? null),
    end_char: opts.end_char !== undefined ? opts.end_char : (opts.endChar ?? null),
    tier: opts.tier ?? "T1",
  };
}

export function serializeApplyIds(opts = {}) {
  return {
    action: opts.action,
    ids: opts.ids,
    tier: opts.tier ?? "T1",
    slice_key: opts.slice_key !== undefined ? opts.slice_key : (opts.sliceKey ?? null),
    target: opts.target ?? null,
    immutable: opts.immutable !== undefined ? Boolean(opts.immutable) : true,
  };
}

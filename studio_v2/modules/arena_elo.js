/**
 * KVDeck Studio v2 — Pure Arena ELO Engine (K=32), Blind-Mode Masking & Receipt Builder
 */
import { DEFAULT_MAX_TOKENS, MIN_THINKING_MAX_TOKENS } from "./api_client.js";

export const ARENA_ELO_K = 32;
export const ARENA_ELO_START = 1500;

export function computeEloUpdate(ratingA, ratingB, outcome, k = ARENA_ELO_K) {
  const ra = Number.isFinite(Number(ratingA)) ? Number(ratingA) : ARENA_ELO_START;
  const rb = Number.isFinite(Number(ratingB)) ? Number(ratingB) : ARENA_ELO_START;
  const norm = String(outcome || "").toLowerCase();
  if (norm === "both_bad") {
    const pen = k * 0.25;
    return {
      newA: Math.round((ra - pen) * 100) / 100,
      newB: Math.round((rb - pen) * 100) / 100,
      deltaA: -Math.round(pen * 100) / 100,
      deltaB: -Math.round(pen * 100) / 100,
    };
  }
  const expA = 1 / (1 + 10 ** ((rb - ra) / 400));
  const expB = 1 - expA;
  let scoreA = 0.5;
  let scoreB = 0.5;
  if (norm === "a") {
    scoreA = 1;
    scoreB = 0;
  } else if (norm === "b") {
    scoreA = 0;
    scoreB = 1;
  }
  const newA = Math.round((ra + k * (scoreA - expA)) * 100) / 100;
  const newB = Math.round((rb + k * (scoreB - expB)) * 100) / 100;
  return {
    newA,
    newB,
    deltaA: Math.round((newA - ra) * 100) / 100,
    deltaB: Math.round((newB - rb) * 100) / 100,
  };
}

export function pickRandomSlotFlip(randomBytesFn = null) {
  if (typeof randomBytesFn === "function") {
    return Boolean(randomBytesFn() & 1);
  }
  if (typeof crypto !== "undefined" && typeof crypto.getRandomValues === "function") {
    const arr = new Uint8Array(1);
    crypto.getRandomValues(arr);
    return Boolean(arr[0] & 1);
  }
  return Math.random() >= 0.5;
}

export function maskArenaMetricsForBlind(receipt, { blindMode = false, revealed = false } = {}) {
  const hidden = Boolean(blindMode && !revealed);
  if (hidden) {
    return {
      masked: true,
      ttft: "Hidden",
      tps: "Hidden",
      cached: "Hidden",
      retcon: "Hidden",
    };
  }
  const r = receipt || {};
  const ttftMs = r.ttft_ms;
  const tps = r.tok_per_s ?? r.decode_tps;
  const cached = r.cached_tokens;
  const retcon = r.retcon_excised_count ?? r.tombstones_applied ?? 0;
  return {
    masked: false,
    ttft: ttftMs !== null && ttftMs !== undefined ? `${Number(ttftMs).toFixed(0)} ms` : "—",
    tps: tps !== null && tps !== undefined && Number(tps) > 0 ? `${Number(tps).toFixed(1)} tok/s` : "—",
    cached: cached !== null && cached !== undefined ? Number(cached).toLocaleString("en-US") : "n/a",
    retcon: String(retcon),
  };
}

export function summarizeGenerationTelemetry(turns = []) {
  const genCounts = [];
  let cutoffs = 0;
  for (const t of turns) {
    if (t.role !== "assistant") continue;
    const rcpt = t.receipt || {};
    const comp = Number(rcpt.completion_tokens ?? 0);
    const think = Number(rcpt.think_tokens ?? 0);
    const total = comp + think;
    if (total > 0) genCounts.push(total);
    if (rcpt.cutoff === true || rcpt.closed_think === false) {
      cutoffs += 1;
    }
  }
  const meanGen = genCounts.length
    ? Math.round((genCounts.reduce((a, b) => a + b, 0) / genCounts.length) * 100) / 100
    : 0;
  const maxGen = genCounts.length ? Math.max(...genCounts) : 0;
  return { MeanGen: meanGen, MaxGen: maxGen, Cutoffs: cutoffs };
}

export function buildArenaReceiptV2({
  roundId,
  dispatchMode = "parallel_c2",
  blindMode = false,
  revealed = true,
  slotFlip = false,
  vote = null,
  laneA,
  laneB,
  strictResult = null,
  maxTokens = DEFAULT_MAX_TOKENS,
}) {
  const effMax = Math.max(MIN_THINKING_MAX_TOKENS, Number(maxTokens) || DEFAULT_MAX_TOKENS);
  const telA = summarizeGenerationTelemetry(laneA?.turns || []);
  const telB = summarizeGenerationTelemetry(laneB?.turns || []);
  const allTurns = [...(laneA?.turns || []), ...(laneB?.turns || [])];
  const aggTel = summarizeGenerationTelemetry(allTurns);

  return {
    schema: "kvdeck.arena.receipt.v2",
    exported_at_utc: new Date().toISOString(),
    round_id: roundId,
    execution_mode: dispatchMode === "sequential" ? "sequential_no_contention" : "parallel_c2_streaming",
    max_tokens_allowance: effMax,
    hard_floor_max_tokens: MIN_THINKING_MAX_TOKENS,
    blind_mode: Boolean(blindMode),
    revealed: Boolean(revealed),
    slot_flip: Boolean(slotFlip),
    vote: vote || null,
    telemetry_summary: aggTel,
    strict_compare_receipt: strictResult || null,
    lanes: {
      A: {
        config: laneA?.config || {},
        telemetry: telA,
        turns: laneA?.turns || [],
      },
      B: {
        config: laneB?.config || {},
        telemetry: telB,
        turns: laneB?.turns || [],
      },
    },
  };
}

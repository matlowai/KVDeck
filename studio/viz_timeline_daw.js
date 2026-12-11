/**
 * KVLink Studio — Multi-Agent DAW / Perfetto Track Groups + Agent Phase-Transition Waterfall,
 * Interval-Packed Transient Scout Pool, Single-Layer Cross-Lane SIGKV Curtains & Regime Pills,
 * 32px Perfetto Counter Strip, Live SSE Streaming, KVFR-v1 Trace Loader, Brick Spotlight,
 * Synchronized Time-Travel State Inspector & Harness Replay Lab.
 *
 * Pure ES module, zero external deps, 100% theme-aware CSS custom properties.
 */

function esc(s) {
  return String(s ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function fmtMs(ms) {
  const n = Number(ms || 0);
  if (!Number.isFinite(n) || n <= 0) return "0 ms";
  if (n >= 1000) return `${(n / 1000).toFixed(2)} s`;
  return `${n.toFixed(0)} ms`;
}

function fmtTok(n) {
  const v = Number(n || 0);
  if (v >= 1000) return `${(v / 1000).toFixed(1)}k`;
  return `${Math.round(v)}`;
}

const PHASE_SUBTRACKS = [
  { id: "kv_bus", label: "KV Bus", icon: "⚡" },
  { id: "think", label: "Think", icon: "🧠" },
  { id: "tools", label: "Tools", icon: "🔧" },
  { id: "output", label: "Output", icon: "✦" },
];

const PHASE_ICONS = {
  user: "◆",
  kv_bus: "⚡",
  think: "🧠",
  tools: "🔧",
  scouts: "🔭",
  subagents: "🤖",
  output: "✦",
};

function shortBasename(p) {
  const s = String(p || "").trim();
  if (!s) return "";
  const parts = s.split(/[\\/]/);
  return parts[parts.length - 1] || s;
}

/**
 * Compact bar label hygiene:
 * - Transient Pool clips: glyph-only (`★` / `⚠` / `✕` / `○`) — zero clipped "S…" text!
 * - <think> clips: drop repeated `<think>` prefix -> e.g. `R2 · 1.4k`
 */
function formatClipLabel(sp, opts = {}) {
  if (opts.compactPool) {
    if (sp.signal_level === "hit") return "★";
    if (sp.signal_level === "warn") return "⚠";
    if (sp.signal_level === "error") return "✕";
    return "○";
  }
  if (sp.track === "think") {
    const raw = String(sp.label || "").replace(/^<think>\s*/i, "").trim();
    const rd = sp.attributes?.round;
    const tokStr = sp.tokens ? fmtTok(sp.tokens) : "";
    let base = "";
    if (/^verify\b/i.test(raw)) {
      base = tokStr ? `verify · ${tokStr}` : "verify";
    } else if (/^synth\b/i.test(raw)) {
      base = tokStr ? `synth · ${tokStr}` : "synth";
    } else if (rd != null) {
      base = tokStr ? `R${rd} · ${tokStr}` : `R${rd}`;
    } else if (raw) {
      base = raw.replace(/\s*·\s*p_loop\s+[\d.]+/i, "").replace(/\b(\d+)t\b/, (_, n) => fmtTok(Number(n)));
    } else {
      base = tokStr ? `think · ${tokStr}` : "think";
    }
    if (sp.attributes?.pivoted_v2) base += " · v2";
    if (sp.status === "warn") base += " ⚠";
    else if (sp.status === "error") base += " ✕";
    return base;
  }
  return String(sp.label || "");
}

/**
 * Outcome-first Waterfall child row labels so HIT / NONE / WARN / ERR never clip on narrow columns.
 */
function formatWaterfallChildHtml(sp) {
  if (sp.lane_kind === "transient") {
    const sig = String(sp.signal_level || "none");
    const tagCls =
      sig === "hit" ? "is-hit" : sig === "warn" ? "is-warn" : sig === "error" ? "is-err" : "is-none";
    const tagTxt =
      sig === "hit" ? "★ HIT" : sig === "warn" ? "⚠ WARN" : sig === "error" ? "✕ ERR" : "NONE";
    const f0 = (sp.touched_files || [])[0];
    const nameTxt = f0
      ? shortBasename(f0)
      : String(sp.label || "")
          .replace(/^★\s*Hit\s*/i, "")
          .replace(/^Scout\s*/i, "")
          .replace(/^🤖\s*/i, "")
          .replace(/\s*\(NONE\)\s*$/i, "")
          .trim() || sp.agent_id;
    return `<span class="wf-sig-tag ${tagCls}">${tagTxt}</span><span class="daw-clip-lbl">${esc(nameTxt)}</span>`;
  }
  if (sp.track === "think") {
    return `<span class="daw-clip-lbl">${esc(formatClipLabel(sp))}</span>`;
  }
  return `<span class="daw-clip-lbl">${esc(sp.label || "")}</span>`;
}

/**
 * Honest Stale-Think Shading math:
 * `causal_edges.at_ms` currently equals `scout.end_ms`, so compute each stale window truthfully
 * from `scout.end_ms` (when the fact became knowable) to the earliest delivery event affecting
 * that target agent (SIGKV curtain / W0 commit / amend), OR to `think.end_ms` labeled
 * `"unacted blind-spot window"` if un-delivered before the active `<think>` bar ended.
 * Proportional token counts are explicitly marked `[derived]` (never `[measured]`).
 */
function computeStaleThinkWindows(spans, curtains) {
  const result = new Map();
  const scoutHits = (spans || []).filter(
    (s) =>
      s.lane_kind === "transient" &&
      s.target_agent_id &&
      (s.signal_level === "hit" || s.signal_level === "warn" || s.signal_level === "error")
  );
  if (!scoutHits.length) return result;

  const thinkSpans = (spans || []).filter((s) => s.lane_kind === "agent" && s.track === "think");
  for (const th of thinkSpans) {
    const barDur = Math.max(1, Number(th.end_ms || 0) - Number(th.start_ms || 0));
    const relevantScouts = scoutHits.filter(
      (sc) => sc.target_agent_id === th.agent_id && Number(sc.end_ms) < Number(th.end_ms)
    );
    if (!relevantScouts.length) continue;

    const rawIntervals = [];
    for (const sc of relevantScouts) {
      const knowableMs = Number(sc.end_ms || 0);
      const scFiles = new Set((sc.touched_files || []).map((f) => String(f)));
      const thFiles = new Set((th.touched_files || []).map((f) => String(f)));

      // Find earliest delivery event strictly after scout.end_ms affecting th.agent_id
      let bestDelivery = null;
      for (const c of curtains || []) {
        const cMs = Number(c.start_ms || 0);
        if (cMs <= knowableMs) continue;
        const regMap = c.attributes?.agent_regimes;
        const explicitAgent = Boolean(regMap && typeof regMap === "object" && regMap[th.agent_id]);
        const cFiles = c.touched_files || [];
        const fileOverlap = cFiles.some((f) => scFiles.has(String(f)) || thFiles.has(String(f)));
        if (explicitAgent || fileOverlap || c.kind === "amend") {
          if (!bestDelivery || cMs < bestDelivery.ms) {
            bestDelivery = {
              ms: cMs,
              kind: c.kind === "hotswap" ? "SIGKV broadcast" : String(c.kind || "curtain"),
            };
          }
        }
      }
      for (const s of spans || []) {
        if (s.agent_id !== th.agent_id) continue;
        const sMs = Number(s.start_ms || 0);
        if (sMs <= knowableMs) continue;
        if (s.kind === "w0_commit" || s.kind === "hotswap" || s.kind === "amend") {
          if (!bestDelivery || sMs < bestDelivery.ms) {
            bestDelivery = {
              ms: sMs,
              kind: s.kind === "w0_commit" ? "W0 commit" : String(s.kind),
            };
          }
        }
      }

      // Only intervals overlapping this <think> bar belong on this bar
      let deliveryMs = Number(th.end_ms);
      let unacted = true;
      let deliveryKind = "unacted blind-spot window";
      if (bestDelivery) {
        if (bestDelivery.ms <= Number(th.start_ms)) {
          // Already delivered before this <think> bar even started!
          continue;
        }
        if (bestDelivery.ms < Number(th.end_ms)) {
          deliveryMs = bestDelivery.ms;
          unacted = false;
          deliveryKind = `delivered via ${bestDelivery.kind} @ ${fmtMs(bestDelivery.ms)}`;
        } else {
          deliveryMs = Number(th.end_ms);
          unacted = true;
          deliveryKind = `unacted blind-spot window (until ${bestDelivery.kind} @ ${fmtMs(bestDelivery.ms)})`;
        }
      }

      const ovStart = Math.max(Number(th.start_ms), knowableMs);
      const ovEnd = Math.min(Number(th.end_ms), deliveryMs);
      if (ovEnd - ovStart >= 40) {
        rawIntervals.push({
          start_ms: ovStart,
          end_ms: ovEnd,
          unacted,
          deliveryKind,
          fromScoutId: sc.span_id,
          fromLabel: sc.label,
        });
      }
    }

    if (!rawIntervals.length) continue;
    rawIntervals.sort((a, b) => a.start_ms - b.start_ms || a.end_ms - b.end_ms);
    const merged = [];
    for (const iv of rawIntervals) {
      const prev = merged[merged.length - 1];
      if (prev && iv.start_ms <= prev.end_ms + 15) {
        prev.end_ms = Math.max(prev.end_ms, iv.end_ms);
        prev.unacted = prev.unacted || iv.unacted;
        if (!prev.fromScoutIds.includes(iv.fromScoutId)) {
          prev.fromScoutIds.push(iv.fromScoutId);
          prev.fromLabels.push(iv.fromLabel);
        }
      } else {
        merged.push({
          start_ms: iv.start_ms,
          end_ms: iv.end_ms,
          unacted: iv.unacted,
          deliveryKind: iv.deliveryKind,
          fromScoutIds: [iv.fromScoutId],
          fromLabels: [iv.fromLabel],
        });
      }
    }

    let totalStaleMs = 0;
    let totalEstStaleTok = 0;
    let anyUnacted = false;
    const slices = merged.map((m) => {
      const dur = Math.max(0, m.end_ms - m.start_ms);
      const pctLeft = Math.max(0, Math.min(100, ((m.start_ms - Number(th.start_ms)) / barDur) * 100));
      const pctWidth = Math.max(1.5, Math.min(100 - pctLeft, (dur / barDur) * 100));
      const estStaleTok = th.tokens ? Math.max(1, Math.round(Number(th.tokens) * (dur / barDur))) : 0;
      totalStaleMs += dur;
      totalEstStaleTok += estStaleTok;
      if (m.unacted) anyUnacted = true;
      return {
        ...m,
        duration_ms: dur,
        pctLeft,
        pctWidth,
        estStaleTok,
      };
    });

    result.set(th.span_id, {
      slices,
      totalStaleMs,
      totalEstStaleTok,
      anyUnacted,
    });
  }
  return result;
}

/**
 * Read-only 2px `p_loop` sparkline along bottom edge of `<think>` bars (zero lane dragging).
 */
function buildPloopSparklineHtml(sp) {
  if (sp.track !== "think") return "";
  const rawSeries = sp.attributes?.p_loop_series;
  let pts = null;
  if (Array.isArray(rawSeries) && rawSeries.length >= 2) {
    pts = rawSeries.map((v) => Number(v)).filter((v) => Number.isFinite(v));
  } else if (sp.attributes?.p_loop != null && Number.isFinite(Number(sp.attributes.p_loop))) {
    const pv = Number(sp.attributes.p_loop);
    pts = [Math.max(0.02, pv * 0.55), pv, Math.max(0.02, pv * 0.85)];
  }
  if (!pts || pts.length < 2) return "";
  const peak = Math.max(...pts);
  const coords = pts
    .map((v, i) => {
      const x = (i / (pts.length - 1)) * 100;
      const clamped = Math.max(0, Math.min(1, v));
      const y = 9.2 - clamped * 8.2;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
  return `<svg class="daw-ploop-spark ${peak >= 0.45 ? "is-hot" : ""}" viewBox="0 0 100 10" preserveAspectRatio="none" aria-hidden="true"><polyline vector-effect="non-scaling-stroke" points="${coords}" /></svg>`;
}

/**
 * Coverage-style `<think>` Splice Gutter:
 * Renders numbered reasoning lines with honest left-margin verdicts (`✓ CW`, `✓ PASS`, `✕ VETO`,
 * `⚠ STALE`, `✕ EXCISE`), struck-through ghost lines when excised/stale, and an amber
 * `⚡ SIGKV SPLICE DIVIDER` whenever a broadcast curtain or mid-sentence pivot landed during the span.
 */
function renderSpliceGutterHtml(rawText, { staleInfo = null, curtains = [], span = null } = {}) {
  const txt = String(rawText || "").trim();
  if (!txt) {
    return `<pre class="daw-pre" tabindex="0">(no &lt;think&gt; stream captured on this turn)</pre>`;
  }
  const allLines = txt.split(/\r?\n/);
  const truncated = allLines.length > 220;
  const lines = truncated ? allLines.slice(0, 220) : allLines;

  // Locate SIGKV curtain overlapping this span (or explicit mid-sentence pivot line)
  let overlappingCurtain = null;
  let spliceLineIdx = -1;
  if (span && Array.isArray(curtains) && curtains.length) {
    const sStart = Number(span.start_ms || 0);
    const sEnd = Math.max(sStart + 1, Number(span.end_ms || sStart + 1));
    for (const c of curtains) {
      const cMs = Number(c.start_ms || 0);
      if (cMs > sStart && cMs < sEnd) {
        overlappingCurtain = c;
        const ratio = Math.max(0.15, Math.min(0.85, (cMs - sStart) / (sEnd - sStart)));
        spliceLineIdx = Math.max(1, Math.min(lines.length - 1, Math.round(ratio * lines.length)));
        break;
      }
    }
  }
  // Prefer an exact mid-sentence pivot line when present in verbatim trace
  const pivotRe = /(\.\.\.\s*wait,\s*let me check|Actually let me re-read|\[Pivoted via SIGKV|<kv_update|SIGKV)/i;
  const explicitPivotIdx = lines.findIndex((ln) => pivotRe.test(ln));
  if (explicitPivotIdx > 0) {
    spliceLineIdx = explicitPivotIdx;
  }

  const isExcisedSpan = Boolean(span?.attributes?.excised);
  const hasStaleWindow = Boolean(staleInfo?.slices?.length);
  const dividerLabel = overlappingCurtain
    ? `⚡ SIGKV SPLICE DIVIDER · ${overlappingCurtain.label} @ ${fmtMs(overlappingCurtain.start_ms)}`
    : spliceLineIdx > 0
      ? `⚡ SIGKV SPLICE DIVIDER · LIVE HOT-SWAP PIVOT (${span?.attributes?.excised ? "EXCISED PRE-SWAP PREFIX" : "v1 → v2"})`
      : null;

  const rowsHtml = [];
  for (let i = 0; i < lines.length; i++) {
    if (dividerLabel && i === spliceLineIdx) {
      rowsHtml.push(
        `<div class="daw-sg-divider" role="separator"><span>${esc(dividerLabel)}</span></div>`
      );
    }
    const ln = lines[i];
    const inPreSplice = spliceLineIdx > 0 && i < spliceLineIdx;
    const isGhost = Boolean(inPreSplice && (isExcisedSpan || hasStaleWindow));

    let badgeTxt = "·";
    let badgeCls = "is-neutral";
    if (isGhost) {
      badgeTxt = isExcisedSpan ? "✕ EXCISE" : "⚠ STALE";
      badgeCls = isExcisedSpan ? "is-veto" : "is-stale";
    } else if (/(\bPASS\b|✓|verified|all tests pass|pytest.*passed)/i.test(ln)) {
      badgeTxt = "✓ PASS";
      badgeCls = "is-pass";
    } else if (/(\bVETO\b|\bFAIL\b|\bERROR\b|bypass|deprecated|broken|buggy|traceback)/i.test(ln)) {
      badgeTxt = "✕ VETO";
      badgeCls = "is-veto";
    } else if (/(\.py\b|\.js\b|\.rs\b|W0\b|mount|brick|verify_session_token|tenant_scope|ASSERT|contract)/i.test(ln)) {
      badgeTxt = "✓ CW";
      badgeCls = "is-cw";
    }

    const lineNum = String(i + 1).padStart(2, "0");
    rowsHtml.push(`
      <div class="daw-sg-row ${isGhost ? "daw-sg-ghost" : ""}">
        <span class="daw-sg-badge ${badgeCls}">${esc(badgeTxt)}</span>
        <span class="daw-sg-lno">${lineNum}</span>
        <span class="daw-sg-text">${esc(ln || " ")}</span>
      </div>
    `);
  }
  if (truncated) {
    rowsHtml.push(`<div class="daw-sg-more">… ${allLines.length - 220} additional &lt;think&gt; line(s) archived in turn blob</div>`);
  }
  return `<div class="daw-splice-gutter" tabindex="0" role="region" aria-label="Annotated thinking trace with SIGKV splice gutter">${rowsHtml.join("")}</div>`;
}

/**
 * Pixel-aware greedy interval-packing so N overlapping ephemeral scouts/micro-agents
 * pack cleanly into K reusable horizontal slots with zero overlap even on long runs
 * where short clips clamp to `min-width: 24px`.
 */
function packIntervalSlots(spans, padMs = 60, minSpanVisualMs = 0) {
  const sorted = [...spans].sort((a, b) => (a.start_ms - b.start_ms) || (a.end_ms - b.end_ms));
  const slotEnds = [];
  const slots = [];
  for (const sp of sorted) {
    const effEnd = Math.max(sp.end_ms, sp.start_ms + minSpanVisualMs);
    let placed = -1;
    for (let i = 0; i < slotEnds.length; i++) {
      if (slotEnds[i] + padMs <= sp.start_ms) {
        placed = i;
        break;
      }
    }
    if (placed === -1) {
      placed = slots.length;
      slots.push([]);
      slotEnds.push(-Infinity);
    }
    slots[placed].push(sp);
    slotEnds[placed] = Math.max(slotEnds[placed], effEnd);
  }
  return slots;
}

export function mountTimelineDawPanel(container, sdk) {
  let timelineData = null;
  let previewMode = null; // null (live thread) | "synthetic" | "kvfr_v1"
  let viewMode = "tracks"; // "tracks" (DAW Track Groups + Packed Pool) | "waterfall" (Phase-Transition Waterfall)
  let selectedSpanId = null;
  let selectedFrameId = null;
  let inspectedFrame = null;
  let activeSubTab = "context"; // context | w0 | span | harness
  let zoomFactor = 1;
  let signalFilter = "all"; // "all" | "hits" | "warn"
  let soloAgentId = null;
  let fileSpotlight = "";
  const expandedAgents = new Set(["main"]);
  const expandedWaterfallAgents = new Set(["main", "agent_billing"]);
  let transientPoolCollapsed = false;
  let scoutRunning = false;
  let loading = false;
  let lastActiveThreadId = sdk.getState()?.activeThreadId || null;
  let refreshTimer = null;
  let liveTickTimer = null;
  let lensPatchDiffOpen = false;
  const liveActiveSpans = new Map(); // span_id -> { span_id, agent_id, lane_kind, track, label, start_ms, startedAt }
  const causalCycleIdx = new Map(); // agent_id -> index for cycling ★ incoming hits
  let lastStaleMap = new Map(); // think span_id -> stale window info

  container.innerHTML = `
    <div class="daw-root">
      <div class="daw-toolbar" role="toolbar" aria-label="Timeline controls, zoom, filters and Focus Mode">
        <div class="daw-toolbar-group">
          <div class="daw-mode-seg" role="tablist" aria-label="Timeline visualization mode">
            <button type="button" class="daw-mode-btn active" role="tab" aria-selected="true" data-daw-view="tracks" title="Collapsible Agent Track Groups + Interval-Packed Transient Pool + Cross-Lane Curtains">🎞 Tracks</button>
            <button type="button" class="daw-mode-btn" role="tab" aria-selected="false" data-daw-view="waterfall" title="Agent Phase-Transition Waterfall (KV → Think → Tools → Think → Output)">📊 Waterfall</button>
          </div>
        </div>
        <span class="daw-toolbar-sep" aria-hidden="true"></span>
        <div class="daw-toolbar-group daw-zoom-group" role="group" aria-label="Timeline zoom">
          <button type="button" class="btn btn-xs daw-zoom-btn active" data-daw-zoom="1">Fit</button>
          <button type="button" class="btn btn-xs daw-zoom-btn" data-daw-zoom="2">2×</button>
          <button type="button" class="btn btn-xs daw-zoom-btn" data-daw-zoom="4">4×</button>
        </div>
        <span class="daw-toolbar-sep" aria-hidden="true"></span>
        <div class="daw-toolbar-filter-group">
          <div class="daw-filter-chips" role="group" aria-label="Signal filter">
            <button type="button" class="daw-filter-chip active" data-daw-sig="all" aria-pressed="true">All</button>
            <button type="button" class="daw-filter-chip" data-daw-sig="hits" aria-pressed="false" title="Hide quiet NONE transient scouts — highlight hits &amp; warnings">★ Hits</button>
            <button type="button" class="daw-filter-chip" data-daw-sig="warn" aria-pressed="false" title="Highlight p_loop spikes, cutoffs &amp; tool errors">⚠ Warn</button>
          </div>
          <input
            id="daw-file-spotlight"
            type="search"
            class="input-compact daw-spotlight-input"
            aria-label="Spotlight agents and scouts touching a file or brick"
            placeholder="🔦 Spotlight file/brick…"
          />
        </div>
        <span class="daw-toolbar-sep" aria-hidden="true"></span>
        <div class="daw-toolbar-actions">
          <button type="button" id="daw-btn-scout" class="btn btn-xs btn-accent" title="Run a short-lived transient Blind-Spot Scout across unmounted repo files">🔭 Scout</button>
          <button type="button" id="daw-btn-simload" class="btn btn-xs" title="Open an ephemeral synthetic 10-agent × 40-scout swarm preview (does not write to your conversation thread)">🧪 10×40 Preview</button>
          <button type="button" id="daw-btn-kvfr" class="btn btn-xs" title="Load a headless KVFR-v1 JSONL flight-recorder trace into Timeline v2">📥 KVFR</button>
          <button type="button" id="daw-btn-refresh" class="btn btn-xs" aria-label="Refresh timeline" title="Refresh timeline">↻</button>
          <button type="button" id="daw-btn-focus" class="btn btn-xs daw-focus-btn" aria-pressed="false" title="Toggle Timeline Focus Mode (collapses center chat strip for full-width inspection)">⤢ Focus</button>
        </div>
      </div>

      <div id="daw-scout-drawer" class="daw-scout-drawer hidden">
        <div class="daw-scout-row">
          <input id="daw-scout-task" class="input-compact" aria-label="Scout task question" placeholder="What is your main agent working on? (blank = auto from last turn)" />
          <input id="daw-scout-paths" class="input-compact" aria-label="Optional unmounted file paths" placeholder="Optional unmounted paths (comma-separated, blank = auto mem.search)" />
          <button type="button" id="daw-scout-submit" class="btn btn-xs btn-accent">Run Scout</button>
          <button type="button" id="daw-scout-cancel" class="btn btn-xs">Close</button>
        </div>
        <div id="daw-scout-status" class="muted-label"></div>
      </div>

      <div id="daw-kvfr-drawer" class="daw-scout-drawer hidden">
        <div class="daw-scout-row">
          <input id="daw-kvfr-path" class="input-compact" aria-label="Workspace KVFR-v1 JSONL path" placeholder="Workspace path to kvfr_v1_*.jsonl (or paste JSONL next →)" />
          <input id="daw-kvfr-jsonl" class="input-compact" aria-label="Optional raw KVFR-v1 JSONL lines" placeholder="Optional raw KVFR-v1 JSONL lines" />
          <button type="button" id="daw-kvfr-load" class="btn btn-xs btn-accent">Load Trace</button>
          <button type="button" id="daw-kvfr-close" class="btn btn-xs">Close</button>
        </div>
        <div id="daw-kvfr-status" class="muted-label"></div>
      </div>

      <div id="daw-counter-strip" class="daw-counter-strip" role="region" aria-label="Timeline status and live KV-OS hardware counters">
        <div class="daw-ctr-status-group">
          <span id="daw-playhead-badge" class="badge">Live</span>
          <span id="daw-summary-meta" class="muted-label">0 spans</span>
          <span id="daw-solo-pill-wrap"></span>
          <span id="daw-sim-badge-wrap"></span>
          <span id="daw-live-pulse-wrap"></span>
        </div>
        <div id="daw-ctr-hw-group" class="daw-ctr-hw-group"></div>
      </div>

      <div class="daw-workspace" id="daw-workspace">
        <div class="daw-main-col">
          <div class="daw-canvas-scroll" id="daw-canvas-scroll" tabindex="0" role="region" aria-label="Multi-agent execution timeline">
            <div class="daw-canvas-inner" id="daw-canvas-inner">
              <div class="muted-label" style="padding:18px;">Send a chat message, run a Swarm or Blind-Spot Scout, or click <strong>🧪 10×40 Preview</strong> to explore the multi-agent timeline.</div>
            </div>
          </div>
          <div id="daw-lens-patch-bar" class="daw-lens-patch-bar hidden" role="region" aria-label="1-Click Lens Patch recommendation"></div>
        </div>

        <div class="daw-inspector">
          <div class="daw-inspector-hdr">
            <div class="daw-inspector-tabs" role="tablist" aria-label="Time-Travel Inspector views">
              <button type="button" class="daw-itab active" role="tab" aria-selected="true" data-daw-itab="context">Context Bus @ T_k</button>
              <button type="button" class="daw-itab" role="tab" aria-selected="false" data-daw-itab="w0">W0 Diff</button>
              <button type="button" class="daw-itab" role="tab" aria-selected="false" data-daw-itab="span">Span &amp; &lt;think&gt;</button>
              <button type="button" class="daw-itab" role="tab" aria-selected="false" data-daw-itab="harness">⑂ Fork &amp; Tweak Harness</button>
            </div>
            <div class="daw-inspector-meta" id="daw-inspector-meta"></div>
          </div>
          <div class="daw-inspector-body" id="daw-inspector-body" tabindex="0"></div>
        </div>
      </div>
    </div>
  `;

  const playheadBadge = container.querySelector("#daw-playhead-badge");
  const summaryMeta = container.querySelector("#daw-summary-meta");
  const soloPillWrap = container.querySelector("#daw-solo-pill-wrap");
  const simBadgeWrap = container.querySelector("#daw-sim-badge-wrap");
  const livePulseWrap = container.querySelector("#daw-live-pulse-wrap");
  const counterHwGroup = container.querySelector("#daw-ctr-hw-group");
  const focusBtn = container.querySelector("#daw-btn-focus");
  const canvasScroll = container.querySelector("#daw-canvas-scroll");
  const canvasInner = container.querySelector("#daw-canvas-inner");
  const lensPatchBar = container.querySelector("#daw-lens-patch-bar");
  const inspectorMeta = container.querySelector("#daw-inspector-meta");
  const inspectorBody = container.querySelector("#daw-inspector-body");
  const scoutDrawer = container.querySelector("#daw-scout-drawer");
  const scoutStatus = container.querySelector("#daw-scout-status");
  const kvfrDrawer = container.querySelector("#daw-kvfr-drawer");
  const kvfrStatus = container.querySelector("#daw-kvfr-status");

  function syncFocusBtnUi() {
    const active = document.body.classList.contains("timeline-focus-mode");
    if (focusBtn) {
      focusBtn.classList.toggle("active", active);
      focusBtn.setAttribute("aria-pressed", active ? "true" : "false");
      focusBtn.textContent = active ? "⤡ Split" : "⤢ Focus";
    }
  }

  function notifyBanner() {
    const st = sdk.getState();
    const thr = (st?.threads || []).find((t) => t.id === st?.activeThreadId);
    const totalTurns = (thr?.turns || []).length;
    if (inspectedFrame) {
      window.dispatchEvent(
        new CustomEvent("kvlink:timetravel-state", {
          detail: {
            active: true,
            turnIndex: inspectedFrame.turn_index,
            totalTurns,
            frameId: inspectedFrame.frame_id,
          },
        })
      );
    } else {
      window.dispatchEvent(new CustomEvent("kvlink:timetravel-state", { detail: { active: false } }));
    }
  }

  function renderCounterStrip() {
    if (!counterHwGroup) return;
    const c = timelineData?.counters || sdk.getState()?.timelineCounters || null;
    if (!c) {
      counterHwGroup.innerHTML = `<span class="daw-ctr-pill">VRAM Free: <strong>—</strong></span><span class="daw-ctr-pill">RAM_WARM: <strong>0 MiB</strong></span><span class="daw-ctr-pill">Aux: <strong>0%</strong>/20%</span><span class="daw-ctr-pill">Epoch: <strong>r0</strong></span>`;
      return;
    }
    const fmtPages = (n) => Number(n).toLocaleString();
    const freeP =
      c.vram_free_pages != null
        ? `${fmtPages(c.vram_free_pages)}${c.vram_total_pages ? `/${fmtPages(c.vram_total_pages)}p` : "p"}`
        : "—";
    const vramSrc = c.vram_source ? ` [${c.vram_source}]` : "";
    const ramMib = c.ram_warm_mib != null ? `${c.ram_warm_mib} MiB` : "0 MiB";
    const auxPct = c.aux_tok_pct != null ? Number(c.aux_tok_pct) : 0;
    const auxCls = auxPct >= 18 ? "is-warn" : "";
    const epochVal = c.ring1_epoch ?? c.bus_revision ?? 0;
    const srcTag = previewMode === "kvfr_v1" ? `<span class="badge badge-emerald">KVFR-v1 (${c.event_count || 0} ev)</span>` : "";
    counterHwGroup.innerHTML = `
      <span class="daw-ctr-pill" title="Free KV pages in shared VRAM arena${esc(vramSrc)}">VRAM Free: <strong>${esc(freeP)}</strong></span>
      <span class="daw-ctr-pill" title="Host RAM_WARM offloaded KV bricks">RAM_WARM: <strong>${esc(ramMib)}</strong></span>
      <span class="daw-ctr-pill ${auxCls}" title="Auxiliary T3 + W0 share of active context (Law 20% cap)">Aux: <strong>${auxPct.toFixed(1)}%</strong>/20%</span>
      <span class="daw-ctr-pill" title="Ring 1 bus mutation epoch">Epoch: <strong>r${esc(epochVal)}</strong></span>
      ${srcTag}
    `;
  }

  function renderLensPatchBar() {
    if (!lensPatchBar) return;
    const lp = timelineData?.lens_patch;
    const promote = Array.isArray(lp?.promote) ? lp.promote : [];
    const demote = Array.isArray(lp?.demote) ? lp.demote : [];
    if (!lp?.has_patch || (!promote.length && !demote.length)) {
      lensPatchBar.classList.add("hidden");
      lensPatchBar.innerHTML = "";
      return;
    }
    lensPatchBar.classList.remove("hidden");
    const promNames = promote.map((x) => shortBasename(x.file)).join(", ");
    const demNames = demote.map((x) => shortBasename(x.file)).join(", ");
    const parts = [];
    if (promote.length) parts.push(`<span class="daw-lp-prom">+${promote.length} promote (${esc(promNames)})</span>`);
    if (demote.length) parts.push(`<span class="daw-lp-dem">-${demote.length} unused (${esc(demNames)})</span>`);

    const diffHtml = lensPatchDiffOpen
      ? `
        <div class="daw-lp-diff" id="daw-lens-patch-diff">
          ${promote.map((x) => `<div class="daw-lp-diff-add">+ MOUNT T1: <code>${esc(x.file)}</code> <span class="muted-label">(${esc(x.reason || "scout hit")}${x.hits ? ` ×${x.hits}` : ""})</span></div>`).join("")}
          ${demote.map((x) => `<div class="daw-lp-diff-rem">- DEMOTE → T4 VAULT: <code>${esc(x.file)}</code> <span class="muted-label">(${esc(x.reason || "unused")}${x.tokens ? ` · ~${fmtTok(x.tokens)}t` : ""})</span></div>`).join("")}
        </div>
      `
      : "";

    lensPatchBar.innerHTML = `
      <div class="daw-lp-row">
        <span class="daw-lp-title">⚙ 1-CLICK LENS PATCH:</span>
        <span class="daw-lp-summary">${parts.join(" · ")}</span>
        <span id="daw-lens-patch-status" class="muted-label" role="status" aria-live="polite"></span>
        <div class="daw-lp-actions">
          <button type="button" id="daw-btn-apply-lens-patch" class="btn btn-xs btn-accent">Apply Lens Patch</button>
          <button type="button" id="daw-btn-diff-lens-patch" class="btn btn-xs" aria-expanded="${lensPatchDiffOpen ? "true" : "false"}">${lensPatchDiffOpen ? "Hide Diff" : "View Diff"}</button>
        </div>
      </div>
      ${diffHtml}
    `;

    lensPatchBar.querySelector("#daw-btn-diff-lens-patch")?.addEventListener("click", () => {
      lensPatchDiffOpen = !lensPatchDiffOpen;
      renderLensPatchBar();
    });
    lensPatchBar.querySelector("#daw-btn-apply-lens-patch")?.addEventListener("click", async () => {
      const stEl = lensPatchBar.querySelector("#daw-lens-patch-status");
      if (lp.synthetic || previewMode === "synthetic") {
        if (stEl) stEl.textContent = "Preview mode — switch back to Live thread to apply real workspace mounts.";
        return;
      }
      if (stEl) stEl.textContent = "Applying Lens Patch…";
      let mounted = 0;
      let evicted = 0;
      for (const item of promote) {
        try {
          await sdk.kv.mountFile(item.file, "T1");
          mounted++;
        } catch {}
      }
      for (const item of demote) {
        try {
          if (item.id) {
            await sdk.kv.evict(item.id);
            evicted++;
          }
        } catch {}
      }
      await sdk.refreshState();
      await refresh();
      const postSt = lensPatchBar.querySelector("#daw-lens-patch-status");
      if (postSt) postSt.textContent = `✓ Applied: +${mounted} mounted, -${evicted} moved to Vault.`;
    });
  }

  function ensureLiveTickTimer() {
    if (liveActiveSpans.size > 0 && !liveTickTimer) {
      liveTickTimer = setInterval(() => {
        if (!liveActiveSpans.size) {
          clearInterval(liveTickTimer);
          liveTickTimer = null;
          return;
        }
        if (!previewMode) renderCanvas();
      }, 300);
    } else if (!liveActiveSpans.size && liveTickTimer) {
      clearInterval(liveTickTimer);
      liveTickTimer = null;
    }
  }

  function renderLivePulse() {
    if (!liveActiveSpans.size) {
      livePulseWrap.innerHTML = "";
      return;
    }
    const first = [...liveActiveSpans.values()][0];
    livePulseWrap.innerHTML = `<span class="badge badge-emerald daw-live-badge" title="Live in-flight SSE span">● LIVE (${liveActiveSpans.size}): ${esc(first.label)}</span>`;
  }

  function spanMatchesSpotlight(sp) {
    const q = String(fileSpotlight || "").trim().toLowerCase();
    if (!q) return true;
    const files = sp.touched_files || [];
    if (files.some((f) => String(f).toLowerCase().includes(q))) return true;
    return String(sp.label || "").toLowerCase().includes(q) || String(sp.agent_id || "").toLowerCase().includes(q);
  }

  function spanMatchesSignal(sp) {
    if (signalFilter === "all") return true;
    if (signalFilter === "hits") {
      if (sp.lane_kind === "transient") return sp.signal_level !== "none";
      return true;
    }
    if (signalFilter === "warn") {
      return sp.status === "warn" || sp.status === "error" || sp.status === "denied" || sp.signal_level === "warn" || sp.signal_level === "error";
    }
    return true;
  }

  function renderSoloPill() {
    if (!soloAgentId) {
      soloPillWrap.innerHTML = "";
      return;
    }
    soloPillWrap.innerHTML = `<button type="button" class="btn btn-xs btn-accent" id="daw-clear-solo" title="Clear Solo isolation">S Solo: ${esc(soloAgentId)} ✕</button>`;
    soloPillWrap.querySelector("#daw-clear-solo")?.addEventListener("click", () => {
      soloAgentId = null;
      renderSoloPill();
      renderCanvas();
    });
  }

  function renderPreviewBadge() {
    if (previewMode === "synthetic" || timelineData?.has_synthetic_preview) {
      simBadgeWrap.innerHTML = `
        <span class="badge badge-warn" title="Ephemeral synthetic preview — zero rows written to your real conversation thread">SYNTHETIC 10×40 PREVIEW</span>
        <button type="button" class="btn btn-xs" id="daw-btn-clear-preview" title="Exit synthetic preview and return to live conversation timeline">✕ Clear Preview</button>
      `;
    } else if (previewMode === "kvfr_v1" || timelineData?.source === "kvfr_v1") {
      simBadgeWrap.innerHTML = `
        <span class="badge badge-emerald" title="Loaded headless KVFR-v1 JSONL flight-recorder stream">KVFR-v1 TRACE</span>
        <button type="button" class="btn btn-xs" id="daw-btn-clear-preview" title="Return to live conversation timeline">✕ Back to Live</button>
      `;
    } else {
      simBadgeWrap.innerHTML = "";
    }
    simBadgeWrap.querySelector("#daw-btn-clear-preview")?.addEventListener("click", () => {
      previewMode = null;
      selectedSpanId = null;
      refresh();
    });
  }

  async function loadFrame(frameId) {
    if (!frameId) {
      inspectedFrame = null;
      notifyBanner();
      renderInspector();
      return;
    }
    try {
      const res = await sdk.timeline.inspectFrame(frameId);
      inspectedFrame = res?.frame || null;
      selectedFrameId = frameId;
    } catch {
      inspectedFrame = null;
    }
    notifyBanner();
    renderInspector();
  }

  /**
   * Single-layer cross-lane curtain overlay (rendered ONCE across the entire track stack
   * rather than duplicated per row).
   */
  function buildSingleOverlayCurtainsHtml(curtains, totalMs) {
    if (!curtains?.length) return "";
    return `
      <div class="daw-curtain-overlay" aria-hidden="true">
        ${curtains
          .map((c) => {
            const leftPct = Math.max(0, Math.min(99.2, (c.start_ms / totalMs) * 100));
            const dim = fileSpotlight && !(c.touched_files || []).some((f) => f.toLowerCase().includes(fileSpotlight.toLowerCase())) && !c.label.toLowerCase().includes(fileSpotlight.toLowerCase());
            return `<div class="daw-curtain ${dim ? "is-dim" : ""}" style="left:${leftPct.toFixed(2)}%;"></div>`;
          })
          .join("")}
      </div>
    `;
  }

  function buildCurtainFlagsHtml(curtains, totalMs) {
    return (curtains || [])
      .map((c) => {
        const leftPct = Math.max(0, Math.min(98.5, (c.start_ms / totalMs) * 100));
        const reg = c.attributes?.regime ? ` [${c.attributes.regime}]` : "";
        return `<button type="button" class="daw-curtain-flag" style="left:${leftPct.toFixed(2)}%;" data-daw-span="${esc(c.span_id)}" title="${esc(c.label + reg)}" aria-label="${esc(c.label)}">⚡</button>`;
      })
      .join("");
  }

  function agentRegimeFor(agentId, curtains) {
    for (const c of curtains || []) {
      const map = c.attributes?.agent_regimes;
      if (map && typeof map === "object" && map[agentId]) {
        return String(map[agentId]);
      }
    }
    return null;
  }

  function renderStaleSlicesHtml(sp) {
    const info = lastStaleMap.get(sp.span_id);
    if (!info || !info.slices?.length) return "";
    return info.slices
      .map(
        (sl) =>
          `<span class="daw-stale-slice ${sl.unacted ? "is-unacted" : ""}" style="left:${sl.pctLeft.toFixed(1)}%;width:${sl.pctWidth.toFixed(1)}%;" aria-hidden="true"></span>`
      )
      .join("");
  }

  function formatStaleTooltipSuffix(sp) {
    const info = lastStaleMap.get(sp.span_id);
    if (!info || !info.slices?.length) return "";
    const modeLbl = info.anyUnacted ? "unacted blind-spot window" : "awaiting delivery";
    return ` · Stale window: ${fmtMs(info.totalStaleMs)} (~${info.totalEstStaleTok} est. stale tok [derived], ${modeLbl})`;
  }

  function renderClipHtml(sp, totalMs, extraCls = "", opts = {}) {
    const leftPct = Math.max(0, Math.min(98.6, (sp.start_ms / totalMs) * 100));
    const rawW = Math.max(0.65, ((sp.end_ms - sp.start_ms) / totalMs) * 100);
    const wPct = Math.min(100 - leftPct, rawW);
    const isSel = sp.span_id === selectedSpanId;
    const spotlightOn = Boolean(fileSpotlight.trim());
    const matched = spanMatchesSpotlight(sp);
    const dimCls = spotlightOn ? (matched ? "is-spotlight" : "is-dim") : "";
    const mutedCls = sp.lane_kind === "transient" && sp.signal_level === "none" ? "daw-clip-muted" : "";
    const hitCls = sp.signal_level === "hit" ? "daw-clip-hit" : "";
    const excisedCls = sp.attributes?.excised ? "daw-clip-excised" : "";
    const liveCls = sp.is_live ? "daw-clip-live" : "";
    const glyphCls = opts.compactPool ? "daw-clip-glyph" : "";
    const displayLabel = formatClipLabel(sp, opts);
    const staleHtml = sp.track === "think" ? renderStaleSlicesHtml(sp) : "";
    const ploopHtml = sp.track === "think" ? buildPloopSparklineHtml(sp) : "";
    const staleTip = sp.track === "think" ? formatStaleTooltipSuffix(sp) : "";
    const ploopTip = sp.track === "think" && sp.attributes?.p_loop != null ? ` · p_loop ${Number(sp.attributes.p_loop).toFixed(2)}` : "";
    return `
      <button
        type="button"
        class="daw-clip daw-clip-${esc(sp.track)} daw-status-${esc(sp.status || "ok")} ${mutedCls} ${hitCls} ${excisedCls} ${liveCls} ${glyphCls} ${dimCls} ${isSel ? "selected" : ""} ${extraCls}"
        style="left:${leftPct.toFixed(2)}%; width:${wPct.toFixed(2)}%;"
        data-daw-span="${esc(sp.span_id)}"
        data-daw-frame="${esc(sp.frame_id || "")}"
        aria-label="${esc(`${sp.agent_id} ${sp.track}: ${sp.label} (${fmtMs(sp.duration_ms)}, status ${sp.status}${staleTip})`)}"
        title="${esc(`[${sp.agent_id}] ${sp.label} · ${fmtMs(sp.duration_ms)}${sp.tokens ? ` · ${fmtTok(sp.tokens)} tok` : ""}${ploopTip}${sp.target_agent_id ? ` → ${sp.target_agent_id}` : ""}${staleTip}`)}"
      >
        ${staleHtml}
        ${ploopHtml}
        <span class="daw-clip-lbl">${esc(displayLabel)}</span>
      </button>
    `;
  }

  function renderPhaseSegHtml(sp, totalMs) {
    const leftPct = Math.max(0, Math.min(99.3, (sp.start_ms / totalMs) * 100));
    const rawW = Math.max(0.55, ((sp.end_ms - sp.start_ms) / totalMs) * 100);
    const wPct = Math.min(100 - leftPct, rawW);
    const isSel = sp.span_id === selectedSpanId;
    const spotlightOn = Boolean(fileSpotlight.trim());
    const matched = spanMatchesSpotlight(sp);
    const dimCls = spotlightOn ? (matched ? "is-spotlight" : "is-dim") : "";
    const excisedCls = sp.attributes?.excised ? "daw-clip-excised" : "";
    const liveCls = sp.is_live ? "daw-clip-live" : "";
    const displayLabel = formatClipLabel(sp);
    const staleHtml = sp.track === "think" ? renderStaleSlicesHtml(sp) : "";
    const ploopHtml = sp.track === "think" ? buildPloopSparklineHtml(sp) : "";
    const staleTip = sp.track === "think" ? formatStaleTooltipSuffix(sp) : "";
    const ploopTip = sp.track === "think" && sp.attributes?.p_loop != null ? ` · p_loop ${Number(sp.attributes.p_loop).toFixed(2)}` : "";
    return `
      <div
        class="daw-clip daw-phase-seg daw-clip-${esc(sp.track)} daw-status-${esc(sp.status || "ok")} ${excisedCls} ${liveCls} ${dimCls} ${isSel ? "selected" : ""}"
        style="left:${leftPct.toFixed(2)}%; width:${wPct.toFixed(2)}%;"
        data-daw-span="${esc(sp.span_id)}"
        data-daw-frame="${esc(sp.frame_id || "")}"
        title="${esc(`[${sp.agent_id}] ${sp.label} · ${fmtMs(sp.duration_ms)}${sp.tokens ? ` · ${fmtTok(sp.tokens)} tok` : ""}${ploopTip}${sp.attributes?.excised ? " · EXCISED" : ""}${staleTip}`)}"
      >
        ${staleHtml}
        ${ploopHtml}
        <span class="daw-clip-lbl">${esc(displayLabel)}</span>
      </div>
    `;
  }

  function renderTrackGroupsView(spans, totalMs, agents, transients, curtains, causalEdges, playheadPct, ticksHtml) {
    const widthPct = Math.max(100, zoomFactor * 100);
    const globalSpans = spans.filter((s) => s.lane_kind === "global" && s.kind !== "hotswap");
    const sharedKvSpans = spans.filter((s) => s.track === "kv_bus" && (s.kind === "hotswap" || s.lane_kind === "global"));
    const selSpan = spans.find((s) => s.span_id === selectedSpanId) || null;
    const highlightedTargetAgent = selSpan?.target_agent_id || (selSpan?.lane_kind === "agent" ? selSpan.agent_id : null);

    // 1. Pinned Global Band (User, Rewinds, Forks + Clickable SIGKV Broadcast Curtain Flags)
    const globalRow = `
      <div class="daw-lane daw-lane-global">
        <div class="daw-lane-hdr daw-hdr-wide">
          <span class="daw-lane-icon" aria-hidden="true">◆</span>
          <span class="daw-lane-name">USER &amp; EVENTS</span>
          <span class="daw-lane-count">${globalSpans.length + curtains.length}</span>
        </div>
        <div class="daw-lane-track">
          <div class="daw-playhead-line" style="left:${playheadPct.toFixed(2)}%"></div>
          ${buildCurtainFlagsHtml(curtains, totalMs)}
          ${globalSpans.map((sp) => renderClipHtml(sp, totalMs)).join("") || (curtains.length ? "" : `<span class="daw-lane-empty">—</span>`)}
        </div>
      </div>
    `;

    // 2. Shared 1x VRAM KV Pool Band
    const kvPoolSpans = sharedKvSpans.length ? sharedKvSpans : spans.filter((s) => s.track === "kv_bus").slice(0, 30);
    const kvPoolRow = `
      <div class="daw-lane daw-lane-global">
        <div class="daw-lane-hdr daw-hdr-wide" title="Shared 1x physical VRAM mounts, DMA offloads/reloads &amp; broadcast swaps across all agents">
          <span class="daw-lane-icon" aria-hidden="true">⚡</span>
          <span class="daw-lane-name">SHARED KV POOL</span>
          <span class="daw-lane-count">${kvPoolSpans.length}</span>
        </div>
        <div class="daw-lane-track">
          <div class="daw-playhead-line" style="left:${playheadPct.toFixed(2)}%"></div>
          ${kvPoolSpans.map((sp) => renderClipHtml(sp, totalMs)).join("") || `<span class="daw-lane-empty">—</span>`}
        </div>
      </div>
    `;

    // 3. Collapsible Persistent Agent Track Groups (with non-occluding top-edge causal carets & header ★ jump button!)
    const visibleAgents = soloAgentId ? agents.filter((a) => a.agent_id === soloAgentId) : agents;
    const agentRowsHtml = visibleAgents
      .map((ag) => {
        const isExpanded = expandedAgents.has(ag.agent_id);
        const isSolo = soloAgentId === ag.agent_id;
        const isCausalTarget = highlightedTargetAgent && highlightedTargetAgent === ag.agent_id;
        const agSpans = spans.filter((s) => s.lane_kind === "agent" && s.agent_id === ag.agent_id && spanMatchesSignal(s));
        const incomingHits = (causalEdges || []).filter((e) => e.to_agent_id === ag.agent_id);
        const regime = agentRegimeFor(ag.agent_id, curtains);
        const regimeBadge = regime ? `<span class="daw-regime-pill" title="SIGKV broadcast regime">${esc(regime)}</span>` : "";
        const hitBtn = incomingHits.length
          ? `<button type="button" class="daw-hit-btn" data-daw-cycle-hits="${esc(ag.agent_id)}" title="Jump to ${incomingHits.length} incoming transient scout hit(s) for ${esc(ag.agent_id)}" aria-label="Inspect ${incomingHits.length} scout hits for ${esc(ag.agent_id)}">★${incomingHits.length}</button>`
          : "";
        // Crisp top-edge visual caret pips (tagged with `data-daw-caret-from` for single selected-span Bezier arc!)
        const landingCarets = incomingHits
          .map((e) => {
            const lp = Math.max(0.5, Math.min(99, (e.at_ms / totalMs) * 100));
            const activeCaret = selectedSpanId && e.from_span_id === selectedSpanId ? "is-active" : "";
            return `<span class="daw-causal-caret ${activeCaret}" data-daw-caret-from="${esc(e.from_span_id)}" style="left:${lp.toFixed(2)}%;" title="Scout hit from ${esc(e.from_agent_id)} @ ${esc(fmtMs(e.at_ms))}" aria-hidden="true"></span>`;
          })
          .join("");
        const statusDot = ag.has_error ? `<span class="daw-ag-flag is-err" title="Tool error or cutoff">✕</span>` : ag.has_warn ? `<span class="daw-ag-flag is-warn" title="Elevated p_loop (${ag.peak_p_loop})">⚠</span>` : "";

        const subTracksHtml = isExpanded
          ? PHASE_SUBTRACKS.map((pt) => {
              const pSpans = agSpans.filter((s) => s.track === pt.id);
              return `
                <div class="daw-lane daw-lane-sub">
                  <div class="daw-lane-hdr daw-hdr-wide daw-hdr-sub">
                    <span class="daw-lane-icon" aria-hidden="true">${pt.icon}</span>
                    <span class="daw-lane-name">${esc(pt.label)}</span>
                    <span class="daw-lane-count">${pSpans.length}</span>
                  </div>
                  <div class="daw-lane-track">
                    <div class="daw-playhead-line" style="left:${playheadPct.toFixed(2)}%"></div>
                    ${pSpans.map((sp) => renderClipHtml(sp, totalMs)).join("") || `<span class="daw-lane-empty">—</span>`}
                  </div>
                </div>
              `;
            }).join("")
          : "";

        return `
          <div class="daw-lane daw-lane-agent ${isCausalTarget ? "is-causal-target" : ""}" data-daw-agent-row="${esc(ag.agent_id)}">
            <div class="daw-lane-hdr daw-hdr-wide">
              <button type="button" class="daw-exp-btn" data-daw-expand-agent="${esc(ag.agent_id)}" aria-expanded="${isExpanded ? "true" : "false"}" aria-label="Expand ${esc(ag.agent_id)} phase sub-tracks">${isExpanded ? "▾" : "▸"}</button>
              <button type="button" class="daw-solo-btn ${isSolo ? "active" : ""}" data-daw-solo-agent="${esc(ag.agent_id)}" aria-pressed="${isSolo ? "true" : "false"}" title="Solo ${esc(ag.agent_id)} + its transient scouts">S</button>
              <button type="button" class="daw-ag-name-btn" data-daw-expand-agent="${esc(ag.agent_id)}" title="${esc(ag.agent_id)} (${ag.touched_files.join(", ")}) — press Enter to toggle sub-tracks">${esc(ag.agent_id)}</button>
              ${regimeBadge}
              ${hitBtn}
              ${statusDot}
              <span class="daw-lane-count">${ag.span_count}</span>
            </div>
            <div class="daw-lane-track">
              <div class="daw-playhead-line" style="left:${playheadPct.toFixed(2)}%"></div>
              ${agSpans.map((sp) => renderPhaseSegHtml(sp, totalMs)).join("") || `<span class="daw-lane-empty">—</span>`}
              ${landingCarets}
            </div>
          </div>
          ${subTracksHtml}
        `;
      })
      .join("");

    // 4. Pixel-Aware Greedy Interval-Packed Transient Pool (zero overlap even on long runs!)
    const filteredTransients = transients.filter((s) => {
      if (!spanMatchesSignal(s)) return false;
      if (soloAgentId && s.target_agent_id && s.target_agent_id !== soloAgentId) return false;
      return true;
    });
    const availTrackPx = Math.max(320, ((canvasScroll?.clientWidth || 720) - 216) * zoomFactor);
    const minVisualClipMs = (26 / availTrackPx) * totalMs;
    const padMs = Math.max(35, totalMs * 0.006, (4 / availTrackPx) * totalMs);
    const packedSlots = packIntervalSlots(filteredTransients, padMs, minVisualClipMs);
    const tStats = timelineData?.transient_stats || { total_count: transients.length, hit_count: 0, peak_concurrent: packedSlots.length };

    const poolRowsHtml = transientPoolCollapsed
      ? ""
      : packedSlots
          .map(
            (slotClips, slotIdx) => `
              <div class="daw-lane daw-lane-transient">
                <div class="daw-lane-hdr daw-hdr-wide daw-hdr-sub">
                  <span class="daw-lane-name">slot ${slotIdx}</span>
                  <span class="daw-lane-count">${slotClips.length}</span>
                </div>
                <div class="daw-lane-track">
                  <div class="daw-playhead-line" style="left:${playheadPct.toFixed(2)}%"></div>
                  ${slotClips.map((sp) => renderClipHtml(sp, totalMs, "daw-clip-compact", { compactPool: true })).join("")}
                </div>
              </div>
            `
          )
          .join("");

    const poolSectionHtml = `
      <div class="daw-pool-hdr">
        <button type="button" class="daw-exp-btn" id="daw-toggle-pool" aria-expanded="${transientPoolCollapsed ? "false" : "true"}" aria-label="Toggle Transient Pool">${transientPoolCollapsed ? "▸" : "▾"}</button>
        <strong>🔭 TRANSIENT POOL</strong>
        <span class="badge">${filteredTransients.length}/${tStats.total_count} clips</span>
        <span class="badge badge-emerald">${tStats.hit_count} ★ hits</span>
        <span class="badge">packed into ${packedSlots.length} row(s) · peak ${tStats.peak_concurrent} concurrent</span>
      </div>
      ${poolRowsHtml || (transientPoolCollapsed ? "" : `<div class="muted-label" style="padding:6px 12px;">No transient scouts match current filters.</div>`)}
    `;

    return `
      <div class="daw-grid daw-grid-wide" style="width:${widthPct}%;">
        <div class="daw-ruler daw-ruler-wide">
          <div class="daw-ruler-corner">AGENT / POOL</div>
          <div class="daw-ruler-ticks">${ticksHtml}</div>
        </div>
        <div class="daw-lanes-stack">
          ${buildSingleOverlayCurtainsHtml(curtains, totalMs)}
          <svg class="daw-causal-arc-svg" id="daw-causal-arc-svg" aria-hidden="true"></svg>
          ${globalRow}
          ${kvPoolRow}
          ${agentRowsHtml}
          ${poolSectionHtml}
        </div>
      </div>
    `;
  }

  function renderAgentWaterfallView(spans, totalMs, agents, transients, curtains, playheadPct, ticksHtml) {
    const widthPct = Math.max(100, zoomFactor * 100);
    const visibleAgents = soloAgentId ? agents.filter((a) => a.agent_id === soloAgentId) : agents;

    const agentSections = visibleAgents
      .map((ag) => {
        const isOpen = expandedWaterfallAgents.has(ag.agent_id);
        const agSpans = spans
          .filter((s) => s.lane_kind === "agent" && s.agent_id === ag.agent_id && spanMatchesSignal(s))
          .sort((a, b) => a.start_ms - b.start_ms);
        const childTransients = transients
          .filter((s) => s.target_agent_id === ag.agent_id && spanMatchesSignal(s))
          .sort((a, b) => a.start_ms - b.start_ms);
        const mergedChrono = [...agSpans, ...childTransients].sort((a, b) => a.start_ms - b.start_ms);
        const flowChain = agSpans.map((s) => PHASE_ICONS[s.track] || "·").join("→");
        const agDur = Math.max(0, ag.last_ms - ag.first_ms);
        const regime = agentRegimeFor(ag.agent_id, curtains);
        const regimeBadge = regime ? `<span class="daw-regime-pill">${esc(regime)}</span>` : "";

        const summaryRow = `
          <div class="wf-row wf-row-group">
            <div class="wf-col-name">
              <button type="button" class="daw-exp-btn" data-wf-toggle="${esc(ag.agent_id)}" aria-expanded="${isOpen ? "true" : "false"}" aria-label="Expand ${esc(ag.agent_id)} waterfall">${isOpen ? "▾" : "▸"}</button>
              <button type="button" class="daw-solo-btn ${soloAgentId === ag.agent_id ? "active" : ""}" data-daw-solo-agent="${esc(ag.agent_id)}" aria-pressed="${soloAgentId === ag.agent_id ? "true" : "false"}" title="Solo ${esc(ag.agent_id)}">S</button>
              <div class="wf-ag-meta">
                <div class="wf-ag-title-line"><strong>${esc(ag.agent_id)}</strong>${regimeBadge}</div>
                <span class="wf-flow-chain" title="Phase transitions">${esc(flowChain)}</span>
              </div>
            </div>
            <div class="wf-col-bar">
              <div class="daw-playhead-line" style="left:${playheadPct.toFixed(2)}%"></div>
              ${agSpans.map((sp) => renderPhaseSegHtml(sp, totalMs)).join("")}
            </div>
            <div class="wf-col-dur">${esc(fmtMs(agDur))}</div>
            <div class="wf-col-tok">${esc(fmtTok(ag.total_tokens))}</div>
          </div>
        `;

        const childRows = isOpen
          ? mergedChrono
              .map((sp, i) => {
                const isLast = i === mergedChrono.length - 1;
                const branchChar = isLast ? "└─" : "├─";
                const icon = PHASE_ICONS[sp.track] || "·";
                const isTr = sp.lane_kind === "transient";
                const dimCls = fileSpotlight.trim() && !spanMatchesSpotlight(sp) ? "is-dim" : "";
                return `
                  <div class="wf-row wf-row-child ${isTr ? "wf-row-transient" : ""} ${sp.span_id === selectedSpanId ? "selected" : ""} ${dimCls}">
                    <div class="wf-col-name wf-indent">
                      <span class="wf-branch-glyph" aria-hidden="true">${branchChar}</span>
                      <span aria-hidden="true">${icon}</span>
                      <button type="button" class="wf-label-btn" data-daw-span="${esc(sp.span_id)}" data-daw-frame="${esc(sp.frame_id || "")}" title="${esc(sp.label)}">${formatWaterfallChildHtml(sp)}</button>
                    </div>
                    <div class="wf-col-bar">
                      <div class="daw-playhead-line" style="left:${playheadPct.toFixed(2)}%"></div>
                      ${renderClipHtml(sp, totalMs, "daw-clip-compact", isTr ? { compactPool: true } : {})}
                    </div>
                    <div class="wf-col-dur">${esc(fmtMs(sp.duration_ms))}</div>
                    <div class="wf-col-tok">${sp.tokens ? esc(fmtTok(sp.tokens)) : "—"}</div>
                  </div>
                `;
              })
              .join("")
          : "";

        return summaryRow + childRows;
      })
      .join("");

    const orphanTransients = transients.filter((s) => (!s.target_agent_id || !agents.some((a) => a.agent_id === s.target_agent_id)) && spanMatchesSignal(s));
    const orphanHtml = orphanTransients.length
      ? `
        <div class="daw-pool-hdr"><strong>🔭 Standalone Transient Scouts &amp; Subagents</strong> <span class="badge">${orphanTransients.length}</span></div>
        ${orphanTransients
          .map(
            (sp) => `
          <div class="wf-row wf-row-child wf-row-transient ${sp.span_id === selectedSpanId ? "selected" : ""}">
            <div class="wf-col-name wf-indent">
              <span aria-hidden="true">${PHASE_ICONS[sp.track] || "🔭"}</span>
              <button type="button" class="wf-label-btn" data-daw-span="${esc(sp.span_id)}" data-daw-frame="${esc(sp.frame_id || "")}" title="${esc(sp.label)}">${formatWaterfallChildHtml(sp)}</button>
            </div>
            <div class="wf-col-bar">${renderClipHtml(sp, totalMs, "daw-clip-compact", { compactPool: true })}</div>
            <div class="wf-col-dur">${esc(fmtMs(sp.duration_ms))}</div>
            <div class="wf-col-tok">${sp.tokens ? esc(fmtTok(sp.tokens)) : "—"}</div>
          </div>
        `
          )
          .join("")}
      `
      : "";

    return `
      <div class="daw-grid wf-grid" style="width:${widthPct}%;">
        <div class="wf-row wf-hdr-row">
          <div class="wf-col-name">AGENT / PHASE TRANSITION</div>
          <div class="wf-col-bar daw-ruler-ticks">${ticksHtml}</div>
          <div class="wf-col-dur">DUR</div>
          <div class="wf-col-tok">TOK</div>
        </div>
        <div class="wf-lanes-stack">
          ${buildSingleOverlayCurtainsHtml(curtains, totalMs)}
          ${agentSections}
          ${orphanHtml}
        </div>
      </div>
    `;
  }

  /**
   * Single Selected-Span Glowing Causal Bezier Arc:
   * Only renders ONE clean glowing curve when a transient `★` scout clip (or a causal edge) is selected,
   * connecting the source clip directly to its target agent's landing caret (zero spaghetti!).
   */
  function drawSelectedCausalArc() {
    const svg = canvasInner.querySelector("#daw-causal-arc-svg");
    const stack = canvasInner.querySelector(".daw-lanes-stack");
    if (!svg || !stack) return;
    svg.innerHTML = "";
    if (!selectedSpanId) return;

    const spans = timelineData?.spans || [];
    const sel = spans.find((s) => s.span_id === selectedSpanId);
    if (!sel || !sel.target_agent_id) return;

    const srcEl = stack.querySelector(`[data-daw-span="${CSS.escape(sel.span_id)}"]`);
    let tgtEl = stack.querySelector(`[data-daw-caret-from="${CSS.escape(sel.span_id)}"]`);
    if (!tgtEl) {
      tgtEl = stack.querySelector(`[data-daw-agent-row="${CSS.escape(sel.target_agent_id)}"] .daw-lane-track`);
    }
    if (!srcEl || !tgtEl) return;

    const stackRect = stack.getBoundingClientRect();
    const srcRect = srcEl.getBoundingClientRect();
    const tgtRect = tgtEl.getBoundingClientRect();
    if (stackRect.width <= 0 || stackRect.height <= 0) return;

    svg.setAttribute("viewBox", `0 0 ${stackRect.width.toFixed(1)} ${stackRect.height.toFixed(1)}`);
    svg.setAttribute("width", String(Math.round(stackRect.width)));
    svg.setAttribute("height", String(Math.round(stackRect.height)));

    const x1 = srcRect.left - stackRect.left + srcRect.width * 0.5;
    const y1 = srcRect.top - stackRect.top + 2;
    const x2 = tgtEl.classList.contains("daw-causal-caret")
      ? tgtRect.left - stackRect.left + tgtRect.width * 0.5
      : tgtRect.left - stackRect.left + Math.min(tgtRect.width * 0.5, Math.max(24, x1 - (tgtRect.left - stackRect.left)));
    const y2 = tgtEl.classList.contains("daw-causal-caret")
      ? tgtRect.bottom - stackRect.top + 1
      : tgtRect.top - stackRect.top + tgtRect.height * 0.5;

    const dy = Math.abs(y2 - y1);
    const bend = Math.max(36, Math.min(140, dy * 0.55));
    const cx1 = x1;
    const cy1 = y1 > y2 ? y1 - bend : y1 + bend;
    const cx2 = x2;
    const cy2 = y1 > y2 ? y2 + bend * 0.65 : y2 - bend * 0.65;

    svg.innerHTML = `
      <path class="daw-causal-arc-glow" d="M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${cx1.toFixed(1)} ${cy1.toFixed(1)}, ${cx2.toFixed(1)} ${cy2.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}" />
      <path class="daw-causal-arc-path" d="M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${cx1.toFixed(1)} ${cy1.toFixed(1)}, ${cx2.toFixed(1)} ${cy2.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}" />
      <circle class="daw-causal-arc-dot" cx="${x1.toFixed(1)}" cy="${y1.toFixed(1)}" r="3.5" />
      <circle class="daw-causal-arc-end" cx="${x2.toFixed(1)}" cy="${y2.toFixed(1)}" r="4.5" />
    `;
  }

  function renderCanvas() {
    renderCounterStrip();
    renderPreviewBadge();
    renderLivePulse();
    renderLensPatchBar();

    const baseSpans = timelineData?.spans || [];
    const baseTotalMs = Number(timelineData?.total_ms || 0);
    const spans = [...baseSpans];
    let totalMs = Math.max(250, baseTotalMs);
    const agents = [...(timelineData?.agents || [])];

    // Overlay real-time in-flight SSE spans directly onto the canvas (even at Turn 1 with 0 completed spans!)
    if (!previewMode && liveActiveSpans.size > 0) {
      const nowMsWall = Date.now();
      for (const live of liveActiveSpans.values()) {
        if (spans.some((s) => s.span_id === live.span_id)) continue;
        const startMs = Number.isFinite(Number(live.start_ms)) ? Number(live.start_ms) : baseTotalMs;
        const durMs = Math.max(120, nowMsWall - Number(live.startedAt || nowMsWall));
        const endMs = startMs + durMs;
        if (endMs > totalMs) totalMs = endMs;
        const liveSpan = {
          span_id: live.span_id,
          frame_id: null,
          track: live.track || "think",
          kind: "live_inflight",
          label: live.label || "streaming…",
          start_ms: startMs,
          end_ms: endMs,
          duration_ms: durMs,
          status: "ok",
          tokens: 0,
          agent_id: live.agent_id || "main",
          lane_kind: live.lane_kind || "agent",
          signal_level: "info",
          touched_files: [],
          attributes: { live_inflight: true },
          is_live: true,
        };
        spans.push(liveSpan);
        if (liveSpan.lane_kind === "agent" && !agents.some((a) => a.agent_id === liveSpan.agent_id)) {
          agents.push({
            agent_id: liveSpan.agent_id,
            span_count: 1,
            total_tokens: 0,
            first_ms: startMs,
            last_ms: endMs,
            peak_p_loop: 0,
            has_warn: false,
            has_error: false,
            touched_files: [],
          });
        }
      }
    }

    const transients = spans.filter((s) => s.lane_kind === "transient");
    const curtains = timelineData?.curtains || [];
    const causalEdges = timelineData?.causal_edges || [];
    const tStats = timelineData?.transient_stats || { total_count: transients.length, hit_count: 0, peak_concurrent: 0 };
    lastStaleMap = computeStaleThinkWindows(spans, curtains);

    summaryMeta.textContent = `${agents.length} agent(s) · ${tStats.total_count} transient (${tStats.hit_count}★, peak ${tStats.peak_concurrent}) · ${fmtMs(totalMs)}`;

    if (!spans.length) {
      canvasInner.innerHTML = `<div class="muted-label" style="padding:18px;">No spans recorded yet. Send a prompt, run a Swarm or <strong>🔭 Scout</strong>, or click <strong>🧪 10×40 Preview</strong> to explore both views.</div>`;
      playheadBadge.textContent = liveActiveSpans.size ? "Streaming…" : "Empty";
      return;
    }

    const tickCount = viewMode === "waterfall" ? 3 : 6;
    const ticksHtml = Array.from({ length: tickCount + 1 }, (_, i) => {
      const pct = (i / tickCount) * 100;
      const t = (totalMs * i) / tickCount;
      return `<span class="daw-tick" style="left:${pct.toFixed(1)}%">${esc(fmtMs(t))}</span>`;
    }).join("");

    const selSpan = spans.find((s) => s.span_id === selectedSpanId) || spans[spans.length - 1];
    const playheadPct = selSpan ? Math.min(100, Math.max(0, (selSpan.start_ms / totalMs) * 100)) : 100;
    if (selSpan) {
      playheadBadge.textContent = `${selSpan.agent_id} · ${selSpan.track.toUpperCase()} @ ${fmtMs(selSpan.start_ms)}`;
    }

    canvasInner.innerHTML =
      viewMode === "waterfall"
        ? renderAgentWaterfallView(spans, totalMs, agents, transients, curtains, playheadPct, ticksHtml)
        : renderTrackGroupsView(spans, totalMs, agents, transients, curtains, causalEdges, playheadPct, ticksHtml);

    if (viewMode === "tracks") {
      requestAnimationFrame(drawSelectedCausalArc);
    }

    // Wire expand/collapse, solo, ★ hit cycling, pool toggle & span click selection
    canvasInner.querySelectorAll("[data-daw-expand-agent]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const aid = btn.dataset.dawExpandAgent;
        if (expandedAgents.has(aid)) expandedAgents.delete(aid);
        else expandedAgents.add(aid);
        renderCanvas();
      });
    });
    canvasInner.querySelectorAll("[data-wf-toggle]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const aid = btn.dataset.wfToggle;
        if (expandedWaterfallAgents.has(aid)) expandedWaterfallAgents.delete(aid);
        else expandedWaterfallAgents.add(aid);
        renderCanvas();
      });
    });
    canvasInner.querySelectorAll("[data-daw-solo-agent]").forEach((btn) => {
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        const aid = btn.dataset.dawSoloAgent;
        soloAgentId = soloAgentId === aid ? null : aid;
        renderSoloPill();
        renderCanvas();
      });
    });
    canvasInner.querySelectorAll("[data-daw-cycle-hits]").forEach((btn) => {
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        const aid = btn.dataset.dawCycleHits;
        const hits = (timelineData?.causal_edges || []).filter((e) => e.to_agent_id === aid);
        if (!hits.length) return;
        const idx = causalCycleIdx.get(aid) || 0;
        const chosen = hits[idx % hits.length];
        causalCycleIdx.set(aid, idx + 1);
        selectedSpanId = chosen.from_span_id;
        activeSubTab = "span";
        syncInspectorTabButtons();
        renderCanvas();
        renderInspector();
      });
    });
    canvasInner.querySelector("#daw-toggle-pool")?.addEventListener("click", () => {
      transientPoolCollapsed = !transientPoolCollapsed;
      renderCanvas();
    });
    canvasInner.querySelectorAll("[data-daw-span]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        selectedSpanId = btn.dataset.dawSpan;
        const fid = btn.dataset.dawFrame || null;
        const sp = (timelineData?.spans || []).find((s) => s.span_id === selectedSpanId);
        if (sp && (sp.lane_kind === "transient" || sp.track === "tools" || sp.kind === "hotswap")) {
          activeSubTab = "span";
          syncInspectorTabButtons();
        }
        renderCanvas();
        if (fid) {
          await loadFrame(fid);
        } else {
          renderInspector();
        }
      });
    });
  }

  function syncInspectorTabButtons() {
    container.querySelectorAll("[data-daw-itab]").forEach((b) => {
      const on = b.dataset.dawItab === activeSubTab;
      b.classList.toggle("active", on);
      b.setAttribute("aria-selected", on ? "true" : "false");
    });
  }

  function renderInspector() {
    const spans = timelineData?.spans || [];
    const selSpan = spans.find((s) => s.span_id === selectedSpanId) || null;
    const frame = inspectedFrame;

    if (frame) {
      const oid = frame.world_inputs?.git_tree_oid ? ` · git ${frame.world_inputs.git_tree_oid.slice(0, 7)}` : "";
      inspectorMeta.innerHTML = `
        <span class="badge badge-warn">Turn ${Number(frame.turn_index) + 1}</span>
        <span class="muted-label">bus rev ${esc(frame.world_inputs?.bus_revision ?? "—")}${esc(oid)}</span>
        <button type="button" class="btn btn-xs" id="daw-btn-return-live">Return to Live</button>
      `;
      inspectorMeta.querySelector("#daw-btn-return-live")?.addEventListener("click", () => {
        inspectedFrame = null;
        selectedFrameId = null;
        selectedSpanId = null;
        notifyBanner();
        renderCanvas();
        renderInspector();
      });
    } else if (selSpan) {
      const causalTxt = selSpan.target_agent_id ? ` → ${selSpan.target_agent_id}` : "";
      inspectorMeta.innerHTML = `
        <span class="badge">${esc(selSpan.agent_id)}${esc(causalTxt)}</span>
        <span class="badge">${esc(selSpan.track.toUpperCase())}</span>
        <span class="muted-label">${esc(fmtMs(selSpan.duration_ms))}</span>
      `;
    } else {
      inspectorMeta.innerHTML = `<span class="muted-label">Click any clip on Track Groups or Waterfall to inspect state</span>`;
    }

    if (activeSubTab === "context") {
      if (!frame) {
        inspectorBody.innerHTML = `<div class="muted-label">Select a turn clip (or click 🔍 Inspect on a chat bubble) to inspect the exact KV Context Bus and live drift diff at Turn K.</div>`;
        return;
      }
      const drifts = frame.drift?.bricks || [];
      if (!drifts.length) {
        inspectorBody.innerHTML = `<div class="muted-label">No non-T0 workspace bricks were mounted during Turn ${Number(frame.turn_index) + 1}.</div>`;
        return;
      }
      inspectorBody.innerHTML = `
        <div class="daw-drift-list">
          ${drifts
            .map((d) => {
              const badges = (d.statuses || [])
                .map((st) => {
                  const cls = st === "unchanged" ? "badge-emerald" : st === "modified_on_disk" ? "badge-warn" : "badge-danger";
                  const lbl =
                    st === "modified_on_disk"
                      ? "⚠ modified since T_k"
                      : st === "evicted_from_bus"
                      ? "👻 evicted since T_k"
                      : st === "tier_changed"
                      ? `tier ${d.tier_then}→${d.tier_now}`
                      : st;
                  return `<span class="badge ${cls}">${esc(lbl)}</span>`;
                })
                .join("");
              const diffBlock = d.diff_preview
                ? `<details class="daw-diff-details"><summary>View disk diff (T${Number(frame.turn_index) + 1} → live)</summary><pre class="daw-pre" tabindex="0">${esc(d.diff_preview)}</pre></details>`
                : "";
              return `
                <div class="daw-drift-row">
                  <div class="daw-drift-top">
                    <span class="badge badge-${esc(d.tier_then || "T1")}">${esc(d.tier_then || "T1")}</span>
                    <strong>${esc(d.file || d.title)}</strong>
                    ${d.sliced_then ? `<span class="badge">AST sliced</span>` : ""}
                    <span class="muted-label">${fmtTok(d.tokens_then)}t</span>
                    <div class="daw-drift-badges">${badges}</div>
                  </div>
                  ${diffBlock}
                </div>
              `;
            })
            .join("")}
        </div>
      `;
      return;
    }

    if (activeSubTab === "w0") {
      if (!frame) {
        inspectorBody.innerHTML = `<div class="muted-label">Select a turn clip to inspect the exact W0 Working Memory before/after diff.</div>`;
        return;
      }
      const td = frame.drift?.w0_turn_diff || {};
      const ld = frame.drift?.w0_live_diff || {};
      const renderDiff = (title, diff) => `
        <div class="daw-w0-card">
          <div class="section-hdr"><span>${esc(title)}</span><span class="badge">rev ${esc(diff.before_rev ?? 0)} → ${esc(diff.after_rev ?? 0)}</span></div>
          ${
            !diff.changed
              ? `<div class="muted-label">No W0 changes.</div>`
              : `
                ${(diff.added || []).map((it) => `<div class="daw-w0-add">+ [${esc(it.id)}] (${esc(it.section)}) ${esc(it.text)}</div>`).join("")}
                ${(diff.updated || []).map((it) => `<div class="daw-w0-upd">~ [${esc(it.id)}] ${esc(it.before)} → ${esc(it.after)}</div>`).join("")}
                ${(diff.removed || []).map((it) => `<div class="daw-w0-rem">- [${esc(it.id)}] ${esc(it.text)}</div>`).join("")}
              `
          }
        </div>
      `;
      const afterMd = frame.world_inputs?.w0_after?.markdown || "";
      inspectorBody.innerHTML = `
        ${renderDiff(`Turn ${Number(frame.turn_index) + 1} W0 Delta`, td)}
        ${renderDiff(`Drift Since Turn ${Number(frame.turn_index) + 1} → Live`, ld)}
        ${afterMd ? `<details class="daw-diff-details" open><summary>Frozen W0 Markdown @ Turn ${Number(frame.turn_index) + 1}</summary><pre class="daw-pre" tabindex="0">${esc(afterMd)}</pre></details>` : ""}
      `;
      return;
    }

    if (activeSubTab === "span") {
      if (selSpan && selSpan.lane_kind === "transient") {
        const a = selSpan.attributes || {};
        const files = a.scout_files || a.files || selSpan.touched_files || [];
        const bodyTxt = a.finding || a.output || "";
        const w0Fact = a.suggested_w0_fact || `[${selSpan.label}] ${bodyTxt.slice(0, 240)}`;
        inspectorBody.innerHTML = `
          <div class="daw-scout-card">
            <div class="section-hdr">
              <span>${esc(selSpan.label)}</span>
              <span class="badge badge-emerald">${esc(a.mode || selSpan.kind)} · ${esc(fmtMs(selSpan.duration_ms))}</span>
            </div>
            ${selSpan.target_agent_id ? `<div class="muted-label"><strong>Causal Link:</strong> <code>${esc(selSpan.agent_id)}</code> ──▶ <code>${esc(selSpan.target_agent_id)}</code> @ ${esc(fmtMs(selSpan.end_ms))}</div>` : ""}
            <div class="muted-label"><strong>Task:</strong> ${esc(a.task || "")}</div>
            ${a.visible_files ? `<div class="muted-label"><strong>Main agent saw:</strong> ${esc((a.visible_files || []).join(", ") || "(none)")}</div>` : ""}
            <div class="muted-label"><strong>Transient lane inspected:</strong> ${esc(files.join(", ") || "(none)")}</div>
            <div class="daw-scout-actions">
              <button type="button" class="btn btn-xs btn-accent" id="daw-btn-inject-w0">💉 Inject Finding into W0</button>
              ${files.length ? `<button type="button" class="btn btn-xs" id="daw-btn-mount-scout-files">📦 Mount ${files.length} File(s)</button>` : ""}
              ${selSpan.target_agent_id ? `<button type="button" class="btn btn-xs" id="daw-btn-solo-target">S Solo ${esc(selSpan.target_agent_id)}</button>` : ""}
              <span id="daw-inject-feedback" class="muted-label" role="status" aria-live="polite"></span>
            </div>
            <pre class="daw-pre" tabindex="0">${esc(bodyTxt)}</pre>
            ${a.thinking ? `<details class="daw-diff-details"><summary>Transient &lt;think&gt; Splice Gutter (${a.thinking.length} chars)</summary>${renderSpliceGutterHtml(a.thinking, { curtains: timelineData?.curtains || [], span: selSpan })}</details>` : ""}
          </div>
        `;
        const fbEl = inspectorBody.querySelector("#daw-inject-feedback");
        inspectorBody.querySelector("#daw-btn-inject-w0")?.addEventListener("click", async () => {
          try {
            await sdk.memory.update([{ op: "add", section: "verified_facts", text: w0Fact }]);
            await sdk.refreshState();
            if (fbEl) fbEl.textContent = "✓ Injected finding into live W0 working memory.";
          } catch (err) {
            if (fbEl) fbEl.textContent = `Inject failed: ${err?.message || "unknown error"}`;
          }
        });
        inspectorBody.querySelector("#daw-btn-mount-scout-files")?.addEventListener("click", async () => {
          let mounted = 0;
          for (const fp of files) {
            try {
              await sdk.kv.mountFile(fp, "T1");
              mounted++;
            } catch {}
          }
          await sdk.refreshState();
          if (fbEl) fbEl.textContent = mounted ? `✓ Mounted ${mounted} file(s) onto T1.` : "Files not present in current workspace.";
        });
        inspectorBody.querySelector("#daw-btn-solo-target")?.addEventListener("click", () => {
          soloAgentId = selSpan.target_agent_id;
          renderSoloPill();
          renderCanvas();
        });
        return;
      }

      const parts = [];
      const curtains = timelineData?.curtains || [];
      if (selSpan) {
        const staleInfo = lastStaleMap.get(selSpan.span_id);
        const staleBox = staleInfo?.slices?.length
          ? `
            <div class="daw-stale-callout">
              <div><strong>Stale-Think Window:</strong> ${esc(fmtMs(staleInfo.totalStaleMs))} · <strong>~${esc(staleInfo.totalEstStaleTok)} est. stale tok [derived]</strong></div>
              ${staleInfo.slices
                .map(
                  (sl) =>
                    `<div class="muted-label">${esc(fmtMs(sl.start_ms))} → ${esc(fmtMs(sl.end_ms))} (${esc(sl.deliveryKind)}) · from ${esc(sl.fromLabels.join(", "))}</div>`
                )
                .join("")}
            </div>
          `
          : "";
        const spanThink = selSpan.attributes?.thinking ? String(selSpan.attributes.thinking) : "";
        const spanAttrsClean = { ...(selSpan.attributes || {}) };
        if (spanThink) delete spanAttrsClean.thinking;
        parts.push(`
          <div class="daw-w0-card">
            <div class="section-hdr"><span>[${esc(selSpan.agent_id)}] ${esc(selSpan.label)}</span><span class="badge">${esc(selSpan.track)} · ${esc(fmtMs(selSpan.duration_ms))}</span></div>
            ${selSpan.touched_files?.length ? `<div class="muted-label"><strong>Files:</strong> ${esc(selSpan.touched_files.join(", "))}</div>` : ""}
            ${staleBox}
            ${spanThink ? `<details class="daw-diff-details" open><summary>Span &lt;think&gt; Splice Gutter (${spanThink.split(/\r?\n/).length} lines)</summary>${renderSpliceGutterHtml(spanThink, { staleInfo, curtains, span: selSpan })}</details>` : ""}
            <pre class="daw-pre" tabindex="0">${esc(JSON.stringify(spanAttrsClean, null, 2))}</pre>
          </div>
        `);
      }
      if (frame) {
        const thinkTxt = frame.thinking_text || "";
        const tevs = frame.exec_trace?.tool_events || frame.receipt?.tool_events || frame.receipt?.tool_calls || [];
        const activeThinkSpan =
          (selSpan && selSpan.track === "think" ? selSpan : null) ||
          (timelineData?.spans || []).find((s) => s.frame_id === frame.frame_id && s.track === "think") ||
          null;
        const frameStale = activeThinkSpan ? lastStaleMap.get(activeThinkSpan.span_id) : null;
        parts.push(`
          <details class="daw-diff-details" ${thinkTxt ? "open" : ""}>
            <summary>Archived &lt;think&gt; Splice Gutter (${thinkTxt ? `${thinkTxt.length} chars` : "none captured"})</summary>
            ${renderSpliceGutterHtml(thinkTxt, { staleInfo: frameStale, curtains, span: activeThinkSpan })}
          </details>
        `);
        if (tevs.length) {
          parts.push(`
            <details class="daw-diff-details" open>
              <summary>Tool Call Waterfall (${tevs.length} calls)</summary>
              <pre class="daw-pre" tabindex="0">${esc(JSON.stringify(tevs, null, 2))}</pre>
            </details>
          `);
        }
      }
      inspectorBody.innerHTML = parts.join("") || `<div class="muted-label">Click any clip on Track Groups or Agent Waterfall to inspect its full OTel span, tool output, or archived &lt;think&gt; trace.</div>`;
      return;
    }

    if (activeSubTab === "harness") {
      const st = sdk.getState();
      const rp = st?.runtimeParams || {};
      const activeLoop = String(
        (typeof rp.loop_detector_profile === "object" && rp.loop_detector_profile
          ? rp.loop_detector_profile.configured
          : rp.loop_detector_profile) || "auto"
      );
      const targetTurn = frame ? Number(frame.turn_index) : Math.max(0, (timelineData?.frames?.length || 1) - 1);
      const profiles = ["auto", "pooled_multilang", "python", "js-ts", "rust"];
      inspectorBody.innerHTML = `
        <form id="daw-harness-form" class="daw-harness-form">
          <div class="muted-label">Fork an isolated shared-VRAM branch hydrated from <strong>Turn ${targetTurn}'s exact historical state</strong> (per-thread overrides never clobber the parent thread):</div>
          <div class="daw-harness-grid">
            <label>DPO Scale
              <input id="dh-dpo" type="number" step="0.05" min="0" max="0.60" class="input-compact" value="${esc(rp.dpo_scale ?? 0.35)}" />
            </label>
            <label>Loop Profile
              <select id="dh-loop" class="select-compact">
                ${profiles.map((p) => `<option value="${esc(p)}" ${p === activeLoop ? "selected" : ""}>${esc(p)}</option>`).join("")}
              </select>
            </label>
            <label>+Mount Extra Bricks (paths, comma-separated)
              <input id="dh-extra" type="text" class="input-compact" placeholder="e.g. core/auth_engine.py" />
            </label>
            <label>-Drop Bricks (paths/ids, comma-separated)
              <input id="dh-drop" type="text" class="input-compact" placeholder="e.g. noisy_file.py" />
            </label>
            <label style="grid-column: 1 / -1;">Inject W0 Harness Fact / Steering Constraint
              <input id="dh-w0" type="text" class="input-compact" placeholder="e.g. Never mutate Slot #04 without running unit tests first" />
            </label>
          </div>
          <div class="daw-scout-actions">
            <button type="submit" class="btn btn-xs btn-accent" data-fork-action="prepare">⑂ Fork Branch &amp; Prefill Replay</button>
            <button type="button" class="btn btn-xs" id="dh-fork-and-run">▶ Fork &amp; Re-Run Turn ${targetTurn + 1}</button>
            <span id="dh-feedback" class="muted-label" role="status" aria-live="polite"></span>
          </div>
        </form>
      `;

      const runHarnessFork = async (autoSend) => {
        const fbEl = inspectorBody.querySelector("#dh-feedback");
        const extra = (inspectorBody.querySelector("#dh-extra")?.value || "")
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean);
        const drop = (inspectorBody.querySelector("#dh-drop")?.value || "")
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean);
        const overrides = {
          dpo_scale: Number(inspectorBody.querySelector("#dh-dpo")?.value || 0.35),
          loop_detector_profile: inspectorBody.querySelector("#dh-loop")?.value || "auto",
          extra_bricks: extra,
          drop_bricks: drop,
          w0_note: (inspectorBody.querySelector("#dh-w0")?.value || "").trim(),
        };
        const tid = sdk.getState()?.activeThreadId || null;
        const forkRes = await sdk.chat.fork(tid, `Harness Replay @T${targetTurn}`, {
          turnIndex: targetTurn,
          harnessOverrides: overrides,
        });
        const replayPrompt = String(forkRes?.thread?.replay_prompt || forkRes?.replay_prompt || "").trim();
        inspectedFrame = null;
        selectedFrameId = null;
        previewMode = null;
        notifyBanner();
        await sdk.refreshState();
        await refresh();
        const chatInput = document.getElementById("chat-input");
        if (chatInput && replayPrompt) {
          chatInput.value = replayPrompt;
          chatInput.focus();
          if (autoSend) {
            document.getElementById("btn-send-chat")?.click();
          }
        }
        if (fbEl) fbEl.textContent = replayPrompt ? "✓ Forked & prefilled Turn replay prompt." : "✓ Forked historical branch cleanly.";
      };

      inspectorBody.querySelector("#daw-harness-form")?.addEventListener("submit", async (ev) => {
        ev.preventDefault();
        await runHarnessFork(false);
      });
      inspectorBody.querySelector("#dh-fork-and-run")?.addEventListener("click", async () => {
        await runHarnessFork(true);
      });
    }
  }

  function scheduleLiveRefresh(delayMs = 180) {
    if (previewMode) return;
    if (refreshTimer) clearTimeout(refreshTimer);
    refreshTimer = setTimeout(() => {
      refreshTimer = null;
      refresh();
    }, delayMs);
  }

  async function refresh() {
    if (loading || previewMode) return;
    loading = true;
    try {
      const tid = sdk.getState()?.activeThreadId || null;
      lastActiveThreadId = tid;
      timelineData = await sdk.timeline.get(tid);
      // Hydrate any server-tracked in-flight spans (e.g. if user opened Timeline mid-stream!)
      if (Array.isArray(timelineData?.live_spans)) {
        const serverLiveIds = new Set();
        for (const ls of timelineData.live_spans) {
          if (!ls?.span_id) continue;
          serverLiveIds.add(ls.span_id);
          if (!liveActiveSpans.has(ls.span_id)) {
            liveActiveSpans.set(ls.span_id, {
              span_id: ls.span_id,
              agent_id: ls.agent_id || "main",
              lane_kind: ls.lane_kind || "agent",
              track: ls.track || "think",
              label: ls.label || "streaming…",
              start_ms: Number(ls.start_ms || 0),
              startedAt: Date.now() - Number(ls.elapsed_ms || 0),
            });
          }
        }
        // Prune stale local non-swarm live spans that finished while offline
        for (const k of [...liveActiveSpans.keys()]) {
          if (!k.startsWith("swarm_") && !serverLiveIds.has(k)) {
            liveActiveSpans.delete(k);
          }
        }
        ensureLiveTickTimer();
      }
      renderSoloPill();
      renderCanvas();
      if (selectedFrameId) {
        const stillExists = (timelineData?.frames || []).some((f) => f.frame_id === selectedFrameId);
        if (stillExists) {
          await loadFrame(selectedFrameId);
        } else {
          inspectedFrame = null;
          selectedFrameId = null;
          notifyBanner();
          renderInspector();
        }
      } else {
        renderInspector();
      }
    } catch {
      // keep existing UI cleanly on transient poll errors
    } finally {
      loading = false;
    }
  }

  // View Mode Switcher (`🎞 Track Groups` vs `📊 Agent Waterfall`)
  container.querySelectorAll("[data-daw-view]").forEach((btn) => {
    btn.addEventListener("click", () => {
      viewMode = btn.dataset.dawView || "tracks";
      container.querySelectorAll("[data-daw-view]").forEach((b) => {
        const on = b === btn;
        b.classList.toggle("active", on);
        b.setAttribute("aria-selected", on ? "true" : "false");
      });
      renderCanvas();
    });
  });

  // Signal filter chips (`All` | `★ Hits Only` | `⚠ Warn / Err`)
  container.querySelectorAll("[data-daw-sig]").forEach((btn) => {
    btn.addEventListener("click", () => {
      signalFilter = btn.dataset.dawSig || "all";
      container.querySelectorAll("[data-daw-sig]").forEach((b) => {
        const on = b === btn;
        b.classList.toggle("active", on);
        b.setAttribute("aria-pressed", on ? "true" : "false");
      });
      renderCanvas();
    });
  });

  // Brick/File Spotlight filter
  container.querySelector("#daw-file-spotlight")?.addEventListener("input", (ev) => {
    fileSpotlight = ev.target.value || "";
    renderCanvas();
  });

  // Zoom controls
  container.querySelectorAll("[data-daw-zoom]").forEach((btn) => {
    btn.addEventListener("click", () => {
      zoomFactor = Number(btn.dataset.dawZoom || 1);
      container.querySelectorAll("[data-daw-zoom]").forEach((b) => b.classList.toggle("active", b === btn));
      renderCanvas();
    });
  });

  container.querySelectorAll("[data-daw-itab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeSubTab = btn.dataset.dawItab;
      syncInspectorTabButtons();
      renderInspector();
    });
  });

  container.querySelector("#daw-btn-refresh")?.addEventListener("click", () => {
    previewMode = null;
    refresh();
  });

  focusBtn?.addEventListener("click", () => {
    const next = !document.body.classList.contains("timeline-focus-mode");
    document.body.classList.toggle("timeline-focus-mode", next);
    window.dispatchEvent(new CustomEvent("kvlink:timeline-focus-changed", { detail: { active: next } }));
    syncFocusBtnUi();
    // Re-render canvas after layout transitions so pixel-aware transient pool repacks for wider viewport!
    requestAnimationFrame(() => renderCanvas());
  });

  container.querySelector("#daw-btn-simload")?.addEventListener("click", async () => {
    try {
      const tid = sdk.getState()?.activeThreadId || null;
      timelineData = await sdk.timeline.simulateLoad({ nAgents: 10, nTransient: 40, threadId: tid });
      previewMode = "synthetic";
      expandedAgents.clear();
      selectedSpanId = "sp_sim_tr_01";
      activeSubTab = "span";
      syncInspectorTabButtons();
      renderSoloPill();
      renderCanvas();
      renderInspector();
    } catch {}
  });

  container.querySelector("#daw-btn-kvfr")?.addEventListener("click", () => {
    kvfrDrawer.classList.toggle("hidden");
    scoutDrawer.classList.add("hidden");
  });
  container.querySelector("#daw-kvfr-close")?.addEventListener("click", () => {
    kvfrDrawer.classList.add("hidden");
  });
  container.querySelector("#daw-kvfr-load")?.addEventListener("click", async () => {
    const p = (container.querySelector("#daw-kvfr-path")?.value || "").trim();
    const raw = (container.querySelector("#daw-kvfr-jsonl")?.value || "").trim();
    kvfrStatus.textContent = "Loading KVFR-v1 trace…";
    try {
      const res = await sdk.timeline.importKvfr({ path: p, jsonl: raw });
      timelineData = res;
      previewMode = "kvfr_v1";
      selectedSpanId = res?.spans?.[0]?.span_id || null;
      activeSubTab = "span";
      syncInspectorTabButtons();
      kvfrStatus.textContent = `Loaded ${res?.spans?.length || 0} KVFR-v1 event(s).`;
      renderSoloPill();
      renderCanvas();
      renderInspector();
    } catch (err) {
      kvfrStatus.textContent = `KVFR-v1 error: ${err?.message || "Invalid trace"}`;
    }
  });

  container.querySelector("#daw-btn-scout")?.addEventListener("click", () => {
    scoutDrawer.classList.toggle("hidden");
    kvfrDrawer.classList.add("hidden");
  });
  container.querySelector("#daw-scout-cancel")?.addEventListener("click", () => {
    scoutDrawer.classList.add("hidden");
  });
  container.querySelector("#daw-scout-submit")?.addEventListener("click", async () => {
    if (scoutRunning) return;
    scoutRunning = true;
    previewMode = null;
    scoutStatus.textContent = "Running transient Blind-Spot Scout across unmounted files…";
    try {
      const task = container.querySelector("#daw-scout-task")?.value || "";
      const paths = (container.querySelector("#daw-scout-paths")?.value || "")
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      const res = await sdk.scouts.runBlindspot({ task, scoutPaths: paths });
      scoutStatus.textContent = res.summary || "Scout complete.";
      selectedSpanId = res?.span?.span_id || null;
      activeSubTab = "span";
      syncInspectorTabButtons();
      // Auto-collapse drawer once scout finishes so the new clip, Bezier arc & Inspector finding are immediately visible!
      scoutDrawer.classList.add("hidden");
      await sdk.refreshState();
      await refresh();
    } catch (err) {
      scoutStatus.textContent = `Scout error: ${err?.message || "Scout failed"}`;
    } finally {
      scoutRunning = false;
    }
  });

  // Live SSE Subscriptions so Timeline v2 streams real-time runs without manual refresh!
  const unsubEvents = [];
  if (typeof sdk.onEvent === "function") {
    unsubEvents.push(
      sdk.onEvent("timeline_span_start", (ev) => {
        if (!ev?.span_id) return;
        const baseStart =
          ev.start_ms != null
            ? Number(ev.start_ms)
            : ev.rel_start_ms != null
              ? Number(timelineData?.total_ms || 0) + Number(ev.rel_start_ms)
              : Number(timelineData?.total_ms || 0);
        liveActiveSpans.set(ev.span_id, {
          span_id: ev.span_id,
          agent_id: ev.agent_id || "main",
          lane_kind: ev.lane_kind || "agent",
          track: ev.track || "think",
          label: ev.label || "running…",
          start_ms: baseStart,
          startedAt: Date.now(),
        });
        ensureLiveTickTimer();
        renderLivePulse();
        if (!previewMode) renderCanvas();
      }),
      sdk.onEvent("timeline_span_end", (ev) => {
        if (ev?.span_id) liveActiveSpans.delete(ev.span_id);
        if (ev?.live_span_id) liveActiveSpans.delete(ev.live_span_id);
        ensureLiveTickTimer();
        renderLivePulse();
        scheduleLiveRefresh(150);
      }),
      sdk.onEvent("swarm_lane_tick", (ev) => {
        if (!ev?.lane_id) return;
        const key = `swarm_${ev.lane_id}`;
        if (ev.phase === "done" || ev.phase === "error") {
          liveActiveSpans.delete(key);
          ensureLiveTickTimer();
          scheduleLiveRefresh(200);
        } else {
          liveActiveSpans.set(key, {
            span_id: key,
            agent_id: ev.label || ev.lane_id,
            lane_kind: "agent",
            track: ev.phase === "decode" ? "think" : "kv_bus",
            label: `${ev.label || ev.lane_id} · ${ev.phase}`,
            start_ms: Number(timelineData?.total_ms || 0),
            startedAt: Date.now(),
          });
          ensureLiveTickTimer();
        }
        renderLivePulse();
        if (!previewMode) renderCanvas();
      }),
      sdk.onEvent("sigkv_hotswap", () => scheduleLiveRefresh(120)),
      sdk.onEvent("kv_offload", () => scheduleLiveRefresh(180)),
      sdk.onEvent("kv_evict", () => scheduleLiveRefresh(180))
    );
  }
  const unsubState = typeof sdk.subscribe === "function"
    ? sdk.subscribe((st) => {
        renderCounterStrip();
        if (st?.activeThreadId && st.activeThreadId !== lastActiveThreadId) {
          lastActiveThreadId = st.activeThreadId;
          if (!previewMode) {
            selectedSpanId = null;
            selectedFrameId = null;
            inspectedFrame = null;
            scheduleLiveRefresh(120);
          }
        }
      })
    : () => {};

  const onInspectTurn = async (ev) => {
    const fid = ev?.detail?.frameId;
    if (!fid) return;
    previewMode = null;
    selectedFrameId = fid;
    selectedSpanId = null;
    activeSubTab = ev?.detail?.tab || "context";
    syncInspectorTabButtons();
    await refresh();
    await loadFrame(fid);
  };
  const onReturnLive = () => {
    inspectedFrame = null;
    selectedFrameId = null;
    selectedSpanId = null;
    notifyBanner();
    renderCanvas();
    renderInspector();
  };
  const onFocusChanged = () => {
    syncFocusBtnUi();
    requestAnimationFrame(() => renderCanvas());
  };
  const onResize = () => {
    if (viewMode === "tracks" && selectedSpanId) {
      requestAnimationFrame(drawSelectedCausalArc);
    }
  };
  window.addEventListener("kvlink:inspect-turn", onInspectTurn);
  window.addEventListener("kvlink:timetravel-return-live", onReturnLive);
  window.addEventListener("kvlink:timeline-focus-changed", onFocusChanged);
  window.addEventListener("resize", onResize);

  syncFocusBtnUi();
  refresh();

  return {
    refresh,
    destroy() {
      if (refreshTimer) clearTimeout(refreshTimer);
      if (liveTickTimer) clearInterval(liveTickTimer);
      if (document.body.classList.contains("timeline-focus-mode")) {
        document.body.classList.remove("timeline-focus-mode");
        window.dispatchEvent(new CustomEvent("kvlink:timeline-focus-changed", { detail: { active: false } }));
      }
      unsubEvents.forEach((fn) => {
        try {
          fn();
        } catch {}
      });
      try {
        unsubState();
      } catch {}
      window.removeEventListener("kvlink:inspect-turn", onInspectTurn);
      window.removeEventListener("kvlink:timetravel-return-live", onReturnLive);
      window.removeEventListener("kvlink:timeline-focus-changed", onFocusChanged);
      window.removeEventListener("resize", onResize);
    },
  };
}

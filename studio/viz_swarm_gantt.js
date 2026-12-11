/**
 * KVLink Studio — Split Swarm Live Parallel Gantt Swimlane Strip (Wave 3 · Item #6)
 *
 * Renders a compact, theme-aware horizontal Gantt swimlane strip above `#swarm-grid`
 * tracking live `swarm_lane_tick` SSE transitions:
 *   queued -> patch (warn) -> link (accent) -> ttft (muted) -> decode (chart-dec) -> done | error
 *
 * Features:
 *  - Exact monotonic relative timestamps (`t_start_ms`, `t_patch_end_ms`, `t_mount_end_ms`, `t_ttft_ms`, `t_done_ms`)
 *  - Live ticking edge cursor while any lane is actively executing
 *  - Header metrics: wave elapsed (s), parallel lane count, tokens reused vs recomputed
 *  - Automatic >1.5x median straggler detection & visual highlight badge + threshold marker
 *  - Collapsible toggle & clean idle placeholder; strict XSS escaping (`escapeHtml`)
 */

const STRAGGLER_RATIO = 1.5;
const ACTIVE_PHASES = new Set(["queued", "patch", "link", "ttft", "decode"]);

export function escapeHtml(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function fmtElapsedSec(ms) {
  const v = Math.max(0, Number(ms || 0));
  if (v < 1000) return `${(v / 1000).toFixed(2)}s`;
  if (v < 10_000) return `${(v / 1000).toFixed(2)}s`;
  return `${(v / 1000).toFixed(1)}s`;
}

function fmtMsCompact(ms) {
  const v = Math.max(0, Number(ms || 0));
  if (v < 10) return `${v.toFixed(2)}ms`;
  if (v < 1000) return `${Math.round(v)}ms`;
  return `${(v / 1000).toFixed(2)}s`;
}

function fmtTokCompact(n) {
  const v = Math.max(0, Number(n || 0));
  if (v >= 1_000_000) return `${(v / 1_000_000).toFixed(2)}M`;
  if (v >= 1_000) return `${(v / 1_000).toFixed(1)}k`;
  return `${Math.round(v)}`;
}

function medianOf(nums) {
  if (!nums.length) return 0;
  const sorted = [...nums].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

/**
 * Compute derived swimlane metrics, median duration, straggler flags, and segment geometry.
 */
export function computeGanttMetrics(gantt, liveElapsedOverrideMs = null) {
  const lanes = Array.isArray(gantt?.lanes) ? gantt.lanes : [];
  let maxMs = Math.max(
    Number(gantt?.wall_ms || 0),
    Number(gantt?.elapsed_ms || 0),
    liveElapsedOverrideMs !== null ? Number(liveElapsedOverrideMs) : 0,
  );

  for (const ln of lanes) {
    for (const k of ["t_start_ms", "t_patch_end_ms", "t_mount_end_ms", "t_ttft_ms", "t_done_ms", "t_now_ms"]) {
      const v = ln[k];
      if (v !== null && v !== undefined && Number(v) > maxMs) {
        maxMs = Number(v);
      }
    }
  }

  const isRunning = gantt?.status === "running" || lanes.some((ln) => ACTIVE_PHASES.has(String(ln.phase || "")));
  const scaleMaxMs = Math.max(maxMs, isRunning ? 100 : 10, 1);

  const activeDurs = [];
  const laneDurs = new Map();
  for (const ln of lanes) {
    const start = Math.max(0, Number(ln.t_start_ms || 0));
    const phase = String(ln.phase || "queued");
    let dur = 0;
    if (ln.t_done_ms !== null && ln.t_done_ms !== undefined) {
      dur = Math.max(0, Number(ln.t_done_ms) - start);
    } else if (phase !== "queued") {
      const endRef = Math.max(maxMs, Number(ln.t_now_ms || start));
      dur = Math.max(0, endRef - start);
    }
    laneDurs.set(ln.lane_id, dur);
    if (phase !== "queued" || (ln.t_done_ms !== null && ln.t_done_ms !== undefined)) {
      activeDurs.push(dur);
    }
  }

  const computedMedian = activeDurs.length ? medianOf(activeDurs) : 0;
  const medianMs = computedMedian > 0 ? computedMedian : Number(gantt?.median_duration_ms || 0);

  let stragglerCount = 0;
  let totalReused = 0;
  let totalRecomputed = 0;
  let totalGenerated = 0;

  const computedLanes = lanes.map((ln) => {
    const phase = String(ln.phase || "queued");
    const tStart = Math.max(0, Number(ln.t_start_ms || 0));
    const tEndActive = ln.t_done_ms !== null && ln.t_done_ms !== undefined
      ? Math.max(tStart, Number(ln.t_done_ms))
      : phase === "queued"
        ? tStart
        : Math.max(tStart, maxMs, Number(ln.t_now_ms || tStart));

    const durMs = laneDurs.get(ln.lane_id) ?? Math.max(0, tEndActive - tStart);
    const isStraggler = Boolean(
      ln.is_straggler ||
      (activeDurs.length >= 2 && medianMs > 0 && phase !== "queued" && durMs > STRAGGLER_RATIO * medianMs),
    );
    if (isStraggler) stragglerCount += 1;

    const reused = Math.max(0, Number(ln.tokens_reused || 0));
    const recomp = Math.max(0, Number(ln.tokens_recomputed || 0));
    const gen = Math.max(0, Number(ln.tokens_generated || 0));
    totalReused += reused;
    totalRecomputed += recomp;
    totalGenerated += gen;

    // Resolve monotonic phase boundaries cleanly
    const hasPatchEnd = ln.t_patch_end_ms !== null && ln.t_patch_end_ms !== undefined;
    const hasMountEnd = ln.t_mount_end_ms !== null && ln.t_mount_end_ms !== undefined;
    const hasTtft = ln.t_ttft_ms !== null && ln.t_ttft_ms !== undefined;
    const hasDone = ln.t_done_ms !== null && ln.t_done_ms !== undefined;

    const pEnd = hasPatchEnd
      ? Math.max(tStart, Number(ln.t_patch_end_ms))
      : phase === "patch"
        ? tEndActive
        : hasMountEnd
          ? Math.max(tStart, Number(ln.t_mount_end_ms) - Math.max(0, Number(ln.link_ms || 0)))
          : tStart;

    const mEnd = hasMountEnd
      ? Math.max(pEnd, Number(ln.t_mount_end_ms))
      : phase === "link"
        ? Math.max(pEnd, tEndActive)
        : pEnd;

    const ttEnd = hasTtft
      ? Math.max(mEnd, Number(ln.t_ttft_ms))
      : phase === "ttft"
        ? Math.max(mEnd, tEndActive)
        : mEnd;

    const dEnd = hasDone
      ? Math.max(ttEnd, Number(ln.t_done_ms))
      : phase === "decode"
        ? Math.max(ttEnd, tEndActive)
        : ttEnd;

    const segs = [];
    const pushSeg = (kind, label, sMs, eMs) => {
      const span = Math.max(0, eMs - sMs);
      const showTinyLink = kind === "link" && (hasMountEnd || phase === "link") && Number(ln.link_ms || 0) >= 0;
      if (span <= 0 && !showTinyLink) return;
      const leftPct = Math.min(99.5, Math.max(0, (sMs / scaleMaxMs) * 100));
      const widthPct = Math.min(100 - leftPct, Math.max(0, (span / scaleMaxMs) * 100));
      segs.push({
        kind,
        label,
        startMs: sMs,
        endMs: eMs,
        spanMs: kind === "link" && Number(ln.link_ms || 0) > 0 ? Number(ln.link_ms) : span,
        leftPct,
        widthPct,
      });
    };

    if (phase !== "queued") {
      if (pEnd > tStart || phase === "patch" || Number(ln.patch_ms || 0) > 0) {
        pushSeg("patch", "Patch", tStart, Math.max(pEnd, tStart));
      }
      if (hasMountEnd || phase === "link") {
        pushSeg("link", "Link", pEnd, Math.max(mEnd, pEnd));
      }
      if (hasTtft || phase === "ttft") {
        pushSeg("ttft", "TTFT Wait", mEnd, Math.max(ttEnd, mEnd));
      }
      if (hasTtft && (dEnd > ttEnd || phase === "decode" || phase === "done")) {
        pushSeg("decode", "Decode", ttEnd, Math.max(dEnd, ttEnd));
      }
      if (phase === "error") {
        const errAt = Math.max(dEnd, ttEnd, mEnd, pEnd, tStart);
        pushSeg("error", "Error", Math.max(tStart, errAt - scaleMaxMs * 0.015), errAt);
      }
    }

    const isActiveLane = phase === "patch" || phase === "link" || phase === "ttft" || phase === "decode";
    const liveEdgePct = isActiveLane
      ? Math.min(99.5, Math.max(0.5, (tEndActive / scaleMaxMs) * 100))
      : null;

    return {
      ...ln,
      phase,
      durationMs: durMs,
      isStraggler,
      isActiveLane,
      liveEdgePct,
      segs,
      patchSpanMs: Math.max(Number(ln.patch_ms || 0), Math.max(0, pEnd - tStart)),
      linkSpanMs: Number(ln.link_ms || 0) > 0 ? Number(ln.link_ms) : Math.max(0, mEnd - pEnd),
      ttftSpanMs: Number(ln.ttft_ms || 0) > 0 ? Number(ln.ttft_ms) : Math.max(0, ttEnd - mEnd),
      decodeSpanMs: Math.max(0, dEnd - ttEnd),
    };
  });

  const thresholdMs = activeDurs.length >= 2 && medianMs > 0 ? STRAGGLER_RATIO * medianMs : null;
  const thresholdPct =
    thresholdMs !== null && thresholdMs <= scaleMaxMs
      ? Math.min(99.5, Math.max(0.5, (thresholdMs / scaleMaxMs) * 100))
      : null;

  return {
    isRunning,
    elapsedMs: maxMs,
    scaleMaxMs,
    medianMs,
    thresholdMs,
    thresholdPct,
    stragglerCount,
    laneCount: computedLanes.length,
    totalReused,
    totalRecomputed,
    totalGenerated,
    lanes: computedLanes,
  };
}

function phaseBadgeInfo(phase) {
  switch (phase) {
    case "patch":
      return { text: "PATCH", cls: "sg-phase-patch" };
    case "link":
      return { text: "LINK", cls: "sg-phase-link" };
    case "ttft":
      return { text: "TTFT", cls: "sg-phase-ttft" };
    case "decode":
      return { text: "DECODE", cls: "sg-phase-decode" };
    case "done":
      return { text: "DONE", cls: "sg-phase-done" };
    case "error":
      return { text: "ERR", cls: "sg-phase-error" };
    default:
      return { text: "QUEUE", cls: "sg-phase-queued" };
  }
}

/**
 * Render HTML markup for the Parallel Gantt Swimlane Strip (pure & XSS-safe).
 */
export function renderSwarmGanttMarkup(gantt, { collapsed = false, liveElapsedMs = null } = {}) {
  const hasRun = Boolean(gantt && Array.isArray(gantt.lanes) && gantt.lanes.length > 0);
  if (!hasRun) {
    return `
      <div class="sg-card sg-idle">
        <div class="sg-hdr">
          <div class="sg-hdr-left">
            <button
              id="swarm-gantt-toggle"
              class="sg-collapse-btn"
              type="button"
              aria-expanded="${collapsed ? "false" : "true"}"
              title="${collapsed ? "Expand Parallel Gantt swimlanes" : "Collapse Parallel Gantt swimlanes"}"
            >${collapsed ? "▸" : "▾"}</button>
            <span class="sg-title">⏱ Parallel Swarm Gantt</span>
            <span class="badge">IDLE</span>
          </div>
          ${collapsed ? "" : `<span class="sg-idle-msg">Run a Split Swarm wave to watch live Patch / Link / TTFT / Decode swimlanes</span>`}
        </div>
      </div>
    `;
  }

  const m = computeGanttMetrics(gantt, liveElapsedMs);
  const totalCtxTok = m.totalReused + m.totalRecomputed;
  const reusePct = totalCtxTok > 0 ? Math.round((m.totalReused / totalCtxTok) * 100) : 0;

  const statusBadge = m.isRunning
    ? `<span class="sg-live-pill"><span class="sg-live-dot"></span>LIVE</span>`
    : `<span class="badge badge-emerald">DONE</span>`;

  const stragglerBadge =
    m.stragglerCount > 0
      ? `<span class="sg-straggler-badge" title="Lane duration exceeds 1.5× median (${escapeHtml(fmtMsCompact(m.medianMs))})">⚠ ${escapeHtml(m.stragglerCount)} straggler${m.stragglerCount > 1 ? "s" : ""} (&gt;1.5× med)</span>`
      : "";

  const reuseSummary =
    totalCtxTok > 0
      ? `Reused <strong>${escapeHtml(fmtTokCompact(m.totalReused))}</strong> vs Recomp <strong>${escapeHtml(fmtTokCompact(m.totalRecomputed))}</strong> (${escapeHtml(reusePct)}%)`
      : `Reused <strong>${escapeHtml(fmtTokCompact(m.totalReused))}</strong> · Recomp <strong>${escapeHtml(fmtTokCompact(m.totalRecomputed))}</strong>`;

  let bodyHtml = "";
  if (!collapsed) {
    const midTick = fmtMsCompact(m.scaleMaxMs / 2);
    const endTick = fmtMsCompact(m.scaleMaxMs);
    const thresholdLineHtml =
      m.thresholdPct !== null
        ? `<div class="sg-threshold-line" style="left:${m.thresholdPct.toFixed(2)}%" title="Straggler threshold: 1.5× median (${escapeHtml(fmtMsCompact(m.thresholdMs))})"></div>`
        : "";

    const rowsHtml = m.lanes
      .map((ln) => {
        const pb = phaseBadgeInfo(ln.phase);
        const segsHtml = ln.segs
          .map((seg) => {
            const tip = `${seg.label}: ${fmtMsCompact(seg.spanMs)} (${fmtMsCompact(seg.startMs)} → ${fmtMsCompact(seg.endMs)})`;
            return `<div class="sg-seg sg-seg-${escapeHtml(seg.kind)}" style="left:${seg.leftPct.toFixed(2)}%;width:${seg.widthPct.toFixed(2)}%" title="${escapeHtml(tip)}"></div>`;
          })
          .join("");

        const liveEdgeHtml =
          ln.liveEdgePct !== null
            ? `<div class="sg-live-edge" style="left:${ln.liveEdgePct.toFixed(2)}%" aria-hidden="true"></div>`
            : "";

        const laneTip = [
          `${ln.label} [${ln.phase.toUpperCase()}]`,
          `Total: ${fmtMsCompact(ln.durationMs)}`,
          `Patch: ${fmtMsCompact(ln.patchSpanMs)} · Link: ${fmtMsCompact(ln.linkSpanMs)} · TTFT: ${fmtMsCompact(ln.ttftSpanMs)} · Decode: ${fmtMsCompact(ln.decodeSpanMs)}`,
          `Generated: ${Number(ln.tokens_generated || 0).toLocaleString()} tok · Reused: ${Number(ln.tokens_reused || 0).toLocaleString()} tok`,
          ln.isStraggler ? `STRAGGLER (>1.5× median ${fmtMsCompact(m.medianMs)})` : "",
          ln.error ? `Error: ${ln.error}` : "",
        ]
          .filter(Boolean)
          .join("\n");

        return `
          <div class="sg-row ${ln.isStraggler ? "is-straggler" : ""} ${ln.phase === "error" ? "is-error" : ""}" data-gantt-lane="${escapeHtml(ln.lane_id)}" title="${escapeHtml(laneTip)}">
            <div class="sg-lane-label">
              <span class="sg-lane-name">${escapeHtml(ln.label || ln.lane_id)}</span>
              <span class="sg-phase-chip ${pb.cls}">${escapeHtml(pb.text)}</span>
              ${ln.isStraggler ? `<span class="sg-strag-chip" title="Exceeds 1.5× median duration">⚠ 1.5×</span>` : ""}
            </div>
            <div class="sg-track">
              ${thresholdLineHtml}
              ${segsHtml}
              ${liveEdgeHtml}
            </div>
            <div class="sg-lane-stats">
              <span class="sg-stat-dur">${escapeHtml(fmtMsCompact(ln.durationMs))}</span>
              <span class="sg-stat-tok">${escapeHtml(fmtTokCompact(ln.tokens_generated))}t</span>
              <span class="sg-stat-link" title="KVLink compose latency">⚡${escapeHtml(fmtMsCompact(ln.linkSpanMs))}</span>
            </div>
          </div>
        `;
      })
      .join("");

    bodyHtml = `
      <div class="sg-body">
        <div class="sg-legend">
          <span class="sg-leg-item"><span class="sg-swatch sg-seg-patch"></span>Patch</span>
          <span class="sg-leg-item"><span class="sg-swatch sg-seg-link"></span>Link</span>
          <span class="sg-leg-item"><span class="sg-swatch sg-seg-ttft"></span>TTFT Wait</span>
          <span class="sg-leg-item"><span class="sg-swatch sg-seg-decode"></span>Decode</span>
          ${m.thresholdMs !== null ? `<span class="sg-leg-item"><span class="sg-swatch-dash"></span>1.5× med (${escapeHtml(fmtMsCompact(m.thresholdMs))})</span>` : ""}
        </div>
        <div class="sg-ruler-row">
          <span class="sg-ruler-col-lbl">Lane</span>
          <div class="sg-ruler">
            <span>0ms</span>
            <span>${escapeHtml(midTick)}</span>
            <span>${escapeHtml(endTick)}</span>
          </div>
          <span class="sg-ruler-col-stat">Dur · Tok · Link</span>
        </div>
        <div class="sg-rows">${rowsHtml}</div>
      </div>
    `;
  }

  return `
    <div class="sg-card ${m.isRunning ? "is-running" : ""} ${m.stragglerCount > 0 ? "has-straggler" : ""}">
      <div class="sg-hdr">
        <div class="sg-hdr-left">
          <button
            id="swarm-gantt-toggle"
            class="sg-collapse-btn"
            type="button"
            aria-expanded="${collapsed ? "false" : "true"}"
            title="${collapsed ? "Expand Parallel Gantt swimlanes" : "Collapse Parallel Gantt swimlanes"}"
          >${collapsed ? "▸" : "▾"}</button>
          <span class="sg-title">⏱ Parallel Swarm Gantt</span>
          ${statusBadge}
          ${stragglerBadge}
        </div>
        <div class="sg-metrics">
          <span class="sg-metric" title="Total wave elapsed wall time">Wave <strong>${escapeHtml(fmtElapsedSec(m.elapsedMs))}</strong></span>
          <span class="sg-metric-sep">·</span>
          <span class="sg-metric" title="Parallel swarm lane count"><strong>${escapeHtml(m.laneCount)}</strong> lane${m.laneCount === 1 ? "" : "s"}</span>
          <span class="sg-metric-sep">·</span>
          <span class="sg-metric" title="KV tokens reused from cache vs recomputed">${reuseSummary}</span>
          <button type="button" id="swarm-gantt-open-timeline" class="btn btn-xs" title="Inspect this parallel swarm wave inside the multi-agent Timeline">🎞 Timeline</button>
        </div>
      </div>
      ${bodyHtml}
    </div>
  `;
}

/**
 * Stateful controller managing live `swarm_lane_tick` SSE events, live ticking edge timer,
 * collapse state, and `GET /api/studio/state` hydration.
 */
export function createSwarmGanttController(hostEl, { onOpenTimeline = null } = {}) {
  let state = null;
  let collapsed = false;
  let liveTimer = null;
  let lastTickPerf = 0;
  let lastTickWaveMs = 0;

  function stopTicker() {
    if (liveTimer !== null) {
      clearInterval(liveTimer);
      liveTimer = null;
    }
  }

  function ensureTicker() {
    const running = Boolean(
      state &&
        (state.status === "running" ||
          (Array.isArray(state.lanes) && state.lanes.some((ln) => ACTIVE_PHASES.has(String(ln.phase || ""))))),
    );
    if (!running) {
      stopTicker();
      return;
    }
    if (liveTimer !== null) return;
    liveTimer = setInterval(() => {
      if (!state) {
        stopTicker();
        return;
      }
      const stillActive =
        state.status === "running" ||
        (Array.isArray(state.lanes) && state.lanes.some((ln) => ACTIVE_PHASES.has(String(ln.phase || ""))));
      if (!stillActive) {
        stopTicker();
        render();
        return;
      }
      const delta = Math.max(0, performance.now() - lastTickPerf);
      render(lastTickWaveMs + delta);
    }, 120);
  }

  function render(liveElapsedMs = null) {
    if (!hostEl) return;
    hostEl.innerHTML = renderSwarmGanttMarkup(state, { collapsed, liveElapsedMs });
    const toggleBtn = hostEl.querySelector("#swarm-gantt-toggle");
    if (toggleBtn) {
      toggleBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        collapsed = !collapsed;
        render();
      });
    }
    const openTlBtn = hostEl.querySelector("#swarm-gantt-open-timeline");
    if (openTlBtn && typeof onOpenTimeline === "function") {
      openTlBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        onOpenTimeline();
      });
    }
  }

  function beginPending(planLanes = [], preset = "custom") {
    const lanes = (Array.isArray(planLanes) ? planLanes : []).map((ln, idx) => ({
      lane_id: String(ln.id || ln.lane_id || `lane_${idx}`),
      label: String(ln.label || ln.id || `Lane ${idx + 1}`),
      phase: "queued",
      t_start_ms: 0,
      t_patch_end_ms: null,
      t_mount_end_ms: null,
      t_ttft_ms: null,
      t_done_ms: null,
      t_now_ms: 0,
      tokens_generated: 0,
      tokens_reused: 0,
      tokens_recomputed: 0,
      patch_ms: 0,
      link_ms: 0,
      ttft_ms: 0,
      decode_tps: 0,
      is_straggler: false,
      error: null,
    }));
    state = {
      run_id: "__pending__",
      preset: String(preset || "custom"),
      status: "running",
      wall_ms: 0,
      elapsed_ms: 0,
      lane_count: lanes.length,
      median_duration_ms: 0,
      straggler_count: 0,
      lanes,
    };
    lastTickPerf = performance.now();
    lastTickWaveMs = 0;
    ensureTicker();
    render(0);
  }

  function applyTick(tick) {
    if (!tick || typeof tick !== "object" || !tick.lane_id) return;
    const rid = String(tick.run_id || "__live__");
    if (!state || state.run_id === "__pending__" || state.run_id !== rid) {
      const seedLanes =
        state && state.run_id === "__pending__" && Array.isArray(state.lanes)
          ? state.lanes.map((ln) => ({ ...ln }))
          : [];
      state = {
        run_id: rid,
        preset: String(tick.preset || state?.preset || "custom"),
        status: "running",
        wall_ms: 0,
        elapsed_ms: Number(tick.t_now_ms || 0),
        lane_count: Number(tick.lane_count || seedLanes.length || 1),
        median_duration_ms: Number(tick.median_duration_ms || 0),
        straggler_count: Number(tick.straggler_count || 0),
        lanes: seedLanes,
      };
    }

    let lane = state.lanes.find((ln) => ln.lane_id === tick.lane_id);
    if (!lane) {
      lane = {
        lane_id: String(tick.lane_id),
        label: String(tick.label || tick.lane_id),
        phase: "queued",
        t_start_ms: 0,
        t_patch_end_ms: null,
        t_mount_end_ms: null,
        t_ttft_ms: null,
        t_done_ms: null,
        t_now_ms: 0,
        tokens_generated: 0,
        tokens_reused: 0,
        tokens_recomputed: 0,
        patch_ms: 0,
        link_ms: 0,
        ttft_ms: 0,
        decode_tps: 0,
        is_straggler: false,
        error: null,
      };
      state.lanes.push(lane);
    }

    if (tick.label) lane.label = String(tick.label);
    if (tick.phase) lane.phase = String(tick.phase);
    if (tick.t_start_ms !== undefined && tick.t_start_ms !== null) lane.t_start_ms = Number(tick.t_start_ms);
    if (tick.t_patch_end_ms !== undefined && tick.t_patch_end_ms !== null) lane.t_patch_end_ms = Number(tick.t_patch_end_ms);
    if (tick.t_mount_end_ms !== undefined && tick.t_mount_end_ms !== null) lane.t_mount_end_ms = Number(tick.t_mount_end_ms);
    if (tick.t_ttft_ms !== undefined && tick.t_ttft_ms !== null) lane.t_ttft_ms = Number(tick.t_ttft_ms);
    if (tick.t_done_ms !== undefined && tick.t_done_ms !== null) lane.t_done_ms = Number(tick.t_done_ms);
    if (tick.t_now_ms !== undefined && tick.t_now_ms !== null) lane.t_now_ms = Number(tick.t_now_ms);
    if (tick.tokens_generated !== undefined && tick.tokens_generated !== null) lane.tokens_generated = Number(tick.tokens_generated);
    if (tick.tokens_reused !== undefined && tick.tokens_reused !== null) lane.tokens_reused = Number(tick.tokens_reused);
    if (tick.tokens_recomputed !== undefined && tick.tokens_recomputed !== null) lane.tokens_recomputed = Number(tick.tokens_recomputed);
    if (tick.patch_ms !== undefined && tick.patch_ms !== null) lane.patch_ms = Number(tick.patch_ms);
    if (tick.link_ms !== undefined && tick.link_ms !== null) lane.link_ms = Number(tick.link_ms);
    if (tick.ttft_ms !== undefined && tick.ttft_ms !== null) lane.ttft_ms = Number(tick.ttft_ms);
    if (tick.decode_tps !== undefined && tick.decode_tps !== null) lane.decode_tps = Number(tick.decode_tps);
    if (tick.is_straggler !== undefined) lane.is_straggler = Boolean(tick.is_straggler);
    if (tick.error !== undefined) lane.error = tick.error;

    if (tick.median_duration_ms !== undefined) state.median_duration_ms = Number(tick.median_duration_ms);
    if (tick.lane_count !== undefined) state.lane_count = Number(tick.lane_count);
    const nowMs = Math.max(Number(state.elapsed_ms || 0), Number(tick.t_now_ms || 0));
    state.elapsed_ms = nowMs;

    const allSettled =
      state.lanes.length >= Number(state.lane_count || 1) &&
      state.lanes.every((ln) => ln.phase === "done" || ln.phase === "error");
    if (allSettled) {
      state.status = "done";
      state.wall_ms = nowMs;
      stopTicker();
    } else {
      state.status = "running";
      lastTickPerf = performance.now();
      lastTickWaveMs = nowMs;
      ensureTicker();
    }
    render();
  }

  function hydrate(serverGantt) {
    if (!serverGantt || !Array.isArray(serverGantt.lanes) || !serverGantt.lanes.length) {
      if (!state) render();
      return;
    }
    // Never clobber an active live stream with an older completed run
    if (
      state &&
      state.status === "running" &&
      state.run_id !== "__pending__" &&
      serverGantt.run_id &&
      serverGantt.run_id !== state.run_id &&
      serverGantt.status === "done"
    ) {
      return;
    }
    state = {
      ...serverGantt,
      lanes: serverGantt.lanes.map((ln) => ({ ...ln })),
    };
    lastTickPerf = performance.now();
    lastTickWaveMs = Number(state.elapsed_ms || state.wall_ms || 0);
    if (state.status === "done") {
      stopTicker();
    } else {
      ensureTicker();
    }
    render();
  }

  function getState() {
    return state;
  }

  function destroy() {
    stopTicker();
  }

  render();
  return {
    beginPending,
    applyTick,
    hydrate,
    render,
    getState,
    destroy,
  };
}

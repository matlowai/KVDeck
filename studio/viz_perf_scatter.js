/**
 * KVLink Studio — Live "Off-the-Curve" Scaling & Regression Scatter (Wave 3 · Item #7)
 *
 * Plots live KVLink `compose_ms` (cyan dots) and `ttft_ms` (amber hollow rings)
 * against the theoretical Standard Prefix-Cache Baseline curve (`(1 - pos) * ctx_tokens / prefill_tps`)
 * with automatic regression detection (`> 3x` expected floor OR approaching standard prefill curve).
 *
 * Supports two X-axis views inside the Perf Popover -> Link & Waterfall card:
 *   - `edit_pos`:     Edit position in mounted context (0% start -> 100% end)
 *   - `context_size`: Total mounted context tokens (k tok)
 */

const DEFAULT_SLOPE_MS_PER_TOK = 1000.0 / 8000.0; // 0.125 ms/tok fallback if backend omits baseline

export function escapeHtml(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function fmtMs(ms) {
  if (ms === null || ms === undefined || Number.isNaN(Number(ms))) return "—";
  const v = Number(ms);
  if (v < 10) return `${v.toFixed(2)}ms`;
  if (v < 1000) return `${v.toFixed(1)}ms`;
  return `${(v / 1000).toFixed(2)}s`;
}

function fmtTokK(n) {
  const v = Math.max(0, Number(n || 0));
  if (v >= 1000) return `${(v / 1000).toFixed(1)}k`;
  return `${Math.round(v)}`;
}

function fmtTokRate(tps) {
  const v = Number(tps || 0);
  if (!Number.isFinite(v) || v <= 0) return "—";
  if (v >= 1_000_000) return `${(v / 1_000_000).toFixed(1)}M t/s`;
  if (v >= 1_000) return `${(v / 1_000).toFixed(1)}k t/s`;
  return `${Math.round(v)} t/s`;
}

function medianOf(nums) {
  if (!nums.length) return 0;
  const sorted = [...nums].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

/**
 * Resolve effective edit_position_pct (0..100) for a kvlink sample, defaulting cleanly if omitted.
 */
export function resolveEditPosPct(item) {
  if (item && item.edit_position_pct !== null && item.edit_position_pct !== undefined) {
    const v = Number(item.edit_position_pct);
    if (Number.isFinite(v)) return Math.max(0, Math.min(100, v));
  }
  return 0;
}

/**
 * Resolve measured TTFT (ms) from a kvlink sample (top-level or waterfall).
 */
export function resolveSampleTtftMs(item) {
  if (!item) return null;
  const raw = item.ttft_ms ?? item.waterfall?.ttft_ms ?? null;
  if (raw === null || raw === undefined) return null;
  const v = Number(raw);
  return Number.isFinite(v) && v > 0 ? v : null;
}

/**
 * Detect whether a live KVLink point is a latency regression:
 *  - jumps > 3x above the expected KVLink floor (when >= 3 samples exist), OR
 *  - approaches the theoretical standard prefix-cache recompute curve.
 */
export function detectRegression(item, { medianComposeMs = 0, sampleCount = 1, slopeMsPerTok = DEFAULT_SLOPE_MS_PER_TOK } = {}) {
  const composeMs = Math.max(0, Number(item?.compose_ms || 0));
  const totalTok = Math.max(0, Number(item?.total_tokens || 0));
  const posPct = resolveEditPosPct(item);
  const stdPrefillMs = Math.max(0, (1 - posPct / 100) * totalTok * slopeMsPerTok);
  const fullPrefillMs = Math.max(0, totalTok * slopeMsPerTok);
  const floorThresholdMs = Math.max(5.0, medianComposeMs * 3.0);

  const jumpedFloor = sampleCount >= 3 && medianComposeMs > 0 && composeMs > floorThresholdMs;
  const refCurveMs = stdPrefillMs >= 20 ? stdPrefillMs : fullPrefillMs;
  const nearPrefillCurve = refCurveMs >= 20 && composeMs >= 15 && composeMs >= refCurveMs * 0.45;

  if (!jumpedFloor && !nearPrefillCurve) {
    return { isRegression: false, reason: null, expectedStdMs: stdPrefillMs, ratioVsMedian: medianComposeMs > 0 ? composeMs / medianComposeMs : 1 };
  }

  const parts = [];
  if (jumpedFloor) {
    parts.push(`${(composeMs / Math.max(medianComposeMs, 0.01)).toFixed(1)}× floor`);
  }
  if (nearPrefillCurve) {
    parts.push(`${Math.round((composeMs / Math.max(refCurveMs, 1)) * 100)}% of std prefill`);
  }
  return {
    isRegression: true,
    reason: parts.join(" · "),
    expectedStdMs: stdPrefillMs,
    ratioVsMedian: medianComposeMs > 0 ? composeMs / medianComposeMs : 1,
  };
}

/**
 * Format hover readout HTML for a scatter point (strict XSS escaping).
 */
export function formatScatterHoverHtml(item, meta = {}) {
  if (!item) {
    return `<span class="muted-label">Hover any dot/ring for exact compose_ms, ttft_ms, total_tokens &amp; edit_position_pct.</span>`;
  }
  const posPct = resolveEditPosPct(item);
  const ttft = resolveSampleTtftMs(item);
  const reg = meta.regression || null;
  const ioPart = item.io_mode ? ` <span class="badge">${escapeHtml(item.io_mode)}</span>` : "";
  const regPart = reg?.isRegression
    ? ` <span class="badge badge-danger">⚠ REGRESSION (${escapeHtml(reg.reason)})</span>`
    : "";
  return `
    <span>
      <strong>Bus rev ${escapeHtml(item.rev)}</strong>
      · pos <strong>${escapeHtml(posPct.toFixed(1))}%</strong>
      · <strong>${escapeHtml(Number(item.total_tokens || 0).toLocaleString())}</strong> tok
      ${ioPart}${regPart}
    </span>
    <span>
      compose <strong>${escapeHtml(fmtMs(item.compose_ms))}</strong>
      · TTFT <strong>${ttft !== null ? escapeHtml(fmtMs(ttft)) : "—"}</strong>
      · std base <strong>${escapeHtml(fmtMs(meta.expectedStdMs ?? 0))}</strong>
    </span>
  `;
}

/**
 * Render the complete Scatter visualization markup (sub-toggle, legend, regression warning, SVG).
 */
export function renderPerfScatterPanel({
  items = [],
  summary = {},
  scalingBaseline = null,
  xAxisMode = "edit_pos", // "edit_pos" | "context_size"
} = {}) {
  const recent = Array.isArray(items) ? items.slice(-40) : [];
  const slopeRaw =
    scalingBaseline?.standard_prefill_slope_ms_per_tok ??
    summary?.standard_prefill_slope_ms_per_tok ??
    DEFAULT_SLOPE_MS_PER_TOK;
  const slopeMsPerTok = Number.isFinite(Number(slopeRaw)) && Number(slopeRaw) > 0 ? Number(slopeRaw) : DEFAULT_SLOPE_MS_PER_TOK;
  const prefillTps =
    scalingBaseline?.prefill_tok_per_sec ??
    summary?.prefill_tok_per_sec ??
    Math.round(1000.0 / slopeMsPerTok);
  const baselineSource = String(
    scalingBaseline?.baseline_source ?? summary?.baseline_source ?? "estimated",
  );
  const mode = xAxisMode === "context_size" ? "context_size" : "edit_pos";

  const subToggleHtml = `
    <div class="ps-toolbar">
      <div class="ps-subtoggle" role="group" aria-label="Scatter X-axis">
        <button class="ps-sub-btn ${mode === "edit_pos" ? "active" : ""}" type="button" data-scatter-xaxis="edit_pos">vs Edit Pos %</button>
        <button class="ps-sub-btn ${mode === "context_size" ? "active" : ""}" type="button" data-scatter-xaxis="context_size">vs Context Size</button>
      </div>
      <div class="ps-legend">
        <span class="ps-leg-item"><span class="ps-dot-kv"></span>compose_ms</span>
        <span class="ps-leg-item"><span class="ps-ring-ttft"></span>ttft_ms</span>
        <span class="ps-leg-item">
          <span class="ps-dash-base"></span>
          Std Prefix Cache
          <span class="badge ${baselineSource === "measured" ? "badge-emerald" : ""}" title="Derived from ${escapeHtml(baselineSource)} prefill rate (${escapeHtml(fmtTokRate(prefillTps))})">${escapeHtml(baselineSource)} · ${escapeHtml(fmtTokRate(prefillTps))}</span>
        </span>
      </div>
    </div>
  `;

  if (!recent.length) {
    return {
      html: `
        ${subToggleHtml}
        <div class="perf-chart-empty">No KVLink mount samples yet. Mount files, edit with Ctrl+S, or run Split Swarm to plot live scaling vs standard prefix cache.</div>
      `,
      points: [],
      regressions: [],
      defaultHoverHtml: formatScatterHoverHtml(null),
    };
  }

  const composeVals = recent.map((it) => Math.max(0, Number(it.compose_ms || 0)));
  const medianComposeMs = medianOf(composeVals);
  const tokenVals = recent.map((it) => Math.max(0, Number(it.total_tokens || 0))).filter((t) => t > 0);
  const refTokens = tokenVals.length ? medianOf(tokenVals) : 8192;
  const maxTokens = Math.max(...tokenVals, 1024);

  const enriched = recent.map((item, idx) => {
    const posPct = resolveEditPosPct(item);
    const ttftMs = resolveSampleTtftMs(item);
    const composeMs = Math.max(0, Number(item.compose_ms || 0));
    const totalTokens = Math.max(0, Number(item.total_tokens || 0));
    const reg = detectRegression(item, {
      medianComposeMs,
      sampleCount: recent.length,
      slopeMsPerTok,
    });
    const expectedStdMs =
      mode === "context_size"
        ? totalTokens * slopeMsPerTok
        : (1 - posPct / 100) * Math.max(totalTokens, refTokens) * slopeMsPerTok;
    return {
      idx,
      item,
      posPct,
      composeMs,
      ttftMs,
      totalTokens,
      expectedStdMs,
      regression: reg,
    };
  });

  const regressions = enriched.filter((p) => p.regression.isRegression);
  const baselineMaxMs =
    mode === "context_size"
      ? maxTokens * 1.1 * slopeMsPerTok
      : refTokens * slopeMsPerTok;
  const maxObservedMs = Math.max(
    ...enriched.map((p) => Math.max(p.composeMs, p.ttftMs || 0)),
    1,
  );
  const yMax = Math.max(baselineMaxMs, maxObservedMs) * 1.15;
  const xMaxTok = Math.max(maxTokens * 1.1, 1024);

  // SVG Geometry
  const W = 620;
  const H = 176;
  const padL = 56;
  const padR = 18;
  const padT = 16;
  const padB = 26;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const mapX = (val) => {
    if (mode === "context_size") {
      return padL + (Math.max(0, val) / xMaxTok) * plotW;
    }
    return padL + (Math.max(0, Math.min(100, val)) / 100) * plotW;
  };
  const mapY = (ms) => {
    const raw = padT + plotH - (Math.max(0, ms) / Math.max(yMax, 1e-6)) * plotH;
    return Math.max(padT + 2, Math.min(padT + plotH - 2, raw));
  };

  // Horizontal Y-axis gridlines
  const yTicks = [0, 0.5, 1.0].map((frac) => {
    const y = padT + plotH * (1 - frac);
    const lbl = fmtMs(yMax * frac);
    return `
      <line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="var(--chart-grid)" stroke-width="1" stroke-dasharray="${frac === 0 ? "" : "2 3"}" />
      <text x="${padL - 6}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" fill="var(--chart-label)" font-size="9.5" font-family="var(--font-mono)">${escapeHtml(lbl)}</text>
    `;
  }).join("");

  // Vertical X-axis ticks
  const xTickFracs = [0, 0.25, 0.5, 0.75, 1.0];
  const xTicks = xTickFracs.map((frac) => {
    const x = padL + plotW * frac;
    const lbl =
      mode === "context_size"
        ? `${fmtTokK(xMaxTok * frac)}`
        : `${Math.round(frac * 100)}%`;
    return `
      <line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${padT + plotH}" stroke="var(--chart-grid)" stroke-width="0.8" stroke-opacity="0.55" />
      <text x="${x.toFixed(1)}" y="${H - 8}" text-anchor="middle" fill="var(--chart-label)" font-size="9.5" font-family="var(--font-mono)">${escapeHtml(lbl)}</text>
    `;
  }).join("");

  const xAxisTitle =
    mode === "context_size"
      ? "Context Size (tokens)"
      : "Edit Position in Context (0% start → 100% end)";

  // Theoretical Standard Prefix-Cache Baseline line
  const bx1 = mapX(0);
  const by1 = mode === "context_size" ? mapY(0) : mapY(refTokens * slopeMsPerTok);
  const bx2 = mode === "context_size" ? mapX(xMaxTok) : mapX(100);
  const by2 = mode === "context_size" ? mapY(xMaxTok * slopeMsPerTok) : mapY(0);

  const curveLabel =
    mode === "context_size"
      ? `Std Full Prefill (${fmtMs(xMaxTok * slopeMsPerTok)} @ ${fmtTokK(xMaxTok)})`
      : `Std Prefix Cache (${fmtMs(refTokens * slopeMsPerTok)} @ 0% · ${fmtTokK(refTokens)} tok)`;
  const curveLblX = mode === "context_size" ? W - padR - 4 : padL + 8;
  const curveLblAnchor = mode === "context_size" ? "end" : "start";
  const curveLblY = Math.max(padT + 11, Math.min(padT + plotH - 8, (mode === "context_size" ? by2 : by1) + 12));

  // Expected KVLink flat floor band (dashed subtle cyan reference at medianComposeMs)
  const floorY = mapY(medianComposeMs);
  const floorLineSvg = `
    <line x1="${padL}" y1="${floorY.toFixed(1)}" x2="${W - padR}" y2="${floorY.toFixed(1)}" stroke="var(--chart-kv)" stroke-width="1" stroke-opacity="0.45" stroke-dasharray="3 3" />
  `;

  const baselineLineSvg = `
    <line x1="${bx1.toFixed(1)}" y1="${by1.toFixed(1)}" x2="${bx2.toFixed(1)}" y2="${by2.toFixed(1)}" stroke="var(--danger)" stroke-width="1.8" stroke-dasharray="6 4" />
    <text x="${curveLblX.toFixed(1)}" y="${curveLblY.toFixed(1)}" text-anchor="${curveLblAnchor}" fill="var(--danger)" font-size="9.5" font-family="var(--font-mono)">${escapeHtml(curveLabel)}</text>
  `;

  // Scatter points (compose_ms cyan dots + ttft_ms amber hollow rings + regression warning halo)
  const pointsSvg = enriched
    .map((p) => {
      const cx = mapX(mode === "context_size" ? p.totalTokens : p.posPct);
      const cyComp = mapY(p.composeMs);
      const cyTtft = p.ttftMs !== null ? mapY(p.ttftMs) : null;
      const isReg = p.regression.isRegression;

      const connector =
        cyTtft !== null
          ? `<line x1="${cx.toFixed(1)}" y1="${cyComp.toFixed(1)}" x2="${cx.toFixed(1)}" y2="${cyTtft.toFixed(1)}" stroke="var(--warn)" stroke-width="1" stroke-opacity="0.45" stroke-dasharray="2 2" />`
          : "";
      const ttftRing =
        cyTtft !== null
          ? `<circle class="ps-pt-ttft" cx="${cx.toFixed(1)}" cy="${cyTtft.toFixed(1)}" r="4.6" fill="none" stroke="var(--warn)" stroke-width="1.8" />`
          : "";
      const regHalo = isReg
        ? `<circle class="ps-pt-reg-halo" cx="${cx.toFixed(1)}" cy="${cyComp.toFixed(1)}" r="8.5" fill="none" stroke="var(--danger)" stroke-width="1.8" stroke-dasharray="3 2" />`
        : "";
      const dotFill = isReg ? "var(--danger)" : "var(--chart-kv)";
      const hitY = cyTtft !== null ? (cyComp + cyTtft) / 2 : cyComp;

      return `
        <g class="ps-point-hit ${isReg ? "is-regression" : ""}" data-scatter-idx="${p.idx}">
          ${connector}
          ${regHalo}
          ${ttftRing}
          <circle class="ps-pt-compose" cx="${cx.toFixed(1)}" cy="${cyComp.toFixed(1)}" r="${isReg ? "4.6" : "3.8"}" fill="${dotFill}" stroke="var(--bg)" stroke-width="1.1" />
          <circle cx="${cx.toFixed(1)}" cy="${hitY.toFixed(1)}" r="12" fill="transparent" />
        </g>
      `;
    })
    .join("");

  const regBannerHtml = regressions.length
    ? `
      <div class="ps-regression-callout" role="alert">
        <strong>⚠ Regression Flagged (${escapeHtml(regressions.length)} sample${regressions.length > 1 ? "s" : ""}):</strong>
        Possible fallback: full prefill / CPU RoPE / PCIe thrash
        <span class="ps-reg-detail">(${escapeHtml(regressions.map((r) => `r${r.item.rev}: ${fmtMs(r.composeMs)}`).slice(-3).join(", "))})</span>
      </div>
    `
    : `
      <div class="ps-healthy-strip">
        <span>✓ On-floor O(1) KVLink scaling</span>
        <span>Median link <strong>${escapeHtml(fmtMs(medianComposeMs))}</strong> · ${escapeHtml(enriched.length)} sample${enriched.length === 1 ? "" : "s"} · 0 regressions</span>
      </div>
    `;

  const lastPt = enriched[enriched.length - 1];
  const defaultHoverHtml = formatScatterHoverHtml(lastPt.item, {
    regression: lastPt.regression,
    expectedStdMs: lastPt.expectedStdMs,
  });

  const html = `
    ${subToggleHtml}
    ${regBannerHtml}
    <svg class="perf-chart-svg ps-scatter-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="KVLink Off-the-Curve Scaling and Regression Scatter">
      ${yTicks}
      ${xTicks}
      ${floorLineSvg}
      ${baselineLineSvg}
      ${pointsSvg}
      <text x="${(padL + plotW / 2).toFixed(1)}" y="${H - 0.5}" text-anchor="middle" fill="var(--text-muted)" font-size="8.5" font-family="var(--font-mono)">${escapeHtml(xAxisTitle)}</text>
    </svg>
  `;

  return {
    html,
    points: enriched,
    regressions,
    defaultHoverHtml,
  };
}

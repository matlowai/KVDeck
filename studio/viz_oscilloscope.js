/**
 * Wave 1 · Item #1 — Live Reasoning Oscilloscope (`p_loop` + `H_top20` + `R1-0 WFG` + `hits/12`)
 *
 * Modular renderer & interactive controller for the `#loop-pill` clickable popover
 * in the KVLink Studio composer. Uses Studio theme CSS variables exclusively and
 * escapes all dynamic strings for strict XSS hygiene.
 */

const VALID_MODES = ["off", "monitor", "nudge"];
const MODE_LABELS = {
  off: "Off",
  monitor: "Monitor",
  nudge: "Nudge",
};

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtNum(val, digits = 2) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  return Number(val).toFixed(digits);
}

/**
 * Render a responsive dual-trace SVG oscilloscope plot:
 *   - Left axis (0.00–1.00): `p_loop` (amber `--warn`, shifting to `--danger` at/above threshold) + dashed threshold hairline
 *   - Right axis (auto-scaled): `H_top20` entropy trace (cyan/accent `--chart-kv`)
 *   - Marker dots for R1-0 WFG Applied (`--danger`) and Spared High-Conf (`--t2`)
 */
export function renderOscilloscopeSvg(samples, { threshold = 0.65, mode = "monitor" } = {}) {
  const list = Array.isArray(samples) ? samples.slice(-64) : [];
  const W = 384;
  const H = 132;
  const padL = 34;
  const padR = 36;
  const padT = 14;
  const padB = 20;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const hasAnySignal = list.some(
    (s) =>
      (s.p_loop !== null && s.p_loop !== undefined) ||
      (s.h_top20 !== null && s.h_top20 !== undefined)
  );

  if (!list.length || !hasAnySignal) {
    const thY = padT + plotH * (1 - Math.min(1, Math.max(0, Number(threshold) || 0.65)));
    return `
      <div class="osc-idle-wrap">
        <svg class="osc-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Reasoning Oscilloscope idle">
          <line x1="${padL}" y1="${padT}" x2="${W - padR}" y2="${padT}" stroke="var(--chart-grid)" stroke-width="1" stroke-dasharray="2 3" />
          <line x1="${padL}" y1="${(padT + plotH / 2).toFixed(1)}" x2="${W - padR}" y2="${(padT + plotH / 2).toFixed(1)}" stroke="var(--chart-grid)" stroke-width="1" stroke-dasharray="2 3" />
          <line x1="${padL}" y1="${(padT + plotH).toFixed(1)}" x2="${W - padR}" y2="${(padT + plotH).toFixed(1)}" stroke="var(--chart-grid)" stroke-width="1" />
          <line x1="${padL}" y1="${thY.toFixed(1)}" x2="${W - padR}" y2="${thY.toFixed(1)}" stroke="var(--danger)" stroke-width="1" stroke-dasharray="4 3" stroke-opacity="0.7" />
          <text x="${padL - 5}" y="${padT + 3}" text-anchor="end" fill="var(--chart-label)" font-size="9" font-family="var(--font-mono)">1.0</text>
          <text x="${padL - 5}" y="${(padT + plotH + 3).toFixed(1)}" text-anchor="end" fill="var(--chart-label)" font-size="9" font-family="var(--font-mono)">0.0</text>
          <text x="${W - padR + 5}" y="${thY.toFixed(1)}" text-anchor="start" fill="var(--danger)" font-size="8.5" font-family="var(--font-mono)">θ ${Number(threshold).toFixed(2)}</text>
          <text x="${(W / 2).toFixed(1)}" y="${(padT + plotH / 2 + 4).toFixed(1)}" text-anchor="middle" fill="var(--text-muted)" font-size="10.5" font-family="var(--font-sans)">Awaiting live reasoning stream (${esc(MODE_LABELS[mode] || mode)} mode)</text>
        </svg>
        <div class="osc-idle-hint">Send a thinking prompt to trace live <code>p_loop</code>, <code>H_top20</code> entropy, <code>nov8 hits/12</code>, and <code>R1-0 WFG</code> interventions.</div>
      </div>
    `;
  }

  const n = list.length;
  const xFor = (idx) => {
    if (n <= 1) return padL + plotW / 2;
    return padL + (idx / (n - 1)) * plotW;
  };

  const pMax = 1.0;
  const hVals = list
    .map((s) => (s.h_top20 !== null && s.h_top20 !== undefined ? Number(s.h_top20) : null))
    .filter((v) => v !== null && !Number.isNaN(v));
  const hMax = Math.max(2.5, ...(hVals.length ? hVals : [0])) * 1.12;

  const yForP = (p) => {
    const clamped = Math.min(pMax, Math.max(0, Number(p) || 0));
    return padT + plotH * (1 - clamped / pMax);
  };
  const yForH = (h) => {
    const clamped = Math.min(hMax, Math.max(0, Number(h) || 0));
    return padT + plotH * (1 - clamped / hMax);
  };

  const gridLines = [0, 0.5, 1.0]
    .map((frac) => {
      const y = padT + plotH * (1 - frac);
      return `
        <line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="var(--chart-grid)" stroke-width="1" stroke-dasharray="${frac === 0 ? "" : "2 3"}" />
        <text x="${padL - 5}" y="${(y + 3).toFixed(1)}" text-anchor="end" fill="var(--chart-label)" font-size="9" font-family="var(--font-mono)">${frac.toFixed(1)}</text>
        <text x="${W - padR + 5}" y="${(y + 3).toFixed(1)}" text-anchor="start" fill="var(--chart-kv)" font-size="9" font-family="var(--font-mono)">${(hMax * frac).toFixed(1)}</text>
      `;
    })
    .join("");

  const thVal = Math.min(1.0, Math.max(0.05, Number(threshold) || 0.65));
  const thY = yForP(thVal);
  const thresholdSvg = `
    <line x1="${padL}" y1="${thY.toFixed(1)}" x2="${W - padR}" y2="${thY.toFixed(1)}" stroke="var(--danger)" stroke-width="1.2" stroke-dasharray="4 3" stroke-opacity="0.8" />
    <text x="${padL + 3}" y="${Math.max(padT + 8, thY - 3).toFixed(1)}" fill="var(--danger)" font-size="8.5" font-family="var(--font-mono)">θ=${thVal.toFixed(2)}</text>
  `;

  // Build H_top20 polyline
  const hPts = [];
  list.forEach((s, i) => {
    if (s.h_top20 !== null && s.h_top20 !== undefined && !Number.isNaN(Number(s.h_top20))) {
      hPts.push(`${xFor(i).toFixed(1)},${yForH(s.h_top20).toFixed(1)}`);
    }
  });

  // Build p_loop polyline + area shading
  const pPts = [];
  const pCoords = [];
  let peakP = 0;
  list.forEach((s, i) => {
    if (s.p_loop !== null && s.p_loop !== undefined && !Number.isNaN(Number(s.p_loop))) {
      const pv = Number(s.p_loop);
      if (pv > peakP) peakP = pv;
      const x = xFor(i);
      const y = yForP(pv);
      pPts.push(`${x.toFixed(1)},${y.toFixed(1)}`);
      pCoords.push({ x, y, v: pv, s });
    }
  });

  const pStroke = peakP >= thVal ? "var(--danger)" : "var(--warn)";
  let pAreaSvg = "";
  if (pCoords.length >= 2) {
    const first = pCoords[0];
    const last = pCoords[pCoords.length - 1];
    const baseY = (padT + plotH).toFixed(1);
    const polyPts = `${first.x.toFixed(1)},${baseY} ${pPts.join(" ")} ${last.x.toFixed(1)},${baseY}`;
    pAreaSvg = `<polygon points="${polyPts}" fill="${pStroke}" fill-opacity="0.12" />`;
  }

  const hTraceSvg =
    hPts.length >= 2
      ? `<polyline fill="none" stroke="var(--chart-kv)" stroke-width="1.6" stroke-linejoin="round" points="${hPts.join(" ")}" />`
      : hPts.length === 1
        ? `<circle cx="${hPts[0].split(",")[0]}" cy="${hPts[0].split(",")[1]}" r="2.8" fill="var(--chart-kv)" />`
        : "";

  const pTraceSvg =
    pPts.length >= 2
      ? `<polyline fill="none" stroke="${pStroke}" stroke-width="2" stroke-linejoin="round" points="${pPts.join(" ")}" />`
      : pPts.length === 1
        ? `<circle cx="${pPts[0].split(",")[0]}" cy="${pPts[0].split(",")[1]}" r="3.2" fill="${pStroke}" />`
        : "";

  // WFG & trigger markers
  const markersSvg = list
    .map((s, i) => {
      const app = Number(s.wait_governor_applied || 0);
      const spr = Number(s.wait_governor_spared_high_conf || 0);
      const trig = Boolean(s.triggered || s.nudge_close_think);
      if (!app && !spr && !trig) return "";
      const cx = xFor(i);
      const cy =
        s.p_loop !== null && s.p_loop !== undefined
          ? yForP(s.p_loop)
          : s.h_top20 !== null && s.h_top20 !== undefined
            ? yForH(s.h_top20)
            : padT + plotH * 0.5;
      const fill = app > 0 || trig ? "var(--danger)" : "var(--t2)";
      const tip = app > 0
        ? `R1-0 WFG applied (${app}) · p_loop=${fmtNum(s.p_loop)} · H20=${fmtNum(s.h_top20)}`
        : trig
          ? `Loop trigger · p_loop=${fmtNum(s.p_loop)}`
          : `R1-0 WFG spared high-conf (${spr}) · H20=${fmtNum(s.h_top20)}`;
      return `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="3.4" fill="${fill}" stroke="var(--bg-elev)" stroke-width="1.2"><title>${esc(tip)}</title></circle>`;
    })
    .join("");

  const axisFooter = `
    <text x="${padL}" y="${H - 5}" text-anchor="start" fill="var(--chart-label)" font-size="8.5" font-family="var(--font-mono)">-${n} samples</text>
    <text x="${W - padR}" y="${H - 5}" text-anchor="end" fill="var(--chart-label)" font-size="8.5" font-family="var(--font-mono)">now</text>
  `;

  return `<svg class="osc-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Live Reasoning Oscilloscope">${gridLines}${thresholdSvg}${pAreaSvg}${hTraceSvg}${pTraceSvg}${markersSvg}${axisFooter}</svg>`;
}

/**
 * Create a self-contained controller for `#loop-pill` + `#loop-osc-popover`.
 */
export function createOscilloscopeController(
  sdk,
  { pillEl, popoverEl, showBreadcrumb = () => {} } = {}
) {
  let isOpen = false;
  let savingMode = false;
  let state = {
    mode: "monitor",
    valid_modes: VALID_MODES.slice(),
    profile: { configured: "auto", active: "python" },
    window_size: 64,
    nov8_window: 12,
    threshold_p_loop: 0.65,
    samples: [],
    latest: null,
    totals: {
      samples_recorded: 0,
      wait_governor_applied: 0,
      wait_governor_spared_high_conf: 0,
      triggers: 0,
      peak_p_loop: null,
      last_h_top20: null,
    },
  };

  function syncFromServerState(st) {
    const rt = st?.reasoningTelemetry;
    const rp = st?.runtimeParams || {};
    if (rt && typeof rt === "object") {
      state = {
        ...state,
        ...rt,
        mode: String(rt.mode || rp.loop_breaker_mode || state.mode || "monitor"),
        samples: Array.isArray(rt.samples) ? rt.samples.slice(-64) : state.samples,
        totals: {
          ...state.totals,
          ...(rt.totals || {}),
        },
      };
    } else if (rp.loop_breaker_mode) {
      state.mode = String(rp.loop_breaker_mode);
    }
    renderPill();
    if (isOpen) renderPopover();
  }

  function pushLiveSample(ev) {
    if (!ev || typeof ev !== "object") return;
    const prev = state.samples.length ? state.samples[state.samples.length - 1] : null;
    const pLoop =
      ev.p_loop !== undefined && ev.p_loop !== null
        ? Number(ev.p_loop)
        : null;
    const h20 =
      ev.h_top20 !== undefined && ev.h_top20 !== null
        ? Number(ev.h_top20)
        : ev.h20 !== undefined && ev.h20 !== null
          ? Number(ev.h20)
          : state.totals.last_h_top20;
    const nov8Win = Number(ev.phase1_nov8_window || ev.nov8_window || state.nov8_window || 12);
    const nov8Hits = Number(
      ev.phase1_nov8_hits ?? ev.nov8_hits ?? ev.loop_hits ?? ev.consec_hits ?? prev?.nov8_hits ?? 0
    );
    const wfgApp = Number(ev.wait_governor_applied || 0);
    const wfgSpr = Number(ev.wait_governor_spared_high_conf || 0);
    const triggered = Boolean(ev.triggered || ev.nudge_close_think);
    const mode = String(ev.mode || state.mode || "monitor");

    const sample = {
      ts: ev.ts || Date.now() / 1000,
      p_loop: pLoop,
      peak_p_loop: ev.peak_p_loop !== undefined && ev.peak_p_loop !== null ? Number(ev.peak_p_loop) : pLoop,
      h_top20: h20 !== undefined && h20 !== null ? Number(h20) : null,
      nov8_hits: nov8Hits,
      phase1_nov8_hits: nov8Hits,
      phase1_nov8_window: nov8Win,
      loop_hits: Number(ev.loop_hits ?? nov8Hits),
      wait_governor_applied: wfgApp,
      wait_governor_spared_high_conf: wfgSpr,
      triggered,
      nudge_close_think: Boolean(ev.nudge_close_think || triggered),
      mode,
      profile: ev.profile || state.profile?.active || "python",
      reasoning_tokens: Number(ev.reasoning_tokens || 0),
    };

    state.samples = [...state.samples, sample].slice(-64);
    state.latest = sample;
    state.nov8_window = nov8Win;
    state.totals.samples_recorded = Number(state.totals.samples_recorded || 0) + 1;
    if (sample.h_top20 !== null) state.totals.last_h_top20 = sample.h_top20;
    if (sample.peak_p_loop !== null) {
      state.totals.peak_p_loop =
        state.totals.peak_p_loop === null
          ? sample.peak_p_loop
          : Math.max(Number(state.totals.peak_p_loop), sample.peak_p_loop);
    }
    if (wfgApp > 0) {
      const prevApp = Number(prev?.wait_governor_applied || 0);
      const deltaApp = prev && wfgApp >= prevApp && prevApp > 0 ? wfgApp - prevApp : wfgApp;
      state.totals.wait_governor_applied = Number(state.totals.wait_governor_applied || 0) + Math.max(0, deltaApp);
    }
    if (wfgSpr > 0) {
      const prevSpr = Number(prev?.wait_governor_spared_high_conf || 0);
      const deltaSpr = prev && wfgSpr >= prevSpr && prevSpr > 0 ? wfgSpr - prevSpr : wfgSpr;
      state.totals.wait_governor_spared_high_conf =
        Number(state.totals.wait_governor_spared_high_conf || 0) + Math.max(0, deltaSpr);
    }
    if (triggered) {
      state.totals.triggers = Number(state.totals.triggers || 0) + 1;
    }

    renderPill();
    if (isOpen) renderPopover();
  }

  function renderPill() {
    if (!pillEl) return;
    pillEl.classList.remove("hidden");
    pillEl.setAttribute("aria-expanded", isOpen ? "true" : "false");

    const latest = state.latest || (state.samples.length ? state.samples[state.samples.length - 1] : null);
    const mode = state.mode || "monitor";
    const pVal = latest && latest.p_loop !== null && latest.p_loop !== undefined ? Number(latest.p_loop).toFixed(2) : null;
    const hits = Number(latest?.nov8_hits ?? latest?.phase1_nov8_hits ?? 0);
    const win = Number(latest?.phase1_nov8_window || state.nov8_window || 12);
    const wfgApp = Number(state.totals?.wait_governor_applied || latest?.wait_governor_applied || 0);
    const triggered = Boolean(latest?.triggered || latest?.nudge_close_think || (pVal !== null && Number(pVal) >= state.threshold_p_loop));

    let label = `p_loop ${pVal ?? "—"} · ${mode}`;
    if (triggered) {
      label = `⚠ p_loop ${pVal ?? "—"} · ${hits}/${win}`;
    } else if (pVal !== null) {
      label = `p_loop ${pVal} · ${hits}/${win}`;
    }
    if (wfgApp > 0) {
      label += ` · WFG ${wfgApp}`;
    }

    pillEl.textContent = label;
    pillEl.className = `pill loop-pill-btn ${
      triggered ? "pill-loop-alert" : pVal !== null ? "pill-loop-ok" : "pill-muted"
    } ${isOpen ? "open" : ""}`;
    pillEl.title = `Live Reasoning Oscilloscope · mode=${mode} · p_loop=${pVal ?? "—"} · H_top20=${fmtNum(latest?.h_top20)} · hits=${hits}/${win} · WFG applied=${wfgApp} — click to inspect & toggle Off/Monitor/Nudge`;
  }

  async function setMode(nextMode) {
    if (savingMode || !VALID_MODES.includes(nextMode)) return;
    savingMode = true;
    renderPopover();
    try {
      const res = await sdk.runtime.setLoopBreakerMode(nextMode);
      state.mode = String(res.mode || res.loop_breaker_mode || nextMode);
      if (res.reasoningTelemetry) {
        syncFromServerState({ reasoningTelemetry: res.reasoningTelemetry });
      }
      showBreadcrumb(`Loop breaker mode → ${MODE_LABELS[state.mode] || state.mode} (0 brick invalidation)`);
    } catch (err) {
      showBreadcrumb(`Loop breaker mode update failed: ${err.message}`);
    } finally {
      savingMode = false;
      renderPill();
      if (isOpen) renderPopover();
    }
  }

  function renderPopover() {
    if (!popoverEl) return;
    if (!isOpen) {
      popoverEl.classList.add("hidden");
      return;
    }
    popoverEl.classList.remove("hidden");

    const latest = state.latest || (state.samples.length ? state.samples[state.samples.length - 1] : null);
    const mode = state.mode || "monitor";
    const hits = Number(latest?.nov8_hits ?? latest?.phase1_nov8_hits ?? 0);
    const win = Number(latest?.phase1_nov8_window || state.nov8_window || 12);
    const wfgApplied = Number(state.totals?.wait_governor_applied || latest?.wait_governor_applied || 0);
    const wfgSpared = Number(state.totals?.wait_governor_spared_high_conf || latest?.wait_governor_spared_high_conf || 0);
    const activeProf = latest?.profile || state.profile?.active || "python";
    const pCur = latest?.p_loop;
    const hCur = latest?.h_top20 ?? state.totals?.last_h_top20;

    const modeButtons = VALID_MODES.map((m) => {
      const active = mode === m;
      return `<button type="button" class="osc-seg-btn ${active ? "active" : ""} mode-${m}" data-osc-mode="${m}" ${savingMode ? "disabled" : ""} aria-pressed="${active ? "true" : "false"}">${esc(MODE_LABELS[m])}</button>`;
    }).join("");

    popoverEl.innerHTML = `
      <div class="osc-hdr">
        <div class="osc-title">
          <span>📈 Reasoning Oscilloscope</span>
          <span class="badge">${esc(activeProf)}</span>
        </div>
        <button type="button" class="btn btn-xs" id="osc-close-btn" title="Close (Esc)">✕</button>
      </div>

      <div class="osc-legend-row">
        <span class="osc-leg-item"><span class="osc-swatch osc-swatch-ploop"></span>p_loop: <strong>${esc(fmtNum(pCur))}</strong></span>
        <span class="osc-leg-item"><span class="osc-swatch osc-swatch-h20"></span>H_top20: <strong>${esc(fmtNum(hCur))}</strong></span>
        <span class="osc-leg-item muted-label">pk ${esc(fmtNum(state.totals?.peak_p_loop))}</span>
      </div>

      <div class="osc-chart-frame">
        ${renderOscilloscopeSvg(state.samples, { threshold: state.threshold_p_loop, mode })}
      </div>

      <div class="osc-badges-row">
        <span class="badge ${hits >= Math.ceil(win * 0.5) ? "badge-warn" : "badge-T1"}" title="Phase-1 nov8 sliding window hits">hits ${esc(hits)}/${esc(win)}</span>
        <span class="badge ${wfgApplied > 0 ? "badge-danger" : ""}" title="R1-0 Wait-Frequency Governor interventions applied">R1-0 WFG Applied: ${esc(wfgApplied)}</span>
        <span class="badge ${wfgSpared > 0 ? "badge-emerald" : ""}" title="High-confidence reasoning steps spared by R1-0 WFG">Spared (High-Conf): ${esc(wfgSpared)}</span>
      </div>

      <div class="osc-mode-row">
        <span class="osc-mode-lbl">Loop Breaker</span>
        <div class="osc-seg-group" role="group" aria-label="Loop breaker operating mode">
          ${modeButtons}
        </div>
      </div>
    `;

    popoverEl.querySelector("#osc-close-btn")?.addEventListener("click", (ev) => {
      ev.stopPropagation();
      close();
    });
    popoverEl.querySelectorAll("[data-osc-mode]").forEach((btn) => {
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        setMode(btn.dataset.oscMode);
      });
    });
  }

  function open() {
    isOpen = true;
    renderPill();
    renderPopover();
  }

  function close() {
    if (!isOpen) return;
    isOpen = false;
    renderPill();
    renderPopover();
  }

  function toggle() {
    if (isOpen) close();
    else open();
  }

  pillEl?.addEventListener("click", (ev) => {
    ev.stopPropagation();
    toggle();
  });

  const onDocClick = (ev) => {
    if (!isOpen) return;
    if (ev.target.closest(".loop-osc-anchor")) return;
    close();
  };
  const onDocKey = (ev) => {
    if (ev.key === "Escape" && isOpen) {
      close();
    }
  };
  document.addEventListener("click", onDocClick);
  document.addEventListener("keydown", onDocKey);

  renderPill();

  return {
    syncFromServerState,
    pushLiveSample,
    open,
    close,
    toggle,
    isOpen: () => isOpen,
    destroy() {
      document.removeEventListener("click", onDocClick);
      document.removeEventListener("keydown", onDocKey);
    },
  };
}

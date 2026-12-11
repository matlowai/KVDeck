/**
 * KVLink Studio — Multi-Agent DAW / Perfetto Track Groups + Agent Phase-Transition Waterfall,
 * Interval-Packed Transient Scout Pool, Cross-Lane SIGKV Curtains, Brick Spotlight,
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

/**
 * Greedy interval-packing (bin-packing) so N overlapping ephemeral scouts/micro-agents
 * pack cleanly into K = peak_concurrent reusable horizontal slots with zero overlap or jitter.
 */
function packIntervalSlots(spans, padMs = 60) {
  const sorted = [...spans].sort((a, b) => (a.start_ms - b.start_ms) || (a.end_ms - b.end_ms));
  const slotEnds = [];
  const slots = [];
  for (const sp of sorted) {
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
    slotEnds[placed] = Math.max(slotEnds[placed], sp.end_ms);
  }
  return slots;
}

export function mountTimelineDawPanel(container, sdk) {
  let timelineData = null;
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

  container.innerHTML = `
    <div class="daw-root">
      <div class="daw-transport" role="toolbar" aria-label="DAW and Waterfall Timeline transport">
        <div class="daw-transport-left">
          <div class="daw-mode-seg" role="tablist" aria-label="Timeline visualization mode">
            <button type="button" class="daw-mode-btn active" role="tab" aria-selected="true" data-daw-view="tracks" title="Collapsible Agent Track Groups + Interval-Packed Transient Pool + Cross-Lane Curtains">🎞 Track Groups</button>
            <button type="button" class="daw-mode-btn" role="tab" aria-selected="false" data-daw-view="waterfall" title="Agent Phase-Transition Waterfall (KV → Think → Tools → Think → Output)">📊 Agent Waterfall</button>
          </div>
          <span id="daw-playhead-badge" class="badge">Live</span>
          <span id="daw-summary-meta" class="muted-label">0 spans</span>
        </div>
        <div class="daw-transport-actions">
          <div class="daw-zoom-group" role="group" aria-label="Timeline zoom">
            <button type="button" class="btn btn-xs daw-zoom-btn active" data-daw-zoom="1">Fit</button>
            <button type="button" class="btn btn-xs daw-zoom-btn" data-daw-zoom="2">2×</button>
            <button type="button" class="btn btn-xs daw-zoom-btn" data-daw-zoom="4">4×</button>
          </div>
          <button type="button" id="daw-btn-scout" class="btn btn-xs btn-accent" title="Run a short-lived transient KV-Remix Blind-Spot Scout across unmounted repo files">🔭 Blind-Spot Scout</button>
          <button type="button" id="daw-btn-simload" class="btn btn-xs" title="Load a clearly labeled synthetic 10-agent × 40-transient-scout swarm preview to stress-test Track Groups &amp; Waterfall">⚡ 10×40 Preview</button>
          <button type="button" id="daw-btn-refresh" class="btn btn-xs" aria-label="Refresh timeline">↻</button>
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

      <div class="daw-filter-bar" role="toolbar" aria-label="Signal, Solo and Brick Spotlight filters">
        <div class="daw-filter-chips" role="group" aria-label="Signal filter">
          <button type="button" class="daw-filter-chip active" data-daw-sig="all" aria-pressed="true">All</button>
          <button type="button" class="daw-filter-chip" data-daw-sig="hits" aria-pressed="false" title="Hide quiet NONE transient scouts — highlight hits &amp; warnings">★ Hits Only</button>
          <button type="button" class="daw-filter-chip" data-daw-sig="warn" aria-pressed="false" title="Highlight p_loop spikes, cutoffs &amp; tool errors">⚠ Warn / Err</button>
        </div>
        <span id="daw-solo-pill-wrap"></span>
        <span id="daw-sim-badge-wrap"></span>
        <input
          id="daw-file-spotlight"
          type="search"
          class="input-compact daw-spotlight-input"
          aria-label="Spotlight agents and scouts touching a file or brick"
          placeholder="🔦 Spotlight file/brick (e.g. auth_engine.py)…"
        />
      </div>

      <div class="daw-canvas-scroll" id="daw-canvas-scroll" tabindex="0" role="region" aria-label="Multi-agent execution timeline">
        <div class="daw-canvas-inner" id="daw-canvas-inner">
          <div class="muted-label" style="padding:18px;">Send a chat message, run a Blind-Spot Scout, or click <strong>⚡ 10×40 Preview</strong> to explore the multi-agent timeline.</div>
        </div>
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
  `;

  const playheadBadge = container.querySelector("#daw-playhead-badge");
  const summaryMeta = container.querySelector("#daw-summary-meta");
  const soloPillWrap = container.querySelector("#daw-solo-pill-wrap");
  const simBadgeWrap = container.querySelector("#daw-sim-badge-wrap");
  const canvasInner = container.querySelector("#daw-canvas-inner");
  const inspectorMeta = container.querySelector("#daw-inspector-meta");
  const inspectorBody = container.querySelector("#daw-inspector-body");
  const scoutDrawer = container.querySelector("#daw-scout-drawer");
  const scoutStatus = container.querySelector("#daw-scout-status");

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

  function buildCurtainsHtml(curtains, totalMs, showLabels = false) {
    return (curtains || [])
      .map((c) => {
        const leftPct = Math.max(0, Math.min(99.2, (c.start_ms / totalMs) * 100));
        const dim = fileSpotlight && !(c.touched_files || []).some((f) => f.toLowerCase().includes(fileSpotlight.toLowerCase())) && !c.label.toLowerCase().includes(fileSpotlight.toLowerCase());
        return `
          <div class="daw-curtain ${dim ? "is-dim" : ""}" style="left:${leftPct.toFixed(2)}%;" title="${esc(c.label)}">
            ${showLabels ? `<button type="button" class="daw-curtain-flag" data-daw-span="${esc(c.span_id)}" aria-label="${esc(c.label)}">⚡</button>` : ""}
          </div>
        `;
      })
      .join("");
  }

  function renderClipHtml(sp, totalMs, extraCls = "") {
    const leftPct = Math.max(0, Math.min(99.1, (sp.start_ms / totalMs) * 100));
    const rawW = Math.max(0.65, ((sp.end_ms - sp.start_ms) / totalMs) * 100);
    const wPct = Math.min(100 - leftPct, rawW);
    const isSel = sp.span_id === selectedSpanId;
    const spotlightOn = Boolean(fileSpotlight.trim());
    const matched = spanMatchesSpotlight(sp);
    const dimCls = spotlightOn ? (matched ? "is-spotlight" : "is-dim") : "";
    const mutedCls = sp.lane_kind === "transient" && sp.signal_level === "none" ? "daw-clip-muted" : "";
    const hitCls = sp.signal_level === "hit" ? "daw-clip-hit" : "";
    return `
      <button
        type="button"
        class="daw-clip daw-clip-${esc(sp.track)} daw-status-${esc(sp.status || "ok")} ${mutedCls} ${hitCls} ${dimCls} ${isSel ? "selected" : ""} ${extraCls}"
        style="left:${leftPct.toFixed(2)}%; width:${wPct.toFixed(2)}%;"
        data-daw-span="${esc(sp.span_id)}"
        data-daw-frame="${esc(sp.frame_id || "")}"
        aria-label="${esc(`${sp.agent_id} ${sp.track}: ${sp.label} (${fmtMs(sp.duration_ms)}, status ${sp.status})`)}"
        title="${esc(`[${sp.agent_id}] ${sp.label} · ${fmtMs(sp.duration_ms)}${sp.tokens ? ` · ${fmtTok(sp.tokens)} tok` : ""}${sp.target_agent_id ? ` → ${sp.target_agent_id}` : ""}`)}"
      >
        <span class="daw-clip-lbl">${esc(sp.label)}</span>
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
    return `
      <div
        class="daw-clip daw-phase-seg daw-clip-${esc(sp.track)} daw-status-${esc(sp.status || "ok")} ${dimCls} ${isSel ? "selected" : ""}"
        style="left:${leftPct.toFixed(2)}%; width:${wPct.toFixed(2)}%;"
        data-daw-span="${esc(sp.span_id)}"
        data-daw-frame="${esc(sp.frame_id || "")}"
        title="${esc(`[${sp.agent_id}] ${sp.label} · ${fmtMs(sp.duration_ms)}${sp.tokens ? ` · ${fmtTok(sp.tokens)} tok` : ""}`)}"
      >
        <span class="daw-clip-lbl">${esc(sp.label)}</span>
      </div>
    `;
  }

  function renderTrackGroupsView(spans, totalMs, agents, transients, curtains, causalEdges, playheadPct, ticksHtml) {
    const widthPct = Math.max(100, zoomFactor * 100);
    const globalSpans = spans.filter((s) => s.lane_kind === "global" && s.kind !== "hotswap");
    const sharedKvSpans = spans.filter((s) => s.track === "kv_bus" && (s.kind === "hotswap" || s.lane_kind === "global"));
    const selSpan = spans.find((s) => s.span_id === selectedSpanId) || null;
    const highlightedTargetAgent = selSpan?.target_agent_id || (selSpan?.lane_kind === "agent" ? selSpan.agent_id : null);

    // 1. Pinned Global Band (User, Rewinds, Forks, Cross-Lane SIGKV Broadcast Curtains)
    const globalRow = `
      <div class="daw-lane daw-lane-global">
        <div class="daw-lane-hdr daw-hdr-wide">
          <span class="daw-lane-icon" aria-hidden="true">◆</span>
          <span class="daw-lane-name">USER &amp; EVENTS</span>
          <span class="daw-lane-count">${globalSpans.length}</span>
        </div>
        <div class="daw-lane-track">
          <div class="daw-playhead-line" style="left:${playheadPct.toFixed(2)}%"></div>
          ${buildCurtainsHtml(curtains, totalMs, true)}
          ${globalSpans.map((sp) => renderClipHtml(sp, totalMs)).join("") || `<span class="daw-lane-empty">—</span>`}
        </div>
      </div>
    `;

    // 2. Shared 1x VRAM KV Pool Band
    const kvPoolSpans = sharedKvSpans.length ? sharedKvSpans : spans.filter((s) => s.track === "kv_bus").slice(0, 30);
    const kvPoolRow = `
      <div class="daw-lane daw-lane-global">
        <div class="daw-lane-hdr daw-hdr-wide" title="Shared 1x physical VRAM mounts &amp; broadcast swaps across all agents">
          <span class="daw-lane-icon" aria-hidden="true">⚡</span>
          <span class="daw-lane-name">SHARED KV POOL</span>
          <span class="daw-lane-count">${kvPoolSpans.length}</span>
        </div>
        <div class="daw-lane-track">
          <div class="daw-playhead-line" style="left:${playheadPct.toFixed(2)}%"></div>
          ${buildCurtainsHtml(curtains, totalMs, false)}
          ${kvPoolSpans.map((sp) => renderClipHtml(sp, totalMs)).join("") || `<span class="daw-lane-empty">—</span>`}
        </div>
      </div>
    `;

    // 3. Collapsible Persistent Agent Track Groups (10 agents = 10 crisp 34px compound rows!)
    const visibleAgents = soloAgentId ? agents.filter((a) => a.agent_id === soloAgentId) : agents;
    const agentRowsHtml = visibleAgents
      .map((ag) => {
        const isExpanded = expandedAgents.has(ag.agent_id);
        const isSolo = soloAgentId === ag.agent_id;
        const isCausalTarget = highlightedTargetAgent && highlightedTargetAgent === ag.agent_id;
        const agSpans = spans.filter((s) => s.lane_kind === "agent" && s.agent_id === ag.agent_id && spanMatchesSignal(s));
        const incomingHits = (causalEdges || []).filter((e) => e.to_agent_id === ag.agent_id);
        const landingDots = incomingHits
          .map((e) => {
            const lp = Math.max(0, Math.min(99, (e.at_ms / totalMs) * 100));
            return `<button type="button" class="daw-causal-pin" style="left:${lp.toFixed(2)}%;" data-daw-span="${esc(e.from_span_id)}" title="Causal signal from ${esc(e.from_agent_id)}: ${esc(e.label)}" aria-label="Causal scout hit into ${esc(ag.agent_id)}">★</button>`;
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
                    ${buildCurtainsHtml(curtains, totalMs, false)}
                    ${pSpans.map((sp) => renderClipHtml(sp, totalMs)).join("") || `<span class="daw-lane-empty">—</span>`}
                  </div>
                </div>
              `;
            }).join("")
          : "";

        return `
          <div class="daw-lane daw-lane-agent ${isCausalTarget ? "is-causal-target" : ""}">
            <div class="daw-lane-hdr daw-hdr-wide">
              <button type="button" class="daw-exp-btn" data-daw-expand-agent="${esc(ag.agent_id)}" aria-expanded="${isExpanded ? "true" : "false"}" aria-label="Expand ${esc(ag.agent_id)} phase sub-tracks">${isExpanded ? "▾" : "▸"}</button>
              <button type="button" class="daw-solo-btn ${isSolo ? "active" : ""}" data-daw-solo-agent="${esc(ag.agent_id)}" aria-pressed="${isSolo ? "true" : "false"}" title="Solo ${esc(ag.agent_id)} + its transient scouts">S</button>
              <span class="daw-lane-name" title="${esc(ag.agent_id)} (${ag.touched_files.join(", ")})">${esc(ag.agent_id)}</span>
              ${statusDot}
              <span class="daw-lane-count">${ag.span_count}</span>
            </div>
            <div class="daw-lane-track">
              <div class="daw-playhead-line" style="left:${playheadPct.toFixed(2)}%"></div>
              ${buildCurtainsHtml(curtains, totalMs, false)}
              ${agSpans.map((sp) => renderPhaseSegHtml(sp, totalMs)).join("") || `<span class="daw-lane-empty">—</span>`}
              ${landingDots}
            </div>
          </div>
          ${subTracksHtml}
        `;
      })
      .join("");

    // 4. Greedy Interval-Packed Transient Pool (Scouts + Micro-Agents — 40 scouts in ~4 rows!)
    const filteredTransients = transients.filter((s) => {
      if (!spanMatchesSignal(s)) return false;
      if (soloAgentId && s.target_agent_id && s.target_agent_id !== soloAgentId) return false;
      return true;
    });
    const padMs = Math.max(40, totalMs * 0.008);
    const packedSlots = packIntervalSlots(filteredTransients, padMs);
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
                  ${buildCurtainsHtml(curtains, totalMs, false)}
                  ${slotClips.map((sp) => renderClipHtml(sp, totalMs, "daw-clip-compact")).join("")}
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
        ${globalRow}
        ${kvPoolRow}
        ${agentRowsHtml}
        ${poolSectionHtml}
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

        const summaryRow = `
          <div class="wf-row wf-row-group">
            <div class="wf-col-name">
              <button type="button" class="daw-exp-btn" data-wf-toggle="${esc(ag.agent_id)}" aria-expanded="${isOpen ? "true" : "false"}" aria-label="Expand ${esc(ag.agent_id)} waterfall">${isOpen ? "▾" : "▸"}</button>
              <button type="button" class="daw-solo-btn ${soloAgentId === ag.agent_id ? "active" : ""}" data-daw-solo-agent="${esc(ag.agent_id)}" aria-pressed="${soloAgentId === ag.agent_id ? "true" : "false"}" title="Solo ${esc(ag.agent_id)}">S</button>
              <div class="wf-ag-meta">
                <strong>${esc(ag.agent_id)}</strong>
                <span class="wf-flow-chain" title="Phase transitions">${esc(flowChain)}</span>
              </div>
            </div>
            <div class="wf-col-bar">
              <div class="daw-playhead-line" style="left:${playheadPct.toFixed(2)}%"></div>
              ${buildCurtainsHtml(curtains, totalMs, false)}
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
                      <button type="button" class="wf-label-btn" data-daw-span="${esc(sp.span_id)}" data-daw-frame="${esc(sp.frame_id || "")}" title="${esc(sp.label)}">${esc(sp.label)}</button>
                    </div>
                    <div class="wf-col-bar">
                      <div class="daw-playhead-line" style="left:${playheadPct.toFixed(2)}%"></div>
                      ${buildCurtainsHtml(curtains, totalMs, false)}
                      ${renderClipHtml(sp, totalMs, "daw-clip-compact")}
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

    // Unattached transient scouts (no target_agent_id)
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
              <button type="button" class="wf-label-btn" data-daw-span="${esc(sp.span_id)}" data-daw-frame="${esc(sp.frame_id || "")}">${esc(sp.label)}</button>
            </div>
            <div class="wf-col-bar">${renderClipHtml(sp, totalMs, "daw-clip-compact")}</div>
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
        ${agentSections}
        ${orphanHtml}
      </div>
    `;
  }

  function renderCanvas() {
    const spans = timelineData?.spans || [];
    const totalMs = Math.max(250, Number(timelineData?.total_ms || 0));
    const frames = timelineData?.frames || [];
    const agents = timelineData?.agents || [];
    const transients = spans.filter((s) => s.lane_kind === "transient");
    const curtains = timelineData?.curtains || [];
    const causalEdges = timelineData?.causal_edges || [];
    const tStats = timelineData?.transient_stats || { total_count: transients.length, hit_count: 0, peak_concurrent: 0 };

    summaryMeta.textContent = `${agents.length} agent(s) · ${tStats.total_count} transient (${tStats.hit_count}★, peak ${tStats.peak_concurrent}) · ${fmtMs(totalMs)}`;
    if (simBadgeWrap) {
      simBadgeWrap.innerHTML = timelineData?.has_synthetic_preview
        ? `<span class="badge badge-warn" title="Synthetic stress-test load preview — not live GPU execution">SYNTHETIC 10×40 PREVIEW</span>`
        : "";
    }

    if (!spans.length) {
      canvasInner.innerHTML = `<div class="muted-label" style="padding:18px;">No spans recorded yet. Send a prompt, run <strong>🔭 Blind-Spot Scout</strong>, or click <strong>⚡ 10×40 Preview</strong> to see 10 parallel agents + 40 transient scouts in both views.</div>`;
      playheadBadge.textContent = "Empty";
      return;
    }

    const tickCount = viewMode === "waterfall" ? 4 : 6;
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

    // Wire expand/collapse, solo, pool toggle & span click selection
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
                ? `<details class="daw-diff-details"><summary>View disk diff (T${Number(frame.turn_index) + 1} → live)</summary><pre class="daw-pre">${esc(d.diff_preview)}</pre></details>`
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
        ${afterMd ? `<details class="daw-diff-details" open><summary>Frozen W0 Markdown @ Turn ${Number(frame.turn_index) + 1}</summary><pre class="daw-pre">${esc(afterMd)}</pre></details>` : ""}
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
            </div>
            <pre class="daw-pre">${esc(bodyTxt)}</pre>
            ${a.thinking ? `<details class="daw-diff-details"><summary>Transient &lt;think&gt; trace (${a.thinking.length} chars)</summary><pre class="daw-pre">${esc(a.thinking)}</pre></details>` : ""}
          </div>
        `;
        inspectorBody.querySelector("#daw-btn-inject-w0")?.addEventListener("click", async () => {
          await sdk.kv.updateMemory([{ op: "add", section: "verified_facts", text: w0Fact }]);
          await sdk.refreshState();
          scoutStatus.textContent = "Injected scout finding into live W0 working memory.";
        });
        inspectorBody.querySelector("#daw-btn-mount-scout-files")?.addEventListener("click", async () => {
          for (const fp of files) {
            try {
              await sdk.kv.mountFile(fp, "T1");
            } catch {}
          }
          await sdk.refreshState();
        });
        inspectorBody.querySelector("#daw-btn-solo-target")?.addEventListener("click", () => {
          soloAgentId = selSpan.target_agent_id;
          renderSoloPill();
          renderCanvas();
        });
        return;
      }

      const parts = [];
      if (selSpan) {
        parts.push(`
          <div class="daw-w0-card">
            <div class="section-hdr"><span>[${esc(selSpan.agent_id)}] ${esc(selSpan.label)}</span><span class="badge">${esc(selSpan.track)} · ${esc(fmtMs(selSpan.duration_ms))}</span></div>
            ${selSpan.touched_files?.length ? `<div class="muted-label"><strong>Files:</strong> ${esc(selSpan.touched_files.join(", "))}</div>` : ""}
            <pre class="daw-pre">${esc(JSON.stringify(selSpan.attributes || {}, null, 2))}</pre>
          </div>
        `);
      }
      if (frame) {
        const thinkTxt = frame.thinking_text || "";
        const tevs = frame.exec_trace?.tool_events || frame.receipt?.tool_events || frame.receipt?.tool_calls || [];
        parts.push(`
          <details class="daw-diff-details" ${thinkTxt ? "open" : ""}>
            <summary>Archived &lt;think&gt; trace (${thinkTxt ? `${thinkTxt.length} chars` : "none captured"})</summary>
            <pre class="daw-pre">${esc(thinkTxt || "(no <think> stream captured on this turn)")}</pre>
          </details>
        `);
        if (tevs.length) {
          parts.push(`
            <details class="daw-diff-details" open>
              <summary>Tool Call Waterfall (${tevs.length} calls)</summary>
              <pre class="daw-pre">${esc(JSON.stringify(tevs, null, 2))}</pre>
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
      const targetTurn = frame ? Number(frame.turn_index) : Math.max(0, (timelineData?.frames?.length || 1) - 1);
      inspectorBody.innerHTML = `
        <form id="daw-harness-form" class="daw-harness-form">
          <div class="muted-label">Fork a sibling shared-VRAM branch from <strong>Turn ${targetTurn}</strong> with a controlled harness tweak to compare Turn ${targetTurn + 1} vs Turn ${targetTurn + 1}' side by side:</div>
          <div class="daw-harness-grid">
            <label>DPO Scale
              <input id="dh-dpo" type="number" step="0.05" min="0" max="0.60" class="input-compact" value="${esc(rp.dpo_scale ?? 0.35)}" />
            </label>
            <label>Loop Profile
              <select id="dh-loop" class="select-compact">
                <option value="auto">auto</option>
                <option value="pooled_multilang">pooled_multilang</option>
                <option value="python">python</option>
                <option value="js-ts">js-ts</option>
                <option value="rust">rust</option>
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
            <button type="submit" class="btn btn-xs btn-accent">⑂ Fork Branch &amp; Apply Override</button>
          </div>
        </form>
      `;
      inspectorBody.querySelector("#daw-harness-form")?.addEventListener("submit", async (ev) => {
        ev.preventDefault();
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
        await sdk.chat.fork(tid, `Harness Replay @T${targetTurn}`, {
          turnIndex: targetTurn,
          harnessOverrides: overrides,
        });
        inspectedFrame = null;
        selectedFrameId = null;
        notifyBanner();
        await sdk.refreshState();
        await refresh();
      });
    }
  }

  async function refresh() {
    if (loading) return;
    loading = true;
    try {
      const tid = sdk.getState()?.activeThreadId || null;
      timelineData = await sdk.timeline.get(tid);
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

  container.querySelector("#daw-btn-refresh")?.addEventListener("click", () => refresh());
  container.querySelector("#daw-btn-simload")?.addEventListener("click", async () => {
    try {
      const tid = sdk.getState()?.activeThreadId || null;
      timelineData = await sdk.timeline.simulateLoad({ nAgents: 10, nTransient: 40, threadId: tid });
      expandedAgents.clear(); // Show all 10 compact agent rows + packed 4-row Transient Pool together!
      selectedSpanId = "sp_sim_tr_01";
      activeSubTab = "span";
      syncInspectorTabButtons();
      renderSoloPill();
      renderCanvas();
      renderInspector();
    } catch {}
  });
  container.querySelector("#daw-btn-scout")?.addEventListener("click", () => {
    scoutDrawer.classList.toggle("hidden");
  });
  container.querySelector("#daw-scout-cancel")?.addEventListener("click", () => {
    scoutDrawer.classList.add("hidden");
  });
  container.querySelector("#daw-scout-submit")?.addEventListener("click", async () => {
    if (scoutRunning) return;
    scoutRunning = true;
    scoutStatus.textContent = "Running transient KV-Remix Blind-Spot Scout across unmounted files…";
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
      await sdk.refreshState();
      await refresh();
    } catch (err) {
      scoutStatus.textContent = `Scout error: ${err?.message || "Scout failed"}`;
    } finally {
      scoutRunning = false;
    }
  });

  const onInspectTurn = async (ev) => {
    const fid = ev?.detail?.frameId;
    if (!fid) return;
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
  window.addEventListener("kvlink:inspect-turn", onInspectTurn);
  window.addEventListener("kvlink:timetravel-return-live", onReturnLive);

  refresh();

  return {
    refresh,
    destroy() {
      window.removeEventListener("kvlink:inspect-turn", onInspectTurn);
      window.removeEventListener("kvlink:timetravel-return-live", onReturnLive);
    },
  };
}

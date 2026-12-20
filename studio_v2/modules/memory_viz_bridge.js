/**
 * KVDeck Studio v2 — Lazy Memory Lab Visualizers & World-Info 03_indexed Activation Inspector
 *
 * Lazy-imports `v1` visualizers (`/viz_addr_ruler.js`, `/viz_w0_memory.js`, `/viz_timeline_daw.js`,
 * `/viz_swarm_gantt.js`, `/viz_oscilloscope.js`) strictly ON DEMAND when tabs open so cold boot stays fast!
 * Also computes World-Info 03_indexed KV-as-RAM activations (strictly zero offset-0 splicing!).
 */
import { api } from "./api_client.js";
import { escapeHtml, fmtNum } from "./utils.js";

/**
 * Pure helper: evaluate World-Info `03_indexed` activation badges against the latest chat turn
 * in KV-as-RAM (strictly zero offset-0 prefix mutation!).
 */
export function evaluateWorldInfoActivations(l3Layer = {}, { lastPrompt = "", mountedBricks = [] } = {}) {
  const hay = String(lastPrompt || "").toLowerCase();
  const mountedSet = new Set((mountedBricks || []).map((b) => String(typeof b === "string" ? b : b.id || b.file || "")));
  const terms = Array.isArray(l3Layer?.lexicon?.terms) ? l3Layer.lexicon.terms : [];
  const entries = terms.map((t) => {
    const key = String(t.term || "");
    const active = Boolean(key && hay.includes(key.toLowerCase()));
    const estTokens = Math.max(8, Math.ceil((key.length + String(t.notes || t.pronunciation || "").length) / 4));
    return {
      id: `lex:${key}`,
      label: key,
      kind: "lexicon",
      triggers: [key],
      status: active ? "Active this turn" : "Dormant",
      estTokens,
      offsetZeroSplice: false,
    };
  });
  const worldMounts = Array.isArray(l3Layer?.world_mounts?.mounted_bricks) ? l3Layer.world_mounts.mounted_bricks : [];
  for (const m of worldMounts) {
    const id = String(m);
    entries.push({
      id,
      label: id,
      kind: "world_brick",
      triggers: ["Pinned T0 / KV-as-RAM"],
      status: mountedSet.has(id) ? "Pinned T0" : "Active this turn",
      estTokens: 64,
      offsetZeroSplice: false,
    });
  }
  return entries;
}

export function renderWorldInfoInspectorHtml(entries = []) {
  if (!entries.length) {
    return `<div class="muted-xs">Add lexicon terms or mount world bricks to inspect KV-as-RAM trigger activations (zero offset-0 splicing).</div>`;
  }
  return entries
    .map((e) => {
      const cls =
        e.status === "Active this turn"
          ? "pill pill-emerald"
          : e.status === "Pinned T0"
            ? "pill pill-amber"
            : "pill";
      return `
        <div class="fact-row">
          <div>
            <span class="fact-key">${escapeHtml(e.label)}</span>
            <span class="muted-xs mono"> · ${escapeHtml(e.kind)} · ~${e.estTokens} tok</span>
          </div>
          <span class="${cls}">${escapeHtml(e.status)}</span>
        </div>
      `;
    })
    .join("");
}

/**
 * Pure helper: evaluate Sensors pane state truthfully from actual request outcomes.
 * Never maps HTTP 400, network failure, or unmeasured adapter lint to "Nominal" or "0 leaked pages".
 */
export function evaluateSensorsView({ lintResult = null, driftResult = null, resetResult = null, oscLoaded = false } = {}) {
  const allFailed = Boolean(
    lintResult && driftResult && resetResult && !lintResult.ok && !driftResult.ok && !resetResult.ok,
  );
  if (allFailed) {
    return {
      disconnected: true,
      banner: "Sensors disconnected · Retry",
      resetText: "Unreported · sensors disconnected",
      lintText: "Unreported · sensors disconnected",
      driftText: "Unreported · sensors disconnected",
      oscText: oscLoaded ? "Module imported · sensors disconnected" : "Not loaded",
    };
  }

  let resetText = "Waiting for context size";
  if (!resetResult || !resetResult.ok) {
    const errMsg = String(resetResult?.error || "");
    resetText =
      resetResult?.status === 400 || /window|context/i.test(errMsg)
        ? "Reset check failed · missing context size"
        : `Reset check failed · ${errMsg || "request failed"}`;
  } else if (resetResult.data?.ok === false) {
    resetText = `Reset check failed · ${resetResult.data.error || "rejected"}`;
  } else {
    const d = resetResult.data || {};
    if (d.recommendation) resetText = String(d.recommendation);
    else if (d.should_reset) resetText = "Wrap recommended";
    else if (Number(d.window_tokens) > 0) resetText = `Within window · ${fmtNum(d.current_tokens ?? 0)} / ${fmtNum(d.window_tokens)} tok`;
    else resetText = "Waiting for context size";
  }

  let lintText = "No lint observations · Leak count unavailable";
  if (!lintResult || !lintResult.ok) {
    lintText = `Lint read failed · ${lintResult?.error || "unavailable"}`;
  } else if (lintResult.data?.ok === false) {
    lintText = `${(lintResult.data.issues || []).length} lint issues`;
  } else {
    const d = lintResult.data || {};
    const entries = Array.isArray(d.entries) ? d.entries : [];
    const totalExtracted = Number(d.summary?.total_extracted || 0);
    const supported = d.supported !== false;
    const measured = d.measured === true || entries.length > 0 || totalExtracted > 0;
    if (!supported || !measured) {
      lintText = "No lint observations · Leak count unavailable";
    } else {
      lintText = `${fmtNum(totalExtracted)} bricks checked · ${entries.length} entries (leak count unmeasured)`;
    }
  }

  let driftText = "Waiting for drift observations";
  if (!driftResult || !driftResult.ok) {
    driftText = `Drift read failed · ${driftResult?.error || "unavailable"}`;
  } else if (driftResult.data?.ok === false) {
    driftText = `Drift check failed · ${driftResult.data.error || "rejected"}`;
  } else {
    const d = driftResult.data || {};
    const alerts = Array.isArray(d.alerts) ? d.alerts : [];
    const samples = Array.isArray(d.samples) ? d.samples : [];
    const count = Number(d.sample_count ?? d.total_samples ?? samples.length);
    if (d.drift_detected) {
      driftText = `Drift detected · ${alerts.length} alert(s)`;
    } else if (count > 0) {
      driftText = `${alerts.length} alerts · ${count} samples observed`;
    } else {
      driftText = `Waiting for drift observations · ${alerts.length} alerts`;
    }
  }

  return {
    disconnected: false,
    banner: "",
    resetText,
    lintText,
    driftText,
    oscText: oscLoaded ? "Module imported · waiting for loop telemetry" : "Not loaded",
  };
}

/** Lazy-render 4-Zone Page Ruler & W0 Working Memory + Timeline DAW + Swarm Gantt on tab open. */
export function createLazyMemoryVizBridge({ state } = {}) {
  const $ = (id) => document.getElementById(id);
  const loadedMods = {};

  async function safeLazyImport(url) {
    if (loadedMods[url]) return loadedMods[url];
    try {
      const mod = await import(url);
      loadedMods[url] = mod;
      return mod;
    } catch {
      return null;
    }
  }

  async function renderPhysicalRuler() {
    const host = $("memory-addr-ruler-host");
    if (!host) return;
    host.innerHTML = `<div class="muted-xs">Loading 4-Zone Virtual KV Address Ruler…</div>`;
    let vramErr = null;
    const [vram, mod] = await Promise.all([
      api.getVramMap().catch((e) => { vramErr = e; return null; }),
      safeLazyImport("/viz_addr_ruler.js"),
    ]);
    const rulerFn = mod?.renderVirtualAddressRuler || mod?.renderAddrRuler;
    if (typeof rulerFn === "function" && (vram || state.studioState)) {
      host.innerHTML = "";
      try {
        rulerFn(host, state.studioState || vram, { vramMap: vram });
        return;
      } catch {
        // fallback cleanly below
      }
    }
    if (!vram) {
      host.innerHTML = `<div class="muted-xs">VRAM map unavailable (${escapeHtml(vramErr?.message || "waiting for connection")})</div>`;
      return;
    }
    const zones = Array.isArray(vram.virtual_address_zones)
      ? vram.virtual_address_zones
      : Array.isArray(vram.zones)
        ? vram.zones
        : [];
    const freePages = vram.free_pages ?? vram.leak_watch?.free_pages ?? null;
    const totalPages = vram.total_pages ?? state.studioState?.busSlotRibbon?.total_pages ?? null;
    host.innerHTML = `
      <div class="slot-grid">
        <div class="kv-mini"><div class="kv-mini-label">Virtual Address Zones</div><div class="kv-mini-val">${zones.length ? `${zones.length} observed zones` : "No virtual zones reported"}</div></div>
        <div class="kv-mini"><div class="kv-mini-label">Pages / FreePages Leak-Watch</div><div class="kv-mini-val">${totalPages != null ? `${escapeHtml(fmtNum(totalPages))} active` : "Pages unavailable"} · free ${freePages != null ? escapeHtml(String(freePages)) : "unavailable"}</div></div>
      </div>
    `;
  }

  async function renderW0Card() {
    const host = $("memory-w0-host");
    if (!host) return;
    const w0 = state.studioState?.workingMemory || null;
    const sections = w0?.sections && typeof w0.sections === "object" ? w0.sections : {};
    const sectionNames = Object.keys(sections);
    const w0ItemCount =
      typeof w0?.item_count === "number"
        ? w0.item_count
        : sectionNames.reduce((acc, k) => acc + (Array.isArray(sections[k]) ? sections[k].length : 0), 0);
    const episodicFacts = Array.isArray(state.canonicalCore?.canonical_layers?.["02_episodic"]?.facts)
      ? state.canonicalCore.canonical_layers["02_episodic"].facts
      : null;
    if (!w0) {
      host.innerHTML = `<div class="muted-xs">Waiting for W0 Working Memory state from server…</div>`;
      return;
    }
    const secSummary = sectionNames.length
      ? sectionNames.map((k) => `${k}: ${Array.isArray(sections[k]) ? sections[k].length : 0}`).join(" · ")
      : "No W0 sections populated";
    host.innerHTML = `
      <div class="slot-grid">
        <div class="kv-mini"><div class="kv-mini-label">W0 Working Memory (rev ${escapeHtml(String(w0.revision ?? 0))})</div><div class="kv-mini-val">${w0ItemCount} W0 items</div></div>
        <div class="kv-mini"><div class="kv-mini-label">W0 Sections</div><div class="kv-mini-val">${escapeHtml(secSummary)}</div></div>
        ${episodicFacts !== null ? `<div class="kv-mini"><div class="kv-mini-label">02_episodic Layer (Separate)</div><div class="kv-mini-val">${episodicFacts.length} episodic facts</div></div>` : ""}
      </div>
    `;
  }

  async function renderTimelineDaw() {
    const host = $("memory-timeline-host");
    if (!host) return;
    host.innerHTML = `<div class="muted-xs">Lazy-loading Timeline DAW…</div>`;
    let tlErr = null;
    const [tl, mod] = await Promise.all([
      api.getTimeline().catch((e) => { tlErr = e; return null; }),
      safeLazyImport("/viz_timeline_daw.js"),
    ]);
    if (!tl) {
      host.innerHTML = `<div class="muted-xs mono">Timeline disconnected (${escapeHtml(tlErr?.message || "fetch failed")})</div>`;
      return;
    }
    const spans = Array.isArray(tl.spans) ? tl.spans : Array.isArray(tl.frames) ? tl.frames : [];
    const label = mod?.mountTimelineDawPanel ? "Timeline DAW module ready" : "Timeline table";
    host.innerHTML = `<div class="muted-xs mono">${label} · ${spans.length} recorded spans/frames (thread ${escapeHtml(String(tl.thread_id || state.studioState?.activeThreadId || "active"))}).</div>`;
  }

  async function renderSwarmGantt() {
    const host = $("memory-swarm-host");
    if (!host) return;
    host.innerHTML = `<div class="muted-xs">Lazy-loading Swarm Gantt…</div>`;
    const mod = await safeLazyImport("/viz_swarm_gantt.js");
    const gantt = state.studioState?.lastSwarmGantt || state.studioState?.lastSwarmRun?.gantt || null;
    if (mod && typeof mod.renderSwarmGanttMarkup === "function" && gantt) {
      try {
        host.innerHTML = mod.renderSwarmGanttMarkup(gantt);
        return;
      } catch {
        // fallback cleanly
      }
    }
    const laneCount = Array.isArray(gantt?.lanes) ? gantt.lanes.length : 0;
    host.innerHTML = gantt
      ? `<div class="muted-xs mono">Last swarm run · ${laneCount} lane(s) recorded.</div>`
      : `<div class="muted-xs mono">Waiting for swarm run · 0 recorded lanes.</div>`;
  }

  async function renderSensorsAndOscilloscope() {
    const host = $("sensors-inspector-pane");
    if (!host) return;
    const winTokens =
      state.topology?.brain?.active?.context_window ||
      state.capabilities?.limits?.context_tokens ||
      null;
    const curTokens = state.studioState?.busSlotRibbon?.total_tokens ?? 0;
    const wrapRead = (promise) =>
      promise
        .then((data) => ({ ok: true, status: 200, data }))
        .catch((err) => ({ ok: false, status: err?.status ?? 0, error: err?.message || "request failed" }));

    const [lintResult, driftResult, resetResult, oscMod] = await Promise.all([
      wrapRead(api.getHealthLint()),
      wrapRead(api.getReflectionDrift()),
      wrapRead(api.checkLifecycleReset({ currentTokens: curTokens, windowTokens: winTokens })),
      safeLazyImport("/viz_oscilloscope.js"),
    ]);
    const view = evaluateSensorsView({ lintResult, driftResult, resetResult, oscLoaded: Boolean(oscMod) });
    host.innerHTML = `
      ${view.disconnected ? `<div class="kv-mini" style="border-color:var(--amber)"><div class="kv-mini-label">${escapeHtml(view.banner)}</div><button type="button" id="btn-sensors-retry" class="btn btn-secondary btn-xs" style="margin-top:4px">Retry Sensor Reads</button></div>` : ""}
      <div class="kv-mini"><div class="kv-mini-label">Sensor #2 · Hippocampal / Reset</div><div class="kv-mini-val">${escapeHtml(view.resetText)}</div></div>
      <div class="kv-mini"><div class="kv-mini-label">Sensor #5 · Brick Health Lint (64-tok)</div><div class="kv-mini-val">${escapeHtml(view.lintText)}</div></div>
      <div class="kv-mini"><div class="kv-mini-label">Sensor #6 · Envelope / Rehearsal Drift</div><div class="kv-mini-val">${escapeHtml(view.driftText)}</div></div>
      <div class="kv-mini"><div class="kv-mini-label">Oscilloscope (p_loop / Zero-H1)</div><div class="kv-mini-val">${escapeHtml(view.oscText)}</div></div>
    `;
    $("btn-sensors-retry")?.addEventListener("click", () => renderSensorsAndOscilloscope());
  }

  return {
    renderPhysicalRuler,
    renderW0Card,
    renderTimelineDaw,
    renderSwarmGantt,
    renderSensorsAndOscilloscope,
  };
}

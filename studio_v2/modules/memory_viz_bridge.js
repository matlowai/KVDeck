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
    const [vram, mod] = await Promise.all([
      api.getVramMap().catch(() => null),
      safeLazyImport("/viz_addr_ruler.js"),
    ]);
    if (mod && typeof mod.renderAddrRuler === "function" && vram) {
      host.innerHTML = "";
      try {
        mod.renderAddrRuler(host, vram);
        return;
      } catch {
        // fallback cleanly below
      }
    }
    const zones = Array.isArray(vram?.zones) ? vram.zones : [];
    const freePages = vram?.free_pages ?? vram?.leak_watch?.free_pages ?? "—";
    const totalPages = vram?.total_pages ?? state.studioState?.busSlotRibbon?.total_pages ?? 0;
    host.innerHTML = `
      <div class="slot-grid">
        <div class="kv-mini"><div class="kv-mini-label">Virtual Zones</div><div class="kv-mini-val">${zones.length || 4} Zones (Zone 0..3 · ΔL==0 slab)</div></div>
        <div class="kv-mini"><div class="kv-mini-label">Pages / FreePages Leak-Watch</div><div class="kv-mini-val">${escapeHtml(fmtNum(totalPages))} active · free ${escapeHtml(String(freePages))}</div></div>
      </div>
    `;
  }

  async function renderW0Card() {
    const host = $("memory-w0-host");
    if (!host) return;
    const mod = await safeLazyImport("/viz_w0_memory.js");
    const w0 = state.studioState?.workingMemory || state.studioState?.w0 || {};
    if (mod && typeof mod.renderW0Memory === "function") {
      host.innerHTML = "";
      try {
        mod.renderW0Memory(host, w0);
        return;
      } catch {
        // fallback cleanly
      }
    }
    const facts = Array.isArray(state.canonicalCore?.canonical_layers?.["02_episodic"]?.facts)
      ? state.canonicalCore.canonical_layers["02_episodic"].facts
      : [];
    host.innerHTML = `
      <div class="slot-grid">
        <div class="kv-mini"><div class="kv-mini-label">Verified W0 Facts</div><div class="kv-mini-val">${facts.length} active facts</div></div>
        <div class="kv-mini"><div class="kv-mini-label">Capsules / Hypotheses</div><div class="kv-mini-val">${(w0.capsules || []).length} capsules · ${(w0.hypotheses || []).length} active</div></div>
      </div>
    `;
  }

  async function renderTimelineDaw() {
    const host = $("memory-timeline-host");
    if (!host) return;
    host.innerHTML = `<div class="muted-xs">Lazy-loading Timeline DAW…</div>`;
    const [tl, mod] = await Promise.all([
      api.getTimeline().catch(() => null),
      safeLazyImport("/viz_timeline_daw.js"),
    ]);
    if (mod && typeof mod.mountTimelineDAW === "function") {
      host.innerHTML = "";
      try {
        mod.mountTimelineDAW(host, tl || {});
        return;
      } catch {
        // fallback cleanly
      }
    }
    const spans = Array.isArray(tl?.spans) ? tl.spans : [];
    host.innerHTML = `<div class="muted-xs mono">Timeline DAW ready · ${spans.length} recorded spans (KVFR-v1 compatible).</div>`;
  }

  async function renderSwarmGantt() {
    const host = $("memory-swarm-host");
    if (!host) return;
    host.innerHTML = `<div class="muted-xs">Lazy-loading Swarm Gantt…</div>`;
    const mod = await safeLazyImport("/viz_swarm_gantt.js");
    const lanes = state.studioState?.swarmLanes || [];
    if (mod && typeof mod.renderSwarmGantt === "function" && lanes.length) {
      host.innerHTML = "";
      try {
        mod.renderSwarmGantt(host, lanes);
        return;
      } catch {
        // fallback cleanly
      }
    }
    host.innerHTML = `<div class="muted-xs mono">Swarm Gantt idle · ${lanes.length} active C8 lanes (auto-populates on multi-agent fanout).</div>`;
  }

  async function renderSensorsAndOscilloscope() {
    const host = $("sensors-inspector-pane");
    if (!host) return;
    const [lint, drift, reset] = await Promise.all([
      api.getHealthLint().catch(() => null),
      api.getReflectionDrift().catch(() => null),
      api.checkLifecycleReset().catch(() => null),
    ]);
    const oscMod = await safeLazyImport("/viz_oscilloscope.js");
    host.innerHTML = `
      <div class="kv-mini"><div class="kv-mini-label">Sensor #2 · Hippocampal / Reset</div><div class="kv-mini-val">${escapeHtml(reset?.recommendation || (reset?.should_reset ? "Wrap recommended" : "Nominal"))}</div></div>
      <div class="kv-mini"><div class="kv-mini-label">Sensor #5 · Brick Health Lint (64-tok)</div><div class="kv-mini-val">${escapeHtml(lint?.ok === false ? `${(lint.issues || []).length} issues` : "Aligned · 0 leaked pages")}</div></div>
      <div class="kv-mini"><div class="kv-mini-label">Sensor #6 · Envelope / Rehearsal Drift</div><div class="kv-mini-val">${escapeHtml(drift?.status || (drift?.drift_detected ? "Drift detected" : "Nominal"))}</div></div>
      <div class="kv-mini"><div class="kv-mini-label">Oscilloscope (p_loop / Zero-H1)</div><div class="kv-mini-val">${oscMod ? "Module loaded (Off | Monitor | Nudge)" : "Standby"}</div></div>
    `;
  }

  return {
    renderPhysicalRuler,
    renderW0Card,
    renderTimelineDaw,
    renderSwarmGantt,
    renderSensorsAndOscilloscope,
  };
}

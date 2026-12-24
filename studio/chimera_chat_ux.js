/**
 * Chimera Chat UX — Chat-First Default Layout, `.kvcore/` Soul & Episodic Sidebar,
 * 60-Second Setup Wizard, SHY Sleep Consolidation, LCARS Watchdog Defcon Pill,
 * Brain / Telemetry Toggle, Lazy 0%-Idle-GPU 3D Bus (`spatial_lens`), and
 * Audio-Free OpenAI HTTP Fallback Banner.
 *
 * Clean-room Apache-2.0 · Zero external CDN dependencies · Strict CSS variable theming.
 */

const WATCHDOG_POLL_MS = 12000;
const SPATIAL_LENS_DEFAULT_PATH = "/tools/spatial_lens/index.html";
const BRAIN_PREF_KEY = "kvlink-studio-brain-telemetry-open";

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function getHumanToken() {
  return (typeof window !== "undefined" && window.__STUDIO_HUMAN_TOKEN__) || "";
}

async function studioFetchJson(path, { method = "GET", body = null } = {}) {
  const headers = { Accept: "application/json" };
  const tok = getHumanToken();
  if (tok) headers["X-Studio-Human-Token"] = tok;
  const init = { method, headers, credentials: "same-origin" };
  if (body !== null) {
    headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  const resp = await fetch(path, init);
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data?.error || `HTTP ${resp.status} for ${path}`);
  }
  return data;
}

/**
 * Pure helper: compute LCARS Watchdog Defcon pill presentation from `/api/studio/watchdog/status`.
 */
export function renderWatchdogPillState(status = {}) {
  const defcon = String(status?.defcon || status?.alert_level || "GREEN").toUpperCase();
  const alerts = Array.isArray(status?.alerts) ? status.alerts : [];
  const memRaw = status?.metrics?.mem_available_gib ?? status?.mem_available_gib;
  const memVal = Number(memRaw);
  const memTag = Number.isFinite(memVal) ? ` · ${memVal.toFixed(1)}G` : "";
  const alertTag = alerts.length > 0 ? ` (${alerts.length})` : "";
  const cssClass =
    defcon === "RED"
      ? "lcars-defcon-red"
      : defcon === "YELLOW"
        ? "lcars-defcon-yellow"
        : "lcars-defcon-green";
  const detailLines = alerts.length
    ? alerts.map((a) => `${a.severity || defcon}: ${a.message || a.code}`).join(" | ")
    : "All LCARS anomaly checks nominal";
  return {
    defcon,
    label: `LCARS ${defcon}${memTag}${alertTag}`,
    cssClass,
    alertCount: alerts.length,
    title: `LCARSWatchdog Defcon ${defcon} — ${detailLines}`,
  };
}

/**
 * Pure helper: compute lazy 0%-idle-GPU iframe state for `spatial_lens` 3D Bus modal.
 */
export function buildSpatialLensFrameState(isOpen, srcPath = SPATIAL_LENS_DEFAULT_PATH) {
  if (Boolean(isOpen)) {
    return {
      mounted: true,
      src: String(srcPath || SPATIAL_LENS_DEFAULT_PATH),
      idleGpuPct: null,
      statusText: "3D Bus (spatial_lens) active",
    };
  }
  return {
    mounted: false,
    src: "about:blank",
    idleGpuPct: 0,
    statusText: "Idle · 0% GPU (lazy iframe unloaded)",
  };
}

/**
 * Pure helper: parse compact character lines (`Name | Role | visibility`) for 60s Setup Wizard.
 */
export function parseCastLinesForWizard(rawText) {
  const lines = String(rawText || "")
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  return lines.map((line) => {
    const parts = line.split("|").map((p) => p.trim());
    return {
      name: parts[0] || "Companion",
      role: parts[1] || "companion",
      epistemic_visibility: parts[2] || "public",
      notes: parts[3] || "",
    };
  });
}

/**
 * Pure helper: render SHY Sleep Consolidation telemetry badge HTML.
 */
export function renderSleepConsolidationHtml(result = null) {
  if (!result) {
    return `<span class="a11y-hint">Run SHY sleep consolidation to decay stale salience and distill episodic memory.</span>`;
  }
  const decayed = Number(result.decayed_bricks ?? 0);
  const factor = Number(result.decay_factor ?? 0.9);
  const before = Number(result.mean_salience_before ?? 0);
  const after = Number(result.mean_salience_after ?? 0);
  const sha = String(result.core_sha256 || "").slice(0, 12);
  const distilled = result?.distillation?.applied ? " · Soul distilled" : "";
  const refused = result?.distillation?.attempted && !distilled ? result.distillation.error || result.distillation.note || "" : "";
  return `
    <div class="kvcore-sleep-summary">
      <span class="badge badge-emerald">SHY Sleep OK</span>
      <span>${esc(decayed)} brick${decayed === 1 ? "" : "s"} × ${esc(factor.toFixed(2))}</span>
      <span>mean ${esc(before.toFixed(3))} → ${esc(after.toFixed(3))}</span>
      ${sha ? `<code>${esc(sha)}</code>` : ""}
      ${distilled ? `<span class="badge">${esc(distilled.trim())}</span>` : ""}
      ${refused ? `<span class="a11y-hint">${esc(refused)}</span>` : ""}
    </div>
  `;
}

/**
 * Pure helper: render `.kvcore/` Soul & Episodic Memory Sidebar HTML (XSS-safe).
 */
export function renderKvCoreSidebarHtml(layersPayload = null, sleepResult = null) {
  if (!layersPayload || !layersPayload.layers) {
    return `<div class="a11y-hint">Loading active <code>.kvcore/</code> Soul &amp; Episodic Memory…</div>`;
  }
  const soul = layersPayload.layers["01_soul"] || {};
  const episodic = layersPayload.layers["02_episodic"] || {};
  const lexicon = layersPayload.layers["03_lexicon"] || {};
  const procedural = layersPayload.layers["04_procedural"] || {};
  const sha = String(layersPayload.core_sha256 || "").slice(0, 14);
  const facts = Array.isArray(episodic.facts) ? episodic.facts : [];
  const tombCount = Number(episodic.tombstone_count ?? (episodic.tombstones?.length || 0));
  const principles = Array.isArray(soul.principles) ? soul.principles : [];

  const factsHtml = facts.length
    ? facts
        .slice(0, 8)
        .map(
          (f) => `
          <div class="kvcore-sidebar-fact">
            <span class="kvcore-fact-k">${esc(f.key)}</span>
            <span class="kvcore-fact-v">${esc(f.value)}</span>
          </div>`
        )
        .join("")
    : `<div class="a11y-hint">No episodic B10 facts recorded yet.</div>`;

  const principlesHtml = principles.length
    ? `<ul class="kvcore-sidebar-principles">${principles
        .slice(0, 4)
        .map((p) => `<li>${esc(p)}</li>`)
        .join("")}</ul>`
    : "";

  return `
    <div class="kvcore-sidebar-card" data-core-sha="${esc(sha)}">
      <div class="kvcore-sidebar-hdr">
        <strong class="kvcore-sidebar-name">${esc(soul.name || layersPayload.core_id || "Active Soul")}</strong>
        <span class="badge badge-emerald" title="SHA-256 verified .kvcore/ manifest">${esc(sha || "verified")}</span>
      </div>
      ${soul.description ? `<p class="kvcore-sidebar-desc">${esc(soul.description)}</p>` : ""}
      <div class="kvcore-sidebar-meta-row">
        <span class="badge">Voice: ${esc(soul.voice_pack || "hero")}</span>
        <span class="badge">MaxTok: ${esc(Math.round(Number(soul.default_max_tokens || 262144) / 1024))}k</span>
        <span class="badge">Lex: ${esc(lexicon.count ?? 0)}</span>
        <span class="badge">Skills: ${esc(procedural.count ?? 0)}</span>
      </div>
      ${principlesHtml}
    </div>
    <div class="kvcore-sidebar-section">
      <div class="section-hdr">
        <span>02_episodic · Live Facts</span>
        <span class="badge">${esc(facts.length)} facts · ${esc(tombCount)} tomb</span>
      </div>
      <div class="kvcore-sidebar-facts">${factsHtml}</div>
    </div>
    <div id="kvcore-sleep-status" class="kvcore-sleep-status">${renderSleepConsolidationHtml(sleepResult)}</div>
  `;
}

/**
 * Pure helper: render clean audio-free OpenAI HTTP fallback banner when audio GPUs are not attached.
 */
export function renderAudioFallbackBannerHtml(chimeraStatus = null) {
  const mode = String(chimeraStatus?.mode || "loopback");
  const flareActive = Boolean(chimeraStatus?.flare_audio_embeds?.active);
  if (mode === "live" && flareActive) {
    return "";
  }
  return `
    <span class="badge badge-emerald chimera-tier0-pill">Text/Tools Mode (attach GPU organs anytime)</span>
    <span class="chimera-fallback-text">
      <strong>Audio-Free HTTP Chat Active:</strong> Text + Tools + <code>.kvcore/</code> memory run cleanly over standard HTTP with zero audio GPUs attached (attach <code>PlatoEar</code> / <code>flare-h7</code> anytime for Direct Neural Audio voice).
    </span>
    <button id="btn-dismiss-audio-fallback" type="button" class="btn btn-xs" aria-label="Dismiss audio-free notice">Dismiss</button>
  `;
}

/**
 * Initialize Chat-First UX, LCARS Defcon pill, `.kvcore/` Sidebar, 60s Setup Wizard,
 * SHY Sleep Consolidation, Brain/Telemetry toggle, Lazy 3D Bus modal, and Audio-Free banner.
 */
export function initChimeraChatUX({
  sdk,
  announceLive = () => {},
  showBreadcrumb = () => {},
  syncOverlayInert = () => {},
  trapFocusInModal = () => () => {},
  openConfigDrawer = () => {},
  refreshShell = async () => {},
} = {}) {
  const $ = (sel) => document.querySelector(sel);

  let watchdogTimer = null;
  let lastSleepResult = null;
  let lastLayers = null;
  let wizardTrapRelease = null;
  let lensTrapRelease = null;

  // -------------------------------------------------------------------------
  // 1. Chat-First Default Layout & Brain / Telemetry Toggle (9 visualizers)
  // -------------------------------------------------------------------------
  const brainToggleBtn = $("#btn-toggle-brain-telemetry");
  const applyBrainTelemetryState = (isOpen, { persist = true } = {}) => {
    const open = Boolean(isOpen);
    document.body.classList.toggle("chat-first-mode", !open);
    document.body.classList.toggle("brain-telemetry-open", open);
    if (brainToggleBtn) {
      brainToggleBtn.setAttribute("aria-pressed", open ? "true" : "false");
      brainToggleBtn.classList.toggle("btn-accent", open);
      brainToggleBtn.textContent = open ? "🧠 Brain: On" : "🧠 Brain";
    }
    if (persist) {
      try {
        localStorage.setItem(BRAIN_PREF_KEY, open ? "1" : "0");
      } catch {}
    }
  };

  let initialBrainOpen = false;
  try {
    const saved = localStorage.getItem(BRAIN_PREF_KEY);
    if (saved === "1") initialBrainOpen = true;
  } catch {}
  applyBrainTelemetryState(initialBrainOpen, { persist: false });

  brainToggleBtn?.addEventListener("click", () => {
    const nextOpen = document.body.classList.contains("chat-first-mode");
    applyBrainTelemetryState(nextOpen, { persist: true });
    if (nextOpen) {
      const activeWbTab = document.querySelector("#skin-tabbar .wb-tab.active")?.dataset?.wbTab || "";
      const hasKvTab = Boolean(document.querySelector('#skin-tabbar .wb-tab[data-wb-tab="kv_inspector"]'));
      if (hasKvTab && (!activeWbTab || activeWbTab === "editor")) {
        sdk?.ui?.openTab?.("kv_inspector");
      }
    }
    announceLive(nextOpen ? "Brain and Telemetry visualizers shown" : "Switched to Chat-First layout");
  });

  // -------------------------------------------------------------------------
  // 2. LCARS Watchdog Defcon Pill (`GET /api/studio/watchdog/status`)
  // -------------------------------------------------------------------------
  const watchdogPill = $("#lcars-watchdog-pill");
  async function refreshWatchdogStatus() {
    if (!watchdogPill) return null;
    try {
      const data = await studioFetchJson("/api/studio/watchdog/status");
      const view = renderWatchdogPillState(data);
      watchdogPill.textContent = view.label;
      watchdogPill.title = view.title;
      watchdogPill.dataset.defcon = view.defcon;
      watchdogPill.classList.remove("lcars-defcon-green", "lcars-defcon-yellow", "lcars-defcon-red");
      watchdogPill.classList.add(view.cssClass);
      return data;
    } catch {
      watchdogPill.textContent = "LCARS —";
      watchdogPill.title = "LCARSWatchdog status unavailable";
      return null;
    }
  }

  watchdogPill?.addEventListener("click", async () => {
    const data = await refreshWatchdogStatus();
    if (data) {
      const alerts = Array.isArray(data.alerts) ? data.alerts : [];
      const summary = alerts.length
        ? `LCARS ${data.defcon}: ${alerts[0].message}`
        : `LCARS ${data.defcon}: all anomaly sensors nominal`;
      showBreadcrumb(summary);
      announceLive(summary);
    }
  });

  const scheduleWatchdogPoll = () => {
    if (watchdogTimer) clearTimeout(watchdogTimer);
    watchdogTimer = setTimeout(async () => {
      if (typeof document === "undefined" || document.visibilityState !== "hidden") {
        await refreshWatchdogStatus();
      }
      scheduleWatchdogPoll();
    }, WATCHDOG_POLL_MS);
  };

  // -------------------------------------------------------------------------
  // 3. `.kvcore/` Soul & Episodic Memory Sidebar + Quick Dock
  // -------------------------------------------------------------------------
  async function refreshKvCoreSidebar() {
    const host = $("#kvcore-sidebar-body");
    const quickName = $("#kvcore-quick-soul-name");
    const quickSha = $("#kvcore-quick-soul-sha");
    try {
      const layers = await studioFetchJson("/api/studio/core/layers");
      lastLayers = layers;
      if (host) {
        host.innerHTML = renderKvCoreSidebarHtml(layers, lastSleepResult);
      }
      const soul = layers?.layers?.["01_soul"] || {};
      if (quickName) quickName.textContent = soul.name || layers.core_id || "Soul";
      if (quickSha) quickSha.textContent = String(layers.core_sha256 || "").slice(0, 10);
      return layers;
    } catch (err) {
      if (host) {
        host.innerHTML = `<div class="a11y-hint">Unable to load <code>.kvcore/</code>: ${esc(err.message)}</div>`;
      }
      return null;
    }
  }

  $("#btn-refresh-kvcore-sidebar")?.addEventListener("click", () => {
    refreshKvCoreSidebar();
  });
  $("#btn-sidebar-open-kvcore-editor")?.addEventListener("click", () => {
    openConfigDrawer("kvcore");
  });

  // -------------------------------------------------------------------------
  // 4. SHY Sleep Consolidation (`POST /api/studio/memory/sleep_consolidate`)
  // -------------------------------------------------------------------------
  async function runSleepConsolidate({ distillToSoul = false } = {}) {
    const btnMain = $("#btn-sleep-consolidate");
    const btnQuick = $("#btn-quick-sleep-consolidate");
    if (btnMain) btnMain.disabled = true;
    if (btnQuick) btnQuick.disabled = true;
    try {
      const res = await studioFetchJson("/api/studio/memory/sleep_consolidate", {
        method: "POST",
        body: {
          decay_factor: 0.9,
          distill_to_soul: Boolean(distillToSoul),
        },
      });
      lastSleepResult = res;
      const statusHost = $("#kvcore-sleep-status");
      if (statusHost) statusHost.innerHTML = renderSleepConsolidationHtml(res);
      await refreshKvCoreSidebar();
      const msg = `SHY Sleep Consolidated: decayed ${res.decayed_bricks} brick(s) (mean ${Number(res.mean_salience_before || 0).toFixed(3)} → ${Number(res.mean_salience_after || 0).toFixed(3)})`;
      showBreadcrumb(msg);
      announceLive(msg);
      return res;
    } catch (err) {
      showBreadcrumb(`Sleep consolidation failed: ${err.message}`);
      return null;
    } finally {
      if (btnMain) btnMain.disabled = false;
      if (btnQuick) btnQuick.disabled = false;
    }
  }

  $("#btn-sleep-consolidate")?.addEventListener("click", () => {
    const distillChk = $("#chk-sleep-distill-soul");
    runSleepConsolidate({ distillToSoul: Boolean(distillChk?.checked) });
  });
  $("#btn-quick-sleep-consolidate")?.addEventListener("click", () => {
    runSleepConsolidate({ distillToSoul: false });
  });

  // -------------------------------------------------------------------------
  // 5. 60-Second `.kvcore/` Setup Wizard Modal (`POST /api/studio/wizard/compile_kvcore`)
  // -------------------------------------------------------------------------
  const wizardOverlay = $("#kvcore-wizard-overlay");
  const wizardForm = $("#kvcore-wizard-form");
  const wizardStatus = $("#kvcore-wizard-status");

  function openKvCoreWizard() {
    if (!wizardOverlay) return;
    wizardOverlay.classList.remove("hidden");
    syncOverlayInert();
    wizardTrapRelease = trapFocusInModal(wizardOverlay);
    $("#wiz-persona-name")?.focus();
    if (wizardStatus) wizardStatus.textContent = "";
  }

  function closeKvCoreWizard() {
    if (!wizardOverlay) return;
    wizardOverlay.classList.add("hidden");
    if (wizardTrapRelease) {
      wizardTrapRelease();
      wizardTrapRelease = null;
    }
    syncOverlayInert();
  }

  $("#btn-open-kvcore-wizard")?.addEventListener("click", openKvCoreWizard);
  $("#btn-quick-kvcore-wizard")?.addEventListener("click", openKvCoreWizard);
  $("#btn-close-kvcore-wizard")?.addEventListener("click", closeKvCoreWizard);
  $("#btn-cancel-kvcore-wizard")?.addEventListener("click", closeKvCoreWizard);
  wizardOverlay?.addEventListener("click", (ev) => {
    if (ev.target === wizardOverlay) closeKvCoreWizard();
  });

  wizardForm?.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const submitBtn = $("#btn-submit-kvcore-wizard");
    if (submitBtn) submitBtn.disabled = true;
    if (wizardStatus) wizardStatus.textContent = "Compiling 4-layer .kvcore/ bundle…";
    try {
      const cast = parseCastLinesForWizard($("#wiz-cast-input")?.value || "");
      const answers = {
        persona_name: $("#wiz-persona-name")?.value || "Chimera Companion",
        persona_description: $("#wiz-persona-desc")?.value || "",
        tone: $("#wiz-tone-select")?.value || "warm",
        voice_pack: $("#wiz-voice-select")?.value || "hero",
        memory_rules: $("#wiz-memory-rules")?.value || "",
        characters: cast,
      };
      const wantSave = Boolean($("#wiz-save-disk-chk")?.checked);
      const res = await studioFetchJson("/api/studio/wizard/compile_kvcore", {
        method: "POST",
        body: {
          answers,
          apply_to_active: true,
          save: wantSave,
        },
      });
      if (wizardStatus) {
        const warnTxt = res.clamped_warnings?.length ? ` (${res.clamped_warnings.length} clamped)` : "";
        wizardStatus.textContent = `Compiled ${res.core_id} · SHA ${String(res.core_sha256 || "").slice(0, 12)}${warnTxt}`;
      }
      await refreshKvCoreSidebar();
      await refreshShell();
      showBreadcrumb(`60s Wizard compiled .kvcore/ "${res.layers?.["01_soul"]?.name || res.core_id}"`);
      announceLive("60-second setup wizard compiled and activated new memory core");
      closeKvCoreWizard();
    } catch (err) {
      if (wizardStatus) wizardStatus.textContent = `Error: ${err.message}`;
    } finally {
      if (submitBtn) submitBtn.disabled = false;
    }
  });

  // -------------------------------------------------------------------------
  // 6. Lazy 0%-Idle-GPU 3D Bus (`spatial_lens`) Modal
  // -------------------------------------------------------------------------
  const lensOverlay = $("#spatial-lens-overlay");
  const lensIframe = $("#spatial-lens-iframe");
  const lensStatusBadge = $("#spatial-lens-status-badge");

  function openSpatialLensModal() {
    if (!lensOverlay) return;
    const state = buildSpatialLensFrameState(true, lensIframe?.dataset?.src || SPATIAL_LENS_DEFAULT_PATH);
    if (lensIframe && lensIframe.getAttribute("src") !== state.src) {
      lensIframe.setAttribute("src", state.src);
    }
    if (lensStatusBadge) lensStatusBadge.textContent = state.statusText;
    lensOverlay.classList.remove("hidden");
    syncOverlayInert();
    lensTrapRelease = trapFocusInModal(lensOverlay);
    announceLive("Opened 3D Bus spatial lens visualizer");
  }

  function closeSpatialLensModal() {
    if (!lensOverlay) return;
    lensOverlay.classList.add("hidden");
    const state = buildSpatialLensFrameState(false);
    if (lensIframe) {
      lensIframe.setAttribute("src", state.src);
    }
    if (lensStatusBadge) lensStatusBadge.textContent = state.statusText;
    if (lensTrapRelease) {
      lensTrapRelease();
      lensTrapRelease = null;
    }
    syncOverlayInert();
    announceLive("Closed 3D Bus spatial lens; idle GPU released to 0 percent");
  }

  $("#btn-open-spatial-lens")?.addEventListener("click", openSpatialLensModal);
  $("#btn-close-spatial-lens")?.addEventListener("click", closeSpatialLensModal);
  lensOverlay?.addEventListener("click", (ev) => {
    if (ev.target === lensOverlay) closeSpatialLensModal();
  });

  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      if (wizardOverlay && !wizardOverlay.classList.contains("hidden")) {
        closeKvCoreWizard();
      } else if (lensOverlay && !lensOverlay.classList.contains("hidden")) {
        closeSpatialLensModal();
      }
    }
  });

  // -------------------------------------------------------------------------
  // 7. Audio-Free OpenAI HTTP Fallback Banner (Zero Audio GPU Resilience)
  // -------------------------------------------------------------------------
  async function refreshAudioFallbackBanner() {
    const banner = $("#chimera-audio-fallback-banner");
    if (!banner) return;
    try {
      const status = await studioFetchJson("/api/studio/chimera/status");
      const html = renderAudioFallbackBannerHtml(status);
      if (html) {
        banner.innerHTML = html;
        banner.classList.remove("hidden");
        $("#btn-dismiss-audio-fallback")?.addEventListener("click", () => {
          banner.classList.add("hidden");
        });
      } else {
        banner.classList.add("hidden");
      }
    } catch {
      const html = renderAudioFallbackBannerHtml({ mode: "loopback" });
      banner.innerHTML = html;
      banner.classList.remove("hidden");
      $("#btn-dismiss-audio-fallback")?.addEventListener("click", () => {
        banner.classList.add("hidden");
      });
    }
  }

  // Initial hydration (non-blocking)
  refreshWatchdogStatus();
  scheduleWatchdogPoll();
  refreshKvCoreSidebar();
  refreshAudioFallbackBanner();

  return {
    refreshWatchdogStatus,
    refreshKvCoreSidebar,
    runSleepConsolidate,
    openKvCoreWizard,
    closeKvCoreWizard,
    openSpatialLensModal,
    closeSpatialLensModal,
    setBrainTelemetryOpen: (open) => applyBrainTelemetryState(open, { persist: true }),
    isBrainTelemetryOpen: () => !document.body.classList.contains("chat-first-mode"),
    getLastLayers: () => lastLayers,
  };
}

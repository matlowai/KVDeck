/**
 * KVDeck Studio v2 — Blind-Friendly Accessibility Stack, Procedural Earcons & LCARS Watchdog
 *
 * - `sr_passthrough` (Alt+Shift+S): ARIA Live output for Orca / NVDA / JAWS
 * - `Alt+D`: Describe Current View canonical semantic summary
 * - `stripThinkBlocksForSpeech`: NEVER reads 20k `<think>` tokens aloud!
 * - `sfx_synth`: Procedural Web Audio earcons (zero external files)
 * - LCARS Watchdog status folded quietly into bottom-left status dot (expands ONLY on YELLOW/RED or MemAvailable below the RAM floor)
 */
import { api } from "./api_client.js";
import { showToast } from "./utils.js";

const SR_KEY = "kvdeck_v2_sr_passthrough";
const EARCONS_KEY = "kvdeck_v2_earcons_enabled";

/**
 * Strip `<think>...</think>` blocks cleanly before speech / screen-reader narration
 * so screen-reader users never listen to thousands of internal reasoning tokens.
 */
export function stripThinkBlocksForSpeech(rawText, { thinkTokens = 0, readThinkingSummary = false } = {}) {
  const src = String(rawText || "");
  const cleaned = src
    .replace(/<think\b[^>]*>[\s\S]*?<\/think>/gi, " ")
    .replace(/<think\b[^>]*>[\s\S]*$/gi, " ")
    .replace(/\s+/g, " ")
    .trim();
  if (readThinkingSummary && Number(thinkTokens) > 0) {
    return `Thought for ${Number(thinkTokens)} tokens. ${cleaned}`.trim();
  }
  return cleaned;
}

/**
 * Pure helper: fold LCARS Watchdog status quietly into bottom-left status dot.
 * Expands amber/red alert badge ONLY on YELLOW/RED or MemAvailable below the server's RAM floor (14 GiB if unreported).
 */
export function computeWatchdogDotState(status = null) {
  if (!status || typeof status !== "object" || status.disconnected || status.ok === false) {
    const reason = status?.error ? ` (${status.error})` : "";
    const prevTs = status?.lastObservedAt ? ` · last verified ${status.lastObservedAt}` : "";
    return {
      defcon: "UNKNOWN",
      showAlert: false,
      severity: "unknown",
      badgeText: "",
      title: `Watchdog disconnected${reason}${prevTs}`,
      memAvailableGib: null,
    };
  }
  const rawDefcon = status.defcon || status.alert_level || "";
  if (!rawDefcon) {
    return {
      defcon: "UNKNOWN",
      showAlert: false,
      severity: "unknown",
      badgeText: "",
      title: "Watchdog status unreported",
      memAvailableGib: null,
    };
  }
  const defcon = String(rawDefcon).toUpperCase();
  const memRaw = status.metrics?.mem_available_gib ?? status.mem_available_gib;
  const memVal = Number(memRaw);
  const floorRaw = Number(status.metrics?.ram_floor_gib ?? status.ram_floor_gib);
  const floorGib = floorRaw > 0 ? floorRaw : 14;
  const lowMem = Number.isFinite(memVal) && memVal < floorGib;
  const alerts = Array.isArray(status.alerts) ? status.alerts : [];
  const showAlert = defcon === "YELLOW" || defcon === "RED" || lowMem;
  const severity = defcon === "RED" ? "red" : showAlert ? "amber" : "nominal";
  const memLabel = Number.isFinite(memVal) ? `${memVal.toFixed(1)}G` : "";
  const badgeText = showAlert ? `${defcon}${memLabel ? ` · ${memLabel}` : ""}` : "";
  const title = alerts.length
    ? `Watchdog ${defcon}: ${alerts.map((a) => a.message || a.code).join(" | ")}`
    : lowMem
      ? `Host MemAvailable low (${memVal.toFixed(1)} GiB < ${floorGib} GiB floor)`
      : `Watchdog ${defcon} nominal${memLabel ? ` (${memLabel} free)` : ""}`;
  return { defcon, showAlert, severity, badgeText, title, memAvailableGib: Number.isFinite(memVal) ? memVal : null };
}

/** Procedural Web Audio `sfx_synth` earcon generator (zero external audio files). */
export function createSfxSynth() {
  let ctx = null;
  const PATTERNS = {
    mic_start: [
      { freq: 523.25, dur: 0.06, delay: 0 },
      { freq: 659.25, dur: 0.08, delay: 0.06 },
    ],
    mount_ok: [
      { freq: 440, dur: 0.05, delay: 0 },
      { freq: 587.33, dur: 0.07, delay: 0.05 },
    ],
    stream_done: [
      { freq: 587.33, dur: 0.05, delay: 0 },
      { freq: 783.99, dur: 0.09, delay: 0.055 },
    ],
    think_pulse: [{ freq: 329.63, dur: 0.04, delay: 0 }],
    error: [
      { freq: 240, dur: 0.09, delay: 0 },
      { freq: 185, dur: 0.12, delay: 0.1 },
    ],
  };

  function play(kind, { enabled = true } = {}) {
    if (!enabled || typeof window === "undefined") return false;
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return false;
    const notes = PATTERNS[kind];
    if (!notes) return false;
    try {
      if (!ctx) ctx = new AC();
      if (ctx.state === "suspended") ctx.resume().catch(() => {});
      const now = ctx.currentTime;
      for (const n of notes) {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = "sine";
        osc.frequency.setValueAtTime(n.freq, now + n.delay);
        gain.gain.setValueAtTime(0.001, now + n.delay);
        gain.gain.exponentialRampToValueAtTime(0.06, now + n.delay + 0.01);
        gain.gain.exponentialRampToValueAtTime(0.001, now + n.delay + n.dur);
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.start(now + n.delay);
        osc.stop(now + n.delay + n.dur + 0.01);
      }
      return true;
    } catch {
      return false;
    }
  }

  return { play, patterns: Object.keys(PATTERNS) };
}

export function createA11yAndWatchdogController({
  state,
  getActiveWorkspaceId = () => null,
  describeCockpit,
  onToggleEphemeral = () => {},
  onLook = () => {}, // every 15 seconds, while the page is in sight
} = {}) {
  const $ = (id) => document.getElementById(id);
  const sfx = createSfxSynth();
  let srPassthrough = false;
  let earconsEnabled = true;
  let watchdogTimer = null;
  let lastWatchdog = null;
  let lastWatchdogObservedAt = null;

  try {
    srPassthrough = typeof localStorage !== "undefined" && localStorage.getItem(SR_KEY) === "1";
    const rawE = typeof localStorage !== "undefined" ? localStorage.getItem(EARCONS_KEY) : null;
    if (rawE === "0") earconsEnabled = false;
  } catch {
    // ignore storage errors
  }

  function announceLive(text) {
    const live = $("v2-sr-live-region");
    const clean = stripThinkBlocksForSpeech(text);
    if (!clean) return;
    if (live) {
      live.textContent = "";
      setTimeout(() => {
        live.textContent = clean;
      }, 20);
    }
  }

  function speakAssistantTurn(rawText, { thinkTokens = 0 } = {}) {
    const spoken = stripThinkBlocksForSpeech(rawText, { thinkTokens, readThinkingSummary: false });
    if (!spoken) return "";
    if (srPassthrough) {
      announceLive(spoken);
    }
    sfx.play("stream_done", { enabled: earconsEnabled });
    return spoken;
  }

  function describeCurrentView() {
    const door = state.activeDoor || "chat";
    const ws = getActiveWorkspaceId();
    const model = state.topology?.brain?.active?.model_id || state.capabilities?.deployment?.model_id || "KVDeck";
    const bricks = (state.studioState?.activeBricks || []).length;
    const turns = (state.chatTurns || []).length;
    const eph = state.ephemeralMode ? "Ephemeral incognito mode on." : "";
    const wd = computeWatchdogDotState(lastWatchdog);
    const summary =
      `KVDeck Studio v2. Active view: ${ws ? `${ws} workspace` : door}. ` +
      `Model: ${model}. ${bricks} mounted memory bricks. ${turns} chat turns. ` +
      `${eph} ${wd.title}.`;
    announceLive(summary);
    showToast(summary.slice(0, 140));
    return { door, workspace: ws, model, bricks, turns, ephemeral: Boolean(state.ephemeralMode), watchdog: wd, summary };
  }

  function toggleSrPassthrough(force = null) {
    srPassthrough = typeof force === "boolean" ? force : !srPassthrough;
    try {
      localStorage.setItem(SR_KEY, srPassthrough ? "1" : "0");
    } catch {
      // ignore
    }
    const msg = `Screen-Reader Passthrough ${srPassthrough ? "ON" : "OFF"} (Alt+Shift+S)`;
    announceLive(msg);
    showToast(msg);
    return srPassthrough;
  }

  function setEarconsEnabled(enabled) {
    earconsEnabled = Boolean(enabled);
    try {
      localStorage.setItem(EARCONS_KEY, earconsEnabled ? "1" : "0");
    } catch {
      // ignore
    }
    return earconsEnabled;
  }

  async function refreshWatchdog() {
    const applyView = (view) => {
      const pill = $("watchdog-alert-pill");
      const dot = $("conn-dot");
      if (pill) {
        pill.classList.toggle("is-hidden", !view.showAlert);
        pill.textContent = view.badgeText;
        pill.title = view.title;
        pill.className = `watchdog-alert-pill${view.showAlert ? "" : " is-hidden"} sev-${view.severity}`;
      }
      if (dot && view.showAlert) {
        dot.className = `status-dot ${view.severity === "red" ? "dot-err" : "dot-warn"}`;
        dot.title = view.title;
      } else if (dot && view.severity === "unknown") {
        dot.title = view.title;
      }
    };
    try {
      const data = await api.getWatchdogStatus();
      lastWatchdog = data;
      lastWatchdogObservedAt = new Date().toISOString();
      applyView(computeWatchdogDotState(data));
      onLook();
      return data;
    } catch (err) {
      lastWatchdog = { disconnected: true, error: err?.message || "unreachable", lastObservedAt: lastWatchdogObservedAt };
      applyView(computeWatchdogDotState(lastWatchdog));
      return null;
    }
  }

  function startWatchdogPolling() {
    refreshWatchdog();
    if (watchdogTimer) clearInterval(watchdogTimer);
    watchdogTimer = setInterval(() => {
      if (typeof document === "undefined" || document.visibilityState !== "hidden") {
        refreshWatchdog();
      }
    }, 15000);
  }

  function wire() {
    window.addEventListener("keydown", (ev) => {
      if (ev.altKey && ev.shiftKey && ev.key.toLowerCase() === "s") {
        ev.preventDefault();
        toggleSrPassthrough();
      } else if (ev.altKey && !ev.ctrlKey && !ev.metaKey && ev.key.toLowerCase() === "d") {
        ev.preventDefault();
        if (!describeCockpit?.()) describeCurrentView();
      } else if ((ev.ctrlKey || ev.metaKey) && ev.shiftKey && ev.key.toLowerCase() === "i") {
        ev.preventDefault();
        onToggleEphemeral();
      }
    });
    startWatchdogPolling();
  }

  return {
    announceLive,
    speakAssistantTurn,
    describeCurrentView,
    toggleSrPassthrough,
    setEarconsEnabled,
    playEarcon: (kind) => sfx.play(kind, { enabled: earconsEnabled }),
    refreshWatchdog,
    getPrefs: () => ({ srPassthrough, earconsEnabled }),
    wire,
  };
}

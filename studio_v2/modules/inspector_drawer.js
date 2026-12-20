/**
 * KVDeck Studio v2 — Right-Hand Developer Inspector Drawer (Config | Events | Audio & Caps)
 */
import { DEFAULT_ECHO_TAIL_MS, DEFAULT_MAX_TOKENS, api, formatAecStatusBadge } from "../api.js";
import { renderNeuralXrayStripHtml, shouldShowNeuralXray } from "./neural_xray.js";
import {
  escapeHtml,
  fmtNum,
  formatTierDisplay,
  resolvePlatoEarPairing,
  showToast,
} from "./utils.js";

export function createInspectorDrawerController({
  state,
  onTriggerBargeIn,
  onChromeUpdate,
  onRenderSigkv,
  onRenderSensors,
}) {
  const $ = (id) => document.getElementById(id);

  function renderEffectiveConfig() {
    const cfg = state.effectiveConfig;
    const host = $("effective-config-table");
    if (!host) return;
    if (!cfg || !cfg.fields) {
      host.innerHTML = `<div class="muted-xs">No effective config loaded.</div>`;
      return;
    }
    if ($("cfg-adapter-meta")) {
      $("cfg-adapter-meta").textContent = `${cfg.adapter || "—"} (${cfg.adapter_tier || "—"}) · n_ctx ${cfg.server_n_ctx ? fmtNum(cfg.server_n_ctx) : "—"}`;
    }
    host.innerHTML = Object.values(cfg.fields)
      .map((f) => {
        const st = String(f.status || "pending");
        const reason = f.override_reason ? `<div class="muted-xs mono">${escapeHtml(f.override_reason)}</div>` : "";
        return `
          <div class="cfg-row">
            <div class="cfg-row-head"><span class="mono"><strong>${escapeHtml(f.key)}</strong></span><span class="status-pill st-${escapeHtml(st)}">${escapeHtml(st)}</span></div>
            <div class="cfg-vals"><span>req: ${escapeHtml(JSON.stringify(f.requested))}</span><span>eff: ${escapeHtml(JSON.stringify(f.effective))}</span></div>
            ${reason}
          </div>
        `;
      })
      .join("");
  }

  function renderEventsLog() {
    const host = $("events-log-list");
    if (!host) return;
    if ($("events-cursor-meta")) {
      $("events-cursor-meta").textContent = `cursor ${state.latestCursor} · ${state.events.length} events`;
    }
    if (!state.events.length) {
      host.innerHTML = `<div class="muted-xs">No unified events captured yet.</div>`;
      return;
    }
    host.innerHTML = [...state.events]
      .reverse()
      .slice(0, 80)
      .map((ev) => {
        const summary = JSON.stringify(ev.payload || {}).slice(0, 180);
        return `<div class="ev-row"><div class="ev-row-head"><span class="mono"><strong>#${escapeHtml(ev.cursor)}</strong> ${escapeHtml(ev.kind || ev.legacy_type || "event")}</span><span class="muted-xs mono">rev ${escapeHtml(ev.workspace_revision ?? 0)}</span></div><div class="ev-payload">${escapeHtml(summary)}</div></div>`;
      })
      .join("");
  }

  function renderAudioDiagnostics() {
    const host = $("audio-diag-list");
    if (!host) return;
    const caps = state.capabilities;
    const topo = state.topology;
    const snap = state.audioReceiver ? state.audioReceiver.getSnapshot() : {};
    const receipt = snap.latestProviderReceipt || state.chimeraStatus?.provider_receipt || null;
    const pairing = resolvePlatoEarPairing(caps, state.chimeraStatus, receipt, topo);
    const aecBadge = formatAecStatusBadge(snap, { greetingMode: state.voiceGreetingMode });
    const aecMeta = snap.locked
      ? ` · NCC ${(snap.nccPeak ?? 0).toFixed(2)} · PSR ${(snap.psr ?? 0).toFixed(1)}${snap.doubleTalk ? " · DT" : ""}`
      : "";
    const cards = [
      ["Operational Tier", `${formatTierDisplay(caps).label} (${caps?.operational_tier || "tier_0_http"})`],
      ["Audio IN (Ear)", `${topo?.audio_in?.badge_label || pairing} (${topo?.audio_in?.hidden_size || 2048}d)`],
      ["LLM Backbone", `${topo?.brain?.active?.model_id || "—"} (${topo?.brain?.active?.hidden_size || 2048}d)`],
      [
        "Audio OUT (Mouth)",
        `${topo?.audio_out?.badge_label || "Off"}${topo?.audio_out?.streaming_protocol ? ` · ${topo.audio_out.streaming_protocol}` : ""}`,
      ],
      ["Reflex", topo?.reflex?.badge_label || "CPU Fallback"],
      ["Adaptive AEC", `${aecBadge}${aecMeta}`],
      ["Echo Guard", `${state.echoMode} (tail ${DEFAULT_ECHO_TAIL_MS} ms · suppressed ${state.micFramesSuppressed} fr)`],
      ["WS Audio Epoch", `${state.audioWsStatus} · ep=${snap.activeEpoch ?? 0} · tx=${state.micFramesSent} · rx=${snap.playedChunks ?? 0}`],
    ];
    host.innerHTML = cards
      .map(([k, v]) => `<div class="kv-mini"><div class="kv-mini-label">${escapeHtml(k)}</div><div class="kv-mini-val">${escapeHtml(v)}</div></div>`)
      .join("");

    const xrayHost = $("inspector-xray-panel");
    if (xrayHost) {
      const showXray = shouldShowNeuralXray(state);
      xrayHost.classList.toggle("is-hidden", !showXray);
      xrayHost.innerHTML = showXray ? renderNeuralXrayStripHtml(state.lastEarXray, { compact: false }) : "";
    }
  }

  function toggle(force, tab = null) {
    state.drawerOpen = typeof force === "boolean" ? force : !state.drawerOpen;
    if (tab) state.drawerTab = tab;
    const drawer = $("config-drawer");
    if (!drawer) return;
    drawer.classList.toggle("is-open", state.drawerOpen);
    drawer.setAttribute("aria-hidden", String(!state.drawerOpen));
    $("nav-inspector")?.setAttribute("aria-expanded", String(state.drawerOpen));
    document.querySelectorAll(".drawer-tab").forEach((b) => b.classList.toggle("is-active", b.dataset.dtab === state.drawerTab));
    $("drawer-pane-config")?.classList.toggle("is-active", state.drawerTab === "config");
    $("drawer-pane-events")?.classList.toggle("is-active", state.drawerTab === "events");
    $("drawer-pane-audio")?.classList.toggle("is-active", state.drawerTab === "audio");
    $("drawer-pane-sigkv")?.classList.toggle("is-active", state.drawerTab === "sigkv");
    $("drawer-pane-sensors")?.classList.toggle("is-active", state.drawerTab === "sensors");
    if (state.drawerOpen) {
      renderEffectiveConfig();
      renderEventsLog();
      renderAudioDiagnostics();
      if (state.drawerTab === "sigkv") onRenderSigkv?.();
      if (state.drawerTab === "sensors") onRenderSensors?.();
    }
  }

  function wire() {
    $("nav-inspector")?.addEventListener("click", () => toggle());
    $("btn-drawer-close")?.addEventListener("click", () => toggle(false));
    document.querySelectorAll(".drawer-tab").forEach((btn) => {
      btn.addEventListener("click", () => toggle(true, btn.dataset.dtab));
    });
    $("btn-cfg-refresh")?.addEventListener("click", async () => {
      try {
        state.effectiveConfig = await api.getEffectiveConfig({ maxTokens: DEFAULT_MAX_TOKENS });
        renderEffectiveConfig();
        showToast("Effective config refreshed");
      } catch (err) {
        showToast(err.message, true);
      }
    });
    $("btn-events-replay")?.addEventListener("click", async () => {
      try {
        const rep = await api.replayEvents({ afterCursor: 0, limit: 128 });
        state.events = rep.events || [];
        state.latestCursor = Number(rep.latest_cursor || 0);
        onChromeUpdate?.();
        renderEventsLog();
      } catch (err) {
        showToast(err.message, true);
      }
    });
    $("btn-diag-bargein")?.addEventListener("click", () => onTriggerBargeIn?.("studio_v2_inspector_barge_in"));
  }

  return { renderEffectiveConfig, renderEventsLog, renderAudioDiagnostics, toggle, wire };
}

/**
 * KVDeck Studio v2 — Ultra-Calm Matte Obsidian Multi-Door UI Controller
 * Doors: 1. Calm Chat & One-Click Voice | 2. Memory Lab | 3. Live Compare
 */
import {
  DBFS_FLOOR,
  DEFAULT_ECHO_TAIL_MS,
  DEFAULT_MAX_TOKENS,
  api,
  connectDirectAudioWs,
  createEpochSafeAudioReceiver,
  createMicPcm16Streamer,
  evaluateEchoGuard,
  linearRmsToDbfs,
} from "./api.js";

export function escapeHtml(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export function formatTierDisplay(capabilities) {
  const tier = String(capabilities?.operational_tier || "tier_0_http");
  if (tier === "tier_2_direct_neural_audio") {
    return { label: "Tier 2 · Direct Neural Audio", short: "Tier 2 · Neural Audio", level: 2 };
  }
  if (tier === "tier_1_native_kv") {
    return { label: "Tier 1 · Native KV", short: "Tier 1 · Native KV", level: 1 };
  }
  return { label: "Tier 0 · HTTP Mode", short: "Tier 0 · HTTP", level: 0 };
}

export function resolvePlatoEarPairing(capabilities, chimeraStatus, providerReceipt) {
  const candidates = [
    providerReceipt?.providers?.brain?.model_id,
    providerReceipt?.providers?.brain?.provider_id,
    chimeraStatus?.brain_model_id,
    chimeraStatus?.model_id,
    capabilities?.deployment?.model_id,
  ].filter(Boolean).map(String);

  const earVer = String(
    chimeraStatus?.ear_version ||
    chimeraStatus?.active_organs?.ear_version ||
    providerReceipt?.providers?.ear?.version ||
    "v5",
  );
  const earLabel = `PlatoEar ${earVer}`;
  const combined = candidates.join(" ").toLowerCase();
  if (combined.includes("muse") || combined.includes("glimmer")) {
    return `${earLabel} (MOSS-0.6B → Muse-Glimmer-1.5-30B)`;
  }
  if (combined.includes("qwen4") || combined.includes("qwen-4")) {
    return `${earLabel} (MOSS-0.6B → Qwen4-35B)`;
  }
  return `${earLabel} (MOSS-0.6B → ${candidates[0] || "Qwen4-35B"})`;
}

export const TIER0_CHECK_SUBTITLE =
  "Your mic is live locally (speak to see the orb react) — attach GPU PlatoEar for live neural replies.";

export function resolveVoiceOrbPresentation({
  capabilities = null,
  chimeraStatus = null,
  voiceSessionReady = null,
  providerReceipt = null,
  orbState = "listening",
  micMuted = false,
  speakerActive = false,
  echoMode = "full_duplex_aec",
  pttPressed = false,
  voiceCaption = "",
} = {}) {
  const audioDirect = capabilities?.features?.["audio.direct"] || { state: "unsupported", verified: false };
  const audioDuplex = capabilities?.features?.["audio.duplex"] || { state: "unsupported", verified: false };
  const audioRollback = capabilities?.features?.["audio.gdn_restore"] || { state: "unsupported", verified: false };

  const perOrgan =
    voiceSessionReady?.per_organ_modes ||
    providerReceipt?.per_organ_modes ||
    chimeraStatus?.per_organ_modes ||
    {};

  const isTier2Live = Boolean(audioDirect.verified && audioDuplex.verified && audioRollback.verified);
  const isDirectAudioLive = Boolean(
    isTier2Live ||
      audioDirect.verified ||
      voiceSessionReady?.direct_audio_brain_ready ||
      voiceSessionReady?.live_neural_verified ||
      providerReceipt?.live_neural_verified ||
      chimeraStatus?.live_neural_verified ||
      (perOrgan.ear === "live_neural" && perOrgan.brain === "live_neural"),
  );
  const isMouthLive = Boolean(
    isDirectAudioLive ||
      voiceSessionReady?.mouth_ready ||
      perOrgan.mouth === "live_neural" ||
      chimeraStatus?.per_organ_modes?.mouth === "live_neural",
  );

  const pairing = resolvePlatoEarPairing(capabilities, chimeraStatus, providerReceipt);

  if (!isDirectAudioLive) {
    const effOrb = micMuted ? "muted" : speakerActive ? "speaking" : "check";
    const title = micMuted
      ? "Muted"
      : speakerActive
        ? "Speaking"
        : "Mic & AEC3 Check";
    const subtitle =
      voiceCaption &&
      voiceCaption !== "Speak naturally — AEC3 and top-end limiting active."
        ? voiceCaption
        : TIER0_CHECK_SUBTITLE;
    const honestNote = isMouthLive
      ? "Mic & AEC3 local · Live MOSS-TTS-Realtime speaker ready (attach GPU PlatoEar for neural replies)"
      : "Mic & AEC3 local · Use text chat or attach GPU PlatoEar for live neural replies";
    return {
      isTier2Live: false,
      isDirectAudioLive: false,
      isMouthLive,
      pairing,
      orbClass: effOrb,
      title,
      subtitle,
      honestNote,
      showTestMouth: isMouthLive,
      showSendTurn: false,
    };
  }

  const effOrb = micMuted ? "muted" : speakerActive ? "speaking" : orbState || "listening";
  const titleMap = {
    listening:
      echoMode === "push_to_talk"
        ? pttPressed
          ? "Listening (PTT)"
          : "Hold Space to Talk"
        : "Listening",
    thinking: "Thinking",
    speaking: "Speaking",
    muted: "Muted",
    check: "Listening",
  };
  return {
    isTier2Live,
    isDirectAudioLive: true,
    isMouthLive,
    pairing,
    orbClass: effOrb === "check" ? "listening" : effOrb,
    title: titleMap[effOrb] || "Listening",
    subtitle: voiceCaption || "Speak naturally — Direct Neural Audio and AEC3 active.",
    honestNote: isTier2Live
      ? `${pairing} · Tier 2 Live Direct Neural Audio`
      : `${pairing} · Live Direct Neural Audio`,
    showTestMouth: isMouthLive,
    showSendTurn: !micMuted && !speakerActive && effOrb !== "thinking",
  };
}

function fmtNum(n) {
  if (n === null || n === undefined || Number.isNaN(Number(n))) return "n/a";
  return Number(n).toLocaleString("en-US");
}

function fmtCtx(n) {
  if (!n || Number.isNaN(Number(n))) return "";
  const v = Number(n);
  if (v >= 1024 && v % 1024 === 0) return `${v / 1024}k ctx`;
  if (v >= 1000) return `${Math.round(v / 1000)}k ctx`;
  return `${v} ctx`;
}

function fmtMs(ms) {
  if (ms === null || ms === undefined || Number.isNaN(Number(ms))) return "n/a";
  const v = Number(ms);
  return v >= 1000 ? `${(v / 1000).toFixed(2)}s` : `${v.toFixed(0)} ms`;
}

function shortHash(sha) {
  const s = String(sha || "").replace(/^sha256:/, "");
  return s ? s.slice(0, 12) : "—";
}

function downloadJson(filename, obj) {
  const blob = new Blob([`${JSON.stringify(obj, null, 2)}\n`], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

const state = {
  activeDoor: "chat",
  voiceModeActive: false,
  sidebarCollapsed: false,
  activeLayer: "00_core",
  drawerOpen: false,
  drawerTab: "config",
  policyMode: "kv_os",
  capabilities: null,
  studioState: null,
  effectiveConfig: null,
  canonicalCore: null,
  presets: [],
  files: [],
  chimeraStatus: null,
  events: [],
  latestCursor: 0,
  chatTurns: [],
  chatStreaming: false,
  lastCompareResult: null,
  compareSelectedFiles: new Set(),
  sse: null,
  audioWs: null,
  audioWsStatus: "disconnected",
  audioReceiver: null,
  micStreamer: null,
  micActive: false,
  micMuted: false,
  micFramesSent: 0,
  micFramesSuppressed: 0,
  micRms: 0,
  micDbfs: DBFS_FLOOR,
  micNormLevel: 0,
  micPeakNorm: 0,
  micPeakHoldTs: 0,
  echoMode: "full_duplex_aec",
  pttPressed: false,
  lastAutoBargeInMs: 0,
  voiceCaption: "",
  voiceOrbState: "check",
  voiceSessionReady: null,
  voiceStatus: null,
  lastDuplexState: null,
  testingMouth: false,
  speechDetected: false,
  appendedVoiceTurnIds: new Set(),
};

const $ = (id) => document.getElementById(id);

function showToast(message, isError = false) {
  const host = $("toast-region");
  if (!host) return;
  const el = document.createElement("div");
  el.className = `toast${isError ? " is-error" : ""}`;
  el.textContent = String(message || "");
  host.appendChild(el);
  setTimeout(() => el.remove(), 3200);
}

/* ------------------------------------------------------------------
 * Sidebar & Quiet Capability Status
 * ------------------------------------------------------------------ */

function renderChrome() {
  const caps = state.capabilities;
  const tierInfo = formatTierDisplay(caps);
  const live = Boolean(caps?.deployment?.live);
  const modelId = caps?.deployment?.model_id || "KVDeck";
  const ctxStr = fmtCtx(caps?.limits?.context_tokens);
  const soulName = state.canonicalCore?.canonical_layers?.["01_soul"]?.name || state.canonicalCore?.soul_id || "Default";

  $("tier-label").textContent = tierInfo.short;
  $("model-sub").textContent = ctxStr ? `${modelId} · ${ctxStr}` : modelId;
  $("conn-dot").className = `status-dot ${live ? "dot-live" : "dot-warn"}`;
  $("cursor-badge").textContent = `c${state.latestCursor}`;

  const shortModel = modelId.length > 20 ? `${modelId.slice(0, 18)}…` : modelId;
  $("composer-model-label").textContent = shortModel;
  $("composer-policy-tag").textContent = state.policyMode === "legacy" ? "Flat" : "KV-OS";
  $("hero-subtitle").textContent = `${modelId}${ctxStr ? ` · ${ctxStr}` : ""} · ${soulName}`;

  document.querySelectorAll(".chip-btn[data-policy]").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.policy === state.policyMode);
  });
}

function renderSidebarLists() {
  const soulsHost = $("sidebar-souls");
  const activeSoulId = state.canonicalCore?.soul_id || state.canonicalCore?.canonical_layers?.["01_soul"]?.soul_id || "";
  const presets = state.presets || [];

  if (soulsHost) {
    soulsHost.innerHTML = presets.length
      ? presets.map((p) => {
          const id = p.soul_id || p.id || String(p);
          const name = p.name || id;
          const active = id === activeSoulId ? " is-active" : "";
          return `
            <button type="button" class="rail-row${active}" data-swap-soul="${escapeHtml(id)}" title="Swap 01_soul to ${escapeHtml(name)} (preserves 02_episodic)">
              <span class="rail-dot"></span>
              <span class="rail-row-label">${escapeHtml(name)}</span>
            </button>
          `;
        }).join("")
      : `<div class="muted-xs" style="padding:4px 10px;">No soul presets</div>`;
  }

  // Also keep popover soul select in sync
  const sel = $("soul-select");
  if (sel) {
    sel.innerHTML = presets.map((p) => {
      const id = p.soul_id || p.id || String(p);
      const name = p.name || id;
      return `<option value="${escapeHtml(id)}"${id === activeSoulId ? " selected" : ""}>${escapeHtml(name)}</option>`;
    }).join("");
  }

  // Sessions / real threads from StudioKernel state
  const sessHost = $("sidebar-sessions");
  const threads = state.studioState?.threads || [];
  const activeTid = state.studioState?.activeThreadId || null;
  if (sessHost) {
    if (threads.length) {
      sessHost.innerHTML = threads.slice(0, 16).map((t) => {
        const title = t.title || t.name || t.id || "Session";
        const active = t.id === activeTid ? " is-active" : "";
        return `
          <button type="button" class="rail-row${active}" data-thread-id="${escapeHtml(t.id)}">
            <span class="rail-row-label">${escapeHtml(title)}</span>
          </button>
        `;
      }).join("");
    } else {
      const files = (state.files || []).slice(0, 6);
      sessHost.innerHTML = files.length
        ? files.map((f) => {
            const p = typeof f === "string" ? f : f.path;
            return `<div class="rail-row" title="Workspace file"><span class="rail-row-label">${escapeHtml(p)}</span></div>`;
          }).join("")
        : `<div class="muted-xs" style="padding:4px 10px;">Active workspace ready</div>`;
    }
  }

  const quickSel = $("quick-mount-select");
  if (quickSel) {
    const files = state.files || [];
    quickSel.innerHTML = files.length
      ? files.map((f) => {
          const p = typeof f === "string" ? f : f.path;
          return `<option value="${escapeHtml(p)}">${escapeHtml(p)}</option>`;
        }).join("")
      : `<option value="">No workspace files</option>`;
  }
}

/* ------------------------------------------------------------------
 * Right-Hand Inspector Drawer (Config, Events & Audio Diagnostics)
 * ------------------------------------------------------------------ */

function renderEffectiveConfig() {
  const cfg = state.effectiveConfig;
  const host = $("effective-config-table");
  if (!cfg || !cfg.fields) {
    host.innerHTML = `<div class="muted-xs">No effective config loaded.</div>`;
    return;
  }
  $("cfg-adapter-meta").textContent = `${cfg.adapter || "—"} (${cfg.adapter_tier || "—"}) · n_ctx ${cfg.server_n_ctx ? fmtNum(cfg.server_n_ctx) : "—"}`;
  host.innerHTML = Object.values(cfg.fields).map((f) => {
    const st = String(f.status || "pending");
    const reason = f.override_reason ? `<div class="muted-xs mono">${escapeHtml(f.override_reason)}</div>` : "";
    return `
      <div class="cfg-row">
        <div class="cfg-row-head">
          <span class="mono"><strong>${escapeHtml(f.key)}</strong></span>
          <span class="status-pill st-${escapeHtml(st)}">${escapeHtml(st)}</span>
        </div>
        <div class="cfg-vals">
          <span>req: ${escapeHtml(JSON.stringify(f.requested))}</span>
          <span>eff: ${escapeHtml(JSON.stringify(f.effective))}</span>
        </div>
        ${reason}
      </div>
    `;
  }).join("");
}

function renderEventsLog() {
  const host = $("events-log-list");
  $("events-cursor-meta").textContent = `cursor ${state.latestCursor} · ${state.events.length} events`;
  if (!state.events.length) {
    host.innerHTML = `<div class="muted-xs">No unified events captured yet.</div>`;
    return;
  }
  host.innerHTML = [...state.events].reverse().slice(0, 80).map((ev) => {
    const summary = JSON.stringify(ev.payload || {}).slice(0, 180);
    return `
      <div class="ev-row">
        <div class="ev-row-head">
          <span class="mono"><strong>#${escapeHtml(ev.cursor)}</strong> ${escapeHtml(ev.kind || ev.legacy_type || "event")}</span>
          <span class="muted-xs mono">rev ${escapeHtml(ev.workspace_revision ?? 0)}</span>
        </div>
        <div class="ev-payload">${escapeHtml(summary)}</div>
      </div>
    `;
  }).join("");
}

function renderAudioDiagnostics() {
  const host = $("audio-diag-list");
  if (!host) return;
  const caps = state.capabilities;
  const audioDirect = caps?.features?.["audio.direct"] || { state: "unsupported", verified: false };
  const audioRollback = caps?.features?.["audio.gdn_restore"] || { state: "unsupported", verified: false };
  const snap = state.audioReceiver ? state.audioReceiver.getSnapshot() : {};
  const receipt = snap.latestProviderReceipt || state.chimeraStatus?.provider_receipt || null;
  const pairing = resolvePlatoEarPairing(caps, state.chimeraStatus, receipt);
  const brainMode = receipt?.providers?.brain?.mode || audioDirect.execution_mode || audioDirect.state || "standby";
  const aecRef = snap.aec3ReferenceRouted ? "WebRTC AEC3 MediaStream ref" : "AudioContext.destination";

  const cards = [
    ["Operational Tier", `${formatTierDisplay(caps).label} (${caps?.operational_tier || "tier_0_http"})`],
    ["PlatoEar Pairing", pairing],
    ["audio.direct", `${audioDirect.state} (verified=${String(Boolean(audioDirect.verified))})`],
    ["Provider Receipt", `${receipt?.schema || "kvdeck.chimera.provider_receipt.v1"} · ${brainMode}`],
    ["GDN Rollback", `${audioRollback.rollback_mode || audioRollback.state} (verified=${String(Boolean(audioRollback.verified))})`],
    ["AEC3 Output Route", aecRef],
    ["Echo Guard Mode", `${state.echoMode} (tail ${DEFAULT_ECHO_TAIL_MS} ms · suppressed ${state.micFramesSuppressed} fr)`],
    ["WS Audio Epoch", `${state.audioWsStatus} · ep=${snap.activeEpoch ?? 0} · tx=${state.micFramesSent} · rx=${snap.playedChunks ?? 0}`],
  ];
  host.innerHTML = cards.map(([k, v]) => `
    <div class="kv-mini">
      <div class="kv-mini-label">${escapeHtml(k)}</div>
      <div class="kv-mini-val">${escapeHtml(v)}</div>
    </div>
  `).join("");
}

/* ------------------------------------------------------------------
 * Door 1: Ultra-Calm Chat & One-Click Voice Stage
 * ------------------------------------------------------------------ */

function syncComposerButtons() {
  const hasText = String($("chat-input").value || "").trim().length > 0;
  $("btn-chat-send").classList.toggle("is-hidden", !hasText);
}

function renderChatMessages() {
  const stage = $("chat-stage");
  const host = $("chat-messages");
  const hasMsgs = state.chatTurns.length > 0;
  stage.classList.toggle("is-empty", !hasMsgs);
  stage.classList.toggle("has-messages", hasMsgs);
  if (!hasMsgs) {
    host.innerHTML = "";
    return;
  }

  host.innerHTML = state.chatTurns.map((t) => {
    if (t.role === "user") {
      return `
        <div class="msg-row is-user">
          <div class="msg-user-bubble">${escapeHtml(t.content)}</div>
        </div>
      `;
    }
    const thinkBlock = t.think
      ? `<details class="msg-think"><summary>Reasoning</summary><pre>${escapeHtml(t.think)}</pre></details>`
      : "";
    let metaLine = "";
    if (t.receipt) {
      const r = t.receipt;
      const parts = [];
      if (r.cached_tokens !== null && r.cached_tokens !== undefined) parts.push(`${fmtNum(r.cached_tokens)} cached`);
      const elapsed = r.total_ms ?? (r.wall_s != null ? r.wall_s * 1000 : null);
      if (elapsed != null) parts.push(fmtMs(elapsed));
      if (r.context_mode) parts.push(r.context_mode);
      const effMax = r.config_receipt?.effective?.default_max_tokens ?? r.max_tokens;
      if (effMax) parts.push(`${fmtNum(effMax)} max`);
      metaLine = `<div class="msg-meta-line">${escapeHtml(parts.join(" · "))}</div>`;
    } else if (t.streaming) {
      metaLine = `<div class="msg-meta-line">Generating…</div>`;
    }
    return `
      <div class="msg-row is-assistant">
        <div class="msg-assistant-block">
          <div class="msg-assistant-mark" aria-hidden="true">
            <svg width="18" height="18" viewBox="0 0 40 40" fill="none">
              <path d="M20 2C21.6 12.2 27.8 18.4 38 20C27.8 21.6 21.6 27.8 20 38C18.4 27.8 12.2 21.6 2 20C12.2 18.4 18.4 12.2 20 2Z" fill="#34d399"/>
            </svg>
          </div>
          <div class="msg-assistant-content">
            ${thinkBlock}
            <div class="msg-body">${escapeHtml(t.content || (t.streaming ? "…" : ""))}</div>
            ${metaLine}
          </div>
        </div>
      </div>
    `;
  }).join("");
  host.scrollTop = host.scrollHeight;
}

async function handleSendChat(evt) {
  evt.preventDefault();
  if (state.chatStreaming) return;
  const input = $("chat-input");
  const msg = String(input.value || "").trim();
  if (!msg) return;

  input.value = "";
  input.style.height = "auto";
  syncComposerButtons();

  const allowNative = Boolean(state.capabilities?.features?.["kv.native_mount"]?.verified);
  state.chatTurns.push({ role: "user", content: msg });
  const assistantTurn = { role: "assistant", content: "", think: "", streaming: true, receipt: null };
  state.chatTurns.push(assistantTurn);
  state.chatStreaming = true;
  $("btn-chat-send").disabled = true;
  renderChatMessages();

  try {
    await api.streamChat(
      {
        message: msg,
        contextMode: state.policyMode,
        maxTokens: DEFAULT_MAX_TOKENS,
        enableTools: false,
        allowNativeBricks: allowNative,
      },
      {
        onEvent(evName, payload) {
          if (evName === "think" && payload.delta) {
            assistantTurn.think += String(payload.delta);
            renderChatMessages();
          } else if (evName === "content" && payload.delta) {
            assistantTurn.content += String(payload.delta);
            renderChatMessages();
          } else if (evName === "done") {
            assistantTurn.streaming = false;
            assistantTurn.receipt = payload?.turn?.receipt || payload?.receipt || null;
            if (!assistantTurn.content && payload?.turn?.content) {
              assistantTurn.content = String(payload.turn.content);
            }
            if (assistantTurn.receipt?.config_receipt) {
              state.effectiveConfig = assistantTurn.receipt.config_receipt;
              renderEffectiveConfig();
            }
            renderChatMessages();
          } else if (evName === "error") {
            assistantTurn.streaming = false;
            assistantTurn.content += `\n[Error: ${payload.error || "Unknown stream error"}]`;
            renderChatMessages();
          }
        },
      },
    );
  } catch (err) {
    assistantTurn.streaming = false;
    assistantTurn.content = `[Request error: ${err.message}]`;
    showToast(err.message, true);
  } finally {
    assistantTurn.streaming = false;
    state.chatStreaming = false;
    $("btn-chat-send").disabled = false;
    renderChatMessages();
    refreshLightState().catch(() => {});
  }
}

async function swapSoulByPreset(presetId) {
  if (!presetId) return;
  try {
    const res = await api.swapWorkspaceSoul({ soul_preset: presetId });
    showToast(`Soul → ${res.new_soul_id} (02_episodic preserved, 0 gen)`);
    await refreshCoreAndEvents();
  } catch (err) {
    showToast(`Soul swap failed: ${err.message}`, true);
  }
}

/* ------------------------------------------------------------------
 * One-Click Immersive Voice Stage (3-Layer AEC3 + Compression)
 * ------------------------------------------------------------------ */

function ensureAudioReceiver() {
  if (state.audioReceiver) return state.audioReceiver;
  state.audioReceiver = createEpochSafeAudioReceiver({
    defaultSampleRate: 24000,
    echoTailMs: DEFAULT_ECHO_TAIL_MS,
    enableSpeakerOutput: true,
    onPlayPcm() {
      state.voiceOrbState = "speaking";
      renderVoiceStage();
    },
    onStopPlayback() {
      state.voiceOrbState = state.micMuted ? "muted" : "listening";
      renderVoiceStage();
    },
  });
  return state.audioReceiver;
}

function updateMicMeterUi(rms, dbfsInfo = null) {
  const info = dbfsInfo || linearRmsToDbfs(rms, DBFS_FLOOR);
  const now = Date.now();
  state.micRms = rms;
  state.micDbfs = info.dbfs;
  state.micNormLevel = info.normalized;
  if (info.normalized >= state.micPeakNorm) {
    state.micPeakNorm = info.normalized;
    state.micPeakHoldTs = now;
  } else if (now - state.micPeakHoldTs > 420) {
    state.micPeakNorm = Math.max(info.normalized, state.micPeakNorm - 0.035);
  }

  const speechNow = !state.micMuted && rms >= 0.015;
  state.speechDetected = speechNow;

  const orb = $("voice-orb");
  if (orb) {
    orb.style.setProperty("--orb-level", state.micMuted ? "0" : info.normalized.toFixed(3));
    orb.classList.toggle("is-speech-detected", speechNow);
  }
  const fill = $("mic-rms-fill");
  const peak = $("mic-peak-hold");
  const dbfsLabel = $("mic-dbfs-label");
  const liveMeter = $("voice-live-meter");
  const roundedDb = Math.round(state.micDbfs);
  if (fill) fill.style.width = `${Math.round(state.micNormLevel * 100)}%`;
  if (peak) {
    peak.style.left = `${Math.min(98, Math.round(state.micPeakNorm * 100))}%`;
    peak.style.opacity = state.micPeakNorm > 0.02 ? "0.95" : "0";
  }
  if (dbfsLabel) dbfsLabel.textContent = `${roundedDb} dB`;
  if (liveMeter) {
    liveMeter.classList.toggle("is-speech", speechNow);
    if (state.micMuted) {
      liveMeter.textContent = "Mic muted";
    } else if (speechNow) {
      liveMeter.textContent = `Speech detected · ${roundedDb} dB`;
    } else if (state.micActive) {
      liveMeter.textContent = `Mic live · ${roundedDb} dB`;
    } else {
      liveMeter.textContent = `Mic ready · ${roundedDb} dB`;
    }
  }
}

function appendCompletedVoiceTurnToChat(msg) {
  const say = String(msg?.say || msg?.text || "").trim();
  if (!say) return;
  const turnKey = `${msg.session_id || "voice"}:${msg.turn_id ?? Date.now()}`;
  if (state.appendedVoiceTurnIds.has(turnKey)) return;
  state.appendedVoiceTurnIds.add(turnKey);
  state.chatTurns.push({ role: "user", content: "[Direct Neural Audio turn]" });
  state.chatTurns.push({
    role: "assistant",
    content: say,
    think: String(msg.think || ""),
    streaming: false,
    receipt: {
      context_mode: "direct_audio",
      max_tokens: msg.max_tokens || DEFAULT_MAX_TOKENS,
    },
  });
  renderChatMessages();
}

function renderVoiceStage() {
  const caps = state.capabilities;
  const snap = state.audioReceiver ? state.audioReceiver.getSnapshot() : {};
  const receipt = snap.latestProviderReceipt || state.voiceSessionReady?.provider_receipt || state.chimeraStatus?.provider_receipt || null;
  const view = resolveVoiceOrbPresentation({
    capabilities: caps,
    chimeraStatus: state.chimeraStatus,
    voiceSessionReady: state.voiceSessionReady,
    providerReceipt: receipt,
    orbState: state.voiceOrbState,
    micMuted: state.micMuted,
    speakerActive: Boolean(snap.speakerActive),
    echoMode: state.echoMode,
    pttPressed: state.pttPressed,
    voiceCaption: state.voiceCaption,
  });

  const orb = $("voice-orb");
  if (orb) {
    orb.className = `voice-orb state-${view.orbClass}${state.speechDetected && !state.micMuted ? " is-speech-detected" : ""}`;
  }

  $("voice-state-title").textContent = view.title;
  $("voice-caption").textContent = view.subtitle;
  $("voice-honest-note").textContent = view.honestNote;

  const muteBtn = $("btn-voice-mute");
  muteBtn.classList.toggle("is-muted", state.micMuted);
  $("icon-mic-on").classList.toggle("is-hidden", state.micMuted);
  $("icon-mic-off").classList.toggle("is-hidden", !state.micMuted);

  const pttBtn = $("btn-voice-ptt");
  const isPtt = state.echoMode === "push_to_talk";
  pttBtn.classList.toggle("is-hidden", !isPtt);
  pttBtn.classList.toggle("btn-ptt-active", isPtt && state.pttPressed);
  pttBtn.textContent = state.pttPressed ? "Talking… (Release)" : "Hold Space to Talk";

  const sendTurnBtn = $("btn-voice-send-turn");
  if (sendTurnBtn) {
    sendTurnBtn.classList.toggle("is-hidden", !view.showSendTurn);
  }

  const testMouthBtn = $("btn-voice-test-mouth");
  if (testMouthBtn) {
    testMouthBtn.classList.toggle("is-hidden", !view.showTestMouth);
    testMouthBtn.disabled = Boolean(state.testingMouth);
    testMouthBtn.textContent = state.testingMouth ? "Testing Speaker…" : "Test Voice Output";
  }

  $("voice-pairing-meta").textContent = view.pairing;
  $("voice-guard-meta").textContent = `${state.echoMode} · ${snap.aec3ReferenceRouted ? "AEC3 ref" : "std out"} · ${state.micFramesSent} fr`;
  renderAudioDiagnostics();
}

function sendManualVoiceTurn() {
  const rx = ensureAudioReceiver();
  rx.unlockSpeaker();
  if (state.audioWs && state.audioWs.readyState === 1) {
    try {
      state.voiceOrbState = "thinking";
      state.voiceCaption = "Sending turn…";
      state.audioWs.send(JSON.stringify({ type: "commit_utterance" }));
      renderVoiceStage();
    } catch {
      showToast("Voice socket unavailable", true);
    }
  }
}

async function runTestMouthOutput() {
  const rx = ensureAudioReceiver();
  rx.unlockSpeaker();
  state.testingMouth = true;
  state.voiceCaption = "Testing live MOSS-TTS-Realtime speaker output…";
  renderVoiceStage();

  const text = "KVDeck voice output and echo cancellation are online.";
  if (state.audioWs && state.audioWs.readyState === 1) {
    try {
      state.audioWs.send(JSON.stringify({ type: "test_mouth", text }));
      return;
    } catch {
      // Fall through to HTTP test_mouth
    }
  }
  try {
    const res = await api.testChimeraMouth(text);
    if (res?.ok && res.pcm16_b64) {
      rx.playBase64Pcm16(res.pcm16_b64, res.sample_rate || 24000);
      state.voiceCaption = res.spoken_text || text;
    } else {
      state.voiceCaption = res?.error || "Live MOSS-TTS-Realtime mouth endpoint is not connected.";
      showToast(state.voiceCaption, true);
    }
  } catch (err) {
    state.voiceCaption = err?.message || "Voice output test failed.";
    showToast(state.voiceCaption, true);
  } finally {
    state.testingMouth = false;
    renderVoiceStage();
  }
}

async function enterVoiceMode() {
  // Unlock playback AudioContext & WebRTC AEC3 <audio> synchronously inside user click gesture!
  const rx = ensureAudioReceiver();
  rx.unlockSpeaker();

  state.voiceModeActive = true;
  state.micMuted = false;
  state.voiceStatus = null;
  state.testingMouth = false;
  state.speechDetected = false;
  const initView = resolveVoiceOrbPresentation({
    capabilities: state.capabilities,
    chimeraStatus: state.chimeraStatus,
    voiceSessionReady: state.voiceSessionReady,
    echoMode: state.echoMode,
  });
  state.voiceOrbState = initView.isDirectAudioLive ? "listening" : "check";
  state.voiceCaption = initView.isDirectAudioLive
    ? "Speak naturally — Direct Neural Audio and AEC3 active."
    : TIER0_CHECK_SUBTITLE;

  $("chat-stage").classList.add("is-hidden");
  $("voice-stage").classList.remove("is-hidden");
  $("voice-stage").setAttribute("aria-hidden", "false");
  $("mode-btn-chat").classList.remove("is-active");
  $("mode-btn-voice").classList.add("is-active");
  renderVoiceStage();

  // One-click: automatically connect WS + start mic capture
  if (!state.audioWs || state.audioWs.readyState > 1) {
    state.audioWsStatus = "connecting";
    state.audioWs = connectDirectAudioWs({
      onStatus(st) {
        state.audioWsStatus = st;
        if (st === "closed" || st === "error") {
          rx.flushSpeakerOutput();
          state.testingMouth = false;
        }
        renderVoiceStage();
      },
      onJson(msg) {
        if (!msg || typeof msg !== "object") return;
        rx.handleJson(msg);
        const t = String(msg.type || "");
        if (t === "session_ready") {
          state.voiceSessionReady = msg;
          if (!state.chimeraStatus) state.chimeraStatus = {};
          if (msg.per_organ_modes) state.chimeraStatus.per_organ_modes = msg.per_organ_modes;
          if (typeof msg.live_neural_verified === "boolean") {
            state.chimeraStatus.live_neural_verified = msg.live_neural_verified;
          }
          if (msg.provider_receipt) state.chimeraStatus.provider_receipt = msg.provider_receipt;
          const liveNow = Boolean(msg.direct_audio_brain_ready || msg.live_neural_verified);
          state.voiceOrbState = state.micMuted ? "muted" : liveNow ? "listening" : "check";
          if (liveNow && state.voiceCaption === TIER0_CHECK_SUBTITLE) {
            state.voiceCaption = "Speak naturally — Direct Neural Audio and AEC3 active.";
          }
          renderVoiceStage();
          return;
        }
        if (t === "duplex_telemetry") {
          state.lastDuplexState = msg.state || null;
          if (state.drawerOpen && state.drawerTab === "audio") {
            renderAudioDiagnostics();
          }
          return;
        }
        if (t === "voice_status") {
          state.voiceStatus = msg;
          state.testingMouth = false;
          if (msg.message) state.voiceCaption = String(msg.message);
          if (msg.ready === false || msg.code === "DIRECT_AUDIO_BRAIN_OFFLINE") {
            state.voiceOrbState = state.micMuted ? "muted" : "check";
          }
          renderVoiceStage();
          return;
        }
        if (t === "thinking") {
          state.voiceOrbState = "thinking";
          state.voiceCaption = "Thinking…";
          renderVoiceStage();
          return;
        }
        if (t === "brain_reply") {
          const spoken = String(msg.say || msg.text || "").trim();
          if (spoken) state.voiceCaption = spoken;
          renderVoiceStage();
          return;
        }
        if (t === "turn_complete") {
          state.voiceOrbState = state.micMuted ? "muted" : "listening";
          const spoken = String(msg.say || msg.text || "").trim();
          if (spoken) state.voiceCaption = spoken;
          appendCompletedVoiceTurnToChat(msg);
          renderVoiceStage();
          return;
        }
        if (t === "test_mouth_ack") {
          state.testingMouth = false;
          if (msg.text) state.voiceCaption = String(msg.text);
          renderVoiceStage();
          return;
        }
        if (t === "provider_receipt") {
          renderVoiceStage();
          return;
        }
        if (t === "error") {
          state.testingMouth = false;
          state.voiceOrbState = state.micMuted ? "muted" : "listening";
          state.voiceCaption = String(msg.error || "Voice session error");
          showToast(state.voiceCaption, true);
          renderVoiceStage();
          return;
        }
        if (t === "transcript" || t === "say" || msg.text) {
          state.voiceCaption = String(msg.text || msg.say || msg.content || state.voiceCaption);
          renderVoiceStage();
        }
      },
      onBinary(buf) {
        rx.handleBinary(buf);
      },
    });
  }

  if (!state.micStreamer) {
    state.micStreamer = createMicPcm16Streamer({
      targetSampleRate: 16000,
      frameMs: 20,
      onFrame(frameBytes, meta) {
        if (state.micMuted) return;
        const rx = ensureAudioReceiver();
        const nowMs = Date.now();
        const spk = rx.getSpeakerState(nowMs);
        const guard = evaluateEchoGuard({
          mode: state.echoMode,
          micRms: meta.rms,
          speakerActive: spk.speakerActive,
          speakerRms: spk.speakerRms,
          nowMs,
          lastSpeakerActiveMs: spk.lastSpeakerActiveMs,
          echoTailMs: DEFAULT_ECHO_TAIL_MS,
          pttPressed: state.pttPressed,
        });
        if (guard.triggerBargeIn && nowMs - state.lastAutoBargeInMs > 350) {
          state.lastAutoBargeInMs = nowMs;
          triggerBargeIn(`studio_v2_${guard.reason}`).catch(() => {});
        }
        if (!guard.transmit) {
          state.micFramesSuppressed += 1;
          return;
        }
        state.micFramesSent += 1;
        if (state.audioWs && state.audioWs.readyState === 1) {
          try {
            state.audioWs.send(frameBytes.buffer);
          } catch {
            // handled on ws close
          }
        }
      },
      onLevel(rms, dbfsInfo) {
        updateMicMeterUi(rms, dbfsInfo);
      },
      onError() {
        // Handled quietly via calm voice stage caption (zero alarming error spam)
      },
    });
  }

  try {
    await state.micStreamer.start();
    state.micActive = true;
    renderVoiceStage();
  } catch {
    state.micActive = false;
    state.voiceCaption = "Microphone unavailable or permission denied — grant mic access to stream live.";
    renderVoiceStage();
  }
}

function exitVoiceMode() {
  state.voiceModeActive = false;
  state.micActive = false;
  state.micMuted = false;
  state.pttPressed = false;
  if (state.micStreamer) {
    state.micStreamer.stop();
  }
  if (state.audioReceiver) {
    state.audioReceiver.flushSpeakerOutput();
  }
  if (state.audioWs) {
    try {
      state.audioWs.close();
    } catch {
      // ignore close error
    }
    state.audioWs = null;
    state.audioWsStatus = "disconnected";
  }
  state.micPeakNorm = 0;
  updateMicMeterUi(0, linearRmsToDbfs(0, DBFS_FLOOR));
  $("voice-settings-popover").classList.add("is-hidden");
  $("voice-stage").classList.add("is-hidden");
  $("voice-stage").setAttribute("aria-hidden", "true");
  $("chat-stage").classList.remove("is-hidden");
  $("mode-btn-chat").classList.add("is-active");
  $("mode-btn-voice").classList.remove("is-active");
  renderAudioDiagnostics();
}

function setPttPressed(pressed) {
  const next = Boolean(pressed);
  if (state.pttPressed === next) return;
  state.pttPressed = next;
  if (next && state.voiceModeActive && state.echoMode === "push_to_talk") {
    const rx = ensureAudioReceiver();
    const spk = rx.getSpeakerState();
    if (spk.speakerActive || spk.inEchoTail) {
      triggerBargeIn("studio_v2_ptt_barge_in").catch(() => {});
    }
  } else if (!next && state.voiceModeActive && state.echoMode === "push_to_talk") {
    if (state.audioWs && state.audioWs.readyState === 1) {
      try {
        state.audioWs.send(JSON.stringify({ type: "commit_utterance" }));
      } catch {
        // ignore ws error
      }
    }
  }
  renderVoiceStage();
}

async function triggerBargeIn(reason = "studio_v2_barge_in") {
  const rx = ensureAudioReceiver();
  const frame = rx.buildBargeIn(reason);
  if (state.audioWs && state.audioWs.readyState === 1) {
    state.audioWs.send(JSON.stringify(frame));
  }
  try {
    await api.bargeInChimera(reason);
  } catch {
    // non-fatal
  }
  renderVoiceStage();
}

/* ------------------------------------------------------------------
 * Door 2: KV-as-RAM Memory Lab
 * ------------------------------------------------------------------ */

function renderSlotRibbon() {
  const st = state.studioState || {};
  const ribbon = st.busSlotRibbon || {};
  const slots = ribbon.slots || [];
  const bricks = st.activeBricks || [];
  const nativeLive = Boolean(state.capabilities?.features?.["kv.native_mount"]?.verified);
  const pageToks = state.capabilities?.limits?.page_tokens ?? 64;

  $("rev-pill").textContent = `rev ${st.busRevision ?? ribbon.bus_revision ?? 0}`;
  const resPill = $("residency-mode-pill");
  if (nativeLive) {
    resPill.textContent = "Physical · Native .kvb Live";
    resPill.className = "pill pill-emerald";
  } else {
    resPill.textContent = "Logical · TEXT_ONLY (Tier 0)";
    resPill.className = "pill";
  }

  $("ribbon-stats").textContent = `${slots.length} mounted · ${fmtNum(ribbon.total_tokens || 0)} tok · ${fmtNum(ribbon.total_pages || 0)} pages (${pageToks} tok/page)`;

  const bar = $("slot-ribbon-bar");
  if (!slots.length) {
    bar.innerHTML = `<div class="ribbon-empty">No bricks mounted yet — select a workspace file above to mount into ordered KV-as-RAM slots.</div>`;
  } else {
    const total = Math.max(1, slots.reduce((acc, s) => acc + Math.max(32, Number(s.tokens) || 32), 0));
    bar.innerHTML = slots.map((s) => {
      const pct = Math.max(8, Math.round((Math.max(32, Number(s.tokens) || 32) / total) * 100));
      const tier = String(s.tier || "T1").toUpperCase();
      return `<div class="ribbon-seg seg-${escapeHtml(tier)}" style="flex:${pct} 1 0" title="${escapeHtml(s.title)} · ${escapeHtml(tier)} · ${escapeHtml(s.residency)} · ${fmtNum(s.tokens)} tok">${escapeHtml(tier)} · ${escapeHtml(s.title)}</div>`;
    }).join("");
  }

  const list = $("slot-brick-list");
  if (!bricks.length) {
    list.innerHTML = `<div class="muted-xs">Mounted bricks appear here with logical role, residency badge, pin state, and evict controls.</div>`;
  } else {
    list.innerHTML = bricks.map((b) => {
      const pinned = Boolean(b.pinned);
      const residency = nativeLive ? (b.residency || "VRAM_ACTIVE") : "TEXT_ONLY";
      return `
        <div class="brick-item">
          <div class="brick-head">
            <span class="brick-title" title="${escapeHtml(b.file || b.id)}">${escapeHtml(b.title || b.id)}</span>
            <span class="status-pill ${pinned ? "st-applied" : "st-unsupported"}">${escapeHtml(b.tier || "T1")}${pinned ? " · PIN" : ""}</span>
          </div>
          <div class="brick-meta">
            <span>${escapeHtml(residency)}</span>
            <span>·</span>
            <span>${escapeHtml(fmtNum(b.tokens || 0))} tok</span>
            <span>·</span>
            <span>${escapeHtml(fmtNum(b.pages || 1))} pg</span>
          </div>
          <div class="brick-actions">
            <button type="button" class="btn btn-ghost btn-sm" data-brick-pin="${escapeHtml(b.id)}" data-pinned="${pinned ? "0" : "1"}">${pinned ? "Unpin" : "Pin"}</button>
            <button type="button" class="btn btn-danger-ghost btn-sm" data-brick-evict="${escapeHtml(b.id)}">Evict</button>
          </div>
        </div>
      `;
    }).join("");
  }

  const mountSel = $("mount-file-select");
  if (mountSel) {
    const prev = mountSel.value;
    const files = state.files || [];
    mountSel.innerHTML = files.length
      ? files.map((f) => {
          const p = typeof f === "string" ? f : f.path;
          return `<option value="${escapeHtml(p)}">${escapeHtml(p)}</option>`;
        }).join("")
      : `<option value="">No workspace files</option>`;
    if (prev && files.some((f) => (typeof f === "string" ? f : f.path) === prev)) {
      mountSel.value = prev;
    }
  }
}

function renderCoreInspector() {
  const payload = state.canonicalCore;
  const host = $("core-layer-panel");
  if (!payload || !payload.canonical_layers) {
    host.innerHTML = `<div class="muted-xs">Loading canonical 4-layer .kvcore/ cartridge…</div>`;
    return;
  }

  $("core-sha-pill").textContent = `sha256: ${shortHash(payload.core_sha256)}`;
  $("core-meta-sub").textContent = `schema: ${payload.canonical_schema || "kvdeck.kvcore.4layer.v1"} · core_id: ${payload.core_id || "—"}`;
  const layers = payload.canonical_layers;
  const active = state.activeLayer;

  if (active === "00_core") {
    const l0 = layers["00_core"] || {};
    const gp = l0.growth_policy || {};
    const hashes = l0.layer_hashes || payload.layer_hashes || {};
    host.innerHTML = `
      <div class="layer-grid">
        <div class="subcard">
          <h3 class="subcard-title">Cartridge Identity &amp; Growth Policy</h3>
          <div class="kv-mini"><div class="kv-mini-label">core_id</div><div class="kv-mini-val">${escapeHtml(l0.core_id || "—")}</div></div>
          <div class="kv-mini"><div class="kv-mini-label">core_sha256</div><div class="kv-mini-val">${escapeHtml(l0.core_sha256 || "—")}</div></div>
          <div class="kv-mini"><div class="kv-mini-label">default_max_tokens (floor ${fmtNum(gp.hard_floor_max_tokens || 65536)})</div><div class="kv-mini-val">${escapeHtml(fmtNum(gp.default_max_tokens || DEFAULT_MAX_TOKENS))}</div></div>
        </div>
        <div class="subcard">
          <h3 class="subcard-title">Per-Layer Integrity Hashes</h3>
          ${Object.entries(hashes).map(([k, v]) => `
            <div class="kv-mini"><div class="kv-mini-label">${escapeHtml(k)}</div><div class="kv-mini-val">${escapeHtml(String(v))}</div></div>
          `).join("")}
        </div>
      </div>
    `;
    return;
  }

  if (active === "01_soul") {
    const l1 = layers["01_soul"] || {};
    const principles = Array.isArray(l1.principles) ? l1.principles.join("\n") : "";
    host.innerHTML = `
      <form id="form-soul-edit" class="layer-grid">
        <div class="subcard">
          <h3 class="subcard-title">Persona &amp; Principles (01_soul)</h3>
          <div class="form-stack">
            <label class="muted-xs">Name</label>
            <input id="edit-soul-name" class="input" value="${escapeHtml(l1.name || "")}" />
            <label class="muted-xs">Description</label>
            <input id="edit-soul-desc" class="input" value="${escapeHtml(l1.description || "")}" />
            <label class="muted-xs">Principles (one per line)</label>
            <textarea id="edit-soul-principles" class="textarea">${escapeHtml(principles)}</textarea>
          </div>
        </div>
        <div class="subcard">
          <h3 class="subcard-title">Behavioral Policy &amp; Voice</h3>
          <div class="kv-mini"><div class="kv-mini-label">soul_id</div><div class="kv-mini-val">${escapeHtml(l1.soul_id || "—")}</div></div>
          <div class="kv-mini"><div class="kv-mini-label">voice_pack</div><div class="kv-mini-val">${escapeHtml(l1.voice_pack || "hero")}</div></div>
          <div class="kv-mini"><div class="kv-mini-label">VoE Deadzone / Escalate</div><div class="kv-mini-val">${escapeHtml(l1.voe_tau_deadzone ?? 0.25)} / ${escapeHtml(l1.voe_tau_escalate ?? 0.7)}</div></div>
          <button type="submit" class="btn btn-primary btn-sm">Save 01_soul Layer</button>
        </div>
      </form>
    `;
    return;
  }

  if (active === "02_episodic") {
    const l2 = layers["02_episodic"] || {};
    const facts = Array.isArray(l2.facts) ? l2.facts : [];
    const tombstones = Array.isArray(l2.tombstones) ? l2.tombstones : [];
    const bleedVal = l2.stale_bleed_pct !== null && l2.stale_bleed_pct !== undefined
      ? `${Number(l2.stale_bleed_pct).toFixed(1)}%`
      : String(l2.stale_bleed_status || "unmeasured");

    host.innerHTML = `
      <div class="layer-grid">
        <div class="subcard">
          <h3 class="subcard-title">
            <span>Active Episodic Facts</span>
            <span class="pill pill-emerald">${facts.length} active</span>
          </h3>
          <form id="form-fact-upsert" class="form-row">
            <input id="fact-key-input" class="input" placeholder="fact key (e.g. target_port)" required />
            <input id="fact-val-input" class="input" placeholder="active value" required />
            <button type="submit" class="btn btn-primary btn-sm">Upsert Fact</button>
          </form>
          <div class="item-list">
            ${facts.length ? facts.map((f) => `
              <div class="fact-row">
                <div><span class="fact-key">${escapeHtml(f.key)}</span> = ${escapeHtml(f.value)}</div>
                <button type="button" class="btn btn-danger-ghost btn-sm" data-tombstone-key="${escapeHtml(f.key)}">RetconShear</button>
              </div>
            `).join("") : `<div class="muted-xs">No active B10 facts recorded yet.</div>`}
          </div>
          <label class="muted-xs">Episodic Lessons (<code>l3_lessons.md</code>)</label>
          <textarea id="edit-lessons-md" class="textarea">${escapeHtml(l2.lessons_md || "")}</textarea>
          <div><button type="button" id="btn-save-lessons" class="btn btn-secondary btn-sm">Save Lessons</button></div>
        </div>

        <div class="subcard">
          <h3 class="subcard-title">
            <span>RetconShear (B10) Superseded Audit History</span>
            <span class="pill pill-amber">${tombstones.length} tombstones · bleed: ${escapeHtml(bleedVal)}</span>
          </h3>
          <p class="muted-xs">Strictly isolated from active facts. Superseded entries remain auditable without contaminating active context.</p>
          <div class="item-list">
            ${tombstones.length ? tombstones.map((tb) => `
              <div class="fact-row is-tombstone">
                <div>
                  <span class="fact-key">${escapeHtml(tb.key)}</span>
                  <span class="muted-xs"> → ${escapeHtml(tb.replaced_by || "[EXCISED]")}</span>
                  <div class="muted-xs mono">${escapeHtml(tb.superseded_value || "")} (${escapeHtml(tb.reason || "retcon_shear")})</div>
                </div>
              </div>
            `).join("") : `<div class="muted-xs">No superseded tombstones recorded yet.</div>`}
          </div>
        </div>
      </div>
    `;
    return;
  }

  const l3 = layers["03_indexed"] || {};
  const lexTerms = l3.lexicon?.terms || [];
  const procItems = l3.procedural?.items || [];
  const mounted = l3.world_mounts?.mounted_bricks || [];
  host.innerHTML = `
    <div class="layer-grid">
      <div class="subcard">
        <h3 class="subcard-title">
          <span>Indexed Lexicon Terms</span>
          <span class="pill pill-mono">${lexTerms.length} terms</span>
        </h3>
        <form id="form-lex-upsert" class="form-row">
          <input id="lex-term-input" class="input" placeholder="term (e.g. PlatoEar)" required />
          <input id="lex-pron-input" class="input" placeholder="pronunciation" required />
          <button type="submit" class="btn btn-primary btn-sm">Add Term</button>
        </form>
        <div class="item-list">
          ${lexTerms.length ? lexTerms.map((t) => `
            <div class="fact-row">
              <div><span class="fact-key">${escapeHtml(t.term)}</span> · <span class="mono">${escapeHtml(t.pronunciation)}</span></div>
              <span class="muted-xs">${escapeHtml(t.notes || "")}</span>
            </div>
          `).join("") : `<div class="muted-xs">No lexicon entries indexed yet.</div>`}
        </div>
      </div>
      <div class="subcard">
        <h3 class="subcard-title">World Mounts, Reflexes &amp; Procedural</h3>
        <div class="kv-mini"><div class="kv-mini-label">Mounted Bricks</div><div class="kv-mini-val">${escapeHtml(mounted.length ? mounted.join(", ") : "none")}</div></div>
        <div class="kv-mini"><div class="kv-mini-label">Hebbian Reflex Edges</div><div class="kv-mini-val">${escapeHtml(fmtNum(l3.reflexes?.hebbian_edge_count ?? 0))} (step_t=${escapeHtml(l3.reflexes?.step_t ?? 0)})</div></div>
        <div class="kv-mini"><div class="kv-mini-label">Procedural Items</div><div class="kv-mini-val">${escapeHtml(procItems.length ? procItems.map((i) => i.name).join(", ") : "none")}</div></div>
      </div>
    </div>
  `;
}

/* ------------------------------------------------------------------
 * Door 3: Live Compare
 * ------------------------------------------------------------------ */

function renderCompareFiles() {
  const host = $("compare-file-chips");
  if (!host) return;
  const files = (state.files || []).slice(0, 12);
  if (!files.length) {
    host.innerHTML = `<span class="muted-xs">No workspace files detected</span>`;
    return;
  }
  host.innerHTML = files.map((f) => {
    const p = typeof f === "string" ? f : f.path;
    const checked = state.compareSelectedFiles.has(p) ? " checked" : "";
    return `
      <label class="file-chip">
        <input type="checkbox" data-compare-file="${escapeHtml(p)}"${checked} />
        <span>${escapeHtml(p)}</span>
      </label>
    `;
  }).join("");
}

function renderLaneMetrics(rcpt) {
  const cached = rcpt && rcpt.cached_tokens !== null && rcpt.cached_tokens !== undefined ? fmtNum(rcpt.cached_tokens) : "n/a";
  const ttft = rcpt ? fmtMs(rcpt.ttft_ms) : "—";
  const elapsed = rcpt ? fmtMs(rcpt.total_ms ?? (rcpt.wall_s != null ? rcpt.wall_s * 1000 : null)) : "—";
  return `
    <div class="kv-mini"><div class="kv-mini-label">cached_tokens</div><div class="kv-mini-val">${escapeHtml(cached)}</div></div>
    <div class="kv-mini"><div class="kv-mini-label">TTFT</div><div class="kv-mini-val">${escapeHtml(ttft)}</div></div>
    <div class="kv-mini"><div class="kv-mini-label">Elapsed</div><div class="kv-mini-val">${escapeHtml(elapsed)}</div></div>
  `;
}

function renderCompareResult() {
  const res = state.lastCompareResult;
  const proofHost = $("compare-proof-strip");
  const exportBtn = $("btn-compare-export");
  const l2 = state.canonicalCore?.canonical_layers?.["02_episodic"] || {};
  const activeFactsCount = Array.isArray(l2.facts) ? l2.facts.length : 0;
  const tombCount = Array.isArray(l2.tombstones) ? l2.tombstones.length : 0;

  $("lane-b-facts").innerHTML = `
    <span class="rcpt-tag">active facts <strong>${activeFactsCount}</strong></span>
    <span class="rcpt-tag">RetconShear (B10) excised <strong>${tombCount}</strong></span>
  `;

  if (!res) {
    exportBtn.disabled = true;
    proofHost.innerHTML = `
      <span class="pill pill-mono">schema: kvdeck.compare.result.v1</span>
      <span class="pill pill-mono">legacy_native_bricks_disabled=true</span>
      <span class="pill pill-mono">single_gpu_fairness=true</span>
    `;
    $("lane-a-metrics").innerHTML = renderLaneMetrics(null);
    $("lane-b-metrics").innerHTML = renderLaneMetrics(null);
    return;
  }

  exportBtn.disabled = false;
  const iso = res.isolation || {};
  const sha = iso.workspaces?.kvos?.workspace_manifest_sha256 || iso.workspaces?.sprawl?.workspace_manifest_sha256 || "—";
  const legDisabled = iso.cache_isolation?.legacy_native_bricks_disabled ?? true;
  const matched = Boolean(iso.manifests_matched);
  const nonOverlap = Boolean(iso.verified_non_overlapping);

  proofHost.innerHTML = `
    <span class="pill pill-emerald">${escapeHtml(res.execution_order || "sequential_no_contention")}</span>
    <span class="pill pill-mono" title="${escapeHtml(sha)}">manifest ${escapeHtml(shortHash(sha))}</span>
    <span class="pill ${matched ? "pill-emerald" : "pill-amber"}">manifests_matched=${String(matched)}</span>
    <span class="pill pill-mono">legacy_native_bricks_disabled=${String(legDisabled)}</span>
    <span class="pill ${nonOverlap ? "pill-emerald" : "pill-amber"}">non_overlapping=${String(nonOverlap)}</span>
  `;

  const laneA = res.lanes?.legacy_flat || {};
  const laneB = res.lanes?.kv_os || {};
  $("lane-a-metrics").innerHTML = renderLaneMetrics(laneA.receipt);
  $("lane-b-metrics").innerHTML = renderLaneMetrics(laneB.receipt);
  $("lane-a-output").textContent = laneA.answer || (res.errors?.length ? JSON.stringify(res.errors, null, 2) : "(empty response)");
  $("lane-b-output").textContent = laneB.answer || (res.errors?.length ? JSON.stringify(res.errors, null, 2) : "(empty response)");
}

async function handleRunCompare(evt) {
  evt.preventDefault();
  const prompt = String($("compare-prompt").value || "").trim();
  if (!prompt) {
    showToast("Enter a prompt to run Live Compare", true);
    return;
  }
  const btn = $("btn-compare-run");
  btn.disabled = true;
  btn.textContent = "Running sequentially…";
  try {
    const res = await api.runMatchedCompare({
      message: prompt,
      mountFiles: [...state.compareSelectedFiles],
      maxTokens: DEFAULT_MAX_TOKENS,
      executionMode: "sequential",
      counterbalance: $("compare-counterbalance").checked,
    });
    state.lastCompareResult = res;
    renderCompareResult();
    showToast(`Matched compare complete (${res.execution_order || "sequential_no_contention"})`);
    refreshCoreAndEvents().catch(() => {});
  } catch (err) {
    showToast(`Compare failed: ${err.message}`, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Matched Compare";
  }
}

/* ------------------------------------------------------------------
 * Navigation, Refresh & SSE
 * ------------------------------------------------------------------ */

function switchDoor(door) {
  if (door !== "chat" && state.voiceModeActive) {
    exitVoiceMode();
  }
  state.activeDoor = door;
  $("plus-popover").classList.add("is-hidden");
  document.querySelectorAll(".nav-item[data-door]").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.door === door);
  });
  document.querySelectorAll(".door-view").forEach((view) => {
    view.classList.toggle("is-active", view.id === `door-${door}`);
  });
}

function toggleDrawer(force, tab = null) {
  state.drawerOpen = typeof force === "boolean" ? force : !state.drawerOpen;
  if (tab) state.drawerTab = tab;
  const drawer = $("config-drawer");
  drawer.classList.toggle("is-open", state.drawerOpen);
  drawer.setAttribute("aria-hidden", String(!state.drawerOpen));
  $("nav-inspector").setAttribute("aria-expanded", String(state.drawerOpen));
  document.querySelectorAll(".drawer-tab").forEach((b) => b.classList.toggle("is-active", b.dataset.dtab === state.drawerTab));
  $("drawer-pane-config").classList.toggle("is-active", state.drawerTab === "config");
  $("drawer-pane-events").classList.toggle("is-active", state.drawerTab === "events");
  $("drawer-pane-audio").classList.toggle("is-active", state.drawerTab === "audio");
  if (state.drawerOpen) {
    renderEffectiveConfig();
    renderEventsLog();
    renderAudioDiagnostics();
  }
}

async function refreshLightState() {
  const [caps, st, eff] = await Promise.all([
    api.getCapabilities(),
    api.getState(),
    api.getEffectiveConfig({ maxTokens: DEFAULT_MAX_TOKENS }).catch(() => null),
  ]);
  state.capabilities = caps;
  state.studioState = st;
  if (eff) state.effectiveConfig = eff;
  renderChrome();
  renderSidebarLists();
  renderSlotRibbon();
  renderEffectiveConfig();
  renderAudioDiagnostics();
}

async function refreshCoreAndEvents() {
  const [core, replay] = await Promise.all([
    api.getCanonicalCoreLayers().catch(() => null),
    api.replayEvents({ afterCursor: 0, limit: 128 }).catch(() => null),
  ]);
  if (core) state.canonicalCore = core;
  if (replay && Array.isArray(replay.events)) {
    state.events = replay.events;
    state.latestCursor = Number(replay.latest_cursor || state.latestCursor);
  }
  renderChrome();
  renderSidebarLists();
  renderCoreInspector();
  renderCompareResult();
  renderEventsLog();
}

function startSse() {
  if (state.sse) state.sse.close();
  state.sse = api.subscribeEvents({
    afterCursor: state.latestCursor,
    onStatus(st) {
      if (st === "open") {
        $("conn-dot").className = `status-dot ${state.capabilities?.deployment?.live ? "dot-live" : "dot-warn"}`;
      } else if (st === "error") {
        $("conn-dot").className = "status-dot dot-err";
      }
    },
    onEvent(evName, payload) {
      if (typeof payload.cursor === "number") {
        state.latestCursor = Math.max(state.latestCursor, payload.cursor);
        state.events.push({
          cursor: payload.cursor,
          kind: payload.kind || evName,
          legacy_type: evName,
          workspace_revision: payload.workspace_revision ?? state.studioState?.busRevision ?? 0,
          payload,
        });
        if (state.events.length > 200) state.events.shift();
        $("cursor-badge").textContent = `c${state.latestCursor}`;
        if (state.drawerOpen && state.drawerTab === "events") renderEventsLog();
      } else if (evName === "connected" && typeof payload.latest_cursor === "number") {
        state.latestCursor = Math.max(state.latestCursor, payload.latest_cursor);
        $("cursor-badge").textContent = `c${state.latestCursor}`;
      }
      if (evName === "state_sync" || evName === "kv_mount" || evName === "kv_evict") {
        refreshLightState().catch(() => {});
      }
      if (evName === "soul_swapped" || evName === "memory_diff") {
        refreshCoreAndEvents().catch(() => {});
      }
    },
  });
}

async function bootstrap() {
  try {
    const [caps, st, eff, core, presetsRes, filesRes, replay, chimera] = await Promise.all([
      api.getCapabilities(),
      api.getState(),
      api.getEffectiveConfig({ maxTokens: DEFAULT_MAX_TOKENS }).catch(() => null),
      api.getCanonicalCoreLayers().catch(() => null),
      api.listCorePresets().catch(() => ({ presets: [] })),
      api.listFiles().catch(() => ({ files: [] })),
      api.replayEvents({ afterCursor: 0, limit: 128 }).catch(() => ({ events: [], latest_cursor: 0 })),
      api.getChimeraStatus().catch(() => null),
    ]);
    state.capabilities = caps;
    state.studioState = st;
    state.effectiveConfig = eff;
    state.canonicalCore = core;
    state.presets = presetsRes?.presets || [];
    state.files = filesRes?.files || [];
    state.events = replay?.events || [];
    state.latestCursor = Number(replay?.latest_cursor || 0);
    state.chimeraStatus = chimera;
    if (state.files.length) {
      const firstPath = typeof state.files[0] === "string" ? state.files[0] : state.files[0].path;
      if (firstPath) state.compareSelectedFiles.add(firstPath);
    }

    renderChrome();
    renderSidebarLists();
    renderChatMessages();
    renderSlotRibbon();
    renderCoreInspector();
    renderCompareFiles();
    renderCompareResult();
    renderEffectiveConfig();
    renderEventsLog();
    renderAudioDiagnostics();
    startSse();
  } catch (err) {
    showToast(`Failed to connect KVDeck: ${err.message}`, true);
  }
}

/* ------------------------------------------------------------------
 * Event Wiring
 * ------------------------------------------------------------------ */

function wireEvents() {
  // Sidebar collapse & navigation
  $("btn-sidebar-collapse").addEventListener("click", () => {
    state.sidebarCollapsed = true;
    $("sidebar").classList.add("is-collapsed");
    $("btn-sidebar-expand").classList.remove("is-hidden");
  });
  $("btn-sidebar-expand").addEventListener("click", () => {
    state.sidebarCollapsed = false;
    $("sidebar").classList.remove("is-collapsed");
    $("btn-sidebar-expand").classList.add("is-hidden");
  });

  $("nav-new-chat").addEventListener("click", () => {
    if (state.voiceModeActive) exitVoiceMode();
    state.chatTurns = [];
    switchDoor("chat");
    renderChatMessages();
    $("chat-input").focus();
  });
  $("nav-memory").addEventListener("click", () => switchDoor("memory"));
  $("nav-compare").addEventListener("click", () => switchDoor("compare"));
  $("nav-inspector").addEventListener("click", () => toggleDrawer());
  $("btn-sidebar-settings").addEventListener("click", () => toggleDrawer(true, "audio"));
  $("btn-drawer-close").addEventListener("click", () => toggleDrawer(false));

  $("sidebar-souls").addEventListener("click", (evt) => {
    const btn = evt.target.closest("[data-swap-soul]");
    if (btn) swapSoulByPreset(btn.dataset.swapSoul);
  });

  // Inspector drawer tabs
  document.querySelectorAll(".drawer-tab").forEach((btn) => {
    btn.addEventListener("click", () => toggleDrawer(true, btn.dataset.dtab));
  });
  $("btn-cfg-refresh").addEventListener("click", async () => {
    try {
      state.effectiveConfig = await api.getEffectiveConfig({ maxTokens: DEFAULT_MAX_TOKENS });
      renderEffectiveConfig();
      showToast("Effective config refreshed");
    } catch (err) {
      showToast(err.message, true);
    }
  });
  $("btn-events-replay").addEventListener("click", async () => {
    try {
      const rep = await api.replayEvents({ afterCursor: 0, limit: 128 });
      state.events = rep.events || [];
      state.latestCursor = Number(rep.latest_cursor || 0);
      renderChrome();
      renderEventsLog();
    } catch (err) {
      showToast(err.message, true);
    }
  });
  $("btn-diag-bargein").addEventListener("click", () => triggerBargeIn("studio_v2_inspector_barge_in"));

  // Door 1 composer & popovers
  $("chat-form").addEventListener("submit", handleSendChat);
  $("chat-input").addEventListener("input", (e) => {
    e.target.style.height = "auto";
    e.target.style.height = `${Math.min(160, e.target.scrollHeight)}px`;
    syncComposerButtons();
  });
  $("chat-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      $("chat-form").requestSubmit();
    }
  });

  $("btn-composer-plus").addEventListener("click", (e) => {
    e.stopPropagation();
    const pop = $("plus-popover");
    const open = pop.classList.toggle("is-hidden");
    $("btn-composer-plus").setAttribute("aria-expanded", String(!open));
  });

  $("btn-policy-chip").addEventListener("click", () => {
    state.policyMode = state.policyMode === "kv_os" ? "legacy" : "kv_os";
    renderChrome();
    showToast(`Policy → ${state.policyMode === "kv_os" ? "KV-OS" : "Classic Flat"}`);
  });

  $("plus-popover").addEventListener("click", (e) => {
    const pol = e.target.closest("[data-policy]");
    if (pol) {
      state.policyMode = pol.dataset.policy;
      renderChrome();
    }
  });

  $("btn-quick-mount").addEventListener("click", async () => {
    const file = $("quick-mount-select").value;
    if (!file) return;
    try {
      await api.mountFile(file, "T1");
      $("plus-popover").classList.add("is-hidden");
      showToast(`Mounted ${file} into T1`);
      await refreshLightState();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  $("btn-soul-swap").addEventListener("click", async () => {
    const preset = $("soul-select").value;
    if (!preset) return;
    $("plus-popover").classList.add("is-hidden");
    await swapSoulByPreset(preset);
  });

  // One-click Voice launch & Voice Stage controls
  $("btn-launch-voice").addEventListener("click", () => enterVoiceMode());
  $("mode-btn-voice").addEventListener("click", () => enterVoiceMode());
  $("mode-btn-chat").addEventListener("click", () => {
    if (state.voiceModeActive) exitVoiceMode();
  });

  $("btn-voice-mute").addEventListener("click", () => {
    state.micMuted = !state.micMuted;
    if (state.micMuted) updateMicMeterUi(0, linearRmsToDbfs(0, DBFS_FLOOR));
    renderVoiceStage();
  });

  $("btn-voice-settings").addEventListener("click", (e) => {
    e.stopPropagation();
    const pop = $("voice-settings-popover");
    const closed = pop.classList.toggle("is-hidden");
    $("btn-voice-settings").setAttribute("aria-expanded", String(!closed));
  });

  $("btn-voice-end").addEventListener("click", () => exitVoiceMode());

  $("audio-echo-mode").addEventListener("change", (evt) => {
    state.echoMode = evt.target.value || "full_duplex_aec";
    state.pttPressed = false;
    renderVoiceStage();
  });

  const pttBtn = $("btn-voice-ptt");
  pttBtn.addEventListener("pointerdown", () => {
    ensureAudioReceiver().unlockSpeaker();
    setPttPressed(true);
  });
  pttBtn.addEventListener("pointerup", () => setPttPressed(false));
  pttBtn.addEventListener("pointerleave", () => setPttPressed(false));
  pttBtn.addEventListener("pointercancel", () => setPttPressed(false));

  const sendTurnBtn = $("btn-voice-send-turn");
  if (sendTurnBtn) {
    sendTurnBtn.addEventListener("click", () => sendManualVoiceTurn());
  }
  const testMouthBtn = $("btn-voice-test-mouth");
  if (testMouthBtn) {
    testMouthBtn.addEventListener("click", () => {
      runTestMouthOutput().catch(() => {});
    });
  }

  window.addEventListener("keydown", (evt) => {
    if (evt.code !== "Space" || evt.repeat) return;
    if (!state.voiceModeActive || state.echoMode !== "push_to_talk") return;
    const tag = (document.activeElement?.tagName || "").toUpperCase();
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    evt.preventDefault();
    setPttPressed(true);
  });
  window.addEventListener("keyup", (evt) => {
    if (evt.code !== "Space" || !state.voiceModeActive || state.echoMode !== "push_to_talk") return;
    setPttPressed(false);
  });

  document.addEventListener("click", (evt) => {
    if (!evt.target.closest("#plus-popover") && !evt.target.closest("#btn-composer-plus")) {
      $("plus-popover").classList.add("is-hidden");
    }
    if (!evt.target.closest("#voice-settings-popover") && !evt.target.closest("#btn-voice-settings")) {
      $("voice-settings-popover").classList.add("is-hidden");
    }
  });

  // Door 2: Memory Lab
  $("btn-mount-file").addEventListener("click", async () => {
    const file = $("mount-file-select").value;
    const tier = $("mount-tier-select").value || "T1";
    if (!file) return;
    try {
      await api.mountFile(file, tier);
      showToast(`Mounted ${file} (${tier})`);
      await refreshLightState();
      await refreshCoreAndEvents();
    } catch (err) {
      showToast(`Mount failed: ${err.message}`, true);
    }
  });

  $("btn-kv-sync").addEventListener("click", async () => {
    try {
      await api.syncKv();
      showToast("KV bus synced");
      await refreshLightState();
    } catch (err) {
      showToast(`Sync failed: ${err.message}`, true);
    }
  });

  $("slot-brick-list").addEventListener("click", async (evt) => {
    const pinBtn = evt.target.closest("[data-brick-pin]");
    if (pinBtn) {
      try {
        await api.pinBrick(pinBtn.dataset.brickPin, pinBtn.dataset.pinned === "1");
        await refreshLightState();
      } catch (err) {
        showToast(err.message, true);
      }
      return;
    }
    const evBtn = evt.target.closest("[data-brick-evict]");
    if (evBtn) {
      try {
        await api.evictBrick(evBtn.dataset.brickEvict);
        showToast(`Evicted ${evBtn.dataset.brickEvict}`);
        await refreshLightState();
      } catch (err) {
        showToast(err.message, true);
      }
    }
  });

  document.querySelectorAll(".layer-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.activeLayer = btn.dataset.layer;
      document.querySelectorAll(".layer-tab").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-selected", String(active));
      });
      renderCoreInspector();
    });
  });

  $("btn-core-save").addEventListener("click", async () => {
    try {
      const res = await api.saveCoreBundle({ tag: "studio_v2" });
      showToast(`Saved .kvcore/ checkpoint (${shortHash(res.core_sha256)})`);
      await refreshCoreAndEvents();
    } catch (err) {
      showToast(`Save failed: ${err.message}`, true);
    }
  });

  $("btn-core-export").addEventListener("click", () => {
    if (!state.canonicalCore) return;
    downloadJson(`kvcore_${state.canonicalCore.core_id || "canonical"}_v1.json`, {
      schema: "kvdeck.kvcore.4layer.v1",
      exported_at_utc: new Date().toISOString(),
      core_id: state.canonicalCore.core_id,
      soul_id: state.canonicalCore.soul_id,
      core_sha256: state.canonicalCore.core_sha256,
      layer_hashes: state.canonicalCore.layer_hashes,
      canonical_layers: state.canonicalCore.canonical_layers,
    });
    showToast("Exported canonical 4-layer .kvcore/ bundle");
  });

  $("core-layer-panel").addEventListener("submit", async (evt) => {
    evt.preventDefault();
    if (evt.target.id === "form-soul-edit") {
      try {
        await api.editCoreLayer({
          layer: "01_soul",
          data: {
            name: $("edit-soul-name").value,
            description: $("edit-soul-desc").value,
            principles: $("edit-soul-principles").value,
          },
        });
        showToast("Updated 01_soul layer");
        await refreshCoreAndEvents();
      } catch (err) {
        showToast(err.message, true);
      }
    } else if (evt.target.id === "form-fact-upsert") {
      try {
        await api.editCoreLayer({
          layer: "02_episodic",
          action: "upsert_fact",
          data: { key: $("fact-key-input").value, value: $("fact-val-input").value },
        });
        showToast("Upserted active episodic fact");
        await refreshCoreAndEvents();
      } catch (err) {
        showToast(err.message, true);
      }
    } else if (evt.target.id === "form-lex-upsert") {
      try {
        await api.editCoreLayer({
          layer: "03_indexed",
          action: "upsert_term",
          data: { term: $("lex-term-input").value, pronunciation: $("lex-pron-input").value },
        });
        showToast("Added term to 03_indexed lexicon");
        await refreshCoreAndEvents();
      } catch (err) {
        showToast(err.message, true);
      }
    }
  });

  $("core-layer-panel").addEventListener("click", async (evt) => {
    const tbBtn = evt.target.closest("[data-tombstone-key]");
    if (tbBtn) {
      try {
        await api.editCoreLayer({
          layer: "02_episodic",
          action: "tombstone_fact",
          data: { key: tbBtn.dataset.tombstoneKey, reason: "retcon_shear_studio_v2" },
        });
        showToast(`RetconShear (B10) tombstoned '${tbBtn.dataset.tombstoneKey}'`);
        await refreshCoreAndEvents();
      } catch (err) {
        showToast(err.message, true);
      }
      return;
    }
    if (evt.target.id === "btn-save-lessons") {
      try {
        await api.editCoreLayer({
          layer: "02_episodic",
          action: "update_lessons",
          data: { lessons_md: $("edit-lessons-md").value },
        });
        showToast("Saved episodic lessons");
        await refreshCoreAndEvents();
      } catch (err) {
        showToast(err.message, true);
      }
    }
  });

  // Door 3: Live Compare
  $("compare-form").addEventListener("submit", handleRunCompare);
  $("compare-file-chips").addEventListener("change", (evt) => {
    const cb = evt.target.closest("[data-compare-file]");
    if (!cb) return;
    if (cb.checked) state.compareSelectedFiles.add(cb.dataset.compareFile);
    else state.compareSelectedFiles.delete(cb.dataset.compareFile);
  });
  $("btn-compare-export").addEventListener("click", () => {
    if (!state.lastCompareResult) return;
    downloadJson(`kvdeck_compare_${state.lastCompareResult.run_id || "receipt"}.json`, state.lastCompareResult);
    showToast("Exported kvdeck.compare.result.v1 receipt JSON");
  });
}

if (typeof document !== "undefined") {
  wireEvents();
  bootstrap();
}

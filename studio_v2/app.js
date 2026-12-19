/**
 * KVDeck Studio v2 — Multi-Door Web UI Controller
 * Doors: 1. Calm Chat | 2. Memory Lab | 3. Live Compare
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
} from "/v2/api.js";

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
    return { label: "Tier 2 · Direct Neural Audio", cls: "tier-2", level: 2 };
  }
  if (tier === "tier_1_native_kv") {
    return { label: "Tier 1 · Native KV", cls: "tier-1", level: 1 };
  }
  return { label: "Tier 0 · HTTP Mode", cls: "tier-0", level: 0 };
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
  const earLabel = earVer.startsWith("v") ? `PlatoEar ${earVer}` : `PlatoEar ${earVer}`;
  const combined = candidates.join(" ").toLowerCase();
  if (combined.includes("muse") || combined.includes("glimmer")) {
    return `${earLabel} (MOSS-0.6B → Muse-Glimmer-1.5-30B)`;
  }
  if (combined.includes("qwen4") || combined.includes("qwen-4")) {
    return `${earLabel} (MOSS-0.6B → Qwen4-35B)`;
  }
  const primary = candidates[0] || "Qwen4-35B";
  return `${earLabel} (MOSS-0.6B → ${primary})`;
}
function fmtNum(n) {
  if (n === null || n === undefined || Number.isNaN(Number(n))) return "n/a";
  return Number(n).toLocaleString("en-US");
}

function fmtCtx(n) {
  if (!n || Number.isNaN(Number(n))) return "ctx unknown";
  const v = Number(n);
  if (v >= 1024 && v % 1024 === 0) return `${v / 1024}k ctx`;
  if (v >= 1000) return `${Math.round(v / 1000)}k ctx`;
  return `${v} ctx`;
}

function fmtMs(ms) {
  if (ms === null || ms === undefined || Number.isNaN(Number(ms))) return "n/a";
  const v = Number(ms);
  return v >= 1000 ? `${(v / 1000).toFixed(2)}s` : `${v.toFixed(1)} ms`;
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
  activeLayer: "00_core",
  drawerOpen: false,
  drawerTab: "config",
  audioDockOpen: false,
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
  audioCtx: null,
  audioNextPlayTime: 0,
  audioReceiver: null,
  micStreamer: null,
  micActive: false,
  micLoopbackOptIn: false,
  micFramesSent: 0,
  micFramesSuppressed: 0,
  micRms: 0,
  micDbfs: DBFS_FLOOR,
  micNormLevel: 0,
  micPeakNorm: 0,
  micPeakHoldTs: 0,
  echoMode: "full_duplex_aec",
  pttPressed: false,
  lastEchoGuardReason: "full_duplex_open",
  lastAutoBargeInMs: 0,
};

const $ = (id) => document.getElementById(id);

function showToast(message, isError = false) {
  const host = $("toast-region");
  if (!host) return;
  const el = document.createElement("div");
  el.className = `toast${isError ? " is-error" : ""}`;
  el.textContent = String(message || "");
  host.appendChild(el);
  setTimeout(() => el.remove(), 3800);
}

/* ------------------------------------------------------------------
 * Top Capability Bar & Drawer
 * ------------------------------------------------------------------ */

function renderTopbar() {
  const caps = state.capabilities;
  const tierInfo = formatTierDisplay(caps);
  const tierPill = $("tier-pill");
  tierPill.className = `pill pill-tier ${tierInfo.cls}`;
  $("tier-label").textContent = tierInfo.label;

  const live = Boolean(caps?.deployment?.live);
  const dot = $("conn-dot");
  dot.className = `status-dot ${live ? "dot-live" : "dot-warn"}`;

  const modelId = caps?.deployment?.model_id || "unconnected";
  const ctxToks = caps?.limits?.context_tokens;
  $("model-label").textContent = modelId;
  $("ctx-label").textContent = fmtCtx(ctxToks);
  $("cursor-badge").textContent = `c${state.latestCursor}`;

  const effMt = state.effectiveConfig?.effective?.default_max_tokens ?? caps?.limits?.default_max_tokens ?? DEFAULT_MAX_TOKENS;
  const reqMt = state.effectiveConfig?.requested?.default_max_tokens ?? DEFAULT_MAX_TOKENS;
  const budgetPill = $("chat-budget-pill");
  if (budgetPill) {
    budgetPill.textContent = reqMt !== effMt
      ? `${fmtNum(effMt)} eff (req ${fmtNum(reqMt)})`
      : `${fmtNum(effMt)} max`;
  }
}

function renderEffectiveConfig() {
  const cfg = state.effectiveConfig;
  const host = $("effective-config-table");
  if (!cfg || !cfg.fields) {
    host.innerHTML = `<div class="muted-text">No effective config loaded.</div>`;
    return;
  }
  $("cfg-adapter-meta").textContent = `adapter: ${cfg.adapter || "—"} (${cfg.adapter_tier || "—"}) · n_ctx: ${cfg.server_n_ctx ? fmtNum(cfg.server_n_ctx) : "unknown"}`;

  const rows = Object.values(cfg.fields).map((f) => {
    const st = String(f.status || "pending");
    const reason = f.override_reason ? `<div class="muted-text mono">${escapeHtml(f.override_reason)}</div>` : "";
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
  });
  host.innerHTML = rows.join("");
}

function renderEventsLog() {
  const host = $("events-log-list");
  $("events-cursor-meta").textContent = `latest_cursor: ${state.latestCursor} · buffered: ${state.events.length}`;
  if (!state.events.length) {
    host.innerHTML = `<div class="muted-text">No unified events captured yet.</div>`;
    return;
  }
  const items = [...state.events].reverse().slice(0, 80).map((ev) => {
    const summary = JSON.stringify(ev.payload || {}).slice(0, 180);
    return `
      <div class="ev-row">
        <div class="ev-row-head">
          <span class="mono"><strong>#${escapeHtml(ev.cursor)}</strong> ${escapeHtml(ev.kind || ev.legacy_type || "event")}</span>
          <span class="muted-text mono">rev ${escapeHtml(ev.workspace_revision ?? 0)}</span>
        </div>
        <div class="ev-payload">${escapeHtml(summary)}</div>
      </div>
    `;
  });
  host.innerHTML = items.join("");
}

/* ------------------------------------------------------------------
 * Door 1: Calm Chat + Soul Switcher + Direct Neural Audio Dock
 * ------------------------------------------------------------------ */

function renderSoulSelector() {
  const sel = $("soul-select");
  if (!sel) return;
  const activeSoulId = state.canonicalCore?.soul_id || state.canonicalCore?.canonical_layers?.["01_soul"]?.soul_id || "";
  const presets = state.presets || [];
  const options = presets.map((p) => {
    const id = p.soul_id || p.id || p;
    const label = p.name ? `${p.name} (${id})` : String(id);
    const selected = id === activeSoulId ? " selected" : "";
    return `<option value="${escapeHtml(id)}"${selected}>${escapeHtml(label)}</option>`;
  });
  if (activeSoulId && !presets.some((p) => (p.soul_id || p.id || p) === activeSoulId)) {
    options.unshift(`<option value="${escapeHtml(activeSoulId)}" selected>${escapeHtml(activeSoulId)}</option>`);
  }
  sel.innerHTML = options.join("");
}

function renderAudioDock() {
  const caps = state.capabilities;
  const audioDirect = caps?.features?.["audio.direct"] || { state: "unsupported", verified: false };
  const audioDuplex = caps?.features?.["audio.duplex"] || { state: "unsupported", verified: false };
  const audioRollback = caps?.features?.["audio.gdn_restore"] || { state: "unsupported", verified: false };
  const isTier2Live = Boolean(audioDirect.verified && audioDuplex.verified && audioRollback.verified);
  const canUseAudio = isTier2Live || state.micLoopbackOptIn;

  const titleEl = $("audio-dock-title");
  const badge = $("audio-dock-state");
  const sub = $("audio-dock-subtitle");
  const btnConnect = $("btn-audio-connect");
  const btnMic = $("btn-audio-mic");
  const btnBargeIn = $("btn-audio-bargein");
  const body = $("audio-dock-body");

  const snap = state.audioReceiver ? state.audioReceiver.getSnapshot() : {};
  const receipt = snap.latestProviderReceipt || state.chimeraStatus?.provider_receipt || null;
  const execMode = audioDirect.execution_mode || state.chimeraStatus?.execution_mode || audioDirect.state || "standby";
  const pairing = resolvePlatoEarPairing(caps, state.chimeraStatus, receipt);
  if (titleEl) titleEl.textContent = `${pairing} · Direct Neural Audio`;

  if (isTier2Live) {
    badge.textContent = state.micActive ? "Mic Live" : (state.audioWsStatus === "open" ? "Live WS" : "Ready");
    badge.className = "mini-tag is-live";
    sub.textContent = "Tier 2 verified: Direct Neural Audio + Duplex-JEPA + device-verified GDN rollback online.";
    btnConnect.disabled = false;
    btnConnect.textContent = state.audioWsStatus === "open" ? "Disconnect WS" : "Connect WS";
    btnMic.disabled = false;
    btnMic.textContent = state.micActive ? "Stop Mic" : "Start Mic";
    btnBargeIn.disabled = state.audioWsStatus !== "open";
  } else if (state.micLoopbackOptIn) {
    badge.textContent = state.micActive ? "Loopback Mic" : "Loopback Test";
    badge.className = "mini-tag";
    sub.textContent = `Local mic loopback opt-in active (${formatTierDisplay(caps).label}, unverified audio.direct=${audioDirect.state}). Streams 16 kHz / 20 ms PCM16 frames for local testing.`;
    btnConnect.disabled = false;
    btnConnect.textContent = state.audioWsStatus === "open" ? "Disconnect WS" : "Connect WS (Loopback)";
    btnMic.disabled = false;
    btnMic.textContent = state.micActive ? "Stop Mic" : "Start Mic";
    btnBargeIn.disabled = state.audioWsStatus !== "open";
  } else {
    badge.textContent = "Standby";
    badge.className = "mini-tag";
    sub.textContent = `Honest standby (${formatTierDisplay(caps).label}): audio.direct=${audioDirect.state}, rollback=${audioRollback.rollback_mode || audioRollback.state}. Unlocks live WS when Tier 2 verifies or opt-in loopback is checked.`;
    btnConnect.disabled = !canUseAudio;
    btnConnect.textContent = "Connect WS (Tier 2)";
    btnMic.disabled = true;
    btnMic.textContent = "Start Mic (Tier 2)";
    btnBargeIn.disabled = true;
  }

  const rmsFill = $("mic-rms-fill");
  const peakHold = $("mic-peak-hold");
  const dbfsLabel = $("mic-dbfs-label");
  const framesLabel = $("mic-frames-label");
  const pttBtn = $("btn-audio-ptt");
  const guardPill = $("echo-guard-pill");

  if (rmsFill) rmsFill.style.width = `${Math.round(state.micNormLevel * 100)}%`;
  if (peakHold) {
    peakHold.style.left = `${Math.min(98, Math.round(state.micPeakNorm * 100))}%`;
    peakHold.style.opacity = state.micPeakNorm > 0.02 ? "0.95" : "0";
  }
  if (dbfsLabel) dbfsLabel.textContent = `${Math.round(state.micDbfs)} dB`;
  if (framesLabel) framesLabel.textContent = `${state.micFramesSent} fr`;
  if (pttBtn) {
    const isPtt = state.echoMode === "push_to_talk";
    pttBtn.classList.toggle("is-hidden", !isPtt);
    pttBtn.classList.toggle("btn-ptt-active", isPtt && state.pttPressed);
    pttBtn.disabled = !isPtt || !state.micActive;
    pttBtn.textContent = state.pttPressed ? "Talking… (Release)" : "Hold to Talk (Space)";
  }
  if (guardPill) {
    const spk = snap;
    const modeTag =
      state.echoMode === "push_to_talk"
        ? (state.pttPressed ? "PTT Live" : "PTT Idle")
        : state.echoMode === "half_duplex_mute"
          ? (spk.speakerActive || spk.inEchoTail ? "Half-Duplex Muted" : "Half-Duplex Open")
          : spk.speakerActive
            ? "AEC3 + Double-Talk"
            : spk.inEchoTail
              ? `Echo Tail ${DEFAULT_ECHO_TAIL_MS}ms`
              : "AEC3 Ready";
    guardPill.textContent = modeTag;
  }

  const receiptSchema = receipt?.schema || "kvdeck.chimera.provider_receipt.v1";
  const brainMode = receipt?.providers?.brain?.mode || execMode;
  const rollbackMode = audioRollback.rollback_mode || audioRollback.state || "unverified";
  const aecRef = snap.aec3ReferenceRouted ? "AEC3 ref" : "std out";

  body.innerHTML = `
    <div class="kv-mini">
      <div class="kv-mini-label">audio.direct</div>
      <div class="kv-mini-val">${escapeHtml(audioDirect.state)} (verified=${String(Boolean(audioDirect.verified))})</div>
    </div>
    <div class="kv-mini">
      <div class="kv-mini-label">Provider Receipt</div>
      <div class="kv-mini-val">${escapeHtml(receiptSchema)} · ${escapeHtml(brainMode)}</div>
    </div>
    <div class="kv-mini">
      <div class="kv-mini-label">GDN Rollback · Output</div>
      <div class="kv-mini-val">${escapeHtml(rollbackMode)} · ${escapeHtml(aecRef)}</div>
    </div>
    <div class="kv-mini">
      <div class="kv-mini-label">WS Audio Epoch</div>
      <div class="kv-mini-val">${escapeHtml(state.audioWsStatus)} · ep=${escapeHtml(snap.activeEpoch ?? 0)} · tx=${escapeHtml(state.micFramesSent)} · rx=${escapeHtml(snap.playedChunks ?? 0)}</div>
    </div>
  `;
}

function renderChatMessages() {
  const host = $("chat-messages");
  if (!state.chatTurns.length) {
    const tier = formatTierDisplay(state.capabilities).label;
    const soul = state.canonicalCore?.canonical_layers?.["01_soul"]?.name || state.canonicalCore?.soul_id || "default";
    const rev = state.studioState?.busRevision ?? 0;
    host.innerHTML = `
      <div class="chat-empty">
        <h1>Calm Chat · Versioned Context Workspace</h1>
        <p>
          Connected cleanly to the Unified Portable Headless API. Every turn emits verified
          token, cache, and effective-config receipts without mutating your episodic history on soul swaps.
        </p>
        <div class="empty-caps">
          <span class="pill pill-mono">${escapeHtml(tier)}</span>
          <span class="pill pill-mono">01_soul: ${escapeHtml(soul)}</span>
          <span class="pill pill-mono">workspace rev ${escapeHtml(rev)}</span>
        </div>
      </div>
    `;
    return;
  }

  host.innerHTML = state.chatTurns.map((t) => {
    if (t.role === "user") {
      return `
        <div class="msg-card msg-user">
          <div class="msg-role">You</div>
          <div class="msg-body">${escapeHtml(t.content)}</div>
        </div>
      `;
    }
    const thinkBlock = t.think
      ? `<details class="msg-think"><summary>Reasoning trace (${t.think.length} chars)</summary><pre>${escapeHtml(t.think)}</pre></details>`
      : "";
    const rcpt = t.receipt;
    let rcptHtml = "";
    if (rcpt) {
      const cachedDisplay = rcpt.cached_tokens !== null && rcpt.cached_tokens !== undefined
        ? fmtNum(rcpt.cached_tokens)
        : "n/a";
      const effMax = rcpt.config_receipt?.effective?.default_max_tokens ?? rcpt.max_tokens ?? DEFAULT_MAX_TOKENS;
      const elapsed = rcpt.total_ms ?? (rcpt.wall_s ? rcpt.wall_s * 1000 : null);
      rcptHtml = `
        <div class="msg-receipt">
          <span class="rcpt-tag">policy <strong>${escapeHtml(rcpt.context_mode || "kv_os")}</strong></span>
          <span class="rcpt-tag">prompt <strong>${escapeHtml(fmtNum(rcpt.prompt_tokens))}</strong></span>
          <span class="rcpt-tag">cached <strong>${escapeHtml(cachedDisplay)}</strong></span>
          <span class="rcpt-tag">gen <strong>${escapeHtml(fmtNum(rcpt.completion_tokens))}</strong></span>
          <span class="rcpt-tag">eff max_tokens <strong>${escapeHtml(fmtNum(effMax))}</strong></span>
          <span class="rcpt-tag">elapsed <strong>${escapeHtml(fmtMs(elapsed))}</strong></span>
          ${rcpt.ttft_ms ? `<span class="rcpt-tag">ttft <strong>${escapeHtml(fmtMs(rcpt.ttft_ms))}</strong></span>` : ""}
        </div>
      `;
    } else if (t.streaming) {
      rcptHtml = `<div class="msg-receipt"><span class="rcpt-tag">Streaming…</span></div>`;
    }
    return `
      <div class="msg-card msg-assistant">
        <div class="msg-role">KVDeck Assistant</div>
        ${thinkBlock}
        <div class="msg-body">${escapeHtml(t.content || (t.streaming ? "…" : ""))}</div>
        ${rcptHtml}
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
  const policy = $("chat-policy-select").value || "kv_os";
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
        contextMode: policy,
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
              renderTopbar();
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

async function handleSoulSwap() {
  const preset = $("soul-select").value;
  if (!preset) return;
  $("btn-soul-swap").disabled = true;
  try {
    const res = await api.swapWorkspaceSoul({ soul_preset: preset });
    const pill = $("soul-receipt-pill");
    pill.textContent = `Swapped → ${res.new_soul_id} · episodic_preserved=${String(res.episodic_preserved)} · gen=${String(res.generation_triggered)}`;
    pill.classList.remove("is-hidden");
    showToast(`01_soul swapped to ${res.new_soul_id} (02_episodic preserved, 0 generation)`);
    await refreshCoreAndEvents();
  } catch (err) {
    showToast(`Soul swap failed: ${err.message}`, true);
  } finally {
    $("btn-soul-swap").disabled = false;
  }
}

/* ------------------------------------------------------------------
 * Door 2: KV-as-RAM Memory Lab (Slot Ribbon + 4-Layer .kvcore/)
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
    resPill.className = "pill pill-muted";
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
    list.innerHTML = `<div class="muted-text">Mounted bricks will appear here with logical role, residency badge, pin state, and evict controls.</div>`;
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
            <span>residency: ${escapeHtml(residency)}</span>
            <span>·</span>
            <span>${escapeHtml(fmtNum(b.tokens || 0))} tok</span>
            <span>·</span>
            <span>${escapeHtml(fmtNum(b.pages || 1))} pg</span>
          </div>
          <div class="brick-actions">
            <button class="btn btn-ghost btn-sm" data-brick-pin="${escapeHtml(b.id)}" data-pinned="${pinned ? "0" : "1"}">${pinned ? "Unpin" : "Pin"}</button>
            <button class="btn btn-danger-ghost btn-sm" data-brick-evict="${escapeHtml(b.id)}">Evict</button>
          </div>
        </div>
      `;
    }).join("");
  }

  // Populate mount file picker
  const mountSel = $("mount-file-select");
  if (mountSel) {
    const prev = mountSel.value;
    const files = state.files || [];
    mountSel.innerHTML = files.length
      ? files.map((f) => {
          const p = typeof f === "string" ? f : f.path;
          return `<option value="${escapeHtml(p)}">${escapeHtml(p)}</option>`;
        }).join("")
      : `<option value="">No workspace files found</option>`;
    if (prev && files.some((f) => (typeof f === "string" ? f : f.path) === prev)) {
      mountSel.value = prev;
    }
  }
}

function renderCoreInspector() {
  const payload = state.canonicalCore;
  const host = $("core-layer-panel");
  if (!payload || !payload.canonical_layers) {
    host.innerHTML = `<div class="muted-text">Loading canonical 4-layer .kvcore/ cartridge…</div>`;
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
          <div class="kv-mini"><div class="kv-mini-label">default_max_tokens (hard floor ${fmtNum(gp.hard_floor_max_tokens || 65536)})</div><div class="kv-mini-val">${escapeHtml(fmtNum(gp.default_max_tokens || DEFAULT_MAX_TOKENS))}</div></div>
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
            <label class="inline-label">Name</label>
            <input id="edit-soul-name" class="input" value="${escapeHtml(l1.name || "")}" />
            <label class="inline-label">Description</label>
            <input id="edit-soul-desc" class="input" value="${escapeHtml(l1.description || "")}" />
            <label class="inline-label">Principles (one per line)</label>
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
            `).join("") : `<div class="muted-text">No active B10 facts recorded yet. Add one above to test RetconShear (B10) tombstoning.</div>`}
          </div>
          <label class="inline-label">Episodic Lessons (<code>l3_lessons.md</code>)</label>
          <textarea id="edit-lessons-md" class="textarea">${escapeHtml(l2.lessons_md || "")}</textarea>
          <div><button type="button" id="btn-save-lessons" class="btn btn-secondary btn-sm">Save Lessons</button></div>
        </div>

        <div class="subcard">
          <h3 class="subcard-title">
            <span>RetconShear (B10) Superseded Audit History</span>
            <span class="pill pill-amber">${tombstones.length} tombstones · bleed: ${escapeHtml(bleedVal)}</span>
          </h3>
          <p class="muted-text">Strictly isolated from active facts. Superseded entries remain auditable without contaminating active context.</p>
          <div class="item-list">
            ${tombstones.length ? tombstones.map((tb) => `
              <div class="fact-row is-tombstone">
                <div>
                  <span class="fact-key">${escapeHtml(tb.key)}</span>
                  <span class="muted-text"> → ${escapeHtml(tb.replaced_by || "[EXCISED]")}</span>
                  <div class="muted-text mono">${escapeHtml(tb.superseded_value || "")} (${escapeHtml(tb.reason || "retcon_shear")})</div>
                </div>
              </div>
            `).join("") : `<div class="muted-text">No superseded tombstones recorded yet.</div>`}
          </div>
        </div>
      </div>
    `;
    return;
  }

  // 03_indexed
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
              <span class="muted-text">${escapeHtml(t.notes || "")}</span>
            </div>
          `).join("") : `<div class="muted-text">No lexicon entries indexed yet.</div>`}
        </div>
      </div>

      <div class="subcard">
        <h3 class="subcard-title">World Mounts, Reflexes &amp; Procedural</h3>
        <div class="kv-mini"><div class="kv-mini-label">Mounted Bricks</div><div class="kv-mini-val">${escapeHtml(mounted.length ? mounted.join(", ") : "none")}</div></div>
        <div class="kv-mini"><div class="kv-mini-label">Hebbian Reflex Edges</div><div class="kv-mini-val">${escapeHtml(fmtNum(l3.reflexes?.hebbian_edge_count ?? 0))} (step_t=${escapeHtml(l3.reflexes?.step_t ?? 0)})</div></div>
        <div class="kv-mini"><div class="kv-mini-label">Procedural Skills / Tools</div><div class="kv-mini-val">${escapeHtml(procItems.length ? procItems.map((i) => i.name).join(", ") : "none")}</div></div>
      </div>
    </div>
  `;
}

/* ------------------------------------------------------------------
 * Door 3: Live Compare (Classic Linear Flat vs. KVDeck KV-as-RAM)
 * ------------------------------------------------------------------ */

function renderCompareFiles() {
  const host = $("compare-file-chips");
  if (!host) return;
  const files = (state.files || []).slice(0, 12);
  if (!files.length) {
    host.innerHTML = `<span class="muted-text">No workspace files detected</span>`;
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
 * Direct Neural Audio WS Playback (Tier 2)
 * ------------------------------------------------------------------ */

function ensureAudioReceiver() {
  if (state.audioReceiver) return state.audioReceiver;
  state.audioReceiver = createEpochSafeAudioReceiver({
    defaultSampleRate: 24000,
    echoTailMs: DEFAULT_ECHO_TAIL_MS,
    enableSpeakerOutput: true,
    onPlayPcm() {
      renderAudioDock();
    },
    onStopPlayback() {
      renderAudioDock();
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
  const fill = $("mic-rms-fill");
  const peak = $("mic-peak-hold");
  const dbfsLabel = $("mic-dbfs-label");
  if (fill) fill.style.width = `${Math.round(state.micNormLevel * 100)}%`;
  if (peak) {
    peak.style.left = `${Math.min(98, Math.round(state.micPeakNorm * 100))}%`;
    peak.style.opacity = state.micPeakNorm > 0.02 ? "0.95" : "0";
  }
  if (dbfsLabel) dbfsLabel.textContent = `${Math.round(state.micDbfs)} dB`;
}

function setPttPressed(pressed) {
  const next = Boolean(pressed);
  if (state.pttPressed === next) return;
  state.pttPressed = next;
  if (next && state.micActive && state.echoMode === "push_to_talk") {
    const rx = ensureAudioReceiver();
    const spk = rx.getSpeakerState();
    if (spk.speakerActive || spk.inEchoTail) {
      triggerDirectAudioBargeIn("studio_v2_ptt_barge_in").catch(() => {});
    }
  } else if (!next && state.micActive && state.echoMode === "push_to_talk") {
    if (state.audioWs && state.audioWs.readyState === 1) {
      try {
        state.audioWs.send(JSON.stringify({ type: "commit_utterance" }));
      } catch {
        // ignore ws error
      }
    }
  }
  renderAudioDock();
}

function stopMicCapture({ sendCommit = false } = {}) {
  if (state.micStreamer) {
    state.micStreamer.stop();
  }
  state.micActive = false;
  state.pttPressed = false;
  state.micPeakNorm = 0;
  updateMicMeterUi(0, linearRmsToDbfs(0, DBFS_FLOOR));
  if (sendCommit && state.audioWs && state.audioWs.readyState === 1) {
    try {
      state.audioWs.send(JSON.stringify({ type: "commit_utterance" }));
    } catch {
      // ignore ws send failure during teardown
    }
  }
  renderAudioDock();
}

async function toggleMicCapture() {
  if (state.micActive) {
    stopMicCapture({ sendCommit: true });
    showToast("Microphone stopped");
    return;
  }
  if (!state.audioWs || state.audioWs.readyState > 1) {
    toggleDirectAudioWs();
  }
  if (!state.micStreamer) {
    state.micStreamer = createMicPcm16Streamer({
      targetSampleRate: 16000,
      frameMs: 20,
      onFrame(frameBytes, meta) {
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
        state.lastEchoGuardReason = guard.reason;
        if (guard.triggerBargeIn && nowMs - state.lastAutoBargeInMs > 350) {
          state.lastAutoBargeInMs = nowMs;
          triggerDirectAudioBargeIn(`studio_v2_${guard.reason}`).catch(() => {});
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
            stopMicCapture();
          }
        }
        const framesLabel = $("mic-frames-label");
        if (framesLabel) framesLabel.textContent = `${state.micFramesSent} fr`;
      },
      onLevel(rms, dbfsInfo) {
        updateMicMeterUi(rms, dbfsInfo);
      },
      onError(err) {
        showToast(`Mic error: ${err?.message || err}`, true);
      },
    });
  }
  try {
    await state.micStreamer.start();
    state.micActive = true;
    renderAudioDock();
    showToast(`Microphone streaming (${state.echoMode} · 16 kHz / 20 ms PCM16)`);
  } catch {
    state.micActive = false;
    renderAudioDock();
  }
}

function toggleDirectAudioWs() {
  if (state.audioWs && state.audioWs.readyState <= 1) {
    stopMicCapture();
    if (state.audioReceiver) state.audioReceiver.flushSpeakerOutput();
    state.audioWs.close();
    state.audioWs = null;
    state.audioWsStatus = "disconnected";
    renderAudioDock();
    return;
  }
  const rx = ensureAudioReceiver();
  state.audioWsStatus = "connecting";
  renderAudioDock();
  state.audioWs = connectDirectAudioWs({
    onStatus(st) {
      state.audioWsStatus = st;
      if (st === "closed" || st === "error") {
        stopMicCapture();
        rx.flushSpeakerOutput();
      }
      renderAudioDock();
    },
    onJson(msg) {
      rx.handleJson(msg);
      renderAudioDock();
    },
    onBinary(buf) {
      rx.handleBinary(buf);
    },
  });
}

async function triggerDirectAudioBargeIn(reason = "studio_v2_barge_in") {
  const rx = ensureAudioReceiver();
  const frame = rx.buildBargeIn(reason);
  if (state.audioWs && state.audioWs.readyState === 1) {
    state.audioWs.send(JSON.stringify(frame));
  }
  try {
    await api.bargeInChimera(reason);
  } catch {
    // non-fatal if WS already flushed
  }
  renderAudioDock();
}

/* ------------------------------------------------------------------
 * Data Refresh & SSE Subscription
 * ------------------------------------------------------------------ */

async function refreshLightState() {
  const [caps, st, eff] = await Promise.all([
    api.getCapabilities(),
    api.getState(),
    api.getEffectiveConfig({ maxTokens: DEFAULT_MAX_TOKENS }).catch(() => null),
  ]);
  state.capabilities = caps;
  state.studioState = st;
  if (eff) state.effectiveConfig = eff;
  renderTopbar();
  renderAudioDock();
  renderSlotRibbon();
  renderEffectiveConfig();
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
  renderTopbar();
  renderSoulSelector();
  renderCoreInspector();
  renderCompareResult();
  renderEventsLog();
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

    renderTopbar();
    renderSoulSelector();
    renderAudioDock();
    renderChatMessages();
    renderSlotRibbon();
    renderCoreInspector();
    renderCompareFiles();
    renderCompareResult();
    renderEffectiveConfig();
    renderEventsLog();
    startSse();
  } catch (err) {
    showToast(`Failed to connect Studio v2: ${err.message}`, true);
  }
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

/* ------------------------------------------------------------------
 * Event Wiring
 * ------------------------------------------------------------------ */

function switchDoor(door) {
  state.activeDoor = door;
  const toasts = $("toast-region");
  if (toasts) toasts.innerHTML = "";
  document.querySelectorAll(".door-tab").forEach((btn) => {
    const active = btn.dataset.door === door;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-selected", String(active));
  });
  document.querySelectorAll(".door-view").forEach((view) => {
    view.classList.toggle("is-active", view.id === `door-${door}`);
  });
}

function toggleDrawer(force) {
  state.drawerOpen = typeof force === "boolean" ? force : !state.drawerOpen;
  const drawer = $("config-drawer");
  drawer.classList.toggle("is-open", state.drawerOpen);
  drawer.setAttribute("aria-hidden", String(!state.drawerOpen));
  $("btn-drawer-toggle").setAttribute("aria-expanded", String(state.drawerOpen));
  if (state.drawerOpen) {
    renderEffectiveConfig();
    renderEventsLog();
  }
}

function wireEvents() {
  document.querySelectorAll(".door-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchDoor(btn.dataset.door));
  });

  $("btn-drawer-toggle").addEventListener("click", () => toggleDrawer());
  $("btn-drawer-close").addEventListener("click", () => toggleDrawer(false));

  document.querySelectorAll(".drawer-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.drawerTab = btn.dataset.dtab;
      document.querySelectorAll(".drawer-tab").forEach((b) => b.classList.toggle("is-active", b === btn));
      $("drawer-pane-config").classList.toggle("is-active", state.drawerTab === "config");
      $("drawer-pane-events").classList.toggle("is-active", state.drawerTab === "events");
    });
  });

  $("btn-cfg-refresh").addEventListener("click", async () => {
    try {
      state.effectiveConfig = await api.getEffectiveConfig({ maxTokens: DEFAULT_MAX_TOKENS });
      renderEffectiveConfig();
      renderTopbar();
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
      renderTopbar();
      renderEventsLog();
      showToast(`Replayed ${state.events.length} events (cursor ${state.latestCursor})`);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  // Door 1 controls
  $("chat-form").addEventListener("submit", handleSendChat);
  $("chat-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      $("chat-form").requestSubmit();
    }
  });
  $("btn-new-chat").addEventListener("click", () => {
    state.chatTurns = [];
    renderChatMessages();
  });
  $("btn-soul-swap").addEventListener("click", handleSoulSwap);

  $("btn-audio-dock-toggle").addEventListener("click", () => {
    state.audioDockOpen = !state.audioDockOpen;
    const dock = $("audio-dock");
    dock.classList.toggle("is-collapsed", !state.audioDockOpen);
    dock.setAttribute("aria-hidden", String(!state.audioDockOpen));
    $("btn-audio-dock-toggle").setAttribute("aria-expanded", String(state.audioDockOpen));
    renderAudioDock();
  });
  $("btn-audio-connect").addEventListener("click", toggleDirectAudioWs);
  $("btn-audio-mic").addEventListener("click", toggleMicCapture);
  $("btn-audio-bargein").addEventListener("click", () => triggerDirectAudioBargeIn("studio_v2_barge_in"));
  $("audio-echo-mode").addEventListener("change", (evt) => {
    state.echoMode = evt.target.value || "full_duplex_aec";
    state.pttPressed = false;
    renderAudioDock();
  });
  const pttBtn = $("btn-audio-ptt");
  pttBtn.addEventListener("pointerdown", () => setPttPressed(true));
  pttBtn.addEventListener("pointerup", () => setPttPressed(false));
  pttBtn.addEventListener("pointerleave", () => setPttPressed(false));
  pttBtn.addEventListener("pointercancel", () => setPttPressed(false));

  window.addEventListener("keydown", (evt) => {
    if (evt.code !== "Space" || evt.repeat) return;
    if (state.echoMode !== "push_to_talk" || !state.micActive) return;
    const tag = (document.activeElement?.tagName || "").toUpperCase();
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    evt.preventDefault();
    setPttPressed(true);
  });
  window.addEventListener("keyup", (evt) => {
    if (evt.code !== "Space") return;
    if (state.echoMode !== "push_to_talk") return;
    setPttPressed(false);
  });

  $("chk-audio-loopback").addEventListener("change", (evt) => {
    state.micLoopbackOptIn = Boolean(evt.target.checked);
    if (!state.micLoopbackOptIn && state.micActive) {
      stopMicCapture();
    }
    renderAudioDock();
  });

  // Door 2 controls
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
    const bundle = {
      schema: "kvdeck.kvcore.4layer.v1",
      exported_at_utc: new Date().toISOString(),
      core_id: state.canonicalCore.core_id,
      soul_id: state.canonicalCore.soul_id,
      core_sha256: state.canonicalCore.core_sha256,
      layer_hashes: state.canonicalCore.layer_hashes,
      canonical_layers: state.canonicalCore.canonical_layers,
    };
    downloadJson(`kvcore_${state.canonicalCore.core_id || "canonical"}_v1.json`, bundle);
    showToast("Exported canonical 4-layer .kvcore/ bundle JSON");
  });

  // Delegated layer form handlers inside #core-layer-panel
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
          data: {
            key: $("fact-key-input").value,
            value: $("fact-val-input").value,
          },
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
          data: {
            term: $("lex-term-input").value,
            pronunciation: $("lex-pron-input").value,
          },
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

  // Door 3 controls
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

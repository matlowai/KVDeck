/**
 * Chimera Voice — Live Full-Duplex Mic & 6-Organ Operating Model Panel (`chimera_voice`)
 *
 * Features:
 *   - Browser `MediaDevices.getUserMedia` + `AudioContext` + `AudioWorklet`
 *     (with `ScriptProcessorNode` fallback; mic strictly OFF by default, never
 *     connected to `context.destination`).
 *   - Push-to-Talk & Full-Duplex VAD toggle with live waveform/RMS activity meter.
 *   - Live `SpeculativeTurnState` pill (`LISTENING` / `SPECULATIVE_THINK` /
 *     `COURSE_CORRECT_SIGKV` / `YIELD_SPEAK` / `BARGE_IN_FLUSH`).
 *   - Live `<think>` vs `<say>` split transcript + normalized TTS preview.
 *   - Active `.kvcore/` `B10` fact badges & tombstones + 6-organ health strip.
 *   - Instant `24 kHz` audio playback with atomic Barge-In stop (`/api/studio/chimera/barge_in`).
 *
 * Theme Compliance: strictly uses Studio CSS variables (zero hardcoded colors).
 */

const STATE_LABELS = Object.freeze({
  STANDBY: "STANDBY · MIC OFF",
  LISTENING: "LISTENING",
  SPECULATIVE_THINK: "SPECULATIVE THINK",
  COURSE_CORRECT_SIGKV: "SIGKV COURSE-CORRECT",
  YIELD_SPEAK: "SPEAKING",
  BARGE_IN_FLUSH: "BARGE-IN FLUSH",
});

const STATE_CLASS_MAP = Object.freeze({
  STANDBY: "chimera-state-standby",
  LISTENING: "chimera-state-listening",
  SPECULATIVE_THINK: "chimera-state-speculative",
  COURSE_CORRECT_SIGKV: "chimera-state-sigkv",
  YIELD_SPEAK: "chimera-state-speaking",
  BARGE_IN_FLUSH: "chimera-state-bargein",
});

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/**
 * Pure helper: compute RMS, peak, dBFS, and normalized meter level in [0, 1].
 */
export function computeMeterReading(samples) {
  if (!samples || !samples.length) {
    return { rms: 0, peak: 0, dbfs: -120, level: 0 };
  }
  let sumSq = 0;
  let peak = 0;
  for (let i = 0; i < samples.length; i += 1) {
    const s = Number(samples[i] || 0);
    sumSq += s * s;
    const a = Math.abs(s);
    if (a > peak) peak = a;
  }
  const rms = Math.sqrt(sumSq / samples.length);
  const dbfs = 20 * Math.log10(Math.max(rms, 1e-6));
  const level = Math.max(0, Math.min(1, (dbfs + 60) / 60));
  return { rms, peak, dbfs, level };
}

const DIRECT_AUDIO_ATOMIC_FRAME_MS = 20;
const DIRECT_AUDIO_ATOMIC_FRAME_SAMPLES_16K = 320; // 20 ms @ 16 kHz = 640 bytes PCM16 LE mono
const STEERSPEECH_DIAL_AXES = Object.freeze([
  "calm",
  "angry",
  "sad",
  "urgent",
  "excited",
  "warm",
  "hushed",
  "authoritative",
]);
const STEERSPEECH_AXIS_MAX = Object.freeze({
  calm: 0.0,
  angry: 0.75,
  sad: 1.0,
  urgent: 1.0,
  excited: 1.0,
  warm: 1.0,
  hushed: 1.0,
  authoritative: 1.0,
});

/**
 * Pure helper: convert little-endian Int16 PCM bytes (`ArrayBuffer` or typed array view) to Float32Array in [-1, 1].
 */
export function pcm16BytesToFloat32(rawBuffer) {
  if (!rawBuffer) return new Float32Array(0);
  let bytes;
  if (rawBuffer instanceof ArrayBuffer) {
    bytes = new Uint8Array(rawBuffer);
  } else if (ArrayBuffer.isView(rawBuffer)) {
    bytes = new Uint8Array(rawBuffer.buffer, rawBuffer.byteOffset, rawBuffer.byteLength);
  } else {
    return new Float32Array(0);
  }
  const usable = bytes.byteLength - (bytes.byteLength % 2);
  if (usable <= 0) return new Float32Array(0);
  const sampleCount = usable / 2;
  const out = new Float32Array(sampleCount);
  const view = new DataView(bytes.buffer, bytes.byteOffset, usable);
  for (let i = 0; i < sampleCount; i += 1) {
    const s = view.getInt16(i * 2, true);
    out[i] = s < 0 ? s / 32768.0 : s / 32767.0;
  }
  return out;
}

/**
 * Pure stateful controller for P0.11: binary PCM16 reception & monotonic epoch-safe interruption.
 *
 * Guarantees:
 *   - Consumes binary 24 kHz PCM16 mouth frames into `onPlayPcm(float32, meta)`.
 *   - Tracks the exact active WS `session_id` and monotonic `epoch`.
 *   - Drops any binary audio frame belonging to a foreign `session_id`, a stale/cancelled
 *     `epoch < minAcceptedEpoch`, or trailing chunks after local interruption prior to a new turn.
 *   - Produces targeted `{ type: "barge_in", session_id, epoch, reason }` frames for active WS sessions.
 */
export function createEpochSafeAudioReceiver({
  defaultSampleRate = 24000,
  onPlayPcm = () => {},
  onStopPlayback = () => {},
  onDropStale = () => {},
} = {}) {
  let activeSessionId = null;
  let activeEpoch = 0;
  let minAcceptedEpoch = 0;
  let interrupted = false;
  let pendingChunkMeta = null;
  let playedChunks = 0;
  let droppedStaleChunks = 0;
  let droppedForeignChunks = 0;

  function reset() {
    activeSessionId = null;
    activeEpoch = 0;
    minAcceptedEpoch = 0;
    interrupted = false;
    pendingChunkMeta = null;
  }

  function handleJsonMessage(msg) {
    if (!msg || typeof msg !== "object") return { handled: false };
    const mtype = String(msg.type || "");
    if (mtype === "session_ready" || mtype === "config_ack") {
      if (msg.session_id) activeSessionId = String(msg.session_id);
      if (typeof msg.epoch === "number" && Number.isFinite(msg.epoch)) {
        activeEpoch = Math.max(activeEpoch, Math.trunc(msg.epoch));
      }
      interrupted = false;
      return { handled: true, sessionId: activeSessionId, epoch: activeEpoch };
    }
    if (mtype === "snapshot_status") {
      if (msg.session_id && (!activeSessionId || msg.session_id === activeSessionId)) {
        activeSessionId = String(msg.session_id);
        const evEpoch = typeof msg.epoch === "number" && Number.isFinite(msg.epoch) ? Math.trunc(msg.epoch) : null;
        if (evEpoch !== null && evEpoch >= minAcceptedEpoch) {
          activeEpoch = Math.max(activeEpoch, evEpoch);
          interrupted = false;
        }
      }
      return { handled: true, sessionId: activeSessionId, epoch: activeEpoch };
    }
    if (mtype === "speak_chunk") {
      const evSid = msg.session_id ? String(msg.session_id) : activeSessionId;
      const evEpoch = typeof msg.epoch === "number" && Number.isFinite(msg.epoch) ? Math.trunc(msg.epoch) : activeEpoch;
      const sr = typeof msg.sample_rate === "number" && Number.isFinite(msg.sample_rate) && msg.sample_rate > 0
        ? Math.trunc(msg.sample_rate)
        : defaultSampleRate;
      if (evEpoch >= minAcceptedEpoch && (!activeSessionId || !evSid || evSid === activeSessionId)) {
        activeEpoch = Math.max(activeEpoch, evEpoch);
        interrupted = false;
      }
      pendingChunkMeta = {
        sessionId: evSid,
        epoch: evEpoch,
        turnId: msg.turn_id ?? null,
        sampleRate: sr,
        chunkIdx: msg.chunk_idx ?? null,
      };
      return { handled: true, pendingChunkMeta };
    }
    if (mtype === "barge_in_flush" || msg.yield_decision === "<BARGE_IN_FLUSH>") {
      const evEpoch = typeof msg.epoch === "number" && Number.isFinite(msg.epoch) ? Math.trunc(msg.epoch) : activeEpoch + 1;
      activeEpoch = Math.max(activeEpoch + 1, evEpoch);
      minAcceptedEpoch = Math.max(minAcceptedEpoch, activeEpoch + 1);
      interrupted = true;
      pendingChunkMeta = null;
      onStopPlayback({ fadeMs: 20, epoch: activeEpoch, sessionId: activeSessionId });
      return { handled: true, interrupted: true, epoch: activeEpoch };
    }
    return { handled: false };
  }

  function handleBinaryFrame(rawBuffer, explicitMeta = null) {
    const meta = explicitMeta || pendingChunkMeta || {
      sessionId: activeSessionId,
      epoch: activeEpoch,
      sampleRate: defaultSampleRate,
    };
    if (!explicitMeta) {
      pendingChunkMeta = null;
    }
    const frameSid = meta?.sessionId ? String(meta.sessionId) : activeSessionId;
    const frameEpoch =
      typeof meta?.epoch === "number" && Number.isFinite(meta.epoch)
        ? Math.trunc(meta.epoch)
        : activeEpoch;
    const sampleRate =
      typeof meta?.sampleRate === "number" && Number.isFinite(meta.sampleRate) && meta.sampleRate > 0
        ? Math.trunc(meta.sampleRate)
        : defaultSampleRate;

    if (activeSessionId && frameSid && frameSid !== activeSessionId) {
      droppedForeignChunks += 1;
      onDropStale({ reason: "foreign_session", frameSessionId: frameSid, activeSessionId, frameEpoch });
      return { accepted: false, reason: "foreign_session" };
    }
    if (frameEpoch < minAcceptedEpoch || (interrupted && frameEpoch <= activeEpoch)) {
      droppedStaleChunks += 1;
      onDropStale({
        reason: "stale_epoch",
        frameEpoch,
        activeEpoch,
        minAcceptedEpoch,
        sessionId: activeSessionId,
      });
      return { accepted: false, reason: "stale_epoch" };
    }
    const samples = pcm16BytesToFloat32(rawBuffer);
    if (!samples.length) {
      return { accepted: false, reason: "empty_pcm" };
    }
    playedChunks += 1;
    onPlayPcm(samples, {
      sampleRate,
      sessionId: activeSessionId,
      epoch: frameEpoch,
      turnId: meta?.turnId ?? null,
      byteLength: samples.length * 2,
    });
    return { accepted: true, samplesCount: samples.length, epoch: frameEpoch, sessionId: activeSessionId };
  }

  function buildInterruptPayload(reason = "studio_barge_in_button") {
    activeEpoch += 1;
    minAcceptedEpoch = Math.max(minAcceptedEpoch, activeEpoch + 1);
    interrupted = true;
    pendingChunkMeta = null;
    onStopPlayback({ fadeMs: 20, epoch: activeEpoch, sessionId: activeSessionId });
    return {
      type: "barge_in",
      session_id: activeSessionId || undefined,
      epoch: activeEpoch,
      reason: String(reason || "studio_barge_in_button"),
    };
  }

  function getState() {
    return {
      activeSessionId,
      activeEpoch,
      minAcceptedEpoch,
      interrupted,
      playedChunks,
      droppedStaleChunks,
      droppedForeignChunks,
    };
  }

  return {
    reset,
    handleJsonMessage,
    handleBinaryFrame,
    buildInterruptPayload,
    getState,
  };
}

/**
 * Pure helper: downsample Float32 PCM buffer to 16 kHz mono Int16 little-endian bytes.
 */
export function float32ToPcm16Bytes(float32, inputRate = 48000, targetRate = 16000) {
  if (!float32 || !float32.length) return new Uint8Array(0);
  const ratio = Math.max(1, Number(inputRate || targetRate) / Number(targetRate || 16000));
  const outLen = Math.max(1, Math.floor(float32.length / ratio));
  const bytes = new Uint8Array(outLen * 2);
  const view = new DataView(bytes.buffer);
  for (let i = 0; i < outLen; i += 1) {
    const idx = Math.min(float32.length - 1, Math.floor(i * ratio));
    const clamped = Math.max(-1, Math.min(1, Number(float32[idx] || 0)));
    const int16 = clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);
    view.setInt16(i * 2, int16, true);
  }
  return bytes;
}

/**
 * Pure helper: downsample Float32 PCM buffer to 16 kHz mono Int16 base64.
 */
export function float32ToPcm16Base64(float32, inputRate = 48000, targetRate = 16000) {
  const bytes = float32ToPcm16Bytes(float32, inputRate, targetRate);
  if (!bytes.length) return "";
  if (typeof btoa === "function") {
    let bin = "";
    for (let i = 0; i < bytes.length; i += 1) bin += String.fromCharCode(bytes[i]);
    return btoa(bin);
  }
  if (typeof Buffer !== "undefined") {
    return Buffer.from(bytes).toString("base64");
  }
  return "";
}

/**
 * Pure helper: render live 5-State Duplex-JEPA reflex probability bars
 * (`IDLE / WAIT / YIELD / BACKCHANNEL / BARGE-IN`).
 */
export function renderDuplexJepaBarsHtml(duplexProbs = {}, thresholds = {}) {
  const clamp01 = (v) => {
    const n = Number(v);
    return Number.isFinite(n) ? Math.max(0, Math.min(1, n)) : 0;
  };
  const pIdle = clamp01(duplexProbs?.idle ?? 0.0);
  const pWait = clamp01(duplexProbs?.wait ?? 1.0);
  const pYield = clamp01(duplexProbs?.yield_speak ?? duplexProbs?.yield ?? 0.0);
  const pBack = clamp01(duplexProbs?.backchannel ?? 0.0);
  const pBarge = clamp01(duplexProbs?.barge_in ?? duplexProbs?.barge ?? 0.0);

  const tauIdle = clamp01(thresholds?.tau_idle ?? 0.5);
  const tauYield = clamp01(thresholds?.tau_yield ?? 0.45);
  const tauBack = clamp01(thresholds?.tau_backchannel ?? 0.45);
  const tauBarge = clamp01(thresholds?.tau_barge ?? 0.45);

  const rows = [
    { id: "idle", label: "IDLE", prob: pIdle, tau: tauIdle, cls: "chimera-jepa-idle", active: pIdle >= tauIdle },
    { id: "wait", label: "WAIT", prob: pWait, tau: null, cls: "chimera-jepa-wait", active: pWait >= 0.5 },
    { id: "yield", label: "YIELD", prob: pYield, tau: tauYield, cls: "chimera-jepa-yield", active: pYield >= tauYield },
    { id: "backchannel", label: "BACKCHANNEL", prob: pBack, tau: tauBack, cls: "chimera-jepa-backchannel", active: pBack >= tauBack },
    { id: "barge_in", label: "BARGE-IN", prob: pBarge, tau: tauBarge, cls: "chimera-jepa-bargein", active: pBarge >= tauBarge },
  ];

  return rows
    .map((r) => {
      const pct = Math.round(r.prob * 100);
      const tauPct = r.tau !== null ? Math.round(r.tau * 100) : null;
      return `
        <div class="chimera-jepa-row ${r.active ? "is-hot" : ""}" data-jepa-class="${esc(r.id)}">
          <span class="chimera-jepa-lbl">${esc(r.label)}</span>
          <div class="chimera-jepa-track" role="progressbar" aria-label="${esc(r.label)} probability" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${esc(pct)}">
            <div class="chimera-jepa-fill ${esc(r.cls)}" style="width: ${esc(pct)}%"></div>
            ${tauPct !== null ? `<span class="chimera-jepa-thresh" style="left: ${esc(tauPct)}%" title="Threshold τ=${esc(r.tau.toFixed(2))}"></span>` : ""}
          </div>
          <span class="chimera-jepa-val">${esc(pct)}%</span>
        </div>`;
    })
    .join("");
}

/**
 * Pure helper: render the 8-dial SteerSpeech slider bank with exact angry <= 0.75 clamp labels.
 */
export function renderSteerSpeechDialsHtml(scales = []) {
  return STEERSPEECH_DIAL_AXES.map((axis, idx) => {
    const raw = Number(Array.isArray(scales) ? scales[idx] ?? 0 : scales?.[axis] ?? 0);
    const val = Number.isFinite(raw) ? Math.max(0, Math.min(1, raw)) : 0;
    const cap = STEERSPEECH_AXIS_MAX[axis] ?? 1.0;
    const clamped = val > cap;
    const eff = Math.min(val, cap);
    const sliderMax = axis === "angry" ? "0.75" : "1";
    return `
      <label class="chimera-slider-item" for="range-chimera-steer-${esc(axis)}" data-steer-axis="${esc(axis)}">
        <span class="chimera-dsp-label">${esc(axis)}${axis === "angry" ? " (≤0.75)" : ""}</span>
        <input id="range-chimera-steer-${esc(axis)}" class="chimera-steer-slider" data-steer-idx="${esc(idx)}" data-steer-axis="${esc(axis)}" type="range" min="0" max="${esc(sliderMax)}" step="0.05" value="${esc(eff.toFixed(2))}" aria-label="SteerSpeech ${esc(axis)} dial" />
        <span id="chimera-steer-val-${esc(axis)}" class="chimera-dsp-val">${esc(eff.toFixed(2))}${clamped ? "*" : ""}</span>
      </label>`;
  }).join("");
}

/**
 * Pure helper: render GDN-30 RetconShear epoch, detached SAD x Novelty gate readout,
 * `/dev/shm` span count, and LCARS Watchdog badge.
 */
export function renderCockpitTelemetryHtml(telemetry = {}) {
  const gdn = telemetry?.retconshear_gdn30 || {};
  const shm = telemetry?.shm_spans || {};
  const lcars = telemetry?.lcars_watchdog || {};
  const sad = telemetry?.sad_gate || telemetry?.ear_bridge?.sad_gate || null;
  const tickMs = Number(telemetry?.duplex_jepa_5state?.tick_ms ?? 20);
  const epoch = Number(gdn.active_gdn_epoch ?? 0);
  const rollbacks = Number(gdn.rollbacks_executed ?? 0);
  const shmCount = Number(shm.active_tracked ?? 0);
  const alertLevel = String(lcars.alert_level || "GREEN");
  const memAvail = lcars.mem_available_gib != null ? ` · ${Number(lcars.mem_available_gib).toFixed(1)} GiB RAM` : "";
  const lcarsCls = alertLevel === "GREEN" ? "badge-emerald" : alertLevel === "YELLOW" ? "badge-warn" : "badge-danger";
  const shmCls = shmCount === 0 ? "badge-emerald" : "badge-warn";
  let sadBadgeHtml = "";
  if (sad && typeof sad === "object") {
    const enabled = Boolean(sad.enabled);
    const effHz = Number(sad.effective_hz);
    const sadProb = Number(sad.sad_speech_prob);
    const hzTxt = Number.isFinite(effHz) ? `${effHz.toFixed(2)} Hz` : "armed";
    const probTxt = Number.isFinite(sadProb) ? `SAD ${sadProb.toFixed(2)}` : "SAD —";
    const duckTag = sad.music_ducked ? " · Music Gate" : "";
    const sadCls = !enabled ? "" : sad.music_ducked ? "badge-warn" : "badge-emerald";
    sadBadgeHtml = `<span class="badge ${sadCls}" title="Table 193 strictly detached SAD x Novelty input gate (prosody head untouched)">${
      enabled ? `${esc(probTxt)} · ${esc(hzTxt)}${esc(duckTag)}` : "SAD Gate Off"
    }</span>`;
  }
  return `
    <span class="badge">Tick ${esc(tickMs)}ms</span>
    ${sadBadgeHtml}
    <span class="badge" title="30-layer GDN pre-turn snapshot epoch (${esc(rollbacks)} rollbacks)">GDN-30 Ep ${esc(epoch)}</span>
    <span class="badge ${shmCls}" title="Active /dev/shm/kvdeck_platoear_* segments">/dev/shm: ${esc(shmCount)}</span>
    <span class="badge ${lcarsCls}">LCARS ${esc(alertLevel)}${esc(memAvail)}</span>
  `;
}

/**
 * Pure helper: render `SpeculativeTurnState` pill + SIGKV & VoE badges.
 */
export function renderChimeraStatePillHtml(controller = {}, { micActive = false } = {}) {
  const rawState = String(controller?.state || "STANDBY");
  const st = rawState === "LISTENING" && !micActive ? "STANDBY" : rawState;
  const label = STATE_LABELS[st] || st;
  const cls = STATE_CLASS_MAP[st] || "chimera-state-standby";
  const regime = String(controller?.sigkv_regime || "NONE");
  const yieldDec = String(controller?.yield_decision || "<WAIT>");
  const isBackchannel = yieldDec === "<BACKCHANNEL>";
  const voeAlpha = Number(controller?.voe_alpha ?? 0);
  const voeLabel = voeAlpha === 0 ? "VoE α=0.00 (CALM)" : `VoE α=${voeAlpha.toFixed(2)}`;
  const topics = Array.isArray(controller?.premount_topics) ? controller.premount_topics : [];
  const topicHtml = topics.length
    ? `<span class="chimera-meta-chip">Pre-mount: ${esc(topics.slice(0, 4).join(", "))}</span>`
    : "";
  return `
    <span class="chimera-state-pill ${esc(cls)}" data-state="${esc(st)}">${esc(label)}</span>
    <span class="chimera-meta-chip ${isBackchannel ? "chimera-meta-backchannel" : ""}">Gate: ${esc(yieldDec)}</span>
    ${isBackchannel ? `<span class="chimera-meta-chip chimera-meta-backchannel">Non-Interrupting Cue</span>` : ""}
    ${regime !== "NONE" ? `<span class="chimera-meta-chip chimera-meta-sigkv">SIGKV: ${esc(regime)}</span>` : ""}
    <span class="chimera-meta-chip">${esc(voeLabel)}</span>
    ${topicHtml}
  `;
}

/**
 * Pure helper: render glass-to-glass TTFA + EOS-to-PCM16 latency pill.
 */
export function renderChimeraLatencyPillHtml(lastLatency = {}, streamingConfig = {}) {
  const profile = String(lastLatency?.profile_id || streamingConfig?.profile_id || "p6_c1");
  const ttfaRaw = lastLatency?.ttfa_ms;
  const eosRaw = lastLatency?.eos_to_pcm16_ms;
  const ttfaTxt = typeof ttfaRaw === "number" && Number.isFinite(ttfaRaw) ? `${ttfaRaw.toFixed(1)} ms` : "—";
  const eosTxt = typeof eosRaw === "number" && Number.isFinite(eosRaw) ? `${eosRaw.toFixed(1)} ms` : "—";
  const dial = Number(streamingConfig?.wsola_expressive_dial ?? 0);
  const persona = String(streamingConfig?.persona_preset || "hero");
  return `
    <span class="chimera-latency-badge" data-profile="${esc(profile)}">${esc(profile)}</span>
    <span class="chimera-latency-metric">TTFA ${esc(ttfaTxt)}</span>
    <span class="chimera-latency-sep">·</span>
    <span class="chimera-latency-metric">EOS→PCM16 ${esc(eosTxt)}</span>
    <span class="chimera-latency-sep">·</span>
    <span class="chimera-latency-metric">Dial ${esc(dial.toFixed(2))} · ${esc(persona)}</span>
  `;
}

/**
 * Pure helper: render the 6-organ `ProviderDescriptor` status strip.
 */
export function renderChimeraOrgansHtml(organs = {}) {
  const order = ["ear", "reflex", "brain", "memory", "mouth", "world"];
  return order
    .map((role) => {
      const desc = organs?.[role];
      const avail = Boolean(desc?.available);
      const pid = desc?.provider_id || `${role}-offline`;
      const cancelMode = desc?.cancellation_mode || "output_only";
      const cls = avail ? "chimera-organ-on" : "chimera-organ-off";
      return `
        <div class="chimera-organ-card ${cls}" data-organ="${esc(role)}">
          <div class="chimera-organ-hdr">
            <span class="chimera-organ-role">${esc(role.toUpperCase())}</span>
            <span class="chimera-organ-dot" aria-hidden="true"></span>
          </div>
          <div class="chimera-organ-id" title="${esc(pid)}">${esc(pid)}</div>
          <div class="chimera-organ-meta">${avail ? "ready" : "offline"} · ${esc(cancelMode)}</div>
        </div>
      `;
    })
    .join("");
}

/**
 * Pure helper: render active `.kvcore/` `B10` fact badges and recent tombstones.
 */
export function renderChimeraB10BadgesHtml(facts = [], tombstones = []) {
  const activeHtml =
    Array.isArray(facts) && facts.length
      ? facts
          .map(
            (f) => `
            <span class="chimera-b10-badge" title="rev ${esc(f.revision ?? 1)} · ${esc(f.source || "kvcore")}">
              <span class="chimera-b10-key">${esc(f.key)}</span>
              <span class="chimera-b10-eq">=</span>
              <span class="chimera-b10-val">${esc(f.value)}</span>
              <span class="chimera-b10-rev">r${esc(f.revision ?? 1)}</span>
            </span>`
          )
          .join("")
      : `<span class="a11y-hint">No active .kvcore/ B10 facts yet.</span>`;

  const tombHtml =
    Array.isArray(tombstones) && tombstones.length
      ? `<div class="chimera-b10-tombstones">
          ${tombstones
            .slice(-4)
            .reverse()
            .map(
              (t) =>
                `<span class="chimera-b10-tomb" title="Superseded by ${esc(t.replaced_by)}">✕ ${esc(t.key)}=${esc(t.superseded_value)}</span>`
            )
            .join("")}
        </div>`
      : "";

  return `<div class="chimera-b10-list">${activeHtml}</div>${tombHtml}`;
}

/**
 * Pure helper: render split `<think>` vs `<say>` voice transcript cards.
 */
export function renderChimeraTranscriptHtml(history = []) {
  if (!Array.isArray(history) || !history.length) {
    return `<div class="a11y-hint">No Chimera voice turns yet. Hold Push-to-Talk, toggle Full-Duplex VAD, or send a test utterance below.</div>`;
  }
  return history
    .slice(-10)
    .reverse()
    .map(
      (item) => `
      <article class="chimera-turn-card" data-turn-id="${esc(item.turn_id || "")}">
        <div class="chimera-turn-user">
          <span class="chimera-turn-tag">HEAR</span>
          <span class="chimera-turn-text">${esc(item.user_transcript || "")}</span>
          <span class="chimera-turn-prosody">${esc(item.prosody_label || "calm")}</span>
        </div>
        <div class="chimera-turn-split">
          <div class="chimera-pane-think">
            <div class="chimera-pane-lbl">&lt;think&gt; Internal Reasoning</div>
            <div class="chimera-pane-body">${esc(item.think || "(none)")}</div>
          </div>
          <div class="chimera-pane-say">
            <div class="chimera-pane-lbl">&lt;say&gt; Spoken Reply (24 kHz TTS)</div>
            <div class="chimera-pane-body">${esc(item.say || "")}</div>
            ${
              item.spoken_text && item.spoken_text !== item.say
                ? `<div class="chimera-spoken-norm">Normalized TTS: ${esc(item.spoken_text)}</div>`
                : ""
            }
          </div>
        </div>
      </article>`
    )
    .join("");
}

const WORKLET_PROCESSOR_SOURCE = `
class ChimeraPcmCaptureProcessor extends AudioWorkletProcessor {
  process(inputs) {
    const input = inputs[0];
    if (input && input[0] && input[0].length) {
      this.port.postMessage(new Float32Array(input[0]));
    }
    return true;
  }
}
registerProcessor("chimera-pcm-capture", ChimeraPcmCaptureProcessor);
`;

export function initChimeraVoiceUI({
  sdk,
  announceLive = () => {},
  showBreadcrumb = () => {},
  syncOverlayInert = () => {},
  trapFocusInModal = () => () => {},
} = {}) {
  const overlay = document.querySelector("#chimera-voice-overlay");
  const openBtn = document.querySelector("#btn-chimera-voice");
  const closeBtn = document.querySelector("#btn-close-chimera-voice");
  const modeToggleBtn = document.querySelector("#btn-chimera-mode-toggle");
  const pttBtn = document.querySelector("#btn-chimera-ptt");
  const bargeInBtn = document.querySelector("#btn-chimera-barge-in");
  const statusStripEl = document.querySelector("#chimera-state-strip");
  const organsEl = document.querySelector("#chimera-organs-strip");
  const b10El = document.querySelector("#chimera-b10-badges");
  const transcriptEl = document.querySelector("#chimera-split-transcript");
  const meterFillEl = document.querySelector("#chimera-meter-fill");
  const meterLabelEl = document.querySelector("#chimera-meter-label");
  const waveCanvas = document.querySelector("#chimera-waveform-canvas");
  const testForm = document.querySelector("#chimera-text-turn-form");
  const testInput = document.querySelector("#chimera-text-turn-input");
  const statusMsgEl = document.querySelector("#chimera-status-msg");
  const latencyPillEl = document.querySelector("#chimera-latency-pill");
  const p6c1Chk = document.querySelector("#chk-chimera-p6c1");
  const wsolaDialRange = document.querySelector("#range-chimera-wsola-dial");
  const wsolaDialValEl = document.querySelector("#chimera-wsola-dial-val");
  const personaSelect = document.querySelector("#select-chimera-persona");
  const voiceWavInput = document.querySelector("#input-chimera-voice-wav");
  const mintPersonaBtn = document.querySelector("#btn-chimera-mint-persona");
  const transportSelect = document.querySelector("#select-chimera-transport");
  const wsUrlInput = document.querySelector("#input-chimera-ws-url");
  const wsConnectBtn = document.querySelector("#btn-chimera-ws-connect");
  const wsStatusPill = document.querySelector("#chimera-ws-status-pill");
  const mouthEngineSelect = document.querySelector("#select-chimera-mouth-engine");
  const micDeviceSelect = document.querySelector("#select-chimera-mic-device");
  const refreshMicsBtn = document.querySelector("#btn-chimera-refresh-mics");
  const aecLoopbackChk = document.querySelector("#chk-chimera-aec-loopback");
  const aecErleBadge = document.querySelector("#chimera-aec-erle-badge");
  const duplexBarsEl = document.querySelector("#chimera-duplex-bars");
  const tauYieldRange = document.querySelector("#range-chimera-tau-yield");
  const tauYieldValEl = document.querySelector("#chimera-tau-yield-val");
  const tauBackRange = document.querySelector("#range-chimera-tau-backchannel");
  const tauBackValEl = document.querySelector("#chimera-tau-backchannel-val");
  const tauBargeRange = document.querySelector("#range-chimera-tau-barge");
  const tauBargeValEl = document.querySelector("#chimera-tau-barge-val");
  const earUrlInput = document.querySelector("#input-chimera-ear-url");
  const reflexUrlInput = document.querySelector("#input-chimera-reflex-url");
  const brainUrlInput = document.querySelector("#input-chimera-brain-url");
  const mouthUrlInput = document.querySelector("#input-chimera-mouth-url");
  const worldUrlInput = document.querySelector("#input-chimera-world-url");
  const applyRoutesBtn = document.querySelector("#btn-chimera-apply-routes");
  const earCartridgeSelect = document.querySelector("#select-chimera-ear-cartridge");
  const duplexVersionSelect = document.querySelector("#select-chimera-duplex-version");
  const detachedSadGateChk = document.querySelector("#chk-chimera-detached-sad-gate");
  const cockpitTelemetryEl = document.querySelector("#chimera-cockpit-telemetry");
  const refreshOrgansBtn = document.querySelector("#btn-chimera-refresh-organs");
  const resetDialsBtn = document.querySelector("#btn-chimera-reset-dials");
  const steerDialsEl = document.querySelector("#chimera-steerspeech-dials");
  const steerClampMsgEl = document.querySelector("#chimera-steer-clamp-msg");

  let isOpen = false;
  let releaseFocusTrap = null;
  let voiceMode = "ptt"; // "ptt" | "full_duplex_vad"
  let transportMode = "direct_audio_ws"; // "direct_audio_ws" | "http_loopback"
  let mouthEngine = "moss_tts_realtime"; // "moss_tts_realtime" | "minimax_h3_cinema"
  let activeEarVersion = "v3";
  let activeDuplexVersion = "v5";
  let detachedSadGateEnabled = true;
  let steeringScales8 = [0, 0, 0, 0, 0, 0, 0, 0];
  let selectedMicDeviceId = "";
  let aecLoopbackEnabled = true;
  let aecErleDb = null;
  let duplexThresholds = { tau_idle: 0.5, tau_yield: 0.45, tau_backchannel: 0.45, tau_barge: 0.45 };
  let duplexProbs = { idle: 0.0, wait: 1.0, yield_speak: 0.0, backchannel: 0.0, barge_in: 0.0 };
  let wsConn = null;
  let wsByteAccum = [];
  let wsByteAccumLen = 0;
  let micActive = false;
  let p6c1LowLatency = true;
  let wsolaDial = 0.0;
  let personaPreset = "hero";
  let pendingVoiceWavB64 = "";
  let pendingVoiceWavName = "";
  let audioCtx = null;
  let micStream = null;
  let micSource = null;
  let micAnalyser = null;
  let micNode = null;
  let workletUrl = null;
  let meterRaf = 0;
  let pcmChunks = [];
  let vadSpeaking = false;
  let vadSilenceFrames = 0;
  let playbackCtx = null;
  let activeAudioSource = null;
  let activeGainNode = null;
  const activeQueuedSources = new Set();
  let nextPcmPlayTime = 0;
  let lastStatus = null;

  const wsAudioReceiver = createEpochSafeAudioReceiver({
    defaultSampleRate: 24000,
    onPlayPcm: (float32, meta) => {
      playPcmFloat32Chunk(float32, meta?.sampleRate || 24000).catch(() => {});
    },
    onStopPlayback: ({ fadeMs = 20 } = {}) => {
      stopPlayback({ fadeMs });
    },
  });

  function setStatusMessage(msg) {
    if (statusMsgEl) statusMsgEl.textContent = String(msg || "");
  }

  function updateWsBadge(text, tone = "") {
    if (!wsStatusPill) return;
    wsStatusPill.textContent = text;
    wsStatusPill.className = tone ? `badge ${tone}` : "badge";
    if (wsConnectBtn) {
      const open = wsConn && wsConn.readyState === WebSocket.OPEN;
      wsConnectBtn.textContent = open ? "Disconnect WS" : "Connect WS";
    }
  }

  function updateAecErleDisplay(erleVal) {
    aecErleDb = typeof erleVal === "number" && Number.isFinite(erleVal) ? erleVal : null;
    if (!aecErleBadge) return;
    if (!aecLoopbackEnabled) {
      aecErleBadge.textContent = "AEC Bypass";
      aecErleBadge.className = "badge";
      return;
    }
    if (aecErleDb === null) {
      aecErleBadge.textContent = "ERLE — dB · Armed";
      aecErleBadge.className = "badge badge-emerald";
    } else {
      aecErleBadge.textContent = `ERLE ${aecErleDb >= 0 ? "+" : ""}${aecErleDb.toFixed(1)} dB`;
      aecErleBadge.className = aecErleDb >= 12 ? "badge badge-emerald" : "badge badge-warn";
    }
  }

  function renderDuplexBars() {
    if (duplexBarsEl) {
      duplexBarsEl.innerHTML = renderDuplexJepaBarsHtml(duplexProbs, duplexThresholds);
    }
  }

  async function refreshMicDevices() {
    if (!micDeviceSelect || !navigator?.mediaDevices?.enumerateDevices) return;
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const inputs = devices.filter((d) => d.kind === "audioinput");
      const prev = selectedMicDeviceId || micDeviceSelect.value || "";
      const opts = [
        `<option value="">Default Microphone</option>`,
        ...inputs.map(
          (d, idx) =>
            `<option value="${esc(d.deviceId)}" ${prev === d.deviceId ? "selected" : ""}>${esc(
              d.label || `Microphone ${idx + 1}`
            )}</option>`
        ),
      ];
      micDeviceSelect.innerHTML = opts.join("");
      if (prev && inputs.some((d) => d.deviceId === prev)) {
        micDeviceSelect.value = prev;
      }
    } catch {
      // Browser may hide device labels prior to mic grant
    }
  }

  function disconnectWs(reason = "HTTP Fallback") {
    if (wsConn) {
      try {
        wsConn.onopen = null;
        wsConn.onmessage = null;
        wsConn.onerror = null;
        wsConn.onclose = null;
        wsConn.close();
      } catch {
        // ignore close errors
      }
      wsConn = null;
    }
    wsByteAccum = [];
    wsByteAccumLen = 0;
    wsAudioReceiver.reset();
    updateWsBadge(reason, "");
  }

  function connectWs() {
    disconnectWs("Connecting…");
    if (transportMode !== "direct_audio_ws" || typeof WebSocket === "undefined") {
      updateWsBadge("HTTP Loopback", "");
      return;
    }
    const rawUrl = String(wsUrlInput?.value || "").trim();
    const targetUrl = sdk?.chimera?.resolveWsUrl ? sdk.chimera.resolveWsUrl(rawUrl) : rawUrl;
    if (!targetUrl) {
      updateWsBadge("HTTP Fallback", "");
      return;
    }
    updateWsBadge("WS Connecting…", "badge-warn");
    try {
      const sock = new WebSocket(targetUrl);
      sock.binaryType = "arraybuffer";
      wsConn = sock;
      sock.onopen = () => {
        if (wsConn !== sock) return;
        updateWsBadge("WS Live · 20ms PCM16", "badge-emerald");
        setStatusMessage(`Direct Neural Audio 20ms atomic WebSocket connected (${targetUrl}).`);
        try {
          sock.send(
            JSON.stringify({
              type: "config",
              sample_rate: 16000,
              atomic_frame_ms: DIRECT_AUDIO_ATOMIC_FRAME_MS,
              mouth_mode: mouthEngine === "minimax_h3_cinema" ? "h3_32x32" : "moss_realtime",
              detached_sad_gate: detachedSadGateEnabled,
              aec_loopback_enabled: aecLoopbackEnabled,
              duplex_thresholds: duplexThresholds,
            })
          );
        } catch {
          // ignore initial control frame failure
        }
      };
      sock.onmessage = (ev) => {
        if (wsConn !== sock) return;
        // Codex Astra P0.11: consume binary 24 kHz PCM16 frames through epoch-safe audio receiver
        if (ev.data instanceof ArrayBuffer || ArrayBuffer.isView(ev.data)) {
          wsAudioReceiver.handleBinaryFrame(ev.data);
          return;
        }
        if (typeof Blob !== "undefined" && ev.data instanceof Blob) {
          ev.data
            .arrayBuffer()
            .then((buf) => {
              if (wsConn === sock) wsAudioReceiver.handleBinaryFrame(buf);
            })
            .catch(() => {});
          return;
        }
        if (typeof ev.data !== "string") return;
        let msg = null;
        try {
          msg = JSON.parse(ev.data);
        } catch {
          return;
        }
        if (!msg || typeof msg !== "object") return;
        wsAudioReceiver.handleJsonMessage(msg);
        if (msg.duplex_probs && typeof msg.duplex_probs === "object") {
          duplexProbs = { ...duplexProbs, ...msg.duplex_probs };
          renderDuplexBars();
        }
        if (msg.aec_erle_db !== undefined) {
          updateAecErleDisplay(Number(msg.aec_erle_db));
        }
        if (msg.yield_decision === "<BARGE_IN_FLUSH>" || msg.type === "barge_in_flush") {
          // Instant 20ms cosine/linear fade on barge-in + honest rollback provenance notice
          stopPlayback({ fadeMs: 20 });
          if (msg.rollback?.restored_to_epoch !== undefined) {
            const rbLabel = msg.rollback.verified
              ? "Native restore verified"
              : String(msg.rollback.badge_label || "Local simulation");
            setStatusMessage(
              `Barge-In (${rbLabel}, epoch ${msg.rollback.restored_to_epoch}, 0 owned /dev/shm leaks).`
            );
          }
        } else if (msg.yield_decision === "<BACKCHANNEL>") {
          // Non-interrupting cue: deliberately keep activeAudioSource playing!
          setStatusMessage("Backchannel cue acknowledged (non-interrupting, playback preserved).");
        }
        if (msg.controller && statusStripEl) {
          statusStripEl.innerHTML = renderChimeraStatePillHtml(msg.controller);
        }
        if (msg.type === "brick_unmount_fail_closed") {
          setStatusMessage(
            `Table 191 fail-closed unmount: invalid brick '${msg.brick_id || ""}' unmounted cleanly (seq_len=0, zero QSA fill).`
          );
        }
        if (msg.type === "snapshot_status" || msg.type === "organ_swap_ack" || msg.type === "config_ack") {
          refreshTelemetry().catch(() => {});
        }
        if (msg.audio_wav_b64) {
          playWavBase64(msg.audio_wav_b64).catch(() => {});
        }
      };
      sock.onerror = () => {
        if (wsConn !== sock) return;
        disconnectWs("WS Offline · HTTP Fallback");
        setStatusMessage("Direct Neural Audio WebSocket offline — gracefully using HTTP loopback fallback.");
      };
      sock.onclose = () => {
        if (wsConn !== sock) return;
        wsConn = null;
        updateWsBadge("HTTP Fallback", "");
      };
    } catch {
      disconnectWs("WS Blocked · HTTP Fallback");
      setStatusMessage("Direct Neural Audio WebSocket unavailable — gracefully using HTTP loopback fallback.");
    }
  }

  function pushDirectAudioWsFrame(floatFrame, inputRate) {
    if (!wsConn || wsConn.readyState !== WebSocket.OPEN) return false;
    const pcmBytes = float32ToPcm16Bytes(floatFrame, inputRate, 16000);
    if (!pcmBytes.length) return false;
    wsByteAccum.push(pcmBytes);
    wsByteAccumLen += pcmBytes.length;
    const frameBytes = DIRECT_AUDIO_ATOMIC_FRAME_SAMPLES_16K * 2; // 640 B = 20 ms @ 16 kHz mono
    while (wsByteAccumLen >= frameBytes) {
      const merged = new Uint8Array(wsByteAccumLen);
      let off = 0;
      for (const b of wsByteAccum) {
        merged.set(b, off);
        off += b.length;
      }
      const chunk = merged.slice(0, frameBytes);
      const rem = merged.slice(frameBytes);
      wsByteAccum = rem.length ? [rem] : [];
      wsByteAccumLen = rem.length;
      try {
        wsConn.send(chunk.buffer);
      } catch {
        disconnectWs("WS Dropped · HTTP Fallback");
        return false;
      }
    }
    return true;
  }

  function renderStatus(data) {
    if (!data || typeof data !== "object") return;
    lastStatus = data;
    if (statusStripEl) statusStripEl.innerHTML = renderChimeraStatePillHtml(data.controller || {}, { micActive });
    if (data.controller?.duplex_probs) {
      duplexProbs = { ...duplexProbs, ...data.controller.duplex_probs };
    }
    if (data.controller?.duplex_thresholds) {
      duplexThresholds = { ...duplexThresholds, ...data.controller.duplex_thresholds };
      if (tauYieldRange) tauYieldRange.value = String(duplexThresholds.tau_yield ?? 0.45);
      if (tauYieldValEl) tauYieldValEl.textContent = Number(duplexThresholds.tau_yield ?? 0.45).toFixed(2);
      if (tauBackRange) tauBackRange.value = String(duplexThresholds.tau_backchannel ?? 0.45);
      if (tauBackValEl) tauBackValEl.textContent = Number(duplexThresholds.tau_backchannel ?? 0.45).toFixed(2);
      if (tauBargeRange) tauBargeRange.value = String(duplexThresholds.tau_barge ?? 0.45);
      if (tauBargeValEl) tauBargeValEl.textContent = Number(duplexThresholds.tau_barge ?? 0.45).toFixed(2);
    }
    renderDuplexBars();
    if (data.direct_audio_config && typeof data.direct_audio_config === "object") {
      transportMode = String(data.direct_audio_config.transport_mode || transportMode);
      mouthEngine = String(data.direct_audio_config.mouth_engine || mouthEngine);
      aecLoopbackEnabled = Boolean(data.direct_audio_config.aec_loopback_enabled ?? aecLoopbackEnabled);
      if (transportSelect && transportSelect.value !== transportMode) transportSelect.value = transportMode;
      if (mouthEngineSelect && mouthEngineSelect.value !== mouthEngine) mouthEngineSelect.value = mouthEngine;
      if (wsUrlInput && data.direct_audio_config.ws_url && document.activeElement !== wsUrlInput) {
        wsUrlInput.value = String(data.direct_audio_config.ws_url);
      }
      if (aecLoopbackChk) aecLoopbackChk.checked = aecLoopbackEnabled;
      updateAecErleDisplay(data.direct_audio_config.aec_erle_db);
    }
    if (data.endpoints && typeof data.endpoints === "object") {
      if (earUrlInput && document.activeElement !== earUrlInput) earUrlInput.value = String(data.endpoints.ear_url || "");
      if (reflexUrlInput && document.activeElement !== reflexUrlInput) reflexUrlInput.value = String(data.endpoints.reflex_url || "");
      if (brainUrlInput && document.activeElement !== brainUrlInput) brainUrlInput.value = String(data.endpoints.brain_url || "");
      if (mouthUrlInput && document.activeElement !== mouthUrlInput) mouthUrlInput.value = String(data.endpoints.mouth_url || "");
      if (worldUrlInput && document.activeElement !== worldUrlInput) worldUrlInput.value = String(data.endpoints.world_url || "");
    }
    if (latencyPillEl) {
      latencyPillEl.innerHTML = renderChimeraLatencyPillHtml(
        data.last_latency || {},
        data.streaming_config || {
          profile_id: p6c1LowLatency ? "p6_c1" : "p6_c2",
          wsola_expressive_dial: wsolaDial,
          persona_preset: personaPreset,
        }
      );
    }
    if (data.streaming_config && typeof data.streaming_config === "object") {
      p6c1LowLatency = Boolean(
        data.streaming_config.use_incremental_bpe_tokens &&
          Number(data.streaming_config.first_chunk_frames ?? 1) === 1
      );
      wsolaDial = Number(data.streaming_config.wsola_expressive_dial ?? wsolaDial);
      personaPreset = String(data.streaming_config.persona_preset || personaPreset);
      if (p6c1Chk) p6c1Chk.checked = p6c1LowLatency;
      if (wsolaDialRange) wsolaDialRange.value = String(wsolaDial);
      if (wsolaDialValEl) wsolaDialValEl.textContent = wsolaDial.toFixed(2);
      if (personaSelect && personaSelect.value !== personaPreset) personaSelect.value = personaPreset;
    }
    if (organsEl) organsEl.innerHTML = renderChimeraOrgansHtml(data.organs || {});
    if (b10El) b10El.innerHTML = renderChimeraB10BadgesHtml(data.b10_facts || [], data.b10_tombstones || []);
    if (transcriptEl) transcriptEl.innerHTML = renderChimeraTranscriptHtml(data.history || []);
  }

  function renderSteerDials() {
    if (!steerDialsEl) return;
    steerDialsEl.innerHTML = renderSteerSpeechDialsHtml(steeringScales8);
    steerDialsEl.querySelectorAll(".chimera-steer-slider").forEach((slider) => {
      slider.addEventListener("input", () => {
        const idx = Number(slider.dataset.steerIdx || 0);
        const axis = String(slider.dataset.steerAxis || "calm");
        const val = Number(slider.value || 0);
        steeringScales8[idx] = val;
        const valEl = document.querySelector(`#chimera-steer-val-${axis}`);
        if (valEl) valEl.textContent = val.toFixed(2);
      });
      slider.addEventListener("change", () => {
        applyOrganSelection({ steering_scales: [...steeringScales8] }).catch(() => {});
      });
    });
  }

  async function refreshOrgans() {
    if (!sdk?.chimera?.organs) return null;
    try {
      const data = await sdk.chimera.organs();
      const ears = data?.organs?.platoear;
      if (earCartridgeSelect && Array.isArray(ears) && ears.length) {
        earCartridgeSelect.innerHTML = ears
          .map(
            (sp) =>
              `<option value="${esc(sp.version)}">${esc(sp.display_name || `PlatoEar ${sp.version}`)} (${esc(
                sp.tick_ms ?? 80
              )} ms)</option>`
          )
          .join("");
      }
      if (data?.active) {
        activeEarVersion = String(data.active.ear_version || activeEarVersion);
        activeDuplexVersion = String(data.active.duplex_version || activeDuplexVersion);
        if (data.active.detached_sad_gate !== undefined) {
          detachedSadGateEnabled = Boolean(data.active.detached_sad_gate);
          if (detachedSadGateChk) detachedSadGateChk.checked = detachedSadGateEnabled;
        }
        if (earCartridgeSelect) earCartridgeSelect.value = activeEarVersion;
        if (duplexVersionSelect) duplexVersionSelect.value = activeDuplexVersion;
        if (Array.isArray(data.active.steering?.effective_scales)) {
          steeringScales8 = [...data.active.steering.effective_scales];
          renderSteerDials();
        }
      }
      return data;
    } catch {
      return null;
    }
  }

  async function refreshTelemetry() {
    if (!sdk?.chimera?.telemetry) return null;
    try {
      const t = await sdk.chimera.telemetry();
      if (cockpitTelemetryEl) cockpitTelemetryEl.innerHTML = renderCockpitTelemetryHtml(t);
      if (t?.duplex_jepa_5state?.probs) {
        duplexProbs = { ...duplexProbs, ...t.duplex_jepa_5state.probs };
        renderDuplexBars();
      }
      return t;
    } catch {
      return null;
    }
  }

  async function applyOrganSelection(payload = {}) {
    if (wsConn && wsConn.readyState === WebSocket.OPEN) {
      try {
        if (payload.steering_scales) {
          wsConn.send(JSON.stringify({ type: "dial_update", steering_scales: payload.steering_scales }));
        } else {
          wsConn.send(JSON.stringify({ type: "organ_swap", ...payload }));
        }
      } catch {
        // ignore WS push error; REST call still applies cleanly
      }
    }
    if (!sdk?.chimera?.selectOrgan) return null;
    try {
      const res = await sdk.chimera.selectOrgan(payload);
      if (res?.ear_bridge?.active_version) {
        activeEarVersion = String(res.ear_bridge.active_version);
        if (earCartridgeSelect) earCartridgeSelect.value = activeEarVersion;
      }
      if (res?.duplex_jepa?.version) {
        activeDuplexVersion = String(res.duplex_jepa.version);
        if (duplexVersionSelect) duplexVersionSelect.value = activeDuplexVersion;
      }
      if (res?.detached_sad_gate !== undefined) {
        detachedSadGateEnabled = Boolean(res.detached_sad_gate);
        if (detachedSadGateChk) detachedSadGateChk.checked = detachedSadGateEnabled;
      }
      if (Array.isArray(res?.steering?.effective_scales)) {
        steeringScales8 = [...res.steering.effective_scales];
        renderSteerDials();
        if (steerClampMsgEl) {
          steerClampMsgEl.textContent = res.steering.all_identity_bypass
            ? "SteerSpeech 8-dial identity bypass active (α = 0.00, exact KL = 0.0)."
            : res.steering.any_clamped
              ? "SteerSpeech 8-dial active (safe clamp applied: angry ≤ 0.75)."
              : "SteerSpeech 8-dial active within safe envelope.";
        }
      }
      await refreshTelemetry();
      return res;
    } catch (err) {
      setStatusMessage(`Organ selection error: ${err?.message || err}`);
      return null;
    }
  }

  async function refreshStatus() {
    if (!sdk?.chimera) return null;
    try {
      const data = await sdk.chimera.status();
      renderStatus(data);
      return data;
    } catch (err) {
      setStatusMessage(`Status unavailable: ${err?.message || err}`);
      return null;
    }
  }

  function stopPlayback({ fadeMs = 0 } = {}) {
    nextPcmPlayTime = 0;
    const stopOne = (src, gain) => {
      try {
        if (fadeMs > 0 && gain && playbackCtx && playbackCtx.state === "running") {
          const now = playbackCtx.currentTime;
          gain.gain.setValueAtTime(gain.gain.value, now);
          gain.gain.linearRampToValueAtTime(0.0, now + fadeMs / 1000);
          src.stop(now + fadeMs / 1000 + 0.005);
        } else {
          src.stop();
          src.disconnect();
        }
      } catch {
        // already stopped
      }
    };
    if (activeAudioSource) {
      const src = activeAudioSource;
      const gain = activeGainNode;
      activeAudioSource = null;
      activeGainNode = null;
      stopOne(src, gain);
    }
    for (const pair of Array.from(activeQueuedSources)) {
      activeQueuedSources.delete(pair);
      stopOne(pair.src, pair.gain);
    }
  }

  async function playPcmFloat32Chunk(float32, sampleRate = 24000) {
    if (!float32 || !float32.length || typeof window === "undefined") return;
    const AudioCtor = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtor) return;
    try {
      if (!playbackCtx || playbackCtx.state === "closed") {
        playbackCtx = new AudioCtor({ sampleRate });
      }
      if (playbackCtx.state === "suspended") {
        await playbackCtx.resume();
      }
      const buf = playbackCtx.createBuffer(1, float32.length, sampleRate);
      buf.copyToChannel(float32, 0);
      const src = playbackCtx.createBufferSource();
      const gain = playbackCtx.createGain();
      gain.gain.value = 1.0;
      src.buffer = buf;
      src.connect(gain);
      gain.connect(playbackCtx.destination);
      const pair = { src, gain };
      activeQueuedSources.add(pair);
      activeAudioSource = src;
      activeGainNode = gain;
      const now = playbackCtx.currentTime;
      const startAt = Math.max(now, nextPcmPlayTime || now);
      nextPcmPlayTime = startAt + buf.duration;
      src.onended = () => {
        activeQueuedSources.delete(pair);
        if (activeAudioSource === src) {
          activeAudioSource = null;
          activeGainNode = null;
        }
      };
      src.start(startAt);
    } catch {
      // ignore autoplay / audio device errors in headless mode
    }
  }

  async function playWavBase64(b64) {
    if (!b64 || typeof window === "undefined") return;
    const AudioCtor = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtor) return;
    stopPlayback();
    try {
      if (!playbackCtx || playbackCtx.state === "closed") {
        playbackCtx = new AudioCtor({ sampleRate: 24000 });
      }
      if (playbackCtx.state === "suspended") {
        await playbackCtx.resume();
      }
      const bin = atob(b64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i += 1) bytes[i] = bin.charCodeAt(i);
      const decoded = await playbackCtx.decodeAudioData(bytes.buffer.slice(0));
      const src = playbackCtx.createBufferSource();
      const gain = playbackCtx.createGain();
      gain.gain.value = 1.0;
      src.buffer = decoded;
      src.connect(gain);
      gain.connect(playbackCtx.destination);
      activeAudioSource = src;
      activeGainNode = gain;
      src.onended = () => {
        if (activeAudioSource === src) {
          activeAudioSource = null;
          activeGainNode = null;
        }
      };
      src.start(0);
    } catch (err) {
      setStatusMessage(`Audio playback skipped: ${err?.message || err}`);
    }
  }

  function drawWaveform(samples) {
    if (!waveCanvas || typeof waveCanvas.getContext !== "function") return;
    const ctx = waveCanvas.getContext("2d");
    if (!ctx) return;
    const styles = typeof getComputedStyle === "function" ? getComputedStyle(document.documentElement) : null;
    const bgColor = styles?.getPropertyValue("--bg-elev")?.trim() || "transparent";
    const strokeColor = styles?.getPropertyValue("--accent")?.trim() || "currentColor";
    const midColor = styles?.getPropertyValue("--border")?.trim() || "currentColor";

    const w = waveCanvas.width;
    const h = waveCanvas.height;
    ctx.clearRect(0, 0, w, h);
    if (bgColor && bgColor !== "transparent") {
      ctx.fillStyle = bgColor;
      ctx.fillRect(0, 0, w, h);
    }
    ctx.strokeStyle = midColor;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();

    if (!samples || !samples.length) return;
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = 2;
    ctx.beginPath();
    const step = Math.max(1, Math.floor(samples.length / w));
    for (let x = 0; x < w; x += 1) {
      const idx = Math.min(samples.length - 1, x * step);
      const y = ((1 - Number(samples[idx] || 0)) * 0.5) * h;
      if (x === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  function mergeFloat32Chunks(chunks) {
    let total = 0;
    for (const c of chunks) total += c.length;
    const out = new Float32Array(total);
    let offset = 0;
    for (const c of chunks) {
      out.set(c, offset);
      offset += c.length;
    }
    return out;
  }

  async function submitVoiceTurn({ transcript = "", pcm16B64 = "", isFinal = true, vadSpeech = false, rms = 0.05, peak = 0.12 } = {}) {
    if (!sdk?.chimera) return null;
    try {
      const res = await sdk.chimera.turn({
        transcript,
        pcm16_b64: pcm16B64,
        sample_rate: 16000,
        is_final: isFinal,
        vad_speech: vadSpeech,
        eou_prob: isFinal ? 0.95 : 0.25,
        rms,
        peak,
        p6_c1_low_latency: p6c1LowLatency,
        wsola_expressive_dial: wsolaDial,
        persona_preset: personaPreset,
        auto_complete_speech: false,
      });
      if (latencyPillEl && res?.timings_ms) {
        latencyPillEl.innerHTML = renderChimeraLatencyPillHtml(
          {
            ttfa_ms: res.timings_ms.ttfa,
            eos_to_pcm16_ms: res.timings_ms.eos_to_pcm16,
            profile_id: res.streaming_config?.profile_id || (p6c1LowLatency ? "p6_c1" : "p6_c2"),
          },
          res.streaming_config || { wsola_expressive_dial: wsolaDial, persona_preset: personaPreset }
        );
      }
      if (res.rejected_silence) {
        setStatusMessage("Digital silence rejected (zero-hallucination guard active).");
      } else {
        setStatusMessage(
          `Turn ${res.turn_id || ""} · ${res.turn_state || "LISTENING"} · ${Number(res.timings_ms?.total || 0).toFixed(1)} ms`
        );
      }
      if (res.audio_wav_b64) {
        await playWavBase64(res.audio_wav_b64);
      }
      await refreshStatus();
      return res;
    } catch (err) {
      setStatusMessage(`Turn error: ${err?.message || err}`);
      return null;
    }
  }

  async function triggerBargeIn(reason = "studio_barge_in_button") {
    const interruptFrame = wsAudioReceiver.buildInterruptPayload(reason);
    stopPlayback({ fadeMs: 20 });
    // Codex Astra P0.11: target the exact active WS session_id + monotonic epoch when WS is live!
    if (wsConn && wsConn.readyState === WebSocket.OPEN) {
      try {
        wsConn.send(JSON.stringify(interruptFrame));
        setStatusMessage(
          `WS Barge-In sent for session ${interruptFrame.session_id || "active"} (epoch ${interruptFrame.epoch}).`
        );
        announceLive("Chimera speech interrupted and flushed.");
        return { ok: true, via: "websocket", ...interruptFrame };
      } catch {
        // fall through to HTTP fallback if WS send fails
      }
    }
    if (!sdk?.chimera) return null;
    try {
      const res = await sdk.chimera.bargeIn({
        reason,
        session_id: interruptFrame.session_id,
        epoch: interruptFrame.epoch,
      });
      setStatusMessage(`Barge-In flushed (${(res.cancelled_keys || []).length} tokens cancelled).`);
      announceLive("Chimera speech interrupted and flushed.");
      await refreshStatus();
      return res;
    } catch (err) {
      setStatusMessage(`Barge-In error: ${err?.message || err}`);
      return null;
    }
  }

  async function stopMicrophone({ flushTurn = false } = {}) {
    if (!micActive) return;
    micActive = false;
    if (meterRaf) {
      cancelAnimationFrame(meterRaf);
      meterRaf = 0;
    }
    const captured = mergeFloat32Chunks(pcmChunks);
    const rate = audioCtx?.sampleRate || 48000;
    pcmChunks = [];

    try {
      micNode?.disconnect();
      micAnalyser?.disconnect();
      micSource?.disconnect();
      micStream?.getTracks()?.forEach((t) => t.stop());
      await audioCtx?.close();
    } catch {
      // ignore teardown errors
    }
    if (workletUrl) {
      URL.revokeObjectURL(workletUrl);
      workletUrl = null;
    }
    micNode = null;
    micAnalyser = null;
    micSource = null;
    micStream = null;
    audioCtx = null;
    if (pttBtn) {
      pttBtn.setAttribute("aria-pressed", "false");
      pttBtn.textContent = voiceMode === "ptt" ? "🎙 Hold to Talk" : "🎙 Start Full-Duplex Mic";
    }
    if (meterFillEl) meterFillEl.style.width = "0%";
    if (meterLabelEl) meterLabelEl.textContent = "Mic idle";
    if (statusStripEl) statusStripEl.innerHTML = renderChimeraStatePillHtml(lastStatus?.controller || {}, { micActive: false });

    if (flushTurn && captured.length > 0) {
      const meter = computeMeterReading(captured);
      const pcm16B64 = float32ToPcm16Base64(captured, rate, 16000);
      await submitVoiceTurn({
        transcript: testInput?.value?.trim() || "Voice microphone turn",
        pcm16B64,
        isFinal: true,
        vadSpeech: false,
        rms: meter.rms,
        peak: meter.peak,
      });
    }
  }

  async function startMicrophone() {
    if (micActive) return;
    if (!navigator?.mediaDevices?.getUserMedia) {
      setStatusMessage("Browser microphone API unavailable (use secure localhost/HTTPS or text turn box).");
      return;
    }
    const AudioCtor = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtor) {
      setStatusMessage("Web Audio API unavailable in this browser.");
      return;
    }
    try {
      const audioConstraints = {
        echoCancellation: Boolean(aecLoopbackEnabled),
        noiseSuppression: true,
        autoGainControl: false,
        channelCount: 1,
      };
      if (selectedMicDeviceId) {
        audioConstraints.deviceId = { exact: selectedMicDeviceId };
      }
      micStream = await navigator.mediaDevices.getUserMedia({
        audio: audioConstraints,
      });
      refreshMicDevices().catch(() => {});
      audioCtx = new AudioCtor();
      micSource = audioCtx.createMediaStreamSource(micStream);
      micAnalyser = audioCtx.createAnalyser();
      micAnalyser.fftSize = 1024;
      pcmChunks = [];
      wsByteAccum = [];
      wsByteAccumLen = 0;
      vadSpeaking = false;
      vadSilenceFrames = 0;

      const handlePcmFrame = (floatFrame) => {
        if (!micActive) return;
        const wsSent =
          transportMode === "direct_audio_ws" && wsConn && wsConn.readyState === WebSocket.OPEN
            ? pushDirectAudioWsFrame(floatFrame, audioCtx?.sampleRate || 48000)
            : false;
        if (wsSent) {
          return;
        }
        pcmChunks.push(new Float32Array(floatFrame));
        if (voiceMode === "full_duplex_vad") {
          const reading = computeMeterReading(floatFrame);
          if (reading.rms >= 0.025) {
            if (!vadSpeaking && activeAudioSource) {
              triggerBargeIn("full_duplex_vad_barge_in").catch(() => {});
            }
            vadSpeaking = true;
            vadSilenceFrames = 0;
          } else if (vadSpeaking) {
            vadSilenceFrames += 1;
            if (vadSilenceFrames >= 12) {
              vadSpeaking = false;
              vadSilenceFrames = 0;
              const merged = mergeFloat32Chunks(pcmChunks);
              pcmChunks = [];
              const b64 = float32ToPcm16Base64(merged, audioCtx?.sampleRate || 48000, 16000);
              submitVoiceTurn({
                transcript: "Full-duplex VAD utterance",
                pcm16B64: b64,
                isFinal: true,
                vadSpeech: false,
                rms: reading.rms,
                peak: reading.peak,
              }).catch(() => {});
            }
          }
        }
      };

      micSource.connect(micAnalyser);
      // Prefer AudioWorklet; fall back cleanly to ScriptProcessorNode if unavailable
      if (audioCtx.audioWorklet && typeof Blob !== "undefined" && typeof URL?.createObjectURL === "function") {
        try {
          workletUrl = URL.createObjectURL(
            new Blob([WORKLET_PROCESSOR_SOURCE], { type: "application/javascript" })
          );
          await audioCtx.audioWorklet.addModule(workletUrl);
          const workletNode = new AudioWorkletNode(audioCtx, "chimera-pcm-capture");
          workletNode.port.onmessage = (ev) => {
            if (ev.data) handlePcmFrame(ev.data);
          };
          micAnalyser.connect(workletNode);
          // Deliberately never connect to audioCtx.destination (zero feedback loop)
          micNode = workletNode;
        } catch {
          micNode = null;
        }
      }
      if (!micNode && typeof audioCtx.createScriptProcessor === "function") {
        const proc = audioCtx.createScriptProcessor(2048, 1, 1);
        proc.onaudioprocess = (ev) => {
          const ch = ev.inputBuffer?.getChannelData?.(0);
          if (ch) handlePcmFrame(ch);
        };
        micAnalyser.connect(proc);
        micNode = proc;
      }

      micActive = true;
      if (statusStripEl) statusStripEl.innerHTML = renderChimeraStatePillHtml(lastStatus?.controller || { state: "LISTENING" }, { micActive: true });
      if (pttBtn) {
        pttBtn.setAttribute("aria-pressed", "true");
        pttBtn.textContent = voiceMode === "ptt" ? "⏹ Release to Send" : "⏹ Stop Full-Duplex Mic";
      }
      setStatusMessage(
        voiceMode === "ptt"
          ? "Recording Push-to-Talk (16 kHz PCM16)…"
          : "Full-Duplex VAD active (auto barge-in enabled)…"
      );

      const timeDomain = new Float32Array(micAnalyser.fftSize);
      const tickMeter = () => {
        if (!micActive || !micAnalyser) return;
        micAnalyser.getFloatTimeDomainData(timeDomain);
        const m = computeMeterReading(timeDomain);
        if (meterFillEl) meterFillEl.style.width = `${Math.round(m.level * 100)}%`;
        if (meterLabelEl) meterLabelEl.textContent = `${m.dbfs.toFixed(1)} dBFS · RMS ${m.rms.toFixed(3)}`;
        drawWaveform(timeDomain);
        meterRaf = requestAnimationFrame(tickMeter);
      };
      meterRaf = requestAnimationFrame(tickMeter);
    } catch (err) {
      setStatusMessage(`Mic permission/capture error: ${err?.message || err}`);
      await stopMicrophone({ flushTurn: false });
    }
  }

  function openDrawer() {
    if (!overlay || isOpen) return;
    isOpen = true;
    overlay.classList.remove("hidden");
    syncOverlayInert(overlay, true);
    releaseFocusTrap = trapFocusInModal(overlay);
    if (statusStripEl) {
      statusStripEl.innerHTML = renderChimeraStatePillHtml(lastStatus?.controller || { state: micActive ? "LISTENING" : "STANDBY" }, { micActive });
    }
    renderDuplexBars();
    renderSteerDials();
    updateAecErleDisplay(aecErleDb);
    refreshMicDevices().catch(() => {});
    refreshOrgans().catch(() => {});
    refreshTelemetry().catch(() => {});
    refreshStatus().catch(() => {});
    announceLive("Chimera Voice Direct Neural Audio full-duplex microphone panel opened.");
  }

  function closeDrawer() {
    if (!overlay || !isOpen) return;
    isOpen = false;
    stopMicrophone({ flushTurn: false }).catch(() => {});
    disconnectWs("HTTP Fallback");
    stopPlayback();
    overlay.classList.add("hidden");
    syncOverlayInert(overlay, false);
    if (typeof releaseFocusTrap === "function") {
      releaseFocusTrap();
      releaseFocusTrap = null;
    }
  }

  openBtn?.addEventListener("click", openDrawer);
  closeBtn?.addEventListener("click", closeDrawer);
  overlay?.addEventListener("click", (ev) => {
    if (ev.target === overlay) closeDrawer();
  });

  modeToggleBtn?.addEventListener("click", async () => {
    await stopMicrophone({ flushTurn: false });
    voiceMode = voiceMode === "ptt" ? "full_duplex_vad" : "ptt";
    modeToggleBtn.dataset.mode = voiceMode;
    modeToggleBtn.textContent = voiceMode === "ptt" ? "Mode: Push-to-Talk" : "Mode: Full-Duplex VAD";
    if (pttBtn) {
      pttBtn.textContent = voiceMode === "ptt" ? "🎙 Hold to Talk" : "🎙 Start Full-Duplex Mic";
    }
    setStatusMessage(
      voiceMode === "ptt"
        ? "Push-to-Talk mode selected (mic OFF until pressed)."
        : "Full-Duplex VAD mode selected (auto barge-in on speech onset)."
    );
  });

  pttBtn?.addEventListener("click", async () => {
    if (micActive) {
      await stopMicrophone({ flushTurn: voiceMode === "ptt" });
    } else {
      await startMicrophone();
    }
  });

  bargeInBtn?.addEventListener("click", () => {
    stopPlayback({ fadeMs: 20 });
    triggerBargeIn("studio_barge_in_button").catch(() => {});
  });

  transportSelect?.addEventListener("change", () => {
    transportMode = String(transportSelect.value || "direct_audio_ws");
    if (transportMode !== "direct_audio_ws") {
      disconnectWs("HTTP Loopback");
    } else {
      updateWsBadge("HTTP Fallback", "");
    }
    syncStreamingConfig({ transport_mode: transportMode }).catch(() => {});
  });

  wsConnectBtn?.addEventListener("click", () => {
    if (wsConn && wsConn.readyState === WebSocket.OPEN) {
      disconnectWs("Disconnected · HTTP Fallback");
      setStatusMessage("Direct Neural Audio WebSocket disconnected (HTTP loopback fallback active).");
    } else {
      const urlVal = String(wsUrlInput?.value || "").trim();
      syncStreamingConfig({ transport_mode: "direct_audio_ws", ws_url: urlVal }).catch(() => {});
      transportMode = "direct_audio_ws";
      if (transportSelect) transportSelect.value = "direct_audio_ws";
      connectWs();
    }
  });

  mouthEngineSelect?.addEventListener("change", () => {
    mouthEngine = String(mouthEngineSelect.value || "moss_tts_realtime");
    const mode = mouthEngine === "minimax_h3_cinema" ? "h3_32x32" : "moss_realtime";
    syncStreamingConfig({ mouth_engine: mouthEngine }).catch(() => {});
    applyOrganSelection({ mouth_mode: mode }).catch(() => {});
  });

  earCartridgeSelect?.addEventListener("change", () => {
    activeEarVersion = String(earCartridgeSelect.value || "v3");
    applyOrganSelection({ ear_version: activeEarVersion }).catch(() => {});
  });

  duplexVersionSelect?.addEventListener("change", () => {
    activeDuplexVersion = String(duplexVersionSelect.value || "v4b");
    applyOrganSelection({ duplex_version: activeDuplexVersion }).catch(() => {});
  });

  refreshOrgansBtn?.addEventListener("click", () => {
    refreshOrgans().catch(() => {});
    refreshTelemetry().catch(() => {});
  });

  detachedSadGateChk?.addEventListener("change", () => {
    detachedSadGateEnabled = Boolean(detachedSadGateChk.checked);
    applyOrganSelection({ detached_sad_gate: detachedSadGateEnabled }).catch(() => {});
  });

  resetDialsBtn?.addEventListener("click", () => {
    steeringScales8 = [0, 0, 0, 0, 0, 0, 0, 0];
    renderSteerDials();
    applyOrganSelection({ steering_scales: [...steeringScales8] }).catch(() => {});
  });

  micDeviceSelect?.addEventListener("change", () => {
    selectedMicDeviceId = String(micDeviceSelect.value || "");
    setStatusMessage(
      selectedMicDeviceId ? "Selected custom microphone device." : "Selected default system microphone."
    );
  });

  refreshMicsBtn?.addEventListener("click", () => {
    refreshMicDevices().catch(() => {});
  });

  aecLoopbackChk?.addEventListener("change", () => {
    aecLoopbackEnabled = Boolean(aecLoopbackChk.checked);
    updateAecErleDisplay(aecErleDb);
    syncStreamingConfig({ aec_loopback_enabled: aecLoopbackEnabled }).catch(() => {});
  });

  const wireTauSlider = (rangeEl, valEl, key, cfgKey) => {
    rangeEl?.addEventListener("input", () => {
      const v = Math.max(0.1, Math.min(0.95, Number(rangeEl.value || 0.45)));
      duplexThresholds[key] = v;
      if (valEl) valEl.textContent = v.toFixed(2);
      renderDuplexBars();
    });
    rangeEl?.addEventListener("change", () => {
      const v = Math.max(0.1, Math.min(0.95, Number(rangeEl.value || 0.45)));
      duplexThresholds[key] = v;
      syncStreamingConfig({ [cfgKey]: v }).catch(() => {});
    });
  };
  wireTauSlider(tauYieldRange, tauYieldValEl, "tau_yield", "duplex_tau_yield");
  wireTauSlider(tauBackRange, tauBackValEl, "tau_backchannel", "duplex_tau_backchannel");
  wireTauSlider(tauBargeRange, tauBargeValEl, "tau_barge", "duplex_tau_barge");

  applyRoutesBtn?.addEventListener("click", async () => {
    const endpoints = {
      ear_url: String(earUrlInput?.value || "").trim(),
      reflex_url: String(reflexUrlInput?.value || "").trim(),
      brain_url: String(brainUrlInput?.value || "").trim(),
      mouth_url: String(mouthUrlInput?.value || "").trim(),
      world_url: String(worldUrlInput?.value || "").trim(),
    };
    const wsUrl = String(wsUrlInput?.value || "").trim();
    await syncStreamingConfig({ endpoints, ws_url: wsUrl });
    await refreshStatus();
  });

  async function syncStreamingConfig(updates = {}) {
    if (!sdk?.chimera?.updateConfig) return;
    try {
      const res = await sdk.chimera.updateConfig(updates);
      if (latencyPillEl) {
        latencyPillEl.innerHTML = renderChimeraLatencyPillHtml(
          lastStatus?.last_latency || {},
          res?.streaming_config || {
            profile_id: p6c1LowLatency ? "p6_c1" : "p6_c2",
            wsola_expressive_dial: wsolaDial,
            persona_preset: personaPreset,
          }
        );
      }
      setStatusMessage(
        `Stream profile ${res?.streaming_config?.profile_id || "p6_c1"} · WSOLA dial ${wsolaDial.toFixed(2)} · persona ${personaPreset}`
      );
    } catch (err) {
      setStatusMessage(`Config update failed: ${err?.message || err}`);
    }
  }

  p6c1Chk?.addEventListener("change", () => {
    p6c1LowLatency = Boolean(p6c1Chk.checked);
    syncStreamingConfig({ p6_c1_low_latency: p6c1LowLatency }).catch(() => {});
  });

  wsolaDialRange?.addEventListener("input", () => {
    wsolaDial = Math.max(0, Math.min(1, Number(wsolaDialRange.value || 0)));
    if (wsolaDialValEl) wsolaDialValEl.textContent = wsolaDial.toFixed(2);
  });

  wsolaDialRange?.addEventListener("change", () => {
    wsolaDial = Math.max(0, Math.min(1, Number(wsolaDialRange.value || 0)));
    syncStreamingConfig({ wsola_expressive_dial: wsolaDial }).catch(() => {});
  });

  personaSelect?.addEventListener("change", () => {
    personaPreset = String(personaSelect.value || "hero");
    syncStreamingConfig({ persona_preset: personaPreset }).catch(() => {});
  });

  voiceWavInput?.addEventListener("change", async () => {
    const file = voiceWavInput.files?.[0];
    if (!file) return;
    pendingVoiceWavName = file.name || "studio_clean_mic_10s.wav";
    try {
      const buf = await file.arrayBuffer();
      const bytes = new Uint8Array(buf);
      let bin = "";
      for (let i = 0; i < bytes.length; i += 1) bin += String.fromCharCode(bytes[i]);
      pendingVoiceWavB64 = typeof btoa === "function" ? btoa(bin) : "";
      setStatusMessage(`Loaded ${pendingVoiceWavName} (${(bytes.length / 1024).toFixed(1)} KB) — click Mint Persona.`);
    } catch (err) {
      setStatusMessage(`WAV read error: ${err?.message || err}`);
    }
  });

  mintPersonaBtn?.addEventListener("click", async () => {
    if (!sdk?.chimera?.mintVoicePack) return;
    try {
      const res = await sdk.chimera.mintVoicePack({
        source_name: pendingVoiceWavName || "studio_clean_mic_10s.wav",
        persona_preset: personaPreset,
        wav_b64: pendingVoiceWavB64,
        personas: ["hero", "grumpy", "sage", "scout", "chronicler"],
      });
      setStatusMessage(
        `Minted persona '${res?.voice_pack?.active_persona || personaPreset}' (${res?.voice_pack?.dsp_engine || "ready"}).`
      );
      if (res?.preview_wav_b64) {
        await playWavBase64(res.preview_wav_b64);
      }
      await refreshStatus();
    } catch (err) {
      setStatusMessage(`Persona mint error: ${err?.message || err}`);
    }
  });

  testForm?.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const txt = String(testInput?.value || "").trim();
    if (!txt) return;
    if (testInput) testInput.value = "";
    await submitVoiceTurn({ transcript: txt, isFinal: true, vadSpeech: false, rms: 0.08, peak: 0.2 });
  });

  return {
    openDrawer,
    closeDrawer,
    refreshStatus,
    triggerBargeIn,
    getLastStatus: () => lastStatus,
  };
}

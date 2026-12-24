/**
 * KVDeck Studio v2 — Audio DSP, Echo Guard, Epoch-Safe WS Receiver & Mic PCM16 Streamer
 */
import { createAdaptiveAec } from "./adaptive_aec.js";
import { getHumanToken } from "./api_client.js";

export const SOFT_LIMIT_CEILING = 0.89;
export const DEFAULT_ECHO_TAIL_MS = 180;
export const DBFS_FLOOR = -54;

const PLAYBACK_HEAD_START_S = 0.15;

export function softLimitSample(sample, ceiling = SOFT_LIMIT_CEILING) {
  const x = Number.isFinite(sample) ? Number(sample) : 0;
  const c = Math.max(0.1, Math.min(0.99, Number(ceiling) || SOFT_LIMIT_CEILING));
  return c * Math.tanh(x / c);
}

export function linearRmsToDbfs(rms, floorDb = DBFS_FLOOR) {
  const safeRms = Math.max(0, Number.isFinite(rms) ? Number(rms) : 0);
  const floor = Math.min(-1, Number(floorDb) || DBFS_FLOOR);
  const rawDb = 20 * Math.log10(safeRms + 1e-6);
  const dbfs = Math.max(floor, Math.min(0, rawDb));
  const normalized = Math.max(0, Math.min(1, (dbfs - floor) / (0 - floor)));
  return { dbfs, normalized, floorDb: floor };
}

export function evaluateEchoGuard({
  mode = "full_duplex_aec",
  micRms = 0,
  speakerActive = false,
  speakerRms = 0,
  nowMs = 0,
  lastSpeakerActiveMs = -Infinity,
  echoTailMs = DEFAULT_ECHO_TAIL_MS,
  pttPressed = false,
  baseThreshold = 0.025,
  doubleTalkRatio = 1.8,
} = {}) {
  const effMode =
    mode === "half_duplex_mute" || mode === "half_duplex_duck" || mode === "push_to_talk"
      ? mode
      : "full_duplex_aec";
  const mRms = Math.max(0, Number(micRms) || 0);
  const sRms = Math.max(0, Number(speakerRms) || 0);
  const tailMs = Math.max(0, Number(echoTailMs) || DEFAULT_ECHO_TAIL_MS);
  const inEchoTail =
    !speakerActive &&
    Number.isFinite(lastSpeakerActiveMs) &&
    nowMs >= lastSpeakerActiveMs &&
    nowMs - lastSpeakerActiveMs <= tailMs;
  const speakerGuardActive = Boolean(speakerActive || inEchoTail);

  if (effMode === "push_to_talk") {
    const active = Boolean(pttPressed);
    return {
      mode: effMode,
      transmit: active,
      triggerBargeIn: Boolean(active && speakerGuardActive),
      suppressedBleed: false,
      speakerGuardActive,
      inEchoTail,
      effectiveThreshold: 0,
      reason: active ? "ptt_active" : "ptt_released",
    };
  }

  if (effMode === "half_duplex_mute" || effMode === "half_duplex_duck") {
    return {
      mode: effMode,
      transmit: !speakerGuardActive,
      triggerBargeIn: false,
      suppressedBleed: speakerGuardActive,
      speakerGuardActive,
      inEchoTail,
      effectiveThreshold: speakerGuardActive ? 1.0 : baseThreshold,
      reason: speakerActive
        ? "half_duplex_speaker_active"
        : inEchoTail
          ? "half_duplex_echo_tail"
          : "half_duplex_open",
    };
  }

  let effectiveThreshold = baseThreshold;
  if (speakerActive) {
    effectiveThreshold = Math.max(baseThreshold * 2.5, sRms * doubleTalkRatio, 0.075);
  } else if (inEchoTail) {
    effectiveThreshold = Math.max(baseThreshold * 2.0, sRms * 1.2, 0.055);
  }
  if (speakerGuardActive) {
    const isDoubleTalk = mRms >= effectiveThreshold;
    return {
      mode: effMode,
      transmit: isDoubleTalk,
      triggerBargeIn: isDoubleTalk,
      suppressedBleed: !isDoubleTalk,
      speakerGuardActive,
      inEchoTail,
      effectiveThreshold,
      reason: isDoubleTalk
        ? "full_duplex_double_talk"
        : speakerActive
          ? "full_duplex_bleed_suppressed"
          : "full_duplex_echo_tail_suppressed",
    };
  }
  return {
    mode: effMode,
    transmit: true,
    triggerBargeIn: false,
    suppressedBleed: false,
    speakerGuardActive: false,
    inEchoTail: false,
    effectiveThreshold,
    reason: "full_duplex_open",
  };
}

export function createEpochSafeAudioReceiver({
  defaultSampleRate = 24000,
  echoTailMs = DEFAULT_ECHO_TAIL_MS,
  enableSpeakerOutput = false,
  adaptiveAec = undefined,
  takeRecorder = null,
  character = null,
  onPlaybackLeft = () => {},
  onPlayPcm = () => {},
  onStopPlayback = () => {},
} = {}) {
  const aec = adaptiveAec === false ? null : adaptiveAec || createAdaptiveAec();
  let activeSessionId = null;
  let activeEpoch = 0;
  let minAcceptedEpoch = 0;
  let interrupted = false;
  let pendingMeta = null;
  let playedChunks = 0;
  let droppedChunks = 0;
  let latestProviderReceipt = null;

  let speakerCtx = null;
  let speakerCompressor = null;
  let speakerMeter = null;
  let meterBuf = null;
  let speakerMediaDest = null;
  let speakerAudioEl = null;
  let aec3ReferenceRouted = false;
  let speakerUnlocked = false;
  let nextPlayTime = 0;
  let replaying = false;
  let preview = null;
  const activeSources = new Set();
  let speakerRms = 0;
  let speakerEndMs = 0;
  let lastSpeakerActiveMs = -Infinity;

  function computeRms(float32) {
    if (!float32 || !float32.length) return 0;
    let sumSq = 0;
    for (let i = 0; i < float32.length; i += 1) {
      sumSq += float32[i] * float32[i];
    }
    return Math.min(1, Math.sqrt(sumSq / float32.length));
  }

  function ensureSpeakerChain(_sampleRate) {
    if (speakerCtx) return speakerCtx;
    if (typeof window === "undefined") return null;
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return null;
    try {
      speakerCtx = new AC();
    } catch {
      speakerCtx = new AC({ sampleRate: _sampleRate || defaultSampleRate });
    }
    if (typeof speakerCtx.createDynamicsCompressor === "function") {
      speakerCompressor = speakerCtx.createDynamicsCompressor();
      speakerCompressor.threshold.value = -14;
      speakerCompressor.knee.value = 12;
      speakerCompressor.ratio.value = 8;
      speakerCompressor.attack.value = 0.003;
      speakerCompressor.release.value = 0.15;
      speakerCompressor.connect(speakerCtx.destination);
    }
    if (typeof speakerCtx.createAnalyser === "function") {
      speakerMeter = speakerCtx.createAnalyser();
      speakerMeter.fftSize = 1024;
      speakerMeter.smoothingTimeConstant = 0;
      meterBuf = new Float32Array(speakerMeter.fftSize);
      speakerCompressor?.connect(speakerMeter);
    }
    if (takeRecorder && speakerCompressor) takeRecorder.attach(speakerCtx, speakerCompressor).catch(() => {});
    aec3ReferenceRouted = false;
    return speakerCtx;
  }

  function playToSpeaker(samples, sampleRate, epoch = activeEpoch) {
    if (!samples.length) return;
    const nowMs = Date.now();
    const chunkMs = (samples.length / Math.max(1, sampleRate)) * 1000;
    speakerRms = computeRms(samples);
    speakerEndMs = Math.max(nowMs, speakerEndMs) + chunkMs;
    lastSpeakerActiveMs = speakerEndMs;
    aec?.pushFarEnd(samples, sampleRate);

    if (!enableSpeakerOutput) return;
    try {
      const ctx = ensureSpeakerChain(sampleRate);
      if (!ctx) return;
      if (ctx.state === "suspended") ctx.resume().catch(() => {});
      const buf = ctx.createBuffer(1, samples.length, sampleRate);
      buf.getChannelData(0).set(samples);
      const src = ctx.createBufferSource();
      src.buffer = buf;
      const targetNode = speakerCompressor || ctx.destination;
      src.connect(targetNode);
      // When starting, or after running dry, wait a moment so a late piece does not cause a stutter.
      const ranDry = nextPlayTime <= ctx.currentTime;
      const startAt = ranDry ? ctx.currentTime + PLAYBACK_HEAD_START_S : nextPlayTime;
      if (!replaying) takeRecorder?.piece({ sessionId: activeSessionId, epoch, startAt, seconds: buf.duration, ranDry });
      activeSources.add(src);
      src.onended = () => {
        activeSources.delete(src);
        if (activeSources.size === 0) {
          lastSpeakerActiveMs = Date.now();
          speakerRms = 0;
          takeRecorder?.idle();
        }
      };
      src.start(startAt);
      nextPlayTime = startAt + buf.duration;
      character?.scheduled?.({ inMs: Math.max(0, (startAt - ctx.currentTime) * 1000), samples: samples.length, sampleRate });
      onPlaybackLeft(Math.round((nextPlayTime - ctx.currentTime) * 1000), epoch);
    } catch {
      // Fallback cleanly in headless environments
    }
  }

  /** The character keeps back the last few hundredths of a second until it knows the reply is over. */
  function finishCharacter() {
    const tail = character?.finish();
    if (tail?.samples.length && !interrupted) playToSpeaker(tail.samples, tail.sampleRate, tail.epoch);
  }

  /**
   * Say the last reply again, made a little ahead of the ear so a moving slider is heard within a fraction of a
   * second. Asked again while it plays, it carries on and then says the line once more from the start.
   */
  function replayLast() {
    const last = character?.last();
    if (!last || character.busy()) return false; // never cut off a reply that is still arriving
    if (preview) { preview.again = true; return true; }
    flushSpeakerOutput();
    preview = { pieces: character.perform(last), again: false, timer: 0 };
    onPlayPcm(new Float32Array(1), { sampleRate: last.sampleRate, epoch: activeEpoch, sessionId: activeSessionId });
    pumpPreview(last);
    return true;
  }
  function pumpPreview(last) {
    const mine = preview;
    const ahead = () => (speakerCtx ? nextPlayTime - speakerCtx.currentTime : 0);
    replaying = true;
    while (ahead() < 0.18) {
      const { value, done } = mine.pieces.next();
      if (done) {
        if (!mine.again) { preview = null; break; }
        mine.again = false;
        mine.pieces = character.perform(last);
      } else if (value.length) playToSpeaker(value, last.sampleRate, activeEpoch);
      if (!speakerCtx) break;
    }
    replaying = false;
    // The speaker has no "nearly empty" event, so look again well before the 180 ms run out.
    if (preview === mine) mine.timer = setTimeout(() => pumpPreview(last), 50);
  }
  function stopPreview() {
    if (preview) clearTimeout(preview.timer);
    preview = null;
  }

  function flushSpeakerOutput() {
    stopPreview();
    takeRecorder?.finish("interrupted");
    character?.stop();
    for (const src of activeSources) {
      try {
        src.stop();
        src.disconnect();
      } catch {
        // ignore
      }
    }
    activeSources.clear();
    if (speakerCtx) nextPlayTime = speakerCtx.currentTime;
    const nowMs = Date.now();
    if (speakerEndMs > nowMs || speakerRms > 0) {
      lastSpeakerActiveMs = nowMs;
    }
    speakerEndMs = 0;
    speakerRms = 0;
    aec?.flushFarEnd();
  }

  function disposeSpeakerOutput() {
    flushSpeakerOutput();
    if (speakerAudioEl) {
      try {
        speakerAudioEl.pause?.();
        speakerAudioEl.srcObject = null;
        speakerAudioEl.remove?.();
      } catch {
        // ignore
      }
      speakerAudioEl = null;
    }
    speakerMediaDest = null;
    speakerCompressor = null;
    speakerMeter = null;
    aec3ReferenceRouted = false;
    if (speakerCtx) {
      try {
        speakerCtx.close();
      } catch {
        // ignore
      }
      speakerCtx = null;
    }
  }

  function pcm16ToFloat32(buffer) {
    const view =
      buffer instanceof ArrayBuffer
        ? new DataView(buffer)
        : new DataView(buffer.buffer, buffer.byteOffset, buffer.byteLength);
    const n = Math.floor(view.byteLength / 2);
    const out = new Float32Array(n);
    for (let i = 0; i < n; i += 1) {
      out[i] = view.getInt16(i * 2, true) / 32768;
    }
    return out;
  }

  function unlockSpeaker() {
    if (!enableSpeakerOutput) {
      return { unlocked: false, state: "disabled", aec3ReferenceRouted };
    }
    const ctx = ensureSpeakerChain(defaultSampleRate);
    if (!ctx) {
      return { unlocked: false, state: "headless", aec3ReferenceRouted: false };
    }
    try {
      if (typeof ctx.resume === "function") ctx.resume().catch(() => {});
      if (speakerAudioEl && typeof speakerAudioEl.play === "function") {
        speakerAudioEl.play().catch(() => {});
      }
      speakerUnlocked = true;
      return { unlocked: true, state: String(ctx.state || "running"), aec3ReferenceRouted };
    } catch {
      return { unlocked: false, state: "error", aec3ReferenceRouted };
    }
  }

  function playBase64Pcm16(b64, sampleRate = defaultSampleRate) {
    if (!b64 || typeof atob !== "function") return { accepted: false, reason: "empty_b64" };
    const bin = atob(String(b64));
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i += 1) bytes[i] = bin.charCodeAt(i);
    const pcm = pcm16ToFloat32(bytes.buffer);
    if (!pcm.length) return { accepted: false, reason: "empty_pcm" };
    playedChunks += 1;
    const sr = Number(sampleRate) > 0 ? Math.trunc(sampleRate) : defaultSampleRate;
    playToSpeaker(pcm, sr);
    onPlayPcm(pcm, { sampleRate: sr, epoch: activeEpoch, sessionId: activeSessionId });
    return { accepted: true, samplesCount: pcm.length, epoch: activeEpoch };
  }

  /** Loudness of what is coming out of the speaker right now, 0 to 1. Drives the character's mouth. */
  function getOutputLevel() {
    if (!speakerMeter || activeSources.size === 0) return 0;
    speakerMeter.getFloatTimeDomainData(meterBuf);
    return Math.min(1, computeRms(meterBuf) * 5);
  }

  function getSpeakerState(nowMs = Date.now()) {
    const speakerActive = activeSources.size > 0 || nowMs < speakerEndMs;
    const inEchoTail =
      !speakerActive &&
      Number.isFinite(lastSpeakerActiveMs) &&
      nowMs >= lastSpeakerActiveMs &&
      nowMs - lastSpeakerActiveMs <= echoTailMs;
    return {
      speakerActive,
      speakerRms: speakerActive ? speakerRms : 0,
      lastSpeakerActiveMs,
      inEchoTail,
      echoTailMs,
      aec3ReferenceRouted,
    };
  }

  return {
    getOutputLevel,
    handleJson(msg) {
      if (!msg || typeof msg !== "object") return;
      const t = String(msg.type || "");
      if (msg.provider_receipt && typeof msg.provider_receipt === "object") {
        latestProviderReceipt = msg.provider_receipt;
      }
      if (t === "turn_complete" || t === "test_mouth_ack") finishCharacter();
      if (t === "session_ready" || t === "config_ack") {
        if (msg.session_id) activeSessionId = String(msg.session_id);
        if (typeof msg.epoch === "number") activeEpoch = Math.max(activeEpoch, Math.trunc(msg.epoch));
        interrupted = false;
      } else if (t === "speak_chunk") {
        const evEpoch = typeof msg.epoch === "number" ? Math.trunc(msg.epoch) : activeEpoch;
        if (evEpoch >= minAcceptedEpoch) {
          activeEpoch = Math.max(activeEpoch, evEpoch);
          interrupted = false;
        }
        if (msg.is_calibration_greeting === true) {
          aec?.setCalibrationGreetingActive(true);
        }
        pendingMeta = {
          sessionId: msg.session_id ? String(msg.session_id) : activeSessionId,
          epoch: evEpoch,
          sampleRate: Number(msg.sample_rate) > 0 ? Math.trunc(msg.sample_rate) : defaultSampleRate,
          isCalibrationGreeting: Boolean(msg.is_calibration_greeting),
        };
      } else if (t === "brain_text_delta" || t === "brain_reply") {
        if (msg.is_calibration_greeting === true) {
          aec?.setCalibrationGreetingActive(true);
        }
      } else if (t === "voice_greeting_ack") {
        finishCharacter();
        aec?.setCalibrationGreetingActive(false);
      } else if (t === "thinking" && !msg.is_calibration_greeting) {
        aec?.setCalibrationGreetingActive(false);
      } else if (t === "barge_in_flush" || msg.yield_decision === "<BARGE_IN_FLUSH>") {
        const evEpoch = typeof msg.epoch === "number" ? Math.trunc(msg.epoch) : activeEpoch + 1;
        // The server numbers its next reply evEpoch + 1. Counting our own step as well dropped that whole reply.
        activeEpoch = Math.max(activeEpoch, evEpoch);
        minAcceptedEpoch = Math.max(minAcceptedEpoch, activeEpoch + 1);
        interrupted = true;
        pendingMeta = null;
        aec?.setCalibrationGreetingActive(false);
        flushSpeakerOutput();
        onStopPlayback({ epoch: activeEpoch, sessionId: activeSessionId });
      }
    },

    handleBinary(rawBuffer, explicitMeta = null) {
      const meta = explicitMeta || pendingMeta || {
        sessionId: activeSessionId,
        epoch: activeEpoch,
        sampleRate: defaultSampleRate,
      };
      if (!explicitMeta) pendingMeta = null;
      const sid = meta.sessionId || activeSessionId;
      const ep = typeof meta.epoch === "number" ? Math.trunc(meta.epoch) : activeEpoch;
      if (activeSessionId && sid && sid !== activeSessionId) {
        droppedChunks += 1;
        return { accepted: false, reason: "foreign_session" };
      }
      if (ep < minAcceptedEpoch || (interrupted && ep <= activeEpoch)) {
        droppedChunks += 1;
        return { accepted: false, reason: "stale_epoch" };
      }
      const pcm = pcm16ToFloat32(rawBuffer);
      if (!pcm.length) return { accepted: false, reason: "empty_pcm" };
      playedChunks += 1;
      const sr = meta.sampleRate || defaultSampleRate;
      stopPreview();
      playToSpeaker(character ? character.process(pcm, { sampleRate: sr, epoch: ep }) : pcm, sr, ep);
      onPlayPcm(pcm, { sampleRate: sr, epoch: ep, sessionId: activeSessionId });
      return { accepted: true, samplesCount: pcm.length, epoch: ep };
    },

    buildBargeIn(reason = "studio_v2_barge_in") {
      activeEpoch += 1;
      minAcceptedEpoch = Math.max(minAcceptedEpoch, activeEpoch + 1);
      interrupted = true;
      pendingMeta = null;
      flushSpeakerOutput();
      onStopPlayback({ epoch: activeEpoch, sessionId: activeSessionId });
      return {
        type: "barge_in",
        session_id: activeSessionId || undefined,
        epoch: activeEpoch,
        reason,
      };
    },

    flushSpeakerOutput,
    replayLast,
    disposeSpeakerOutput,
    unlockSpeaker,
    playBase64Pcm16,
    getSpeakerState,
    getAec: () => aec,
    processMicFrame(pcmFloat32) {
      if (!aec) {
        return {
          residual: pcmFloat32 ? Float32Array.from(pcmFloat32) : new Float32Array(0),
          doubleTalk: false,
          farEndActive: false,
          locked: false,
          delayMs: 0,
          nccPeak: 0,
          psr: 0,
          erleDb: 0,
          calibratedByGreeting: false,
          corrYX: 0,
          corrEX: 0,
          weightsFrozen: false,
        };
      }
      return aec.processMicFrame(pcmFloat32);
    },

    getSnapshot() {
      const aecTelemetry = aec
        ? aec.getTelemetry()
        : {
            locked: false,
            delayMs: 0,
            delaySamples: 0,
            nccPeak: 0,
            psr: 0,
            erleDb: 0,
            doubleTalk: false,
            calibratedByGreeting: false,
            calibrating: false,
            farEndActive: false,
          };
      return {
        activeSessionId,
        activeEpoch,
        minAcceptedEpoch,
        interrupted,
        playedChunks,
        droppedChunks,
        speakerUnlocked,
        latestProviderReceipt,
        ...getSpeakerState(),
        ...aecTelemetry,
        aec: aecTelemetry,
      };
    },
  };
}

export function connectDirectAudioWs({ cockpitClient = "", onJson = () => {}, onBinary = () => {}, onStatus = () => {} } = {}) {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const token = getHumanToken();
  const query = new URLSearchParams();
  if (token) query.set("token", token);
  if (cockpitClient) query.set("cockpit_client", cockpitClient);
  const q = query.size ? "?" + query : "";
  const ws = new WebSocket(`${proto}//${window.location.host}/ws/studio/chimera/direct_audio${q}`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => onStatus("open");
  ws.onclose = () => onStatus("closed");
  ws.onerror = () => onStatus("error");
  ws.onmessage = (ev) => {
    if (typeof ev.data === "string") {
      try {
        onJson(JSON.parse(ev.data));
      } catch {
        // ignore malformed text frame
      }
    } else if (ev.data instanceof ArrayBuffer) {
      onBinary(ev.data);
    }
  };
  return ws;
}

export function float32ToPcm16Bytes(float32) {
  if (!float32 || !float32.length) return new Uint8Array(0);
  const bytes = new Uint8Array(float32.length * 2);
  const view = new DataView(bytes.buffer);
  for (let i = 0; i < float32.length; i += 1) {
    const limited = softLimitSample(float32[i], SOFT_LIMIT_CEILING);
    const int16 = limited < 0 ? Math.round(limited * 32768) : Math.round(limited * 32767);
    view.setInt16(i * 2, Math.max(-32768, Math.min(32767, int16)), true);
  }
  return bytes;
}

export function resampleFloat32ToPcm16(float32, inputSampleRate = 48000, targetSampleRate = 16000) {
  if (!float32 || !float32.length) {
    return { bytes: new Uint8Array(0), pcmFloat32: new Float32Array(0), rms: 0, ...linearRmsToDbfs(0) };
  }
  const inRate = Math.max(1, Number(inputSampleRate) || targetSampleRate);
  const outRate = Math.max(1, Number(targetSampleRate) || 16000);
  const ratio = inRate / outRate;
  const outLen = Math.max(1, Math.floor(float32.length / ratio));
  const pcmFloat32 = new Float32Array(outLen);
  const bytes = new Uint8Array(outLen * 2);
  const view = new DataView(bytes.buffer);
  let sumSq = 0;

  // Anti-aliased Hann-windowed sinc FIR when downsampling (prevents 8-24 kHz sibilant/fan foldback!)
  const useAntiAlias = ratio > 1.05 && float32.length >= 8;
  const fc = useAntiAlias ? 0.45 / ratio : 0.5;
  const halfTaps = useAntiAlias ? Math.min(16, Math.max(4, Math.ceil(2.5 * ratio))) : 0;

  for (let i = 0; i < outLen; i += 1) {
    const srcIdx = i * ratio;
    let sample = 0;
    if (useAntiAlias) {
      const center = Math.round(srcIdx);
      const lo = Math.max(0, center - halfTaps);
      const hi = Math.min(float32.length - 1, center + halfTaps);
      let acc = 0;
      let wSum = 0;
      const winSpan = halfTaps + 1;
      for (let k = lo; k <= hi; k += 1) {
        const dx = k - srcIdx;
        const win = 0.5 * (1 + Math.cos((Math.PI * Math.max(-winSpan, Math.min(winSpan, dx))) / winSpan));
        const arg = 2 * Math.PI * fc * dx;
        const sinc = Math.abs(arg) < 1e-6 ? 2 * fc : Math.sin(arg) / (Math.PI * dx);
        const w = sinc * win;
        acc += float32[k] * w;
        wSum += w;
      }
      sample = wSum > 1e-9 ? acc / wSum : float32[Math.min(float32.length - 1, Math.floor(srcIdx))];
    } else {
      const idx0 = Math.min(float32.length - 1, Math.floor(srcIdx));
      const idx1 = Math.min(float32.length - 1, idx0 + 1);
      const frac = srcIdx - idx0;
      sample = float32[idx0] * (1 - frac) + float32[idx1] * frac;
    }
    pcmFloat32[i] = sample;
    const limited = softLimitSample(sample, SOFT_LIMIT_CEILING);
    sumSq += limited * limited;
    const int16 = limited < 0 ? Math.round(limited * 32768) : Math.round(limited * 32767);
    view.setInt16(i * 2, Math.max(-32768, Math.min(32767, int16)), true);
  }
  const rms = Math.min(1, Math.sqrt(sumSq / outLen));
  return { bytes, pcmFloat32, rms, ...linearRmsToDbfs(rms) };
}

export function createMicPcm16Streamer({
  targetSampleRate = 16000,
  frameMs = 20,
  onFrame = () => {},
  onLevel = () => {},
  onError = () => {},
} = {}) {
  const frameSamples = Math.max(1, Math.round((targetSampleRate * frameMs) / 1000));
  const frameBytes = frameSamples * 2;
  let running = false;
  let frameSeq = 0;
  let pendingFloats = [];
  let pendingSamples = 0;
  let mediaStream = null;
  let audioCtx = null;
  let sourceNode = null;
  let compressorNode = null;
  let procNode = null;
  let muteGain = null;

  function flushFrames(rms, dbfsInfo) {
    while (pendingSamples >= frameSamples) {
      const merged = new Float32Array(pendingSamples);
      let off = 0;
      for (const c of pendingFloats) {
        merged.set(c, off);
        off += c.length;
      }
      const frameFloat = merged.slice(0, frameSamples);
      const rem = merged.slice(frameSamples);
      pendingFloats = rem.length ? [rem] : [];
      pendingSamples = rem.length;
      const frame = float32ToPcm16Bytes(frameFloat);
      frameSeq += 1;
      onFrame(frame, {
        frameSeq,
        sampleRate: targetSampleRate,
        frameMs,
        byteLength: frame.byteLength,
        pcmFloat32: frameFloat,
        rms,
        dbfs: dbfsInfo.dbfs,
        normalizedLevel: dbfsInfo.normalized,
      });
    }
  }

  function pushFloat32Samples(float32, inputSampleRate = 48000) {
    const { pcmFloat32, rms, dbfs, normalized, floorDb } = resampleFloat32ToPcm16(
      float32,
      inputSampleRate,
      targetSampleRate,
    );
    const dbfsInfo = { dbfs, normalized, floorDb };
    onLevel(rms, dbfsInfo);
    if (!pcmFloat32.length) return 0;
    pendingFloats.push(pcmFloat32);
    pendingSamples += pcmFloat32.length;
    const before = frameSeq;
    flushFrames(rms, dbfsInfo);
    return frameSeq - before;
  }

  async function start() {
    if (running) return;
    if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
      const err = new Error("Browser microphone API (navigator.mediaDevices.getUserMedia) unavailable");
      onError(err);
      throw err;
    }
    try {
      // Raw un-gated studio microphone capture: Firefox's browser-level WebRTC
      // noiseSuppression/echoCancellation/autoGainControl aggressively zero-mutes
      // the first 1.0-1.5s of speech (-45 dBFS / 0.0 digital holes) right after playback.
      // Our own adaptive_aec.js + Push-to-Talk + RMS norm of the ear server handle echo & gain cleanly.
      mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      });
      const AC = window.AudioContext || window.webkitAudioContext;
      audioCtx = new AC();
      if (audioCtx.state === "suspended") await audioCtx.resume();
      sourceNode = audioCtx.createMediaStreamSource(mediaStream);
      // Keep mic signal natural (no heavy -18 dB / 6:1 compressor pumping room hum into MOSS-Audio;
      // softLimitSample protects peaks cleanly at -1 dBFS while the ear server normalizes active-speech RMS).
      compressorNode = null;
      procNode = audioCtx.createScriptProcessor(2048, 1, 1);
      muteGain = audioCtx.createGain();
      muteGain.gain.value = 0;
      procNode.onaudioprocess = (ev) => {
        if (!running) return;
        const input = ev.inputBuffer.getChannelData(0);
        pushFloat32Samples(input, audioCtx.sampleRate || 48000);
      };
      if (compressorNode) {
        sourceNode.connect(compressorNode);
        compressorNode.connect(procNode);
      } else {
        sourceNode.connect(procNode);
      }
      procNode.connect(muteGain);
      muteGain.connect(audioCtx.destination);
      running = true;
    } catch (err) {
      stop();
      onError(err);
      throw err;
    }
  }

  function stop() {
    running = false;
    pendingFloats = [];
    pendingSamples = 0;
    try {
      if (procNode) {
        procNode.onaudioprocess = null;
        procNode.disconnect();
      }
      if (compressorNode) compressorNode.disconnect();
      if (sourceNode) sourceNode.disconnect();
      if (muteGain) muteGain.disconnect();
    } catch {
      // ignore
    }
    procNode = null;
    compressorNode = null;
    sourceNode = null;
    muteGain = null;
    if (mediaStream) {
      for (const track of mediaStream.getTracks()) {
        try {
          track.stop();
        } catch {
          // ignore
        }
      }
      mediaStream = null;
    }
    if (audioCtx) {
      try {
        audioCtx.close();
      } catch {
        // ignore
      }
      audioCtx = null;
    }
    onLevel(0, linearRmsToDbfs(0));
  }

  return {
    start,
    stop,
    pushFloat32Samples,
    isRunning: () => running,
    getStats: () => ({
      running,
      frameSeq,
      frameBytes,
      targetSampleRate,
      frameMs,
      pendingBytes: pendingSamples * 2,
    }),
  };
}

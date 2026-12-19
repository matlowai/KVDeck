/**
 * KVDeck Studio v2 — Zero-Dependency Portable Headless API Client
 *
 * Targets the Codex Astra 6.3 Unified Portable Headless API (`93dfffb+`):
 *   - GET  /api/studio/capabilities          (kvdeck.capabilities.v1)
 *   - GET  /api/studio/config/effective      (kvdeck.config.effective.v1)
 *   - GET  /api/studio/events/replay         (kvdeck.events.replay.v1)
 *   - GET  /api/studio/events                (SSE unified kvdeck.event.v1 stream)
 *   - GET  /api/studio/core/layers?format=canonical (kvdeck.kvcore.4layer.v1)
 *   - PUT  /api/studio/core/layers
 *   - POST /api/studio/core/save
 *   - GET  /api/studio/core/list_presets
 *   - POST /api/studio/workspace/soul
 *   - POST /api/studio/chat                  (SSE stream_chat)
 *   - POST /api/studio/compare/run           (kvdeck.compare.result.v1)
 *   - GET  /api/studio/state, /api/studio/files, /api/studio/kv/*
 *   - GET  /api/studio/chimera/status, POST /api/studio/chimera/barge_in
 *   - WS   /ws/studio/chimera/direct_audio   (epoch-safe 24 kHz PCM16 receive)
 */

export const DEFAULT_MAX_TOKENS = 262144;
export const MIN_THINKING_MAX_TOKENS = 65536;

export function getHumanToken() {
  if (typeof window !== "undefined" && typeof window.__STUDIO_HUMAN_TOKEN__ === "string") {
    return window.__STUDIO_HUMAN_TOKEN__;
  }
  return "";
}

function buildHeaders(hasJsonBody = false) {
  const headers = {};
  const token = getHumanToken();
  if (token) {
    headers["X-Studio-Human-Token"] = token;
  }
  if (hasJsonBody) {
    headers["Content-Type"] = "application/json";
  }
  return headers;
}

async function requestJson(path, { method = "GET", body = undefined } = {}) {
  const hasBody = body !== undefined;
  const resp = await fetch(path, {
    method,
    headers: buildHeaders(hasBody),
    body: hasBody ? JSON.stringify(body) : undefined,
    cache: "no-store",
  });
  const text = await resp.text();
  let parsed = {};
  if (text.trim()) {
    try {
      parsed = JSON.parse(text);
    } catch {
      parsed = { raw: text };
    }
  }
  if (!resp.ok) {
    const msg = parsed?.error || `HTTP ${resp.status} on ${method} ${path}`;
    const err = new Error(msg);
    err.status = resp.status;
    err.payload = parsed;
    throw err;
  }
  return parsed;
}

export const api = {
  getCapabilities() {
    return requestJson("/api/studio/capabilities");
  },

  getState() {
    return requestJson("/api/studio/state");
  },

  getEffectiveConfig({ sessionId = null, maxTokens = null, contextMode = null, promptTokens = 0 } = {}) {
    const params = new URLSearchParams();
    if (sessionId) params.set("session_id", String(sessionId));
    if (maxTokens !== null && maxTokens !== undefined) params.set("max_tokens", String(maxTokens));
    if (contextMode) params.set("context_mode", String(contextMode));
    if (promptTokens > 0) params.set("prompt_tokens", String(promptTokens));
    const q = params.toString();
    return requestJson(`/api/studio/config/effective${q ? `?${q}` : ""}`);
  },

  replayEvents({ afterCursor = 0, sessionId = null, limit = 128 } = {}) {
    const params = new URLSearchParams({
      after_cursor: String(Math.max(0, Number(afterCursor) || 0)),
      limit: String(Math.max(1, Math.min(512, Number(limit) || 128))),
    });
    if (sessionId) params.set("session_id", String(sessionId));
    return requestJson(`/api/studio/events/replay?${params.toString()}`);
  },

  getCanonicalCoreLayers() {
    return requestJson("/api/studio/core/layers?format=canonical");
  },

  editCoreLayer(payload) {
    return requestJson("/api/studio/core/layers", { method: "PUT", body: payload });
  },

  saveCoreBundle(payload = {}) {
    return requestJson("/api/studio/core/save", { method: "POST", body: payload });
  },

  listCorePresets() {
    return requestJson("/api/studio/core/list_presets");
  },

  swapWorkspaceSoul(payload) {
    return requestJson("/api/studio/workspace/soul", { method: "POST", body: payload });
  },

  listFiles(prefix = "") {
    const q = prefix ? `?prefix=${encodeURIComponent(prefix)}` : "";
    return requestJson(`/api/studio/files${q}`);
  },

  mountFile(path, tier = "T1") {
    return requestJson("/api/studio/kv/mount", { method: "POST", body: { path, tier } });
  },

  evictBrick(brickId) {
    return requestJson("/api/studio/kv/evict", { method: "POST", body: { brick_id: brickId } });
  },

  pinBrick(brickId, pinned = true) {
    return requestJson("/api/studio/kv/pin", { method: "POST", body: { brick_id: brickId, pinned } });
  },

  syncKv() {
    return requestJson("/api/studio/kv/sync", { method: "POST", body: {} });
  },

  runMatchedCompare({
    message,
    mountFiles = [],
    maxTokens = DEFAULT_MAX_TOKENS,
    executionMode = "sequential",
    counterbalance = false,
  }) {
    const effectiveMax = Math.max(MIN_THINKING_MAX_TOKENS, Number(maxTokens) || DEFAULT_MAX_TOKENS);
    return requestJson("/api/studio/compare/run", {
      method: "POST",
      body: {
        message,
        mount_files: mountFiles.length ? mountFiles : undefined,
        max_tokens: effectiveMax,
        execution_mode: executionMode,
        counterbalance: Boolean(counterbalance),
      },
    });
  },

  getChimeraStatus() {
    return requestJson("/api/studio/chimera/status");
  },

  bargeInChimera(reason = "studio_v2_barge_in") {
    return requestJson("/api/studio/chimera/barge_in", { method: "POST", body: { reason } });
  },

  async streamChat(
    {
      message,
      threadId = null,
      contextMode = "kv_os",
      maxTokens = DEFAULT_MAX_TOKENS,
      enableTools = false,
      allowNativeBricks = false,
    },
    handlers = {},
  ) {
    const effectiveMax = Math.max(MIN_THINKING_MAX_TOKENS, Number(maxTokens) || DEFAULT_MAX_TOKENS);
    const resp = await fetch("/api/studio/chat", {
      method: "POST",
      headers: buildHeaders(true),
      body: JSON.stringify({
        message,
        thread_id: threadId,
        context_mode: contextMode,
        max_tokens: effectiveMax,
        enable_tools: Boolean(enableTools),
        allow_native_bricks: Boolean(allowNativeBricks),
      }),
      cache: "no-store",
    });

    if (!resp.ok || !resp.body) {
      const txt = await resp.text().catch(() => "");
      throw new Error(txt || `Chat request failed with HTTP ${resp.status}`);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    const dispatchBlock = (block) => {
      const lines = block.split(/\r?\n/);
      let eventName = "message";
      const dataLines = [];
      for (const ln of lines) {
        if (!ln || ln.startsWith(":")) continue;
        if (ln.startsWith("event:")) {
          eventName = ln.slice(6).trim();
        } else if (ln.startsWith("data:")) {
          dataLines.push(ln.slice(5).trimStart());
        }
      }
      if (!dataLines.length) return;
      let payload = {};
      try {
        payload = JSON.parse(dataLines.join("\n"));
      } catch {
        payload = { raw: dataLines.join("\n") };
      }
      if (handlers.onEvent) handlers.onEvent(eventName, payload);
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let sepIdx;
      while ((sepIdx = buffer.indexOf("\n\n")) !== -1) {
        const block = buffer.slice(0, sepIdx);
        buffer = buffer.slice(sepIdx + 2);
        dispatchBlock(block);
      }
    }
    if (buffer.trim()) {
      dispatchBlock(buffer);
    }
  },

  subscribeEvents({ afterCursor = 0, sessionId = null, onEvent = () => {}, onStatus = () => {} } = {}) {
    const params = new URLSearchParams();
    const token = getHumanToken();
    if (token) params.set("token", token);
    if (afterCursor > 0) params.set("after_cursor", String(afterCursor));
    if (sessionId) params.set("session_id", String(sessionId));
    const url = `/api/studio/events${params.toString() ? `?${params.toString()}` : ""}`;
    const es = new EventSource(url);

    const handleRaw = (evName, rawEv) => {
      let data = {};
      try {
        data = JSON.parse(rawEv.data || "{}");
      } catch {
        data = {};
      }
      onEvent(evName, data, rawEv.lastEventId || null);
    };

    es.onopen = () => onStatus("open");
    es.onerror = () => onStatus("error");

    const knownEvents = [
      "connected",
      "state_sync",
      "soul_swapped",
      "kv_mount",
      "kv_evict",
      "memory_diff",
      "done",
      "state.resync_required",
    ];
    for (const evName of knownEvents) {
      es.addEventListener(evName, (ev) => handleRaw(evName, ev));
    }
    es.onmessage = (ev) => handleRaw("message", ev);
    return es;
  },
};

/**
 * Epoch-safe 24 kHz PCM16 WebSocket receiver for Tier-2 Direct Neural Audio.
 * Strictly drops stale-epoch or foreign-session binary audio frames.
 */
export function createEpochSafeAudioReceiver({
  defaultSampleRate = 24000,
  onPlayPcm = () => {},
  onStopPlayback = () => {},
} = {}) {
  let activeSessionId = null;
  let activeEpoch = 0;
  let minAcceptedEpoch = 0;
  let interrupted = false;
  let pendingMeta = null;
  let playedChunks = 0;
  let droppedChunks = 0;
  let latestProviderReceipt = null;

  function pcm16ToFloat32(buffer) {
    const view = buffer instanceof ArrayBuffer ? new DataView(buffer) : new DataView(buffer.buffer, buffer.byteOffset, buffer.byteLength);
    const n = Math.floor(view.byteLength / 2);
    const out = new Float32Array(n);
    for (let i = 0; i < n; i += 1) {
      out[i] = view.getInt16(i * 2, true) / 32768;
    }
    return out;
  }

  return {
    handleJson(msg) {
      if (!msg || typeof msg !== "object") return;
      const t = String(msg.type || "");
      if (msg.provider_receipt && typeof msg.provider_receipt === "object") {
        latestProviderReceipt = msg.provider_receipt;
      }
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
        pendingMeta = {
          sessionId: msg.session_id ? String(msg.session_id) : activeSessionId,
          epoch: evEpoch,
          sampleRate: Number(msg.sample_rate) > 0 ? Math.trunc(msg.sample_rate) : defaultSampleRate,
        };
      } else if (t === "barge_in_flush" || msg.yield_decision === "<BARGE_IN_FLUSH>") {
        const evEpoch = typeof msg.epoch === "number" ? Math.trunc(msg.epoch) : activeEpoch + 1;
        activeEpoch = Math.max(activeEpoch + 1, evEpoch);
        minAcceptedEpoch = Math.max(minAcceptedEpoch, activeEpoch + 1);
        interrupted = true;
        pendingMeta = null;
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
      onPlayPcm(pcm, { sampleRate: meta.sampleRate || defaultSampleRate, epoch: ep, sessionId: activeSessionId });
      return { accepted: true, samplesCount: pcm.length, epoch: ep };
    },

    buildBargeIn(reason = "studio_v2_barge_in") {
      activeEpoch += 1;
      minAcceptedEpoch = Math.max(minAcceptedEpoch, activeEpoch + 1);
      interrupted = true;
      pendingMeta = null;
      onStopPlayback({ epoch: activeEpoch, sessionId: activeSessionId });
      return {
        type: "barge_in",
        session_id: activeSessionId || undefined,
        epoch: activeEpoch,
        reason,
      };
    },

    getSnapshot() {
      return {
        activeSessionId,
        activeEpoch,
        minAcceptedEpoch,
        interrupted,
        playedChunks,
        droppedChunks,
        latestProviderReceipt,
      };
    },
  };
}

export function connectDirectAudioWs({ onJson = () => {}, onBinary = () => {}, onStatus = () => {} } = {}) {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const token = getHumanToken();
  const q = token ? `?token=${encodeURIComponent(token)}` : "";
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

/**
 * Pure helper: linear-interpolated downsample Float32 mono audio to Int16LE PCM bytes
 * plus normalized RMS energy in [0, 1].
 */
export function resampleFloat32ToPcm16(float32, inputSampleRate = 48000, targetSampleRate = 16000) {
  if (!float32 || !float32.length) {
    return { bytes: new Uint8Array(0), rms: 0 };
  }
  const inRate = Math.max(1, Number(inputSampleRate) || targetSampleRate);
  const outRate = Math.max(1, Number(targetSampleRate) || 16000);
  const ratio = inRate / outRate;
  const outLen = Math.max(1, Math.floor(float32.length / ratio));
  const bytes = new Uint8Array(outLen * 2);
  const view = new DataView(bytes.buffer);
  let sumSq = 0;

  for (let i = 0; i < outLen; i += 1) {
    const srcIdx = i * ratio;
    const idx0 = Math.min(float32.length - 1, Math.floor(srcIdx));
    const idx1 = Math.min(float32.length - 1, idx0 + 1);
    const frac = srcIdx - idx0;
    const sample = float32[idx0] * (1 - frac) + float32[idx1] * frac;
    const clamped = Math.max(-1, Math.min(1, Number.isFinite(sample) ? sample : 0));
    sumSq += clamped * clamped;
    const int16 = clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);
    view.setInt16(i * 2, Math.max(-32768, Math.min(32767, int16)), true);
  }
  return { bytes, rms: Math.min(1, Math.sqrt(sumSq / outLen)) };
}

/**
 * Browser microphone PCM16 streamer emitting exact `frameMs` (default 20 ms = 640 B @ 16 kHz)
 * mono Int16LE frames matching `kvlink/chimera/direct_audio_ws_server.py`.
 */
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
  let pendingChunks = [];
  let pendingLen = 0;
  let mediaStream = null;
  let audioCtx = null;
  let sourceNode = null;
  let procNode = null;
  let muteGain = null;

  function flushFrames(rms) {
    while (pendingLen >= frameBytes) {
      const merged = new Uint8Array(pendingLen);
      let off = 0;
      for (const c of pendingChunks) {
        merged.set(c, off);
        off += c.length;
      }
      const frame = merged.slice(0, frameBytes);
      const rem = merged.slice(frameBytes);
      pendingChunks = rem.length ? [rem] : [];
      pendingLen = rem.length;
      frameSeq += 1;
      onFrame(frame, {
        frameSeq,
        sampleRate: targetSampleRate,
        frameMs,
        byteLength: frame.byteLength,
        rms,
      });
    }
  }

  function pushFloat32Samples(float32, inputSampleRate = 48000) {
    const { bytes, rms } = resampleFloat32ToPcm16(float32, inputSampleRate, targetSampleRate);
    onLevel(rms);
    if (!bytes.length) return 0;
    pendingChunks.push(bytes);
    pendingLen += bytes.length;
    const before = frameSeq;
    flushFrames(rms);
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
      mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      const AC = window.AudioContext || window.webkitAudioContext;
      audioCtx = new AC();
      if (audioCtx.state === "suspended") {
        await audioCtx.resume();
      }
      sourceNode = audioCtx.createMediaStreamSource(mediaStream);
      procNode = audioCtx.createScriptProcessor(2048, 1, 1);
      muteGain = audioCtx.createGain();
      muteGain.gain.value = 0;
      procNode.onaudioprocess = (ev) => {
        if (!running) return;
        const input = ev.inputBuffer.getChannelData(0);
        pushFloat32Samples(input, audioCtx.sampleRate || 48000);
      };
      sourceNode.connect(procNode);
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
    pendingChunks = [];
    pendingLen = 0;
    try {
      if (procNode) {
        procNode.onaudioprocess = null;
        procNode.disconnect();
      }
      if (sourceNode) sourceNode.disconnect();
      if (muteGain) muteGain.disconnect();
    } catch {
      // ignore disconnect errors during teardown
    }
    procNode = null;
    sourceNode = null;
    muteGain = null;
    if (mediaStream) {
      for (const track of mediaStream.getTracks()) {
        try {
          track.stop();
        } catch {
          // ignore track stop error
        }
      }
      mediaStream = null;
    }
    if (audioCtx) {
      try {
        audioCtx.close();
      } catch {
        // ignore close error
      }
      audioCtx = null;
    }
    onLevel(0);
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
      pendingBytes: pendingLen,
    }),
  };
}


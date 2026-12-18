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
  LISTENING: "LISTENING",
  SPECULATIVE_THINK: "SPECULATIVE THINK",
  COURSE_CORRECT_SIGKV: "SIGKV COURSE-CORRECT",
  YIELD_SPEAK: "SPEAKING",
  BARGE_IN_FLUSH: "BARGE-IN FLUSH",
});

const STATE_CLASS_MAP = Object.freeze({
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

/**
 * Pure helper: downsample Float32 PCM buffer to 16 kHz mono Int16 base64.
 */
export function float32ToPcm16Base64(float32, inputRate = 48000, targetRate = 16000) {
  if (!float32 || !float32.length) return "";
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
 * Pure helper: render `SpeculativeTurnState` pill + SIGKV & VoE badges.
 */
export function renderChimeraStatePillHtml(controller = {}) {
  const st = String(controller?.state || "LISTENING");
  const label = STATE_LABELS[st] || st;
  const cls = STATE_CLASS_MAP[st] || "chimera-state-listening";
  const regime = String(controller?.sigkv_regime || "NONE");
  const yieldDec = String(controller?.yield_decision || "<WAIT>");
  const voeAlpha = Number(controller?.voe_alpha ?? 0);
  const voeLabel = voeAlpha === 0 ? "VoE α=0.00 (CALM)" : `VoE α=${voeAlpha.toFixed(2)}`;
  const topics = Array.isArray(controller?.premount_topics) ? controller.premount_topics : [];
  const topicHtml = topics.length
    ? `<span class="chimera-meta-chip">Pre-mount: ${esc(topics.slice(0, 4).join(", "))}</span>`
    : "";
  return `
    <span class="chimera-state-pill ${esc(cls)}" data-state="${esc(st)}">${esc(label)}</span>
    <span class="chimera-meta-chip">Gate: ${esc(yieldDec)}</span>
    ${regime !== "NONE" ? `<span class="chimera-meta-chip chimera-meta-sigkv">SIGKV: ${esc(regime)}</span>` : ""}
    <span class="chimera-meta-chip">${esc(voeLabel)}</span>
    ${topicHtml}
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

  let isOpen = false;
  let releaseFocusTrap = null;
  let voiceMode = "ptt"; // "ptt" | "full_duplex_vad"
  let micActive = false;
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
  let lastStatus = null;

  function setStatusMessage(msg) {
    if (statusMsgEl) statusMsgEl.textContent = String(msg || "");
  }

  function renderStatus(data) {
    if (!data || typeof data !== "object") return;
    lastStatus = data;
    if (statusStripEl) statusStripEl.innerHTML = renderChimeraStatePillHtml(data.controller || {});
    if (organsEl) organsEl.innerHTML = renderChimeraOrgansHtml(data.organs || {});
    if (b10El) b10El.innerHTML = renderChimeraB10BadgesHtml(data.b10_facts || [], data.b10_tombstones || []);
    if (transcriptEl) transcriptEl.innerHTML = renderChimeraTranscriptHtml(data.history || []);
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

  function stopPlayback() {
    if (activeAudioSource) {
      try {
        activeAudioSource.stop();
        activeAudioSource.disconnect();
      } catch {
        // already stopped
      }
      activeAudioSource = null;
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
      src.buffer = decoded;
      src.connect(playbackCtx.destination);
      activeAudioSource = src;
      src.onended = () => {
        if (activeAudioSource === src) activeAudioSource = null;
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
        auto_complete_speech: false,
      });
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
    stopPlayback();
    if (!sdk?.chimera) return null;
    try {
      const res = await sdk.chimera.bargeIn({ reason });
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
      micStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: false,
          channelCount: 1,
        },
      });
      audioCtx = new AudioCtor();
      micSource = audioCtx.createMediaStreamSource(micStream);
      micAnalyser = audioCtx.createAnalyser();
      micAnalyser.fftSize = 1024;
      pcmChunks = [];
      vadSpeaking = false;
      vadSilenceFrames = 0;

      const handlePcmFrame = (floatFrame) => {
        if (!micActive) return;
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
    refreshStatus().catch(() => {});
    showBreadcrumb("Chimera Voice panel opened");
    announceLive("Chimera Voice live microphone panel opened.");
  }

  function closeDrawer() {
    if (!overlay || !isOpen) return;
    isOpen = false;
    stopMicrophone({ flushTurn: false }).catch(() => {});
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
    triggerBargeIn("studio_barge_in_button").catch(() => {});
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
